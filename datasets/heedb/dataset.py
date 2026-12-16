from __future__ import annotations

import ast
import re
from math import gcd
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly
from torch.utils.data import Dataset


def _parse_code_list(raw_val) -> list[str]:
    """Parse integer/string 12SL diagnostic code lists (e.g. '1, 2', '[1,2]', '1|2')."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return []
    s = str(raw_val).strip()
    if not s or s.lower() in ("nan", "none", "[]"):
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple, set)):
                return [str(int(x)) if isinstance(x, float) and x.is_integer() else str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
    tokens = [t.strip() for t in re.split(r"[,;|]+", s.strip("[]")) if t.strip()]
    out: list[str] = []
    for tok in tokens:
        if tok.endswith(".0") and tok[:-2].lstrip("-").isdigit():
            tok = tok[:-2]
        out.append(tok)
    return out


class HEEDBDataset(Dataset):
    """PyTorch Dataset for the Harvard-Emory ECG Database (HEEDB) v5.0.

    11,607,261 clinical 12-lead ECG header references across two sites:
    * ``I0001`` — Massachusetts General Hospital (MGH; `.hea` + `.mat`)
    * ``I0006`` — Emory University Hospital (EUH; `.hea` + `.dat`)

    10 seconds · 250 Hz or 500 Hz · 12 leads · GE 12SL v24 + acquisition software +
    v5.0 human physician overreads + EHR ICD-9/ICD-10 codes.

    Access requires BDSP credentialing (CITI training + BDSP DUA) via AWS S3:
    https://bdsp.io/content/heedb/5.0/ (DOI: 10.60508/rv6h-7d10).

    Each sample returned by ``__getitem__`` is a dict with:

    * ``signal``       : float32 ndarray ``(12, seq_len)``
    * ``labels``       : list[str] of mapped 12SL acronyms for ``label_source``
    * ``label_codes``  : list[str] of raw integer 12SL codes for ``label_source``
    * ``label_names``  : list[str] of full 12SL textual diagnoses
    * ``all_labels``   : dict with ``v24``, ``software``, and ``physician`` code lists
    * ``icd_codes``    : dict ``{"icd9": [...], "icd10": [...]}`` (when ``load_icd_codes=True``)
    * ``meta``         : dict with ``site``, ``patient_id``, ``age``, ``sex``, ``fs``, ``file_name``, ...
    * ``error_labels`` : dict of severity_tier, error_tags, flags (when ``load_error_labels=True``)
    """

    LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    SITES = ("I0001", "I0006")
    PACKAGE_DIR = Path(__file__).resolve().parent
    QUALITY_DIR = PACKAGE_DIR / "quality"
    DEFAULT_DATA_DIR = PACKAGE_DIR / "data"
    ERROR_LABELS_CSV = QUALITY_DIR / "error_labels.csv.gz"
    DOI = "10.60508/rv6h-7d10"

    def __init__(
        self,
        root: str | Path = DEFAULT_DATA_DIR,
        sites: tuple[str, ...] | list[str] = SITES,
        patient_ids: Optional[list[int | str]] = None,
        only_available_files: bool = True,
        label_source: str = "physician",
        load_icd_codes: bool = False,
        target_fs: Optional[int] = None,
        load_error_labels: bool = False,
        max_error_severity: Optional[int] = None,
        exclude_error_flags: Optional[list[str]] = None,
        error_labels_path: str | Path = ERROR_LABELS_CSV,
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    ) -> None:
        if label_source not in ("physician", "v24", "software", "all"):
            raise ValueError("label_source must be 'physician', 'v24', 'software', or 'all'")
        if max_error_severity is not None and max_error_severity not in (0, 1, 2, 3):
            raise ValueError("max_error_severity must be 0, 1, 2, 3, or None")

        self.root = Path(root)
        self.sites = tuple(sites)
        self.label_source = label_source
        self.load_icd_codes = load_icd_codes
        self.target_fs = target_fs
        self.load_error_labels = load_error_labels
        self.transform = transform

        self._error_df: Optional[pd.DataFrame] = None
        self._error_flag_cols: list[str] = []

        need_err = load_error_labels or (max_error_severity is not None) or bool(exclude_error_flags)
        if need_err:
            err_path = Path(error_labels_path)
            if not err_path.exists():
                raise FileNotFoundError(
                    f"Error labels file not found at {err_path}. "
                    "Run `python datasets/heedb/quality/generate_error_labels.py` to generate it."
                )
            self._error_df = pd.read_csv(err_path, index_col="record_key")
            self._error_df["error_tags"] = self._error_df["error_tags"].fillna("")
            self._error_flag_cols = [c for c in self._error_df.columns if c.startswith("err_")]

        self._ecg_base = self.root / "ECG" if (self.root / "ECG").is_dir() else self.root

        self._code_to_acronym: dict[str, str] = {}
        self._code_to_desc: dict[str, str] = {}
        self._icd9_by_patient: dict[str, list[str]] = {}
        self._icd10_by_patient: dict[str, list[str]] = {}

        site_frames: list[pd.DataFrame] = []
        patient_filter = {str(p) for p in patient_ids} if patient_ids is not None else None

        for site in self.sites:
            if site not in self.SITES:
                raise ValueError(f"Unknown HEEDB site '{site}' (expected one of {self.SITES})")
            site_dir = self._ecg_base / site
            if not site_dir.exists():
                continue

            meta_csv = site_dir / "metadata" / "metadata.csv"
            if not meta_csv.exists():
                raise FileNotFoundError(
                    f"HEEDB metadata not found at {meta_csv}. "
                    "See `./datasets/heedb/download.sh` for BDSP credentialed download instructions."
                )

            df = pd.read_csv(meta_csv, low_memory=False)
            df.columns = df.columns.str.strip()
            df["site"] = site
            df["BDSPPatientID_str"] = df["BDSPPatientID"].astype(str).str.strip()
            if patient_filter is not None:
                df = df[df["BDSPPatientID_str"].isin(patient_filter)]
                if df.empty:
                    continue

            df["record_key"] = site + ":" + df["FileName"].astype(str).str.strip()

            # Load 12SL dictionary for this site
            diag_dir = site_dir / "12SL_diagnoses"
            dict_csv = diag_dir / "diagnoses_dictionary.csv"
            if dict_csv.exists():
                ddf = pd.read_csv(dict_csv)
                ddf.columns = ddf.columns.str.strip()
                for row in ddf.itertuples(index=False):
                    code = str(getattr(row, "codes")).strip()
                    if code.endswith(".0") and code[:-2].isdigit():
                        code = code[:-2]
                    acr = str(getattr(row, "acronym")).strip()
                    desc = str(getattr(row, "diagnoses")).strip()
                    self._code_to_acronym.setdefault(code, acr)
                    self._code_to_desc.setdefault(code, desc)

            # Merge 12SL v24 diagnoses
            v24_csv = diag_dir / "diagnoses_v24.csv"
            if v24_csv.exists():
                v24 = pd.read_csv(v24_csv, usecols=["FileName", "codes"], low_memory=False)
                v24 = v24.drop_duplicates(subset=["FileName"], keep="first")
                df = df.merge(v24.rename(columns={"codes": "codes_v24"}), on="FileName", how="left")
            else:
                df["codes_v24"] = np.nan

            # Merge 12SL acquisition + v5.0 physician overread diagnoses
            acq_csv = diag_dir / "diagnoses_acquisition.csv"
            if acq_csv.exists():
                acq = pd.read_csv(
                    acq_csv,
                    usecols=["FileName", "codes_software", "codes_physician"],
                    low_memory=False,
                )
                acq = acq.drop_duplicates(subset=["FileName"], keep="first")
                df = df.merge(acq, on="FileName", how="left")
            else:
                df["codes_software"] = np.nan
                df["codes_physician"] = np.nan

            # Resolve WFDB record paths
            resolved_paths: list[Optional[str]] = []
            for fn in df["FileName"].astype(str).str.strip():
                resolved_paths.append(self._resolve_wfdb_path(site_dir, fn))
            df["_wfdb_path"] = resolved_paths

            if only_available_files:
                df = df[df["_wfdb_path"].notna()]

            if self.load_icd_codes:
                self._load_site_icd(site_dir / "ICD_codes")

            site_frames.append(df)

        if not site_frames:
            raise FileNotFoundError(
                f"No HEEDB site directories or records found under {self._ecg_base}. "
                "See `./datasets/heedb/download.sh` for BDSP credentialed S3 access."
            )

        full_df = pd.concat(site_frames, ignore_index=True)

        if self._error_df is not None and (max_error_severity is not None or exclude_error_flags):
            err_sub = self._error_df.reindex(full_df["record_key"])
            keep = np.ones(len(full_df), dtype=bool)
            if max_error_severity is not None:
                valid = err_sub["severity_tier"].notna().to_numpy()
                tier_num = err_sub["severity_tier"].fillna("3_").astype(str).str.slice(0, 1).astype(int).to_numpy()
                keep &= valid & (tier_num <= max_error_severity)
            if exclude_error_flags:
                for col in exclude_error_flags:
                    if col not in err_sub.columns:
                        raise ValueError(f"Unknown error flag '{col}'")
                    keep &= err_sub[col].fillna(1).to_numpy() == 0
            full_df = full_df[keep]

        self._df = full_df.reset_index(drop=True)

    @staticmethod
    def _resolve_wfdb_path(site_dir: Path, file_name: str) -> Optional[str]:
        """Resolve a HEEDB FileName entry to a WFDB record stem without extension."""
        stem = re.sub(r"\.(hea|mat|dat)$", "", file_name, flags=re.IGNORECASE)
        candidates = [
            site_dir / "WFDB" / stem,
            site_dir / stem,
        ]
        for cand in candidates:
            if Path(str(cand) + ".hea").is_file():
                return str(cand)
        return None

    def _load_site_icd(self, icd_dir: Path) -> None:
        icd9_csv = icd_dir / "icd9_codes.csv"
        if icd9_csv.exists():
            d9 = pd.read_csv(icd9_csv, usecols=["BDSPPatientID", "DIAGNOSIS_ICD9_CD"], low_memory=False)
            for pid, grp in d9.groupby(d9["BDSPPatientID"].astype(str).str.strip()):
                codes = sorted({str(c).strip() for c in grp["DIAGNOSIS_ICD9_CD"].dropna() if str(c).strip()})
                if codes:
                    existing = set(self._icd9_by_patient.get(pid, []))
                    self._icd9_by_patient[pid] = sorted(existing | set(codes))

        icd10_csv = icd_dir / "icd10_codes.csv"
        if icd10_csv.exists():
            d10 = pd.read_csv(icd10_csv, usecols=["BDSPPatientID", "DIAGNOSIS_ICD10_CD"], low_memory=False)
            for pid, grp in d10.groupby(d10["BDSPPatientID"].astype(str).str.strip()):
                codes = sorted({str(c).strip() for c in grp["DIAGNOSIS_ICD10_CD"].dropna() if str(c).strip()})
                if codes:
                    existing = set(self._icd10_by_patient.get(pid, []))
                    self._icd10_by_patient[pid] = sorted(existing | set(codes))

    def __len__(self) -> int:
        return len(self._df)

    def _map_codes(self, codes: list[str]) -> tuple[list[str], list[str]]:
        acronyms = [self._code_to_acronym.get(c, c) for c in codes]
        names = [self._code_to_desc.get(c, self._code_to_acronym.get(c, c)) for c in codes]
        return acronyms, names

    def __getitem__(self, idx: int) -> dict:
        row = self._df.iloc[idx]
        rec_path = row["_wfdb_path"]
        if rec_path is None:
            raise FileNotFoundError(f"WFDB file missing for record_key={row['record_key']}")

        signal, fields = wfdb.rdsamp(str(rec_path))
        fs = int(fields.get("fs", 500)) if fields else 500
        if np.isnan(signal).any():
            signal = np.nan_to_num(signal)

        # (seq_len, 12) -> (12, seq_len)
        signal = signal.T.astype(np.float32)

        if self.target_fs is not None and fs != self.target_fs:
            g = gcd(fs, self.target_fs)
            signal = resample_poly(signal, up=self.target_fs // g, down=fs // g, axis=1).astype(np.float32)
            fs = self.target_fs

        if self.transform is not None:
            signal = self.transform(signal)

        c_v24 = _parse_code_list(row.get("codes_v24"))
        c_sw = _parse_code_list(row.get("codes_software"))
        c_phy = _parse_code_list(row.get("codes_physician"))

        if self.label_source == "physician":
            sel_codes = c_phy or c_v24
        elif self.label_source == "v24":
            sel_codes = c_v24
        elif self.label_source == "software":
            sel_codes = c_sw
        else:
            seen = set()
            sel_codes = []
            for c in c_phy + c_v24 + c_sw:
                if c not in seen:
                    seen.add(c)
                    sel_codes.append(c)

        labels, label_names = self._map_codes(sel_codes)
        pid_str = str(row["BDSPPatientID_str"])

        age_val = row.get("AgeAtAcquisition")
        age = None if pd.isna(age_val) else float(age_val)
        sex_val = row.get("SexDSC")
        sex = "" if pd.isna(sex_val) else str(sex_val).strip()

        meta = {
            "site": str(row["site"]),
            "patient_id": pid_str,
            "record_key": str(row["record_key"]),
            "file_name": str(row["FileName"]),
            "file_id": "" if pd.isna(row.get("FileID")) else str(row.get("FileID")),
            "age": age,
            "sex": sex,
            "fs": fs,
            "acquisition_time": "" if pd.isna(row.get("ECGAcquisitionTime")) else str(row.get("ECGAcquisitionTime")),
        }

        sample: dict = {
            "signal": signal,
            "labels": labels,
            "label_codes": sel_codes,
            "label_names": label_names,
            "all_labels": {
                "physician": c_phy,
                "v24": c_v24,
                "software": c_sw,
            },
            "meta": meta,
        }

        if self.load_icd_codes:
            sample["icd_codes"] = {
                "icd9": self._icd9_by_patient.get(pid_str, []),
                "icd10": self._icd10_by_patient.get(pid_str, []),
            }

        if self.load_error_labels and self._error_df is not None:
            rkey = str(row["record_key"])
            erow = self._error_df.loc[rkey]
            tags_str = str(erow["error_tags"])
            sample["error_labels"] = {
                "severity_tier": str(erow["severity_tier"]),
                "recommended_action": str(erow["recommended_action"]),
                "n_error_flags": int(erow["n_error_flags"]),
                "error_tags": tags_str.split("|") if tags_str else [],
                "flags": {c: int(erow[c]) for c in self._error_flag_cols},
            }

        return sample

    @classmethod
    def from_patient_split(
        cls,
        root: str | Path = DEFAULT_DATA_DIR,
        split: str = "train",
        val_fraction: float = 0.1,
        test_fraction: float = 0.1,
        seed: int = 42,
        sites: tuple[str, ...] | list[str] = SITES,
        **kwargs,
    ) -> "HEEDBDataset":
        """Return a patient-disjoint ``train`` / ``val`` / ``test`` split over ``BDSPPatientID``."""
        if split not in ("train", "val", "test"):
            raise ValueError("split must be 'train', 'val', or 'test'")

        root_path = Path(root)
        ecg_base = root_path / "ECG" if (root_path / "ECG").is_dir() else root_path
        all_pats_set: set[str] = set()
        for site in sites:
            meta_csv = ecg_base / site / "metadata" / "metadata.csv"
            if meta_csv.exists():
                m = pd.read_csv(meta_csv, usecols=["BDSPPatientID"], low_memory=False)
                all_pats_set.update(m["BDSPPatientID"].astype(str).str.strip().unique())

        if not all_pats_set:
            raise FileNotFoundError(
                f"No HEEDB metadata.csv files found under {ecg_base}. "
                "See `./datasets/heedb/download.sh`."
            )

        all_patients = np.array(sorted(all_pats_set))
        rng = np.random.default_rng(seed)
        rng.shuffle(all_patients)

        n = len(all_patients)
        n_test = max(1, int(n * test_fraction)) if n >= 3 else 0
        n_val = max(1, int(n * val_fraction)) if n >= 3 else 0

        mapping = {
            "test": all_patients[:n_test].tolist(),
            "val": all_patients[n_test : n_test + n_val].tolist(),
            "train": all_patients[n_test + n_val :].tolist(),
        }
        return cls(root=root, sites=sites, patient_ids=mapping[split], **kwargs)
