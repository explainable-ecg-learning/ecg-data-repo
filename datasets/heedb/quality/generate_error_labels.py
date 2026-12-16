"""Generate per-record data quality and error labels for HEEDB v5.0.

Audits MGH (``I0001``) and EUH (``I0006``) metadata tables, 12SL diagnosis
tables (``diagnoses_v24.csv`` + ``diagnoses_acquisition.csv``), and WFDB headers,
producing ``datasets/heedb/quality/error_labels.csv.gz`` with ``14`` binary
``err_*`` flags and 4 severity tiers.

Usage:
    .venv/bin/python datasets/heedb/quality/generate_error_labels.py
    .venv/bin/python datasets/heedb/quality/generate_error_labels.py --data-dir /path/to/heedb --output out.csv.gz
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

QUALITY_DIR = Path(__file__).resolve().parent
HEEDB_DIR = QUALITY_DIR.parent
DATASETS_DIR = HEEDB_DIR.parent
REPO_ROOT = DATASETS_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.heedb.dataset import _parse_code_list

DEFAULT_DATA_DIR = HEEDB_DIR / "data"
DEFAULT_OUT_CSV = QUALITY_DIR / "error_labels.csv.gz"

_MGH_ONLY_COLS = {
    "EthnicGroupDSC",
    "MaritalStatusDSC",
    "ReligionDSC",
    "LanguageDSC",
    "VeteranStatusDSC",
    "PrimaryCauseOfDeathDSC",
    "PrimaryCauseOfDeathUNOS",
    "FirstContributoryCauseOfDeathDSC",
    "FirstContributoryCauseOfDeathUNOS",
    "SecondContributoryCauseOfDeathDSC",
    "SecondContributoryCauseOfDeathUNOS",
    "EducationLevelDSC",
    "GenderIdentityDSC",
    "SexAssignedAtBirthDSC",
    "DateOfDeathMARegistryData",
}


def _resolve_wfdb(site_dir: Path, file_name: str) -> Path | None:
    stem = re.sub(r"\.(hea|mat|dat)$", "", file_name, flags=re.IGNORECASE)
    for cand in (site_dir / "WFDB" / stem, site_dir / stem):
        if Path(str(cand) + ".hea").is_file():
            return cand
    return None


def _inspect_header(task: tuple[str, Path | None]) -> tuple[str, int, int, int, int, float, int]:
    """Return (record_key, missing, corrupt, nonstd_fs, nonstd_dur, fs, n_sig)."""
    rkey, stem_path = task
    if stem_path is None:
        return rkey, 1, 0, 0, 0, 0.0, 0
    try:
        hdr = wfdb.rdheader(str(stem_path))
        fs = float(getattr(hdr, "fs", 0.0) or 0.0)
        n_sig = int(getattr(hdr, "n_sig", 0) or 0)
        sig_len = int(getattr(hdr, "sig_len", 0) or 0)
        dur = sig_len / fs if fs > 0 else 0.0
        nonstd_fs = int(fs not in (250.0, 500.0) or n_sig != 12)
        nonstd_dur = int(dur < 9.5 or dur > 10.5)
        return rkey, 0, 0, nonstd_fs, nonstd_dur, fs, n_sig
    except Exception:
        return rkey, 0, 1, 0, 0, 0.0, 0


def audit_heedb(data_dir: Path, out_csv: Path, workers: int = 16) -> pd.DataFrame:
    t0 = time.time()
    ecg_base = data_dir / "ECG" if (data_dir / "ECG").is_dir() else data_dir
    site_dirs = [ecg_base / s for s in ("I0001", "I0006") if (ecg_base / s / "metadata" / "metadata.csv").exists()]
    if not site_dirs:
        raise FileNotFoundError(
            f"No HEEDB metadata.csv files found under {ecg_base}. "
            "See `./datasets/heedb/download.sh` for BDSP credentialed S3 access."
        )

    all_rows: list[dict] = []
    for site_dir in site_dirs:
        site = site_dir.name
        meta = pd.read_csv(site_dir / "metadata" / "metadata.csv", low_memory=False)
        meta.columns = meta.columns.str.strip()
        meta["FileName"] = meta["FileName"].astype(str).str.strip()
        dup_filenames = set(meta.loc[meta["FileName"].duplicated(keep=False), "FileName"])

        euh_missing_cols = int(site == "I0006" and len(_MGH_ONLY_COLS - set(meta.columns)) >= 10)

        diag_dir = site_dir / "12SL_diagnoses"
        v24_map: dict[str, str] = {}
        if (diag_dir / "diagnoses_v24.csv").exists():
            v24_df = pd.read_csv(diag_dir / "diagnoses_v24.csv", usecols=["FileName", "codes"], low_memory=False)
            for fn, codes in zip(v24_df["FileName"].astype(str).str.strip(), v24_df["codes"]):
                v24_map.setdefault(fn, "" if pd.isna(codes) else str(codes))

        sw_map: dict[str, str] = {}
        phy_map: dict[str, str] = {}
        if (diag_dir / "diagnoses_acquisition.csv").exists():
            acq_df = pd.read_csv(
                diag_dir / "diagnoses_acquisition.csv",
                usecols=["FileName", "codes_software", "codes_physician"],
                low_memory=False,
            )
            for row in acq_df.itertuples(index=False):
                fn = str(row.FileName).strip()
                if fn not in sw_map:
                    sw_map[fn] = "" if pd.isna(row.codes_software) else str(row.codes_software)
                    phy_map[fn] = "" if pd.isna(row.codes_physician) else str(row.codes_physician)

        print(f"[{site}] Inspecting {len(meta):,} metadata records & WFDB headers ...", flush=True)
        tasks = [(f"{site}:{fn}", _resolve_wfdb(site_dir, fn)) for fn in meta["FileName"]]
        hdr_results: dict[str, tuple[int, int, int, int, float, int]] = {}
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for rkey, missing, corrupt, nonstd_fs, nonstd_dur, fs, n_sig in pool.map(_inspect_header, tasks):
                hdr_results[rkey] = (missing, corrupt, nonstd_fs, nonstd_dur, fs, n_sig)

        for row in meta.to_dict("records"):
            fn = str(row["FileName"]).strip()
            rkey = f"{site}:{fn}"
            missing, corrupt, nonstd_fs, nonstd_dur, fs, n_sig = hdr_results[rkey]

            age_acq = pd.to_numeric(row.get("AgeAtAcquisition"), errors="coerce")
            age_death = pd.to_numeric(row.get("AgeAtDeath"), errors="coerce")
            age_last = pd.to_numeric(row.get("AgeAtLastVisit"), errors="coerce")

            age_missing = int(pd.isna(age_acq))
            age_invalid = int((not pd.isna(age_acq)) and (float(age_acq) < 0 or float(age_acq) > 120))
            age_ped = int((not pd.isna(age_acq)) and (0 <= float(age_acq) < 18))

            timeline_bad = int(
                (not pd.isna(age_acq) and not pd.isna(age_death) and float(age_acq) > float(age_death) + 0.05)
                or (not pd.isna(age_acq) and not pd.isna(age_last) and float(age_acq) > float(age_last) + 0.05)
            )

            sex_str = "" if pd.isna(row.get("SexDSC")) else str(row.get("SexDSC")).strip().lower()
            sex_missing = int(sex_str in ("", "nan", "unknown", "u", "other", "none"))

            c_v24 = _parse_code_list(v24_map.get(fn))
            c_sw = _parse_code_list(sw_map.get(fn))
            c_phy = _parse_code_list(phy_map.get(fn))

            miss_v24 = int(len(c_v24) == 0)
            miss_phy = int(len(c_phy) == 0)
            sw_phy_disagree = int(len(c_sw) > 0 and len(c_phy) > 0 and set(c_sw) != set(c_phy))
            dup_fn = int(fn in dup_filenames)

            flags = {
                "err_file_missing_wfdb": missing,
                "err_hdr_corrupt_or_unreadable": corrupt,
                "err_hdr_nonstandard_fs": nonstd_fs,
                "err_hdr_nonstandard_duration": nonstd_dur,
                "err_tbl_duplicate_filename": dup_fn,
                "err_age_invalid_or_negative": age_invalid,
                "err_age_postmortem_or_timeline_conflict": timeline_bad,
                "err_lbl_software_physician_disagreement": sw_phy_disagree,
                "err_age_missing": age_missing,
                "err_age_pediatric": age_ped,
                "err_sex_missing_or_unknown": sex_missing,
                "err_meta_euh_missing_fields": euh_missing_cols,
                "err_lbl_missing_12sl_v24": miss_v24,
                "err_lbl_missing_physician_overread": miss_phy,
            }

            if missing or corrupt:
                tier = "3_severe_error"
                action = "exclude_from_training"
            elif nonstd_fs or nonstd_dur or dup_fn or age_invalid or timeline_bad or sw_phy_disagree:
                tier = "2_moderate_anomaly"
                action = "review_or_downweight"
            elif age_missing or age_ped or sex_missing or euh_missing_cols or miss_v24 or miss_phy:
                tier = "1_minor_warning"
                action = "keep_with_caution"
            else:
                tier = "0_clean"
                action = "keep"

            active_tags = [k for k, v in flags.items() if v == 1]
            all_rows.append({
                "record_key": rkey,
                "site": site,
                "patient_id": str(row.get("BDSPPatientID", "")).strip(),
                "fs": fs,
                "n_sig": n_sig,
                **flags,
                "n_error_flags": sum(flags.values()),
                "severity_tier": tier,
                "recommended_action": action,
                "error_tags": "|".join(active_tags),
            })

    out_df = pd.DataFrame(all_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, compression="gzip")

    print(f"Saved {len(out_df):,} rows × {out_df.shape[1]} cols to {out_csv} in {time.time() - t0:.1f}s")
    print("\n=== Severity Tier Breakdown ===")
    print(out_df["severity_tier"].value_counts().sort_index())
    print("\n=== Individual Error Flag Counts ===")
    for c in [c for c in out_df.columns if c.startswith("err_")]:
        cnt = int(out_df[c].sum())
        print(f"  {c:42s}: {cnt:7,d} ({100 * cnt / max(1, len(out_df)):5.2f}%)")
    return out_df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate HEEDB v5.0 per-record quality & error labels.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Path to HEEDB root directory.")
    p.add_argument("--output", type=Path, default=DEFAULT_OUT_CSV, help="Output .csv.gz path.")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8), help="Header scan threads.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    audit_heedb(args.data_dir, args.output, workers=args.workers)


if __name__ == "__main__":
    main()
