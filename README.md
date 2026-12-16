# ECG Dataset Repo

PyTorch dataset classes, download scripts, data-quality audits, and per-record error labels for clinical 12-lead ECG benchmarks: **PTB-XL**, **MIMIC-IV-ECG**, **Chapman-Shaoxing**, **Georgia 12-Lead ECG**, **CODE-15%**, and **HEEDB v5.0**.

---

## Summary

Across all five open-access source datasets (**PTB-XL**, **MIMIC-IV-ECG**, **Georgia 12-Lead ECG**, **Chapman-Shaoxing**, and **CODE-15%**) plus the unified **Combined** corpus, `41` executed Jupyter notebooks audit metadata, diagnostic labels, signal integrity, spectra, wave delineation (`Zenodo 7610236` & `NeuroKit2`), anomalies, preprocessing, and cross-dataset comparisons, producing versioned per-record error-label tables under `datasets/<dataset>/quality/`. An additional **HEEDB v5.0** package adds loader, `14`-flag quality audit, and `5` ready-to-run notebooks (`46` notebooks total) for BDSP-credentialed users:

| Dataset | Audited Records | Error Flags | `0_clean` | `1_minor_warning` | `2_moderate_anomaly` | `3_severe_error` | Notebooks |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PTB-XL** (`datasets/ptbxl/quality/error_labels.csv`) | `21,799` | `24` | `10,154` (`46.6%`) | `8,036` (`36.9%`) | `2,695` (`12.4%`) | `914` (`4.2%`) | `10` (`00`–`09`) |
| **MIMIC-IV-ECG** (`datasets/mimic_iv_ecg/quality/error_labels.csv.gz`) | `800,035` | `15` | `421,460` (`52.7%`) | `333,848` (`41.7%`) | `6,865` (`0.9%`) | `37,862` (`4.7%`) | `7` (`00`–`06`) |
| **Georgia ECG** (`datasets/georgia_ecg/quality/error_labels.csv`) | `10,344` | `18` | `8,770` (`84.8%`) | `941` (`9.1%`) | `584` (`5.6%`) | `49` (`0.5%`) | `7` (`00`–`06`) |
| **Chapman-Shaoxing** (`datasets/chapman_shaoxing/quality/error_labels.csv`) | `45,053` | `10` | `29,708` (`65.9%`) | `1,753` (`3.9%`) | `13,273` (`29.5%`) | `319` (`0.7%`) | `6` (`00`–`05`) |
| **CODE-15%** (`datasets/code15/quality/error_labels.csv.gz`) | `345,779` | `12` | `79,857` (`23.1%`) | `158,091` (`45.7%`) | `2,052` (`0.6%`) | `105,779` (`30.6%`)* | `6` (`00`–`05`) |
| **HEEDB v5.0** (`datasets/heedb/quality/error_labels.csv.gz`) | `11,607,261` refs | `14` | Credentialed | (BDSP DUA + AWS S3) | — run QA after sync | — | `5` (`00`–`04` tpl) |
| **Combined** (`datasets/combined/quality/error_labels.csv.gz`) | `547,452` | `10` | `126,374` (`23.1%`) | `419,745` (`76.7%`)** | `1,333` (`0.2%`) | `0` (`0.0%`) | `5` (`00`–`04`) |

*\*CODE-15% `3_severe_error` reflects `105,779` exams belonging to unextracted/undownloaded HDF5 parts (`exams_part12..17`); the `240,000` exams present in `exams_part0..11.hdf5` are automatically indexed when `only_available_parts=True`. \*\*Combined `1_minor_warning` is driven almost entirely by the `419,441` MIMIC-IV-ECG studies whose age/sex/labels reside in MIMIC-IV Clinical (`0.00%` residual `50/60 Hz` mains, `0.00%` NaN/flatline, `0.00%` severe errors).*

---

## Repository Structure

Each dataset is self-contained inside its own Python package subdirectory, with raw waveforms in `datasets/<dataset>/data/` (gitignored), quality/error-label artifacts in `datasets/<dataset>/quality/`, and executed exploration notebooks in `datasets/<dataset>/notebooks/`:

```text
ecg-data-repo/
├── download_all.sh             # Runs every datasets/<dataset>/download.sh sequentially
├── verify_datasets.py          # Smoke-tests all present datasets and splits
├── requirements.txt            # Core PyTorch/WFDB/HDF5 dependencies
├── datasets/
│   ├── __init__.py             # Top-level exports for all 7 dataset classes + CinCStyleDataset
│   ├── cinc_style_dataset.py   # Shared base Dataset for PhysioNet/CinC .hea/.mat datasets
│   ├── ptbxl/
│   │   ├── dataset.py          # PTBXLDataset (100/500 Hz, soft segmentations, error labels)
│   │   ├── download.sh         # PhysioNet PTB-XL v1.0.3 + Zenodo 7610236 segmentations
│   │   ├── quality/            # error_labels.csv (21,799 rows) + generate_error_labels.py
│   │   ├── notebooks/          # 00–09 executed exploration & comparison notebooks (10 total)
│   │   └── data/               # Raw data (gitignored)
│   ├── mimic_iv_ecg/
│   │   ├── dataset.py          # MIMICIVECGDataset (subject splits, sentinel cleaning, error labels)
│   │   ├── download.sh         # PhysioNet MIMIC-IV-ECG v1.0
│   │   ├── quality/            # error_labels.csv.gz (800,035 rows) + generate_error_labels.py
│   │   ├── notebooks/          # 00–06 executed exploration & comparison notebooks (7 total)
│   │   └── data/               # Raw data (gitignored)
│   ├── georgia_ecg/
│   │   ├── dataset.py          # GeorgiaECGDataset (CinC 2020 SNOMED-CT mapping, error labels)
│   │   ├── download.sh         # PhysioNet/CinC 2020 training/georgia
│   │   ├── quality/            # error_labels.csv (10,344 rows), generate_error_labels.py, dx_mapping_*.csv
│   │   ├── notebooks/          # 00–06 executed exploration & comparison notebooks (7 total)
│   │   └── data/               # Raw data (gitignored)
│   ├── chapman_shaoxing/
│   │   ├── dataset.py          # ChapmanShaoxingDataset (nested RECORDS expansion, error labels)
│   │   ├── download.sh         # PhysioNet ecg-arrhythmia 1.0.0
│   │   ├── quality/            # error_labels.csv (45,053 rows) + generate_error_labels.py
│   │   ├── notebooks/          # 00–05 executed exploration & comparison notebooks (6 total)
│   │   └── data/               # Raw data (gitignored)
│   ├── code15/
│   │   ├── dataset.py          # CODE15Dataset (patient splits, partial HDF5 filter, error labels)
│   │   ├── download.sh         # Zenodo CODE-15% (18 HDF5 parts + exams.csv)
│   │   ├── quality/            # error_labels.csv.gz (345,779 rows) + generate_error_labels.py
│   │   ├── notebooks/          # 00–05 executed exploration & comparison notebooks (6 total)
│   │   └── data/               # Raw data (gitignored)
│   ├── heedb/
│   │   ├── dataset.py          # HEEDBDataset (MGH/EUH sites, 250/500 Hz, 12SL + physician + ICD, error labels)
│   │   ├── download.sh         # Credentialed BDSP AWS S3 sync helper (BDSP_S3_URI)
│   │   ├── quality/            # generate_error_labels.py (14 err_* flags across MGH & EUH)
│   │   ├── notebooks/          # 00–04 ready-to-run exploration & QA notebook templates (5 total)
│   │   └── data/               # Raw data (gitignored; credentialed BDSP access)
│   └── combined/
│       ├── preprocessing.py    # Unified resampling, bandpass, 50/60 Hz notch, Savitzky-Golay smoothing
│       ├── build_combined.py   # CLI builder combining cleaned (0_clean) ECGs into sharded HDF5
│       ├── dataset.py          # CombinedECGDataset (patient-disjoint splits, error labels)
│       ├── quality/            # error_labels.csv.gz (547,452 rows) + generate_error_labels.py
│       ├── notebooks/          # 00–04 executed verification & exploration notebooks (5 total)
│       └── data/               # Sharded HDF5 + metadata.csv.gz (gitignored)
└── docs/
    ├── index.html              # 10-slide presentation & interactive repo summary website
    ├── styles.css              # Light academic editorial theme (Source Sans 3, #b83b2a) + Slides Mode
    ├── app.js                  # Interactive SVG charts, 41-notebook explorer, keyboard navigation
    ├── data/repo_data.js       # Repository stats, 41-notebook index, real Lead-II waveform snippets
    ├── Dockerfile              # Self-contained Nginx image for docs/
    ├── docker-compose.yml      # Serves the static docs/ presentation site on :8080
    ├── nginx.conf              # Nginx static config for Docker Compose docs service
    └── vercel.json             # Static Vercel deployment configuration
```

---

## Key Loader Improvements & Bug Fixes

- **Unified quality filtering API**: All dataset classes (`PTBXLDataset`, `MIMICIVECGDataset`, `GeorgiaECGDataset`, `ChapmanShaoxingDataset`, `CODE15Dataset`, `HEEDBDataset`, and `CombinedECGDataset`) support `load_error_labels=True`, `max_error_severity=0..3`, and `exclude_error_flags=[...]` backed by `datasets/<dataset>/quality/error_labels.*`.
- **HEEDB v5.0 dual-site & multi-label support**: `HEEDBDataset` auto-discovers `I0001` (MGH `.mat`) and `I0006` (EUH `.dat`), supports switching between GE 12SL `v24`, acquisition `software`, and v5.0 human `physician` overreads plus EHR `icd9`/`icd10` codes, and optionally resamples mixed `250/500 Hz` waveforms via `target_fs`.
- **PTB-XL soft segmentations**: `PTBXLDataset(load_segmentation=True)` reads 24-class delineation masks directly from `datasets/ptbxl/data/ptbxl_segmentations_8bit.zip` (handling the archive's `ptbxl_segmentations_8it/` folder typo without unpacking `21,837` files and re-normalizing the `uint8` simplex).
- **Georgia & Chapman-Shaoxing `CinCStyleDataset` fixes**: Fixed `_parse_header` regex (`#\s*Dx:`, `#\s*Age:`, `#\s*Sex:`) for Georgia's spaced header comments, bundled official CinC 2020 `dx_mapping_scored.csv` / `dx_mapping_unscored.csv` inside `datasets/georgia_ecg/quality/`, and added recursive `_expand_records()` so Chapman-Shaoxing's `452` nested `WFDBRecords/*/*/RECORDS` directories expand into all `45,053` individual records.
- **MIMIC-IV-ECG note-link deduplication & sentinel cleaning**: Deduplicated `7` multi-note `study_id`s in `waveform_note_links.csv` so `load_note_links=True` preserves 1 row per study, and added `clean_sentinels=True` to convert `29999` measurement sentinels to `NaN`.
- **CODE-15% partial-HDF5 guard**: Added `only_available_parts=True` (default) to `CODE15Dataset` so partial downloads (e.g. `exams_part0..11.hdf5`) filter cleanly to on-disk exams instead of raising `KeyError`.

---

## Quick Start & Verification

```bash
# Download all datasets (skips datasets already on disk)
./download_all.sh

# Smoke-test all downloaded datasets and splits
.venv/bin/python verify_datasets.py

# Regenerate per-record error-label tables
.venv/bin/python datasets/ptbxl/quality/generate_error_labels.py
.venv/bin/python datasets/mimic_iv_ecg/quality/generate_error_labels.py
.venv/bin/python datasets/georgia_ecg/quality/generate_error_labels.py
.venv/bin/python datasets/chapman_shaoxing/quality/generate_error_labels.py
.venv/bin/python datasets/code15/quality/generate_error_labels.py
# (After BDSP credentialed AWS S3 sync)
.venv/bin/python datasets/heedb/quality/generate_error_labels.py

# Build the combined, cleaned, resampled & denoised dataset (0_clean only)
.venv/bin/python datasets/combined/build_combined.py

# Launch Jupyter Lab using the .venv kernel (ecg-venv)
.venv/bin/jupyter lab

# Preview the presentation docs website locally
python3 -m http.server -d docs 8000
```

---

## Presentation Docs (`docs/`)

The `docs/` directory contains a zero-build static presentation website summarizing all five datasets, per-record error audits, loader bug fixes, the unified `combined/` preprocessing pipeline, and all `41` executed notebooks — complete with real Lead-II waveform SVG plots, interactive charts, and a Keynote-style slide Deck Mode (`P`).

- **Local preview**:
  ```bash
  python3 -m http.server -d docs 8000
  ```
- **Deploy on Vercel**:
  - In the Vercel dashboard, set **Root Directory** to `docs` (Framework Preset: **Other**; `docs/vercel.json` disables the build step and configures security/cache headers).
  - Or deploy from CLI with `vercel --cwd docs`.
- **Serve with Docker Compose** ([docs/docker-compose.yml](docs/docker-compose.yml)):
  ```bash
  cd docs && docker compose up -d --build
  # Or from repo root (override host port via DOCS_PORT):
  # DOCS_PORT=3000 docker compose -f docs/docker-compose.yml up -d --build
  ```

---

## Datasets

### PTB-XL (`datasets/ptbxl/`)

~21,000 clinical 12-lead ECGs at 100 Hz or 500 Hz with diagnostic labels from SCP codes.

**Download**

```bash
./datasets/ptbxl/download.sh
```

Data (waveforms + [Zenodo 7610236](https://zenodo.org/records/7610236) 24-class soft segmentations) is saved to `datasets/ptbxl/data/`. If the data is already present the script is a no-op. Data quality and cleaning exploration notebooks live in `datasets/ptbxl/notebooks/`.

**Usage**

```python
from datasets.ptbxl import PTBXLDataset

# Convenience split constructors (folds 1-8 / 9 / 10; defaults to datasets/ptbxl/data)
train_ds = PTBXLDataset.train("datasets/ptbxl/data")
val_ds   = PTBXLDataset.val("datasets/ptbxl/data")
test_ds  = PTBXLDataset.test("datasets/ptbxl/data")

# Or manually select folds and options (including 24-class soft segmentations & error labels)
ds = PTBXLDataset(
    root="datasets/ptbxl/data",
    sampling_rate=100,          # 100 or 500 Hz
    folds=[1, 2, 3],            # None = all folds
    filter_noise=True,          # drop records with signal-quality annotations
    min_class_fraction=0.0029,  # prune rare subclasses
    load_segmentation=False,    # True loads (12, 24, 1000) float32 delineation probabilities
    load_error_labels=False,    # True attaches per-record anomaly/error flags from datasets/ptbxl/quality/error_labels.csv
    max_error_severity=None,    # 0..3 optional severity cutoff (e.g. 2 drops '3_severe_error')
)

sample = ds[0]
# sample["signal"]              # float32 ndarray (12, seq_len)
# sample["diagnostic_class"]    # e.g. "NORM", "MI"
# sample["diagnostic_subclass"] # e.g. "IMI", "LAFB"
# sample["extra_labels"]        # list of secondary subclasses
# sample["scp_codes"]           # raw dict {code: likelihood}
# sample["meta"]                # remaining CSV columns as dict
# sample["segmentation"]        # (12, 24, 1000) float32 when load_segmentation=True
# sample["error_labels"]        # dict of severity_tier, error_tags, flags when load_error_labels=True

print(ds.class_names)           # sorted list of retained subclasses
```

**Data Exploration & Quality Audit (`datasets/ptbxl/notebooks/`)**

Nine executed Jupyter notebooks document PTB-XL v1.0.3 data quality, cleaning, soft segmentations, and anomalies:

| Notebook | Focus |
|---|---|
| [`00_sample_waveforms.ipynb`](datasets/ptbxl/notebooks/00_sample_waveforms.ipynb) | Quick 12-lead waveform & multi-lead lineplot visualizations for samples `11`, `13`, `19`, `92`, and `42` |
| [`01_cohort_metadata_cleaning.ipynb`](datasets/ptbxl/notebooks/01_cohort_metadata_cleaning.ipynb) | Missingness taxonomy, sentinel `age == 300` (>89 yr), anthropometric/BMI typos, longitudinal consistency, and human vs autogenerated validation |
| [`02_scp_labels_and_filter_audit.ipynb`](datasets/ptbxl/notebooks/02_scp_labels_and_filter_audit.ipynb) | SCP-ECG taxonomy, confidence weights, 0-diagnostic-code `"NORM"` fallback, hierarchy mismatches, and split `class_names` consistency |
| [`03_signal_quality_and_artifacts.ipynb`](datasets/ptbxl/notebooks/03_signal_quality_and_artifacts.ipynb) | Per-lead artifact parsing (`baseline_drift`, `static_noise`, `burst_noise`, `electrodes_problems`), defect gallery, and train/test noise shift |
| [`04_waveform_integrity_and_spectra.ipynb`](datasets/ptbxl/notebooks/04_waveform_integrity_and_spectra.ipynb) | Unannotated flatlines & rail spikes (`>10 mV`), Einthoven/Goldberger lead physics, `100 Hz` vs `500 Hz` spectra, HR sanity, and 12-lead beat templates |
| [`05_splits_leakage_and_batch_effects.ipynb`](datasets/ptbxl/notebooks/05_splits_leakage_and_batch_effects.ipynb) | Zero patient leakage across `strat_fold` 1–10, fold 9–10 human-validation skew, `device`/`site` shortcut checks, and PCA outlier detection |
| [`06_soft_segmentations_delineation.ipynb`](datasets/ptbxl/notebooks/06_soft_segmentations_delineation.ipynb) | [Zenodo 7610236](https://zenodo.org/records/7610236) 24-class soft segmentations (`v1.0.1` vs `v1.0.3` reconciliation, entropy SQI, PR/QRS/QTc intervals, and `NeuroKit2` benchmark) |
| [`07_anomalies_filtered_samples_and_anthropometrics.ipynb`](datasets/ptbxl/notebooks/07_anomalies_filtered_samples_and_anthropometrics.ipynb) | Exact census of filtered-out vs retained ECGs, clinical/signal differences, and forensic inspection of `height`/`weight` outliers and their ECGs |
| [`08_error_labels_catalog.ipynb`](datasets/ptbxl/notebooks/08_error_labels_catalog.ipynb) | Full-cohort catalog of [`datasets/ptbxl/quality/error_labels.csv`](datasets/ptbxl/quality/error_labels.csv) (`24` binary `err_*` flags + `4` severity tiers) with waveform galleries and `PTBXLDataset` filtering examples |
| [`09_cross_dataset_comparison.ipynb`](datasets/ptbxl/notebooks/09_cross_dataset_comparison.ipynb) | Cross-dataset benchmark comparing **PTB-XL** against MIMIC-IV-ECG, Georgia ECG, Chapman-Shaoxing, and CODE-15% (scale, demographics, RMS/Einthoven/PSD, error taxonomy, and clean Lead-II strips) |

**Per-Record Error Labels (`datasets/ptbxl/quality/error_labels.csv`)**

Generated across all `21,799` records (`10,154` `0_clean`, `8,036` `1_minor_warning`, `2,695` `2_moderate_anomaly`, `914` `3_severe_error`) by:

```bash
python datasets/ptbxl/quality/generate_error_labels.py
```

---

### MIMIC-IV-ECG (`datasets/mimic_iv_ecg/`)

~800,000 ten-second 12-lead diagnostic ECGs at 500 Hz from ~160,000 unique patients (BIDMC, 2008–2019).

**Download**

```bash
./datasets/mimic_iv_ecg/download.sh
```

Data is saved to `datasets/mimic_iv_ecg/data/`. Total size is ~90 GB.

**Usage**

```python
from datasets.mimic_iv_ecg import MIMICIVECGDataset

# Subject-stratified splits (splits subjects, not records, to avoid leakage)
train_ds = MIMICIVECGDataset.from_subject_split("datasets/mimic_iv_ecg/data", split="train")
val_ds   = MIMICIVECGDataset.from_subject_split("datasets/mimic_iv_ecg/data", split="val")
test_ds  = MIMICIVECGDataset.from_subject_split("datasets/mimic_iv_ecg/data", split="test")

# Or load the full dataset with optional metadata tables & quality filtering
ds = MIMICIVECGDataset(
    root="datasets/mimic_iv_ecg/data",
    subject_ids=None,           # list[int] to filter specific patients
    load_measurements=True,     # merge machine_measurements.csv
    load_note_links=False,      # merge deduplicated waveform_note_links.csv
    clean_sentinels=False,      # True replaces 29999 measurement sentinels with NaN
    load_error_labels=False,    # True attaches per-study flags from datasets/mimic_iv_ecg/quality/error_labels.csv.gz
    max_error_severity=None,    # 0..3 optional cutoff (e.g. 2 drops '3_severe_error')
)

sample = ds[0]
# sample["signal"]       # float32 ndarray (12, 5000)  — 12 leads × 10 s × 500 Hz
# sample["subject_id"]   # int
# sample["study_id"]     # int
# sample["meta"]         # merged metadata columns as dict
# sample["error_labels"] # dict of severity_tier, error_tags, flags when load_error_labels=True
```

**Data Exploration & Quality Audit (`datasets/mimic_iv_ecg/notebooks/`)**

Six executed Jupyter notebooks audit all `800,035` MIMIC-IV-ECG studies (`161,352` patients, `500 Hz`):

| Notebook | Focus |
|---|---|
| [`00_sample_waveforms.ipynb`](datasets/mimic_iv_ecg/notebooks/00_sample_waveforms.ipynb) | Quick 12-lead waveform & multi-lead lineplot visualizations for samples `11`, `13`, `19`, `92`, and `42` |
| [`01_cohort_tables_and_timestamps.ipynb`](datasets/mimic_iv_ecg/notebooks/01_cohort_tables_and_timestamps.ipynb) | Table join integrity (`7` multi-note duplicate `study_id`s), heavy repeat-patient tail, same-timestamp duplicates, diurnal cadence, and `cart_id` fleet |
| [`02_machine_measurements_and_sentinels.ipynb`](datasets/mimic_iv_ecg/notebooks/02_machine_measurements_and_sentinels.ipynb) | `29999` sentinel values (up to `230k` in `p_end`), `int16`/`uint16` overflows (`65535`/`32767`/`-32768`), and cleaned HR/PR/QRS/QTc intervals |
| [`03_report_statements_and_filter_confounders.ipynb`](datasets/mimic_iv_ecg/notebooks/03_report_statements_and_filter_confounders.ipynb) | Top 20 machine report statements, `23,230` lead-reversal warnings, and hardware `bandwidth`/`filtering` (`50 Hz` US notch, `<not specified>`) confounders |
| [`04_waveform_integrity_500hz_and_neurokit2.ipynb`](datasets/mimic_iv_ecg/notebooks/04_waveform_integrity_500hz_and_neurokit2.ipynb) | Stratified `500 Hz` waveform scan (`NaN`, flatlines, `>10 mV`, Einthoven), `50 Hz` vs `60 Hz` notch PSD proof, and `NeuroKit2` vs MIMIC cart interval agreement |
| [`05_anomalies_and_error_labels_catalog.ipynb`](datasets/mimic_iv_ecg/notebooks/05_anomalies_and_error_labels_catalog.ipynb) | Full-cohort catalog of [`datasets/mimic_iv_ecg/quality/error_labels.csv.gz`](datasets/mimic_iv_ecg/quality/error_labels.csv.gz) (`15` `err_*` flags + `4` severity tiers), waveform galleries, and `MIMICIVECGDataset` filtering |
| [`06_cross_dataset_comparison.ipynb`](datasets/mimic_iv_ecg/notebooks/06_cross_dataset_comparison.ipynb) | Cross-dataset benchmark comparing **MIMIC-IV-ECG** against PTB-XL, Georgia ECG, Chapman-Shaoxing, and CODE-15% (scale, demographics, RMS/Einthoven/PSD, error taxonomy, and clean Lead-II strips) |

**Per-Study Error Labels (`datasets/mimic_iv_ecg/quality/error_labels.csv.gz`)**

Generated across all `800,035` studies (`421,460` `0_clean`, `333,848` `1_minor_warning`, `6,865` `2_moderate_anomaly`, `37,862` `3_severe_error`) by:

```bash
python datasets/mimic_iv_ecg/quality/generate_error_labels.py
```

---

### Chapman-Shaoxing (`datasets/chapman_shaoxing/`)

45,152 patients · 500 Hz · 10 s · SNOMED-CT labels (PhysioNet `ecg-arrhythmia 1.0.0`).

**Download**

```bash
./datasets/chapman_shaoxing/download.sh
```

Data is saved to `datasets/chapman_shaoxing/data/`. Total size is ~5 GB.

**Usage**

```python
from datasets.chapman_shaoxing import ChapmanShaoxingDataset

ds = ChapmanShaoxingDataset(
    "datasets/chapman_shaoxing/data",
    load_error_labels=False,   # True attaches per-record error flags from datasets/chapman_shaoxing/quality/error_labels.csv
    max_error_severity=None,   # 0..3 optional cutoff (e.g. 2 drops '3_severe_error', incl. 318 missing files)
)

sample = ds[0]
# sample["signal"]       # float32 ndarray (12, 5000)
# sample["snomed_codes"] # list of SNOMED-CT code strings
# sample["label_names"]  # list of human-readable condition names
# sample["meta"]         # dict with age, sex, record_path
# sample["error_labels"] # dict of severity_tier, error_tags, flags when load_error_labels=True
```

**Data Exploration & Quality Audit (`datasets/chapman_shaoxing/notebooks/`)**

Five executed Jupyter notebooks audit all `45,053` Chapman-Shaoxing records (`500 Hz`):

| Notebook | Focus |
|---|---|
| [`00_sample_waveforms.ipynb`](datasets/chapman_shaoxing/notebooks/00_sample_waveforms.ipynb) | Quick 12-lead waveform & multi-lead lineplot visualizations for samples `11`, `13`, `19`, `92`, and `42` |
| [`01_cohort_headers_and_demographics.ipynb`](datasets/chapman_shaoxing/notebooks/01_cohort_headers_and_demographics.ipynb) | Nested `RECORDS` expansion (`452` subdirs → `45,053` records), `318` missing/corrupt files, age/sex demographics, and pediatric/sentinel ages |
| [`02_snomed_labels_and_cooccurrence.ipynb`](datasets/chapman_shaoxing/notebooks/02_snomed_labels_and_cooccurrence.ipynb) | `ConditionNames_SNOMED-CT.csv` duplicate-code audit, `13,119` unmapped SNOMED codes, label prevalence, and co-occurrence matrix |
| [`03_waveform_500hz_and_neurokit2.ipynb`](datasets/chapman_shaoxing/notebooks/03_waveform_500hz_and_neurokit2.ipynb) | `500 Hz` waveform integrity (`NaN`, flatlines, `>10 mV`, Einthoven), `50 Hz` China mains hum PSD, and `NeuroKit2` delineation & intervals |
| [`04_anomalies_and_error_labels_catalog.ipynb`](datasets/chapman_shaoxing/notebooks/04_anomalies_and_error_labels_catalog.ipynb) | Full-cohort catalog of [`datasets/chapman_shaoxing/quality/error_labels.csv`](datasets/chapman_shaoxing/quality/error_labels.csv) (`10` `err_*` flags + `4` severity tiers), waveform galleries, and `ChapmanShaoxingDataset` filtering |
| [`05_cross_dataset_comparison.ipynb`](datasets/chapman_shaoxing/notebooks/05_cross_dataset_comparison.ipynb) | Cross-dataset benchmark comparing **Chapman-Shaoxing** against PTB-XL, MIMIC-IV-ECG, Georgia ECG, and CODE-15% (scale, demographics, RMS/Einthoven/PSD, error taxonomy, and clean Lead-II strips) |

**Per-Record Error Labels (`datasets/chapman_shaoxing/quality/error_labels.csv`)**

Generated across all `45,053` records (`29,708` `0_clean`, `1,753` `1_minor_warning`, `13,273` `2_moderate_anomaly`, `319` `3_severe_error`) by:

```bash
python datasets/chapman_shaoxing/quality/generate_error_labels.py
```

---

### Georgia 12-Lead ECG (`datasets/georgia_ecg/`)

~10,000 patients · 500 Hz · 10 s · 27 SNOMED-CT classes (PhysioNet/CinC 2020 Challenge).

**Download**

```bash
./datasets/georgia_ecg/download.sh
```

Data is saved to `datasets/georgia_ecg/data/`.

**Usage**

```python
from datasets.georgia_ecg import GeorgiaECGDataset

ds = GeorgiaECGDataset(
    "datasets/georgia_ecg/data",
    load_error_labels=False,   # True attaches per-record error flags from datasets/georgia_ecg/quality/error_labels.csv
    max_error_severity=None,   # 0..3 optional cutoff (e.g. 2 drops '3_severe_error', incl. 10 missing files)
)

sample = ds[0]
# sample["signal"]       # float32 ndarray (12, seq_len)
# sample["snomed_codes"] # list of SNOMED-CT code strings
# sample["label_names"]  # list of CinC 2020 condition abbreviations (e.g. ["NSR"])
# sample["meta"]         # dict with age, sex, record_path
# sample["error_labels"] # dict of severity_tier, error_tags, flags when load_error_labels=True
```

**Data Exploration & Quality Audit (`datasets/georgia_ecg/notebooks/`)**

Six executed Jupyter notebooks audit all `10,344` Georgia 12-Lead ECG records (`500 Hz`):

| Notebook | Focus |
|---|---|
| [`00_sample_waveforms.ipynb`](datasets/georgia_ecg/notebooks/00_sample_waveforms.ipynb) | Quick 12-lead waveform & multi-lead lineplot visualizations for samples `11`, `13`, `19`, `92`, and `42` |
| [`01_cohort_headers_and_demographics.ipynb`](datasets/georgia_ecg/notebooks/01_cohort_headers_and_demographics.ipynb) | Missing/corrupt `.hea`/`.mat` files (`10`), non-10s durations (`52`), `# Age:`/`# Dx:` header parsing fix, missing/pediatric ages, and `g1`–`g11` balance |
| [`02_snomed_labels_and_cinc2020_audit.ipynb`](datasets/georgia_ecg/notebooks/02_snomed_labels_and_cinc2020_audit.ipynb) | Scored (`27`) vs unscored (`84`) CinC 2020 SNOMED-CT coverage, official count audit, multi-label co-occurrence, and age-decade prevalence |
| [`03_waveform_integrity_and_500hz_spectra.ipynb`](datasets/georgia_ecg/notebooks/03_waveform_integrity_and_500hz_spectra.ipynb) | `500 Hz` signal defects (`NaN`, flatlines, `>10 mV` spikes), Einthoven/Goldberger lead physics, `60 Hz` US mains hum PSD, and 12-lead beat templates |
| [`04_neurokit2_delineation_and_intervals.ipynb`](datasets/georgia_ecg/notebooks/04_neurokit2_delineation_and_intervals.ipynb) | `NeuroKit2` `500 Hz` DWT delineation, rhythm/HR sanity (`SB`/`NSR`/`STach`/`AF`), PR/QRS/QTc clinical validation, and visual overlays |
| [`05_anomalies_and_error_labels_catalog.ipynb`](datasets/georgia_ecg/notebooks/05_anomalies_and_error_labels_catalog.ipynb) | Full-cohort catalog of [`datasets/georgia_ecg/quality/error_labels.csv`](datasets/georgia_ecg/quality/error_labels.csv) (`18` `err_*` flags + `4` severity tiers), waveform galleries, and `GeorgiaECGDataset` filtering |
| [`06_cross_dataset_comparison.ipynb`](datasets/georgia_ecg/notebooks/06_cross_dataset_comparison.ipynb) | Cross-dataset benchmark comparing **Georgia 12-Lead ECG** against PTB-XL, MIMIC-IV-ECG, Chapman-Shaoxing, and CODE-15% (scale, demographics, RMS/Einthoven/PSD, error taxonomy, and clean Lead-II strips) |

**Per-Record Error Labels (`datasets/georgia_ecg/quality/error_labels.csv`)**

Generated across all `10,344` records (`8,770` `0_clean`, `941` `1_minor_warning`, `584` `2_moderate_anomaly`, `49` `3_severe_error`) by:

```bash
python datasets/georgia_ecg/quality/generate_error_labels.py
```

> **Note:** Chapman-Shaoxing and Georgia ECG share the same file format and
> base class (`CinCStyleDataset`), making it easy to combine them for
> multi-source training.

---

### CODE-15% (`datasets/code15/`)

345,779 exams · 233,770 patients · 400 Hz · 4,096 samples · 6 binary labels
(`1dAVb`, `RBBB`, `LBBB`, `SB`, `AF`, `ST`). Stored as HDF5 part files (Zenodo).

**Download**

```bash
./datasets/code15/download.sh
```

Data is saved to `datasets/code15/data/`. Total size is ~46 GB.

**Usage**

```python
from datasets.code15 import CODE15Dataset

# Patient-stratified splits (avoids data leakage)
train_ds = CODE15Dataset.from_patient_split("datasets/code15/data", split="train")
val_ds   = CODE15Dataset.from_patient_split("datasets/code15/data", split="val")
test_ds  = CODE15Dataset.from_patient_split("datasets/code15/data", split="test")

# Or load the full dataset with partial-HDF5 guard & quality filtering
ds = CODE15Dataset(
    "datasets/code15/data",
    only_available_parts=True, # filter exams.csv to HDF5 parts present on disk
    load_error_labels=False,   # True attaches per-exam flags from datasets/code15/quality/error_labels.csv.gz
    max_error_severity=None,   # 0..3 optional cutoff (e.g. 2 drops missing HDF5 parts)
)

sample = ds[0]
# sample["signal"]       # float32 ndarray (12, 4096)
# sample["labels"]       # dict {"1dAVb": 0, "RBBB": 1, ...}
# sample["meta"]         # age, is_male, patient_id, ...
# sample["error_labels"] # dict of severity_tier, error_tags, flags when load_error_labels=True
```

**Data Exploration & Quality Audit (`datasets/code15/notebooks/`)**

Five executed Jupyter notebooks audit all `345,779` CODE-15% exams (`233,770` patients, `400 Hz`):

| Notebook | Focus |
|---|---|
| [`00_sample_waveforms.ipynb`](datasets/code15/notebooks/00_sample_waveforms.ipynb) | Quick 12-lead waveform & multi-lead lineplot visualizations for samples `11`, `13`, `19`, `92`, and `42` |
| [`01_cohort_demographics_and_hdf5_parts.ipynb`](datasets/code15/notebooks/01_cohort_demographics_and_hdf5_parts.ipynb) | HDF5 part inventory (`exams_part0..11` on disk vs `12..17` missing), dummy `exam_id == 0` rows, age vs `nn_predicted_age`, and longitudinal patient conflicts |
| [`02_labels_and_survival_audit.ipynb`](datasets/code15/notebooks/02_labels_and_survival_audit.ipynb) | 6-class binary prevalence & co-occurrence, `50.1%` unlabeled non-normal exams, clinical conflicts (`AF`+sinus, `RBBB`+`LBBB`), and `death`/`timey` survival missingness (`32.4%`) |
| [`03_waveform_400hz_padding_and_neurokit2.ipynb`](datasets/code15/notebooks/03_waveform_400hz_padding_and_neurokit2.ipynb) | `400 Hz` symmetric zero-padding (`7 s` vs `10 s` → `4,096`), signal integrity & `60 Hz` Brazil mains hum PSD, and `NeuroKit2` delineation on unpadded segments |
| [`04_anomalies_and_error_labels_catalog.ipynb`](datasets/code15/notebooks/04_anomalies_and_error_labels_catalog.ipynb) | Full-cohort catalog of [`datasets/code15/quality/error_labels.csv.gz`](datasets/code15/quality/error_labels.csv.gz) (`12` `err_*` flags + `4` severity tiers), waveform galleries, and `CODE15Dataset` filtering |
| [`05_cross_dataset_comparison.ipynb`](datasets/code15/notebooks/05_cross_dataset_comparison.ipynb) | Cross-dataset benchmark comparing **CODE-15%** against PTB-XL, MIMIC-IV-ECG, Georgia ECG, and Chapman-Shaoxing (scale, demographics, RMS/Einthoven/PSD, error taxonomy, and clean Lead-II strips) |

**Per-Exam Error Labels (`datasets/code15/quality/error_labels.csv.gz`)**

Generated across all `345,779` exams (`79,857` `0_clean`, `158,091` `1_minor_warning`, `2,052` `2_moderate_anomaly`, `105,779` `3_severe_error`) by:

```bash
python datasets/code15/quality/generate_error_labels.py
```

---

### Harvard-Emory ECG Database — HEEDB v5.0 (`datasets/heedb/`)

`11,607,261` header file references (`I0001` MGH: `10,608,417` ECGs / `1,818,247` patients `.mat`; `I0006` EUH: `998,844`–`1,061,598` ECGs / `349,548` patients `.dat`) · `250 Hz` or `500 Hz` · `10 s` · GE 12SL v24 + v5.0 human physician overreads + EHR ICD-9/10 codes ([BDSP Portal](https://bdsp.io/content/heedb/5.0/), DOI: `10.60508/rv6h-7d10`).

**Download (Credentialed Access)**

Requires CITI training, a signed BDSP Data Use Agreement (DUA), and an assigned AWS S3 URI from `bdsp.io`:

```bash
BDSP_S3_URI="s3://<assigned-bdsp-bucket>/ECG" ./datasets/heedb/download.sh
# Optional filters: --site I0006 --year 2018  or  --metadata-only
```

**Usage**

```python
from datasets.heedb import HEEDBDataset

train_ds = HEEDBDataset.from_patient_split("datasets/heedb/data", split="train", target_fs=500)
ds = HEEDBDataset(
    "datasets/heedb/data",
    sites=("I0001", "I0006"),   # MGH and/or Emory
    label_source="physician",   # "physician" (v5.0 overreads) | "v24" | "software" | "all"
    load_icd_codes=True,        # attaches patient-level EHR ICD-9 / ICD-10 lists
    target_fs=500,              # harmonize mixed 250 Hz / 500 Hz recordings
    load_error_labels=False,    # True attaches 14 flags from datasets/heedb/quality/error_labels.csv.gz
    max_error_severity=None,    # 0..3 optional cutoff
)

sample = ds[0]
# sample["signal"]       # float32 ndarray (12, 5000) when target_fs=500
# sample["labels"]       # list[str] of mapped 12SL acronyms
# sample["all_labels"]   # {"physician": [...], "v24": [...], "software": [...]}
# sample["icd_codes"]    # {"icd9": [...], "icd10": [...]}
# sample["meta"]         # site, patient_id, age, sex, fs, acquisition_time
```

**Notebooks (`datasets/heedb/notebooks/`) & Error Labels (`datasets/heedb/quality/`)**

Five ready-to-run template notebooks cover HEEDB once synced (`datasets/heedb/notebooks/00`–`04`), and `14` binary `err_*` quality flags can be generated after download via:

```bash
.venv/bin/python datasets/heedb/quality/generate_error_labels.py
```

| Notebook | Focus |
|---|---|
| [`00_sample_waveforms.ipynb`](datasets/heedb/notebooks/00_sample_waveforms.ipynb) | 12-lead waveform & Lead II/V2 visualizations for samples `11`, `13`, `19`, `92`, and `42` (template) |
| [`01_cohort_sites_and_demographics.ipynb`](datasets/heedb/notebooks/01_cohort_sites_and_demographics.ipynb) | `I0001` (MGH) vs `I0006` (EUH) cohort comparison, missing EUH metadata columns, and age/death timelines (template) |
| [`02_12sl_physician_overreads_and_icd.ipynb`](datasets/heedb/notebooks/02_12sl_physician_overreads_and_icd.ipynb) | GE 12SL v24 vs acquisition software vs v5.0 physician overread disagreement & ICD-9/10 linkage (template) |
| [`03_waveform_250_500hz_and_neurokit2.ipynb`](datasets/heedb/notebooks/03_waveform_250_500hz_and_neurokit2.ipynb) | `250 Hz` vs `500 Hz` signal integrity, `60 Hz` US mains PSD, and `NeuroKit2` delineation (template) |
| [`04_anomalies_and_error_labels_catalog.ipynb`](datasets/heedb/notebooks/04_anomalies_and_error_labels_catalog.ipynb) | Full catalog of `14` `err_*` flags + 4 severity tiers and `HEEDBDataset` filtering (template) |

---

### Combined Clean Dataset (`datasets/combined/`)

Builds one unified, pre-cleaned, resampled, denoised, and smoothed 12-lead ECG corpus from the `0_clean` subset of all five datasets (**`547,452` clean recordings** across **`220,313` unique patients** in `22` compressed sharded HDF5 files `datasets/combined/data/combined_part000..021.hdf5`) plus a patient-disjoint `metadata.csv.gz` (`train`: `438,267`, `val`: `56,159`, `test`: `53,026`) and `build_config.json`.

**Preprocessing Pipeline (`datasets/combined/preprocessing.py`)**
1. **Quality filtering**: Keeps only records with `severity_tier <= max_severity` (default `0_clean` only) from each `<dataset>/quality/error_labels.*`.
2. **Sanitization & padding trim**: Interpolates isolated NaN/Inf values, removes per-lead DC offset, and trims CODE-15% symmetric zero-padding before filtering.
3. **Sampling-rate harmonization**: Polyphase anti-aliased resampling (`scipy.signal.resample_poly`) to a unified sampling rate (default `500 Hz`, converting CODE-15% `400 Hz → 500 Hz`).
4. **Baseline & HF bandpass**: Zero-phase 4th-order Butterworth bandpass (`0.5–40 Hz`, `sosfiltfilt`).
5. **Dual mains-hum notch denoising**: Zero-phase IIR notch filters at both `50 Hz` (Europe/China) and `60 Hz` (USA/Brazil), `Q = 30`.
6. **Smoothing**: Zero-phase Savitzky-Golay filter (`~14 ms` window, `polyorder = 3`) to suppress residual EMG noise while preserving QRS sharpness.
7. **Length standardization & QC gate**: Center-crops/pads to `10.0 s` (`(12, 5000)`), clips extreme spikes (`±20 mV`), rejects any remaining flatline/non-finite leads, and assigns source-stratified, patient-disjoint `train`/`val`/`test` splits.

**Build & Usage**

```bash
# Full build (0_clean only, 500 Hz, 10 s, float16 + lzf HDF5 shards)
.venv/bin/python datasets/combined/build_combined.py

# Fast dev build (e.g. 500 clean records per dataset, z-score normalized)
.venv/bin/python datasets/combined/build_combined.py --max-per-dataset 500 --normalize zscore
```

```python
from datasets.combined import CombinedECGDataset

train_ds = CombinedECGDataset.train("datasets/combined/data", load_error_labels=True, max_error_severity=2)
val_ds   = CombinedECGDataset.val("datasets/combined/data")
test_ds  = CombinedECGDataset.test("datasets/combined/data")

sample = train_ds[0]
# sample["signal"]           # float32 ndarray (12, 5000)
# sample["source_dataset"]   # e.g. "ptbxl", "mimic_iv_ecg", "code15", ...
# sample["source_record_id"] # original record/study/exam ID
# sample["patient_id"]       # globally unique "<source>:<patient_id>"
# sample["labels"]           # source diagnostic labels
# sample["meta"]             # global_id, age, sex, original_fs, severity_tier, split
# sample["error_labels"]     # dict of severity_tier, error_tags, flags when load_error_labels=True
```

**Data Exploration & Verification (`datasets/combined/notebooks/`)**

Five executed Jupyter notebooks audit the combined preprocessed corpus (`500 Hz`, `10 s`):

| Notebook | Focus |
|---|---|
| [`00_sample_waveforms.ipynb`](datasets/combined/notebooks/00_sample_waveforms.ipynb) | Quick 12-lead waveform & multi-lead lineplot visualizations for samples `11`, `13`, `19`, `92`, and `42` |
| [`01_cohort_composition_and_splits.ipynb`](datasets/combined/notebooks/01_cohort_composition_and_splits.ipynb) | Source-dataset balance, HDF5 shard inventory, zero-leakage `train`/`val`/`test` verification, and harmonized age/sex demographics |
| [`02_preprocessing_before_after_and_spectra.ipynb`](datasets/combined/notebooks/02_preprocessing_before_after_and_spectra.ipynb) | Raw vs. cleaned waveform & Welch PSD proof (`400 → 500 Hz` resampling, `0.5–40 Hz` bandpass, `50/60 Hz` notch, Savitzky-Golay smoothing) |
| [`03_waveform_integrity_and_neurokit2.ipynb`](datasets/combined/notebooks/03_waveform_integrity_and_neurokit2.ipynb) | Post-cleaning RMS amplitude, Einthoven lead physics, residual mains power (`0.00%`), and `NeuroKit2` `500 Hz` HR sanity |
| [`04_quality_audit_and_error_labels.ipynb`](datasets/combined/notebooks/04_quality_audit_and_error_labels.ipynb) | Post-build catalog of [`datasets/combined/quality/error_labels.csv.gz`](datasets/combined/quality/error_labels.csv.gz) (`10` `err_*` flags + `4` tiers across `547,452` ECGs) and `CombinedECGDataset` filtering smoke test |

**Post-Build Error Labels (`datasets/combined/quality/error_labels.csv.gz`)**

```bash
.venv/bin/python datasets/combined/quality/generate_error_labels.py
```

---

## Requirements

Core dataset loaders (`requirements.txt`):

```
torch
numpy
pandas
wfdb
h5py
```

Additional packages used by the exploration notebooks (`datasets/<dataset>/notebooks/`) and `<dataset>/quality/generate_error_labels.py`:

```
matplotlib
seaborn
scipy
scikit-learn
neurokit2
jupyter
```

---

## Contributions

Contributions are welcome! If you would like to add a new ECG dataset loader, refine data-quality rules, or extend the exploration notebooks:

1. Fork the repository and create a feature branch (`git checkout -b feat/my-change`).
2. Follow the per-dataset package layout (`datasets/<dataset>/dataset.py`, `download.sh`, `quality/`, `notebooks/`, and gitignored `data/`).
3. If you modify or add quality checks, regenerate `<dataset>/quality/error_labels.*`, re-execute affected notebooks, and run `.venv/bin/python verify_datasets.py`.
4. Open a pull request describing your changes and findings, or open an issue to report dataset anomalies or loader bugs.

---

## License

The code, loader implementations, quality-audit scripts, and exploration notebooks in this repository are released under the **MIT License** — see [LICENSE](LICENSE) for details.

> **Dataset Licenses:** Raw ECG waveforms and clinical metadata are **not** redistributed in this repository and remain subject to the original licenses and data-use agreements of their respective sources (PhysioNet, Zenodo, and the PhysioNet/CinC Challenge).

---

## Citation

If you use this repository, its loaders, or its per-record error-label catalogs in your research, please cite:

```bibtex
@misc{schlegel2026ecgdatarepo,
  author       = {Schlegel, Udo},
  title        = {ECG Dataset Repo: Unified PyTorch Loaders, Quality Audits, and Error Labels for Clinical 12-Lead ECG Benchmarks},
  year         = {2026},
  howpublished = {\url{https://github.com/explainable-ecg-learning/ecg-data-repo}}
}
```

Please also cite the original publications for every dataset you use (**PTB-XL**, **MIMIC-IV-ECG**, **Chapman-Shaoxing**, **Georgia 12-Lead ECG / PhysioNet CinC 2020**, **CODE-15%**, and **HEEDB v5.0** — `doi:10.60508/rv6h-7d10`).
