# MRIanalysis — Clinical Lumbar MRI DICOM Core, Full EDA & Dual Dashboards

A clean, modular, PHI-safe medical imaging engineering core built for analyzing multi-series clinical lumbar MRI DICOM studies (starting with the RSNA 2024 Lumbar Spine dataset and designed for drop-in compatibility with personal hospital MRI exports).

## Architecture

```text
MRIanalysis/
├── STATE.md                         # Single living charter, verified facts & iteration ledger
├── pyproject.toml                   # Python 3.12 dependencies, pytest & ruff config
├── Makefile                         # make smoke | make test | make eda | make curate | make app
├── src/
│   ├── core/
│   │   ├── schema.py                # Typed PHI-free dataclasses (CanonicalVolume, CanonicalStudy)
│   │   ├── dicom_io.py              # Allow-listed PHI-safe DICOM loader & oblique multi-stack splitter
│   │   ├── geometry.py              # Exact 4x4 RAS mm affine, scout-line projection & physical ruler
│   │   └── verify.py                # Integrity verifier & synthetic 3D DICOM phantom generator
│   └── preprocess/
│       └── curate.py                # Quality gating, difficulty-balanced curation & leakage-free splits
├── eda/
│   └── rsna_lumbar/                 # Self-contained EDA artifacts (original + curated stats)
│       ├── run_eda.py               # Reproducible DICOM forensics + curation + verifier CLI
│       ├── plots.py                 # Publication-grade static figures
│       ├── report_builder.py        # Evidence-backed Markdown report synthesizer
│       ├── figures/                 # Saved high-resolution figures
│       ├── summary.json             # <=2 KB machine-readable digest
│       └── report.md                # Full data findings & curation report
├── app/
│   ├── Home.py                         # Streamlit entry point + plain-English anatomy guide
│   ├── components/
│   │   ├── viewer_utils.py             # Radiology windowing, mm plots, zoom spotlight, filmstrip, 3D
│   │   └── diagnosis_panel.py          # Shared plain-English diagnosis & issue spotlight widget
│   └── pages/
│       ├── 1_Dataset_EDA.py            # Dashboard 1: Original vs Curated EDA, ML weight simulator & explorer
│       ├── 2_Study_Inspector.py        # Dashboard 2: Tri-planar PACS, Diagnosis tab, Blind Quiz & personal MRI
│       └── 3_Case_Study_Diagnosis.py   # Dashboard 3: 10 pre-prepared clinical case studies & spotlight diagnosis
├── tests/
│   ├── test_dicom_invariants.py     # Synthetic 3D phantom invariants (< 1e-3 mm RAS, oblique, PHI)
│   └── test_curation_and_eda.py     # Quality gating, zero-leakage splits & viewer tests
└── data/                            # Gitignored (raw/, curated/, private/)
```

## Quick Start

```bash
# 1. Verify DICOM geometry, oblique multi-stack splitting, and 0% PHI leakage
make smoke

# 2. Run full test suite
make test

# 3. Verify EDA & curation outputs
.venv/bin/python -m eda.rsna_lumbar.run_eda --verify

# 4. Launch both interactive dashboards
make app
```

## Inspecting Your Own Personal MRI Safely

1. Place your hospital MRI DICOM folder under `data/private/my_mri/` (strictly gitignored).
2. Run `make app`, open **Single-Study Inspector**, and switch **Mode** to **Personal / Custom DICOM Folder**.
3. `src/core/dicom_io.py` retains only technical/geometric DICOM tags — all patient identifiers are stripped at read time.
