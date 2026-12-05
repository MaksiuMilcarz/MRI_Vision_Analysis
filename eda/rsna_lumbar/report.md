# RSNA 2024 Lumbar Spine MRI — Full EDA & ML Curation Report

> **Scope:** Format-pure DICOM ingestion audit, full pre-curation dataset statistics (preserved permanently for Dashboard 1), difficulty-stratified ML curation, and geometry/PHI verification — built prior to any ML model training.

## 1. Executive Summary (Original vs. Curated)

| Metric | Original Full Dataset | Curated ML-Ready Dataset |
|---|---:|---:|
| Total Patient Studies | **1,975** | **800** (40.5% kept, 1,175 pruned) |
| Total DICOM Series | **6,294** | **2,542** |
| Total DICOM Slices Audited | **147,218** | **58,899** |
| Complete Tri-View Studies (Sag T1 + Sag T2/STIR + Ax T2) | 1,972 (99.8%) | **100.0%** |
| Overall Severe Target Rate (across 25 targets) | 6.33% | **8.78%** |
| Overall Moderate Target Rate | 16.31% | **18.75%** |
| Overall Normal/Mild Target Rate | 77.36% | **72.48%** |
| Raw DICOM Disk Footprint | 32.88 GiB | **12.63 GiB** (20.27 GiB freed) |
| Patient/Study Split Overlap (`train/val/test`) | N/A | **0 overlapping `study_id`s (Verified)** |

## 2. What the Data IS and IS NOT

- **What it IS:** Multi-center clinical lumbar spine MRI studies stored as raw 2D DICOM slice stacks (`Sagittal T1`, `Sagittal T2/STIR`, `Axial T2`), annotated by expert neuroradiologists across **5 degenerative conditions × 5 lumbar disc levels (L1/L2 through L5/S1) = 25 targets** (`Normal/Mild`, `Moderate`, `Severe`), plus 2D `(x, y)` coordinate pinpoints per slice.
- **What it IS NOT:** It does **not** contain 3D voxel segmentation masks, raw k-space, paired 1.5T/3T acquisitions of the same patient, or deep gluteal / sciatic / cluneal nerve pathology annotations (Zones 2 & 3 of `Sciatic_Zones.jpg`).
- **Leakage Axis (Mandatory):** Strict `study_id` (patient-level) splitting. Splitting by 2D slice or series would leak adjacent anatomy across folds.

## 3. Clinical Pathology Imbalance & Co-Occurrence Findings

![25-Target Severity Heatmaps](figures/01_pathology_heatmaps.png)

- **Extreme Class Skew in Original Data:** Across all 25 targets, `77.4%` of labels are `Normal/Mild`, `16.3%` are `Moderate`, and only `6.3%` are `Severe` (with `1.16%` missing/NaN labels).
- **Anatomical Hotspot:** Severe degeneration concentrates sharply at the lower lumbar discs — highest at **left_subarticular_stenosis_l4_l5** (`23.38%` Severe), whereas upper lumbar targets like **left_neural_foraminal_narrowing_l1_l2** reach an imbalance ratio of **`954.0 : 1`** (`Normal/Mild : Severe`).
- **ML Implication:** Unweighted cross-entropy will collapse onto `Normal/Mild` on upper levels. Recommended inverse-sqrt and effective-number class weights per target are saved in `eda/rsna_lumbar/target_stats_curated.parquet` and surfaced in Dashboard 1.

![Co-Occurrence & Bilateral Symmetry](figures/02_cooccurrence_laterality.png)

- **Biomechanical Coupling & Laterality:** Subarticular stenosis and central spinal canal stenosis co-occur strongly at L4/L5 and L5/S1, while neural foraminal narrowing shows substantial unilateral presentations — proving future models must preserve Left/Right anatomical orientation without random horizontal flips on axial views (or must swap L/R labels when flipping!).

## 4. DICOM Physics, Geometry & Silent-Failure Forensics

![DICOM Geometry & Acquisition Forensics](figures/03_dicom_geometry_forensics.png)

- **3D Anisotropy:** Median in-plane spacing is `0.521 mm` vs. median slice spacing `4.40 mm` (median anisotropy ratio **`8.45x`**). Naive isotropic 3D convolutions or unscaled 2D resizing severely distort physical anatomy.
- **Multi-Stack Oblique Axial Trap (Critical Finding!):** Out of `2,340` Axial T2 series audited, **`1,566` (66.9%)** contain **multiple differently-angled disc slabs packed inside a single DICOM series** (up to `8` slabs in one series, oblique tilts up to `44.9°`). Standard slice-sorting scripts silently scramble these studies; our `src/core/dicom_io.py` automatically clusters each oblique slab into a geometrically pure sub-stack with its own `4×4` RAS affine.
- **Intensity & Polarity Drift:** `0` series use inverted `MONOCHROME1` polarity (automatically corrected on load); sampled volumes exhibit `120` to `9086` dynamic range in 99th-percentile intensity (confirming per-volume percentile/z-score normalization is mandatory) and median estimated SNR of `53.7`.
- **Header Anomalies Detected:** `0` series with missing spatial tags, `688` with non-uniform slice gaps, `0` with fatal decode/constant errors, and `0` series with `< 5` slices.

## 5. Coordinate Annotation Integrity & Anatomical Depth Discovery

![Annotation Spatial Density & Depth](figures/04_coordinate_spatial_depth.png)

- **Coordinate Coverage & Outliers:** `48,692` radiologist coordinate annotations across `1,974` studies (`0` out-of-bounds pixels, **`13`** suspicious top-left `(0, 0)` click-artifact outliers visible in the Sagittal spatial cloud).
- **Critical Discovery — Sagittal `InstanceNumber` Left↔Right Reversal (`35.9%`):** Notice the bimodal peaks in the right panel! Across the dataset, **`35.9%`** of sagittal studies index `InstanceNumber` from Left→Right while the rest index Right→Left. Any future ML pipeline that orders sagittal slices by `InstanceNumber` instead of physical RAS `X` (`ImagePositionPatient`) will silently swap Left and Right neural foraminal stenosis labels on roughly a third of patients!

## 6. ML-Ready Curation Strategy & Leakage-Free Splits

![Original vs Curated Balancing & Splits](figures/05_curation_before_after.png)

To build a high-signal, manageable, balanced native-DICOM dataset without losing hard real-world clinical cases:
- **Quality Gate:** Dropped studies with missing DICOM files, decode/corrupt errors, missing spatial tags, incomplete tri-view (`<3` required views), degenerate `<5`-slice series, or excessive missing labels (`<20/25`).
- **Difficulty & Rarity-Aware Stratification:** Selected a compact, high-information **800-study** cohort balancing all 5 tiers: **rarity-prioritized `severe_multilevel` (280) & `severe_focal` (160)** (up-weighting ultra-rare upper-lumbar `L1/L2` & `L2/L3` severe targets to maximize positive retention), rich **`moderate_hard_multilevel` (140) & `moderate_borderline` (100)** edge cases (prioritizing multi-stack oblique geometries), and crisp **`clean_normal_control` (120)** negatives — freeing redundant raw DICOM storage while preserving 100% of original pre-curation statistics.
- **Rejection Breakdown:**
  - `downsampled_for_class_balance`: **1,171** studies
  - `kept`: **800** studies
  - `incomplete_tri_view`: **3** studies
  - `excessive_missing_labels`: **1** studies
- **Frozen Patient-Level Splits (0% `study_id` overlap verified):** `train`: **560**, `val`: **120**, `test`: **120**

## 7. Native MRI Visual Inspections

### Curated Showcase Studies (Sagittal T2 + 3D Scout Reference Line + Axial T2)
![Curated MRI Montage](figures/06_curated_mri_montage.png)

### Examples of Dropped / Flagged Studies (Captured Prior to Pruning)
![Dropped Study Examples](figures/07_dropped_mri_examples.png)

## 8. Key Takeaways for Future Modeling & Personal MRI Analysis

1. **Always split Axial T2 series into coherent oblique sub-stacks** before 3D modeling or cross-plane coordinate projection.
2. **Use our verified 3D RAS affine scout-line projection** to align sagittal and oblique axial views physically in millimeters.
3. **Respect Left/Right anatomical semantics** — never apply naive horizontal flips to axial spine slices without swapping `left_*` and `right_*` pathology targets.
4. **Apply per-series percentile/z-score normalization + class-weighted / focal loss** to counter scanner gain drift and upper-lumbar severe rarity.
5. **All original statistics remain permanently stored** in `eda/rsna_lumbar/` and interactive via Dashboard 1 (`make app`).
