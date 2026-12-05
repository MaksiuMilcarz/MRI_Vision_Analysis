"""Plain-English clinical diagnosis synthesizer & exact issue spotlight localization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.core.geometry import find_closest_slice, pixel_to_ras, ras_to_pixel
from src.core.schema import CanonicalStudy, CanonicalVolume
from src.preprocess.curate import CONDITIONS, LEVELS

CONDITION_INFO: dict[str, dict[str, str]] = {
    "spinal_canal_stenosis": {
        "title": "Central Spinal Canal Stenosis",
        "laterality": "Central",
        "anatomy": "the main central bony tunnel carrying the cauda equina nerve bundle inside the fluid-filled thecal sac",
        "mri_cue": "Look for pinching, hourglass narrowing, or loss of bright white cerebrospinal fluid (CSF) around the central nerve sac on Sagittal T2 and Axial T2.",
        "symptom_context": "Often associated clinically with lower-back stiffness and buttock/leg heaviness or cramping that worsens when standing or walking (neurogenic claudication).",
        "radius_mm": "14.0",
    },
    "left_neural_foraminal_narrowing": {
        "title": "Left Neural Foraminal Narrowing",
        "laterality": "Left",
        "anatomy": "the left-side nerve exit tunnel (foramen) where the spinal nerve root leaves the vertebral column",
        "mri_cue": "Look on left-lateral Sagittal T1 slices for compression of the exiting nerve root and loss of the bright epidural fat cushion normally surrounding it.",
        "symptom_context": "Frequently linked to left-sided radiating glute, hip, or leg pain, tingling, or numbness along that nerve's path (left-sided radiculopathy / sciatica).",
        "radius_mm": "10.5",
    },
    "right_neural_foraminal_narrowing": {
        "title": "Right Neural Foraminal Narrowing",
        "laterality": "Right",
        "anatomy": "the right-side nerve exit tunnel (foramen) where the spinal nerve root leaves the vertebral column",
        "mri_cue": "Look on right-lateral Sagittal T1 slices for compression of the exiting nerve root and obliteration of the bright fat halo around the nerve.",
        "symptom_context": "Frequently linked to right-sided radiating glute, hip, or leg pain, tingling, or numbness along that nerve's path (right-sided radiculopathy / sciatica).",
        "radius_mm": "10.5",
    },
    "left_subarticular_stenosis": {
        "title": "Left Subarticular (Lateral Recess) Stenosis",
        "laterality": "Left",
        "anatomy": "the left lateral pocket inside the spinal canal where the descending nerve root prepares to exit",
        "mri_cue": "Look on Axial T2 at the anterior-left corner of the bright white thecal sac for flattening or indentation caused by a disc bulge and/or thickened facet joint.",
        "symptom_context": "Can irritate the descending left nerve root, commonly producing left buttock, posterior thigh, or lower-leg radicular discomfort.",
        "radius_mm": "11.0",
    },
    "right_subarticular_stenosis": {
        "title": "Right Subarticular (Lateral Recess) Stenosis",
        "laterality": "Right",
        "anatomy": "the right lateral pocket inside the spinal canal where the descending nerve root prepares to exit",
        "mri_cue": "Look on Axial T2 at the anterior-right corner of the bright white thecal sac for flattening or indentation caused by a disc bulge and/or thickened facet joint.",
        "symptom_context": "Can irritate the descending right nerve root, commonly producing right buttock, posterior thigh, or lower-leg radicular discomfort.",
        "radius_mm": "11.0",
    },
}

LEVEL_INFO: dict[str, dict[str, str]] = {
    "l1_l2": {
        "label": "L1/L2",
        "region": "Upper Lumbar",
        "nerve_context": "Upper lumbar junction (L1/L2 roots supply upper groin and anterior thigh).",
    },
    "l2_l3": {
        "label": "L2/L3",
        "region": "Upper-Mid Lumbar",
        "nerve_context": "Upper-mid lumbar level (L2/L3 roots supply front/inner thigh and hip flexors).",
    },
    "l3_l4": {
        "label": "L3/L4",
        "region": "Mid Lumbar",
        "nerve_context": "Mid lumbar transition (L3/L4 roots supply anterior thigh, knee, and inner shin).",
    },
    "l4_l5": {
        "label": "L4/L5",
        "region": "Lower Lumbar (Primary Load-Bearing Disc)",
        "nerve_context": "Highest-stress lower lumbar disc; major contributor to the sciatic nerve (glute, outer leg, top of foot).",
    },
    "l5_s1": {
        "label": "L5/S1",
        "region": "Lumbosacral Junction",
        "nerve_context": "Base of the lumbar spine meeting the sacrum; primary contributor to deep gluteal/sciatic pathways down the back of the leg and sole of the foot.",
    },
}

SEVERITY_PLAIN: dict[str, str] = {
    "Severe": "Marked, high-grade narrowing with clear effacement of surrounding CSF/fat cushion and direct nerve-space crowding.",
    "Moderate": "Clear, intermediate narrowing where space around the nerve/sac is visibly reduced, representing an active borderline-to-significant pinch point.",
    "Normal/Mild": "Preserved anatomical space with clear surrounding fluid/fat cushion and no high-grade nerve compression.",
}

SEVERITY_RANK = {"Severe": 2, "Moderate": 1, "Normal/Mild": 0}


@dataclass(frozen=True)
class FindingDiagnosis:
    """Single localized pathology finding with exact DICOM coordinates and plain-English text."""

    condition_slug: str
    condition_title: str
    level_slug: str
    level_label: str
    severity: str
    laterality: str
    plain_description: str
    what_to_look_for: str
    symptom_context: str
    nerve_context: str
    series_id: str | None = None
    plane: str | None = None
    substack_idx: int = 0
    slice_idx: int | None = None
    instance_number: int | None = None
    x: float | None = None
    y: float | None = None
    ras_mm: list[float] | None = None
    spotlight_radius_mm: float = 12.0
    cross_plane: str | None = None
    cross_series_id: str | None = None
    cross_substack_idx: int = 0
    cross_slice_idx: int | None = None
    cross_x: float | None = None
    cross_y: float | None = None
    cross_dist_mm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StudyDiagnosisReport:
    """Complete structured & plain-English diagnostic report for a single lumbar MRI study."""

    study_id: str
    overall_severity: str
    severity_score: int
    n_severe: int
    n_moderate: int
    n_normal: int
    n_missing: int
    headline: str
    plain_english_summary: str
    normal_levels: list[str]
    affected_levels: list[str]
    findings: list[FindingDiagnosis] = field(default_factory=list)
    severity_grid: dict[str, dict[str, str]] = field(default_factory=dict)
    disclaimer: str = (
        "Educational & research visualization built from expert RSNA 2024 radiologist labels. "
        "Not a clinical diagnostic device or medical advice."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_id": self.study_id,
            "overall_severity": self.overall_severity,
            "severity_score": self.severity_score,
            "n_severe": self.n_severe,
            "n_moderate": self.n_moderate,
            "n_normal": self.n_normal,
            "n_missing": self.n_missing,
            "headline": self.headline,
            "plain_english_summary": self.plain_english_summary,
            "normal_levels": self.normal_levels,
            "affected_levels": self.affected_levels,
            "findings": [f.to_dict() for f in self.findings],
            "severity_grid": self.severity_grid,
            "disclaimer": self.disclaimer,
        }


def _slugify_condition(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def _slugify_level(name: str) -> str:
    return name.strip().lower().replace("/", "_")


def _locate_finding_in_study(
    study: CanonicalStudy | None,
    coord_row: pd.Series | None,
) -> dict[str, Any]:
    """Map an RSNA `(series_id, instance_number, x, y)` annotation into 3D RAS & cross-plane coords."""
    loc: dict[str, Any] = {
        "series_id": None,
        "plane": None,
        "substack_idx": 0,
        "slice_idx": None,
        "instance_number": None,
        "x": None,
        "y": None,
        "ras_mm": None,
        "cross_plane": None,
        "cross_series_id": None,
        "cross_substack_idx": 0,
        "cross_slice_idx": None,
        "cross_x": None,
        "cross_y": None,
        "cross_dist_mm": None,
    }
    if coord_row is None:
        return loc

    sid = str(coord_row["series_id"])
    inst = int(coord_row["instance_number"])
    x = float(coord_row["x"])
    y = float(coord_row["y"])
    loc.update({"series_id": sid, "instance_number": inst, "x": round(x, 2), "y": round(y, 2)})

    if study is None:
        return loc

    matched_vol: CanonicalVolume | None = None
    matched_slice: int | None = None
    for v in study.by_series_id(sid):
        s_idx = v.slice_index_for_instance(inst)
        if s_idx is not None:
            matched_vol = v
            matched_slice = s_idx
            break

    if matched_vol is None or matched_slice is None:
        return loc

    p_ras = pixel_to_ras(matched_vol.affine_ras, float(matched_slice), y, x)
    loc["plane"] = matched_vol.metadata.plane
    loc["substack_idx"] = matched_vol.metadata.substack_index
    loc["slice_idx"] = int(matched_slice)
    loc["ras_mm"] = [round(float(c), 2) for c in p_ras]

    # Physically synchronize to orthogonal cross-plane view in 3D RAS mm
    if matched_vol.metadata.plane == "sagittal":
        candidates = study.by_plane("axial")
    else:
        sags_t2 = [v for v in study.by_plane("sagittal") if v.metadata.sequence != "T1"]
        candidates = sags_t2 or study.by_plane("sagittal")

    if candidates:
        hit = find_closest_slice(p_ras, candidates)
        if hit is not None:
            c_vol_idx, c_slice_idx, dist_mm = hit
            c_vol = candidates[c_vol_idx]
            proj = ras_to_pixel(c_vol.affine_ras, p_ras)
            loc.update(
                {
                    "cross_plane": c_vol.metadata.plane,
                    "cross_series_id": c_vol.metadata.series_id,
                    "cross_substack_idx": c_vol.metadata.substack_index,
                    "cross_slice_idx": int(c_slice_idx),
                    "cross_x": round(float(np.clip(proj[2], 0, c_vol.shape[2] - 1)), 2),
                    "cross_y": round(float(np.clip(proj[1], 0, c_vol.shape[1] - 1)), 2),
                    "cross_dist_mm": round(float(dist_mm), 2),
                }
            )
    return loc


def build_study_diagnosis(
    study_id: str,
    study_row: pd.Series,
    study_coords: pd.DataFrame,
    study: CanonicalStudy | None = None,
) -> StudyDiagnosisReport:
    """Build a complete plain-English diagnostic report + exact spotlight coordinates for a study."""
    coord_lookup: dict[tuple[str, str], pd.Series] = {}
    if not study_coords.empty:
        for _, crow in study_coords.iterrows():
            key = (_slugify_condition(str(crow["condition"])), _slugify_level(str(crow["level"])))
            coord_lookup[key] = crow

    grid: dict[str, dict[str, str]] = {}
    findings: list[FindingDiagnosis] = []
    n_sev = n_mod = n_norm = n_miss = 0
    level_max: dict[str, int] = {lvl: 0 for lvl in LEVELS}

    for cond in CONDITIONS:
        grid[cond] = {}
        c_info = CONDITION_INFO[cond]
        for lvl in LEVELS:
            col = f"{cond}_{lvl}"
            raw_val = study_row.get(col)
            sev = str(raw_val) if pd.notna(raw_val) else "Missing"
            grid[cond][lvl] = sev

            if sev == "Missing":
                n_miss += 1
                continue
            rank = SEVERITY_RANK.get(sev, 0)
            level_max[lvl] = max(level_max[lvl], rank)
            if sev == "Severe":
                n_sev += 1
            elif sev == "Moderate":
                n_mod += 1
            else:
                n_norm += 1

            if sev in ("Severe", "Moderate"):
                l_info = LEVEL_INFO[lvl]
                loc = _locate_finding_in_study(study, coord_lookup.get((cond, lvl)))
                plain = (
                    f"**{sev} {c_info['title']} at {l_info['label']}** ({l_info['region']}): "
                    f"{SEVERITY_PLAIN[sev]} This affects {c_info['anatomy']}."
                )
                findings.append(
                    FindingDiagnosis(
                        condition_slug=cond,
                        condition_title=c_info["title"],
                        level_slug=lvl,
                        level_label=l_info["label"],
                        severity=sev,
                        laterality=c_info["laterality"],
                        plain_description=plain,
                        what_to_look_for=c_info["mri_cue"],
                        symptom_context=c_info["symptom_context"],
                        nerve_context=l_info["nerve_context"],
                        spotlight_radius_mm=float(c_info["radius_mm"]),
                        **loc,
                    )
                )

    # Sort findings: Severe first, then anatomical level order (L5/S1 & L4/L5 highlighted cleanly), then condition
    lvl_order = {lvl: i for i, lvl in enumerate(LEVELS)}
    findings.sort(
        key=lambda f: (-SEVERITY_RANK.get(f.severity, 0), lvl_order.get(f.level_slug, 9), f.condition_slug)
    )

    affected_levels = [LEVEL_INFO[lvl]["label"] for lvl in LEVELS if level_max[lvl] >= 1]
    normal_levels = [LEVEL_INFO[lvl]["label"] for lvl in LEVELS if level_max[lvl] == 0]
    score = 2 * n_sev + n_mod

    if n_sev > 0:
        overall = "Severe"
        sev_levels = sorted({f.level_label for f in findings if f.severity == "Severe"})
        top = findings[0]
        headline = (
            f"Severe lumbar degeneration centered at {', '.join(sev_levels)} "
            f"({n_sev} Severe, {n_mod} Moderate findings)"
        )
        plain_summary = (
            f"This study shows **{n_sev} Severe** and **{n_mod} Moderate** degenerative findings affecting "
            f"**{', '.join(affected_levels)}**. The most prominent issue is **{top.severity} {top.condition_title} "
            f"at {top.level_label}**, where surrounding nerve space is sharply narrowed. "
            + (
                f"Levels **{', '.join(normal_levels)}** remain Normal/Mild with preserved fluid/fat clearance."
                if normal_levels
                else "All five lumbar levels (L1/L2 through L5/S1) show at least moderate degenerative involvement."
            )
        )
    elif n_mod > 0:
        overall = "Moderate"
        top = findings[0]
        headline = (
            f"Moderate degenerative narrowing across {', '.join(affected_levels)} "
            f"({n_mod} Moderate, 0 Severe findings)"
        )
        plain_summary = (
            f"No high-grade (Severe) compression is present, but **{n_mod} Moderate** finding(s) appear at "
            f"**{', '.join(affected_levels)}** — led by **{top.condition_title} at {top.level_label}**. "
            "These intermediate narrowings represent clinically important borderline zones where nerve clearance "
            "is reduced without complete obliteration. "
            + (
                f"Levels **{', '.join(normal_levels)}** appear well preserved."
                if normal_levels
                else ""
            )
        )
    else:
        overall = "Normal/Mild"
        headline = "Healthy / Normal-Mild lumbar spine across all 5 disc levels (0 Moderate, 0 Severe)"
        plain_summary = (
            "All evaluated central spinal canal, neural foraminal, and subarticular recess targets from "
            "**L1/L2 through L5/S1** are graded **Normal/Mild**. Expect bright, continuous cerebrospinal fluid (CSF) "
            "around the cauda equina nerve roots on T2 and crisp bright epidural fat halos around exiting nerve roots on T1."
        )

    return StudyDiagnosisReport(
        study_id=str(study_id),
        overall_severity=overall,
        severity_score=score,
        n_severe=n_sev,
        n_moderate=n_mod,
        n_normal=n_norm,
        n_missing=n_miss,
        headline=headline,
        plain_english_summary=plain_summary,
        normal_levels=normal_levels,
        affected_levels=affected_levels,
        findings=findings,
        severity_grid=grid,
    )
