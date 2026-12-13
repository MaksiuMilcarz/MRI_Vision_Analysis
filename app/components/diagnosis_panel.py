"""Reusable Diagnosis & Interactive Issue Spotlight UI panel shared by Inspector & Case Studies."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.viewer_utils import (
    SEVERITY_COLORS,
    compute_preset_window,
    find_volume_for_finding,
    make_mri_slice_figure,
    make_zoom_spotlight_figure,
)
from src.core.diagnosis import StudyDiagnosisReport
from src.core.geometry import compute_scout_line
from src.core.schema import CanonicalStudy
from src.preprocess.curate import COND_SHORT, CONDITIONS, LEVEL_SHORT, LEVELS


def render_severity_matrix(diag: StudyDiagnosisReport) -> None:
    """Render color-coded 5 conditions x 5 levels severity traffic-light table."""
    grid = pd.DataFrame(index=[COND_SHORT[c] for c in CONDITIONS], columns=[LEVEL_SHORT[lvl] for lvl in LEVELS])
    for c in CONDITIONS:
        for lvl in LEVELS:
            grid.loc[COND_SHORT[c], LEVEL_SHORT[lvl]] = diag.severity_grid.get(c, {}).get(lvl, "Missing")

    def _color_cell(val: str) -> str:
        if val == "Severe":
            return "background-color: #7F1D1D; color: #FECACA; font-weight: 700;"
        if val == "Moderate":
            return "background-color: #78350F; color: #FDE68A; font-weight: 600;"
        if val == "Normal/Mild":
            return "background-color: #14532D; color: #BBF7D0;"
        return "background-color: #1E293B; color: #94A3B8;"

    st.dataframe(grid.style.map(_color_cell), width="stretch")


@st.fragment
def _render_spotlight_fragment(
    study: CanonicalStudy,
    diag: StudyDiagnosisReport,
    healthy_ref_study: CanonicalStudy | None,
    default_finding_idx: int,
    key_prefix: str,
) -> None:
    """Isolated Streamlit fragment so switching issues/zoom never reruns the rest of the page."""
    localized = [f for f in diag.findings if f.slice_idx is not None]
    st.subheader("🎯 Interactive Issue Spotlight & Magnified Lens")
    f_labels = [
        f"{'🔴' if f.severity == 'Severe' else '🟠'} {f.severity} — {f.condition_title} @ {f.level_label} ({(f.plane or 'MRI').title()})"
        for f in localized
    ]
    safe_default = min(max(default_finding_idx, 0), len(localized) - 1)
    ctl1, ctl2, ctl3, ctl4 = st.columns([2.8, 1.0, 1.0, 1.2])
    sel_i = ctl1.selectbox(
        "Select Issue to Highlight on MRI",
        range(len(localized)),
        index=safe_default,
        format_func=lambda i: f_labels[i],
        key=f"{key_prefix}_issue_sel",
    )
    zoom_span = ctl2.slider("Zoom Span", 1.8, 4.0, 2.5, step=0.1, key=f"{key_prefix}_zoom")
    local_boost = ctl3.checkbox("Local Contrast Boost", value=True, key=f"{key_prefix}_boost")
    compare_healthy = ctl4.checkbox(
        "Compare vs. Healthy Spine",
        value=False,
        disabled=(healthy_ref_study is None),
        key=f"{key_prefix}_cmp",
    )

    finding = localized[sel_i]
    color = SEVERITY_COLORS.get(finding.severity, "#EF4444")
    main_vol, main_idx = find_volume_for_finding(study, finding, cross=False)
    cross_vol, cross_idx = find_volume_for_finding(study, finding, cross=True)

    st.info(
        f"{finding.plain_description}\n\n"
        f"- **What to spot inside the highlighted circle:** {finding.what_to_look_for}\n"
        f"- **Anatomical level ({finding.level_label}):** {finding.nerve_context}\n"
        f"- **Typical clinical context:** {finding.symptom_context}"
    )

    if main_vol is not None and main_idx is not None and finding.x is not None and finding.y is not None:
        p1, p2, p3 = st.columns(3)
        wc, ww = compute_preset_window(main_vol.volume[main_idx], "Auto (P1–P99)")
        scout_main = (
            compute_scout_line(main_vol, main_idx, cross_vol, cross_idx)
            if (cross_vol is not None and cross_idx is not None)
            else None
        )
        with p1:
            fig_full = make_mri_slice_figure(
                main_vol,
                main_idx,
                center=wc,
                width=ww,
                title=f"Highlighted {main_vol.metadata.plane.title()} Slice (#{finding.instance_number})",
                scout_line=scout_main,
                spotlight_mm=(finding.x, finding.y, finding.spotlight_radius_mm, color, f"{finding.severity} {finding.level_label}"),
                height=420,
            )
            st.plotly_chart(fig_full, width="stretch", key=f"{key_prefix}_full_{sel_i}")

        with p2:
            fig_zoom = make_zoom_spotlight_figure(
                main_vol,
                main_idx,
                fx=finding.x,
                fy=finding.y,
                radius_mm=finding.spotlight_radius_mm,
                color=color,
                label=f"{finding.severity} {finding.level_label}",
                zoom_span_mult=zoom_span,
                local_contrast_boost=local_boost,
                height=420,
            )
            st.plotly_chart(fig_zoom, width="stretch", key=f"{key_prefix}_zoom_{sel_i}")

        with p3:
            if cross_vol is not None and cross_idx is not None:
                c_wc, c_ww = compute_preset_window(cross_vol.volume[cross_idx], "Auto (P1–P99)")
                scout_cross = compute_scout_line(cross_vol, cross_idx, main_vol, main_idx)
                cross_spot = (
                    (finding.cross_x, finding.cross_y, finding.spotlight_radius_mm, color, f"Synced {finding.level_label}")
                    if (finding.cross_x is not None and finding.cross_y is not None)
                    else None
                )
                dist_txt = f" (3D Δ={finding.cross_dist_mm:.1f} mm)" if finding.cross_dist_mm is not None else ""
                fig_cross = make_mri_slice_figure(
                    cross_vol,
                    cross_idx,
                    center=c_wc,
                    width=c_ww,
                    title=f"Synced {cross_vol.metadata.plane.title()} Cross-Plane{dist_txt}",
                    scout_line=scout_cross,
                    spotlight_mm=cross_spot,
                    height=420,
                )
                st.plotly_chart(fig_cross, width="stretch", key=f"{key_prefix}_cross_{sel_i}")
            else:
                st.info("No orthogonal cross-plane series available.")

        if compare_healthy and healthy_ref_study is not None:
            st.subheader("💚 Side-by-Side Comparison: This Study vs. Healthy Normal Lumbar Spine (Case 01)")
            target_plane = main_vol.metadata.plane
            ref_candidates = healthy_ref_study.by_plane(target_plane)
            if target_plane == "sagittal":
                t2_refs = [v for v in ref_candidates if v.metadata.sequence != "T1"]
                ref_vol = t2_refs[0] if t2_refs else (ref_candidates[0] if ref_candidates else None)
            else:
                ref_vol = ref_candidates[len(ref_candidates) // 2] if ref_candidates else None

            if ref_vol is not None:
                cmp_l, cmp_r = st.columns(2)
                with cmp_l:
                    st.plotly_chart(
                        make_mri_slice_figure(
                            main_vol,
                            main_idx,
                            wc,
                            ww,
                            title=f"Current Study ({diag.study_id}) — {finding.severity} {finding.level_label}",
                            spotlight_mm=(finding.x, finding.y, finding.spotlight_radius_mm, color, finding.severity),
                            height=400,
                        ),
                        width="stretch",
                        key=f"{key_prefix}_cmp_cur_{sel_i}",
                    )
                with cmp_r:
                    r_max = max(ref_vol.shape[0] - 1, 0)
                    r_idx = st.slider(
                        f"Healthy Reference {target_plane.title()} Slice",
                        0,
                        r_max,
                        r_max // 2,
                        key=f"{key_prefix}_ref_sl",
                    )
                    rwc, rww = compute_preset_window(ref_vol.volume[r_idx], "Auto (P1–P99)")
                    st.plotly_chart(
                        make_mri_slice_figure(
                            ref_vol,
                            r_idx,
                            rwc,
                            rww,
                            title=f"Healthy Normal Baseline ({healthy_ref_study.study_id}) — Open CSF & Nerve Tunnels",
                            height=360,
                        ),
                        width="stretch",
                        key=f"{key_prefix}_cmp_ref_{sel_i}",
                    )


def render_diagnosis_spotlight_panel(
    study: CanonicalStudy,
    diag: StudyDiagnosisReport,
    healthy_ref_study: CanonicalStudy | None = None,
    default_finding_idx: int = 0,
    key_prefix: str = "diag",
) -> None:
    """Render plain-English clinical diagnosis + exact interactive highlighted spotlight & zoom lens."""
    sev = diag.overall_severity
    if sev == "Severe":
        st.error(f"### 🔴 {diag.headline}")
    elif sev == "Moderate":
        st.warning(f"### 🟠 {diag.headline}")
    else:
        st.success(f"### 🟢 {diag.headline}")

    st.markdown(diag.plain_english_summary)
    st.caption(f"ℹ️ {diag.disclaimer}")

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Overall Grade", diag.overall_severity)
    d2.metric("Severe Findings", f"{diag.n_severe}")
    d3.metric("Moderate Findings", f"{diag.n_moderate}")
    d4.metric("Healthy Levels", ", ".join(diag.normal_levels) if diag.normal_levels else "None")

    localized = [f for f in diag.findings if f.slice_idx is not None]

    if not localized:
        st.success(
            "No Moderate or Severe pathology regions to highlight — all five lumbar levels are Normal/Mild! "
            "Showing center sagittal & axial anatomy as a clean healthy reference."
        )
        sags = [v for v in study.by_plane("sagittal") if v.metadata.sequence != "T1"] or study.by_plane("sagittal")
        axials = study.by_plane("axial")
        c1, c2 = st.columns(2)
        if sags:
            sv = sags[0]
            si = sv.shape[0] // 2
            wc, ww = compute_preset_window(sv.volume[si], "Auto (P1–P99)")
            c1.plotly_chart(
                make_mri_slice_figure(sv, si, wc, ww, title="Healthy Sagittal T2 Reference (Clear CSF Column)"),
                width="stretch",
                key=f"{key_prefix}_healthy_sag",
            )
        if axials:
            av = axials[len(axials) // 2]
            ai = av.shape[0] // 2
            wc, ww = compute_preset_window(av.volume[ai], "Auto (P1–P99)")
            c2.plotly_chart(
                make_mri_slice_figure(av, ai, wc, ww, title="Healthy Axial T2 Reference (Open Bright Thecal Sac)"),
                width="stretch",
                key=f"{key_prefix}_healthy_ax",
            )
        st.subheader("5 × 5 Lumbar Level Report Card")
        render_severity_matrix(diag)
        return

    _render_spotlight_fragment(study, diag, healthy_ref_study, default_finding_idx, key_prefix)

    # Complete Plain-Text Issue-by-Issue Breakdown
    st.subheader(f"📝 Plain-English Issue-by-Issue Breakdown ({len(diag.findings)} Detected Findings)")
    for idx, f in enumerate(diag.findings, start=1):
        badge = "🔴 SEVERE" if f.severity == "Severe" else "🟠 MODERATE"
        with st.expander(f"{idx}. [{badge}] {f.condition_title} at {f.level_label}", expanded=(idx <= 3)):
            st.markdown(f.plain_description)
            st.markdown(f"- **MRI Visual Cue:** {f.what_to_look_for}")
            st.markdown(f"- **Level & Nerve Pathway:** {f.nerve_context}")
            st.markdown(f"- **Clinical Context:** {f.symptom_context}")
            if f.ras_mm is not None:
                st.caption(
                    f"Exact Location: Series `{f.series_id}` · Slice Inst `#{f.instance_number}` · "
                    f"Pixel `({f.x:.1f}, {f.y:.1f})` · Physical RAS `({f.ras_mm[0]:.1f}, {f.ras_mm[1]:.1f}, {f.ras_mm[2]:.1f}) mm`"
                )

    st.subheader("5 × 5 Lumbar Level Report Card")
    render_severity_matrix(diag)
