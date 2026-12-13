"""Real-time interactive 3D intersecting MRI planes viewer with keyboard arrow bindings.

Controls (click 3D card to focus):
  - ArrowUp / ArrowDown   : Step Axial T2 slice (seamlessly crosses oblique sub-stacks)
  - ArrowLeft / ArrowRight: Step Sagittal slice Left / Right
  - [ / ]                 : Switch Axial oblique sub-stack
  - S / A / L             : Toggle Sagittal plane, Axial plane, or 3D Pathology Landmarks
Updates via `Plotly.restyle` in < 15 ms while keeping your 3D camera orbit locked!
"""

from __future__ import annotations

import base64
import json
from typing import Any

import numpy as np

from app.components.viewer_utils import SEVERITY_COLORS
from src.core.schema import CanonicalStudy, CanonicalVolume


def _pack_volume_3d(vol: CanonicalVolume, target_grid: int = 68) -> dict[str, Any]:
    """Pack a 3D MRI volume into compact uint8 slices + exact affine for <15 ms JS Plotly.restyle."""
    n_slices, rows, cols = vol.shape
    ds_r = max(1, rows // target_grid)
    ds_c = max(1, cols // target_grid)
    sub = vol.volume[:, ::ds_r, ::ds_c]

    flat = sub.ravel()
    step = max(1, flat.size // 32768)
    lo, hi = np.percentile(flat[::step], [1.0, 99.0])
    span = max(float(hi - lo), 1e-3)
    u8 = np.clip((sub - np.float32(lo)) * np.float32(255.0 / span), 0.0, 255.0).astype(np.uint8)

    return {
        "series_id": vol.metadata.series_id,
        "plane": vol.metadata.plane,
        "is_oblique": bool(vol.metadata.is_oblique),
        "oblique_angle_deg": round(float(vol.metadata.oblique_angle_deg), 1),
        "num_slices": int(n_slices),
        "h": int(u8.shape[1]),
        "w": int(u8.shape[2]),
        "ds_r": int(ds_r),
        "ds_c": int(ds_c),
        "instance_numbers": [int(x) for x in vol.instance_numbers],
        "affine_ras": [[round(float(v), 5) for v in row] for row in vol.affine_ras],
        "u8_b64": base64.b64encode(np.ascontiguousarray(u8).tobytes()).decode("ascii"),
    }


def build_3d_payload(
    study: CanonicalStudy,
    finding_points_ras: list[tuple[np.ndarray, str, str]] | None = None,
) -> dict[str, Any]:
    """Build compact JSON payload for real-time keyboard-driven 3D slice exploration."""
    sag_t2 = [v for v in study.volumes if v.metadata.plane == "sagittal" and v.metadata.sequence != "T1"]
    if not sag_t2:
        sag_t2 = [v for v in study.volumes if v.metadata.plane == "sagittal"]
    axials = [v for v in study.volumes if v.metadata.plane == "axial"]

    pts = []
    for ras, label, sev in (finding_points_ras or []):
        pts.append(
            {
                "x": round(float(ras[0]), 2),
                "y": round(float(ras[1]), 2),
                "z": round(float(ras[2]), 2),
                "label": label,
                "color": SEVERITY_COLORS.get(sev, "#38BDF8"),
            }
        )

    return {
        "study_id": study.study_id,
        "sag": _pack_volume_3d(sag_t2[0]) if sag_t2 else None,
        "axials": [_pack_volume_3d(v) for v in axials],
        "landmarks": pts,
    }


def render_fast_3d_html(payload: dict[str, Any], plotly_js_url: str = "/app/static/plotly.min.js") -> str:
    """Render self-contained interactive 3D slice explorer with keyboard arrow navigation."""
    data_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<script src="{plotly_js_url}" onerror="this.onerror=null;this.src='https://cdn.plot.ly/plotly-2.35.2.min.js';"></script>
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  body {{ margin: 0; padding: 0; background: #0E1117; color: #E2E8F0; overflow: hidden; }}
  .shell {{
    border: 1px solid #263143; border-radius: 10px; background: #141923; padding: 8px 10px;
    outline: none;
  }}
  .shell:focus {{ border-color: #38BDF8; box-shadow: 0 0 0 2px rgba(56,189,248,0.28); }}
  .bar {{
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    margin-bottom: 6px; font-size: 12px;
  }}
  .grp {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  kbd {{
    background: #1E293B; border: 1px solid #475569; border-bottom-width: 2px;
    border-radius: 5px; padding: 1px 6px; font-size: 11px; font-weight: 700; color: #38BDF8;
  }}
  .btn {{
    background: #1E293B; color: #E2E8F0; border: 1px solid #334155; border-radius: 6px;
    padding: 3px 9px; font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .btn:hover {{ border-color: #38BDF8; }}
  .btn.active {{ background: #0284C7; border-color: #38BDF8; color: #fff; }}
  input[type="range"] {{ accent-color: #38BDF8; width: 115px; cursor: pointer; }}
  select {{ background: #1E293B; color: #E2E8F0; border: 1px solid #334155; border-radius: 6px; padding: 3px 7px; font-size: 12px; }}
  .badge {{ font-size: 11px; color: #94A3B8; font-variant-numeric: tabular-nums; }}
  #plot3d {{ width: 100%; height: 500px; }}
</style>
</head>
<body>
<div class="shell" id="shell3d" tabindex="0">
  <div class="bar">
    <div class="grp">
      <span id="focusBadge" style="color:#FACC15; font-weight:700;">⌨️ Click 3D view to use keys:</span>
      <span><kbd>↑</kbd><kbd>↓</kbd> Axial Slice</span>
      <span><kbd>←</kbd><kbd>→</kbd> Sagittal Slice</span>
      <span><kbd>[</kbd><kbd>]</kbd> Oblique Slab</span>
      <span><kbd>S</kbd>/<kbd>A</kbd>/<kbd>L</kbd> Toggle Layers</span>
    </div>
    <div class="grp">
      <button class="btn active" id="togSag">Sagittal (S)</button>
      <button class="btn active" id="togAx">Axial (A)</button>
      <button class="btn active" id="togLm">Landmarks (L)</button>
    </div>
  </div>
  <div class="bar" style="background:#0F172A; padding:6px 10px; border-radius:8px; border:1px solid #1E293B;">
    <div class="grp">
      <strong style="color:#38BDF8;">Sagittal</strong>
      <button class="btn" id="sagPrev">◀</button>
      <input type="range" id="sagSl" min="0" max="0" value="0"/>
      <button class="btn" id="sagNext">▶</button>
      <span class="badge" id="sagLbl">—</span>
    </div>
    <div class="grp">
      <strong style="color:#A855F7;">Axial</strong>
      <select id="axSlab"></select>
      <button class="btn" id="axPrev">▼</button>
      <input type="range" id="axSl" min="0" max="0" value="0"/>
      <button class="btn" id="axNext">▲</button>
      <span class="badge" id="axLbl">—</span>
    </div>
  </div>
  <div id="plot3d"></div>
</div>

<script>
const DATA = {data_json};

function decodeU8(b64) {{
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}}

if (DATA.sag) DATA.sag.bytes = decodeU8(DATA.sag.u8_b64);
DATA.axials.forEach(a => {{ a.bytes = decodeU8(a.u8_b64); }});

const st = {{
  sagIdx: DATA.sag ? Math.floor(DATA.sag.num_slices / 2) : 0,
  axSlab: Math.floor((DATA.axials.length || 1) / 2),
  axIdx: 0,
  vis: {{ sag: true, ax: true, lm: true }},
  traceIdx: {{ sag: -1, ax: -1, lm: -1 }},
}};
if (DATA.axials.length) st.axIdx = Math.floor(DATA.axials[st.axSlab].num_slices / 2);

function buildSurfaceArrays(vol, sliceIdx) {{
  const h = vol.h, w = vol.w, dr = vol.ds_r, dc = vol.ds_c;
  const A = vol.affine_ras;
  const p0x = A[0][0]*sliceIdx + A[0][3];
  const p0y = A[1][0]*sliceIdx + A[1][3];
  const p0z = A[2][0]*sliceIdx + A[2][3];
  const vrx = A[0][1]*dr, vry = A[1][1]*dr, vrz = A[2][1]*dr;
  const vcx = A[0][2]*dc, vcy = A[1][2]*dc, vcz = A[2][2]*dc;

  const X = new Array(h), Y = new Array(h), Z = new Array(h), C = new Array(h);
  const offset = sliceIdx * h * w;
  const bytes = vol.bytes;
  for (let r = 0; r < h; r++) {{
    const xr = new Array(w), yr = new Array(w), zr = new Array(w), cr = new Array(w);
    const bx = p0x + r * vrx, by = p0y + r * vry, bz = p0z + r * vrz;
    const roff = offset + r * w;
    for (let c = 0; c < w; c++) {{
      xr[c] = bx + c * vcx;
      yr[c] = by + c * vcy;
      zr[c] = bz + c * vcz;
      cr[c] = bytes[roff + c];
    }}
    X[r] = xr; Y[r] = yr; Z[r] = zr; C[r] = cr;
  }}
  return {{ x: X, y: Y, z: Z, surfacecolor: C }};
}}

function updateLabels() {{
  if (DATA.sag) {{
    document.getElementById("sagSl").value = String(st.sagIdx);
    document.getElementById("sagLbl").textContent = `${{st.sagIdx+1}}/${{DATA.sag.num_slices}} (#${{DATA.sag.instance_numbers[st.sagIdx]}})`;
  }}
  if (DATA.axials.length) {{
    const av = DATA.axials[st.axSlab];
    const axSl = document.getElementById("axSl");
    axSl.max = String(Math.max(0, av.num_slices - 1));
    axSl.value = String(st.axIdx);
    document.getElementById("axSlab").value = String(st.axSlab);
    document.getElementById("axLbl").textContent = `${{st.axIdx+1}}/${{av.num_slices}} (#${{av.instance_numbers[st.axIdx]}})`;
  }}
}}

function restyleSag() {{
  if (!DATA.sag || st.traceIdx.sag < 0) return;
  const s = buildSurfaceArrays(DATA.sag, st.sagIdx);
  Plotly.restyle("plot3d", {{ x: [s.x], y: [s.y], z: [s.z], surfacecolor: [s.surfacecolor] }}, [st.traceIdx.sag]);
  updateLabels();
}}

function restyleAx() {{
  if (!DATA.axials.length || st.traceIdx.ax < 0) return;
  const av = DATA.axials[st.axSlab];
  const s = buildSurfaceArrays(av, st.axIdx);
  Plotly.restyle("plot3d", {{ x: [s.x], y: [s.y], z: [s.z], surfacecolor: [s.surfacecolor] }}, [st.traceIdx.ax]);
  updateLabels();
}}

function stepSag(delta) {{
  if (!DATA.sag) return;
  const next = Math.max(0, Math.min(DATA.sag.num_slices - 1, st.sagIdx + delta));
  if (next !== st.sagIdx) {{ st.sagIdx = next; restyleSag(); }}
}}

function stepAx(delta) {{
  if (!DATA.axials.length) return;
  let av = DATA.axials[st.axSlab];
  let next = st.axIdx + delta;
  if (next >= av.num_slices) {{
    if (st.axSlab > 0) {{ st.axSlab--; st.axIdx = 0; restyleAx(); }}
  }} else if (next < 0) {{
    if (st.axSlab < DATA.axials.length - 1) {{
      st.axSlab++;
      st.axIdx = DATA.axials[st.axSlab].num_slices - 1;
      restyleAx();
    }}
  }} else {{
    st.axIdx = next;
    restyleAx();
  }}
}}

function switchSlab(delta) {{
  if (!DATA.axials.length) return;
  const next = Math.max(0, Math.min(DATA.axials.length - 1, st.axSlab + delta));
  if (next !== st.axSlab) {{
    st.axSlab = next;
    st.axIdx = Math.floor(DATA.axials[next].num_slices / 2);
    restyleAx();
  }}
}}

function toggleLayer(which) {{
  const ti = st.traceIdx[which];
  if (ti < 0) return;
  st.vis[which] = !st.vis[which];
  Plotly.restyle("plot3d", {{ visible: st.vis[which] }}, [ti]);
  const mapBtn = {{ sag: "togSag", ax: "togAx", lm: "togLm" }};
  document.getElementById(mapBtn[which]).classList.toggle("active", st.vis[which]);
}}

function boot() {{
  if (typeof Plotly === "undefined") {{ setTimeout(boot, 80); return; }}

  const axSel = document.getElementById("axSlab");
  DATA.axials.forEach((a, i) => {{
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `Slab ${{i+1}}/${{DATA.axials.length}}${{a.is_oblique ? " (" + a.oblique_angle_deg + "°)" : ""}}`;
    axSel.appendChild(opt);
  }});
  if (DATA.sag) document.getElementById("sagSl").max = String(Math.max(0, DATA.sag.num_slices - 1));
  updateLabels();

  const traces = [];
  if (DATA.sag) {{
    const s = buildSurfaceArrays(DATA.sag, st.sagIdx);
    st.traceIdx.sag = traces.length;
    traces.push({{
      type: "surface", ...s, colorscale: [[0, "#000000"], [1, "#ffffff"]], cmin: 0, cmax: 255,
      showscale: false, opacity: 0.94, name: "Sagittal",
      hovertemplate: "Sagittal<br>R:%{{x:.1f}} A:%{{y:.1f}} S:%{{z:.1f}} mm<extra></extra>",
    }});
  }}
  if (DATA.axials.length) {{
    const a = buildSurfaceArrays(DATA.axials[st.axSlab], st.axIdx);
    st.traceIdx.ax = traces.length;
    traces.push({{
      type: "surface", ...a, colorscale: [[0, "#000000"], [1, "#ffffff"]], cmin: 0, cmax: 255,
      showscale: false, opacity: 0.90, name: "Axial",
      hovertemplate: "Axial<br>R:%{{x:.1f}} A:%{{y:.1f}} S:%{{z:.1f}} mm<extra></extra>",
    }});
  }}
  if (DATA.landmarks.length) {{
    st.traceIdx.lm = traces.length;
    traces.push({{
      type: "scatter3d",
      x: DATA.landmarks.map(p => p.x),
      y: DATA.landmarks.map(p => p.y),
      z: DATA.landmarks.map(p => p.z),
      text: DATA.landmarks.map(p => p.label),
      mode: "markers+text",
      marker: {{ size: 6, color: DATA.landmarks.map(p => p.color), line: {{ color: "#FFF", width: 1 }} }},
      textfont: {{ size: 9, color: "#F8FAFC" }},
      name: "Pathology Landmarks",
    }});
  }} else {{
    document.getElementById("togLm").style.display = "none";
  }}

  Plotly.newPlot("plot3d", traces, {{
    paper_bgcolor: "#0E1117", plot_bgcolor: "#0E1117", font: {{ color: "#E2E8F0" }},
    margin: {{ l: 0, r: 0, t: 6, b: 0 }},
    uirevision: "lock_camera_" + DATA.study_id,
    scene: {{
      xaxis: {{ title: "Right (+R mm)", backgroundcolor: "#0F172A", gridcolor: "#334155" }},
      yaxis: {{ title: "Anterior (+A mm)", backgroundcolor: "#0F172A", gridcolor: "#334155" }},
      zaxis: {{ title: "Superior (+S mm)", backgroundcolor: "#0F172A", gridcolor: "#334155" }},
      aspectmode: "data",
    }},
  }}, {{ responsive: true, displaylogo: false }});

  // Wire continuous sliders & buttons
  document.getElementById("sagSl").addEventListener("input", (e) => {{ st.sagIdx = parseInt(e.target.value, 10); restyleSag(); }});
  document.getElementById("axSl").addEventListener("input", (e) => {{ st.axIdx = parseInt(e.target.value, 10); restyleAx(); }});
  axSel.addEventListener("change", (e) => {{ st.axSlab = parseInt(e.target.value, 10); st.axIdx = Math.floor(DATA.axials[st.axSlab].num_slices / 2); restyleAx(); }});
  document.getElementById("sagPrev").onclick = () => stepSag(-1);
  document.getElementById("sagNext").onclick = () => stepSag(1);
  document.getElementById("axPrev").onclick = () => stepAx(-1);
  document.getElementById("axNext").onclick = () => stepAx(1);
  document.getElementById("togSag").onclick = () => toggleLayer("sag");
  document.getElementById("togAx").onclick = () => toggleLayer("ax");
  document.getElementById("togLm").onclick = () => toggleLayer("lm");

  // Keyboard bindings (Arrow keys + slab brackets + layer toggles)
  const shell = document.getElementById("shell3d");
  const fb = document.getElementById("focusBadge");
  shell.addEventListener("focus", () => {{ fb.textContent = "⌨️ Keyboard Active:"; fb.style.color = "#22C55E"; }});
  shell.addEventListener("blur", () => {{ fb.textContent = "⌨️ Click 3D view to use keys:"; fb.style.color = "#FACC15"; }});
  shell.addEventListener("mousedown", () => shell.focus());
  shell.addEventListener("keydown", (e) => {{
    if (e.key === "ArrowUp") {{ e.preventDefault(); stepAx(1); }}
    else if (e.key === "ArrowDown") {{ e.preventDefault(); stepAx(-1); }}
    else if (e.key === "ArrowRight") {{ e.preventDefault(); stepSag(1); }}
    else if (e.key === "ArrowLeft") {{ e.preventDefault(); stepSag(-1); }}
    else if (e.key === "[") {{ e.preventDefault(); switchSlab(-1); }}
    else if (e.key === "]") {{ e.preventDefault(); switchSlab(1); }}
    else if (e.key.toLowerCase() === "s") {{ e.preventDefault(); toggleLayer("sag"); }}
    else if (e.key.toLowerCase() === "a") {{ e.preventDefault(); toggleLayer("ax"); }}
    else if (e.key.toLowerCase() === "l") {{ e.preventDefault(); toggleLayer("lm"); }}
  }});
}}
boot();
</script>
</body>
</html>"""
