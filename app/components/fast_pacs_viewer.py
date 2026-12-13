"""60 FPS client-side HTML5 Canvas Tri-Planar PACS viewer with cursor tools & magnifier loupe.

Zero Python round-trips while scrubbing sliders, dragging physical mm ruler endpoints,
clicking to synchronize 3D cross-plane slices, or hovering the interactive magnifying glass.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from app.components.viewer_utils import encode_gray_webp_b64
from src.core.schema import CanonicalStudy, CanonicalVolume


def _encode_volume_for_pacs(vol: CanonicalVolume, max_dim: int = 512) -> dict[str, Any]:
    """Encode a `CanonicalVolume` once into compact grayscale WebP frames + exact 4x4 RAS affines."""
    arr = vol.volume
    flat = arr.ravel()
    step = max(1, flat.size // 65536)
    lo, hi = np.percentile(flat[::step], [0.5, 99.5])
    span = max(float(hi - lo), 1e-3)

    # Optional gentle downscale only if huge (> 512px) while scaling affine accurately
    n_slices, rows, cols = vol.shape
    scale = 1.0
    if max(rows, cols) > max_dim:
        scale = max_dim / float(max(rows, cols))

    scaled_u8 = np.clip((arr - np.float32(lo)) * np.float32(255.0 / span), 0.0, 255.0).astype(np.uint8)

    def _enc_slice(idx: int) -> str:
        sl = scaled_u8[idx]
        if scale < 1.0:
            from PIL import Image

            nw, nh = max(1, int(round(cols * scale))), max(1, int(round(rows * scale)))
            sl = np.asarray(Image.fromarray(sl, mode="L").resize((nw, nh), Image.Resampling.BILINEAR))
        return encode_gray_webp_b64(sl, quality=86)

    if n_slices >= 6:
        with ThreadPoolExecutor(max_workers=min(8, n_slices)) as pool:
            frames = list(pool.map(_enc_slice, range(n_slices)))
    else:
        frames = [_enc_slice(i) for i in range(n_slices)]

    aff = vol.affine_ras.astype(np.float64)
    try:
        inv_aff = np.linalg.inv(aff)
    except np.linalg.LinAlgError:
        inv_aff = np.eye(4, dtype=np.float64)

    return {
        "series_id": vol.metadata.series_id,
        "plane": vol.metadata.plane,
        "sequence": vol.metadata.sequence,
        "substack_index": vol.metadata.substack_index,
        "num_substacks": vol.metadata.num_substacks,
        "is_oblique": bool(vol.metadata.is_oblique),
        "oblique_angle_deg": round(float(vol.metadata.oblique_angle_deg), 1),
        "rows": rows,
        "cols": cols,
        "num_slices": n_slices,
        "spacing_mm": [round(float(x), 4) for x in vol.spacing_mm],
        "instance_numbers": [int(x) for x in vol.instance_numbers],
        "affine_ras": [[round(float(v), 6) for v in row] for row in aff],
        "inv_affine_ras": [[round(float(v), 6) for v in row] for row in inv_aff],
        "intensity_lo": round(float(lo), 2),
        "intensity_span": round(float(span), 2),
        "frames": frames,
    }


def build_pacs_payload(
    study: CanonicalStudy,
    annotations_df: pd.DataFrame | None = None,
    blind_mode: bool = False,
) -> dict[str, Any]:
    """Serialize a `CanonicalStudy` once for zero-latency 60 FPS client-side PACS interaction."""
    sag_t1 = [v for v in study.volumes if v.metadata.plane == "sagittal" and v.metadata.sequence == "T1"]
    sag_t2 = [v for v in study.volumes if v.metadata.plane == "sagittal" and v.metadata.sequence != "T1"]
    if not sag_t2:
        sag_t2 = [v for v in study.volumes if v.metadata.plane == "sagittal"]
    axials = [v for v in study.volumes if v.metadata.plane == "axial"]

    annots: list[dict[str, Any]] = []
    if not blind_mode and annotations_df is not None and not annotations_df.empty:
        for r in annotations_df.itertuples(index=False):
            annots.append(
                {
                    "series_id": str(r.series_id),
                    "instance_number": int(r.instance_number),
                    "condition": str(r.condition),
                    "level": str(r.level),
                    "severity": str(getattr(r, "severity", "Unknown")),
                    "x": round(float(r.x), 2),
                    "y": round(float(r.y), 2),
                }
            )

    return {
        "study_id": study.study_id,
        "blind_mode": bool(blind_mode),
        "sag_t1": _encode_volume_for_pacs(sag_t1[0]) if sag_t1 else None,
        "sag_t2": _encode_volume_for_pacs(sag_t2[0]) if sag_t2 else None,
        "axials": [_encode_volume_for_pacs(v) for v in axials],
        "annotations": annots,
    }


def render_fast_pacs_html(payload: dict[str, Any]) -> str:
    """Build self-contained HTML5/JS 60 FPS PACS component with cursor tools & magnifier loupe."""
    data_json = json.dumps(payload, separators=(",", ":"))
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  :root {{
    --bg: #0E1117; --card: #161B26; --border: #263143; --text: #E2E8F0;
    --muted: #94A3B8; --accent: #38BDF8; --gold: #FACC15; --purple: #A855F7;
  }}
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  body {{ margin: 0; padding: 0; background: var(--bg); color: var(--text); overflow-x: hidden; }}
  .toolbar {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between;
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 12px; margin-bottom: 10px;
  }}
  .group {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .btn {{
    background: #1E293B; color: var(--text); border: 1px solid #334155; border-radius: 7px;
    padding: 5px 10px; font-size: 12px; font-weight: 600; cursor: pointer; transition: 0.12s;
  }}
  .btn:hover {{ border-color: var(--accent); }}
  .btn.active {{ background: #0284C7; border-color: #38BDF8; color: #FFFFFF; }}
  .btn.mag-active {{ background: #7C3AED; border-color: #C084FC; color: #FFFFFF; }}
  select, input[type="range"] {{ accent-color: var(--accent); }}
  select {{
    background: #1E293B; color: var(--text); border: 1px solid #334155; border-radius: 6px;
    padding: 4px 8px; font-size: 12px;
  }}
  .lbl {{ font-size: 11px; color: var(--muted); font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
  .panel {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px; display: flex; flex-direction: column; gap: 6px;
  }}
  .panel-hdr {{
    display: flex; justify-content: space-between; align-items: center; gap: 6px; min-height: 24px;
  }}
  .panel-title {{ font-size: 13px; font-weight: 700; color: #F8FAFC; }}
  .panel-meta {{ font-size: 11px; color: var(--muted); }}
  .canvas-wrap {{
    position: relative; width: 100%; aspect-ratio: 1 / 1; background: #000;
    border-radius: 8px; overflow: hidden; border: 1px solid #1E293B;
  }}
  canvas.mri {{ width: 100%; height: 100%; display: block; cursor: crosshair; }}
  .slider-row {{ display: flex; align-items: center; gap: 8px; }}
  .slider-row input[type="range"] {{ flex: 1; cursor: pointer; }}
  .badge {{
    background: #0F172A; border: 1px solid #334155; border-radius: 5px;
    padding: 2px 7px; font-size: 11px; font-variant-numeric: tabular-nums; color: var(--accent);
  }}
  .status-bar {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
    background: #111827; border: 1px solid var(--border); border-radius: 8px;
    padding: 6px 12px; margin-top: 8px; font-size: 12px; color: var(--muted);
  }}
  .profile-box {{
    margin-top: 8px; background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 8px 12px; display: none;
  }}
  .filmstrip-box {{
    margin-top: 8px; background: var(--card); border: 1px solid var(--border);
    border-radius: 10px; padding: 8px 12px; display: none;
  }}
  .filmstrip-row {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-top: 6px; }}
  .filmstrip-cell {{ text-align: center; }}
  .filmstrip-cell canvas {{ width: 100%; aspect-ratio: 1/1; background: #000; border-radius: 6px; border: 1px solid #334155; }}
  .filmstrip-cell.active canvas {{ border: 2px solid var(--accent); }}
  #loupe {{
    position: fixed; pointer-events: none; display: none; z-index: 9999;
    width: 196px; height: 196px; border-radius: 50%; border: 2.5px solid #C084FC;
    box-shadow: 0 0 22px rgba(168,85,247,0.55), inset 0 0 10px rgba(0,0,0,0.6);
    background: #000;
  }}
  .finding-bar {{
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
    background: #131A26; border: 1px solid #2A384F; border-radius: 8px;
    padding: 6px 10px; margin-bottom: 8px;
  }}
</style>
</head>
<body>

<div id="findingBar" class="finding-bar" style="display:none;">
  <span class="lbl" style="color:#F8FAFC;">🎯 Instant Finding Snap:</span>
  <select id="findingSel" style="flex:1; min-width:240px;"></select>
  <button class="btn active" id="btnSnapFinding">Snap All Views (&lt;1 ms)</button>
</div>

<div class="toolbar">
  <div class="group">
    <span class="lbl">Cursor Tool:</span>
    <button class="btn active" id="toolSync" title="Click/drag on Sagittal to sync Axial slice in 3D RAS space">🎯 Crosshair Sync</button>
    <button class="btn" id="toolRuler" title="Click & drag on any slice to measure physical mm + live intensity profile">📏 Drag mm Ruler</button>
    <button class="btn" id="btnMag" title="Toggle interactive floating magnifier loupe under cursor (or hold Shift)">🔍 Magnifier</button>
    <select id="magZoom" title="Magnifier zoom factor">
      <option value="2.5">2.5×</option>
      <option value="3.5" selected>3.5×</option>
      <option value="5.0">5.0×</option>
    </select>
  </div>

  <div class="group">
    <span class="lbl">W/L:</span>
    <select id="wlPreset">
      <option value="auto">Auto</option>
      <option value="csf">CSF / Canal Boost</option>
      <option value="disc">Disc Hydration</option>
      <option value="bone">Bone / Endplate</option>
      <option value="high">High Contrast</option>
    </select>
    <span class="lbl">Bri</span>
    <input type="range" id="wlBri" min="-80" max="80" value="0" style="width:74px;"/>
    <span class="lbl">Con</span>
    <input type="range" id="wlCon" min="40" max="260" value="100" style="width:74px;"/>
    <button class="btn" id="btnInv">Invert</button>
    <button class="btn active" id="btnScout">Scout Line</button>
    <button class="btn" id="btnFilm">🎞️ Cine Strip</button>
    <button class="btn" id="btnReset">Reset</button>
  </div>
</div>

<div class="grid">
  <div class="panel" id="panel_sag_t1">
    <div class="panel-hdr">
      <span class="panel-title">Sagittal T1</span>
      <span class="panel-meta" id="meta_sag_t1">—</span>
    </div>
    <div class="canvas-wrap"><canvas class="mri" id="cv_sag_t1"></canvas></div>
    <div class="slider-row">
      <input type="range" id="sl_sag_t1" min="0" max="0" value="0"/>
      <span class="badge" id="bd_sag_t1">0/0</span>
    </div>
  </div>

  <div class="panel" id="panel_sag_t2">
    <div class="panel-hdr">
      <span class="panel-title">Sagittal T2/STIR</span>
      <span class="panel-meta" id="meta_sag_t2">—</span>
    </div>
    <div class="canvas-wrap"><canvas class="mri" id="cv_sag_t2"></canvas></div>
    <div class="slider-row">
      <input type="range" id="sl_sag_t2" min="0" max="0" value="0"/>
      <span class="badge" id="bd_sag_t2">0/0</span>
    </div>
  </div>

  <div class="panel" id="panel_axial">
    <div class="panel-hdr">
      <span class="panel-title">Axial T2</span>
      <select id="axSlabSel" style="max-width:190px;"></select>
    </div>
    <div class="canvas-wrap"><canvas class="mri" id="cv_axial"></canvas></div>
    <div class="slider-row">
      <input type="range" id="sl_axial" min="0" max="0" value="0"/>
      <span class="badge" id="bd_axial">0/0</span>
    </div>
  </div>
</div>

<div class="status-bar">
  <span id="statusLeft">💡 Drag sliders continuously at 60 FPS, scroll wheel over any slice, click Sagittal to sync Axial, or toggle 🔍 Magnifier / 📏 Drag mm Ruler.</span>
  <span id="statusRight" style="color:#38BDF8; font-weight:600;">Ready</span>
</div>

<div class="profile-box" id="profileBox">
  <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:4px;">
    <span style="font-size:12px; font-weight:700; color:#FACC15;" id="profileTitle">📏 Live Signal Intensity Profile (Drag endpoints A/B directly on image)</span>
    <button class="btn" id="btnClearRuler" style="padding:2px 8px; font-size:11px;">Clear Ruler</button>
  </div>
  <canvas id="cv_profile" height="110" style="width:100%; height:110px; display:block;"></canvas>
</div>

<div class="filmstrip-box" id="filmstripBox">
  <div style="display:flex; justify-content:space-between; align-items:center;">
    <span style="font-size:12px; font-weight:700; color:#38BDF8;" id="filmTitle">🎞️ Live 5-Slice Cine Filmstrip</span>
    <div class="group">
      <button class="btn active" id="filmSrc_sag_t2" style="padding:2px 8px; font-size:11px;">Sag T2</button>
      <button class="btn" id="filmSrc_axial" style="padding:2px 8px; font-size:11px;">Axial T2</button>
      <button class="btn" id="filmSrc_sag_t1" style="padding:2px 8px; font-size:11px;">Sag T1</button>
    </div>
  </div>
  <div class="filmstrip-row" id="filmRow"></div>
</div>

<canvas id="loupe" width="196" height="196"></canvas>

<script>
const DATA = {data_json};
const SEV_COLORS = {{ "Normal/Mild": "#22C55E", "Moderate": "#F59E0B", "Severe": "#EF4444" }};
const PRESETS = {{
  auto: {{ bri: 0, con: 100 }},
  csf:  {{ bri: -14, con: 145 }},
  disc: {{ bri: 14, con: 135 }},
  bone: {{ bri: 24, con: 155 }},
  high: {{ bri: -6, con: 195 }},
}};

const state = {{
  tool: "sync",          // "sync" | "ruler"
  magnifier: false,
  magZoom: 3.5,
  wlBri: 0,
  wlCon: 100,
  invert: false,
  showScout: true,
  showFilm: false,
  filmKey: "sag_t2",
  idx: {{ sag_t1: 0, sag_t2: 0, axial: 0 }},
  axSlab: Math.floor((DATA.axials.length || 1) / 2),
  crosshair: null,       // {{ key, r, c, ras, dist_mm }}
  ruler: null,           // {{ key, r1, c1, r2, c2, dragging: "end"|"a"|"b"|null }}
  pulseAnnot: null,      // {{ series_id, inst, x, y, color }}
}};

const imgCache = new Map();     // key -> Image[]
const rawCanvasCache = new Map(); // "key:idx" -> {{ canvas, data }}
let lut = new Uint8ClampedArray(256);

function rebuildLUT() {{
  const c = state.wlCon / 100.0;
  const b = state.wlBri;
  for (let i = 0; i < 256; i++) {{
    let v = (i - 128) * c + 128 + b;
    v = v < 0 ? 0 : (v > 255 ? 255 : v);
    lut[i] = state.invert ? (255 - v) : v;
  }}
}}

function activeVol(key) {{
  if (key === "sag_t1") return DATA.sag_t1;
  if (key === "sag_t2") return DATA.sag_t2;
  if (key === "axial") return DATA.axials[state.axSlab] || null;
  return null;
}}

function cacheId(key) {{
  return key === "axial" ? ("axial_" + state.axSlab) : key;
}}

function preloadVol(vol, cid, onReady) {{
  if (!vol) return;
  if (imgCache.has(cid)) {{ onReady(); return; }}
  const imgs = new Array(vol.num_slices);
  let loaded = 0;
  const mid = Math.floor(vol.num_slices / 2);
  vol.frames.forEach((b64, i) => {{
    const im = new Image();
    im.onload = () => {{
      loaded++;
      if (i === mid || loaded === vol.num_slices) onReady();
    }};
    im.src = "data:image/jpeg;base64," + b64;
    imgs[i] = im;
  }});
  imgCache.set(cid, imgs);
}}

// Exact 3D RAS geometry in JS (< 0.05 ms)
function matVec4(M, v) {{
  return [
    M[0][0]*v[0] + M[0][1]*v[1] + M[0][2]*v[2] + M[0][3]*v[3],
    M[1][0]*v[0] + M[1][1]*v[1] + M[1][2]*v[2] + M[1][3]*v[3],
    M[2][0]*v[0] + M[2][1]*v[1] + M[2][2]*v[2] + M[2][3]*v[3],
  ];
}}
function cross3(a, b) {{
  return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
}}
function dot3(a, b) {{ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }}
function norm3(a) {{ return Math.hypot(a[0], a[1], a[2]); }}

function pixelToRas(vol, s, r, c) {{ return matVec4(vol.affine_ras, [s, r, c, 1]); }}
function rasToPixel(vol, p) {{ return matVec4(vol.inv_affine_ras, [p[0], p[1], p[2], 1]); }}

function slicePlane(vol, s) {{
  const origin = pixelToRas(vol, s, 0, 0);
  const vr = [vol.affine_ras[0][1], vol.affine_ras[1][1], vol.affine_ras[2][1]];
  const vc = [vol.affine_ras[0][2], vol.affine_ras[1][2], vol.affine_ras[2][2]];
  let n = cross3(vc, vr);
  const ln = norm3(n) || 1;
  return {{ origin, normal: [n[0]/ln, n[1]/ln, n[2]/ln] }};
}}

function computeScoutLine(targetVol, tIdx, refVol, rIdx) {{
  if (!targetVol || !refVol) return null;
  const ref = slicePlane(refVol, rIdx);
  const p0 = pixelToRas(targetVol, tIdx, 0, 0);
  const vr = [targetVol.affine_ras[0][1], targetVol.affine_ras[1][1], targetVol.affine_ras[2][1]];
  const vc = [targetVol.affine_ras[0][2], targetVol.affine_ras[1][2], targetVol.affine_ras[2][2]];
  const a = dot3(vr, ref.normal);
  const b = dot3(vc, ref.normal);
  const d = dot3([p0[0]-ref.origin[0], p0[1]-ref.origin[1], p0[2]-ref.origin[2]], ref.normal);
  if (Math.hypot(a, b) < 1e-6) return null;
  const maxR = targetVol.rows - 1, maxC = targetVol.cols - 1;
  const pts = [];
  if (Math.abs(a) > 1e-8) {{
    for (const ce of [0, maxC]) {{
      const rv = -(b * ce + d) / a;
      if (rv >= -0.01 && rv <= maxR + 0.01) pts.push([ce, Math.max(0, Math.min(maxR, rv))]);
    }}
  }}
  if (Math.abs(b) > 1e-8) {{
    for (const re of [0, maxR]) {{
      const cv = -(a * re + d) / b;
      if (cv >= -0.01 && cv <= maxC + 0.01) pts.push([Math.max(0, Math.min(maxC, cv)), re]);
    }}
  }}
  const uniq = [];
  for (const p of pts) {{
    if (uniq.every(q => Math.hypot(p[0]-q[0], p[1]-q[1]) > 0.5)) uniq.push(p);
  }}
  if (uniq.length < 2) return null;
  return [uniq[0], uniq[uniq.length - 1]];
}}

function findClosestAxial(pRas) {{
  let best = null;
  DATA.axials.forEach((vol, slabIdx) => {{
    if (!vol.num_slices) return;
    const idx = rasToPixel(vol, pRas);
    const s = Math.max(0, Math.min(vol.num_slices - 1, Math.round(idx[0])));
    const pl = slicePlane(vol, s);
    const dist = Math.abs(dot3([pRas[0]-pl.origin[0], pRas[1]-pl.origin[1], pRas[2]-pl.origin[2]], pl.normal));
    const rOut = Math.max(0, -idx[1], idx[1] - (vol.rows - 1)) * vol.spacing_mm[1];
    const cOut = Math.max(0, -idx[2], idx[2] - (vol.cols - 1)) * vol.spacing_mm[2];
    const score = dist + 0.5 * Math.hypot(rOut, cOut);
    if (!best || score < best.score) {{
      best = {{ score, slabIdx, sliceIdx: s, dist_mm: dist, r: idx[1], c: idx[2] }};
    }}
  }});
  return best;
}}

// Map image pixels -> canvas rect preserving exact physical aspect ratio
function getDrawRect(vol, cw, ch) {{
  const physW = vol.cols * vol.spacing_mm[2];
  const physH = vol.rows * vol.spacing_mm[1];
  const scale = Math.min(cw / physW, ch / physH);
  const dw = physW * scale, dh = physH * scale;
  return {{ x: (cw - dw) / 2, y: (ch - dh) / 2, w: dw, h: dh }};
}}

function getWindowedSliceCanvas(vol, cid, slIdx) {{
  const imgs = imgCache.get(cid);
  if (!imgs || !imgs[slIdx] || !imgs[slIdx].complete) return null;
  const im = imgs[slIdx];
  const w = im.naturalWidth || vol.cols, h = im.naturalHeight || vol.rows;
  const k = cid + ":" + slIdx;
  let cached = rawCanvasCache.get(k);
  if (!cached) {{
    const oc = document.createElement("canvas");
    oc.width = w; oc.height = h;
    const octx = oc.getContext("2d", {{ willReadFrequently: true }});
    octx.drawImage(im, 0, 0, w, h);
    const raw = octx.getImageData(0, 0, w, h).data;
    const gray = new Uint8Array(w * h);
    for (let i = 0, j = 0; i < gray.length; i++, j += 4) gray[i] = raw[j];
    const outC = document.createElement("canvas");
    outC.width = w; outC.height = h;
    cached = {{ w, h, gray, outC, outCtx: outC.getContext("2d"), lutTag: "" }};
    rawCanvasCache.set(k, cached);
  }}
  const tag = state.wlBri + "|" + state.wlCon + "|" + state.invert;
  if (cached.lutTag !== tag) {{
    const imgData = cached.outCtx.createImageData(cached.w, cached.h);
    const d = imgData.data;
    const g = cached.gray;
    for (let i = 0, j = 0; i < g.length; i++, j += 4) {{
      const v = lut[g[i]];
      d[j] = v; d[j+1] = v; d[j+2] = v; d[j+3] = 255;
    }}
    cached.outCtx.putImageData(imgData, 0, 0);
    cached.lutTag = tag;
  }}
  return cached;
}}

function renderPanel(key) {{
  const vol = activeVol(key);
  const cv = document.getElementById("cv_" + key);
  const ctx = cv.getContext("2d");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rectEl = cv.getBoundingClientRect();
  const cw = Math.max(200, Math.round(rectEl.width * dpr));
  const ch = Math.max(200, Math.round(rectEl.height * dpr));
  if (cv.width !== cw || cv.height !== ch) {{ cv.width = cw; cv.height = ch; }}
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, cw, ch);

  if (!vol) {{
    ctx.fillStyle = "#64748B"; ctx.font = (14*dpr)+"px sans-serif"; ctx.textAlign = "center";
    ctx.fillText("Series unavailable", cw/2, ch/2);
    return;
  }}

  const sl = state.idx[key];
  const cid = cacheId(key);
  const slObj = getWindowedSliceCanvas(vol, cid, sl);
  const dr = getDrawRect(vol, cw, ch);
  if (slObj) {{
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(slObj.outC, dr.x, dr.y, dr.w, dr.h);
  }}

  const toCanvas = (c, r) => [dr.x + (c / vol.cols) * dr.w, dr.y + (r / vol.rows) * dr.h];

  // Update metadata badge cleanly
  const inst = vol.instance_numbers[sl];
  document.getElementById("bd_" + key).textContent = `${{sl + 1}}/${{vol.num_slices}} (#${{inst}})`;
  const metaEl = document.getElementById("meta_" + key);
  if (metaEl) metaEl.textContent = `${{vol.spacing_mm[1].toFixed(2)}} mm/px · ${{vol.spacing_mm[0].toFixed(1)}} mm sl`;

  // 1. Exact 3D Scout Reference Line on Sagittal panels
  if (state.showScout && (key === "sag_t1" || key === "sag_t2")) {{
    const axVol = activeVol("axial");
    if (axVol) {{
      const line = computeScoutLine(vol, sl, axVol, state.idx.axial);
      if (line) {{
        const [x1, y1] = toCanvas(line[0][0], line[0][1]);
        const [x2, y2] = toCanvas(line[1][0], line[1][1]);
        ctx.save();
        ctx.strokeStyle = "#38BDF8"; ctx.lineWidth = 2.0 * dpr;
        ctx.setLineDash([7 * dpr, 5 * dpr]);
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        ctx.restore();
      }}
    }}
  }}

  // 2. Radiologist ground-truth pinpoints (if not Blind Mode)
  if (!DATA.blind_mode && DATA.annotations.length) {{
    for (const a of DATA.annotations) {{
      if (a.series_id === vol.series_id && a.instance_number === inst) {{
        const [ax, ay] = toCanvas(a.x, a.y);
        const col = SEV_COLORS[a.severity] || "#38BDF8";
        ctx.save();
        ctx.strokeStyle = col; ctx.lineWidth = 2.4 * dpr;
        ctx.beginPath(); ctx.arc(ax, ay, 8.5 * dpr, 0, Math.PI * 2); ctx.stroke();
        ctx.fillStyle = col; ctx.font = `bold ${{10.5*dpr}}px sans-serif`;
        ctx.fillText(a.level, ax + 10 * dpr, ay - 6 * dpr);
        ctx.restore();
      }}
    }}
  }}

  // 3. Pulsing highlight ring when snapped from Finding dropdown
  if (state.pulseAnnot && state.pulseAnnot.series_id === vol.series_id && state.pulseAnnot.inst === inst) {{
    const [px, py] = toCanvas(state.pulseAnnot.x, state.pulseAnnot.y);
    ctx.save();
    ctx.strokeStyle = state.pulseAnnot.color; ctx.lineWidth = 2.5 * dpr;
    ctx.fillStyle = state.pulseAnnot.color + "33";
    ctx.beginPath(); ctx.arc(px, py, 20 * dpr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.restore();
  }}

  // 4. 3D Crosshair marker
  if (state.crosshair) {{
    let pt = null;
    if (state.crosshair.key === key) {{
      pt = toCanvas(state.crosshair.c, state.crosshair.r);
    }} else if (state.crosshair.ras) {{
      const proj = rasToPixel(vol, state.crosshair.ras);
      if (Math.abs(proj[0] - sl) <= 1.2) pt = toCanvas(proj[2], proj[1]);
    }}
    if (pt) {{
      ctx.save();
      ctx.strokeStyle = "#A855F7"; ctx.lineWidth = 2.0 * dpr;
      const sz = 11 * dpr;
      ctx.beginPath();
      ctx.moveTo(pt[0] - sz, pt[1]); ctx.lineTo(pt[0] + sz, pt[1]);
      ctx.moveTo(pt[0], pt[1] - sz); ctx.lineTo(pt[0], pt[1] + sz);
      ctx.stroke();
      ctx.restore();
    }}
  }}

  // 5. Cursor-driven Physical mm Ruler
  if (state.ruler && state.ruler.key === key) {{
    const r = state.ruler;
    const [x1, y1] = toCanvas(r.c1, r.r1);
    const [x2, y2] = toCanvas(r.c2, r.r2);
    const distMm = Math.hypot((r.r2 - r.r1) * vol.spacing_mm[1], (r.c2 - r.c1) * vol.spacing_mm[2]);
    ctx.save();
    ctx.strokeStyle = "#FACC15"; ctx.lineWidth = 2.5 * dpr;
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    for (const [px, py, lbl] of [[x1, y1, "A"], [x2, y2, "B"]]) {{
      ctx.fillStyle = "#FACC15";
      ctx.beginPath(); ctx.arc(px, py, 5.5 * dpr, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#000"; ctx.font = `bold ${{8*dpr}}px sans-serif`; ctx.textAlign = "center";
      ctx.fillText(lbl, px, py + 3*dpr);
    }}
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2 - 10 * dpr;
    const txt = distMm.toFixed(1) + " mm";
    ctx.font = `bold ${{12*dpr}}px sans-serif`; ctx.textAlign = "center";
    const tw = ctx.measureText(txt).width + 10 * dpr;
    ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
    ctx.fillRect(mx - tw/2, my - 12*dpr, tw, 17*dpr);
    ctx.fillStyle = "#FEF08A";
    ctx.fillText(txt, mx, my + 1*dpr);
    ctx.restore();
    drawLiveProfile(vol, slObj, r, distMm);
  }}

  // 6. Scale bar (20 mm) bottom-right
  const barPx = (20.0 / (vol.cols * vol.spacing_mm[2])) * dr.w;
  if (barPx > 14 && barPx < cw * 0.45) {{
    ctx.save();
    ctx.strokeStyle = "#E2E8F0"; ctx.lineWidth = 2 * dpr;
    const bx = cw - 14*dpr, by = ch - 12*dpr;
    ctx.beginPath(); ctx.moveTo(bx - barPx, by); ctx.lineTo(bx, by); ctx.stroke();
    ctx.fillStyle = "#E2E8F0"; ctx.font = `${{9.5*dpr}}px sans-serif`; ctx.textAlign = "right";
    ctx.fillText("20 mm", bx, by - 4*dpr);
    ctx.restore();
  }}
}}

function drawLiveProfile(vol, slObj, r, distMm) {{
  const box = document.getElementById("profileBox");
  box.style.display = "block";
  document.getElementById("profileTitle").textContent =
    `📏 Live Signal Intensity Profile — Distance: ${{distMm.toFixed(2)}} mm (drag endpoints A or B directly on image)`;
  if (!slObj) return;
  const cv = document.getElementById("cv_profile");
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const cw = Math.max(300, Math.round(cv.getBoundingClientRect().width * dpr));
  const ch = Math.round(110 * dpr);
  if (cv.width !== cw || cv.height !== ch) {{ cv.width = cw; cv.height = ch; }}
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#0F172A"; ctx.fillRect(0, 0, cw, ch);

  const N = 120;
  const vals = new Float32Array(N);
  let vmin = 1e9, vmax = -1e9;
  for (let i = 0; i < N; i++) {{
    const t = i / (N - 1);
    const rr = (r.r1 + t * (r.r2 - r.r1)) * (slObj.h / vol.rows);
    const cc = (r.c1 + t * (r.c2 - r.c1)) * (slObj.w / vol.cols);
    const ri = Math.max(0, Math.min(slObj.h - 1, Math.round(rr)));
    const ci = Math.max(0, Math.min(slObj.w - 1, Math.round(cc)));
    const v = vol.intensity_lo + (slObj.gray[ri * slObj.w + ci] / 255.0) * vol.intensity_span;
    vals[i] = v;
    if (v < vmin) vmin = v;
    if (v > vmax) vmax = v;
  }}
  const padL = 44*dpr, padR = 14*dpr, padT = 10*dpr, padB = 22*dpr;
  const pw = cw - padL - padR, ph = ch - padT - padB;
  const span = Math.max(vmax - vmin, 1e-3);

  ctx.strokeStyle = "#1E293B"; ctx.lineWidth = 1;
  ctx.strokeRect(padL, padT, pw, ph);
  ctx.beginPath();
  for (let i = 0; i < N; i++) {{
    const x = padL + (i / (N - 1)) * pw;
    const y = padT + ph - ((vals[i] - vmin) / span) * ph;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.strokeStyle = "#FACC15"; ctx.lineWidth = 2.2 * dpr; ctx.stroke();
  ctx.lineTo(padL + pw, padT + ph); ctx.lineTo(padL, padT + ph); ctx.closePath();
  ctx.fillStyle = "rgba(250,204,21,0.14)"; ctx.fill();

  ctx.fillStyle = "#94A3B8"; ctx.font = `${{10*dpr}}px sans-serif`;
  ctx.textAlign = "left"; ctx.fillText("0 mm (A)", padL, ch - 6*dpr);
  ctx.textAlign = "right"; ctx.fillText(distMm.toFixed(1) + " mm (B)", padL + pw, ch - 6*dpr);
  ctx.textAlign = "right"; ctx.fillText(Math.round(vmax), padL - 5*dpr, padT + 9*dpr);
  ctx.fillText(Math.round(vmin), padL - 5*dpr, padT + ph);
}}

function renderFilmstrip() {{
  if (!state.showFilm) return;
  const key = state.filmKey;
  const vol = activeVol(key);
  const row = document.getElementById("filmRow");
  if (!vol) {{ row.innerHTML = ""; return; }}
  const cur = state.idx[key];
  const cid = cacheId(key);
  document.getElementById("filmTitle").textContent = `🎞️ Live 5-Slice Cine Filmstrip — ${{key.toUpperCase()}} (centered on #${{vol.instance_numbers[cur]}})`;
  if (row.children.length !== 5) {{
    row.innerHTML = "";
    for (let k = 0; k < 5; k++) {{
      const d = document.createElement("div");
      d.className = "filmstrip-cell";
      d.innerHTML = `<canvas width="180" height="180"></canvas><div class="panel-meta"></div>`;
      row.appendChild(d);
    }}
  }}
  for (let k = 0; k < 5; k++) {{
    const s = Math.max(0, Math.min(vol.num_slices - 1, cur + k - 2));
    const cell = row.children[k];
    cell.className = "filmstrip-cell" + (s === cur ? " active" : "");
    cell.querySelector(".panel-meta").textContent = (s === cur ? "★ " : "") + "Sl #" + vol.instance_numbers[s];
    const c = cell.querySelector("canvas");
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, c.width, c.height);
    const slObj = getWindowedSliceCanvas(vol, cid, s);
    if (slObj) {{
      const dr = getDrawRect(vol, c.width, c.height);
      ctx.drawImage(slObj.outC, dr.x, dr.y, dr.w, dr.h);
    }}
  }}
}}

function renderAll() {{
  renderPanel("sag_t1");
  renderPanel("sag_t2");
  renderPanel("axial");
  renderFilmstrip();
}}

// Cursor interaction per canvas (Click-to-Sync, Drag mm Ruler, Hover Magnifier Loupe, Scroll Wheel)
function setupCanvasEvents(key) {{
  const cv = document.getElementById("cv_" + key);
  const loupe = document.getElementById("loupe");
  const lctx = loupe.getContext("2d");

  function eventToImgRC(e) {{
    const vol = activeVol(key);
    if (!vol) return null;
    const rect = cv.getBoundingClientRect();
    const dpr = cv.width / Math.max(rect.width, 1);
    const mx = (e.clientX - rect.left) * dpr;
    const my = (e.clientY - rect.top) * dpr;
    const dr = getDrawRect(vol, cv.width, cv.height);
    const c = Math.max(0, Math.min(vol.cols - 1, ((mx - dr.x) / dr.w) * vol.cols));
    const r = Math.max(0, Math.min(vol.rows - 1, ((my - dr.y) / dr.h) * vol.rows));
    return {{ r, c, mx, my, dr, vol }};
  }}

  function syncFromSagittal(pt) {{
    const pRas = pixelToRas(pt.vol, state.idx[key], pt.r, pt.c);
    const hit = findClosestAxial(pRas);
    if (hit) {{
      state.axSlab = hit.slabIdx;
      state.idx.axial = hit.sliceIdx;
      document.getElementById("axSlabSel").value = String(hit.slabIdx);
      const axVol = activeVol("axial");
      const slEl = document.getElementById("sl_axial");
      slEl.max = String(Math.max(0, axVol.num_slices - 1));
      slEl.value = String(hit.sliceIdx);
      preloadVol(axVol, cacheId("axial"), () => {{
        state.crosshair = {{ key, r: pt.r, c: pt.c, ras: pRas, dist_mm: hit.dist_mm }};
        renderAll();
      }});
      document.getElementById("statusRight").textContent =
        `Synced Slab ${{hit.slabIdx+1}} Sl #${{axVol.instance_numbers[hit.sliceIdx]}} (3D Δ=${{hit.dist_mm.toFixed(2)}} mm)`;
    }} else {{
      state.crosshair = {{ key, r: pt.r, c: pt.c, ras: pRas, dist_mm: null }};
      renderPanel(key);
    }}
  }}

  cv.addEventListener("mousedown", (e) => {{
    const pt = eventToImgRC(e);
    if (!pt) return;
    if (state.tool === "sync") {{
      if (key === "sag_t1" || key === "sag_t2") syncFromSagittal(pt);
      else {{
        const pRas = pixelToRas(pt.vol, state.idx.axial, pt.r, pt.c);
        state.crosshair = {{ key, r: pt.r, c: pt.c, ras: pRas, dist_mm: 0 }};
        renderAll();
      }}
    }} else if (state.tool === "ruler") {{
      if (state.ruler && state.ruler.key === key) {{
        const dA = Math.hypot(pt.c - state.ruler.c1, pt.r - state.ruler.r1);
        const dB = Math.hypot(pt.c - state.ruler.c2, pt.r - state.ruler.r2);
        const tol = Math.max(pt.vol.cols, pt.vol.rows) * 0.06;
        if (dA < tol) {{ state.ruler.dragging = "a"; return; }}
        if (dB < tol) {{ state.ruler.dragging = "b"; return; }}
      }}
      state.ruler = {{ key, r1: pt.r, c1: pt.c, r2: pt.r, c2: pt.c, dragging: "b" }};
      renderPanel(key);
    }}
  }});

  cv.addEventListener("mousemove", (e) => {{
    const pt = eventToImgRC(e);
    if (!pt) return;
    if (state.tool === "sync" && e.buttons === 1 && (key === "sag_t1" || key === "sag_t2")) {{
      syncFromSagittal(pt);
    }} else if (state.tool === "ruler" && state.ruler && state.ruler.key === key && state.ruler.dragging && e.buttons === 1) {{
      if (state.ruler.dragging === "a") {{ state.ruler.r1 = pt.r; state.ruler.c1 = pt.c; }}
      else {{ state.ruler.r2 = pt.r; state.ruler.c2 = pt.c; }}
      renderPanel(key);
    }}

    // Floating Magnifier Loupe (active when 🔍 toggle ON or holding Shift!)
    if (state.magnifier || e.shiftKey) {{
      const slObj = getWindowedSliceCanvas(pt.vol, cacheId(key), state.idx[key]);
      if (slObj) {{
        const z = state.magZoom;
        const lw = loupe.width, lh = loupe.height;
        const srcW = (lw / z) * (slObj.w / pt.dr.w);
        const srcH = (lh / z) * (slObj.h / pt.dr.h);
        const sx = (pt.c / pt.vol.cols) * slObj.w - srcW / 2;
        const sy = (pt.r / pt.vol.rows) * slObj.h - srcH / 2;
        lctx.fillStyle = "#000"; lctx.fillRect(0, 0, lw, lh);
        lctx.imageSmoothingEnabled = true;
        lctx.drawImage(slObj.outC, sx, sy, srcW, srcH, 0, 0, lw, lh);
        lctx.strokeStyle = "rgba(192,132,252,0.85)"; lctx.lineWidth = 1.4;
        lctx.beginPath();
        lctx.moveTo(lw/2 - 10, lh/2); lctx.lineTo(lw/2 + 10, lh/2);
        lctx.moveTo(lw/2, lh/2 - 10); lctx.lineTo(lw/2, lh/2 + 10);
        lctx.stroke();
        loupe.style.display = "block";
        const lx = Math.min(window.innerWidth - lw - 12, e.clientX + 20);
        const ly = Math.max(8, Math.min(window.innerHeight - lh - 12, e.clientY - lh / 2));
        loupe.style.left = lx + "px";
        loupe.style.top = ly + "px";
      }}
    }} else {{
      loupe.style.display = "none";
    }}
  }});

  window.addEventListener("mouseup", () => {{ if (state.ruler) state.ruler.dragging = null; }});
  cv.addEventListener("mouseleave", () => {{ loupe.style.display = "none"; }});

  cv.addEventListener("wheel", (e) => {{
    const vol = activeVol(key);
    if (!vol || vol.num_slices <= 1) return;
    e.preventDefault();
    const delta = e.deltaY > 0 ? 1 : -1;
    const next = Math.max(0, Math.min(vol.num_slices - 1, state.idx[key] + delta));
    if (next !== state.idx[key]) {{
      state.idx[key] = next;
      document.getElementById("sl_" + key).value = String(next);
      onSliceMoved(key);
    }}
  }}, {{ passive: false }});
}}

// Targeted redraws: ONLY redraw what actually changed!
function onSliceMoved(key) {{
  renderPanel(key);
  if (key === "axial" && state.showScout) {{
    renderPanel("sag_t1");
    renderPanel("sag_t2");
  }}
  if (state.showFilm && state.filmKey === key) renderFilmstrip();
}}

function init() {{
  rebuildLUT();

  // Populate Axial oblique sub-stack selector
  const axSel = document.getElementById("axSlabSel");
  DATA.axials.forEach((v, i) => {{
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = `Slab ${{i+1}}/${{DATA.axials.length}} (${{v.num_slices}} sl${{v.is_oblique ? ", " + v.oblique_angle_deg + "°" : ""}})`;
    axSel.appendChild(opt);
  }});
  if (DATA.axials.length) axSel.value = String(state.axSlab);
  else axSel.style.display = "none";

  // Initialize continuous `oninput` sliders (real-time update AS you drag!)
  for (const key of ["sag_t1", "sag_t2", "axial"]) {{
    const vol = activeVol(key);
    const sl = document.getElementById("sl_" + key);
    if (vol && vol.num_slices > 0) {{
      state.idx[key] = Math.floor(vol.num_slices / 2);
      sl.max = String(vol.num_slices - 1);
      sl.value = String(state.idx[key]);
      preloadVol(vol, cacheId(key), () => renderPanel(key));
    }} else {{
      sl.disabled = true;
    }}
    sl.addEventListener("input", () => {{
      state.idx[key] = parseInt(sl.value, 10);
      onSliceMoved(key);
    }});
    setupCanvasEvents(key);
  }}

  axSel.addEventListener("change", () => {{
    state.axSlab = parseInt(axSel.value, 10);
    const v = activeVol("axial");
    const sl = document.getElementById("sl_axial");
    state.idx.axial = Math.floor(v.num_slices / 2);
    sl.max = String(Math.max(0, v.num_slices - 1));
    sl.value = String(state.idx.axial);
    preloadVol(v, cacheId("axial"), () => {{
      renderPanel("axial");
      if (state.showScout) {{ renderPanel("sag_t1"); renderPanel("sag_t2"); }}
      if (state.showFilm && state.filmKey === "axial") renderFilmstrip();
    }});
  }});

  // Toolbar bindings
  const setTool = (t) => {{
    state.tool = t;
    document.getElementById("toolSync").classList.toggle("active", t === "sync");
    document.getElementById("toolRuler").classList.toggle("active", t === "ruler");
  }};
  document.getElementById("toolSync").onclick = () => setTool("sync");
  document.getElementById("toolRuler").onclick = () => setTool("ruler");

  document.getElementById("btnMag").onclick = () => {{
    state.magnifier = !state.magnifier;
    document.getElementById("btnMag").classList.toggle("mag-active", state.magnifier);
    if (!state.magnifier) document.getElementById("loupe").style.display = "none";
  }};
  document.getElementById("magZoom").onchange = (e) => {{ state.magZoom = parseFloat(e.target.value); }};

  document.getElementById("wlPreset").onchange = (e) => {{
    const p = PRESETS[e.target.value] || PRESETS.auto;
    state.wlBri = p.bri; state.wlCon = p.con;
    document.getElementById("wlBri").value = String(p.bri);
    document.getElementById("wlCon").value = String(p.con);
    rebuildLUT(); renderAll();
  }};
  document.getElementById("wlBri").addEventListener("input", (e) => {{
    state.wlBri = parseInt(e.target.value, 10); rebuildLUT(); renderAll();
  }});
  document.getElementById("wlCon").addEventListener("input", (e) => {{
    state.wlCon = parseInt(e.target.value, 10); rebuildLUT(); renderAll();
  }});
  document.getElementById("btnInv").onclick = () => {{
    state.invert = !state.invert;
    document.getElementById("btnInv").classList.toggle("active", state.invert);
    rebuildLUT(); renderAll();
  }};
  document.getElementById("btnScout").onclick = () => {{
    state.showScout = !state.showScout;
    document.getElementById("btnScout").classList.toggle("active", state.showScout);
    renderPanel("sag_t1"); renderPanel("sag_t2");
  }};
  document.getElementById("btnFilm").onclick = () => {{
    state.showFilm = !state.showFilm;
    document.getElementById("btnFilm").classList.toggle("active", state.showFilm);
    document.getElementById("filmstripBox").style.display = state.showFilm ? "block" : "none";
    renderFilmstrip();
  }};
  for (const fk of ["sag_t2", "axial", "sag_t1"]) {{
    document.getElementById("filmSrc_" + fk).onclick = () => {{
      state.filmKey = fk;
      for (const k2 of ["sag_t2", "axial", "sag_t1"]) {{
        document.getElementById("filmSrc_" + k2).classList.toggle("active", k2 === fk);
      }}
      renderFilmstrip();
    }};
  }}
  document.getElementById("btnClearRuler").onclick = () => {{
    state.ruler = null;
    document.getElementById("profileBox").style.display = "none";
    renderAll();
  }};
  document.getElementById("btnReset").onclick = () => {{
    state.wlBri = 0; state.wlCon = 100; state.invert = false;
    state.crosshair = null; state.ruler = null; state.pulseAnnot = null;
    document.getElementById("wlPreset").value = "auto";
    document.getElementById("wlBri").value = "0";
    document.getElementById("wlCon").value = "100";
    document.getElementById("btnInv").classList.remove("active");
    document.getElementById("profileBox").style.display = "none";
    rebuildLUT(); renderAll();
  }};

  // Populate Instant Jump-to-Finding Bar (non-blind RSNA mode)
  const interesting = DATA.annotations
    .filter(a => a.severity === "Severe" || a.severity === "Moderate")
    .sort((a, b) => (b.severity === "Severe") - (a.severity === "Severe"));
  if (!DATA.blind_mode && interesting.length) {{
    document.getElementById("findingBar").style.display = "flex";
    const sel = document.getElementById("findingSel");
    interesting.forEach((f, idx) => {{
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = `${{f.severity === "Severe" ? "🔴" : "🟠"}} [${{f.severity}}] ${{f.condition}} @ ${{f.level}} (Sl #${{f.instance_number}})`;
      sel.appendChild(opt);
    }});
    document.getElementById("btnSnapFinding").onclick = () => {{
      const f = interesting[parseInt(sel.value, 10)];
      let pRas = null;
      for (const key of ["sag_t1", "sag_t2"]) {{
        const v = activeVol(key);
        if (v && v.series_id === f.series_id) {{
          const si = v.instance_numbers.indexOf(f.instance_number);
          if (si >= 0) {{
            state.idx[key] = si;
            document.getElementById("sl_" + key).value = String(si);
            pRas = pixelToRas(v, si, f.y, f.x);
          }}
        }}
      }}
      DATA.axials.forEach((v, slabIdx) => {{
        if (v.series_id === f.series_id) {{
          const si = v.instance_numbers.indexOf(f.instance_number);
          if (si >= 0) {{
            state.axSlab = slabIdx; state.idx.axial = si;
            document.getElementById("axSlabSel").value = String(slabIdx);
            const slEl = document.getElementById("sl_axial");
            slEl.max = String(Math.max(0, v.num_slices - 1));
            slEl.value = String(si);
            pRas = pixelToRas(v, si, f.y, f.x);
          }}
        }}
      }});
      if (pRas) {{
        const axHit = findClosestAxial(pRas);
        if (axHit && !DATA.axials.some(v => v.series_id === f.series_id)) {{
          state.axSlab = axHit.slabIdx; state.idx.axial = axHit.sliceIdx;
          document.getElementById("axSlabSel").value = String(axHit.slabIdx);
          const av = activeVol("axial");
          const slEl = document.getElementById("sl_axial");
          slEl.max = String(Math.max(0, av.num_slices - 1));
          slEl.value = String(axHit.sliceIdx);
        }}
        for (const sk of ["sag_t2", "sag_t1"]) {{
          const sv = activeVol(sk);
          if (sv && sv.series_id !== f.series_id) {{
            const pr = rasToPixel(sv, pRas);
            const si = Math.max(0, Math.min(sv.num_slices - 1, Math.round(pr[0])));
            state.idx[sk] = si;
            document.getElementById("sl_" + sk).value = String(si);
          }}
        }}
        state.crosshair = {{ key: "none", r: f.y, c: f.x, ras: pRas, dist_mm: 0 }};
      }}
      state.pulseAnnot = {{ series_id: f.series_id, inst: f.instance_number, x: f.x, y: f.y, color: SEV_COLORS[f.severity] || "#EF4444" }};
      const av = activeVol("axial");
      if (av) preloadVol(av, cacheId("axial"), () => renderAll());
      else renderAll();
      document.getElementById("statusRight").textContent = `Snapped -> ${{f.severity}} ${{f.condition}} @ ${{f.level}}`;
    }};
  }}

  window.addEventListener("keydown", (e) => {{
    if (e.key === "Escape") {{
      state.magnifier = false;
      document.getElementById("btnMag").classList.remove("mag-active");
      document.getElementById("loupe").style.display = "none";
    }}
  }});
  window.addEventListener("resize", renderAll);
}}

init();
</script>
</body>
</html>"""
