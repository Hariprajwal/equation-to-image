"""
EQIMG Interactive Math-Image Engine Studio (Zero-Dependency HTTP Server)
=======================================================================
Game-engine-style interactive environment for:
  - Pasting ANY mathematical equation (from ChatGPT, Yeganeh, or EQIMG) -> real-time
    rendering with interactive zoom & pan, palette selection, and 1x/2x/4x export.
  - Uploading ANY painting/image -> breaking it down into a Macro Equation + Detail
    Equation + GLSL shader with layer inspection (Original / Macro Math / Full Recon).

Run:
    python engine/studio_server.py --port 8765 --open-browser
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "engine"))
import eqimg_engine  # noqa: E402


PRESET_EQUATIONS = {
    "yeganeh_harmonic": """# Yeganeh-Style Harmonic Horizon (Pure Closed-Form RGB + Smooth Clamp)
r = sqrt(x^2 + y^2) + 1e-9
theta = atan2(y, x)
u = x + 0.22*sin(4*y + 1.5*cos(3*x))
v = y + 0.22*cos(4*x - 1.5*sin(3*y))
wave = sin(9*r - 5*theta + 2.2*sin(6*u*v))
halo = exp(-3.2*(r - 0.52)^2)
horizon = exp(-5.5*(y + 0.18 - 0.12*sin(5*x))^2)
H0 = 0.08 + 0.55*halo*(0.5 + 0.5*cos(3*theta + 4*r)) + 0.42*horizon + 0.16*wave*exp(-1.5*r)
H1 = 0.10 + 0.36*halo*(0.5 + 0.5*sin(5*theta - 6*r)) + 0.28*horizon + 0.24*exp(-2.2*(u^2 + v^2))*(0.5 + 0.5*wave)
H2 = 0.22 + 0.48*exp(-1.8*r^2)*(0.5 - 0.5*wave) + 0.25*(0.5 + 0.5*cos(7*u - 5*v))
R = yclamp(H0)
G = yclamp(H1)
B = yclamp(H2)""",
    "yeganeh_bird": """# Hamid Naderi Yeganeh — "A Bird in Flight" (500 Parametric Line Segments)
i = 1..500
x1 = 1.5 * sin(2*pi*i/500 + pi/3)^7
y1 = 0.25 * cos(6*pi*i/500)^2
x2 = 0.2 * sin(6*pi*i/500 + pi/5)
y2 = -(2/3) * sin(2*pi*i/500 - pi/3)^2""",
    "chatgpt_heart": """# Implicit Curve (like ChatGPT math art!) — Glowing Heart Contour
(x^2 + (1.2*y - 0.5*sqrt(abs(x)))^2 - 0.45)^2 = 0.002""",
    "chatgpt_wave": """# Single Scalar Equation (Auto-colored via Inigo Quilez Cosine Palette)
sin(12*sqrt(x^2 + y^2) - 4*atan2(y, x)) * exp(-0.8*(x^2 + y^2)) + 0.35*cos(8*x)*sin(8*y)""",
    "mandelbrot": """# Mandelbrot Set Fractal (try scrolling mouse wheel on the canvas to zoom!)
mandelbrot(x*1.5 - 0.5, y*1.5, 90)""",
}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EQIMG Engine — Painting ↔ Math Equation</title>
<style>
  :root {
    --bg: #080c16; --panel: #101726; --panel2: #151e32; --border: #253352;
    --text: #edf2ff; --muted: #8fa0c2; --accent: #34d399; --blue: #60a5fa;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 14px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #0c1220; }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.3px; }
  .badge { font-size: 12px; color: var(--accent); background: rgba(52,211,153,0.1); border: 1px solid rgba(52,211,153,0.3); padding: 4px 10px; border-radius: 999px; }
  main { max-width: 1380px; margin: 18px auto; padding: 0 18px; display: grid; grid-template-columns: 1.05fr 1fr; gap: 18px; }
  @media (max-width: 1020px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 14px; padding: 18px; display: flex; flex-direction: column; gap: 12px; }
  .card h2 { margin: 0; font-size: 16px; color: var(--blue); display: flex; justify-content: space-between; align-items: center; }
  label { font-size: 12px; color: var(--muted); display: block; margin-bottom: 4px; }
  select, input[type="number"], input[type="file"], textarea {
    width: 100%; background: #090e1a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 13px;
  }
  textarea { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; min-height: 190px; resize: vertical; line-height: 1.45; }
  .grid3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  .btn-row { display: flex; gap: 8px; flex-wrap: wrap; }
  button {
    background: linear-gradient(135deg, #2563eb, #10b981); color: #fff; border: none;
    border-radius: 8px; padding: 9px 14px; font-weight: 600; font-size: 13px; cursor: pointer;
  }
  button.sec { background: var(--panel2); border: 1px solid var(--border); color: var(--text); font-weight: 500; }
  button:disabled { opacity: 0.5; cursor: wait; }
  .viewport {
    position: relative; background: #050810; border: 1px solid var(--border); border-radius: 10px;
    min-height: 320px; display: flex; align-items: center; justify-content: center; overflow: hidden; cursor: grab;
  }
  .viewport:active { cursor: grabbing; }
  .viewport img { max-width: 100%; max-height: 400px; display: block; user-select: none; -webkit-user-drag: none; }
  .hud { position: absolute; bottom: 8px; left: 8px; background: rgba(8,12,22,0.82); padding: 4px 8px; border-radius: 6px; font-size: 11px; font-family: monospace; color: var(--accent); pointer-events: none; }
  .stats { font-family: ui-monospace, monospace; font-size: 12px; background: #090e1a; border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; white-space: pre-wrap; color: var(--accent); max-height: 160px; overflow: auto; }
  .tabs { display: flex; gap: 6px; }
  .tab { padding: 5px 10px; border-radius: 6px; font-size: 12px; background: #090e1a; border: 1px solid var(--border); color: var(--muted); cursor: pointer; }
  .tab.active { color: #fff; border-color: var(--blue); background: rgba(96,165,250,0.16); }
</style>
</head>
<body>
<header>
  <h1>EQIMG Engine &mdash; Bidirectional Painting &harr; Equation Studio</h1>
  <span class="badge">Universal Parser: ChatGPT Formulas &bull; Yeganeh &bull; Implicit Curves &bull; Neuro-Symbolic Codec</span>
</header>
<main>
  <!-- LEFT: EQUATION -> IMAGE INTERACTIVE ENGINE -->
  <section class="card">
    <h2>
      <span>Equation &rarr; Image Engine (Live Viewport)</span>
      <div class="btn-row">
        <button class="sec" onclick="resetZoom()">Reset View</button>
      </div>
    </h2>
    <div class="grid2">
      <div>
        <label>Try Any Math Formula / Preset (or paste your own from ChatGPT!)</label>
        <select id="eqPreset" onchange="applyPresetEq()">
          <option value="yeganeh_harmonic">Yeganeh Harmonic Dusk (RGB + yclamp)</option>
          <option value="yeganeh_bird">Yeganeh "A Bird in Flight" (500 Segments)</option>
          <option value="chatgpt_heart">ChatGPT Implicit Curve (Glowing Heart)</option>
          <option value="chatgpt_wave">ChatGPT Scalar Wave (Quilez Cosine Palette)</option>
          <option value="mandelbrot">Mandelbrot Set (Scroll to Zoom!)</option>
        </select>
      </div>
      <div>
        <label>Scalar Palette (for single-formula inputs)</label>
        <select id="paletteSelect" onchange="renderFromEquation()">
          <option value="cosine_iq" selected>Inigo Quilez Cosine</option>
          <option value="inferno">Inferno Glow</option>
          <option value="grayscale">Grayscale</option>
        </select>
      </div>
    </div>
    <div>
      <label>Paste ANY Equation Here (R/G/B, scalar f(x,y), implicit curve LHS=RHS, or parametric i=1..500 / t=0..2*pi)</label>
      <textarea id="eqBox" spellcheck="false"></textarea>
    </div>
    <div class="grid3">
      <div>
        <label>Width (px)</label>
        <input type="number" id="decW" value="512" min="64" max="2048" step="64" />
      </div>
      <div>
        <label>Height (px)</label>
        <input type="number" id="decH" value="512" min="64" max="2048" step="64" />
      </div>
      <div style="display:flex;align-items:flex-end;">
        <button id="renderBtn" style="width:100%;" onclick="renderFromEquation()">Render Equation</button>
      </div>
    </div>
    <div class="btn-row">
      <button class="sec" onclick="renderAt(256,256)">256px</button>
      <button class="sec" onclick="renderAt(512,512)">512px (2&times;)</button>
      <button class="sec" onclick="renderAt(1024,1024)">1024px (4&times;)</button>
      <button class="sec" onclick="copyEq()">Copy Equation</button>
      <button class="sec" onclick="downloadEq()">Download .eqimg.txt</button>
      <button class="sec" onclick="downloadImg()">Save Image PNG</button>
    </div>
    <div class="viewport" id="engineViewport">
      <img id="decImg" alt="Equation Output" />
      <div class="hud" id="hudText">Domain: [-1.000, 1.000] &times; [-1.000, 1.000] | Scroll = Zoom, Drag = Pan</div>
    </div>
    <div class="stats" id="decStats">Engine ready. Paste any formula and press Render Equation.</div>
  </section>

  <!-- RIGHT: PAINTING -> EQUATION BREAKDOWN -->
  <section class="card">
    <h2>
      <span>Painting &rarr; Equation Decomposer</span>
      <div class="tabs">
        <span class="tab active" id="tabOrig" onclick="showRightView('orig')">Target</span>
        <span class="tab" id="tabMacro" onclick="showRightView('macro')">Macro Math</span>
        <span class="tab" id="tabRecon" onclick="showRightView('recon')">Reconstructed</span>
      </div>
    </h2>
    <div class="grid2">
      <div>
        <label>Upload Painting / Image (PNG, JPG)</label>
        <input type="file" id="imgUpload" accept="image/*" />
      </div>
      <div>
        <label>Or Pick Built-In Sample</label>
        <select id="imgPreset">
          <option value="">(Use Uploaded Image)</option>
          <option value="quilez_landscape_math.png" selected>Quilez Math Landscape</option>
          <option value="yeganeh_harmonic_painting.png">Yeganeh Harmonic Painting</option>
          <option value="sample_astronaut.png">Astronaut Portrait</option>
          <option value="sample_chelsea.png">Chelsea Cat</option>
        </select>
      </div>
    </div>
    <div class="grid3">
      <div>
        <label>Decomposition Mode</label>
        <select id="encMode">
          <option value="hybrid" selected>hybrid (Macro Eq + FINER)</option>
          <option value="gaussian">gaussian (100% Closed-Form Eq)</option>
          <option value="finer">finer (Periodic Neural Eq)</option>
        </select>
      </div>
      <div>
        <label>Fit Resolution (px)</label>
        <input type="number" id="encSide" value="144" min="64" max="320" step="16" />
      </div>
      <div>
        <label>Gaussian Terms (K)</label>
        <input type="number" id="encGauss" value="64" min="16" max="200" step="16" />
      </div>
    </div>
    <div class="grid3">
      <div>
        <label>FINER Width</label>
        <input type="number" id="encDim" value="32" min="16" max="80" step="4" />
      </div>
      <div>
        <label>Optimization Steps</label>
        <input type="number" id="encSteps" value="500" min="200" max="2000" step="100" />
      </div>
      <div style="display:flex;align-items:flex-end;">
        <button id="encodeBtn" style="width:100%;" onclick="runEncode()">Break Into Equation &larr;</button>
      </div>
    </div>
    <div class="viewport" style="cursor:default;">
      <img id="encImg" alt="Painting Preview" />
    </div>
    <div class="stats" id="encStats">Select a sample or upload a painting, then click "Break Into Equation".</div>
  </section>
</main>
<script>
const PRESETS = __PRESETS_JSON__;
let view = { xmin: -1.0, xmax: 1.0, ymin: -1.0, ymax: 1.0 };
let uploadedB64 = null;
let rightViews = { orig: null, macro: null, recon: null };
let activeRight = "orig";

document.getElementById("eqBox").value = PRESETS.yeganeh_harmonic;

function updateHud() {
  document.getElementById("hudText").textContent =
    `x:[${view.xmin.toFixed(3)}, ${view.xmax.toFixed(3)}] y:[${view.ymin.toFixed(3)}, ${view.ymax.toFixed(3)}] | Scroll=Zoom Drag=Pan`;
}

function resetZoom() {
  view = { xmin: -1.0, xmax: 1.0, ymin: -1.0, ymax: 1.0 };
  updateHud();
  renderFromEquation();
}

function applyPresetEq() {
  const key = document.getElementById("eqPreset").value;
  document.getElementById("eqBox").value = PRESETS[key];
  view = { xmin: -1.0, xmax: 1.0, ymin: -1.0, ymax: 1.0 };
  updateHud();
  renderFromEquation();
}

function renderAt(w, h) {
  document.getElementById("decW").value = w;
  document.getElementById("decH").value = h;
  renderFromEquation();
}

function copyEq() {
  navigator.clipboard.writeText(document.getElementById("eqBox").value);
  document.getElementById("decStats").textContent = "Copied equation to clipboard!";
}

function downloadEq() {
  const blob = new Blob([document.getElementById("eqBox").value], { type: "text/plain" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "painting.eqimg.txt";
  a.click();
}

function downloadImg() {
  const src = document.getElementById("decImg").src;
  if (!src) return;
  const a = document.createElement("a");
  a.href = src;
  a.download = "eqimg_render.png";
  a.click();
}

function showRightView(which) {
  activeRight = which;
  ["Orig", "Macro", "Recon"].forEach(k => document.getElementById("tab" + k).classList.remove("active"));
  document.getElementById("tab" + which.charAt(0).toUpperCase() + which.slice(1)).classList.add("active");
  if (rightViews[which]) {
    document.getElementById("encImg").src = "data:image/png;base64," + rightViews[which];
  }
}

document.getElementById("imgUpload").addEventListener("change", (ev) => {
  const f = ev.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    uploadedB64 = rd.result.split(",")[1];
    document.getElementById("imgPreset").value = "";
    rightViews.orig = uploadedB64;
    showRightView("orig");
  };
  rd.readAsDataURL(f);
});

// Interactive Game-Engine Zoom & Pan on the Render Viewport
const vp = document.getElementById("engineViewport");
vp.addEventListener("wheel", (e) => {
  e.preventDefault();
  const rect = vp.getBoundingClientRect();
  const fx = (e.clientX - rect.left) / rect.width;
  const fy = 1.0 - (e.clientY - rect.top) / rect.height;
  const cx = view.xmin + fx * (view.xmax - view.xmin);
  const cy = view.ymin + fy * (view.ymax - view.ymin);
  const factor = e.deltaY < 0 ? 0.65 : 1.5;
  const hw = (view.xmax - view.xmin) * 0.5 * factor;
  const hh = (view.ymax - view.ymin) * 0.5 * factor;
  view = { xmin: cx - hw, xmax: cx + hw, ymin: cy - hh, ymax: cy + hh };
  updateHud();
  renderFromEquation();
});

let dragStart = null;
vp.addEventListener("mousedown", (e) => { dragStart = { x: e.clientX, y: e.clientY, v: { ...view } }; });
window.addEventListener("mouseup", () => {
  if (dragStart) { dragStart = null; renderFromEquation(); }
});
window.addEventListener("mousemove", (e) => {
  if (!dragStart) return;
  const rect = vp.getBoundingClientRect();
  const dx = (e.clientX - dragStart.x) / rect.width * (dragStart.v.xmax - dragStart.v.xmin);
  const dy = (e.clientY - dragStart.y) / rect.height * (dragStart.v.ymax - dragStart.v.ymin);
  view = {
    xmin: dragStart.v.xmin - dx, xmax: dragStart.v.xmax - dx,
    ymin: dragStart.v.ymin + dy, ymax: dragStart.v.ymax + dy,
  };
  updateHud();
});

async function renderFromEquation() {
  const btn = document.getElementById("renderBtn");
  btn.disabled = true;
  try {
    const res = await fetch("/api/decode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        equation_text: document.getElementById("eqBox").value,
        width: parseInt(document.getElementById("decW").value, 10),
        height: parseInt(document.getElementById("decH").value, 10),
        palette: document.getElementById("paletteSelect").value,
        ...view,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Render error");
    document.getElementById("decImg").src = "data:image/png;base64," + data.png_b64;
    document.getElementById("decStats").textContent =
      `Rendered ${data.width}x${data.height} in ${data.decode_sec}s | Equation: ${data.eq_bytes} B (${data.eq_zlib_bytes} B zlib)`;
  } catch (err) {
    document.getElementById("decStats").textContent = "Equation Error: " + err.message;
  } finally {
    btn.disabled = false;
  }
}

async function runEncode() {
  const btn = document.getElementById("encodeBtn");
  btn.disabled = true;
  document.getElementById("encStats").textContent = "Decomposing painting into closed-form equations + FINER residual...";
  try {
    const res = await fetch("/api/encode", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        preset: document.getElementById("imgPreset").value,
        image_b64: uploadedB64,
        mode: document.getElementById("encMode").value,
        max_side: parseInt(document.getElementById("encSide").value, 10),
        gaussians: parseInt(document.getElementById("encGauss").value, 10),
        finer_dim: parseInt(document.getElementById("encDim").value, 10),
        steps: parseInt(document.getElementById("encSteps").value, 10),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Encode failed");
    document.getElementById("eqBox").value = data.equation_text;
    rightViews = { orig: data.target_png_b64, macro: data.macro_png_b64 || data.recon_png_b64, recon: data.recon_png_b64 };
    showRightView("recon");
    document.getElementById("decImg").src = "data:image/png;base64," + data.recon_png_b64;
    document.getElementById("encStats").textContent = JSON.stringify(data.stats, null, 2);
    document.getElementById("decStats").textContent = "Equation loaded from Painting Decomposer! Click 512px / 1024px or zoom to inspect.";
  } catch (err) {
    document.getElementById("encStats").textContent = "Encode Error: " + err.message;
  } finally {
    btn.disabled = false;
  }
}

renderFromEquation();
</script>
</body>
</html>
"""


class StudioHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args) -> None:  # noqa: A003
        return

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/health":
            self._send_json(200, {"status": "ok", "engine": "eqimg"})
            return
        if parsed.path == "/":
            page = HTML_PAGE.replace("__PRESETS_JSON__", json.dumps(PRESET_EQUATIONS)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            req = json.loads(body.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        if self.path == "/api/decode":
            try:
                t0 = time.perf_counter()
                eq_text = req["equation_text"]
                w = max(16, min(int(req.get("width") or 512), 2048))
                h = max(16, min(int(req.get("height") or 512), 2048))
                img = eqimg_engine.decode_equation_to_image(
                    eq_text,
                    width=w,
                    height=h,
                    xmin=float(req.get("xmin", -1.0)),
                    xmax=float(req.get("xmax", 1.0)),
                    ymin=float(req.get("ymin", -1.0)),
                    ymax=float(req.get("ymax", 1.0)),
                    palette=req.get("palette", "cosine_iq"),
                )
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                eq_raw = eq_text.encode("utf-8")
                self._send_json(
                    200,
                    {
                        "width": img.width,
                        "height": img.height,
                        "decode_sec": round(time.perf_counter() - t0, 3),
                        "eq_bytes": len(eq_raw),
                        "eq_zlib_bytes": len(zlib.compress(eq_raw, level=9)),
                        "png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
                    },
                )
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if self.path == "/api/encode":
            try:
                preset = (req.get("preset") or "").strip()
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tmp_path = Path(tf.name)
                try:
                    if preset:
                        cand = (ROOT_DIR / "outputs" / preset).resolve()
                        if not cand.exists() or cand.parent != (ROOT_DIR / "outputs").resolve():
                            raise ValueError(f"Sample not found: {preset}")
                        src_path = cand
                    elif req.get("image_b64"):
                        tmp_path.write_bytes(base64.b64decode(req["image_b64"]))
                        src_path = tmp_path
                    else:
                        raise ValueError("Upload an image or pick a preset.")

                    eq_text, stats = eqimg_engine.encode_image_to_equation(
                        src_path,
                        mode=req.get("mode", "hybrid"),
                        max_side=int(req.get("max_side", 144)),
                        num_gaussians=int(req.get("gaussians", 64)),
                        finer_dim=int(req.get("finer_dim", 32)),
                        finer_steps=int(req.get("steps", 500)),
                    )
                    recon = eqimg_engine.decode_equation_to_image(eq_text)
                    W, H = recon.size
                    ref = Image.open(src_path).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)

                    # Also render Macro Math layer alone when hybrid/gaussian
                    macro_b64 = None
                    if "R_base =" in eq_text:
                        macro_eq = "\n".join(
                            [l for l in eq_text.splitlines() if not l.startswith("@FINER") and not l.startswith("R =") and not l.startswith("G =") and not l.startswith("B =")]
                            + ["R = R_base", "G = G_base", "B = B_base"]
                        )
                        macro_img = eqimg_engine.decode_equation_to_image(macro_eq, width=W, height=H)
                        bm = io.BytesIO()
                        macro_img.save(bm, format="PNG")
                        macro_b64 = base64.b64encode(bm.getvalue()).decode("ascii")

                    stats.pop("glsl_preview", None)
                    stats["psnr_db"] = round(float(calc_psnr(np.array(ref), np.array(recon), data_range=255)), 2)
                    stats["ssim"] = round(float(calc_ssim(np.array(ref), np.array(recon), channel_axis=-1, data_range=255)), 4)
                    stats["ratio_vs_raw"] = round(stats["raw_rgb_bytes"] / stats["equation_zlib_bytes"], 2)
                    stats["bpp"] = round((stats["equation_zlib_bytes"] * 8.0) / (W * H), 3)

                    b_ref, b_rec = io.BytesIO(), io.BytesIO()
                    ref.save(b_ref, format="PNG")
                    recon.save(b_rec, format="PNG")
                    self._send_json(
                        200,
                        {
                            "equation_text": eq_text,
                            "stats": stats,
                            "target_png_b64": base64.b64encode(b_ref.getvalue()).decode("ascii"),
                            "macro_png_b64": macro_b64,
                            "recon_png_b64": base64.b64encode(b_rec.getvalue()).decode("ascii"),
                        },
                    )
                finally:
                    tmp_path.unlink(missing_ok=True)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        self._send_json(404, {"error": "Not found"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch EQIMG Studio Engine")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"EQIMG Engine Studio running at {url} (Ctrl+C to stop)")
    if args.open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping EQIMG Engine Studio.")
        server.server_close()


if __name__ == "__main__":
    main()
