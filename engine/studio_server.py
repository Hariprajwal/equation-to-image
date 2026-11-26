"""
EQIMG Studio — World-Class Bidirectional Math-Image Engine (Zero-Dependency HTTP Server)
======================================================================================
Interactive split-pane creative engine:
  1. Painting -> Equation Decomposer:
     - Upload any painting/image or choose built-in targets
     - Decompose via `hybrid` (Cosine Trig Macro + Multi-Scale Fourier-FINER Residual),
       `trig` (instant 100% pure closed-form cosine series), `gaussian`, or `finer`
     - Interactive Before/After Swipe Slider + Macro Layer + Diff Heatmap inspector
     - Dedicated Generated Equation & Shadertoy GLSL viewer + KPI metric cards
  2. Equation -> Image Live Engine:
     - Paste ANY formula (ChatGPT math, Yeganeh H0/H1/H2, implicit curves, parametric lines, Mandelbrot/Julia)
     - Real-time Auto-Render toggle, mouse-wheel zoom & drag-pan viewport, 256px-2048px export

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
    "yeganeh_harmonic": """# Yeganeh-Style Harmonic Dusk (Closed-Form RGB + Smooth Quantizer)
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
    "yeganeh_bird": """# Hamid Naderi Yeganeh — "A Bird in Flight" (500 Parametric Segments)
i = 1..500
x1 = 1.5 * sin(2*pi*i/500 + pi/3)^7
y1 = 0.25 * cos(6*pi*i/500)^2
x2 = 0.2 * sin(6*pi*i/500 + pi/5)
y2 = -(2/3) * sin(2*pi*i/500 - pi/3)^2""",
    "chatgpt_heart": """# Smooth Algebraic Heart Contour (Implicit SDF Curve: F(x, y) = 0)
((1.3*x)^2 + (1.3*y)^2 - 1)^3 - (1.3*x)^2 * (1.3*y)^3 = 0""",
    "chatgpt_wave": """# ChatGPT Scalar Formula (Auto-Colored via Inigo Quilez Cosine Palette)
sin(12*sqrt(x^2 + y^2) - 4*atan2(y, x)) * exp(-0.8*(x^2 + y^2)) + 0.35*cos(8x)*sin(8y)""",
    "mandelbrot": """# Mandelbrot Fractal (Scroll wheel to zoom infinitely!)
mandelbrot(x*1.5 - 0.5, y*1.5, 90)""",
    "julia": """# Douady / Julia Fractal (Scroll wheel to zoom!)
julia(x*1.5, y*1.5, -0.745, 0.186, 90)""",
}


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EQIMG Studio — Bidirectional Equation ↔ Image Engine</title>
<style>
  :root {
    --bg: #050811; --surface: #0b1120; --surface2: #111a2f; --surface3: #17223b;
    --border: rgba(148, 163, 184, 0.16); --border-hi: rgba(56, 189, 248, 0.45);
    --text: #f1f5f9; --muted: #94a3b8; --accent: #10b981; --cyan: #38bdf8; --indigo: #818cf8; --danger: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: radial-gradient(circle at 15% 0%, #0f1b38 0%, var(--bg) 52%);
    color: var(--text); font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    min-height: 100vh; display: flex; flex-direction: column;
  }
  ::-webkit-scrollbar { width: 7px; height: 7px; }
  ::-webkit-scrollbar-thumb { background: rgba(148,163,184,0.25); border-radius: 99px; }

  header {
    height: 58px; padding: 0 22px; border-bottom: 1px solid var(--border);
    background: rgba(7, 11, 22, 0.85); backdrop-filter: blur(12px);
    display: flex; align-items: center; justify-content: space-between; gap: 16px; position: sticky; top: 0; z-index: 20;
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 15px; letter-spacing: 0.4px; }
  .logo-dot { width: 10px; height: 10px; border-radius: 50%; background: linear-gradient(135deg, var(--cyan), var(--accent)); box-shadow: 0 0 12px var(--cyan); }
  .brand small { font-weight: 500; color: var(--muted); font-size: 12px; margin-left: 6px; }
  .mode-switch { display: flex; gap: 4px; background: var(--surface); padding: 4px; border-radius: 10px; border: 1px solid var(--border); }
  .mode-switch button {
    background: transparent; color: var(--muted); border: none; padding: 6px 12px; border-radius: 7px;
    font-size: 12px; font-weight: 600; cursor: pointer; transition: 0.15s;
  }
  .mode-switch button.active { background: var(--surface3); color: #fff; box-shadow: 0 1px 4px rgba(0,0,0,0.4); }
  .status-pill {
    font-size: 12px; font-family: ui-monospace, monospace; color: var(--accent);
    background: rgba(16,185,129,0.1); border: 1px solid rgba(16,185,129,0.28);
    padding: 5px 12px; border-radius: 999px; white-space: nowrap;
  }

  .workspace {
    flex: 1; padding: 16px 18px; display: grid; grid-template-columns: 1fr 1fr; gap: 16px;
    max-width: 1600px; width: 100%; margin: 0 auto;
  }
  .workspace.only-dec { grid-template-columns: 1fr; max-width: 1100px; }
  .workspace.only-enc { grid-template-columns: 1fr; max-width: 1100px; }
  @media (max-width: 1080px) { .workspace { grid-template-columns: 1fr; } }

  .panel {
    background: linear-gradient(180deg, rgba(17,26,47,0.88), rgba(11,17,32,0.95));
    border: 1px solid var(--border); border-radius: 16px; padding: 16px;
    display: flex; flex-direction: column; gap: 12px; box-shadow: 0 18px 45px rgba(0,0,0,0.4);
  }
  .panel-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; }
  .panel-title { font-size: 14px; font-weight: 700; color: #fff; display: flex; align-items: center; gap: 8px; }
  .panel-title .tag { font-size: 11px; color: var(--cyan); background: rgba(56,189,248,0.12); padding: 2px 8px; border-radius: 6px; font-weight: 600; }

  .tabs { display: flex; gap: 4px; background: #070b14; padding: 3px; border-radius: 8px; border: 1px solid var(--border); }
  .tab {
    padding: 5px 10px; border-radius: 6px; font-size: 11.5px; font-weight: 600; color: var(--muted);
    cursor: pointer; border: none; background: transparent;
  }
  .tab.active { background: var(--surface3); color: #fff; }

  .dropzone {
    border: 1.5px dashed rgba(56,189,248,0.35); background: rgba(7,11,20,0.65); border-radius: 11px;
    padding: 10px 14px; display: flex; align-items: center; justify-content: space-between; gap: 10px;
    cursor: pointer; transition: 0.15s;
  }
  .dropzone:hover, .dropzone.drag { border-color: var(--cyan); background: rgba(56,189,248,0.08); }
  .dropzone span { font-size: 12.5px; color: var(--muted); }
  .dropzone strong { color: var(--cyan); }
  .samples { display: flex; gap: 6px; flex-wrap: wrap; }
  .chip {
    font-size: 11.5px; padding: 5px 10px; border-radius: 999px; background: var(--surface2);
    border: 1px solid var(--border); color: var(--text); cursor: pointer; transition: 0.12s;
  }
  .chip:hover, .chip.active { border-color: var(--cyan); background: rgba(56,189,248,0.14); color: #fff; }

  .controls { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  @media (max-width: 680px) { .controls { grid-template-columns: repeat(2, 1fr); } }
  .field label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 3px; font-weight: 500; }
  select, input[type="number"], textarea {
    width: 100%; background: #060a14; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 9px; font-size: 12.5px; outline: none;
  }
  select:focus, input[type="number"]:focus, textarea:focus { border-color: var(--border-hi); }

  .btn {
    background: linear-gradient(135deg, #2563eb, #059669); color: #fff; border: none; border-radius: 9px;
    padding: 9px 14px; font-size: 12.5px; font-weight: 700; cursor: pointer; transition: 0.15s;
  }
  .btn:hover { filter: brightness(1.1); }
  .btn:disabled { opacity: 0.5; cursor: wait; }
  .btn.sec { background: var(--surface2); border: 1px solid var(--border); color: var(--text); font-weight: 600; }
  .btn.accent { background: linear-gradient(135deg, #0284c7, #10b981); }

  .stage {
    position: relative; height: 310px; background: #04070e; border: 1px solid var(--border);
    border-radius: 12px; overflow: hidden; display: flex; align-items: center; justify-content: center;
  }
  .stage img { width: 100%; height: 100%; object-fit: contain; display: block; user-select: none; -webkit-user-drag: none; }
  .swipe-wrap { position: relative; width: 100%; height: 100%; }
  .swipe-wrap img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
  .swipe-line { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--cyan); box-shadow: 0 0 10px var(--cyan); pointer-events: none; }
  .swipe-slider {
    position: absolute; bottom: 10px; left: 50%; transform: translateX(-50%); width: 65%; z-index: 5;
    accent-color: var(--cyan); cursor: ew-resize;
  }
  .hud {
    position: absolute; top: 9px; left: 9px; background: rgba(5,8,17,0.8); backdrop-filter: blur(6px);
    border: 1px solid var(--border); padding: 4px 9px; border-radius: 7px;
    font-size: 11px; font-family: ui-monospace, monospace; color: var(--cyan); pointer-events: none;
  }

  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  .kpi { background: #070b15; border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; }
  .kpi .k-lbl { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.4px; }
  .kpi .k-val { font-size: 15px; font-weight: 700; color: var(--accent); margin-top: 2px; font-family: ui-monospace, monospace; }

  textarea.codebox {
    font-family: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px; line-height: 1.48; min-height: 185px; resize: vertical; color: #dbeafe;
  }
  .err-banner {
    display: none; background: rgba(248,113,113,0.12); border: 1px solid rgba(248,113,113,0.45);
    color: #fecaca; padding: 8px 11px; border-radius: 8px; font-size: 12px;
  }
  .toolbar { display: flex; gap: 7px; flex-wrap: wrap; align-items: center; justify-content: space-between; }
  .toolbar-grp { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .toggle { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); cursor: pointer; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="logo-dot"></span>
    <span>EQIMG STUDIO</span>
    <small>Painting &harr; Mathematical Equation Engine</small>
  </div>
  <div class="mode-switch">
    <button id="viewSplit" class="active" onclick="setLayout('split')">Split Studio</button>
    <button id="viewEnc" onclick="setLayout('enc')">Painting &rarr; Eq</button>
    <button id="viewDec" onclick="setLayout('dec')">Eq &rarr; Image</button>
  </div>
  <div class="status-pill" id="globalStatus">Ready</div>
</header>

<main class="workspace" id="workspace">
  <!-- COLUMN 1: PAINTING -> EQUATION DECOMPOSER -->
  <section class="panel" id="encPanel">
    <div class="panel-head">
      <div class="panel-title">1. Painting &rarr; Equation Decomposer <span class="tag">Inverse Engine</span></div>
      <div class="tabs">
        <button class="tab active" id="vTabSwipe" onclick="setEncView('swipe')">Swipe</button>
        <button class="tab" id="vTabOrig" onclick="setEncView('orig')">Target</button>
        <button class="tab" id="vTabMacro" onclick="setEncView('macro')">Macro Eq</button>
        <button class="tab" id="vTabRecon" onclick="setEncView('recon')">Reconstructed</button>
        <button class="tab" id="vTabDiff" onclick="setEncView('diff')">Diff Map</button>
      </div>
    </div>

    <div class="dropzone" id="dropzone" onclick="document.getElementById('fileInput').click()">
      <span id="dropLabel">Drop any painting / PNG / JPG here or <strong>Browse File</strong></span>
      <input type="file" id="fileInput" accept="image/*" style="display:none" />
      <span style="font-size:11px;color:var(--accent)" id="imgBadge">Preset selected</span>
    </div>

    <div class="samples" id="sampleBar">
      <span class="chip active" onclick="pickSample(this, 'sample_landscape.png')">Procedural Valley</span>
      <span class="chip" onclick="pickSample(this, 'sample_harmonic.png')">Harmonic Dusk</span>
      <span class="chip" onclick="pickSample(this, 'sample_astronaut.png')">Astronaut Portrait</span>
      <span class="chip" onclick="pickSample(this, 'sample_chelsea.png')">Chelsea Cat</span>
    </div>

    <div class="controls">
      <div class="field">
        <label>Equation Codec</label>
        <select id="encMode">
          <option value="latent_inr" selected>latent_inr (Cool-Chic Grid — Sharp Portraits/Text)</option>
          <option value="hybrid">hybrid (Trig Macro + Octave-FINER)</option>
          <option value="trig">trig (Instant Closed-Form Cosine)</option>
          <option value="gaussian">gaussian (2D Brushstrokes + GLSL)</option>
          <option value="finer">finer (Octave-FINER Neural Eq)</option>
        </select>
      </div>
      <div class="field">
        <label>Fit Max Side (px)</label>
        <input type="number" id="encSide" value="160" min="64" max="384" step="16" />
      </div>
      <div class="field">
        <label>Trig / Gauss Terms</label>
        <input type="number" id="encTerms" value="80" min="16" max="350" step="16" />
      </div>
      <div class="field">
        <label>Steps (Neural)</label>
        <input type="number" id="encSteps" value="360" min="120" max="1500" step="60" />
      </div>
    </div>

    <div class="stage" id="encStage">
      <div class="swipe-wrap" id="swipeWrap" style="display:none;">
        <img id="swipeBg" alt="Target" />
        <img id="swipeFg" alt="Reconstructed" style="clip-path: inset(0 0 0 50%);" />
        <div class="swipe-line" id="swipeLine" style="left: 50%;"></div>
        <input type="range" min="0" max="100" value="50" class="swipe-slider" id="swipeRange" oninput="updateSwipe(this.value)" />
      </div>
      <img id="encPreviewImg" alt="Preview" style="display:none;" />
      <span id="encPlaceholder" style="color:var(--muted);font-size:13px;">Click "Break Painting Into Equation" to synthesize &amp; inspect</span>
      <div class="hud" id="encHud" style="display:none;">Target vs Reconstructed</div>
    </div>

    <div class="kpis">
      <div class="kpi"><div class="k-lbl">PSNR</div><div class="k-val" id="kpiPsnr">--</div></div>
      <div class="kpi"><div class="k-lbl">SSIM</div><div class="k-val" id="kpiSsim">--</div></div>
      <div class="kpi"><div class="k-lbl">Size / Ratio</div><div class="k-val" id="kpiRatio">--</div></div>
      <div class="kpi"><div class="k-lbl">Encode Time</div><div class="k-val" id="kpiTime">--</div></div>
    </div>

    <div class="panel-head">
      <div class="tabs">
        <button class="tab active" id="oTabEq" onclick="setOutTab('eq')">Generated Equation</button>
        <button class="tab" id="oTabGlsl" onclick="setOutTab('glsl')">Shadertoy GLSL</button>
        <button class="tab" id="oTabJson" onclick="setOutTab('json')">Metrics JSON</button>
      </div>
      <div class="toolbar-grp">
        <button class="btn" id="encodeBtn" onclick="runEncode()">Break Painting Into Equation</button>
        <button class="btn accent" id="sendBtn" onclick="sendToEngine()" disabled>Send to Engine &rarr;</button>
      </div>
    </div>

    <textarea class="codebox" id="encOutputBox" readonly placeholder="Synthesized mathematical equation will appear here..."></textarea>
  </section>

  <!-- COLUMN 2: EQUATION -> IMAGE LIVE ENGINE -->
  <section class="panel" id="decPanel">
    <div class="panel-head">
      <div class="panel-title">2. Equation &rarr; Image Live Engine <span class="tag">Universal Renderer</span></div>
      <div class="toolbar-grp">
        <label class="toggle"><input type="checkbox" id="liveToggle" checked /> Live Auto-Render</label>
        <button class="btn sec" style="padding:5px 10px;font-size:11.5px;" onclick="resetZoom()">Reset Zoom</button>
      </div>
    </div>

    <div class="samples">
      <span class="chip active" onclick="pickEqPreset(this, 'yeganeh_harmonic')">Yeganeh Dusk</span>
      <span class="chip" onclick="pickEqPreset(this, 'yeganeh_bird')">Bird in Flight (500 Lines)</span>
      <span class="chip" onclick="pickEqPreset(this, 'chatgpt_heart')">Heart Curve (Implicit)</span>
      <span class="chip" onclick="pickEqPreset(this, 'chatgpt_wave')">ChatGPT Wave</span>
      <span class="chip" onclick="pickEqPreset(this, 'mandelbrot')">Mandelbrot</span>
      <span class="chip" onclick="pickEqPreset(this, 'julia')">Julia Set</span>
    </div>

    <textarea class="codebox" id="decEqBox" spellcheck="false" oninput="onEqInput()"></textarea>
    <div class="err-banner" id="decErr"></div>

    <div class="controls" style="grid-template-columns: 1fr 1fr 1.2fr 1fr;">
      <div class="field">
        <label>Width (px)</label>
        <input type="number" id="decW" value="512" min="64" max="2048" step="64" />
      </div>
      <div class="field">
        <label>Height (px)</label>
        <input type="number" id="decH" value="512" min="64" max="2048" step="64" />
      </div>
      <div class="field">
        <label>Scalar Palette</label>
        <select id="paletteSelect" onchange="renderFromEquation()">
          <option value="cosine_iq" selected>Inigo Quilez Cosine</option>
          <option value="inferno">Inferno Glow</option>
          <option value="grayscale">Grayscale</option>
        </select>
      </div>
      <div class="field" style="display:flex;align-items:flex-end;">
        <button class="btn" style="width:100%;" id="renderBtn" onclick="renderFromEquation()">Render</button>
      </div>
    </div>

    <div class="stage" id="decViewport" style="cursor:grab;">
      <img id="decImg" alt="Rendered Equation Output" />
      <div class="hud" id="decHud">x:[-1.00, 1.00] y:[-1.00, 1.00] | 1.0x | Scroll=Zoom Drag=Pan</div>
    </div>

    <div class="toolbar">
      <div class="toolbar-grp">
        <button class="btn sec" onclick="renderAt(256,256)">256px</button>
        <button class="btn sec" onclick="renderAt(512,512)">512px</button>
        <button class="btn sec" onclick="renderAt(1024,1024)">1024px (4&times;)</button>
        <button class="btn sec" onclick="renderAt(2048,2048)">2048px (8&times;)</button>
      </div>
      <div class="toolbar-grp">
        <button class="btn sec" onclick="copyDecEq()">Copy Eq</button>
        <button class="btn sec" onclick="downloadEq()">Save .eqimg</button>
        <button class="btn sec" onclick="downloadPng()">Save PNG</button>
      </div>
    </div>
  </section>
</main>

<script>
const PRESETS = __PRESETS_JSON__;
let currentSample = "sample_landscape.png";
let uploadedB64 = null;
let encImages = { orig: null, macro: null, recon: null, diff: null };
let encOutputs = { eq: "", glsl: "", json: "" };
let encViewMode = "swipe";
let outTabMode = "eq";
let view = { xmin: -1.0, xmax: 1.0, ymin: -1.0, ymax: 1.0 };
let debounceTimer = null;

document.getElementById("decEqBox").value = PRESETS.yeganeh_harmonic;

function setStatus(msg) { document.getElementById("globalStatus").textContent = msg; }

function setLayout(mode) {
  const ws = document.getElementById("workspace");
  const enc = document.getElementById("encPanel");
  const dec = document.getElementById("decPanel");
  ["viewSplit", "viewEnc", "viewDec"].forEach(id => document.getElementById(id).classList.remove("active"));
  ws.className = "workspace";
  if (mode === "split") {
    document.getElementById("viewSplit").classList.add("active");
    enc.style.display = "flex"; dec.style.display = "flex";
  } else if (mode === "enc") {
    document.getElementById("viewEnc").classList.add("active");
    ws.classList.add("only-enc"); enc.style.display = "flex"; dec.style.display = "none";
  } else {
    document.getElementById("viewDec").classList.add("active");
    ws.classList.add("only-dec"); enc.style.display = "none"; dec.style.display = "flex";
  }
}

function setEncView(mode) {
  encViewMode = mode;
  ["Swipe", "Orig", "Macro", "Recon", "Diff"].forEach(k => document.getElementById("vTab" + k).classList.remove("active"));
  document.getElementById("vTab" + mode.charAt(0).toUpperCase() + mode.slice(1)).classList.add("active");
  refreshEncStage();
}

function refreshEncStage() {
  const sw = document.getElementById("swipeWrap");
  const im = document.getElementById("encPreviewImg");
  const ph = document.getElementById("encPlaceholder");
  const hud = document.getElementById("encHud");
  if (!encImages.orig) { sw.style.display = "none"; im.style.display = "none"; ph.style.display = "block"; hud.style.display = "none"; return; }
  ph.style.display = "none"; hud.style.display = "block";
  if (encViewMode === "swipe" && encImages.recon) {
    sw.style.display = "block"; im.style.display = "none";
    document.getElementById("swipeBg").src = "data:image/png;base64," + encImages.orig;
    document.getElementById("swipeFg").src = "data:image/png;base64," + encImages.recon;
    hud.textContent = "Left: Target | Right: Equation Reconstruction";
  } else {
    sw.style.display = "none"; im.style.display = "block";
    const key = encViewMode === "swipe" ? "orig" : encViewMode;
    const b64 = encImages[key] || encImages.orig;
    im.src = "data:image/png;base64," + b64;
    hud.textContent = key === "orig" ? "Target Image" : key === "macro" ? "Stage 1 Closed-Form Macro Eq" : key === "diff" ? "4x Amplified Error Heatmap" : "Reconstructed Image";
  }
}

function updateSwipe(val) {
  document.getElementById("swipeFg").style.clipPath = `inset(0 0 0 ${val}%)`;
  document.getElementById("swipeLine").style.left = `${val}%`;
}

function setOutTab(tab) {
  outTabMode = tab;
  ["Eq", "Glsl", "Json"].forEach(k => document.getElementById("oTab" + k).classList.remove("active"));
  document.getElementById("oTab" + tab.charAt(0).toUpperCase() + tab.slice(1)).classList.add("active");
  document.getElementById("encOutputBox").value = encOutputs[tab] || "";
}

function pickSample(el, fname) {
  currentSample = fname; uploadedB64 = null;
  document.querySelectorAll("#sampleBar .chip").forEach(c => c.classList.remove("active"));
  el.classList.add("active");
  document.getElementById("imgBadge").textContent = fname;
  loadSamplePreview(fname);
}

async function loadSamplePreview(fname) {
  try {
    const res = await fetch("/api/sample?name=" + encodeURIComponent(fname));
    const data = await res.json();
    if (res.ok) { encImages = { orig: data.png_b64, macro: null, recon: null, diff: null }; refreshEncStage(); }
  } catch (_) {}
}

function handleFile(file) {
  if (!file) return;
  const rd = new FileReader();
  rd.onload = () => {
    uploadedB64 = rd.result.split(",")[1];
    currentSample = "";
    document.querySelectorAll("#sampleBar .chip").forEach(c => c.classList.remove("active"));
    document.getElementById("imgBadge").textContent = file.name;
    encImages = { orig: uploadedB64, macro: null, recon: null, diff: null };
    refreshEncStage();
  };
  rd.readAsDataURL(file);
}

document.getElementById("fileInput").addEventListener("change", e => handleFile(e.target.files[0]));
const dz = document.getElementById("dropzone");
dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag"); });
dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
dz.addEventListener("drop", e => { e.preventDefault(); dz.classList.remove("drag"); handleFile(e.dataTransfer.files[0]); });

async function runEncode() {
  const btn = document.getElementById("encodeBtn");
  btn.disabled = true; setStatus("Encoding painting -> equation...");
  try {
    const res = await fetch("/api/encode", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        preset: currentSample, image_b64: uploadedB64,
        mode: document.getElementById("encMode").value,
        max_side: parseInt(document.getElementById("encSide").value, 10),
        terms: parseInt(document.getElementById("encTerms").value, 10),
        steps: parseInt(document.getElementById("encSteps").value, 10),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Encode failed");

    encImages = { orig: data.target_png_b64, macro: data.macro_png_b64, recon: data.recon_png_b64, diff: data.diff_png_b64 };
    encOutputs = {
      eq: data.equation_text,
      glsl: data.glsl_code || "// GLSL direct export available for `trig`, `gaussian`, and `hybrid` Stage 1 macro.",
      json: JSON.stringify(data.stats, null, 2),
    };
    setEncView("swipe");
    setOutTab("eq");
    document.getElementById("sendBtn").disabled = false;

    document.getElementById("kpiPsnr").textContent = data.stats.psnr_db + " dB";
    document.getElementById("kpiSsim").textContent = data.stats.ssim;
    document.getElementById("kpiRatio").textContent = data.stats.ratio_vs_raw + "x (" + data.stats.bpp + " bpp)";
    document.getElementById("kpiTime").textContent = data.stats.encode_sec + "s";
    setStatus(`Encoded ${data.stats.encoded_shape} in ${data.stats.encode_sec}s (${data.stats.psnr_db} dB)`);
  } catch (err) {
    setStatus("Encode error: " + err.message);
  } finally {
    btn.disabled = false;
  }
}

function sendToEngine() {
  if (!encOutputs.eq) return;
  document.getElementById("decEqBox").value = encOutputs.eq;
  view = { xmin: -1.0, xmax: 1.0, ymin: -1.0, ymax: 1.0 };
  updateDecHud();
  renderFromEquation();
}

function pickEqPreset(el, key) {
  el.parentElement.querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
  el.classList.add("active");
  document.getElementById("decEqBox").value = PRESETS[key];
  resetZoom();
}

function onEqInput() {
  if (!document.getElementById("liveToggle").checked) return;
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(renderFromEquation, 320);
}

function renderAt(w, h) {
  document.getElementById("decW").value = w;
  document.getElementById("decH").value = h;
  renderFromEquation();
}

function resetZoom() {
  view = { xmin: -1.0, xmax: 1.0, ymin: -1.0, ymax: 1.0 };
  updateDecHud();
  renderFromEquation();
}

function updateDecHud() {
  const z = (2.0 / Math.max(view.xmax - view.xmin, 1e-12)).toFixed(1);
  document.getElementById("decHud").textContent =
    `x:[${view.xmin.toFixed(3)}, ${view.xmax.toFixed(3)}] y:[${view.ymin.toFixed(3)}, ${view.ymax.toFixed(3)}] | ${z}x | Scroll=Zoom Drag=Pan`;
}

const vp = document.getElementById("decViewport");
vp.addEventListener("wheel", e => {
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
  updateDecHud();
  renderFromEquation();
});

let dragStart = null;
vp.addEventListener("mousedown", e => { dragStart = { x: e.clientX, y: e.clientY, v: { ...view } }; });
window.addEventListener("mouseup", () => { if (dragStart) { dragStart = null; renderFromEquation(); } });
window.addEventListener("mousemove", e => {
  if (!dragStart) return;
  const rect = vp.getBoundingClientRect();
  const dx = (e.clientX - dragStart.x) / rect.width * (dragStart.v.xmax - dragStart.v.xmin);
  const dy = (e.clientY - dragStart.y) / rect.height * (dragStart.v.ymax - dragStart.v.ymin);
  view = { xmin: dragStart.v.xmin - dx, xmax: dragStart.v.xmax - dx, ymin: dragStart.v.ymin + dy, ymax: dragStart.v.ymax + dy };
  updateDecHud();
});

async function renderFromEquation() {
  const errEl = document.getElementById("decErr");
  errEl.style.display = "none";
  setStatus("Evaluating f(x, y)...");
  try {
    const res = await fetch("/api/decode", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        equation_text: document.getElementById("decEqBox").value,
        width: parseInt(document.getElementById("decW").value, 10),
        height: parseInt(document.getElementById("decH").value, 10),
        palette: document.getElementById("paletteSelect").value,
        ...view,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Render error");
    document.getElementById("decImg").src = "data:image/png;base64," + data.png_b64;
    setStatus(`Rendered ${data.width}x${data.height} in ${data.decode_sec}s (${data.eq_zlib_bytes} B zlib)`);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.style.display = "block";
    setStatus("Syntax / Equation error");
  }
}

function copyDecEq() {
  navigator.clipboard.writeText(document.getElementById("decEqBox").value);
  setStatus("Equation copied to clipboard");
}
function downloadEq() {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([document.getElementById("decEqBox").value], { type: "text/plain" }));
  a.download = "painting.eqimg.txt"; a.click();
}
function downloadPng() {
  const s = document.getElementById("decImg").src;
  if (!s) return;
  const a = document.createElement("a"); a.href = s; a.download = "eqimg_render.png"; a.click();
}

loadSamplePreview(currentSample);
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
        if parsed.path == "/api/sample":
            qs = urllib.parse.parse_qs(parsed.query)
            name = (qs.get("name") or [""])[0]
            cand = (ROOT_DIR / "outputs" / name).resolve()
            if not cand.exists() or cand.parent != (ROOT_DIR / "outputs").resolve():
                self._send_json(404, {"error": "Sample not found"})
                return
            self._send_json(200, {"png_b64": base64.b64encode(cand.read_bytes()).decode("ascii")})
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

                    terms = int(req.get("terms", 80))
                    eq_text, stats = eqimg_engine.encode_image_to_equation(
                        src_path,
                        mode=req.get("mode", "hybrid"),
                        max_side=int(req.get("max_side", 160)),
                        num_gaussians=terms,
                        trig_terms=terms,
                        finer_dim=56,
                        finer_steps=int(req.get("steps", 360)),
                    )
                    recon = eqimg_engine.decode_equation_to_image(eq_text)
                    W, H = recon.size
                    ref = Image.open(src_path).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
                    ref_np = np.array(ref)
                    rec_np = np.array(recon)

                    diff_np = np.clip(np.abs(ref_np.astype(np.float32) - rec_np.astype(np.float32)) * 4.0, 0, 255).astype(np.uint8)
                    diff_img = Image.fromarray(diff_np)

                    macro_b64 = None
                    if "R_base =" in eq_text:
                        macro_eq = "\n".join(
                            [l for l in eq_text.splitlines() if not l.startswith("@FINER") and not l.startswith("@GRID") and not l.startswith("R =") and not l.startswith("G =") and not l.startswith("B =")]
                            + ["R = R_base", "G = G_base", "B = B_base"]
                        )
                        macro_img = eqimg_engine.decode_equation_to_image(macro_eq, width=W, height=H)
                        bm = io.BytesIO()
                        macro_img.save(bm, format="PNG")
                        macro_b64 = base64.b64encode(bm.getvalue()).decode("ascii")

                    glsl_code = stats.pop("glsl_preview", "")
                    stats["psnr_db"] = round(float(calc_psnr(ref_np, rec_np, data_range=255)), 2)
                    stats["ssim"] = round(float(calc_ssim(ref_np, rec_np, channel_axis=-1, data_range=255)), 4)
                    stats["ratio_vs_raw"] = round(stats["raw_rgb_bytes"] / stats["equation_zlib_bytes"], 2)
                    stats["bpp"] = round((stats["equation_zlib_bytes"] * 8.0) / (W * H), 3)

                    b_ref, b_rec, b_diff = io.BytesIO(), io.BytesIO(), io.BytesIO()
                    ref.save(b_ref, format="PNG")
                    recon.save(b_rec, format="PNG")
                    diff_img.save(b_diff, format="PNG")
                    self._send_json(
                        200,
                        {
                            "equation_text": eq_text,
                            "glsl_code": glsl_code,
                            "stats": stats,
                            "target_png_b64": base64.b64encode(b_ref.getvalue()).decode("ascii"),
                            "macro_png_b64": macro_b64,
                            "recon_png_b64": base64.b64encode(b_rec.getvalue()).decode("ascii"),
                            "diff_png_b64": base64.b64encode(b_diff.getvalue()).decode("ascii"),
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
