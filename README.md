# EQIMG — Bidirectional Equation ↔ Image Generation & Compression Engine

> **Turn any painting or photograph into a compact, resolution-independent mathematical representation $f(x, y) \rightarrow (R, G, B)$ — and paste any mathematical equation back into the engine to render it at arbitrary resolution ($1\times, 2\times, 4\times, 8\times+$).**

---

## Key Capabilities

### 1. Painting $\rightarrow$ Equation (Inverse Encoder & Compression)
Decomposes any raster image into a self-contained `.eqimg.txt` equation file (plus Shadertoy GLSL export):

* **`hybrid` (Neuro-Symbolic Multi-Scale Codec — Default):**
  1. **Stage 1 (Instant Closed-Form Macro Equation):** Extracts the top-$K$ 2D Cosine trigonometric harmonics via orthogonal 2D DCT-II (`scipy.fft.dctn`) in milliseconds, yielding human-readable `R_base`, `G_base`, `B_base` formulas.
  2. **Stage 2 (Octave-FINER High-Frequency Residual):** Fits an octave-lifted (`k = 1, 2, 4, 8`) variable-periodic **FINER** network $\sin(\omega_0(|u|+1)u)$ with spatial gradient loss on the residual $\Delta(x, y) = I(x, y) - f_{\text{base}}(x, y)$, quantized to symmetric per-row `int8` + `fp16` + `zlib` (`EQIMG_FINER_V3`).
* **`trig` (100% Closed-Form Trigonometric Series):** Zero neural weights; outputs pure $\cos(\pi u s_x)\cos(\pi v s_y)$ expansions in `< 0.5s` plus standalone GLSL.
* **`gaussian` (Closed-Form 2D Anisotropic Brushstrokes):** Uses 4-stage residual pursuit + Adam to fit rotated 2D elliptical Gaussians over a linear color plane, serialized in energy order (`g0`, `g1`, ...) + Shadertoy GLSL.
* **`finer` (Pure Octave-Lifted FINER INR):** Standalone periodic neural equation with pure-NumPy decoding (`EQIMG_FINER_V3`).

### 2. Equation $\rightarrow$ Image (Universal Sandboxed Engine)
Built on an AST-whitelisted vectorized NumPy math evaluator (`engine/eqimg_engine.py`) with **zero arbitrary `eval()`** and **zero PyTorch/CUDA runtime requirement for decoding**:

| Input Paradigm | Example Pasted Equation | Rendering Method |
| :--- | :--- | :--- |
| **RGB Vector Equations** | `R = ...; G = ...; B = ...` or `H0/H1/H2` + `yclamp(...)` | Direct RGB channel evaluation (`[0,1]` or `[0,255]`) |
| **Scalar Equations** | `sin(12*sqrt(x^2+y^2) - 4*atan2(y,x))*e^(-0.8*(x^2+y^2))` | Mapped via Inigo Quilez's Cosine Palette / Inferno / Grayscale |
| **Implicit Curves** | `((1.3*x)^2 + (1.3*y)^2 - 1)^3 - (1.3*x)^2*(1.3*y)^3 = 0` | Screen-space SDF distance estimation $\lvert F\rvert / \lvert\nabla F\rvert$ |
| **Parametric Art** | `i = 1..500; x1 = ...; y1 = ...; x2 = ...; y2 = ...` | Supersampled anti-aliased geometric line / curve rasterizer |
| **Fractals** | `mandelbrot(x*1.5 - 0.5, y*1.5, 90)` or `julia(...)` | Vectorized continuous escape-time smoothing |
| **Encoded Paintings** | Any `.eqimg.txt` output from the encoder | Pure-NumPy macro + `EQIMG_FINER_V3` evaluation at any $W \times H$ |

Supports standard mathematical notation automatically (`^`, implicit multiplication like `8x`, `e^(...)`, `pi`, `atan2`, `smoothstep`, `mix`, `fract`, `yclamp`).

### 3. Interactive Web Studio (`start.bat`)
* **Split Studio Workspace** (`Painting → Equation Decomposer` + `Equation → Image Live Engine`)
* **Interactive Before/After Swipe Slider**, Macro Equation layer viewer, and $4\times$ error difference heatmap
* **Live Auto-Render**, scroll-wheel infinite zoom & drag-pan viewport, and `256px`–`2048px` PNG export
* One-click **Shadertoy GLSL** export and `.eqimg.txt` download

---

## Quick Start

### Windows One-Click Launch
Double-click **`start.bat`** to start the EQIMG Studio Web Engine at **`http://127.0.0.1:8765`** and open it in your browser (or drag-and-drop any image onto `start.bat` to encode via CLI).

### CLI Usage
```bash
# 1. Encode a painting/image into a pasteable equation
python engine/eqimg_engine.py encode --input outputs/sample_landscape.png --mode hybrid --out outputs/my_painting.eqimg.txt

# 2. Decode ONLY from the saved equation text at 4x resolution
python engine/eqimg_engine.py decode --eq-file outputs/my_painting.eqimg.txt --width 1024 --height 1024 --out outputs/recon_4x.png

# 3. Decode any raw math formula directly
python engine/eqimg_engine.py decode --paste "sin(12*sqrt(x^2+y^2)-4*atan2(y,x))*e^(-0.8*(x^2+y^2))" --width 512 --height 512 --out outputs/wave.png

# 4. Full round-trip benchmark (encode -> reload equation text -> render 1x/2x/4x -> PSNR/SSIM)
python engine/eqimg_engine.py roundtrip --input outputs/sample_astronaut.png --mode hybrid --out-dir outputs/roundtrip_test
```

### Research Prototypes
```bash
# Parametric line-segment art & smooth double-exponential quantizer pixel paintings
python prototypes/parametric_pixel_art.py --out-dir outputs --size 768

# Vectorized CPU renderer mirroring the procedural landscape GLSL shader
python prototypes/procedural_landscape_renderer.py --out outputs/sample_landscape.png --width 640 --height 360

# SIREN vs. FINER INR compression ratio, BPP, 4x super-resolution & Shadertoy GLSL export
python prototypes/inr_compression_benchmark.py --image outputs/sample_landscape.png --steps 700

# Differentiable Equation Learner (EQL) symbolic formula discovery experiment
python prototypes/symbolic_equation_search.py --synthetic --image outputs/sample_landscape.png
```

---

## Verified Local Benchmarks (CPU)

| Codec / Experiment | Target | Compressed Eq Size | Ratio vs Raw / PNG | PSNR / SSIM |
| :--- | :--- | :--- | :--- | :--- |
| Closed-Form Pixel Eq (`parametric_pixel_art.py`) | `sample_harmonic.png` (`768×768`) | `737 B` | **`2,400.9×`** vs Raw | Exact closed-form (`0.0000` interior clamp diff) |
| INR Benchmark — `SIREN` (`4,227` params) | `sample_landscape.png` (`160×90`) | `4,775 B` (`2.653 BPP`) | `9.05×` / `5.16×` | `32.97 dB` / `0.8915` |
| INR Benchmark — `FINER` (`4,227` params) | `sample_landscape.png` (`160×90`) | `4,687 B` (`2.604 BPP`) | `9.22×` / `5.25×` | `33.09 dB` / `0.8890` |
| `eqimg_engine` (`gaussian`, `K=64`) | `sample_landscape.png` (`144×81`) | `3,244 B` zlib (`2.225 BPP`) | `10.79×` / `6.28×` | `27.44 dB` / `0.6624` |
| `eqimg_engine` (`hybrid` Octave-FINER) | `sample_landscape.png` (`160×90`) | `6,659 B` zlib (`3.699 BPP`) | `6.49×` / `3.70×` | **`32.98 dB` / `0.8965`** |
| `eqimg_engine` (`hybrid` Octave-FINER) | `sample_astronaut.png` (`144×144`) | `6,731 B` zlib (`2.597 BPP`) | `9.24×` / `6.00×` | `24.39 dB` / `0.7796` |
| Symbolic EQL (`symbolic_equation_search.py`) | Synthetic closed-form (`80×80`) | `2,317 B` (`56` active terms) | — | `39.79 dB` |

---

## Repository Structure

```text
equation-to-image/
├── start.bat                                   # One-click Windows launcher for EQIMG Studio / CLI
├── engine/
│   ├── eqimg_engine.py                         # Core bidirectional encoder, AST decoder & roundtrip CLI
│   └── studio_server.py                        # Zero-dependency interactive Web Studio HTTP server
├── prototypes/
│   ├── parametric_pixel_art.py                 # Closed-form trig line art & smooth-clamped pixel paintings
│   ├── procedural_landscape.glsl               # Shadertoy fragment shader (C1 noise, fBm, SDF trees, clouds)
│   ├── procedural_landscape_renderer.py        # Vectorized PyTorch CPU renderer for the landscape shader
│   ├── inr_compression_benchmark.py            # SIREN vs. FINER compression, 4x SR, & GLSL exporter
│   └── symbolic_equation_search.py             # Differentiable Equation Learner (EQL) formula discovery
├── references/
│   └── procedural_landscape_notes.md           # Chapter-indexed notes & transcript from procedural math study
└── outputs/                                    # Starter sample targets and preset equations
```

---

## Dependencies

* Python 3.10+
* `numpy`, `scipy`, `pillow`, `scikit-image`, `matplotlib`
* `torch` (optional for `trig` & all `decode` operations; used for GPU/CPU gradient optimization in `gaussian`, `finer`, and `hybrid` modes with pure-NumPy fallback for `Octave-FINER`)

---

## Inspiration & Academic Foundations

This project builds on ideas from procedural mathematical art, demoscene shaders, and Implicit Neural Representations:
* **Iñigo Quilez** — Procedural SDFs, analytical noise derivatives, fBm terrain/clouds, and cosine color palettes (*"I painted a Landscape with Mathematics"*, Shadertoy `4ttSWf`).
* **Hamid Naderi Yeganeh** — Parametric trigonometric line art (*"A Bird in Flight"*) and nested trigonometric/exponential pixel networks with analytic clamping.
* **INR & Neural Compression Literature** — *SIREN* (Sitzmann et al., 2020), *FINER* (Liu et al., CVPR 2024), *COIN / COIN++* (Dupont et al., 2021–2022), *WIRE* (Saragadam et al., 2023), *Cool-Chic*, and *2D Gaussian / Gabor Splatting* (*GaussianImage*).
