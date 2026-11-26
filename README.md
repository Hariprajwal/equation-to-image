# EQIMG — Bidirectional Equation ↔ Image Engine

<p align="center">
  <img src="outputs/readme_showcase.png" alt="EQIMG Visual Showcase" width="100%" />
</p>

> **Turn any painting or photograph into a compact, resolution-independent mathematical representation $f(x, y) \rightarrow (R, G, B)$ — and paste any mathematical equation back into the engine to render it at arbitrary resolution ($1\times, 2\times, 4\times, 8\times+$).**

---

## Key Capabilities

### 1. Painting $\rightarrow$ Equation (Inverse Encoder & Compression)
Decomposes any raster image into a self-contained `.eqimg.txt` equation artifact (with Shadertoy GLSL export where applicable):

* **`latent_inr` (Cool-Chic–Inspired Multi-Resolution Continuous Bilinear Pyramid + Micro-MLP):**
  * **Stage 1:** Instant closed-form 2D Cosine macro field (`trig`) capturing global illumination and background gradients.
  * **Stage 2:** Continuous bilinear feature grids (`8×8`, `16×16`, `32×32`, `64×64`, 2 channels/level) + tiny `10 → 24 → 24 → 3` SiLU synthesis MLP (`EQIMG_GRID_V1`), localized so sharp typography and edges avoid global sine ringing (`0.8654` SSIM on `160×160` portrait benchmark).
* **`hybrid` (Neuro-Symbolic Multi-Scale Codec):**
  * **Stage 1:** Orthogonal 2D DCT-II top-$K$ cosine harmonics (`R_base`, `G_base`, `B_base`).
  * **Stage 2:** Octave-lifted (`k = 1, 2, 4, 8`) **FINER** variable-periodic MLP $\sin(\omega_0(|u|+1)u)$ with spatial gradient loss, quantized to symmetric `int8` + `fp16` + `zlib` (`EQIMG_FINER_V3`).
* **`trig` (100% Closed-Form Trigonometric Series):** Zero neural weights; outputs pure $\cos(\pi u s_x)\cos(\pi v s_y)$ expansions in `< 0.2s` + Shadertoy GLSL.
* **`gaussian` (Closed-Form 2D Anisotropic Brushstrokes):** 4-stage residual pursuit fitting rotated elliptical 2D Gaussians over a linear color plane + Shadertoy GLSL.
* **`finer` (Standalone Octave-FINER INR):** Pure coordinate-based periodic representation with pure-NumPy decoding.

### 2. Equation $\rightarrow$ Image (Universal Sandboxed Engine)
Built on an AST-whitelisted vectorized NumPy evaluator (`engine/eqimg_engine.py`) with **zero arbitrary `eval()`** and **zero PyTorch/CUDA DLL requirement for decoding**:

| Paradigm | Example Pasted Equation | Rendering Method |
| :--- | :--- | :--- |
| **RGB Vector Field** | `R = ...; G = ...; B = ...` or `H0/H1/H2` + `yclamp(...)` | Direct RGB channel evaluation (`[0,1]` or `[0,255]`) |
| **Scalar Field** | `sin(12*sqrt(x^2+y^2) - 4*atan2(y,x))*e^(-0.8*(x^2+y^2))` | Inigo Quilez Cosine Palette / Inferno / Grayscale |
| **Implicit Curves** | `((1.3*x)^2 + (1.3*y)^2 - 1)^3 - (1.3*x)^2*(1.3*y)^3 = 0` | Screen-space SDF distance estimation $\lvert F\rvert / \lvert\nabla F\rvert$ |
| **Parametric Art** | `i = 1..500; x1 = ...; y1 = ...; x2 = ...; y2 = ...` | $2\times$ supersampled anti-aliased line/curve rasterizer |
| **Escape-Time Fractals** | `mandelbrot(x*1.5 - 0.5, y*1.5, 90)` / `julia(...)` | Vectorized continuous escape-time smoothing |
| **Encoded Paintings** | Any `.eqimg.txt` output from the encoder | Pure-NumPy macro + `EQIMG_FINER_V3` / `EQIMG_GRID_V1` evaluation |

Automatically normalizes standard math notation (`^`, implicit multiplication `8x`, `e^(...)`, `pi`, `atan2`, `smoothstep`, `mix`, `fract`, `yclamp`).

### 3. Interactive Web Studio (`start.bat`)
* **Split Studio Workspace:** Painting $\rightarrow$ Equation Decomposer + Equation $\rightarrow$ Image Live Engine
* **Visual Layer Inspector:** Interactive Before/After Swipe Slider, Target, Macro Equation Layer, Reconstructed, and $4\times$ Error Heatmap
* **Live Game-Engine Viewport:** Real-time auto-render, mouse-wheel zoom, drag-pan, and `256px`–`2048px` export

---

## Visual Gallery (Rendered Purely From Equations)

| Procedural GLSL Landscape | Implicit Algebraic Heart | Mandelbrot Escape-Time | Harmonic Wave Scalar |
| :---: | :---: | :---: | :---: |
| ![Procedural Landscape](outputs/sample_landscape.png) | ![Implicit Heart](outputs/gallery_heart.png) | ![Mandelbrot Fractal](outputs/gallery_mandelbrot.png) | ![Wave Interference](outputs/gallery_wave.png) |

---

## Quick Start

### Windows One-Click Launch
Double-click **`start.bat`** to start the EQIMG Studio Web Engine at **`http://127.0.0.1:8765`** and open it in your browser (or drag-and-drop any image onto `start.bat` to encode via CLI).

### CLI Usage
```bash
# Install dependencies
pip install -r requirements.txt

# 1. Encode a painting/image into a pasteable equation
python engine/eqimg_engine.py encode --input outputs/sample_landscape.png --mode hybrid --out outputs/my_painting.eqimg.txt

# 2. Decode ONLY from the saved equation text at 4x resolution
python engine/eqimg_engine.py decode --eq-file outputs/my_painting.eqimg.txt --width 1024 --height 1024 --out outputs/recon_4x.png

# 3. Decode any raw math formula directly
python engine/eqimg_engine.py decode --paste "((1.3*x)^2 + (1.3*y)^2 - 1)^3 - (1.3*x)^2 * (1.3*y)^3 = 0" --width 640 --height 360 --out outputs/heart.png

# 4. Full round-trip benchmark (encode -> reload equation text -> render 1x/2x/4x -> PSNR/SSIM)
python engine/eqimg_engine.py roundtrip --input outputs/sample_astronaut.png --mode latent_inr --out-dir outputs/roundtrip_test
```

### Research Prototypes & Tests
```bash
# Run automated engine & security sandbox tests
python -m unittest discover -s tests -v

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
| `eqimg_engine` (`latent_inr` Bilinear Grid) | `sample_astronaut.png` (`160×160`) | `12,338 B` zlib (`3.856 BPP`) | `6.22×` / `3.95×` | `24.20 dB` / **`0.8654`** |
| Symbolic EQL (`symbolic_equation_search.py`) | Synthetic closed-form (`80×80`) | `2,317 B` (`56` active terms) | — | `39.79 dB` |

---

## World-Class Roadmap (Research & Engineering Frontier)

1. **2D Gabor Wavelet Splatting (`GaborSplatting`):** Augment Stage 1 rotated Gaussians with cosine frequency carriers $\cos(\omega_k u_k + \phi_k)$ so a single explicit readable term captures textured edges, foliage, and stripes.
2. **Meta-Learned Fast Encoding (`COIN++` Style):** Learn a shared base modulation network across diverse paintings/photos so per-image encoding converges in `< 1s` (`30–50` adaptation steps instead of `400`).
3. **WebGPU / WGSL Real-Time Engine:** Compile parsed equations and `EQIMG_GRID_V1` / `EQIMG_FINER_V3` kernels directly to WebGPU compute/fragment shaders in `studio_server.py` for 60+ FPS smooth pan & infinite zoom.
4. **VLM + Symbolic Scene Decomposition (`SEIG` / `StarVector`):** Decompose images semantically into editable SDF geometry + procedural material shaders + compact residual fields.

---

## Repository Structure

```text
equation-to-image/
├── start.bat                                   # One-click Windows launcher for EQIMG Studio / CLI
├── requirements.txt                            # Python dependencies
├── engine/
│   ├── eqimg_engine.py                         # Core bidirectional encoder, AST decoder & roundtrip CLI
│   └── studio_server.py                        # Zero-dependency interactive Web Studio HTTP server
├── prototypes/
│   ├── parametric_pixel_art.py                 # Closed-form trig line art & smooth-clamped pixel paintings
│   ├── procedural_landscape.glsl               # Shadertoy fragment shader (C1 noise, fBm, SDF trees, clouds)
│   ├── procedural_landscape_renderer.py        # Vectorized PyTorch CPU renderer for the landscape shader
│   ├── inr_compression_benchmark.py            # SIREN vs. FINER compression, 4x SR, & GLSL exporter
│   ├── symbolic_equation_search.py             # Differentiable Equation Learner (EQL) formula discovery
│   └── generate_showcase.py                    # Generates gallery pieces & outputs/readme_showcase.png
├── tests/
│   └── test_engine.py                          # Unit tests for AST sandbox, codecs, and syntax parser
├── references/
│   └── procedural_landscape_notes.md           # Chapter-indexed notes & transcript from procedural math study
└── outputs/                                    # Visual showcase, gallery renders & sample preset equations
```

---

## Inspiration & Academic Foundations

* **Iñigo Quilez** — Procedural SDFs, analytical noise derivatives, fBm terrain/clouds, and cosine palettes (*"I painted a Landscape with Mathematics"*, Shadertoy `4ttSWf`).
* **Hamid Naderi Yeganeh** — Parametric trigonometric line art (*"A Bird in Flight"*) and nested trigonometric/exponential pixel networks with analytic clamping.
* **INR & Neural Compression Research** — *SIREN* (Sitzmann et al., 2020), *FINER* (Liu et al., CVPR 2024), *COIN / COIN++* (Dupont et al., 2021–2022), *WIRE* (Saragadam et al., 2023), *Cool-Chic*, and *GaussianImage* (2D Gaussian Splatting).
