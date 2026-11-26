# Equation-to-Image & Inverse Mathematical Compression Lab

Research, architectural reference, and runnable prototypes exploring **equation-based image generation and compression** — mapping continuous coordinates $(x, y) \in [-1, 1]^2 \to (R, G, B)$ via analytical equations, GPU shaders, Implicit Neural Representations (SIREN/FINER), and a bidirectional `Image <-> Equation` engine.

## Workspace Layout

- `references/iquilez_landscape_transcript.md` — Full chapter-indexed transcript and mathematical breakdown of Iñigo Quilez's *"I painted a Landscape with Mathematics"* (`BFld4EBO2RE` / Shadertoy `4ttSWf`) plus ARTpublika interview insights.
- `prototypes/yeganeh_painting.py` — Generates Hamid Naderi Yeganeh's exact 500-segment *"A Bird in Flight"* plus a full-color pixel-by-pixel mathematical painting using his double-exponential smooth quantizer $F(x)$ and exports a pasteable `.eqimg.txt` equation.
- `prototypes/quilez_landscape.glsl` — Standalone Shadertoy GLSL shader implementing piecewise $C^1$ value noise, Pythagorean `(3,4,5)` fBm rotations, chain-rule cliff sculpting, soft shadow penumbras, 3-channel Beer-Lambert atmosphere, gridded ellipsoid tree SDFs, and low-pass gradient volumetric clouds.
- `prototypes/quilez_landscape_preview.py` — Vectorized PyTorch CPU renderer for the Quilez landscape math.
- `prototypes/siren_inr_compression.py` — PyTorch benchmark comparing **SIREN** vs. **FINER**, logging raw/PNG vs. quantized (`int8`+`fp16`+`zlib`) sizes, BPP, PSNR, SSIM, $2\times$/$4\times$ super-resolution, and Shadertoy GLSL export.
- `prototypes/symbolic_regression_patch.py` — Differentiable Equation Learner (EQL) + SymPy symbolic formula extraction experiment.
- `engine/eqimg_engine.py` — Bidirectional **Image $\leftrightarrow$ Equation** prototype (`encode`, `decode`, `roundtrip`) supporting pure closed-form `gaussian`, compiled `finer`, neuro-symbolic `hybrid` (Gaussian macro-equation + FINER residual), and raw Yeganeh math formulas via a safe AST evaluator.
