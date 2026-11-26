"""
EQIMG Engine: Bidirectional Painting <-> Mathematical Equation Engine
===================================================================
Universal mathematical image generation and inverse compression engine:
  1. Painting -> Equation (`encode` / `roundtrip`):
     - `trig`:     Instant (~0.02s) 100% pure closed-form 2D Cosine Trigonometric
                   series extracted via orthogonal 2D DCT. Zero neural weights!
     - `gaussian`: Closed-form rotated anisotropic 2D Gaussian brushstrokes + GLSL.
     - `finer`:    Multi-Scale Fourier-Lifted FINER INR (RFF + sin(w0*(|u|+1)*u))
                   for sharp typography, portraits, and fine textures + GLSL export.
     - `hybrid`:   Neuro-Symbolic 2-Stage Codec:
                   Stage 1: Human-readable 2D Cosine Macro-Equation (~0.02s)
                   Stage 2: Compact quantized Multi-Scale Fourier-FINER Residual

  2. ANY Equation -> Image (`decode`):
     Accepts pasted equations from EQIMG, Yeganeh, or arbitrary ChatGPT formulas:
       - Explicit RGB / H0,H1,H2 equations (`^`, implicit mult `8x`, `pi`, `e^x`)
       - Single scalar equations / bare expressions (`sin(10*(x^2+y^2))`)
         mapped via Inigo Quilez's cosine palette, Inferno, or Grayscale
       - Implicit curves (`(x^2 + y^2 - 1)^3 - x^2*y^3 = 0`) via |F| / |grad(F)|
       - Parametric segments/curves (`i = 1..500; x1 = ...` or `t = 0..2*pi; x = ...`)
       - Built-in Mandelbrot / Julia escape-time fractals
     Supports arbitrary zoom/pan viewports (xmin, xmax, ymin, ymax) and any resolution.
"""

from __future__ import annotations

import argparse
import ast
import base64
import io
import json
import math
import re
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import dctn
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim


def _try_import_torch():
    """Lazy-import PyTorch so equation decoding & trig encoding consume zero CUDA DLL pagefile."""
    try:
        import torch
        import torch.nn as nn
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        return torch, nn
    except Exception:
        return None, None


# ---------------------------------------------------------------------------
# Universal Math Syntax Normalizer & Safe AST Evaluator
# ---------------------------------------------------------------------------

def _np_smoothstep(e0: Any, e1: Any, x: Any) -> np.ndarray:
    t = np.clip((x - e0) / np.where(np.abs(e1 - e0) < 1e-12, 1e-12, (e1 - e0)), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _np_step(edge: Any, x: Any) -> np.ndarray:
    return (np.asarray(x) >= np.asarray(edge)).astype(np.float64)


def _np_mix(a: Any, b: Any, t: Any) -> np.ndarray:
    return a * (1.0 - t) + b * t


def _np_fract(x: Any) -> np.ndarray:
    return x - np.floor(x)


def _np_mod(a: Any, b: Any) -> np.ndarray:
    return np.mod(a, np.where(np.abs(b) < 1e-12, 1e-12, b))


def _np_yeganeh_clamp(x: Any) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    g1 = np.exp(-np.exp(np.clip(-1000.0 * x, -700.0, 700.0)))
    e2 = np.exp(-np.exp(np.clip(1000.0 * (x - 1.0), -700.0, 700.0)))
    ax = np.abs(x)
    safe = np.where((ax == 0.0) & (e2 == 0.0), 1.0, ax)
    return np.clip(np.floor(255.0 * g1 * np.power(safe, e2)), 0.0, 255.0) / 255.0


def _np_mandelbrot(cx: Any, cy: Any, max_iter: int = 80) -> np.ndarray:
    c = np.asarray(cx, dtype=np.float64) + 1j * np.asarray(cy, dtype=np.float64)
    z = np.zeros_like(c)
    smooth = np.zeros(c.shape, dtype=np.float64)
    active = np.ones(c.shape, dtype=bool)
    n_it = int(max_iter)
    for k in range(n_it):
        z[active] = z[active] * z[active] + c[active]
        escaped = active & (np.abs(z) > 4.0)
        if escaped.any():
            nu = np.log2(np.log(np.maximum(np.abs(z[escaped]), 1.0001)) / math.log(2.0) + 1e-9)
            smooth[escaped] = (k + 1.0 - nu) / n_it
            active[escaped] = False
        if not active.any():
            break
    return np.clip(smooth, 0.0, 1.0)


def _np_julia(zx0: Any, zy0: Any, cx: float = -0.745, cy: float = 0.186, max_iter: int = 80) -> np.ndarray:
    z = np.asarray(zx0, dtype=np.float64) + 1j * np.asarray(zy0, dtype=np.float64)
    c = complex(float(cx), float(cy))
    smooth = np.zeros(z.shape, dtype=np.float64)
    active = np.ones(z.shape, dtype=bool)
    n_it = int(max_iter)
    for k in range(n_it):
        z[active] = z[active] * z[active] + c
        escaped = active & (np.abs(z) > 4.0)
        if escaped.any():
            nu = np.log2(np.log(np.maximum(np.abs(z[escaped]), 1.0001)) / math.log(2.0) + 1e-9)
            smooth[escaped] = (k + 1.0 - nu) / n_it
            active[escaped] = False
        if not active.any():
            break
    return np.clip(smooth, 0.0, 1.0)


_SAFE_FUNCS: dict[str, Any] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "asin": lambda v: np.arcsin(np.clip(v, -1.0, 1.0)),
    "acos": lambda v: np.arccos(np.clip(v, -1.0, 1.0)),
    "arcsin": lambda v: np.arcsin(np.clip(v, -1.0, 1.0)),
    "arccos": lambda v: np.arccos(np.clip(v, -1.0, 1.0)),
    "atan": lambda *args: np.arctan2(args[0], args[1]) if len(args) == 2 else np.arctan(args[0]),
    "arctan": lambda *args: np.arctan2(args[0], args[1]) if len(args) == 2 else np.arctan(args[0]),
    "atan2": np.arctan2,
    "arctan2": np.arctan2,
    "sinh": lambda v: np.sinh(np.clip(v, -20.0, 20.0)),
    "cosh": lambda v: np.cosh(np.clip(v, -20.0, 20.0)),
    "tanh": np.tanh,
    "exp": lambda v: np.exp(np.clip(v, -700.0, 700.0)),
    "ln": lambda v: np.log(np.maximum(v, 1e-12)),
    "log": lambda v: np.log(np.maximum(v, 1e-12)),
    "log10": lambda v: np.log10(np.maximum(v, 1e-12)),
    "log2": lambda v: np.log2(np.maximum(v, 1e-12)),
    "abs": np.abs,
    "sign": np.sign,
    "sqrt": lambda v: np.sqrt(np.maximum(v, 0.0)),
    "floor": np.floor,
    "ceil": np.ceil,
    "round": np.round,
    "fract": _np_fract,
    "mod": _np_mod,
    "pow": np.power,
    "clip": np.clip,
    "clamp": np.clip,
    "min": np.minimum,
    "max": np.maximum,
    "mix": _np_mix,
    "lerp": _np_mix,
    "step": _np_step,
    "smoothstep": _np_smoothstep,
    "where": np.where,
    "yclamp": _np_yeganeh_clamp,
    "length": lambda a, b: np.sqrt(a * a + b * b),
    "mandelbrot": _np_mandelbrot,
    "julia": _np_julia,
}

_SAFE_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / np.where(np.abs(b) < 1e-12, 1e-12, b),
    ast.Mod: lambda a, b: np.mod(a, np.where(np.abs(b) < 1e-12, 1e-12, b)),
    ast.Pow: lambda a, b: np.power(a, b),
}

_SAFE_UNOPS = {
    ast.UAdd: lambda a: a,
    ast.USub: lambda a: -a,
}


def normalize_math_syntax(expr: str) -> str:
    """Convert common ChatGPT / textbook math notation into valid Python AST syntax."""
    s = expr.strip()
    s = s.replace("π", "pi").replace("×", "*").replace("·", "*").replace("−", "-").replace("÷", "/")
    s = s.replace("^", "**")
    s = re.sub(r"\be\s*\*\*\s*\(", "exp(", s)
    s = re.sub(r"\be\s*\*\*\s*([A-Za-z0-9_.]+)", r"exp(\1)", s)
    s = re.sub(r"(?<![A-Za-z_0-9.])(\d+(?:\.\d+)?)\s*([A-Za-z_(])", r"\1*\2", s)
    s = re.sub(r"\)\s*([A-Za-z0-9_(])", r")*\1", s)
    s = re.sub(r"(?<![A-Za-z_0-9])(\d+(?:\.\d+)?)\*([eE][+-]?\d+)", r"\1\2", s)
    return s


def safe_eval_math_expr(expr_str: str, env: dict[str, Any]) -> Any:
    norm = normalize_math_syntax(expr_str)
    tree = ast.parse(norm, mode="eval")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise ValueError(f"Unknown mathematical symbol '{node.id}'. Define it first, e.g. '{node.id} = ...'")
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            return _SAFE_BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNOPS:
            return _SAFE_UNOPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            lval, rval = _eval(node.left), _eval(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Gt):
                return lval > rval
            if isinstance(op, ast.GtE):
                return lval >= rval
            if isinstance(op, ast.Lt):
                return lval < rval
            if isinstance(op, ast.LtE):
                return lval <= rval
            raise ValueError(f"Unsupported comparison: {type(op).__name__}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if fname not in _SAFE_FUNCS:
                raise ValueError(f"Function '{fname}' not in math whitelist")
            args = [_eval(a) for a in node.args]
            return _SAFE_FUNCS[fname](*args)
        raise ValueError(f"Unsupported expression construct: {type(node).__name__}")

    return _eval(tree)


def apply_colormap(scalar: np.ndarray, palette: str = "cosine_iq") -> np.ndarray:
    arr = np.asarray(scalar, dtype=np.float64)
    lo, hi = float(np.nanpercentile(arr, 1)), float(np.nanpercentile(arr, 99))
    if hi - lo > 1e-8:
        t = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    else:
        t = np.clip(arr, 0.0, 1.0)

    if palette == "grayscale":
        return np.stack([t, t, t], axis=-1)
    if palette == "inferno":
        r = np.clip(1.6 * t - 0.1 + 0.35 * np.sin(math.pi * t), 0.0, 1.0)
        g = np.clip(1.25 * (t**1.8), 0.0, 1.0)
        b = np.clip(0.55 * np.sin(math.pi * t**0.7) + 0.75 * (t**4), 0.0, 1.0)
        return np.stack([r, g, b], axis=-1)
    a = np.array([0.50, 0.50, 0.50])
    b = np.array([0.50, 0.50, 0.50])
    c = np.array([1.00, 1.00, 1.00])
    d = np.array([0.00, 0.15, 0.35])
    ang = 2.0 * math.pi * (c[None, None, :] * t[..., None] + d[None, None, :])
    return np.clip(a + b * np.cos(ang), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Stage 1A: Exact Instant 2D Cosine Trigonometric Equation (Zero Neural Net!)
# ---------------------------------------------------------------------------

def fit_trig_dct_equation(
    target_01: np.ndarray,
    H: int,
    W: int,
    num_terms: int = 120,
    var_names: tuple[str, str, str] = ("R", "G", "B"),
) -> tuple[list[str], np.ndarray, str]:
    """
    Analytically decomposes each RGB channel into a closed-form 2D Cosine Series via DCT-II:
        f_c(x, y) = sum_{(u,v) in Top-K} alpha_{c,u,v} * cos(pi*u*sx) * cos(pi*v*sy)
    where sx = 0.5*(x + 1), sy = 0.5*(1 - y) map [-1, 1]^2 -> [0, 1]^2 continuously.

    Returns (equation_lines, reconstructed_flat_01, glsl_code).
    """
    img3 = target_01.reshape(H, W, 3).astype(np.float64)
    # 2D orthogonal DCT-II per channel
    coeffs = np.stack([dctn(img3[:, :, c], type=2, norm="ortho") for c in range(3)], axis=-1)
    # Rank (u, v) frequency pairs jointly by RGB energy so shared cos_x * cos_y factors are reused!
    energy = np.sum(coeffs**2, axis=-1)
    flat_order = np.argsort(-energy.ravel())[:num_terms]
    rows, cols = np.unravel_index(flat_order, (H, W))

    # Build continuous evaluation grid matching pixel-center DCT-II sampling:
    # At pixel j in 0..W-1, DCT-II evaluates cos(pi * u * (j + 0.5) / W).
    # Mapping x in [-1, 1] -> j+0.5 via s_x = (x + 1)/2 * ((W-1)/W) + 0.5/W matches exact pixel centers!
    xs_c = np.linspace(-1.0, 1.0, W, dtype=np.float64)
    ys_c = np.linspace(1.0, -1.0, H, dtype=np.float64)
    Xg, Yg = np.meshgrid(xs_c, ys_c)
    sx_grid = 0.5 * (Xg + 1.0) * ((W - 1.0) / W) + 0.5 / W
    sy_grid = 0.5 * (1.0 - Yg) * ((H - 1.0) / H) + 0.5 / H

    lines = [
        f"# Pure Closed-Form 2D Cosine Trigonometric Equation ({len(rows)} harmonic terms, progressive by energy)",
        f"sx = 0.5*(x + 1.0)*{(W - 1.0) / W:.6f} + {0.5 / W:.6f}",
        f"sy = 0.5*(1.0 - y)*{(H - 1.0) / H:.6f} + {0.5 / H:.6f}",
    ]

    used_u = sorted({int(v) for v in cols if v > 0})
    used_v = sorted({int(u) for u in rows if u > 0})
    for u in used_u:
        lines.append(f"cx{u} = cos({math.pi * u:.6f}*sx)")
    for v in used_v:
        lines.append(f"cy{v} = cos({math.pi * v:.6f}*sy)")

    r_terms: list[str] = []
    g_terms: list[str] = []
    b_terms: list[str] = []

    recon = np.zeros((H, W, 3), dtype=np.float64)
    scale_00 = 1.0 / math.sqrt(H * W)

    glsl_lines = [
        f"// Standalone Shadertoy GLSL from Closed-Form 2D Cosine Trigonometric Equation ({len(rows)} terms)",
        "void mainImage(out vec4 fragColor, in vec2 fragCoord) {",
        "    vec2 uv = fragCoord / iResolution.xy;",
        "    float sx = uv.x;",
        "    float sy = 1.0 - uv.y;",
        "    vec3 rgb = vec3(0.0);",
    ]

    for v, u in zip(rows, cols):
        v, u = int(v), int(u)
        norm_u = math.sqrt(1.0 / W) if u == 0 else math.sqrt(2.0 / W)
        norm_v = math.sqrt(1.0 / H) if v == 0 else math.sqrt(2.0 / H)
        a_rgb = coeffs[v, u] * norm_u * norm_v
        if np.max(np.abs(a_rgb)) < 1e-4:
            continue

        cx_term = np.ones_like(sx_grid) if u == 0 else np.cos(math.pi * u * sx_grid)
        cy_term = np.ones_like(sy_grid) if v == 0 else np.cos(math.pi * v * sy_grid)
        basis = cx_term * cy_term
        recon += basis[:, :, None] * a_rgb[None, None, :]

        if u == 0 and v == 0:
            sym = ""
            glsl_fac = "1.0"
        elif u == 0:
            sym = f"*cy{v}"
            glsl_fac = f"cos({math.pi * v:.5f}*sy)"
        elif v == 0:
            sym = f"*cx{u}"
            glsl_fac = f"cos({math.pi * u:.5f}*sx)"
        else:
            sym = f"*cx{u}*cy{v}"
            glsl_fac = f"cos({math.pi * u:.5f}*sx)*cos({math.pi * v:.5f}*sy)"

        if abs(a_rgb[0]) >= 1e-4:
            r_terms.append(f"{a_rgb[0]:+.5f}{sym}" if r_terms else f"{a_rgb[0]:.5f}{sym}")
        if abs(a_rgb[1]) >= 1e-4:
            g_terms.append(f"{a_rgb[1]:+.5f}{sym}" if g_terms else f"{a_rgb[1]:.5f}{sym}")
        if abs(a_rgb[2]) >= 1e-4:
            b_terms.append(f"{a_rgb[2]:+.5f}{sym}" if b_terms else f"{a_rgb[2]:.5f}{sym}")

        glsl_lines.append(f"    rgb += vec3({a_rgb[0]:.5f},{a_rgb[1]:.5f},{a_rgb[2]:.5f}) * ({glsl_fac});")

    lines.append(f"{var_names[0]} = " + (" ".join(r_terms) if r_terms else "0.0"))
    lines.append(f"{var_names[1]} = " + (" ".join(g_terms) if g_terms else "0.0"))
    lines.append(f"{var_names[2]} = " + (" ".join(b_terms) if b_terms else "0.0"))

    glsl_lines.append("    fragColor = vec4(clamp(rgb, 0.0, 1.0), 1.0);")
    glsl_lines.append("}")
    _ = scale_00
    return lines, recon.reshape(-1, 3).astype(np.float32), "\n".join(glsl_lines)


# ---------------------------------------------------------------------------
# Stage 1B: Explicit Closed-Form 2D Anisotropic Gaussian Equation (Lazy Torch)
# ---------------------------------------------------------------------------

def _make_gaussian_torch_model(torch, nn, num_gaussians: int, init_mean_color: np.ndarray):
    class GaussianPaintingModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_gaussians = num_gaussians
            self.c0 = nn.Parameter(torch.tensor(init_mean_color, dtype=torch.float32))
            self.lin = nn.Parameter(torch.zeros(2, 3))
            self.mu = nn.Parameter(torch.zeros(num_gaussians, 2))
            self.log_scale = nn.Parameter(torch.full((num_gaussians, 2), 1.5))
            self.theta = nn.Parameter(torch.zeros(num_gaussians))
            self.color = nn.Parameter(torch.zeros(num_gaussians, 3))

        def forward(self, xy, active_k: int | None = None):
            base = self.c0.unsqueeze(0) + xy @ self.lin
            k_lim = self.num_gaussians if active_k is None else active_k
            if k_lim <= 0:
                return base
            dx = xy[:, 0:1] - self.mu[:k_lim, 0:1].t()
            dy = xy[:, 1:2] - self.mu[:k_lim, 1:2].t()
            c = torch.cos(self.theta[:k_lim]).unsqueeze(0)
            s = torch.sin(self.theta[:k_lim]).unsqueeze(0)
            u = dx * c + dy * s
            v = -dx * s + dy * c
            sx = torch.exp(torch.clamp(self.log_scale[:k_lim, 0], -1.5, 5.2)).unsqueeze(0)
            sy = torch.exp(torch.clamp(self.log_scale[:k_lim, 1], -1.5, 5.2)).unsqueeze(0)
            basis = torch.exp(-0.5 * ((u * sx) ** 2 + (v * sy) ** 2))
            return base + basis @ self.color[:k_lim]

    return GaussianPaintingModel()


def fit_gaussian_equation(
    coords_np: np.ndarray,
    target_np01: np.ndarray,
    num_gaussians: int = 64,
    steps: int = 320,
    lr: float = 0.035,
    batch_size: int = 4096,
) -> dict[str, np.ndarray]:
    torch, nn = _try_import_torch()
    if torch is None:
        raise RuntimeError("PyTorch could not be loaded (Windows pagefile/DLL limit). Use `trig`, `finer`, or `hybrid` mode.")
    coords = torch.from_numpy(coords_np.astype(np.float32))
    target = torch.from_numpy(target_np01.astype(np.float32))
    mean_rgb = target.mean(dim=0).numpy()
    model = _make_gaussian_torch_model(torch, nn, num_gaussians, mean_rgb)
    N = coords.shape[0]
    bs = min(batch_size, N)

    torch.manual_seed(123)
    n_stages = 4
    per_stage = max(1, num_gaussians // n_stages)
    stage_steps = max(35, steps // (n_stages + 1))
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    active = 0
    for st in range(n_stages):
        nxt = num_gaussians if st == n_stages - 1 else min(num_gaussians, active + per_stage)
        with torch.no_grad():
            pred = model(coords, active_k=active)
            err = torch.sum((target - pred) ** 2, dim=-1) + 1e-8
            probs = err / err.sum()
            count = nxt - active
            chosen = torch.multinomial(probs, num_samples=count, replacement=(N < count))
            model.mu[active:nxt].copy_(coords[chosen])
            model.color[active:nxt].copy_((target[chosen] - pred[chosen]) * 0.75)
            model.log_scale[active:nxt].fill_(1.0 + 0.5 * st)
            model.theta[active:nxt].uniform_(-math.pi, math.pi)
        active = nxt
        for _ in range(stage_steps):
            idx = torch.randint(0, N, (bs,)) if bs < N else slice(None)
            opt.zero_grad()
            pred = model(coords[idx], active_k=active)
            loss = torch.mean((pred - target[idx]) ** 2) + 1e-5 * torch.mean(model.color[:active] ** 2)
            loss.backward()
            opt.step()

    polish_steps = max(60, steps // 3)
    opt_p = torch.optim.Adam(model.parameters(), lr=lr * 0.45)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=polish_steps, eta_min=lr * 0.05)
    for _ in range(polish_steps):
        idx = torch.randint(0, N, (bs,)) if bs < N else slice(None)
        opt_p.zero_grad()
        pred = model(coords[idx])
        loss = torch.mean((pred - target[idx]) ** 2) + 1e-5 * torch.mean(model.color**2)
        loss.backward()
        opt_p.step()
        sched.step()

    return {
        "c0": model.c0.detach().cpu().numpy(),
        "lin": model.lin.detach().cpu().numpy(),
        "mu": model.mu.detach().cpu().numpy(),
        "sc": np.exp(np.clip(model.log_scale.detach().cpu().numpy(), -1.5, 5.2)),
        "th": model.theta.detach().cpu().numpy(),
        "col": model.color.detach().cpu().numpy(),
    }


def format_gaussian_equation_lines(params: dict[str, np.ndarray]) -> list[str]:
    c0, lin, mu, sc, th, col = params["c0"], params["lin"], params["mu"], params["sc"], params["th"], params["col"]
    energy = np.sum(col**2, axis=1)
    order = np.argsort(-energy)

    lines = [
        "# Pure Closed-Form Analytical 2D Gaussian Painting Equation (progressive by energy)",
        f"# Terms: {len(order)} anisotropic rotated 2D Gaussians + linear field over (x, y) in [-1, 1]^2",
    ]
    r_terms = [f"{c0[0]:.4f}"]
    g_terms = [f"{c0[1]:.4f}"]
    b_terms = [f"{c0[2]:.4f}"]
    for ax_idx, ax_sym in enumerate(("x", "y")):
        if abs(lin[ax_idx, 0]) > 1e-4:
            r_terms.append(f"{lin[ax_idx, 0]:+.4f}*{ax_sym}")
        if abs(lin[ax_idx, 1]) > 1e-4:
            g_terms.append(f"{lin[ax_idx, 1]:+.4f}*{ax_sym}")
        if abs(lin[ax_idx, 2]) > 1e-4:
            b_terms.append(f"{lin[ax_idx, 2]:+.4f}*{ax_sym}")

    for idx, k in enumerate(order):
        cr, cg, cb = col[k]
        if max(abs(cr), abs(cg), abs(cb)) < 2e-3:
            continue
        mx, my = mu[k]
        sx, sy = sc[k]
        ct, st = math.cos(float(th[k])), math.sin(float(th[k]))
        dx_s = f"(x{-mx:+.4f})" if abs(mx) > 1e-4 else "x"
        dy_s = f"(y{-my:+.4f})" if abs(my) > 1e-4 else "y"
        u_s = f"({ct:.4f}*{dx_s}{st:+.4f}*{dy_s})"
        v_s = f"({-st:.4f}*{dx_s}{ct:+.4f}*{dy_s})"
        gname = f"g{idx}"
        lines.append(f"{gname} = exp(-0.5*(({sx:.3f}*{u_s})**2 + ({sy:.3f}*{v_s})**2))")
        if abs(cr) >= 2e-3:
            r_terms.append(f"{cr:+.4f}*{gname}")
        if abs(cg) >= 2e-3:
            g_terms.append(f"{cg:+.4f}*{gname}")
        if abs(cb) >= 2e-3:
            b_terms.append(f"{cb:+.4f}*{gname}")

    lines.append("R_base = " + " ".join(r_terms))
    lines.append("G_base = " + " ".join(g_terms))
    lines.append("B_base = " + " ".join(b_terms))
    return lines


def format_gaussian_glsl(params: dict[str, np.ndarray]) -> str:
    c0, lin, mu, sc, th, col = params["c0"], params["lin"], params["mu"], params["sc"], params["th"], params["col"]
    lines = [
        "// Standalone Shadertoy GLSL shader from Closed-Form 2D Gaussian Equation",
        "void mainImage(out vec4 fragColor, in vec2 fragCoord) {",
        "    vec2 uv = fragCoord / iResolution.xy;",
        "    float x = uv.x * 2.0 - 1.0;",
        "    float y = 1.0 - uv.y * 2.0;",
        f"    vec3 rgb = vec3({c0[0]:.5f},{c0[1]:.5f},{c0[2]:.5f}) + x*vec3({lin[0,0]:.5f},{lin[0,1]:.5f},{lin[0,2]:.5f}) + y*vec3({lin[1,0]:.5f},{lin[1,1]:.5f},{lin[1,2]:.5f});",
    ]
    for k in np.argsort(-np.sum(col**2, axis=1)):
        if np.max(np.abs(col[k])) < 2e-3:
            continue
        ct, st = math.cos(float(th[k])), math.sin(float(th[k]))
        lines.append(f"    {{ vec2 d = vec2(x - ({mu[k,0]:.4f}), y - ({mu[k,1]:.4f}));")
        lines.append(f"      float u = {ct:.4f}*d.x + {st:.4f}*d.y; float v = {-st:.4f}*d.x + {ct:.4f}*d.y;")
        lines.append(f"      float g = exp(-0.5*(({sc[k,0]:.3f}*u)*({sc[k,0]:.3f}*u) + ({sc[k,1]:.3f}*v)*({sc[k,1]:.3f}*v)));")
        lines.append(f"      rgb += g * vec3({col[k,0]:.5f}, {col[k,1]:.5f}, {col[k,2]:.5f}); }}")
    lines.append("    fragColor = vec4(clamp(rgb, 0.0, 1.0), 1.0);")
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Stage 2 Codec: Octave-Lifted FINER (Zero-Aliasing, Sharp, Pure-NumPy Decode)
# ---------------------------------------------------------------------------

_OCTAVES = (1.0, 2.0, 4.0, 8.0)


def _octave_lift_np(coords_np: np.ndarray) -> np.ndarray:
    xy = coords_np.astype(np.float32)
    feats = [xy]
    for k in _OCTAVES:
        ang = (k * math.pi) * xy
        feats.append(np.sin(ang))
        feats.append(np.cos(ang))
    return np.concatenate(feats, axis=-1)


def _fit_finer_numpy(
    coords_np: np.ndarray,
    target_np: np.ndarray,
    hidden_dim: int = 56,
    hidden_layers: int = 2,
    omega_0: float = 10.0,
    steps: int = 420,
    lr: float = 4.5e-3,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """Zero-PyTorch pure NumPy Adam trainer for Octave-FINER."""
    rng = np.random.default_rng(42)
    feats = _octave_lift_np(coords_np)
    in_dim = feats.shape[1]  # 18
    N = feats.shape[0]
    bs = min(batch_size, N)
    tgt = target_np.astype(np.float32)

    dims = [in_dim] + [hidden_dim] * hidden_layers + [3]
    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for i in range(len(dims) - 1):
        d_in, d_out = dims[i], dims[i + 1]
        b = math.sqrt(6.0 / d_in) / omega_0
        weights.append(rng.uniform(-b, b, size=(d_out, d_in)).astype(np.float32))
        if i == 0:
            biases.append(rng.uniform(-2.0, 2.0, size=(d_out,)).astype(np.float32))
        elif i == len(dims) - 2:
            biases.append(np.zeros((d_out,), dtype=np.float32))
        else:
            biases.append(rng.uniform(-b, b, size=(d_out,)).astype(np.float32))

    mw = [np.zeros_like(w) for w in weights]
    vw = [np.zeros_like(w) for w in weights]
    mb = [np.zeros_like(b) for b in biases]
    vb = [np.zeros_like(b) for b in biases]

    for step in range(1, steps + 1):
        idx = rng.integers(0, N, size=bs) if (bs < N and step < int(steps * 0.85)) else slice(None)
        xb = feats[idx]
        yb = tgt[idx]

        acts = [xb]
        pre_u = []
        scale_cache = []
        h = xb
        for i in range(hidden_layers):
            u = h @ weights[i].T + biases[i]
            sc = np.abs(u) + 1.0
            h = np.sin(omega_0 * sc * u)
            pre_u.append(u)
            scale_cache.append(sc)
            acts.append(h)
        out = h @ weights[-1].T + biases[-1]

        diff = out - yb
        grad = (2.0 / yb.shape[0]) * diff
        gw: list[np.ndarray] = [None] * len(weights)  # type: ignore
        gb: list[np.ndarray] = [None] * len(biases)   # type: ignore

        gw[-1] = grad.T @ acts[-1]
        gb[-1] = grad.sum(axis=0)
        grad = grad @ weights[-1]

        for i in range(hidden_layers - 1, -1, -1):
            u = pre_u[i]
            sc = scale_cache[i]
            d_sin = omega_0 * sc * np.cos(omega_0 * sc * u)
            du = grad * d_sin
            gw[i] = du.T @ acts[i]
            gb[i] = du.sum(axis=0)
            if i > 0:
                grad = du @ weights[i]

        cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        b1, b2, eps = 0.9, 0.999, 1e-8
        b1t = 1.0 - b1**step
        b2t = 1.0 - b2**step
        for i in range(len(weights)):
            mw[i] = b1 * mw[i] + (1.0 - b1) * gw[i]
            vw[i] = b2 * vw[i] + (1.0 - b2) * (gw[i] ** 2)
            weights[i] -= cur_lr * (mw[i] / b1t) / (np.sqrt(vw[i] / b2t) + eps)

            mb[i] = b1 * mb[i] + (1.0 - b1) * gb[i]
            vb[i] = b2 * vb[i] + (1.0 - b2) * (gb[i] ** 2)
            biases[i] -= cur_lr * (mb[i] / b1t) / (np.sqrt(vb[i] / b2t) + eps)

    return {"hd": hidden_dim, "hl": hidden_layers, "w0": omega_0, "weights": weights, "biases": biases}


def fit_finer_network(
    coords_np: np.ndarray,
    target_np: np.ndarray,
    H: int,
    W: int,
    hidden_dim: int = 56,
    hidden_layers: int = 2,
    omega_0: float = 10.0,
    steps: int = 420,
    lr: float = 4.2e-3,
    batch_size: int = 4096,
) -> dict[str, Any]:
    torch, nn = _try_import_torch()
    if torch is None:
        return _fit_finer_numpy(coords_np, target_np, hidden_dim, hidden_layers, omega_0, steps, lr, batch_size)

    feats_np = _octave_lift_np(coords_np)
    in_dim = feats_np.shape[1]

    class OctaveFinerLayer(nn.Module):
        def __init__(self, in_f: int, out_f: int, is_first: bool = False) -> None:
            super().__init__()
            self.linear = nn.Linear(in_f, out_f)
            with torch.no_grad():
                b = math.sqrt(6.0 / in_f) / omega_0
                self.linear.weight.uniform_(-b, b)
                if is_first:
                    self.linear.bias.uniform_(-2.0, 2.0)

        def forward(self, x):
            u = self.linear(x)
            return torch.sin(omega_0 * (torch.abs(u.detach()) + 1.0) * u)

    class OctaveFinerNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers = [OctaveFinerLayer(in_dim, hidden_dim, is_first=True)]
            for _ in range(hidden_layers - 1):
                layers.append(OctaveFinerLayer(hidden_dim, hidden_dim, is_first=False))
            self.hidden = nn.ModuleList(layers)
            self.head = nn.Linear(hidden_dim, 3)
            with torch.no_grad():
                b = math.sqrt(6.0 / hidden_dim) / omega_0
                self.head.weight.uniform_(-b, b)
                self.head.bias.zero_()

        def forward(self, x):
            h = x
            for layer in self.hidden:
                h = layer(h)
            return self.head(h)

    feats_t = torch.from_numpy(feats_np)
    target = torch.from_numpy(target_np.astype(np.float32))
    N = feats_t.shape[0]
    bs = min(batch_size, N)

    torch.manual_seed(42)
    model = OctaveFinerNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for step in range(steps):
        opt.zero_grad()
        if bs < N and step < int(steps * 0.85):
            idx = torch.randint(0, N, (bs,))
            pred = model(feats_t[idx])
            loss = torch.mean((pred - target[idx]) ** 2)
        else:
            pred = model(feats_t)
            mse = torch.mean((pred - target) ** 2)
            p_img = pred.reshape(H, W, 3)
            t_img = target.reshape(H, W, 3)
            grad_loss = torch.mean(torch.abs((p_img[:, 1:] - p_img[:, :-1]) - (t_img[:, 1:] - t_img[:, :-1]))) + torch.mean(
                torch.abs((p_img[1:, :] - p_img[:-1, :]) - (t_img[1:, :] - t_img[:-1, :]))
            )
            loss = mse + 0.04 * grad_loss
        loss.backward()
        opt.step()
        sched.step()

    linears = [l.linear for l in model.hidden] + [model.head]
    return {
        "hd": hidden_dim,
        "hl": hidden_layers,
        "w0": omega_0,
        "weights": [l.weight.detach().cpu().numpy().astype(np.float32) for l in linears],
        "biases": [l.bias.detach().cpu().numpy().astype(np.float32) for l in linears],
    }


def pack_finer_payload(model_dict: dict[str, Any]) -> str:
    meta = {
        "hd": model_dict["hd"],
        "hl": model_dict["hl"],
        "w0": model_dict["w0"],
        "t": [],
    }
    blob = bytearray()
    for w, b in zip(model_dict["weights"], model_dict["biases"]):
        max_abs = np.maximum(np.max(np.abs(w), axis=1, keepdims=True), 1e-8)
        sc = (max_abs / 127.0).astype(np.float16)
        q = np.clip(np.round(w / sc.astype(np.float32)), -127, 127).astype(np.int8)
        meta["t"].append(["q8", list(w.shape)])
        blob.extend(sc.tobytes())
        blob.extend(q.tobytes())

        bf16 = b.astype(np.float16)
        meta["t"].append(["f16", list(b.shape)])
        blob.extend(bf16.tobytes())

    hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    raw = len(hdr).to_bytes(2, "little") + hdr + bytes(blob)
    comp = zlib.compress(raw, level=9)
    return "EQIMG_FINER_V3:" + base64.b85encode(comp).decode("ascii")


def unpack_and_eval_finer(payload: str, coords_np: np.ndarray, chunk: int = 32768) -> np.ndarray:
    """100% pure-NumPy evaluator for EQIMG_FINER_V3 (requires zero PyTorch/CUDA DLLs!)."""
    b85 = payload.split("EQIMG_FINER_V3:", 1)[1].strip()
    raw = zlib.decompress(base64.b85decode(b85.encode("ascii")))
    hdr_len = int.from_bytes(raw[:2], "little")
    meta = json.loads(raw[2 : 2 + hdr_len].decode("utf-8"))
    buf = memoryview(raw)[2 + hdr_len :]

    offset = 0
    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for kind, shape in meta["t"]:
        if kind == "q8":
            sc_count = shape[0]
            sc = np.frombuffer(buf[offset : offset + sc_count * 2], dtype=np.float16).reshape(shape[0], 1).astype(np.float32)
            offset += sc_count * 2
            q_count = shape[0] * shape[1]
            q = np.frombuffer(buf[offset : offset + q_count], dtype=np.int8).reshape(shape).astype(np.float32)
            offset += q_count
            weights.append(q * sc)
        else:
            cnt = int(np.prod(shape))
            arr = np.frombuffer(buf[offset : offset + cnt * 2], dtype=np.float16).reshape(shape).astype(np.float32)
            offset += cnt * 2
            biases.append(arr)

    w0 = float(meta["w0"])
    n_hid = len(weights) - 1
    outs = []
    for i in range(0, coords_np.shape[0], chunk):
        h = _octave_lift_np(coords_np[i : i + chunk])
        for l_idx in range(n_hid):
            u = h @ weights[l_idx].T + biases[l_idx]
            h = np.sin(w0 * (np.abs(u) + 1.0) * u)
        outs.append(h @ weights[-1].T + biases[-1])
    return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# Stage 3 Codec: Continuous Multi-Scale Latent Grid + Micro-MLP (Cool-Chic Lite)
# ---------------------------------------------------------------------------

_GRID_SIZES = (8, 16, 32, 64)
_GRID_CHANS = 2


def fit_latent_grid_inr(
    coords_np: np.ndarray,
    target_np01: np.ndarray,
    H: int,
    W: int,
    steps: int = 360,
    lr: float = 1.5e-2,
    batch_size: int = 4096,
) -> dict[str, Any]:
    """
    Cool-Chic / Instant-NGP inspired continuous bilinear latent pyramid + tiny synthesis MLP.
    Localizes sharp typography & edges cleanly without global sine ringing.
    """
    torch, nn = _try_import_torch()
    if torch is None:
        raise RuntimeError("PyTorch required for latent_inr encoding (decoding is pure NumPy).")

    class GridSynthesisNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.grids = nn.ParameterList(
                [nn.Parameter(torch.randn(g, g, _GRID_CHANS) * 0.05) for g in _GRID_SIZES]
            )
            in_d = 2 + len(_GRID_SIZES) * _GRID_CHANS
            self.net = nn.Sequential(
                nn.Linear(in_d, 24),
                nn.SiLU(),
                nn.Linear(24, 24),
                nn.SiLU(),
                nn.Linear(24, 3),
            )

        def sample_feats(self, xy):
            feats = [xy]
            x01 = torch.clamp((xy[:, 0] + 1.0) * 0.5, 0.0, 1.0)
            y01 = torch.clamp((1.0 - xy[:, 1]) * 0.5, 0.0, 1.0)
            for grid, g_size in zip(self.grids, _GRID_SIZES):
                gx = x01 * (g_size - 1.0)
                gy = y01 * (g_size - 1.0)
                ix0 = torch.floor(gx).long()
                iy0 = torch.floor(gy).long()
                ix1 = torch.clamp(ix0 + 1, max=g_size - 1)
                iy1 = torch.clamp(iy0 + 1, max=g_size - 1)
                wx = (gx - ix0.float()).unsqueeze(-1)
                wy = (gy - iy0.float()).unsqueeze(-1)
                c00 = grid[iy0, ix0]
                c10 = grid[iy0, ix1]
                c01 = grid[iy1, ix0]
                c11 = grid[iy1, ix1]
                interp = (
                    c00 * (1.0 - wx) * (1.0 - wy)
                    + c10 * wx * (1.0 - wy)
                    + c01 * (1.0 - wx) * wy
                    + c11 * wx * wy
                )
                feats.append(interp)
            return torch.cat(feats, dim=-1)

        def forward(self, xy):
            return self.net(self.sample_feats(xy))

    coords = torch.from_numpy(coords_np.astype(np.float32))
    target = torch.from_numpy(target_np01.astype(np.float32))
    N = coords.shape[0]
    bs = min(batch_size, N)

    torch.manual_seed(42)
    model = GridSynthesisNet()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for step in range(steps):
        opt.zero_grad()
        if bs < N and step < int(steps * 0.85):
            idx = torch.randint(0, N, (bs,))
            pred = model(coords[idx])
            loss = torch.mean((pred - target[idx]) ** 2) + 0.03 * torch.mean(torch.abs(pred - target[idx]))
        else:
            pred = model(coords)
            mse = torch.mean((pred - target) ** 2)
            p_img = pred.reshape(H, W, 3)
            t_img = target.reshape(H, W, 3)
            grad_loss = torch.mean(torch.abs((p_img[:, 1:] - p_img[:, :-1]) - (t_img[:, 1:] - t_img[:, :-1]))) + torch.mean(
                torch.abs((p_img[1:, :] - p_img[:-1, :]) - (t_img[1:, :] - t_img[:-1, :]))
            )
            loss = mse + 0.04 * grad_loss
        loss.backward()
        opt.step()
        sched.step()

    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    return {
        "grids": [g.detach().cpu().numpy().astype(np.float32) for g in model.grids],
        "weights": [l.weight.detach().cpu().numpy().astype(np.float32) for l in linears],
        "biases": [l.bias.detach().cpu().numpy().astype(np.float32) for l in linears],
    }


def pack_grid_payload(model_dict: dict[str, Any]) -> str:
    meta = {"gs": list(_GRID_SIZES), "gc": _GRID_CHANS, "gt": [], "mt": []}
    blob = bytearray()
    for g in model_dict["grids"]:
        max_abs = max(float(np.max(np.abs(g))), 1e-8)
        sc = np.float16(max_abs / 127.0)
        q = np.clip(np.round(g / float(sc)), -127, 127).astype(np.int8)
        meta["gt"].append(list(g.shape))
        blob.extend(np.array([sc], dtype=np.float16).tobytes())
        blob.extend(q.tobytes())

    for w, b in zip(model_dict["weights"], model_dict["biases"]):
        max_abs = np.maximum(np.max(np.abs(w), axis=1, keepdims=True), 1e-8)
        sc = (max_abs / 127.0).astype(np.float16)
        q = np.clip(np.round(w / sc.astype(np.float32)), -127, 127).astype(np.int8)
        meta["mt"].append(["q8", list(w.shape)])
        blob.extend(sc.tobytes())
        blob.extend(q.tobytes())

        bf16 = b.astype(np.float16)
        meta["mt"].append(["f16", list(b.shape)])
        blob.extend(bf16.tobytes())

    hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    raw = len(hdr).to_bytes(2, "little") + hdr + bytes(blob)
    comp = zlib.compress(raw, level=9)
    return "EQIMG_GRID_V1:" + base64.b85encode(comp).decode("ascii")


def unpack_and_eval_grid(payload: str, coords_np: np.ndarray, chunk: int = 32768) -> np.ndarray:
    """100% pure-NumPy continuous bilinear evaluator for EQIMG_GRID_V1."""
    b85 = payload.split("EQIMG_GRID_V1:", 1)[1].strip()
    raw = zlib.decompress(base64.b85decode(b85.encode("ascii")))
    hdr_len = int.from_bytes(raw[:2], "little")
    meta = json.loads(raw[2 : 2 + hdr_len].decode("utf-8"))
    buf = memoryview(raw)[2 + hdr_len :]

    offset = 0
    grids: list[np.ndarray] = []
    for shape in meta["gt"]:
        sc = float(np.frombuffer(buf[offset : offset + 2], dtype=np.float16)[0])
        offset += 2
        cnt = int(np.prod(shape))
        q = np.frombuffer(buf[offset : offset + cnt], dtype=np.int8).reshape(shape).astype(np.float32)
        offset += cnt
        grids.append(q * sc)

    weights: list[np.ndarray] = []
    biases: list[np.ndarray] = []
    for kind, shape in meta["mt"]:
        if kind == "q8":
            sc_cnt = shape[0]
            sc = np.frombuffer(buf[offset : offset + sc_cnt * 2], dtype=np.float16).reshape(shape[0], 1).astype(np.float32)
            offset += sc_cnt * 2
            q_cnt = shape[0] * shape[1]
            q = np.frombuffer(buf[offset : offset + q_cnt], dtype=np.int8).reshape(shape).astype(np.float32)
            offset += q_cnt
            weights.append(q * sc)
        else:
            cnt = int(np.prod(shape))
            arr = np.frombuffer(buf[offset : offset + cnt * 2], dtype=np.float16).reshape(shape).astype(np.float32)
            offset += cnt * 2
            biases.append(arr)

    def _silu(u: np.ndarray) -> np.ndarray:
        return u / (1.0 + np.exp(-np.clip(u, -40.0, 40.0)))

    outs = []
    coords_f = coords_np.astype(np.float32)
    for i in range(0, coords_f.shape[0], chunk):
        xy = coords_f[i : i + chunk]
        x01 = np.clip((xy[:, 0] + 1.0) * 0.5, 0.0, 1.0)
        y01 = np.clip((1.0 - xy[:, 1]) * 0.5, 0.0, 1.0)
        feats = [xy]
        for g, g_size in zip(grids, meta["gs"]):
            gx = x01 * (g_size - 1.0)
            gy = y01 * (g_size - 1.0)
            ix0 = np.floor(gx).astype(np.int64)
            iy0 = np.floor(gy).astype(np.int64)
            ix1 = np.minimum(ix0 + 1, g_size - 1)
            iy1 = np.minimum(iy0 + 1, g_size - 1)
            wx = (gx - ix0)[:, None]
            wy = (gy - iy0)[:, None]
            interp = (
                g[iy0, ix0] * (1.0 - wx) * (1.0 - wy)
                + g[iy0, ix1] * wx * (1.0 - wy)
                + g[iy1, ix0] * (1.0 - wx) * wy
                + g[iy1, ix1] * wx * wy
            )
            feats.append(interp)
        h = np.concatenate(feats, axis=-1)
        for l_idx in range(len(weights) - 1):
            h = _silu(h @ weights[l_idx].T + biases[l_idx])
        outs.append(h @ weights[-1].T + biases[-1])
    return np.concatenate(outs, axis=0)


# ---------------------------------------------------------------------------
# Unified Encode & Universal Decode Pipeline
# ---------------------------------------------------------------------------

def make_grid_np(
    height: int,
    width: int,
    xmin: float = -1.0,
    xmax: float = 1.0,
    ymin: float = -1.0,
    ymax: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(xmin, xmax, width, dtype=np.float64)
    ys = np.linspace(ymax, ymin, height, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys)
    coords = np.stack([X.reshape(-1), Y.reshape(-1)], axis=-1)
    return X, Y, coords


def encode_image_to_equation(
    image_path: Path,
    mode: str = "hybrid",
    max_side: int = 160,
    num_gaussians: int = 64,
    trig_terms: int = 64,
    finer_dim: int = 56,
    finer_layers: int = 2,
    finer_steps: int = 420,
    omega_0: float = 10.0,
) -> tuple[str, dict]:
    img = Image.open(image_path).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)), Image.Resampling.LANCZOS)

    target_np = np.array(img)
    H, W, _ = target_np.shape
    target_01 = target_np.astype(np.float32) / 255.0
    _, _, coords = make_grid_np(H, W)
    t_flat = target_01.reshape(-1, 3)

    t0 = time.perf_counter()
    doc_lines = [
        f"# === EQIMG MATHEMATICAL PAINTING EQUATION (mode={mode}) ===",
        f"# Source dimensions: {W}x{H} | Domain: x in [-1, 1], y in [-1, 1] (top=+1, bottom=-1)",
        "# Paste this entire text back into the EQIMG Engine Decoder to reconstruct at ANY resolution.",
        f"@META width={W} height={H} mode={mode}",
        "",
    ]

    glsl_code = ""
    if mode == "trig":
        t_lines, _, glsl_code = fit_trig_dct_equation(t_flat, H, W, num_terms=max(trig_terms, 180), var_names=("R", "G", "B"))
        doc_lines.extend(t_lines)
    elif mode == "gaussian":
        g_model = fit_gaussian_equation(coords, t_flat, num_gaussians=num_gaussians, steps=max(260, finer_steps // 2))
        doc_lines.extend(format_gaussian_equation_lines(g_model))
        glsl_code = format_gaussian_glsl(g_model)
        doc_lines.extend(["R = R_base", "G = G_base", "B = B_base"])
    elif mode == "finer":
        f_model = fit_finer_network(
            coords,
            t_flat * 2.0 - 1.0,
            H=H,
            W=W,
            hidden_dim=finer_dim,
            hidden_layers=finer_layers,
            omega_0=omega_0,
            steps=finer_steps,
        )
        payload = pack_finer_payload(f_model)
        doc_lines.extend(
            [
                "# Multi-Scale Fourier-FINER Neural Equation (RFF + sin(w0*(|u|+1)*u))",
                f"@FINER {payload}",
                "R = 0.5 * FINER_R + 0.5",
                "G = 0.5 * FINER_G + 0.5",
                "B = 0.5 * FINER_B + 0.5",
            ]
        )
    elif mode == "hybrid":
        # Stage 1: Instant Closed-Form 2D Cosine Trigonometric Macro-Equation (0.02s!)
        t_lines, macro_pred, glsl_code = fit_trig_dct_equation(
            t_flat, H, W, num_terms=trig_terms, var_names=("R_base", "G_base", "B_base")
        )
        doc_lines.extend(t_lines)
        residual_target = t_flat - macro_pred
        # Stage 2: Fast Multi-Scale Fourier-FINER High-Frequency Detail Residual
        f_model = fit_finer_network(
            coords,
            residual_target,
            H=H,
            W=W,
            hidden_dim=finer_dim,
            hidden_layers=finer_layers,
            omega_0=omega_0,
            steps=finer_steps,
        )
        payload = pack_finer_payload(f_model)
        doc_lines.extend(
            [
                "",
                "# Stage 2: Multi-Scale Fourier-FINER Detail Residual",
                f"@FINER {payload}",
                "R = R_base + FINER_R",
                "G = G_base + FINER_G",
                "B = B_base + FINER_B",
            ]
        )
    elif mode == "latent_inr":
        # Stage 1: Instant Closed-Form 2D Cosine Macro Equation + Stage 2: Continuous Latent Pyramid
        t_lines, macro_pred, glsl_code = fit_trig_dct_equation(
            t_flat, H, W, num_terms=min(trig_terms, 48), var_names=("R_base", "G_base", "B_base")
        )
        doc_lines.extend(t_lines)
        residual_target = t_flat - macro_pred
        g_dict = fit_latent_grid_inr(coords, residual_target, H=H, W=W, steps=finer_steps)
        payload = pack_grid_payload(g_dict)
        doc_lines.extend(
            [
                "",
                "# Stage 2: Continuous Multi-Resolution Bilinear Latent Grid + Micro-MLP",
                f"@GRID {payload}",
                "R = R_base + GRID_R",
                "G = G_base + GRID_G",
                "B = B_base + GRID_B",
            ]
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    elapsed = time.perf_counter() - t0
    eq_text = "\n".join(doc_lines) + "\n"

    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    stats = {
        "mode": mode,
        "encoded_shape": f"{W}x{H}",
        "encode_sec": round(elapsed, 2),
        "raw_rgb_bytes": int(H * W * 3),
        "png_bytes": len(png_buf.getvalue()),
        "equation_text_bytes": len(eq_text.encode("utf-8")),
        "equation_zlib_bytes": len(zlib.compress(eq_text.encode("utf-8"), level=9)),
        "glsl_available": bool(glsl_code),
    }
    if glsl_code:
        stats["glsl_preview"] = glsl_code
    return eq_text, stats


def _render_parametric_lines(
    math_lines: list[str],
    W: int,
    H: int,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> Image.Image | None:
    range_match = None
    filtered: list[str] = []
    env: dict[str, Any] = {"pi": math.pi, "e": math.e}

    for raw in math_lines:
        clean = raw.split("#", 1)[0].strip()
        if not clean:
            continue
        m = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.+?)\.\.(.+)$", clean)
        if m:
            range_match = (m.group(1), m.group(2), m.group(3))
        else:
            filtered.append(clean)

    if range_match is None:
        return None

    param_name, lo_str, hi_str = range_match
    rem_lines: list[str] = []
    for line in filtered:
        if "=" in line:
            lhs, rhs = line.split("=", 1)
            lhs_clean = re.sub(r"\([^)]*\)$", "", lhs.strip())
            if lhs_clean not in ("x", "y", "x1", "y1", "x2", "y2") and param_name not in rhs:
                try:
                    env[lhs_clean] = safe_eval_math_expr(rhs, env)
                    continue
                except Exception:
                    pass
        rem_lines.append(line)

    lo_v = float(safe_eval_math_expr(lo_str, env))
    hi_v = float(safe_eval_math_expr(hi_str, env))
    if param_name in ("i", "k", "n") and abs(lo_v - round(lo_v)) < 1e-6 and abs(hi_v - round(hi_v)) < 1e-6 and (hi_v - lo_v) >= 5:
        param_vals = np.arange(round(lo_v), round(hi_v) + 1, dtype=np.float64)
    else:
        param_vals = np.linspace(lo_v, hi_v, 4000, dtype=np.float64)

    env[param_name] = param_vals
    for line in rem_lines:
        if "=" not in line:
            continue
        lhs, rhs = line.split("=", 1)
        lhs_clean = re.sub(r"\([^)]*\)$", "", lhs.strip())
        env[lhs_clean] = safe_eval_math_expr(rhs, env)

    ss = 2
    img = Image.new("RGB", (W * ss, H * ss), (250, 248, 242))
    draw = ImageDraw.Draw(img)

    def to_px(px_x: np.ndarray, px_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sx = (px_x - xmin) / max(xmax - xmin, 1e-9) * (W * ss - 1)
        sy = (ymax - px_y) / max(ymax - ymin, 1e-9) * (H * ss - 1)
        return sx, sy

    if all(k in env for k in ("x1", "y1", "x2", "y2")):
        sx1, sy1 = to_px(
            np.broadcast_to(np.asarray(env["x1"], dtype=np.float64), param_vals.shape),
            np.broadcast_to(np.asarray(env["y1"], dtype=np.float64), param_vals.shape),
        )
        sx2, sy2 = to_px(
            np.broadcast_to(np.asarray(env["x2"], dtype=np.float64), param_vals.shape),
            np.broadcast_to(np.asarray(env["y2"], dtype=np.float64), param_vals.shape),
        )
        for a, b, c, d in zip(sx1, sy1, sx2, sy2):
            draw.line([(float(a), float(b)), (float(c), float(d))], fill=(18, 24, 39), width=2)
    elif "x" in env and "y" in env:
        sx, sy = to_px(
            np.broadcast_to(np.asarray(env["x"], dtype=np.float64), param_vals.shape),
            np.broadcast_to(np.asarray(env["y"], dtype=np.float64), param_vals.shape),
        )
        pts = [(float(a), float(b)) for a, b in zip(sx, sy)]
        draw.line(pts, fill=(37, 99, 235), width=3)
    else:
        raise ValueError("Parametric equation must define (x1, y1, x2, y2) or (x, y).")

    return img.resize((W, H), Image.Resampling.LANCZOS)


def decode_equation_to_image(
    eq_text: str,
    width: int | None = None,
    height: int | None = None,
    xmin: float = -1.0,
    xmax: float = 1.0,
    ymin: float = -1.0,
    ymax: float = 1.0,
    palette: str = "cosine_iq",
) -> Image.Image:
    stripped = eq_text.strip()
    if stripped.startswith("{") and ("\"mode\"" in stripped or "\"psnr_db\"" in stripped):
        raise ValueError(
            "You pasted the JSON statistics summary instead of the mathematical equation! "
            "Copy the equation text from the 'Generated Equation' tab (starting with # === EQIMG ... ===) or click 'Send Equation to Live Engine'."
        )

    meta_w, meta_h = 512, 512
    finer_payload = None
    grid_payload = None
    math_lines: list[str] = []

    for raw in eq_text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith("@META"):
            for tok in s.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k == "width":
                        meta_w = int(v)
                    elif k == "height":
                        meta_h = int(v)
        elif s.startswith("@FINER"):
            finer_payload = s.split(None, 1)[1]
        elif s.startswith("@GRID"):
            grid_payload = s.split(None, 1)[1]
        elif not s.startswith("#") and not s.startswith("//"):
            for part in s.split(";"):
                p = part.strip()
                if p:
                    math_lines.append(p)

    W = width or meta_w
    H = height or meta_h

    param_img = _render_parametric_lines(math_lines, W, H, xmin, xmax, ymin, ymax)
    if param_img is not None:
        return param_img

    X, Y, coords = make_grid_np(H, W, xmin=xmin, xmax=xmax, ymin=ymin, ymax=ymax)
    env: dict[str, Any] = {
        "x": X,
        "y": Y,
        "pi": math.pi,
        "e": math.e,
        "r": np.sqrt(X * X + Y * Y),
        "theta": np.arctan2(Y, X),
    }
    if finer_payload is not None:
        finer_out = unpack_and_eval_finer(finer_payload, coords).reshape(H, W, 3)
        env["FINER_R"] = finer_out[:, :, 0]
        env["FINER_G"] = finer_out[:, :, 1]
        env["FINER_B"] = finer_out[:, :, 2]
    if grid_payload is not None:
        grid_out = unpack_and_eval_grid(grid_payload, coords).reshape(H, W, 3)
        env["GRID_R"] = grid_out[:, :, 0]
        env["GRID_G"] = grid_out[:, :, 1]
        env["GRID_B"] = grid_out[:, :, 2]

    last_var: str | None = None
    implicit_fields: list[np.ndarray] = []

    for line in math_lines:
        clean = line.split("#", 1)[0].strip()
        if not clean:
            continue
        if "=" in clean:
            lhs, rhs = clean.split("=", 1)
            lhs_raw = lhs.strip()
            lhs_var = re.sub(r"\([^)]*\)$", "", lhs_raw).strip()
            if not re.match(r"^[A-Za-z_]\w*$", lhs_var):
                f_val = safe_eval_math_expr(f"({lhs_raw}) - ({rhs})", env)
                implicit_fields.append(np.asarray(f_val, dtype=np.float64))
            else:
                val = safe_eval_math_expr(rhs, env)
                env[lhs_var] = val
                last_var = lhs_var
        else:
            env["_EXPR_OUT"] = safe_eval_math_expr(clean, env)
            last_var = "_EXPR_OUT"

    for key_set in (("R", "G", "B"), ("r", "g", "b"), ("H0", "H1", "H2")):
        if all(k in env for k in key_set):
            chans = [np.broadcast_to(np.asarray(env[k], dtype=np.float64), X.shape) for k in key_set]
            rgb = np.stack(chans, axis=-1)
            if float(np.nanmax(rgb)) > 2.5:
                rgb = rgb / 255.0
            rgb01 = np.clip(rgb, 0.0, 1.0)
            return Image.fromarray((rgb01 * 255.0).round().astype(np.uint8))

    if implicit_fields:
        canvas = np.full((H, W, 3), 0.05, dtype=np.float64)
        px_scale = max(xmax - xmin, ymax - ymin) / max(W, H)
        for F in implicit_fields:
            gy, gx = np.gradient(F, px_scale)
            gmag = np.sqrt(gx * gx + gy * gy) + 1e-8
            dist = np.abs(F) / gmag
            line_alpha = np.exp(-((dist / (1.8 * px_scale)) ** 2))
            glow = 0.45 * np.exp(-dist / (10.0 * px_scale))
            inside = np.where(F < 0, 0.14, 0.0)
            canvas[..., 0] += line_alpha * 1.00 + glow * 0.95 + inside * 0.75
            canvas[..., 1] += line_alpha * 0.42 + glow * 0.25 + inside * 0.15
            canvas[..., 2] += line_alpha * 0.65 + glow * 0.45 + inside * 0.35
        return Image.fromarray((np.clip(canvas, 0.0, 1.0) * 255.0).round().astype(np.uint8))

    for k in ("z", "f", "F", "_EXPR_OUT", last_var):
        if k and k in env and k not in ("x", "y"):
            scalar = np.broadcast_to(np.asarray(env[k], dtype=np.float64), X.shape)
            rgb01 = apply_colormap(scalar, palette=palette)
            return Image.fromarray((rgb01 * 255.0).round().astype(np.uint8))

    raise ValueError("Could not identify output equation. Provide R/G/B, scalar f(x,y), implicit curve LHS = RHS, or parametric x(t), y(t).")


def main() -> None:
    parser = argparse.ArgumentParser(description="EQIMG Bidirectional Equation <-> Image Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode", help="Encode an image into a pasteable equation")
    p_enc.add_argument("--input", type=Path, required=True)
    p_enc.add_argument("--mode", choices=["trig", "gaussian", "finer", "hybrid", "latent_inr"], default="hybrid")
    p_enc.add_argument("--max-side", type=int, default=160)
    p_enc.add_argument("--gaussians", type=int, default=64)
    p_enc.add_argument("--trig-terms", type=int, default=64)
    p_enc.add_argument("--finer-dim", type=int, default=56)
    p_enc.add_argument("--steps", type=int, default=420)
    p_enc.add_argument("--out", type=Path, required=True)

    p_dec = sub.add_parser("decode", help="Decode ONLY from a pasted equation file or string")
    p_dec.add_argument("--eq-file", type=Path)
    p_dec.add_argument("--paste", type=str)
    p_dec.add_argument("--width", type=int, default=None)
    p_dec.add_argument("--height", type=int, default=None)
    p_dec.add_argument("--palette", default="cosine_iq", choices=["cosine_iq", "inferno", "grayscale"])
    p_dec.add_argument("--out", type=Path, required=True)

    p_rt = sub.add_parser("roundtrip", help="Encode -> save equation -> decode from equation at 1x/2x/4x")
    p_rt.add_argument("--input", type=Path, required=True)
    p_rt.add_argument("--mode", choices=["trig", "gaussian", "finer", "hybrid", "latent_inr"], default="hybrid")
    p_rt.add_argument("--max-side", type=int, default=160)
    p_rt.add_argument("--gaussians", type=int, default=64)
    p_rt.add_argument("--trig-terms", type=int, default=64)
    p_rt.add_argument("--finer-dim", type=int, default=56)
    p_rt.add_argument("--steps", type=int, default=420)
    p_rt.add_argument("--out-dir", type=Path, required=True)

    args = parser.parse_args()

    if args.cmd == "encode":
        eq_text, stats = encode_image_to_equation(
            args.input,
            mode=args.mode,
            max_side=args.max_side,
            num_gaussians=args.gaussians,
            trig_terms=args.trig_terms,
            finer_dim=args.finer_dim,
            finer_steps=args.steps,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(eq_text, encoding="utf-8")
        glsl = stats.pop("glsl_preview", None)
        if glsl:
            args.out.with_suffix(".glsl").write_text(glsl, encoding="utf-8")
        print(json.dumps(stats, indent=2))

    elif args.cmd == "decode":
        eq_text = args.paste if args.paste else args.eq_file.read_text(encoding="utf-8")
        img = decode_equation_to_image(eq_text, width=args.width, height=args.height, palette=args.palette)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        img.save(args.out)
        print(f"Decoded image from equation -> {args.out} ({img.width}x{img.height})")

    elif args.cmd == "roundtrip":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        eq_text, stats = encode_image_to_equation(
            args.input,
            mode=args.mode,
            max_side=args.max_side,
            num_gaussians=args.gaussians,
            trig_terms=args.trig_terms,
            finer_dim=args.finer_dim,
            finer_steps=args.steps,
        )
        eq_path = args.out_dir / f"painting_{args.mode}.eqimg.txt"
        eq_path.write_text(eq_text, encoding="utf-8")
        glsl = stats.pop("glsl_preview", None)
        if glsl:
            (args.out_dir / f"painting_{args.mode}.glsl").write_text(glsl, encoding="utf-8")

        pasted_eq = eq_path.read_text(encoding="utf-8")
        recon_1x = decode_equation_to_image(pasted_eq)
        W, H = recon_1x.size
        recon_2x = decode_equation_to_image(pasted_eq, width=W * 2, height=H * 2)
        recon_4x = decode_equation_to_image(pasted_eq, width=W * 4, height=H * 4)

        ref = Image.open(args.input).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        stats["psnr_db"] = round(float(calc_psnr(np.array(ref), np.array(recon_1x), data_range=255)), 2)
        stats["ssim"] = round(float(calc_ssim(np.array(ref), np.array(recon_1x), channel_axis=-1, data_range=255)), 4)
        stats["ratio_vs_raw"] = round(stats["raw_rgb_bytes"] / stats["equation_zlib_bytes"], 2)
        stats["ratio_vs_png"] = round(stats["png_bytes"] / stats["equation_zlib_bytes"], 2)
        stats["bpp"] = round((stats["equation_zlib_bytes"] * 8.0) / (W * H), 3)

        ref.save(args.out_dir / "target_ref.png")
        recon_1x.save(args.out_dir / f"decoded_{args.mode}_1x.png")
        recon_2x.save(args.out_dir / f"decoded_{args.mode}_2x.png")
        recon_4x.save(args.out_dir / f"decoded_{args.mode}_4x.png")
        (args.out_dir / f"stats_{args.mode}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
