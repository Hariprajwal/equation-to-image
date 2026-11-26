"""
EQIMG Engine: Bidirectional Painting <-> Mathematical Equation Engine
===================================================================
Universal mathematical image generation and inverse compression engine:
  1. Painting -> Equation (`encode` / `roundtrip`):
     - `gaussian`: 100% pure closed-form analytical 2D Gaussian + linear field equations
     - `finer`:    Quantized FINER (sin(w0*(|u|+1)*u)) variable-periodic INR
     - `hybrid`:   Neuro-Symbolic 2-Stage Codec (closed-form Gaussian Macro-Equation
                   + quantized FINER edge-aware residual + Shadertoy GLSL export)

  2. ANY Equation -> Image (`decode`):
     Accepts pasted equations from EQIMG, Yeganeh, or arbitrary ChatGPT formulas:
       - Explicit RGB / H0,H1,H2 equations (with `^`, implicit mult `2x`, `pi`, `e^x`)
       - Single scalar equations / bare expressions (e.g. `sin(10*(x^2+y^2))`)
         mapped via Inigo Quilez's cosine palette or inferno/viridis/grayscale
       - Implicit curve equations (`(x^2 + y^2 - 1)^3 - x^2*y^3 = 0`) rendered via
         screen-space SDF gradient normalization |F| / |grad(F)|
       - Parametric line-segment / curve equations (`i = 1..500; x1 = ...; y1 = ...; x2 = ...; y2 = ...`
         or `t = 0..2*pi; x = ...; y = ...`)
       - Mandelbrot / Julia escape-time built-ins (`mandelbrot(x, y, 80)`)
     Supports arbitrary zoom/pan viewports (xmin, xmax, ymin, ymax) and any output resolution.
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
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim

# Limit thread contention on tiny coordinate MLPs on Windows CPU
torch.set_num_threads(min(4, max(1, torch.get_num_threads())))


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
            # Smooth continuous iteration count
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
    """Convert common ChatGPT / textbook / LaTeX-lite math notation into valid Python AST syntax."""
    s = expr.strip()
    s = s.replace("π", "pi").replace("×", "*").replace("·", "*").replace("−", "-").replace("÷", "/")
    s = s.replace("^", "**")
    # Convert e**(...) or e**x -> exp(...)
    s = re.sub(r"\be\s*\*\*\s*\(", "exp(", s)
    s = re.sub(r"\be\s*\*\*\s*([A-Za-z0-9_.]+)", r"exp(\1)", s)
    # Implicit multiplication: 2x -> 2*x, 2(x+1) -> 2*(x+1), )x -> )*x, )( -> )*(
    # Negative lookbehind keeps atan2(, log2(, log10(, x1 intact!
    s = re.sub(r"(?<![A-Za-z_0-9.])(\d+(?:\.\d+)?)\s*([A-Za-z_(])", r"\1*\2", s)
    s = re.sub(r"\)\s*([A-Za-z0-9_(])", r")*\1", s)
    # Restore scientific notation like 1e-05 -> 1*e-05 back to 1e-05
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
    """Map an arbitrary scalar field to rich RGB [0, 1] using Inigo Quilez's cosine palette or perceptual maps."""
    arr = np.asarray(scalar, dtype=np.float64)
    lo, hi = float(np.nanpercentile(arr, 1)), float(np.nanpercentile(arr, 99))
    if hi - lo > 1e-8:
        t = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    else:
        t = np.clip(arr, 0.0, 1.0)

    if palette == "grayscale":
        return np.stack([t, t, t], axis=-1)
    if palette == "inferno":
        # Smooth analytical approximation to Inferno colormap
        r = np.clip(1.6 * t - 0.1 + 0.35 * np.sin(math.pi * t), 0.0, 1.0)
        g = np.clip(1.25 * (t**1.8), 0.0, 1.0)
        b = np.clip(0.55 * np.sin(math.pi * t**0.7) + 0.75 * (t**4), 0.0, 1.0)
        return np.stack([r, g, b], axis=-1)
    # Default: Inigo Quilez Cosine Palette: a + b * cos(2*pi*(c*t + d))
    a = np.array([0.50, 0.50, 0.50])
    b = np.array([0.50, 0.50, 0.50])
    c = np.array([1.00, 1.00, 1.00])
    d = np.array([0.00, 0.15, 0.35])
    ang = 2.0 * math.pi * (c[None, None, :] * t[..., None] + d[None, None, :])
    return np.clip(a + b * np.cos(ang), 0.0, 1.0)


# ---------------------------------------------------------------------------
# Stage 1 Codec: Explicit Closed-Form 2D Anisotropic Gaussian Equation
# ---------------------------------------------------------------------------

class GaussianPaintingModel(nn.Module):
    """
    Explicit analytical painting formula (rotated anisotropic 2D Gaussians + linear field):
        f(x, y) = c0 + a1*x + a2*y + sum_{k=1..K} c_k * exp(-0.5 * ((u_k * sx_k)^2 + (v_k * sy_k)^2))
    """

    def __init__(self, num_gaussians: int, init_mean_color: np.ndarray) -> None:
        super().__init__()
        self.num_gaussians = num_gaussians
        self.c0 = nn.Parameter(torch.tensor(init_mean_color, dtype=torch.float32))
        self.lin = nn.Parameter(torch.zeros(2, 3))
        self.mu = nn.Parameter(torch.zeros(num_gaussians, 2))
        self.log_scale = nn.Parameter(torch.full((num_gaussians, 2), 1.5))
        self.theta = nn.Parameter(torch.zeros(num_gaussians))
        self.color = nn.Parameter(torch.zeros(num_gaussians, 3))

    def forward(self, xy: torch.Tensor, active_k: int | None = None) -> torch.Tensor:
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


def fit_gaussian_equation(
    coords_np: np.ndarray,
    target_np01: np.ndarray,
    num_gaussians: int = 64,
    steps: int = 420,
    lr: float = 0.032,
    batch_size: int = 4096,
) -> GaussianPaintingModel:
    """4-stage coarse-to-fine residual pursuit + mini-batch joint Adam refinement."""
    coords = torch.from_numpy(coords_np.astype(np.float32))
    target = torch.from_numpy(target_np01.astype(np.float32))
    mean_rgb = target.mean(dim=0).numpy()
    model = GaussianPaintingModel(num_gaussians, mean_rgb)
    N = coords.shape[0]
    bs = min(batch_size, N)

    torch.manual_seed(123)
    n_stages = 4
    per_stage = max(1, num_gaussians // n_stages)
    stage_steps = max(45, steps // (n_stages + 1))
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
            model.log_scale[active:nxt].fill_(1.0 + 0.45 * st)
            model.theta[active:nxt].uniform_(-math.pi, math.pi)
        active = nxt
        for _ in range(stage_steps):
            idx = torch.randint(0, N, (bs,)) if bs < N else slice(None)
            opt.zero_grad()
            pred = model(coords[idx], active_k=active)
            loss = torch.mean((pred - target[idx]) ** 2) + 1e-5 * torch.mean(model.color[:active] ** 2)
            loss.backward()
            opt.step()

    polish_steps = max(80, steps // 3)
    opt_p = torch.optim.Adam(model.parameters(), lr=lr * 0.45)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_p, T_max=polish_steps, eta_min=lr * 0.04)
    for _ in range(polish_steps):
        idx = torch.randint(0, N, (bs,)) if bs < N else slice(None)
        opt_p.zero_grad()
        pred = model(coords[idx])
        loss = torch.mean((pred - target[idx]) ** 2) + 1e-5 * torch.mean(model.color**2)
        loss.backward()
        opt_p.step()
        sched.step()
    return model


def format_gaussian_equation_lines(model: GaussianPaintingModel) -> list[str]:
    """Serializes GaussianPaintingModel into pure, human-readable mathematical expressions."""
    c0 = model.c0.detach().cpu().numpy()
    lin = model.lin.detach().cpu().numpy()
    mu = model.mu.detach().cpu().numpy()
    sc = np.exp(np.clip(model.log_scale.detach().cpu().numpy(), -1.5, 5.2))
    th = model.theta.detach().cpu().numpy()
    col = model.color.detach().cpu().numpy()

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


def format_gaussian_glsl(model: GaussianPaintingModel) -> str:
    """Exports the closed-form Gaussian equation as a Shadertoy GLSL shader."""
    c0 = model.c0.detach().cpu().numpy()
    lin = model.lin.detach().cpu().numpy()
    mu = model.mu.detach().cpu().numpy()
    sc = np.exp(np.clip(model.log_scale.detach().cpu().numpy(), -1.5, 5.2))
    th = model.theta.detach().cpu().numpy()
    col = model.color.detach().cpu().numpy()
    lines = [
        "// Standalone Shadertoy GLSL shader from Closed-Form 2D Gaussian Equation",
        "void mainImage(out vec4 fragColor, in vec2 fragCoord) {",
        "    vec2 uv = fragCoord / iResolution.xy;",
        "    float x = uv.x * 2.0 - 1.0;",
        "    float y = uv.y * 2.0 - 1.0;",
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
# Stage 2 Codec: Quantized FINER Variable-Periodic Residual / Full Network
# ---------------------------------------------------------------------------

class FinerLayer(nn.Module):
    def __init__(self, in_f: int, out_f: int, is_first: bool = False, omega_0: float = 20.0, fbs: float = 2.5) -> None:
        super().__init__()
        self.omega_0 = omega_0
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1.0 / in_f, 1.0 / in_f)
                self.linear.bias.uniform_(-fbs, fbs)
            else:
                b = math.sqrt(6.0 / in_f) / omega_0
                self.linear.weight.uniform_(-b, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.linear(x)
        return torch.sin(self.omega_0 * (torch.abs(u.detach()) + 1.0) * u)


class FinerNet(nn.Module):
    def __init__(self, hidden_dim: int = 36, hidden_layers: int = 3, omega_0: float = 20.0) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.omega_0 = omega_0
        layers = [FinerLayer(2, hidden_dim, is_first=True, omega_0=omega_0)]
        for _ in range(hidden_layers - 1):
            layers.append(FinerLayer(hidden_dim, hidden_dim, is_first=False, omega_0=omega_0))
        self.hidden = nn.ModuleList(layers)
        self.head = nn.Linear(hidden_dim, 3)
        with torch.no_grad():
            b = math.sqrt(6.0 / hidden_dim) / omega_0
            self.head.weight.uniform_(-b, b)
            self.head.bias.zero_()

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        h = xy
        for layer in self.hidden:
            h = layer(h)
        return self.head(h)


def fit_finer_network(
    coords_np: np.ndarray,
    target_np: np.ndarray,
    H: int,
    W: int,
    hidden_dim: int = 36,
    hidden_layers: int = 3,
    omega_0: float = 20.0,
    steps: int = 600,
    lr: float = 3.0e-3,
    batch_size: int = 4096,
) -> FinerNet:
    coords = torch.from_numpy(coords_np.astype(np.float32))
    target = torch.from_numpy(target_np.astype(np.float32))
    N = coords.shape[0]
    bs = min(batch_size, N)

    torch.manual_seed(42)
    model = FinerNet(hidden_dim=hidden_dim, hidden_layers=hidden_layers, omega_0=omega_0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for step in range(steps):
        opt.zero_grad()
        if bs < N and step < int(steps * 0.8):
            idx = torch.randint(0, N, (bs,))
            pred = model(coords[idx])
            loss = torch.mean((pred - target[idx]) ** 2)
        else:
            # Final 20% full-image edge-preserving polish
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
    return model


def pack_finer_payload(model: FinerNet) -> str:
    meta = {"hd": model.hidden_dim, "hl": model.hidden_layers, "w0": model.omega_0, "t": []}
    blob = bytearray()
    for name, p in model.state_dict().items():
        arr = p.detach().cpu().numpy().astype(np.float32)
        if "weight" in name:
            max_abs = np.maximum(np.max(np.abs(arr), axis=1, keepdims=True), 1e-8)
            sc = (max_abs / 127.0).astype(np.float16)
            q = np.clip(np.round(arr / sc.astype(np.float32)), -127, 127).astype(np.int8)
            meta["t"].append(["q8", list(arr.shape)])
            blob.extend(sc.tobytes())
            blob.extend(q.tobytes())
        else:
            fp16 = arr.astype(np.float16)
            meta["t"].append(["f16", list(arr.shape)])
            blob.extend(fp16.tobytes())

    hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    raw = len(hdr).to_bytes(2, "little") + hdr + bytes(blob)
    comp = zlib.compress(raw, level=9)
    return "EQIMG_FINER_V1:" + base64.b85encode(comp).decode("ascii")


def unpack_and_eval_finer(payload: str, coords_np: np.ndarray, chunk: int = 32768) -> np.ndarray:
    b85 = payload.split("EQIMG_FINER_V1:", 1)[1].strip()
    raw = zlib.decompress(base64.b85decode(b85.encode("ascii")))
    hdr_len = int.from_bytes(raw[:2], "little")
    meta = json.loads(raw[2 : 2 + hdr_len].decode("utf-8"))
    buf = memoryview(raw)[2 + hdr_len :]

    model = FinerNet(hidden_dim=meta["hd"], hidden_layers=meta["hl"], omega_0=meta["w0"])
    state_keys = list(model.state_dict().keys())
    new_state = {}
    offset = 0
    for key, (kind, shape) in zip(state_keys, meta["t"]):
        if kind == "q8":
            sc_count = shape[0]
            sc = np.frombuffer(buf[offset : offset + sc_count * 2], dtype=np.float16).reshape(shape[0], 1).astype(np.float32)
            offset += sc_count * 2
            q_count = shape[0] * shape[1]
            q = np.frombuffer(buf[offset : offset + q_count], dtype=np.int8).reshape(shape).astype(np.float32)
            offset += q_count
            new_state[key] = torch.from_numpy(q * sc)
        else:
            cnt = int(np.prod(shape))
            arr = np.frombuffer(buf[offset : offset + cnt * 2], dtype=np.float16).reshape(shape).astype(np.float32)
            offset += cnt * 2
            new_state[key] = torch.from_numpy(arr)

    model.load_state_dict(new_state)
    model.eval()
    coords = torch.from_numpy(coords_np.astype(np.float32))
    outs = []
    with torch.no_grad():
        for i in range(0, coords.shape[0], chunk):
            outs.append(model(coords[i : i + chunk]).numpy())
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
    gaussian_steps: int = 420,
    finer_dim: int = 36,
    finer_layers: int = 3,
    finer_steps: int = 600,
    omega_0: float = 20.0,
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
    if mode in ("gaussian", "hybrid"):
        g_model = fit_gaussian_equation(coords, t_flat, num_gaussians=num_gaussians, steps=gaussian_steps)
        doc_lines.extend(format_gaussian_equation_lines(g_model))
        glsl_code = format_gaussian_glsl(g_model)
        with torch.no_grad():
            macro_pred = g_model(torch.from_numpy(coords.astype(np.float32))).numpy()
    else:
        macro_pred = np.full_like(t_flat, 0.5)

    if mode == "gaussian":
        doc_lines.extend(["R = R_base", "G = G_base", "B = B_base"])
    elif mode in ("finer", "hybrid"):
        residual_target = (t_flat - macro_pred) if mode == "hybrid" else (t_flat * 2.0 - 1.0)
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
                "# Neural Periodic Symbolic Residual (FINER: sin(w0*(|u|+1)*u))",
                f"@FINER {payload}",
            ]
        )
        if mode == "finer":
            doc_lines.extend(["R = 0.5 * FINER_R + 0.5", "G = 0.5 * FINER_G + 0.5", "B = 0.5 * FINER_B + 0.5"])
        else:
            doc_lines.extend(["R = R_base + FINER_R", "G = G_base + FINER_G", "B = B_base + FINER_B"])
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
    """
    Detect and render parametric segment or parametric curve equations such as:
        N = 500
        i = 1..500   (or t = 0..2*pi)
        x1 = ...; y1 = ...; x2 = ...; y2 = ...
      OR single curve:
        t = 0..6.28318
        x = ...; y = ...
    """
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
    # Pre-evaluate scalar constants before parameter if needed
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

    # Render at 2x supersampling then Lanczos downsample for crisp anti-aliased strokes
    ss = 2
    img = Image.new("RGB", (W * ss, H * ss), (250, 248, 242))
    draw = ImageDraw.Draw(img)

    def to_px(px_x: np.ndarray, px_y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        sx = (px_x - xmin) / max(xmax - xmin, 1e-9) * (W * ss - 1)
        sy = (ymax - px_y) / max(ymax - ymin, 1e-9) * (H * ss - 1)
        return sx, sy

    if all(k in env for k in ("x1", "y1", "x2", "y2")):
        sx1, sy1 = to_px(np.asarray(env["x1"], dtype=np.float64), np.asarray(env["y1"], dtype=np.float64))
        sx2, sy2 = to_px(np.asarray(env["x2"], dtype=np.float64), np.asarray(env["y2"], dtype=np.float64))
        for a, b, c, d in zip(sx1, sy1, sx2, sy2):
            draw.line([(float(a), float(b)), (float(c), float(d))], fill=(18, 24, 39), width=2)
    elif "x" in env and "y" in env:
        sx, sy = to_px(np.asarray(env["x"], dtype=np.float64), np.asarray(env["y"], dtype=np.float64))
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
    """
    Universal equation decoder: takes ONLY pasted equation text and evaluates it over
    (x, y) in [xmin, xmax] x [ymin, ymax] at any target resolution.
    """
    meta_w, meta_h = 512, 512
    finer_payload = None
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
        elif not s.startswith("#") and not s.startswith("//"):
            # Allow semicolon-separated equations on a single line
            for part in s.split(";"):
                p = part.strip()
                if p:
                    math_lines.append(p)

    W = width or meta_w
    H = height or meta_h

    # Check if equation is parametric (e.g. i = 1..500; x1 = ...; y1 = ...)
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
            # Detect implicit curve equation like `(x^2 + y^2 - 1)^3 - x^2*y^3 = 0` or `x^2 + y^2 = 0.6`
            if not re.match(r"^[A-Za-z_]\w*$", lhs_var):
                f_val = safe_eval_math_expr(f"({lhs_raw}) - ({rhs})", env)
                implicit_fields.append(np.asarray(f_val, dtype=np.float64))
            else:
                val = safe_eval_math_expr(rhs, env)
                env[lhs_var] = val
                last_var = lhs_var
        else:
            # Bare expression (e.g. pasted directly from ChatGPT: `sin(10*(x^2+y^2))`)
            env["_EXPR_OUT"] = safe_eval_math_expr(clean, env)
            last_var = "_EXPR_OUT"

    # Case 1: Explicit RGB or H0/H1/H2 channels
    for key_set in (("R", "G", "B"), ("r", "g", "b"), ("H0", "H1", "H2")):
        if all(k in env for k in key_set):
            chans = [np.broadcast_to(np.asarray(env[k], dtype=np.float64), X.shape) for k in key_set]
            rgb = np.stack(chans, axis=-1)
            # Auto-detect 8-bit [0, 255] formulas
            if float(np.nanmax(rgb)) > 2.5:
                rgb = rgb / 255.0
            rgb01 = np.clip(rgb, 0.0, 1.0)
            return Image.fromarray((rgb01 * 255.0).round().astype(np.uint8))

    # Case 2: Implicit Curve F(x, y) = 0 -> Anti-aliased SDF contour rendering |F| / |grad F|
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

    # Case 3: Single scalar field (e.g. `z = ...` or `f(x,y) = ...` or bare formula)
    for k in ("z", "f", "F", "_EXPR_OUT", last_var):
        if k and k in env and k not in ("x", "y"):
            scalar = np.broadcast_to(np.asarray(env[k], dtype=np.float64), X.shape)
            rgb01 = apply_colormap(scalar, palette=palette)
            return Image.fromarray((rgb01 * 255.0).round().astype(np.uint8))

    raise ValueError("Could not identify output equation. Provide R/G/B, a scalar expression f(x,y), an implicit curve LHS = RHS, or parametric x(t), y(t).")


def main() -> None:
    parser = argparse.ArgumentParser(description="EQIMG Bidirectional Equation <-> Image Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_enc = sub.add_parser("encode", help="Encode an image into a pasteable equation")
    p_enc.add_argument("--input", type=Path, required=True)
    p_enc.add_argument("--mode", choices=["gaussian", "finer", "hybrid"], default="hybrid")
    p_enc.add_argument("--max-side", type=int, default=160)
    p_enc.add_argument("--gaussians", type=int, default=64)
    p_enc.add_argument("--finer-dim", type=int, default=36)
    p_enc.add_argument("--steps", type=int, default=600)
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
    p_rt.add_argument("--mode", choices=["gaussian", "finer", "hybrid"], default="hybrid")
    p_rt.add_argument("--max-side", type=int, default=160)
    p_rt.add_argument("--gaussians", type=int, default=64)
    p_rt.add_argument("--finer-dim", type=int, default=36)
    p_rt.add_argument("--steps", type=int, default=600)
    p_rt.add_argument("--out-dir", type=Path, required=True)

    args = parser.parse_args()

    if args.cmd == "encode":
        eq_text, stats = encode_image_to_equation(
            args.input,
            mode=args.mode,
            max_side=args.max_side,
            num_gaussians=args.gaussians,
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
