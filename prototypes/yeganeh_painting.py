"""
Hamid Naderi Yeganeh-Style Mathematical Art & Pixel Equation Renderer
=====================================================================
Implements TWO signature Yeganeh paradigms in pure vectorized Python/NumPy:
  1. Parametric Line-Segment Art: Exact published formulas for "A Bird in Flight"
     (500 trigonometric line segments).
  2. Pixel-by-Pixel Color Equation Network: Evaluates nested analytical expressions
     H0(x, y), H1(x, y), H2(x, y) over continuous coordinates (x, y) in [-1, 1]^2
     and maps them to [0, 255] RGB using Yeganeh's exact smooth quantizer:
         F(x) = floor( 255 * exp(-exp(-1000*x)) * |x|^exp(-exp(1000*(x - 1))) )

Run:
    python prototypes/yeganeh_painting.py --out-dir outputs --size 768
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def yeganeh_smooth_clamp(x: np.ndarray) -> np.ndarray:
    """
    Exact smooth 8-bit quantizer from Hamid Naderi Yeganeh's full-color artworks:
        F(x) = floor( 255 * exp(-exp(-1000*x)) * |x|^(exp(-exp(1000*(x-1)))) )

    Note on IEEE-754 float64 numerical safety:
    When -1000*x > 709, exp(-1000*x) overflows to +inf and exp(-inf) == 0.0.
    Clipping the inner exponent argument to [-700, 700] yields identical IEEE-754
    results without NumPy overflow warnings, and handles the 0^0 removable limit.
    """
    x = np.asarray(x, dtype=np.float64)
    gate_low = np.exp(-np.exp(np.clip(-1000.0 * x, -700.0, 700.0)))
    exp_high = np.exp(-np.exp(np.clip(1000.0 * (x - 1.0), -700.0, 700.0)))
    ax = np.abs(x)
    safe_base = np.where((ax == 0.0) & (exp_high == 0.0), 1.0, ax)
    val = np.floor(255.0 * gate_low * np.power(safe_base, exp_high))
    return np.clip(val, 0.0, 255.0).astype(np.uint8)


def render_bird_in_flight(out_path: Path, n_segments: int = 500, dpi: int = 240) -> None:
    """Renders Hamid Naderi Yeganeh's exact published 'A Bird in Flight' (N=500)."""
    i = np.arange(1, n_segments + 1, dtype=np.float64)
    x1 = 1.5 * (np.sin(2.0 * np.pi * i / n_segments + np.pi / 3.0)) ** 7
    y1 = 0.25 * (np.cos(6.0 * np.pi * i / n_segments)) ** 2
    x2 = 0.2 * np.sin(6.0 * np.pi * i / n_segments + np.pi / 5.0)
    y2 = -(2.0 / 3.0) * (np.sin(2.0 * np.pi * i / n_segments - np.pi / 3.0)) ** 2

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=dpi)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.patch.set_facecolor("#fbfaf6")
    ax.set_facecolor("#fbfaf6")

    for k in range(n_segments):
        ax.plot([x1[k], x2[k]], [y1[k], y2[k]], color="#111827", linewidth=0.55, alpha=0.82)

    ax.set_title("A Bird in Flight — Hamid Naderi Yeganeh (500 Trigonometric Segments)", fontsize=11, pad=8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def evaluate_harmonic_painting_equations(width: int = 768, height: int = 768) -> tuple[np.ndarray, str]:
    """
    Generates a full-color Yeganeh-style pixel painting purely from compact
    nested trigonometric, arctangent, and exponential formulas H0, H1, H2.
    Returns (uint8 RGB array, exact equation specification compatible with eqimg_engine.py).
    """
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float64)
    ys = np.linspace(1.0, -1.0, height, dtype=np.float64)
    x, y = np.meshgrid(xs, ys)

    r = np.sqrt(x * x + y * y) + 1e-9
    theta = np.arctan2(y, x)
    # Nested domain-warped harmonic coordinates
    u = x + 0.22 * np.sin(4.0 * y + 1.5 * np.cos(3.0 * x))
    v = y + 0.22 * np.cos(4.0 * x - 1.5 * np.sin(3.0 * y))
    wave = np.sin(9.0 * r - 5.0 * theta + 2.2 * np.sin(6.0 * u * v))
    halo = np.exp(-3.2 * (r - 0.52) ** 2)
    horizon = np.exp(-5.5 * (y + 0.18 - 0.12 * np.sin(5.0 * x)) ** 2)

    h0 = 0.08 + 0.55 * halo * (0.5 + 0.5 * np.cos(3.0 * theta + 4.0 * r)) + 0.42 * horizon + 0.16 * wave * np.exp(-1.5 * r)
    h1 = 0.10 + 0.36 * halo * (0.5 + 0.5 * np.sin(5.0 * theta - 6.0 * r)) + 0.28 * horizon + 0.24 * np.exp(-2.2 * (u**2 + v**2)) * (0.5 + 0.5 * wave)
    h2 = 0.22 + 0.48 * np.exp(-1.8 * r**2) * (0.5 - 0.5 * wave) + 0.25 * (0.5 + 0.5 * np.cos(7.0 * u - 5.0 * v))

    rgb = np.stack([yeganeh_smooth_clamp(h0), yeganeh_smooth_clamp(h1), yeganeh_smooth_clamp(h2)], axis=-1)

    eq_text = "\n".join(
        [
            "# Yeganeh-Style Closed-Form Pixel Painting Equation (evaluated via eqimg_engine.py decode)",
            f"@META width={width} height={height} mode=raw",
            "r = sqrt(x**2 + y**2) + 1e-9",
            "theta = atan2(y, x)",
            "u = x + 0.22*sin(4.0*y + 1.5*cos(3.0*x))",
            "v = y + 0.22*cos(4.0*x - 1.5*sin(3.0*y))",
            "wave = sin(9.0*r - 5.0*theta + 2.2*sin(6.0*u*v))",
            "halo = exp(-3.2*(r - 0.52)**2)",
            "horizon = exp(-5.5*(y + 0.18 - 0.12*sin(5.0*x))**2)",
            "H0 = 0.08 + 0.55*halo*(0.5 + 0.5*cos(3.0*theta + 4.0*r)) + 0.42*horizon + 0.16*wave*exp(-1.5*r)",
            "H1 = 0.10 + 0.36*halo*(0.5 + 0.5*sin(5.0*theta - 6.0*r)) + 0.28*horizon + 0.24*exp(-2.2*(u**2 + v**2))*(0.5 + 0.5*wave)",
            "H2 = 0.22 + 0.48*exp(-1.8*r**2)*(0.5 - 0.5*wave) + 0.25*(0.5 + 0.5*cos(7.0*u - 5.0*v))",
            "R = yclamp(H0)",
            "G = yclamp(H1)",
            "B = yclamp(H2)",
        ]
    )
    return rgb, eq_text


def verify_smooth_clamp_equivalence() -> float:
    grid = np.linspace(-0.5, 1.5, 5000)
    f_vals = yeganeh_smooth_clamp(grid).astype(np.float64)
    exact_clamp = np.floor(255.0 * np.clip(grid, 0.0, 1.0))
    interior = (grid > 0.01) & (grid < 0.99)
    max_err = float(np.max(np.abs(f_vals[interior] - exact_clamp[interior])))
    return max_err


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Yeganeh-style mathematical art.")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--size", type=int, default=768)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    max_err = verify_smooth_clamp_equivalence()
    print(f"[F(x) Smooth Quantizer Check] Max error on [0.01, 0.99]: {max_err:.4f} levels")

    t0 = time.perf_counter()
    bird_path = args.out_dir / "yeganeh_bird_in_flight.png"
    render_bird_in_flight(bird_path)
    print(f"[Parametric Art] Saved {bird_path} in {time.perf_counter() - t0:.2f}s")

    t1 = time.perf_counter()
    rgb, eq_text = evaluate_harmonic_painting_equations(args.size, args.size)
    painting_path = args.out_dir / "yeganeh_harmonic_painting.png"
    eq_path = args.out_dir / "yeganeh_harmonic_painting.eqimg.txt"
    Image.fromarray(rgb).save(painting_path)
    eq_path.write_text(eq_text + "\n", encoding="utf-8")
    raw_bytes = args.size * args.size * 3
    eq_bytes = len(eq_text.encode("utf-8"))
    print(
        f"[Pixel Equation Art] Saved {painting_path} ({args.size}x{args.size}) in {time.perf_counter() - t1:.2f}s | "
        f"Equation={eq_bytes} bytes vs Raw={raw_bytes:,} bytes ({raw_bytes / eq_bytes:,.1f}x ratio!)"
    )


if __name__ == "__main__":
    main()
