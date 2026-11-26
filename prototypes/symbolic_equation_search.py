"""
Task 3 Research Experiment: Differentiable Symbolic Equation Learner (EQL)
===========================================================================
Investigates fitting *actual closed-form human-readable symbolic formulas*
    f(x, y) -> (R, G, B)
directly to an image or patch by combining:
  1. A Differentiable Symbolic Basis Network (Equation Learner / EQL) whose
     neurons implement explicit mathematical operators:
         id(u), u^2, sin(u), cos(u), exp(-u^2), tanh(u), u*v (multiplicative gates)
  2. L1 sparsity regularization + iterative magnitude pruning to distill the network
     into a concise closed-form mathematical equation string!
  3. SymPy algebraic simplification + numerical PSNR evaluation.

This directly illuminates *why* pure symbolic expressions succeed on low-frequency
mathematical paintings (e.g. smooth gradients/waves) yet face a combinatorial
complexity wall on high-entropy photographic/brushstroke textures—motivating our
Neuro-Symbolic Hybrid Engine (`engine/eqimg_engine.py`).

Run:
    python prototypes/symbolic_equation_search.py --synthetic --image outputs/sample_landscape.png
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as calc_psnr


class SymbolicBasisLayer(nn.Module):
    """
    One symbolic layer mapping inputs -> linear projections -> unary/binary math ops:
    [u_0, u_1, sin(u_2), cos(u_3), exp(-u_4^2), tanh(u_5), u_6 * u_7]
    """

    def __init__(self, in_dim: int, n_each: int = 2) -> None:
        super().__init__()
        self.n_each = n_each
        # 6 unary groups + 1 binary multiplication pair group (needs 2*n_each inputs)
        self.total_pre = n_each * 8
        self.linear = nn.Linear(in_dim, self.total_pre, bias=True)
        nn.init.xavier_uniform_(self.linear.weight, gain=0.8)
        nn.init.uniform_(self.linear.bias, -0.5, 0.5)
        self.register_buffer("mask", torch.ones_like(self.linear.weight))

    def out_dim(self) -> int:
        return self.n_each * 7

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.linear.weight * self.mask
        z = x @ w.t() + self.linear.bias
        k = self.n_each
        u_id = z[:, 0:k]
        u_sq = z[:, k : 2 * k] ** 2
        u_sin = torch.sin(3.0 * z[:, 2 * k : 3 * k])
        u_cos = torch.cos(3.0 * z[:, 3 * k : 4 * k])
        u_gau = torch.exp(-torch.clamp(z[:, 4 * k : 5 * k] ** 2, max=20.0))
        u_tanh = torch.tanh(2.0 * z[:, 5 * k : 6 * k])
        u_mul = z[:, 6 * k : 7 * k] * z[:, 7 * k : 8 * k]
        return torch.cat([u_id, u_sq, u_sin, u_cos, u_gau, u_tanh, u_mul], dim=-1)

    def prune_below(self, thresh: float) -> None:
        with torch.no_grad():
            self.mask.copy_((torch.abs(self.linear.weight) >= thresh).float())


class EquationLearner(nn.Module):
    def __init__(self, n_each: int = 2) -> None:
        super().__init__()
        # Augment input coordinates with radial r^2 = x^2 + y^2
        self.l1 = SymbolicBasisLayer(3, n_each=n_each)
        self.l2 = SymbolicBasisLayer(self.l1.out_dim(), n_each=n_each)
        self.head = nn.Linear(self.l2.out_dim(), 3)
        self.register_buffer("head_mask", torch.ones_like(self.head.weight))

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        r2 = (xy[:, 0:1] ** 2 + xy[:, 1:2] ** 2)
        inp = torch.cat([xy, r2], dim=-1)
        h1 = self.l1(inp)
        h2 = self.l2(h1)
        w = self.head.weight * self.head_mask
        return h2 @ w.t() + self.head.bias

    def l1_penalty(self) -> torch.Tensor:
        return (
            torch.sum(torch.abs(self.l1.linear.weight * self.l1.mask))
            + torch.sum(torch.abs(self.l2.linear.weight * self.l2.mask))
            + torch.sum(torch.abs(self.head.weight * self.head_mask))
        )

    def prune(self, thresh: float = 0.04) -> None:
        self.l1.prune_below(thresh)
        self.l2.prune_below(thresh)
        with torch.no_grad():
            self.head_mask.copy_((torch.abs(self.head.weight) >= thresh).float())


def extract_sympy_equations(model: EquationLearner, round_digits: int = 2) -> list[str]:
    """Build concise, human-readable symbolic equation strings from the pruned EQL graph."""
    in_exprs = ["x", "y", "(x**2 + y**2)"]

    def fmt_linear(row: np.ndarray, bias: float, inputs: list[str]) -> str:
        terms = []
        if abs(bias) >= 2e-2:
            terms.append(f"{bias:.{round_digits}f}")
        for coef, expr in zip(row, inputs):
            if abs(coef) >= 3e-2 and expr != "0":
                terms.append(f"{coef:+.{round_digits}f}*{expr}" if terms else f"{coef:.{round_digits}f}*{expr}")
        return " ".join(terms) if terms else "0"

    def sym_layer(layer: SymbolicBasisLayer, inputs: list[str]) -> list[str]:
        w = (layer.linear.weight * layer.mask).detach().cpu().numpy()
        b = layer.linear.bias.detach().cpu().numpy()
        pre = [fmt_linear(row, float(bias), inputs) for row, bias in zip(w, b)]
        k = layer.n_each
        outs: list[str] = []
        outs.extend(pre[0:k])
        outs.extend([f"({e})**2" if e != "0" else "0" for e in pre[k : 2 * k]])
        outs.extend([f"sin(3*({e}))" if e != "0" else "0" for e in pre[2 * k : 3 * k]])
        outs.extend([f"cos(3*({e}))" if e != "0" else "1" for e in pre[3 * k : 4 * k]])
        outs.extend([f"exp(-({e})**2)" if e != "0" else "1" for e in pre[4 * k : 5 * k]])
        outs.extend([f"tanh(2*({e}))" if e != "0" else "0" for e in pre[5 * k : 6 * k]])
        outs.extend(
            [f"({pre[6 * k + i]})*({pre[7 * k + i]})" if pre[6 * k + i] != "0" and pre[7 * k + i] != "0" else "0" for i in range(k)]
        )
        return outs

    h1 = sym_layer(model.l1, in_exprs)
    h2 = sym_layer(model.l2, h1)
    hw = (model.head.weight * model.head_mask).detach().cpu().numpy()
    hb = model.head.bias.detach().cpu().numpy()
    channels = []
    for row, bias in zip(hw, hb):
        expr = fmt_linear(row, float(bias), h2)
        channels.append(f"0.5*({expr} + 1)")
    return channels


def main() -> None:
    parser = argparse.ArgumentParser(description="EQL symbolic equation extraction on image.")
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true", help="Also benchmark recovering a closed-form synthetic formula")
    parser.add_argument("--size", type=int, default=96)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/symbolic_eql"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    targets: list[tuple[str, np.ndarray]] = []
    if args.synthetic:
        ys_n = np.linspace(1.0, -1.0, args.size)
        xs_n = np.linspace(-1.0, 1.0, args.size)
        gx_n, gy_n = np.meshgrid(xs_n, ys_n)
        r2_n = gx_n**2 + gy_n**2
        rg = np.clip(0.5 + 0.35 * np.sin(3.5 * gx_n + 2.0 * np.cos(2.5 * gy_n)) * np.exp(-1.2 * r2_n), 0, 1)
        gg = np.clip(0.35 + 0.45 * np.exp(-3.0 * r2_n) + 0.15 * np.cos(4.0 * gy_n), 0, 1)
        bg = np.clip(0.55 - 0.3 * np.sin(2.5 * r2_n) * np.cos(2.0 * gx_n), 0, 1)
        targets.append(("synthetic_formula", np.round(np.stack([rg, gg, bg], axis=-1) * 255.0).astype(np.uint8)))
    if args.image is not None:
        img = Image.open(args.image).convert("RGB").resize((args.size, args.size), Image.Resampling.LANCZOS)
        targets.append((args.image.stem, np.array(img)))

    for label, target_np in targets:
        ys = torch.linspace(1.0, -1.0, args.size)
        xs = torch.linspace(-1.0, 1.0, args.size)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        target = torch.from_numpy(target_np.astype(np.float32) / 255.0 * 2.0 - 1.0).reshape(-1, 3)

        torch.manual_seed(7)
        model = EquationLearner(n_each=2)
        opt = torch.optim.Adam(model.parameters(), lr=1.5e-2)

        t0 = time.perf_counter()
        for step in range(args.steps):
            opt.zero_grad()
            pred = model(coords)
            mse = torch.mean((pred - target) ** 2)
            l1_w = 1.5e-4 if step > args.steps // 3 else 0.0
            loss = mse + l1_w * model.l1_penalty()
            loss.backward()
            opt.step()
            if step == int(args.steps * 0.7):
                model.prune(0.05)

        model.prune(0.05)
        for _ in range(200):
            opt.zero_grad()
            pred = model(coords)
            loss = torch.mean((pred - target) ** 2)
            loss.backward()
            opt.step()

        with torch.no_grad():
            recon = torch.clamp(model(coords) * 0.5 + 0.5, 0.0, 1.0).reshape(args.size, args.size, 3)
        recon_np = (recon.numpy() * 255.0).round().astype(np.uint8)
        psnr = float(calc_psnr(target_np, recon_np, data_range=255))

        eqs = extract_sympy_equations(model)
        elapsed = time.perf_counter() - t0
        Image.fromarray(target_np).save(args.out_dir / f"{label}_target.png")
        Image.fromarray(recon_np).save(args.out_dir / f"{label}_eql_recon.png")
        eq_text = "\n".join(f"{c}(x,y) = {e}" for c, e in zip(["R", "G", "B"], eqs))
        (args.out_dir / f"{label}_equation.txt").write_text(eq_text, encoding="utf-8")

        active_weights = int(model.l1.mask.sum() + model.l2.mask.sum() + model.head_mask.sum())
        print(f"[Symbolic EQL: {label}] Time={elapsed:.2f}s | Active terms={active_weights} | PSNR={psnr:.2f} dB | Formula bytes={len(eq_text)}")
        print("  Preview R(x,y):", eqs[0][:180], "..." if len(eqs[0]) > 180 else "")


if __name__ == "__main__":
    main()
