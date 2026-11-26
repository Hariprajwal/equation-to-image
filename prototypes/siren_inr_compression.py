"""
SIREN vs. FINER Implicit Neural Representation (INR) Image Compression Benchmark
===============================================================================
Compresses a target image into a tiny periodic neural network f_theta(x, y) -> (R, G, B),
compares SIREN (sin(w0 * u)) against FINER (sin(w0 * (|u| + 1) * u) with bias scaling),
logs exact compression ratios (raw vs float32 vs quantized int8+zlib), evaluates PSNR/SSIM,
reconstructs at 1x, 2x, and 4x super-resolution, and exports a standalone Shadertoy GLSL shader.

Run:
    python prototypes/siren_inr_compression.py --image outputs/yeganeh_harmonic_painting.png --steps 1200
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim


def make_coord_grid(height: int, width: int, device: torch.device) -> torch.Tensor:
    ys = torch.linspace(-1.0, 1.0, height, device=device)
    xs = torch.linspace(-1.0, 1.0, width, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)


class PeriodicLayer(nn.Module):
    """Unified SIREN / FINER coordinate layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        is_first: bool = False,
        omega_0: float = 30.0,
        mode: str = "finer",
        first_bias_scale: float | None = 2.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.is_first = is_first
        self.omega_0 = float(omega_0)
        self.mode = mode
        self.linear = nn.Linear(in_features, out_features, bias=True)
        self._init_weights(first_bias_scale)

    def _init_weights(self, first_bias_scale: float | None) -> None:
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.in_features
                self.linear.weight.uniform_(-bound, bound)
                if self.mode == "finer" and first_bias_scale is not None:
                    self.linear.bias.uniform_(-first_bias_scale, first_bias_scale)
            else:
                bound = math.sqrt(6.0 / self.in_features) / self.omega_0
                self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.linear(x)
        if self.mode == "finer":
            scale = torch.abs(u.detach()) + 1.0
            return torch.sin(self.omega_0 * scale * u)
        return torch.sin(self.omega_0 * u)


class CoordinateINR(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 48,
        hidden_layers: int = 3,
        first_omega_0: float = 24.0,
        hidden_omega_0: float = 24.0,
        mode: str = "finer",
        first_bias_scale: float = 2.5,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.first_omega_0 = first_omega_0
        self.hidden_omega_0 = hidden_omega_0
        layers: list[nn.Module] = [
            PeriodicLayer(
                2,
                hidden_dim,
                is_first=True,
                omega_0=first_omega_0,
                mode=mode,
                first_bias_scale=first_bias_scale,
            )
        ]
        for _ in range(hidden_layers - 1):
            layers.append(
                PeriodicLayer(
                    hidden_dim,
                    hidden_dim,
                    is_first=False,
                    omega_0=hidden_omega_0,
                    mode=mode,
                )
            )
        self.hidden = nn.ModuleList(layers)
        self.head = nn.Linear(hidden_dim, 3)
        with torch.no_grad():
            bound = math.sqrt(6.0 / hidden_dim) / hidden_omega_0
            self.head.weight.uniform_(-bound, bound)
            self.head.bias.zero_()

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        h = coords
        for layer in self.hidden:
            h = layer(h)
        return self.head(h)


def quantize_and_compress_state(model: CoordinateINR) -> tuple[bytes, CoordinateINR]:
    """
    Per-tensor int8 symmetric/affine quantization + fp16 bias + zlib entropy coding.
    Returns compressed payload bytes and a dequantized copy of the model for faithful decoding.
    """
    header = {
        "mode": model.mode,
        "first_omega_0": model.first_omega_0,
        "hidden_omega_0": model.hidden_omega_0,
        "hidden_dim": model.hidden[0].linear.out_features,
        "hidden_layers": len(model.hidden),
        "tensors": [],
    }
    raw_blob = bytearray()
    dequant_state = {}

    for name, param in model.state_dict().items():
        arr = param.detach().cpu().numpy().astype(np.float32)
        if "weight" in name:
            # Per-output-channel int8 quantization preserves precision at ~4x size reduction
            max_abs = np.maximum(np.max(np.abs(arr), axis=1, keepdims=True), 1e-8)
            scales = (max_abs / 127.0).astype(np.float16)
            q = np.clip(np.round(arr / scales.astype(np.float32)), -127, 127).astype(np.int8)
            header["tensors"].append({"name": name, "kind": "qint8", "shape": list(arr.shape)})
            raw_blob.extend(scales.tobytes())
            raw_blob.extend(q.tobytes())
            dequant_state[name] = torch.from_numpy(q.astype(np.float32) * scales.astype(np.float32))
        else:
            fp16 = arr.astype(np.float16)
            header["tensors"].append({"name": name, "kind": "fp16", "shape": list(arr.shape)})
            raw_blob.extend(fp16.tobytes())
            dequant_state[name] = torch.from_numpy(fp16.astype(np.float32))

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    packet = len(header_bytes).to_bytes(4, "little") + header_bytes + bytes(raw_blob)
    compressed = zlib.compress(packet, level=9)

    reconstructed = CoordinateINR(
        hidden_dim=header["hidden_dim"],
        hidden_layers=header["hidden_layers"],
        first_omega_0=header["first_omega_0"],
        hidden_omega_0=header["hidden_omega_0"],
        mode=header["mode"],
    )
    reconstructed.load_state_dict(dequant_state)
    return compressed, reconstructed


def export_to_shadertoy_glsl(model: CoordinateINR, out_path: Path) -> None:
    """Exports the trained SIREN/FINER mathematical function as a standalone Shadertoy GLSL shader."""
    lines = [
        "// Auto-generated Pure Mathematical Equation Shader (SIREN / FINER INR)",
        f"// Mode: {model.mode.upper()} | Hidden Dim: {model.hidden[0].linear.out_features} | Layers: {len(model.hidden)}",
        "// Paste into https://www.shadertoy.com/new for infinite-resolution GPU rendering.",
        "",
    ]

    def fmt_arr(a: np.ndarray) -> str:
        return ", ".join(f"{float(v):.5f}" for v in a.reshape(-1))

    for idx, layer in enumerate(model.hidden):
        w = layer.linear.weight.detach().cpu().numpy()
        b = layer.linear.bias.detach().cpu().numpy()
        out_d, in_d = w.shape
        lines.append(f"const float W{idx}[{out_d * in_d}] = float[]({fmt_arr(w)});")
        lines.append(f"const float B{idx}[{out_d}] = float[]({fmt_arr(b)});")

    hw = model.head.weight.detach().cpu().numpy()
    hb = model.head.bias.detach().cpu().numpy()
    out_d, in_d = hw.shape
    lines.append(f"const float WH[{out_d * in_d}] = float[]({fmt_arr(hw)});")
    lines.append(f"const float BH[{out_d}] = float[]({fmt_arr(hb)});")
    lines.append("")
    lines.append("void mainImage(out vec4 fragColor, in vec2 fragCoord) {")
    lines.append("    vec2 uv = (fragCoord / iResolution.xy) * 2.0 - 1.0;")
    lines.append("    uv.y = -uv.y;")
    hdim = model.hidden[0].linear.out_features
    lines.append(f"    float h[{hdim}];")
    lines.append(f"    float nxt[{hdim}];")

    # Layer 0
    act0 = f"sin({model.first_omega_0:.2f} * (abs(u) + 1.0) * u)" if model.mode == "finer" else f"sin({model.first_omega_0:.2f} * u)"
    lines.append(f"    for (int i = 0; i < {hdim}; i++) {{")
    lines.append(f"        float u = W0[i*2]*uv.x + W0[i*2+1]*uv.y + B0[i];")
    lines.append(f"        h[i] = {act0};")
    lines.append("    }")

    # Hidden layers
    acth = f"sin({model.hidden_omega_0:.2f} * (abs(u) + 1.0) * u)" if model.mode == "finer" else f"sin({model.hidden_omega_0:.2f} * u)"
    for idx in range(1, len(model.hidden)):
        lines.append(f"    for (int i = 0; i < {hdim}; i++) {{")
        lines.append(f"        float u = B{idx}[i];")
        lines.append(f"        for (int j = 0; j < {hdim}; j++) u += W{idx}[i*{hdim}+j] * h[j];")
        lines.append(f"        nxt[i] = {acth};")
        lines.append("    }")
        lines.append(f"    for (int i = 0; i < {hdim}; i++) h[i] = nxt[i];")

    # Output head
    lines.append("    vec3 rgb = vec3(BH[0], BH[1], BH[2]);")
    lines.append(f"    for (int j = 0; j < {hdim}; j++) {{")
    lines.append(f"        rgb.r += WH[j] * h[j];")
    lines.append(f"        rgb.g += WH[{hdim}+j] * h[j];")
    lines.append(f"        rgb.b += WH[{2*hdim}+j] * h[j];")
    lines.append("    }")
    lines.append("    fragColor = vec4(clamp(rgb * 0.5 + 0.5, 0.0, 1.0), 1.0);")
    lines.append("}")
    out_path.write_text("\n".join(lines), encoding="utf-8")


@torch.no_grad()
def render_inr(model: CoordinateINR, height: int, width: int, chunk: int = 32768) -> np.ndarray:
    device = next(model.parameters()).device
    coords = make_coord_grid(height, width, device)
    preds = []
    for i in range(0, coords.shape[0], chunk):
        preds.append(model(coords[i : i + chunk]))
    out = torch.cat(preds, dim=0).reshape(height, width, 3)
    out = torch.clamp(out * 0.5 + 0.5, 0.0, 1.0)
    return (out.cpu().numpy() * 255.0).round().astype(np.uint8)


def train_and_benchmark(
    target_np: np.ndarray,
    mode: str,
    hidden_dim: int,
    hidden_layers: int,
    steps: int,
    lr: float,
    omega_0: float,
    out_dir: Path,
    tag: str,
) -> dict:
    device = torch.device("cpu")
    H, W, _ = target_np.shape
    coords = make_coord_grid(H, W, device)
    target = torch.from_numpy(target_np.astype(np.float32) / 255.0 * 2.0 - 1.0).reshape(-1, 3)

    torch.manual_seed(42)
    model = CoordinateINR(
        hidden_dim=hidden_dim,
        hidden_layers=hidden_layers,
        first_omega_0=omega_0,
        hidden_omega_0=omega_0,
        mode=mode,
        first_bias_scale=2.5,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)

    t0 = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad()
        pred = model(coords)
        loss = torch.mean((pred - target) ** 2)
        loss.backward()
        optimizer.step()
        scheduler.step()
    train_sec = time.perf_counter() - t0

    # Quantize + compress weights
    compressed_bytes, q_model = quantize_and_compress_state(model)
    n_params = sum(p.numel() for p in model.parameters())
    fp32_bytes = n_params * 4
    raw_rgb_bytes = H * W * 3

    buf = io.BytesIO()
    Image.fromarray(target_np).save(buf, format="PNG")
    png_bytes = len(buf.getvalue())

    recon_fp32 = render_inr(model, H, W)
    recon_q = render_inr(q_model, H, W)

    psnr_fp32 = float(calc_psnr(target_np, recon_fp32, data_range=255))
    psnr_q = float(calc_psnr(target_np, recon_q, data_range=255))
    ssim_q = float(calc_ssim(target_np, recon_q, channel_axis=-1, data_range=255))

    # 2x & 4x super-resolution from the continuous equation
    sr2 = render_inr(q_model, H * 2, W * 2)
    sr4 = render_inr(q_model, H * 4, W * 4)

    Image.fromarray(recon_q).save(out_dir / f"{tag}_{mode}_1x.png")
    Image.fromarray(sr2).save(out_dir / f"{tag}_{mode}_2x_sr.png")
    Image.fromarray(sr4).save(out_dir / f"{tag}_{mode}_4x_sr.png")
    export_to_shadertoy_glsl(q_model, out_dir / f"{tag}_{mode}.glsl")
    (out_dir / f"{tag}_{mode}.eqbin").write_bytes(compressed_bytes)

    return {
        "mode": mode,
        "params": n_params,
        "train_sec": round(train_sec, 2),
        "raw_rgb_bytes": raw_rgb_bytes,
        "png_bytes": png_bytes,
        "fp32_bytes": fp32_bytes,
        "compressed_eq_bytes": len(compressed_bytes),
        "ratio_vs_raw": round(raw_rgb_bytes / len(compressed_bytes), 2),
        "ratio_vs_png": round(png_bytes / len(compressed_bytes), 2),
        "bpp": round((len(compressed_bytes) * 8.0) / (H * W), 3),
        "psnr_fp32": round(psnr_fp32, 2),
        "psnr_quant": round(psnr_q, 2),
        "ssim_quant": round(ssim_q, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SIREN vs FINER INR image compression benchmark.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/inr_benchmark"))
    parser.add_argument("--max-side", type=int, default=192, help="Resize image max side for quick CPU demo")
    parser.add_argument("--hidden-dim", type=int, default=48)
    parser.add_argument("--hidden-layers", type=int, default=3)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--omega", type=float, default=20.0)
    parser.add_argument("--lr", type=float, default=2e-3)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(args.image).convert("RGB")
    if max(img.size) > args.max_side:
        scale = args.max_side / max(img.size)
        img = img.resize((int(img.width * scale), int(img.height * scale)), Image.Resampling.LANCZOS)
    target_np = np.array(img)
    img.save(args.out_dir / "target.png")
    print(f"Benchmarking {target_np.shape[1]}x{target_np.shape[0]} image ({args.steps} steps, hidden={args.hidden_dim}x{args.hidden_layers})...")

    results = []
    for mode in ("siren", "finer"):
        res = train_and_benchmark(
            target_np,
            mode=mode,
            hidden_dim=args.hidden_dim,
            hidden_layers=args.hidden_layers,
            steps=args.steps,
            lr=args.lr,
            omega_0=args.omega,
            out_dir=args.out_dir,
            tag="demo",
        )
        results.append(res)
        print(json.dumps(res, indent=2))

    # Bicubic 4x baseline for sharpness comparison
    bicubic_4x = img.resize((img.width * 4, img.height * 4), Image.Resampling.BICUBIC)
    bicubic_4x.save(args.out_dir / "bicubic_4x_baseline.png")


if __name__ == "__main__":
    main()
