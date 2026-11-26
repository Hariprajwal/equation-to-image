"""
Generates crisp gallery assets and the flagship README visual showcase (`outputs/readme_showcase.png`)
directly from EQIMG's mathematical engines.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))
sys.path.insert(0, str(ROOT / "prototypes"))

import eqimg_engine  # noqa: E402
import procedural_landscape_renderer as plr  # noqa: E402


def _load_font(size: int, bold: bool = False):
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def build_showcase() -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Re-render improved sample_landscape.png with decorrelated forest scatter
    landscape = plr.render_quilez_landscape(640, 360)
    landscape.save(out_dir / "sample_landscape.png")

    # 2. Render crisp gallery pieces from pure equations via AST engine
    heart = eqimg_engine.decode_equation_to_image(
        "((1.3*x)^2 + (1.3*y)^2 - 1)^3 - (1.3*x)^2 * (1.3*y)^3 = 0",
        width=640,
        height=360,
    )
    heart.save(out_dir / "gallery_heart.png")

    mandel = eqimg_engine.decode_equation_to_image(
        "mandelbrot(x*1.5 - 0.5, y*1.0, 96)",
        width=640,
        height=360,
        palette="inferno",
    )
    mandel.save(out_dir / "gallery_mandelbrot.png")

    wave = eqimg_engine.decode_equation_to_image(
        "sin(12*sqrt(x^2 + y^2) - 4*atan2(y, x)) * exp(-0.8*(x^2 + y^2)) + 0.35*cos(8x)*sin(8y)",
        width=640,
        height=360,
    )
    wave.save(out_dir / "gallery_wave.png")

    # 3. Run fast Cool-Chic style latent_inr roundtrip on sample_astronaut.png for panel 6
    astro_eq, astro_stats = eqimg_engine.encode_image_to_equation(
        out_dir / "sample_astronaut.png",
        mode="latent_inr",
        max_side=160,
        trig_terms=48,
        finer_steps=380,
    )
    astro_recon = eqimg_engine.decode_equation_to_image(astro_eq, width=640, height=640)
    astro_ref = Image.open(out_dir / "sample_astronaut.png").convert("RGB").resize((160, 160), Image.Resampling.LANCZOS)
    astro_1x = eqimg_engine.decode_equation_to_image(astro_eq, width=160, height=160)
    from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim
    import numpy as np

    astro_psnr = float(psnr(np.array(astro_ref), np.array(astro_1x), data_range=255))
    astro_ssim = float(ssim(np.array(astro_ref), np.array(astro_1x), channel_axis=-1, data_range=255))
    astro_stats["psnr_db"] = round(astro_psnr, 2)
    astro_stats["ssim"] = round(astro_ssim, 4)
    astro_stats["ratio_vs_raw"] = round(astro_stats["raw_rgb_bytes"] / astro_stats["equation_zlib_bytes"], 2)
    astro_stats["bpp"] = round((astro_stats["equation_zlib_bytes"] * 8.0) / (160 * 160), 3)
    astro_stats.pop("glsl_preview", None)
    print("LATENT_INR_ASTRONAUT_STATS:", json.dumps(astro_stats))

    # Build side-by-side Target vs 4x Reconstructed comparison for panel 6
    astro_ref_sq = Image.open(out_dir / "sample_astronaut.png").convert("RGB").resize((310, 310), Image.Resampling.LANCZOS)
    astro_rec_sq = astro_recon.resize((310, 310), Image.Resampling.LANCZOS)
    split_panel = Image.new("RGB", (640, 360), (9, 14, 26))
    split_panel.paste(astro_ref_sq, (8, 25))
    split_panel.paste(astro_rec_sq, (322, 25))
    d_sp = ImageDraw.Draw(split_panel)
    f_mini = _load_font(12, bold=True)
    d_sp.line([(320, 20), (320, 340)], fill=(56, 189, 248), width=2)
    d_sp.text((12, 5), "Original (160x160)", fill=(148, 163, 184), font=f_mini)
    d_sp.text((326, 5), f"Latent-INR 4x ({astro_psnr:.1f} dB)", fill=(56, 189, 248), font=f_mini)

    harmonic = Image.open(out_dir / "sample_harmonic.png").convert("RGB").resize((360, 360), Image.Resampling.LANCZOS)
    harmonic_pad = Image.new("RGB", (640, 360), (10, 15, 28))
    harmonic_pad.paste(harmonic, (140, 0))
    # Fill full 16:9 card cleanly by rendering sample_harmonic at 640x360 directly from its equation!
    harmonic_wide = eqimg_engine.decode_equation_to_image(
        (out_dir / "sample_harmonic.eqimg.txt").read_text(encoding="utf-8"),
        width=640,
        height=360,
    )

    bird = Image.open(out_dir / "sample_parametric_bird.png").convert("RGB").resize((640, 360), Image.Resampling.LANCZOS)

    # Compose 1360x760 dark showcase canvas (3x2 grid)
    W, H = 1360, 780
    canvas = Image.new("RGB", (W, H), (7, 11, 21))
    draw = ImageDraw.Draw(canvas)

    f_title = _load_font(28, bold=True)
    f_sub = _load_font(14, bold=False)
    f_card = _load_font(15, bold=True)
    f_cap = _load_font(12, bold=False)

    draw.text((34, 22), "EQIMG — Bidirectional Equation <-> Image Engine", fill=(241, 245, 249), font=f_title)
    draw.text(
        (36, 58),
        "Procedural GLSL Shaders  ·  Closed-Form Trig & Parametric Art  ·  Implicit SDF Contours  ·  Latent-INR & Octave-FINER Compression",
        fill=(56, 189, 248),
        font=f_sub,
    )

    cards = [
        (landscape, "1. Procedural GLSL Landscape", "C1 Value Noise + fBm + SDF Trees + Volumetric Clouds"),
        (harmonic_wide, "2. Closed-Form Pixel Equation", "737 Bytes Formula -> 2,400x Compression Ratio"),
        (bird, "3. Parametric Trigonometry (500 Lines)", "i = 1..500 -> Closed-Form Bird Silhouette"),
        (heart, "4. Algebraic Implicit Contour SDF", "((1.3x)^2 + (1.3y)^2 - 1)^3 - (1.3x)^2(1.3y)^3 = 0"),
        (mandel, "5. Mandelbrot Continuous Escape-Time", "mandelbrot(1.5x - 0.5, 1.0y, 96) | Infinite Zoom"),
        (split_panel, "6. Inverse Codec (Target | Latent-INR)", f"Astronaut 160x160 -> {astro_psnr:.2f} dB PSNR | {astro_stats['ratio_vs_raw']}x Raw"),
    ]

    card_w, card_h = 416, 234
    pad_x, pad_y = 26, 24
    start_x, start_y = 30, 98

    for idx, (img, title, cap) in enumerate(cards):
        col = idx % 3
        row = idx // 3
        x0 = start_x + col * (card_w + pad_x)
        y0 = start_y + row * (card_h + 68 + pad_y)

        # Card frame
        draw.rounded_rectangle([x0 - 4, y0 - 4, x0 + card_w + 4, y0 + card_h + 56], radius=12, fill=(15, 23, 42), outline=(38, 52, 82), width=1)
        thumb = img.resize((card_w, card_h), Image.Resampling.LANCZOS)
        canvas.paste(thumb, (x0, y0))
        draw.text((x0 + 8, y0 + card_h + 8), title, fill=(248, 250, 252), font=f_card)
        draw.text((x0 + 8, y0 + card_h + 30), cap, fill=(16, 185, 129), font=f_cap)

    out_path = out_dir / "readme_showcase.png"
    canvas.save(out_path)
    print(f"Saved flagship showcase -> {out_path}")


if __name__ == "__main__":
    build_showcase()
