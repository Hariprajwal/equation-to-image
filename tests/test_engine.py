"""Automated test suite for EQIMG mathematical parser, security sandbox, and codecs."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))
import eqimg_engine  # noqa: E402


class TestEqImgEngine(unittest.TestCase):
    def test_sandbox_blocks_arbitrary_code(self) -> None:
        with self.assertRaises(ValueError):
            eqimg_engine.safe_eval_math_expr("__import__('os').system('echo pwn')", {"x": 0.0, "y": 0.0})
        with self.assertRaises(ValueError):
            eqimg_engine.decode_equation_to_image("R = open('secret.txt').read()\nG = 0\nB = 0", 16, 16)

    def test_json_paste_friendly_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            eqimg_engine.decode_equation_to_image('{"mode": "hybrid", "psnr_db": 24.1}')
        self.assertIn("JSON statistics", str(ctx.exception))

    def test_chatgpt_syntax_and_all_decode_modes(self) -> None:
        # 1. Implicit multiplication + ^ + e^ + atan2
        img_wave = eqimg_engine.decode_equation_to_image(
            "sin(12*sqrt(x^2+y^2)-4*atan2(y,x))*e^(-0.8*(x^2+y^2))+0.35*cos(8x)*sin(8y)",
            width=64,
            height=64,
        )
        self.assertEqual(img_wave.size, (64, 64))

        # 2. Implicit curve contour
        img_heart = eqimg_engine.decode_equation_to_image(
            "((1.3*x)^2 + (1.3*y)^2 - 1)^3 - (1.3*x)^2 * (1.3*y)^3 = 0",
            width=64,
            height=64,
        )
        self.assertEqual(img_heart.size, (64, 64))

        # 3. Parametric line segments
        img_bird = eqimg_engine.decode_equation_to_image(
            "i = 1..50; x1 = sin(2*pi*i/50); y1 = 0; x2 = 0; y2 = cos(2*pi*i/50)",
            width=64,
            height=64,
        )
        self.assertEqual(img_bird.size, (64, 64))

        # 4. Mandelbrot fractal
        img_frac = eqimg_engine.decode_equation_to_image("mandelbrot(x*1.5-0.5, y*1.5, 40)", width=64, height=64)
        self.assertEqual(img_frac.size, (64, 64))

    def test_trig_and_latent_inr_roundtrip(self) -> None:
        sample = ROOT / "outputs" / "sample_harmonic.png"
        # Instant Trig mode
        eq_trig, st_trig = eqimg_engine.encode_image_to_equation(sample, mode="trig", max_side=64, trig_terms=64)
        dec_trig = eqimg_engine.decode_equation_to_image(eq_trig, width=128, height=128)
        self.assertEqual(dec_trig.size, (128, 128))
        self.assertGreater(st_trig["raw_rgb_bytes"], st_trig["equation_zlib_bytes"])

        # Continuous Latent Grid INR mode
        eq_grid, st_grid = eqimg_engine.encode_image_to_equation(sample, mode="latent_inr", max_side=64, trig_terms=24, finer_steps=80)
        self.assertIn("@GRID EQIMG_GRID_V1:", eq_grid)
        dec_grid = eqimg_engine.decode_equation_to_image(eq_grid, width=128, height=128)
        self.assertEqual(dec_grid.size, (128, 128))
        arr = np.array(dec_grid)
        self.assertEqual(arr.shape, (128, 128, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
