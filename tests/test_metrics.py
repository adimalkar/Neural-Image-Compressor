import unittest

import numpy as np
import pytest

from metrics import (
    calculate_bd_rate,
    calculate_bpp,
    calculate_compression_ratio,
    calculate_mae,
    calculate_psnr,
    calculate_rate_distortion,
    calculate_ssim,
    evaluate_compression_suite,
)


class TestCompressionMetrics(unittest.TestCase):
    def setUp(self):
        # Create synthetic 64x64 test images
        self.orig = np.ones((64, 64, 3), dtype=np.uint8) * 128
        self.comp = self.orig.copy()

    def test_identical_images(self):
        self.assertEqual(calculate_psnr(self.orig, self.comp), float("inf"))
        self.assertAlmostEqual(calculate_ssim(self.orig, self.comp), 1.0, places=4)
        self.assertEqual(calculate_mae(self.orig, self.comp), 0.0)

    def test_ssim_non_constant_and_single_pixel_images(self):
        # Non-constant 4x4 gradient previously yielded SSIM > 1.0 (1.0663) due to ddof=1 vs ddof=0
        grad_4x4 = np.arange(16, dtype=np.uint8).reshape(4, 4) * 15
        self.assertEqual(calculate_ssim(grad_4x4, grad_4x4), 1.0)

        # Non-constant 64x64 image previously exceeded 1.0
        grad_64 = np.tile(np.arange(64, dtype=np.uint8) * 4, (64, 1))
        self.assertEqual(calculate_ssim(grad_64, grad_64), 1.0)

        # Single-pixel image previously produced NaN with RuntimeWarning
        single_px = np.array([[100]], dtype=np.uint8)
        self.assertEqual(calculate_ssim(single_px, single_px), 1.0)

    def test_ssim_bounds_on_anticorrelated_images(self):
        # Inverted small patch previously yielded SSIM < -1.0 (~ -2.0) due to ddof mismatch
        a = np.array([[0, 255], [0, 255]], dtype=np.uint8)
        b = np.array([[255, 0], [255, 0]], dtype=np.uint8)
        ssim = calculate_ssim(a, b)
        self.assertGreaterEqual(ssim, -1.0)
        self.assertLessEqual(ssim, 1.0)
        self.assertLess(ssim, 0.0)

    def test_distorted_images(self):
        distorted = self.orig.copy()
        distorted[0:10, 0:10] = 200
        psnr = calculate_psnr(self.orig, distorted)
        self.assertGreater(psnr, 0.0)
        self.assertLess(psnr, 100.0)
        self.assertGreater(calculate_mae(self.orig, distorted), 0.0)

    def test_psnr_custom_max_val_normalized_float(self):
        orig_f = np.zeros((16, 16), dtype=np.float32)
        comp_f = np.full((16, 16), 0.1, dtype=np.float32)
        # MSE = 0.01, max_val = 1.0 -> PSNR = 20 * log10(1.0 / 0.1) = 20.0 dB
        self.assertAlmostEqual(
            calculate_psnr(orig_f, comp_f, max_val=1.0), 20.0, places=4
        )

    def test_compression_ratio_and_bpp(self):
        orig_bytes = 64 * 64 * 3
        comp_bytes = int(orig_bytes / 4)
        ratio = calculate_compression_ratio(orig_bytes, comp_bytes)
        self.assertAlmostEqual(ratio, 4.0, places=1)
        bpp = calculate_bpp(comp_bytes, 64, 64)
        self.assertAlmostEqual(bpp, 6.0, places=1)

    def test_rate_distortion_calculation(self):
        cost = calculate_rate_distortion(bpp=0.5, distortion_mse=2.0, lambda_param=0.02)
        self.assertAlmostEqual(cost, 2.01, places=6)

    def test_bd_rate_calculation(self):
        # Curve 1: higher bitrate
        r1 = [0.1, 0.2, 0.4, 0.8]
        p1 = [28.0, 31.0, 34.0, 37.0]

        # Curve 2: lower bitrate for identical PSNR (more efficient)
        r2 = [0.08, 0.16, 0.32, 0.64]
        p2 = [28.0, 31.0, 34.0, 37.0]

        bd_rate = calculate_bd_rate(r1, p1, r2, p2)
        # Curve 2 uses ~20% lower bitrate -> BD-rate should be negative ~ -20%
        self.assertLess(bd_rate, 0.0)
        self.assertAlmostEqual(bd_rate, -20.0, delta=2.0)

        # Identical curves yield 0.0% BD-Rate
        self.assertEqual(calculate_bd_rate(r1, p1, r1, p1), 0.0)

    def test_evaluate_compression_suite(self):
        suite = evaluate_compression_suite(
            self.orig, self.comp, compressed_bytes=1024, lambda_param=0.01
        )
        self.assertEqual(suite["psnr_db"], float("inf"))
        self.assertEqual(suite["ssim"], 1.0)
        self.assertEqual(suite["perceptual_grade"], "EXCELLENT")
        self.assertEqual(suite["resolution"], "64x64")
        self.assertIn("rd_cost", suite)
        self.assertIn("bpp", suite)


def test_image_validation_errors():
    a = np.zeros((4, 4), dtype=np.uint8)
    b = np.zeros((4, 5), dtype=np.uint8)
    empty = np.array([], dtype=np.uint8)

    with pytest.raises(ValueError, match="same dimensions"):
        calculate_psnr(a, b)
    with pytest.raises(ValueError, match="same dimensions"):
        calculate_ssim(a, b)
    with pytest.raises(ValueError, match="same dimensions"):
        calculate_mae(a, b)
    with pytest.raises(ValueError, match="empty"):
        calculate_psnr(empty, empty)
    with pytest.raises(ValueError, match="empty"):
        calculate_ssim(empty, empty)
    with pytest.raises(ValueError, match="empty"):
        calculate_mae(empty, empty)
    with pytest.raises(ValueError, match="max_val"):
        calculate_psnr(a, a, max_val=0)
    with pytest.raises(ValueError, match="max_val"):
        calculate_ssim(a, a, max_val=-1)
    with pytest.raises(ValueError, match="k1 and k2"):
        calculate_ssim(a, a, k1=0.0)
    with pytest.raises(ValueError, match="2-dimensional"):
        evaluate_compression_suite(np.ones(4), np.ones(4), compressed_bytes=1)


def test_rate_and_dimension_validation_errors():
    with pytest.raises(ValueError, match="positive integers"):
        calculate_bpp(100, -64, -64)
    with pytest.raises(ValueError, match="positive integers"):
        calculate_bpp(100, 0, 64)
    with pytest.raises(ValueError, match="negative"):
        calculate_bpp(-1, 64, 64)
    with pytest.raises(ValueError, match="negative"):
        calculate_compression_ratio(-10, 5)
    with pytest.raises(ValueError, match="positive integer"):
        calculate_compression_ratio(100, 0)
    with pytest.raises(ValueError, match="non-negative"):
        calculate_rate_distortion(-0.1, 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        calculate_rate_distortion(0.1, 1.0, lambda_param=-0.5)


def test_bd_rate_validation_errors():
    r_ok = [0.1, 0.2, 0.4, 0.8]
    p_ok = [28.0, 31.0, 34.0, 37.0]

    with pytest.raises(ValueError, match="identical lengths"):
        calculate_bd_rate([0.1, 0.2], p_ok, r_ok, p_ok)
    with pytest.raises(ValueError, match="At least 4"):
        calculate_bd_rate([0.1, 0.2, 0.4], [28.0, 31.0, 34.0], r_ok, p_ok)
    with pytest.raises(ValueError, match="strictly positive"):
        calculate_bd_rate([0.0, 0.2, 0.4, 0.8], p_ok, r_ok, p_ok)
    with pytest.raises(ValueError, match="finite"):
        calculate_bd_rate([0.1, 0.2, float("nan"), 0.8], p_ok, r_ok, p_ok)
    with pytest.raises(ValueError, match="distinct PSNR"):
        calculate_bd_rate(r_ok, [30.0, 30.0, 34.0, 37.0], r_ok, p_ok)
    with pytest.raises(ValueError, match="No overlapping PSNR"):
        calculate_bd_rate(r_ok, [20.0, 21.0, 22.0, 23.0], r_ok, p_ok)


if __name__ == "__main__":
    unittest.main()
