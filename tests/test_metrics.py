import unittest
import warnings

import numpy as np
import pytest

from metrics import (
    calculate_bd_psnr,
    calculate_bd_rate,
    calculate_bpp,
    calculate_compression_ratio,
    calculate_mae,
    calculate_ms_ssim,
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


def test_ms_ssim_identical_and_scale_invariant():
    rng = np.random.default_rng(42)
    img_gray = rng.integers(0, 256, size=(192, 192), dtype=np.uint8)
    img_rgb = rng.integers(0, 256, size=(192, 192, 3), dtype=np.uint8)
    constant = np.full((176, 176), 128, dtype=np.uint8)

    assert calculate_ms_ssim(constant, constant) == 1.0
    assert calculate_ms_ssim(img_gray, img_gray) == 1.0
    assert calculate_ms_ssim(img_rgb, img_rgb) == 1.0

    # Normalized float32 [0, 1] with max_val=1.0 should match uint8 [0, 255] with max_val=255.0
    noisy_rgb = np.clip(img_rgb.astype(np.int16) + rng.integers(-15, 16, size=img_rgb.shape), 0, 255).astype(np.uint8)
    ms_uint8 = calculate_ms_ssim(img_rgb, noisy_rgb, max_val=255.0)
    ms_float = calculate_ms_ssim(
        img_rgb.astype(np.float32) / 255.0,
        noisy_rgb.astype(np.float32) / 255.0,
        max_val=1.0,
    )
    assert ms_uint8 == ms_float


def test_ms_ssim_monotonic_degradation_and_odd_dimensions():
    rng = np.random.default_rng(7)
    # Odd spatial dimensions slightly above minimum 176x176 for 5 scales, win_size=11
    orig = rng.integers(20, 235, size=(177, 179, 3), dtype=np.uint8)
    mild = np.clip(orig.astype(np.int16) + rng.integers(-5, 6, size=orig.shape), 0, 255).astype(np.uint8)
    heavy = np.clip(orig.astype(np.int16) + rng.integers(-40, 41, size=orig.shape), 0, 255).astype(np.uint8)

    score_mild = calculate_ms_ssim(orig, mild)
    score_heavy = calculate_ms_ssim(orig, heavy)

    assert 0.0 < score_heavy < score_mild < 1.0

    # 2D grayscale with odd dimensions also works
    gray_orig = orig[:, :, 0]
    gray_mild = mild[:, :, 0]
    assert 0.0 < calculate_ms_ssim(gray_orig, gray_mild) < 1.0


def test_ms_ssim_custom_weights_and_anticorrelated_bounds():
    rng = np.random.default_rng(99)
    small = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    small_distorted = np.clip(small.astype(np.int16) + 20, 0, 255).astype(np.uint8)

    # 3 scales with win_size=11 requires min 44x44, fits 64x64
    score_norm = calculate_ms_ssim(small, small_distorted, weights=(0.2, 0.5, 0.3))
    score_unnorm = calculate_ms_ssim(small, small_distorted, weights=(2.0, 5.0, 3.0))
    assert score_norm == score_unnorm
    assert 0.0 < score_norm < 1.0

    # Anticorrelated / inverted images must remain bounded in [0.0, 1.0] without NaN
    grad = np.tile(np.linspace(0, 255, 176, dtype=np.float64), (176, 1))
    inv = 255.0 - grad
    score_inv = calculate_ms_ssim(grad, inv)
    assert 0.0 <= score_inv <= 1.0
    assert score_inv < 0.5


def test_ms_ssim_validation_errors():
    img = np.zeros((176, 176, 3), dtype=np.uint8)
    too_small = np.zeros((175, 176, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="same dimensions"):
        calculate_ms_ssim(img, np.zeros((176, 175, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="empty"):
        calculate_ms_ssim(np.array([], dtype=np.uint8), np.array([], dtype=np.uint8))
    with pytest.raises(ValueError, match="2D \\(H, W\\) or 3D \\(H, W, C\\)"):
        calculate_ms_ssim(np.zeros((176,), dtype=np.uint8), np.zeros((176,), dtype=np.uint8))
    with pytest.raises(ValueError, match="2D \\(H, W\\) or 3D \\(H, W, C\\)"):
        calculate_ms_ssim(np.zeros((1, 176, 176, 3)), np.zeros((1, 176, 176, 3)))
    with pytest.raises(ValueError, match="finite values"):
        bad = img.astype(np.float64)
        bad[0, 0, 0] = float("nan")
        calculate_ms_ssim(img.astype(np.float64), bad)
    with pytest.raises(ValueError, match="at least 176x176"):
        calculate_ms_ssim(too_small, too_small)
    with pytest.raises(ValueError, match="win_size must be an odd integer >= 3"):
        calculate_ms_ssim(img, img, win_size=10)
    with pytest.raises(ValueError, match="win_size must be an odd integer >= 3"):
        calculate_ms_ssim(img, img, win_size=True)
    with pytest.raises(ValueError, match="sigma must be positive"):
        calculate_ms_ssim(img, img, sigma=0.0)
    with pytest.raises(ValueError, match="max_val must be positive"):
        calculate_ms_ssim(img, img, max_val=float("nan"))
    with pytest.raises(ValueError, match="k1 and k2 must be positive"):
        calculate_ms_ssim(img, img, k2=-0.03)
    with pytest.raises(ValueError, match="non-empty 1D sequence"):
        calculate_ms_ssim(img, img, weights=[])
    with pytest.raises(ValueError, match="finite non-negative"):
        calculate_ms_ssim(img, img, weights=[0.5, -0.1, 0.5])
    with pytest.raises(ValueError, match="positive sum"):
        calculate_ms_ssim(img, img, weights=[0.0, 0.0])


def test_non_finite_image_and_scalar_validation():
    nan_img = np.array([[float("nan"), 1.0], [2.0, 3.0]], dtype=np.float64)
    inf_img = np.array([[float("inf"), 1.0], [2.0, 3.0]], dtype=np.float64)
    clean_img = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float64)

    for bad_img in (nan_img, inf_img):
        with pytest.raises(ValueError, match="finite values"):
            calculate_ssim(bad_img, bad_img)
        with pytest.raises(ValueError, match="finite values"):
            calculate_psnr(clean_img, bad_img)
        with pytest.raises(ValueError, match="finite values"):
            calculate_mae(bad_img, clean_img)
        with pytest.raises(ValueError, match="finite values"):
            evaluate_compression_suite(clean_img, bad_img, compressed_bytes=4)

    for bad_max_val in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_val must be positive"):
            calculate_psnr(clean_img, clean_img, max_val=bad_max_val)

    with pytest.raises(ValueError, match="finite and non-negative"):
        calculate_rate_distortion(float("nan"), 1.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        calculate_rate_distortion(0.5, float("inf"))
    with pytest.raises(ValueError, match="finite and non-negative"):
        calculate_rate_distortion(0.5, 1.0, lambda_param=float("nan"))
    with pytest.raises(ValueError, match="finite and non-negative"):
        calculate_compression_ratio(float("inf"), 10)
    with pytest.raises(ValueError, match="finite positive integer"):
        calculate_compression_ratio(100, float("nan"))
    with pytest.raises(ValueError, match="finite and non-negative"):
        calculate_bpp(float("nan"), 8, 8)


def test_evaluate_compression_suite_dynamic_range_inference_and_override():
    # Normalized [0, 1] float32 images (MSE = 0.01 -> PSNR = 20.0 dB at max_val=1.0)
    orig_f = np.zeros((32, 32, 3), dtype=np.float32)
    comp_f = np.full((32, 32, 3), 0.1, dtype=np.float32)
    suite_f = evaluate_compression_suite(orig_f, comp_f, compressed_bytes=512)
    assert suite_f["max_val"] == 1.0
    assert suite_f["psnr_db"] == pytest.approx(20.0, abs=1e-4)
    assert suite_f["ssim"] == calculate_ssim(orig_f, comp_f, max_val=1.0)
    assert suite_f["perceptual_grade"] == "POOR"

    # 16-bit images infer max_val=65535.0
    orig_u16 = np.full((16, 16), 30000, dtype=np.uint16)
    comp_u16 = np.full((16, 16), 30100, dtype=np.uint16)
    suite_u16 = evaluate_compression_suite(orig_u16, comp_u16, compressed_bytes=64)
    assert suite_u16["max_val"] == 65535.0
    assert suite_u16["psnr_db"] == calculate_psnr(orig_u16, comp_u16, max_val=65535.0)

    # Float [0, 255] images infer max_val=255.0
    orig_f255 = np.full((16, 16), 100.0, dtype=np.float32)
    comp_f255 = np.full((16, 16), 101.0, dtype=np.float32)
    suite_f255 = evaluate_compression_suite(orig_f255, comp_f255, compressed_bytes=64)
    assert suite_f255["max_val"] == 255.0
    assert suite_f255["psnr_db"] == calculate_psnr(orig_f255, comp_f255, max_val=255.0)

    # Explicit max_val overrides inference (e.g. slightly unclipped [0, 1] decoder output)
    comp_unclipped = np.full((32, 32, 3), 1.02, dtype=np.float32)
    suite_override = evaluate_compression_suite(
        orig_f, comp_unclipped, compressed_bytes=512, max_val=1.0
    )
    assert suite_override["max_val"] == 1.0
    assert suite_override["psnr_db"] == calculate_psnr(orig_f, comp_unclipped, max_val=1.0)

    with pytest.raises(ValueError, match="max_val must be positive"):
        evaluate_compression_suite(orig_f, comp_f, compressed_bytes=512, max_val=0.0)


def test_bd_rate_conditioning_and_overflow_guard():
    # Tightly clustered PSNR values should not emit RankWarning or lose accuracy
    r1 = [0.1, 0.2, 0.4, 0.8]
    r2 = [0.08, 0.16, 0.32, 0.64]
    clustered_psnr = [40.0001, 40.0002, 40.0003, 40.0004]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bd_rate = calculate_bd_rate(r1, clustered_psnr, r2, clustered_psnr)
    assert bd_rate == pytest.approx(-20.0, abs=0.01)

    # Pathological cubic overshoot exceeding exp() range raises ValueError cleanly
    with pytest.raises(ValueError, match="diverged"):
        calculate_bd_rate(
            [0.1, 0.2, 0.4, 0.8],
            [20.0, 30.0, 40.0, 50.0],
            [1.0, 100.0, 10000.0, 1e6],
            [20.0, 20.01, 20.02, 50.0],
        )


def test_bd_psnr_calculation_and_validation():
    rates = [0.1, 0.2, 0.4, 0.8]
    psnr_base = [28.0, 31.0, 34.0, 37.0]
    psnr_better = [p + 1.5 for p in psnr_base]

    # Curve 2 is +1.5 dB better across the entire overlapping rate range
    assert calculate_bd_psnr(rates, psnr_base, rates, psnr_better) == pytest.approx(
        1.5, abs=1e-4
    )
    assert calculate_bd_psnr(rates, psnr_better, rates, psnr_base) == pytest.approx(
        -1.5, abs=1e-4
    )
    assert calculate_bd_psnr(rates, psnr_base, rates, psnr_base) == 0.0

    # Order invariance: reversed/shuffled points give identical result
    perm = [2, 0, 3, 1]
    assert calculate_bd_psnr(
        [rates[i] for i in perm],
        [psnr_base[i] for i in perm],
        rates,
        psnr_better,
    ) == pytest.approx(1.5, abs=1e-4)

    # Validation errors
    with pytest.raises(ValueError, match="identical lengths"):
        calculate_bd_psnr([0.1, 0.2], psnr_base, rates, psnr_better)
    with pytest.raises(ValueError, match="At least 4"):
        calculate_bd_psnr([0.1, 0.2, 0.4], [28.0, 31.0, 34.0], rates, psnr_better)
    with pytest.raises(ValueError, match="1D sequences"):
        calculate_bd_psnr([[0.1, 0.2], [0.4, 0.8]], [[28.0, 31.0], [34.0, 37.0]], rates, psnr_better)
    with pytest.raises(ValueError, match="strictly positive"):
        calculate_bd_psnr([0.0, 0.2, 0.4, 0.8], psnr_base, rates, psnr_better)
    with pytest.raises(ValueError, match="finite"):
        calculate_bd_psnr([0.1, 0.2, 0.4, 0.8], [28.0, float("nan"), 34.0, 37.0], rates, psnr_better)
    with pytest.raises(ValueError, match="distinct rate"):
        calculate_bd_psnr([0.1, 0.1, 0.4, 0.8], psnr_base, rates, psnr_better)
    with pytest.raises(ValueError, match="No overlapping rate"):
        calculate_bd_psnr([0.01, 0.02, 0.04, 0.08], psnr_base, rates, psnr_better)


def test_ms_ssim_large_dc_offset_and_extreme_magnitude_stability():
    rng = np.random.default_rng(1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Large DC offset relative to contrast previously caused catastrophic cancellation (< 1.0)
        base_2d = 1e6 + rng.normal(0.0, 1e-3, size=(176, 176))
        assert calculate_ms_ssim(base_2d, base_2d, max_val=1.0) == 1.0

        # Per-channel large DC offsets on 3D RGB images
        offsets = np.array([1e6, -1e6, 5e5], dtype=np.float64)
        base_3d = offsets + rng.normal(0.0, 1e-3, size=(176, 176, 3))
        assert calculate_ms_ssim(base_3d, base_3d, max_val=1.0) == 1.0

        # Extreme magnitudes near squaring overflow threshold must not overflow to 0.0/NaN
        extreme = np.full((176, 176), 1e155, dtype=np.float64)
        assert calculate_ms_ssim(extreme, extreme, max_val=1e155) == 1.0


def test_psnr_and_ssim_extreme_magnitude_overflow_safety():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pos = np.full((4, 4), 1e200, dtype=np.float64)
        neg = np.full((4, 4), -1e200, dtype=np.float64)

        assert calculate_psnr(pos, pos, max_val=1e200) == float("inf")
        assert calculate_psnr(pos, neg, max_val=1e200) == pytest.approx(-6.0206, abs=1e-4)

        assert calculate_ssim(pos, pos, max_val=1e200) == 1.0
        assert calculate_ssim(pos, neg, max_val=1e200) == pytest.approx(-0.9999, abs=1e-4)

        zero_mean = np.array([[1e200, -1e200], [1e200, -1e200]], dtype=np.float64)
        assert calculate_ssim(zero_mean, zero_mean, max_val=1.0) == 1.0
        assert calculate_ssim(zero_mean, -zero_mean, max_val=1.0) == -1.0


def test_strict_scalar_dimension_and_dtype_validation():
    img_2d = np.ones((176, 176), dtype=np.uint8)
    img_4d = np.ones((1, 16, 16, 3), dtype=np.uint8)

    # calculate_bpp must reject non-integer, non-finite, and boolean dimensions
    for bad_dim in (float("nan"), float("inf"), 64.5, True):
        with pytest.raises(ValueError, match="positive integers"):
            calculate_bpp(100, bad_dim, 64)
        with pytest.raises(ValueError, match="positive integers"):
            calculate_bpp(100, 64, bad_dim)

    # NumPy integer types are valid integer dimensions and window sizes
    assert calculate_bpp(128, np.int64(16), np.int64(16)) == 4.0
    assert calculate_ms_ssim(img_2d, img_2d, win_size=np.int64(11)) == 1.0

    # Booleans must be rejected for numeric scalar parameters
    with pytest.raises(ValueError, match="max_val"):
        calculate_psnr(img_2d, img_2d, max_val=True)
    with pytest.raises(ValueError, match="max_val"):
        calculate_ssim(img_2d, img_2d, max_val=True)
    with pytest.raises(ValueError, match="k1 and k2"):
        calculate_ssim(img_2d, img_2d, k1=True)
    with pytest.raises(ValueError, match="sigma must be positive"):
        calculate_ms_ssim(img_2d, img_2d, sigma=True)
    with pytest.raises(ValueError, match="non-negative"):
        calculate_rate_distortion(True, 1.0)
    with pytest.raises(ValueError, match="non-negative"):
        calculate_rate_distortion(0.5, 1.0, lambda_param=True)
    with pytest.raises(ValueError, match="finite and non-negative"):
        calculate_compression_ratio(True, 10)
    with pytest.raises(ValueError, match="finite positive integer"):
        calculate_compression_ratio(100, True)
    with pytest.raises(ValueError, match="finite and non-negative"):
        calculate_bpp(True, 16, 16)

    # Complex arrays must be rejected rather than silently dropping imaginary components
    complex_img = np.ones((4, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match="real-valued"):
        calculate_psnr(complex_img, complex_img + 2j)
    with pytest.raises(ValueError, match="real-valued"):
        calculate_ssim(complex_img, complex_img + 2j)
    with pytest.raises(ValueError, match="real-valued"):
        calculate_mae(complex_img, complex_img + 2j)

    # evaluate_compression_suite must reject 4D batch arrays
    with pytest.raises(ValueError, match="2-dimensional"):
        evaluate_compression_suite(img_4d, img_4d, compressed_bytes=16)


def test_tiny_magnitude_underflow_safety():
    rng = np.random.default_rng(123)
    base = rng.uniform(0.0, 1.0, size=(176, 176))
    noisy = np.clip(base + rng.normal(0.0, 0.15, size=base.shape), 0.0, 1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # PSNR with subnormal-squared differences must not underflow to inf
        a_const = np.full((4, 4), 1e-200, dtype=np.float64)
        b_const = np.full((4, 4), 0.5e-200, dtype=np.float64)
        assert calculate_psnr(a_const, b_const, max_val=1e-200) == pytest.approx(
            6.0206, abs=1e-4
        )
        assert calculate_psnr(a_const, np.zeros_like(a_const), max_val=1.0) == pytest.approx(
            4000.0, abs=1e-4
        )

        # SSIM and MS-SSIM must be scale-invariant at 1e-200 with no divide warnings
        assert calculate_ssim(a_const, b_const, max_val=1e-200) == pytest.approx(
            0.8, abs=1e-4
        )
        assert calculate_ssim(
            base * 1e-200, noisy * 1e-200, max_val=1e-200
        ) == calculate_ssim(base, noisy, max_val=1.0)
        assert calculate_ms_ssim(
            base * 1e-200, noisy * 1e-200, max_val=1e-200
        ) == calculate_ms_ssim(base, noisy, max_val=1.0)

        # Identical all-zero images remain 1.0 with no warnings
        zeros = np.zeros((176, 176), dtype=np.float64)
        assert calculate_ssim(zeros, zeros, max_val=1e-200) == 1.0
        assert calculate_ms_ssim(zeros, zeros, max_val=1e-200) == 1.0


def test_ms_ssim_and_ssim_extreme_parameter_stability():
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Non-constant image at scale=1e150 previously overflowed sigma_x_sq * sigma_y_sq
        stripes = np.ones((176, 176), dtype=np.float64) * 1e150
        stripes[:, :88] = -1e150
        assert calculate_ms_ssim(stripes, stripes, max_val=1e150) == 1.0
        assert calculate_ms_ssim(stripes, -stripes, max_val=1e150) == 0.0

        # Mixed k1*max_val overflow must not corrupt cs_term or emit divide warnings
        a = np.array([[0.0, 1e200], [0.0, 1e200]], dtype=np.float64)
        b = np.array([[1e200, 0.0], [1e200, 0.0]], dtype=np.float64)
        assert calculate_ssim(a, b, k1=1e200, k2=0.03, max_val=1e200) == pytest.approx(
            (-0.5 + 0.0009) / (0.5 + 0.0009), abs=1e-4
        )
        big_a = np.tile(a, (88, 88))
        big_b = np.tile(b, (88, 88))
        assert calculate_ms_ssim(big_a, big_b, k1=1e200, k2=0.03, max_val=1e200) == 0.0
        assert calculate_ms_ssim(big_a, big_a, k1=1e200, k2=0.03, max_val=1e200) == 1.0

        # Very small sigma previously caused 0/0 NaN in Gaussian kernel (returning 0.0)
        assert calculate_ms_ssim(big_a, big_a, max_val=1e200, sigma=1e-200) == 1.0
        assert calculate_ms_ssim(big_a, big_a, max_val=1e200, sigma=1e308) == 1.0


def test_strict_sequence_and_large_int_validation():
    r_ok = [0.1, 0.2, 0.4, 0.8]
    p_ok = [28.0, 31.0, 34.0, 37.0]
    img = np.ones((176, 176), dtype=np.uint8)

    # Oversized Python int must raise ValueError instead of OverflowError
    with pytest.raises(ValueError, match="max_val"):
        calculate_psnr(img, img, max_val=10**400)
    with pytest.raises(ValueError, match="finite and non-negative"):
        calculate_bpp(10**400, 16, 16)

    # np.bool_ must be rejected as a scalar parameter
    with pytest.raises(ValueError, match="max_val"):
        calculate_psnr(img, img, max_val=np.bool_(True))

    # BD-Rate and BD-PSNR must reject bool, mixed bool, complex, and string sequences
    bad_sequences = [
        [True, False, True, True],
        [True, 0.2, 0.4, 0.8],
        [0.1 + 0j, 0.2, 0.4, 0.8],
        ["0.1", "0.2", "0.4", "0.8"],
        np.array([True, True, False, True]),
        np.array([0.1, 0.2, 0.4, 0.8], dtype=np.complex128),
        "0.12",
    ]
    for bad in bad_sequences:
        with pytest.raises(ValueError):
            calculate_bd_rate(bad, p_ok, r_ok, p_ok)
        with pytest.raises(ValueError):
            calculate_bd_psnr(r_ok, bad, r_ok, p_ok)

    # MS-SSIM weights must reject bool, mixed bool, complex, and string sequences
    for bad_w in (
        [True, False],
        [True, 0.5],
        [0.5 + 1j, 0.5],
        ["0.5", "0.5"],
        np.array([True, True]),
        np.array([0.5, 0.5], dtype=np.complex128),
        "12",
    ):
        with pytest.raises(ValueError):
            calculate_ms_ssim(img, img, weights=bad_w)


def test_evaluate_compression_suite_unrounded_bpp_in_rd_cost():
    # 1 byte on 1000x1000 image -> true bpp = 8e-6 (rounds to 0.0 at 4 decimals)
    orig = np.zeros((1000, 1000), dtype=np.uint8)
    suite = evaluate_compression_suite(orig, orig, compressed_bytes=1, lambda_param=1.0)
    assert suite["bpp"] == 0.0
    assert suite["rd_cost"] == pytest.approx(8e-6, abs=1e-7)


def test_psnr_mixed_scale_underflow_and_large_max_val_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Mixed-scale pixel difference previously underflowed diff**2 to 0.0 -> inf
        a = np.array([[1.0, 0.0]], dtype=np.float64)
        b = np.array([[1.0, 1e-200]], dtype=np.float64)
        assert calculate_psnr(a, b, max_val=1.0) == pytest.approx(4003.0103, abs=1e-4)

        # Large max_val / sqrt(mse) previously overflowed to inf
        c = np.array([[1.0, 1.0]], dtype=np.float64)
        d = np.array([[1.0, 1.0 - 1e-10]], dtype=np.float64)
        assert calculate_psnr(c, d, max_val=1e308) == pytest.approx(6363.0103, abs=1e-4)

        # Extreme opposite values near float64 max must not overflow subtraction
        e = np.array([[1e308, 0.0]], dtype=np.float64)
        f = np.array([[-1e308, 0.0]], dtype=np.float64)
        assert calculate_psnr(e, f, max_val=1e308) == pytest.approx(-3.0103, abs=1e-4)


def test_ms_ssim_weight_sum_overflow_safety():
    zeros = np.zeros((176, 176), dtype=np.float64)
    white = np.full((176, 176), 255.0, dtype=np.float64)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = calculate_ms_ssim(zeros, white, weights=(1.0, 1.0))
        # Huge weights previously overflowed np.sum(weights) to inf, yielding 1.0
        actual = calculate_ms_ssim(zeros, white, weights=(1e308, 1e308))
        assert actual == expected
        assert actual < 0.1

        # Mixed finite and near-max weights also normalize cleanly
        assert calculate_ms_ssim(zeros, zeros, weights=(1.0, 1e308, 1e308)) == 1.0


def test_bpp_and_mae_premature_overflow_safety():
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Multiplying by 8.0 before dividing previously overflowed to inf
        assert calculate_bpp(1e308, 10, 10) == pytest.approx(8e306, rel=1e-12)
        assert calculate_bpp(10**308, 10, 10) == pytest.approx(8e306, rel=1e-12)

        # evaluate_compression_suite must not overflow raw_bpp either
        orig = np.zeros((10, 10), dtype=np.uint8)
        suite = evaluate_compression_suite(
            orig, orig, compressed_bytes=1e308, lambda_param=1.0
        )
        assert suite["bpp"] == pytest.approx(8e306, rel=1e-12)
        assert suite["rd_cost"] == pytest.approx(8e306, rel=1e-12)

        # MAE subtraction must not prematurely overflow when mean fits in float64
        a = np.array([[1e308, 0.0, 0.0, 0.0]], dtype=np.float64)
        b = np.array([[-1e308, 0.0, 0.0, 0.0]], dtype=np.float64)
        assert calculate_mae(a, b) == pytest.approx(5e307, rel=1e-12)


def test_non_numeric_image_dtypes_and_sequence_overflow_validation():
    # bool, str, and object arrays (including complex-in-object) must raise ValueError
    bad_images = [
        np.array([[True, False], [False, True]]),
        np.array([["1", "2"], ["3", "4"]]),
        np.array([[1 + 2j, 0], [0, 0]], dtype=object),
        np.array([[1.0, None], [0.0, 0.0]], dtype=object),
        np.array([[True, False], [True, True]], dtype=object),
    ]
    for bad in bad_images:
        with pytest.raises(ValueError, match="real-valued numeric"):
            calculate_psnr(bad, bad)
        with pytest.raises(ValueError, match="real-valued numeric"):
            calculate_ssim(bad, bad)
        with pytest.raises(ValueError, match="real-valued numeric"):
            calculate_mae(bad, bad)

    # Mixed valid + invalid dtype pair must also be rejected
    good = np.ones((2, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="real-valued numeric"):
        calculate_psnr(good, np.ones((2, 2), dtype=bool))

    # Oversized Python ints and bytearray must raise ValueError, not OverflowError
    r_ok = [0.1, 0.2, 0.4, 0.8]
    p_ok = [28.0, 31.0, 34.0, 37.0]
    img = np.ones((176, 176), dtype=np.uint8)
    for bad_seq in ([10**400, 1.0, 2.0, 3.0], bytearray(b"1234")):
        with pytest.raises(ValueError):
            calculate_bd_rate(bad_seq, p_ok, r_ok, p_ok)
        with pytest.raises(ValueError):
            calculate_bd_psnr(r_ok, bad_seq, r_ok, p_ok)
        with pytest.raises(ValueError):
            calculate_ms_ssim(img, img, weights=bad_seq)


def test_psnr_subnormal_diff_alongside_extreme_values():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Unconditional halving when scale > 1e307 previously underflowed 5e-324 to 0.0 -> inf
        a = np.array([[1e308, 0.0]], dtype=np.float64)
        b = np.array([[1e308, 5e-324]], dtype=np.float64)
        psnr = calculate_psnr(a, b, max_val=1.0)
        assert np.isfinite(psnr)
        assert psnr == pytest.approx(6469.1346, abs=1e-4)

        # Elementwise overflow in opposite-sign extreme pixels still falls back safely
        c = np.array([[1e308, 0.0]], dtype=np.float64)
        d = np.array([[-1e308, 0.0]], dtype=np.float64)
        assert calculate_psnr(c, d, max_val=1e308) == pytest.approx(-3.0103, abs=1e-4)


def test_mae_and_suite_mse_mean_and_square_overflow_safety():
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # True MAE fits in float64, but np.mean() summation previously overflowed to inf
        a_100 = np.full((10, 10), 1e307, dtype=np.float64)
        b_100 = np.zeros((10, 10), dtype=np.float64)
        assert calculate_mae(a_100, b_100) == pytest.approx(1e307, rel=1e-12)

        a_big = np.full((1000, 1000), 1e305, dtype=np.float64)
        b_big = np.zeros((1000, 1000), dtype=np.float64)
        assert calculate_mae(a_big, b_big) == pytest.approx(1e305, rel=1e-12)

        # Opposite-sign extreme pixels with finite mean still compute accurately
        c = np.array([[1e308, -1e308]], dtype=np.float64)
        d = np.array([[-1e308, -1e308]], dtype=np.float64)
        assert calculate_mae(c, d) == pytest.approx(1e308, rel=1e-12)

        # evaluate_compression_suite: np.mean(diff**2) previously overflowed to inf -> ValueError
        x_mean = np.full((10, 10), 1e154, dtype=np.float64)
        y_mean = np.zeros((10, 10), dtype=np.float64)
        suite_mean = evaluate_compression_suite(
            x_mean, y_mean, compressed_bytes=16, max_val=1e154
        )
        assert suite_mean["mse"] == pytest.approx(1e308, rel=1e-12)
        assert np.isfinite(suite_mean["rd_cost"])

        # evaluate_compression_suite: diff**2 overflowed elementwise even when true MSE fits
        x_sq = np.array([[1e155] + [0.0] * 99], dtype=np.float64)
        y_sq = np.zeros((1, 100), dtype=np.float64)
        suite_sq = evaluate_compression_suite(
            x_sq, y_sq, compressed_bytes=16, max_val=1e155
        )
        assert suite_sq["mse"] == pytest.approx(1e308, rel=1e-12)
        assert np.isfinite(suite_sq["rd_cost"])

        # True MSE genuinely exceeding float64 raises ValueError cleanly with no RuntimeWarning
        x_huge = np.full((4, 4), 1e200, dtype=np.float64)
        y_huge = np.full((4, 4), -1e200, dtype=np.float64)
        with pytest.raises(ValueError, match="finite and non-negative"):
            evaluate_compression_suite(x_huge, y_huge, compressed_bytes=16, max_val=1e200)


def test_bpp_float_bytes_with_oversized_int_dimensions():
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # float / int where int > float64 max previously raised OverflowError
        assert calculate_bpp(1e308, 10**309, 1) == pytest.approx(0.8, abs=1e-4)
        assert calculate_bpp(1e308, 10**200, 10**200) == 0.0
        assert calculate_bpp(1e-323, 10**400, 1) == 0.0
        assert calculate_bpp(0.0, 10**400, 1) == 0.0


def test_bjontegaard_extreme_axis_and_value_stability():
    r_ok = [0.1, 0.2, 0.4, 0.8]
    r_better = [0.08, 0.16, 0.32, 0.64]

    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # Huge independent-axis span previously overflowed mapparms subtraction
        huge_psnr = [-1e308, -0.5e308, 0.5e308, 1e308]
        assert calculate_bd_rate(r_ok, huge_psnr, r_ok, huge_psnr) == 0.0
        assert calculate_bd_rate(r_ok, huge_psnr, r_better, huge_psnr) == pytest.approx(
            -20.0, abs=0.01
        )

        # Tiny independent-axis span previously overflowed mapparms division (2.0 / oldlen)
        subnormal_psnr = [0.0, 1e-323, 2e-323, 3e-323]
        assert calculate_bd_rate(r_ok, subnormal_psnr, r_ok, subnormal_psnr) == 0.0
        tiny_psnr = [0.0, 1e-309, 2e-309, 3e-309]
        assert calculate_bd_rate(r_ok, tiny_psnr, r_better, tiny_psnr) == pytest.approx(
            -20.0, abs=0.01
        )

        # Huge dependent values previously emitted invalid multiply NaN in polyint
        huge_y = [1e308, 1e308, 1e308, 1e308]
        assert calculate_bd_psnr(r_ok, huge_y, r_ok, huge_y) == 0.0
        with pytest.raises(ValueError, match="diverged"):
            calculate_bd_psnr(r_ok, huge_y, r_ok, [-1e308] * 4)

        # Wide rate span with large PSNR previously overflowed polyint coefficient scaling
        wide_rates = [1e-300, 1e-100, 1e100, 1e300]
        assert calculate_bd_psnr(wide_rates, [1e307] * 4, wide_rates, [1e307] * 4) == 0.0

        # Collapsed overlap interval in normalized coordinates raises cleanly
        with pytest.raises(ValueError, match="diverged"):
            calculate_bd_rate(
                r_ok,
                [0.0, 1e99, 5e99, 1e100],
                r_ok,
                [1.0, 1.3, 1.7, 2.0],
            )


def test_narrow_float_scalar_promotion_and_return_types():
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        # np.float16 / np.float32 scalars must promote to float64 before arithmetic/rounding
        bpp_f16 = calculate_bpp(np.float16(10000), 10, 10)
        assert bpp_f16 == 800.0
        assert type(bpp_f16) is float

        bpp_f32 = calculate_bpp(np.float32(1e38), 10, 10)
        assert bpp_f32 == pytest.approx(8e36, rel=1e-6)
        assert type(bpp_f32) is float

        assert type(calculate_bpp(np.float32(10.0), 10, 10)) is float

        ratio_f16 = calculate_compression_ratio(np.float16(10000), np.float16(0.5))
        assert ratio_f16 == 20000.0
        assert type(ratio_f16) is float

        ratio_f32 = calculate_compression_ratio(np.float32(1e38), np.float32(0.1))
        assert ratio_f32 == pytest.approx(1e39, rel=1e-6)
        assert type(ratio_f32) is float

        assert type(calculate_compression_ratio(np.float32(100.0), np.float32(25.0))) is float

        rd_f16 = calculate_rate_distortion(
            np.float16(10000), np.float16(0.0), np.float16(10.0)
        )
        assert rd_f16 == 100000.0
        assert type(rd_f16) is float

        rd_f32 = calculate_rate_distortion(
            np.float32(1e38), np.float32(0.0), np.float32(10.0)
        )
        assert rd_f32 == pytest.approx(1e39, rel=1e-6)
        assert type(rd_f32) is float

        orig = np.zeros((10, 10), dtype=np.uint8)
        suite = evaluate_compression_suite(
            orig, orig, compressed_bytes=np.float16(10000), lambda_param=np.float16(1.0)
        )
        assert suite["bpp"] == 800.0
        assert suite["rd_cost"] == 800.0
        assert type(suite["bpp"]) is float
        assert type(suite["compression_ratio"]) is float


if __name__ == "__main__":
    unittest.main()
