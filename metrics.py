import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_DEFAULT_MS_SSIM_WEIGHTS: tuple[float, ...] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _is_real_scalar(value: Any) -> bool:
    """Return True if value is a real numeric scalar (excluding bool)."""
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, float, np.integer, np.floating)
    )


def _is_finite_real(value: Any) -> bool:
    """Return True if value is a finite real scalar (excluding bool)."""
    if not _is_real_scalar(value):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _as_real_1d_array(
    values: Sequence[float] | np.ndarray,
    *,
    ndim_error: str,
    type_error: str,
) -> np.ndarray:
    """Validate and convert a 1D sequence/array of real numeric values to float64."""
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(type_error)  # noqa: TRY004
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(ndim_error)
        if values.dtype.kind not in ("i", "u", "f"):
            raise ValueError(type_error)
        return values.astype(np.float64, copy=False)

    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1:
        raise ValueError(ndim_error)
    if not all(_is_real_scalar(item) for item in raw):
        raise ValueError(type_error)
    try:
        return raw.astype(np.float64)
    except OverflowError as exc:
        raise ValueError(type_error) from exc


def _validate_image_pair(
    original: np.ndarray, compressed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Validate an image pair, ensure finite real values, and cast both arrays to float64."""
    if original.shape != compressed.shape:
        raise ValueError("Original and compressed images must have the same dimensions.")
    if original.size == 0:
        raise ValueError("Input images cannot be empty.")
    if original.dtype.kind not in ("i", "u", "f") or compressed.dtype.kind not in (
        "i",
        "u",
        "f",
    ):
        raise ValueError("Input images must contain real-valued numeric data.")
    orig_float = original.astype(np.float64)
    comp_float = compressed.astype(np.float64)
    if not (np.all(np.isfinite(orig_float)) and np.all(np.isfinite(comp_float))):
        raise ValueError("Input images must contain only finite values.")
    return orig_float, comp_float


def _safe_diff(orig: np.ndarray, comp: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (diff, scale_factor) such that the true difference is diff * scale_factor.

    Subtracts directly unless elementwise subtraction overflows float64,
    preserving subnormal differences even when extreme finite values are present.
    """
    with np.errstate(over="ignore"):
        diff = orig - comp
    if np.all(np.isfinite(diff)):
        return diff, 1.0
    return (orig * 0.5) - (comp * 0.5), 2.0


def _resolve_max_val(
    original: np.ndarray,
    compressed: np.ndarray,
    orig_float: np.ndarray,
    comp_float: np.ndarray,
    max_val: float | None,
) -> float:
    """Resolve explicit or inferred pixel dynamic range (max_val) for an image pair."""
    if max_val is not None:
        if not _is_finite_real(max_val) or float(max_val) <= 0:
            raise ValueError("max_val must be positive.")
        return float(max_val)

    if original.dtype == np.uint8 and compressed.dtype == np.uint8:
        return 255.0
    if original.dtype == np.uint16 and compressed.dtype == np.uint16:
        return 65535.0

    min_px = min(float(np.min(orig_float)), float(np.min(comp_float)))
    max_px = max(float(np.max(orig_float)), float(np.max(comp_float)))
    if min_px >= 0.0 and max_px <= 1.0:
        return 1.0
    if max_px <= 255.0:
        return 255.0
    if max_px <= 65535.0:
        return 65535.0
    return max_px


def _validate_ssim_params(max_val: float, k1: float, k2: float) -> tuple[float, float, float]:
    """Validate SSIM range/stability parameters and return (max_val, k1, k2) as floats."""
    if not _is_finite_real(max_val) or float(max_val) <= 0:
        raise ValueError("max_val must be positive.")
    if (
        not (_is_finite_real(k1) and _is_finite_real(k2))
        or float(k1) <= 0
        or float(k2) <= 0
    ):
        raise ValueError("Stability constants k1 and k2 must be positive.")
    return float(max_val), float(k1), float(k2)


def _scaled_stability_constant(max_abs: float, max_val: float, k: float) -> float | None:
    """Return ((k * max_val) / max_abs) ** 2, or None if it dominates normalized inputs."""
    log_root = math.log(k) + math.log(max_val) - math.log(max_abs)
    if log_root > 150.0 * math.log(10.0):
        return None
    if log_root < -150.0 * math.log(10.0):
        return 0.0
    root = math.exp(log_root)
    return root * root


def _scale_for_ssim(
    orig: np.ndarray,
    comp: np.ndarray,
    max_val: float,
    k1: float,
    k2: float,
) -> tuple[np.ndarray, np.ndarray, float | None, float | None]:
    """Rescale extreme-magnitude inputs to avoid float64 overflow/underflow when squaring."""
    max_abs = max(float(np.max(np.abs(orig))), float(np.max(np.abs(comp))))
    if max_abs == 0.0:
        return orig, comp, None, None

    k1_l = k1 * max_val
    k2_l = k2 * max_val
    needs_scaling = (
        not (math.isfinite(k1_l) and math.isfinite(k2_l))
        or max_abs > 1e150
        or max_abs < 1e-140
        or k1_l > 1e150
        or k2_l > 1e150
        or k1_l < 1e-140
        or k2_l < 1e-140
    )
    if needs_scaling:
        return (
            orig / max_abs,
            comp / max_abs,
            _scaled_stability_constant(max_abs, max_val, k1),
            _scaled_stability_constant(max_abs, max_val, k2),
        )
    return orig, comp, k1_l * k1_l, k2_l * k2_l


def _gaussian_kernel_1d(win_size: int, sigma: float) -> np.ndarray:
    """Create a normalized 1D Gaussian kernel of length win_size."""
    coords = np.arange(win_size, dtype=np.float64) - (win_size - 1) / 2.0
    with np.errstate(over="ignore"):
        scaled = coords / sigma
        kernel = np.exp(-0.5 * (scaled * scaled))
    return kernel / np.sum(kernel)


def _gaussian_blur_valid(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Apply separable 2D valid convolution along spatial axes (H, W) of a 2D or 3D array."""
    win_size = kernel.shape[0]
    conv_y = sliding_window_view(image, win_size, axis=0) @ kernel
    return sliding_window_view(conv_y, win_size, axis=1) @ kernel


def _downsample_2x(image: np.ndarray) -> np.ndarray:
    """Downsample a 2D or 3D image by a factor of 2 using 2x2 average pooling."""
    h, w = image.shape[:2]
    even_h = h - (h % 2)
    even_w = w - (w % 2)
    cropped = image[:even_h, :even_w]
    return 0.25 * (
        cropped[0::2, 0::2]
        + cropped[1::2, 0::2]
        + cropped[0::2, 1::2]
        + cropped[1::2, 1::2]
    )


def calculate_psnr(
    original: np.ndarray, compressed: np.ndarray, max_val: float = 255.0
) -> float:
    """
    Calculate the Peak Signal-to-Noise Ratio (PSNR) between the original and compressed images.
    PSNR is a standard metric used to measure the quality of reconstruction of lossy compression codecs.
    Higher PSNR generally indicates that the reconstruction is of higher quality.

    Args:
        original (np.ndarray): The original uncompressed image array (RGB or Grayscale)
        compressed (np.ndarray): The reconstructed compressed image array
        max_val (float): Maximum possible pixel value (255.0 for 8-bit, 1.0 for normalized)

    Returns:
        float: PSNR value in decibels (dB), or float('inf') if images are identical
    """
    if not _is_finite_real(max_val) or float(max_val) <= 0:
        raise ValueError("max_val must be positive.")

    orig_float, comp_float = _validate_image_pair(original, compressed)
    max_val_f = float(max_val)

    # Compute PSNR via normalized differences in log10 space to prevent float64
    # overflow/underflow for extreme magnitudes, mixed scales, or large max_val.
    diff, scale_factor = _safe_diff(orig_float, comp_float)
    diff_scale = float(np.max(np.abs(diff)))
    if diff_scale == 0.0:
        return float("inf")

    norm_diff = diff / diff_scale
    scaled_mse = float(np.mean(norm_diff * norm_diff))
    psnr = 20.0 * (
        math.log10(max_val_f)
        - math.log10(scale_factor)
        - math.log10(diff_scale)
        - 0.5 * math.log10(scaled_mse)
    )
    return round(psnr, 4)


def calculate_compression_ratio(
    original_size_bytes: int, compressed_size_bytes: int
) -> float:
    """
    Calculate the compression ratio achieved by the neural compressor.

    Args:
        original_size_bytes (int): Size of the original image
        compressed_size_bytes (int): Size of the compressed bitstream

    Returns:
        float: The compression ratio (e.g., 5.0 means the compressed file is 5x smaller)
    """
    if not _is_finite_real(original_size_bytes) or original_size_bytes < 0:
        raise ValueError("Original size must be finite and non-negative.")
    if not _is_finite_real(compressed_size_bytes) or compressed_size_bytes <= 0:
        raise ValueError("Compressed size must be a finite positive integer.")

    return round(float(original_size_bytes) / float(compressed_size_bytes), 2)


def calculate_bpp(compressed_size_bytes: int, width: int, height: int) -> float:
    """
    Calculate Bits Per Pixel (BPP), standard efficiency metric in image compression.

    Args:
        compressed_size_bytes (int): Size of the compressed bitstream in bytes
        width (int): Image width in pixels
        height (int): Image height in pixels

    Returns:
        float: BPP value representing bits consumed per pixel
    """
    if not _is_finite_real(compressed_size_bytes) or compressed_size_bytes < 0:
        raise ValueError("Compressed size must be finite and non-negative.")
    if (
        isinstance(width, bool)
        or not isinstance(width, (int, np.integer))
        or isinstance(height, bool)
        or not isinstance(height, (int, np.integer))
        or width <= 0
        or height <= 0
    ):
        raise ValueError("Image dimensions must be positive integers.")

    num_pixels = int(width) * int(height)
    size_f = float(compressed_size_bytes)
    if size_f == 0.0:
        return 0.0
    try:
        bpp = (size_f / num_pixels) * 8.0
    except OverflowError:
        log_bpp = math.log(size_f) + math.log(8.0) - math.log(num_pixels)
        bpp = 0.0 if log_bpp < -745.0 else math.exp(log_bpp)
    return round(bpp, 4)


def calculate_ssim(
    original: np.ndarray,
    compressed: np.ndarray,
    k1: float = 0.01,
    k2: float = 0.03,
    max_val: float = 255.0,
) -> float:
    """
    Calculate Mean Structural Similarity Index Measure (SSIM) between two images.
    Measures perceived image degradation by evaluating luminance, contrast, and structure.

    Args:
        original (np.ndarray): Original image array
        compressed (np.ndarray): Compressed/reconstructed image array
        k1 (float): Small constant to stabilize division near zero luminance
        k2 (float): Small constant to stabilize division near zero contrast
        max_val (float): Dynamic range of pixel values (typically 255 for 8-bit)

    Returns:
        float: SSIM index ranging from -1 to 1 (1 indicates perfect structural match)
    """
    max_val_f, k1_f, k2_f = _validate_ssim_params(max_val, k1, k2)

    orig, comp = _validate_image_pair(original, compressed)
    orig, comp, c1, c2 = _scale_for_ssim(orig, comp, max_val_f, k1_f, k2_f)

    mu_x = float(np.mean(orig))
    mu_y = float(np.mean(comp))

    # Use population statistics (ddof=0) consistently for variances and covariance
    # so |2 * sigma_xy| <= sigma_x^2 + sigma_y^2 holds for any image size >= 1 pixel.
    sigma_x_sq = float(np.var(orig))
    sigma_y_sq = float(np.var(comp))
    sigma_xy = float(np.mean((orig - mu_x) * (comp - mu_y)))

    if c1 is None:
        l_term = 1.0
    else:
        l_denom = mu_x * mu_x + mu_y * mu_y + c1
        l_term = 1.0 if l_denom == 0.0 else (2.0 * mu_x * mu_y + c1) / l_denom

    if c2 is None:
        cs_term = 1.0
    else:
        cs_denom = sigma_x_sq + sigma_y_sq + c2
        cs_term = 1.0 if cs_denom == 0.0 else (2.0 * sigma_xy + c2) / cs_denom

    ssim = max(-1.0, min(1.0, l_term * cs_term))
    return round(ssim, 4)


def calculate_ms_ssim(
    original: np.ndarray,
    compressed: np.ndarray,
    k1: float = 0.01,
    k2: float = 0.03,
    max_val: float = 255.0,
    win_size: int = 11,
    sigma: float = 1.5,
    weights: Sequence[float] = _DEFAULT_MS_SSIM_WEIGHTS,
) -> float:
    """
    Calculate Multi-Scale Structural Similarity Index Measure (MS-SSIM).

    Implements Wang et al. (2003) multi-scale perceptual quality assessment across
    dyadic image pyramid scales using a separable 2D Gaussian window. Contrast and
    structure similarity are evaluated at every scale, and luminance similarity is
    incorporated at the coarsest scale.

    Args:
        original (np.ndarray): Original 2D (H, W) or 3D (H, W, C) image array.
        compressed (np.ndarray): Compressed/reconstructed image array of same shape.
        k1 (float): Small constant to stabilize division near zero luminance.
        k2 (float): Small constant to stabilize division near zero contrast.
        max_val (float): Dynamic range of pixel values (255.0 for 8-bit, 1.0 for float).
        win_size (int): Odd side length >= 3 of the square Gaussian window.
        sigma (float): Standard deviation of the Gaussian window.
        weights (Sequence[float]): Non-negative per-scale weights (normalized internally);
            defaults to the 5-scale Wang et al. (2003) weights.

    Returns:
        float: MS-SSIM score in [0.0, 1.0] (1.0 indicates identical structure).
    """
    max_val_f, k1_f, k2_f = _validate_ssim_params(max_val, k1, k2)

    if (
        isinstance(win_size, bool)
        or not isinstance(win_size, (int, np.integer))
        or win_size < 3
        or win_size % 2 == 0
    ):
        raise ValueError("win_size must be an odd integer >= 3.")
    win_size_int = int(win_size)
    if not _is_finite_real(sigma) or float(sigma) <= 0:
        raise ValueError("sigma must be positive.")

    w_arr = _as_real_1d_array(
        weights,
        ndim_error="weights must be a non-empty 1D sequence.",
        type_error="weights must contain finite non-negative values with a positive sum.",
    )
    if w_arr.size == 0:
        raise ValueError("weights must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0):
        raise ValueError(
            "weights must contain finite non-negative values with a positive sum."
        )
    max_w = float(np.max(w_arr))
    if max_w <= 0.0:
        raise ValueError(
            "weights must contain finite non-negative values with a positive sum."
        )
    scaled_w = w_arr / max_w
    norm_weights = scaled_w / np.sum(scaled_w)

    orig, comp = _validate_image_pair(original, compressed)
    if orig.ndim not in (2, 3):
        raise ValueError("Input images must be 2D (H, W) or 3D (H, W, C) arrays.")

    num_scales = len(norm_weights)
    h, w = orig.shape[:2]
    min_required = win_size_int * (2 ** (num_scales - 1))
    if h < min_required or w < min_required:
        raise ValueError(
            f"Image spatial dimensions ({h}x{w}) must be at least "
            f"{min_required}x{min_required} for {num_scales} scales "
            f"with win_size={win_size_int}."
        )

    curr_orig, curr_comp, c1, c2 = _scale_for_ssim(orig, comp, max_val_f, k1_f, k2_f)
    kernel = _gaussian_kernel_1d(win_size_int, float(sigma))
    ms_ssim_val = 1.0

    for scale_idx in range(num_scales):
        # Center per channel before computing second moments to avoid catastrophic cancellation
        # on images with large DC offsets relative to local contrast.
        mean_orig = np.mean(curr_orig, axis=(0, 1), keepdims=True)
        mean_comp = np.mean(curr_comp, axis=(0, 1), keepdims=True)
        orig_c = curr_orig - mean_orig
        comp_c = curr_comp - mean_comp

        mu_x_c = _gaussian_blur_valid(orig_c, kernel)
        mu_y_c = _gaussian_blur_valid(comp_c, kernel)

        # Clamp local variances at 0.0 and enforce Cauchy-Schwarz on covariance so
        # floating-point cancellation never breaks |cs_map| <= 1 or identity cs_map == 1.
        sigma_x_sq = np.maximum(
            0.0, _gaussian_blur_valid(orig_c * orig_c, kernel) - mu_x_c * mu_x_c
        )
        sigma_y_sq = np.maximum(
            0.0, _gaussian_blur_valid(comp_c * comp_c, kernel) - mu_y_c * mu_y_c
        )
        sigma_xy = _gaussian_blur_valid(orig_c * comp_c, kernel) - mu_x_c * mu_y_c
        max_cov = np.sqrt(sigma_x_sq) * np.sqrt(sigma_y_sq)
        sigma_xy = np.clip(sigma_xy, -max_cov, max_cov)

        if c2 is None:
            cs_val = 1.0
        else:
            cs_denom = sigma_x_sq + sigma_y_sq + c2
            cs_map = np.divide(
                2.0 * sigma_xy + c2,
                cs_denom,
                out=np.ones_like(cs_denom),
                where=cs_denom != 0.0,
            )
            cs_val = max(0.0, float(np.mean(cs_map)))
        weight = float(norm_weights[scale_idx])

        if scale_idx < num_scales - 1:
            ms_ssim_val *= cs_val**weight
            curr_orig = _downsample_2x(curr_orig)
            curr_comp = _downsample_2x(curr_comp)
        else:
            if c1 is None:
                l_val = 1.0
            else:
                mu_x = mu_x_c + mean_orig
                mu_y = mu_y_c + mean_comp
                l_denom = mu_x * mu_x + mu_y * mu_y + c1
                l_map = np.divide(
                    2.0 * mu_x * mu_y + c1,
                    l_denom,
                    out=np.ones_like(l_denom),
                    where=l_denom != 0.0,
                )
                l_val = max(0.0, float(np.mean(l_map)))
            ms_ssim_val *= (l_val * cs_val) ** weight

    return round(max(0.0, min(1.0, ms_ssim_val)), 4)


def calculate_mae(original: np.ndarray, compressed: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error (MAE / L1 loss) between original and reconstructed images.
    Preserves sharper edges and texture detail compared to L2/MSE in perceptual neural codecs.

    Args:
        original (np.ndarray): Original image array
        compressed (np.ndarray): Reconstructed image array

    Returns:
        float: MAE value representing average absolute pixel deviation
    """
    orig_float, comp_float = _validate_image_pair(original, compressed)
    diff, scale_factor = _safe_diff(orig_float, comp_float)
    abs_diff = np.abs(diff)
    diff_scale = float(np.max(abs_diff))
    if diff_scale == 0.0:
        return 0.0
    mean_norm = float(np.mean(abs_diff / diff_scale))
    mae = (mean_norm * scale_factor) * diff_scale
    return round(mae, 4)


def calculate_rate_distortion(
    bpp: float, distortion_mse: float, lambda_param: float = 0.01
) -> float:
    """
    Calculate Rate-Distortion cost: J = D + lambda * R.
    Standard optimization objective in learned neural image compression trade-offs.

    Args:
        bpp (float): Rate in bits per pixel
        distortion_mse (float): Distortion measured via Mean Squared Error (MSE)
        lambda_param (float): Lagrange multiplier controlling rate vs quality trade-off

    Returns:
        float: Combined Rate-Distortion objective value
    """
    if (
        not (_is_finite_real(bpp) and _is_finite_real(distortion_mse))
        or bpp < 0
        or distortion_mse < 0
    ):
        raise ValueError(
            "Rate (bpp) and distortion (MSE) must be finite and non-negative."
        )
    if not _is_finite_real(lambda_param) or lambda_param < 0:
        raise ValueError(
            "Lagrange multiplier lambda_param must be finite and non-negative."
        )

    cost = float(distortion_mse) + (float(lambda_param) * float(bpp))
    return round(cost, 6)


def _map_axis_to_unit(
    values: np.ndarray, lo: float, hi: float, min_int: float, max_int: float
) -> tuple[np.ndarray, float, float]:
    """Map [lo, hi] linearly onto [-1, 1] without span or tiny-span division overflow."""
    with np.errstate(over="ignore"):
        span = hi - lo
    if math.isfinite(span):
        u_vals = 2.0 * ((values - lo) / span) - 1.0
        u_min = 2.0 * ((min_int - lo) / span) - 1.0
        u_max = 2.0 * ((max_int - lo) / span) - 1.0
        return u_vals, u_min, u_max
    half_lo = lo * 0.5
    half_span = (hi * 0.5) - half_lo
    u_vals = 2.0 * (((values * 0.5) - half_lo) / half_span) - 1.0
    u_min = 2.0 * (((min_int * 0.5) - half_lo) / half_span) - 1.0
    u_max = 2.0 * (((max_int * 0.5) - half_lo) / half_span) - 1.0
    return u_vals, u_min, u_max


def _bjontegaard_avg_diff(
    rate1: Sequence[float],
    psnr1: Sequence[float],
    rate2: Sequence[float],
    psnr2: Sequence[float],
    *,
    integrate_over_psnr: bool,
) -> float:
    """Compute the average integrated difference between two cubic-fitted RD curves."""
    r1 = _as_real_1d_array(
        rate1,
        ndim_error="Rate and PSNR inputs must be 1D sequences.",
        type_error="Rate and PSNR arrays must contain only finite real numeric values.",
    )
    r2 = _as_real_1d_array(
        rate2,
        ndim_error="Rate and PSNR inputs must be 1D sequences.",
        type_error="Rate and PSNR arrays must contain only finite real numeric values.",
    )
    d1 = _as_real_1d_array(
        psnr1,
        ndim_error="Rate and PSNR inputs must be 1D sequences.",
        type_error="Rate and PSNR arrays must contain only finite real numeric values.",
    )
    d2 = _as_real_1d_array(
        psnr2,
        ndim_error="Rate and PSNR inputs must be 1D sequences.",
        type_error="Rate and PSNR arrays must contain only finite real numeric values.",
    )

    if len(r1) != len(d1) or len(r2) != len(d2):
        raise ValueError("Rate and PSNR arrays must have identical lengths.")
    if len(r1) < 4 or len(r2) < 4:
        raise ValueError(
            "At least 4 operational RD points are required for Bjontegaard curve fitting."
        )

    if not (
        np.all(np.isfinite(r1))
        and np.all(np.isfinite(r2))
        and np.all(np.isfinite(d1))
        and np.all(np.isfinite(d2))
    ):
        raise ValueError("Rate and PSNR arrays must contain only finite values.")
    if np.any(r1 <= 0) or np.any(r2 <= 0):
        raise ValueError("Rate values must be strictly positive.")

    # Convert rates to natural log space
    lrate1 = np.log(r1)
    lrate2 = np.log(r2)

    if integrate_over_psnr:
        x1, y1, x2, y2 = d1, lrate1, d2, lrate2
        axis_label = "PSNR"
    else:
        x1, y1, x2, y2 = lrate1, d1, lrate2, d2
        axis_label = "rate"

    if len(np.unique(x1)) < 4 or len(np.unique(x2)) < 4:
        raise ValueError(
            f"At least 4 distinct {axis_label} values per curve are required for cubic fitting."
        )

    # Integration interval: overlap of independent-axis ranges
    min_int = max(float(np.min(x1)), float(np.min(x2)))
    max_int = min(float(np.max(x1)), float(np.max(x2)))

    if min_int >= max_int:
        raise ValueError(
            f"No overlapping {axis_label} range between the two Rate-Distortion curves."
        )

    # Fit and integrate 3rd-order polynomials directly in normalized [-1, 1]
    # coordinates (domain == window) so Polynomial.fit/integ avoid Vandermonde
    # ill-conditioning, span/division overflow, and extreme-value NaNs.
    lo1, hi1 = float(np.min(x1)), float(np.max(x1))
    lo2, hi2 = float(np.min(x2)), float(np.max(x2))
    u1, u1_min, u1_max = _map_axis_to_unit(x1, lo1, hi1, min_int, max_int)
    u2, u2_min, u2_max = _map_axis_to_unit(x2, lo2, hi2, min_int, max_int)
    du1 = u1_max - u1_min
    du2 = u2_max - u2_min
    if du1 <= 0.0 or du2 <= 0.0:
        raise ValueError(
            "Fitted Bjontegaard polynomials diverged; curve difference cannot be computed."
        )

    y_max = max(float(np.max(np.abs(y1))), float(np.max(np.abs(y2))))
    if y_max > 1e150 or (0.0 < y_max < 1e-150):
        y1_fit = y1 / y_max
        y2_fit = y2 / y_max
        y_scale = y_max
    else:
        y1_fit = y1
        y2_fit = y2
        y_scale = 1.0

    poly_int1 = np.polynomial.Polynomial.fit(
        u1, y1_fit, 3, domain=[-1.0, 1.0], window=[-1.0, 1.0]
    ).integ()
    poly_int2 = np.polynomial.Polynomial.fit(
        u2, y2_fit, 3, domain=[-1.0, 1.0], window=[-1.0, 1.0]
    ).integ()

    avg1 = float(poly_int1(u1_max) - poly_int1(u1_min)) / du1
    avg2 = float(poly_int2(u2_max) - poly_int2(u2_min)) / du2
    avg_diff = (avg2 - avg1) * y_scale
    if not math.isfinite(avg_diff):
        raise ValueError(
            "Fitted Bjontegaard polynomials diverged; curve difference cannot be computed."
        )
    return avg_diff


def calculate_bd_rate(
    rate1: Sequence[float],
    psnr1: Sequence[float],
    rate2: Sequence[float],
    psnr2: Sequence[float],
) -> float:
    """
    Calculate Bjontegaard Delta Rate (BD-Rate / BD-BR).
    Standard ITU-T metric measuring the average percentage bitrate difference between
    two Rate-Distortion curves for equivalent PSNR objective reconstruction quality.
    A negative BD-rate indicates that Curve 2 is more efficient (uses less bitrate) than Curve 1.
    """
    avg_diff = _bjontegaard_avg_diff(
        rate1, psnr1, rate2, psnr2, integrate_over_psnr=True
    )

    # Convert difference in log-rate to percentage BD-Rate savings
    try:
        bd_rate_pct = (math.exp(avg_diff) - 1.0) * 100.0
    except OverflowError as exc:
        raise ValueError(
            "Fitted Bjontegaard polynomials diverged; BD-Rate cannot be computed."
        ) from exc
    return round(float(bd_rate_pct), 2)


def calculate_bd_psnr(
    rate1: Sequence[float],
    psnr1: Sequence[float],
    rate2: Sequence[float],
    psnr2: Sequence[float],
) -> float:
    """
    Calculate Bjontegaard Delta PSNR (BD-PSNR) in decibels (dB).
    Standard ITU-T metric measuring the average PSNR difference between two
    Rate-Distortion curves at equivalent bitrates. A positive BD-PSNR indicates
    that Curve 2 achieves higher reconstruction quality than Curve 1.
    """
    avg_diff = _bjontegaard_avg_diff(
        rate1, psnr1, rate2, psnr2, integrate_over_psnr=False
    )
    return round(float(avg_diff), 4)


def evaluate_compression_suite(
    original: np.ndarray,
    compressed: np.ndarray,
    compressed_bytes: int,
    lambda_param: float = 0.01,
    max_val: float | None = None,
) -> dict[str, Any]:
    """
    Computes a full battery of neural image compression metrics for an image pair.
    """
    orig_float, comp_float = _validate_image_pair(original, compressed)
    if original.ndim not in (2, 3):
        raise ValueError(
            "Input images must be 2-dimensional (H, W) or 3-dimensional (H, W, C) arrays."
        )

    resolved_max_val = _resolve_max_val(
        original, compressed, orig_float, comp_float, max_val
    )

    h, w = original.shape[:2]
    orig_bytes = original.nbytes

    psnr_val = calculate_psnr(original, compressed, max_val=resolved_max_val)
    ssim_val = calculate_ssim(original, compressed, max_val=resolved_max_val)
    mae_val = calculate_mae(original, compressed)
    bpp_val = calculate_bpp(compressed_bytes, w, h)
    raw_bpp = (float(compressed_bytes) / (w * h)) * 8.0
    ratio_val = calculate_compression_ratio(orig_bytes, compressed_bytes)

    diff, scale_factor = _safe_diff(orig_float, comp_float)
    diff_scale = float(np.max(np.abs(diff)))
    if diff_scale == 0.0:
        mse_val = 0.0
    else:
        norm_diff = diff / diff_scale
        scaled_mse = float(np.mean(norm_diff * norm_diff))
        with np.errstate(over="ignore"):
            mse_val = (
                (((scaled_mse * scale_factor) * scale_factor) * diff_scale) * diff_scale
            )
    rd_cost = calculate_rate_distortion(raw_bpp, mse_val, lambda_param=lambda_param)

    # Quality grading heuristic
    if psnr_val >= 38.0 and ssim_val >= 0.95:
        grade = "EXCELLENT"
    elif psnr_val >= 32.0 and ssim_val >= 0.88:
        grade = "GOOD"
    elif psnr_val >= 26.0:
        grade = "FAIR"
    else:
        grade = "POOR"

    return {
        "psnr_db": psnr_val,
        "ssim": ssim_val,
        "mae": mae_val,
        "mse": round(mse_val, 4),
        "bpp": bpp_val,
        "compression_ratio": ratio_val,
        "rd_cost": rd_cost,
        "perceptual_grade": grade,
        "resolution": f"{w}x{h}",
        "max_val": resolved_max_val,
    }
