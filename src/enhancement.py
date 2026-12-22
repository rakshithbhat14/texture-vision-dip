"""Stage 2 - Preprocessing and image enhancement.

Implements the operations required by the workflow:
resize, RGB/gray/HSV conversions, histogram processing (global equalisation,
CLAHE), contrast/point transforms (gamma, log), smoothing & denoising
(Gaussian, median, bilateral, non-local means) and sharpening (unsharp mask,
Laplacian). Every function returns a BGR or grayscale uint8 image ready for
the next stage.
"""

from __future__ import annotations

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# Conversions & resizing
# ----------------------------------------------------------------------------
def resize(img: np.ndarray, width: int | None = None, height: int | None = None,
           scale: float | None = None, keep_ratio: bool = True) -> np.ndarray:
    """Resize by explicit target size or by a scale factor (area interpolation)."""
    h, w = img.shape[:2]
    if scale is not None:
        return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if width is None and height is None:
        return img
    if keep_ratio:
        if width is not None:
            height = int(round(h * width / w))
        elif height is not None:
            width = int(round(w * height / h))
    return cv2.resize(img, (int(width), int(height)), interpolation=cv2.INTER_AREA)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def to_hsv(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), cv2.COLOR_RGB2HSV)


# ----------------------------------------------------------------------------
# Histogram processing & contrast enhancement
# ----------------------------------------------------------------------------
def histogram_equalize(img: np.ndarray) -> np.ndarray:
    """Global histogram equalisation on the luminance channel."""
    if img.ndim == 2:
        return cv2.equalizeHist(img)
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[..., 0] = cv2.equalizeHist(ycrcb[..., 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def clahe(img: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation (avoids noise blow-up)."""
    clahe_obj = cv2.createCLAHE(clipLimit=float(clip_limit),
                                tileGridSize=(int(tile_size), int(tile_size)))
    if img.ndim == 2:
        return clahe_obj.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = clahe_obj.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamma_correct(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Power-law (gamma) transform: gamma < 1 brightens, gamma > 1 darkens."""
    inv = 1.0 / max(float(gamma), 1e-6)
    table = ((np.arange(256) / 255.0) ** inv * 255).astype("uint8")
    return cv2.LUT(img, table)


def log_transform(img: np.ndarray) -> np.ndarray:
    """Log transform - stretches dark regions (Fourier-style range compression)."""
    imgf = img.astype(np.float32) / 255.0
    out = np.log1p(imgf * 9.0) / np.log1p(9.0)          # log(1 + I*9) normalised
    return (out * 255).astype("uint8")


def linear_contrast(img: np.ndarray, alpha: float = 1.5, beta: float = 0.0) -> np.ndarray:
    """Simple gain/offset contrast stretch: out = alpha * in + beta."""
    return np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype("uint8")


# ----------------------------------------------------------------------------
# Smoothing / denoising
# ----------------------------------------------------------------------------
def gaussian_blur(img: np.ndarray, ksize: int = 5, sigma: float = 1.5) -> np.ndarray:
    k = max(3, int(ksize) | 1)                           # force odd kernel
    return cv2.GaussianBlur(img, (k, k), sigma)


def median_blur(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    k = max(3, int(ksize) | 1)
    return cv2.medianBlur(img, k)


def bilateral_filter(img: np.ndarray, d: int = 9, sigma_color: float = 75,
                     sigma_space: float = 75) -> np.ndarray:
    """Edge-preserving smoothing."""
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def denoise_nlm(img: np.ndarray, h: float = 10.0) -> np.ndarray:
    """Non-local means denoising (strongest, but slowest option)."""
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, h, 7, 21)
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


# ----------------------------------------------------------------------------
# Sharpening
# ----------------------------------------------------------------------------
def unsharp_mask(img: np.ndarray, amount: float = 1.5, sigma: float = 1.5) -> np.ndarray:
    """Classic unsharp mask: out = in + amount * (in - blurred)."""
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)


def laplacian_sharpen(img: np.ndarray) -> np.ndarray:
    """Laplacian-based sharpening (second-derivative enhancement)."""
    if img.ndim == 2:
        lap = cv2.Laplacian(img, cv2.CV_64F, ksize=3)
        return np.clip(img.astype(np.float64) - lap, 0, 255).astype("uint8")
    lap = cv2.Laplacian(img, cv2.CV_64F, ksize=3)
    return np.clip(img.astype(np.float64) - lap, 0, 255).astype("uint8")


def sobel_sharpen(img: np.ndarray) -> np.ndarray:
    """Add the Sobel gradient magnitude back onto the image."""
    gray = to_gray(img)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = np.clip(mag, 0, 255).astype("uint8")
    return cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 1.0,
                           cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR), 0.6, 0)


ENHANCEMENT_OPS = {
    "Original": lambda img, **kw: img,
    "Histogram equalisation": histogram_equalize,
    "CLAHE": clahe,
    "Gamma correction": gamma_correct,
    "Log transform": lambda img, **kw: log_transform(img),
    "Contrast stretch": linear_contrast,
    "Gaussian blur": gaussian_blur,
    "Median blur": median_blur,
    "Bilateral filter": bilateral_filter,
    "Non-local means": denoise_nlm,
    "Unsharp mask": unsharp_mask,
    "Laplacian sharpen": laplacian_sharpen,
}
