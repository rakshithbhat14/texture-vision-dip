"""Stage 3 - Frequency-domain analysis and compression.

Implements:
* 2-D DFT/FFT spectrum visualisation (log-magnitude, DC shifted to centre)
* Ideal / Gaussian / Butterworth low-pass and high-pass filtering
* Discrete wavelet decomposition (multi-level, via PyWavelets)
* Wavelet denoising and wavelet-based compression simulation
* JPEG compression demo with measured bit-rate, MSE, PSNR and compression ratio
"""

from __future__ import annotations

import cv2
import numpy as np
import pywt


# ----------------------------------------------------------------------------
# Fourier transforms
# ----------------------------------------------------------------------------
def dft_magnitude_spectrum(gray: np.ndarray, log_scale: bool = True) -> np.ndarray:
    """Centered log-magnitude spectrum of the 2-D DFT, scaled to uint8."""
    imgf = np.float32(gray)
    dft = cv2.dft(imgf, flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    mag = cv2.magnitude(dft_shift[..., 0], dft_shift[..., 1])
    if log_scale:
        mag = np.log1p(mag)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    return mag.astype("uint8")


def _make_mask(shape: tuple[int, int], kind: str, radius: int,
               order: int = 2, highpass: bool = False) -> np.ndarray:
    """Frequency-domain filter mask (ideal / gaussian / butterworth)."""
    h, w = shape
    cy, cx = h // 2, w // 2
    y = np.arange(h) - cy
    x = np.arange(w) - cx
    dist = np.sqrt(x[None, :] ** 2 + y[:, None] ** 2)

    low = {
        "ideal": lambda d: (d <= radius).astype(np.float32),
        "gaussian": lambda d: np.exp(-(d ** 2) / (2.0 * (radius ** 2) + 1e-9)),
        "butterworth": lambda d: 1.0 / (1.0 + (d / max(radius, 1e-9)) ** (2 * order)),
    }[kind](dist)
    if highpass:
        return (1.0 - low).astype(np.float32)
    return low.astype(np.float32)


def frequency_filter(gray: np.ndarray, kind: str = "gaussian", radius: int = 40,
                     order: int = 2, highpass: bool = False) -> np.ndarray:
    """Apply a frequency-domain low/high-pass filter and return the uint8 result."""
    imgf = np.float32(gray)
    dft = cv2.dft(imgf, flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)

    mask2 = _make_mask(gray.shape[:2], kind, radius, order, highpass)[..., None]
    dft_shift *= mask2

    dft_ishift = np.fft.ifftshift(dft_shift)
    result = cv2.idft(dft_ishift)
    out = cv2.magnitude(result[..., 0], result[..., 1])
    out = cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX)
    return out.astype("uint8")


# ----------------------------------------------------------------------------
# Wavelet analysis
# ----------------------------------------------------------------------------
def wavelet_decompose(gray: np.ndarray, wavelet: str = "db2", level: int = 2) -> list:
    """Multi-level 2-D DWT. Returns [(level_name, (LL, LH, HL, HH)), ...]."""
    coeffs = pywt.wavedec2(gray.astype(np.float32), wavelet=wavelet, level=level)
    out = []
    ll = coeffs[0]
    for i, detail in enumerate(coeffs[1:], start=1):
        lh, hl, hh = detail
        out.append((f"Level {i}", (ll, lh, hl, hh)))
        ll = None  # only annotate first level with real LL
    return out


def wavelet_subband_images(gray: np.ndarray, wavelet: str = "db2",
                           level: int = 2) -> dict[str, np.ndarray]:
    """Return displayable uint8 images for every wavelet sub-band."""
    coeffs = pywt.wavedec2(gray.astype(np.float32), wavelet=wavelet, level=level)
    bands: dict[str, np.ndarray] = {}

    def norm(a: np.ndarray) -> np.ndarray:
        a = a - a.min()
        if a.max() > 0:
            a = a / a.max()
        return (a * 255).astype("uint8")

    ll = coeffs[0]
    bands["LL (approx)"] = norm(ll)
    for i, (lh, hl, hh) in enumerate(coeffs[1:], start=1):
        bands[f"LH {i} (horizontal)"] = norm(lh)
        bands[f"HL {i} (vertical)"] = norm(hl)
        bands[f"HH {i} (diagonal)"] = norm(hh)
    return bands


def wavelet_denoise(gray: np.ndarray, wavelet: str = "db4", level: int = 3,
                    threshold_scale: float = 1.0) -> np.ndarray:
    """Soft-threshold wavelet denoising (universal threshold)."""
    imgf = gray.astype(np.float32)
    coeffs = pywt.wavedec2(imgf, wavelet=wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1][2])) / 0.6745          # MAD of HH
    uthresh = threshold_scale * sigma * np.sqrt(2 * np.log(imgf.size))
    new_coeffs = [coeffs[0]]
    for detail in coeffs[1:]:
        new_coeffs.append(tuple(pywt.threshold(d, uthresh, mode="soft") for d in detail))
    rec = pywt.waverec2(new_coeffs, wavelet=wavelet)
    return np.clip(rec, 0, 255).astype("uint8")


def wavelet_compress(gray: np.ndarray, wavelet: str = "haar", level: int = 3,
                     keep_ratio: float = 0.1) -> tuple[np.ndarray, float]:
    """Simulate wavelet compression: keep only the strongest `keep_ratio`
    coefficients, zero the rest, reconstruct. Returns (image, ratio_kept)."""
    imgf = gray.astype(np.float32)
    coeffs = pywt.wavedec2(imgf, wavelet=wavelet, level=level)
    arr, slices = pywt.coeffs_to_array(coeffs)
    total = arr.size
    k = max(1, int(total * float(keep_ratio)))
    idx = np.argpartition(np.abs(arr).ravel(), -k)[-k:]
    sparse = np.zeros_like(arr).ravel()
    sparse[idx] = arr.ravel()[idx]
    rec = pywt.waverec2(pywt.array_to_coeffs(sparse.reshape(arr.shape), slices,
                                             output_format="wavedec2"), wavelet)
    rec = rec[: gray.shape[0], : gray.shape[1]]
    return np.clip(rec, 0, 255).astype("uint8"), k / total


# ----------------------------------------------------------------------------
# JPEG compression demo (quality / size / PSNR trade-off)
# ----------------------------------------------------------------------------
def jpeg_compress(img: np.ndarray, quality: int = 50) -> dict:
    """Encode with cv2 (JPEG) and report size, compression ratio, MSE, PSNR."""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    raw_bytes = img.nbytes
    comp_bytes = int(buf.nbytes)
    decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    mse = float(np.mean((img.astype(np.float64) - decoded.astype(np.float64)) ** 2))
    psnr = float("inf") if mse == 0 else 10 * np.log10((255.0 ** 2) / mse)
    return {
        "quality": int(quality),
        "original_bytes": int(raw_bytes),
        "compressed_bytes": int(comp_bytes),
        "compression_ratio": raw_bytes / max(comp_bytes, 1),
        "bits_per_pixel": comp_bytes * 8 / (img.shape[0] * img.shape[1]),
        "mse": mse,
        "psnr_db": psnr,
        "decoded": decoded,
    }
