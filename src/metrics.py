"""Stage 8 - Evaluation metrics: image quality, model performance, efficiency.

* Image quality   : MSE, PSNR, SSIM, entropy, contrast (used to quantify the
                    enhancement stage against the original).
* Model quality   : accuracy / precision / recall / F1 + confusion matrix
                    (implemented in `classifier.classification_metrics`).
* Efficiency      : wall-clock timers for training, prediction and each
                    processing stage (features per image, ms/image throughput).
"""

from __future__ import annotations

import time

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def mse(original: np.ndarray, processed: np.ndarray) -> float:
    a = original.astype(np.float64)
    b = processed.astype(np.float64)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    return float(np.mean((a - b) ** 2))


def psnr(original: np.ndarray, processed: np.ndarray) -> float:
    m = mse(original, processed)
    return float("inf") if m == 0 else 10 * np.log10((255.0 ** 2) / m)


def ssim_score(original: np.ndarray, processed: np.ndarray) -> float:
    """SSIM on grayscale; `win_size=7` keeps small images working."""
    a = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if original.ndim == 3 else original
    b = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY) if processed.ndim == 3 else processed
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    win = min(7, a.shape[0] // 2 * 2 - 1, a.shape[1] // 2 * 2 - 1)
    win = max(win, 3)
    return float(ssim(a, b, win_size=win, data_range=255))


def entropy(gray: np.ndarray) -> float:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())


def rms_contrast(gray: np.ndarray) -> float:
    return float(gray.astype(np.float64).std())


def quality_report(original: np.ndarray, processed: np.ndarray) -> dict:
    """MSE + PSNR + SSIM + entropy-gain + contrast-gain in one dict."""
    g0 = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY) if original.ndim == 3 else original
    g1 = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY) if processed.ndim == 3 else processed
    return {
        "MSE": round(mse(original, processed), 3),
        "PSNR (dB)": round(psnr(original, processed), 3),
        "SSIM": round(ssim_score(original, processed), 4),
        "Entropy (orig -> proc)": f"{entropy(g0):.3f} -> {entropy(g1):.3f}",
        "RMS contrast (orig -> proc)": f"{rms_contrast(g0):.2f} -> {rms_contrast(g1):.2f}",
    }


def timed(fn, *args, repeats: int = 1, **kwargs):
    """Run `fn` and return (result, elapsed_seconds averaged over repeats)."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    if repeats > 1:                        # re-run without capturing output
        for _ in range(repeats - 1):
            fn(*args, **kwargs)
        t0 = time.perf_counter()
        for _ in range(repeats - 1):
            fn(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        return result, elapsed / repeats
    return result, elapsed
