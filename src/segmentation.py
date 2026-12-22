"""Stage 4 - Segmentation, edge detection and morphological operations.

Implements the required techniques:
* thresholding: global fixed, Otsu, adaptive Gaussian
* edge detection: Sobel, Canny, Laplacian, Prewitt
* morphology: erosion / dilation / opening / closing / gradient / tophat
* region-based segmentation: connected components, marker-based watershed
  (distance-transform seeded, ideal for texture blobs), contour analysis
"""

from __future__ import annotations

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# Thresholding
# ----------------------------------------------------------------------------
def threshold_image(gray: np.ndarray, method: str = "otsu",
                    fixed_value: int = 127, block_size: int = 11, c: int = 2) -> tuple[np.ndarray, float]:
    """Return (binary_mask, threshold_value). method in {fixed, otsu, adaptive}."""
    if method == "fixed":
        _, mask = cv2.threshold(gray, fixed_value, 255, cv2.THRESH_BINARY)
        return mask, float(fixed_value)
    if method == "otsu":
        thr, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask, float(thr)
    if method == "adaptive":
        bs = max(3, int(block_size) | 1)
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, bs, c)
        return mask, float("nan")
    raise ValueError(f"Unknown threshold method: {method}")


# ----------------------------------------------------------------------------
# Edge detection
# ----------------------------------------------------------------------------
def sobel_edges(gray: np.ndarray, ksize: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return (gradient_magnitude_uint8, orientation_in_degrees)."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=ksize)
    mag = cv2.magnitude(gx, gy)
    ang = cv2.phase(gx, gy, angleInDegrees=True)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")
    return mag, ang


def prewitt_edges(gray: np.ndarray) -> np.ndarray:
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    ky = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float64)
    gx = cv2.filter2D(gray.astype(np.float64), -1, kx)
    gy = cv2.filter2D(gray.astype(np.float64), -1, ky)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")


def canny_edges(gray: np.ndarray, t1: int = 50, t2: int = 150,
                auto: bool = False) -> np.ndarray:
    """Canny edges; `auto` computes t2 as 2x the median threshold heuristic."""
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    if auto:
        med = float(np.median(blur))
        t1 = int(max(0, 0.7 * med))
        t2 = int(min(255, 1.3 * med) if t2 is None else max(t2, 1.3 * med))
    return cv2.Canny(blur, int(t1), int(t2))


def laplacian_edges(gray: np.ndarray, ksize: int = 3) -> np.ndarray:
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=ksize)
    return cv2.normalize(np.abs(lap), None, 0, 255, cv2.NORM_MINMAX).astype("uint8")


# ----------------------------------------------------------------------------
# Morphology
# ----------------------------------------------------------------------------
MORPH_OPS = {
    "Erosion": cv2.MORPH_ERODE,
    "Dilation": cv2.MORPH_DILATE,
    "Opening": cv2.MORPH_OPEN,
    "Closing": cv2.MORPH_CLOSE,
    "Gradient": cv2.MORPH_GRADIENT,
    "Top-hat": cv2.MORPH_TOPHAT,
    "Black-hat": cv2.MORPH_BLACKHAT,
}


def morphology(mask: np.ndarray, op: str = "Opening", ksize: int = 3,
               shape: str = "ellipse", iterations: int = 1) -> np.ndarray:
    k = max(3, int(ksize) | 1)
    kernel = {
        "ellipse": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
        "rect": cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)),
        "cross": cv2.getStructuringElement(cv2.MORPH_CROSS, (k, k)),
    }[shape]
    return cv2.morphologyEx(mask, MORPH_OPS[op], kernel, iterations=int(iterations))


# ----------------------------------------------------------------------------
# Region-based segmentation
# ----------------------------------------------------------------------------
def connected_regions(mask: np.ndarray, min_area: int = 50) -> tuple[np.ndarray, int]:
    """Label connected components; drop tiny specks. Returns (labels, count)."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    out = np.zeros_like(labels, dtype=np.int32)
    count = 0
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            count += 1
            out[labels == i] = count
    return out, count


def watershed_segment(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Marker-based watershed seeded from the distance transform of `mask`.

    Works well on texture images where objects/blobs are roughly convex;
    returns a colour-coded region map.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
    _, seeds = cv2.threshold(dist_norm, 0.4, 1, cv2.THRESH_BINARY)
    seed8 = np.uint8(seeds)
    num, markers = cv2.connectedComponents(seed8)

    # unknown region = everything not a sure seed / not background
    sure_bg = cv2.dilate(mask.astype(np.uint8),
                         np.ones((3, 3), np.uint8), iterations=3)
    markers = markers.copy()
    markers[sure_bg == 0] = 0
    markers += 1

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    cv2.watershed(rgb, markers)
    labels = markers.copy()
    colored = np.zeros_like(img)
    palette = cv2.applyColorMap(np.uint8(labels % 255 * 10), cv2.COLORMAP_JET)
    colored[labels > 1] = palette[labels > 1]
    return colored


def segment_foreground(img: np.ndarray, method: str = "otsu") -> np.ndarray:
    """End-to-end texture-foreground segmentation used by the dashboard:
    gray -> (optional CLAHE) -> threshold -> close small holes -> largest region."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask, _ = threshold_image(gray, method=method)
    mask = morphology(mask, "Closing", 5, iterations=2)
    mask = morphology(mask, "Opening", 3, iterations=1)
    return mask


# ----------------------------------------------------------------------------
# Contours (shape analysis entry point used by Stage 5)
# ----------------------------------------------------------------------------
def find_contours(mask: np.ndarray, min_area: int = 50) -> list:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    return [c for c in contours if cv2.contourArea(c) >= min_area]


def draw_contours(img: np.ndarray, contours: list) -> np.ndarray:
    vis = img.copy()
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 2)
    return vis
