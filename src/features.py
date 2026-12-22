"""Stage 5 - Feature extraction: shape, texture and colour descriptors.

Organises every descriptor into one flat, named vector that feeds the
classifier (Stage 6). Groups:

* Texture: GLCM properties (contrast, dissimilarity, homogeneity, ASM/energy,
  correlation, entropy) over 4 orientations, + Local Binary Pattern histogram
  (uniform, P=24, R=3) - the primary discriminative block for bark textures.
* Colour: per-channel means/std, colour moments (mean / variance / skewness in
  RGB and HSV) and a coarse 8x8 grayscale-moment descriptor.
* Shape: contour area/perimeter/circularity/solidity/extent + Hu moments of the
  thresholded foreground (useful when a texture forms strong blobs).
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import stats as sps
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from .enhancement import to_gray
from .segmentation import find_contours, threshold_image


# ----------------------------------------------------------------------------
# Texture features
# ----------------------------------------------------------------------------
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "ASM", "correlation")
GLCM_DISTANCES = (1, 2, 4)
GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)   # 0/45/90/135 degrees


def glcm_features(gray: np.ndarray, quantize_levels: int = 32) -> dict:
    """Gray-Level Co-occurrence Matrix features (rotation-robust: mean over
    0/45/90/135 degrees at 3 distances, quantised to 32 gray levels)."""
    small = cv2.resize(gray, (min(gray.shape[1], 256), min(gray.shape[0], 256)),
                       interpolation=cv2.INTER_AREA)
    levels = int(quantize_levels)
    q = np.floor(small.astype(np.float32) / 256.0 * levels).astype(np.uint8)
    q = np.clip(q, 0, levels - 1)

    glcm = graycomatrix(q, distances=list(GLCM_DISTANCES),
                        angles=list(GLCM_ANGLES), levels=levels, symmetric=True, normed=True)
    out: dict[str, float] = {}
    for prop in GLCM_PROPS:
        vals = graycoprops(glcm, prop)                    # shape (d, a)
        out[f"glcm_{prop}"] = float(np.nanmean(vals))
    # normalised entropy of the co-occurrence matrix
    p = glcm / (glcm.sum(axis=(2, 3), keepdims=True) + 1e-12)
    ent = -(p * np.log2(p + 1e-12)).sum(axis=(2, 3))
    out["glcm_entropy"] = float(ent.mean())
    return out


LBP_P, LBP_R = 24, 3


def lbp_features(gray: np.ndarray, n_bins: int = 26) -> dict:
    """Uniform Local Binary Pattern histogram (P=24, R=3), L2-normalised."""
    small = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    lbp = local_binary_pattern(small, LBP_P, LBP_R, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_bins + 1),
                           range=(0, n_bins), density=True)
    out = {f"lbp_{i}": float(h) for i, h in enumerate(hist)}
    return out


def texture_features(img: np.ndarray) -> dict:
    gray = to_gray(img)
    feats = {}
    feats.update(glcm_features(gray))
    feats.update(lbp_features(gray))
    # wavelet energy signature (HH/HL/LH energies at level 2) - texture regularity
    import pywt
    coeffs = pywt.wavedec2(gray.astype(np.float32), wavelet="db2", level=2)
    for i, (lh, hl, hh) in enumerate(coeffs[1:], start=1):
        feats[f"wavelet_LH{i}_energy"] = float(np.mean(lh ** 2))
        feats[f"wavelet_HL{i}_energy"] = float(np.mean(hl ** 2))
        feats[f"wavelet_HH{i}_energy"] = float(np.mean(hh ** 2))
    return feats


# ----------------------------------------------------------------------------
# Colour features
# ----------------------------------------------------------------------------
def color_features(img: np.ndarray) -> dict:
    """Per-channel statistics + colour moments in RGB and HSV."""
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    feats: dict[str, float] = {}
    channels = {"R": rgb[..., 0], "G": rgb[..., 1], "B": rgb[..., 2],
                "H": hsv[..., 0], "S": hsv[..., 1], "V": hsv[..., 2]}
    for name, ch in channels.items():
        chf = ch.astype(np.float64)
        feats[f"color_{name}_mean"] = float(chf.mean())
        feats[f"color_{name}_std"] = float(chf.std())
        m3 = sps.skew(chf.ravel()) if chf.size > 10 else 0.0
        feats[f"color_{name}_skew"] = float(m3) if np.isfinite(m3) else 0.0
    return feats


# ----------------------------------------------------------------------------
# Shape features
# ----------------------------------------------------------------------------
def shape_features(img: np.ndarray) -> dict:
    """Contour statistics + Hu moments of the Otsu-foreground mask."""
    gray = to_gray(img)
    mask, _ = threshold_image(gray, method="otsu")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    contours = find_contours(mask, min_area=100)

    feats: dict[str, float] = {}
    total_area = float(gray.shape[0] * gray.shape[1])
    if contours:
        biggest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(biggest))
        perimeter = float(cv2.arcLength(biggest, True))
        feats["shape_area_ratio"] = area / total_area
        feats["shape_perimeter_norm"] = perimeter / gray.shape[1]
        feats["shape_circularity"] = float(4 * np.pi * area / (perimeter ** 2 + 1e-9))
        x, y, w, h = cv2.boundingRect(biggest)
        rect_area = float(w * h)
        feats["shape_extent"] = area / (rect_area + 1e-9)
        hull = cv2.convexHull(biggest)
        hull_area = float(cv2.contourArea(hull))
        feats["shape_solidity"] = area / (hull_area + 1e-9)
        feats["shape_aspect_ratio"] = w / max(h, 1)
    else:
        feats.update({"shape_area_ratio": 0.0, "shape_perimeter_norm": 0.0,
                      "shape_circularity": 0.0, "shape_extent": 0.0,
                      "shape_solidity": 0.0, "shape_aspect_ratio": 1.0})

    hu = cv2.HuMoments(cv2.moments(mask, binaryImage=True)).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)   # sign-preserving log
    for i, v in enumerate(hu_log[:6]):
        feats[f"shape_hu{i+1}"] = float(v)
    return feats


# ----------------------------------------------------------------------------
# Assembled feature vector
# ----------------------------------------------------------------------------
def extract_features(img: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Full descriptor for one image. Returns (feature_vector, names)."""
    feats: dict[str, float] = {}
    feats.update(texture_features(img))
    feats.update(color_features(img))
    feats.update(shape_features(img))

    names = list(feats.keys())
    values = np.array([feats[n] for n in names], dtype=np.float64)
    values = np.nan_to_num(values, nan=0.0, posinf=1e12, neginf=-1e12)
    return values, names


FEATURE_GROUP_OF: dict[str, str] = {}


def feature_group(name: str) -> str:
    """Map a feature name to its group (texture / colour / shape)."""
    if name.startswith(("glcm_", "lbp_", "wavelet_")):
        return "texture"
    if name.startswith("color_"):
        return "colour"
    return "shape"
