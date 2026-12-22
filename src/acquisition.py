"""Stage 1 - Image acquisition and validation.

Provides a single entry point (`load_image`) used by every downstream module
and by the Streamlit app, so the whole platform shares one common image-input
workflow: decode -> validate file type / dimensions / colour channels ->
normalise to a 3-channel BGR numpy array (OpenCV convention).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np

ALLOWED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
MIN_DIMENSION = 32          # anything smaller is treated as noise / thumbnail
MAX_DIMENSION = 6000        # guard against absurd inputs that stall the pipeline


@dataclass
class ImageInfo:
    """Validation report returned together with the decoded image."""

    name: str = ""
    width: int = 0
    height: int = 0
    channels: int = 0
    dtype: str = ""
    file_size_kb: float = 0.0
    valid: bool = False
    messages: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "Name": self.name,
            "Width (px)": self.width,
            "Height (px)": self.height,
            "Channels": self.channels,
            "Data type": self.dtype,
            "File size (KB)": round(self.file_size_kb, 1),
            "Valid": self.valid,
        }


def validate_file(name: str) -> bool:
    """Check the file extension against the list of supported formats."""
    return name.lower().endswith(ALLOWED_EXTENSIONS)


def load_image(source) -> tuple[np.ndarray | None, ImageInfo]:
    """Read an image from a path, a file-like object or raw bytes.

    Returns (image_bgr, info). `image_bgr` is None when validation fails,
    and `info.messages` explains why, so callers (CLI / Streamlit) can show
    a meaningful error instead of crashing.
    """
    info = ImageInfo()
    raw: bytes | None = None

    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        info.name = "in-memory upload"
        info.file_size_kb = len(raw) / 1024.0
    elif hasattr(source, "read"):                     # Streamlit UploadedFile
        info.name = getattr(source, "name", "upload")
        raw = source.read()
        info.file_size_kb = len(raw) / 1024.0
    elif isinstance(source, (str, os.PathLike)):
        path = str(source)
        info.name = os.path.basename(path)
        if not validate_file(info.name):
            info.messages.append(
                f"Unsupported file type '{os.path.splitext(info.name)[1]}'. "
                f"Allowed: {', '.join(ALLOWED_EXTENSIONS)}."
            )
            return None, info
        if not os.path.isfile(path):
            info.messages.append(f"File not found: {path}")
            return None, info
        info.file_size_kb = os.path.getsize(path) / 1024.0
        raw = open(path, "rb").read()
    else:
        info.messages.append(f"Unsupported source type: {type(source)!r}")
        return None, info

    if not raw:
        info.messages.append("The file is empty (0 bytes).")
        return None, info

    array = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if img is None:
        # try unchanged mode (some 16-bit PNGs fail with IMREAD_COLOR)
        img = cv2.imdecode(array, cv2.IMREAD_UNCHANGED)
        if img is not None and img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img is not None and img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img is None:
        info.messages.append("Could not decode the file as an image (corrupted file?).")
        return None, info

    h, w = img.shape[:2]
    info.height, info.width = int(h), int(w)
    info.channels = int(img.shape[2]) if img.ndim == 3 else 1
    info.dtype = str(img.dtype)

    if min(h, w) < MIN_DIMENSION:
        info.messages.append(
            f"Image too small ({w}x{h}); minimum supported dimension is {MIN_DIMENSION}px."
        )
        return None, info
    if max(h, w) > MAX_DIMENSION:
        img = cv2.resize(img, None, fx=MAX_DIMENSION / max(h, w),
                         fy=MAX_DIMENSION / max(h, w), interpolation=cv2.INTER_AREA)
        info.messages.append(
            f"Image downscaled from {w}x{h} to {img.shape[1]}x{img.shape[0]} "
            f"for processing speed."
        )
        info.height, info.width = img.shape[:2]
        info.channels = img.shape[2]

    info.valid = True
    info.messages.append("Image loaded and validated successfully.")
    return img, info


def image_summary(img: np.ndarray) -> dict:
    """Quick statistics used by the dashboard / result export."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    nz = p[p > 0]
    entropy = float(-(nz * np.log2(nz)).sum())
    return {
        "Shape": f"{img.shape[1]} x {img.shape[0]} x {img.shape[2] if img.ndim == 3 else 1}",
        "Mean intensity": round(float(gray.mean()), 2),
        "Std deviation": round(float(gray.std()), 2),
        "Min / Max": f"{int(gray.min())} / {int(gray.max())}",
        "Entropy (bits)": round(entropy, 3),
    }
