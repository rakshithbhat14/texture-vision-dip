"""End-to-end smoke test: run every workflow stage on one sample image.

Usage:  python tests/test_pipeline.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from src.acquisition import load_image, image_summary
from src.enhancement import clahe, unsharp_mask, histogram_equalize, to_gray
from src.frequency import (dft_magnitude_spectrum, frequency_filter,
                           jpeg_compress, wavelet_subband_images,
                           wavelet_denoise, wavelet_compress)
from src.metrics import quality_report
from src.segmentation import (canny_edges, morphology, sobel_edges,
                              segment_foreground, threshold_image,
                              connected_regions, watershed_segment, find_contours)
from src.features import extract_features
from src.classifier import load_artifacts, predict_image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    sample = os.path.join(ROOT, "sample_images")
    path = os.path.join(sample, sorted(os.listdir(sample))[0])
    img, info = load_image(path)
    assert img is not None, f"acquisition failed: {info.messages}"
    print(f"[1] acquisition OK      {path} -> {img.shape}, {info.messages[-1]}")

    enh = clahe(unsharp_mask(img))
    q = quality_report(img, enh)
    assert q["PSNR (dB)"] > 0
    print(f"[2] enhancement OK      CLAHE+unsharp PSNR={q['PSNR (dB)']} SSIM={q['SSIM']}")

    gray = to_gray(img)
    spec = dft_magnitude_spectrum(gray)
    assert spec.shape == gray.shape
    lp = frequency_filter(gray, "gaussian", 40, highpass=False)
    hp = frequency_filter(gray, "gaussian", 40, highpass=True)
    bands = wavelet_subband_images(gray, "db2", 2)
    den = wavelet_denoise(gray, "db4", 3)
    comp, kept = wavelet_compress(gray, "haar", 3, 0.1)
    jpg = jpeg_compress(img, 60)
    assert len(bands) == 7 and 0 < kept <= 0.10001 and jpg["psnr_db"] > 0
    print(f"[3] frequency OK        FFT/LP-HP/7 wavelet bands/denoise/compress(kept {kept:.2f})/JPEG q60 PSNR={jpg['psnr_db']:.1f}dB")

    mask, thr = threshold_image(gray, "otsu")
    edges = canny_edges(gray, 50, 150)
    sob, _ = sobel_edges(gray)
    closed = morphology(mask, "Closing", 5, iterations=2)
    labels, count = connected_regions(closed)
    contours = find_contours(closed, min_area=100)
    ws = watershed_segment(img, segment_foreground(img, "otsu"))
    assert mask.shape == gray.shape and count >= 1 and ws.shape == img.shape
    print(f"[4] segmentation OK     otsu thr={thr:.0f}, canny/sobel, closing, {count} regions, {len(contours)} contours, watershed")

    vec, names = extract_features(img)
    assert len(vec) == len(names) and np.isfinite(vec).all()
    print(f"[5] features OK         {len(vec)} features, all finite")

    model, labels_names, metrics = load_artifacts()
    if model is not None:
        res = predict_image(model, labels_names, vec)
        top = list(res["probabilities"].items())[0]
        print(f"[6] classification OK   {metrics['selected_model']}: {res['label']} "
              f"({top[1]*100:.1f}%), {res['predict_time_s']*1000:.1f} ms")
    else:
        print("[6] classification SKIPPED (no model - run train.py)")

    print(f"summary {image_summary(img)}")
    print("\nALL STAGES PASSED")


if __name__ == "__main__":
    main()
