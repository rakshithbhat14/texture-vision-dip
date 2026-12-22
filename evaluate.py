"""Stage 8 entry point - final evaluation on unseen data.

Re-creates the exact held-out test split used in training (same random seed),
loads the saved production model and produces:

* classification metrics for the selected model on unseen test images
* a computational-efficiency benchmark (ms/image for every pipeline stage)
* `report/EVALUATION_REPORT.md` - results, baseline comparison, limitations

Usage:
    python evaluate.py [--dataset data/dataset]
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.model_selection import train_test_split

from src.acquisition import load_image
from src.classifier import (METRICS_PATH, MODEL_PATH, LABELS_PATH,
                            classification_metrics, load_artifacts)
from src.enhancement import ENHANCEMENT_OPS, clahe, denoise_nlm, to_gray
from src.features import extract_features
from src.frequency import dft_magnitude_spectrum, jpeg_compress
from src.metrics import quality_report
from src.segmentation import canny_edges, morphology, segment_foreground, threshold_image
from train import load_dataset

REPORT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def efficiency_benchmark(dataset_dir: str, per_class: int = 3) -> list[dict]:
    """Time each processing stage on a few representative images."""
    classes = sorted(d for d in os.listdir(dataset_dir)
                     if os.path.isdir(os.path.join(dataset_dir, d)))
    sample_imgs = []
    for cls in classes:
        cdir = os.path.join(dataset_dir, cls)
        files = sorted(f for f in os.listdir(cdir) if f.lower().endswith(IMG_EXTS))[:per_class]
        sample_imgs += [load_image(os.path.join(cdir, f))[0] for f in files]

    stages: dict[str, callable] = {
        "Feature extraction (Stage 5)": lambda im: extract_features(im),
        "CLAHE (Stage 2)": lambda im: clahe(im, 2.0, 8),
        "Non-local means denoise (Stage 2)": lambda im: denoise_nlm(im, 10.0),
        "FFT spectrum (Stage 3)": lambda im: dft_magnitude_spectrum(to_gray(im)),
        "JPEG encode q=50 (Stage 3)": lambda im: jpeg_compress(im, 50),
        "Otsu threshold (Stage 4)": lambda im: threshold_image(to_gray(im), "otsu"),
        "Canny edges (Stage 4)": lambda im: canny_edges(to_gray(im), 50, 150),
        "Morphology close (Stage 4)": lambda im: morphology(
            threshold_image(to_gray(im), "otsu")[0], "Closing", 5, iterations=2),
        "Foreground segmentation (Stages 2-4)": lambda im: segment_foreground(im, "otsu"),
    }

    rows = []
    for name, fn in stages.items():
        t0 = time.perf_counter()
        for im in sample_imgs:
            fn(im)
        elapsed = (time.perf_counter() - t0) / len(sample_imgs)
        rows.append({"stage": name, "ms_per_image": round(elapsed * 1000, 2)})
        print(f"  {name:40s} {elapsed * 1000:8.2f} ms/image")
    return rows


def enhance_comparison(img: np.ndarray) -> list[dict]:
    """Quality metrics of the main enhancement ops vs the original."""
    rows = []
    for op_name in ("Histogram equalisation", "CLAHE", "Unsharp mask",
                    "Non-local means", "Median blur"):
        proc = ENHANCEMENT_OPS[op_name](img)
        q = quality_report(img, proc)
        rows.append({"operation": op_name, **q})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Final evaluation on unseen data")
    ap.add_argument("--dataset", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "dataset"))
    args = ap.parse_args()

    os.makedirs(REPORT_DIR, exist_ok=True)

    if not os.path.isfile(MODEL_PATH):
        raise SystemExit("No trained model found - run train.py first.")

    model, labels, saved_metrics = load_artifacts()
    print(f"Loaded model ({saved_metrics['selected_model']}) trained on "
          f"{len(labels)} classes.\n")

    print("Extracting features for the full dataset...")
    X, y, classes, paths = load_dataset(args.dataset, verbose=False)

    # identical split to training (same seed) -> same unseen test images
    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(idx, test_size=0.25, random_state=42, stratify=y)
    X_te, y_te = X[idx_te], y[idx_te]

    t0 = time.perf_counter()
    y_pred = model.predict(X_te)
    infer_total = time.perf_counter() - t0
    m = classification_metrics(y_te, y_pred, classes, infer_total)
    m["predict_ms_per_image"] = infer_total / len(y_te) * 1000

    print(f"Unseen test set: {len(y_te)} images")
    print(f"  accuracy          : {m['accuracy']:.3f}")
    print(f"  precision (macro) : {m['precision_macro']:.3f}")
    print(f"  recall (macro)    : {m['recall_macro']:.3f}")
    print(f"  F1 (macro)        : {m['f1_macro']:.3f}")
    print(f"  F1 (weighted)     : {m['f1_weighted']:.3f}")
    print(f"  inference         : {m['predict_ms_per_image']:.2f} ms/image\n")

    print("Efficiency benchmark (per image, averaged over sample images):")
    bench = efficiency_benchmark(args.dataset)

    # one representative enhancement-quality table
    demo = load_image(paths[0])[0]
    enh_rows = enhance_comparison(demo)

    # ------------------------------------------------------------------ report
    sel_name = saved_metrics["selected_model"]
    per_model = saved_metrics["models"]
    lines = [
        "# Final Evaluation Report",
        "",
        "**Project:** AI-Based Intelligent Image Processing and Analysis System "
        "(DSC4019 mini project, student ID 20262DSC0027)",
        "",
        "**Domain:** bark texture classification (BARKVN50 subset, "
        f"{len(classes)} classes x ~40 images)",
        f"**Selected model:** {sel_name} on Stage-5 descriptors "
        f"({saved_metrics.get('n_features', 'n/a')} features: GLCM + LBP + wavelet "
        "energy + colour moments + shape/Hu moments)",
        "",
        "## 1. Classification performance on unseen data",
        "",
        f"Held-out test set of {len(y_te)} images (25% stratified split, seed 42):",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {m['accuracy']:.3f} |",
        f"| Precision (macro) | {m['precision_macro']:.3f} |",
        f"| Recall (macro) | {m['recall_macro']:.3f} |",
        f"| F1 (macro) | {m['f1_macro']:.3f} |",
        f"| F1 (weighted) | {m['f1_weighted']:.3f} |",
        f"| Inference time | {m['predict_ms_per_image']:.2f} ms/image |",
        "",
        "## 2. Baseline comparison (test set during training)",
        "",
        "| Model | Accuracy | F1 macro | F1 weighted | Fit time (s) | CV F1 (mean ± std) |",
        "|---|---|---|---|---|---|",
    ]
    for name, mm in per_model.items():
        cv = (f"{mm.get('cv_f1_macro_mean', float('nan')):.3f} ± "
              f"{mm.get('cv_f1_macro_std', float('nan')):.3f}")
        lines.append(f"| {name} | {mm['accuracy']:.3f} | {mm['f1_macro']:.3f} | "
                     f"{mm['f1_weighted']:.3f} | {mm['fit_time_s']:.2f} | {cv} |")

    lines += [
        "",
        f"The selected model **{sel_name}** is saved to `models/texture_classifier.joblib`.",
        "",
        "## 3. Computational efficiency (this machine)",
        "",
        "| Pipeline stage | ms / image |",
        "|---|---|",
    ]
    lines += [f"| {r['stage']} | {r['ms_per_image']:.2f} |" for r in bench]

    lines += [
        "",
        "## 4. Enhancement quality (representative texture image)",
        "",
        "| Operation | MSE | PSNR (dB) | SSIM |",
        "|---|---|---|---|",
    ]
    for r in enh_rows:
        lines.append(f"| {r['operation']} | {r['MSE']:.1f} | {r['PSNR (dB)']:.2f} | "
                     f"{r['SSIM']:.3f} |")

    lines += [
        "",
        "## 5. Per-class performance (unseen test set)",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for cls, vals in m["per_class_report"].items():
        if cls in ("accuracy", "macro avg", "weighted avg"):
            continue
        lines.append(f"| {cls} | {vals['precision']:.2f} | {vals['recall']:.2f} | "
                     f"{vals['f1-score']:.2f} | {int(vals['support'])} |")

    lines += [
        "",
        "## 6. Known limitations",
        "",
        "- The bundled dataset is a **curated subset** (8 classes × 40 images) of "
        "BARKVN50 for repo size and training speed; the full 50-class, 5,578-image "
        "dataset can be used by re-running `prepare_dataset.py` with different "
        "parameters. Accuracy will differ on the full dataset.",
        "- The classifier is **feature-based** (hand-crafted descriptors), so it is "
        "sensitive to extreme scale, rotation and lighting changes; a CNN "
        "(e.g. ResNet transfer learning) would be more robust but heavier and "
        "harder to run in a lightweight deployment.",
        "- GLCM/LBP are computed on a 256×256 central area; very large textures may "
        "lose fine detail, and strongly directional textures (vertical bark striations) "
        "can favour certain classes irrespective of species.",
        "- Shape features assume a blob-like Otsu foreground; on texture-only images "
        "they carry little information (the model mostly relies on the texture block, "
        "as the feature-importance figure shows).",
        "- Evaluation uses a fixed random seed; results on entirely different external "
        "photo collections will be lower than the held-out test figures reported here.",
    ]

    report_path = os.path.join(REPORT_DIR, "EVALUATION_REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # also persist the benchmark into outputs/ for the dashboard
    with open(os.path.join(os.path.dirname(REPORT_DIR), "outputs", "efficiency_benchmark.json"),
              "w", encoding="utf-8") as f:
        json.dump({"benchmark": bench, "enhancement_quality": enh_rows,
                   "unseen_metrics": {k: v for k, v in m.items() if k != "confusion_matrix"}},
                  f, indent=2)

    print(f"\nReport written to {report_path}")
    print("Benchmark JSON written to outputs/efficiency_benchmark.json")


if __name__ == "__main__":
    main()
