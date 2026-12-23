
"""Stage 6 entry point - train the texture classifier on the bundled dataset.

Extracts the Stage-5 descriptors for every image in `data/dataset`, trains
three candidate models (RandomForest, k-NN, SVM-RBF), evaluates them on a
held-out stratified test set + 5-fold cross-validation, saves the best model
plus a full metrics JSON and training figures into `models/` and `figures/`.

Usage:
    python train.py [--dataset data/dataset] [--quick]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
for _font in ("/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
    if os.path.isfile(_font):
        fm.fontManager.addfont(_font)
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

plt.rcParams["font.sans-serif"] = ["Noto Sans SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from src.acquisition import load_image
from src.classifier import (MODELS_DIR, METRICS_PATH, TrainResult,
                            save_artifacts, train_models)
from src.features import extract_features, feature_group

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dataset")
FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

_all_feature_names: list[str] = []


def load_dataset(dataset_dir: str, verbose: bool = True):
    """Read every image + label, extract features. Returns X, y, classes, paths."""
    global _all_feature_names
    classes = sorted(d for d in os.listdir(dataset_dir)
                     if os.path.isdir(os.path.join(dataset_dir, d)))
    if not classes:
        sys.exit(f"No class folders found in {dataset_dir}. Run prepare_dataset.py first.")

    X, y, paths = [], [], []
    for ci, cls in enumerate(classes):
        cdir = os.path.join(dataset_dir, cls)
        files = sorted(f for f in os.listdir(cdir) if f.lower().endswith(IMG_EXTS))
        t0 = time.perf_counter()
        for fname in files:
            img, info = load_image(os.path.join(cdir, fname))
            if img is None:
                print(f"  ! skipped {cls}/{fname}: {info.messages}")
                continue
            vec, names = extract_features(img)
            if not _all_feature_names:
                _all_feature_names = names
            X.append(vec)
            y.append(ci)
            paths.append(os.path.join(cdir, fname))
        if verbose:
            print(f"  class {ci}: {cls:30s} {len(files):4d} images "
                  f"({time.perf_counter() - t0:.1f}s)")

    X = np.vstack(X)
    y = np.array(y)
    return X, y, classes, paths


# ----------------------------------------------------------------------------
# Training figures
# ----------------------------------------------------------------------------
def plot_class_distribution(classes: list[str], y: np.ndarray) -> None:
    counts = np.bincount(y, minlength=len(classes))
    fig, ax = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    ax.bar(range(len(classes)), counts, color="#2563eb")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=20, ha="right", fontsize=8)
    ax.set_title("Dataset: images per texture class")
    ax.set_ylabel("Number of images")
    for i, c in enumerate(counts):
        ax.text(i, c + 0.3, str(int(c)), ha="center", fontsize=8)
    fig.savefig(os.path.join(FIGURES_DIR, "class_distribution.png"), dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, classes: list[str], title: str) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True,
                xticklabels=classes, yticklabels=classes, ax=ax,
                annot_kws={"size": 8})
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title, fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    fig.savefig(os.path.join(FIGURES_DIR, "confusion_matrix.png"), dpi=150)
    plt.close(fig)


def plot_model_comparison(models_metrics: dict) -> None:
    names = list(models_metrics.keys())
    pretty = {"svm": "SVM (RBF)", "random_forest": "Random Forest",
              "knn": "k-NN (k=5)", "logreg": "Logistic Regression"}
    acc = [models_metrics[n]["accuracy"] for n in names]
    f1m = [models_metrics[n]["f1_macro"] for n in names]
    f1w = [models_metrics[n]["f1_weighted"] for n in names]
    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    ax.bar(x - w, acc, w, label="Accuracy", color="#2563eb")
    ax.bar(x, f1m, w, label="F1 (macro)", color="#f59e0b")
    ax.bar(x + w, f1w, w, label="F1 (weighted)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels([pretty.get(n, n) for n in names])
    ax.set_ylim(0, 1.08)
    ax.set_title("Model comparison on the held-out test set")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    for xi, vals in zip(x, zip(acc, f1m, f1w)):
        for dx, v in zip((-w, 0, w), vals):
            ax.text(xi + dx, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    fig.savefig(os.path.join(FIGURES_DIR, "model_comparison.png"), dpi=150)
    plt.close(fig)


def plot_feature_importance(result: TrainResult, feature_names: list[str]) -> None:
    """Top-20 feature importances when the selected model exposes them."""
    clf = result.model.named_steps.get("clf")
    if not hasattr(clf, "feature_importances_"):
        return
    importances = clf.feature_importances_
    order = np.argsort(importances)[::-1][:20]
    labels = [feature_names[i] for i in order][::-1]
    vals = importances[order][::-1]
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    colors = {"texture": "#2563eb", "colour": "#10b981", "shape": "#f59e0b"}
    ax.barh(range(len(labels)), vals, color=[colors[feature_group(l)] for l in labels])
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_title("Top-20 feature importances\n"
                 "blue = texture, green = colour, orange = shape", fontsize=10)
    fig.savefig(os.path.join(FIGURES_DIR, "feature_importance.png"), dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Train the texture classifier")
    ap.add_argument("--dataset", default=DATASET_DIR)
    ap.add_argument("--quick", action="store_true", help="faster run (3-fold CV)")
    args = ap.parse_args()

    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print(f"Loading dataset from {args.dataset}")
    X, y, classes, _paths = load_dataset(args.dataset)
    print(f"Feature matrix: {X.shape[0]} images x {X.shape[1]} features, "
          f"{len(classes)} classes\n")

    print("Training candidate models (RandomForest / k-NN / SVM-RBF)...")
    t0 = time.perf_counter()
    result = train_models(X, y, classes, quick=args.quick)
    train_time = time.perf_counter() - t0
    selected = result.metrics["selected_model"]
    sel = result.metrics["models"][selected]
    print(f"  selected model : {selected}")
    print(f"  test accuracy  : {sel['accuracy']:.3f}")
    print(f"  macro F1       : {sel['f1_macro']:.3f}")
    if "cv_f1_macro_mean" in sel:
        print(f"  {5 if not args.quick else 3}-fold CV F1     : "
              f"{sel['cv_f1_macro_mean']:.3f} +/- {sel['cv_f1_macro_std']:.3f}")
    print(f"  total training : {train_time:.1f}s "
          f"(fit {sel['fit_time_s']:.2f}s, predict {sel['predict_time_s']*1000:.1f} ms/test set)")

    # persist metrics + model (feature names included for the dashboard)
    result.metrics["train_total_time_s"] = train_time
    result.metrics["feature_names"] = _all_feature_names
    save_artifacts(result)

    # figures
    print("\nGenerating figures...")
    plot_class_distribution(classes, y)
    sel_cm = np.array(sel["confusion_matrix"])
    plot_confusion_matrix(sel_cm, classes, f"Confusion matrix - {selected} (test set)")
    plot_model_comparison(result.metrics["models"])
    plot_feature_importance(result, _all_feature_names)
    print(f"  figures -> {FIGURES_DIR}")
    print(f"  metrics -> {METRICS_PATH}")
    print("\nDone. Run  streamlit run app.py  to launch the integrated dashboard.")


if __name__ == "__main__":
    main()
