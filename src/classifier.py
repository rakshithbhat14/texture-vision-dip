"""Stage 6 - Intelligent analytics: feature-based texture classification.

A sklearn pipeline (StandardScaler -> classifier) over the Stage-5 descriptors.
Three candidate models are compared during training:
  * RandomForest (baseline, non-parametric, no feature scaling required)
  * k-NN (classic baseline for texture feature spaces)
  * SVM with RBF kernel (selected model - usually strongest on GLCM/LBP spaces)
The trained artefacts (model, scaler, labels, metrics) are persisted to
`models/` via joblib and reused by the Streamlit app for live prediction.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
MODEL_PATH = os.path.join(MODELS_DIR, "texture_classifier.joblib")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")


@dataclass
class TrainResult:
    model: Pipeline
    label_names: list[str]
    metrics: dict


def build_pipeline(model_name: str, seed: int = 42) -> Pipeline:
    """Scaler + estimator pipeline for the given model family."""
    if model_name == "svm":
        est = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=seed)
    elif model_name == "random_forest":
        est = RandomForestClassifier(n_estimators=300, max_depth=None,
                                     n_jobs=-1, random_state=seed)
    elif model_name == "knn":
        est = KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
    elif model_name == "logreg":
        est = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline([("scaler", StandardScaler()), ("clf", est)])


def classification_metrics(y_true, y_pred, label_names: list[str], elapsed_s: float = None) -> dict:
    """Accuracy / macro & weighted precision-recall-F1 + confusion matrix."""
    present = sorted(set(y_true) | set(y_pred))
    names_present = [label_names[i] for i in present]
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "per_class_report": classification_report(
            y_true, y_pred, labels=present, target_names=names_present,
            output_dict=True, zero_division=0),
    }
    if elapsed_s is not None:
        metrics["predict_time_s"] = float(elapsed_s)
    return metrics


def train_models(X: np.ndarray, y: np.ndarray, label_names: list[str],
                 seed: int = 42, models: tuple[str, ...] = ("random_forest", "knn", "svm"),
                 quick: bool = False) -> TrainResult:
    """Train all candidate models, evaluate on a held-out stratified test set,
    cross-validate and pick the best one by macro-F1."""
    strat = y if not quick else None
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=strat)

    cv_splits = 5 if not quick else 3
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)

    results: dict[str, dict] = {}
    trained: dict[str, Pipeline] = {}
    for name in models:
        pipe = build_pipeline(name, seed=seed)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_pred = pipe.predict(X_te)
        pred_time = time.perf_counter() - t0

        metrics = classification_metrics(y_te, y_pred, label_names, pred_time)
        metrics["fit_time_s"] = fit_time
        metrics["train_size"] = int(len(y_tr))
        metrics["test_size"] = int(len(y_te))

        if not quick:
            cv_scores = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1_macro", n_jobs=-1)
            metrics["cv_f1_macro_mean"] = float(cv_scores.mean())
            metrics["cv_f1_macro_std"] = float(cv_scores.std())
        else:
            metrics["cv_f1_macro_mean"] = metrics["f1_macro"]
            metrics["cv_f1_macro_std"] = 0.0
        results[name] = metrics
        trained[name] = pipe

    best_name = max(results, key=lambda n: results[n]["f1_macro"])
    return TrainResult(model=trained[best_name], label_names=label_names,
                       metrics={"selected_model": best_name,
                                "models": results,
                                "label_names": label_names,
                                "n_features": int(X.shape[1]),
                                "n_classes": int(len(label_names))})


def save_artifacts(result: TrainResult) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(result.model, MODEL_PATH)
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump({"label_names": result.label_names}, f, indent=2)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(result.metrics, f, indent=2)


def load_artifacts() -> tuple[Pipeline | None, list[str] | None, dict | None]:
    """Load model + labels + metrics; returns (None, None, None) if absent."""
    if not os.path.isfile(MODEL_PATH):
        return None, None, None
    model = joblib.load(MODEL_PATH)
    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = json.load(f)["label_names"]
    metrics = None
    if os.path.isfile(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            metrics = json.load(f)
    return model, labels, metrics


def predict_image(model: Pipeline, label_names: list[str], feature_vector: np.ndarray) -> dict:
    """Predict a single image's class with probability estimates and timing."""
    vec = feature_vector.reshape(1, -1)
    t0 = time.perf_counter()
    pred = model.predict(vec)[0]
    elapsed = time.perf_counter() - t0
    proba = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vec)[0]
        proba = {label_names[int(c)] if str(c).isdigit() else str(c): float(p)
                 for c, p in zip(model.classes_, probs)}
        proba = dict(sorted(proba.items(), key=lambda kv: kv[1], reverse=True))
    label = label_names[int(pred)] if str(pred).isdigit() else str(pred)
    return {"label": label, "probabilities": proba, "predict_time_s": elapsed}
