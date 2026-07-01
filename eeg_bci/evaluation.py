"""Shared evaluation utilities (metrics + result/figure I/O).

Kept model-agnostic so CSP+LDA, an optional CSP+SVM, and EEGNet all report the
exact same numbers and figures, per the experiment protocol: accuracy, macro-F1,
per-class F1, and a confusion matrix. The confusion matrix is always computed
over the full, fixed label set (code order) so rows/columns stay stable even if
a class is absent from the predictions.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_metrics(y_true, y_pred, classes: Sequence[str]) -> dict:
    """Accuracy, macro-F1, per-class F1, and the confusion matrix.

    Labels are fixed to ``range(len(classes))`` (the project-wide code order) so
    the confusion matrix is comparable across subjects and models.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(classes)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    return {
        "n_test_trials": int(y_true.shape[0]),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class_f1": {classes[i]: float(per_class[i]) for i in labels},
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": list(classes),
        "chance_level": round(1.0 / len(classes), 4),
    }


def plot_confusion_matrix(cm, classes: Sequence[str], path, title: str) -> Path:
    """Save a labelled confusion-matrix heatmap (counts + row-normalised %)."""
    # Imported lazily so importing this module never forces a matplotlib backend.
    import matplotlib

    matplotlib.use("Agg")  # headless / no GUI
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
    n = len(classes)

    fig, ax = plt.subplots(figsize=(5.6, 4.9))
    im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}\n{norm[i, j] * 100:.0f}%",
                ha="center",
                va="center",
                color="white" if norm[i, j] > 0.5 else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised")
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_json(obj: dict, path) -> Path:
    """Write ``obj`` as pretty-printed JSON (creating parent dirs)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    return path


def save_predictions_csv(y_true, y_pred, classes: Sequence[str], path) -> Path:
    """Write per-trial true/predicted class codes and names."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["trial_index", "y_true_code", "y_true_name", "y_pred_code", "y_pred_name"])
        for idx, (true_code, pred_code) in enumerate(zip(y_true, y_pred)):
            writer.writerow(
                [idx, int(true_code), classes[int(true_code)], int(pred_code), classes[int(pred_code)]]
            )
    return path
