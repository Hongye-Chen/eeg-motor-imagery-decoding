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
from typing import Optional, Sequence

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


def save_subject_scores_csv(subject_briefs: Sequence[dict], path) -> Path:
    """Write one flat row per subject (accuracy, macro-F1, train-CV, chance).

    Designed as the machine-readable table for later model comparison (e.g. the
    upcoming EEGNet results), so it is intentionally simple and stable.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "subject",
        "accuracy",
        "macro_f1",
        "train_cv_accuracy_mean",
        "train_cv_accuracy_std",
        "chance_level",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for brief in subject_briefs:
            writer.writerow(
                [
                    int(brief["subject"]),
                    f"{float(brief['accuracy']):.6f}",
                    f"{float(brief['macro_f1']):.6f}",
                    f"{float(brief['train_cv_accuracy_mean']):.6f}",
                    f"{float(brief['train_cv_accuracy_std']):.6f}",
                    f"{float(brief['chance_level']):.4f}",
                ]
            )
    return path


def plot_subject_scores(
    subject_briefs: Sequence[dict],
    path,
    chance_level: float = 0.25,
    mean_accuracy: float | None = None,
    std_accuracy: float | None = None,
    title: str = "Subject-wise performance",
) -> Path:
    """Grouped bar chart of per-subject accuracy and macro-F1.

    Adds a dashed mean-accuracy line and a dotted chance line; the title carries
    the mean (+/- std) accuracy across subjects. Useful for showing the large
    between-subject variability that is characteristic of motor-imagery BCI.
    """
    # Imported lazily so importing this module never forces a matplotlib backend.
    import matplotlib

    matplotlib.use("Agg")  # headless / no GUI
    import matplotlib.pyplot as plt

    subjects = [f"{int(b['subject']):02d}" for b in subject_briefs]
    acc = np.array([float(b["accuracy"]) for b in subject_briefs])
    f1 = np.array([float(b["macro_f1"]) for b in subject_briefs])
    if mean_accuracy is None:
        mean_accuracy = float(acc.mean())

    x = np.arange(len(subjects))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(6.0, 1.05 * len(subjects) + 2.0), 4.6))
    ax.bar(x - width / 2, acc, width, label="Accuracy", color="tab:blue")
    ax.bar(x + width / 2, f1, width, label="Macro-F1", color="tab:orange")

    mean_label = f"mean acc = {mean_accuracy:.3f}"
    if std_accuracy is not None:
        mean_label += f" +/- {std_accuracy:.3f}"
    ax.axhline(mean_accuracy, ls="--", lw=1.2, color="tab:blue", label=mean_label)
    ax.axhline(chance_level, ls=":", lw=1.2, color="grey", label=f"chance = {chance_level:.2f}")

    ax.set_xticks(x)
    ax.set_xticklabels(subjects)
    ax.set_xlabel("Subject")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_model_comparison_csv(
    rows: Sequence[dict],
    path,
    *,
    model_a: str = "csp_lda",
    model_b: str = "eegnet",
) -> Path:
    """Write a per-subject two-model comparison table.

    Each row is a dict with ``subject``, ``a_acc``, ``a_f1`` (model A) and
    ``b_acc``, ``b_f1`` (model B). Deltas are ``model_b - model_a``, so a positive
    value means model B is better on that subject.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "subject",
        f"{model_a}_accuracy",
        f"{model_a}_macro_f1",
        f"{model_b}_accuracy",
        f"{model_b}_macro_f1",
        "accuracy_delta_b_minus_a",
        "macro_f1_delta_b_minus_a",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for row in rows:
            writer.writerow(
                [
                    int(row["subject"]),
                    f"{float(row['a_acc']):.6f}",
                    f"{float(row['a_f1']):.6f}",
                    f"{float(row['b_acc']):.6f}",
                    f"{float(row['b_f1']):.6f}",
                    f"{float(row['b_acc']) - float(row['a_acc']):.6f}",
                    f"{float(row['b_f1']) - float(row['a_f1']):.6f}",
                ]
            )
    return path


def plot_model_comparison(
    rows: Sequence[dict],
    path,
    *,
    model_a: str = "CSP+LDA",
    model_b: str = "EEGNet",
    metric: str = "accuracy",
    chance_level: float = 0.25,
    title: Optional[str] = None,
) -> Path:
    """Grouped bar chart of a per-subject metric for two models.

    ``metric`` is ``"accuracy"`` (uses row keys ``a_acc``/``b_acc``) or
    ``"macro_f1"`` (uses ``a_f1``/``b_f1``). Draws a dashed mean line per model
    plus a dotted chance line so the two baselines are directly comparable at a
    glance. When ``title`` is ``None`` a sensible default is derived from the
    metric.
    """
    # Imported lazily so importing this module never forces a matplotlib backend.
    import matplotlib

    matplotlib.use("Agg")  # headless / no GUI
    import matplotlib.pyplot as plt

    metric_map = {
        "accuracy": ("a_acc", "b_acc", "Test accuracy"),
        "macro_f1": ("a_f1", "b_f1", "Macro-F1"),
    }
    if metric not in metric_map:
        raise ValueError(f"metric must be 'accuracy' or 'macro_f1', got {metric!r}.")
    a_key, b_key, ylabel = metric_map[metric]
    if title is None:
        title = f"Model comparison ({ylabel.lower()})"

    subjects = [f"{int(r['subject']):02d}" for r in rows]
    a_vals = np.array([float(r[a_key]) for r in rows])
    b_vals = np.array([float(r[b_key]) for r in rows])
    x = np.arange(len(subjects))
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(6.0, 1.05 * len(subjects) + 2.0), 4.6))
    ax.bar(x - width / 2, a_vals, width, label=model_a, color="tab:blue")
    ax.bar(x + width / 2, b_vals, width, label=model_b, color="tab:red")
    ax.axhline(float(a_vals.mean()), ls="--", lw=1.2, color="tab:blue", label=f"{model_a} mean = {a_vals.mean():.3f}")
    ax.axhline(float(b_vals.mean()), ls="--", lw=1.2, color="tab:red", label=f"{model_b} mean = {b_vals.mean():.3f}")
    ax.axhline(chance_level, ls=":", lw=1.2, color="grey", label=f"chance = {chance_level:.2f}")

    ax.set_xticks(x)
    ax.set_xticklabels(subjects)
    ax.set_xlabel("Subject")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
