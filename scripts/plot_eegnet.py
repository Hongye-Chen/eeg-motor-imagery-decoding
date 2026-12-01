"""Draw EEGNet's figures."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib import colormaps
from matplotlib.colors import is_color_like
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

FIGURE_NAMES = ("subject_accuracy", "training_curves", "validation_loss", "confusion_matrices")
LOG_COLUMNS = ("epoch", "train_acc", "val_acc", "val_loss")
GRID_COLUMNS = 3
SHADE_ALPHA = 0.15
_MISSING = object()


class InputError(Exception):
    """A problem in the run folder or the style file, found before drawing."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw EEGNet figures from a finished run_eegnet.py run.")
    parser.add_argument("--results-dir", default="results/eegnet", help="Run folder written by scripts/run_eegnet.py.")
    parser.add_argument("--output-dir", default=None, help="Folder for the PNGs (default: <results-dir>/figures).")
    parser.add_argument("--style", default="configs/figures.yaml", help="YAML file with colours, figure sizes and dpi.")
    return parser.parse_args()


def _rel(path) -> str:
    try:
        return Path(os.path.relpath(Path(path).resolve(), PROJECT_ROOT)).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _require(mapping, key: str, where: str):
    if not isinstance(mapping, dict) or key not in mapping:
        raise InputError(f"{where}: missing key '{key}'")
    return mapping[key]


def _positive_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and value > 0


def load_style(path: Path) -> dict:
    if not path.is_file():
        raise InputError(f"style file not found: {_rel(path)}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    problems: list[str] = []

    def get(dotted: str):
        node = raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                problems.append(f"missing key '{dotted}'")
                return _MISSING
            node = node[part]
        return node

    style: dict = {"sizes": {}}
    for key in ("common.dpi", "common.font_size"):
        value = get(key)
        if value is not _MISSING and not _positive_number(value):
            problems.append(f"'{key}' must be a positive number, got {value!r}")
        style[key.split(".")[-1]] = value

    for key in ("common.chance_color", "common.mean_color", "plot_eegnet.bar_color", "plot_eegnet.train_color", "plot_eegnet.validation_color"):
        value = get(key)
        if value is not _MISSING and not is_color_like(value):
            problems.append(f"'{key}' is not a valid colour: {value!r}")
        style[key.split(".")[-1]] = value

    cmap = get("common.confusion_cmap")
    if cmap is not _MISSING and not (isinstance(cmap, str) and cmap in colormaps):
        problems.append(f"'common.confusion_cmap' is not a matplotlib colour map: {cmap!r}")
    style["confusion_cmap"] = cmap

    for name in FIGURE_NAMES:
        key = f"plot_eegnet.sizes.{name}"
        value = get(key)
        if value is not _MISSING and not (
            isinstance(value, list) and len(value) == 2 and all(_positive_number(v) for v in value)
        ):
            problems.append(f"'{key}' must be [width, height] in inches, got {value!r}")
        style["sizes"][name] = value

    if problems:
        raise InputError(f"style file {_rel(path)}: " + "; ".join(problems))
    return style


def _read_log(path: Path) -> dict:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        absent = [c for c in LOG_COLUMNS if c not in (reader.fieldnames or [])]
        if absent:
            raise InputError(f"{_rel(path)}: missing column(s) {', '.join(absent)}")
        rows = list(reader)
    log = {c: np.array([float(row[c]) for row in rows]) for c in LOG_COLUMNS}
    if not np.array_equal(log["epoch"], np.arange(1, len(rows) + 1)):
        raise InputError(f"{_rel(path)}: expected epochs 1..{len(rows)} in order")
    return log


def load_run(results_dir: Path) -> dict:
    summary_path = results_dir / "summary.json"
    if not summary_path.is_file():
        raise InputError(f"run summary not found: {_rel(summary_path)}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    where = _rel(summary_path)

    seeds = [int(s) for s in _require(summary, "seeds", where)]
    accuracy_mean = float(_require(_require(summary, "aggregate", where), "accuracy_mean", f"{where} aggregate"))
    select_after = int(_require(_require(summary, "train_config", where), "select_after", f"{where} train_config"))
    test_session = str(_require(_require(summary, "session_split", where), "test", f"{where} session_split"))
    subjects = [
        {
            "subject": int(_require(entry, "subject", f"{where} subjects")),
            "accuracy": float(_require(entry, "accuracy", f"{where} subjects")),
            "chance_level": float(_require(entry, "chance_level", f"{where} subjects")),
        }
        for entry in _require(summary, "subjects", where)
    ]
    if not seeds or not subjects:
        raise InputError(f"{where}: lists no seeds or no subjects")
    chance_levels = sorted({s["chance_level"] for s in subjects})
    if len(chance_levels) != 1:
        raise InputError(f"{where}: subjects have different chance levels {chance_levels}")

    missing: list[str] = []
    records: dict = {}
    for subject in (s["subject"] for s in subjects):
        for seed in seeds:
            seed_dir = results_dir / f"subject_{subject:02d}" / f"seed_{seed:02d}"
            metrics_path = seed_dir / "metrics.json"
            if not seed_dir.is_dir():
                missing.append(_rel(seed_dir) + "/")
                continue
            if not metrics_path.is_file():
                missing.append(_rel(metrics_path))
                continue
            record = json.loads(metrics_path.read_text(encoding="utf-8"))
            files = _require(record, "files", _rel(metrics_path))
            _require(files, "training_log_csv", f"{_rel(metrics_path)} files")
            for name in files.values():
                if not (seed_dir / name).is_file():
                    missing.append(_rel(seed_dir / name))
            records[(subject, seed)] = (seed_dir, record)
    if missing:
        raise InputError("missing from the run folder: " + ", ".join(missing))

    seed_runs: dict = {}
    labels = None
    for key, (seed_dir, record) in records.items():
        seed_where = _rel(seed_dir / "metrics.json")
        training = _require(record, "training", seed_where)
        metrics = _require(record, "metrics", seed_where)
        log = _read_log(seed_dir / record["files"]["training_log_csv"])
        best_epoch = int(_require(training, "best_epoch", f"{seed_where} training"))
        if not 1 <= best_epoch <= len(log["epoch"]):
            raise InputError(f"{seed_where}: best_epoch {best_epoch} is outside the {len(log['epoch'])} logged epochs")
        run_labels = list(_require(metrics, "confusion_matrix_labels", f"{seed_where} metrics"))
        if labels is None:
            labels = run_labels
        elif run_labels != labels:
            raise InputError(f"{seed_where}: confusion_matrix_labels differ from the other seed folders")
        matrix = np.asarray(_require(metrics, "confusion_matrix", f"{seed_where} metrics"), dtype=float)
        if matrix.shape != (len(labels), len(labels)):
            raise InputError(f"{seed_where}: confusion_matrix shape {matrix.shape} does not match {len(labels)} labels")
        seed_runs[key] = {
            "accuracy": float(_require(metrics, "accuracy", f"{seed_where} metrics")),
            "best_epoch": best_epoch,
            "confusion_matrix": matrix,
            "log": log,
        }
    for subject in subjects:
        subject["best_seed"] = max(seeds, key=lambda seed: seed_runs[(subject["subject"], seed)]["accuracy"])

    return {
        "seeds": seeds,
        "subjects": subjects,
        "accuracy_mean": accuracy_mean,
        "select_after": select_after,
        "test_session": test_session,
        "chance_level": chance_levels[0],
        "labels": labels,
        "seed_runs": seed_runs,
    }


def _seed_text(seeds) -> str:
    return ", ".join(str(s) for s in seeds)


def _subject_grid(n_subjects: int, figsize):
    n_rows = math.ceil(n_subjects / GRID_COLUMNS)
    fig, axes = plt.subplots(
        n_rows, GRID_COLUMNS, figsize=figsize, sharex=True, sharey=True, layout="constrained", squeeze=False
    )
    flat = axes.ravel()
    for i in range(n_subjects, len(flat)):
        flat[i].set_visible(False)
        if i >= GRID_COLUMNS:
            flat[i - GRID_COLUMNS].tick_params(labelbottom=True)
    return fig, flat[:n_subjects]


def _set_bottom_xlabels(axes, label: str) -> None:
    for col in range(min(GRID_COLUMNS, len(axes))):
        axes[col + (len(axes) - 1 - col) // GRID_COLUMNS * GRID_COLUMNS].set_xlabel(label)


def _best_seed_runs(run: dict) -> list:
    return [run["seed_runs"][(s["subject"], s["best_seed"])] for s in run["subjects"]]


def _shade_selection(ax, select_after: int, style) -> None:
    if select_after > 0:
        ax.axvspan(0.5, select_after + 0.5, color=style["chance_color"], alpha=SHADE_ALPHA, lw=0)


def _shade_handles(select_after: int, style) -> list:
    if select_after <= 0:
        return []
    label = f"Epochs 1-{select_after} (never selected as best)"
    return [Patch(facecolor=style["chance_color"], alpha=SHADE_ALPHA, label=label)]


def _save(fig, path: Path, dpi) -> None:
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(_rel(path), flush=True)


def plot_subject_accuracy(run: dict, style: dict, path: Path) -> None:
    subjects = run["subjects"]
    fig, ax = plt.subplots(figsize=style["sizes"]["subject_accuracy"], layout="constrained")
    x = np.arange(len(subjects))
    ax.bar(x, [s["accuracy"] for s in subjects], width=0.6, color=style["bar_color"], label="Mean over seeds")
    ax.axhline(
        run["chance_level"], color=style["chance_color"], ls="--", lw=1, label=f"Chance ({run['chance_level']:.2f})"
    )
    ax.axhline(
        run["accuracy_mean"],
        color=style["mean_color"],
        ls="-",
        lw=1,
        label=f"Mean over subjects ({run['accuracy_mean']:.3f})",
    )
    ax.set_xticks(x, [f"{s['subject']:02d}" for s in subjects])
    ax.set_xlabel("Subject")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1)
    ax.set_title(f"EEGNet test accuracy on {run['test_session']}")
    ax.legend(loc="upper right")
    _save(fig, path, style["dpi"])


def plot_training_curves(run: dict, style: dict, path: Path) -> None:
    subjects = run["subjects"] 
    train_color, validation_color, best_epoch_color = style["train_color"], style["validation_color"], "#9b2226"
    seed_runs = _best_seed_runs(run)
    fig, axes = _subject_grid(len(subjects), style["sizes"]["training_curves"])
    for ax, subject, seed_run in zip(axes, subjects, seed_runs):
        log = seed_run["log"]
        _shade_selection(ax, run["select_after"], style)
        ax.axhline(subject["chance_level"], color=style["chance_color"], ls="--", lw=1)
        ax.plot(log["epoch"], log["train_acc"], color=train_color, ls="--", lw=0.9)
        ax.plot(log["epoch"], log["val_acc"], color=validation_color, ls="-", lw=1.1)
        ax.axvline(seed_run["best_epoch"], color=best_epoch_color, ls=":", lw=1.2)
        ax.set_title(f"Subject {subject['subject']:02d}")
    axes[0].set_xlim(0.5, max(len(r["log"]["epoch"]) for r in seed_runs) + 0.5)
    axes[0].set_ylim(0, 1)
    _set_bottom_xlabels(axes, "Epoch")
    fig.supylabel("Accuracy")
    fig.suptitle("EEGNet training and validation accuracy per epoch")
    handles = [
        Line2D([], [], color=train_color, ls="--", lw=1, label="Train accuracy"),
        Line2D([], [], color=validation_color, ls="-", lw=1, label="Validation accuracy"),
        Line2D([], [], color=best_epoch_color, ls=":", lw=1.2, label="Best epoch"),
        Line2D([], [], color=style["chance_color"], ls="--", lw=1, label=f"Chance ({run['chance_level']:.2f})"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    _save(fig, path, style["dpi"])


def plot_validation_loss(run: dict, style: dict, path: Path) -> None:
    subjects, color = run["subjects"], style["validation_color"]
    seed_runs = _best_seed_runs(run)
    n_classes = len(run["labels"])
    uniform_loss = math.log(n_classes)
    fig, axes = _subject_grid(len(subjects), style["sizes"]["validation_loss"])
    for ax, subject, seed_run in zip(axes, subjects, seed_runs):
        log = seed_run["log"]
        _shade_selection(ax, run["select_after"], style)
        ax.axhline(uniform_loss, color=style["chance_color"], ls="--", lw=1)
        ax.plot(log["epoch"], log["val_loss"], color=color, lw=1.1)
        ax.set_title(f"Subject {subject['subject']:02d}")
    axes[0].set_xlim(0.5, max(len(r["log"]["epoch"]) for r in seed_runs) + 0.5)
    axes[0].set_ylim(bottom=0)
    _set_bottom_xlabels(axes, "Epoch")
    fig.supylabel("Validation loss (cross-entropy)")
    fig.suptitle("EEGNet validation loss per epoch")
    handles = [
        Line2D([], [], color=color, ls="-", lw=1.1, label="Validation loss"),
        Line2D([], [], color=style["chance_color"], ls="--", lw=1, label=f"ln {n_classes} (uniform prediction)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    _save(fig, path, style["dpi"])


def plot_confusion_matrices(run: dict, style: dict, path: Path) -> None:
    seeds, subjects, labels = run["seeds"], run["subjects"], run["labels"]
    n = len(labels)
    cmap = colormaps[style["confusion_cmap"]]
    fig, axes = _subject_grid(len(subjects), style["sizes"]["confusion_matrices"])
    image = None
    for ax, subject in zip(axes, subjects):
        total = sum(run["seed_runs"][(subject["subject"], seed)]["confusion_matrix"] for seed in seeds)
        row_sums = total.sum(axis=1, keepdims=True)
        fractions = np.divide(total, row_sums, out=np.zeros_like(total), where=row_sums > 0)
        image = ax.imshow(fractions, cmap=cmap, vmin=0, vmax=1)
        for r in range(n):
            for c in range(n):
                value = fractions[r, c]
                text_color = cmap(1.0) if value < 0.5 else cmap(0.0)
                ax.text(c, r, f"{100 * value:.0f}%", ha="center", va="center", fontsize="small", color=text_color)
        ax.set_xticks(range(n), labels, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(n), labels)
        ax.set_title(f"Subject {subject['subject']:02d}")
    fig.supxlabel("Predicted class")
    fig.supylabel("True class")
    fig.colorbar(image, ax=list(axes), shrink=0.6, label="Fraction of true-class trials")
    fig.suptitle(
        f"EEGNet confusion matrices"
    )
    _save(fig, path, style["dpi"])


def main() -> int:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "figures"

    run = load_run(results_dir)
    style = load_style(Path(args.style))

    plt.rcParams["font.size"] = style["font_size"]
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_subject_accuracy(run, style, output_dir / "subject_accuracy.png")
    plot_training_curves(run, style, output_dir / "training_curves.png")
    plot_validation_loss(run, style, output_dir / "validation_loss.png")
    plot_confusion_matrices(run, style, output_dir / "confusion_matrices.png")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
