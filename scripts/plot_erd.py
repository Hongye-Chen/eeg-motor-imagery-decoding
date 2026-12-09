"""Draw the ERD/ERS figures."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import yaml
from matplotlib import colormaps
from matplotlib.colors import is_color_like
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.transforms import Bbox

FIGURE_NAMES = ("tf_maps", "scalp_maps", "erd_vs_accuracy", "session_similarity")
COMPARISON_PATH = Path("results/comparison/model_comparison.json")
CROSS_SESSION_PATH = Path("results/csp_lda/cross_session_analysis.json")
CROSS_SESSION_MODEL = "csp_lda"
TF_DIMS = ["class", "channel", "frequency", "time"]
BAND_COLUMNS = ("subject", "session", "class", "band", "channel", "erd_percent")
SUBJECT_COLUMNS = ("subject", "hand_mu_erd_percent", "session_pattern_correlation")
BASELINE_WINDOW = (-1.5, -0.5)  # seconds relative to the cue
LABELLED_CHANNELS = ("C3", "Cz", "C4")
MARKER_AREA = 36
LABEL_STEP_POINTS = 1.5
LABEL_MAX_STEPS = 80
_MISSING = object()


class InputError(Exception):
    """A problem in the input files or the style file, found before drawing."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw ERD/ERS figures from a finished analyze_erd.py run.")
    parser.add_argument("--results-dir", default="results/erd", help="Folder written by scripts/analyze_erd.py.")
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


def _valid_marker(value) -> bool:
    if not isinstance(value, str):
        return False
    try:
        MarkerStyle(value)
    except ValueError:
        return False
    return True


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
    for key in ("erd.dpi", "common.font_size"):
        value = get(key)
        if value is not _MISSING and not _positive_number(value):
            problems.append(f"'{key}' must be a positive number, got {value!r}")
        style[key.split(".")[-1]] = value

    for key in ("common.chance_color", "common.mean_color"):
        value = get(key)
        if value is not _MISSING and not is_color_like(value):
            problems.append(f"'{key}' is not a valid colour: {value!r}")
        style[key.split(".")[-1]] = value

    cmap = get("erd.cmap")
    if cmap is not _MISSING and not (isinstance(cmap, str) and cmap in colormaps):
        problems.append(f"'erd.cmap' is not a matplotlib colour map: {cmap!r}")
    style["cmap"] = cmap

    for key, check, what in (
        ("compare_models.model_colors", is_color_like, "a valid colour"),
        ("erd.model_markers", _valid_marker, "a matplotlib marker"),
    ):
        mapping = get(key)
        if mapping is not _MISSING and not (isinstance(mapping, dict) and mapping):
            problems.append(f"'{key}' must map model keys to values, got {mapping!r}")
            mapping = {}
        elif mapping is _MISSING:
            mapping = {}
        for model, value in mapping.items():
            if not check(value):
                problems.append(f"'{key}.{model}' is not {what}: {value!r}")
        style[key.split(".")[-1]] = mapping

    for name in FIGURE_NAMES:
        key = f"erd.sizes.{name}"
        value = get(key)
        if value is not _MISSING and not (
            isinstance(value, list) and len(value) == 2 and all(_positive_number(v) for v in value)
        ):
            problems.append(f"'{key}' must be [width, height] in inches, got {value!r}")
        style["sizes"][name] = value

    if problems:
        raise InputError(f"style file {_rel(path)}: " + "; ".join(problems))
    return style


def _read_json(path: Path) -> dict:
    if not path.is_file():
        raise InputError(f"file not found: {_rel(path)}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path, columns) -> list[dict]:
    if not path.is_file():
        raise InputError(f"file not found: {_rel(path)}")
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        absent = [c for c in columns if c not in (reader.fieldnames or [])]
        if absent:
            raise InputError(f"{_rel(path)}: missing column(s) {', '.join(absent)}")
        rows = list(reader)
    if not rows:
        raise InputError(f"{_rel(path)}: no rows")
    return rows


def _load_tf(path: Path) -> dict:
    tf = _read_json(path)
    where = _rel(path)
    dims = list(_require(tf, "dims", where))
    if dims != TF_DIMS:
        raise InputError(f"{where}: dims {dims} (expected {TF_DIMS})")
    axes = {
        "classes": [str(v) for v in _require(tf, "classes", where)],
        "channels": [str(v) for v in _require(tf, "channels", where)],
        "freqs": np.asarray(_require(tf, "frequencies_hz", where), dtype=float),
        "times": np.asarray(_require(tf, "times_s_relative_to_cue", where), dtype=float),
    }
    values = np.asarray(_require(tf, "erd_percent", where), dtype=float)
    expected = tuple(len(axes[k]) for k in ("classes", "channels", "freqs", "times"))
    if values.shape != expected:
        raise InputError(f"{where}: erd_percent shape {values.shape} does not match the axes {expected}")
    return {**axes, "values": values}


def _load_band_erd(path: Path) -> dict:
    """Grand-average band ERD: the mean over subjects and sessions per band, class and channel."""
    where = _rel(path)
    rows = _read_csv(path, BAND_COLUMNS)
    order: dict[str, list] = {"subject": [], "session": [], "class": [], "band": [], "channel": []}
    values: dict[tuple, float] = {}
    for row in rows:
        key = (int(row["subject"]), row["session"], row["class"], row["band"], row["channel"])
        if key in values:
            raise InputError(f"{where}: duplicate row {key}")
        values[key] = float(row["erd_percent"])
        for name, value in zip(order, key):
            if value not in order[name]:
                order[name].append(value)
    expected = int(np.prod([len(v) for v in order.values()]))
    if len(values) != expected:
        raise InputError(f"{where}: {len(values)} rows, expected {expected} for a complete grid")

    grand = np.zeros((len(order["band"]), len(order["class"]), len(order["channel"])))
    for (subject, session, name, band, channel), value in values.items():
        grand[order["band"].index(band), order["class"].index(name), order["channel"].index(channel)] += value
    grand /= len(order["subject"]) * len(order["session"])
    return {
        "subjects": sorted(order["subject"]),
        "classes": order["class"],
        "bands": order["band"],
        "channels": order["channel"],
        "grand": grand,
    }


def load_inputs(results_dir: Path) -> dict:
    tf = _load_tf(results_dir / "tf_grand_average.json")
    band = _load_band_erd(results_dir / "band_erd.csv")
    if sorted(band["classes"]) != sorted(tf["classes"]):
        raise InputError(f"band_erd.csv classes {band['classes']} differ from tf_grand_average.json {tf['classes']}")
    absent = [ch for ch in LABELLED_CHANNELS if ch not in band["channels"]]
    if absent:
        raise InputError(f"band_erd.csv has no channel(s) {absent}")

    subject_path = results_dir / "subject_erd.csv"
    subject_erd = {
        int(row["subject"]): {
            "hand_mu_erd_percent": float(row["hand_mu_erd_percent"]),
            "session_pattern_correlation": float(row["session_pattern_correlation"]),
        }
        for row in _read_csv(subject_path, SUBJECT_COLUMNS)
    }

    comparison = _read_json(COMPARISON_PATH)
    where = _rel(COMPARISON_PATH)
    models = {str(k): str(v) for k, v in _require(comparison, "models", where).items()}
    n_classes = int(_require(_require(comparison, "preprocessing", where), "n_classes", f"{where} preprocessing"))
    accuracy: dict[str, dict[int, float]] = {model: {} for model in models}
    for entry in _require(comparison, "per_subject", where):
        subject = int(_require(entry, "subject", f"{where} per_subject"))
        for model in models:
            accuracy[model][subject] = float(_require(entry, f"{model}_accuracy", f"{where} per_subject"))
    if CROSS_SESSION_MODEL not in models:
        raise InputError(f"{where}: models {list(models)} do not include '{CROSS_SESSION_MODEL}'")

    cross = _read_json(CROSS_SESSION_PATH)
    where = _rel(CROSS_SESSION_PATH)
    split = _require(cross, "session_split", where)
    gaps: dict[int, float] = {}
    for entry in _require(cross, "subjects", where):
        subject = int(_require(entry, "subject", f"{where} subjects"))
        gap = float(_require(entry, "generalization_gap", f"{where} subjects"))
        cv = float(_require(entry, "train_cv_accuracy_mean", f"{where} subjects"))
        test = float(_require(entry, "test_accuracy", f"{where} subjects"))
        if not np.isclose(gap, cv - test, rtol=0, atol=1e-9):
            raise InputError(f"{where}: subject {subject} gap {gap} != train_cv_accuracy_mean - test_accuracy")
        gaps[subject] = gap

    subjects = sorted(subject_erd)
    for name, other in (
        ("band_erd.csv", band["subjects"]),
        (_rel(COMPARISON_PATH), sorted(accuracy[CROSS_SESSION_MODEL])),
        (_rel(CROSS_SESSION_PATH), sorted(gaps)),
    ):
        if other != subjects:
            raise InputError(f"{name} subjects {other} differ from subject_erd.csv subjects {subjects}")

    return {
        "tf": tf,
        "band": band,
        "subjects": subjects,
        "subject_erd": subject_erd,
        "models": models,
        "accuracy": accuracy,
        "chance_level": 1.0 / n_classes,
        "gaps": gaps,
        "session_split": {
            "train": str(_require(split, "train", f"{where} session_split")),
            "test": str(_require(split, "test", f"{where} session_split")),
        },
    }


def _class_label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def _save(fig, path: Path, dpi) -> None:
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(_rel(path), flush=True)


def _separate_labels(fig, ax, labels: list, points: np.ndarray, direction: tuple[float, float]) -> None:
    """Shift labels along ``direction`` (in points) until none overlaps another label or a point."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px_per_point = fig.dpi / 72.0
    radius = 0.5 * np.sqrt(MARKER_AREA) * px_per_point
    obstacles = [
        Bbox.from_extents(x - radius, y - radius, x + radius, y + radius)
        for x, y in ax.transData.transform(points)
    ]
    for label in sorted(labels, key=lambda t: direction[1] * t.xy[1]):
        for _ in range(LABEL_MAX_STEPS):
            box = label.get_window_extent(renderer)
            if not any(box.overlaps(other) for other in obstacles):
                break
            dx, dy = label.xyann
            label.xyann = (dx + direction[0] * LABEL_STEP_POINTS, dy + direction[1] * LABEL_STEP_POINTS)
        obstacles.append(label.get_window_extent(renderer))


def plot_tf_maps(data: dict, style: dict, path: Path) -> None:
    tf = data["tf"]
    classes, channels, freqs, times, values = tf["classes"], tf["channels"], tf["freqs"], tf["times"], tf["values"]
    limit = float(np.max(np.abs(values)))
    line_color = style["mean_color"]
    fig, axes = plt.subplots(
        len(channels), len(classes), figsize=style["sizes"]["tf_maps"], sharex=True, sharey=True,
        layout="constrained", squeeze=False,
    )
    mesh = None
    for r, channel in enumerate(channels):
        for c, name in enumerate(classes):
            ax = axes[r, c]
            mesh = ax.pcolormesh(
                times, freqs, values[c, r], cmap=style["cmap"], vmin=-limit, vmax=limit, shading="nearest"
            )
            ax.axvline(0.0, color=line_color, ls="--", lw=1)
            for edge in BASELINE_WINDOW:
                ax.axvline(edge, color=line_color, ls=":", lw=1)
            if r == 0:
                ax.set_title(_class_label(name))
            if c == 0:
                ax.set_ylabel(f"{channel}\nFrequency (Hz)")
            if r == len(channels) - 1:
                ax.set_xlabel("Time from cue (s)")
    axes[0, 0].set_xlim(-2.0, 4.0)
    axes[0, 0].set_yticks(sorted({float(freqs[0]), float(freqs[-1]), *range(10, int(freqs[-1]) + 1, 10)}))
    fig.colorbar(mesh, ax=axes, shrink=0.8, label="Power change from baseline (%)")
    fig.suptitle("Time-frequency power change, grand average")
    handles = [
        Line2D([], [], color=line_color, ls="--", lw=1, label="Cue (0 s)"),
        Line2D([], [], color=line_color, ls=":", lw=1,
               label=f"Baseline window ({BASELINE_WINDOW[0]:g} to {BASELINE_WINDOW[1]:g} s)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    _save(fig, path, style["dpi"])


def plot_scalp_maps(data: dict, style: dict, path: Path) -> None:
    band = data["band"]
    classes, bands, channels = data["tf"]["classes"], band["bands"], band["channels"]
    info = mne.create_info(channels, sfreq=1.0, ch_types="eeg")
    try:
        info.set_montage(mne.channels.make_standard_montage("standard_1005"))
    except ValueError as exc:
        raise InputError(f"band_erd.csv channels are not all in the standard_1005 montage: {exc}") from exc
    grand = band["grand"][:, [band["classes"].index(name) for name in classes]]
    limit = float(np.max(np.abs(grand)))
    names = [ch if ch in LABELLED_CHANNELS else "" for ch in channels]
    mask = np.array([ch in LABELLED_CHANNELS for ch in channels])
    mask_params = {"marker": "o", "markerfacecolor": "white", "markeredgecolor": style["mean_color"], "markersize": 5}

    fig, axes = plt.subplots(
        len(bands), len(classes), figsize=style["sizes"]["scalp_maps"], layout="constrained", squeeze=False
    )
    image = None
    for r, band_name in enumerate(bands):
        for c, name in enumerate(classes):
            ax = axes[r, c]
            image, _ = mne.viz.plot_topomap(
                grand[r, c], info, axes=ax, cmap=style["cmap"], vlim=(-limit, limit),
                names=names, mask=mask, mask_params=mask_params, show=False,
            )
            if r == 0:
                ax.set_title(_class_label(name))
            if c == 0:
                ax.set_ylabel(band_name.capitalize())
    fig.colorbar(image, ax=axes, shrink=0.8, label="Band power change from baseline (%)")
    fig.suptitle("Band power change")
    _save(fig, path, style["dpi"])


def plot_erd_vs_accuracy(data: dict, style: dict, path: Path) -> None:
    subjects, models, accuracy = data["subjects"], data["models"], data["accuracy"]
    x = {s: -data["subject_erd"][s]["hand_mu_erd_percent"] for s in subjects}
    fig, ax = plt.subplots(figsize=style["sizes"]["erd_vs_accuracy"], layout="constrained")
    for s in subjects:
        ys = [accuracy[m][s] for m in models]
        ax.plot([x[s], x[s]], [min(ys), max(ys)], color=style["chance_color"], lw=0.8, zorder=1)
    for model, label in models.items():
        ax.scatter(
            [x[s] for s in subjects], [accuracy[model][s] for s in subjects], s=MARKER_AREA,
            color=style["model_colors"][model], marker=style["model_markers"][model], label=label, zorder=3,
        )
    chance = data["chance_level"]
    ax.axhline(chance, color=style["chance_color"], ls="--", lw=1, label=f"Chance ({chance:.2f})")
    labels = []
    for s in subjects:
        label = ax.annotate(
            f"{s:02d}", xy=(x[s], min(accuracy[m][s] for m in models)), xytext=(0, -6),
            textcoords="offset points", ha="center", va="top", fontsize="small",
        )
        label.set_in_layout(False)
        labels.append(label)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mu power drop in hand imagery (%)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Hand-imagery mu power drop and test accuracy")
    ax.legend(loc="upper left", ncols=2)
    points = np.array([(x[s], accuracy[m][s]) for s in subjects for m in models])
    _separate_labels(fig, ax, labels, points, direction=(0.0, -1.0))
    _save(fig, path, style["dpi"])


def plot_session_similarity(data: dict, style: dict, path: Path) -> None:
    subjects, split = data["subjects"], data["session_split"]
    x = np.array([data["subject_erd"][s]["session_pattern_correlation"] for s in subjects])
    y = np.array([data["gaps"][s] for s in subjects])
    model_label = data["models"][CROSS_SESSION_MODEL]
    fig, ax = plt.subplots(figsize=style["sizes"]["session_similarity"], layout="constrained")
    ax.axhline(0.0, color=style["chance_color"], ls="--", lw=1)
    ax.scatter(
        x, y, s=MARKER_AREA, color=style["model_colors"][CROSS_SESSION_MODEL],
        marker=style["model_markers"][CROSS_SESSION_MODEL], zorder=3,
    )
    labels = []
    for s, xi, yi in zip(subjects, x, y):
        label = ax.annotate(
            f"{s:02d}", xy=(xi, yi), xytext=(5, 3), textcoords="offset points",
            ha="left", va="bottom", fontsize="small",
        )
        label.set_in_layout(False)
        labels.append(label)
    ax.margins(x=0.1, y=0.12)
    ax.set_xlabel(f"Session ERD correlation")
    ax.set_ylabel(f"{model_label} gap (Train - test)")
    ax.set_title(f"Session similarity vs cross-session gap")
    _separate_labels(fig, ax, labels, np.column_stack([x, y]), direction=(0.0, 1.0))
    _save(fig, path, style["dpi"])


def main() -> int:
    args = parse_args()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "figures"

    data = load_inputs(results_dir)
    style = load_style(Path(args.style))
    for key in ("model_colors", "model_markers"):
        absent = [m for m in data["models"] if m not in style[key]]
        if absent:
            raise InputError(f"style file {_rel(args.style)}: no {key} entry for model(s) {absent}")

    mne.set_log_level("ERROR")
    plt.rcParams["font.size"] = style["font_size"]
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_tf_maps(data, style, output_dir / "tf_maps.png")
    plot_scalp_maps(data, style, output_dir / "scalp_maps.png")
    plot_erd_vs_accuracy(data, style, output_dir / "erd_vs_accuracy.png")
    plot_session_similarity(data, style, output_dir / "session_similarity.png")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
