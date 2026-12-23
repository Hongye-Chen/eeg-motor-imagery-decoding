"""Draw the real-time figures from the window sweep and the live runs.

    python scripts/plot_realtime.py --print-values
"""

from __future__ import annotations

import argparse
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
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import is_color_like

from eeg_bci.preprocessing import configure_dataset_cache
from eeg_bci.realtime.data import LABEL_MAP, load_session_stream

FIGURE_NAMES = ("accuracy_steps", "accuracy_vs_time", "example_trial", "latency")
MODELS = ("csp_lda", "tangent_space", "eegnet")
MODEL_NAMES = {"csp_lda": "CSP+LDA", "tangent_space": "Tangent space", "eegnet": "EEGNet"}
STEPS = (("offline", "Offline 4 s"), ("causal_4s", "Causal 4 s"), ("live_raw", "Causal 1.5 s"), ("live_output", "Live"))
SESSION = "1test"
CURVE_SPLIT = "test"
EEGNET_SEED = 42
FS = 250.0
DECISION_S = 0.1
IMAGERY_S = 4.0
END_AFTER_CUE_S = 6.0
N_TIMES = 40
N_CLASSES = len(LABEL_MAP)
CHANCE = 1.0 / N_CLASSES
SKIPPED = -1
LATENCY_RANGE_MS = (0.0, 10.0)
LATENCY_BIN_MS = 0.05
INTERVAL_RANGE_MS = (50.0, 150.0)
INTERVAL_BIN_MS = 0.25
SHADE_ALPHA = 0.15
_MISSING = object()


class InputError(Exception):
    """A problem in the input files or the style file, found before drawing."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", default="results/realtime/window_sweep")
    parser.add_argument("--live-dir", default="results/realtime/live")
    parser.add_argument("--output-dir", default="results/realtime/figures")
    parser.add_argument("--style", default="configs/figures.yaml", help="YAML file with colours, figure sizes and dpi.")
    parser.add_argument("--example-subject", type=int, default=1)
    parser.add_argument("--example-model", default="tangent_space", choices=MODELS)
    parser.add_argument("--example-trial", type=int, default=48, help="drawn with the next two trials")
    parser.add_argument("--print-values", action="store_true", help="print the numbers behind each figure")
    return parser.parse_args()


def _rel(path) -> str:
    try:
        return Path(os.path.relpath(Path(path).resolve(), PROJECT_ROOT)).as_posix()
    except ValueError:
        return Path(path).as_posix()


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
    for key in ("realtime.dpi", "realtime.padding", "realtime.spacing", "realtime.label_pad", "common.font_size"):
        value = get(key)
        if value is not _MISSING and not _positive_number(value):
            problems.append(f"'{key}' must be a positive number, got {value!r}")
        style[key.split(".")[-1]] = value

    for key in ("common.chance_color", "realtime.live_color"):
        value = get(key)
        if value is not _MISSING and not is_color_like(value):
            problems.append(f"'{key}' is not a valid colour: {value!r}")
        style[key.split(".")[-1]] = value

    for key, n in (("realtime.window_colors", None), ("realtime.class_colors", N_CLASSES)):
        value = get(key)
        if value is not _MISSING and not (
            isinstance(value, list) and value and all(is_color_like(v) for v in value) and (n is None or len(value) == n)
        ):
            problems.append(f"'{key}' must be a list of {n or 'one or more'} valid colours, got {value!r}")
        style[key.split(".")[-1]] = value

    colors = get("compare_models.model_colors")
    if colors is not _MISSING:
        absent = [m for m in MODELS if not (isinstance(colors, dict) and is_color_like(colors.get(m)))]
        if absent:
            problems.append(f"'compare_models.model_colors' has no valid colour for {absent}")
    style["model_colors"] = colors

    for name in FIGURE_NAMES:
        key = f"realtime.sizes.{name}"
        value = get(key)
        if value is not _MISSING and not (
            isinstance(value, list) and len(value) == 2 and all(_positive_number(v) for v in value)
        ):
            problems.append(f"'{key}' must be [width, height] in inches, got {value!r}")
        style["sizes"][name] = value

    if problems:
        raise InputError(f"style file {_rel(path)}: " + "; ".join(problems))
    return style


def _figure(style: dict, name: str, *args, **kwargs):
    fig, axes = plt.subplots(*args, figsize=style["sizes"][name], layout="constrained", **kwargs)
    pad, space = style["padding"], style["spacing"]
    fig.get_layout_engine().set(w_pad=pad, h_pad=pad, wspace=space, hspace=space)
    return fig, axes


def _save(fig, path: Path, dpi) -> None:
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(_rel(path), flush=True)


def _class_names() -> list[str]:
    names = {int(code): str(name) for name, code in LABEL_MAP.items()}
    return [names[c].replace("_", " ").capitalize() for c in range(N_CLASSES)]


def load_curves(sweep_dir: Path) -> tuple[pd.Series, list[float], int]:
    """Test accuracy per decoder, window and time after the cue, mean over subjects (EEGNet: seed 42)."""
    files = sorted(sweep_dir.glob("subject_*/curves.csv"))
    if not files:
        raise InputError(f"no subject_XX/curves.csv in {_rel(sweep_dir)}")
    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame["subject"] = int(path.parent.name.split("_")[1])
        frames.append(frame)
    curves = pd.concat(frames, ignore_index=True)
    curves = curves[(curves["split"] == CURVE_SPLIT) & ((curves["model"] != "eegnet") | (curves["seed"] == EEGNET_SEED))]
    counts = curves.groupby(["model", "window_s"])["tau_s"].count()
    windows = sorted(curves["window_s"].unique().tolist())
    expected = len(files) * N_TIMES
    wrong = counts[counts != expected]
    if len(wrong) or set(curves["model"]) != set(MODELS):
        raise InputError(f"curves.csv: expected {expected} test rows per decoder and window, got {wrong.to_dict()}")
    return curves.groupby(["model", "window_s", "tau_s"])["accuracy"].mean(), windows, len(files)


def plot_accuracy_steps(live: dict, style: dict, path: Path) -> dict:
    fig, ax = _figure(style, "accuracy_steps")
    x = np.arange(len(STEPS))
    width = 0.8 / len(MODELS)
    values = {}
    for i, model in enumerate(MODELS):
        mean = live["decoders"][model]["accuracy_over_subjects"]["mean"]
        values[model] = [mean[key] for key, _ in STEPS]
        offset = (i - (len(MODELS) - 1) / 2) * width
        ax.bar(x + offset, values[model], width, color=style["model_colors"][model], label=MODEL_NAMES[model])
    ax.axhline(CHANCE, color=style["chance_color"], ls="--", lw=1, label="Chance")
    # ax.axvline(1.5, color=style["chance_color"], ls="--", lw=1)
    ax.set_xticks(x, [label for _, label in STEPS])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy", fontsize=14)
    ax.set_title(f"Test accuracy: from offline to live decoding")
    ax.legend()
    _save(fig, path, style["dpi"])
    return values


def plot_accuracy_vs_time(curves: pd.Series, windows: list[float], live: dict, style: dict, path: Path) -> dict:
    fig, axes = _figure(style, "accuracy_vs_time", 1, len(MODELS), sharey=True)
    values = {}
    for ax, model in zip(axes, MODELS):
        values[model] = {}
        for window, color in zip(windows, style["window_colors"]):
            curve = curves.loc[(model, window)]
            values[model][f"{window:g} s"] = float(curve.mean())
            ax.plot(curve.index, curve.to_numpy(), color=color, lw=1.2, label=f"{window:g} s ({curve.mean():.2f})")
        rows = [r for r in live["decoders"][model]["over_time_mean_over_subjects"] if r["live"] is not None]
        live_acc = float(np.mean([r["live"] for r in rows]))
        values[model]["Live"] = live_acc
        ax.plot(
            [r["tau_mean_s"] for r in rows], [r["live"] for r in rows], color=style["live_color"], lw=2,
            label=f"Live ({live_acc:.2f})",
        )
        ax.axhline(CHANCE, color=style["chance_color"], ls="--", lw=1)
        ax.set_title(MODEL_NAMES[model], fontsize=14)
        ax.set_xlabel("Time after cue (s)")
        ax.set_xlim(0, IMAGERY_S)
        ax.set_ylim(0, 1)
        ax.legend(loc="upper left", fontsize=10)
    axes[0].set_ylabel("Accuracy", fontsize=14)
    fig.suptitle("Test accuracy over time after the cue", fontsize=18)
    _save(fig, path, style["dpi"])
    return values


def _example_range(events: pd.DataFrame, trial: int) -> tuple[pd.DataFrame, int, int]:
    trials = events.set_index("trial")
    shown = list(range(trial, trial + 3))
    missing = [t for t in shown if t not in trials.index]
    if missing:
        raise InputError(f"--example-trial {trial}: trials {missing} are not in {SESSION} (0 to {trials.index.max()})")
    start = int(trials.loc[trial, "start_sample"])
    last = trials.loc[shown[-1]]
    after = trial + 3
    if after in trials.index and trials.loc[after, "run"] == last["run"]:
        end = int(trials.loc[after, "start_sample"])
    else:
        end = int(last["cue_sample"] + round(END_AFTER_CUE_S * FS))
    return trials.loc[shown], start, end


def plot_example_trial(dec: pd.DataFrame, events: pd.DataFrame, args, style: dict, path: Path) -> dict:
    shown, start, end = _example_range(events, args.example_trial)
    sel = (dec["counter"] + 1 > start) & (dec["counter"] + 1 <= end)
    part = dec[sel]
    if part.empty:
        raise InputError(f"no decisions between samples {start} and {end} in the example run")
    x = (part["counter"].to_numpy() + 1 - start) / FS
    s = part[[f"s{c}" for c in range(N_CLASSES)]].to_numpy()
    raw = part[[f"p{c}" for c in range(N_CLASSES)]].to_numpy().argmax(axis=1)
    output = part["output"].to_numpy()
    names, colors = _class_names(), style["class_colors"]

    fig, (top, bottom) = _figure(style, "example_trial", 2, 1, sharex=True, height_ratios=[3, 1])
    for c in range(N_CLASSES):
        top.plot(x, s[:, c], color=colors[c], lw=1.5, label=names[c])
    for trial, row in shown.iterrows():
        cue = (int(row["cue_sample"]) - start) / FS
        for ax in (top, bottom):
            ax.axvspan(cue, cue + IMAGERY_S, color=style["chance_color"], alpha=SHADE_ALPHA, lw=0)
        top.text(cue + IMAGERY_S / 2, 0.97, f"Trial {trial}: {names[int(row['label'])]}", ha="center", va="top")
    top.set_ylim(0, 1)
    top.set_ylabel("Smoothed probability")
    top.set_title(f"{MODEL_NAMES[args.example_model]}, subject {args.example_subject}, live run", fontsize=18)
    top.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))

    for y, classes in ((1, raw), (0, output)):
        for c in range(N_CLASSES):
            blocks = [(t - DECISION_S, DECISION_S) for t in x[classes == c]]
            if blocks:
                bottom.broken_barh(blocks, (y - 0.4, 0.8), facecolors=colors[c])
    bottom.set_yticks([1, 0], ["No smoothing", "Smoothed (Live)"])
    bottom.set_ylim(-0.6, 1.6)
    bottom.set_xlim(0, (end - start) / FS)
    bottom.set_xlabel("Time from trial start (s)")
    _save(fig, path, style["dpi"])
    return {
        "trials": shown.index.tolist(),
        "classes": [names[int(label)] for label in shown["label"]],
        "samples": [start, end],
        "n_decisions": int(len(part)),
        "n_skipped": int((output == SKIPPED).sum()),
    }


def plot_latency(timing: dict, style: dict, path: Path) -> dict:
    fig, axes = _figure(style, "latency", 1, 2)
    values = {}
    for ax, key, title in zip(axes, ("latency", "interval"), ("End-to-end latency", "Decision interval")):
        (low, high), step = (LATENCY_RANGE_MS, LATENCY_BIN_MS) if key == "latency" else (INTERVAL_RANGE_MS, INTERVAL_BIN_MS)
        bins = np.linspace(low, high, int(round((high - low) / step)) + 1)
        values[key] = {"bins": [low, high, int(bins.size - 1)]}
        for model in MODELS:
            data = timing[model][key]
            ax.hist(data, bins=bins, histtype="step", color=style["model_colors"][model], lw=1.2, label=MODEL_NAMES[model])
            values[key][model] = {
                "n": int(data.size), "outside_range": int(((data < low) | (data > high)).sum()),
                "min": float(data.min()), "median": float(np.median(data)), "max": float(data.max()),
            }
        ax.set_xlim(low, high)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("ms")
        ax.set_ylabel("Decisions")
        ax.legend()
    _save(fig, path, style["dpi"])
    return values


def load_timing(live: dict, live_dir: Path) -> dict:
    timing = {}
    for model in MODELS:
        latency, interval = [], []
        for subject in live["decoders"][model]["subjects"]:
            path = live_dir / f"subject_{int(subject):02d}" / model / "decisions.csv"
            if not path.is_file():
                raise InputError(f"missing {_rel(path)}")
            dec = pd.read_csv(path, usecols=["t_arrival_s", "t_output_s"])
            latency.append((dec["t_output_s"] - dec["t_arrival_s"]).to_numpy() * 1000.0)
            interval.append(np.diff(dec["t_output_s"].to_numpy()) * 1000.0)
        timing[model] = {"latency": np.concatenate(latency), "interval": np.concatenate(interval)}
    return timing


def _print_values(name: str, values) -> None:
    print(f"  {name}: {json.dumps(values, default=float)}", flush=True)


def main() -> int:
    args = parse_args()
    sweep_dir, live_dir, output_dir = Path(args.sweep_dir), Path(args.live_dir), Path(args.output_dir)
    style = load_style(Path(args.style))
    summary_path = live_dir / "summary.json"
    if not summary_path.is_file():
        raise InputError(f"missing {_rel(summary_path)} (run scripts/summarize_realtime.py first)")
    live = json.loads(summary_path.read_text(encoding="utf-8"))
    absent = [m for m in MODELS if m not in live.get("decoders", {})]
    if absent:
        raise InputError(f"{_rel(summary_path)}: no live runs for {absent}")
    curves, windows, n_subjects = load_curves(sweep_dir)
    if len(windows) != len(style["window_colors"]):
        raise InputError(f"style file {_rel(args.style)}: {len(style['window_colors'])} window_colors for windows {windows}")
    example_path = live_dir / f"subject_{args.example_subject:02d}" / args.example_model / "decisions.csv"
    if not example_path.is_file():
        raise InputError(f"missing {_rel(example_path)}")

    configure_dataset_cache("data")
    events = load_session_stream(args.example_subject, SESSION).events
    example = pd.read_csv(example_path)
    timing = load_timing(live, live_dir)

    plt.rcParams["font.size"] = style["font_size"]
    plt.rcParams["axes.labelpad"] = style["label_pad"]
    output_dir.mkdir(parents=True, exist_ok=True)
    values = {
        "accuracy_steps": plot_accuracy_steps(live, style, output_dir / "accuracy_steps.png"),
        "accuracy_vs_time": plot_accuracy_vs_time(curves, windows, live, style, output_dir / "accuracy_vs_time.png"),
        "example_trial": plot_example_trial(example, events, args, style, output_dir / "example_trial.png"),
        "latency": plot_latency(timing, style, output_dir / "latency.png"),
    }
    if args.print_values:
        print(f"Curves: {n_subjects} subjects | live: {live['settings']['subjects']}", flush=True)
        for name, figure_values in values.items():
            _print_values(name, figure_values)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
