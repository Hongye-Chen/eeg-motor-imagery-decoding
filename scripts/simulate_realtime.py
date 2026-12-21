"""Real-time decoding simulation on BNCI2014_001.

sweep: train each decoder on 0train crops of several window lengths, then score
it at every decision time on the last 0train run (val) and on 1test (test).
EEGNet is trained once per seed and uses the last 0train run for early stopping.
With --summary-only, summary.json and summary.md are rebuilt from the existing
curves without training.

stream: run the decision engine over whole recordings. Artifact thresholds and
smoothing are chosen on 0train, then each decoder decodes all of 1test and a
copy of it with two faulty channels.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import math
import os
import sys
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from eeg_bci.realtime.data import (  # noqa: E402
    DECISION_TIMES_S,
    EXPECTED_RUNS,
    WINDOW_LENGTHS_S,
    decision_windows,
    seconds_to_samples,
    training_crops,
)
from eeg_bci.realtime.decoders import EEGNET_FIXED_TRAINING, EEGNET_TRAINING_DEFAULTS, N_CLASSES  # noqa: E402
from eeg_bci.realtime.engine import LOG_FIELDS, SKIPPED, TIMING_FIELDS  # noqa: E402
from eeg_bci.realtime.quality import DECISION_STEP, MAX_BAD_CHANNELS  # noqa: E402
from eeg_bci.realtime.smoothing import Smoother  # noqa: E402

SWEEP_MODELS = ("csp_lda", "tangent_space", "eegnet")
DEFAULT_SEEDS = (42, 43, 44)
SPLITS = ("val", "test")
VAL_RUN = EXPECTED_RUNS - 1
LEARN_RUNS = tuple(range(VAL_RUN))
COMPARISON_JSON = Path("results/comparison/model_comparison.json")
CURVE_COLUMNS = ("model", "seed", "window_s", "split", "tau_s", "accuracy", "n_trials", "n_skipped")
CAUSAL_4S = (4.0, 4.0)  # (window_s, tau_s) that matches the offline epoch
WINDOW_TOL = 0.01
FLOAT_EPS = 1e-9
CHOICE_RULE = (
    "per decoder: the shortest window whose val imagery-period accuracy, averaged over subjects "
    f"(EEGNet: mean over seeds), is within {WINDOW_TOL:g} of that decoder's best"
)

LIVE_EEGNET_SEED = 42
THRESHOLD_GRID = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, math.inf)
BETA_GRID = (1.0, 0.5, 0.3, 0.2, 0.1, 0.05)
THRESHOLD_RULE = (
    "highest trial-level balanced accuracy against the expert marks over all 0train trials, averaged over "
    "subjects; on a tie the larger thresholds (larger m_eeg, then larger m_eog)"
)
BETA_TOL = 0.01
BETA_RULE = (
    "per decoder: the smallest beta whose imagery-period accuracy on 0train run 5 (val models, chosen "
    f"thresholds), averaged over subjects, is within {BETA_TOL:g} of that decoder's best"
)
FAULTS = (
    {"channel": "FC1", "kind": "hold", "start_s": 600.0, "end_s": 900.0},
    {"channel": "CP2", "kind": "noise", "start_s": 1200.0, "end_s": 1500.0, "noise_std_x_calibration": 10.0},
)
FAULT_SEED = 0
DECISION_COLUMNS = (*(f for f in LOG_FIELDS if f not in TIMING_FIELDS), "trial", "tau_s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time decoding simulation on BNCI2014_001.")
    sub = parser.add_subparsers(dest="command", required=True)

    sweep = sub.add_parser("sweep", help="Window-length sweep: accuracy at every decision time.")
    sweep.add_argument("--subjects", type=int, nargs="+", required=True, help="Subject ids.")
    sweep.add_argument(
        "--windows", type=float, nargs="+", default=list(WINDOW_LENGTHS_S), help="Window lengths in seconds."
    )
    sweep.add_argument("--models", nargs="+", choices=SWEEP_MODELS, default=list(SWEEP_MODELS), help="Decoders.")
    sweep.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS), help="EEGNet seeds.")
    sweep.add_argument(
        "--eegnet-max-epochs", type=int, default=EEGNET_TRAINING_DEFAULTS["max_epochs"], help="EEGNet max epochs."
    )
    sweep.add_argument(
        "--eegnet-min-epochs", type=int, default=EEGNET_TRAINING_DEFAULTS["min_epochs"], help="EEGNet min epochs."
    )
    sweep.add_argument(
        "--eegnet-select-after",
        type=int,
        default=EEGNET_TRAINING_DEFAULTS["select_after"],
        help="EEGNet epochs 1..N are never selected as best.",
    )
    sweep.add_argument(
        "--eegnet-patience", type=int, default=EEGNET_TRAINING_DEFAULTS["patience"], help="EEGNet early-stop patience."
    )
    sweep.add_argument("--output-dir", default="results/realtime/window_sweep", help="Where to write results.")
    sweep.add_argument("--models-dir", default="models/realtime", help="Where to save the trained decoders.")
    sweep.add_argument("--data-dir", default="data", help="Project-relative MOABB/MNE cache dir.")
    sweep.add_argument("--config", default="configs/preprocessing.yaml", help="Preprocessing config YAML.")
    sweep.add_argument(
        "--summary-only",
        action="store_true",
        help="Skip data loading and training; rebuild the summary from the subject_XX/curves.csv files.",
    )

    stream = sub.add_parser("stream", help="Decision engine over whole recordings.")
    stream.add_argument("--subjects", type=int, nargs="+", required=True, help="Subject ids.")
    stream.add_argument("--models", nargs="+", choices=SWEEP_MODELS, default=list(SWEEP_MODELS), help="Decoders.")
    stream.add_argument("--sweep-dir", default="results/realtime/window_sweep", help="Sweep results (chosen windows).")
    stream.add_argument("--models-dir", default="models/realtime", help="Where the trained decoders are.")
    stream.add_argument("--output-dir", default="results/realtime/offline_stream", help="Where to write results.")
    stream.add_argument("--chunk-size", type=int, default=5, help="Samples per chunk fed to the engine.")
    stream.add_argument("--data-dir", default="data", help="Project-relative MOABB/MNE cache dir.")
    stream.add_argument("--config", default="configs/preprocessing.yaml", help="Preprocessing config YAML.")
    return parser.parse_args()


def _rel(path) -> str:
    path = Path(path)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return path.name
    return path.as_posix()


def _window_ms(window_s: float) -> int:
    ms = window_s * 1000.0
    if abs(ms - round(ms)) > 1e-6:
        raise ValueError(f"Window length {window_s} s is not a whole number of milliseconds.")
    return int(round(ms))


def _num(value, decimals: int = 3) -> str:
    return "-" if value is None else f"{value:.{decimals}f}"


def _mean(values):
    values = list(values)
    if not values or any(v is None for v in values):
        return None
    return float(sum(values) / len(values))


def _eegnet_training(args: argparse.Namespace) -> dict:
    return {
        "max_epochs": args.eegnet_max_epochs,
        "min_epochs": args.eegnet_min_epochs,
        "select_after": args.eegnet_select_after,
        "patience": args.eegnet_patience,
    }


def _offline_accuracies(models) -> dict:
    if not COMPARISON_JSON.is_file():
        return {}
    comparison = json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))
    return {
        int(entry["subject"]): {m: entry.get(f"{m}_accuracy") for m in models}
        for entry in comparison.get("per_subject", [])
    }


def _cached_crops(cache: dict, streams: dict, stream_name: str, events, window_s: float, fs: float, runs=None):
    key = (stream_name, None if runs is None else tuple(runs))
    if key not in cache:
        cache[key] = training_crops(streams[stream_name], events, window_s, fs, runs=runs)
    return cache[key]


def _curve(decoder, signal, events, window_s: float, fs: float, runs=None) -> list[dict]:
    points = []
    for tau in DECISION_TIMES_S:
        windows = decision_windows(signal, events, window_s, tau, fs, runs=runs)
        n_trials = int(windows.labels.size)
        accuracy = None
        if n_trials:
            predicted = decoder.predict_proba(windows.X).argmax(axis=1)
            accuracy = float(np.mean(predicted == windows.labels))
        points.append({"tau_s": tau, "accuracy": accuracy, "n_trials": n_trials, "n_skipped": windows.n_skipped})
    return points


def _write_curves(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CURVE_COLUMNS)
        for row in rows:
            writer.writerow(
                [
                    row["model"],
                    "" if row["seed"] is None else int(row["seed"]),
                    f"{row['window_s']:g}",
                    row["split"],
                    f"{row['tau_s']:.1f}",
                    "" if row["accuracy"] is None else f"{row['accuracy']:.6f}",
                    row["n_trials"],
                    row["n_skipped"],
                ]
            )


def _read_curves(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [
            {
                "model": row["model"],
                "seed": int(row["seed"]) if row["seed"] else None,
                "window_s": round(float(row["window_s"]), 6),
                "split": row["split"],
                "tau_s": round(float(row["tau_s"]), 1),
                "accuracy": float(row["accuracy"]) if row["accuracy"] else None,
                "n_trials": int(row["n_trials"]),
                "n_skipped": int(row["n_skipped"]),
            }
            for row in csv.DictReader(handle)
        ]


def _record(rows: list[dict], model: str, seed, windows, where: str) -> dict:
    """Causal 4 s accuracy and per-window imagery-period accuracy of one model (and seed)."""
    selected = [r for r in rows if r["model"] == model and r["seed"] == seed]
    per_window = []
    for window in windows:
        record = {"window_s": window}
        for split in SPLITS:
            points = [r for r in selected if r["window_s"] == round(window, 6) and r["split"] == split]
            if len(points) != len(DECISION_TIMES_S):
                raise RuntimeError(
                    f"{where}: {len(points)} rows for {model} seed={seed}, W={window:g} s, {split} "
                    f"(expected {len(DECISION_TIMES_S)})."
                )
            record[f"imagery_accuracy_{split}"] = _mean(r["accuracy"] for r in points)
            record[f"n_skipped_{split}"] = int(sum(r["n_skipped"] for r in points))
        per_window.append(record)
    causal = next(
        (r["accuracy"] for r in selected if r["split"] == "test" and (r["window_s"], r["tau_s"]) == CAUSAL_4S),
        None,
    )
    return {"causal_4s_test_accuracy": causal, "per_window": per_window}


def _average(records: list[dict], over: str) -> dict:
    """Mean of records over seeds (skipped counts must agree) or over subjects (skipped counts summed)."""
    per_window = []
    for i, first in enumerate(records[0]["per_window"]):
        windows = [r["per_window"][i] for r in records]
        record = {"window_s": first["window_s"]}
        for split in SPLITS:
            record[f"imagery_accuracy_{split}"] = _mean(w[f"imagery_accuracy_{split}"] for w in windows)
            if over == "seeds":
                counts = {w[f"n_skipped_{split}"] for w in windows}
                if len(counts) != 1:
                    raise RuntimeError(f"Skipped windows differ between seeds: {sorted(counts)}.")
                record[f"n_skipped_{split}"] = counts.pop()
            else:
                key = f"n_skipped_{split}" if f"n_skipped_{split}" in windows[0] else f"n_skipped_{split}_total"
                record[f"n_skipped_{split}_total"] = int(sum(w[key] for w in windows))
        per_window.append(record)
    return {"causal_4s_test_accuracy": _mean(r["causal_4s_test_accuracy"] for r in records), "per_window": per_window}


def _choose_windows(mean_over_subjects: dict, models: list[str]) -> dict:
    decoders = {}
    for model in models:
        candidates = [
            {"window_s": r["window_s"], "val_imagery_accuracy": r["imagery_accuracy_val"]}
            for r in mean_over_subjects[model]["per_window"]
        ]
        valid = sorted((c for c in candidates if c["val_imagery_accuracy"] is not None), key=lambda c: c["window_s"])
        if not valid:
            raise RuntimeError(f"No val imagery-period accuracy for {model}.")
        best = max(valid, key=lambda c: c["val_imagery_accuracy"])
        chosen = next(
            c for c in valid
            if best["val_imagery_accuracy"] - c["val_imagery_accuracy"] <= WINDOW_TOL + FLOAT_EPS
        )
        decoders[model] = {
            "window_s": chosen["window_s"],
            "val_imagery_accuracy": chosen["val_imagery_accuracy"],
            "best_window_s": best["window_s"],
            "best_val_imagery_accuracy": best["val_imagery_accuracy"],
            "candidates": candidates,
        }
    return {"rule": CHOICE_RULE, "tolerance": WINDOW_TOL, "decoders": decoders}


def _build_summary(subjects, windows, models, seeds, out_dir: Path, offline: dict) -> tuple[list[dict], dict, dict]:
    per_subject = []
    for subject in subjects:
        where = f"subject_{subject:02d}/curves.csv"
        rows = _read_curves(out_dir / where)
        entry = {"subject": int(subject), "models": {}}
        for model in models:
            if model == "eegnet":
                by_seed = {str(seed): _record(rows, model, seed, windows, where) for seed in seeds}
                result = {**_average(list(by_seed.values()), over="seeds"), "seeds": by_seed}
            else:
                result = _record(rows, model, None, windows, where)
            entry["models"][model] = {"offline_test_accuracy": offline.get(int(subject), {}).get(model), **result}
        per_subject.append(entry)

    mean_over_subjects = {}
    for model in models:
        entries = [e["models"][model] for e in per_subject]
        result = {
            "n_subjects": len(entries),
            "offline_test_accuracy": _mean(e["offline_test_accuracy"] for e in entries),
            **_average(entries, over="subjects"),
        }
        if model == "eegnet":
            result["seeds"] = {
                key: _average([e["seeds"][key] for e in entries], over="subjects") for key in entries[0]["seeds"]
            }
        mean_over_subjects[model] = result
    return per_subject, mean_over_subjects, _choose_windows(mean_over_subjects, models)


def _table_rows(models: dict):
    """(label, record, offline accuracy) rows; EEGNet gives one row per seed and one for the mean over seeds."""
    for model, m in models.items():
        if "seeds" in m:
            for seed, record in m["seeds"].items():
                yield f"{model} seed {seed}", record, None
            yield f"{model} mean over seeds", m, m.get("offline_test_accuracy")
        else:
            yield model, m, m.get("offline_test_accuracy")


def _write_markdown(summary: dict, path: Path) -> None:
    s = summary["settings"]
    flt, std = s["filter"], s["standardizer"]
    windows = s["window_lengths_s"]
    window_cols = [f"{w:g} s" for w in windows]
    taus = s["decision_times_s"]
    subjects = summary["subjects"]
    means = summary["mean_over_subjects"]
    chosen = summary["chosen_windows"]
    show_mean = len(subjects) > 1

    def _table(header: list[str]) -> list[str]:
        return ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]

    lines = [
        "# BNCI2014_001 - Real-Time Window-Length Sweep",
        "",
        f"- Subjects: {', '.join(str(v) for v in s['subjects'])} | Models: {', '.join(s['models'])} "
        f"| Window lengths: {', '.join(window_cols)}",
        f"- Decision times: {taus[0]:g}-{taus[-1]:g} s after the cue ({len(taus)} values) | Training crops: "
        f"tau = W to {s['imagery_s']:g} s every {s['training_crop_stride_s']:g} s",
        f"- Validation: `{s['sessions']['train']}` run {s['validation_run']} (trained on runs "
        f"{s['learning_runs'][0]}-{s['learning_runs'][-1]}) | Test: `{s['sessions']['test']}` "
        f"(CSP + LDA and tangent space retrained on all `{s['sessions']['train']}` runs; EEGNet uses its val model)",
        f"- Filter: {flt['type']} {flt['band_hz'][0]:g}-{flt['band_hz'][1]:g} Hz, order {flt['order']}, causal; "
        f"mean group delay {flt['band_hz'][0]:g}-{flt['band_hz'][1]:g} Hz = {flt['group_delay_ms_mean']:.3f} ms",
        f"- Standardizer: factor_new = {std['factor_new']:g}, init_block = {std['init_block']}, eps = {std['eps']:g}",
    ]
    if s.get("seeds"):
        training = ", ".join(f"{k} = {v}" for k, v in s["eegnet_training"].items())
        lines += [
            f"- EEGNet seeds: {', '.join(str(v) for v in s['seeds'])} | early stopping on run {s['validation_run']} crops",
            f"- EEGNet training: {training}",
        ]
    lines += [
        f"- Windows start at sample >= 0 and end at sample >= {s['min_window_end_sample']}; others are skipped",
        "- Imagery-period accuracy: mean over the decision times",
        "",
        f"## Test (`{s['sessions']['test']}`)",
        "",
        *_table(["Subject", "Model", "Offline", "Causal 4 s", *window_cols]),
    ]
    blocks = [(f"{e['subject']:02d}", e["models"]) for e in subjects] + ([("mean", means)] if show_mean else [])
    for label, models in blocks:
        for name, record, offline in _table_rows(models):
            cells = [_num(r["imagery_accuracy_test"]) for r in record["per_window"]]
            lines.append(
                f"| {label} | {name} | {_num(offline)} | {_num(record['causal_4s_test_accuracy'])} | "
                + " | ".join(cells) + " |"
            )

    lines += ["", f"## Validation (`{s['sessions']['train']}` run {s['validation_run']})", ""]
    lines += _table(["Subject", "Model", *window_cols])
    for label, models in blocks:
        for name, record, _ in _table_rows(models):
            cells = [_num(r["imagery_accuracy_val"]) for r in record["per_window"]]
            lines.append(f"| {label} | {name} | " + " | ".join(cells) + " |")

    lines += ["", "## Skipped windows (sum over the decision times)", ""]
    lines += _table(["Subject", "Model", "Split", *window_cols])
    for label, models in blocks:
        suffix = "_total" if label == "mean" else ""
        for name, record, _ in _table_rows(models):
            for split in SPLITS:
                cells = [str(r[f"n_skipped_{split}{suffix}"]) for r in record["per_window"]]
                row_label = "total" if label == "mean" else label
                lines.append(f"| {row_label} | {name} | {split} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Chosen window per decoder",
        "",
        f"- Rule: {chosen['rule']}",
        "- Values: val imagery-period accuracy, mean over subjects",
        "",
        *_table(["Model", *window_cols, "Best", "Chosen"]),
    ]
    for model, c in chosen["decoders"].items():
        cells = [_num(v["val_imagery_accuracy"]) for v in c["candidates"]]
        lines.append(
            f"| {model} | " + " | ".join(cells) + f" | {c['best_window_s']:g} s ({_num(c['best_val_imagery_accuracy'])}) "
            f"| {c['window_s']:g} s ({_num(c['val_imagery_accuracy'])}) |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _sweep_subject(subject: int, windows, models, seeds, eegnet_training: dict, config, out_dir: Path,
                   models_dir: Path) -> None:
    """Train and score every model and window for one subject, then write its curves.csv."""
    from eeg_bci.realtime.data import load_session_stream, seconds_to_samples
    from eeg_bci.realtime.decoders import build_decoder
    from eeg_bci.realtime.stream import process_recording

    print(f"[subject {subject}] loading both sessions + computing the decoding streams ...", flush=True)
    sessions = {}
    for split, session in (("val", config.train_session), ("test", config.test_session)):
        record = load_session_stream(subject, session, config)
        if record.fs != float(config.sfreq):
            raise RuntimeError(f"Subject {subject} {session}: fs={record.fs} (protocol {config.sfreq}).")
        filtered, standardized = process_recording(record.eeg, record.fs)
        sessions[split] = (record, {"filtered": filtered, "standardized": standardized})
    train_record, train_streams = sessions["val"]
    test_record, test_streams = sessions["test"]
    fs = train_record.fs
    events = train_record.events
    subject_models = models_dir / f"subject_{subject:02d}"

    rows: list[dict] = []
    for window in windows:
        n = seconds_to_samples(window, fs)
        ms = _window_ms(window)
        cache: dict = {}
        learn = _cached_crops(cache, train_streams, "filtered", events, window, fs, runs=LEARN_RUNS)
        full = _cached_crops(cache, train_streams, "filtered", events, window, fs)
        print(
            f"[subject {subject}] W={window:g} s: training crops runs {LEARN_RUNS[0]}-{LEARN_RUNS[-1]} = "
            f"{learn.labels.size} (skipped {learn.n_skipped}), all runs = {full.labels.size} "
            f"(skipped {full.n_skipped})",
            flush=True,
        )
        for model in models:
            if model == "eegnet":
                learn = _cached_crops(cache, train_streams, "standardized", events, window, fs, runs=LEARN_RUNS)
                val = _cached_crops(cache, train_streams, "standardized", events, window, fs, runs=[VAL_RUN])
                trained = []
                for seed in seeds:
                    decoder = build_decoder(model, n, **eegnet_training)
                    decoder.fit(learn.X, learn.labels, val.X, val.labels, seed=seed)
                    decoder.save(subject_models / f"{model}_w{ms}_seed{seed}")
                    trained.append((seed, decoder, decoder))
            else:
                val_decoder = build_decoder(model, n)
                learn = _cached_crops(cache, train_streams, val_decoder.input, events, window, fs, runs=LEARN_RUNS)
                full = _cached_crops(cache, train_streams, val_decoder.input, events, window, fs)
                val_decoder.fit(learn.X, learn.labels)
                val_decoder.save(subject_models / f"{model}_w{ms}_val.joblib")
                final_decoder = build_decoder(model, n).fit(full.X, full.labels)
                final_decoder.save(subject_models / f"{model}_w{ms}_final.joblib")
                trained = [(None, val_decoder, final_decoder)]

            for seed, val_decoder, final_decoder in trained:
                imagery = {}
                for split, decoder, record, streams, runs in (
                    ("val", val_decoder, train_record, train_streams, [VAL_RUN]),
                    ("test", final_decoder, test_record, test_streams, None),
                ):
                    points = _curve(decoder, streams[decoder.input], record.events, window, fs, runs=runs)
                    rows += [
                        {"model": model, "seed": seed, "window_s": window, "split": split, **point}
                        for point in points
                    ]
                    imagery[split] = _mean(p["accuracy"] for p in points)
                seed_text = "" if seed is None else f" seed {seed}"
                print(
                    f"[subject {subject}] {model:<13} W={window:g} s{seed_text}: val {_num(imagery['val'])} | "
                    f"test {_num(imagery['test'])}",
                    flush=True,
                )

    curves_path = out_dir / f"subject_{subject:02d}" / "curves.csv"
    _write_curves(rows, curves_path)
    print(f"[subject {subject}] curves: {_rel(curves_path)}", flush=True)


def run_sweep(args: argparse.Namespace) -> int:
    from eeg_bci.config import load_config
    from eeg_bci.deep import check_selection_window, train_eegnet
    from eeg_bci.evaluation import save_json
    from eeg_bci.preprocessing import configure_dataset_cache
    from eeg_bci.realtime.data import CROP_STEP_S, IMAGERY_S, MIN_WINDOW_END, training_taus
    from eeg_bci.realtime.stream import MovingStandardizer, filter_report

    config = load_config(args.config)
    windows = sorted({round(float(w), 6) for w in args.windows})
    for window in windows:
        training_taus(window)
        _window_ms(window)
    models = [m for m in SWEEP_MODELS if m in args.models]
    subjects = list(dict.fromkeys(int(s) for s in args.subjects))
    run_eegnet = "eegnet" in models
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError(f"--seeds must be unique, got {args.seeds}.")
    seeds = [int(s) for s in args.seeds] if run_eegnet else []
    eegnet_training = _eegnet_training(args)
    if run_eegnet:
        check_selection_window(
            eegnet_training["max_epochs"], eegnet_training["select_after"], eegnet_training["min_epochs"]
        )

    cache_dir = _rel(configure_dataset_cache(args.data_dir))
    out_dir = Path(args.output_dir)
    models_dir = Path(args.models_dir)
    if args.summary_only:
        missing = [
            _rel(out_dir / f"subject_{s:02d}" / "curves.csv")
            for s in subjects
            if not (out_dir / f"subject_{s:02d}" / "curves.csv").is_file()
        ]
        if missing:
            raise FileNotFoundError(f"--summary-only: missing curves {missing}.")

    filter_info = filter_report(config.fmin, config.fmax, config.sfreq)
    standardizer = MovingStandardizer()
    offline = _offline_accuracies(models)

    print("=" * 70)
    print("BNCI2014_001 - real-time window-length sweep")
    print("=" * 70)
    print(f"Mode          : {'summary only (no training)' if args.summary_only else 'train and score'}")
    print(f"Subjects      : {subjects}")
    print(f"Models        : {models}")
    print(f"Windows (s)   : {[f'{w:g}' for w in windows]}")
    print(f"Decision times: {DECISION_TIMES_S[0]:g}-{DECISION_TIMES_S[-1]:g} s after the cue ({len(DECISION_TIMES_S)})")
    print(f"Validation    : {config.train_session} run {VAL_RUN} | learning runs {list(LEARN_RUNS)}")
    if run_eegnet:
        print(f"EEGNet        : seeds {seeds} | {eegnet_training}")
    print(
        f"Filter        : causal Butterworth {config.fmin:g}-{config.fmax:g} Hz, order {filter_info['design']['order']}, "
        f"mean group delay {filter_info['group_delay_ms_mean']['value']:.2f} ms"
    )
    print(f"Cache dir     : {cache_dir}")
    print(f"Output        : {_rel(out_dir)} | models: {_rel(models_dir)}")
    print("-" * 70)

    if not args.summary_only:
        import mne

        mne.set_log_level("ERROR")
        out_dir.mkdir(parents=True, exist_ok=True)
        save_json(filter_info, out_dir / "filter.json")
        for subject in subjects:
            _sweep_subject(subject, windows, models, seeds, eegnet_training, config, out_dir, models_dir)

    per_subject, mean_over_subjects, chosen = _build_summary(subjects, windows, models, seeds, out_dir, offline)
    settings = {
        "subjects": subjects,
        "window_lengths_s": windows,
        "decision_times_s": list(DECISION_TIMES_S),
        "imagery_s": IMAGERY_S,
        "training_crop_stride_s": CROP_STEP_S,
        "training_crop_taus_s": {f"{w:g}": list(training_taus(w)) for w in windows},
        "models": models,
        "sessions": {"train": config.train_session, "test": config.test_session},
        "validation_run": VAL_RUN,
        "learning_runs": list(LEARN_RUNS),
        "filter": {
            "type": filter_info["design"]["type"],
            "band_hz": filter_info["design"]["band_hz"],
            "order": filter_info["design"]["order"],
            "group_delay_ms_mean": filter_info["group_delay_ms_mean"]["value"],
        },
        "standardizer": {
            "factor_new": standardizer.factor_new,
            "init_block": standardizer.init_block,
            "eps": standardizer.eps,
        },
        "min_window_end_sample": MIN_WINDOW_END,
        "offline_accuracy_source": COMPARISON_JSON.as_posix(),
    }
    if run_eegnet:
        fixed = inspect.signature(train_eegnet).parameters
        settings["seeds"] = seeds
        settings["eegnet_training"] = {**eegnet_training, **{k: fixed[k].default for k in EEGNET_FIXED_TRAINING}}
        settings["eegnet_validation"] = f"run {VAL_RUN} crops for early stopping; the val model is also the final model"

    summary = {
        "experiment": "realtime_window_sweep",
        "dataset": config.dataset,
        "cache_dir": cache_dir,
        "settings": settings,
        "subjects": per_subject,
        "mean_over_subjects": mean_over_subjects,
        "chosen_windows": chosen,
        "files": {
            "filter_json": "filter.json",
            "curves_csv": "subject_XX/curves.csv",
            "summary_md": "summary.md",
        },
    }
    save_json(summary, out_dir / "summary.json")
    _write_markdown(summary, out_dir / "summary.md")

    print("-" * 70)
    if not args.summary_only:
        print(f"Filter  : {_rel(out_dir / 'filter.json')}")
    print(f"Summary : {_rel(out_dir / 'summary.md')}")
    print(f"JSON    : {_rel(out_dir / 'summary.json')}")
    print("=" * 70)
    print(f"RESULT: OK - {'summary rebuilt from curves' if args.summary_only else 'window-length sweep complete'}.")
    print(
        "Chosen windows: "
        + " | ".join(
            f"{model} {c['window_s']:g} s (val {_num(c['val_imagery_accuracy'])})"
            for model, c in chosen["decoders"].items()
        )
    )
    return 0


def _thr(value: float):
    return None if math.isinf(value) else float(value)


def _thr_text(value: float) -> str:
    return "inf" if math.isinf(value) else f"{value:g}"


def _ratio(correct: int, given: int):
    return correct / given if given else None


def _decoder_files(models_dir: Path, subject: int, model: str, window_s: float) -> dict:
    folder = models_dir / f"subject_{subject:02d}"
    ms = _window_ms(window_s)
    if model == "eegnet":
        path = folder / f"eegnet_w{ms}_seed{LIVE_EEGNET_SEED}.pt"
        return {"val": path, "final": path}
    return {"val": folder / f"{model}_w{ms}_val.joblib", "final": folder / f"{model}_w{ms}_final.joblib"}


def _run_engine(engine, samples: np.ndarray, chunk_size: int) -> list[dict]:
    decisions = []
    for start in range(0, samples.shape[0], chunk_size):
        decisions += engine.push(samples[start : start + chunk_size], start)
    return decisions


def _log_arrays(decisions: list[dict]) -> dict:
    return {
        "counter": np.array([d["counter"] for d in decisions], dtype=np.int64),
        "p": np.array([[d[f"p{i}"] for i in range(N_CLASSES)] for d in decisions], dtype=np.float64),
        "output": np.array([d["output"] for d in decisions], dtype=np.int64),
        "artifact": np.array([d["artifact"] for d in decisions], dtype=bool),
        "eeg_ratio": np.array([d["eeg_ratio"] for d in decisions], dtype=np.float64),
        "eog_ratio": np.array([d["eog_ratio"] for d in decisions], dtype=np.float64),
        "n_bad": np.array([d["n_bad"] for d in decisions], dtype=np.int64),
        "bad_channels": [d["bad_channels"] for d in decisions],
    }


def _check_shared_quality(logs: dict, where: str) -> None:
    """The quality fields must not depend on the decoder."""
    first_model, first = next(iter(logs.items()))
    for model, log in logs.items():
        same = (
            np.array_equal(log["counter"], first["counter"])
            and np.array_equal(log["artifact"], first["artifact"])
            and np.array_equal(log["eeg_ratio"], first["eeg_ratio"], equal_nan=True)
            and np.array_equal(log["eog_ratio"], first["eog_ratio"], equal_nan=True)
            and np.array_equal(log["n_bad"], first["n_bad"])
            and log["bad_channels"] == first["bad_channels"]
        )
        if not same:
            raise RuntimeError(f"{where}: quality fields of {model} differ from {first_model}.")


class _Trials:
    """Which trial each decision belongs to: ``0 < counter + 1 - cue <= imagery`` samples.

    A trial whose imagery starts before the first decision (sample 1000) has
    fewer decisions; every other trial has ``imagery / DECISION_STEP``.
    """

    def __init__(self, counters: np.ndarray, events, imagery: int):
        cues = events["cue_sample"].to_numpy(np.int64)
        ends = counters + 1
        j = np.searchsorted(cues, ends, side="left") - 1
        d = ends - cues[np.maximum(j, 0)]
        inside = (j >= 0) & (d > 0) & (d <= imagery)
        self.trial = np.where(inside, j, -1)
        self.d = np.where(inside, d, 0)
        self.per_trial = imagery // DECISION_STEP
        counts = np.bincount(self.trial[inside], minlength=cues.size)
        covered = (cues >= ends[0] - DECISION_STEP) & (cues + imagery <= ends[-1])
        if not np.all(counts[covered] == self.per_trial) or np.any(counts[~covered] > self.per_trial):
            raise RuntimeError(f"Decisions per trial {sorted(set(counts.tolist()))} (expected {self.per_trial}).")
        self.partial = {str(t): int(counts[t]) for t in np.flatnonzero(counts != self.per_trial)}
        self.n_trials = int(cues.size)
        self.cues = cues
        self.labels_by_trial = events["label"].to_numpy(np.int64)
        self.runs_by_trial = events["run"].to_numpy(np.int64)
        self.labels = np.where(inside, self.labels_by_trial[np.maximum(j, 0)], -2)
        self.position = np.where(inside, (self.d + DECISION_STEP - 1) // DECISION_STEP - 1, -1)
        self.rows = [np.flatnonzero(self.trial == t) for t in range(self.n_trials)]

    def mask(self, trials=None) -> np.ndarray:
        if trials is None:
            return self.trial >= 0
        return np.isin(self.trial, np.asarray(trials, dtype=np.int64))


def _flags(log: dict, m_eeg: float, m_eog: float) -> np.ndarray:
    return (log["eeg_ratio"] > m_eeg) | (log["eog_ratio"] > m_eog)


def _smoothed(p: np.ndarray, skip: np.ndarray, beta: float) -> np.ndarray:
    """Engine outputs recomputed from logged probabilities: skipped decisions give -1 and leave the smoother alone."""
    smoother = Smoother(beta, p.shape[1])
    outputs = np.full(p.shape[0], SKIPPED, dtype=np.int64)
    for i in np.flatnonzero(~skip):
        outputs[i] = smoother.update(p[i])
    return outputs


def _counts(outputs: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> tuple[int, int]:
    given = mask & (outputs != SKIPPED)
    return int(np.count_nonzero(given & (outputs == labels))), int(np.count_nonzero(given))


def _agreement(flags: np.ndarray, trials: _Trials, marks: np.ndarray) -> dict:
    """Trial-level artifact flags (any flagged decision in the trial) against the expert marks."""
    flagged = np.zeros(trials.n_trials, dtype=bool)
    inside = trials.trial >= 0
    np.logical_or.at(flagged, trials.trial[inside], flags[inside])
    marked = np.asarray(marks).astype(bool)
    sens = float(flagged[marked].mean()) if marked.any() else None
    spec = float((~flagged[~marked]).mean()) if (~marked).any() else None
    return {
        "sensitivity": sens,
        "specificity": spec,
        "balanced_accuracy": None if sens is None or spec is None else (sens + spec) / 2.0,
        "n_marked": int(marked.sum()),
        "n_flagged": int(flagged.sum()),
    }


def _switches(outputs: np.ndarray, trials: _Trials) -> float:
    counts = []
    for rows in trials.rows:
        given = outputs[rows][outputs[rows] != SKIPPED]
        counts.append(int(np.count_nonzero(np.diff(given) != 0)))
    return float(np.mean(counts))


def _first_stable(outputs: np.ndarray, trials: _Trials, fs: float) -> dict:
    """Smallest tau from which every given output of the trial is correct (none if the last one is wrong)."""
    taus = []
    for rows, label in zip(trials.rows, trials.labels_by_trial):
        given = rows[outputs[rows] != SKIPPED]
        if given.size == 0 or outputs[given[-1]] != label:
            continue
        wrong = np.flatnonzero(outputs[given] != label)
        first = given[wrong[-1] + 1] if wrong.size else given[0]
        taus.append(trials.d[first] / fs)
    return {"median_tau_s": float(np.median(taus)) if taus else None, "share_trials": len(taus) / trials.n_trials}


def _per_tau(outputs: np.ndarray, trials: _Trials) -> list:
    return [
        _ratio(*_counts(outputs, trials.labels, trials.position == i)) for i in range(trials.per_trial)
    ]


def _decoder_metrics(log: dict, trials: _Trials, beta: float, fs: float) -> dict:
    imagery = trials.mask()
    raw = log["p"].argmax(axis=1)
    smooth_only = _smoothed(log["p"], np.zeros(raw.size, dtype=bool), beta)
    engine = log["output"]
    skipped = engine == SKIPPED
    return {
        "imagery_accuracy": {
            "raw": _ratio(*_counts(raw, trials.labels, imagery)),
            "smoothed": _ratio(*_counts(smooth_only, trials.labels, imagery)),
            "smoothed_skipped": _ratio(*_counts(engine, trials.labels, imagery)),
        },
        "skipped_share": {"all": float(skipped.mean()), "imagery": float(skipped[imagery].mean())},
        "switches_per_trial": {"raw": _switches(raw, trials), "smoothed_skipped": _switches(engine, trials)},
        "first_stable_correct": {
            "raw": _first_stable(raw, trials, fs),
            "smoothed_skipped": _first_stable(engine, trials, fs),
        },
        "accuracy_per_tau": {"raw": _per_tau(raw, trials), "smoothed_skipped": _per_tau(engine, trials)},
    }


def _bad_channel_stats(bad_channels: list[str], channels: list[str], step_s: float) -> dict:
    became, bad_decisions = {}, {}
    previous: set = set()
    for text in bad_channels:
        current = set(text.split(";")) if text else set()
        for ch in current - previous:
            became[ch] = became.get(ch, 0) + 1
        for ch in current:
            bad_decisions[ch] = bad_decisions.get(ch, 0) + 1
        previous = current
    return {
        "became_bad": int(sum(became.values())),
        "bad_time_s": round(sum(bad_decisions.values()) * step_s, 6),
        "per_channel": {
            ch: {"became_bad": became.get(ch, 0), "bad_time_s": round(bad_decisions[ch] * step_s, 6)}
            for ch in channels
            if ch in bad_decisions
        },
    }


def _fault_copy(samples: np.ndarray, channels: list[str], calibration, fs: float) -> np.ndarray:
    x = samples.copy()
    rng = np.random.default_rng(FAULT_SEED)
    for fault in FAULTS:
        c = channels.index(fault["channel"])
        a, b = seconds_to_samples(fault["start_s"], fs), seconds_to_samples(fault["end_s"], fs)
        if fault["kind"] == "hold":
            x[a:b, c] = x[a, c]
        else:
            x[a:b, c] += rng.normal(0.0, fault["noise_std_x_calibration"] * calibration.std_median[c], b - a)
    return x


def _fault_summary(fault: dict, fault_logs: dict, clean_logs: dict, trials: _Trials, imagery: int, fs: float) -> dict:
    a, b = seconds_to_samples(fault["start_s"], fs), seconds_to_samples(fault["end_s"], fs)
    log = next(iter(fault_logs.values()))
    ends = log["counter"] + 1
    bad = np.array([fault["channel"] in text.split(";") for text in log["bad_channels"]])
    hit = np.flatnonzero((ends >= a) & bad)
    back = np.flatnonzero((ends >= b) & ~bad)
    overlapping = np.flatnonzero((trials.cues < b) & (trials.cues + imagery > a))
    mask = trials.mask(overlapping)
    return {
        **fault,
        "bad_after_start_s": float((ends[hit[0]] - a) / fs) if hit.size else None,
        "good_after_end_s": float((ends[back[0]] - b) / fs) if back.size else None,
        "n_trials_overlapping": int(overlapping.size),
        "imagery_accuracy": {
            model: {
                "fault": _ratio(*_counts(fault_logs[model]["output"], trials.labels, mask)),
                "clean": _ratio(*_counts(clean_logs[model]["output"], trials.labels, mask)),
            }
            for model in fault_logs
        },
    }


def _write_decisions(decisions: list[dict], trials: _Trials, fs: float, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(DECISION_COLUMNS)
        for i, d in enumerate(decisions):
            inside = trials.trial[i] >= 0
            writer.writerow(
                [
                    d["counter"],
                    f"{d['time_s']:.1f}",
                    *(f"{d[f'p{c}']:.8g}" for c in range(N_CLASSES)),
                    *(f"{d[f's{c}']:.8g}" for c in range(N_CLASSES)),
                    d["output"],
                    d["artifact"],
                    f"{d['eeg_ratio']:.8g}",
                    f"{d['eog_ratio']:.8g}",
                    d["n_bad"],
                    d["bad_channels"],
                    int(trials.trial[i]),
                    f"{trials.d[i] / fs:.3f}" if inside else "",
                ]
            )


def _mean_tree(items: list):
    """Mean over subjects of matching nested dicts/lists; strings are kept when they agree."""
    first = items[0]
    if isinstance(first, dict):
        return {k: _mean_tree([item[k] for item in items]) for k in first}
    if isinstance(first, list):
        return [_mean_tree([item[i] for item in items]) for i in range(len(first))]
    if first is None or isinstance(first, (int, float)):
        return _mean(items)
    return first if all(item == first for item in items) else None


def _write_stream_markdown(summary: dict, path: Path) -> None:
    s = summary["settings"]
    chosen = s["chosen"]
    models = s["models"]
    subjects = summary["subjects"]
    mean = summary["mean_over_subjects"]
    show_mean = len(subjects) > 1
    grid = [math.inf if v is None else v for v in s["threshold_grid"]]

    def _table(header: list[str]) -> list[str]:
        return ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]

    def _t(value) -> str:
        return "inf" if value is None else f"{value:g}"

    blocks = [(f"{e['subject']:02d}", e) for e in subjects] + ([("mean", mean)] if show_mean else [])
    lines = [
        "# BNCI2014_001 - Offline Stream Run",
        "",
        f"- Subjects: {', '.join(str(v) for v in s['subjects'])} | Models: {', '.join(models)} "
        f"| Window: {s['window_s']:g} s | Chunk size: {s['chunk_size']} samples",
        f"- Decisions every {s['decision_grid']['step_samples']} samples from counter "
        f"{s['decision_grid']['first_counter']}; imagery decisions: 0 < tau <= {s['imagery_s']:g} s "
        f"({s['decisions_per_trial']} per trial; fewer for a trial whose imagery starts before the first decision); "
        "accuracy = correct outputs / outputs given",
        f"- Calibration: whole `{s['sessions']['train']}` recording, shared by all decoders | "
        f"0train choices with the val models (runs {s['learning_runs'][0]}-{s['learning_runs'][-1]}); "
        f"1test with the final models; EEGNet seed {s['eegnet_seed']}",
        f"- Bad channel: ratio outside [{s['quality']['bad_ratio_range'][0]:g}, {s['quality']['bad_ratio_range'][1]:g}] "
        f"for {s['quality']['bad_decisions']} decisions; skipped if flagged or more than "
        f"{s['quality']['max_bad_channels']} channels are bad",
        f"- Chosen: m_eeg = {_t(chosen['m_eeg'])}, m_eog = {_t(chosen['m_eog'])} | beta: "
        + ", ".join(f"{m} {chosen['beta'][m]:g}" for m in models),
        "",
        "## Artifact thresholds (`0train`, trial-level balanced accuracy, mean over subjects)",
        "",
        *_table(["m_eeg \\ m_eog", *(_thr_text(v) for v in grid)]),
    ]
    scores = {(c["m_eeg"], c["m_eog"]): c["balanced_accuracy"] for c in summary["threshold_grid"]["candidates"]}
    for m_eeg in grid:
        cells = [_num(scores[(_thr(m_eeg), _thr(m_eog))]) for m_eog in grid]
        lines.append(f"| {_thr_text(m_eeg)} | " + " | ".join(cells) + " |")

    lines += ["", f"## Smoothing (`0train` run {s['validation_run']}, imagery-period accuracy, mean over subjects)", ""]
    lines += [f"Rule: {summary['beta_grid']['rule']}.", ""]
    lines += _table(["Model", *(f"{b:g}" for b in s["beta_grid"])])
    for model in models:
        cells = [_num(c["imagery_accuracy"]) for c in summary["beta_grid"]["candidates"][model]]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")

    lines += ["", "## `1test` imagery-period accuracy", ""]
    lines += _table(["Subject", "Model", "Raw", "Smoothed", "Smoothed + skipped", "Skipped (all)", "Skipped (imagery)"])
    for label, e in blocks:
        for model in models:
            m = e["decoders"][model]
            acc, skip = m["imagery_accuracy"], m["skipped_share"]
            lines.append(
                f"| {label} | {model} | {_num(acc['raw'])} | {_num(acc['smoothed'])} | {_num(acc['smoothed_skipped'])} "
                f"| {_num(skip['all'])} | {_num(skip['imagery'])} |"
            )

    lines += ["", "## `1test` output switches and first stable correct decision", ""]
    lines += _table(
        ["Subject", "Model", "Switches raw", "Switches smoothed + skipped", "Stable tau raw (s)", "Share raw",
         "Stable tau smoothed + skipped (s)", "Share smoothed + skipped"]
    )
    for label, e in blocks:
        for model in models:
            m = e["decoders"][model]
            sw, st = m["switches_per_trial"], m["first_stable_correct"]
            lines.append(
                f"| {label} | {model} | {_num(sw['raw'])} | {_num(sw['smoothed_skipped'])} "
                f"| {_num(st['raw']['median_tau_s'])} | {_num(st['raw']['share_trials'])} "
                f"| {_num(st['smoothed_skipped']['median_tau_s'])} | {_num(st['smoothed_skipped']['share_trials'])} |"
            )

    lines += ["", "## Artifacts (same for all decoders)", ""]
    lines += _table(
        ["Subject", "Flagged decisions (all)", "Flagged decisions (imagery)", "0train sensitivity", "0train specificity",
         "0train balanced", "1test sensitivity", "1test specificity", "1test balanced"]
    )
    for label, e in blocks:
        a = e["artifacts"]
        tr, te = a["expert_agreement"]["0train"], a["expert_agreement"]["1test"]
        lines.append(
            f"| {label} | {_num(a['flagged_share']['all'])} | {_num(a['flagged_share']['imagery'])} "
            f"| {_num(tr['sensitivity'])} | {_num(tr['specificity'])} | {_num(tr['balanced_accuracy'])} "
            f"| {_num(te['sensitivity'])} | {_num(te['specificity'])} | {_num(te['balanced_accuracy'])} |"
        )

    lines += ["", "## Bad channels on the clean `1test` recording (same for all decoders)", ""]
    lines += _table(["Subject", "Times a channel became bad", "Total bad time (s)", "Channels"])
    for label, e in blocks:
        b = e["bad_channels_clean"]
        channels = ", ".join(b.get("per_channel", {})) if label != "mean" else ""
        became = str(b["became_bad"]) if label != "mean" else _num(b["became_bad"])
        lines.append(f"| {label} | {became} | {_num(b['bad_time_s'])} | {channels} |")

    lines += ["", "## Fault test (`1test` copy; bad-channel times are the same for all decoders)", ""]
    lines += _table(["Subject", "Fault", "Bad after start (s)", "Good after end (s)", "Trials overlapping",
                     *(f"{m} fault" for m in models), *(f"{m} clean" for m in models)])
    for label, e in blocks:
        for f in e["fault"]:
            name = f"{f['channel']} {f['kind']} {f['start_s']:g}-{f['end_s']:g} s"
            acc = f["imagery_accuracy"]
            lines.append(
                f"| {label} | {name} | {_num(f['bad_after_start_s'])} | {_num(f['good_after_end_s'])} "
                f"| {_num(f['n_trials_overlapping'], 1) if label == 'mean' else f['n_trials_overlapping']} | "
                + " | ".join(_num(acc[m]["fault"]) for m in models) + " | "
                + " | ".join(_num(acc[m]["clean"]) for m in models) + " |"
            )
    lines += ["", "Fault accuracy: imagery-period accuracy (smoothing + skipping) of the trials whose imagery overlaps "
              "the fault, on the fault copy and on the clean recording.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_stream(args: argparse.Namespace) -> int:
    import mne

    mne.set_log_level("ERROR")

    from eeg_bci.config import load_config
    from eeg_bci.evaluation import save_json
    from eeg_bci.preprocessing import configure_dataset_cache
    from eeg_bci.realtime.data import IMAGERY_S, load_expert_marks, load_session_stream
    from eeg_bci.realtime.decoders import load_decoder
    from eeg_bci.realtime.engine import DecisionEngine, EngineSettings, load_engine, save_calibration
    from eeg_bci.realtime.quality import (
        BAD_DECISIONS,
        BAD_RATIO_RANGE,
        FIRST_DECISION,
        QUALITY_BAND_HZ,
        STD_SAMPLES,
        calibrate,
        quality_stream,
    )

    config = load_config(args.config)
    models = [m for m in SWEEP_MODELS if m in args.models]
    subjects = list(dict.fromkeys(int(s) for s in args.subjects))
    if args.chunk_size <= 0:
        raise ValueError(f"--chunk-size must be positive, got {args.chunk_size}.")
    sweep_summary = Path(args.sweep_dir) / "summary.json"
    chosen_windows = json.loads(sweep_summary.read_text(encoding="utf-8"))["chosen_windows"]["decoders"]
    windows = {m: round(float(chosen_windows[m]["window_s"]), 6) for m in models}
    if len(set(windows.values())) != 1:
        raise ValueError(f"The decoders must share one window length (calibration and flags are shared): {windows}.")
    window_s = windows[models[0]]
    fs = float(config.sfreq)
    n = seconds_to_samples(window_s, fs)
    imagery = seconds_to_samples(IMAGERY_S, fs)
    step_s = DECISION_STEP / fs
    out_dir = Path(args.output_dir)
    models_dir = Path(args.models_dir)
    files = {s: {m: _decoder_files(models_dir, s, m, window_s) for m in models} for s in subjects}
    missing = [_rel(p) for per in files.values() for f in per.values() for p in f.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing models: {sorted(set(missing))}.")
    cache_dir = _rel(configure_dataset_cache(args.data_dir))

    def _device(model: str) -> dict:
        return {"device": "cpu"} if model == "eegnet" else {}

    def _load(subject: int, session: str):
        record = load_session_stream(subject, session, config)
        if record.fs != fs:
            raise RuntimeError(f"Subject {subject} {session}: fs={record.fs} (protocol {fs}).")
        return record

    print("=" * 70)
    print("BNCI2014_001 - offline stream run")
    print("=" * 70)
    print(f"Subjects      : {subjects}")
    print(f"Models        : {models} | window {window_s:g} s ({n} samples) from {_rel(sweep_summary)}")
    print(f"Chunk size    : {args.chunk_size} samples | EEGNet seed {LIVE_EEGNET_SEED}")
    print(f"Thresholds    : {[_thr_text(v) for v in THRESHOLD_GRID]} | beta {list(BETA_GRID)}")
    print(f"Cache dir     : {cache_dir}")
    print(f"Output        : {_rel(out_dir)} | models: {_rel(models_dir)}")
    print("-" * 70)

    # 0train runs with the val models, no artifact skipping and no smoothing.
    grid_runs = {}
    eeg_channels = eog_channels = None
    for subject in subjects:
        train = _load(subject, config.train_session)
        eeg_channels, eog_channels = list(train.eeg_channels), list(train.eog_channels)
        calibration = calibrate(quality_stream(train.eeg, train.eog, fs), len(eeg_channels), n)
        samples = np.hstack([train.eeg, train.eog])
        settings = EngineSettings(eeg_channels, eog_channels, beta=1.0, fs=fs)
        logs = {}
        for model in models:
            decoder = load_decoder(files[subject][model]["val"], **_device(model))
            logs[model] = _log_arrays(_run_engine(DecisionEngine(decoder, calibration, settings), samples, args.chunk_size))
            print(f"[subject {subject}] {model:<13} 0train grid run: {logs[model]['counter'].size} decisions", flush=True)
        _check_shared_quality(logs, f"subject {subject} 0train")
        grid_runs[subject] = {
            "calibration": calibration,
            "logs": logs,
            "trials": _Trials(logs[models[0]]["counter"], train.events, imagery),
            "marks": load_expert_marks(subject, config.train_session),
        }
        del train, samples

    threshold_candidates = []
    for m_eeg in THRESHOLD_GRID:
        for m_eog in THRESHOLD_GRID:
            per_subject = [
                _agreement(_flags(g["logs"][models[0]], m_eeg, m_eog), g["trials"], g["marks"])
                for g in grid_runs.values()
            ]
            threshold_candidates.append(
                (m_eeg, m_eog, {
                    "m_eeg": _thr(m_eeg),
                    "m_eog": _thr(m_eog),
                    "balanced_accuracy": _mean(a["balanced_accuracy"] for a in per_subject),
                    "sensitivity": _mean(a["sensitivity"] for a in per_subject),
                    "specificity": _mean(a["specificity"] for a in per_subject),
                    "per_subject_balanced_accuracy": [a["balanced_accuracy"] for a in per_subject],
                })
            )
    best = max(c[2]["balanced_accuracy"] for c in threshold_candidates if c[2]["balanced_accuracy"] is not None)
    m_eeg, m_eog, _ = max(
        (c for c in threshold_candidates
         if c[2]["balanced_accuracy"] is not None and best - c[2]["balanced_accuracy"] <= FLOAT_EPS),
        key=lambda c: (c[0], c[1]),
    )

    beta_candidates, betas, grid_counts = {}, {}, {}
    for model in models:
        rows = []
        for beta in BETA_GRID:
            counts = {}
            for subject, g in grid_runs.items():
                log, trials = g["logs"][model], g["trials"]
                skip = _flags(log, m_eeg, m_eog) | (log["n_bad"] > MAX_BAD_CHANNELS)
                val_trials = np.flatnonzero(trials.runs_by_trial == VAL_RUN)
                counts[subject] = _counts(_smoothed(log["p"], skip, beta), trials.labels, trials.mask(val_trials))
            rows.append((beta, counts))
        per_beta = [_mean(_ratio(*c) for c in counts.values()) for _, counts in rows]
        top = max(v for v in per_beta if v is not None)
        chosen = min(
            (i for i, v in enumerate(per_beta) if v is not None and top - v <= BETA_TOL + FLOAT_EPS),
            key=lambda i: rows[i][0],
        )
        betas[model] = rows[chosen][0]
        grid_counts[model] = rows[chosen][1]
        beta_candidates[model] = [
            {
                "beta": beta,
                "imagery_accuracy": value,
                "per_subject": [_ratio(*counts[s]) for s in subjects],
            }
            for (beta, counts), value in zip(rows, per_beta)
        ]
    print(f"Chosen        : m_eeg {_thr_text(m_eeg)}, m_eog {_thr_text(m_eog)} | beta {betas}", flush=True)
    print("-" * 70)

    per_subject = []
    for subject in subjects:
        g = grid_runs[subject]
        calibration = g["calibration"]
        train = _load(subject, config.train_session)
        train_samples = np.hstack([train.eeg, train.eog])
        for model in models:
            settings = EngineSettings(eeg_channels, eog_channels, m_eeg=m_eeg, m_eog=m_eog, beta=betas[model], fs=fs)
            decoder = load_decoder(files[subject][model]["val"], **_device(model))
            log = _log_arrays(_run_engine(DecisionEngine(decoder, calibration, settings), train_samples, args.chunk_size))
            trials = g["trials"]
            val_trials = np.flatnonzero(trials.runs_by_trial == VAL_RUN)
            engine_counts = _counts(log["output"], trials.labels, trials.mask(val_trials))
            grid_c, grid_g = grid_counts[model][subject]
            print(
                f"[subject {subject}] {model:<13} 0train run {VAL_RUN}, chosen settings: engine "
                f"{engine_counts[0]}/{engine_counts[1]} | grid {grid_c}/{grid_g}",
                flush=True,
            )
        del train, train_samples

        test = _load(subject, config.test_session)
        test_samples = np.hstack([test.eeg, test.eog])
        fault_samples = _fault_copy(test_samples, eeg_channels + eog_channels, calibration, fs)
        subject_dir = out_dir / f"subject_{subject:02d}"
        test_logs, fault_logs, decoders = {}, {}, {}
        trials = None
        for model in models:
            settings = EngineSettings(eeg_channels, eog_channels, m_eeg=m_eeg, m_eog=m_eog, beta=betas[model], fs=fs)
            calibration_path = save_calibration(
                subject_dir / model / "calibration.json", calibration, settings, model, files[subject][model]["final"]
            )
            decisions = _run_engine(load_engine(calibration_path), test_samples, args.chunk_size)
            test_logs[model] = _log_arrays(decisions)
            if trials is None:
                trials = _Trials(test_logs[model]["counter"], test.events, imagery)
            _write_decisions(decisions, trials, fs, subject_dir / model / "decisions_1test.csv")
            del decisions
            fault_logs[model] = _log_arrays(_run_engine(load_engine(calibration_path), fault_samples, args.chunk_size))
            decoders[model] = _decoder_metrics(test_logs[model], trials, betas[model], fs)
            acc = decoders[model]["imagery_accuracy"]
            skip = decoders[model]["skipped_share"]
            print(
                f"[subject {subject}] {model:<13} 1test: raw {_num(acc['raw'])} | smoothed + skipped "
                f"{_num(acc['smoothed_skipped'])} | skipped all {_num(skip['all'])}, imagery {_num(skip['imagery'])}",
                flush=True,
            )
        _check_shared_quality(test_logs, f"subject {subject} 1test")
        _check_shared_quality(fault_logs, f"subject {subject} fault copy")

        clean = test_logs[models[0]]
        test_marks = load_expert_marks(subject, config.test_session)
        per_subject.append(
            {
                "subject": subject,
                "partial_trials": {"0train": g["trials"].partial, "1test": trials.partial},
                "decoders": decoders,
                "artifacts": {
                    "flagged_share": {
                        "all": float(clean["artifact"].mean()),
                        "imagery": float(clean["artifact"][trials.mask()].mean()),
                    },
                    "expert_agreement": {
                        "0train": _agreement(_flags(g["logs"][models[0]], m_eeg, m_eog), g["trials"], g["marks"]),
                        "1test": _agreement(clean["artifact"], trials, test_marks),
                    },
                },
                "bad_channels_clean": _bad_channel_stats(clean["bad_channels"], eeg_channels, step_s),
                "fault": [_fault_summary(f, fault_logs, test_logs, trials, imagery, fs) for f in FAULTS],
            }
        )
        del test, test_samples, fault_samples, test_logs, fault_logs

    averaged = [{k: v for k, v in e.items() if k not in ("subject", "partial_trials")} for e in per_subject]
    for e in averaged:
        e["bad_channels_clean"] = {k: v for k, v in e["bad_channels_clean"].items() if k != "per_channel"}
    mean_over_subjects = {"n_subjects": len(per_subject), **_mean_tree(averaged)}

    tau_bins = [round((i + 1) * DECISION_STEP / fs, 6) for i in range(imagery // DECISION_STEP)]
    summary = {
        "experiment": "realtime_offline_stream",
        "dataset": config.dataset,
        "cache_dir": cache_dir,
        "settings": {
            "subjects": subjects,
            "models": models,
            "window_s": window_s,
            "window_samples": n,
            "window_source": _rel(sweep_summary),
            "model_files": {m: {k: p.name for k, p in files[subjects[0]][m].items()} for m in models},
            "models_dir": _rel(models_dir),
            "eegnet_seed": LIVE_EEGNET_SEED,
            "chunk_size": args.chunk_size,
            "fs": fs,
            "sessions": {"train": config.train_session, "test": config.test_session},
            "validation_run": VAL_RUN,
            "learning_runs": list(LEARN_RUNS),
            "calibration": f"whole {config.train_session} recording at the decision grid; shared by all decoders",
            "decision_grid": {"first_counter": FIRST_DECISION, "step_samples": DECISION_STEP},
            "imagery_s": IMAGERY_S,
            "decisions_per_trial": imagery // DECISION_STEP,
            "accuracy_per_tau_bins_s": tau_bins,
            "quality": {
                "band_hz": list(QUALITY_BAND_HZ),
                "std_samples": STD_SAMPLES,
                "bad_ratio_range": list(BAD_RATIO_RANGE),
                "bad_decisions": BAD_DECISIONS,
                "max_bad_channels": MAX_BAD_CHANNELS,
            },
            "threshold_grid": [_thr(v) for v in THRESHOLD_GRID],
            "beta_grid": list(BETA_GRID),
            "chosen": {"m_eeg": _thr(m_eeg), "m_eog": _thr(m_eog), "beta": betas},
            "faults": list(FAULTS),
            "fault_seed": FAULT_SEED,
        },
        "threshold_grid": {"rule": THRESHOLD_RULE, "candidates": [c[2] for c in threshold_candidates]},
        "beta_grid": {"rule": BETA_RULE, "tolerance": BETA_TOL, "candidates": beta_candidates},
        "subjects": per_subject,
        "mean_over_subjects": mean_over_subjects,
        "files": {
            "calibration": "subject_XX/<model>/calibration.json",
            "decisions": "subject_XX/<model>/decisions_1test.csv",
            "summary_md": "summary.md",
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(summary, out_dir / "summary.json")
    _write_stream_markdown(summary, out_dir / "summary.md")

    print("-" * 70)
    print(f"Summary : {_rel(out_dir / 'summary.md')}")
    print(f"JSON    : {_rel(out_dir / 'summary.json')}")
    print("=" * 70)
    print("RESULT: OK - offline stream run complete.")
    print(
        f"Chosen: m_eeg {_thr_text(m_eeg)} | m_eog {_thr_text(m_eog)} | beta "
        + ", ".join(f"{m} {betas[m]:g}" for m in models)
    )
    return 0


def main() -> int:
    args = parse_args()
    if args.command == "sweep":
        return run_sweep(args)
    if args.command == "stream":
        return run_stream(args)
    raise ValueError(f"Unknown command {args.command!r}.")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        print("\n=== SIMULATE REALTIME ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
