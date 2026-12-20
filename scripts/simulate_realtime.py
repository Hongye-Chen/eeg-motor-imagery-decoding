"""Real-time decoding simulation on BNCI2014_001.

sweep: train each decoder on 0train crops of several window lengths, then score
it at every decision time on the last 0train run (val) and on 1test (test).
EEGNet is trained once per seed and uses the last 0train run for early stopping.
With --summary-only, summary.json and summary.md are rebuilt from the existing
curves without training.
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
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
    training_crops,
)
from eeg_bci.realtime.decoders import EEGNET_FIXED_TRAINING, EEGNET_TRAINING_DEFAULTS  # noqa: E402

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


def main() -> int:
    args = parse_args()
    if args.command == "sweep":
        return run_sweep(args)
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
