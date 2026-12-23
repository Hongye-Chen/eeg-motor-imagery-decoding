"""Summarize the live runs: timing, accuracy and kappa per decoder.

Reads what scripts/stream_recording.py and scripts/run_realtime.py logged in
--live-dir, plus the window sweep's filter.json and summary.json, and writes
summary.json and summary.md into --live-dir.

    python scripts/summarize_realtime.py --live-dir results/realtime/live
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from eeg_bci.preprocessing import configure_dataset_cache
from eeg_bci.realtime.data import LABEL_MAP, load_session_stream

MODELS = ("csp_lda", "tangent_space", "eegnet")
FS = 250.0
DECISION_STEP = 25
INTERVAL_MS = 100.0
IMAGERY_SAMPLES = 1000
N_K = IMAGERY_SAMPLES // DECISION_STEP
N_CLASSES = len(LABEL_MAP)
SKIPPED = -1
LIVE_EEGNET_SEED = 42

STEPS = ("filter_ms", "quality_ms", "decode_ms", "smooth_ms")
MEASURES = ("latency_ms", "delivery_ms", "processing_ms", *STEPS)
MEASURE_NAMES = {
    "latency_ms": "end-to-end latency",
    "delivery_ms": "delivery delay",
    "processing_ms": "processing",
    "filter_ms": "filter step",
    "quality_ms": "quality step",
    "decode_ms": "decode step",
    "smooth_ms": "smooth step",
}
STAT_NAMES = {"mean": "Mean", "sd": "SD", "median": "Median", "p1": "P1", "p95": "P95", "p99": "P99", "max": "Max"}
TIMING_KEYS = ("median", "p95", "p99", "max")
INTERVAL_KEYS = ("mean", "sd", "p1", "p99", "max")
PACING_KEYS = ("median", "p99", "max")
MARKER_KEYS = ("median", "p95", "max")
HEADROOM_KEYS = ("median", "max")
ACCURACY_KEYS = ("offline", "causal_4s", "live_raw", "live_output", "skipped_imagery", "skipped_all")
OVER_TIME_FIELDS = ("tau_mean_s", "raw", "smoothed", "live", "kappa_raw", "kappa_smoothed")
DECISION_COLUMNS = (
    "counter", "p0", "p1", "p2", "p3", "s0", "s1", "s2", "s3", "output",
    "t_sample_s", "t_arrival_s", "t_output_s", *STEPS,
)


def _rel(path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def _float(value) -> float | None:
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _stats(values, keys) -> dict:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return dict.fromkeys(keys)
    named = {
        "mean": lambda: x.mean(),
        "sd": lambda: x.std(ddof=1) if x.size > 1 else math.nan,
        "median": lambda: np.median(x),
        "max": lambda: x.max(),
    }
    return {key: _float(named[key]() if key in named else np.percentile(x, float(key[1:]))) for key in keys}


def _mean_sd(values) -> tuple[float | None, float | None]:
    x = [v for v in values if v is not None]
    if not x:
        return None, None
    return _float(np.mean(x)), (_float(np.std(x, ddof=1)) if len(x) > 1 else None)


def _kappa(y, pred) -> float | None:
    if len(y) < 2:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _float(cohen_kappa_score(y, pred, labels=list(range(N_CLASSES))))


def _events(subject: int, session: str) -> pd.DataFrame:
    events = load_session_stream(subject, session).events
    if not np.all(np.diff(events["cue_sample"].to_numpy()) > 0):
        raise RuntimeError(f"Subject {subject} {session}: cue samples are not increasing.")
    return events


def _marker_offsets(markers: pd.DataFrame, pulls: pd.DataFrame, events: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """|t_marker_s - LSL time of the cue sample| in ms, one per cue marker."""
    names = {int(code): str(name) for name, code in LABEL_MAP.items()}
    cue_of = dict(zip(events["trial"].astype(int), events["cue_sample"].astype(int)))
    label_of = dict(zip(events["trial"].astype(int), events["label"].astype(int)))
    first = pulls["first_counter"].to_numpy(np.int64)
    n_samples = pulls["n_samples"].to_numpy(np.int64)
    t_first = pulls["t_first_sample_s"].to_numpy(np.float64)
    offsets, wrong_class, not_received = [], 0, 0
    for text, t_marker in zip(markers["marker"], markers["t_marker_s"]):
        kind, trial, name = str(text).split(":")
        if kind != "cue":
            continue
        trial = int(trial)
        wrong_class += names[label_of[trial]] != name
        cue = cue_of[trial]
        i = int(np.searchsorted(first, cue, side="right")) - 1
        if i < 0 or cue >= first[i] + n_samples[i]:
            not_received += 1
            continue
        offsets.append((float(t_marker) - (t_first[i] + (cue - first[i]) / FS)) * 1000.0)
    notes = {"class_mismatches": int(wrong_class), "cue_sample_not_received": not_received}
    return np.abs(np.asarray(offsets, dtype=np.float64)), notes


def _imagery(dec: pd.DataFrame, events: pd.DataFrame) -> dict:
    counter = dec["counter"].to_numpy(np.int64)
    cues = events["cue_sample"].to_numpy(np.int64)
    idx = np.searchsorted(cues, counter + 1, side="left") - 1
    d = counter + 1 - cues[np.maximum(idx, 0)]
    keep = (idx >= 0) & (d >= 1) & (d <= IMAGERY_SAMPLES)
    p = dec[[f"p{c}" for c in range(N_CLASSES)]].to_numpy()
    s = dec[[f"s{c}" for c in range(N_CLASSES)]].to_numpy()
    return {
        "label": events["label"].to_numpy(np.int64)[idx[keep]],
        "k": (d[keep] + DECISION_STEP - 1) // DECISION_STEP,
        "tau": d[keep] / FS,
        "raw": p.argmax(axis=1)[keep],
        "smoothed": s.argmax(axis=1)[keep],
        "output": dec["output"].to_numpy(np.int64)[keep],
    }


def _share(mask: np.ndarray) -> float | None:
    return _float(np.mean(mask)) if mask.size else None


def _given_accuracy(output: np.ndarray, label: np.ndarray) -> float | None:
    given = output != SKIPPED
    return _float(np.mean(output[given] == label[given])) if given.any() else None


def _over_time(im: dict) -> list[dict]:
    rows = []
    for k in range(1, N_K + 1):
        sel = im["k"] == k
        y = im["label"][sel]
        row = {"k": k, "n": int(sel.sum()), "tau_mean_s": _float(im["tau"][sel].mean()) if sel.any() else None}
        for name in ("raw", "smoothed"):
            row[name] = _share(im[name][sel] == y)
        row["live"] = _given_accuracy(im["output"][sel], y)
        for name in ("raw", "smoothed"):
            row[f"kappa_{name}"] = _kappa(y, im[name][sel])
        rows.append(row)
    return rows


def _max_kappa(rows: list[dict], name: str) -> dict:
    scored = [row for row in rows if row[f"kappa_{name}"] is not None]
    if not scored:
        return {"value": None, "k": None, "tau_s": None}
    best = max(scored, key=lambda row: row[f"kappa_{name}"])
    return {"value": best[f"kappa_{name}"], "k": best["k"], "tau_s": best["tau_mean_s"]}


def _run(run_dir: Path, events: pd.DataFrame, sweep_record: dict) -> tuple[dict, dict]:
    """One live run's numbers, and the per-decision arrays that get pooled over subjects."""
    info = json.loads((run_dir / "stream_info.json").read_text(encoding="utf-8"))
    dec = pd.read_csv(run_dir / "decisions.csv", usecols=list(DECISION_COLUMNS))
    pulls = pd.read_csv(run_dir / "pulls.csv")
    markers = pd.read_csv(run_dir / "markers.csv")

    timing = {
        "latency_ms": (dec["t_output_s"] - dec["t_arrival_s"]).to_numpy() * 1000.0,
        "delivery_ms": (dec["t_arrival_s"] - dec["t_sample_s"]).to_numpy() * 1000.0,
        "processing_ms": dec[list(STEPS)].sum(axis=1).to_numpy(),
        **{step: dec[step].to_numpy() for step in STEPS},
    }
    intervals = np.diff(dec["t_output_s"].to_numpy()) * 1000.0
    headroom = timing["processing_ms"] / INTERVAL_MS
    marker_ms, marker_notes = _marker_offsets(markers, pulls, events)
    im = _imagery(dec, events)
    over_time = _over_time(im)

    summary = {
        "samples_expected": info["samples_expected"],
        "samples_received": info["samples_received"],
        "dropped_samples": int(sum(gap["length"] for gap in info["gaps"])),
        "n_decisions": int(len(dec)),
        "n_imagery_decisions": int(len(im["label"])),
        "match": bool(info["match"]["match"]),
        "max_abs_prob_diff": info["match"]["max_abs_prob_diff"],
        "timing_ms": {m: _stats(timing[m], TIMING_KEYS) for m in MEASURES},
        "decision_interval_ms": _stats(intervals, INTERVAL_KEYS),
        "headroom": _stats(headroom, HEADROOM_KEYS),
        "marker_alignment_ms": {"n_cues": int(marker_ms.size), **_stats(marker_ms, MARKER_KEYS), **marker_notes},
        "accuracy": {
            "offline": _float(sweep_record.get("offline_test_accuracy")),
            "causal_4s": _float(sweep_record.get("causal_4s_test_accuracy")),
            "live_raw": _share(im["raw"] == im["label"]),
            "live_output": _given_accuracy(im["output"], im["label"]),
            "skipped_imagery": _share(im["output"] == SKIPPED),
            "skipped_all": _share(dec["output"].to_numpy(np.int64) == SKIPPED),
        },
        "kappa_max": {name: _max_kappa(over_time, name) for name in ("raw", "smoothed")},
        "over_time": over_time,
    }
    arrays = {**timing, "intervals": intervals, "headroom": headroom, "markers": marker_ms}
    return summary, arrays


def _pool(entry: dict, arrays: list[dict], window_s: float, gd_mean: float, gd_10: float) -> None:
    per_subject = list(entry["subjects"].values())
    pooled = {key: np.concatenate([a[key] for a in arrays]) for key in (*MEASURES, "intervals", "headroom", "markers")}
    entry["pooled"] = {
        "n_runs": len(per_subject),
        "runs_matched": sum(r["match"] for r in per_subject),
        "n_decisions": sum(r["n_decisions"] for r in per_subject),
        "dropped_samples": sum(r["dropped_samples"] for r in per_subject),
        "timing_ms": {m: _stats(pooled[m], TIMING_KEYS) for m in MEASURES},
        "decision_interval_ms": _stats(pooled["intervals"], INTERVAL_KEYS),
        "headroom": _stats(pooled["headroom"], HEADROOM_KEYS),
        "marker_alignment_ms": {"n_cues": int(pooled["markers"].size), **_stats(pooled["markers"], MARKER_KEYS)},
    }
    accuracy = {key: _mean_sd(r["accuracy"][key] for r in per_subject) for key in ACCURACY_KEYS}
    entry["accuracy_over_subjects"] = {
        "mean": {key: v[0] for key, v in accuracy.items()},
        "sd": {key: v[1] for key, v in accuracy.items()},
    }
    entry["kappa_max_mean_over_subjects"] = {
        name: _mean_sd(r["kappa_max"][name]["value"] for r in per_subject)[0] for name in ("raw", "smoothed")
    }
    entry["over_time_mean_over_subjects"] = [
        {"k": k + 1, **{f: _mean_sd(r["over_time"][k][f] for r in per_subject)[0] for f in OVER_TIME_FIELDS}}
        for k in range(N_K)
    ]
    window_ms = window_s * 1000.0
    latency = entry["pooled"]["timing_ms"]["latency_ms"]
    entry["delay_ms"] = {
        "window": window_ms,
        "group_delay_mean_8_32hz": gd_mean,
        "group_delay_10hz": gd_10,
        "window_plus_mean_group_delay": window_ms + gd_mean,
        "window_plus_10hz_group_delay": window_ms + gd_10,
        "latency_median": latency["median"],
        "latency_p99": latency["p99"],
    }


def _num(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _table(header: list[str]) -> list[str]:
    header = [STAT_NAMES.get(name, name) for name in header]
    return ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]


def _subject_rows(dec: dict, field: str, keys, digits: int = 3, count: str | None = None) -> list[str]:
    """One row per decoder and subject, then the decoder's pooled row."""
    lines = []
    for m, entry in dec.items():
        for subject, r in [*entry["subjects"].items(), ("pooled", entry["pooled"])]:
            t = r[field]
            cells = ([str(t[count])] if count else []) + [_num(t[k], digits) for k in keys]
            lines.append(f"| {m} | {subject} | " + " | ".join(cells) + " |")
    return lines


def _write_markdown(summary: dict, path: Path) -> None:
    s = summary["settings"]
    dec = summary["decoders"]
    interval = f"{s['decision_interval_ms']:g}"
    lines = [
        "# BNCI2014_001 - live runs",
        "",
        f"- Live runs: `{summary['live_dir']}` | sweep: `{summary['sweep_dir']}`",
        f"- Runs: {len(summary['runs'])} | subjects {s['subjects']} | {s['fs']:g} Hz | one decision every {interval} ms",
        f"- Imagery decisions: {s['imagery']}; decision k of a trial: {s['k']}",
        f"- eegnet: {s['eegnet']}",
        f"- Statistics: {s['statistics']}",
        "",
        "## Runs",
        "",
        *_table(["Subject", "Model", "Samples received", "Samples expected", "Dropped samples", "Decisions", "Match",
                 "Max prob diff"]),
    ]
    for r in summary["runs"]:
        diff = r["max_abs_prob_diff"]
        lines.append(
            f"| {r['subject']} | {r['model']} | {r['samples_received']} | {r['samples_expected']} | "
            f"{r['dropped_samples']} | {r['n_decisions']} | {str(r['match']).lower()} | "
            f"{'n/a' if diff is None else f'{diff:.3g}'} |"
        )
    lines += ["", *_table(["Model", "Runs", "Matched", "Decisions", "Dropped samples"])]
    for m, entry in dec.items():
        p = entry["pooled"]
        lines.append(f"| {m} | {p['n_runs']} | {p['runs_matched']} | {p['n_decisions']} | {p['dropped_samples']} |")

    lines += ["", "## Timing per decision (ms, pooled over subjects)", "", *_table(["Model", "Measure", *TIMING_KEYS])]
    for m, entry in dec.items():
        for key in MEASURES:
            t = entry["pooled"]["timing_ms"][key]
            lines.append(f"| {m} | {MEASURE_NAMES[key]} | " + " | ".join(_num(t[k]) for k in TIMING_KEYS) + " |")

    lines += ["", "## Timing per decision and subject (ms)", "", *_table(["Model", "Measure", "Subject", *TIMING_KEYS])]
    for m, entry in dec.items():
        for key in MEASURES:
            for subject, r in entry["subjects"].items():
                t = r["timing_ms"][key]
                cells = " | ".join(_num(t[k]) for k in TIMING_KEYS)
                lines.append(f"| {m} | {MEASURE_NAMES[key]} | {subject} | {cells} |")

    lines += ["", f"## Decision interval (ms, nominal {interval})", "", *_table(["Model", "Subject", *INTERVAL_KEYS])]
    lines += _subject_rows(dec, "decision_interval_ms", INTERVAL_KEYS)

    pacing = summary["sender_pacing_ms"]
    lines += ["", "## Sender pacing (pushed_s - due_s, ms)", "", *_table(["Subject", "Chunks", *PACING_KEYS])]
    for subject, t in [*pacing["subjects"].items(), ("pooled", pacing["pooled"])]:
        lines.append(f"| {subject} | {t['n_chunks']} | " + " | ".join(_num(t[k]) for k in PACING_KEYS) + " |")

    lines += [
        "",
        "## Marker alignment (|t_marker_s - LSL time of the cue sample|, ms)",
        "",
        *_table(["Model", "Subject", "Cues", *MARKER_KEYS]),
        *_subject_rows(dec, "marker_alignment_ms", MARKER_KEYS, count="n_cues"),
    ]

    lines += [
        "",
        "## Delay (ms)",
        "",
        *_table(["Model", "Window", "Group delay, mean 8-32 Hz", "Group delay, 10 Hz", "Window + mean group delay",
                 "Window + 10 Hz group delay", "Latency median", "Latency P99"]),
    ]
    for m, entry in dec.items():
        d = entry["delay_ms"]
        lines.append(
            f"| {m} | {_num(d['window'], 0)} | {_num(d['group_delay_mean_8_32hz'], 1)} | "
            f"{_num(d['group_delay_10hz'], 1)} | {_num(d['window_plus_mean_group_delay'], 1)} | "
            f"{_num(d['window_plus_10hz_group_delay'], 1)} | {_num(d['latency_median'])} | {_num(d['latency_p99'])} |"
        )

    lines += [
        "",
        "## Accuracy (`1test`; live columns over imagery decisions)",
        "",
        *_table(["Model", "Subject", "Offline", "Causal 4 s", "Live raw", "Live output", "Skipped (imagery)",
                 "Skipped (all)", "Match"]),
    ]
    for m, entry in dec.items():
        for subject, r in entry["subjects"].items():
            cells = " | ".join(_num(r["accuracy"][k]) for k in ACCURACY_KEYS)
            lines.append(f"| {m} | {subject} | {cells} | {str(r['match']).lower()} |")
        p = entry["pooled"]
        for stat, match in (("mean", f"{p['runs_matched']}/{p['n_runs']}"), ("sd", "")):
            cells = " | ".join(_num(entry["accuracy_over_subjects"][stat][k]) for k in ACCURACY_KEYS)
            lines.append(f"| {m} | {stat} | {cells} | {match} |")

    lines += [
        "",
        "## Kappa (maximum over decision k)",
        "",
        *_table(["Model", "Subject", "Raw kappa", "Raw tau (s)", "Smoothed kappa", "Smoothed tau (s)"]),
    ]
    for m, entry in dec.items():
        for subject, r in entry["subjects"].items():
            raw, smoothed = r["kappa_max"]["raw"], r["kappa_max"]["smoothed"]
            lines.append(
                f"| {m} | {subject} | {_num(raw['value'])} | {_num(raw['tau_s'], 2)} | "
                f"{_num(smoothed['value'])} | {_num(smoothed['tau_s'], 2)} |"
            )
        mean = entry["kappa_max_mean_over_subjects"]
        lines.append(f"| {m} | mean of maxima | {_num(mean['raw'])} | | {_num(mean['smoothed'])} | |")

    lines += [
        "",
        f"## Headroom (processing time / {interval} ms)",
        "",
        *_table(["Model", "Subject", *HEADROOM_KEYS]),
        *_subject_rows(dec, "headroom", HEADROOM_KEYS, digits=4),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _console(label: str, model: str, r: dict, accuracy: dict, kappa, extra: str) -> None:
    t = r["timing_ms"]
    print(
        f"{label:<12}{model:<14}{r['n_decisions']} decisions | latency median {_num(t['latency_ms']['median'])}, "
        f"p99 {_num(t['latency_ms']['p99'])}, max {_num(t['latency_ms']['max'])} ms | delivery median "
        f"{_num(t['delivery_ms']['median'])} ms | processing p99 {_num(t['processing_ms']['p99'])} ms | "
        f"interval sd {_num(r['decision_interval_ms']['sd'])} ms | dropped {r['dropped_samples']} | raw "
        f"{_num(accuracy['live_raw'])} | output {_num(accuracy['live_output'])} | skipped "
        f"{_num(accuracy['skipped_imagery'])} | max raw kappa {_num(kappa)} | {extra}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live-dir", default="results/realtime/live")
    parser.add_argument("--sweep-dir", default="results/realtime/window_sweep")
    args = parser.parse_args()

    live_dir, sweep_dir = Path(args.live_dir), Path(args.sweep_dir)
    filt = json.loads((sweep_dir / "filter.json").read_text(encoding="utf-8"))
    sweep = json.loads((sweep_dir / "summary.json").read_text(encoding="utf-8"))
    sweep_by_subject = {int(e["subject"]): e["models"] for e in sweep["subjects"]}
    windows = {m: float(d["window_s"]) for m, d in sweep["chosen_windows"]["decoders"].items()}
    gd_mean = float(filt["group_delay_ms_mean"]["value"])
    gd_10 = float(filt["group_delay_ms_at_hz"]["10"])

    runs = [
        (int(subject_dir.name.split("_")[1]), model, subject_dir / model)
        for subject_dir in sorted(live_dir.glob("subject_*"))
        for model in MODELS
        if (subject_dir / model / "stream_info.json").is_file()
    ]
    if not runs:
        raise SystemExit(f"No subject_XX/<model>/stream_info.json in {_rel(live_dir)}.")
    subjects = sorted({subject for subject, _, _ in runs})

    configure_dataset_cache("data")
    decoders = {m: {"subjects": {}} for m in MODELS if any(model == m for _, model, _ in runs)}
    arrays = {m: [] for m in decoders}
    run_rows = []
    for subject in subjects:
        subject_runs = [(model, path) for s, model, path in runs if s == subject]
        sessions = {json.loads((p / "stream_info.json").read_text(encoding="utf-8"))["session"] for _, p in subject_runs}
        if len(sessions) != 1:
            raise RuntimeError(f"Subject {subject}: runs from sessions {sorted(sessions)}.")
        events = _events(subject, sessions.pop())
        for model, path in subject_runs:
            r, run_arrays = _run(path, events, sweep_by_subject.get(subject, {}).get(model, {}))
            decoders[model]["subjects"][str(subject)] = r
            arrays[model].append(run_arrays)
            keys = ("samples_received", "samples_expected", "dropped_samples", "n_decisions", "match", "max_abs_prob_diff")
            run_rows.append({"subject": subject, "model": model, **{k: r[k] for k in keys}})
            _console(f"[subject {subject}]", model, r, r["accuracy"], r["kappa_max"]["raw"]["value"],
                     f"match {str(r['match']).lower()}")

    for model, entry in decoders.items():
        _pool(entry, arrays[model], windows[model], gd_mean, gd_10)
        p = entry["pooled"]
        _console("[pooled]", model, p, entry["accuracy_over_subjects"]["mean"],
                 entry["kappa_max_mean_over_subjects"]["raw"], f"matched {p['runs_matched']}/{p['n_runs']}")

    pacing_subjects, lags = {}, []
    for subject in subjects:
        path = live_dir / f"subject_{subject:02d}" / "sender_chunks.csv"
        if path.is_file():
            chunks = pd.read_csv(path)
            lag = (chunks["pushed_s"] - chunks["due_s"]).to_numpy() * 1000.0
            pacing_subjects[str(subject)] = {"n_chunks": int(lag.size), **_stats(lag, PACING_KEYS)}
            lags.append(lag)
    all_lags = np.concatenate(lags) if lags else np.empty(0)

    seeds = ", ".join(str(seed) for seed in sweep["settings"].get("seeds", []))
    summary = {
        "experiment": "realtime_live_summary",
        "dataset": "BNCI2014_001",
        "live_dir": _rel(live_dir),
        "sweep_dir": _rel(sweep_dir),
        "settings": {
            "subjects": subjects,
            "fs": FS,
            "decision_interval_ms": INTERVAL_MS,
            "imagery": f"0 < tau <= {IMAGERY_SAMPLES / FS:g} s, tau = (counter + 1 - cue_sample) / {FS:g}",
            "k": f"k = ceil(tau / {DECISION_STEP / FS:g} s), 1 to {N_K}",
            "eegnet": f"offline and causal 4 s accuracies are the mean over seeds {seeds}; "
            f"everything else is seed {LIVE_EEGNET_SEED}",
            "statistics": "percentiles from numpy (linear interpolation); SD with ddof = 1",
            "windows_s": windows,
            "filter_group_delay_ms": {"mean_8_32hz": gd_mean, "at_10hz": gd_10},
        },
        "runs": run_rows,
        "sender_pacing_ms": {
            "subjects": pacing_subjects,
            "pooled": {"n_chunks": int(all_lags.size), **_stats(all_lags, PACING_KEYS)},
        },
        "decoders": decoders,
    }
    (live_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_markdown(summary, live_dir / "summary.md")
    print(f"Summary : {_rel(live_dir / 'summary.md')}\nJSON    : {_rel(live_dir / 'summary.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
