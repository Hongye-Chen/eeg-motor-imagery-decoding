"""Decode a live BNCI2014_001 stream from scripts/stream_recording.py with one decoder.

The engine comes from the decoder's offline calibration.json. Every chunk that
arrives over LSL goes into it, the decisions are logged with their timestamps,
and they are compared with the offline decisions at the end.

    python scripts/run_realtime.py --subjects 1 --model csp_lda

After a gap in the sample counter the engine gets the arrived samples back to
back; `counter` in decisions.csv is always the stream's counter.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import numpy as np
import pylsl
from pylsl.util import LostError
from pylsl.util import TimeoutError as LSLTimeoutError

from eeg_bci.realtime.engine import LOG_FIELDS, TIMING_FIELDS, load_engine

MODELS = ("csp_lda", "tangent_space", "eegnet")
SOURCE_PREFIX = "bnci2014_001"
EEG_BUFFER_S = 360
MAX_PULL = 1024
PULL_TIMEOUT_S = 0.5
RESOLVE_TIMEOUT_S = 1.0
CONNECT_TIMEOUT_S = 10.0
NO_DATA_S = 10.0
MARKER_DRAIN_S = 0.2
PROB_TOL = 1e-6

ENGINE_FIELDS = tuple(f for f in LOG_FIELDS if f not in TIMING_FIELDS)
DECISION_COLUMNS = (*ENGINE_FIELDS, "t_sample_s", "t_arrival_s", "t_output_s", *TIMING_FIELDS)
SAME_FIELDS = ("output", "artifact", "n_bad", "bad_channels")
PROB_FIELDS = ("p0", "p1", "p2", "p3", "s0", "s1", "s2", "s3")


def _rel(path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def _resolve(source_id: str) -> pylsl.StreamInfo:
    while True:
        found = pylsl.resolve_byprop("source_id", source_id, 1, RESOLVE_TIMEOUT_S)
        if found:
            return found[0]


def _description(info: pylsl.StreamInfo) -> tuple[int, list[str]]:
    desc = info.desc()
    labels = []
    channel = desc.child("channels").child("channel")
    while not channel.empty():
        labels.append(channel.child_value("label"))
        channel = channel.next_sibling()
    return int(desc.child_value("n_samples")), labels


def _time_correction(inlet: pylsl.StreamInlet, timeout: float) -> float | None:
    try:
        return float(inlet.time_correction(timeout))
    except (LostError, LSLTimeoutError):
        return None


def _cell(field: str, value):
    if field == "time_s":
        return f"{value:.1f}"
    if isinstance(value, float):
        return f"{value:.8g}"
    return value


def _match(live_path: Path, offline_path: Path, first: int, last: int) -> dict:
    """Live vs offline decisions over the counters ``first..last``."""
    with live_path.open(newline="", encoding="utf-8") as handle:
        live = {int(row["counter"]): row for row in csv.DictReader(handle)}
    with offline_path.open(newline="", encoding="utf-8") as handle:
        offline = {
            int(row["counter"]): row for row in csv.DictReader(handle) if first <= int(row["counter"]) <= last
        }
    common = sorted(live.keys() & offline.keys())
    n_identical = sum(all(live[k][f] == offline[k][f] for f in SAME_FIELDS) for k in common)
    diffs = [abs(float(live[k][f]) - float(offline[k][f])) for k in common for f in PROB_FIELDS]
    max_diff = max(diffs) if diffs else None
    same_counters = sorted(live) == sorted(offline)
    return {
        "offline_file": _rel(offline_path),
        "counters": [first, last],
        "same_counters": same_counters,
        "n_live": len(live),
        "n_offline": len(offline),
        "n_compared": len(common),
        "n_identical": n_identical,
        "max_abs_prob_diff": max_diff,
        "match": bool(same_counters and common and n_identical == len(common) and max_diff <= PROB_TOL),
    }


def receive_subject(subject: int, args: argparse.Namespace) -> None:
    model_dir = Path(args.offline_dir) / f"subject_{subject:02d}" / args.model
    calibration_path = model_dir / "calibration.json"
    engine = load_engine(calibration_path)
    if engine.decoder.name != args.model:
        raise RuntimeError(f"{_rel(calibration_path)} holds {engine.decoder.name}, not {args.model}.")
    settings = engine.settings
    fs = settings.fs
    n_data = len(settings.eeg_channels) + len(settings.eog_channels)

    source_id = f"{SOURCE_PREFIX}-s{subject:02d}-{args.session}"
    print(f"[subject {subject}] {args.model}: engine from {_rel(calibration_path)} | waiting for {source_id}", flush=True)
    eeg_inlet = pylsl.StreamInlet(_resolve(source_id), max_buflen=EEG_BUFFER_S)
    marker_inlet = pylsl.StreamInlet(_resolve(f"{source_id}-markers"))
    eeg_inlet.open_stream(CONNECT_TIMEOUT_S)
    marker_inlet.open_stream(CONNECT_TIMEOUT_S)

    info = eeg_inlet.info(CONNECT_TIMEOUT_S)
    expected, labels = _description(info)
    if labels != [*settings.eeg_channels, *settings.eog_channels, "counter"]:
        raise RuntimeError(f"{source_id} channels {labels} do not match the engine's channels + counter.")
    if info.nominal_srate() != fs:
        raise RuntimeError(f"{source_id} runs at {info.nominal_srate()} Hz, the engine at {fs} Hz.")
    tc_eeg = float(eeg_inlet.time_correction(CONNECT_TIMEOUT_S))
    tc_markers = float(marker_inlet.time_correction(CONNECT_TIMEOUT_S))

    decisions, pulls, markers, gaps = [], [], [], []
    received = next_counter = 0
    last_data = pylsl.local_clock()
    while received < expected:
        chunk, stamps = eeg_inlet.pull_chunk(
            timeout=PULL_TIMEOUT_S, max_samples=MAX_PULL, min_samples=1, as_numpy=True
        )
        arrival = pylsl.local_clock()
        if len(stamps):
            last_data = arrival
            counters = chunk[:, n_data].astype(np.int64)
            pulls.append((int(counters[0]), len(counters), float(stamps[0]), arrival))
            received += len(counters)
            bounds = [0, *(np.flatnonzero(np.diff(counters) != 1) + 1).tolist(), len(counters)]
            for a, b in zip(bounds[:-1], bounds[1:]):
                first = int(counters[a])
                if first < next_counter:
                    raise RuntimeError(f"Counter went back from {next_counter - 1} to {first}.")
                if first > next_counter:
                    gaps.append({"first_missing": next_counter, "length": first - next_counter})
                engine_first = engine.next_counter
                out = engine.push(chunk[a:b, :n_data], engine_first)
                done = pylsl.local_clock()
                for d in out:
                    index = a + d["counter"] - engine_first
                    decisions.append((d, int(counters[index]), float(stamps[index]), arrival, done))
                next_counter = int(counters[b - 1]) + 1
        elif arrival - last_data > NO_DATA_S:
            raise RuntimeError(
                f"Nothing arrived for {NO_DATA_S:g} s ({received}/{expected} samples, next counter {next_counter})."
            )
        got, marker_stamps = marker_inlet.pull_chunk(timeout=0.0)
        marker_arrival = pylsl.local_clock()
        markers += [(m[0], float(t), marker_arrival) for m, t in zip(got, marker_stamps)]

    got, marker_stamps = marker_inlet.pull_chunk(timeout=MARKER_DRAIN_S)
    marker_arrival = pylsl.local_clock()
    markers += [(m[0], float(t), marker_arrival) for m, t in zip(got, marker_stamps)]
    tc_eeg_end = _time_correction(eeg_inlet, 1.0)
    tc_markers_end = _time_correction(marker_inlet, 1.0)
    eeg_inlet.close_stream()
    marker_inlet.close_stream()
    del eeg_inlet, marker_inlet

    first_counter, first_stamp = pulls[0][0], pulls[0][2]
    t_ref = first_stamp + tc_eeg - first_counter / fs
    out_dir = Path(args.output_dir) / f"subject_{subject:02d}" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "decisions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(DECISION_COLUMNS)
        for d, counter, t_sample, t_arrival, t_output in decisions:
            values = {**d, "counter": counter, "time_s": (counter + 1) / fs}
            writer.writerow(
                [
                    *(_cell(f, values[f]) for f in ENGINE_FIELDS),
                    f"{t_sample + tc_eeg - t_ref:.6f}",
                    f"{t_arrival - t_ref:.6f}",
                    f"{t_output - t_ref:.6f}",
                    *(f"{d[f]:.4f}" for f in TIMING_FIELDS),
                ]
            )
    with (out_dir / "pulls.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("first_counter", "n_samples", "t_first_sample_s", "t_arrival_s"))
        writer.writerows(
            (c, n, f"{t_first + tc_eeg - t_ref:.6f}", f"{t_arrival - t_ref:.6f}") for c, n, t_first, t_arrival in pulls
        )
    with (out_dir / "markers.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("marker", "t_marker_s", "t_arrival_s"))
        writer.writerows(
            (text, f"{t_marker + tc_markers - t_ref:.6f}", f"{t_arrival - t_ref:.6f}")
            for text, t_marker, t_arrival in markers
        )

    match = _match(
        out_dir / "decisions.csv", model_dir / f"decisions_{args.session}.csv", first_counter, next_counter - 1
    )
    summary = {
        "subject": subject,
        "model": args.model,
        "session": args.session,
        "source_id": source_id,
        "calibration": _rel(calibration_path),
        "chunk_size": Counter(n for _, n, _, _ in pulls).most_common(1)[0][0],
        "samples_expected": expected,
        "samples_received": received,
        "counters": [first_counter, next_counter - 1],
        "n_pulls": len(pulls),
        "n_decisions": len(decisions),
        "n_markers": len(markers),
        "gaps": gaps,
        "time_correction_s": {
            "eeg": {"start": tc_eeg, "end": tc_eeg_end},
            "markers": {"start": tc_markers, "end": tc_markers_end},
        },
        "match": match,
    }
    (out_dir / "stream_info.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    max_diff = "n/a" if match["max_abs_prob_diff"] is None else f"{match['max_abs_prob_diff']:.3g}"
    print(
        f"[subject {subject}] {args.model}: {received}/{expected} samples | {len(gaps)} gaps | "
        f"{len(decisions)} decisions | match {str(match['match']).lower()} "
        f"({match['n_identical']}/{match['n_compared']} identical, max prob diff {max_diff})",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subjects", type=int, nargs="+", required=True, help="same order as the sender")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--session", default="1test")
    parser.add_argument("--offline-dir", default="results/realtime/offline_stream")
    parser.add_argument("--output-dir", default="results/realtime/live")
    args = parser.parse_args()

    for subject in dict.fromkeys(args.subjects):
        receive_subject(subject, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
