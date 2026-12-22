"""Replay a BNCI2014_001 session over Lab Streaming Layer at its real pace.

Each subject gets two streams: EEG (22 EEG + 3 EOG channels in microvolts, then
the sample counter) and markers (trial start and cue of every trial). Sending
starts once something connects to the EEG stream.

    python scripts/stream_recording.py --subjects 1 --max-seconds 60
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import numpy as np
import pylsl

from eeg_bci.preprocessing import configure_dataset_cache
from eeg_bci.realtime.data import LABEL_MAP, load_session_stream

SOURCE_PREFIX = "bnci2014_001"
CLASS_NAMES = ("left_hand", "right_hand", "feet", "tongue")
SKIPPED_STARTS = (5000, 7500, 10000)
END_WAIT_S = 2.0
CONSUMER_POLL_S = 1.0
CHUNK_COLUMNS = ("first_counter", "due_s", "pushed_s")


def _class_names() -> dict[int, str]:
    names = {int(code): str(name) for name, code in LABEL_MAP.items()}
    if sorted(names.values()) != sorted(CLASS_NAMES):
        raise RuntimeError(f"LABEL_MAP {LABEL_MAP} does not hold the classes {CLASS_NAMES}.")
    return names


def _markers(events, n_send: int, chunk_size: int) -> dict[int, list[str]]:
    """Marker strings keyed by the index of the chunk that holds their sample."""
    names = _class_names()
    found = []
    for row in events.itertuples(index=False):
        name = names[int(row.label)]
        found.append((int(row.start_sample), f"trial_start:{int(row.trial)}:{name}"))
        found.append((int(row.cue_sample), f"cue:{int(row.trial)}:{name}"))
    by_chunk: dict[int, list[str]] = {}
    for sample, text in sorted(found, key=lambda marker: marker[0]):
        if sample < n_send:
            by_chunk.setdefault(sample // chunk_size, []).append(text)
    return by_chunk


def _eeg_info(source_id: str, channels: list[tuple[str, str, str]], fs: float, n_samples: int) -> pylsl.StreamInfo:
    info = pylsl.StreamInfo(source_id, "EEG", len(channels), fs, pylsl.cf_double64, source_id)
    desc = info.desc()
    desc.append_child_value("n_samples", str(n_samples))
    node = desc.append_child("channels")
    for label, kind, unit in channels:
        channel = node.append_child("channel")
        channel.append_child_value("label", label)
        channel.append_child_value("type", kind)
        channel.append_child_value("unit", unit)
    return info


def _load(subject: int, session: str, max_seconds: float | None, chunk_size: int):
    record = load_session_stream(subject, session)
    n_total = record.eeg.shape[0]
    n_send = n_total if max_seconds is None else min(n_total, int(round(max_seconds * record.fs)))
    data = np.column_stack(
        [record.eeg[:n_send], record.eog[:n_send], np.arange(n_send, dtype=np.float64)]
    )
    channels = (
        [(name, "EEG", "microvolts") for name in record.eeg_channels]
        + [(name, "EOG", "microvolts") for name in record.eog_channels]
        + [("counter", "counter", "samples")]
    )
    return data, channels, record.fs, _markers(record.events, n_send, chunk_size)


def _sleep_until(deadline: float) -> None:
    remaining = deadline - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)


def stream_subject(subject: int, args: argparse.Namespace, out_dir: Path) -> None:
    data, channels, fs, markers = _load(subject, args.session, args.max_seconds, args.chunk_size)
    n_send = data.shape[0]
    size = args.chunk_size
    starts = range(0, n_send, size)
    skipped = set(SKIPPED_STARTS) & set(starts) if args.skip_chunks else set()
    n_chunks = len(starts) - len(skipped)
    n_samples = n_send - sum(min(start + size, n_send) - start for start in skipped)

    source_id = f"{SOURCE_PREFIX}-s{subject:02d}-{args.session}"
    eeg_outlet = pylsl.StreamOutlet(_eeg_info(source_id, channels, fs, n_samples))
    marker_info = pylsl.StreamInfo(
        f"{source_id}-markers", "Markers", 1, pylsl.IRREGULAR_RATE, pylsl.cf_string, f"{source_id}-markers"
    )
    marker_outlet = pylsl.StreamOutlet(marker_info)
    print(
        f"[subject {subject}] {source_id}: {n_chunks} chunks, {n_samples} samples to send | "
        f"waiting for a receiver, then {args.start_delay:g} s",
        flush=True,
    )
    while not eeg_outlet.wait_for_consumers(CONSUMER_POLL_S):
        pass
    time.sleep(args.start_delay)

    rows = []
    n_markers = 0
    t0 = time.perf_counter()
    for i, start in enumerate(starts):
        due = (i + 1) * size / fs
        _sleep_until(t0 + due)
        if start not in skipped:
            pushed = time.perf_counter() - t0
            eeg_outlet.push_chunk(data[start : start + size], pylsl.local_clock())
            rows.append((start, due, pushed))
        for text in markers.get(i, ()):
            marker_outlet.push_sample([text], pylsl.local_clock())
            n_markers += 1

    time.sleep(END_WAIT_S)
    del eeg_outlet, marker_outlet

    subject_dir = out_dir / f"subject_{subject:02d}"
    subject_dir.mkdir(parents=True, exist_ok=True)
    with (subject_dir / "sender_chunks.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CHUNK_COLUMNS)
        writer.writerows((start, f"{due:.6f}", f"{pushed:.6f}") for start, due, pushed in rows)

    last_due, last_pushed = rows[-1][1:] if rows else (0.0, 0.0)
    print(
        f"[subject {subject}] {source_id}: sent {len(rows)} chunks, {n_samples} samples, {n_markers} markers | "
        f"skipped {len(skipped)} chunks | last chunk due {last_due:.3f} s, pushed {last_pushed:.3f} s",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subjects", type=int, nargs="+", required=True)
    parser.add_argument("--session", default="1test")
    parser.add_argument("--chunk-size", type=int, default=5, help="samples per chunk (default 5 = 20 ms)")
    parser.add_argument("--max-seconds", type=float, default=None, help="default: the whole recording")
    parser.add_argument(
        "--skip-chunks",
        action="store_true",
        help=f"don't send the chunks starting at samples {', '.join(map(str, SKIPPED_STARTS))} (dropped-sample test)",
    )
    parser.add_argument("--start-delay", type=float, default=5.0, help="seconds to wait after the first receiver")
    parser.add_argument("--output-dir", default="results/realtime/live")
    args = parser.parse_args()

    if args.chunk_size < 1:
        parser.error("--chunk-size must be at least 1.")
    if args.max_seconds is not None and args.max_seconds <= 0:
        parser.error("--max-seconds must be positive.")
    if args.start_delay < 0:
        parser.error("--start-delay must be non-negative.")
    if args.skip_chunks and any(start % args.chunk_size for start in SKIPPED_STARTS):
        parser.error(f"--skip-chunks needs a chunk size that divides {SKIPPED_STARTS}.")

    configure_dataset_cache("data")
    out_dir = Path(args.output_dir)
    subjects = list(dict.fromkeys(args.subjects))
    max_text = "whole recording" if args.max_seconds is None else f"{args.max_seconds:g} s"
    print(
        f"Subjects {subjects} | session {args.session} | chunk {args.chunk_size} samples | {max_text} | "
        f"skip chunks {'on' if args.skip_chunks else 'off'} | output {out_dir.as_posix()}",
        flush=True,
    )
    for subject in subjects:
        stream_subject(subject, args, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
