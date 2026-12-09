"""Compute ERD/ERS of the BNCI2014_001 EEG relative to a pre-cue baseline."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

# Times are in seconds from trial start unless stated relative to the cue.
EXPECTED_INTERVAL = [2.0, 6.0]
CUE_TIME = 2.0
FILTER_BAND = (1.0, 45.0)
FILTER_KWARGS = {"method": "fir", "phase": "zero", "fir_design": "firwin"}
EPOCH_WINDOW = (-0.5, 6.5)
TFR_FMIN, TFR_FMAX, TFR_FSTEP = 4.0, 40.0, 1.0
TFR_DECIM = 10
TFR_ZERO_MEAN = True
CROP_WINDOW = (0.0, 6.0)
BASELINE_WINDOW = (0.5, 1.5)
BANDS = {"mu": (8.0, 12.0), "beta": (13.0, 30.0)}
ERD_WINDOW = (2.5, 6.0)
TF_CHANNELS = ("C3", "Cz", "C4")
HAND_MU_CHANNELS = {"left_hand": "C4", "right_hand": "C3"}
EXPECTED_TRIALS_PER_CLASS = 72
WINDOW_TOL = 1e-9


def _project_relative(path: str | Path) -> str:
    path = Path(path)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return path.name
    return path.as_posix()


def _window_mask(values: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    return (values >= window[0] - WINDOW_TOL) & (values <= window[1] + WINDOW_TOL)


def _fmt(value: float, decimals: int) -> str:
    return f"{round(float(value), decimals) + 0.0:.{decimals}f}"


def _round_list(values: np.ndarray, decimals: int = 2) -> list:
    return (np.round(np.asarray(values, dtype=float), decimals) + 0.0).tolist()


def _session_epochs(runs: dict, event_id: dict[str, int], n_eeg: int):
    """Filter each continuous run, epoch around trial starts, and combine the runs."""
    import mne

    epochs_list = []
    for run_name, raw in runs.items():
        stim_picks = mne.pick_types(raw.info, meg=False, eeg=False, stim=True)
        if len(stim_picks) != 1:
            raise RuntimeError(f"Run {run_name!r} has {len(stim_picks)} stim channels (expected 1).")
        events = mne.find_events(raw, stim_channel=raw.ch_names[stim_picks[0]], shortest_event=0)
        unknown = sorted(set(events[:, 2].tolist()) - set(event_id.values()))
        if unknown:
            raise RuntimeError(f"Run {run_name!r} has event codes {unknown} not in dataset.event_id {event_id}.")

        eeg = raw.copy().pick("eeg").load_data()
        if len(eeg.ch_names) != n_eeg:
            raise RuntimeError(f"Run {run_name!r} has {len(eeg.ch_names)} EEG channels (expected {n_eeg}).")
        eeg.filter(FILTER_BAND[0], FILTER_BAND[1], **FILTER_KWARGS)

        epochs = mne.Epochs(
            eeg,
            events,
            event_id=event_id,
            tmin=EPOCH_WINDOW[0],
            tmax=EPOCH_WINDOW[1],
            baseline=None,
            reject_by_annotation=False,
            preload=True,
        )
        if len(epochs) != len(events):
            raise RuntimeError(f"Run {run_name!r}: {len(events) - len(epochs)} trial epochs were dropped.")
        epochs_list.append(epochs)
    return mne.concatenate_epochs(epochs_list)


def _percent_change_maps(epochs, classes: list[str], freqs: np.ndarray):
    """Trial-averaged Morlet power per class, cropped, as percent change from the baseline."""
    maps = {}
    times = None
    for name in classes:
        tfr = epochs[name].compute_tfr(
            "morlet",
            freqs=freqs,
            n_cycles=freqs / 2.0,
            zero_mean=TFR_ZERO_MEAN,
            average=True,
            return_itc=False,
            decim=TFR_DECIM,
        )
        keep = _window_mask(tfr.times, CROP_WINDOW)
        power = tfr.data[:, :, keep]
        times = tfr.times[keep]
        baseline = power[:, :, _window_mask(times, BASELINE_WINDOW)].mean(axis=-1, keepdims=True)
        maps[name] = (power / baseline - 1.0) * 100.0
    return maps, times


def _write_json_compact_lists(obj: dict, path: Path) -> None:
    text = json.dumps(obj, indent=2)
    text = re.sub(
        r"\[\s+([^\[\]{}\"]+?)\s+\]",
        lambda match: "[" + ", ".join(part.strip() for part in match.group(1).split(",")) + "]",
        text,
    )
    path.write_text(text + "\n", encoding="utf-8")


def _save_band_erd_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "session", "class", "band", "channel", "erd_percent"])
        for row in rows:
            writer.writerow(
                [row["subject"], row["session"], row["class"], row["band"], row["channel"], _fmt(row["erd_percent"], 4)]
            )


def _save_subject_erd_csv(rows: list[dict], columns: list[str], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(
                [row["subject"]]
                + [_fmt(row[col], 4) for col in columns[1:-1]]
                + [_fmt(row[columns[-1]], 6)]
            )


def _write_markdown(summary: dict, subject_rows: list[dict], subject_columns: list[str], path: Path) -> None:
    s = summary["settings"]
    tf = s["time_frequency"]
    flt = s["filter"]
    classes = sorted(s["event_id"], key=s["event_id"].get)
    sessions = s["sessions"]
    bands = ", ".join(f"{name} {lo:g}-{hi:g} Hz" for name, (lo, hi) in s["bands_hz"].items())
    lines = [
        "# BNCI2014_001 - ERD/ERS",
        "",
        f"- Data: subjects {', '.join(str(v) for v in s['subjects'])} | sessions "
        f"{', '.join(f'`{v}`' for v in sessions)} | {s['n_eeg_channels']} EEG channels",
        f"- Times from trial start; cue at {s['cue_time_s']:g} s; dataset interval {s['dataset_interval_s']} s",
        f"- Event codes: `{s['event_id']}`",
        f"- Filter: {flt['l_freq_hz']:g}-{flt['h_freq_hz']:g} Hz band-pass ({flt['method']}, {flt['phase']} phase, "
        f"{flt['fir_design']}) on each continuous run, before epoching",
        f"- Epochs: {s['epochs']['window_s'][0]:g} to {s['epochs']['window_s'][1]:g} s around each trial start, "
        "no epoch baseline",
        f"- Time-frequency: Morlet, {tf['fmin_hz']:g}-{tf['fmax_hz']:g} Hz in {tf['fstep_hz']:g} Hz steps, "
        f"n_cycles = {tf['n_cycles']}, zero_mean = {tf['zero_mean']}, power averaged over trials per class, "
        f"decim = {tf['decim']}, cropped to {tf['crop_s'][0]:g}-{tf['crop_s'][1]:g} s",
        f"- Baseline: {s['baseline']['window_s'][0]:g}-{s['baseline']['window_s'][1]:g} s, "
        f"`{s['baseline']['formula']}`",
        f"- Bands: {bands}",
        f"- Averaging window: {s['averaging_window_s'][0]:g}-{s['averaging_window_s'][1]:g} s",
        "",
        "## Trial counts",
        "",
        "| Subject | Session | " + " | ".join(classes) + " |",
        "| --- | --- | " + " | ".join("---" for _ in classes) + " |",
    ]
    for record in summary["trial_counts"]:
        for session in sessions:
            counts = record[session]
            lines.append(
                f"| {record['subject']:02d} | {session} | " + " | ".join(str(counts[c]) for c in classes) + " |"
            )
    lines += [
        "",
        "## Per-subject ERD",
        "",
        "| " + " | ".join(subject_columns) + " |",
        "| " + " | ".join("---" for _ in subject_columns) + " |",
    ]
    for row in subject_rows:
        cells = [f"{row['subject']:02d}"]
        cells += [f"{row[col]:.2f}" for col in subject_columns[1:-1]]
        cells.append(f"{row[subject_columns[-1]]:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute ERD/ERS on BNCI2014_001 (both sessions, no figures).")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1], help="Subject ids (default: 1).")
    parser.add_argument("--data-dir", default="data", help="Project-relative MOABB/MNE cache dir.")
    parser.add_argument("--config", default="configs/preprocessing.yaml", help="Preprocessing config YAML.")
    parser.add_argument("--output-dir", default="results/erd", help="Where to write results.")
    args = parser.parse_args()

    import mne

    mne.set_log_level("ERROR")

    from eeg_bci.config import load_config
    from eeg_bci.evaluation import save_json
    from eeg_bci.preprocessing import configure_dataset_cache

    config = load_config(args.config)
    cache_dir = _project_relative(configure_dataset_cache(args.data_dir))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from moabb.datasets import BNCI2014_001

    dataset = BNCI2014_001()
    interval = [float(dataset.interval[0]), float(dataset.interval[1])]
    if interval != EXPECTED_INTERVAL or interval[0] != CUE_TIME:
        raise RuntimeError(
            f"dataset.interval={interval} (expected {EXPECTED_INTERVAL}, cue at {CUE_TIME} s after trial start). "
            "Stopping instead of guessing where the cue is."
        )
    event_id = {str(name): int(code) for name, code in dataset.event_id.items()}
    classes = sorted(event_id, key=event_id.get)
    if len(classes) != config.n_classes:
        raise RuntimeError(f"dataset.event_id has {len(classes)} classes (protocol {config.n_classes}).")
    sessions = [config.train_session, config.test_session]
    band_names = list(BANDS)
    freqs = np.arange(TFR_FMIN, TFR_FMAX + TFR_FSTEP / 2.0, TFR_FSTEP)

    print("=" * 70)
    print("BNCI2014_001 - ERD/ERS (percent change from the pre-cue baseline)")
    print("=" * 70)
    print(f"Interval      : {interval} s (cue at {CUE_TIME:g} s after trial start)")
    print(f"Event codes   : {event_id}")
    print(f"Filter        : {FILTER_BAND[0]:g}-{FILTER_BAND[1]:g} Hz per run | Epochs: {EPOCH_WINDOW} s, no baseline")
    print(
        f"Morlet        : {TFR_FMIN:g}-{TFR_FMAX:g} Hz step {TFR_FSTEP:g}, n_cycles=freqs/2, decim={TFR_DECIM}, "
        f"crop {CROP_WINDOW} s"
    )
    print(f"Baseline      : {BASELINE_WINDOW} s | ERD window: {ERD_WINDOW} s | Bands: {BANDS}")
    print(f"Sessions      : {sessions}")
    print(f"Cache dir     : {cache_dir}")
    print(f"Subjects      : {args.subjects}")
    print("-" * 70)

    ch_names: list[str] | None = None
    tf_times: np.ndarray | None = None
    band_rows: list[dict] = []
    band_by_subject: dict[int, dict[str, np.ndarray]] = {}
    tf_by_subject: list[np.ndarray] = []
    trial_counts: list[dict] = []

    for subject in args.subjects:
        print(f"[subject {subject}] loading raw runs + computing Morlet power ...", flush=True)
        subject_data = dataset.get_data(subjects=[subject])[subject]
        missing = [session for session in sessions if session not in subject_data]
        if missing:
            raise RuntimeError(f"Subject {subject} is missing sessions {missing} (found {sorted(subject_data)}).")

        counts_record: dict = {"subject": int(subject)}
        band_by_session: dict[str, np.ndarray] = {}
        tf_sessions: list[np.ndarray] = []
        for session in sessions:
            epochs = _session_epochs(subject_data[session], event_id, config.expected_eeg_channels)
            if ch_names is None:
                ch_names = list(epochs.ch_names)
                absent = [ch for ch in TF_CHANNELS + tuple(HAND_MU_CHANNELS.values()) if ch not in ch_names]
                if absent:
                    raise RuntimeError(f"Channels {absent} are not among the EEG channels {ch_names}.")
            elif list(epochs.ch_names) != ch_names:
                raise RuntimeError(f"Subject {subject} {session}: EEG channel names differ from the first session.")

            counts = {name: int(len(epochs[name])) for name in classes}
            if any(n != EXPECTED_TRIALS_PER_CLASS for n in counts.values()):
                raise RuntimeError(
                    f"Subject {subject} {session}: trials per class {counts} "
                    f"(expected {EXPECTED_TRIALS_PER_CLASS} each)."
                )
            counts_record[session] = counts

            maps, times = _percent_change_maps(epochs, classes, freqs)
            if tf_times is None:
                tf_times = times
            erd_mask = _window_mask(times, ERD_WINDOW)
            band_values = np.empty((len(classes), len(band_names), len(ch_names)))
            for ci, name in enumerate(classes):
                for bi, band in enumerate(band_names):
                    freq_mask = _window_mask(freqs, BANDS[band])
                    band_values[ci, bi] = maps[name][:, freq_mask][:, :, erd_mask].mean(axis=(1, 2))
                    for chi, channel in enumerate(ch_names):
                        band_rows.append(
                            {
                                "subject": int(subject),
                                "session": session,
                                "class": name,
                                "band": band,
                                "channel": channel,
                                "erd_percent": float(band_values[ci, bi, chi]),
                            }
                        )
            band_by_session[session] = band_values
            tf_idx = [ch_names.index(ch) for ch in TF_CHANNELS]
            tf_sessions.append(np.stack([maps[name][tf_idx] for name in classes]))

        del subject_data
        band_by_subject[int(subject)] = band_by_session
        tf_by_subject.append(np.mean(tf_sessions, axis=0))
        trial_counts.append(counts_record)
        print(
            f"[subject {subject}] trials per class: "
            + " | ".join(f"{session} {list(counts_record[session].values())}" for session in sessions),
            flush=True,
        )

    mu = band_names.index("mu")
    hand_col = "hand_mu_erd_percent"
    subject_columns = (
        ["subject", hand_col]
        + [f"{hand_col}_{session}" for session in sessions]
        + ["session_pattern_correlation"]
    )
    subject_rows: list[dict] = []
    for subject, band_by_session in band_by_subject.items():
        row: dict = {"subject": subject}
        per_session = []
        for session in sessions:
            values = [
                band_by_session[session][classes.index(name), mu, ch_names.index(channel)]
                for name, channel in HAND_MU_CHANNELS.items()
            ]
            row[f"{hand_col}_{session}"] = float(np.mean(values))
            per_session.append(row[f"{hand_col}_{session}"])
        row[hand_col] = float(np.mean(per_session))
        row["session_pattern_correlation"] = float(
            np.corrcoef(band_by_session[sessions[0]].ravel(), band_by_session[sessions[1]].ravel())[0, 1]
        )
        subject_rows.append(row)

    grand_tf = np.mean(tf_by_subject, axis=0)
    tf_json = {
        "values": "percent change from baseline",
        "dims": ["class", "channel", "frequency", "time"],
        "classes": classes,
        "channels": list(TF_CHANNELS),
        "frequencies_hz": _round_list(freqs, 2),
        "times_s_relative_to_cue": _round_list(tf_times - CUE_TIME, 2),
        "erd_percent": _round_list(grand_tf, 2),
    }

    files = {
        "tf_grand_average_json": "tf_grand_average.json",
        "band_erd_csv": "band_erd.csv",
        "subject_erd_csv": "subject_erd.csv",
        "summary_md": "summary.md",
    }
    summary = {
        "experiment": "erd",
        "dataset": config.dataset,
        "preprocessing_config_path": _project_relative(args.config),
        "cache_dir": cache_dir,
        "settings": {
            "subjects": [int(s) for s in args.subjects],
            "sessions": sessions,
            "n_eeg_channels": config.expected_eeg_channels,
            "event_id": event_id,
            "time_reference": "trial start",
            "cue_time_s": CUE_TIME,
            "dataset_interval_s": interval,
            "filter": {
                "l_freq_hz": FILTER_BAND[0],
                "h_freq_hz": FILTER_BAND[1],
                **FILTER_KWARGS,
                "applied_to": "each continuous run, before epoching",
            },
            "epochs": {"window_s": list(EPOCH_WINDOW), "event": "trial start", "baseline": None},
            "time_frequency": {
                "method": "morlet",
                "fmin_hz": TFR_FMIN,
                "fmax_hz": TFR_FMAX,
                "fstep_hz": TFR_FSTEP,
                "n_cycles": "freqs / 2",
                "zero_mean": TFR_ZERO_MEAN,
                "power": "averaged over trials per subject, session and class",
                "decim": TFR_DECIM,
                "crop_s": list(CROP_WINDOW),
            },
            "baseline": {
                "window_s": list(BASELINE_WINDOW),
                "mode": "percent",
                "formula": "(power / baseline - 1) * 100",
            },
            "bands_hz": {name: list(edges) for name, edges in BANDS.items()},
            "averaging_window_s": list(ERD_WINDOW),
        },
        "trial_counts": trial_counts,
        "files": files,
    }

    _write_json_compact_lists(tf_json, out_dir / files["tf_grand_average_json"])
    _save_band_erd_csv(band_rows, out_dir / files["band_erd_csv"])
    _save_subject_erd_csv(subject_rows, subject_columns, out_dir / files["subject_erd_csv"])
    save_json(summary, out_dir / "summary.json")
    _write_markdown(summary, subject_rows, subject_columns, out_dir / files["summary_md"])

    print("-" * 70)
    print("Grand-average mu ERD (%), sessions then subjects:")
    for name in HAND_MU_CHANNELS:
        values = []
        for channel in ("C3", "C4"):
            per_subject = [
                np.mean([band_by_session[session][classes.index(name), mu, ch_names.index(channel)] for session in sessions])
                for band_by_session in band_by_subject.values()
            ]
            values.append(f"{channel}={np.mean(per_subject):.2f}")
        print(f"  {name:<11}: " + ", ".join(values))
    print(f"Band ERD rows : {len(band_rows)}")
    for key in ("tf_grand_average_json", "band_erd_csv", "subject_erd_csv", "summary_md"):
        print(f"Output        : {(out_dir / files[key]).as_posix()}")
    print(f"Output        : {(out_dir / 'summary.json').as_posix()}")
    print("=" * 70)
    print("RESULT: OK - ERD/ERS computed (see outputs above).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        print("\n=== ERD ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
