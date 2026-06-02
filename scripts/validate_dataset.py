"""Validate the BNCI2014_001 (BCI Competition IV-2a) motor imagery dataset.

Run inside the `BCI` env (Python 3.11):

    conda deactivate
    conda activate BCI
    python scripts/validate_dataset.py --subjects 1

What it does (no model training):
  * downloads / loads the dataset via MOABB (cached under ~/mne_data),
  * inspects subjects, sessions/runs, EEG channel count + names, sampling rate,
  * extracts model-ready epochs (X) and labels (y) via the MotorImagery paradigm,
  * summarises the 4 MI classes and trial counts per class / per session,
  * saves a JSON + Markdown summary and a sample EEG-epoch / PSD figure under
    results/data_validation/.

Raw EEG data is NOT written into the repository; only the summary + figure are.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / no GUI
import matplotlib.pyplot as plt
import numpy as np

# Published ground truth for BNCI2014_001 / BCI Competition IV-2a.
EXPECTED = {
    "n_subjects": 9,
    "n_sessions": 2,
    "n_eeg_channels": 22,
    "sfreq": 250.0,
    "classes": {"left_hand", "right_hand", "feet", "tongue"},
}
MOTOR_CHANNELS = ["C3", "Cz", "C4"]


def _norm(name: str) -> str:
    return name.upper().replace("EEG", "").strip("-_ ")


def _pick_motor_channels(ch_names: list[str]) -> list[str]:
    """Return names matching C3/Cz/C4 (tolerating an 'EEG-' prefix)."""
    picks: list[str] = []
    for target in MOTOR_CHANNELS:
        for ch in ch_names:
            if _norm(ch) == target.upper():
                picks.append(ch)
                break
    return picks


def _plot_subject(raw, epochs, labels, subject: int, fig_dir: Path) -> Path:
    motor = _pick_motor_channels(epochs.ch_names) or epochs.ch_names[:3]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # (1) one sample motor-imagery epoch (model-ready, band-passed).
    ex = epochs.copy().pick(motor)
    d = ex.get_data(copy=True)[0] * 1e6  # (n_motor, n_times) in microvolts
    t = ex.times
    step = float(np.nanmax(np.abs(d))) * 2.2 + 1.0
    for i, ch in enumerate(motor):
        y_off = (len(motor) - 1 - i) * step
        axes[0].plot(t, d[i] + y_off, lw=0.8)
        axes[0].text(t[0], y_off, f"{ch} ", va="center", ha="right", fontsize=9)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_yticks([])
    axes[0].set_title(f"Subject {subject}: sample MI epoch (label: {labels[0]})")

    # (2) PSD of the raw (unfiltered) signal -> natural mu/beta structure.
    spec = raw.copy().pick(motor).compute_psd(fmin=1, fmax=45, verbose="ERROR")
    psds, freqs = spec.get_data(return_freqs=True)  # (n_motor, n_freqs)
    for i, ch in enumerate(motor):
        axes[1].plot(freqs, 10 * np.log10(psds[i]), lw=1.0, label=ch)
    axes[1].axvspan(8, 13, color="tab:orange", alpha=0.12, label="mu (8-13 Hz)")
    axes[1].axvspan(13, 30, color="tab:green", alpha=0.10, label="beta (13-30 Hz)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("PSD (dB)")
    axes[1].set_title(f"Subject {subject}: raw PSD (motor channels)")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / f"subject_{subject:02d}.png"
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def validate_subject(dataset, paradigm, subject: int, fig_dir: Path, make_plot: bool) -> dict:
    result: dict = {"subject": subject}

    # --- raw inspection (true channels / sampling rate) ---
    data = dataset.get_data(subjects=[subject])[subject]
    sessions = list(data.keys())
    runs_per_session = {s: list(data[s].keys()) for s in sessions}
    raw = data[sessions[0]][runs_per_session[sessions[0]][0]]
    ch_types = raw.get_channel_types()
    n_eeg = sum(t == "eeg" for t in ch_types)
    n_eog = sum(t == "eog" for t in ch_types)
    eeg_names = [c for c, t in zip(raw.info["ch_names"], ch_types) if t == "eeg"]

    result.update(
        {
            "sessions": sessions,
            "n_sessions": len(sessions),
            "runs_per_session": {s: len(r) for s, r in runs_per_session.items()},
            "n_channels_total": len(raw.info["ch_names"]),
            "n_eeg_channels": n_eeg,
            "n_eog_channels": n_eog,
            "eeg_channel_names": eeg_names,
            "sfreq": float(raw.info["sfreq"]),
        }
    )

    # --- model-ready epochs + labels via the paradigm ---
    epochs, labels, meta = paradigm.get_data(dataset, subjects=[subject], return_epochs=True)
    X = epochs.get_data(copy=True)  # (n_trials, n_channels, n_times)
    classes, counts = np.unique(labels, return_counts=True)
    meta = meta.reset_index(drop=True).copy()
    meta["_label"] = labels
    per_session_class = (
        meta.groupby(["session", "_label"]).size().unstack(fill_value=0).to_dict(orient="index")
    )

    result.update(
        {
            "n_trials": int(X.shape[0]),
            "epoch_shape_n_channels_n_times": [int(X.shape[1]), int(X.shape[2])],
            "epoch_sfreq": float(epochs.info["sfreq"]),
            "epoch_window_s": [float(epochs.tmin), float(epochs.tmax)],
            "classes": sorted(str(c) for c in classes),
            "trials_per_class": {str(c): int(n) for c, n in zip(classes, counts)},
            "trials_per_session_per_class": {
                str(s): {str(k): int(v) for k, v in d.items()} for s, d in per_session_class.items()
            },
            "sample_labels_first5": [str(x) for x in labels[:5]],
            "X_dtype": str(X.dtype),
        }
    )

    if make_plot:
        result["figure"] = _plot_subject(raw, epochs, labels, subject, fig_dir).as_posix()
    return result


def _check(label: str, observed, expected, ok: bool) -> dict:
    return {"check": label, "observed": observed, "expected": expected, "pass": bool(ok)}


def build_checks(dataset, per_subject: list[dict]) -> list[dict]:
    checks = [
        _check(
            "n_subjects",
            len(dataset.subject_list),
            EXPECTED["n_subjects"],
            len(dataset.subject_list) == EXPECTED["n_subjects"],
        )
    ]
    for r in per_subject:
        s = r["subject"]
        checks.append(_check(f"subject {s}: n_sessions", r["n_sessions"], EXPECTED["n_sessions"], r["n_sessions"] == EXPECTED["n_sessions"]))
        checks.append(_check(f"subject {s}: EEG channels", r["n_eeg_channels"], EXPECTED["n_eeg_channels"], r["n_eeg_channels"] == EXPECTED["n_eeg_channels"]))
        checks.append(_check(f"subject {s}: sfreq", r["sfreq"], EXPECTED["sfreq"], r["sfreq"] == EXPECTED["sfreq"]))
        checks.append(_check(f"subject {s}: classes", r["classes"], sorted(EXPECTED["classes"]), set(r["classes"]) == EXPECTED["classes"]))
    return checks


def write_markdown(summary: dict, path: Path) -> None:
    lines = [
        "# BNCI2014_001 (BCI Competition IV-2a) - Data Validation Summary",
        "",
        f"- Generated: {summary['generated_utc']}",
        f"- Dataset code: `{summary['dataset_code']}`",
        f"- MI classes (event_id): `{summary['event_id']}`",
        f"- Epoch interval (s): `{summary['interval']}`",
        f"- Dataset cache: `{summary['cache_dir']}`",
        "",
        "## Validation checks",
        "",
        "| Check | Observed | Expected | Result |",
        "| --- | --- | --- | --- |",
    ]
    for c in summary["checks"]:
        lines.append(f"| {c['check']} | {c['observed']} | {c['expected']} | {'PASS' if c['pass'] else 'FAIL'} |")

    lines += ["", "## Per-subject details", ""]
    for r in summary["subjects"]:
        lines += [
            f"### Subject {r['subject']}",
            "",
            f"- Sessions: {r['sessions']} (runs/session: {r['runs_per_session']})",
            f"- Channels: {r['n_channels_total']} total = {r['n_eeg_channels']} EEG + {r['n_eog_channels']} EOG",
            f"- Sampling rate: {r['sfreq']} Hz",
            f"- Epochs (X): {r['n_trials']} trials, shape (channels, times) = {r['epoch_shape_n_channels_n_times']} @ {r['epoch_sfreq']} Hz, window {r['epoch_window_s']} s",
            f"- Trials per class: {r['trials_per_class']}",
            f"- Trials per session/class: {r['trials_per_session_per_class']}",
            f"- Sample labels (first 5): {r['sample_labels_first5']}",
        ]
        if "figure" in r:
            rel = Path(r["figure"]).name
            lines += ["", f"![Subject {r['subject']} sample epoch + PSD](figures/{rel})"]
        lines.append("")

    lines += [
        "## Environment",
        "",
        f"- Python {summary['env']['python']}",
        f"- MOABB {summary['env']['moabb']}, MNE {summary['env']['mne']}, NumPy {summary['env']['numpy']}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the BNCI2014_001 motor imagery dataset.")
    parser.add_argument("--subjects", type=int, nargs="+", default=[1], help="Subject ids (default: 1).")
    parser.add_argument("--fmin", type=float, default=8.0, help="Validation band-pass low edge (Hz).")
    parser.add_argument("--fmax", type=float, default=32.0, help="Validation band-pass high edge (Hz).")
    parser.add_argument("--data-dir", default="data", help="Project-relative folder for the MOABB/MNE download cache (kept relative to avoid a MOABB Windows path bug).")
    parser.add_argument("--output-dir", default="results/data_validation", help="Where to write summary/figures.")
    parser.add_argument("--no-plot", action="store_true", help="Skip figure generation.")
    args = parser.parse_args()

    # Always run from the project root so the relative cache/result paths resolve
    # to the same place regardless of where the script is launched from.
    project_root = Path(__file__).resolve().parents[1]
    os.chdir(project_root)

    # Point the MOABB/MNE download cache at a project-local, RELATIVE folder.
    # MOABB's _sanitize_path replaces ':' across the whole path, which on Windows
    # turns an absolute cache path (C:\...) into a broken relative one (C-\...),
    # dumping data into the CWD. A relative path has no ':' to mangle, so the
    # cache stays inside the project (and is git-ignored).
    Path(args.data_dir).mkdir(parents=True, exist_ok=True)
    os.environ["MNE_DATA"] = args.data_dir
    os.environ["MNE_DATASETS_BNCI_PATH"] = args.data_dir

    import mne
    import moabb
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery

    mne.set_log_level("ERROR")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"

    dataset = BNCI2014_001()
    paradigm = MotorImagery(n_classes=4, fmin=args.fmin, fmax=args.fmax)

    cache_dir = os.path.abspath(os.path.join(args.data_dir, "MNE-bnci-data"))

    print("=" * 70)
    print("BNCI2014_001 / BCI Competition IV-2a - data validation")
    print("=" * 70)
    print(f"Subjects available : {dataset.subject_list}")
    print(f"Sessions/subject   : {getattr(dataset, 'n_sessions', 'n/a')}")
    print(f"MI classes         : {dataset.event_id}")
    print(f"Epoch interval (s) : {dataset.interval}")
    print(f"Validation band    : {args.fmin}-{args.fmax} Hz")
    print(f"Dataset cache dir  : {cache_dir}")
    print(f"Validating subjects: {args.subjects}")
    print("-" * 70)

    per_subject: list[dict] = []
    for s in args.subjects:
        print(f"[subject {s}] downloading/loading + extracting epochs ...", flush=True)
        r = validate_subject(dataset, paradigm, s, fig_dir, make_plot=not args.no_plot)
        per_subject.append(r)
        print(
            f"[subject {s}] OK: {r['n_eeg_channels']} EEG ch @ {r['sfreq']} Hz, "
            f"{r['n_trials']} trials, classes={r['classes']}",
            flush=True,
        )

    checks = build_checks(dataset, per_subject)
    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "dataset_code": dataset.code,
        "event_id": dataset.event_id,
        "interval": list(dataset.interval),
        "validation_band_hz": [args.fmin, args.fmax],
        "cache_dir": cache_dir,
        "subjects_available": dataset.subject_list,
        "checks": checks,
        "subjects": per_subject,
        "env": {
            "python": platform.python_version(),
            "moabb": moabb.__version__,
            "mne": mne.__version__,
            "numpy": np.__version__,
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown(summary, out_dir / "summary.md")

    print("-" * 70)
    all_pass = all(c["pass"] for c in checks)
    for c in checks:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['check']}: {c['observed']} (expected {c['expected']})")
    print("-" * 70)
    print(f"Summary : {(out_dir / 'summary.md').as_posix()}")
    print(f"JSON    : {(out_dir / 'summary.json').as_posix()}")
    print("=" * 70)
    print("RESULT: OK - dataset is readable." if all_pass else "RESULT: CHECK FAILED - see above.")
    return 0 if all_pass else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 - record the exact error for diagnosis
        print("\n=== VALIDATION ERROR (exact traceback for diagnosis) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
