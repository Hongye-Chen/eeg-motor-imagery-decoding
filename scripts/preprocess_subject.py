"""Build & verify protocol-compliant model-ready epochs for BNCI2014_001.

Run inside the BCI env (Python 3.11):

    conda deactivate
    conda activate BCI
    python scripts/preprocess_subject.py --subjects 1

For each subject this uses the reusable ``eeg_bci.preprocessing`` workflow to
produce ``(X, y)`` - 22 EEG channels, 8-32 Hz, [2, 6] s, 4 classes - prints the
shapes and explicit label map, demonstrates the leakage-free ``0train -> 1test``
split, and writes a small JSON + Markdown summary under ``results/preprocessing/``.
Model-ready arrays and raw EEG are NOT written to Git (only the summary is).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)


def _write_markdown(summary: dict, path: Path) -> None:
    cfg = summary["config"]
    lines = [
        "# BNCI2014_001 - Preprocessing Summary (model-ready epochs)",
        "",
        f"- Generated: {summary['generated_utc']}",
        f"- Workflow: `eeg_bci.preprocessing` (config `{summary['config_path']}`)",
        f"- Channels: {cfg['expected_eeg_channels']} EEG | Band-pass: {cfg['fmin']}-{cfg['fmax']} Hz "
        f"| Window: [{cfg['tmin']}, {cfg['tmax']}] s | Classes: {cfg['n_classes']}",
        f"- Label map (name -> code): `{summary['label_map']}`",
        f"- Cross-session split: `{cfg['train_session']} -> {cfg['test_session']}` | Seed: {cfg['random_seed']}",
        f"- Cache: `{summary['cache_dir']}`",
        "",
        "| Subject | X (trials, ch, times) | y | Train (0train) | Test (1test) | Trials/class |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for record in summary["subjects"]:
        split = record["cross_session_split"]
        lines.append(
            f"| {record['subject']} | {tuple(record['X_shape'])} | {tuple(record['y_shape'])} "
            f"| {tuple(split['X_train_shape'])} | {tuple(split['X_test_shape'])} "
            f"| {record['trials_per_class']} |"
        )
    lines += ["", "## Per-subject session / class balance", ""]
    for record in summary["subjects"]:
        lines.append(f"- Subject {record['subject']}: {record['trials_per_session_per_class']}")
    lines += [
        "",
        "## Notes",
        "",
        "- Only fixed per-trial transforms are applied (EEG pick, band-pass, epoch, label map);",
        "  nothing is fitted on data, so this stage introduces no train/test leakage.",
        "- Session labels are preserved; the `0train -> 1test` split is pure indexing.",
        "- Model-ready arrays are not committed to Git; regenerate them with this workflow.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build/verify BNCI2014_001 model-ready epochs (protocol-compliant)."
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=[1], help="Subject ids (default: 1).")
    parser.add_argument("--data-dir", default="data", help="Project-relative MOABB/MNE cache dir.")
    parser.add_argument("--config", default="configs/preprocessing.yaml", help="Preprocessing config YAML.")
    parser.add_argument("--output-dir", default="results/preprocessing", help="Where to write the summary.")
    args = parser.parse_args()

    import mne

    mne.set_log_level("ERROR")

    from eeg_bci.config import LABEL_MAP, load_config
    from eeg_bci.preprocessing import (
        configure_dataset_cache,
        load_subject,
        split_by_session,
        summarize_subject,
    )

    config = load_config(args.config)
    cache_dir = configure_dataset_cache(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("BNCI2014_001 - preprocessing (model-ready epochs)")
    print("=" * 70)
    print(f"Channels      : {config.expected_eeg_channels} EEG only (EOG excluded)")
    print(f"Band-pass     : {config.fmin}-{config.fmax} Hz")
    print(f"Epoch window  : [{config.tmin}, {config.tmax}] s")
    print(f"Classes       : {config.n_classes} -> {LABEL_MAP}")
    print(f"Split         : {config.train_session} -> {config.test_session}")
    print(f"Cache dir     : {cache_dir}")
    print(f"Subjects      : {args.subjects}")
    print("-" * 70)

    subjects_summary = []
    for subject in args.subjects:
        print(f"[subject {subject}] loading + building epochs ...", flush=True)
        X, y, meta = load_subject(subject, config)
        X_train, _, X_test, _ = split_by_session(X, y, meta, config)
        record = summarize_subject(subject, X, y, meta, config)
        record["cross_session_split"] = {
            "train_session": config.train_session,
            "test_session": config.test_session,
            "X_train_shape": [int(v) for v in X_train.shape],
            "X_test_shape": [int(v) for v in X_test.shape],
        }
        subjects_summary.append(record)
        print(
            f"[subject {subject}] X={tuple(record['X_shape'])} {record['X_dtype']}, "
            f"y={tuple(record['y_shape'])} {record['y_dtype']} | "
            f"train={tuple(record['cross_session_split']['X_train_shape'])} "
            f"test={tuple(record['cross_session_split']['X_test_shape'])} | "
            f"classes={record['trials_per_class']}",
            flush=True,
        )

    summary = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "config_path": args.config,
        "config": config.as_dict(),
        "label_map": dict(LABEL_MAP),
        "cache_dir": cache_dir,
        "subjects": subjects_summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_markdown(summary, out_dir / "summary.md")

    print("-" * 70)
    print(f"Summary : {(out_dir / 'summary.md').as_posix()}")
    print(f"JSON    : {(out_dir / 'summary.json').as_posix()}")
    print("=" * 70)
    print("RESULT: OK - model-ready epochs built and protocol checks passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 - record the exact error for diagnosis
        print("\n=== PREPROCESSING ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
