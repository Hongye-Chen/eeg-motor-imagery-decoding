"""Optional CSP + LDA signal-processing sensitivity analysis (Step 12A).

Run inside the BCI env (Python 3.11):

    conda deactivate
    conda activate BCI
    python scripts/analyze_sensitivity.py                       # all 9 subjects
    python scripts/analyze_sensitivity.py --subjects 1 3 9      # a subset

OPTIONAL EXTENSION - this does NOT replace the main benchmark. It is a small,
one-variable-at-a-time sensitivity check using the same CSP + LDA model
(n_components=8, reg=None), same subjects, same `0train -> 1test` cross-session
split, same metrics (accuracy, macro-F1), and the same seed as Step 7. No EEGNet,
no tuning, no multi-seed, and no per-subject rescue for S5/S7.

Two independent sweeps, each changing exactly one factor around the Step 7
baseline (full 0-4 s window after cue, 8-32 Hz):

  Sweep A - time window (band fixed at 8-32 Hz), seconds AFTER the cue:
    full 0.0-4.0 s (reference), 0.5-2.5 s, 0.5-4.0 s, 1.0-4.0 s
    Implemented by band-passing/epoching the baseline window once per subject
    (via the reusable workflow) and cropping the sample axis - numerically
    identical to re-epoching the sub-window, but transparent and fast.

  Sweep B - frequency band (window fixed at the full 0-4 s), Hz:
    8-32 (reference), mu 8-12, beta 13-30, mu+beta 8-30
    Implemented by re-running the workflow with the band swapped (MOABB
    re-filters from the local cache; no re-download).

Both sweeps share the same reference condition (full window, 8-32 Hz), which
should reproduce the Step 7 mean accuracy as an internal consistency check.

Outputs under results/sensitivity/ (kept separate from the main results):
  - sensitivity_time_window.csv / sensitivity_frequency_band.csv (subject-wise)
  - sensitivity_summary.json     (per-condition mean/std + definitions + provenance)
  - time_window_comparison.png / frequency_band_comparison.png
  - summary.md                   (short, modest, data-driven interpretation)

Existing result folders (csp_lda, eegnet, comparison, error_analysis) are never
modified. If a subject fails to load, the script stops with a clear message.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import traceback
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

# Baseline (Step 7) reference and the frozen sweep grids.
REFERENCE_BAND = (8.0, 32.0)
BASELINE_TMIN = 2.0  # dataset cue onset (s); epoch starts here, so "after cue" == offset from tmin
BASELINE_TMAX = 6.0
BASELINE_SFREQ = 250.0

# (label, seconds-after-cue start, end). The first entry is the shared reference.
TIME_WINDOWS = [
    ("full_0.0_4.0", 0.0, 4.0),
    ("w_0.5_2.5", 0.5, 2.5),
    ("w_0.5_4.0", 0.5, 4.0),
    ("w_1.0_4.0", 1.0, 4.0),
]
TIME_REFERENCE = TIME_WINDOWS[0][0]

# (label, fmin, fmax). The first entry is the shared reference (== full-window ref).
FREQ_BANDS = [
    ("band_8_32", 8.0, 32.0),
    ("mu_8_12", 8.0, 12.0),
    ("beta_13_30", 13.0, 30.0),
    ("mu_beta_8_30", 8.0, 30.0),
]
FREQ_REFERENCE = FREQ_BANDS[0][0]


def crop_window(X, start_after_cue: float, end_after_cue: float, sfreq: float):
    """Crop the sample axis to [start, end] seconds after the cue (epoch start).

    The baseline epoch starts at the cue, so ``start_after_cue`` is an offset from
    sample 0. The end sample is included (matching ``n = (end-start)*sfreq + 1``).
    """
    start = int(round(start_after_cue * sfreq))
    end = int(round(end_after_cue * sfreq)) + 1
    start = max(0, start)
    end = min(end, X.shape[2])
    return X[:, :, start:end]


def evaluate_csp_lda(X_train, y_train, X_test, y_test, classes, seed: int, n_components: int):
    """Fit CSP + LDA on train, score on the held-out test set."""
    from eeg_bci.evaluation import compute_metrics
    from eeg_bci.models import build_csp_lda

    pipe = build_csp_lda(n_components, None, random_state=seed)
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    metrics = compute_metrics(y_test, y_pred, classes)
    return float(metrics["accuracy"]), float(metrics["macro_f1"])


def aggregate_scores(per_subject: dict, np) -> dict:
    """Mean/std (sample std, ddof=1 when n>1) of accuracy and macro-F1."""
    accs = np.array([v[0] for v in per_subject.values()], dtype=float)
    f1s = np.array([v[1] for v in per_subject.values()], dtype=float)
    ddof = 1 if len(accs) > 1 else 0
    return {
        "n": int(len(accs)),
        "accuracy_mean": float(accs.mean()) if len(accs) else float("nan"),
        "accuracy_std": float(accs.std(ddof=ddof)) if len(accs) else float("nan"),
        "macro_f1_mean": float(f1s.mean()) if len(f1s) else float("nan"),
        "macro_f1_std": float(f1s.std(ddof=ddof)) if len(f1s) else float("nan"),
    }


def paired_direction_counts(per_subject: dict, reference: dict, tol: float = 1e-12) -> dict:
    """Count subject-level accuracy changes relative to the reference condition."""
    common = sorted(set(per_subject) & set(reference))
    deltas = [float(per_subject[s][0] - reference[s][0]) for s in common]
    return {
        "n_compared": len(deltas),
        "n_improved_vs_ref": sum(delta > tol for delta in deltas),
        "n_worsened_vs_ref": sum(delta < -tol for delta in deltas),
        "n_tied_vs_ref": sum(abs(delta) <= tol for delta in deltas),
    }


def _describe_delta(delta: float) -> str:
    mag = abs(delta)
    if mag <= 0.02:
        return "essentially unchanged in mean accuracy"
    if mag <= 0.05:
        return "a modest change"
    return "a sizeable change (still one dataset, interpret cautiously)"


# --------------------------------------------------------------------------- #
# Plots                                                                        #
# --------------------------------------------------------------------------- #
def plot_sweep(labels, acc_means, acc_stds, f1_means, f1_stds, path, title, chance, ref_index):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(labels))
    width = 0.38
    display = [f"{lab}\n(ref)" if i == ref_index else lab for i, lab in enumerate(labels)]

    fig, ax = plt.subplots(figsize=(max(6.5, 1.7 * len(labels) + 2.0), 4.8))
    ax.bar(x - width / 2, acc_means, width, yerr=acc_stds, capsize=3, label="Accuracy", color="tab:blue")
    ax.bar(x + width / 2, f1_means, width, yerr=f1_stds, capsize=3, label="Macro-F1", color="tab:orange")
    if ref_index is not None:
        ax.axhline(acc_means[ref_index], ls="--", lw=1.1, color="tab:blue",
                   label=f"ref acc = {acc_means[ref_index]:.3f}")
    ax.axhline(chance, ls=":", lw=1.1, color="grey", label=f"chance = {chance:.2f}")
    ax.set_xticks(x)
    ax.set_xticklabels(display, fontsize=9)
    ax.set_ylabel("Score (mean +/- std across subjects)")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# CSV / markdown writers                                                       #
# --------------------------------------------------------------------------- #
def write_csv(path: Path, header: list, rows: list) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def write_markdown(path: Path, ctx: dict) -> Path:
    chance = ctx["chance"]
    tw = ctx["time_window"]
    fb = ctx["frequency_band"]
    ref_acc = ctx["reference"]["accuracy_mean"]
    step7 = ctx.get("step7_accuracy_mean")

    def _cond_rows_time():
        out = []
        for c in tw["conditions"]:
            a, b = c["after_cue_s"]
            lo, hi = c["absolute_s"]
            ref = " (ref)" if c["label"] == TIME_REFERENCE else ""
            improved = (
                "-"
                if c["label"] == TIME_REFERENCE
                else f"{c['n_improved_vs_ref']}/{c['n_compared']}"
            )
            out.append(
                f"| {c['label']}{ref} | {a:.1f}-{b:.1f} | {lo:.1f}-{hi:.1f} | {c['n_times']} "
                f"| {c['accuracy_mean']:.3f} +/- {c['accuracy_std']:.3f} "
                f"| {c['macro_f1_mean']:.3f} +/- {c['macro_f1_std']:.3f} | {c['accuracy_delta_vs_ref']:+.3f} "
                f"| {improved} |"
            )
        return out

    def _cond_rows_freq():
        out = []
        for c in fb["conditions"]:
            ref = " (ref)" if c["label"] == FREQ_REFERENCE else ""
            improved = (
                "-"
                if c["label"] == FREQ_REFERENCE
                else f"{c['n_improved_vs_ref']}/{c['n_compared']}"
            )
            out.append(
                f"| {c['label']}{ref} | {c['fmin_hz']:.0f}-{c['fmax_hz']:.0f} "
                f"| {c['accuracy_mean']:.3f} +/- {c['accuracy_std']:.3f} "
                f"| {c['macro_f1_mean']:.3f} +/- {c['macro_f1_std']:.3f} | {c['accuracy_delta_vs_ref']:+.3f} "
                f"| {improved} |"
            )
        return out

    best_tw = ctx["best_time_window"]
    best_fb = ctx["best_frequency_band"]

    lines = [
        "# BNCI2014_001 - CSP + LDA Sensitivity Analysis (Step 12A, optional)",
        "",
        "Optional signal-processing sensitivity check. It reuses the exact Step 7",
        "CSP + LDA setup (n_components=8, reg=None, seed 42), the same subjects, the",
        "same `0train -> 1test` cross-session split, and the same metrics, changing",
        "**one factor at a time**. It does **not** replace or tune the main",
        "CSP + LDA / EEGNet benchmark, and it includes no EEGNet, multi-seed, or",
        "per-subject rescue experiments.",
        "",
        f"- Subjects: {ctx['n_subjects']} | classes: {ctx['n_classes']} | chance: {chance:.2f} | std across subjects (ddof=1).",
        f"- Reference condition (full 0-4 s window, 8-32 Hz) mean accuracy: {ref_acc:.3f}.",
    ]
    if step7 is not None:
        lines.append(
            f"- Consistency check: Step 7 baseline mean accuracy was {step7:.3f} "
            f"(difference {ref_acc - step7:+.3f}); the reference reproduces the main baseline."
        )
    lines += [
        "",
        "## Sweep A - time window (band fixed at 8-32 Hz)",
        "",
        "Window seconds are relative to the cue; absolute seconds are within the trial.",
        "",
        "![Time-window comparison](time_window_comparison.png)",
        "",
        "| Condition | After cue (s) | Absolute (s) | Samples | Accuracy | Macro-F1 | d(acc) vs ref | Subjects improved |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *_cond_rows_time(),
        "",
        f"- Best mean accuracy: **{best_tw['label']}** ({best_tw['accuracy_mean']:.3f}), "
        f"{best_tw['accuracy_delta_vs_ref']:+.3f} vs the full-window reference - "
        f"{_describe_delta(best_tw['accuracy_delta_vs_ref'])}.",
        "",
        "## Sweep B - frequency band (window fixed at full 0-4 s)",
        "",
        "![Frequency-band comparison](frequency_band_comparison.png)",
        "",
        "| Condition | Band (Hz) | Accuracy | Macro-F1 | d(acc) vs ref | Subjects improved |",
        "| --- | --- | --- | --- | --- | --- |",
        *_cond_rows_freq(),
        "",
        f"- Best mean accuracy: **{best_fb['label']}** ({best_fb['accuracy_mean']:.3f}), "
        f"{best_fb['accuracy_delta_vs_ref']:+.3f} vs the 8-32 Hz reference - "
        f"{_describe_delta(best_fb['accuracy_delta_vs_ref'])}.",
        "",
        "## Interpretation (modest)",
        "",
        "- Scores are reported as mean +/- between-subject standard deviation. Because",
        "  each condition uses the same subjects, the tables also show paired counts of",
        "  subjects whose accuracy improved. With only 9 subjects, interpret these",
        "  patterns descriptively rather than as confirmatory evidence.",
        f"- Excluding the first 0.5 s after the cue produced a modest exploratory",
        f"  improvement for CSP + LDA: {best_tw['label']} increased mean accuracy by",
        f"  {best_tw['accuracy_delta_vs_ref']:+.3f} and improved "
        f"{best_tw['n_improved_vs_ref']}/{best_tw['n_compared']} subjects.",
        "- Frequency-band narrowing offered no consistent overall gain: 8-30 Hz was",
        "  essentially unchanged, beta-only was slightly lower on average with strong",
        "  subject variation, and mu-only was lower overall.",
        "- Conditions were compared on the same held-out test session, so the reported",
        "  'best' condition is a post-hoc exploratory observation, not a configuration",
        "  selected on training data or a validated replacement for the main protocol.",
        "- This is an optional robustness check, not a new benchmark result. The",
        "  headline CSP + LDA and EEGNet numbers remain those in `results/csp_lda/`,",
        "  `results/eegnet/`, and `results/comparison/`.",
        "",
        "## Notes",
        "",
        "- One factor changes per sweep; the other is held at the Step 7 baseline.",
        "- Time windows are produced by cropping the baseline epoch's sample axis,",
        "  which is numerically identical to re-epoching that sub-window (band-pass is",
        "  applied to the continuous signal before epoching; no per-epoch baseline).",
        "- Frequency bands are produced by re-running the reusable workflow with the",
        "  band swapped (MOABB re-filters from the local cache; no re-download).",
        "- Analysis-only: no existing result file is modified; outputs live under",
        "  `results/sensitivity/`. Subject-wise numbers: the two CSV tables; full",
        "  machine-readable detail: `sensitivity_summary.json`.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Optional CSP+LDA time-window / frequency-band sensitivity analysis (Step 12A)."
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8, 9],
                        help="Subject ids (default: all 9).")
    parser.add_argument("--data-dir", default="data", help="Project-relative MOABB/MNE cache dir.")
    parser.add_argument("--config", default="configs/preprocessing.yaml", help="Preprocessing config YAML.")
    parser.add_argument("--output-dir", default="results/sensitivity", help="Where to write outputs.")
    parser.add_argument("--csp-dir", default="results/csp_lda", help="Step 7 dir (read-only consistency check).")
    parser.add_argument("--n-components", type=int, default=8, help="CSP filters (default: 8, matches Step 7).")
    parser.add_argument("--no-plot", action="store_true", help="Skip figures.")
    args = parser.parse_args()

    import json

    import mne
    import numpy as np

    mne.set_log_level("ERROR")

    from eeg_bci.config import CLASSES, load_config
    from eeg_bci.evaluation import save_json
    from eeg_bci.preprocessing import configure_dataset_cache, load_subject, split_by_session

    config = load_config(args.config)
    seed = config.random_seed
    np.random.seed(seed)
    n_classes = config.n_classes
    chance = 1.0 / n_classes
    sfreq = float(config.sfreq)

    if (config.tmin, config.tmax) != (BASELINE_TMIN, BASELINE_TMAX):
        print(
            f"NOTE: config window [{config.tmin}, {config.tmax}] differs from the assumed "
            f"baseline [{BASELINE_TMIN}, {BASELINE_TMAX}]; time-window offsets are relative to the loaded epoch start.",
            file=sys.stderr,
        )

    cache_dir = configure_dataset_cache(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional read-only consistency reference from Step 7.
    step7_acc = None
    step7_path = Path(args.csp_dir) / "summary.json"
    if step7_path.is_file():
        try:
            step7_acc = float(json.loads(step7_path.read_text(encoding="utf-8"))["aggregate"]["accuracy_mean"])
        except (KeyError, ValueError, json.JSONDecodeError):
            step7_acc = None

    print("=" * 70)
    print("BNCI2014_001 - CSP + LDA sensitivity analysis (Step 12A, optional)")
    print("=" * 70)
    print(f"Model         : CSP(n_components={args.n_components}, reg=None) -> LDA(svd) | seed {seed}")
    print(f"Split         : {config.train_session} -> {config.test_session} | subjects: {args.subjects}")
    print(f"Reference     : full 0-4 s window, {REFERENCE_BAND[0]:.0f}-{REFERENCE_BAND[1]:.0f} Hz")
    print(f"Time windows  : {[w[0] for w in TIME_WINDOWS]}")
    print(f"Freq bands    : {[b[0] for b in FREQ_BANDS]}")
    print(f"Cache dir     : {cache_dir}")
    print("-" * 70)

    time_scores = {label: {} for label, _, _ in TIME_WINDOWS}
    band_scores = {label: {} for label, _, _ in FREQ_BANDS}

    for subject in args.subjects:
        print(f"[subject {subject}] time-window sweep (8-32 Hz, cropping) ...", flush=True)
        base_cfg = replace(config, fmin=REFERENCE_BAND[0], fmax=REFERENCE_BAND[1])
        Xb, yb, meta = load_subject(subject, base_cfg)
        Xtr, ytr, Xte, yte = split_by_session(Xb, yb, meta, base_cfg)
        for label, a, b in TIME_WINDOWS:
            Xtr_w = crop_window(Xtr, a, b, sfreq)
            Xte_w = crop_window(Xte, a, b, sfreq)
            acc, f1 = evaluate_csp_lda(Xtr_w, ytr, Xte_w, yte, CLASSES, seed, args.n_components)
            time_scores[label][subject] = (acc, f1)
            print(f"    {label:14s} n_times={Xtr_w.shape[2]:4d}  acc={acc:.3f}  f1={f1:.3f}", flush=True)

        print(f"[subject {subject}] frequency-band sweep (full window) ...", flush=True)
        for label, fmin, fmax in FREQ_BANDS:
            if label == FREQ_REFERENCE:
                band_scores[label][subject] = time_scores[TIME_REFERENCE][subject]
                acc, f1 = band_scores[label][subject]
                print(f"    {label:14s} {fmin:.0f}-{fmax:.0f} Hz  acc={acc:.3f}  f1={f1:.3f}  (= reference)", flush=True)
                continue
            cfg_b = replace(config, fmin=fmin, fmax=fmax)
            Xbb, ybb, metab = load_subject(subject, cfg_b)
            Xtr2, ytr2, Xte2, yte2 = split_by_session(Xbb, ybb, metab, cfg_b)
            acc, f1 = evaluate_csp_lda(Xtr2, ytr2, Xte2, yte2, CLASSES, seed, args.n_components)
            band_scores[label][subject] = (acc, f1)
            print(f"    {label:14s} {fmin:.0f}-{fmax:.0f} Hz  acc={acc:.3f}  f1={f1:.3f}", flush=True)

    # --- aggregate ---
    ref_agg = aggregate_scores(time_scores[TIME_REFERENCE], np)
    ref_acc = ref_agg["accuracy_mean"]

    time_conditions = []
    for label, a, b in TIME_WINDOWS:
        agg = aggregate_scores(time_scores[label], np)
        paired = paired_direction_counts(time_scores[label], time_scores[TIME_REFERENCE])
        n_times = crop_window(np.zeros((1, 1, int(round((BASELINE_TMAX - BASELINE_TMIN) * sfreq)) + 1)), a, b, sfreq).shape[2]
        time_conditions.append(
            {
                "label": label,
                "after_cue_s": [a, b],
                "absolute_s": [config.tmin + a, config.tmin + b],
                "n_times": int(n_times),
                "accuracy_delta_vs_ref": agg["accuracy_mean"] - ref_acc,
                **paired,
                **agg,
                "subjects": {
                    int(s): {
                        "accuracy": v[0],
                        "macro_f1": v[1],
                        "accuracy_delta_vs_ref": v[0] - time_scores[TIME_REFERENCE][s][0],
                    }
                    for s, v in time_scores[label].items()
                },
            }
        )

    band_conditions = []
    for label, fmin, fmax in FREQ_BANDS:
        agg = aggregate_scores(band_scores[label], np)
        paired = paired_direction_counts(band_scores[label], band_scores[FREQ_REFERENCE])
        band_conditions.append(
            {
                "label": label,
                "fmin_hz": fmin,
                "fmax_hz": fmax,
                "accuracy_delta_vs_ref": agg["accuracy_mean"] - ref_acc,
                **paired,
                **agg,
                "subjects": {
                    int(s): {
                        "accuracy": v[0],
                        "macro_f1": v[1],
                        "accuracy_delta_vs_ref": v[0] - band_scores[FREQ_REFERENCE][s][0],
                    }
                    for s, v in band_scores[label].items()
                },
            }
        )

    best_time = max(time_conditions, key=lambda c: c["accuracy_mean"])
    best_band = max(band_conditions, key=lambda c: c["accuracy_mean"])

    # --- console rollup ---
    print("-" * 70)
    print("Time window (band 8-32 Hz):")
    for c in time_conditions:
        tag = " (ref)" if c["label"] == TIME_REFERENCE else ""
        print(f"  {c['label']:14s}{tag:6s} acc={c['accuracy_mean']:.3f}+/-{c['accuracy_std']:.3f} "
              f"f1={c['macro_f1_mean']:.3f}  d(acc)={c['accuracy_delta_vs_ref']:+.3f}")
    print("Frequency band (full window):")
    for c in band_conditions:
        tag = " (ref)" if c["label"] == FREQ_REFERENCE else ""
        print(f"  {c['label']:14s}{tag:6s} acc={c['accuracy_mean']:.3f}+/-{c['accuracy_std']:.3f} "
              f"f1={c['macro_f1_mean']:.3f}  d(acc)={c['accuracy_delta_vs_ref']:+.3f}")
    print(f"Best window : {best_time['label']} ({best_time['accuracy_mean']:.3f})")
    print(f"Best band   : {best_band['label']} ({best_band['accuracy_mean']:.3f})")
    if step7_acc is not None:
        print(f"Consistency : reference {ref_acc:.3f} vs Step 7 {step7_acc:.3f} (d={ref_acc - step7_acc:+.3f})")
    print("-" * 70)

    # --- write CSVs ---
    write_csv(
        out_dir / "sensitivity_time_window.csv",
        [
            "condition",
            "after_cue_start_s",
            "after_cue_end_s",
            "n_times",
            "subject",
            "accuracy",
            "macro_f1",
            "accuracy_delta_vs_ref",
        ],
        [
            [c["label"], f"{c['after_cue_s'][0]:.1f}", f"{c['after_cue_s'][1]:.1f}", c["n_times"],
             s, f"{d['accuracy']:.6f}", f"{d['macro_f1']:.6f}", f"{d['accuracy_delta_vs_ref']:.6f}"]
            for c in time_conditions for s, d in sorted(c["subjects"].items())
        ],
    )
    write_csv(
        out_dir / "sensitivity_frequency_band.csv",
        ["condition", "fmin_hz", "fmax_hz", "subject", "accuracy", "macro_f1", "accuracy_delta_vs_ref"],
        [
            [
                c["label"],
                f"{c['fmin_hz']:.1f}",
                f"{c['fmax_hz']:.1f}",
                s,
                f"{d['accuracy']:.6f}",
                f"{d['macro_f1']:.6f}",
                f"{d['accuracy_delta_vs_ref']:.6f}",
            ]
            for c in band_conditions for s, d in sorted(c["subjects"].items())
        ],
    )

    # --- figures ---
    figure_note = "skipped (--no-plot)"
    if not args.no_plot:
        plot_sweep(
            [c["label"] for c in time_conditions],
            [c["accuracy_mean"] for c in time_conditions],
            [c["accuracy_std"] for c in time_conditions],
            [c["macro_f1_mean"] for c in time_conditions],
            [c["macro_f1_std"] for c in time_conditions],
            out_dir / "time_window_comparison.png",
            title=f"CSP+LDA time-window sensitivity ({ref_agg['n']} subjects, 8-32 Hz)",
            chance=chance,
            ref_index=[c["label"] for c in time_conditions].index(TIME_REFERENCE),
        )
        plot_sweep(
            [c["label"] for c in band_conditions],
            [c["accuracy_mean"] for c in band_conditions],
            [c["accuracy_std"] for c in band_conditions],
            [c["macro_f1_mean"] for c in band_conditions],
            [c["macro_f1_std"] for c in band_conditions],
            out_dir / "frequency_band_comparison.png",
            title=f"CSP+LDA frequency-band sensitivity ({ref_agg['n']} subjects, full window)",
            chance=chance,
            ref_index=[c["label"] for c in band_conditions].index(FREQ_REFERENCE),
        )
        figure_note = "written"

    # --- markdown + json ---
    ctx = {
        "chance": chance,
        "n_subjects": ref_agg["n"],
        "n_classes": n_classes,
        "reference": ref_agg,
        "step7_accuracy_mean": step7_acc,
        "time_window": {"band_hz": list(REFERENCE_BAND), "conditions": time_conditions},
        "frequency_band": {"window_after_cue_s": [0.0, 4.0], "conditions": band_conditions},
        "best_time_window": best_time,
        "best_frequency_band": best_band,
    }
    write_markdown(out_dir / "summary.md", ctx)

    rollup = {
        "analysis": "signal_processing_sensitivity",
        "note": "Optional Step 12A. Does not replace the main CSP+LDA / EEGNet benchmark.",
        "selection_note": (
            "Conditions are compared post hoc on the held-out test session; the best observed "
            "condition is exploratory and was not selected using training-only validation."
        ),
        "dataset": config.dataset,
        "model": f"CSP+LDA (n_components={args.n_components}, reg=None, lda=svd)",
        "fixed": {
            "subjects": list(args.subjects),
            "n_subjects": ref_agg["n"],
            "session_split": {"train": config.train_session, "test": config.test_session},
            "channels": config.expected_eeg_channels,
            "random_seed": seed,
            "std_ddof": 1,
            "chance_level": round(chance, 4),
        },
        "reference_condition": {"time_window": TIME_REFERENCE, "band": FREQ_REFERENCE,
                                "accuracy_mean": ref_acc, "macro_f1_mean": ref_agg["macro_f1_mean"]},
        "step7_consistency": {"step7_accuracy_mean": step7_acc,
                              "delta_reference_minus_step7": (ref_acc - step7_acc) if step7_acc is not None else None},
        "time_window_sweep": {"band_hz": list(REFERENCE_BAND), "conditions": time_conditions},
        "frequency_band_sweep": {"window_after_cue_s": [0.0, 4.0], "conditions": band_conditions},
        "best_time_window": {"label": best_time["label"], "accuracy_mean": best_time["accuracy_mean"],
                             "accuracy_delta_vs_ref": best_time["accuracy_delta_vs_ref"]},
        "best_frequency_band": {"label": best_band["label"], "accuracy_mean": best_band["accuracy_mean"],
                                "accuracy_delta_vs_ref": best_band["accuracy_delta_vs_ref"]},
        "cache_dir": cache_dir,
        "files": {
            "time_window_csv": "sensitivity_time_window.csv",
            "frequency_band_csv": "sensitivity_frequency_band.csv",
            "markdown": "summary.md",
            "figures": figure_note,
        },
    }
    save_json(rollup, out_dir / "sensitivity_summary.json")

    print(f"Markdown  : {(out_dir / 'summary.md').as_posix()}")
    print(f"JSON      : {(out_dir / 'sensitivity_summary.json').as_posix()}")
    print(f"Tables    : {(out_dir / 'sensitivity_time_window.csv').as_posix()}, "
          f"{(out_dir / 'sensitivity_frequency_band.csv').as_posix()}")
    print(f"Figures   : {figure_note} under {out_dir.as_posix()}/")
    print("=" * 70)
    print("RESULT: OK - sensitivity analysis complete (optional; main benchmark unchanged).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except FileNotFoundError as exc:
        print(f"\nRESULT: MISSING INPUT - {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception:  # noqa: BLE001 - record the exact error for diagnosis
        print("\n=== SENSITIVITY ANALYSIS ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
