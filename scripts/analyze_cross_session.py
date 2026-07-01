"""Cross-session stability analysis for the CSP + LDA baseline (Step 8).

Run inside the BCI env (Python 3.11):

    conda deactivate
    conda activate BCI
    python scripts/analyze_cross_session.py

This is an ANALYSIS-ONLY step. It does not train, tune, or change anything: it
reads the saved Step 7 CSP + LDA results (which already used the protocol
cross-session split - train on ``0train``, test on the held-out ``1test``
session) and uses the train-CV vs held-out-test gap as a diagnostic proxy for
cross-session transfer.

For every subject it reports:
  - held-out test accuracy and macro-F1 (cross-session),
  - training-session 5-fold CV accuracy (mean +/- std) - a within-session,
    leakage-free reference,
  - generalization gap = train_cv_accuracy_mean - test_accuracy
    (gap > 0: lower held-out-test score than train-CV reference; gap <= 0:
    held-out-test score is at least as high as the train-CV reference).

Each subject is tagged with a transparent, threshold-based pattern so the two
BCI failure modes are separated (raw numbers always take precedence):
  - "session shift"         : high within-session CV but a large positive gap,
  - "weak separability"     : low within-session CV *and* low test accuracy,
  - "small gap / stable transfer": small or negative gap,
  - "moderate"              : anything else.

Inputs (must already exist; produced by scripts/run_csp_lda.py):
  - results/csp_lda/summary.json          (primary source of all subjects)
  - results/csp_lda/subject_scores.csv    (cross-checked if present)
  - results/csp_lda/subject_XX/metrics.json (cross-checked if present)

Outputs under results/csp_lda/:
  - cross_session_gaps.csv     (per-subject gaps + pattern; machine-readable)
  - cross_session_gap.png      (train-CV vs test bars + per-subject gap bars)
  - cross_session_analysis.md  (concise, honest written summary)

No subject is dropped. Weak subjects are documented as part of BCI variability,
not removed. If a required result file is missing the script asks you to run the
Step 7 baseline first - it never retrains here.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

# Transparent tagging thresholds (also printed into the markdown for honesty).
WEAK_CV_THRESHOLD = 0.55
WEAK_TEST_THRESHOLD = 0.50
SHIFT_GAP_THRESHOLD = 0.12
SHIFT_CV_THRESHOLD = 0.65
STABLE_GAP_THRESHOLD = 0.10

_TOL = 1e-6


def classify_pattern(test_acc: float, train_cv_mean: float, gap: float) -> str:
    """Tag a subject's cross-session behaviour with documented thresholds.

    Precedence (first match wins): weak separability -> session shift ->
    small gap / stable transfer -> moderate. The precedence matters: a subject that
    is weak *within* session is labelled by that root cause, not by its gap.
    """
    if train_cv_mean < WEAK_CV_THRESHOLD and test_acc < WEAK_TEST_THRESHOLD:
        return "weak separability"
    if gap >= SHIFT_GAP_THRESHOLD and train_cv_mean >= SHIFT_CV_THRESHOLD:
        return "session shift"
    if gap <= STABLE_GAP_THRESHOLD:
        return "small gap / stable transfer"
    return "moderate"


def load_summary(results_dir: Path) -> dict:
    """Load the required Step 7 summary; instruct (never retrain) if missing."""
    summary_path = results_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Required Step 7 results not found: {summary_path.as_posix()}\n"
            "This analysis reads existing CSP + LDA outputs and does not retrain.\n"
            "Run the Step 7 baseline first, e.g.:\n"
            "    python scripts/run_csp_lda.py --subjects 1 2 3 4 5 6 7 8 9"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not summary.get("subjects"):
        raise ValueError(f"{summary_path.as_posix()} contains no per-subject records.")
    return summary


def build_records(summary: dict) -> list[dict]:
    """Turn the summary's per-subject entries into gap records (sorted by id)."""
    records: list[dict] = []
    for entry in summary["subjects"]:
        test_acc = float(entry["accuracy"])
        cv_mean = float(entry["train_cv_accuracy_mean"])
        cv_std = float(entry["train_cv_accuracy_std"])
        gap = cv_mean - test_acc
        records.append(
            {
                "subject": int(entry["subject"]),
                "test_accuracy": test_acc,
                "test_macro_f1": float(entry["macro_f1"]),
                "train_cv_accuracy_mean": cv_mean,
                "train_cv_accuracy_std": cv_std,
                "chance_level": float(entry.get("chance_level", 0.25)),
                "generalization_gap": gap,
                "pattern": classify_pattern(test_acc, cv_mean, gap),
            }
        )
    records.sort(key=lambda r: r["subject"])
    return records


def cross_check(records: list[dict], results_dir: Path) -> list[str]:
    """Verify the summary agrees with subject_scores.csv and each metrics.json.

    Returns a list of human-readable warnings (empty means everything matched).
    Purely a data-integrity guard; it never alters the analysis.
    """
    warnings: list[str] = []
    by_subject = {r["subject"]: r for r in records}

    scores_path = results_dir / "subject_scores.csv"
    if scores_path.is_file():
        with scores_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                sid = int(float(row["subject"]))
                rec = by_subject.get(sid)
                if rec is None:
                    warnings.append(f"subject_scores.csv has subject {sid} missing from summary.json")
                    continue
                if abs(float(row["accuracy"]) - rec["test_accuracy"]) > _TOL:
                    warnings.append(f"subject {sid:02d}: accuracy differs between summary.json and subject_scores.csv")
                if abs(float(row["train_cv_accuracy_mean"]) - rec["train_cv_accuracy_mean"]) > _TOL:
                    warnings.append(f"subject {sid:02d}: train-CV mean differs between summary.json and subject_scores.csv")
    else:
        warnings.append("subject_scores.csv not found (skipped cross-check).")

    for rec in records:
        sid = rec["subject"]
        metrics_path = results_dir / f"subject_{sid:02d}" / "metrics.json"
        if not metrics_path.is_file():
            warnings.append(f"subject_{sid:02d}/metrics.json not found (skipped cross-check).")
            continue
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        m = data.get("metrics", {})
        cv = data.get("train_cv", {})
        if abs(float(m.get("accuracy", "nan")) - rec["test_accuracy"]) > _TOL:
            warnings.append(f"subject {sid:02d}: accuracy differs between summary.json and metrics.json")
        if abs(float(m.get("macro_f1", "nan")) - rec["test_macro_f1"]) > _TOL:
            warnings.append(f"subject {sid:02d}: macro-F1 differs between summary.json and metrics.json")
        if abs(float(cv.get("accuracy_mean", "nan")) - rec["train_cv_accuracy_mean"]) > _TOL:
            warnings.append(f"subject {sid:02d}: train-CV mean differs between summary.json and metrics.json")
    return warnings


def summarize(records: list[dict], np) -> dict:
    """Aggregate stats + highlight subjects, computed from the gap records."""
    n = len(records)
    ddof = 1 if n > 1 else 0  # sample std across subjects (matches Step 7)

    test_acc = np.array([r["test_accuracy"] for r in records])
    test_f1 = np.array([r["test_macro_f1"] for r in records])
    cv_mean = np.array([r["train_cv_accuracy_mean"] for r in records])
    gaps = np.array([r["generalization_gap"] for r in records])

    aggregate = {
        "n_subjects": n,
        "std_ddof": ddof,
        "test_accuracy_mean": float(test_acc.mean()),
        "test_accuracy_std": float(test_acc.std(ddof=ddof)),
        "test_macro_f1_mean": float(test_f1.mean()),
        "test_macro_f1_std": float(test_f1.std(ddof=ddof)),
        "train_cv_accuracy_mean": float(cv_mean.mean()),
        "train_cv_accuracy_std_across": float(cv_mean.std(ddof=ddof)),
        "gap_mean": float(gaps.mean()),
        "gap_std": float(gaps.std(ddof=ddof)),
    }

    highlights = {
        "strongest_test": max(records, key=lambda r: r["test_accuracy"]),
        "weakest_test": min(records, key=lambda r: r["test_accuracy"]),
        "largest_positive_gap": max(records, key=lambda r: r["generalization_gap"]),
        "most_negative_gap": min(records, key=lambda r: r["generalization_gap"]),
        "smallest_abs_gap": min(records, key=lambda r: abs(r["generalization_gap"])),
    }
    return {"aggregate": aggregate, "highlights": highlights}


def write_gaps_csv(records: list[dict], path: Path) -> Path:
    """Machine-readable per-subject gap table (stable schema for the report)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "subject",
        "test_accuracy",
        "test_macro_f1",
        "train_cv_accuracy_mean",
        "train_cv_accuracy_std",
        "generalization_gap",
        "pattern",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for r in records:
            writer.writerow(
                [
                    r["subject"],
                    f"{r['test_accuracy']:.6f}",
                    f"{r['test_macro_f1']:.6f}",
                    f"{r['train_cv_accuracy_mean']:.6f}",
                    f"{r['train_cv_accuracy_std']:.6f}",
                    f"{r['generalization_gap']:.6f}",
                    r["pattern"],
                ]
            )
    return path


def plot_gaps(records: list[dict], path: Path, *, chance_level: float, mean_gap: float, split_label: str) -> Path:
    """Two-panel figure: (a) train-CV vs held-out test, (b) per-subject gap."""
    import matplotlib
    from matplotlib.patches import Patch

    matplotlib.use("Agg")  # headless / no GUI
    import matplotlib.pyplot as plt
    import numpy as np

    subjects = [f"{r['subject']:02d}" for r in records]
    test_acc = np.array([r["test_accuracy"] for r in records])
    cv_mean = np.array([r["train_cv_accuracy_mean"] for r in records])
    cv_std = np.array([r["train_cv_accuracy_std"] for r in records])
    gaps = np.array([r["generalization_gap"] for r in records])
    n = len(records)
    x = np.arange(n)
    width = 0.38

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(7.0, 1.1 * n + 2.0), 7.8))

    # Panel A: within-session CV vs held-out cross-session test.
    ax1.bar(
        x - width / 2, cv_mean, width, yerr=cv_std, capsize=3,
        label="Train CV (within-session)", color="tab:green",
    )
    ax1.bar(x + width / 2, test_acc, width, label="Held-out test (cross-session)", color="tab:blue")
    ax1.axhline(chance_level, ls=":", lw=1.2, color="grey", label=f"chance = {chance_level:.2f}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(subjects)
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0.0, 1.0)
    ax1.set_title(f"Within-session CV vs held-out test ({split_label})")
    ax1.legend(fontsize=8, ncol=3, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    # Panel B: generalization gap per subject (positive = worse cross-session).
    colors = ["tab:red" if g > 0 else "tab:green" for g in gaps]
    ax2.bar(x, gaps, color=colors)
    ax2.axhline(0.0, color="black", lw=1.0)
    mean_line = ax2.axhline(mean_gap, ls="--", lw=1.2, color="tab:purple", label=f"mean gap = {mean_gap:+.3f}")
    for i, g in enumerate(gaps):
        ax2.text(i, g + (0.006 if g >= 0 else -0.006), f"{g:+.2f}", ha="center",
                 va="bottom" if g >= 0 else "top", fontsize=8)
    pad = 0.08
    ax2.set_ylim(float(gaps.min()) - pad, float(gaps.max()) + pad)
    ax2.set_xticks(x)
    ax2.set_xticklabels(subjects)
    ax2.set_xlabel("Subject")
    ax2.set_ylabel("Generalization gap\n(train CV - test)")
    ax2.set_title("Generalization gap per subject")
    ax2.legend(
        handles=[
            Patch(color="tab:red", label="gap > 0 (worse cross-session)"),
            Patch(color="tab:green", label="gap <= 0 (test >= train-CV ref.)"),
            mean_line,
        ],
        fontsize=8, loc="upper right",
    )
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _pattern_group(records: list[dict], pattern: str) -> list[dict]:
    return [r for r in records if r["pattern"] == pattern]


def _subject_line(r: dict) -> str:
    return (
        f"- Subject {r['subject']:02d}: train CV {r['train_cv_accuracy_mean']:.3f} "
        f"-> test {r['test_accuracy']:.3f} (gap {r['generalization_gap']:+.3f})."
    )


def write_markdown(
    records: list[dict],
    stats: dict,
    path: Path,
    *,
    split_label: str,
    train_session: str,
    test_session: str,
    figure_rel: str | None,
    csv_rel: str,
) -> Path:
    agg = stats["aggregate"]
    hi = stats["highlights"]

    lines = [
        "# BNCI2014_001 - CSP + LDA Cross-Session Stability Analysis",
        "",
        "This document analyses the existing Step 7 CSP + LDA results. Step 7 already",
        f"used the protocol cross-session split: **train on `{train_session}`, test on the",
        f"held-out `{test_session}` session**. Nothing is retrained or tuned here - this",
        "uses the train-CV vs held-out-test gap as a diagnostic proxy for",
        "cross-session transfer.",
        "",
        "## Metric",
        "",
        f"- **Held-out test accuracy / macro-F1**: cross-session performance ({split_label}).",
        "- **Train CV accuracy**: 5-fold stratified accuracy on the training session only",
        "  (within-session, leakage-free reference).",
        "- **Generalization gap** = `train_cv_accuracy_mean - test_accuracy`.",
        "  - gap > 0: held-out test is lower than the train-CV reference.",
        "  - gap <= 0: held-out test is at least as high as the train-CV reference.",
        "",
    ]
    if figure_rel:
        lines += [f"![Cross-session gap]({figure_rel})", ""]

    lines += [
        "## Per-subject stability",
        "",
        "| Subject | Test acc | Test macro-F1 | Train CV acc | Gap (CV - test) | Pattern |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in records:
        lines.append(
            f"| {r['subject']:02d} | {r['test_accuracy']:.3f} | {r['test_macro_f1']:.3f} "
            f"| {r['train_cv_accuracy_mean']:.3f} +/- {r['train_cv_accuracy_std']:.3f} "
            f"| {r['generalization_gap']:+.3f} | {r['pattern']} |"
        )
    lines.append(
        f"| **mean +/- std** | {agg['test_accuracy_mean']:.3f} +/- {agg['test_accuracy_std']:.3f} "
        f"| {agg['test_macro_f1_mean']:.3f} +/- {agg['test_macro_f1_std']:.3f} "
        f"| {agg['train_cv_accuracy_mean']:.3f} +/- {agg['train_cv_accuracy_std_across']:.3f} "
        f"| {agg['gap_mean']:+.3f} +/- {agg['gap_std']:.3f} | - |"
    )

    lines += [
        "",
        "## Highlights",
        "",
        f"- Strongest cross-session test: **subject {hi['strongest_test']['subject']:02d}** "
        f"(acc {hi['strongest_test']['test_accuracy']:.3f}).",
        f"- Weakest cross-session test: **subject {hi['weakest_test']['subject']:02d}** "
        f"(acc {hi['weakest_test']['test_accuracy']:.3f}).",
        f"- Largest positive gap (biggest cross-session drop): **subject "
        f"{hi['largest_positive_gap']['subject']:02d}** (gap {hi['largest_positive_gap']['generalization_gap']:+.3f}).",
        f"- Most negative gap (test >= within-session CV): **subject "
        f"{hi['most_negative_gap']['subject']:02d}** (gap {hi['most_negative_gap']['generalization_gap']:+.3f}).",
        f"- Mean generalization gap across subjects: {agg['gap_mean']:+.3f} +/- {agg['gap_std']:.3f}.",
        "",
        "## Patterns",
        "",
        "Subjects are tagged with the transparent thresholds listed below; the raw",
        "numbers in the table above always take precedence over the label.",
        "",
    ]

    groups = [
        (
            "Session shift (high within-session CV, large positive gap)",
            "session shift",
            "These subjects learn the task well within a session but lose accuracy on "
            "the held-out session: the CSP filters / LDA boundary do not fully transfer "
            "across sessions (cross-session non-stationarity).",
        ),
        (
            "Weak within-subject separability (low CV and low test)",
            "weak separability",
            "Accuracy is low even within a session, so the single 8-32 Hz CSP+LDA setup "
            "does not separate these subjects' classes well; the low test score is not "
            "mainly a transfer problem. Kept and revisited in later error analysis.",
        ),
        (
            "Small gap / stable transfer",
            "small gap / stable transfer",
            "These subjects show a small or negative gap between the training-session "
            "CV reference and the held-out test score. A negative gap means the "
            "held-out test score is higher than the train-CV reference, likely "
            "reflecting split variability or session-specific differences rather "
            "than a true improvement across sessions.",
        ),
        (
            "Moderate (in-between)",
            "moderate",
            "Still-usable cross-session accuracy with a mild drop from the "
            "within-session CV.",
        ),
    ]
    for heading, key, blurb in groups:
        members = _pattern_group(records, key)
        lines += [f"### {heading}", ""]
        if members:
            lines += [_subject_line(r) for r in members]
            lines += ["", blurb, ""]
        else:
            lines += ["- None.", ""]

    lines += [
        "## Tagging thresholds",
        "",
        f"- Weak separability: train CV < {WEAK_CV_THRESHOLD:.2f} and test < {WEAK_TEST_THRESHOLD:.2f}.",
        f"- Session shift: gap >= {SHIFT_GAP_THRESHOLD:.2f} and train CV >= {SHIFT_CV_THRESHOLD:.2f}.",
        f"- Small gap / stable transfer: gap <= {STABLE_GAP_THRESHOLD:.2f}.",
        "- Moderate: none of the above.",
        "- Precedence: weak separability -> session shift -> stable -> moderate.",
        "",
        "## Notes",
        "",
        "- Based entirely on the saved Step 7 CSP + LDA results; no retraining, no",
        "  tuning, and no change to preprocessing, hyperparameters, subject list, or",
        "  session split.",
        "- All subjects are retained. Weak subjects (e.g. subject 05) are documented as",
        "  part of motor-imagery BCI variability and revisited in later error analysis,",
        "  not removed.",
        "- This is an interpretation of the existing cross-session baseline, not a new",
        "  model result.",
        f"- Machine-readable per-subject gaps: `{csv_rel}`.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cross-session stability analysis of the saved CSP+LDA results (Step 8)."
    )
    parser.add_argument("--results-dir", default="results/csp_lda", help="Where Step 7 results live / outputs go.")
    parser.add_argument("--no-plot", action="store_true", help="Skip the cross-session figure.")
    args = parser.parse_args()

    import numpy as np

    results_dir = Path(args.results_dir)
    summary = load_summary(results_dir)

    split = summary.get("session_split", {"train": "0train", "test": "1test"})
    train_session = str(split.get("train", "0train"))
    test_session = str(split.get("test", "1test"))
    split_label = f"{train_session} -> {test_session}"

    records = build_records(summary)
    chance_level = float(records[0]["chance_level"]) if records else 0.25
    warnings = cross_check(records, results_dir)
    stats = summarize(records, np)
    agg = stats["aggregate"]
    hi = stats["highlights"]

    print("=" * 70)
    print("BNCI2014_001 - CSP + LDA cross-session stability analysis (Step 8)")
    print("=" * 70)
    print(f"Source (Step 7): {(results_dir / 'summary.json').as_posix()}")
    print(f"Split (Step 7) : {split_label}  (already cross-session)")
    print(f"Subjects       : {agg['n_subjects']}")
    print("-" * 70)
    for r in records:
        print(
            f"[subject {r['subject']:02d}] test={r['test_accuracy']:.3f} "
            f"cv={r['train_cv_accuracy_mean']:.3f} gap={r['generalization_gap']:+.3f} "
            f"| {r['pattern']}"
        )
    print("-" * 70)
    if warnings:
        print("Integrity check: mismatches / missing files noted below (analysis still valid):")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("Integrity check: summary.json agrees with subject_scores.csv and all metrics.json.")
    print("-" * 70)
    print(f"Strongest test : S{hi['strongest_test']['subject']:02d} ({hi['strongest_test']['test_accuracy']:.3f})")
    print(f"Weakest test   : S{hi['weakest_test']['subject']:02d} ({hi['weakest_test']['test_accuracy']:.3f})")
    print(
        f"Largest gap    : S{hi['largest_positive_gap']['subject']:02d} "
        f"({hi['largest_positive_gap']['generalization_gap']:+.3f})"
    )
    print(
        f"Most neg gap   : S{hi['most_negative_gap']['subject']:02d} "
        f"({hi['most_negative_gap']['generalization_gap']:+.3f})"
    )
    print(f"Mean gap       : {agg['gap_mean']:+.3f} +/- {agg['gap_std']:.3f}")
    print("-" * 70)

    csv_rel = "cross_session_gaps.csv"
    write_gaps_csv(records, results_dir / csv_rel)

    figure_rel = None
    if not args.no_plot:
        figure_rel = "cross_session_gap.png"
        plot_gaps(
            records,
            results_dir / figure_rel,
            chance_level=chance_level,
            mean_gap=agg["gap_mean"],
            split_label=split_label,
        )

    write_markdown(
        records,
        stats,
        results_dir / "cross_session_analysis.md",
        split_label=split_label,
        train_session=train_session,
        test_session=test_session,
        figure_rel=figure_rel,
        csv_rel=csv_rel,
    )

    # Also persist the machine-readable aggregate + highlights next to the report.
    save_obj = {
        "analysis": "cross_session_stability",
        "source_summary": (results_dir / "summary.json").as_posix(),
        "session_split": {"train": train_session, "test": test_session},
        "gap_definition": "train_cv_accuracy_mean - test_accuracy",
        "thresholds": {
            "weak_cv": WEAK_CV_THRESHOLD,
            "weak_test": WEAK_TEST_THRESHOLD,
            "shift_gap": SHIFT_GAP_THRESHOLD,
            "shift_cv": SHIFT_CV_THRESHOLD,
            "stable_gap": STABLE_GAP_THRESHOLD,
        },
        "aggregate": agg,
        "highlights": {k: v["subject"] for k, v in hi.items()},
        "subjects": records,
        "integrity_warnings": warnings,
        "files": {"gaps_csv": csv_rel, "figure_png": figure_rel},
    }
    (results_dir / "cross_session_analysis.json").write_text(
        json.dumps(save_obj, indent=2), encoding="utf-8"
    )

    print(f"Analysis  : {(results_dir / 'cross_session_analysis.md').as_posix()}")
    print(f"JSON      : {(results_dir / 'cross_session_analysis.json').as_posix()}")
    print(f"Gaps CSV  : {(results_dir / csv_rel).as_posix()}")
    if figure_rel:
        print(f"Figure    : {(results_dir / figure_rel).as_posix()}")
    print("=" * 70)
    print("RESULT: OK - cross-session stability analysis complete (see above).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except FileNotFoundError as exc:
        # Missing Step 7 outputs: give a clear, actionable message (no traceback).
        print(f"\nRESULT: MISSING INPUT - {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception:  # noqa: BLE001 - record the exact error for diagnosis
        print("\n=== CROSS-SESSION ANALYSIS ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
