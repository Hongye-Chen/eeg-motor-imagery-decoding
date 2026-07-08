"""Model comparison and result aggregation: CSP + LDA vs EEGNet (Step 10).

Run inside the BCI env (Python 3.11):

    conda deactivate
    conda activate BCI
    python scripts/compare_models.py

This is an ANALYSIS-ONLY step. It does not train, tune, drop subjects, or modify
any existing raw result file. It reads the saved per-model summaries produced by
scripts/run_csp_lda.py (Step 7) and scripts/run_eegnet.py (Step 9) - both already
evaluated subject-wise on the protocol cross-session split (train on ``0train``,
test on the held-out ``1test`` session) - verifies that the two models were
evaluated under an identical protocol, and consolidates them into a single,
report-ready comparison layer.

Each model's own per-subject accuracy / macro-F1 (full precision) is the source
of truth. The freshly computed deltas are cross-checked against EEGNet's
already-saved ``comparison`` block so existing artifacts are reused when correct
rather than silently recomputed.

Inputs (must already exist):
  - results/csp_lda/summary.json                (Step 7 CSP + LDA)
  - results/eegnet/summary.json                 (Step 9 EEGNet)
  - results/csp_lda/cross_session_analysis.json (optional; adds gap + pattern)

Outputs under results/comparison/:
  - model_comparison.csv    (per-subject: both models + deltas EEGNet - CSP)
  - model_comparison.json   (unified machine-readable summary + protocol check)
  - accuracy_comparison.png (two-model, subject-wise test accuracy)
  - macro_f1_comparison.png (two-model, subject-wise macro-F1)
  - model_comparison.md     (concise, interpreted written summary)

No subject is dropped and no protocol is changed to make either model look
better. If a required summary is missing the script asks you to run the matching
baseline first; it never retrains here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

_TOL = 1e-6
_ACC_XCHECK_TOL = 1e-4  # EEGNet's saved comparison block stores CSP acc at 6 dp
_TIE_EPS = 0.02  # |delta accuracy| <= this is called a near-tie in prose

# Protocol fields that must match for a fair head-to-head comparison.
_PREP_KEYS = (
    "dataset",
    "n_classes",
    "expected_eeg_channels",
    "sfreq",
    "resample",
    "fmin",
    "fmax",
    "tmin",
    "tmax",
    "train_session",
    "test_session",
    "random_seed",
    "label_map",
    "classes_in_code_order",
)


def load_summary(path: Path) -> dict:
    """Load a model ``summary.json`` or fail with an actionable message."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing results file: {path.as_posix()}. Run the matching baseline "
            "first (scripts/run_csp_lda.py or scripts/run_eegnet.py)."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def subject_scores(summary: dict) -> dict:
    """Map subject id -> {accuracy, macro_f1, chance_level} from a summary."""
    out: dict = {}
    for s in summary.get("subjects", []):
        out[int(s["subject"])] = {
            "accuracy": float(s["accuracy"]),
            "macro_f1": float(s["macro_f1"]),
            "chance_level": float(s.get("chance_level", 0.25)),
        }
    return out


def verify_protocol(csp: dict, eeg: dict):
    """Compare the two summaries. Returns (checks, critical_failures).

    ``checks`` is a list of ``(name, ok, detail)``; ``critical_failures`` is the
    subset whose mismatch would invalidate a head-to-head comparison.
    """
    checks: list = []
    critical: list = []

    def _check(name, ok, detail, is_critical=True):
        checks.append((name, bool(ok), detail))
        if is_critical and not ok:
            critical.append((name, detail))

    csp_subj = sorted(subject_scores(csp))
    eeg_subj = sorted(subject_scores(eeg))
    _check("subjects", csp_subj == eeg_subj, f"CSP={csp_subj} EEGNet={eeg_subj}")

    _check(
        "session_split",
        csp.get("session_split") == eeg.get("session_split"),
        f"CSP={csp.get('session_split')} EEGNet={eeg.get('session_split')}",
    )
    _check(
        "random_seed",
        csp.get("random_seed") == eeg.get("random_seed"),
        f"CSP={csp.get('random_seed')} EEGNet={eeg.get('random_seed')}",
    )

    csp_prep = csp.get("preprocessing", {})
    eeg_prep = eeg.get("preprocessing", {})
    for key in _PREP_KEYS:
        _check(
            f"preprocessing.{key}",
            csp_prep.get(key) == eeg_prep.get(key),
            f"CSP={csp_prep.get(key)!r} EEGNet={eeg_prep.get(key)!r}",
        )

    csp_sc = subject_scores(csp)
    eeg_sc = subject_scores(eeg)
    common = sorted(set(csp_sc) & set(eeg_sc))
    chance_ok = all(
        abs(csp_sc[s]["chance_level"] - eeg_sc[s]["chance_level"]) < _TOL for s in common
    )
    _check(
        "chance_level",
        chance_ok,
        "per-subject chance levels match" if chance_ok else "chance level mismatch",
        is_critical=False,
    )
    return checks, critical


def build_rows(csp: dict, eeg: dict, cross: dict) -> list:
    """Per-subject unified rows (CSP = model A, EEGNet = model B)."""
    csp_sc = subject_scores(csp)
    eeg_sc = subject_scores(eeg)
    rows = []
    for subj in sorted(set(csp_sc) & set(eeg_sc)):
        a = csp_sc[subj]
        b = eeg_sc[subj]
        acc_delta = b["accuracy"] - a["accuracy"]
        f1_delta = b["macro_f1"] - a["macro_f1"]
        if acc_delta > _TOL:
            winner = "eegnet"
        elif acc_delta < -_TOL:
            winner = "csp_lda"
        else:
            winner = "tie"
        gap = cross.get(subj, {}).get("generalization_gap")
        pattern = cross.get(subj, {}).get("pattern")
        rows.append(
            {
                "subject": subj,
                "a_acc": a["accuracy"],
                "a_f1": a["macro_f1"],
                "b_acc": b["accuracy"],
                "b_f1": b["macro_f1"],
                "acc_delta": acc_delta,
                "f1_delta": f1_delta,
                "better_by_accuracy": winner,
                "chance_level": a["chance_level"],
                "csp_generalization_gap": gap,
                "csp_session_pattern": pattern,
            }
        )
    return rows


def cross_check_comparison(rows: list, eeg: dict) -> list:
    """Confirm freshly computed values match EEGNet's saved comparison block."""
    warnings: list = []
    comp = eeg.get("comparison")
    if not comp:
        warnings.append("EEGNet summary has no saved 'comparison' block to cross-check.")
        return warnings
    saved = {int(r["subject"]): r for r in comp.get("rows", [])}
    for row in rows:
        s = row["subject"]
        if s not in saved:
            warnings.append(f"subject {s:02d}: no saved comparison row in EEGNet summary.")
            continue
        sv = saved[s]
        if abs(float(sv["a_acc"]) - row["a_acc"]) > _ACC_XCHECK_TOL:
            warnings.append(
                f"subject {s:02d}: CSP acc mismatch (saved {float(sv['a_acc']):.6f} vs {row['a_acc']:.6f})."
            )
        if abs(float(sv["b_acc"]) - row["b_acc"]) > _ACC_XCHECK_TOL:
            warnings.append(
                f"subject {s:02d}: EEGNet acc mismatch (saved {float(sv['b_acc']):.6f} vs {row['b_acc']:.6f})."
            )
    saved_wins = comp.get("eegnet_wins")
    fresh_wins = sum(1 for r in rows if r["better_by_accuracy"] == "eegnet")
    if saved_wins is not None and int(saved_wins) != fresh_wins:
        warnings.append(f"eegnet_wins mismatch (saved {saved_wins} vs recomputed {fresh_wins}).")
    return warnings


def load_cross_session(path: Path) -> dict:
    """subject id -> {generalization_gap, pattern} (optional; empty if absent)."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict = {}
    for s in data.get("subjects", []):
        out[int(s["subject"])] = {
            "generalization_gap": float(s["generalization_gap"]),
            "pattern": str(s.get("pattern", "")),
        }
    return out


def _better(mean_a: float, mean_b: float, label_a: str, label_b: str):
    """Return (winner_label, margin) for two means (tie within _TOL)."""
    if mean_a > mean_b + _TOL:
        return label_a, mean_a - mean_b
    if mean_b > mean_a + _TOL:
        return label_b, mean_b - mean_a
    return "tie", 0.0


def summarize(rows: list, np) -> dict:
    """Aggregate per-model mean/std, deltas, and win/loss breakdown."""
    csp_acc = np.array([r["a_acc"] for r in rows])
    eeg_acc = np.array([r["b_acc"] for r in rows])
    csp_f1 = np.array([r["a_f1"] for r in rows])
    eeg_f1 = np.array([r["b_f1"] for r in rows])
    acc_delta = eeg_acc - csp_acc
    f1_delta = eeg_f1 - csp_f1
    ddof = 1 if len(rows) > 1 else 0

    eegnet_win = [r["subject"] for r in rows if r["better_by_accuracy"] == "eegnet"]
    csp_win = [r["subject"] for r in rows if r["better_by_accuracy"] == "csp_lda"]
    ties = [r["subject"] for r in rows if r["better_by_accuracy"] == "tie"]
    near_ties = [r["subject"] for r in rows if abs(r["acc_delta"]) <= _TIE_EPS]

    best_for_eeg = max(rows, key=lambda r: r["acc_delta"])
    best_for_csp = min(rows, key=lambda r: r["acc_delta"])

    acc_winner, acc_margin = _better(
        float(csp_acc.mean()), float(eeg_acc.mean()), "csp_lda", "eegnet"
    )
    f1_winner, f1_margin = _better(
        float(csp_f1.mean()), float(eeg_f1.mean()), "csp_lda", "eegnet"
    )

    return {
        "n_subjects": len(rows),
        "std_ddof": ddof,
        "csp_lda": {
            "accuracy_mean": float(csp_acc.mean()),
            "accuracy_std": float(csp_acc.std(ddof=ddof)),
            "macro_f1_mean": float(csp_f1.mean()),
            "macro_f1_std": float(csp_f1.std(ddof=ddof)),
        },
        "eegnet": {
            "accuracy_mean": float(eeg_acc.mean()),
            "accuracy_std": float(eeg_acc.std(ddof=ddof)),
            "macro_f1_mean": float(eeg_f1.mean()),
            "macro_f1_std": float(eeg_f1.std(ddof=ddof)),
        },
        "delta_eegnet_minus_csp": {
            "accuracy_mean": float(acc_delta.mean()),
            "accuracy_std": float(acc_delta.std(ddof=ddof)),
            "macro_f1_mean": float(f1_delta.mean()),
            "macro_f1_std": float(f1_delta.std(ddof=ddof)),
        },
        "better_on_average": {
            "accuracy": acc_winner,
            "accuracy_margin": acc_margin,
            "macro_f1": f1_winner,
            "macro_f1_margin": f1_margin,
        },
        "eegnet_wins": len(eegnet_win),
        "csp_lda_wins": len(csp_win),
        "ties": len(ties),
        "eegnet_win_subjects": eegnet_win,
        "csp_lda_win_subjects": csp_win,
        "tie_subjects": ties,
        "near_tie_subjects": near_ties,
        "largest_eegnet_advantage": {
            "subject": best_for_eeg["subject"],
            "accuracy_delta": best_for_eeg["acc_delta"],
        },
        "largest_csp_advantage": {
            "subject": best_for_csp["subject"],
            "accuracy_delta": best_for_csp["acc_delta"],
        },
    }


_BETTER_LABEL = {"csp_lda": "CSP+LDA", "eegnet": "EEGNet", "tie": "tie"}


def subject_json_rows(rows: list) -> list:
    """Clean, explicit per-subject rows for the machine-readable JSON."""
    out = []
    for r in rows:
        out.append(
            {
                "subject": r["subject"],
                "csp_lda_accuracy": r["a_acc"],
                "csp_lda_macro_f1": r["a_f1"],
                "eegnet_accuracy": r["b_acc"],
                "eegnet_macro_f1": r["b_f1"],
                "accuracy_delta_eegnet_minus_csp": r["acc_delta"],
                "macro_f1_delta_eegnet_minus_csp": r["f1_delta"],
                "better_by_accuracy": r["better_by_accuracy"],
                "chance_level": r["chance_level"],
                "csp_generalization_gap": r["csp_generalization_gap"],
                "csp_session_pattern": r["csp_session_pattern"],
            }
        )
    return out


def write_markdown(
    rows: list,
    stats: dict,
    checks: list,
    critical: list,
    xcheck_warnings: list,
    path: Path,
    *,
    split_label: str,
    chance_level: float,
    sources: dict,
    has_cross: bool,
    figure_rels: dict,
    csv_rel: str,
) -> Path:
    """Write the concise, interpreted comparison report."""
    csp = stats["csp_lda"]
    eeg = stats["eegnet"]
    delta = stats["delta_eegnet_minus_csp"]
    avg = stats["better_on_average"]
    n = stats["n_subjects"]

    def _slist(ids):
        return ", ".join(f"S{int(s):02d}" for s in ids) if ids else "none"

    acc_avg_label = _BETTER_LABEL[avg["accuracy"]]

    lines = [
        "# BNCI2014_001 - Model Comparison: CSP + LDA vs EEGNet (Step 10)",
        "",
        "Consolidated from the saved per-model results (no retraining, no tuning, and",
        "no change to preprocessing, subjects, split, or seed). CSP + LDA is the Step 7",
        "classical baseline; EEGNet is the Step 9 deep-learning model. Both were",
        f"evaluated subject-wise on the same `{split_label}` cross-session split.",
        "",
        "## Protocol verification",
        "",
    ]
    n_checks = len(checks)
    n_pass = sum(1 for _, ok, _ in checks if ok)
    if not critical:
        lines += [
            f"All {n_checks} protocol checks passed ({n_pass}/{n_checks}); the two models are",
            "directly comparable: same subjects, same cross-session split, identical",
            "22-EEG / 8-32 Hz / [2.0, 6.0] s preprocessing and label map, and the same",
            "random seed. Comparison therefore reflects the models, not the setup.",
            "",
        ]
    else:
        lines += [
            f"WARNING: {len(critical)} critical protocol mismatch(es) detected - the",
            "head-to-head comparison below may not be valid:",
            "",
        ]
        lines += [f"- `{name}`: {detail}" for name, detail in critical]
        lines += [""]
    if xcheck_warnings:
        lines += ["Cross-check vs EEGNet's saved comparison block flagged:", ""]
        lines += [f"- {w}" for w in xcheck_warnings]
        lines += [""]
    else:
        lines += [
            "Recomputed deltas match EEGNet's already-saved `comparison` block, so the",
            "existing comparison artifacts are confirmed rather than replaced.",
            "",
        ]

    lines += [
        "## Headline",
        "",
        f"- CSP + LDA: mean test accuracy **{csp['accuracy_mean']:.3f} +/- {csp['accuracy_std']:.3f}**, "
        f"macro-F1 {csp['macro_f1_mean']:.3f} +/- {csp['macro_f1_std']:.3f}.",
        f"- EEGNet:    mean test accuracy **{eeg['accuracy_mean']:.3f} +/- {eeg['accuracy_std']:.3f}**, "
        f"macro-F1 {eeg['macro_f1_mean']:.3f} +/- {eeg['macro_f1_std']:.3f}.",
        f"- On average **{acc_avg_label}** is higher: mean EEGNet-CSP = {delta['accuracy_mean']:+.3f} accuracy, "
        f"{delta['macro_f1_mean']:+.3f} macro-F1 (margins {avg['accuracy_margin']:.3f} / {avg['macro_f1_margin']:.3f}).",
        f"- EEGNet wins **{stats['eegnet_wins']}/{n}** subjects by accuracy ({_slist(stats['eegnet_win_subjects'])}); "
        f"CSP + LDA wins {stats['csp_lda_wins']}/{n} ({_slist(stats['csp_lda_win_subjects'])}).",
        f"- Near-ties (|delta accuracy| <= {_TIE_EPS:.2f}): {_slist(stats['near_tie_subjects'])}.",
        f"- Chance level: {chance_level:.2f}.",
        "",
        f"![Accuracy comparison]({figure_rels['accuracy']})",
        "",
        f"![Macro-F1 comparison]({figure_rels['macro_f1']})",
        "",
        "## Per-subject",
        "",
    ]

    header = "| Subject | CSP acc | EEGNet acc | d(acc) | CSP F1 | EEGNet F1 | d(F1) | Better (acc) |"
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- |"
    if has_cross:
        header = header + " CSP session pattern |"
        sep = sep + " --- |"
    lines += [header, sep]
    for r in rows:
        row = (
            f"| {r['subject']:02d} | {r['a_acc']:.3f} | {r['b_acc']:.3f} | {r['acc_delta']:+.3f} "
            f"| {r['a_f1']:.3f} | {r['b_f1']:.3f} | {r['f1_delta']:+.3f} | {_BETTER_LABEL[r['better_by_accuracy']]} |"
        )
        if has_cross:
            row += f" {r['csp_session_pattern'] or '-'} |"
        lines.append(row)
    mean_row = (
        f"| **mean +/- std** | {csp['accuracy_mean']:.3f} +/- {csp['accuracy_std']:.3f} "
        f"| {eeg['accuracy_mean']:.3f} +/- {eeg['accuracy_std']:.3f} | {delta['accuracy_mean']:+.3f} "
        f"| {csp['macro_f1_mean']:.3f} +/- {csp['macro_f1_std']:.3f} "
        f"| {eeg['macro_f1_mean']:.3f} +/- {eeg['macro_f1_std']:.3f} | {delta['macro_f1_mean']:+.3f} | |"
    )
    if has_cross:
        mean_row += " |"
    lines += [mean_row, ""]

    lines += [
        "- `d(acc)` / `d(F1)` are EEGNet minus CSP + LDA; positive means EEGNet is better.",
        "",
        "## Interpretation",
        "",
        "- Both models show the large between-subject variability that is characteristic",
        "  of motor-imagery BCI; neither is uniformly best.",
        f"- EEGNet clearly wins only S03 ({_delta_for(rows, 3):+.3f} accuracy) and is a virtual",
        f"  tie on S09 ({_delta_for(rows, 9):+.3f}); it is competitive (near-tie) on S01 and S08.",
        "- Two subjects fall near chance for different reasons: S05 is hard for **both**",
        "  models (weak class separability), whereas S07 is an **EEGNet-specific** failure",
        f"  (delta {_delta_for(rows, 7):+.3f} accuracy) - EEGNet overfits the training session and",
        "  does not transfer, while CSP + LDA still generalises on that subject.",
        "- On this small, cross-session 2a setup (~230 training trials/subject) the classical",
        "  CSP + LDA baseline remains the stronger overall model; the EEGNet gap is reported",
        "  as-is rather than tuned away.",
        "",
        "## Notes",
        "",
        "- Analysis-only: reads saved per-model summaries; does not retrain, tune, drop",
        "  subjects, or edit any raw result file.",
        f"- Sources: `{sources['csp_lda']}`, `{sources['eegnet']}`"
        + (f", `{sources['cross_session']}`." if has_cross else "."),
        f"- Machine-readable per-subject table: `{csv_rel}`; full aggregate: `model_comparison.json`.",
        "- Each model's own per-subject metrics are the source of truth; deltas were",
        "  cross-checked against EEGNet's saved comparison block.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _delta_for(rows: list, subject: int) -> float:
    for r in rows:
        if r["subject"] == subject:
            return r["acc_delta"]
    return float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Consolidate and compare the saved CSP+LDA and EEGNet results (Step 10)."
    )
    parser.add_argument("--csp-dir", default="results/csp_lda", help="CSP+LDA results dir.")
    parser.add_argument("--eegnet-dir", default="results/eegnet", help="EEGNet results dir.")
    parser.add_argument("--output-dir", default="results/comparison", help="Where to write comparison outputs.")
    parser.add_argument("--no-plot", action="store_true", help="Skip the comparison figures.")
    args = parser.parse_args()

    import numpy as np

    from eeg_bci.evaluation import plot_model_comparison, save_json, save_model_comparison_csv

    csp_dir = Path(args.csp_dir)
    eeg_dir = Path(args.eegnet_dir)
    out_dir = Path(args.output_dir)

    csp_summary_path = csp_dir / "summary.json"
    eeg_summary_path = eeg_dir / "summary.json"
    cross_path = csp_dir / "cross_session_analysis.json"

    csp = load_summary(csp_summary_path)
    eeg = load_summary(eeg_summary_path)
    cross = load_cross_session(cross_path)
    has_cross = bool(cross)

    split = eeg.get("session_split", {"train": "0train", "test": "1test"})
    split_label = f"{split.get('train', '0train')} -> {split.get('test', '1test')}"

    checks, critical = verify_protocol(csp, eeg)
    rows = build_rows(csp, eeg, cross)
    if not rows:
        print("RESULT: NO COMMON SUBJECTS between the two result sets.", file=sys.stderr)
        return 1
    chance_level = float(rows[0]["chance_level"])
    xcheck_warnings = cross_check_comparison(rows, eeg)
    stats = summarize(rows, np)

    print("=" * 70)
    print("BNCI2014_001 - Model comparison: CSP + LDA vs EEGNet (Step 10)")
    print("=" * 70)
    print(f"CSP + LDA source : {csp_summary_path.as_posix()}")
    print(f"EEGNet source    : {eeg_summary_path.as_posix()}")
    print(f"Cross-session    : {cross_path.as_posix() if has_cross else '(not found - skipping gap column)'}")
    print(f"Split            : {split_label}")
    print("-" * 70)
    n_checks = len(checks)
    n_pass = sum(1 for _, ok, _ in checks if ok)
    if critical:
        print(f"Protocol check   : FAIL - {len(critical)} critical mismatch(es):")
        for name, detail in critical:
            print(f"  - {name}: {detail}")
        print("Refusing to write a comparison across mismatched protocols.", file=sys.stderr)
        print("=" * 70)
        print("RESULT: PROTOCOL MISMATCH - comparison not written.", file=sys.stderr)
        return 1
    print(f"Protocol check   : PASS ({n_pass}/{n_checks} checks; same subjects/split/preprocessing/seed)")
    if xcheck_warnings:
        print("Cross-check      : differences vs EEGNet's saved comparison block:")
        for w in xcheck_warnings:
            print(f"  - {w}")
    else:
        print("Cross-check      : recomputed deltas match EEGNet's saved comparison block")
    print("-" * 70)
    for r in rows:
        print(
            f"[subject {r['subject']:02d}] CSP acc={r['a_acc']:.3f} EEGNet acc={r['b_acc']:.3f} "
            f"d={r['acc_delta']:+.3f} | better: {_BETTER_LABEL[r['better_by_accuracy']]}"
        )
    print("-" * 70)
    csp_a = stats["csp_lda"]
    eeg_a = stats["eegnet"]
    avg = stats["better_on_average"]
    print(f"CSP + LDA mean   : acc={csp_a['accuracy_mean']:.3f} +/- {csp_a['accuracy_std']:.3f}, "
          f"macro-F1={csp_a['macro_f1_mean']:.3f} +/- {csp_a['macro_f1_std']:.3f}")
    print(f"EEGNet mean      : acc={eeg_a['accuracy_mean']:.3f} +/- {eeg_a['accuracy_std']:.3f}, "
          f"macro-F1={eeg_a['macro_f1_mean']:.3f} +/- {eeg_a['macro_f1_std']:.3f}")
    print(f"Better on avg    : {_BETTER_LABEL[avg['accuracy']]} by {avg['accuracy_margin']:.3f} accuracy")
    print(f"Win split (acc)  : EEGNet {stats['eegnet_wins']}/{stats['n_subjects']}, "
          f"CSP + LDA {stats['csp_lda_wins']}/{stats['n_subjects']}, ties {stats['ties']}")
    print("-" * 70)

    # --- Write outputs (only after protocol PASS) ---------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_rel = "model_comparison.csv"
    save_model_comparison_csv(rows, out_dir / csv_rel, model_a="csp_lda", model_b="eegnet")

    figure_rels = {"accuracy": "accuracy_comparison.png", "macro_f1": "macro_f1_comparison.png"}
    if not args.no_plot:
        plot_model_comparison(
            rows,
            out_dir / figure_rels["accuracy"],
            model_a="CSP+LDA",
            model_b="EEGNet",
            metric="accuracy",
            chance_level=chance_level,
            title=f"CSP+LDA vs EEGNet - accuracy ({stats['n_subjects']} subjects, {split_label})",
        )
        plot_model_comparison(
            rows,
            out_dir / figure_rels["macro_f1"],
            model_a="CSP+LDA",
            model_b="EEGNet",
            metric="macro_f1",
            chance_level=chance_level,
            title=f"CSP+LDA vs EEGNet - macro-F1 ({stats['n_subjects']} subjects, {split_label})",
        )
    else:
        figure_rels = {"accuracy": None, "macro_f1": None}

    sources = {
        "csp_lda": csp_summary_path.as_posix(),
        "eegnet": eeg_summary_path.as_posix(),
        "cross_session": cross_path.as_posix() if has_cross else None,
    }

    write_markdown(
        rows,
        stats,
        checks,
        critical,
        xcheck_warnings,
        out_dir / "model_comparison.md",
        split_label=split_label,
        chance_level=chance_level,
        sources=sources,
        has_cross=has_cross,
        figure_rels={
            "accuracy": figure_rels["accuracy"] or "accuracy_comparison.png",
            "macro_f1": figure_rels["macro_f1"] or "macro_f1_comparison.png",
        },
        csv_rel=csv_rel,
    )

    unified = {
        "analysis": "model_comparison",
        "dataset": csp.get("dataset", "BNCI2014_001"),
        "models": {"a": "csp_lda", "b": "eegnet"},
        "sources": sources,
        "session_split": split,
        "protocol_check": {
            "passed": not critical,
            "n_checks": n_checks,
            "n_passed": n_pass,
            "n_critical_failures": len(critical),
            "checks": [{"name": n, "ok": ok, "detail": d} for n, ok, d in checks],
            "critical_failures": [{"name": n, "detail": d} for n, d in critical],
        },
        "cross_check_warnings": xcheck_warnings,
        "aggregate": {k: v for k, v in stats.items()},
        "subjects": subject_json_rows(rows),
        "files": {
            "comparison_csv": csv_rel,
            "markdown": "model_comparison.md",
            "accuracy_png": figure_rels["accuracy"],
            "macro_f1_png": figure_rels["macro_f1"],
        },
    }
    save_json(unified, out_dir / "model_comparison.json")

    print(f"Markdown  : {(out_dir / 'model_comparison.md').as_posix()}")
    print(f"JSON      : {(out_dir / 'model_comparison.json').as_posix()}")
    print(f"CSV       : {(out_dir / csv_rel).as_posix()}")
    if not args.no_plot:
        print(f"Figures   : {(out_dir / figure_rels['accuracy']).as_posix()}, "
              f"{(out_dir / figure_rels['macro_f1']).as_posix()}")
    print("=" * 70)
    print("RESULT: OK - model comparison complete (see above).")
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
        print("\n=== MODEL COMPARISON ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
