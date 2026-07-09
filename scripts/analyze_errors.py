"""Error analysis and confusion-matrix study for CSP + LDA vs EEGNet (Step 11).

Run inside the BCI env (Python 3.11):

    conda deactivate
    conda activate BCI
    python scripts/analyze_errors.py

This is an ANALYSIS-ONLY step. It does not train, tune, drop subjects, or modify
any existing file under results/csp_lda, results/eegnet, or results/comparison. It
reads the saved per-subject predictions, metrics, and confusion matrices (plus the
Step 8 cross-session gaps) and produces an error-analysis layer beyond raw
accuracy: subject difficulty ranking, pooled class-confusion patterns, a per-class
CSP-vs-EEGNet comparison, a trial-level agreement study, and a focused Subject-7
EEGNet failure case study.

Inputs (must already exist):
  - results/csp_lda/summary.json + subject_XX/{metrics.json, predictions.csv}
  - results/eegnet/summary.json + subject_XX/{metrics.json, predictions.csv,
    training_log.csv}
  - results/csp_lda/cross_session_analysis.json   (Step 8 gaps; reused, not recomputed)

Outputs under results/error_analysis/:
  - summary.md                     (concise, honest, review-ready result artifact)
  - error_analysis.json            (machine-readable rollup)
  - subject_ranking.csv            (per-subject accuracy, delta, Step 8 gap/pattern, ranks)
  - perclass_f1_by_model.csv       (mean per-class F1 per model + delta)
  - confusion_pooled_csp_lda.csv   (pooled 4x4 counts; rows = true, cols = pred)
  - confusion_pooled_eegnet.csv    (pooled 4x4 counts; rows = true, cols = pred)
  - model_agreement.csv            (per-subject CSP/EEGNet agreement breakdown)
  - pooled_confusion_csp_lda.png / pooled_confusion_eegnet.png
  - perclass_f1_comparison.png
  - subject_accuracy_diff.png
  - s7_confusion_side_by_side.png
  - s7_eegnet_training_curve.png

No subject is dropped and no conclusion is invented: every statement is backed by
the saved numbers. If a required file is missing the script asks you to run the
matching baseline first; it never retrains here.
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

DEFAULT_CLASSES = ("left_hand", "right_hand", "feet", "tongue")
S7 = 7  # focused case-study subject


# --------------------------------------------------------------------------- #
# Loading (read-only)                                                          #
# --------------------------------------------------------------------------- #
def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing results file: {path.as_posix()}. Run the matching baseline "
            "first (scripts/run_csp_lda.py or scripts/run_eegnet.py)."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def get_classes(summary: dict) -> list:
    classes = summary.get("preprocessing", {}).get("classes_in_code_order")
    return [str(c) for c in classes] if classes else list(DEFAULT_CLASSES)


def load_model(model_dir: Path) -> dict:
    """Load a model's summary + per-subject metrics (accuracy, F1, per-class, CM)."""
    summary = load_json(model_dir / "summary.json")
    subjects: dict = {}
    for entry in summary.get("subjects", []):
        sid = int(entry["subject"])
        mpath = model_dir / f"subject_{sid:02d}" / "metrics.json"
        if mpath.is_file():
            met = load_json(mpath).get("metrics", {})
            subjects[sid] = {
                "accuracy": float(met.get("accuracy", entry["accuracy"])),
                "macro_f1": float(met.get("macro_f1", entry["macro_f1"])),
                "per_class_f1": met.get("per_class_f1"),
                "confusion_matrix": met.get("confusion_matrix"),
            }
        else:
            subjects[sid] = {
                "accuracy": float(entry["accuracy"]),
                "macro_f1": float(entry["macro_f1"]),
                "per_class_f1": None,
                "confusion_matrix": None,
            }
    return {"summary": summary, "subjects": subjects}


def load_predictions(model_dir: Path, subject: int):
    """Return (y_true_codes, y_pred_codes) or None if the file is absent."""
    path = model_dir / f"subject_{subject:02d}" / "predictions.csv"
    if not path.is_file():
        return None
    y_true, y_pred = [], []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            y_true.append(int(row["y_true_code"]))
            y_pred.append(int(row["y_pred_code"]))
    return y_true, y_pred


def load_cross_session(path: Path) -> dict:
    """subject -> {gap, pattern} from Step 8 (empty if the file is absent)."""
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        int(s["subject"]): {
            "gap": float(s["generalization_gap"]),
            "pattern": str(s.get("pattern", "")),
        }
        for s in data.get("subjects", [])
    }


def read_training_log(path: Path) -> list:
    hist = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            hist.append(
                {
                    "epoch": int(row["epoch"]),
                    "train_loss": float(row["train_loss"]),
                    "train_acc": float(row["train_acc"]),
                    "val_loss": float(row["val_loss"]),
                    "val_acc": float(row["val_acc"]),
                }
            )
    return hist


# --------------------------------------------------------------------------- #
# Analysis                                                                     #
# --------------------------------------------------------------------------- #
def rank_subjects(subjects: dict) -> list:
    rows = [
        {"subject": sid, "accuracy": d["accuracy"], "macro_f1": d["macro_f1"]}
        for sid, d in subjects.items()
    ]
    rows.sort(key=lambda r: r["accuracy"], reverse=True)
    return rows


def pool_confusion(subjects: dict, n_classes: int, np):
    pooled = np.zeros((n_classes, n_classes), dtype=int)
    used = 0
    for d in subjects.values():
        cm = d.get("confusion_matrix")
        if cm is None:
            continue
        pooled += np.asarray(cm, dtype=int)
        used += 1
    return pooled, used


def confusion_pairs(pooled, classes, np, top: int = 3):
    n = len(classes)
    row_sums = pooled.sum(axis=1)
    directed = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            directed.append(
                {
                    "true": classes[i],
                    "pred": classes[j],
                    "count": int(pooled[i, j]),
                    "rate_of_true_class": float(pooled[i, j] / row_sums[i]) if row_sums[i] else 0.0,
                }
            )
    directed.sort(key=lambda d: d["count"], reverse=True)

    symmetric = []
    for i in range(n):
        for j in range(i + 1, n):
            symmetric.append(
                {
                    "class_a": classes[i],
                    "class_b": classes[j],
                    "count": int(pooled[i, j] + pooled[j, i]),
                }
            )
    symmetric.sort(key=lambda d: d["count"], reverse=True)
    return directed[:top], symmetric


def perclass_f1_table(csp_subjects: dict, eeg_subjects: dict, classes: list, np) -> list:
    rows = []
    for c in classes:
        csp_vals = [d["per_class_f1"][c] for d in csp_subjects.values() if d.get("per_class_f1")]
        eeg_vals = [d["per_class_f1"][c] for d in eeg_subjects.values() if d.get("per_class_f1")]
        csp_mean = float(np.mean(csp_vals)) if csp_vals else float("nan")
        eeg_mean = float(np.mean(eeg_vals)) if eeg_vals else float("nan")
        rows.append(
            {
                "class": c,
                "csp_lda_mean_f1": csp_mean,
                "eegnet_mean_f1": eeg_mean,
                "delta_eegnet_minus_csp": eeg_mean - csp_mean,
            }
        )
    return rows


def agreement_analysis(csp_dir: Path, eeg_dir: Path, subjects: list, np):
    per_subject = []
    warnings = []
    tot = {"n": 0, "agree": 0, "both_correct": 0, "both_wrong": 0, "only_csp": 0, "only_eeg": 0}
    for sid in subjects:
        csp = load_predictions(csp_dir, sid)
        eeg = load_predictions(eeg_dir, sid)
        if csp is None or eeg is None:
            warnings.append(f"subject {sid:02d}: predictions.csv missing; skipped in agreement.")
            continue
        yt_c, yp_c = csp
        yt_e, yp_e = eeg
        if yt_c != yt_e:
            warnings.append(f"subject {sid:02d}: y_true order differs between models; skipped.")
            continue
        yt = np.asarray(yt_c)
        pc = np.asarray(yp_c)
        pe = np.asarray(yp_e)
        n = int(len(yt))
        agree = int(np.sum(pc == pe))
        both_correct = int(np.sum((pc == yt) & (pe == yt)))
        both_wrong = int(np.sum((pc != yt) & (pe != yt)))
        only_csp = int(np.sum((pc == yt) & (pe != yt)))
        only_eeg = int(np.sum((pc != yt) & (pe == yt)))
        per_subject.append(
            {
                "subject": sid,
                "n_trials": n,
                "agreement_rate": agree / n,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
                "only_csp_correct": only_csp,
                "only_eegnet_correct": only_eeg,
            }
        )
        tot["n"] += n
        tot["agree"] += agree
        tot["both_correct"] += both_correct
        tot["both_wrong"] += both_wrong
        tot["only_csp"] += only_csp
        tot["only_eeg"] += only_eeg

    aggregate = None
    if tot["n"]:
        aggregate = {
            "n_trials": tot["n"],
            "agreement_rate": tot["agree"] / tot["n"],
            "both_correct_rate": tot["both_correct"] / tot["n"],
            "both_wrong_rate": tot["both_wrong"] / tot["n"],
            "only_csp_correct_rate": tot["only_csp"] / tot["n"],
            "only_eegnet_correct_rate": tot["only_eeg"] / tot["n"],
        }
    return per_subject, aggregate, warnings


def build_s7_case(csp_dir: Path, eeg_dir: Path, cross: dict, subject: int = S7) -> dict:
    csp_met = load_json(csp_dir / f"subject_{subject:02d}" / "metrics.json")["metrics"]
    eeg_json = load_json(eeg_dir / f"subject_{subject:02d}" / "metrics.json")
    eeg_met = eeg_json["metrics"]
    log_path = eeg_dir / f"subject_{subject:02d}" / "training_log.csv"
    return {
        "subject": subject,
        "csp": {
            "accuracy": csp_met["accuracy"],
            "macro_f1": csp_met["macro_f1"],
            "per_class_f1": csp_met["per_class_f1"],
            "confusion_matrix": csp_met["confusion_matrix"],
        },
        "eegnet": {
            "accuracy": eeg_met["accuracy"],
            "macro_f1": eeg_met["macro_f1"],
            "per_class_f1": eeg_met["per_class_f1"],
            "confusion_matrix": eeg_met["confusion_matrix"],
            "training": eeg_json.get("training", {}),
        },
        "cross_session": cross.get(subject, {}),
        "history": read_training_log(log_path) if log_path.is_file() else [],
    }


# --------------------------------------------------------------------------- #
# Plots (self-contained; matplotlib Agg)                                       #
# --------------------------------------------------------------------------- #
def plot_perclass_f1(classes, csp_vals, eeg_vals, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(classes))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(6.0, 1.4 * len(classes) + 2.0), 4.6))
    ax.bar(x - width / 2, csp_vals, width, label="CSP+LDA", color="tab:blue")
    ax.bar(x + width / 2, eeg_vals, width, label="EEGNet", color="tab:red")
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=20, ha="right")
    ax.set_ylabel("Mean per-class F1 (across subjects)")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_subject_accuracy_diff(subjects, deltas, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(subjects))
    colors = ["tab:green" if d > 0 else "tab:red" for d in deltas]
    fig, ax = plt.subplots(figsize=(max(6.0, 1.05 * len(subjects) + 2.0), 4.4))
    ax.bar(x, deltas, color=colors)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(s):02d}" for s in subjects])
    ax.set_xlabel("Subject")
    ax.set_ylabel("EEGNet - CSP+LDA test accuracy")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for xi, d in zip(x, deltas):
        ax.text(xi, d + (0.01 if d >= 0 else -0.01), f"{d:+.2f}", ha="center",
                va="bottom" if d >= 0 else "top", fontsize=8)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_two_confusions(cm_a, cm_b, classes, title_a, title_b, path, suptitle):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    def _norm(cm):
        cm = np.asarray(cm, dtype=float)
        row_sums = cm.sum(axis=1, keepdims=True)
        return np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)

    n = len(classes)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9))
    for ax, cm, title in ((axes[0], cm_a, title_a), (axes[1], cm_b, title_b)):
        norm = _norm(cm)
        counts = np.asarray(cm, dtype=int)
        im = ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(classes, rotation=45, ha="right")
        ax.set_yticklabels(classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(title)
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{int(counts[i, j])}\n{norm[i, j] * 100:.0f}%", ha="center",
                        va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(suptitle)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# CSV writers                                                                  #
# --------------------------------------------------------------------------- #
def write_csv(path: Path, header: list, rows: list) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def write_confusion_csv(path: Path, pooled, classes: list) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *classes])
        for i, c in enumerate(classes):
            writer.writerow([c, *[int(pooled[i, j]) for j in range(len(classes))]])
    return path


# --------------------------------------------------------------------------- #
# Markdown report                                                              #
# --------------------------------------------------------------------------- #
def write_markdown(path: Path, ctx: dict) -> Path:
    classes = ctx["classes"]
    csp_rank = ctx["csp_rank"]
    eeg_rank = ctx["eeg_rank"]
    rows = ctx["subject_rows"]
    pf = ctx["perclass_f1"]
    agg = ctx["agreement_aggregate"]
    s7 = ctx["s7"]
    csp_sym = ctx["csp_symmetric"][0] if ctx["csp_symmetric"] else None
    eeg_sym = ctx["eegnet_symmetric"][0] if ctx["eegnet_symmetric"] else None
    tr = s7["eegnet"]["training"]

    def _s(sid):
        return f"S{int(sid):02d}"

    lines = [
        "# BNCI2014_001 - Error Analysis (Step 11)",
        "",
        "Evidence-based analysis built only from saved predictions, metrics, and",
        "confusion matrices (CSP + LDA Step 7, EEGNet Step 9) plus the Step 8",
        "cross-session gaps. No retraining, no tuning, no protocol change, and no",
        "subject removed. This is a result artifact for later review, not final",
        "report wording.",
        "",
        "- Sources: `results/csp_lda/`, `results/eegnet/`, `results/csp_lda/cross_session_analysis.json`.",
        f"- Subjects analysed: {ctx['n_subjects']}; classes (code order): {', '.join(classes)}; chance = {ctx['chance']:.2f}.",
        "",
        "## Subject difficulty ranking",
        "",
        "Ranked by held-out test accuracy (`0train -> 1test`). `d(acc)` is EEGNet minus",
        "CSP + LDA; `CSP CV gap (Step 8)` is the Step 8 within-session-CV minus held-out-test",
        "gap for CSP + LDA (positive = drop on the held-out session).",
        "",
        "| Subject | CSP acc | EEGNet acc | d(acc) | CSP CV gap (Step 8) | Step 8 pattern |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        gap = "-" if r["gap"] is None else f"{r['gap']:+.3f}"
        pat = r["pattern"] or "-"
        lines.append(
            f"| {r['subject']:02d} | {r['csp_acc']:.3f} | {r['eeg_acc']:.3f} | {r['acc_delta']:+.3f} | {gap} | {pat} |"
        )
    lines += [
        "",
        f"- CSP + LDA: best {_s(csp_rank[0]['subject'])} ({csp_rank[0]['accuracy']:.3f}), "
        f"worst {_s(csp_rank[-1]['subject'])} ({csp_rank[-1]['accuracy']:.3f}).",
        f"- EEGNet: best {_s(eeg_rank[0]['subject'])} ({eeg_rank[0]['accuracy']:.3f}), "
        f"worst {_s(eeg_rank[-1]['subject'])} ({eeg_rank[-1]['accuracy']:.3f}).",
        f"- Hardest for both models: {_s(ctx['hardest_both'])} (near chance under both). "
        f"Strongest subjects by model: {_s(csp_rank[0]['subject'])} for CSP + LDA and "
        f"{_s(eeg_rank[0]['subject'])} for EEGNet.",
        "",
        "## Class confusion patterns (pooled over subjects)",
        "",
        "Confusion matrices summed across subjects (rows = true, columns = predicted).",
        "",
        "![Pooled confusion - CSP + LDA](pooled_confusion_csp_lda.png)",
        "",
        "![Pooled confusion - EEGNet](pooled_confusion_eegnet.png)",
        "",
    ]
    if csp_sym:
        lines.append(
            f"- CSP + LDA most-confused pair: {csp_sym['class_a']} <-> {csp_sym['class_b']} "
            f"({csp_sym['count']} trials, both directions)."
        )
    if eeg_sym:
        lines.append(
            f"- EEGNet most-confused pair: {eeg_sym['class_a']} <-> {eeg_sym['class_b']} "
            f"({eeg_sym['count']} trials, both directions)."
        )
    lines += [
        "- Errors concentrate on the hand pair (left vs right) and the feet/tongue pair",
        "  for both models. This is reported as the observed confusion structure, not a",
        "  biological claim.",
        "",
        "## Per-class performance: CSP + LDA vs EEGNet",
        "",
        "![Per-class F1](perclass_f1_comparison.png)",
        "",
        "| Class | CSP mean F1 | EEGNet mean F1 | delta |",
        "| --- | --- | --- | --- |",
    ]
    for row in pf:
        lines.append(
            f"| {row['class']} | {row['csp_lda_mean_f1']:.3f} | {row['eegnet_mean_f1']:.3f} | "
            f"{row['delta_eegnet_minus_csp']:+.3f} |"
        )
    lines += [
        "",
        "## Do the models fail the same way?",
        "",
        "![Subject-wise accuracy difference](subject_accuracy_diff.png)",
        "",
    ]
    if agg:
        lines += [
            f"Trial-level agreement pooled over all {agg['n_trials']} test trials:",
            "",
            f"- Predictions agree on {agg['agreement_rate'] * 100:.1f}% of trials.",
            f"- Both correct: {agg['both_correct_rate'] * 100:.1f}%; both wrong: "
            f"{agg['both_wrong_rate'] * 100:.1f}%.",
            f"- Only CSP + LDA correct: {agg['only_csp_correct_rate'] * 100:.1f}%; "
            f"only EEGNet correct: {agg['only_eegnet_correct_rate'] * 100:.1f}%.",
            "",
            "The shared both-wrong mass marks trials/subjects that are hard for both",
            "models under this protocol, while",
            "the asymmetric only-correct split shows model-specific errors (see the S7 case",
            "study below). Per-subject detail is in `model_agreement.csv`.",
            "",
        ]
    else:
        lines += ["Per-trial agreement unavailable (predictions.csv missing).", ""]

    # --- S7 case study ---
    csp7 = s7["csp"]
    eeg7 = s7["eegnet"]
    cs7 = s7["cross_session"]
    zero_f1 = [c for c, v in eeg7["per_class_f1"].items() if v < 0.15]
    lines += [
        "## Focused case study: Subject 7 (EEGNet-specific failure)",
        "",
        f"S7 is the clearest model-specific failure. CSP + LDA reaches "
        f"{csp7['accuracy']:.3f} accuracy (macro-F1 {csp7['macro_f1']:.3f}), but EEGNet",
        f"collapses to {eeg7['accuracy']:.3f} (macro-F1 {eeg7['macro_f1']:.3f}), near the "
        f"{ctx['chance']:.2f} chance level.",
        "",
        "![S7 confusion: CSP + LDA vs EEGNet](s7_confusion_side_by_side.png)",
        "",
        "![S7 EEGNet training curve](s7_eegnet_training_curve.png)",
        "",
        "Observed evidence (no biological overclaim):",
        "",
        f"- EEGNet's S7 predictions collapse onto a subset of classes; near-zero per-class "
        f"F1 for {', '.join(zero_f1) if zero_f1 else 'no class'} means those classes are"
        " almost never recovered.",
        f"- Training curve: train accuracy reaches {tr.get('final_train_acc', float('nan')):.3f} "
        f"while the best validation accuracy is only {tr.get('best_val_acc', float('nan')):.3f} "
        f"at epoch {tr.get('best_epoch', 'NA')} (of {tr.get('epochs_ran', 'NA')} run), and "
        f"validation accuracy then declines - the model overfits the training session with no",
        "  held-out gain.",
    ]
    if cs7:
        lines.append(
            f"- Step 8 context: S7 has the largest CSP cross-session gap ({cs7.get('gap', float('nan')):+.3f}, "
            f"tagged \"{cs7.get('pattern', '')}\"). CSP + LDA also drops across sessions here but still "
            f"generalises ({csp7['accuracy']:.3f}); EEGNet does not show reliable held-out transfer in this run."
        )
    lines += [
        "",
        "Why S7 stays in the benchmark as-is:",
        "",
        "- The failure is specific to EEGNet under the same fixed protocol (identical split,",
        "  seed, and preprocessing as every other subject). Retuning or removing S7 would",
        "  bias the comparison, so it is kept and documented as an honest small-data",
        "  cross-session deep-learning failure mode - not evidence about the person.",
        "",
        "## Takeaways",
        "",
        "- Large between-subject variability dominates; both models share the hardest",
        f"  subject ({_s(ctx['hardest_both'])}).",
        "- The clearest EEGNet-specific failure is S7, which also has the largest Step 8",
        "  CSP cross-session gap; other model differences should be interpreted subject by subject.",
        "- Class errors concentrate on left/right hand and feet/tongue for both models.",
        "",
        "## Notes",
        "",
        "- Analysis-only: reads saved predictions/metrics; no retraining, tuning, subject",
        "  removal, or edits to existing result files. Outputs live under",
        "  `results/error_analysis/`.",
        "- Machine-readable rollup: `error_analysis.json`; tables: `subject_ranking.csv`,",
        "  `perclass_f1_by_model.csv`, `confusion_pooled_*.csv`, `model_agreement.csv`.",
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
        description="Error analysis / confusion study for the saved CSP+LDA and EEGNet results (Step 11)."
    )
    parser.add_argument("--csp-dir", default="results/csp_lda", help="CSP+LDA results dir.")
    parser.add_argument("--eegnet-dir", default="results/eegnet", help="EEGNet results dir.")
    parser.add_argument("--output-dir", default="results/error_analysis", help="Where to write outputs.")
    parser.add_argument("--no-plot", action="store_true", help="Skip figures.")
    args = parser.parse_args()

    import numpy as np

    from eeg_bci.deep import plot_training_curve
    from eeg_bci.evaluation import plot_confusion_matrix, save_json

    csp_dir = Path(args.csp_dir)
    eeg_dir = Path(args.eegnet_dir)
    out_dir = Path(args.output_dir)

    csp = load_model(csp_dir)
    eeg = load_model(eeg_dir)
    cross = load_cross_session(csp_dir / "cross_session_analysis.json")

    classes = get_classes(csp["summary"])
    n_classes = len(classes)
    subjects = sorted(set(csp["subjects"]) & set(eeg["subjects"]))
    if not subjects:
        print("RESULT: NO COMMON SUBJECTS between the two result sets.", file=sys.stderr)
        return 1
    chance = 1.0 / n_classes

    csp_rank = rank_subjects(csp["subjects"])
    eeg_rank = rank_subjects(eeg["subjects"])
    csp_rank_pos = {r["subject"]: i + 1 for i, r in enumerate(csp_rank)}
    eeg_rank_pos = {r["subject"]: i + 1 for i, r in enumerate(eeg_rank)}

    subject_rows = []
    for sid in subjects:
        c = csp["subjects"][sid]
        e = eeg["subjects"][sid]
        cs = cross.get(sid, {})
        subject_rows.append(
            {
                "subject": sid,
                "csp_acc": c["accuracy"],
                "csp_f1": c["macro_f1"],
                "eeg_acc": e["accuracy"],
                "eeg_f1": e["macro_f1"],
                "acc_delta": e["accuracy"] - c["accuracy"],
                "gap": cs.get("gap"),
                "pattern": cs.get("pattern"),
            }
        )

    csp_pool, csp_used = pool_confusion(csp["subjects"], n_classes, np)
    eeg_pool, eeg_used = pool_confusion(eeg["subjects"], n_classes, np)
    csp_dir_pairs, csp_sym = confusion_pairs(csp_pool, classes, np)
    eeg_dir_pairs, eeg_sym = confusion_pairs(eeg_pool, classes, np)

    perclass = perclass_f1_table(csp["subjects"], eeg["subjects"], classes, np)
    agree_rows, agree_agg, agree_warn = agreement_analysis(csp_dir, eeg_dir, subjects, np)
    s7 = build_s7_case(csp_dir, eeg_dir, cross)

    hardest_both = min(
        subjects, key=lambda s: csp["subjects"][s]["accuracy"] + eeg["subjects"][s]["accuracy"]
    )

    # ---- console summary ----
    print("=" * 70)
    print("BNCI2014_001 - Error analysis: CSP + LDA vs EEGNet (Step 11)")
    print("=" * 70)
    print(f"CSP + LDA source : {(csp_dir / 'summary.json').as_posix()}")
    print(f"EEGNet source    : {(eeg_dir / 'summary.json').as_posix()}")
    print(f"Cross-session    : {(csp_dir / 'cross_session_analysis.json').as_posix() if cross else '(not found)'}")
    print(f"Subjects         : {len(subjects)} | classes: {', '.join(classes)} | chance: {chance:.2f}")
    print("-" * 70)
    print(f"CSP  best/worst  : S{csp_rank[0]['subject']:02d} ({csp_rank[0]['accuracy']:.3f}) / "
          f"S{csp_rank[-1]['subject']:02d} ({csp_rank[-1]['accuracy']:.3f})")
    print(f"EEG  best/worst  : S{eeg_rank[0]['subject']:02d} ({eeg_rank[0]['accuracy']:.3f}) / "
          f"S{eeg_rank[-1]['subject']:02d} ({eeg_rank[-1]['accuracy']:.3f})")
    print(f"Hardest for both : S{hardest_both:02d}")
    if csp_sym:
        print(f"CSP top confusion: {csp_sym[0]['class_a']} <-> {csp_sym[0]['class_b']} ({csp_sym[0]['count']})")
    if eeg_sym:
        print(f"EEG top confusion: {eeg_sym[0]['class_a']} <-> {eeg_sym[0]['class_b']} ({eeg_sym[0]['count']})")
    if agree_agg:
        print(f"Agreement (pool) : {agree_agg['agreement_rate']*100:.1f}% agree | both wrong "
              f"{agree_agg['both_wrong_rate']*100:.1f}% | only-CSP {agree_agg['only_csp_correct_rate']*100:.1f}% | "
              f"only-EEG {agree_agg['only_eegnet_correct_rate']*100:.1f}%")
    print(f"S7 case          : CSP {s7['csp']['accuracy']:.3f} vs EEGNet {s7['eegnet']['accuracy']:.3f} "
          f"(best val {s7['eegnet']['training'].get('best_val_acc', float('nan')):.3f} @ epoch "
          f"{s7['eegnet']['training'].get('best_epoch', 'NA')})")
    if agree_warn:
        print("-" * 70)
        print("Agreement warnings:")
        for w in agree_warn:
            print(f"  - {w}")
    print("-" * 70)

    # ---- write outputs ----
    out_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        out_dir / "subject_ranking.csv",
        ["subject", "csp_lda_accuracy", "csp_lda_macro_f1", "eegnet_accuracy", "eegnet_macro_f1",
         "accuracy_delta_eegnet_minus_csp", "csp_cross_session_gap", "csp_session_pattern",
         "csp_rank", "eegnet_rank"],
        [
            [
                r["subject"],
                f"{r['csp_acc']:.6f}",
                f"{r['csp_f1']:.6f}",
                f"{r['eeg_acc']:.6f}",
                f"{r['eeg_f1']:.6f}",
                f"{r['acc_delta']:.6f}",
                "" if r["gap"] is None else f"{r['gap']:.6f}",
                r["pattern"] or "",
                csp_rank_pos[r["subject"]],
                eeg_rank_pos[r["subject"]],
            ]
            for r in subject_rows
        ],
    )
    write_csv(
        out_dir / "perclass_f1_by_model.csv",
        ["class", "csp_lda_mean_f1", "eegnet_mean_f1", "delta_eegnet_minus_csp"],
        [[r["class"], f"{r['csp_lda_mean_f1']:.6f}", f"{r['eegnet_mean_f1']:.6f}",
          f"{r['delta_eegnet_minus_csp']:.6f}"] for r in perclass],
    )
    write_confusion_csv(out_dir / "confusion_pooled_csp_lda.csv", csp_pool, classes)
    write_confusion_csv(out_dir / "confusion_pooled_eegnet.csv", eeg_pool, classes)
    if agree_rows:
        write_csv(
            out_dir / "model_agreement.csv",
            ["subject", "n_trials", "agreement_rate", "both_correct", "both_wrong",
             "only_csp_correct", "only_eegnet_correct"],
            [[r["subject"], r["n_trials"], f"{r['agreement_rate']:.6f}", r["both_correct"],
              r["both_wrong"], r["only_csp_correct"], r["only_eegnet_correct"]] for r in agree_rows],
        )

    figure_note = "skipped (--no-plot)"
    if not args.no_plot:
        plot_confusion_matrix(csp_pool, classes, out_dir / "pooled_confusion_csp_lda.png",
                              title=f"CSP + LDA pooled confusion ({csp_used} subjects)")
        plot_confusion_matrix(eeg_pool, classes, out_dir / "pooled_confusion_eegnet.png",
                              title=f"EEGNet pooled confusion ({eeg_used} subjects)")
        plot_perclass_f1(
            classes,
            [r["csp_lda_mean_f1"] for r in perclass],
            [r["eegnet_mean_f1"] for r in perclass],
            out_dir / "perclass_f1_comparison.png",
            title="Mean per-class F1: CSP + LDA vs EEGNet",
        )
        plot_subject_accuracy_diff(
            [r["subject"] for r in subject_rows],
            [r["acc_delta"] for r in subject_rows],
            out_dir / "subject_accuracy_diff.png",
            title="Per-subject accuracy difference (EEGNet - CSP+LDA)",
        )
        plot_two_confusions(
            s7["csp"]["confusion_matrix"],
            s7["eegnet"]["confusion_matrix"],
            classes,
            f"S7 CSP + LDA (acc {s7['csp']['accuracy']:.3f})",
            f"S7 EEGNet (acc {s7['eegnet']['accuracy']:.3f})",
            out_dir / "s7_confusion_side_by_side.png",
            suptitle="Subject 7 confusion: CSP + LDA vs EEGNet",
        )
        if s7["history"]:
            plot_training_curve(
                s7["history"],
                out_dir / "s7_eegnet_training_curve.png",
                best_epoch=int(s7["eegnet"]["training"].get("best_epoch") or 0) or None,
                title="Subject 7 EEGNet training (val accuracy collapses)",
            )
        figure_note = "written"

    ctx = {
        "classes": classes,
        "n_subjects": len(subjects),
        "chance": chance,
        "csp_rank": csp_rank,
        "eeg_rank": eeg_rank,
        "subject_rows": subject_rows,
        "perclass_f1": perclass,
        "agreement_aggregate": agree_agg,
        "csp_symmetric": csp_sym,
        "eegnet_symmetric": eeg_sym,
        "hardest_both": hardest_both,
        "s7": s7,
    }
    write_markdown(out_dir / "summary.md", ctx)

    rollup = {
        "analysis": "error_analysis",
        "dataset": csp["summary"].get("dataset", "BNCI2014_001"),
        "classes_in_code_order": classes,
        "chance_level": round(chance, 4),
        "n_subjects": len(subjects),
        "sources": {
            "csp_lda": (csp_dir / "summary.json").as_posix(),
            "eegnet": (eeg_dir / "summary.json").as_posix(),
            "cross_session": (csp_dir / "cross_session_analysis.json").as_posix() if cross else None,
        },
        "subject_ranking": {
            "csp_lda": csp_rank,
            "eegnet": eeg_rank,
            "hardest_for_both": hardest_both,
        },
        "subjects": subject_rows,
        "pooled_confusion": {
            "csp_lda": csp_pool.tolist(),
            "eegnet": eeg_pool.tolist(),
            "labels_rows_true_cols_pred": classes,
            "top_confused_pairs_csp_lda": csp_sym[:3],
            "top_confused_pairs_eegnet": eeg_sym[:3],
            "top_directed_csp_lda": csp_dir_pairs,
            "top_directed_eegnet": eeg_dir_pairs,
        },
        "perclass_f1_by_model": perclass,
        "model_agreement": {"per_subject": agree_rows, "aggregate": agree_agg, "warnings": agree_warn},
        "s7_case_study": {
            "subject": s7["subject"],
            "csp": {k: s7["csp"][k] for k in ("accuracy", "macro_f1", "per_class_f1", "confusion_matrix")},
            "eegnet": {
                "accuracy": s7["eegnet"]["accuracy"],
                "macro_f1": s7["eegnet"]["macro_f1"],
                "per_class_f1": s7["eegnet"]["per_class_f1"],
                "confusion_matrix": s7["eegnet"]["confusion_matrix"],
                "training": s7["eegnet"]["training"],
            },
            "cross_session": s7["cross_session"],
        },
        "files": {
            "markdown": "summary.md",
            "subject_ranking_csv": "subject_ranking.csv",
            "perclass_f1_csv": "perclass_f1_by_model.csv",
            "confusion_pooled_csv": ["confusion_pooled_csp_lda.csv", "confusion_pooled_eegnet.csv"],
            "model_agreement_csv": "model_agreement.csv" if agree_rows else None,
            "figures": figure_note,
        },
    }
    save_json(rollup, out_dir / "error_analysis.json")

    print(f"Markdown  : {(out_dir / 'summary.md').as_posix()}")
    print(f"JSON      : {(out_dir / 'error_analysis.json').as_posix()}")
    print(f"Tables    : {(out_dir / 'subject_ranking.csv').as_posix()} (+ perclass/confusion/agreement CSVs)")
    print(f"Figures   : {figure_note} under {out_dir.as_posix()}/")
    print("=" * 70)
    print("RESULT: OK - error analysis complete (see above).")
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
        print("\n=== ERROR ANALYSIS ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
