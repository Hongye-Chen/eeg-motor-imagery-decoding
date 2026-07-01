"""Train & evaluate the CSP + LDA baseline on BNCI2014_001 (cross-session).

Run inside the BCI env (Python 3.11):

    conda deactivate
    conda activate BCI
    python scripts/run_csp_lda.py --subjects 1                    # single subject
    python scripts/run_csp_lda.py --subjects 1 2 3 4 5 6 7 8 9    # all subjects

For each subject this uses the reusable ``eeg_bci.preprocessing`` workflow to
build protocol-compliant epochs (22 EEG ch, 8-32 Hz, [2, 6] s, 4 classes),
trains a CSP + LDA pipeline on the ``0train`` session, and evaluates on the
held-out ``1test`` session. It reports accuracy, macro-F1 and a confusion
matrix. A 5-fold stratified CV on the training session only is reported as a
secondary, leakage-free diagnostic (it never touches the test session).

Outputs under ``results/csp_lda/``:
  - subject_XX/metrics.json     (settings, seed, hyperparams, all metrics)
  - subject_XX/predictions.csv  (per-trial true vs predicted)
  - subject_XX/confusion_matrix.png
  - summary.json / summary.md   (per-subject table; mean/std across subjects)
  - subject_scores.csv          (flat per-subject scores for later comparison)
  - subject_wise_scores.png     (across-subject accuracy / macro-F1 bar chart)

Raw EEG and model-ready arrays are NOT written to Git - only the small results.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)


def _parse_reg(value):
    """Parse the --reg CLI string into a float, a known string, or ``None``."""
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in {"", "none", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return text


def _write_markdown(summary: dict, path: Path) -> None:
    cfg = summary["preprocessing"]
    hp = summary["model_hyperparams"]
    split = summary["session_split"]
    lines = [
        "# BNCI2014_001 - CSP + LDA Baseline",
        "",
        f"- Model: {summary['model']} "
        f"(CSP n_components={hp['csp_n_components']}, reg={hp['csp_reg']}, LDA solver={hp['lda_solver']})",
        f"- Preprocessing: {cfg['expected_eeg_channels']} EEG | {cfg['fmin']}-{cfg['fmax']} Hz "
        f"| [{cfg['tmin']}, {cfg['tmax']}] s | {cfg['n_classes']} classes",
        f"- Cross-session split: `{split['train']} -> {split['test']}` | Seed: {summary['random_seed']}",
        f"- Label map (name -> code): `{summary['label_map']}`",
        "",
    ]
    subject_png = (summary.get("files") or {}).get("subject_wise_png")
    if subject_png:
        lines += [f"![Subject-wise scores]({subject_png})", ""]
    lines += [
        "| Subject | Test acc | Macro-F1 | Train CV acc (5-fold) | Chance |",
        "| --- | --- | --- | --- | --- |",
    ]
    for record in summary["subjects"]:
        lines.append(
            f"| {record['subject']:02d} | {record['accuracy']:.3f} | {record['macro_f1']:.3f} "
            f"| {record['train_cv_accuracy_mean']:.3f} +/- {record['train_cv_accuracy_std']:.3f} "
            f"| {record['chance_level']:.2f} |"
        )
    agg = summary.get("aggregate") or {}
    if agg.get("n_subjects", 0) > 1:
        lines.append(
            f"| **mean +/- std** | {agg['accuracy_mean']:.3f} +/- {agg['accuracy_std']:.3f} "
            f"| {agg['macro_f1_mean']:.3f} +/- {agg['macro_f1_std']:.3f} | | |"
        )

    lines += ["", "## Per-subject confusion matrices", ""]
    for record in summary["subjects"]:
        png = record.get("confusion_matrix_png")
        if png:
            lines += [
                f"### Subject {record['subject']:02d}",
                "",
                f"![Subject {record['subject']:02d} confusion matrix]({png})",
                "",
            ]

    lines += [
        "## Notes",
        "",
        "- CSP is fit on the training session only and applied to the held-out test session;",
        "  LDA is fit on training features only - no test data informs any fitted transform.",
        "- 'Train CV acc' is a 5-fold stratified accuracy on the training session only (diagnostic).",
        "- Per-trial predictions and full metrics live in each `subject_XX/`.",
        "- Machine-readable per-subject scores: `subject_scores.csv`.",
        "- Model-ready arrays and raw EEG are not committed; regenerate them with the workflow.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train/evaluate CSP+LDA baseline on BNCI2014_001 (cross-session)."
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=[1], help="Subject ids (default: 1).")
    parser.add_argument("--data-dir", default="data", help="Project-relative MOABB/MNE cache dir.")
    parser.add_argument("--config", default="configs/preprocessing.yaml", help="Preprocessing config YAML.")
    parser.add_argument("--output-dir", default="results/csp_lda", help="Where to write results.")
    parser.add_argument("--n-components", type=int, default=8, help="CSP spatial filters (default: 8).")
    parser.add_argument(
        "--reg",
        type=str,
        default=None,
        help="CSP covariance regularisation: a float, 'ledoit_wolf'/'oas', or none (default).",
    )
    parser.add_argument("--cv-folds", type=int, default=5, help="Train-only diagnostic CV folds (default: 5).")
    parser.add_argument("--no-plot", action="store_true", help="Skip confusion-matrix figures.")
    args = parser.parse_args()

    import mne
    import numpy as np

    mne.set_log_level("ERROR")
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    from eeg_bci.config import CLASSES, LABEL_MAP, load_config
    from eeg_bci.evaluation import (
        compute_metrics,
        plot_confusion_matrix,
        plot_subject_scores,
        save_json,
        save_predictions_csv,
        save_subject_scores_csv,
    )
    from eeg_bci.models import build_csp_lda
    from eeg_bci.preprocessing import configure_dataset_cache, load_subject, split_by_session

    config = load_config(args.config)
    seed = config.random_seed
    np.random.seed(seed)

    reg = _parse_reg(args.reg)
    cache_dir = configure_dataset_cache(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_hyperparams = {
        "csp_n_components": args.n_components,
        "csp_reg": reg,
        "csp_log": True,
        "csp_norm_trace": False,
        "lda_solver": "svd",
    }

    def _class_counts(arr) -> dict:
        return {CLASSES[code]: int((arr == code).sum()) for code in range(len(CLASSES))}

    print("=" * 70)
    print("BNCI2014_001 - CSP + LDA baseline (cross-session 0train -> 1test)")
    print("=" * 70)
    print(f"Channels      : {config.expected_eeg_channels} EEG only (EOG excluded)")
    print(f"Band-pass     : {config.fmin}-{config.fmax} Hz | Window: [{config.tmin}, {config.tmax}] s")
    print(f"Classes       : {config.n_classes} -> {LABEL_MAP}")
    print(f"Model         : CSP(n_components={args.n_components}, reg={reg}) -> LDA(svd)")
    print(f"Split         : {config.train_session} -> {config.test_session} | Seed: {seed}")
    print(f"Train CV      : {args.cv_folds}-fold stratified (training session only, diagnostic)")
    print(f"Cache dir     : {cache_dir}")
    print(f"Subjects      : {args.subjects}")
    print("-" * 70)

    per_subject_brief: list[dict] = []
    accuracies: list[float] = []
    macro_f1s: list[float] = []

    for subject in args.subjects:
        print(f"[subject {subject}] loading + building epochs ...", flush=True)
        X, y, meta = load_subject(subject, config)
        X_train, y_train, X_test, y_test = split_by_session(X, y, meta, config)

        # Secondary, leakage-free diagnostic: CV on the TRAINING session only.
        cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=seed)
        cv_scores = cross_val_score(
            build_csp_lda(args.n_components, reg, random_state=seed),
            X_train,
            y_train,
            cv=cv,
            scoring="accuracy",
            n_jobs=1,
        )

        # Headline metric: fit on 0train, evaluate on held-out 1test.
        pipe = build_csp_lda(args.n_components, reg, random_state=seed)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        metrics = compute_metrics(y_test, y_pred, CLASSES)

        subj_dir = out_dir / f"subject_{subject:02d}"
        subj_dir.mkdir(parents=True, exist_ok=True)
        cm_rel = f"subject_{subject:02d}/confusion_matrix.png"
        if not args.no_plot:
            plot_confusion_matrix(
                metrics["confusion_matrix"],
                CLASSES,
                out_dir / cm_rel,
                title=f"CSP+LDA - subject {subject:02d} (acc={metrics['accuracy']:.2f})",
            )
        save_predictions_csv(y_test, y_pred, CLASSES, subj_dir / "predictions.csv")

        record = {
            "experiment": "csp_lda",
            "dataset": config.dataset,
            "subject": int(subject),
            "session_split": {"train": config.train_session, "test": config.test_session},
            "model": "CSP+LDA",
            "model_hyperparams": model_hyperparams,
            "random_seed": seed,
            "preprocessing": config.as_dict(),
            "n_train_trials": int(X_train.shape[0]),
            "n_test_trials": int(X_test.shape[0]),
            "train_class_counts": _class_counts(y_train),
            "test_class_counts": _class_counts(y_test),
            "train_cv": {
                "folds": args.cv_folds,
                "scoring": "accuracy",
                "accuracy_per_fold": [float(s) for s in cv_scores],
                "accuracy_mean": float(cv_scores.mean()),
                "accuracy_std": float(cv_scores.std()),
            },
            "metrics": metrics,
            "files": {
                "predictions_csv": "predictions.csv",
                "confusion_matrix_png": None if args.no_plot else "confusion_matrix.png",
            },
        }
        save_json(record, subj_dir / "metrics.json")

        accuracies.append(metrics["accuracy"])
        macro_f1s.append(metrics["macro_f1"])
        per_subject_brief.append(
            {
                "subject": int(subject),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "train_cv_accuracy_mean": float(cv_scores.mean()),
                "train_cv_accuracy_std": float(cv_scores.std()),
                "chance_level": metrics["chance_level"],
                "confusion_matrix_png": None if args.no_plot else cm_rel,
            }
        )

        print(
            f"[subject {subject}] test acc={metrics['accuracy']:.3f}, macro-F1={metrics['macro_f1']:.3f} "
            f"| train CV={cv_scores.mean():.3f}+/-{cv_scores.std():.3f} | chance={metrics['chance_level']:.2f}",
            flush=True,
        )

        # Do not hide poor results: if near chance, print a diagnostic checklist.
        if metrics["accuracy"] < 0.35:
            print("  [DIAGNOSTIC] test accuracy is near chance - check these before changing the method:", flush=True)
            print(f"    - label map        : {LABEL_MAP}", flush=True)
            print(f"    - epoch window     : [{config.tmin}, {config.tmax}] s, n_times={X.shape[2]}", flush=True)
            print(f"    - CSP input (n,ch,t): train={X_train.shape}, test={X_test.shape}", flush=True)
            print(f"    - train class cnts : {_class_counts(y_train)}", flush=True)
            print(f"    - test  class cnts : {_class_counts(y_test)}", flush=True)

    # Sample std (ddof=1) is the conventional "std across subjects"; guard the
    # single-subject case (ddof=1 on one value is undefined) by falling back to 0.
    n_subjects = len(args.subjects)
    std_ddof = 1 if n_subjects > 1 else 0
    aggregate = {
        "n_subjects": n_subjects,
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies, ddof=std_ddof)),
        "macro_f1_mean": float(np.mean(macro_f1s)),
        "macro_f1_std": float(np.std(macro_f1s, ddof=std_ddof)),
        "std_ddof": std_ddof,
    }

    summary = {
        "experiment": "csp_lda",
        "dataset": config.dataset,
        "model": "CSP+LDA",
        "model_hyperparams": model_hyperparams,
        "preprocessing_config_path": args.config,
        "preprocessing": config.as_dict(),
        "session_split": {"train": config.train_session, "test": config.test_session},
        "random_seed": seed,
        "label_map": dict(LABEL_MAP),
        "cache_dir": cache_dir,
        "subjects": per_subject_brief,
        "aggregate": aggregate,
    }

    # Subject-wise machine-readable scores + across-subject performance figure.
    scores_csv_rel = "subject_scores.csv"
    save_subject_scores_csv(per_subject_brief, out_dir / scores_csv_rel)
    subject_fig_rel = None
    if n_subjects >= 2 and not args.no_plot:
        subject_fig_rel = "subject_wise_scores.png"
        plot_subject_scores(
            per_subject_brief,
            out_dir / subject_fig_rel,
            chance_level=round(1.0 / config.n_classes, 4),
            mean_accuracy=aggregate["accuracy_mean"],
            std_accuracy=aggregate["accuracy_std"],
            title=f"CSP+LDA subject-wise ({n_subjects} subjects, {config.train_session} -> {config.test_session})",
        )
    summary["files"] = {
        "subject_scores_csv": scores_csv_rel,
        "subject_wise_png": subject_fig_rel,
    }

    save_json(summary, out_dir / "summary.json")
    _write_markdown(summary, out_dir / "summary.md")

    print("-" * 70)
    if aggregate["n_subjects"] > 1:
        print(
            f"Aggregate : acc={aggregate['accuracy_mean']:.3f}+/-{aggregate['accuracy_std']:.3f}, "
            f"macro-F1={aggregate['macro_f1_mean']:.3f}+/-{aggregate['macro_f1_std']:.3f} "
            f"over {aggregate['n_subjects']} subjects"
        )
    print(f"Summary : {(out_dir / 'summary.md').as_posix()}")
    print(f"JSON    : {(out_dir / 'summary.json').as_posix()}")
    print(f"Scores  : {(out_dir / scores_csv_rel).as_posix()}")
    if subject_fig_rel:
        print(f"Figure  : {(out_dir / subject_fig_rel).as_posix()}")
    print("=" * 70)
    print("RESULT: OK - CSP+LDA baseline complete (see metrics above).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 - record the exact error for diagnosis
        print("\n=== CSP+LDA ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
