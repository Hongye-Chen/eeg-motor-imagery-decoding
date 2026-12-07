"""Train and evaluate tangent space + logistic regression across BNCI2014_001 sessions."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

MODEL_NAME = "TangentSpace+LR"


def _save_subject_scores_csv(subject_briefs: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject", "accuracy", "macro_f1", "chance_level"])
        for brief in subject_briefs:
            writer.writerow(
                [
                    int(brief["subject"]),
                    f"{float(brief['accuracy']):.6f}",
                    f"{float(brief['macro_f1']):.6f}",
                    f"{float(brief['chance_level']):.4f}",
                ]
            )


def _write_markdown(summary: dict, path: Path) -> None:
    cfg = summary["preprocessing"]
    hp = summary["model_hyperparams"]
    split = summary["session_split"]
    lines = [
        "# BNCI2014_001 - Tangent Space + Logistic Regression Baseline",
        "",
        f"- Model: {summary['model']} (covariance estimator={hp['covariance_estimator']}, "
        f"tangent-space metric={hp['tangent_space_metric']}, LogisticRegression C={hp['logreg_C']}, "
        f"max_iter={hp['logreg_max_iter']}, solver={hp['logreg_solver']})",
        f"- Preprocessing: {cfg['expected_eeg_channels']} EEG | {cfg['fmin']}-{cfg['fmax']} Hz "
        f"| [{cfg['tmin']}, {cfg['tmax']}] s | {cfg['n_classes']} classes",
        f"- Cross-session split: `{split['train']} -> {split['test']}` | Seed: {summary['random_seed']}",
        f"- Label map (name -> code): `{summary['label_map']}`",
        "",
        "| Subject | Test acc | Macro-F1 | Chance |",
        "| --- | --- | --- | --- |",
    ]
    for record in summary["subjects"]:
        lines.append(
            f"| {record['subject']:02d} | {record['accuracy']:.3f} | {record['macro_f1']:.3f} "
            f"| {record['chance_level']:.2f} |"
        )
    agg = summary.get("aggregate") or {}
    if agg.get("n_subjects", 0) > 1:
        lines.append(
            f"| **mean +/- std** | {agg['accuracy_mean']:.3f} +/- {agg['accuracy_std']:.3f} "
            f"| {agg['macro_f1_mean']:.3f} +/- {agg['macro_f1_std']:.3f} | |"
        )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train/evaluate tangent space + logistic regression baseline on BNCI2014_001 (cross-session)."
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=[1], help="Subject ids (default: 1).")
    parser.add_argument("--data-dir", default="data", help="Project-relative MOABB/MNE cache dir.")
    parser.add_argument("--config", default="configs/preprocessing.yaml", help="Preprocessing config YAML.")
    parser.add_argument("--output-dir", default="results/tangent_space", help="Where to write results.")
    args = parser.parse_args()

    import mne
    import numpy as np

    mne.set_log_level("ERROR")

    from eeg_bci.config import CLASSES, LABEL_MAP, load_config
    from eeg_bci.evaluation import compute_metrics, save_json, save_predictions_csv
    from eeg_bci.models import build_tangent_space_lr
    from eeg_bci.preprocessing import configure_dataset_cache, load_subject, split_by_session

    config = load_config(args.config)
    seed = config.random_seed
    np.random.seed(seed)

    cache_dir = configure_dataset_cache(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    steps = build_tangent_space_lr().named_steps
    model_hyperparams = {
        "covariance_estimator": steps["covariances"].estimator,
        "tangent_space_metric": steps["tangent_space"].metric,
        "logreg_C": steps["logreg"].C,
        "logreg_max_iter": steps["logreg"].max_iter,
        "logreg_solver": steps["logreg"].solver,
    }

    def _class_counts(arr) -> dict:
        return {CLASSES[code]: int((arr == code).sum()) for code in range(len(CLASSES))}

    print("=" * 70)
    print("BNCI2014_001 - tangent space + LR baseline (cross-session 0train -> 1test)")
    print("=" * 70)
    print(f"Channels      : {config.expected_eeg_channels} EEG only (EOG excluded)")
    print(f"Band-pass     : {config.fmin}-{config.fmax} Hz | Window: [{config.tmin}, {config.tmax}] s")
    print(f"Classes       : {config.n_classes} -> {LABEL_MAP}")
    print(
        f"Model         : Covariances({model_hyperparams['covariance_estimator']}) -> "
        f"TangentSpace({model_hyperparams['tangent_space_metric']}) -> "
        f"LogisticRegression(C={model_hyperparams['logreg_C']}, max_iter={model_hyperparams['logreg_max_iter']})"
    )
    print(f"Split         : {config.train_session} -> {config.test_session} | Seed: {seed}")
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

        pipe = build_tangent_space_lr()
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        metrics = compute_metrics(y_test, y_pred, CLASSES)

        subj_dir = out_dir / f"subject_{subject:02d}"
        subj_dir.mkdir(parents=True, exist_ok=True)
        save_predictions_csv(y_test, y_pred, CLASSES, subj_dir / "predictions.csv")

        record = {
            "experiment": "tangent_space",
            "dataset": config.dataset,
            "subject": int(subject),
            "session_split": {"train": config.train_session, "test": config.test_session},
            "model": MODEL_NAME,
            "model_hyperparams": model_hyperparams,
            "random_seed": seed,
            "preprocessing": config.as_dict(),
            "n_train_trials": int(X_train.shape[0]),
            "n_test_trials": int(X_test.shape[0]),
            "train_class_counts": _class_counts(y_train),
            "test_class_counts": _class_counts(y_test),
            "metrics": metrics,
            "files": {"predictions_csv": "predictions.csv"},
        }
        save_json(record, subj_dir / "metrics.json")

        accuracies.append(metrics["accuracy"])
        macro_f1s.append(metrics["macro_f1"])
        per_subject_brief.append(
            {
                "subject": int(subject),
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "chance_level": metrics["chance_level"],
            }
        )

        print(
            f"[subject {subject}] test acc={metrics['accuracy']:.3f}, macro-F1={metrics['macro_f1']:.3f} "
            f"| chance={metrics['chance_level']:.2f}",
            flush=True,
        )

        if metrics["accuracy"] < 0.35:
            print("  [DIAGNOSTIC] test accuracy is near chance - check these before changing the method:", flush=True)
            print(f"    - label map        : {LABEL_MAP}", flush=True)
            print(f"    - epoch window     : [{config.tmin}, {config.tmax}] s, n_times={X.shape[2]}", flush=True)
            print(f"    - input (n,ch,t)   : train={X_train.shape}, test={X_test.shape}", flush=True)
            print(f"    - train class cnts : {_class_counts(y_train)}", flush=True)
            print(f"    - test  class cnts : {_class_counts(y_test)}", flush=True)

    # Sample standard deviation is undefined for a single subject.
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

    scores_csv_rel = "subject_scores.csv"
    summary = {
        "experiment": "tangent_space",
        "dataset": config.dataset,
        "model": MODEL_NAME,
        "model_hyperparams": model_hyperparams,
        "preprocessing_config_path": args.config,
        "preprocessing": config.as_dict(),
        "session_split": {"train": config.train_session, "test": config.test_session},
        "random_seed": seed,
        "label_map": dict(LABEL_MAP),
        "cache_dir": cache_dir,
        "subjects": per_subject_brief,
        "aggregate": aggregate,
        "files": {"subject_scores_csv": scores_csv_rel},
    }

    _save_subject_scores_csv(per_subject_brief, out_dir / scores_csv_rel)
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
    print("=" * 70)
    print("RESULT: OK - tangent space + LR baseline complete (see metrics above).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        print("\n=== TANGENT SPACE ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
