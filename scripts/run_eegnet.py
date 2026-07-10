"""Train & evaluate an EEGNet baseline on BNCI2014_001 (cross-session).

Run inside the BCI env (Python 3.11):

    conda deactivate
    conda activate BCI
    python scripts/run_eegnet.py --subjects 1                    # debug one subject
    python scripts/run_eegnet.py --subjects 1 2 3 4 5 6 7 8 9    # subject-wise

EEGNet uses the *same* protocol as the CSP + LDA baseline so the two are directly
comparable: the reusable ``eeg_bci.preprocessing`` workflow (22 EEG ch, 8-32 Hz,
[2, 6] s, 4 classes), the same ``0train -> 1test`` cross-session split, the same
random seed, and the same ``eeg_bci.evaluation`` metrics.

Model: braindecode ``EEGNet`` (EEGNet-8,2). Training: Adam + cross-entropy on
logits, with a stratified validation split of the *training session only* driving
early stopping and best-weight restoration; the ``1test`` session is never seen
during training. EEG inputs are per-channel z-scored using training statistics
only (leakage-free).

Outputs under ``results/eegnet/`` (mirrors ``results/csp_lda/``):
  - subject_XX/metrics.json / predictions.csv / confusion_matrix.png
  - subject_XX/training_log.csv / training_curve.png
  - summary.json / summary.md / subject_scores.csv / subject_wise_scores.png
  - comparison_vs_csp_lda.csv / comparison_vs_csp_lda.png (if CSP results exist)

Raw EEG and model-ready arrays are NOT written to Git - only the small results.
"""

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


def _read_csp_scores(csp_dir: Path) -> dict:
    """Read per-subject CSP+LDA accuracy/macro-F1 from its subject_scores.csv."""
    path = csp_dir / "subject_scores.csv"
    if not path.is_file():
        return {}
    scores: dict = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            scores[int(float(row["subject"]))] = (
                float(row["accuracy"]),
                float(row["macro_f1"]),
            )
    return scores


def _write_subject_scores_csv(briefs, path: Path) -> None:
    """Flat per-subject EEGNet scores (superset of the CSP schema for comparison)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "subject",
        "accuracy",
        "macro_f1",
        "train_accuracy_final",
        "val_accuracy_best",
        "best_epoch",
        "epochs_ran",
        "chance_level",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for b in briefs:
            writer.writerow(
                [
                    int(b["subject"]),
                    f"{float(b['accuracy']):.6f}",
                    f"{float(b['macro_f1']):.6f}",
                    f"{float(b['train_accuracy_final']):.6f}",
                    f"{float(b['val_accuracy_best']):.6f}",
                    int(b["best_epoch"]),
                    int(b["epochs_ran"]),
                    f"{float(b['chance_level']):.4f}",
                ]
            )


def _write_markdown(summary: dict, path: Path) -> None:
    cfg = summary["preprocessing"]
    hp = summary["model_hyperparams"]
    tc = summary["train_config"]
    split = summary["session_split"]
    files = summary.get("files") or {}

    lines = [
        "# BNCI2014_001 - EEGNet Baseline",
        "",
        f"- Model: {summary['model']} "
        f"(F1={hp['F1']}, D={hp['D']}, F2={hp['F2']}, kernel_length={hp['kernel_length']}, drop_prob={hp['drop_prob']})",
        f"- Training: {tc['optimizer']} lr={tc['lr']}, wd={tc['weight_decay']}, batch={tc['batch_size']}, "
        f"<={tc['max_epochs']} epochs, early stop patience={tc['early_stopping_patience']} on {tc['monitor']}, "
        f"val_fraction={tc['val_fraction']}",
        f"- Input: {tc['input_standardization']} | Device: {tc['device']}",
        f"- Preprocessing: {cfg['expected_eeg_channels']} EEG | {cfg['fmin']}-{cfg['fmax']} Hz "
        f"| [{cfg['tmin']}, {cfg['tmax']}] s | {cfg['n_classes']} classes",
        f"- Cross-session split: `{split['train']} -> {split['test']}` | Seed: {summary['random_seed']}",
        f"- Label map (name -> code): `{summary['label_map']}`",
        "",
    ]

    subject_png = files.get("subject_wise_png")
    if subject_png:
        lines += [f"![Subject-wise scores]({subject_png})", ""]

    lines += [
        "| Subject | Test acc | Macro-F1 | Train acc (final) | Val acc (best) | Best epoch | Chance |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for b in summary["subjects"]:
        lines.append(
            f"| {b['subject']:02d} | {b['accuracy']:.3f} | {b['macro_f1']:.3f} "
            f"| {b['train_accuracy_final']:.3f} | {b['val_accuracy_best']:.3f} | {b['best_epoch']} | {b['chance_level']:.2f} |"
        )
    agg = summary.get("aggregate") or {}
    if agg.get("n_subjects", 0) > 1:
        lines.append(
            f"| **mean +/- std** | {agg['accuracy_mean']:.3f} +/- {agg['accuracy_std']:.3f} "
            f"| {agg['macro_f1_mean']:.3f} +/- {agg['macro_f1_std']:.3f} | | | | |"
        )

    comp = summary.get("comparison")
    if comp and comp.get("rows"):
        lines += ["", "## Comparison vs CSP + LDA", ""]
        if comp.get("png"):
            lines += [f"![Model comparison]({comp['png']})", ""]
        lines += [
            "| Subject | CSP+LDA acc | EEGNet acc | d(acc) | CSP+LDA F1 | EEGNet F1 | d(F1) |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for r in comp["rows"]:
            lines.append(
                f"| {int(r['subject']):02d} | {r['a_acc']:.3f} | {r['b_acc']:.3f} "
                f"| {r['b_acc'] - r['a_acc']:+.3f} | {r['a_f1']:.3f} | {r['b_f1']:.3f} "
                f"| {r['b_f1'] - r['a_f1']:+.3f} |"
            )
        lines.append(
            f"| **mean** | {comp['csp_mean_acc']:.3f} | {comp['eegnet_mean_acc']:.3f} "
            f"| {comp['acc_delta_mean']:+.3f} | {comp['csp_mean_f1']:.3f} | {comp['eegnet_mean_f1']:.3f} "
            f"| {comp['f1_delta_mean']:+.3f} |"
        )
        lines += [
            "",
            f"- EEGNet mean test accuracy {comp['eegnet_mean_acc']:.3f} vs CSP + LDA {comp['csp_mean_acc']:.3f} "
            f"(delta {comp['acc_delta_mean']:+.3f}); EEGNet wins on {comp['eegnet_wins']}/{comp['n_compared']} subjects.",
            "- 'd(acc)'/'d(F1)' are EEGNet minus CSP + LDA; positive means EEGNet is better.",
            "- Machine-readable comparison: `comparison_vs_csp_lda.csv`.",
            "",
        ]

    lines += ["## Per-subject training curves and confusion matrices", ""]
    for b in summary["subjects"]:
        lines += [f"### Subject {b['subject']:02d}", ""]
        if b.get("training_curve_png"):
            lines += [f"![Subject {b['subject']:02d} training curve]({b['training_curve_png']})", ""]
        if b.get("confusion_matrix_png"):
            lines += [f"![Subject {b['subject']:02d} confusion matrix]({b['confusion_matrix_png']})", ""]

    lines += [
        "## Notes",
        "",
        "- Same preprocessing, split, seed, and metrics as the CSP + LDA baseline, so the two are directly comparable.",
        "- 'Train acc (final)' is the end-of-training training accuracy (how much the model memorised the training",
        "  session); 'Val acc (best)' is the peak validation accuracy at the early-stopping epoch. A large",
        "  Train(final) - Val(best) gap indicates overfitting. Full per-epoch curves are in `subject_XX/training_log.csv`.",
        "- EEGNet inputs are per-channel z-scored using training-session statistics only; the validation split and",
        "  early stopping use the training session only - the `1test` session is untouched during training.",
        "- EEGNet is not required to beat CSP + LDA; results are preserved as-is. Likely drivers of any gap:",
        "  small per-subject data (288 training trials), hyper-parameter sensitivity, and cross-session shift.",
        "- Per-epoch curves live in each `subject_XX/training_log.csv`; full metrics in `subject_XX/metrics.json`.",
        "- Model-ready arrays and raw EEG are not committed; regenerate them with the workflow.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train/evaluate EEGNet on BNCI2014_001 (cross-session), comparable to CSP+LDA."
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=[1], help="Subject ids (default: 1).")
    parser.add_argument("--data-dir", default="data", help="Project-relative MOABB/MNE cache dir.")
    parser.add_argument("--config", default="configs/preprocessing.yaml", help="Preprocessing config YAML.")
    parser.add_argument("--output-dir", default="results/eegnet", help="Where to write results.")
    parser.add_argument("--csp-dir", default="results/csp_lda", help="CSP+LDA results dir (for comparison).")
    parser.add_argument("--f1", type=int, default=8, help="EEGNet F1 temporal filters (default: 8).")
    parser.add_argument("--d", type=int, default=2, help="EEGNet D depth multiplier (default: 2).")
    parser.add_argument("--f2", type=int, default=None, help="EEGNet F2 (default: F1*D).")
    parser.add_argument("--kernel-length", type=int, default=64, help="EEGNet temporal kernel length (default: 64).")
    parser.add_argument("--drop-prob", type=float, default=0.25, help="EEGNet dropout prob (default: 0.25).")
    parser.add_argument("--max-epochs", type=int, default=500, help="Max training epochs (default: 500).")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64).")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW learning rate (default: 1e-3).")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (default: 1e-4).")
    parser.add_argument("--patience", type=int, default=75, help="Early-stopping patience (default: 75).")
    parser.add_argument(
        "--monitor",
        default="val_acc",
        choices=["val_acc", "val_loss"],
        help="Early-stop / best-weight metric (default: val_acc).",
    )
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Val fraction of the train session (default: 0.2).")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Compute device (default: auto).")
    parser.add_argument("--no-plot", action="store_true", help="Skip figures.")
    args = parser.parse_args()

    import numpy as np
    from sklearn.model_selection import train_test_split

    from eeg_bci.config import CLASSES, LABEL_MAP, load_config
    from eeg_bci.deep import (
        plot_training_curve,
        predict_eegnet,
        resolve_device,
        save_training_log_csv,
        set_seeds,
        standardize_by_train,
        train_eegnet,
    )
    from eeg_bci.evaluation import (
        compute_metrics,
        plot_confusion_matrix,
        plot_model_comparison,
        plot_subject_scores,
        save_json,
        save_model_comparison_csv,
        save_predictions_csv,
    )
    from eeg_bci.models import build_eegnet, eegnet_effective_f2
    from eeg_bci.preprocessing import configure_dataset_cache, load_subject, split_by_session

    config = load_config(args.config)
    seed = config.random_seed

    device = resolve_device(args.device)
    set_seeds(seed, cuda=device == "cuda")

    cache_dir = configure_dataset_cache(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    f2_eff = eegnet_effective_f2(args.f1, args.d, args.f2)
    model_hyperparams = {
        "arch": "EEGNet",
        "F1": args.f1,
        "D": args.d,
        "F2": f2_eff,
        "kernel_length": args.kernel_length,
        "drop_prob": args.drop_prob,
    }
    train_config = {
        "optimizer": "adamw",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "early_stopping_patience": args.patience,
        "monitor": args.monitor,
        "val_fraction": args.val_fraction,
        "input_standardization": "per-channel z-score (train stats only)",
        "device": device,
    }

    def _class_counts(arr) -> dict:
        return {CLASSES[code]: int((arr == code).sum()) for code in range(len(CLASSES))}

    print("=" * 70)
    print("BNCI2014_001 - EEGNet baseline (cross-session 0train -> 1test)")
    print("=" * 70)
    print(f"Channels      : {config.expected_eeg_channels} EEG only (EOG excluded)")
    print(f"Band-pass     : {config.fmin}-{config.fmax} Hz | Window: [{config.tmin}, {config.tmax}] s")
    print(f"Classes       : {config.n_classes} -> {LABEL_MAP}")
    print(f"Model         : EEGNet(F1={args.f1}, D={args.d}, F2={f2_eff}, kernel_length={args.kernel_length})")
    print(f"Training      : adamw lr={args.lr} bs={args.batch_size} <= {args.max_epochs} ep, patience={args.patience} on {args.monitor}")
    print(f"Split         : {config.train_session} -> {config.test_session} | Seed: {seed} | Device: {device}")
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

        # Validation split from the TRAINING session only (1test stays held out).
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train,
            y_train,
            test_size=args.val_fraction,
            random_state=seed,
            stratify=y_train,
        )
        # Per-channel standardization from the training portion only (leakage-free).
        X_tr, X_val, X_test_std = standardize_by_train(X_tr, X_val, X_test)

        print(f"[subject {subject}] training EEGNet on {device} ...", flush=True)
        model = build_eegnet(
            n_chans=X_tr.shape[1],
            n_times=X_tr.shape[2],
            n_classes=config.n_classes,
            F1=args.f1,
            D=args.d,
            F2=args.f2,
            kernel_length=args.kernel_length,
            drop_prob=args.drop_prob,
        )
        model, history, best_epoch = train_eegnet(
            model,
            X_tr,
            y_tr,
            X_val,
            y_val,
            device=device,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            monitor=args.monitor,
            seed=seed,
        )
        y_pred = predict_eegnet(model, X_test_std, device=device)
        metrics = compute_metrics(y_test, y_pred, CLASSES)

        best_rec = history[best_epoch - 1] if best_epoch else history[-1]

        subj_dir = out_dir / f"subject_{subject:02d}"
        subj_dir.mkdir(parents=True, exist_ok=True)
        cm_rel = f"subject_{subject:02d}/confusion_matrix.png"
        curve_rel = f"subject_{subject:02d}/training_curve.png"
        if not args.no_plot:
            plot_confusion_matrix(
                metrics["confusion_matrix"],
                CLASSES,
                out_dir / cm_rel,
                title=f"EEGNet - subject {subject:02d} (acc={metrics['accuracy']:.2f})",
            )
            plot_training_curve(
                history,
                out_dir / curve_rel,
                best_epoch=best_epoch,
                title=f"EEGNet training - subject {subject:02d}",
            )
        save_predictions_csv(y_test, y_pred, CLASSES, subj_dir / "predictions.csv")
        save_training_log_csv(history, subj_dir / "training_log.csv")

        record = {
            "experiment": "eegnet",
            "dataset": config.dataset,
            "subject": int(subject),
            "session_split": {"train": config.train_session, "test": config.test_session},
            "model": "EEGNet",
            "model_hyperparams": model_hyperparams,
            "train_config": train_config,
            "random_seed": seed,
            "preprocessing": config.as_dict(),
            "n_train_trials": int(X_tr.shape[0]),
            "n_val_trials": int(X_val.shape[0]),
            "n_test_trials": int(X_test.shape[0]),
            "train_class_counts": _class_counts(y_tr),
            "val_class_counts": _class_counts(y_val),
            "test_class_counts": _class_counts(y_test),
            "training": {
                "epochs_ran": len(history),
                "best_epoch": int(best_epoch),
                "best_val_loss": float(best_rec["val_loss"]),
                "best_val_acc": float(best_rec["val_acc"]),
                "final_train_acc": float(history[-1]["train_acc"]),
                "final_val_acc": float(history[-1]["val_acc"]),
            },
            "metrics": metrics,
            "files": {
                "predictions_csv": "predictions.csv",
                "training_log_csv": "training_log.csv",
                "confusion_matrix_png": None if args.no_plot else "confusion_matrix.png",
                "training_curve_png": None if args.no_plot else "training_curve.png",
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
                "train_accuracy_final": float(history[-1]["train_acc"]),
                "val_accuracy_best": float(best_rec["val_acc"]),
                "best_epoch": int(best_epoch),
                "epochs_ran": len(history),
                "chance_level": metrics["chance_level"],
                "confusion_matrix_png": None if args.no_plot else cm_rel,
                "training_curve_png": None if args.no_plot else curve_rel,
            }
        )

        print(
            f"[subject {subject}] test acc={metrics['accuracy']:.3f}, macro-F1={metrics['macro_f1']:.3f} "
            f"| best epoch={best_epoch} (val acc={best_rec['val_acc']:.3f}, {len(history)} ran) "
            f"| chance={metrics['chance_level']:.2f}",
            flush=True,
        )
        if metrics["accuracy"] < 0.35:
            print("  [DIAGNOSTIC] test accuracy is near chance - check before changing the method:", flush=True)
            print(f"    - label map        : {LABEL_MAP}", flush=True)
            print(f"    - train/val/test n : {X_tr.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}", flush=True)
            print(f"    - best/last val acc: {best_rec['val_acc']:.3f}/{history[-1]['val_acc']:.3f}", flush=True)

    # Sample std (ddof=1) across subjects; fall back to 0 for a single subject.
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

    # Comparison vs CSP + LDA (only for subjects present in both result sets).
    csp_scores = _read_csp_scores(Path(args.csp_dir))
    comparison = None
    comp_rows = []
    for b in per_subject_brief:
        if b["subject"] in csp_scores:
            a_acc, a_f1 = csp_scores[b["subject"]]
            comp_rows.append(
                {
                    "subject": b["subject"],
                    "a_acc": a_acc,
                    "a_f1": a_f1,
                    "b_acc": float(b["accuracy"]),
                    "b_f1": float(b["macro_f1"]),
                }
            )
    comp_csv_rel = None
    comp_fig_rel = None
    if comp_rows:
        comp_csv_rel = "comparison_vs_csp_lda.csv"
        save_model_comparison_csv(comp_rows, out_dir / comp_csv_rel, model_a="csp_lda", model_b="eegnet")
        if not args.no_plot:
            comp_fig_rel = "comparison_vs_csp_lda.png"
            plot_model_comparison(
                comp_rows,
                out_dir / comp_fig_rel,
                model_a="CSP+LDA",
                model_b="EEGNet",
                chance_level=round(1.0 / config.n_classes, 4),
                title=f"EEGNet vs CSP+LDA ({len(comp_rows)} subjects, {config.train_session} -> {config.test_session})",
            )
        csp_accs = np.array([r["a_acc"] for r in comp_rows])
        csp_f1s = np.array([r["a_f1"] for r in comp_rows])
        eeg_accs = np.array([r["b_acc"] for r in comp_rows])
        eeg_f1s = np.array([r["b_f1"] for r in comp_rows])
        comparison = {
            "reference": "csp_lda",
            "csp_dir": Path(args.csp_dir).as_posix(),
            "rows": comp_rows,
            "n_compared": len(comp_rows),
            "csp_mean_acc": float(csp_accs.mean()),
            "eegnet_mean_acc": float(eeg_accs.mean()),
            "acc_delta_mean": float((eeg_accs - csp_accs).mean()),
            "csp_mean_f1": float(csp_f1s.mean()),
            "eegnet_mean_f1": float(eeg_f1s.mean()),
            "f1_delta_mean": float((eeg_f1s - csp_f1s).mean()),
            "eegnet_wins": int((eeg_accs > csp_accs).sum()),
            "csv": comp_csv_rel,
            "png": comp_fig_rel,
        }

    summary = {
        "experiment": "eegnet",
        "dataset": config.dataset,
        "model": "EEGNet",
        "model_hyperparams": model_hyperparams,
        "train_config": train_config,
        "preprocessing_config_path": args.config,
        "preprocessing": config.as_dict(),
        "session_split": {"train": config.train_session, "test": config.test_session},
        "random_seed": seed,
        "label_map": dict(LABEL_MAP),
        "cache_dir": cache_dir,
        "subjects": per_subject_brief,
        "aggregate": aggregate,
        "comparison": comparison,
    }

    scores_csv_rel = "subject_scores.csv"
    _write_subject_scores_csv(per_subject_brief, out_dir / scores_csv_rel)
    subject_fig_rel = None
    if n_subjects >= 2 and not args.no_plot:
        subject_fig_rel = "subject_wise_scores.png"
        plot_subject_scores(
            per_subject_brief,
            out_dir / subject_fig_rel,
            chance_level=round(1.0 / config.n_classes, 4),
            mean_accuracy=aggregate["accuracy_mean"],
            std_accuracy=aggregate["accuracy_std"],
            title=f"EEGNet subject-wise ({n_subjects} subjects, {config.train_session} -> {config.test_session})",
        )
    summary["files"] = {
        "subject_scores_csv": scores_csv_rel,
        "subject_wise_png": subject_fig_rel,
        "comparison_csv": comp_csv_rel,
        "comparison_png": comp_fig_rel,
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
    if comparison:
        print(
            f"Vs CSP+LDA: EEGNet {comparison['eegnet_mean_acc']:.3f} vs CSP {comparison['csp_mean_acc']:.3f} "
            f"(delta {comparison['acc_delta_mean']:+.3f}); EEGNet wins {comparison['eegnet_wins']}/{comparison['n_compared']}"
        )
    print(f"Summary : {(out_dir / 'summary.md').as_posix()}")
    print(f"JSON    : {(out_dir / 'summary.json').as_posix()}")
    print(f"Scores  : {(out_dir / scores_csv_rel).as_posix()}")
    if subject_fig_rel:
        print(f"Figure  : {(out_dir / subject_fig_rel).as_posix()}")
    if comp_csv_rel:
        print(f"Compare : {(out_dir / comp_csv_rel).as_posix()}")
    print("=" * 70)
    print("RESULT: OK - EEGNet baseline complete (see metrics above).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001 - record the exact error for diagnosis
        print("\n=== EEGNET ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
