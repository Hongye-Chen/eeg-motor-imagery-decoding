"""Train and evaluate EEGNet across BNCI2014_001 sessions."""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)


def _write_markdown(summary: dict, seed_rows: list[dict], path: Path) -> None:
    cfg = summary["preprocessing"]
    hp = summary["model_hyperparams"]
    tc = summary["train_config"]
    split = summary["session_split"]
    val_desc = f"val_split={tc['val_split']}"
    if tc["val_fraction"] is not None:
        val_desc += f" (val_fraction={tc['val_fraction']})"
    input_desc = tc["input_standardization"]
    if tc["ems"] is not None:
        ems = tc["ems"]
        input_desc += (
            f" (factor_new={ems['factor_new']}, init_block_size={ems['init_block_size']}, eps={ems['eps']}, "
            f"{ems['unit']}; {ems['applied']})"
        )

    lines = [
        "# BNCI2014_001 - EEGNet Baseline",
        "",
        f"- Model: {summary['model']} "
        f"(F1={hp['F1']}, D={hp['D']}, F2={hp['F2']}, kernel_length={hp['kernel_length']}, drop_prob={hp['drop_prob']})",
        f"- Training: {tc['optimizer']} lr={tc['lr']}, wd={tc['weight_decay']}, batch={tc['batch_size']}, "
        f"<={tc['max_epochs']} epochs, early stop patience={tc['early_stopping_patience']} on {tc['monitor']}, "
        f"{val_desc}, select_after={tc['select_after']}, min_epochs={tc['min_epochs']}, "
        f"bn_momentum={hp['bn_momentum']}, bn_recalibrate={tc['bn_recalibrate']}",
        f"- Input: {input_desc} | Device: {tc['device']}",
        f"- Preprocessing: {cfg['expected_eeg_channels']} EEG | {cfg['fmin']}-{cfg['fmax']} Hz "
        f"| [{cfg['tmin']}, {cfg['tmax']}] s | {cfg['n_classes']} classes",
        f"- Cross-session split: `{split['train']} -> {split['test']}` "
        f"| Seeds: {', '.join(str(s) for s in summary['seeds'])}",
        f"- Label map (name -> code): `{summary['label_map']}`",
        "",
    ]

    lines += [
        "## Per subject (mean +/- std over seeds)",
        "",
        "| Subject | Test acc | Macro-F1 | Seeds | Chance |",
        "| --- | --- | --- | --- | --- |",
    ]
    for b in summary["subjects"]:
        lines.append(
            f"| {b['subject']:02d} | {b['accuracy']:.3f} +/- {b['accuracy_std_over_seeds']:.3f} "
            f"| {b['macro_f1']:.3f} +/- {b['macro_f1_std_over_seeds']:.3f} | {b['n_seeds']} | {b['chance_level']:.2f} |"
        )
    agg = summary["aggregate"]
    if agg["n_subjects"] > 1:
        lines.append(
            f"| **mean +/- std over subjects** | {agg['accuracy_mean']:.3f} +/- {agg['accuracy_std']:.3f} "
            f"| {agg['macro_f1_mean']:.3f} +/- {agg['macro_f1_std']:.3f} | | |"
        )

    lines += [
        "",
        "## Per subject and seed",
        "",
        "| Subject | Seed | Test acc | Macro-F1 | Best epoch | Epochs ran | Val acc (best) | Train acc (final) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in seed_rows:
        lines.append(
            f"| {r['subject']:02d} | {r['seed']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['best_epoch']} "
            f"| {r['epochs_ran']} | {r['best_val_acc']:.3f} | {r['final_train_acc']:.3f} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train/evaluate EEGNet on BNCI2014_001 (cross-session)."
    )
    parser.add_argument("--subjects", type=int, nargs="+", default=[1], help="Subject ids (default: 1).")
    parser.add_argument("--data-dir", default="data", help="Project-relative MOABB/MNE cache dir.")
    parser.add_argument("--config", default="configs/preprocessing.yaml", help="Preprocessing config YAML.")
    parser.add_argument("--output-dir", default="results/eegnet", help="Where to write results.")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Training seeds; each subject is trained once per seed (default: 42 43 44).",
    )
    parser.add_argument("--f1", type=int, default=8, help="EEGNet F1 temporal filters (default: 8).")
    parser.add_argument("--d", type=int, default=2, help="EEGNet D depth multiplier (default: 2).")
    parser.add_argument("--f2", type=int, default=None, help="EEGNet F2 (default: F1*D).")
    parser.add_argument("--kernel-length", type=int, default=125, help="EEGNet temporal kernel length (default: 125).")
    parser.add_argument("--drop-prob", type=float, default=0.5, help="EEGNet dropout prob (default: 0.5).")
    parser.add_argument("--bn-momentum", type=float, default=0.1, help="BatchNorm momentum (default: 0.1).")
    parser.add_argument(
        "--bn-recalibrate",
        action="store_true",
        help="Recompute BatchNorm statistics from the training trials before each validation pass.",
    )
    parser.add_argument("--max-epochs", type=int, default=500, help="Max training epochs (default: 500).")
    parser.add_argument(
        "--select-after",
        type=int,
        default=20,
        help="Epochs 1..N can't be selected as best and don't count toward patience (default: 20).",
    )
    parser.add_argument("--min-epochs", type=int, default=100, help="Earliest epoch training may stop (default: 100).")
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
    parser.add_argument(
        "--val-split",
        default="last_run",
        choices=["last_run", "random"],
        help="Validation set: the last run of the train session, or a random stratified fraction (default: last_run).",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.2,
        help="Val fraction of the train session with --val-split random (default: 0.2).",
    )
    parser.add_argument(
        "--input-norm",
        default="ems",
        choices=["ems", "zscore"],
        help="Input scaling: exponential moving standardization per run, or per-channel z-score "
        "with training statistics (default: ems).",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Compute device (default: auto).")
    args = parser.parse_args()

    import numpy as np
    from sklearn.model_selection import train_test_split

    from eeg_bci.config import CLASSES, LABEL_MAP, load_config
    from eeg_bci.deep import (
        check_selection_window,
        predict_eegnet,
        resolve_device,
        save_training_log_csv,
        set_seeds,
        standardize_by_train,
        train_eegnet,
    )
    from eeg_bci.evaluation import (
        compute_metrics,
        save_json,
        save_predictions_csv,
    )
    from eeg_bci.models import build_eegnet, eegnet_effective_f2
    from eeg_bci.preprocessing import (
        configure_dataset_cache,
        load_subject,
        load_subject_ems,
        split_by_session,
        split_by_session_last_run_val,
    )

    check_selection_window(args.max_epochs, args.select_after, args.min_epochs)
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError(f"--seeds must be unique, got {args.seeds}.")

    config = load_config(args.config)

    device = resolve_device(args.device)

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
        "bn_momentum": args.bn_momentum,
    }
    ems_params = {"factor_new": 1e-3, "init_block_size": 1000, "eps": 1e-4}
    if args.input_norm == "ems":
        input_standardization = "exponential moving standardization (braindecode)"
        ems_config = {**ems_params, "unit": "uV", "applied": "per run, after band-pass, before epoching"}
    else:
        input_standardization = "per-channel z-score (train stats only)"
        ems_config = None
    train_config = {
        "optimizer": "adamw",
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "max_epochs": args.max_epochs,
        "early_stopping_patience": args.patience,
        "monitor": args.monitor,
        "select_after": args.select_after,
        "min_epochs": args.min_epochs,
        "bn_recalibrate": args.bn_recalibrate,
        "val_split": args.val_split,
        "val_fraction": args.val_fraction if args.val_split == "random" else None,
        "input_standardization": input_standardization,
        "ems": ems_config,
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
    print(
        f"Training      : adamw lr={args.lr} bs={args.batch_size} <= {args.max_epochs} ep, patience={args.patience} on {args.monitor}, "
        f"select_after={args.select_after}, min_epochs={args.min_epochs}"
    )
    print(f"BatchNorm     : momentum={args.bn_momentum}, recalibrate={args.bn_recalibrate}")
    print(
        f"Split         : {config.train_session} -> {config.test_session} "
        f"| Seeds: {', '.join(str(s) for s in args.seeds)} | Device: {device}"
    )
    if args.val_split == "last_run":
        print(f"Validation    : last run of {config.train_session}")
    else:
        print(f"Validation    : random stratified {args.val_fraction} of {config.train_session}")
    if ems_config is not None:
        print(
            f"Input         : {input_standardization}, factor_new={ems_params['factor_new']}, "
            f"init_block_size={ems_params['init_block_size']}, eps={ems_params['eps']} ({ems_config['applied']})"
        )
    else:
        print(f"Input         : {input_standardization}")
    print(f"Cache dir     : {cache_dir}")
    print(f"Subjects      : {args.subjects}")
    print("-" * 70)

    def _split(X, y, meta, split_seed):
        """Return model-ready learning/validation/test arrays and the validation run label."""
        if args.val_split == "last_run":
            X_tr, y_tr, X_val, y_val, X_test, y_test, val_run = split_by_session_last_run_val(X, y, meta, config)
        else:
            X_train, y_train, X_test, y_test = split_by_session(X, y, meta, config)
            # Derive validation data from training; keep the test session held out.
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_train,
                y_train,
                test_size=args.val_fraction,
                random_state=split_seed,
                stratify=y_train,
            )
            val_run = None
        if args.input_norm == "zscore":
            # Fit channel standardization on the training subset only.
            X_tr, X_val, X_test = standardize_by_train(X_tr, X_val, X_test)
        else:
            X_tr, X_val, X_test = (arr.astype("float32") for arr in (X_tr, X_val, X_test))
        return X_tr, y_tr, X_val, y_val, X_test, y_test, val_run

    # Sample standard deviation is undefined for a single value.
    seed_ddof = 1 if len(args.seeds) > 1 else 0
    subject_entries: list[dict] = []
    seed_rows: list[dict] = []

    for subject in args.subjects:
        print(f"[subject {subject}] loading + building epochs ...", flush=True)
        if args.input_norm == "ems":
            X, y, meta = load_subject_ems(subject, config, **ems_params)
        else:
            X, y, meta = load_subject(subject, config)
        shared_split = _split(X, y, meta, None) if args.val_split == "last_run" else None

        seed_accs: list[float] = []
        seed_f1s: list[float] = []
        for seed in args.seeds:
            split = shared_split if shared_split is not None else _split(X, y, meta, seed)
            X_tr, y_tr, X_val, y_val, X_test, y_test, val_run = split
            if seed == args.seeds[0]:
                # With --val-split random the per-class counts differ by a trial between seeds;
                # the first seed's are recorded.
                subject_entry = {
                    "subject": int(subject),
                    "val_run": val_run,
                    "n_train_trials": int(X_tr.shape[0]),
                    "n_val_trials": int(X_val.shape[0]),
                    "n_test_trials": int(X_test.shape[0]),
                    "train_class_counts": _class_counts(y_tr),
                    "val_class_counts": _class_counts(y_val),
                    "test_class_counts": _class_counts(y_test),
                }

            print(f"[subject {subject} seed {seed}] training EEGNet on {device} ...", flush=True)
            set_seeds(seed, cuda=device == "cuda")
            model = build_eegnet(
                n_chans=X_tr.shape[1],
                n_times=X_tr.shape[2],
                n_classes=config.n_classes,
                F1=args.f1,
                D=args.d,
                F2=args.f2,
                kernel_length=args.kernel_length,
                drop_prob=args.drop_prob,
                bn_momentum=args.bn_momentum,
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
                bn_recalibrate=args.bn_recalibrate,
                select_after=args.select_after,
                min_epochs=args.min_epochs,
            )
            y_pred = predict_eegnet(model, X_test, device=device)
            metrics = compute_metrics(y_test, y_pred, CLASSES)

            best_rec = history[best_epoch - 1] if best_epoch else history[-1]
            training = {
                "epochs_ran": len(history),
                "best_epoch": int(best_epoch),
                "best_val_loss": float(best_rec["val_loss"]),
                "best_val_acc": float(best_rec["val_acc"]),
                "final_train_acc": float(history[-1]["train_acc"]),
                "final_val_acc": float(history[-1]["val_acc"]),
            }

            seed_dir = out_dir / f"subject_{subject:02d}" / f"seed_{seed:02d}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            save_predictions_csv(y_test, y_pred, CLASSES, seed_dir / "predictions.csv")
            save_training_log_csv(history, seed_dir / "training_log.csv")
            save_json(
                {
                    "subject": int(subject),
                    "seed": int(seed),
                    "training": training,
                    "metrics": metrics,
                    "files": {
                        "predictions_csv": "predictions.csv",
                        "training_log_csv": "training_log.csv",
                    },
                },
                seed_dir / "metrics.json",
            )

            seed_accs.append(metrics["accuracy"])
            seed_f1s.append(metrics["macro_f1"])
            seed_rows.append(
                {
                    "subject": int(subject),
                    "seed": int(seed),
                    "accuracy": metrics["accuracy"],
                    "macro_f1": metrics["macro_f1"],
                    "best_epoch": training["best_epoch"],
                    "epochs_ran": training["epochs_ran"],
                    "best_val_acc": training["best_val_acc"],
                    "final_train_acc": training["final_train_acc"],
                }
            )

            print(
                f"[subject {subject} seed {seed}] test acc={metrics['accuracy']:.3f}, macro-F1={metrics['macro_f1']:.3f} "
                f"| best epoch={best_epoch} (val acc={best_rec['val_acc']:.3f}, {len(history)} ran) "
                f"| chance={metrics['chance_level']:.2f}",
                flush=True,
            )
            if metrics["accuracy"] < 0.35:
                print("  [DIAGNOSTIC] test accuracy is near chance - check before changing the method:", flush=True)
                print(f"    - label map        : {LABEL_MAP}", flush=True)
                print(f"    - train/val/test n : {X_tr.shape[0]}/{X_val.shape[0]}/{X_test.shape[0]}", flush=True)
                print(f"    - best/last val acc: {best_rec['val_acc']:.3f}/{history[-1]['val_acc']:.3f}", flush=True)

        subject_entry.update(
            {
                "accuracy": float(np.mean(seed_accs)),
                "macro_f1": float(np.mean(seed_f1s)),
                "accuracy_std_over_seeds": float(np.std(seed_accs, ddof=seed_ddof)),
                "macro_f1_std_over_seeds": float(np.std(seed_f1s, ddof=seed_ddof)),
                "std_ddof": seed_ddof,
                "n_seeds": len(args.seeds),
                "chance_level": metrics["chance_level"],
            }
        )
        subject_entries.append(subject_entry)
        print(
            f"[subject {subject}] mean over {len(args.seeds)} seed(s): "
            f"acc={subject_entry['accuracy']:.3f}+/-{subject_entry['accuracy_std_over_seeds']:.3f}, "
            f"macro-F1={subject_entry['macro_f1']:.3f}+/-{subject_entry['macro_f1_std_over_seeds']:.3f}",
            flush=True,
        )

    # Sample standard deviation is undefined for a single subject.
    n_subjects = len(subject_entries)
    std_ddof = 1 if n_subjects > 1 else 0
    accuracies = [entry["accuracy"] for entry in subject_entries]
    macro_f1s = [entry["macro_f1"] for entry in subject_entries]
    aggregate = {
        "n_subjects": n_subjects,
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies, ddof=std_ddof)),
        "macro_f1_mean": float(np.mean(macro_f1s)),
        "macro_f1_std": float(np.std(macro_f1s, ddof=std_ddof)),
        "std_ddof": std_ddof,
        "accuracy_mean_per_seed": {
            str(seed): float(np.mean([row["accuracy"] for row in seed_rows if row["seed"] == seed]))
            for seed in args.seeds
        },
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
        "seeds": [int(seed) for seed in args.seeds],
        "label_map": dict(LABEL_MAP),
        "cache_dir": cache_dir,
        "subjects": subject_entries,
        "aggregate": aggregate,
    }

    save_json(summary, out_dir / "summary.json")
    _write_markdown(summary, seed_rows, out_dir / "summary.md")

    print("-" * 70)
    if aggregate["n_subjects"] > 1:
        print(
            f"Aggregate : acc={aggregate['accuracy_mean']:.3f}+/-{aggregate['accuracy_std']:.3f}, "
            f"macro-F1={aggregate['macro_f1_mean']:.3f}+/-{aggregate['macro_f1_std']:.3f} "
            f"over {aggregate['n_subjects']} subjects"
        )
    print(f"Summary : {(out_dir / 'summary.md').as_posix()}")
    print(f"JSON    : {(out_dir / 'summary.json').as_posix()}")
    print("=" * 70)
    print("RESULT: OK - EEGNet baseline complete (see metrics above).")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:  # noqa: BLE001
        print("\n=== EEGNET ERROR (exact traceback) ===", file=sys.stderr)
        traceback.print_exc()
        sys.exit(2)
