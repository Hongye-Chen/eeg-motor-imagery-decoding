"""Compare EEGNet with CSP + LDA on BNCI2014_001: numbers, tables, and two figures."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import scipy
import yaml
from matplotlib import colormaps
from matplotlib.colors import is_color_like
from scipy import stats

EXPECTED_SUBJECTS = list(range(1, 10))
MODELS = ("csp_lda", "eegnet")
MODEL_NAMES = {"csp_lda": "CSP + LDA", "eegnet": "EEGNet"}
FIGURE_NAMES = ("accuracy_comparison", "confusion_comparison")
TIE_TOLERANCE = 1e-9
STD_DDOF = 1
_MISSING = object()


class InputError(Exception):
    """A problem in an input folder or the style file, found before anything is written."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare EEGNet with CSP + LDA on BNCI2014_001.")
    parser.add_argument("--eegnet-dir", default="results/eegnet", help="Run folder written by scripts/run_eegnet.py.")
    parser.add_argument("--csp-dir", default="results/csp_lda", help="Run folder of the CSP + LDA baseline.")
    parser.add_argument("--output-dir", default="results/comparison", help="Folder for the comparison files.")
    parser.add_argument("--style", default="configs/figures.yaml", help="YAML file with colours, figure sizes and dpi.")
    return parser.parse_args()


def _rel(path) -> str:
    try:
        return Path(os.path.relpath(Path(path).resolve(), PROJECT_ROOT)).as_posix()
    except ValueError:
        return Path(path).as_posix()


def _require(mapping, key: str, where: str):
    if not isinstance(mapping, dict) or key not in mapping:
        raise InputError(f"{where}: missing key '{key}'")
    return mapping[key]


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise InputError(f"file not found: {_rel(path)}")
    return json.loads(path.read_text(encoding="utf-8"))


def _positive_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and value > 0


def load_style(path: Path) -> dict:
    if not path.is_file():
        raise InputError(f"style file not found: {_rel(path)}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    problems: list[str] = []

    def get(dotted: str):
        node = raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                problems.append(f"missing key '{dotted}'")
                return _MISSING
            node = node[part]
        return node

    style: dict = {"model_colors": {}, "sizes": {}}
    for key in ("common.dpi", "common.font_size"):
        value = get(key)
        if value is not _MISSING and not _positive_number(value):
            problems.append(f"'{key}' must be a positive number, got {value!r}")
        style[key.split(".")[-1]] = value

    value = get("common.chance_color")
    if value is not _MISSING and not is_color_like(value):
        problems.append(f"'common.chance_color' is not a valid colour: {value!r}")
    style["chance_color"] = value

    for model in MODELS:
        key = f"compare_models.model_colors.{model}"
        value = get(key)
        if value is not _MISSING and not is_color_like(value):
            problems.append(f"'{key}' is not a valid colour: {value!r}")
        style["model_colors"][model] = value

    cmap = get("common.confusion_cmap")
    if cmap is not _MISSING and not (isinstance(cmap, str) and cmap in colormaps):
        problems.append(f"'common.confusion_cmap' is not a matplotlib colour map: {cmap!r}")
    style["confusion_cmap"] = cmap

    for name in FIGURE_NAMES:
        key = f"compare_models.sizes.{name}"
        value = get(key)
        if value is not _MISSING and not (
            isinstance(value, list) and len(value) == 2 and all(_positive_number(v) for v in value)
        ):
            problems.append(f"'{key}' must be [width, height] in inches, got {value!r}")
        style["sizes"][name] = value

    if problems:
        raise InputError(f"style file {_rel(path)}: " + "; ".join(problems))
    return style


def _dict_diff(a, b, prefix: str) -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        lines: list[str] = []
        for key in list(a) + [k for k in b if k not in a]:
            path = f"{prefix}.{key}"
            if key not in a:
                lines.append(f"{path}: missing in csp_lda, eegnet={b[key]!r}")
            elif key not in b:
                lines.append(f"{path}: csp_lda={a[key]!r}, missing in eegnet")
            else:
                lines.extend(_dict_diff(a[key], b[key], path))
        return lines
    return [] if a == b else [f"{prefix}: csp_lda={a!r}, eegnet={b!r}"]


def check_protocol(csp_summary: dict, eeg_summary: dict) -> tuple[dict, list[str]]:
    differences: list[str] = []
    csp_pre = csp_summary.get("preprocessing", _MISSING)
    eeg_pre = eeg_summary.get("preprocessing", _MISSING)
    if csp_pre is _MISSING or eeg_pre is _MISSING:
        for model, block in (("csp_lda", csp_pre), ("eegnet", eeg_pre)):
            if block is _MISSING:
                differences.append(f"preprocessing: missing in the {model} summary.json")
    else:
        differences.extend(_dict_diff(csp_pre, eeg_pre, "preprocessing"))

    subject_lists = {}
    for model, summary in (("csp_lda", csp_summary), ("eegnet", eeg_summary)):
        entries = summary.get("subjects", [])
        subjects = [entry.get("subject") for entry in entries if isinstance(entry, dict)]
        subject_lists[model] = subjects
        if sorted(subjects, key=str) != sorted(EXPECTED_SUBJECTS, key=str) or len(subjects) != len(entries):
            differences.append(f"{model} subjects: {subjects} (expected {EXPECTED_SUBJECTS})")

    record = {
        "passed": not differences,
        "preprocessing_equal": csp_pre is not _MISSING and csp_pre == eeg_pre,
        "expected_subjects": EXPECTED_SUBJECTS,
        "subjects_csp_lda": subject_lists["csp_lda"],
        "subjects_eegnet": subject_lists["eegnet"],
    }
    return record, differences


def load_inputs(csp_dir: Path, eeg_dir: Path, csp_summary: dict, eeg_summary: dict) -> dict:
    eeg_where = _rel(eeg_dir / "summary.json")
    csp_where = _rel(csp_dir / "summary.json")
    seeds = [int(s) for s in _require(eeg_summary, "seeds", eeg_where)]
    if not seeds:
        raise InputError(f"{eeg_where}: lists no seeds")
    csp_entries = {entry["subject"]: entry for entry in csp_summary["subjects"]}
    eeg_entries = {entry["subject"]: entry for entry in eeg_summary["subjects"]}
    for subject in EXPECTED_SUBJECTS:
        for key in ("accuracy", "macro_f1", "chance_level"):
            _require(csp_entries[subject], key, f"{csp_where} subject {subject}")
        for key in (
            "accuracy",
            "macro_f1",
            "accuracy_std_over_seeds",
            "macro_f1_std_over_seeds",
            "std_ddof",
            "chance_level",
        ):
            _require(eeg_entries[subject], key, f"{eeg_where} subject {subject}")
    accuracy_mean_per_seed = _require(
        _require(eeg_summary, "aggregate", eeg_where), "accuracy_mean_per_seed", f"{eeg_where} aggregate"
    )

    paths = {("csp_lda", s, None): csp_dir / f"subject_{s:02d}" / "metrics.json" for s in EXPECTED_SUBJECTS}
    for s in EXPECTED_SUBJECTS:
        for seed in seeds:
            paths[("eegnet", s, seed)] = eeg_dir / f"subject_{s:02d}" / f"seed_{seed:02d}" / "metrics.json"
    missing = [_rel(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise InputError("missing input file(s): " + ", ".join(missing))

    labels = None
    metrics: dict = {}
    for key, path in paths.items():
        where = _rel(path)
        block = _require(_load_json(path), "metrics", where)
        run_labels = list(_require(block, "confusion_matrix_labels", f"{where} metrics"))
        if labels is None:
            labels = run_labels
        elif run_labels != labels:
            raise InputError(f"{where}: confusion_matrix_labels {run_labels} differ from {labels}")
        per_class = _require(block, "per_class_f1", f"{where} metrics")
        if sorted(per_class) != sorted(labels):
            raise InputError(f"{where}: per_class_f1 classes {sorted(per_class)} differ from {labels}")
        matrix = np.asarray(_require(block, "confusion_matrix", f"{where} metrics"), dtype=np.int64)
        if matrix.shape != (len(labels), len(labels)):
            raise InputError(f"{where}: confusion_matrix shape {matrix.shape} does not match {len(labels)} labels")
        metrics[key] = {"per_class_f1": {c: float(per_class[c]) for c in labels}, "confusion_matrix": matrix}

    for s in EXPECTED_SUBJECTS:
        csp_counts = metrics[("csp_lda", s, None)]["confusion_matrix"].sum(axis=1)
        for seed in seeds:
            eeg_counts = metrics[("eegnet", s, seed)]["confusion_matrix"].sum(axis=1)
            if not np.array_equal(csp_counts, eeg_counts):
                raise InputError(
                    f"subject {s}: test class counts differ (csp_lda {csp_counts.tolist()}, "
                    f"eegnet seed {seed} {eeg_counts.tolist()})"
                )

    chance_levels = sorted(
        {float(csp_entries[s]["chance_level"]) for s in EXPECTED_SUBJECTS}
        | {float(eeg_entries[s]["chance_level"]) for s in EXPECTED_SUBJECTS}
    )
    if len(chance_levels) != 1:
        raise InputError(f"subjects have different chance levels {chance_levels}")

    return {
        "seeds": seeds,
        "csp_entries": csp_entries,
        "eeg_entries": eeg_entries,
        "accuracy_mean_per_seed": {str(k): float(v) for k, v in accuracy_mean_per_seed.items()},
        "labels": labels,
        "metrics": metrics,
        "chance_level": chance_levels[0],
    }


def _mean_std(values) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=STD_DDOF))


def _wilcoxon_method(differences: np.ndarray) -> tuple[str, int, bool]:
    """Name the method scipy's ``method="auto"`` picks for these paired differences."""
    nonzero = differences[differences != 0]
    n_zero = int(differences.size - nonzero.size)
    has_ties = bool(np.unique(np.abs(nonzero)).size < nonzero.size)
    if differences.size > 50:
        method = "normal approximation"
    elif not has_ties and n_zero == 0:
        method = "exact"
    elif differences.size <= 13:
        method = "permutation (all sign assignments)"
    else:
        method = "normal approximation"
    return method, n_zero, has_ties


def compute(inputs: dict) -> dict:
    seeds, labels, metrics = inputs["seeds"], inputs["labels"], inputs["metrics"]
    rows = []
    for s in EXPECTED_SUBJECTS:
        c, e = inputs["csp_entries"][s], inputs["eeg_entries"][s]
        csp_acc, csp_f1 = float(c["accuracy"]), float(c["macro_f1"])
        eeg_acc, eeg_f1 = float(e["accuracy"]), float(e["macro_f1"])
        rows.append(
            {
                "subject": s,
                "csp_lda_accuracy": csp_acc,
                "csp_lda_macro_f1": csp_f1,
                "eegnet_accuracy": eeg_acc,
                "eegnet_accuracy_std_over_seeds": float(e["accuracy_std_over_seeds"]),
                "eegnet_macro_f1": eeg_f1,
                "eegnet_macro_f1_std_over_seeds": float(e["macro_f1_std_over_seeds"]),
                "accuracy_difference": eeg_acc - csp_acc,
                "macro_f1_difference": eeg_f1 - csp_f1,
            }
        )

    across: dict = {"n_subjects": len(rows), "std_ddof": STD_DDOF}
    for model in MODELS:
        acc_mean, acc_std = _mean_std([r[f"{model}_accuracy"] for r in rows])
        f1_mean, f1_std = _mean_std([r[f"{model}_macro_f1"] for r in rows])
        across[model] = {
            "accuracy_mean": acc_mean,
            "accuracy_std": acc_std,
            "macro_f1_mean": f1_mean,
            "macro_f1_std": f1_std,
        }
    acc_diffs = np.array([r["accuracy_difference"] for r in rows])
    across["accuracy_difference_mean"] = float(np.mean(acc_diffs))
    across["macro_f1_difference_mean"] = float(np.mean([r["macro_f1_difference"] for r in rows]))
    across["n_subjects_eegnet_higher"] = int(np.sum(acc_diffs > TIE_TOLERANCE))
    across["n_subjects_csp_lda_higher"] = int(np.sum(acc_diffs < -TIE_TOLERANCE))
    across["n_subjects_tied"] = int(np.sum(np.abs(acc_diffs) <= TIE_TOLERANCE))
    across["tie_tolerance"] = TIE_TOLERANCE
    across["eegnet_seed_std_ddof"] = int(inputs["eeg_entries"][EXPECTED_SUBJECTS[0]]["std_ddof"])
    across["eegnet_accuracy_mean_per_seed"] = inputs["accuracy_mean_per_seed"]

    eeg_accuracy = np.array([r["eegnet_accuracy"] for r in rows])
    csp_accuracy = np.array([r["csp_lda_accuracy"] for r in rows])
    result = stats.wilcoxon(eeg_accuracy, csp_accuracy, alternative="two-sided")
    method, n_zero, has_ties = _wilcoxon_method(eeg_accuracy - csp_accuracy)
    test = {
        "name": "Wilcoxon signed-rank",
        "pairs": "per-subject test accuracy (EEGNet seed mean, CSP+LDA)",
        "alternative": "two-sided",
        "n": int(eeg_accuracy.size),
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "method": method,
        "zero_method": "wilcox",
        "n_zero_differences": n_zero,
        "tied_absolute_differences": has_ties,
        "scipy_version": scipy.__version__,
    }

    per_class_f1 = {
        "csp_lda": {
            c: float(np.mean([metrics[("csp_lda", s, None)]["per_class_f1"][c] for s in EXPECTED_SUBJECTS]))
            for c in labels
        },
        "eegnet": {
            c: float(
                np.mean(
                    [
                        np.mean([metrics[("eegnet", s, seed)]["per_class_f1"][c] for seed in seeds])
                        for s in EXPECTED_SUBJECTS
                    ]
                )
            )
            for c in labels
        },
    }

    pooled = {
        "labels": labels,
        "csp_lda": sum(metrics[("csp_lda", s, None)]["confusion_matrix"] for s in EXPECTED_SUBJECTS).tolist(),
        "eegnet": sum(
            metrics[("eegnet", s, seed)]["confusion_matrix"] for s in EXPECTED_SUBJECTS for seed in seeds
        ).tolist(),
    }
    return {"per_subject": rows, "across_subjects": across, "test": test, "per_class_f1": per_class_f1, "pooled": pooled}


def _save(fig, path: Path, dpi) -> None:
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(_rel(path), flush=True)


def plot_accuracy_comparison(results: dict, inputs: dict, style: dict, test_session: str, path: Path) -> None:
    rows, across = results["per_subject"], results["across_subjects"]
    fig, ax = plt.subplots(figsize=style["sizes"]["accuracy_comparison"], layout="constrained")
    x = np.arange(len(rows))
    width = 0.38
    for offset, model in ((-width / 2, "csp_lda"), (width / 2, "eegnet")):
        ax.bar(
            x + offset,
            [r[f"{model}_accuracy"] for r in rows],
            width=width,
            color=style["model_colors"][model],
            label=f"{MODEL_NAMES[model]}",
        )
    chance = inputs["chance_level"]
    ax.axhline(chance, color=style["chance_color"], ls="--", lw=1, label=f"Chance ({chance:.2f})")
    ax.set_xticks(x, [f"{r['subject']:02d}" for r in rows])
    ax.set_xlabel("Subject")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1)
    ax.set_title(f"CSP + LDA and EEGNet test accuracy")
    ax.legend(loc="upper right")
    _save(fig, path, style["dpi"])


def plot_confusion_comparison(results: dict, style: dict, test_session: str, path: Path) -> None:
    pooled = results["pooled"]
    labels = pooled["labels"]
    n = len(labels)
    cmap = colormaps[style["confusion_cmap"]]
    fig, axes = plt.subplots(
        1, len(MODELS), figsize=style["sizes"]["confusion_comparison"], sharex=True, sharey=True, layout="constrained"
    )
    image = None
    for ax, model in zip(axes, MODELS):
        counts = np.asarray(pooled[model], dtype=float)
        row_sums = counts.sum(axis=1, keepdims=True)
        fractions = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums > 0)
        image = ax.imshow(fractions, cmap=cmap, vmin=0, vmax=1)
        for r in range(n):
            for c in range(n):
                value = fractions[r, c]
                text_color = cmap(1.0) if value < 0.5 else cmap(0.0)
                ax.text(c, r, f"{100 * value:.0f}%", ha="center", va="center", color=text_color)
        ax.set_xticks(range(n), labels, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(n), labels)
        ax.set_xlabel("Predicted class")
        ax.set_title(MODEL_NAMES[model])
    axes[0].set_ylabel("True class")
    fig.colorbar(image, ax=list(axes), label="Fraction of true-class trials")
    fig.suptitle(f"Confusion matrices")
    _save(fig, path, style["dpi"])


def _pm(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def write_markdown(record: dict, path: Path, figure_names: dict) -> None:
    pre, protocol, across, test = (
        record["preprocessing"],
        record["protocol_check"],
        record["across_subjects"],
        record["test"],
    )
    lines = [
        "# Model comparison: CSP + LDA and EEGNet",
        "",
        "## Inputs and protocol",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| CSP + LDA results | `{record['inputs']['csp_lda']}` |",
        f"| EEGNet results | `{record['inputs']['eegnet']}` |",
        f"| EEGNet seeds | {', '.join(str(s) for s in record['eegnet_seeds'])} |",
        f"| Dataset | {pre['dataset']} |",
        f"| Train / test session | {pre['train_session']} / {pre['test_session']} |",
        f"| Band-pass | {pre['fmin']}-{pre['fmax']} Hz |",
        f"| Window | {pre['tmin']}-{pre['tmax']} s |",
        f"| Sampling rate | {pre['sfreq']} Hz |",
        f"| Preprocessing blocks equal | {'yes' if protocol['preprocessing_equal'] else 'no'} |",
        f"| Subjects (CSP + LDA / EEGNet) | {len(protocol['subjects_csp_lda'])} / {len(protocol['subjects_eegnet'])} |",
        f"| Protocol check | {'passed' if protocol['passed'] else 'failed'} |",
        "",
        "## Per subject",
        "",
        "EEGNet: mean ± std over seeds (ddof "
        f"{across['eegnet_seed_std_ddof']}). Differences: EEGNet - CSP + LDA.",
        "",
        "| Subject | CSP + LDA accuracy | EEGNet accuracy | Accuracy difference "
        "| CSP + LDA macro-F1 | EEGNet macro-F1 | Macro-F1 difference |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in record["per_subject"]:
        lines.append(
            f"| {r['subject']:02d} | {r['csp_lda_accuracy']:.3f} "
            f"| {_pm(r['eegnet_accuracy'], r['eegnet_accuracy_std_over_seeds'])} "
            f"| {r['accuracy_difference']:+.3f} | {r['csp_lda_macro_f1']:.3f} "
            f"| {_pm(r['eegnet_macro_f1'], r['eegnet_macro_f1_std_over_seeds'])} "
            f"| {r['macro_f1_difference']:+.3f} |"
        )
    csp, eeg = across["csp_lda"], across["eegnet"]
    lines += [
        "",
        "## Across subjects",
        "",
        f"Mean ± std over {across['n_subjects']} subjects (ddof {across['std_ddof']}).",
        "",
        "| Metric | CSP + LDA | EEGNet | Mean difference (EEGNet - CSP + LDA) |",
        "|---|---|---|---|",
        f"| Accuracy | {_pm(csp['accuracy_mean'], csp['accuracy_std'])} "
        f"| {_pm(eeg['accuracy_mean'], eeg['accuracy_std'])} | {across['accuracy_difference_mean']:+.3f} |",
        f"| Macro-F1 | {_pm(csp['macro_f1_mean'], csp['macro_f1_std'])} "
        f"| {_pm(eeg['macro_f1_mean'], eeg['macro_f1_std'])} | {across['macro_f1_difference_mean']:+.3f} |",
        "",
        f"| Subjects by accuracy (tie: difference within {across['tie_tolerance']:g}) | Count |",
        "|---|---|",
        f"| EEGNet higher | {across['n_subjects_eegnet_higher']} |",
        f"| CSP + LDA higher | {across['n_subjects_csp_lda_higher']} |",
        f"| Tied | {across['n_subjects_tied']} |",
        "",
        "| EEGNet seed | Mean accuracy over subjects |",
        "|---|---|",
    ]
    lines += [f"| {seed} | {value:.3f} |" for seed, value in across["eegnet_accuracy_mean_per_seed"].items()]
    lines += [
        "",
        "## Test",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Test | {test['name']}, {test['alternative']} |",
        f"| Pairs | {test['pairs']} |",
        f"| n | {test['n']} |",
        f"| Statistic | {test['statistic']:.3f} |",
        f"| p-value | {test['p_value']:.3g} |",
        f"| Method | {test['method']} |",
        f"| Zero method | {test['zero_method']} |",
        f"| Zero differences | {test['n_zero_differences']} |",
        f"| Tied absolute differences | {'yes' if test['tied_absolute_differences'] else 'no'} |",
        f"| SciPy | {test['scipy_version']} |",
        "",
        "## Per-class F1",
        "",
        "Mean over subjects; EEGNet averaged over seeds first.",
        "",
        "| Class | CSP + LDA | EEGNet |",
        "|---|---|---|",
    ]
    for c in record["pooled_confusion_matrices"]["labels"]:
        lines.append(f"| {c} | {record['per_class_f1']['csp_lda'][c]:.3f} | {record['per_class_f1']['eegnet'][c]:.3f} |")
    lines += [
        "",
        "## Figures",
        "",
        f"![Test accuracy per subject]({figure_names['accuracy_comparison']})",
        "",
        f"![Pooled confusion matrices]({figure_names['confusion_comparison']})",
        "",
    ]
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(_rel(path), flush=True)


def print_console(results: dict) -> None:
    print(
        f"{'Subject':<8}{'CSP+LDA acc':>12}{'EEGNet acc':>20}{'diff':>9}"
        f"{'CSP+LDA F1':>12}{'EEGNet F1':>20}{'diff':>9}",
        flush=True,
    )
    for r in results["per_subject"]:
        eeg_acc = f"{r['eegnet_accuracy']:.3f} +/- {r['eegnet_accuracy_std_over_seeds']:.3f}"
        eeg_f1 = f"{r['eegnet_macro_f1']:.3f} +/- {r['eegnet_macro_f1_std_over_seeds']:.3f}"
        subject = f"{r['subject']:02d}"
        print(
            f"{subject:<8}{r['csp_lda_accuracy']:>12.3f}{eeg_acc:>20}{r['accuracy_difference']:>+9.3f}"
            f"{r['csp_lda_macro_f1']:>12.3f}{eeg_f1:>20}{r['macro_f1_difference']:>+9.3f}",
            flush=True,
        )
    a = results["across_subjects"]
    csp, eeg = a["csp_lda"], a["eegnet"]
    print(
        f"Across {a['n_subjects']} subjects: accuracy CSP+LDA {csp['accuracy_mean']:.3f} +/- {csp['accuracy_std']:.3f}, "
        f"EEGNet {eeg['accuracy_mean']:.3f} +/- {eeg['accuracy_std']:.3f}, mean diff {a['accuracy_difference_mean']:+.3f}; "
        f"macro-F1 CSP+LDA {csp['macro_f1_mean']:.3f}, EEGNet {eeg['macro_f1_mean']:.3f}, "
        f"mean diff {a['macro_f1_difference_mean']:+.3f}; subjects EEGNet higher {a['n_subjects_eegnet_higher']}, "
        f"CSP+LDA higher {a['n_subjects_csp_lda_higher']}, tied {a['n_subjects_tied']}",
        flush=True,
    )
    t = results["test"]
    print(
        f"Wilcoxon signed-rank ({t['alternative']}, n={t['n']}, method={t['method']}, zero_method={t['zero_method']}): "
        f"statistic={t['statistic']:.3f}, p={t['p_value']:.3g}",
        flush=True,
    )


def main() -> int:
    args = parse_args()
    csp_dir, eeg_dir, output_dir = Path(args.csp_dir), Path(args.eegnet_dir), Path(args.output_dir)

    csp_summary = _load_json(csp_dir / "summary.json")
    eeg_summary = _load_json(eeg_dir / "summary.json")
    protocol, differences = check_protocol(csp_summary, eeg_summary)
    if differences:
        print("Protocol check failed:", file=sys.stderr, flush=True)
        for line in differences:
            print(f"  {line}", file=sys.stderr, flush=True)
        return 1

    style = load_style(Path(args.style))
    inputs = load_inputs(csp_dir, eeg_dir, csp_summary, eeg_summary)
    results = compute(inputs)
    preprocessing = csp_summary["preprocessing"]
    test_session = str(preprocessing["test_session"])

    print_console(results)
    plt.rcParams["font.size"] = style["font_size"]
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_names = {name: f"{name}.png" for name in FIGURE_NAMES}
    plot_accuracy_comparison(results, inputs, style, test_session, output_dir / figure_names["accuracy_comparison"])
    plot_confusion_comparison(results, style, test_session, output_dir / figure_names["confusion_comparison"])

    record = {
        "dataset": preprocessing["dataset"],
        "models": MODEL_NAMES,
        "inputs": {"csp_lda": _rel(csp_dir), "eegnet": _rel(eeg_dir)},
        "eegnet_seeds": inputs["seeds"],
        "protocol_check": protocol,
        "preprocessing": preprocessing,
        "per_subject": results["per_subject"],
        "across_subjects": results["across_subjects"],
        "test": results["test"],
        "per_class_f1": results["per_class_f1"],
        "pooled_confusion_matrices": results["pooled"],
    }
    write_markdown(record, output_dir / "model_comparison.md", figure_names)
    json_path = output_dir / "model_comparison.json"
    with json_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(_rel(json_path), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
