"""Compare CSP + LDA, tangent space + LR and EEGNet on BNCI2014_001: numbers, tables, and two figures."""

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
MODELS = ("csp_lda", "tangent_space", "eegnet")
SINGLE_RUN_MODELS = ("csp_lda", "tangent_space")
MODEL_NAMES = {"csp_lda": "CSP + LDA", "tangent_space": "Tangent space", "eegnet": "EEGNet"}
PAIRS = (("tangent_space", "csp_lda"), ("tangent_space", "eegnet"), ("eegnet", "csp_lda"))
FIGURE_NAMES = ("accuracy_comparison", "confusion_comparison")
TIE_TOLERANCE = 1e-9
STD_DDOF = 1
_MISSING = object()


class InputError(Exception):
    """A problem in an input folder or the style file, found before anything is written."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare CSP + LDA, tangent space + LR and EEGNet on BNCI2014_001.")
    parser.add_argument("--eegnet-dir", default="results/eegnet", help="Run folder written by scripts/run_eegnet.py.")
    parser.add_argument("--csp-dir", default="results/csp_lda", help="Run folder of the CSP + LDA baseline.")
    parser.add_argument(
        "--tangent-space-dir",
        default="results/tangent_space",
        help="Run folder written by scripts/run_tangent_space.py.",
    )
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


def _model_list_text() -> str:
    names = [MODEL_NAMES[model] for model in MODELS]
    return ", ".join(names[:-1]) + " and " + names[-1]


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


def _dict_diff(a, b, prefix: str, name_a: str, name_b: str) -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        lines: list[str] = []
        for key in list(a) + [k for k in b if k not in a]:
            path = f"{prefix}.{key}"
            if key not in a:
                lines.append(f"{path}: missing in {name_a}, {name_b}={b[key]!r}")
            elif key not in b:
                lines.append(f"{path}: {name_a}={a[key]!r}, missing in {name_b}")
            else:
                lines.extend(_dict_diff(a[key], b[key], path, name_a, name_b))
        return lines
    return [] if a == b else [f"{prefix}: {name_a}={a!r}, {name_b}={b!r}"]


def check_protocol(summaries: dict) -> tuple[dict, list[str]]:
    differences: list[str] = []
    blocks = {model: summaries[model].get("preprocessing", _MISSING) for model in MODELS}
    for model, block in blocks.items():
        if block is _MISSING:
            differences.append(f"preprocessing: missing in the {model} summary.json")
    reference = MODELS[0]
    if blocks[reference] is not _MISSING:
        for model in MODELS[1:]:
            if blocks[model] is not _MISSING:
                differences.extend(_dict_diff(blocks[reference], blocks[model], "preprocessing", reference, model))

    subject_lists = {}
    for model in MODELS:
        entries = summaries[model].get("subjects", [])
        subjects = [entry.get("subject") for entry in entries if isinstance(entry, dict)]
        subject_lists[model] = subjects
        if sorted(subjects, key=str) != sorted(EXPECTED_SUBJECTS, key=str) or len(subjects) != len(entries):
            differences.append(f"{model} subjects: {subjects} (expected {EXPECTED_SUBJECTS})")

    record = {
        "passed": not differences,
        "preprocessing_equal": all(
            block is not _MISSING and block == blocks[reference] for block in blocks.values()
        ),
        "expected_subjects": EXPECTED_SUBJECTS,
    }
    record.update({f"subjects_{model}": subject_lists[model] for model in MODELS})
    return record, differences


def load_inputs(dirs: dict, summaries: dict) -> dict:
    eeg_where = _rel(dirs["eegnet"] / "summary.json")
    seeds = [int(s) for s in _require(summaries["eegnet"], "seeds", eeg_where)]
    if not seeds:
        raise InputError(f"{eeg_where}: lists no seeds")
    entries = {model: {entry["subject"]: entry for entry in summaries[model]["subjects"]} for model in MODELS}
    for subject in EXPECTED_SUBJECTS:
        for model in SINGLE_RUN_MODELS:
            for key in ("accuracy", "macro_f1", "chance_level"):
                _require(entries[model][subject], key, f"{_rel(dirs[model] / 'summary.json')} subject {subject}")
        for key in (
            "accuracy",
            "macro_f1",
            "accuracy_std_over_seeds",
            "macro_f1_std_over_seeds",
            "std_ddof",
            "chance_level",
        ):
            _require(entries["eegnet"][subject], key, f"{eeg_where} subject {subject}")
    accuracy_mean_per_seed = _require(
        _require(summaries["eegnet"], "aggregate", eeg_where), "accuracy_mean_per_seed", f"{eeg_where} aggregate"
    )

    paths = {}
    for s in EXPECTED_SUBJECTS:
        for model in SINGLE_RUN_MODELS:
            paths[(model, s, None)] = dirs[model] / f"subject_{s:02d}" / "metrics.json"
        for seed in seeds:
            paths[("eegnet", s, seed)] = dirs["eegnet"] / f"subject_{s:02d}" / f"seed_{seed:02d}" / "metrics.json"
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
        reference = metrics[("csp_lda", s, None)]["confusion_matrix"].sum(axis=1)
        for model, subject, seed in metrics:
            if subject != s or model == "csp_lda":
                continue
            counts = metrics[(model, subject, seed)]["confusion_matrix"].sum(axis=1)
            if not np.array_equal(reference, counts):
                run = model if seed is None else f"{model} seed {seed}"
                raise InputError(
                    f"subject {s}: test class counts differ (csp_lda {reference.tolist()}, {run} {counts.tolist()})"
                )

    chance_levels = sorted(
        {float(entries[model][s]["chance_level"]) for model in MODELS for s in EXPECTED_SUBJECTS}
    )
    if len(chance_levels) != 1:
        raise InputError(f"subjects have different chance levels {chance_levels}")

    return {
        "seeds": seeds,
        "entries": entries,
        "accuracy_mean_per_seed": {str(k): float(v) for k, v in accuracy_mean_per_seed.items()},
        "labels": labels,
        "metrics": metrics,
        "chance_level": chance_levels[0],
    }


def _mean_std(values) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=STD_DDOF))


def _holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(p_values)
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda i: p_values[i])):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def _pair_key(first: str, second: str) -> str:
    return f"{first}_minus_{second}"


def compute(inputs: dict) -> dict:
    seeds, labels, metrics, entries = inputs["seeds"], inputs["labels"], inputs["metrics"], inputs["entries"]
    rows = []
    for s in EXPECTED_SUBJECTS:
        row: dict = {"subject": s}
        for model in MODELS:
            e = entries[model][s]
            row[f"{model}_accuracy"] = float(e["accuracy"])
            if model == "eegnet":
                row["eegnet_accuracy_std_over_seeds"] = float(e["accuracy_std_over_seeds"])
            row[f"{model}_macro_f1"] = float(e["macro_f1"])
            if model == "eegnet":
                row["eegnet_macro_f1_std_over_seeds"] = float(e["macro_f1_std_over_seeds"])
        for first, second in PAIRS:
            key = _pair_key(first, second)
            row[f"accuracy_difference_{key}"] = row[f"{first}_accuracy"] - row[f"{second}_accuracy"]
            row[f"macro_f1_difference_{key}"] = row[f"{first}_macro_f1"] - row[f"{second}_macro_f1"]
        rows.append(row)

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
    across["eegnet_seed_std_ddof"] = int(entries["eegnet"][EXPECTED_SUBJECTS[0]]["std_ddof"])
    across["eegnet_accuracy_mean_per_seed"] = inputs["accuracy_mean_per_seed"]

    pairs = []
    for first, second in PAIRS:
        key = _pair_key(first, second)
        acc_diffs = np.array([r[f"accuracy_difference_{key}"] for r in rows])
        tied = np.abs(acc_diffs) <= TIE_TOLERANCE
        result = stats.wilcoxon(
            np.where(tied, 0.0, acc_diffs), zero_method="wilcox", alternative="two-sided", method="exact"
        )
        pairs.append(
            {
                "first": first,
                "second": second,
                "accuracy_difference_mean": float(np.mean(acc_diffs)),
                "macro_f1_difference_mean": float(np.mean([r[f"macro_f1_difference_{key}"] for r in rows])),
                "n_subjects_first_higher": int(np.sum(acc_diffs > TIE_TOLERANCE)),
                "n_subjects_tied": int(np.sum(tied)),
                "n_subjects_first_lower": int(np.sum(acc_diffs < -TIE_TOLERANCE)),
                "statistic": float(result.statistic),
                "n_nonzero_pairs": int(np.sum(~tied)),
                "p_value": float(result.pvalue),
            }
        )
    for pair, adjusted in zip(pairs, _holm([pair["p_value"] for pair in pairs])):
        pair["p_value_holm"] = adjusted
    tests = {
        "name": "Wilcoxon signed-rank",
        "data": "per-subject test accuracy (EEGNet: mean over seeds)",
        "alternative": "two-sided",
        "method": "exact",
        "zero_method": "wilcox",
        "tie_tolerance": TIE_TOLERANCE,
        "correction": "Holm",
        "scipy_version": scipy.__version__,
        "pairs": pairs,
    }

    per_class_f1 = {}
    for model in MODELS:
        if model == "eegnet":
            per_subject = [
                {c: np.mean([metrics[("eegnet", s, seed)]["per_class_f1"][c] for seed in seeds]) for c in labels}
                for s in EXPECTED_SUBJECTS
            ]
        else:
            per_subject = [metrics[(model, s, None)]["per_class_f1"] for s in EXPECTED_SUBJECTS]
        per_class_f1[model] = {c: float(np.mean([f1[c] for f1 in per_subject])) for c in labels}

    pooled: dict = {"labels": labels}
    for model in MODELS:
        runs = [key for key in metrics if key[0] == model]
        pooled[model] = sum(metrics[key]["confusion_matrix"] for key in runs).tolist()
    return {"per_subject": rows, "across_subjects": across, "tests": tests, "per_class_f1": per_class_f1, "pooled": pooled}


def _save(fig, path: Path, dpi) -> None:
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    print(_rel(path), flush=True)


def plot_accuracy_comparison(results: dict, inputs: dict, style: dict, test_session: str, path: Path) -> None:
    rows = results["per_subject"]
    fig, ax = plt.subplots(figsize=style["sizes"]["accuracy_comparison"], layout="constrained")
    x = np.arange(len(rows))
    width = 0.8 / len(MODELS)
    offsets = (np.arange(len(MODELS)) - (len(MODELS) - 1) / 2) * width
    for offset, model in zip(offsets, MODELS):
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
    ax.set_title(f"{_model_list_text()} test accuracy")
    ax.legend(loc="upper right", ncols=len(MODELS) + 1)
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
    fig.suptitle("Confusion matrices")
    _save(fig, path, style["dpi"])


def _pm(mean: float, std: float) -> str:
    return f"{mean:.3f} ± {std:.3f}"


def write_markdown(record: dict, path: Path, figure_names: dict) -> None:
    pre, protocol, across, tests = (
        record["preprocessing"],
        record["protocol_check"],
        record["across_subjects"],
        record["tests"],
    )
    names = [MODEL_NAMES[model] for model in MODELS]
    lines = [
        f"# Model comparison: {_model_list_text()}",
        "",
        "## Inputs and protocol",
        "",
        "| Item | Value |",
        "|---|---|",
    ]
    lines += [f"| {MODEL_NAMES[model]} results | `{record['inputs'][model]}` |" for model in MODELS]
    lines += [
        f"| EEGNet seeds | {', '.join(str(s) for s in record['eegnet_seeds'])} |",
        f"| Dataset | {pre['dataset']} |",
        f"| Train / test session | {pre['train_session']} / {pre['test_session']} |",
        f"| Band-pass | {pre['fmin']}-{pre['fmax']} Hz |",
        f"| Window | {pre['tmin']}-{pre['tmax']} s |",
        f"| Sampling rate | {pre['sfreq']} Hz |",
        f"| Preprocessing blocks equal | {'yes' if protocol['preprocessing_equal'] else 'no'} |",
        f"| Subjects ({' / '.join(names)}) | "
        f"{' / '.join(str(len(protocol[f'subjects_{model}'])) for model in MODELS)} |",
        f"| Protocol check | {'passed' if protocol['passed'] else 'failed'} |",
        "",
        "## Per subject",
        "",
        f"EEGNet: mean ± std over seeds (ddof {across['eegnet_seed_std_ddof']}).",
        "",
        "| Subject | "
        + " | ".join(f"{name} accuracy" for name in names)
        + " | "
        + " | ".join(f"{name} macro-F1" for name in names)
        + " |",
        "|---|" + "---|" * (2 * len(MODELS)),
    ]

    def _cell(r: dict, model: str, metric: str) -> str:
        if model == "eegnet":
            return _pm(r[f"eegnet_{metric}"], r[f"eegnet_{metric}_std_over_seeds"])
        return f"{r[f'{model}_{metric}']:.3f}"

    for r in record["per_subject"]:
        cells = [_cell(r, model, "accuracy") for model in MODELS] + [_cell(r, model, "macro_f1") for model in MODELS]
        lines.append(f"| {r['subject']:02d} | " + " | ".join(cells) + " |")

    pair_names = [f"{MODEL_NAMES[first]} - {MODEL_NAMES[second]}" for first, second in PAIRS]
    lines += [
        "",
        "Differences per subject (first model - second model).",
        "",
        "| Subject | "
        + " | ".join(f"Accuracy: {name}" for name in pair_names)
        + " | "
        + " | ".join(f"Macro-F1: {name}" for name in pair_names)
        + " |",
        "|---|" + "---|" * (2 * len(PAIRS)),
    ]
    for r in record["per_subject"]:
        keys = [_pair_key(first, second) for first, second in PAIRS]
        cells = [f"{r[f'accuracy_difference_{key}']:+.3f}" for key in keys]
        cells += [f"{r[f'macro_f1_difference_{key}']:+.3f}" for key in keys]
        lines.append(f"| {r['subject']:02d} | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Across subjects",
        "",
        f"Mean ± std over {across['n_subjects']} subjects (ddof {across['std_ddof']}).",
        "",
        "| Metric | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(MODELS),
        "| Accuracy | "
        + " | ".join(_pm(across[model]["accuracy_mean"], across[model]["accuracy_std"]) for model in MODELS)
        + " |",
        "| Macro-F1 | "
        + " | ".join(_pm(across[model]["macro_f1_mean"], across[model]["macro_f1_std"]) for model in MODELS)
        + " |",
        "",
        "| EEGNet seed | Mean accuracy over subjects |",
        "|---|---|",
    ]
    lines += [f"| {seed} | {value:.3f} |" for seed, value in across["eegnet_accuracy_mean_per_seed"].items()]
    lines += [
        "",
        "## Pairwise tests",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Test | {tests['name']}, {tests['alternative']}, {tests['method']} |",
        f"| Data | {tests['data']} |",
        f"| Zero differences | dropped (zero method {tests['zero_method']}; "
        f"tie: difference within {tests['tie_tolerance']:g}) |",
        f"| Correction | {tests['correction']}, over {len(tests['pairs'])} tests |",
        f"| SciPy | {tests['scipy_version']} |",
        "",
        "| Pair (first vs second) | Mean accuracy difference (first - second) | First higher | Tied | First lower "
        "| Statistic | Non-zero pairs | p (raw) | p (Holm) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for pair in tests["pairs"]:
        lines.append(
            f"| {MODEL_NAMES[pair['first']]} vs {MODEL_NAMES[pair['second']]} "
            f"| {pair['accuracy_difference_mean']:+.3f} | {pair['n_subjects_first_higher']} "
            f"| {pair['n_subjects_tied']} | {pair['n_subjects_first_lower']} | {pair['statistic']:.3f} "
            f"| {pair['n_nonzero_pairs']} | {pair['p_value']:.3g} | {pair['p_value_holm']:.3g} |"
        )
    lines += [
        "",
        "## Per-class F1",
        "",
        "Mean over subjects; EEGNet averaged over seeds first.",
        "",
        "| Class | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(MODELS),
    ]
    for c in record["pooled_confusion_matrices"]["labels"]:
        lines.append(f"| {c} | " + " | ".join(f"{record['per_class_f1'][model][c]:.3f}" for model in MODELS) + " |")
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
        f"{'Subject':<8}{'CSP+LDA acc':>12}{'TS+LR acc':>12}{'EEGNet acc':>20}"
        f"{'CSP+LDA F1':>12}{'TS+LR F1':>12}{'EEGNet F1':>20}",
        flush=True,
    )
    for r in results["per_subject"]:
        eeg_acc = f"{r['eegnet_accuracy']:.3f} +/- {r['eegnet_accuracy_std_over_seeds']:.3f}"
        eeg_f1 = f"{r['eegnet_macro_f1']:.3f} +/- {r['eegnet_macro_f1_std_over_seeds']:.3f}"
        subject = f"{r['subject']:02d}"
        print(
            f"{subject:<8}{r['csp_lda_accuracy']:>12.3f}{r['tangent_space_accuracy']:>12.3f}{eeg_acc:>20}"
            f"{r['csp_lda_macro_f1']:>12.3f}{r['tangent_space_macro_f1']:>12.3f}{eeg_f1:>20}",
            flush=True,
        )
    a = results["across_subjects"]
    print(
        f"Across {a['n_subjects']} subjects: accuracy "
        + ", ".join(
            f"{MODEL_NAMES[model]} {a[model]['accuracy_mean']:.3f} +/- {a[model]['accuracy_std']:.3f}" for model in MODELS
        )
        + "; macro-F1 "
        + ", ".join(f"{MODEL_NAMES[model]} {a[model]['macro_f1_mean']:.3f}" for model in MODELS),
        flush=True,
    )
    t = results["tests"]
    for pair in t["pairs"]:
        print(
            f"Wilcoxon signed-rank ({t['alternative']}, {t['method']}, zero_method={t['zero_method']}) "
            f"{MODEL_NAMES[pair['first']]} vs {MODEL_NAMES[pair['second']]}: "
            f"mean diff {pair['accuracy_difference_mean']:+.3f}, higher/tied/lower "
            f"{pair['n_subjects_first_higher']}/{pair['n_subjects_tied']}/{pair['n_subjects_first_lower']}, "
            f"statistic={pair['statistic']:.3f}, non-zero pairs={pair['n_nonzero_pairs']}, "
            f"p={pair['p_value']:.3g}, Holm p={pair['p_value_holm']:.3g}",
            flush=True,
        )


def main() -> int:
    args = parse_args()
    dirs = {
        "csp_lda": Path(args.csp_dir),
        "tangent_space": Path(args.tangent_space_dir),
        "eegnet": Path(args.eegnet_dir),
    }
    output_dir = Path(args.output_dir)

    summaries = {model: _load_json(dirs[model] / "summary.json") for model in MODELS}
    protocol, differences = check_protocol(summaries)
    if differences:
        print("Protocol check failed:", file=sys.stderr, flush=True)
        for line in differences:
            print(f"  {line}", file=sys.stderr, flush=True)
        return 1

    style = load_style(Path(args.style))
    inputs = load_inputs(dirs, summaries)
    results = compute(inputs)
    preprocessing = summaries["csp_lda"]["preprocessing"]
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
        "inputs": {model: _rel(dirs[model]) for model in MODELS},
        "eegnet_seeds": inputs["seeds"],
        "protocol_check": protocol,
        "preprocessing": preprocessing,
        "per_subject": results["per_subject"],
        "across_subjects": results["across_subjects"],
        "tests": results["tests"],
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
