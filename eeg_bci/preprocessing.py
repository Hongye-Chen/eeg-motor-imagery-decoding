"""Preprocessing for BNCI2014_001 motor-imagery decoding.

Only fixed transforms are applied here. Data-fitted transforms belong in model
pipelines after the session split.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .config import CLASSES, DEFAULT_CONFIG, LABEL_MAP, PreprocessingConfig


def configure_dataset_cache(data_dir: str = "data") -> str:
    """Configure a project-relative MOABB/MNE cache.

    MOABB path sanitization can corrupt Windows drive letters. A relative cache
    also keeps recorded result paths independent of the local machine.
    """
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    os.environ["MNE_DATA"] = data_dir
    os.environ["MNE_DATASETS_BNCI_PATH"] = data_dir
    return Path(data_dir, "MNE-bnci-data").as_posix()


def _map_labels(labels) -> np.ndarray:
    try:
        return np.asarray([LABEL_MAP[str(value)] for value in labels], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(
            f"Encountered class label {exc} not in the protocol LABEL_MAP {LABEL_MAP}."
        ) from exc


def _assert_protocol(X: np.ndarray, interval: list[float], config: PreprocessingConfig) -> None:
    expected_times = int(round((config.tmax - config.tmin) * config.sfreq)) + 1
    problems: list[str] = []
    if X.shape[1] != config.expected_eeg_channels:
        problems.append(f"EEG channels={X.shape[1]} (protocol {config.expected_eeg_channels})")
    if interval != [float(config.tmin), float(config.tmax)]:
        problems.append(
            f"dataset epoch interval={interval} (protocol [{config.tmin}, {config.tmax}]); "
            "changing the window requires an explicit, recorded protocol update"
        )
    if X.shape[2] != expected_times:
        problems.append(
            f"n_times={X.shape[2]} (protocol expects {expected_times} = "
            f"({config.tmax}-{config.tmin})*{config.sfreq}+1)"
        )
    if problems:
        raise RuntimeError(
            "Preprocessing output conflicts with the experiment protocol: "
            + "; ".join(problems)
            + ". Stopping instead of silently changing the protocol."
        )


def load_subject(subject: int, config: PreprocessingConfig = DEFAULT_CONFIG):
    """Load one subject as protocol-compliant ``(X, y, meta)``.

    Returns
    -------
    X : np.ndarray, float32, shape ``(n_trials, 22, n_times)``
    y : np.ndarray, int64, shape ``(n_trials,)`` - codes per
        :data:`eeg_bci.config.LABEL_MAP`
    meta : pandas.DataFrame with columns including ``subject``, ``session``,
        ``run`` (session preserved for leakage-free ``0train -> 1test`` splits)

    Raises
    ------
    RuntimeError
        If the produced data conflicts with the protocol (channels, window, or
        sample count), rather than silently adapting.
    """
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery

    dataset = BNCI2014_001()
    interval = [float(dataset.interval[0]), float(dataset.interval[1])]

    paradigm = MotorImagery(
        n_classes=config.n_classes,
        fmin=config.fmin,
        fmax=config.fmax,
        resample=config.resample,
    )
    X, labels, meta = paradigm.get_data(dataset, subjects=[subject], return_epochs=False)
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = _map_labels(labels)

    _assert_protocol(X, interval, config)
    return X, y, meta


def load_subject_ems(
    subject: int,
    config: PreprocessingConfig = DEFAULT_CONFIG,
    *,
    apply_ems: bool = True,
    factor_new: float = 1e-3,
    init_block_size: int = 1000,
    eps: float = 1e-4,
):
    """Load one subject like :func:`load_subject`, with exponential moving standardization.

    braindecode's EMS is inserted into MOABB's own pipeline between the band-pass
    filter and epoching, so it runs on the EEG channels of each continuous run, in
    microvolts. ``X`` is the unitless EMS output; trials, labels, and ``meta`` are
    the same as from :func:`load_subject`, which ``apply_ems=False`` reproduces.

    Raises
    ------
    RuntimeError
        If the produced data conflicts with the protocol (channels, window, or
        sample count), rather than silently adapting.
    """
    from braindecode.preprocessing import exponential_moving_standardize
    from moabb.datasets import BNCI2014_001
    from moabb.datasets.bids_interface import StepType
    from moabb.datasets.preprocessing import NamedFunctionTransformer
    from moabb.paradigms import MotorImagery

    dataset = BNCI2014_001()
    interval = [float(dataset.interval[0]), float(dataset.interval[1])]
    unit_factor = float(dataset.unit_factor)

    def _ems(data: np.ndarray) -> np.ndarray:
        # MOABB multiplies the epoched data by unit_factor (V -> uV) afterwards;
        # dividing here makes the final X the EMS output itself.
        standardized = exponential_moving_standardize(
            data * unit_factor, factor_new=factor_new, init_block_size=init_block_size, eps=eps
        )
        return standardized / unit_factor

    def _ems_raw(raw):
        return raw.apply_function(_ems, picks="eeg", channel_wise=False, verbose=False)

    class _EMSMotorImagery(MotorImagery):
        def make_process_pipelines(
            self, dataset, return_epochs=False, return_raws=False, postprocess_pipeline=None
        ):
            pipelines = super().make_process_pipelines(dataset, return_epochs, return_raws, postprocess_pipeline)
            if apply_ems:
                step = NamedFunctionTransformer(_ems_raw, display_name="Exponential moving standardization")
                for pipeline in pipelines:
                    pipeline.insert_step(StepType.RAW, step, after=StepType.RAW)
            return pipelines

    paradigm = _EMSMotorImagery(
        n_classes=config.n_classes,
        fmin=config.fmin,
        fmax=config.fmax,
        resample=config.resample,
    )
    X, labels, meta = paradigm.get_data(dataset, subjects=[subject], return_epochs=False)
    X = np.ascontiguousarray(X, dtype=np.float32)
    y = _map_labels(labels)

    _assert_protocol(X, interval, config)
    return X, y, meta


def split_by_session(X: np.ndarray, y: np.ndarray, meta, config: PreprocessingConfig = DEFAULT_CONFIG):
    """Split into train and test sessions without fitting any transforms."""
    sessions = np.asarray(meta["session"]).astype(str)
    present = set(np.unique(sessions))
    expected = {config.train_session, config.test_session}
    if not expected.issubset(present):
        raise RuntimeError(
            f"Sessions {sorted(present)} do not contain the protocol split "
            f"{sorted(expected)} ({config.train_session} -> {config.test_session})."
        )
    train_mask = sessions == config.train_session
    test_mask = sessions == config.test_session
    return X[train_mask], y[train_mask], X[test_mask], y[test_mask]


def split_by_session_last_run_val(
    X: np.ndarray, y: np.ndarray, meta, config: PreprocessingConfig = DEFAULT_CONFIG
):
    """Split into learning, validation, and test sets by recording run.

    Validation is the chronologically last run of the train session, learning is
    its other runs, and test is the whole test session. Trial order is kept
    within each part.

    Returns
    -------
    X_learn, y_learn, X_val, y_val, X_test, y_test : np.ndarray
    val_run : str
        The ``meta["run"]`` label of the validation run.

    Raises
    ------
    RuntimeError
        If the sessions don't contain the protocol split, or the train session
        doesn't have 6 runs of 48 trials (12 per class in the validation run).
    """
    import re

    _, _, X_test, y_test = split_by_session(X, y, meta, config)
    sessions = np.asarray(meta["session"]).astype(str)
    runs = np.asarray(meta["run"]).astype(str)
    train_mask = sessions == config.train_session

    def _run_number(label: str) -> int:
        match = re.search(r"\d+", label)
        if match is None:
            raise RuntimeError(f"Run label {label!r} has no run number; cannot order runs chronologically.")
        return int(match.group())

    train_runs = sorted((str(run) for run in np.unique(runs[train_mask])), key=_run_number)
    val_run = train_runs[-1]
    val_mask = train_mask & (runs == val_run)
    learn_mask = train_mask & ~val_mask

    expected_runs, trials_per_run, trials_per_class = 6, 48, 12
    val_counts = np.bincount(y[val_mask], minlength=config.n_classes)
    problems: list[str] = []
    if len(train_runs) != expected_runs:
        problems.append(f"{config.train_session} runs={train_runs} (protocol {expected_runs})")
    if int(val_mask.sum()) != trials_per_run or not np.all(val_counts == trials_per_class):
        problems.append(
            f"validation run {val_run!r} has {int(val_mask.sum())} trials with class counts "
            f"{val_counts.tolist()} (protocol {trials_per_run}, {trials_per_class} per class)"
        )
    expected_learn = (expected_runs - 1) * trials_per_run
    if int(learn_mask.sum()) != expected_learn:
        problems.append(f"learning trials={int(learn_mask.sum())} (protocol {expected_learn})")
    if problems:
        raise RuntimeError(
            "Run-based validation split conflicts with the experiment protocol: "
            + "; ".join(problems)
            + ". Stopping instead of silently changing the protocol."
        )
    return X[learn_mask], y[learn_mask], X[val_mask], y[val_mask], X_test, y_test, val_run


def summarize_subject(subject: int, X: np.ndarray, y: np.ndarray, meta, config: PreprocessingConfig = DEFAULT_CONFIG) -> dict:
    """Build a JSON-serialisable summary of shapes and class/session counts."""
    sessions = np.asarray(meta["session"]).astype(str)

    def _counts(mask: np.ndarray | None = None) -> dict[str, int]:
        labels = y if mask is None else y[mask]
        return {CLASSES[code]: int((labels == code).sum()) for code in range(len(CLASSES))}

    per_session = {str(session): _counts(sessions == session) for session in sorted(np.unique(sessions))}
    return {
        "subject": int(subject),
        "X_shape": [int(v) for v in X.shape],
        "y_shape": [int(v) for v in y.shape],
        "X_dtype": str(X.dtype),
        "y_dtype": str(y.dtype),
        "n_trials": int(X.shape[0]),
        "n_eeg_channels": int(X.shape[1]),
        "n_times": int(X.shape[2]),
        "classes_in_code_order": list(CLASSES),
        "label_map": dict(LABEL_MAP),
        "trials_per_class": _counts(),
        "sessions": sorted(np.unique(sessions).tolist()),
        "trials_per_session_per_class": per_session,
    }
