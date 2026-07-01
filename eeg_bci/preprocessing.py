"""Reusable preprocessing workflow for BNCI2014_001 motor-imagery decoding.

Follows the frozen experiment protocol: 22 EEG channels, 8-32 Hz band-pass,
[2.0, 6.0] s epoch window, 4-class labels, with session labels preserved for
cross-session (``0train -> 1test``) evaluation.

Only fixed, per-trial operations are applied here (channel pick, band-pass,
epoch, label map) - nothing is *fitted* on the data - so this stage introduces
no train/test leakage. Splitting into train/test (by session) is a pure indexing
helper; any fitted transform (CSP, scaling) belongs in the model step and must be
fit on training data only.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .config import CLASSES, DEFAULT_CONFIG, LABEL_MAP, PreprocessingConfig


def configure_dataset_cache(data_dir: str = "data") -> str:
    """Point the MOABB/MNE download cache at a project-relative folder.

    A *relative* path is used deliberately: MOABB's path sanitiser rewrites ``:``
    across the whole path, which on Windows corrupts an absolute drive letter
    (``C:\\`` -> ``C-\\``) and dumps data into the CWD. Call this with the CWD at
    the project root before loading any subject.

    Returns the project-relative cache path (e.g. ``data/MNE-bnci-data``) so it
    can be printed/recorded without leaking a machine-specific absolute path; the
    data is still located at runtime via the relative env vars + project-root CWD.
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


def split_by_session(X: np.ndarray, y: np.ndarray, meta, config: PreprocessingConfig = DEFAULT_CONFIG):
    """Leakage-free split into ``(X_train, y_train, X_test, y_test)`` by session.

    This is pure boolean indexing - no statistics are computed - so test data
    cannot influence training. Train = ``config.train_session`` (``0train``),
    test = ``config.test_session`` (``1test``).
    """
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


def summarize_subject(subject: int, X: np.ndarray, y: np.ndarray, meta, config: PreprocessingConfig = DEFAULT_CONFIG) -> dict:
    """Build a small, JSON-serialisable summary (shapes + class/session counts)."""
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
