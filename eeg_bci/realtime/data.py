"""A BNCI2014_001 session as one continuous recording, laid out as a stream delivers it."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DEFAULT_CONFIG, LABEL_MAP, PreprocessingConfig

EXPECTED_RUNS = 6
TRIALS_PER_RUN = 48
TRIALS_PER_CLASS_PER_RUN = 12
EXPECTED_EOG_CHANNELS = 3
# MNE stores EEG in volts; a median |value| this small cannot be microvolts.
VOLTS_MEDIAN_LIMIT = 1e-3
VOLTS_TO_MICROVOLTS = 1e6
EVENT_COLUMNS = ("trial", "run", "label", "start_sample", "cue_sample")
# Expert artifact marks live in A0<s>T.mat (0train) and A0<s>E.mat (1test).
EXPERT_MARK_FILES = {"0train": "T", "1test": "E"}

# Windows. Times are seconds; a decision time tau is how long after the cue a window ends.
WINDOW_LENGTHS_S = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
DECISION_TIMES_S = tuple(round(0.1 * k, 1) for k in range(1, 41))
IMAGERY_S = 4.0
CROP_STEP_S = 0.5
# MovingStandardizer finalizes nothing until its first 1000 samples have arrived.
MIN_WINDOW_END = 1000


@dataclass(frozen=True)
class SessionStream:
    """One session as a continuous, unfiltered recording in microvolts.

    Sample indices in ``run_starts`` and ``events`` refer to rows of ``eeg`` and ``eog``.
    """

    subject: int
    session: str
    eeg: np.ndarray  # (n_samples, n_eeg) float64
    eog: np.ndarray  # (n_samples, n_eog) float64
    eeg_channels: list[str]
    eog_channels: list[str]
    fs: float
    run_starts: np.ndarray  # (n_runs,) int64
    events: pd.DataFrame  # one row per trial in time order, columns EVENT_COLUMNS


def _run_order(run_labels) -> list[str]:
    try:
        return sorted(run_labels, key=lambda label: int(label))
    except ValueError as exc:
        raise RuntimeError(f"Run labels {list(run_labels)} are not integers; cannot order runs.") from exc


def load_session_stream(
    subject: int, session: str, config: PreprocessingConfig = DEFAULT_CONFIG
) -> SessionStream:
    """Load one session's runs in chronological order, concatenated in time.

    Set the data directory first with :func:`eeg_bci.preprocessing.configure_dataset_cache`.
    Events are taken as MOABB's motor imagery paradigm takes them for this dataset
    (``RawToEvents``: stim-channel events at trial start, restricted to the class codes).

    Raises
    ------
    RuntimeError
        Unless the session has 6 runs of 48 trials with 12 per class, consistent
        channels and sampling rate, and EEG in volts.
    """
    from moabb.datasets import BNCI2014_001
    from moabb.datasets.preprocessing import RawToEvents

    dataset = BNCI2014_001()
    interval = [float(dataset.interval[0]), float(dataset.interval[1])]
    if interval != [float(config.tmin), float(config.tmax)]:
        raise RuntimeError(f"dataset.interval={interval} (protocol [{config.tmin}, {config.tmax}]).")
    try:
        code_to_label = {int(code): LABEL_MAP[str(name)] for name, code in dataset.event_id.items()}
    except KeyError as exc:
        raise RuntimeError(f"dataset.event_id {dataset.event_id} has class {exc} not in LABEL_MAP {LABEL_MAP}.") from exc

    subject_data = dataset.get_data(subjects=[subject])[subject]
    if session not in subject_data:
        raise RuntimeError(f"Subject {subject} has no session {session!r} (found {sorted(subject_data)}).")
    runs = subject_data[session]
    run_names = _run_order(runs)
    if len(run_names) != EXPECTED_RUNS:
        raise RuntimeError(f"Subject {subject} {session}: runs {run_names} (protocol {EXPECTED_RUNS}).")

    to_events = RawToEvents(event_id=dataset.event_id, interval=dataset.interval)
    fs = None
    eeg_channels = eog_channels = None
    eeg_parts, eog_parts, run_starts, event_rows = [], [], [], []
    offset = 0
    for run_index, run_name in enumerate(run_names):
        raw = runs[run_name]
        where = f"Subject {subject} {session} run {run_name!r}"
        run_fs = float(raw.info["sfreq"])
        types = raw.get_channel_types()
        run_eeg = [name for name, kind in zip(raw.ch_names, types) if kind == "eeg"]
        run_eog = [name for name, kind in zip(raw.ch_names, types) if kind == "eog"]
        if fs is None:
            fs, eeg_channels, eog_channels = run_fs, run_eeg, run_eog
            if len(eeg_channels) != config.expected_eeg_channels or len(eog_channels) != EXPECTED_EOG_CHANNELS:
                raise RuntimeError(
                    f"{where}: {len(eeg_channels)} EEG / {len(eog_channels)} EOG channels "
                    f"(protocol {config.expected_eeg_channels} / {EXPECTED_EOG_CHANNELS})."
                )
        elif (run_fs, run_eeg, run_eog) != (fs, eeg_channels, eog_channels):
            raise RuntimeError(f"{where}: sampling rate or channels differ from the first run.")

        events = to_events.transform(raw)
        samples = events[:, 0].astype(np.int64) - int(raw.first_samp)
        labels = np.asarray([code_to_label[int(code)] for code in events[:, 2]], dtype=np.int64)
        counts = np.bincount(labels, minlength=config.n_classes)
        if len(events) != TRIALS_PER_RUN or not np.all(counts == TRIALS_PER_CLASS_PER_RUN):
            raise RuntimeError(
                f"{where}: {len(events)} trials with class counts {counts.tolist()} "
                f"(protocol {TRIALS_PER_RUN}, {TRIALS_PER_CLASS_PER_RUN} per class)."
            )
        if samples.min() < 0 or samples.max() >= raw.n_times:
            raise RuntimeError(f"{where}: event samples fall outside the run's {raw.n_times} samples.")

        eeg_parts.append(raw.get_data(picks=eeg_channels))
        eog_parts.append(raw.get_data(picks=eog_channels))
        run_starts.append(offset)
        event_rows.extend((run_index, label, offset + sample) for label, sample in zip(labels, samples))
        offset += raw.n_times

    eeg = np.concatenate(eeg_parts, axis=1).T
    eog = np.concatenate(eog_parts, axis=1).T
    median_abs = float(np.median(np.abs(eeg)))
    if not median_abs < VOLTS_MEDIAN_LIMIT:
        raise RuntimeError(
            f"Subject {subject} {session}: median |EEG| = {median_abs:g}, not volts (limit {VOLTS_MEDIAN_LIMIT:g})."
        )
    eeg = np.ascontiguousarray(eeg * VOLTS_TO_MICROVOLTS, dtype=np.float64)
    eog = np.ascontiguousarray(eog * VOLTS_TO_MICROVOLTS, dtype=np.float64)

    cue_offset = int(round(interval[0] * fs))
    events = pd.DataFrame(event_rows, columns=["run", "label", "start_sample"]).sort_values(
        "start_sample", kind="stable", ignore_index=True
    )
    events.insert(0, "trial", np.arange(len(events), dtype=np.int64))
    events["cue_sample"] = events["start_sample"] + cue_offset
    events = events.astype(np.int64)[list(EVENT_COLUMNS)]

    return SessionStream(
        subject=int(subject),
        session=session,
        eeg=eeg,
        eog=eog,
        eeg_channels=list(eeg_channels),
        eog_channels=list(eog_channels),
        fs=fs,
        run_starts=np.asarray(run_starts, dtype=np.int64),
        events=events,
    )


def load_expert_marks(subject: int, session: str) -> np.ndarray:
    """Expert artifact flags (0/1), one per trial, in the order of ``load_session_stream``'s events.

    MOABB doesn't load these, so they are read from the dataset's ``.mat`` file:
    the motor imagery runs (the ones with 48 trials), in file order, each sorted
    by trial start. Set the data directory first with
    :func:`eeg_bci.preprocessing.configure_dataset_cache`.
    """
    from moabb.datasets import BNCI2014_001
    from scipy.io import loadmat

    if session not in EXPERT_MARK_FILES:
        raise ValueError(f"Unknown session {session!r} (expected one of {sorted(EXPERT_MARK_FILES)}).")
    name = f"A{int(subject):02d}{EXPERT_MARK_FILES[session]}.mat"
    path = next((Path(p) for p in BNCI2014_001().data_path(subject) if Path(p).name == name), None)
    if path is None:
        raise RuntimeError(f"Subject {subject}: no {name} among the dataset files.")

    runs = np.atleast_1d(loadmat(path, struct_as_record=False, squeeze_me=True)["data"])
    flags = []
    for run in runs:
        trial = np.atleast_1d(run.trial).astype(np.int64)
        if trial.size != TRIALS_PER_RUN:
            continue
        y = np.atleast_1d(run.y).astype(np.int64)
        artifacts = np.atleast_1d(run.artifacts).astype(np.int64)
        counts = np.bincount(y - 1, minlength=len(LABEL_MAP))
        if y.size != trial.size or artifacts.size != trial.size or not np.all(counts == TRIALS_PER_CLASS_PER_RUN):
            raise RuntimeError(f"{name}: a motor imagery run has inconsistent trial, y or artifacts fields.")
        flags.append(artifacts[np.argsort(trial, kind="stable")])
    if len(flags) != EXPECTED_RUNS:
        raise RuntimeError(f"{name}: {len(flags)} motor imagery runs (protocol {EXPECTED_RUNS}).")
    marks = np.concatenate(flags)
    if not np.all(np.isin(marks, (0, 1))):
        raise RuntimeError(f"{name}: artifact flags other than 0/1.")
    return marks


@dataclass(frozen=True)
class Windows:
    """Windows cut from a stream; row ``i`` covers samples ``[end_samples[i] - n, end_samples[i])``."""

    X: np.ndarray  # (n_windows, n_channels, n) in the stream's dtype
    labels: np.ndarray  # (n_windows,) int64, the trial's label
    trials: np.ndarray  # (n_windows,) int64
    taus: np.ndarray  # (n_windows,) float64, seconds after the cue
    end_samples: np.ndarray  # (n_windows,) int64
    n_skipped: int  # windows that would start before sample 0 or end before MIN_WINDOW_END


def seconds_to_samples(seconds: float, fs: float) -> int:
    return int(round(float(seconds) * float(fs)))


def training_taus(window_s: float) -> tuple[float, ...]:
    """Decision times of the training crops: ``W, W + 0.5, ..., 4.0``, so every crop lies in ``[cue, cue + 4 s]``."""
    n_steps = (IMAGERY_S - float(window_s)) / CROP_STEP_S
    if n_steps < 0 or abs(n_steps - round(n_steps)) > 1e-9:
        raise ValueError(f"Window length {window_s} s does not fit {IMAGERY_S} s in {CROP_STEP_S} s steps.")
    return tuple(round(float(window_s) + CROP_STEP_S * k, 6) for k in range(int(round(n_steps)) + 1))


def cut_windows(signal, events: pd.DataFrame, window_s: float, taus, fs: float, runs=None) -> Windows:
    """Cut one window per trial and decision time from a ``(n_samples, n_channels)`` stream.

    A window for decision time ``tau`` ends at ``cue_sample + round(tau * fs)`` and
    has ``round(window_s * fs)`` samples. Rows are ordered by trial, then by tau.
    ``runs`` restricts the trials to those runs. Windows that would start before
    sample 0 or end before ``MIN_WINDOW_END`` are skipped and counted.
    """
    x = np.asarray(signal)
    if x.ndim != 2:
        raise ValueError(f"Expected a (n_samples, n_channels) stream, got shape {x.shape}.")
    n = seconds_to_samples(window_s, fs)
    selected = events if runs is None else events[events["run"].isin([int(r) for r in runs])]
    tau_values = np.asarray(taus, dtype=np.float64).ravel()
    offsets = np.rint(tau_values * float(fs)).astype(np.int64)

    n_tau = tau_values.size
    ends = (selected["cue_sample"].to_numpy(np.int64)[:, np.newaxis] + offsets[np.newaxis, :]).ravel()
    labels = np.repeat(selected["label"].to_numpy(np.int64), n_tau)
    trials = np.repeat(selected["trial"].to_numpy(np.int64), n_tau)
    tau_rows = np.tile(tau_values, len(selected))

    keep = (ends - n >= 0) & (ends >= MIN_WINDOW_END)
    if np.any(ends[keep] > x.shape[0]):
        raise ValueError(f"Some windows end after the stream's last sample ({x.shape[0]}).")
    index = ends[keep][:, np.newaxis] - n + np.arange(n)[np.newaxis, :]
    windows = np.ascontiguousarray(x[index].transpose(0, 2, 1))
    return Windows(
        X=windows,
        labels=labels[keep],
        trials=trials[keep],
        taus=tau_rows[keep],
        end_samples=ends[keep],
        n_skipped=int(np.count_nonzero(~keep)),
    )


def training_crops(signal, events: pd.DataFrame, window_s: float, fs: float, runs=None) -> Windows:
    """Training crops of length ``window_s``: one per trial and training decision time, with the trial's label."""
    return cut_windows(signal, events, window_s, training_taus(window_s), fs, runs=runs)


def decision_windows(signal, events: pd.DataFrame, window_s: float, tau: float, fs: float, runs=None) -> Windows:
    """One window per trial ending ``tau`` seconds after its cue."""
    return cut_windows(signal, events, window_s, [tau], fs, runs=runs)
