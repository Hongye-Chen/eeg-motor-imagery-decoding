"""Signal-quality checks for live decoding: bad EEG channels, their interpolation, and the artifact check.

The checks use their own quality stream, a 1-40 Hz causal band-pass of the 22
EEG and 3 EOG channels. Windows are passed as ``(n_channels, n_samples)``, EEG
channels first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import MIN_WINDOW_END
from .stream import CausalBandpass

QUALITY_BAND_HZ = (1.0, 40.0)
QUALITY_ORDER = 4
# A decision follows sample k when k >= 999 and (k + 1) % 25 == 0 (every 0.1 s at 250 Hz).
FIRST_DECISION = MIN_WINDOW_END - 1
DECISION_STEP = 25
STD_SAMPLES = 250
BAD_RATIO_RANGE = (0.1, 5.0)
BAD_DECISIONS = 50
MAX_BAD_CHANNELS = 3
MONTAGE = "standard_1005"
CALIBRATION_BATCH = 256


def quality_filter(fs: float) -> CausalBandpass:
    return CausalBandpass(QUALITY_BAND_HZ[0], QUALITY_BAND_HZ[1], fs, order=QUALITY_ORDER)


def quality_stream(eeg, eog, fs: float) -> np.ndarray:
    """Quality stream of a whole recording, ``(n_samples, n_eeg + n_eog)``."""
    return quality_filter(fs).process(np.hstack([np.asarray(eeg), np.asarray(eog)]))


def decision_grid(n_samples: int) -> np.ndarray:
    """Counters ``k`` of the decisions in a recording of ``n_samples``; each window ends at ``k + 1``."""
    return np.arange(FIRST_DECISION, int(n_samples), DECISION_STEP, dtype=np.int64)


@dataclass(frozen=True)
class QualityCalibration:
    """Per-channel medians over a recording's decisions."""

    std_median: np.ndarray  # (n_eeg,) 250-sample standard deviation of each EEG channel
    ptp_median: np.ndarray  # (n_eeg + n_eog,) window peak-to-peak of each channel
    window_samples: int
    n_decisions: int


def _at_decisions(x: np.ndarray, ends: np.ndarray, n: int, func) -> np.ndarray:
    """``func`` over the last ``n`` samples before each end, per channel: ``(len(ends), n_channels)``."""
    view = np.lib.stride_tricks.sliding_window_view(x, n, axis=0)  # (n_samples - n + 1, n_channels, n)
    parts = [func(view[ends[i : i + CALIBRATION_BATCH] - n], axis=-1) for i in range(0, ends.size, CALIBRATION_BATCH)]
    return np.concatenate(parts, axis=0)


def calibrate(quality, n_eeg: int, window_samples: int) -> QualityCalibration:
    """Calibration from a whole recording's quality stream ``(n_samples, n_eeg + n_eog)`` at the decision grid."""
    q = np.asarray(quality, dtype=np.float64)
    n = int(window_samples)
    ends = decision_grid(q.shape[0]) + 1
    if ends.size == 0 or ends[0] < max(n, STD_SAMPLES):
        raise ValueError(f"Recording of {q.shape[0]} samples has no decision with a full {n}-sample window.")
    std_median = np.median(_at_decisions(q[:, :n_eeg], ends, STD_SAMPLES, np.std), axis=0)
    ptp_median = np.median(_at_decisions(q, ends, n, np.ptp), axis=0)
    if not (np.all(std_median > 0) and np.all(ptp_median > 0)):
        raise ValueError("A channel has a zero calibration median.")
    return QualityCalibration(std_median=std_median, ptp_median=ptp_median, window_samples=n, n_decisions=int(ends.size))


class BadChannels:
    """Bad EEG channels, updated once per decision.

    ratio = standard deviation of the channel's last 250 quality-stream samples /
    its calibration median. A good channel turns bad after 50 consecutive
    decisions with ratio outside [0.1, 5], and good again after 50 consecutive
    decisions inside it.
    """

    def __init__(self, std_median, ratio_range=BAD_RATIO_RANGE, n_decisions: int = BAD_DECISIONS):
        self.std_median = np.asarray(std_median, dtype=np.float64)
        self.low, self.high = float(ratio_range[0]), float(ratio_range[1])
        self.n_decisions = int(n_decisions)
        self.reset()

    def reset(self) -> None:
        self.bad = np.zeros(self.std_median.size, dtype=bool)
        self.ratio = np.full(self.std_median.size, np.nan)
        self._streak = np.zeros(self.std_median.size, dtype=np.int64)

    def update(self, last) -> np.ndarray:
        """Take the last 250 quality-stream EEG samples ``(n_eeg, 250)``; return the bad-channel mask."""
        x = np.asarray(last, dtype=np.float64)
        if x.shape != (self.std_median.size, STD_SAMPLES):
            raise ValueError(f"Expected shape {(self.std_median.size, STD_SAMPLES)}, got {x.shape}.")
        self.ratio = x.std(axis=1) / self.std_median
        outside = (self.ratio < self.low) | (self.ratio > self.high)
        self._streak = np.where(outside != self.bad, self._streak + 1, 0)
        switch = self._streak >= self.n_decisions
        self.bad = self.bad ^ switch
        self._streak[switch] = 0
        return self.bad.copy()


class Interpolator:
    """Spherical-spline interpolation of bad EEG channels from the good ones.

    For a set of bad channels, M is MNE's ``interpolate_bads`` applied to the
    identity matrix, so the interpolated window is ``M @ window``. M is cached
    per set.
    """

    def __init__(self, channel_names, fs: float, montage: str = MONTAGE):
        self.channel_names = list(channel_names)
        self.fs = float(fs)
        self.montage = montage
        self._cache: dict[tuple[int, ...], np.ndarray] = {}

    def matrix(self, bad) -> np.ndarray:
        key = tuple(int(i) for i in np.flatnonzero(bad))
        if key not in self._cache:
            n = len(self.channel_names)
            if not key:
                self._cache[key] = np.eye(n)
            else:
                import mne

                info = mne.create_info(self.channel_names, self.fs, ch_types="eeg")
                raw = mne.io.RawArray(np.eye(n), info, verbose=False)
                raw.set_montage(self.montage, verbose=False)
                raw.info["bads"] = [self.channel_names[i] for i in key]
                raw.interpolate_bads(reset_bads=True, verbose=False)
                self._cache[key] = raw.get_data()
        return self._cache[key]

    def apply(self, window, bad) -> np.ndarray:
        x = np.asarray(window)
        return x if not np.any(bad) else self.matrix(bad) @ x


@dataclass(frozen=True)
class ArtifactCheck:
    eeg_ratio: float
    eog_ratio: float
    flagged: bool


def check_artifacts(window, calibration: QualityCalibration, bad, m_eeg: float, m_eog: float) -> ArtifactCheck:
    """Artifact check on a quality-stream window ``(n_eeg + n_eog, W)``.

    Each channel's peak-to-peak is divided by its calibration median. eeg_ratio is
    the largest over the good EEG channels, eog_ratio the largest over the EOG
    channels. Flagged if ``eeg_ratio > m_eeg`` or ``eog_ratio > m_eog``; pass
    ``inf`` to turn a part off.
    """
    x = np.asarray(window, dtype=np.float64)
    expected = (calibration.ptp_median.size, calibration.window_samples)
    if x.shape != expected:
        raise ValueError(f"Expected shape {expected}, got {x.shape}.")
    n_eeg = calibration.std_median.size
    ratio = np.ptp(x, axis=1) / calibration.ptp_median
    eeg = ratio[:n_eeg][~np.asarray(bad, dtype=bool)]
    eog = ratio[n_eeg:]
    eeg_ratio = float(eeg.max()) if eeg.size else float("nan")
    eog_ratio = float(eog.max()) if eog.size else float("nan")
    return ArtifactCheck(eeg_ratio=eeg_ratio, eog_ratio=eog_ratio, flagged=bool(eeg_ratio > m_eeg or eog_ratio > m_eog))
