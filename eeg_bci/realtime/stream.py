"""Causal stream processing that keeps state between calls.

Every processor takes chunks shaped ``(n_samples, n_channels)``. Feeding a recording
in chunks of any size gives the same output as one call, and no output sample
depends on later input samples.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

GRID_STEP_HZ = 0.25
GROUP_DELAY_REPORT_HZ = (8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0)
UNIT_CIRCLE_TOL = 1e-6


def _as_chunk(chunk) -> np.ndarray:
    x = np.asarray(chunk, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected a (n_samples, n_channels) chunk, got shape {x.shape}.")
    return x


class CausalBandpass:
    """Butterworth band-pass as second-order sections, applied with ``sosfilt`` and carried state.

    The state starts at steady state for each channel's first sample, so a DC
    offset causes no start-up transient.
    """

    def __init__(self, l_freq: float, h_freq: float, fs: float, order: int = 4):
        self.l_freq, self.h_freq, self.fs, self.order = float(l_freq), float(h_freq), float(fs), int(order)
        self.sos = signal.butter(self.order, [self.l_freq, self.h_freq], btype="bandpass", fs=self.fs, output="sos")
        self._zi: np.ndarray | None = None

    def reset(self) -> None:
        self._zi = None

    def process(self, chunk) -> np.ndarray:
        x = _as_chunk(chunk)
        if x.shape[0] == 0:
            return x.copy()
        if self._zi is None:
            self._zi = signal.sosfilt_zi(self.sos)[:, :, np.newaxis] * x[0]
        y, self._zi = signal.sosfilt(self.sos, x, axis=0, zi=self._zi)
        return y


class MovingStandardizer:
    """Exponential moving standardization, causal and sample by sample.

    Nothing is output until ``init_block`` samples have arrived; those samples are
    then standardized with their own per-channel mean and standard deviation. After
    the block, for each sample ``x`` with ``a = factor_new``::

        m = (1 - a) * m + a * x
        v = (1 - a) * v + a * (x - m) ** 2
        out = (x - m) / max(sqrt(v), eps)

    with ``m`` and ``v`` starting from the block's mean and variance. Each call
    returns the samples it finalized; ``n_finalized`` counts them.
    """

    def __init__(self, factor_new: float = 0.001, init_block: int = 1000, eps: float = 1e-4):
        self.factor_new, self.init_block, self.eps = float(factor_new), int(init_block), float(eps)
        self._b = np.array([self.factor_new])
        self._a = np.array([1.0, -(1.0 - self.factor_new)])
        self.reset()

    def reset(self) -> None:
        self._pending: list[np.ndarray] = []
        self._n_pending = 0
        self._mean_zi: np.ndarray | None = None
        self._var_zi: np.ndarray | None = None
        self.n_finalized = 0

    def process(self, chunk) -> np.ndarray:
        x = _as_chunk(chunk)
        if self._mean_zi is None:
            self._pending.append(x)
            self._n_pending += x.shape[0]
            if self._n_pending < self.init_block:
                return np.empty((0, x.shape[1]))
            pending = np.concatenate(self._pending, axis=0)
            self._pending, self._n_pending = [], 0
            block, rest = pending[: self.init_block], pending[self.init_block :]
            mean, var = block.mean(axis=0), block.var(axis=0)
            head = (block - mean) / np.maximum(np.sqrt(var), self.eps)
            # lfilter's state for y[n] = a*x[n] + (1-a)*y[n-1] is (1-a)*y[n-1].
            self._mean_zi = ((1.0 - self.factor_new) * mean)[np.newaxis, :]
            self._var_zi = ((1.0 - self.factor_new) * var)[np.newaxis, :]
            out = np.concatenate([head, self._recurse(rest)], axis=0)
        else:
            out = self._recurse(x)
        self.n_finalized += out.shape[0]
        return out

    def _recurse(self, x: np.ndarray) -> np.ndarray:
        if x.shape[0] == 0:
            return np.empty((0, x.shape[1]))
        m, self._mean_zi = signal.lfilter(self._b, self._a, x, axis=0, zi=self._mean_zi)
        v, self._var_zi = signal.lfilter(self._b, self._a, (x - m) ** 2, axis=0, zi=self._var_zi)
        return (x - m) / np.maximum(np.sqrt(v), self.eps)


class DecodingStreams:
    """Raw EEG in microvolts -> ``CausalBandpass`` -> filtered EEG -> ``MovingStandardizer`` -> standardized EEG.

    Filtered EEG feeds CSP + LDA and tangent space; standardized EEG feeds EEGNet.
    ``process`` returns the filtered chunk (aligned with the input chunk) and the
    standardized samples finalized by this call, which end at sample
    ``standardizer.n_finalized``.
    """

    def __init__(
        self,
        fs: float,
        l_freq: float = 8.0,
        h_freq: float = 32.0,
        order: int = 4,
        factor_new: float = 0.001,
        init_block: int = 1000,
        eps: float = 1e-4,
    ):
        self.bandpass = CausalBandpass(l_freq, h_freq, fs, order)
        self.standardizer = MovingStandardizer(factor_new, init_block, eps)

    def reset(self) -> None:
        self.bandpass.reset()
        self.standardizer.reset()

    def process(self, chunk) -> tuple[np.ndarray, np.ndarray]:
        filtered = self.bandpass.process(chunk)
        return filtered, self.standardizer.process(filtered)


def process_recording(eeg, fs: float, *, chunk_size: int | None = None, **stream_kwargs) -> tuple[np.ndarray, np.ndarray]:
    """Run ``DecodingStreams`` over a whole recording.

    Returns the filtered and standardized arrays, both aligned to the recording's
    sample indices. ``chunk_size`` feeds the recording in chunks of that many
    samples (default: one call).
    """
    x = _as_chunk(eeg)
    streams = DecodingStreams(fs, **stream_kwargs)
    if x.shape[0] < streams.standardizer.init_block:
        raise ValueError(
            f"Recording has {x.shape[0]} samples, fewer than init_block={streams.standardizer.init_block}."
        )
    step = x.shape[0] if chunk_size is None else int(chunk_size)
    if step <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    filtered_parts, standardized_parts = [], []
    for start in range(0, x.shape[0], step):
        filtered, standardized = streams.process(x[start : start + step])
        filtered_parts.append(filtered)
        standardized_parts.append(standardized)
    return np.concatenate(filtered_parts, axis=0), np.concatenate(standardized_parts, axis=0)


def filter_report(l_freq: float, h_freq: float, fs: float, order: int = 4) -> dict:
    """Design, frequency response and group delay of ``CausalBandpass``, plus MNE's default FIR for comparison.

    Magnitude and group delay are ``None`` at frequencies where the filter has a
    zero on the unit circle (there the magnitude is -inf dB and the phase jumps).
    """
    import mne

    fs = float(fs)
    sos = CausalBandpass(l_freq, h_freq, fs, order).sos
    freqs = np.arange(0.0, fs / 2.0 + GRID_STEP_HZ / 2.0, GRID_STEP_HZ)

    zeros, _, _ = signal.sos2zpk(sos)
    on_circle = zeros[np.abs(np.abs(zeros) - 1.0) < UNIT_CIRCLE_TOL]
    zero_freqs = np.abs(np.angle(on_circle)) * fs / (2.0 * np.pi)
    undefined = np.array([np.any(np.abs(zero_freqs - f) < UNIT_CIRCLE_TOL * fs) for f in freqs])
    defined_freqs = freqs[~undefined]

    def _group_delay_ms(at_freqs: np.ndarray) -> np.ndarray:
        samples = sum(
            signal.group_delay((section[:3], section[3:]), w=at_freqs, fs=fs)[1] for section in sos
        )
        return samples / fs * 1000.0

    _, response = signal.freqz_sos(sos, worN=defined_freqs, fs=fs)
    magnitude_db = np.full(freqs.shape, np.nan)
    magnitude_db[~undefined] = 20.0 * np.log10(np.abs(response))
    group_delay_ms = np.full(freqs.shape, np.nan)
    group_delay_ms[~undefined] = _group_delay_ms(defined_freqs)

    band = (freqs >= l_freq) & (freqs <= h_freq)
    if np.any(undefined & band):
        raise ValueError(f"The filter has a unit-circle zero inside {l_freq}-{h_freq} Hz.")
    at_freqs = np.array(GROUP_DELAY_REPORT_HZ)
    at_delays = _group_delay_ms(at_freqs)

    fir = mne.filter.create_filter(None, fs, l_freq, h_freq, verbose=False)
    fir_taps = int(len(fir))
    fir_delay_samples = (fir_taps - 1) / 2.0

    def _values(array: np.ndarray) -> list:
        return [None if np.isnan(v) else float(v) for v in array]

    return {
        "design": {
            "type": "Butterworth band-pass",
            "order": int(order),
            "band_hz": [float(l_freq), float(h_freq)],
            "fs": fs,
            "n_sections": int(len(sos)),
            "application": "causal, scipy.signal.sosfilt with state carried between calls",
            "sos": sos.tolist(),
        },
        "response": {
            "freqs_hz": freqs.tolist(),
            "magnitude_db": _values(magnitude_db),
            "group_delay_ms": _values(group_delay_ms),
            "undefined_at_hz": freqs[undefined].tolist(),
        },
        "group_delay_ms_at_hz": {f"{f:g}": float(d) for f, d in zip(at_freqs, at_delays)},
        "group_delay_ms_mean": {
            "band_hz": [float(l_freq), float(h_freq)],
            "grid_step_hz": GRID_STEP_HZ,
            "value": float(np.mean(group_delay_ms[band])),
        },
        "mne_default_fir": {
            "call": f"mne.filter.create_filter(None, {fs:g}, {l_freq:g}, {h_freq:g})",
            "n_taps": fir_taps,
            "causal_delay_samples": fir_delay_samples,
            "causal_delay_ms": fir_delay_samples / fs * 1000.0,
        },
    }
