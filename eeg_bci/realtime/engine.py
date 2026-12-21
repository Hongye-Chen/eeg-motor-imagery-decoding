"""Decision engine: chunks of samples in, decisions on the decision grid out.

"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .decoders import load_decoder
from .quality import (
    DECISION_STEP,
    FIRST_DECISION,
    MAX_BAD_CHANNELS,
    STD_SAMPLES,
    BadChannels,
    Interpolator,
    QualityCalibration,
    check_artifacts,
    quality_filter,
)
from .smoothing import Smoother
from .stream import DecodingStreams

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SKIPPED = -1
TIMING_FIELDS = ("filter_ms", "quality_ms", "decode_ms", "smooth_ms")
LOG_FIELDS = (
    "counter", "time_s", "p0", "p1", "p2", "p3", "s0", "s1", "s2", "s3", "output",
    "artifact", "eeg_ratio", "eog_ratio", "n_bad", "bad_channels", *TIMING_FIELDS,
)


@dataclass(frozen=True)
class EngineSettings:
    """Channel names in stream order, the artifact thresholds (``None`` or ``inf`` = off), and the smoothing beta."""

    eeg_channels: tuple
    eog_channels: tuple
    m_eeg: float | None = None
    m_eog: float | None = None
    beta: float = 1.0
    fs: float = 250.0

    def __post_init__(self):
        object.__setattr__(self, "eeg_channels", tuple(self.eeg_channels))
        object.__setattr__(self, "eog_channels", tuple(self.eog_channels))
        for name in ("m_eeg", "m_eog"):
            value = getattr(self, name)
            object.__setattr__(self, name, math.inf if value is None else float(value))
        object.__setattr__(self, "beta", float(self.beta))
        object.__setattr__(self, "fs", float(self.fs))


class _Tail:
    """The last ``keep`` samples of a stream, addressed by absolute sample index."""

    def __init__(self, n_channels: int, keep: int):
        self.data = np.empty((0, n_channels))
        self.end = 0
        self.keep = int(keep)

    def append(self, x: np.ndarray) -> None:
        self.data = np.concatenate([self.data, x], axis=0)
        self.end += x.shape[0]

    def window(self, end: int, n: int) -> np.ndarray:
        """Samples ``[end - n, end)`` as a contiguous ``(n_channels, n)`` copy."""
        start = self.data.shape[0] - (self.end - end) - n
        if start < 0 or end > self.end:
            raise RuntimeError(f"Samples [{end - n}, {end}) are not in the buffer (it ends at {self.end}).")
        return np.ascontiguousarray(self.data[start : start + n].T)

    def trim(self) -> None:
        if self.data.shape[0] > self.keep:
            self.data = self.data[-self.keep :].copy()


def _decision_counters(first: int, stop: int) -> range:
    """Counters ``k`` in ``[first, stop)`` with ``k >= FIRST_DECISION`` and ``(k + 1) % DECISION_STEP == 0``."""
    start = max(int(first), FIRST_DECISION)
    start += (-(start + 1)) % DECISION_STEP
    return range(start, int(stop), DECISION_STEP)


class DecisionEngine:
    """One decoder on a stream of ``(n, n_eeg + n_eog)`` chunks in microvolts, EEG channels first.

    Per decision: update the bad channels, run the artifact check, interpolate the
    bad channels in the decoder's window (unless all are bad) and compute ``p``,
    then skip (output -1, smoother unchanged) if flagged or more than 3 channels
    are bad, else update the smoother.
    """

    def __init__(self, decoder, calibration: QualityCalibration, settings: EngineSettings):
        self.n_eeg, self.n_eog = len(settings.eeg_channels), len(settings.eog_channels)
        if decoder.n_chans != self.n_eeg or calibration.std_median.size != self.n_eeg:
            raise ValueError(f"Decoder/calibration EEG channels do not match the {self.n_eeg} in the settings.")
        if calibration.ptp_median.size != self.n_eeg + self.n_eog:
            raise ValueError("Calibration peak-to-peak medians do not match the EEG + EOG channels.")
        if calibration.window_samples != decoder.window_samples:
            raise ValueError(
                f"Calibration window {calibration.window_samples} != decoder window {decoder.window_samples} samples."
            )
        if decoder.input not in ("filtered", "standardized"):
            raise ValueError(f"Unknown decoder input {decoder.input!r}.")
        if decoder.name == "eegnet":
            import torch

            torch.set_num_threads(1)
            decoder.device = "cpu"
            decoder.model = decoder.model.to("cpu").eval()

        self.decoder = decoder
        self.calibration = calibration
        self.settings = settings
        self.window_samples = int(decoder.window_samples)
        self.interpolator = Interpolator(settings.eeg_channels, settings.fs)
        self.reset()

    def reset(self) -> None:
        keep = max(self.window_samples, STD_SAMPLES)
        self.streams = DecodingStreams(self.settings.fs)
        self.quality = quality_filter(self.settings.fs)
        self.bad_channels = BadChannels(self.calibration.std_median)
        self.smoother = Smoother(self.settings.beta, self.decoder.n_classes)
        self._tails = {
            "filtered": _Tail(self.n_eeg, keep),
            "standardized": _Tail(self.n_eeg, keep),
            "quality": _Tail(self.n_eeg + self.n_eog, keep),
        }
        self.next_counter = 0

    def push(self, samples, first_counter: int) -> list[dict]:
        """Process one chunk whose first sample has counter ``first_counter``; return its decisions."""
        x = np.asarray(samples, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_eeg + self.n_eog:
            raise ValueError(f"Expected a chunk of shape (n, {self.n_eeg + self.n_eog}), got {x.shape}.")
        if int(first_counter) != self.next_counter:
            raise ValueError(f"Expected the chunk to start at counter {self.next_counter}, got {first_counter}.")

        start = time.perf_counter()
        filtered, standardized = self.streams.process(x[:, : self.n_eeg])
        quality = self.quality.process(x)
        self._tails["filtered"].append(filtered)
        self._tails["standardized"].append(standardized)
        self._tails["quality"].append(quality)
        filter_ms = (time.perf_counter() - start) * 1000.0

        first = int(first_counter)
        self.next_counter = first + x.shape[0]
        decisions = [self._decide(k, filter_ms) for k in _decision_counters(first, self.next_counter)]
        for tail in self._tails.values():
            tail.trim()
        return decisions

    def _decide(self, counter: int, filter_ms: float) -> dict:
        end = counter + 1
        settings = self.settings

        t0 = time.perf_counter()
        quality = self._tails["quality"]
        bad = self.bad_channels.update(quality.window(end, STD_SAMPLES)[: self.n_eeg])
        artifact = check_artifacts(
            quality.window(end, self.window_samples), self.calibration, bad, settings.m_eeg, settings.m_eog
        )

        t1 = time.perf_counter()
        n_bad = int(bad.sum())
        window = self._tails[self.decoder.input].window(end, self.window_samples)
        # With every channel bad there is nothing to interpolate from (the decision is skipped anyway).
        if n_bad < self.n_eeg:
            window = self.interpolator.apply(window, bad)
        p = self.decoder.predict_proba(window[np.newaxis])[0]

        t2 = time.perf_counter()
        skipped = artifact.flagged or n_bad > MAX_BAD_CHANNELS
        output = SKIPPED if skipped else self.smoother.update(p)
        s = self.smoother.s.copy()
        t3 = time.perf_counter()

        return {
            "counter": int(counter),
            "time_s": end / settings.fs,
            **{f"p{i}": float(v) for i, v in enumerate(p)},
            **{f"s{i}": float(v) for i, v in enumerate(s)},
            "output": int(output),
            "artifact": int(artifact.flagged),
            "eeg_ratio": artifact.eeg_ratio,
            "eog_ratio": artifact.eog_ratio,
            "n_bad": n_bad,
            "bad_channels": ";".join(settings.eeg_channels[i] for i in np.flatnonzero(bad)),
            "filter_ms": filter_ms,
            "quality_ms": (t1 - t0) * 1000.0,
            "decode_ms": (t2 - t1) * 1000.0,
            "smooth_ms": (t3 - t2) * 1000.0,
        }


def _project_relative(path) -> str:
    path = Path(path)
    path = path if path.is_absolute() else Path.cwd() / path
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError(f"{path.name} is not inside the project.") from exc


def _threshold(value: float):
    return None if math.isinf(value) else float(value)


def save_calibration(path, calibration: QualityCalibration, settings: EngineSettings, model_name: str,
                     model_path) -> Path:
    """Write one decoder's ``calibration.json``; ``model_path`` is stored relative to the project root."""
    eeg, eog = list(settings.eeg_channels), list(settings.eog_channels)
    payload = {
        "model": model_name,
        "model_file": _project_relative(model_path),
        "window_s": calibration.window_samples / settings.fs,
        "window_samples": calibration.window_samples,
        "fs": settings.fs,
        "m_eeg": _threshold(settings.m_eeg),
        "m_eog": _threshold(settings.m_eog),
        "beta": settings.beta,
        "eeg_channels": eeg,
        "eog_channels": eog,
        "calibration": {
            "n_decisions": calibration.n_decisions,
            "std_median": {ch: float(v) for ch, v in zip(eeg, calibration.std_median)},
            "ptp_median": {ch: float(v) for ch, v in zip(eeg + eog, calibration.ptp_median)},
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_engine(calibration_path) -> DecisionEngine:
    """Build an engine from a ``calibration.json``, loading the model from its stored path."""
    cfg = json.loads(Path(calibration_path).read_text(encoding="utf-8"))
    kwargs = {"device": "cpu"} if cfg["model"] == "eegnet" else {}
    decoder = load_decoder(PROJECT_ROOT / cfg["model_file"], **kwargs)
    if decoder.name != cfg["model"] or decoder.window_samples != cfg["window_samples"]:
        raise ValueError(f"{cfg['model_file']} holds {decoder.name} with {decoder.window_samples} samples.")
    eeg, eog = cfg["eeg_channels"], cfg["eog_channels"]
    values = cfg["calibration"]
    calibration = QualityCalibration(
        std_median=np.array([values["std_median"][ch] for ch in eeg]),
        ptp_median=np.array([values["ptp_median"][ch] for ch in eeg + eog]),
        window_samples=int(cfg["window_samples"]),
        n_decisions=int(values["n_decisions"]),
    )
    settings = EngineSettings(eeg, eog, m_eeg=cfg["m_eeg"], m_eog=cfg["m_eog"], beta=cfg["beta"], fs=cfg["fs"])
    return DecisionEngine(decoder, calibration, settings)
