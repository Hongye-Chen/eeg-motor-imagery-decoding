"""One interface for the three decoders, trained and called on windows of any length.

Every decoder has ``name``, ``window_samples`` and ``input`` (the stream its windows
are cut from), and ``predict_proba(X)`` returning ``(n_windows, n_classes)``
probabilities in label order. ``X`` is ``(n_windows, n_chans, window_samples)``.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import numpy as np

from ..config import DEFAULT_CONFIG
from ..models import build_csp_lda, build_eegnet, build_tangent_space_lr, eegnet_effective_f2

N_CHANS = DEFAULT_CONFIG.expected_eeg_channels
N_CLASSES = DEFAULT_CONFIG.n_classes
EEGNET_HYPERPARAMS = ("F1", "D", "F2", "kernel_length", "drop_prob", "bn_momentum")
# The training settings run_eegnet.py exposes, at its command-line defaults.
EEGNET_TRAINING_DEFAULTS = {"max_epochs": 500, "min_epochs": 100, "select_after": 20, "patience": 75}
EEGNET_FIXED_TRAINING = ("batch_size", "lr", "weight_decay", "monitor", "bn_recalibrate")


def _signature_defaults(func, names) -> dict:
    parameters = inspect.signature(func).parameters
    return {name: parameters[name].default for name in names}


class Decoder:
    """Common interface; use :class:`CSPLDADecoder`, :class:`TangentSpaceDecoder` or :class:`EEGNetDecoder`."""

    name = ""
    input = ""

    def __init__(self, window_samples: int, n_chans: int = N_CHANS, n_classes: int = N_CLASSES):
        self.window_samples = int(window_samples)
        self.n_chans = int(n_chans)
        self.n_classes = int(n_classes)

    def _check_X(self, X, dtype) -> np.ndarray:
        X = np.asarray(X, dtype=dtype)
        if X.ndim != 3 or X.shape[1:] != (self.n_chans, self.window_samples):
            raise ValueError(
                f"{self.name}: expected X of shape (n_windows, {self.n_chans}, {self.window_samples}), got {X.shape}."
            )
        return X

    def _check_y(self, y, n_windows: int) -> np.ndarray:
        y = np.asarray(y, dtype=np.int64)
        if y.shape != (n_windows,):
            raise ValueError(f"{self.name}: expected {n_windows} labels, got shape {y.shape}.")
        missing = sorted(set(range(self.n_classes)) - set(np.unique(y).tolist()))
        if missing:
            raise ValueError(f"{self.name}: labels {missing} are missing from the training windows.")
        return y

    def predict_proba(self, X) -> np.ndarray:
        raise NotImplementedError


class _ClassicalDecoder(Decoder):
    input = "filtered"

    def __init__(self, window_samples: int, n_chans: int = N_CHANS, n_classes: int = N_CLASSES):
        super().__init__(window_samples, n_chans, n_classes)
        self.pipeline = self._build()

    def _build(self):
        raise NotImplementedError

    def fit(self, X, y):
        X = self._check_X(X, np.float64)
        self.pipeline.fit(X, self._check_y(y, X.shape[0]))
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = self._check_X(X, np.float64)
        proba = self.pipeline.predict_proba(X)
        classes = [int(c) for c in self.pipeline.classes_]
        return proba[:, [classes.index(label) for label in range(self.n_classes)]]

    def save(self, path) -> list[Path]:
        import joblib

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": self.name,
            "window_samples": self.window_samples,
            "n_chans": self.n_chans,
            "n_classes": self.n_classes,
            "pipeline": self.pipeline,
        }
        joblib.dump(payload, path)
        return [path]

    @classmethod
    def _from_payload(cls, payload: dict):
        decoder = cls(payload["window_samples"], payload["n_chans"], payload["n_classes"])
        decoder.pipeline = payload["pipeline"]
        return decoder

    @classmethod
    def load(cls, path):
        import joblib

        payload = joblib.load(Path(path))
        if payload.get("name") != cls.name:
            raise ValueError(f"{Path(path).name} holds a {payload.get('name')!r} decoder, not {cls.name!r}.")
        return cls._from_payload(payload)


class CSPLDADecoder(_ClassicalDecoder):
    """CSP + LDA from :func:`eeg_bci.models.build_csp_lda`, on filtered EEG."""

    name = "csp_lda"

    def _build(self):
        return build_csp_lda()


class TangentSpaceDecoder(_ClassicalDecoder):
    """Tangent space + logistic regression from :func:`eeg_bci.models.build_tangent_space_lr`, on filtered EEG."""

    name = "tangent_space"

    def _build(self):
        return build_tangent_space_lr()


class EEGNetDecoder(Decoder):
    """EEGNet from :func:`eeg_bci.models.build_eegnet`, trained by :func:`eeg_bci.deep.train_eegnet`, on standardized EEG.

    Hyperparameters and training settings are the project defaults, with
    ``n_times = window_samples``. ``fit`` uses the validation windows for early
    stopping and checkpoint selection.
    """

    name = "eegnet"
    input = "standardized"

    def __init__(
        self,
        window_samples: int,
        n_chans: int = N_CHANS,
        n_classes: int = N_CLASSES,
        *,
        max_epochs: int = EEGNET_TRAINING_DEFAULTS["max_epochs"],
        min_epochs: int = EEGNET_TRAINING_DEFAULTS["min_epochs"],
        select_after: int = EEGNET_TRAINING_DEFAULTS["select_after"],
        patience: int = EEGNET_TRAINING_DEFAULTS["patience"],
        device: str = "auto",
    ):
        from ..deep import check_selection_window, resolve_device

        super().__init__(window_samples, n_chans, n_classes)
        check_selection_window(max_epochs, select_after, min_epochs)
        self.training = {
            "max_epochs": int(max_epochs),
            "min_epochs": int(min_epochs),
            "select_after": int(select_after),
            "patience": int(patience),
        }
        self.device = resolve_device(device)
        hyperparams = _signature_defaults(build_eegnet, EEGNET_HYPERPARAMS)
        hyperparams["F2"] = eegnet_effective_f2(hyperparams["F1"], hyperparams["D"], hyperparams["F2"])
        self.hyperparams = hyperparams
        self.model = None
        self.seed: int | None = None
        self.best_epoch: int | None = None
        self.history: list[dict] = []

    def _build_model(self):
        return build_eegnet(
            n_chans=self.n_chans, n_times=self.window_samples, n_classes=self.n_classes, **self.hyperparams
        )

    def fit(self, X, y, X_val, y_val, seed: int):
        from ..deep import set_seeds, train_eegnet

        X = self._check_X(X, np.float32)
        X_val = self._check_X(X_val, np.float32)
        y = self._check_y(y, X.shape[0])
        y_val = np.asarray(y_val, dtype=np.int64)
        if y_val.shape != (X_val.shape[0],):
            raise ValueError(f"{self.name}: expected {X_val.shape[0]} validation labels, got shape {y_val.shape}.")

        set_seeds(int(seed), cuda=self.device == "cuda")
        model = self._build_model()
        model, history, best_epoch = train_eegnet(
            model, X, y, X_val, y_val, device=self.device, seed=int(seed), **self.training
        )
        self.model, self.history, self.best_epoch, self.seed = model, history, int(best_epoch), int(seed)
        return self

    def predict_proba(self, X, batch_size: int = 256) -> np.ndarray:
        import torch

        if self.model is None:
            raise RuntimeError("EEGNetDecoder is not fitted.")
        X = self._check_X(X, np.float32)
        if X.shape[0] == 0:
            return np.empty((0, self.n_classes))
        model = self.model.to(self.device)
        model.eval()
        parts = []
        with torch.no_grad():
            for start in range(0, X.shape[0], batch_size):
                logits = model(torch.as_tensor(X[start : start + batch_size], device=self.device))
                parts.append(torch.softmax(logits.double(), dim=1).cpu().numpy())
        return np.concatenate(parts, axis=0)

    def _metadata(self) -> dict:
        from ..deep import train_eegnet

        return {
            "name": self.name,
            "input": self.input,
            "window_samples": self.window_samples,
            "n_times": self.window_samples,
            "n_chans": self.n_chans,
            "n_classes": self.n_classes,
            "hyperparams": dict(self.hyperparams),
            "seed": self.seed,
            "training": {**self.training, **_signature_defaults(train_eegnet, EEGNET_FIXED_TRAINING)},
            "best_epoch": self.best_epoch,
            "epochs_ran": len(self.history),
        }

    def save(self, path) -> list[Path]:
        """Write ``<path>.pt`` (state dict) and ``<path>.json`` (what's needed to rebuild the model)."""
        import torch

        if self.model is None:
            raise RuntimeError("EEGNetDecoder is not fitted.")
        weights = Path(path).with_suffix(".pt")
        metadata = weights.with_suffix(".json")
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save({key: value.detach().cpu() for key, value in self.model.state_dict().items()}, weights)
        metadata.write_text(json.dumps(self._metadata(), indent=2) + "\n", encoding="utf-8")
        return [weights, metadata]

    @classmethod
    def load(cls, path, device: str = "auto"):
        import torch

        weights = Path(path).with_suffix(".pt")
        metadata = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
        if metadata.get("name") != cls.name:
            raise ValueError(f"{weights.with_suffix('.json').name} describes {metadata.get('name')!r}, not {cls.name!r}.")
        exposed = {key: metadata["training"][key] for key in EEGNET_TRAINING_DEFAULTS}
        decoder = cls(metadata["n_times"], metadata["n_chans"], metadata["n_classes"], device=device, **exposed)
        decoder.hyperparams = dict(metadata["hyperparams"])
        model = decoder._build_model()
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        decoder.model = model.to(decoder.device).eval()
        decoder.seed = metadata["seed"]
        decoder.best_epoch = metadata["best_epoch"]
        return decoder


DECODERS = {cls.name: cls for cls in (CSPLDADecoder, TangentSpaceDecoder, EEGNetDecoder)}


def build_decoder(name: str, window_samples: int, **kwargs) -> Decoder:
    """A new, unfitted decoder by name (``csp_lda``, ``tangent_space``, ``eegnet``)."""
    if name not in DECODERS:
        raise ValueError(f"Unknown decoder {name!r}; expected one of {sorted(DECODERS)}.")
    return DECODERS[name](window_samples, **kwargs)


def load_decoder(path, **kwargs) -> Decoder:
    """Load a saved decoder: ``.pt``/``.json`` for EEGNet, a joblib file for the classical models."""
    import joblib

    path = Path(path)
    if path.suffix in {".pt", ".json"}:
        return EEGNetDecoder.load(path, **kwargs)
    payload = joblib.load(path)
    name = payload.get("name") if isinstance(payload, dict) else None
    if name not in DECODERS or name == EEGNetDecoder.name:
        raise ValueError(f"{path.name} does not hold a classical decoder.")
    return DECODERS[name]._from_payload(payload)
