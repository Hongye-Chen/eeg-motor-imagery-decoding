"""Configuration for the BNCI2014_001 motor-imagery preprocessing workflow.

Values mirror the frozen first-version experiment protocol. The canonical,
machine-readable copy lives in ``configs/preprocessing.yaml``; this module loads
it (falling back to identical built-in defaults) and exposes a typed config plus
the explicit class-label mapping used everywhere downstream.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields as dataclass_fields
from pathlib import Path
from typing import Optional

import yaml

# Explicit, ordered 4-class label mapping (class name -> integer code). These
# integer codes are the project-wide contract and must stay stable.
LABEL_MAP: dict[str, int] = {"left_hand": 0, "right_hand": 1, "feet": 2, "tongue": 3}
INV_LABEL_MAP: dict[int, str] = {code: name for name, code in LABEL_MAP.items()}
CLASSES: list[str] = [INV_LABEL_MAP[i] for i in range(len(INV_LABEL_MAP))]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Typed, immutable preprocessing settings (mirrors the protocol)."""

    dataset: str = "BNCI2014_001"
    n_classes: int = 4
    expected_eeg_channels: int = 22
    sfreq: float = 250.0
    resample: Optional[float] = None
    fmin: float = 8.0
    fmax: float = 32.0
    tmin: float = 2.0
    tmax: float = 6.0
    train_session: str = "0train"
    test_session: str = "1test"
    random_seed: int = 42

    def as_dict(self) -> dict:
        data = asdict(self)
        data["label_map"] = dict(LABEL_MAP)
        data["classes_in_code_order"] = list(CLASSES)
        return data


DEFAULT_CONFIG = PreprocessingConfig()


def load_config(path: str | Path | None = None) -> PreprocessingConfig:
    """Load preprocessing config from YAML, falling back to protocol defaults.

    Unknown keys are ignored. The YAML ``label_map`` (if present) is validated
    against :data:`LABEL_MAP`; a mismatch raises rather than silently changing
    the class codes, per the experiment protocol.
    """
    if path is None:
        return DEFAULT_CONFIG
    config_path = Path(path)
    if not config_path.is_file():
        return DEFAULT_CONFIG

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}

    yaml_label_map = raw.get("label_map")
    if yaml_label_map is not None and dict(yaml_label_map) != LABEL_MAP:
        raise ValueError(
            f"label_map in {config_path} ({dict(yaml_label_map)}) does not match the "
            f"canonical LABEL_MAP ({LABEL_MAP}); refusing to silently change class codes."
        )

    allowed = {field.name for field in dataclass_fields(PreprocessingConfig)}
    kwargs = {key: value for key, value in raw.items() if key in allowed}
    return PreprocessingConfig(**kwargs)
