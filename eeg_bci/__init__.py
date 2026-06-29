"""Reusable EEG motor-imagery decoding utilities for BNCI2014_001.

:mod:`eeg_bci.preprocessing` builds protocol-compliant, model-ready epochs
``(X, y)`` with session labels preserved for leakage-free cross-session
evaluation. :mod:`eeg_bci.config` holds the typed settings and label mapping.
"""

from .config import (
    CLASSES,
    DEFAULT_CONFIG,
    INV_LABEL_MAP,
    LABEL_MAP,
    PreprocessingConfig,
    load_config,
)
from .preprocessing import (
    configure_dataset_cache,
    load_subject,
    split_by_session,
    summarize_subject,
)

__all__ = [
    "CLASSES",
    "DEFAULT_CONFIG",
    "INV_LABEL_MAP",
    "LABEL_MAP",
    "PreprocessingConfig",
    "load_config",
    "configure_dataset_cache",
    "load_subject",
    "split_by_session",
    "summarize_subject",
]
