"""Reusable EEG motor-imagery decoding utilities for BNCI2014_001.

:mod:`eeg_bci.preprocessing` builds protocol-compliant, model-ready epochs
``(X, y)`` with session labels preserved for leakage-free cross-session
evaluation. :mod:`eeg_bci.config` holds the typed settings and label mapping.
:mod:`eeg_bci.models` builds the CSP+LDA baseline and :mod:`eeg_bci.evaluation`
computes the shared metrics / confusion-matrix figures.
"""

from .config import (
    CLASSES,
    DEFAULT_CONFIG,
    INV_LABEL_MAP,
    LABEL_MAP,
    PreprocessingConfig,
    load_config,
)
from .evaluation import (
    compute_metrics,
    plot_confusion_matrix,
    plot_subject_scores,
    save_json,
    save_predictions_csv,
    save_subject_scores_csv,
)
from .models import build_csp_lda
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
    "build_csp_lda",
    "compute_metrics",
    "plot_confusion_matrix",
    "plot_subject_scores",
    "save_json",
    "save_predictions_csv",
    "save_subject_scores_csv",
]
