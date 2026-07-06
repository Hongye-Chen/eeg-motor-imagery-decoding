"""Reusable EEG motor-imagery decoding utilities for BNCI2014_001.

:mod:`eeg_bci.preprocessing` builds protocol-compliant, model-ready epochs
``(X, y)`` with session labels preserved for leakage-free cross-session
evaluation. :mod:`eeg_bci.config` holds the typed settings and label mapping.
:mod:`eeg_bci.models` builds the CSP+LDA baseline and the EEGNet model,
:mod:`eeg_bci.deep` holds the (lazy-torch) EEGNet training utilities, and
:mod:`eeg_bci.evaluation` computes the shared metrics / figures used by both.
"""

from .config import (
    CLASSES,
    DEFAULT_CONFIG,
    INV_LABEL_MAP,
    LABEL_MAP,
    PreprocessingConfig,
    load_config,
)
from .deep import (
    plot_training_curve,
    predict_eegnet,
    resolve_device,
    save_training_log_csv,
    set_seeds,
    standardize_by_train,
    train_eegnet,
)
from .evaluation import (
    compute_metrics,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_subject_scores,
    save_json,
    save_model_comparison_csv,
    save_predictions_csv,
    save_subject_scores_csv,
)
from .models import build_csp_lda, build_eegnet, eegnet_effective_f2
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
    "build_eegnet",
    "eegnet_effective_f2",
    "compute_metrics",
    "plot_confusion_matrix",
    "plot_model_comparison",
    "plot_subject_scores",
    "save_json",
    "save_model_comparison_csv",
    "save_predictions_csv",
    "save_subject_scores_csv",
    "resolve_device",
    "set_seeds",
    "standardize_by_train",
    "train_eegnet",
    "predict_eegnet",
    "save_training_log_csv",
    "plot_training_curve",
]
