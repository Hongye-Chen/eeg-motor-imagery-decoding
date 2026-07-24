"""Utilities for BNCI2014_001 motor-imagery decoding."""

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
