"""Comment Category Prediction package."""

from .data.loader import load_dataset, load_train_data, split_data
from .features.engineer import (
    clean_text,
    comment_feats,
    feature_engineering,
    get_feature_engineering_transformer,
)
from .models.model_pipelines import (
    build_preprocessor,
    build_sgd_pipeline,
    build_svc_pipeline,
    build_xgb_pipeline,
    get_model_pipeline,
    load_model,
    save_model,
)
from .evaluation.metrics import (
    compute_metrics,
    evaluate_model_cv,
    plot_confusion_matrices,
    plot_feature_coefficients,
    plot_precision_recall_curves,
)

__version__ = "0.1.0"

__all__ = [
    "load_dataset",
    "load_train_data",
    "split_data",
    "clean_text",
    "comment_feats",
    "feature_engineering",
    "get_feature_engineering_transformer",
    "build_preprocessor",
    "build_sgd_pipeline",
    "build_svc_pipeline",
    "build_xgb_pipeline",
    "get_model_pipeline",
    "save_model",
    "load_model",
    "compute_metrics",
    "evaluate_model_cv",
    "plot_confusion_matrices",
    "plot_precision_recall_curves",
    "plot_feature_coefficients",
]
