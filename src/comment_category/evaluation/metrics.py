from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize
from tqdm.auto import tqdm

from ..config import CV_SPLITS, RANDOM_STATE


def compute_metrics(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
) -> Dict[str, Any]:
    """Calculate macro F1 score and classification report."""
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, output_dict=True)
    report_text = classification_report(y_true, y_pred)
    return {
        "macro_f1": macro_f1,
        "classification_report": report_text,
        "classification_report_dict": report,
    }


def evaluate_model_cv(
    model: Any,
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    n_splits: int = CV_SPLITS,
    random_state: int = RANDOM_STATE,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Perform Stratified K-Fold cross validation on model, returning scores and reports."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    results: Dict[str, List[Any]] = {
        "scores": [],
        "classification_reports": [],
        "models": [],
    }

    splits = list(skf.split(X, y))
    iterator = tqdm(splits, desc="CV Splits") if show_progress else splits

    y_series = pd.Series(y).reset_index(drop=True)
    X_df = X.reset_index(drop=True)

    for train_idx, val_idx in iterator:
        X_tr, y_tr = X_df.iloc[train_idx], y_series.iloc[train_idx]
        X_va, y_va = X_df.iloc[val_idx], y_series.iloc[val_idx]

        cloned_model = clone(model)
        cloned_model.fit(X_tr, y_tr)
        preds = cloned_model.predict(X_va)

        score = f1_score(y_va, preds, average="macro")
        cr = classification_report(y_va, preds)

        results["scores"].append(score)
        results["classification_reports"].append(cr)
        results["models"].append(cloned_model)

    mean_score = float(np.mean(results["scores"]))
    std_score = float(np.std(results["scores"]))

    return {
        "scores": results["scores"],
        "mean_score": mean_score,
        "std_score": std_score,
        "classification_reports": results["classification_reports"],
        "models": results["models"],
    }


def plot_confusion_matrices(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Tuple[plt.Figure, Any]:
    """Plot row-normalized and column-normalized confusion matrices side by side."""
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10, 5))
    cm_true = confusion_matrix(y_true, y_pred, normalize="true")
    cm_pred = confusion_matrix(y_true, y_pred, normalize="pred")

    cms = [(cm_true, "ROW NORMALIZED"), (cm_pred, "COLUMN NORMALIZED")]
    for i, (cm, title) in enumerate(cms):
        sns.heatmap(
            cm,
            ax=axes[i],
            vmin=0,
            vmax=1,
            linewidth=0.5,
            linecolor="black",
            cmap="Wistia",
            annot=True,
            fmt=".2f",
        )
        axes[i].set_ylabel("True", fontweight="bold")
        axes[i].set_xlabel("Predicted", fontweight="bold")
        axes[i].set_title(title, fontweight="bold", y=1.02)

    plt.tight_layout()

    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axes


def plot_precision_recall_curves(
    y_true: Union[pd.Series, np.ndarray],
    y_proba: np.ndarray,
    classes: Optional[List[int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Tuple[plt.Figure, Any]:
    """Plot precision-recall curves and average precision for each class."""
    if classes is None:
        classes = list(range(y_proba.shape[1]))

    fig, ax = plt.subplots(figsize=(10, 6))
    y_bin = label_binarize(y_true, classes=classes)

    for i in range(len(classes)):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], y_proba[:, i])
        ap = average_precision_score(y_bin[:, i], y_proba[:, i])
        ax.plot(rec, prec, label=f"Class {classes[i]} (AP={ap:.2f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve", fontweight="bold")
    ax.legend()
    plt.tight_layout()

    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, ax


def plot_feature_coefficients(
    pipeline: Any,
    n_top: int = 15,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> Optional[Tuple[plt.Figure, Any]]:
    """Plot top positive and negative linear model coefficients per class."""
    clf = pipeline.named_steps.get("clf")
    preprocess = pipeline.named_steps.get("preprocess")

    if not hasattr(clf, "coef_") or preprocess is None:
        return None

    coefs = clf.coef_
    if hasattr(preprocess, "get_feature_names_out"):
        feature_names = preprocess.get_feature_names_out()
    else:
        feature_names = np.array([f"f_{i}" for i in range(coefs.shape[1])])

    n_classes = coefs.shape[0]
    n_rows = int(np.ceil(n_classes / 2))
    fig, axes = plt.subplots(nrows=n_rows, ncols=2, figsize=(12, 6 * n_rows))
    axes_flat = np.array(axes).flatten()

    for label in range(n_classes):
        label_coefs = coefs[label]
        top_idx = np.argsort(label_coefs)[:-n_top - 1:-1]
        bottom_idx = np.argsort(label_coefs)[:n_top]
        all_idx = np.concatenate([top_idx, bottom_idx])

        colors = np.where(label_coefs[all_idx] > 0, "#DB1A1A", "#2FA4D7")
        cleaned_features = [name.split("__")[-1] for name in feature_names[all_idx]]

        sns.barplot(
            y=cleaned_features,
            x=label_coefs[all_idx],
            hue=cleaned_features,
            legend=False,
            ax=axes_flat[label],
            palette=list(colors),
        )
        axes_flat[label].set_title(f"Label: {label}", fontweight="bold")
        axes_flat[label].axvline(x=0, color="black", linewidth=0.4)

    plt.tight_layout()

    if save_path:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig, axes
