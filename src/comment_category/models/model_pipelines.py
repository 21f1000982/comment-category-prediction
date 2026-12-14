from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from ..config import (
    NUM_COLUMNS,
    OHE_COLUMNS,
    SGD_PARAMS,
    SVC_PARAMS,
    TEXT_COLUMN,
    TFIDF_PARAMS,
    XGB_PARAMS,
    XGB_SELECT_K_BEST,
)
from ..features.engineer import get_feature_engineering_transformer


def build_preprocessor(
    tfidf_params: Optional[Dict[str, Any]] = None,
    ohe_cols: Optional[List[str]] = None,
    num_cols: Optional[List[str]] = None,
    text_col: str = TEXT_COLUMN,
) -> ColumnTransformer:
    """Construct ColumnTransformer applying TF-IDF on text, OneHotEncoder on categoricals, and StandardScaler on numerics."""
    params = tfidf_params if tfidf_params is not None else TFIDF_PARAMS
    ohe = ohe_cols if ohe_cols is not None else OHE_COLUMNS
    num = num_cols if num_cols is not None else NUM_COLUMNS

    vectorizer = TfidfVectorizer(**params)
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore")
    scaler = StandardScaler(with_mean=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("tfidf", vectorizer, text_col),
            ("ohe", encoder, ohe),
            ("scaler", scaler, num),
        ],
        remainder="drop",
    )
    return preprocessor


def build_sgd_pipeline(
    preprocessor: Optional[ColumnTransformer] = None,
    sgd_params: Optional[Dict[str, Any]] = None,
) -> Pipeline:
    """Build full SGDClassifier pipeline: feature_engineering -> preprocess -> SGDClassifier."""
    fe = get_feature_engineering_transformer()
    prep = preprocessor if preprocessor is not None else build_preprocessor()
    params = sgd_params if sgd_params is not None else SGD_PARAMS
    clf = SGDClassifier(**params)

    return Pipeline([
        ("fe", fe),
        ("preprocess", prep),
        ("clf", clf),
    ])


def build_svc_pipeline(
    preprocessor: Optional[ColumnTransformer] = None,
    svc_params: Optional[Dict[str, Any]] = None,
) -> Pipeline:
    """Build full LinearSVC pipeline: feature_engineering -> preprocess -> LinearSVC."""
    fe = get_feature_engineering_transformer()
    prep = preprocessor if preprocessor is not None else build_preprocessor()
    params = svc_params if svc_params is not None else SVC_PARAMS
    clf = LinearSVC(**params)

    return Pipeline([
        ("fe", fe),
        ("preprocess", prep),
        ("clf", clf),
    ])


def build_xgb_pipeline(
    preprocessor: Optional[ColumnTransformer] = None,
    xgb_params: Optional[Dict[str, Any]] = None,
    k_best: int = XGB_SELECT_K_BEST,
) -> Pipeline:
    """Build full XGBoost pipeline: feature_engineering -> preprocess -> SelectKBest -> XGBClassifier."""
    try:
        from xgboost import XGBClassifier
    except ImportError as e:
        raise ImportError(
            "xgboost is required for build_xgb_pipeline. Please install via: pip install xgboost"
        ) from e

    fe = get_feature_engineering_transformer()
    prep = preprocessor if preprocessor is not None else build_preprocessor()
    params = xgb_params if xgb_params is not None else XGB_PARAMS
    clf = XGBClassifier(**params)
    selector = SelectKBest(k=k_best)

    return Pipeline([
        ("fe", fe),
        ("preprocess", prep),
        ("selector", selector),
        ("clf", clf),
    ])


def get_model_pipeline(
    model_name: str,
    preprocessor: Optional[ColumnTransformer] = None,
    **kwargs,
) -> Pipeline:
    """Factory function to build a pipeline by model name ('sgd', 'svc', 'xgb')."""
    normalized = model_name.lower().strip()
    if normalized in ["sgd", "sgdclassifier", "sgd_classifier"]:
        return build_sgd_pipeline(preprocessor=preprocessor, **kwargs)
    elif normalized in ["svc", "linearsvc", "linear_svc", "svm"]:
        return build_svc_pipeline(preprocessor=preprocessor, **kwargs)
    elif normalized in ["xgb", "xgboost", "xgbclassifier"]:
        return build_xgb_pipeline(preprocessor=preprocessor, **kwargs)
    else:
        raise ValueError(
            f"Unknown model name '{model_name}'. Choose from 'sgd', 'svc', 'xgb'."
        )


def save_model(model: Pipeline, filepath: Union[str, Path]) -> Path:
    """Persist trained pipeline to disk using joblib."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def load_model(filepath: Union[str, Path]) -> Pipeline:
    """Load a persisted pipeline from disk."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at {path}")
    return joblib.load(path)
