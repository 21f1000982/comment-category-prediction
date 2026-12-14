import re
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer

from ..config import VIOLENCE_TERMS


def clean_text(df: pd.DataFrame, text_col: str = "comment") -> pd.DataFrame:
    """Clean and normalize comment text: lowercase, remove links, numbers, repeated chars, unwanted punctuation."""
    text = df.copy()
    if text_col not in text.columns:
        return text

    s = text[text_col].fillna("").astype(str).str.lower().str.strip()

    # Links
    s = s.str.replace(r"\b(http\S*|www\.\S*)\b", " LINK ", regex=True)

    # Replace ALL numbers
    s = s.str.replace(r"\d+", " NUMBER ", regex=True)

    # Reduce repeated chars (>=3 to 2)
    s = s.str.replace(r"(.)\1{2,}", r"\1\1", regex=True)

    # Remove unwanted chars (keep letters, whitespace, apostrophe)
    s = s.str.replace(r"[^a-z\s']", "", regex=True)

    # Normalize spaces
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()

    text[text_col] = s
    return text


def comment_feats(df: pd.DataFrame, text_col: str = "comment") -> pd.DataFrame:
    """Clean comment text and derive character count and word count."""
    df = clean_text(df, text_col=text_col)
    df["char_count"] = df[text_col].str.len().fillna(0).astype(int)
    df["word_count"] = df[text_col].str.count(r"\b\w+\b").fillna(0).astype(int)
    return df


def indicator_feats(
    df: pd.DataFrame, cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """Fill missing demographic indicators, construct presence flags, and group rare categories."""
    df = df.copy()
    if cols is None:
        cols = ["race", "religion", "gender"]

    for col in cols:
        if col in df.columns:
            df[col] = df[col].fillna("missing")
            df[f"is_{col}"] = (~df[col].isin(["missing", "none"])).astype(int)

    if "race" in df.columns:
        df["race"] = df["race"].where(
            df["race"].isin(["missing", "none", "white", "black"]), "other"
        )
    if "religion" in df.columns:
        df["religion"] = df["religion"].where(
            df["religion"].isin(["missing", "none", "muslim", "christian", "jewish"]),
            "other",
        )
    return df


def emote_feats(
    df: pd.DataFrame, cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """Extract emoticon presence flags, log transforms, and total emoticon count."""
    df = df.copy()
    if cols is None:
        cols = ["emoticon_1", "emoticon_2", "emoticon_3"]

    existing_cols = [c for c in cols if c in df.columns]
    for col in existing_cols:
        df[f"is_{col}"] = (df[col] > 0).astype(int)
        df[f"{col}_log"] = np.log1p(df[col])

    if existing_cols:
        df["total_emote"] = np.log1p(df[existing_cols].sum(axis=1))
        df = df.drop(columns=existing_cols)
    else:
        df["total_emote"] = 0.0

    return df


def if_feats(
    df: pd.DataFrame, cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """Extract log-transformed interaction scores and interaction product."""
    df = df.copy()
    if cols is None:
        cols = ["if_1", "if_2"]

    existing_cols = [c for c in cols if c in df.columns]
    for col in existing_cols:
        df[f"{col}_log"] = np.log1p(df[col])

    if "if_1" in df.columns and "if_2" in df.columns:
        df["if_interaction"] = np.log1p(df["if_1"] * df["if_2"])
    else:
        df["if_interaction"] = 0.0

    if existing_cols:
        df = df.drop(columns=existing_cols)

    return df


def date_feats(df: pd.DataFrame, date_col: str = "created_date") -> pd.DataFrame:
    """Extract cyclical sine/cosine features for hour and day of week from timestamp."""
    df = df.copy()
    if date_col not in df.columns:
        # Default fallback values if column is missing
        df["hour_sin"] = 0.0
        df["hour_cos"] = 0.0
        df["dayofweek_sin"] = 0.0
        df["dayofweek_cos"] = 0.0
        return df

    created_dt = pd.to_datetime(df[date_col])
    dayofweek = created_dt.dt.dayofweek
    hour = created_dt.dt.hour

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dayofweek_sin"] = np.sin(2 * np.pi * dayofweek / 7)
    df["dayofweek_cos"] = np.cos(2 * np.pi * dayofweek / 7)

    df = df.drop(columns=[date_col], errors="ignore")
    return df


def vote_feats(
    df: pd.DataFrame, cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """Extract vote log transforms, total votes, interaction, and log vote ratio."""
    df = df.copy()
    if cols is None:
        cols = ["upvote", "downvote"]

    if "upvote" in df.columns and "downvote" in df.columns:
        upvote_log = np.log1p(df["upvote"])
        downvote_log = np.log1p(df["downvote"])
        df["upvote_log"] = upvote_log
        df["downvote_log"] = downvote_log
        df["total_votes"] = np.log1p(df["upvote"] + df["downvote"])
        df["vote_inter"] = upvote_log + downvote_log
        df["log_vote_ratio"] = upvote_log - downvote_log
        df = df.drop(columns=["upvote", "downvote"])
    return df


def violence_feats(
    df: pd.DataFrame,
    text_col: str = "comment",
    terms: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Identify violence-related keyword count and indicator flag."""
    df = df.copy()
    if text_col not in df.columns:
        df["violence_count"] = 0
        df["has_violence"] = 0
        return df

    if terms is None:
        terms = VIOLENCE_TERMS

    violence_pattern = r"\b(" + "|".join(terms) + r")\b"
    df["violence_count"] = (
        df[text_col]
        .str.count(violence_pattern, flags=re.IGNORECASE)
        .fillna(0)
        .astype(int)
    )
    df["has_violence"] = (df["violence_count"] > 0).astype(int)
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the full feature engineering pipeline sequentially."""
    df = df.copy()
    df = comment_feats(df)
    df = indicator_feats(df)
    df = emote_feats(df)
    df = if_feats(df)
    df = date_feats(df)
    df = vote_feats(df)
    df = violence_feats(df)
    return df


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer that applies feature_engineering."""

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return feature_engineering(X)


def get_feature_engineering_transformer() -> FunctionTransformer:
    """Returns a scikit-learn FunctionTransformer wrapper around feature_engineering."""
    return FunctionTransformer(feature_engineering, validate=False)
