import os
from pathlib import Path
from typing import Dict, List, Any

# Paths
DEFAULT_DATA_DIR = os.environ.get(
    "COMMENT_CATEGORY_DATA_DIR",
    "/kaggle/input/comment-category-prediction-challenge",
)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models_saved"

# Dataset file names
TRAIN_FILENAME = "train.csv"
TEST_FILENAME = "test.csv"

# Columns
TEXT_COLUMN = "comment"
TARGET_COLUMN = "label"
DROP_COLUMNS = ["disability", "post_id"]

OHE_COLUMNS: List[str] = [
    "race",
    "religion",
    "gender",
    "is_race",
    "is_religion",
    "is_gender",
    "is_emoticon_1",
    "is_emoticon_2",
    "is_emoticon_3",
    "has_violence",
]

NUM_COLUMNS: List[str] = [
    "char_count",
    "word_count",
    "emoticon_1_log",
    "emoticon_2_log",
    "emoticon_3_log",
    "total_emote",
    "if_1_log",
    "if_2_log",
    "if_interaction",
    "hour_sin",
    "hour_cos",
    "dayofweek_sin",
    "dayofweek_cos",
    "upvote_log",
    "downvote_log",
    "total_votes",
    "vote_inter",
    "log_vote_ratio",
    "violence_count",
]

VIOLENCE_TERMS: List[str] = [
    "kill",
    "shoot",
    "killing",
    "die",
    "shot",
    "shooting",
    "death",
    "killed",
    "suicide",
    "burn",
    "fire",
    "hang",
    "dead",
    "murder",
    "stab",
    "attack",
    "bomb",
    "threat",
]

# Text Preprocessing & TF-IDF parameters
TFIDF_PARAMS: Dict[str, Any] = {
    "ngram_range": (1, 1),
    "min_df": 5,
    "max_df": 0.9,
    "max_features": 30000,
    "sublinear_tf": True,
}

# Model Hyperparameters
SGD_PARAMS: Dict[str, Any] = {
    "loss": "modified_huber",
    "penalty": "elasticnet",
    "l1_ratio": 0.75,
    "alpha": 1e-4,
    "class_weight": {0: 0.43, 1: 3.5, 2: 0.79, 3: 9.5},
    "max_iter": 3000,
    "learning_rate": "adaptive",
    "eta0": 0.001,
    "random_state": 42,
}

SVC_PARAMS: Dict[str, Any] = {
    "penalty": "l2",
    "C": 0.1,
    "class_weight": "balanced",
    "max_iter": 500,
    "random_state": 42,
}

XGB_PARAMS: Dict[str, Any] = {
    "objective": "multi:softprob",
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

XGB_SELECT_K_BEST: int = 500

# Evaluation settings
TEST_SIZE: float = 0.2
CV_SPLITS: int = 5
RANDOM_STATE: int = 42
