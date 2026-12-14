# Plan: Refactor Notebook into Modular DataScience Project

## Context
A single notebook `initial_notebook.ipynb` (1717 lines) mixes imports, Kaggle data loading, EDA plots, feature engineering, three model pipelines (SGDClassifier, LinearSVC, XGBoost), hyperparameter search, and evaluation (macro-F1 CV, confusion matrices, PR curves, coefficient plots). Goal: split into a proper DataScience project with modular structure.

## Decisions
- **Structure**: `src/comment_category/` installable package with submodules (`data`, `features`, `models`, `evaluation`); root-level `scripts/` entry points; `notebooks/` for EDA notebooks (per user's choice: src/ layout package).
- **Tests**: none (per user's choice: pure refactor).
- **Data path**: configurable via env var `COMMENT_CATEGORY_DATA_DIR`, fallback to notebook's Kaggle path `/kaggle/input/comment-category-prediction-challenge`.
- **Models**: keep SGDClassifier, LinearSVC, XGBoost with same hyperparameters; unify pipeline stage names (notebook mixes `preprocess`/`prep`).
- **Model organization**: no per-model notebooks; all three pipelines live in `src/comment_category/models/model_pipelines.py` and are exercised by the single `scripts/train.py` entry point.
- **Packaging**: `pyproject.toml` so `src/comment_category` is importable.

## Tasks
1. Create directory structure: `src/comment_category/{data,features,models,evaluation}`, `scripts/`, `notebooks/`
2. Move `initial_notebook.ipynb` → `notebooks/initial_notebook.ipynb`
3. Create `src/comment_category/__init__.py` exporting public API
4. Create `src/comment_category/config.py`: env-overridable BASE_DIR, target column (`label`), OHE/NUM column lists, model hyperparameters
5. Create `src/comment_category/data/loader.py`: `load_dataset(filename)` resolving BASE_DIR
6. Create `src/comment_category/features/engineer.py`: `clean_text`, `comment_feats`, `indicator_feats`, `emote_feats`, `if_feats`, `date_feats`, `vote_feats`, `violence_feats`, `feature_engineering`, `FeatureEngineeringTransformer` (`FunctionTransformer` wrapper)
7. Create `src/comment_category/models/model_pipelines.py`: `ColumnTransformer` preprocessing (tfidf/ohe/scaler), SGD, LinearSVC, XGB pipelines, `train_pipeline` / `evaluate_pipeline` helpers
8. Create `src/comment_category/evaluation/metrics.py`: stratified CV evaluation, classification report printing, confusion matrix plots, PR curves, coefficient bar plots
9. Create `scripts/train.py`: CLI entry — load → stratified split → engineer → train all models → evaluate → persist best model with joblib
10. Create `scripts/predict.py`: load saved model, predict on new CSV
11. Create `requirements.txt`: pandas, numpy, scikit-learn, matplotlib, seaborn, tqdm, wordcloud, xgboost, joblib
12. Create `pyproject.toml` with src layout package config
13. Verify: `python -c "import comment_category"` imports cleanly
14. Verify: run feature functions on a small sample against notebook behavior (parity check); run `scripts/train.py` with sample data if Kaggle path unavailable

## Risks
- Kaggle data path may not exist outside Kaggle → synthetic sample verification needed in task 14
- Notebook has syntax errors (nested-quote f-strings at lines 1337/1551) → must be fixed during refactor
- `get_feature_names_out` vs `get_feature_names` scikit-learn version compatibility
- Notebook pipeline stage names inconsistent (`preprocess` vs `prep`) → unify in refactor

## Validation
- Import test passes without errors
- `feature_engineering` output on `train_df.head()` matches notebook behavior
- End-to-end `python scripts/train.py` runs (with Kaggle data if present, else synthetic sample)
