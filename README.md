# Comment Category Prediction

A modular machine learning project for multi-class comment category classification. This project refactors exploratory data analysis and modeling from an initial prototype notebook into an installable, extensible Data Science codebase.

---

## Project Structure

```text
comment-category-prediction/
├── notebooks/
│   └── initial_notebook.ipynb        # Original exploratory data analysis & experiments
├── src/
│   └── comment_category/             # Core Python package
│       ├── __init__.py               # Top-level exports
│       ├── config.py                 # Paths, column lists, and model hyperparameters
│       ├── data/
│       │   ├── __init__.py
│       │   └── loader.py             # Data loading and stratified splitting
│       ├── features/
│       │   ├── __init__.py
│       │   └── engineer.py           # Text cleaning and engineered features
│       ├── models/
│       │   ├── __init__.py
│       │   └── model_pipelines.py    # Preprocessor and model pipelines (SGD, LinearSVC, XGBoost)
│       └── evaluation/
│           ├── __init__.py
│           └── metrics.py            # Stratified CV, metrics, and visualization
├── scripts/
│   ├── train.py                      # CLI training, evaluation, and model serialization
│   └── predict.py                    # CLI batch inference
├── pyproject.toml                    # Package metadata and dependencies
├── requirements.txt                  # Python dependencies
└── .gitignore                        # Git exclusion rules
```

---

## Installation

1. Create and activate a Python virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install the package in editable mode:
```bash
pip install -e .
```

---

## Configuration

Data locations and hyperparameters can be adjusted in `src/comment_category/config.py` or configured via environment variables:

```bash
export COMMENT_CATEGORY_DATA_DIR="/path/to/dataset"
```

---

## Usage

### 1. Training & Cross-Validation

Train models (SGDClassifier and LinearSVC by default; use `--models all` to include XGBoost):

```bash
python scripts/train.py --data-dir /path/to/data --models sgd svc
```

To run 5-fold cross-validation and save model artifacts:
```bash
python scripts/train.py --data-dir /path/to/data --cv-splits 5 --output-dir models_saved/
```

Outputs generated in `models_saved/`:
- `{model}_model.joblib`: Serialized trained pipeline
- `best_model.joblib`: Highest-performing model on test set
- `{model}_confusion_matrix.png`: Normalized confusion matrices
- `{model}_pr_curve.png`: Per-class precision-recall curves
- `{model}_coefficients.png`: Top positive and negative feature coefficients

### 2. Inference

Run predictions on a new CSV file:

```bash
python scripts/predict.py \
  --model-path models_saved/best_model.joblib \
  --input-file /path/to/test.csv \
  --output-file predictions.csv \
  --include-proba
```

### 3. Using as a Library

All pipeline components are accessible directly via Python:

```python
from comment_category import (
    load_train_data,
    split_data,
    build_sgd_pipeline,
    compute_metrics,
)

X, y = load_train_data(data_dir="./data")
X_train, X_test, y_train, y_test = split_data(X, y)

pipeline = build_sgd_pipeline()
pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)
metrics = compute_metrics(y_test, y_pred)
print("Macro F1:", metrics["macro_f1"])
```
