import argparse
import sys
from pathlib import Path

# Add src/ to sys.path so scripts can run standalone without prior pip install
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np

from comment_category.config import (
    CV_SPLITS,
    DEFAULT_DATA_DIR,
    TEST_SIZE,
    TRAIN_FILENAME,
)
from comment_category.data.loader import load_train_data, split_data
from comment_category.evaluation.metrics import (
    compute_metrics,
    evaluate_model_cv,
    plot_confusion_matrices,
    plot_feature_coefficients,
    plot_precision_recall_curves,
)
from comment_category.models.model_pipelines import (
    get_model_pipeline,
    save_model,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate comment category prediction models."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Directory containing the training data CSV (or set COMMENT_CATEGORY_DATA_DIR).",
    )
    parser.add_argument(
        "--train-file",
        type=str,
        default=TRAIN_FILENAME,
        help="Filename of the training CSV.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["sgd", "svc"],
        choices=["sgd", "svc", "xgb", "all"],
        help="Models to train. Use 'all' for all models including XGBoost.",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=CV_SPLITS,
        help="Number of stratified CV splits (set 0 to skip CV).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=TEST_SIZE,
        help="Held-out test split ratio.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "models_saved"),
        help="Directory to persist trained models and evaluation plots.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from: {args.data_dir} / {args.train_file}")
    X, y = load_train_data(data_dir=args.data_dir, filename=args.train_file)
    print(f"Loaded {len(X)} samples. Class distribution:\n{y.value_counts(normalize=True)}")

    X_train, X_test, y_train, y_test = split_data(X, y, test_size=args.test_size)
    print(f"Train set: {len(X_train)} samples | Test set: {len(X_test)} samples")

    model_names = args.models
    if "all" in model_names:
        model_names = ["sgd", "svc", "xgb"]

    best_score = -1.0
    best_model_name = None
    best_model = None

    for name in model_names:
        print("\n" + "=" * 60)
        print(f"Training Model: {name.upper()}")
        print("=" * 60)

        try:
            pipeline = get_model_pipeline(name)
        except ImportError as e:
            print(f"Skipping {name}: {e}")
            continue

        if args.cv_splits > 1:
            print(f"Running {args.cv_splits}-fold cross-validation on training data...")
            cv_res = evaluate_model_cv(
                pipeline,
                X_train,
                y_train,
                n_splits=args.cv_splits,
                show_progress=True,
            )
            print(
                f"CV Macro F1: {cv_res['mean_score']:.4f} (+/- {cv_res['std_score']:.4f})"
            )

        print("Fitting pipeline on full training split...")
        pipeline.fit(X_train, y_train)

        # Test evaluation
        y_preds = pipeline.predict(X_test)
        metrics = compute_metrics(y_test, y_preds)
        test_f1 = metrics["macro_f1"]
        print(f"Test Macro F1: {test_f1:.4f}")
        print("\nTest Classification Report:\n", metrics["classification_report"])

        # Plots
        cm_path = output_dir / f"{name}_confusion_matrix.png"
        plot_confusion_matrices(y_test, y_preds, save_path=cm_path)
        print(f"Saved confusion matrix plot to: {cm_path}")

        # Precision-Recall Curve (if model supports probability estimates)
        if hasattr(pipeline, "predict_proba"):
            try:
                y_proba = pipeline.predict_proba(X_test)
                pr_path = output_dir / f"{name}_pr_curve.png"
                plot_precision_recall_curves(y_test, y_proba, save_path=pr_path)
                print(f"Saved PR curve plot to: {pr_path}")
            except Exception as e:
                print(f"Could not plot PR curve for {name}: {e}")

        # Feature coefficients plot for linear models
        coef_path = output_dir / f"{name}_coefficients.png"
        plot_feature_coefficients(pipeline, save_path=coef_path)

        # Save individual model
        model_path = output_dir / f"{name}_model.joblib"
        save_model(pipeline, model_path)
        print(f"Saved model to: {model_path}")

        if test_f1 > best_score:
            best_score = test_f1
            best_model_name = name
            best_model = pipeline

    if best_model is not None:
        best_path = output_dir / "best_model.joblib"
        save_model(best_model, best_path)
        print("\n" + "#" * 60)
        print(f"Best Model: {best_model_name.upper()} with Test Macro F1: {best_score:.4f}")
        print(f"Saved best model checkpoint to: {best_path}")
        print("#" * 60)


if __name__ == "__main__":
    main()
