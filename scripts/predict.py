import argparse
import sys
from pathlib import Path

# Add src/ to sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd

from comment_category.config import DROP_COLUMNS, TARGET_COLUMN
from comment_category.models.model_pipelines import load_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference using a trained comment category prediction pipeline."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the saved pipeline (.joblib file).",
    )
    parser.add_argument(
        "--input-file",
        type=str,
        required=True,
        help="Path to input CSV containing comments to predict.",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="predictions.csv",
        help="Path where output predictions CSV should be saved.",
    )
    parser.add_argument(
        "--include-proba",
        action="store_true",
        help="Whether to append class probabilities (if supported by model).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading pipeline from: {args.model_path}")
    pipeline = load_model(args.model_path)

    print(f"Loading input data from: {args.input_file}")
    df = pd.read_csv(args.input_file)
    print(f"Input records: {len(df)}")

    # Clean unused target or id columns if present in test input
    cols_to_drop = [c for c in [TARGET_COLUMN] + DROP_COLUMNS if c in df.columns]
    X_input = df.drop(columns=cols_to_drop)

    predictions = pipeline.predict(X_input)
    output_df = df.copy()
    output_df["predicted_label"] = predictions

    if args.include_proba and hasattr(pipeline, "predict_proba"):
        try:
            probas = pipeline.predict_proba(X_input)
            for class_idx in range(probas.shape[1]):
                output_df[f"proba_class_{class_idx}"] = probas[:, class_idx]
        except Exception as e:
            print(f"Warning: Could not compute probabilities: {e}")

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)
    print(f"Predictions saved to: {output_path}")
    print("\nPreview:")
    print(output_df[["predicted_label"]].head())


if __name__ == "__main__":
    main()
