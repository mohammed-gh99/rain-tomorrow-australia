import argparse
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from scipy import sparse

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
)


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"

BUNDLE_PATH = MODEL_DIR / "model.bin"
ONNX_PATH = MODEL_DIR / "model.onnx"
DEFAULT_TEST_PATH = PROJECT_DIR / "data/processed/test.csv"


def sparse_to_dense_nan(X):
    """Preserve missing sparse entries as NaN."""
    if sparse.issparse(X):
        X_coo = X.tocoo(copy=False)

        dense = np.full(
            X_coo.shape,
            np.nan,
            dtype=np.float32,
        )

        dense[X_coo.row, X_coo.col] = (
            X_coo.data.astype(np.float32)
        )

        return np.ascontiguousarray(dense)

    return np.ascontiguousarray(
        np.asarray(X, dtype=np.float32)
    )


def evaluate_backend(y_true, probabilities, threshold):
    """Calculate binary classification metrics."""
    predictions = (
        probabilities >= threshold
    ).astype("int8")

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "Specificity": tn / (tn + fp),
        "ROC-AUC": roc_auc_score(
            y_true, probabilities
        ),
        "PR-AUC": average_precision_score(
            y_true, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_true, probabilities
        ),
        "Confusion Matrix": [[tn, fp], [fn, tp]],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the saved Rain Tomorrow models."
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_TEST_PATH),
        help="CSV containing engineered Test features and target.",
    )

    args = parser.parse_args()

    # Check required artifacts
    for path in [BUNDLE_PATH, ONNX_PATH]:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required artifact not found: {path}"
            )

    test_path = Path(args.input)

    if not test_path.is_file():
        raise FileNotFoundError(
            f"Test dataset not found: {test_path}"
        )

    # Load model bundle
    bundle = joblib.load(BUNDLE_PATH)

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]
    threshold = float(bundle["threshold"])

    features = bundle["candidate_features"]

    # Read Test data
    test_df = pd.read_csv(test_path)

    target_column = "RainTomorrow_Binary"

    if target_column not in test_df.columns:
        raise ValueError(
            f"Missing target column: {target_column}"
        )

    missing_columns = [
        col for col in features
        if col not in test_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    X_test = test_df[features].copy()

    y_test = test_df[target_column].astype("int8")

    if not y_test.isin([0, 1]).all():
        raise ValueError("Target must contain only 0 and 1.")

    print("Test records:", len(test_df))
    print("Input features:", len(features))
    print("Decision threshold:", threshold)

    # Preprocess once, using the fitted training preprocessor
    X_processed = preprocessor.transform(X_test)

    # BIN probabilities
    bin_probabilities = model.predict_proba(
        X_processed
    )[:, 1]

    # ONNX probabilities
    X_dense = sparse_to_dense_nan(X_processed)

    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name

    output_names = [
        output.name
        for output in session.get_outputs()
    ]

    probability_index = output_names.index(
        "probabilities"
    )

    onnx_outputs = session.run(
        None,
        {input_name: X_dense},
    )

    onnx_probabilities = np.asarray(
        onnx_outputs[probability_index]
    )[:, 1]

    # Verify probability equivalence
    max_difference = np.max(
        np.abs(bin_probabilities - onnx_probabilities)
    )

    mean_difference = np.mean(
        np.abs(bin_probabilities - onnx_probabilities)
    )

    probabilities_match = np.allclose(
        bin_probabilities,
        onnx_probabilities,
        rtol=1e-5,
        atol=1e-6,
    )

    bin_predictions = (
        bin_probabilities >= threshold
    )

    onnx_predictions = (
        onnx_probabilities >= threshold
    )

    predictions_match = np.array_equal(
        bin_predictions,
        onnx_predictions,
    )

    print("\nBackend equivalence")
    print("-------------------")
    print("Mean probability difference:", mean_difference)
    print("Maximum probability difference:", max_difference)
    print("Probabilities match:", probabilities_match)
    print("Predictions match:", predictions_match)

    if not probabilities_match or not predictions_match:
        raise RuntimeError(
            "BIN and ONNX outputs do not match."
        )

    # Evaluate both backends
    bin_metrics = evaluate_backend(
        y_test,
        bin_probabilities,
        threshold,
    )

    onnx_metrics = evaluate_backend(
        y_test,
        onnx_probabilities,
        threshold,
    )

    print("\nBIN metrics")
    print("-----------")

    for key, value in bin_metrics.items():
        print(f"{key}: {value}")

    print("\nONNX metrics")
    print("------------")

    for key, value in onnx_metrics.items():
        print(f"{key}: {value}")

    print("\nClassification report")
    print(
        classification_report(
            y_test,
            bin_predictions.astype("int8"),
            target_names=["No Rain", "Rain"],
            digits=4,
        )
    )

    print("Test completed successfully.")


if __name__ == "__main__":
    main()
