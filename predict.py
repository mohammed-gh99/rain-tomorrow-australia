import argparse
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from scipy import sparse


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"

BUNDLE_PATH = MODEL_DIR / "model.bin"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
ONNX_PATH = MODEL_DIR / "model.onnx"

CLOUD_COLUMNS = [
    "Cloud9am",
    "Cloud3pm_D_minus_1",
]


def sparse_to_dense_nan(X):
    """
    Convert sparse preprocessing output to dense float32,
    preserving unstored sparse entries as NaN.
    """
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


def prepare_features(input_df, bundle):
    """
    Prepare the 20 input features and derive the two
    sky-obscured indicators used during training.
    """
    candidate_features = bundle["candidate_features"]
    numeric_features = bundle["numeric_features"]

    cloud_flags = [
        f"{col}_SkyObscured"
        for col in CLOUD_COLUMNS
    ]

    raw_features = [
        col for col in candidate_features
        if col not in cloud_flags
    ]

    missing_columns = [
        col for col in raw_features
        if col not in input_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing input columns: {missing_columns}"
        )

    X = input_df[raw_features].copy()

    # Preserve the meaning of cloud code 9.
    for col in CLOUD_COLUMNS:

        values = pd.to_numeric(
            X[col],
            errors="coerce"
        )

        sky_obscured = values.eq(9)

        X[col] = values.mask(
            sky_obscured,
            np.nan
        )

        X[f"{col}_SkyObscured"] = (
            sky_obscured.astype("int8")
        )

    # Ensure numerical features have the correct types.
    for col in numeric_features:
        X[col] = pd.to_numeric(
            X[col],
            errors="coerce"
        )

    # Preserve the exact feature order used during training.
    return X[candidate_features]


def predict_with_bin(X, bundle):
    """Predict using the complete Joblib model bundle."""
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]

    X_processed = preprocessor.transform(X)

    return model.predict_proba(
        X_processed
    )[:, 1]


def predict_with_onnx(X, bundle):
    """Predict using the separately saved preprocessor and ONNX model."""
    preprocessor = joblib.load(PREPROCESSOR_PATH)

    X_processed = preprocessor.transform(X)

    X_dense = sparse_to_dense_nan(
        X_processed
    )

    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {
            input_name: X_dense
        }
    )

    output_names = [
        output.name
        for output in session.get_outputs()
    ]

    probability_index = output_names.index(
        "probabilities"
    )

    probabilities = np.asarray(
        outputs[probability_index]
    )

    return probabilities[:, 1]


def main():

    parser = argparse.ArgumentParser(
        description="Rain Tomorrow prediction"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input CSV containing the 20 engineered features.",
    )

    parser.add_argument(
        "--backend",
        choices=["bin", "onnx"],
        default="bin",
        help="Inference backend: bin or onnx.",
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output CSV path.",
    )

    args = parser.parse_args()

    input_path = Path(args.input)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    if not BUNDLE_PATH.is_file():
        raise FileNotFoundError(
            f"Model bundle not found: {BUNDLE_PATH}"
        )

    # Load model metadata and threshold.
    bundle = joblib.load(BUNDLE_PATH)

    threshold = float(
        bundle["threshold"]
    )

    # Read input records.
    input_df = pd.read_csv(input_path)

    if input_df.empty:
        raise ValueError("Input CSV contains no records.")

    # Prepare features.
    X = prepare_features(
        input_df,
        bundle
    )

    # Run inference.
    if args.backend == "bin":

        probabilities = predict_with_bin(
            X,
            bundle
        )

    else:

        if not ONNX_PATH.is_file():
            raise FileNotFoundError(
                f"ONNX model not found: {ONNX_PATH}"
            )

        probabilities = predict_with_onnx(
            X,
            bundle
        )

    # Apply the selected decision threshold.
    predictions = (
        probabilities >= threshold
    )

    # Create output.
    output_df = input_df.copy()

    output_df["rain_probability"] = probabilities

    output_df["predicted_rain"] = np.where(
        predictions,
        "Yes",
        "No"
    )

    output_df["decision_threshold"] = threshold

    output_df["backend"] = args.backend

    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_name(
            f"{input_path.stem}_predictions.csv"
        )
    )

    output_df.to_csv(
        output_path,
        index=False
    )

    print("Prediction completed successfully.")
    print("Backend:", args.backend)
    print("Records:", len(output_df))
    print("Decision threshold:", threshold)
    print("Predicted rain:", int(predictions.sum()))
    print("Predicted no rain:", int((~predictions).sum()))
    print("Output:", output_path.resolve())


if __name__ == "__main__":
    main()
