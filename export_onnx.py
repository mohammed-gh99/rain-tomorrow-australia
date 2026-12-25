from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import onnxmltools
import xgboost as xgb

from onnxmltools.convert.common.data_types import FloatTensorType


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"

BUNDLE_PATH = MODEL_DIR / "model.bin"
ONNX_PATH = MODEL_DIR / "model.onnx"

TARGET_OPSET = 15


def main():

    if not BUNDLE_PATH.exists():
        raise FileNotFoundError(
            f"Model bundle not found: {BUNDLE_PATH}"
        )

    # Load the trained model bundle
    bundle = joblib.load(BUNDLE_PATH)

    model = bundle["model"]
    threshold = float(bundle["threshold"])

    best_iteration = model.best_iteration
    n_estimators = best_iteration + 1
    n_features = model.n_features_in_

    print("Model loaded successfully.")
    print("Best iteration:", best_iteration)
    print("Trees selected:", n_estimators)
    print("Input features:", n_features)
    print("Decision threshold:", threshold)

    # Keep only the trees selected by Early Stopping
    booster = model.get_booster()
    best_booster = booster[:n_estimators]

    # Convert XGBoost to ONNX
    onnx_model = onnxmltools.convert_xgboost(
        best_booster,
        initial_types=[
            (
                "float_input",
                FloatTensorType([None, n_features])
            )
        ],
        target_opset=TARGET_OPSET,
    )

    # Validate ONNX model
    onnx.checker.check_model(onnx_model)

    # Save ONNX
    onnx.save_model(
        onnx_model,
        str(ONNX_PATH)
    )

    print("\nONNX saved:", ONNX_PATH)

    # Load with ONNX Runtime
    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    # Generate a deterministic validation sample
    rng = np.random.default_rng(42)

    sample = rng.normal(
        size=(128, n_features)
    ).astype(np.float32)

    # Simulate missing values
    missing_mask = rng.random(sample.shape) < 0.35
    sample[missing_mask] = np.nan

    # Original XGBoost probabilities
    reference_probabilities = best_booster.predict(
        xgb.DMatrix(sample, missing=np.nan)
    )

    # ONNX probabilities
    outputs = session.run(
        None,
        {input_name: sample}
    )

    onnx_probabilities = np.asarray(
        outputs[1]
    )[:, 1]

    max_difference = np.max(
        np.abs(
            reference_probabilities - onnx_probabilities
        )
    )

    mean_difference = np.mean(
        np.abs(
            reference_probabilities - onnx_probabilities
        )
    )

    matches = np.allclose(
        reference_probabilities,
        onnx_probabilities,
        rtol=1e-5,
        atol=1e-6
    )

    print("\nConversion Verification")
    print("----------------------")
    print("Mean difference:", mean_difference)
    print("Maximum difference:", max_difference)
    print("Predictions match:", matches)

    if not matches:
        raise RuntimeError(
            "ONNX predictions do not match XGBoost."
        )

    print("\nONNX export completed successfully.")
    print("File size:", f"{ONNX_PATH.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
