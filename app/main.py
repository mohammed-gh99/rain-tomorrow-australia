from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from predict import prepare_features, sparse_to_dense_nan


# ==========================================
# Project paths
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

BUNDLE_PATH = MODEL_DIR / "model.bin"
ONNX_PATH = MODEL_DIR / "model.onnx"


# ==========================================
# Load model artifacts
# ==========================================

if not BUNDLE_PATH.exists():
    raise FileNotFoundError(
        f"Model bundle not found: {BUNDLE_PATH}"
    )

if not ONNX_PATH.exists():
    raise FileNotFoundError(
        f"ONNX model not found: {ONNX_PATH}"
    )

bundle = joblib.load(BUNDLE_PATH)

preprocessor = bundle["preprocessor"]
threshold = float(bundle["threshold"])

session = ort.InferenceSession(
    str(ONNX_PATH),
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

output_names = [
    output.name
    for output in session.get_outputs()
]

probability_output_name = "probabilities"

if probability_output_name not in output_names:
    raise RuntimeError(
        "ONNX probabilities output not found."
    )


# ==========================================
# FastAPI application
# ==========================================

app = FastAPI(
    title="Rain Tomorrow Prediction API",
    description=(
        "Predict whether it will rain tomorrow in Australia "
        "using a trained XGBoost model with ONNX Runtime."
    ),
    version="1.0.0",
)


# ==========================================
# Request and response schemas
# ==========================================

class WeatherFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Measurements available on day D

    MinTemp: float | None = Field(
        description="Minimum temperature on day D."
    )

    Rainfall: float | None = Field(
        description="Rainfall measured up to the observation time on day D."
    )

    Evaporation: float | None = Field(
        description="Evaporation measurement on day D."
    )

    Humidity9am: float | None = Field(
        description="Humidity at 9 AM on day D."
    )

    Pressure9am: float | None = Field(
        description="Atmospheric pressure at 9 AM on day D."
    )

    Cloud9am: float | None = Field(
        description="Cloud observation at 9 AM on day D. Value 9 means sky obscured."
    )

    WindSpeed9am: float | None = Field(
        description="Wind speed at 9 AM on day D."
    )

    Temp9am: float | None = Field(
        description="Temperature at 9 AM on day D."
    )

    # Measurements carried from day D-1

    MaxTemp_D_minus_1: float | None = Field(
        description="Maximum temperature from the previous day."
    )

    Sunshine_D_minus_1: float | None = Field(
        description="Sunshine measurement from the previous day."
    )

    WindGustSpeed_D_minus_1: float | None = Field(
        description="Maximum wind gust speed from the previous day."
    )

    Temp3pm_D_minus_1: float | None = Field(
        description="Temperature at 3 PM on the previous day."
    )

    Humidity3pm_D_minus_1: float | None = Field(
        description="Humidity at 3 PM on the previous day."
    )

    Pressure3pm_D_minus_1: float | None = Field(
        description="Atmospheric pressure at 3 PM on the previous day."
    )

    Cloud3pm_D_minus_1: float | None = Field(
        description="Cloud observation at 3 PM on the previous day. Value 9 means sky obscured."
    )

    WindSpeed3pm_D_minus_1: float | None = Field(
        description="Wind speed at 3 PM on the previous day."
    )

    # Categorical features

    Location: str | None = Field(
        description="Weather station location."
    )

    WindDir9am: str | None = Field(
        description="Wind direction at 9 AM on day D."
    )

    WindGustDir_D_minus_1: str | None = Field(
        description="Wind gust direction on the previous day."
    )

    WindDir3pm_D_minus_1: str | None = Field(
        description="Wind direction at 3 PM on the previous day."
    )


class PredictionResponse(BaseModel):
    rain_probability: float
    predicted_rain: str
    decision_threshold: float
    model: str
    backend: str


# ==========================================
# Health endpoint
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model": "XGBoost",
        "backend": "ONNX Runtime",
        "decision_threshold": threshold,
    }


# ==========================================
# Prediction endpoint
# ==========================================

@app.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(weather: WeatherFeatures):

    try:
        # Convert request to DataFrame.
        input_df = pd.DataFrame([
            weather.model_dump()
        ])

        # Apply the exact feature preparation logic.
        X = prepare_features(
            input_df,
            bundle
        )

        # Apply fitted preprocessing.
        X_processed = preprocessor.transform(X)

        # Preserve missing sparse values as NaN.
        X_dense = sparse_to_dense_nan(
            X_processed
        )

        # ONNX inference.
        outputs = session.run(
            [probability_output_name],
            {
                input_name: X_dense
            }
        )

        probabilities = np.asarray(
            outputs[0]
        )

        rain_probability = float(
            probabilities[0, 1]
        )

        predicted_rain = (
            "Yes"
            if rain_probability >= threshold
            else "No"
        )

        return PredictionResponse(
            rain_probability=rain_probability,
            predicted_rain=predicted_rain,
            decision_threshold=threshold,
            model="XGBoost",
            backend="ONNX Runtime",
        )

    except Exception as exc:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}"
        ) from exc
