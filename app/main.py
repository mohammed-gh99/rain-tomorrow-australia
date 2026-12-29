import logging
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from predict import prepare_features, sparse_to_dense_nan


logger = logging.getLogger(__name__)

# ==========================================
# Project paths
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

BUNDLE_PATH = MODEL_DIR / "model.bin"
ONNX_PATH = MODEL_DIR / "model.onnx"


# ==========================================
# Supported categorical values
# ==========================================

AUSTRALIAN_LOCATIONS = frozenset({
    "Adelaide",
    "Albany",
    "Albury",
    "AliceSprings",
    "BadgerysCreek",
    "Ballarat",
    "Bendigo",
    "Brisbane",
    "Cairns",
    "Canberra",
    "Cobar",
    "CoffsHarbour",
    "Dartmoor",
    "Darwin",
    "GoldCoast",
    "Hobart",
    "Katherine",
    "Launceston",
    "Melbourne",
    "MelbourneAirport",
    "Mildura",
    "Moree",
    "MountGambier",
    "MountGinini",
    "Newcastle",
    "Nhil",
    "NorahHead",
    "NorfolkIsland",
    "Nuriootpa",
    "PearceRAAF",
    "Penrith",
    "Perth",
    "PerthAirport",
    "Portland",
    "Richmond",
    "Sale",
    "SalmonGums",
    "Sydney",
    "SydneyAirport",
    "Townsville",
    "Tuggeranong",
    "Uluru",
    "WaggaWagga",
    "Walpole",
    "Watsonia",
    "Williamtown",
    "Witchcliffe",
    "Wollongong",
    "Woomera",
})

WIND_DIRECTIONS = frozenset({
    "N",
    "NNE",
    "NE",
    "ENE",
    "E",
    "ESE",
    "SE",
    "SSE",
    "S",
    "SSW",
    "SW",
    "WSW",
    "W",
    "WNW",
    "NW",
    "NNW",
})

MIN_AVAILABLE_FIELDS = 9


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
    providers=["CPUExecutionProvider"],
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
        default=None,
        ge=-20,
        le=60,
        allow_inf_nan=False,
        description="Minimum temperature on day D in degrees Celsius.",
    )

    Rainfall: float | None = Field(
        default=None,
        ge=0,
        le=500,
        allow_inf_nan=False,
        description="Rainfall measured up to the observation time on day D, in mm.",
    )

    Evaporation: float | None = Field(
        default=None,
        ge=0,
        le=100,
        allow_inf_nan=False,
        description="Evaporation measurement on day D, in mm.",
    )

    Humidity9am: float | None = Field(
        default=None,
        ge=0,
        le=100,
        allow_inf_nan=False,
        description="Relative humidity at 9 AM on day D, as a percentage.",
    )

    Pressure9am: float | None = Field(
        default=None,
        ge=850,
        le=1100,
        allow_inf_nan=False,
        description="Atmospheric pressure at 9 AM on day D, in hPa.",
    )

    Cloud9am: float | None = Field(
        default=None,
        ge=0,
        le=9,
        allow_inf_nan=False,
        description=(
            "Cloud observation at 9 AM on day D. "
            "Value 9 means sky obscured."
        ),
    )

    WindSpeed9am: float | None = Field(
        default=None,
        ge=0,
        le=250,
        allow_inf_nan=False,
        description="Wind speed at 9 AM on day D, in km/h.",
    )

    Temp9am: float | None = Field(
        default=None,
        ge=-20,
        le=60,
        allow_inf_nan=False,
        description="Temperature at 9 AM on day D, in degrees Celsius.",
    )

    # Measurements carried from day D-1

    MaxTemp_D_minus_1: float | None = Field(
        default=None,
        ge=-20,
        le=60,
        allow_inf_nan=False,
        description="Maximum temperature from the previous day, in degrees Celsius.",
    )

    Sunshine_D_minus_1: float | None = Field(
        default=None,
        ge=0,
        le=24,
        allow_inf_nan=False,
        description="Sunshine duration from the previous day, in hours.",
    )

    WindGustSpeed_D_minus_1: float | None = Field(
        default=None,
        ge=0,
        le=250,
        allow_inf_nan=False,
        description="Maximum wind gust speed from the previous day, in km/h.",
    )

    Temp3pm_D_minus_1: float | None = Field(
        default=None,
        ge=-20,
        le=60,
        allow_inf_nan=False,
        description="Temperature at 3 PM on the previous day, in degrees Celsius.",
    )

    Humidity3pm_D_minus_1: float | None = Field(
        default=None,
        ge=0,
        le=100,
        allow_inf_nan=False,
        description="Relative humidity at 3 PM on the previous day, as a percentage.",
    )

    Pressure3pm_D_minus_1: float | None = Field(
        default=None,
        ge=850,
        le=1100,
        allow_inf_nan=False,
        description="Atmospheric pressure at 3 PM on the previous day, in hPa.",
    )

    Cloud3pm_D_minus_1: float | None = Field(
        default=None,
        ge=0,
        le=9,
        allow_inf_nan=False,
        description=(
            "Cloud observation at 3 PM on the previous day. "
            "Value 9 means sky obscured."
        ),
    )

    WindSpeed3pm_D_minus_1: float | None = Field(
        default=None,
        ge=0,
        le=250,
        allow_inf_nan=False,
        description="Wind speed at 3 PM on the previous day, in km/h.",
    )

    # Categorical features

    Location: str | None = Field(
        default=None,
        description="Australian weather station location.",
    )

    WindDir9am: str | None = Field(
        default=None,
        description="Wind direction at 9 AM on day D.",
    )

    WindGustDir_D_minus_1: str | None = Field(
        default=None,
        description="Wind gust direction on the previous day.",
    )

    WindDir3pm_D_minus_1: str | None = Field(
        default=None,
        description="Wind direction at 3 PM on the previous day.",
    )

    @field_validator("Location")
    @classmethod
    def validate_location(cls, value: str | None) -> str | None:
        if value is not None and value not in AUSTRALIAN_LOCATIONS:
            raise ValueError(
                "Location must be one of the supported Australian weather stations."
            )
        return value

    @field_validator(
        "WindDir9am",
        "WindGustDir_D_minus_1",
        "WindDir3pm_D_minus_1",
    )
    @classmethod
    def validate_wind_direction(cls, value: str | None) -> str | None:
        if value is not None and value not in WIND_DIRECTIONS:
            raise ValueError(
                "Wind direction must be one of the supported compass directions."
            )
        return value

    @model_validator(mode="after")
    def validate_minimum_available_fields(self):
        available_fields = sum(
            value is not None
            for value in self.model_dump().values()
        )

        if available_fields < MIN_AVAILABLE_FIELDS:
            raise ValueError(
                f"At least {MIN_AVAILABLE_FIELDS} of the 20 input fields "
                "must contain non-null values."
            )

        return self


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
    response_model=PredictionResponse,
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
            bundle,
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
            },
        )

        probabilities = np.asarray(outputs[0])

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

    except Exception:
        logger.exception("Rain prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal server error.",
        ) from None
