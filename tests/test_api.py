import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app.main as api


PROJECT_DIR = Path(__file__).resolve().parents[1]
SAMPLE_REQUEST_PATH = PROJECT_DIR / "examples" / "sample_request.json"


@pytest.fixture
def client():
    with TestClient(api.app) as test_client:
        yield test_client


@pytest.fixture
def sample_payload():
    with SAMPLE_REQUEST_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "healthy"
    assert body["model"] == "XGBoost"
    assert body["backend"] == "ONNX Runtime"
    assert body["decision_threshold"] == pytest.approx(0.23)


def test_valid_sample_request(client, sample_payload):
    response = client.post("/predict", json=sample_payload)

    assert response.status_code == 200

    body = response.json()

    assert 0 <= body["rain_probability"] <= 1
    assert body["predicted_rain"] in {"Yes", "No"}
    assert body["decision_threshold"] == pytest.approx(0.23)
    assert body["model"] == "XGBoost"
    assert body["backend"] == "ONNX Runtime"


def test_omitted_fields_are_allowed_when_minimum_is_met(
    client,
    sample_payload,
):
    # The first nine values are numeric, non-null fields.
    keys = list(sample_payload)[:9]
    payload = {
        key: sample_payload[key]
        for key in keys
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200


def test_null_wind_directions_are_allowed(client, sample_payload):
    payload = sample_payload.copy()

    payload["WindDir9am"] = None
    payload["WindGustDir_D_minus_1"] = None
    payload["WindDir3pm_D_minus_1"] = None

    response = client.post("/predict", json=payload)

    assert response.status_code == 200


def test_cloud_code_9_is_allowed(client, sample_payload):
    payload = sample_payload.copy()

    payload["Cloud9am"] = 9
    payload["Cloud3pm_D_minus_1"] = 9

    response = client.post("/predict", json=payload)

    assert response.status_code == 200


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Humidity9am", 5000),
        ("Rainfall", -0.1),
        ("Evaporation", -0.1),
        ("Cloud9am", 10),
        ("WindSpeed9am", 251),
        ("Pressure9am", 2000),
    ],
)
def test_invalid_numeric_values_are_rejected(
    client,
    sample_payload,
    field,
    value,
):
    payload = sample_payload.copy()
    payload[field] = value

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("Location", "Cairo"),
        ("WindDir9am", "NORTH"),
        ("WindGustDir_D_minus_1", "Missing"),
        ("WindDir3pm_D_minus_1", "EAST"),
    ],
)
def test_unsupported_categories_are_rejected(
    client,
    sample_payload,
    field,
    value,
):
    payload = sample_payload.copy()
    payload[field] = value

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_fewer_than_nine_available_fields_are_rejected(
    client,
    sample_payload,
):
    payload = {
        key: None
        for key in sample_payload
    }

    for key in list(sample_payload)[:8]:
        payload[key] = sample_payload[key]

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert "At least 9" in response.text


def test_unknown_fields_are_rejected(client, sample_payload):
    payload = sample_payload.copy()
    payload["City"] = "Cairo"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_internal_errors_do_not_leak_exception_details(
    client,
    sample_payload,
    monkeypatch,
):
    def raise_internal_error(*args, **kwargs):
        raise RuntimeError("sensitive internal information")

    monkeypatch.setattr(
        api,
        "prepare_features",
        raise_internal_error,
    )

    response = client.post("/predict", json=sample_payload)

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Prediction failed due to an internal server error."
    )
    assert "sensitive internal information" not in response.text


def _assert_onnx_matches_xgboost(client, payload):
    import pandas as pd

    response = client.post("/predict", json=payload)
    assert response.status_code == 200

    # Run the same preprocessing and XGBoost model
    # used by the saved model bundle.
    input_df = pd.DataFrame([payload])

    features = api.prepare_features(
        input_df,
        api.bundle,
    )

    processed = api.preprocessor.transform(features)

    expected_probability = float(
        api.bundle["model"].predict_proba(processed)[0, 1]
    )

    actual_probability = response.json()["rain_probability"]

    assert actual_probability == pytest.approx(
        expected_probability,
        abs=1e-5,
    )


def test_onnx_matches_xgboost_for_sample_request(
    client,
    sample_payload,
):
    _assert_onnx_matches_xgboost(
        client,
        sample_payload,
    )


def test_onnx_matches_xgboost_with_missing_values(
    client,
    sample_payload,
):
    payload = sample_payload.copy()

    payload["WindDir9am"] = None
    payload["WindGustDir_D_minus_1"] = None
    payload["WindDir3pm_D_minus_1"] = None
    payload["Evaporation"] = None
    payload["Sunshine_D_minus_1"] = None

    _assert_onnx_matches_xgboost(
        client,
        payload,
    )


def test_onnx_matches_xgboost_with_sky_obscured_values(
    client,
    sample_payload,
):
    payload = sample_payload.copy()

    payload["Cloud9am"] = 9
    payload["Cloud3pm_D_minus_1"] = 9

    _assert_onnx_matches_xgboost(
        client,
        payload,
    )
