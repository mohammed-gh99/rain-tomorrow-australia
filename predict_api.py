"""Call the deployed Rain Tomorrow API with a prepared JSON request."""

from __future__ import annotations

import json
import os
from pathlib import Path

import httpx

DEFAULT_API_URL = (
    "https://ra-1997201fde41446ea80e1516c2a40666.ecs.eu-north-1.on.aws/predict"
)
API_URL = os.getenv("RAIN_TOMORROW_API_URL", DEFAULT_API_URL)
REQUEST_PATH = Path("examples/sample_request.json")


def main() -> None:
    if not REQUEST_PATH.is_file():
        raise FileNotFoundError(
            f"Sample request not found: {REQUEST_PATH}. "
            "Run this script from the project root."
        )

    with REQUEST_PATH.open("r", encoding="utf-8") as file:
        weather_request = json.load(file)

    try:
        response = httpx.post(API_URL, json=weather_request, timeout=30.0)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise SystemExit(
            f"API returned HTTP {exc.response.status_code}: {exc.response.text}"
        ) from exc
    except httpx.RequestError as exc:
        raise SystemExit(f"Could not reach the prediction API: {exc}") from exc

    result = response.json()

    print("Response:", result)
    print(f"Rain probability: {result['rain_probability']:.2%}")
    print(f"Decision threshold: {result['decision_threshold']:.0%}")
    print(f"Model: {result['model']}")
    print(f"Backend: {result['backend']}")

    if result["predicted_rain"] == "Yes":
        print("Rain is predicted for tomorrow.")
    else:
        print("No rain is predicted for tomorrow.")


if __name__ == "__main__":
    main()
