import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    accuracy_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


# ==================================================
# Project configuration
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent

DEFAULT_DATA_PATH = (
    PROJECT_DIR / "data" / "raw" / "weatherAUS.csv"
)

MODEL_DIR = PROJECT_DIR / "models"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

TRAIN_CUTOFF = pd.Timestamp("2014-08-29")
VALIDATION_CUTOFF = pd.Timestamp("2016-01-26")

PURGE_DATES = [
    TRAIN_CUTOFF,
    VALIDATION_CUTOFF,
]

DECISION_THRESHOLD = 0.23


# ==================================================
# Feature definitions
# ==================================================

LAG_MAPPING = {
    "MaxTemp": "MaxTemp_D_minus_1",
    "Sunshine": "Sunshine_D_minus_1",
    "WindGustDir": "WindGustDir_D_minus_1",
    "WindGustSpeed": "WindGustSpeed_D_minus_1",
    "Temp3pm": "Temp3pm_D_minus_1",
    "Humidity3pm": "Humidity3pm_D_minus_1",
    "Pressure3pm": "Pressure3pm_D_minus_1",
    "Cloud3pm": "Cloud3pm_D_minus_1",
    "WindDir3pm": "WindDir3pm_D_minus_1",
    "WindSpeed3pm": "WindSpeed3pm_D_minus_1",
}

NUMERIC_FEATURES = [
    "MinTemp",
    "Rainfall",
    "Evaporation",
    "Humidity9am",
    "Pressure9am",
    "Cloud9am",
    "WindSpeed9am",
    "Temp9am",

    "MaxTemp_D_minus_1",
    "Sunshine_D_minus_1",
    "WindGustSpeed_D_minus_1",
    "Temp3pm_D_minus_1",
    "Humidity3pm_D_minus_1",
    "Pressure3pm_D_minus_1",
    "Cloud3pm_D_minus_1",
    "WindSpeed3pm_D_minus_1",

    "Cloud9am_SkyObscured",
    "Cloud3pm_D_minus_1_SkyObscured",
]

CATEGORICAL_FEATURES = [
    "Location",
    "WindDir9am",
    "WindGustDir_D_minus_1",
    "WindDir3pm_D_minus_1",
]

CANDIDATE_FEATURES = (
    NUMERIC_FEATURES + CATEGORICAL_FEATURES
)

CLOUD_COLUMNS = [
    "Cloud9am",
    "Cloud3pm_D_minus_1",
]


# ==================================================
# Data loading and validation
# ==================================================

def load_data(data_path):
    if not data_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}"
        )

    df = pd.read_csv(data_path)

    required_columns = [
        "Date",
        "Location",
        "RainTomorrow",
        *LAG_MAPPING.keys(),
        *NUMERIC_FEATURES[:8],
        "WindDir9am",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {missing_columns}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="raise"
    )

    unknown_targets = (
        set(df["RainTomorrow"].dropna().unique())
        - {"No", "Yes"}
    )

    if unknown_targets:
        raise ValueError(
            f"Unexpected target labels: {unknown_targets}"
        )

    if df.duplicated(["Location", "Date"]).any():
        raise ValueError(
            "Duplicate Location-Date observations found."
        )

    return df


# ==================================================
# Temporal feature engineering and splitting
# ==================================================

def build_temporal_splits(df):

    # Sort the COMPLETE original dataset first.
    # Do not remove missing target rows before lag creation.
    model_df = df.sort_values(
        ["Location", "Date"]
    ).copy()

    grouped = model_df.groupby(
        "Location",
        sort=False
    )

    model_df["Previous_Date"] = (
        grouped["Date"].shift(1)
    )

    has_consecutive_previous_day = (
        model_df["Previous_Date"]
        == model_df["Date"] - pd.Timedelta(days=1)
    )

    # Create all previous-day features.
    for source_col, lag_col in LAG_MAPPING.items():

        model_df[lag_col] = (
            grouped[source_col].shift(1)
        )

        # Do not use observations with a missing
        # calendar day between the two records.
        model_df.loc[
            ~has_consecutive_previous_day,
            lag_col
        ] = np.nan

    # Assign original chronological splits.
    model_df["split"] = "test"

    model_df.loc[
        model_df["Date"] <= TRAIN_CUTOFF,
        "split"
    ] = "train"

    model_df.loc[
        (model_df["Date"] > TRAIN_CUTOFF)
        & (model_df["Date"] <= VALIDATION_CUTOFF),
        "split"
    ] = "validation"

    # Purge the final date of Train and Validation
    # from supervised samples, but retain them as
    # historical context for lag feature creation.
    model_df["model_split"] = model_df["split"]

    model_df.loc[
        model_df["Date"].isin(PURGE_DATES),
        "model_split"
    ] = "purged"

    # Convert target only after generating lag features.
    model_df["RainTomorrow_Binary"] = (
        model_df["RainTomorrow"].map({
            "No": 0,
            "Yes": 1,
        })
    )

    # Remove only samples with unknown targets.
    model_data = model_df.loc[
        model_df["RainTomorrow_Binary"].notna()
    ].copy()

    train_df = model_data.loc[
        model_data["model_split"] == "train"
    ].copy()

    val_df = model_data.loc[
        model_data["model_split"] == "validation"
    ].copy()

    test_df = model_data.loc[
        model_data["model_split"] == "test"
    ].copy()

    purged_df = model_data.loc[
        model_data["model_split"] == "purged"
    ].copy()

    return train_df, val_df, test_df, purged_df


# ==================================================
# Cloud code 9 handling
# ==================================================

def add_cloud_indicators(df):

    df = df.copy()

    for col in CLOUD_COLUMNS:

        values = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        flag_col = f"{col}_SkyObscured"

        df[flag_col] = (
            values.eq(9).astype("int8")
        )

        df[col] = values.mask(
            values.eq(9),
            np.nan
        )

    return df


# ==================================================
# Preprocessing
# ==================================================

def build_preprocessor():

    numeric_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Missing",
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                categorical_transformer,
                CATEGORICAL_FEATURES,
            ),
        ]
    )


# ==================================================
# Metrics
# ==================================================

def calculate_metrics(y_true, probabilities):

    predictions = (
        probabilities >= DECISION_THRESHOLD
    ).astype("int8")

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
    }


# ==================================================
# Model training and artifact saving
# ==================================================

def train_model(data_path):

    print("Loading dataset...")
    df = load_data(data_path)

    print("Original dataset shape:", df.shape)

    print("\nBuilding temporal features and splits...")

    train_df, val_df, test_df, purged_df = (
        build_temporal_splits(df)
    )

    split_datasets = {
        "Train": train_df,
        "Validation": val_df,
        "Test": test_df,
        "Purged": purged_df,
    }

    for name, split_df in split_datasets.items():

        print(f"\n{name}")
        print("-" * 35)
        print("Records:", len(split_df))

        if not split_df.empty:
            print(
                "Date range:",
                split_df["Date"].min(),
                "to",
                split_df["Date"].max(),
            )

            print(
                "Locations:",
                split_df["Location"].nunique(),
            )

    # Prepare cloud flags separately for each split.
    train_df = add_cloud_indicators(train_df)
    val_df = add_cloud_indicators(val_df)
    test_df = add_cloud_indicators(test_df)

    # Prepare X and y.
    X_train = train_df[CANDIDATE_FEATURES].copy()
    X_val = val_df[CANDIDATE_FEATURES].copy()
    X_test = test_df[CANDIDATE_FEATURES].copy()

    y_train = train_df[
        "RainTomorrow_Binary"
    ].astype("int8")

    y_val = val_df[
        "RainTomorrow_Binary"
    ].astype("int8")

    y_test = test_df[
        "RainTomorrow_Binary"
    ].astype("int8")

    print("\nFeature counts:")
    print("Numeric:", len(NUMERIC_FEATURES))
    print("Categorical:", len(CATEGORICAL_FEATURES))
    print("Total:", len(CANDIDATE_FEATURES))

    print("\nTarget distribution:")
    print(
        "Train:",
        (y_train.mean() * 100).round(2),
        "% Yes"
    )
    print(
        "Validation:",
        (y_val.mean() * 100).round(2),
        "% Yes"
    )
    print(
        "Test:",
        (y_test.mean() * 100).round(2),
        "% Yes"
    )

    # Fit preprocessing on Train only.
    print("\nFitting preprocessing pipeline...")

    preprocessor = build_preprocessor()

    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    X_val_processed = preprocessor.transform(
        X_val
    )

    print(
        "Processed Train shape:",
        X_train_processed.shape
    )

    print(
        "Processed Validation shape:",
        X_val_processed.shape
    )

    # Train selected XGBoost model.
    print("\nTraining XGBoost...")

    model = XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.05,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        scale_pos_weight=1,
        early_stopping_rounds=30,
        n_jobs=-1,
        random_state=42,
    )

    model.fit(
        X_train_processed,
        y_train,
        eval_set=[
            (X_val_processed, y_val)
        ],
        verbose=False,
    )

    print("Best iteration:", model.best_iteration)
    print("Best validation PR-AUC:", model.best_score)

    # Evaluate Train and Validation using the fixed threshold.
    train_probabilities = model.predict_proba(
        X_train_processed
    )[:, 1]

    val_probabilities = model.predict_proba(
        X_val_processed
    )[:, 1]

    train_metrics = calculate_metrics(
        y_train,
        train_probabilities
    )

    val_metrics = calculate_metrics(
        y_val,
        val_probabilities
    )

    print("\nTrain metrics:")
    for key, value in train_metrics.items():
        print(f"{key}: {value:.4f}")

    print("\nValidation metrics:")
    for key, value in val_metrics.items():
        print(f"{key}: {value:.4f}")

    # Save artifacts.
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    bundle = {
        "model": model,
        "preprocessor": preprocessor,
        "threshold": DECISION_THRESHOLD,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "candidate_features": CANDIDATE_FEATURES,
        "target_mapping": {
            "No": 0,
            "Yes": 1,
        },
    }

    joblib.dump(
        bundle,
        MODEL_DIR / "model.bin",
        compress=3,
    )

    model.save_model(
        MODEL_DIR / "model.ubj"
    )

    joblib.dump(
        preprocessor,
        MODEL_DIR / "preprocessor.joblib",
        compress=3,
    )

    # Export Test data for the separate test.py script.
    test_export = X_test.copy().reset_index(drop=True)

    test_export["RainTomorrow_Binary"] = (
        y_test.reset_index(drop=True)
    )

    test_export.to_csv(
        PROCESSED_DIR / "test.csv",
        index=False,
    )

    metadata = {
        "project": "Rain Tomorrow Prediction - Australia",
        "model": "XGBoost",
        "decision_threshold": DECISION_THRESHOLD,
        "best_iteration": int(model.best_iteration),
        "best_validation_pr_auc": float(model.best_score),

        "model_parameters": {
            "n_estimators": 1000,
            "max_depth": 6,
            "learning_rate": 0.05,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "reg_alpha": 0,
            "scale_pos_weight": 1,
        },

        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "candidate_features": CANDIDATE_FEATURES,

        "cloud_code_9_policy": (
            "Sky obscured indicator retained; "
            "original cloud value treated as missing."
        ),

        "target_mapping": {
            "No": 0,
            "Yes": 1,
        },

        "temporal_split": {
            "train_end_before_purge": str(TRAIN_CUTOFF.date()),
            "validation_end_before_purge": str(VALIDATION_CUTOFF.date()),
            "test_start": "2016-01-27",
            "purged_dates": [
                str(date.date())
                for date in PURGE_DATES
            ],
        },

        "dataset_sizes": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
            "purged": len(purged_df),
        },

        "train_metrics": train_metrics,
        "validation_metrics": val_metrics,

        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }

    with open(
        MODEL_DIR / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nModel artifacts saved:")
    for filename in [
        "model.bin",
        "model.ubj",
        "preprocessor.joblib",
        "metadata.json",
    ]:
        path = MODEL_DIR / filename
        print(f"{filename}: {path.stat().st_size:,} bytes")

    print(
        "\nTest data saved:",
        PROCESSED_DIR / "test.csv"
    )

    print(
        "\nTraining completed. "
        "Run export_onnx.py to regenerate the ONNX model."
    )


def main():

    parser = argparse.ArgumentParser(
        description="Train the Rain Tomorrow XGBoost model."
    )

    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA_PATH),
        help="Path to the original WeatherAUS CSV.",
    )

    args = parser.parse_args()

    train_model(
        Path(args.data)
    )


if __name__ == "__main__":
    main()
