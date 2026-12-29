import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import average_precision_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from train import (
    DEFAULT_DATA_PATH,
    CANDIDATE_FEATURES,
    CLOUD_COLUMNS,
    add_cloud_indicators,
    build_temporal_splits,
    load_data,
)


MODEL_PATH = PROJECT_ROOT / "models" / "model.bin"

CLOUD_FLAG_PAIRS = {
    "Cloud9am": "Cloud9am_SkyObscured",
    "Cloud3pm_D_minus_1": "Cloud3pm_D_minus_1_SkyObscured",
}

RANDOM_STATE = 42


# ==================================================
# Utility functions
# ==================================================

def save_figure(fig, output_path):
    fig.tight_layout()
    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def get_permutation_groups(candidate_features):
    """
    Keep each cloud observation together with
    its corresponding sky-obscured indicator.
    """
    groups = []

    for feature in candidate_features:

        if feature in CLOUD_FLAG_PAIRS.values():
            continue

        columns = [feature]

        if feature in CLOUD_FLAG_PAIRS:
            columns.append(CLOUD_FLAG_PAIRS[feature])

        groups.append({
            "feature": feature,
            "columns": columns,
        })

    return groups


# ==================================================
# Missing-value analysis
# ==================================================

def create_missingness_report(
    original_df,
    prepared_df,
    candidate_features,
):
    rows = []

    for feature in candidate_features:

        original_missing = 0
        sky_obscured = 0

        if feature in original_df.columns:

            original_missing = int(
                original_df[feature].isna().sum()
            )

            if feature in CLOUD_COLUMNS:
                sky_obscured = int(
                    original_df[feature].eq(9).sum()
                )

        effective_missing = int(
            prepared_df[feature].isna().sum()
        )

        rows.append({
            "feature": feature,
            "original_missing_count": original_missing,
            "sky_obscured_count": sky_obscured,
            "missing_after_cloud_policy": effective_missing,
            "missing_percentage_after_policy": (
                effective_missing / len(prepared_df) * 100
                if len(prepared_df)
                else 0
            ),
        })

    return (
        pd.DataFrame(rows)
        .sort_values(
            "missing_percentage_after_policy",
            ascending=False,
        )
        .reset_index(drop=True)
    )


# ==================================================
# Exploratory data analysis
# ==================================================

def analyze_target_distribution(train_df, output_dir):

    target_counts = (
        train_df["RainTomorrow_Binary"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    report = pd.DataFrame({
        "target": ["No", "Yes"],
        "count": target_counts.to_numpy(),
        "percentage": (
            target_counts.to_numpy()
            / len(train_df)
            * 100
        ),
    })

    report.to_csv(
        output_dir / "target_distribution_train.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.bar(
        report["target"],
        report["count"],
    )

    ax.set_title("Rain Tomorrow Target Distribution - Train")
    ax.set_xlabel("Rain Tomorrow")
    ax.set_ylabel("Number of observations")

    save_figure(
        fig,
        output_dir / "target_distribution_train.png",
    )


def analyze_rain_rate_by_year(train_df, output_dir):

    report = (
        train_df.assign(
            year=train_df["Date"].dt.year
        )
        .groupby("year")
        .agg(
            total_records=("RainTomorrow_Binary", "size"),
            rainy_observations=("RainTomorrow_Binary", "sum"),
            rain_rate=("RainTomorrow_Binary", "mean"),
        )
        .reset_index()
    )

    report["rain_rate_percentage"] = (
        report["rain_rate"] * 100
    )

    report.to_csv(
        output_dir / "rain_rate_by_year_train.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        report["year"],
        report["rain_rate_percentage"],
        marker="o",
    )

    ax.set_title("Rain Tomorrow Rate by Year - Train")
    ax.set_xlabel("Year")
    ax.set_ylabel("Rain rate (%)")
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        output_dir / "rain_rate_by_year_train.png",
    )


def analyze_rain_rate_by_month(train_df, output_dir):

    report = (
        train_df.assign(
            month=train_df["Date"].dt.month
        )
        .groupby("month")
        .agg(
            total_records=("RainTomorrow_Binary", "size"),
            rainy_observations=("RainTomorrow_Binary", "sum"),
            rain_rate=("RainTomorrow_Binary", "mean"),
        )
        .reset_index()
    )

    report["rain_rate_percentage"] = (
        report["rain_rate"] * 100
    )

    report.to_csv(
        output_dir / "rain_rate_by_month_train.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        report["month"],
        report["rain_rate_percentage"],
        marker="o",
    )

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels([
        "Jan", "Feb", "Mar", "Apr",
        "May", "Jun", "Jul", "Aug",
        "Sep", "Oct", "Nov", "Dec",
    ])

    ax.set_title("Rain Tomorrow Rate by Month - Train")
    ax.set_xlabel("Month")
    ax.set_ylabel("Rain rate (%)")
    ax.grid(alpha=0.3)

    save_figure(
        fig,
        output_dir / "rain_rate_by_month_train.png",
    )


def analyze_rain_rate_by_location(train_df, output_dir):

    report = (
        train_df.groupby("Location")
        .agg(
            total_records=("RainTomorrow_Binary", "size"),
            rainy_observations=("RainTomorrow_Binary", "sum"),
            rain_rate=("RainTomorrow_Binary", "mean"),
        )
        .reset_index()
    )

    report["rain_rate_percentage"] = (
        report["rain_rate"] * 100
    )

    report = report.sort_values(
        "rain_rate_percentage",
        ascending=True,
    )

    report.to_csv(
        output_dir / "rain_rate_by_location_train.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(10, 13))

    ax.barh(
        report["Location"],
        report["rain_rate_percentage"],
    )

    ax.set_title("Rain Tomorrow Rate by Location - Train")
    ax.set_xlabel("Rain rate (%)")
    ax.set_ylabel("Weather station")

    save_figure(
        fig,
        output_dir / "rain_rate_by_location_train.png",
    )


def analyze_rainfall_distribution(train_df, output_dir):

    rainfall = (
        pd.to_numeric(
            train_df["Rainfall"],
            errors="coerce",
        )
        .dropna()
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        np.log1p(rainfall),
        bins=50,
    )

    ax.set_title(
        "Rainfall Distribution on Observation Day - Train"
    )
    ax.set_xlabel("log(1 + Rainfall in mm)")
    ax.set_ylabel("Number of observations")

    save_figure(
        fig,
        output_dir / "rainfall_distribution_train.png",
    )


def plot_missingness(report, output_dir):

    plot_data = report.sort_values(
        "missing_percentage_after_policy",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        plot_data["feature"],
        plot_data["missing_percentage_after_policy"],
    )

    ax.set_title("Feature Missingness After Cloud Policy - Train")
    ax.set_xlabel("Missing values (%)")
    ax.set_ylabel("Feature")

    save_figure(
        fig,
        output_dir / "feature_missingness_train.png",
    )


# ==================================================
# Validation permutation importance
# ==================================================

def calculate_validation_permutation_importance(
    X_validation,
    y_validation,
    model,
    preprocessor,
    candidate_features,
    n_repeats,
    random_state,
):
    """
    Calculate permutation importance using Validation
    Average Precision only.

    Cloud values are permuted together with their
    corresponding sky-obscured indicators.
    """

    rng = np.random.default_rng(random_state)

    def predict_probabilities(features):

        transformed = preprocessor.transform(features)

        return model.predict_proba(
            transformed
        )[:, 1]

    baseline_probabilities = predict_probabilities(
        X_validation
    )

    baseline_score = average_precision_score(
        y_validation,
        baseline_probabilities,
    )

    groups = get_permutation_groups(
        candidate_features
    )

    results = []

    print(
        "\nBaseline Validation Average Precision:",
        f"{baseline_score:.6f}",
    )

    print(
        "\nCalculating permutation importance..."
    )

    for index, group in enumerate(groups, start=1):

        feature = group["feature"]
        columns = group["columns"]

        repeat_scores = []

        for repeat in range(n_repeats):

            permutation_indices = rng.permutation(
                len(X_validation)
            )

            permuted_X = X_validation.copy()

            permuted_X.loc[:, columns] = (
                X_validation.iloc[
                    permutation_indices
                ][columns].to_numpy()
            )

            probabilities = predict_probabilities(
                permuted_X
            )

            score = average_precision_score(
                y_validation,
                probabilities,
            )

            repeat_scores.append(score)

        importance_values = (
            baseline_score - np.asarray(repeat_scores)
        )

        importance_mean = float(
            importance_values.mean()
        )

        importance_std = float(
            importance_values.std(
                ddof=1 if n_repeats > 1 else 0
            )
        )

        results.append({
            "feature": feature,
            "model_columns": " | ".join(columns),
            "baseline_validation_average_precision": baseline_score,
            "mean_score_after_permutation": float(
                np.mean(repeat_scores)
            ),
            "importance_mean": importance_mean,
            "importance_std": importance_std,
            "n_repeats": n_repeats,
        })

        print(
            f"[{index:02d}/{len(groups)}] "
            f"{feature}: {importance_mean:.6f}"
        )

    return (
        pd.DataFrame(results)
        .sort_values(
            "importance_mean",
            ascending=False,
        )
        .reset_index(drop=True),
        baseline_score,
    )


def plot_permutation_importance(report, output_dir):

    plot_data = report.sort_values(
        "importance_mean",
        ascending=True,
    )

    fig, ax = plt.subplots(figsize=(10, 9))

    ax.barh(
        plot_data["feature"],
        plot_data["importance_mean"],
        xerr=plot_data["importance_std"],
    )

    ax.axvline(
        0,
        linewidth=1,
    )

    ax.set_title(
        "Permutation Importance on Validation "
        "(Average Precision)"
    )
    ax.set_xlabel(
        "Decrease in Validation Average Precision"
    )
    ax.set_ylabel("Input feature")

    save_figure(
        fig,
        output_dir / "permutation_importance_validation.png",
    )


# ==================================================
# Main
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate Train EDA and Validation permutation "
            "importance without using Test for analysis."
        )
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the original WeatherAUS CSV.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "reports" / "validation_analysis",
        help="Directory for generated reports and plots.",
    )

    parser.add_argument(
        "--n-repeats",
        type=int,
        default=5,
        help="Number of permutations per feature.",
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=RANDOM_STATE,
        help="Random seed for permutation.",
    )

    args = parser.parse_args()

    if args.n_repeats < 1:
        parser.error("--n-repeats must be at least 1.")

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model bundle not found: {MODEL_PATH}"
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Loading original dataset...")

    df = load_data(args.data)

    print("Original dataset shape:", df.shape)

    print("\nRebuilding the original temporal splits...")

    train_df, validation_df, _, _ = (
        build_temporal_splits(df)
    )

    if train_df.empty or validation_df.empty:
        raise ValueError(
            "Train or Validation split is empty."
        )

    print("Train records:", len(train_df))
    print("Validation records:", len(validation_df))

    # Apply exactly the same cloud handling used during training.
    train_prepared = add_cloud_indicators(train_df)
    validation_prepared = add_cloud_indicators(validation_df)

    print("\nLoading the saved model bundle...")

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    preprocessor = bundle["preprocessor"]

    candidate_features = bundle["candidate_features"]

    if candidate_features != CANDIDATE_FEATURES:
        raise ValueError(
            "Saved model feature definitions do not match train.py."
        )

    X_train = train_prepared[
        candidate_features
    ].copy()

    X_validation = validation_prepared[
        candidate_features
    ].copy()

    y_validation = validation_df[
        "RainTomorrow_Binary"
    ].astype("int8")

    # ----------------------------------------------
    # Missingness reports
    # ----------------------------------------------

    print("\nGenerating missing-value reports...")

    train_missingness = create_missingness_report(
        train_df,
        train_prepared,
        candidate_features,
    )

    validation_missingness = create_missingness_report(
        validation_df,
        validation_prepared,
        candidate_features,
    )

    train_missingness.to_csv(
        args.output_dir / "feature_missingness_train.csv",
        index=False,
    )

    validation_missingness.to_csv(
        args.output_dir / "feature_missingness_validation.csv",
        index=False,
    )

    plot_missingness(
        train_missingness,
        args.output_dir,
    )

    # ----------------------------------------------
    # Train-only EDA
    # ----------------------------------------------

    print("\nGenerating Train EDA...")

    analyze_target_distribution(
        train_df,
        args.output_dir,
    )

    analyze_rain_rate_by_year(
        train_df,
        args.output_dir,
    )

    analyze_rain_rate_by_month(
        train_df,
        args.output_dir,
    )

    analyze_rain_rate_by_location(
        train_df,
        args.output_dir,
    )

    analyze_rainfall_distribution(
        train_df,
        args.output_dir,
    )

    # ----------------------------------------------
    # Validation-only permutation importance
    # ----------------------------------------------

    importance_report, baseline_score = (
        calculate_validation_permutation_importance(
            X_validation=X_validation,
            y_validation=y_validation,
            model=model,
            preprocessor=preprocessor,
            candidate_features=candidate_features,
            n_repeats=args.n_repeats,
            random_state=args.random_state,
        )
    )

    importance_report.to_csv(
        args.output_dir / "permutation_importance_validation.csv",
        index=False,
    )

    plot_permutation_importance(
        importance_report,
        args.output_dir,
    )

    # ----------------------------------------------
    # Reproducibility summary
    # ----------------------------------------------

    summary = {
        "analysis_scope": {
            "eda": "Train only",
            "permutation_importance": "Validation only",
            "test_used_for_analysis": False,
        },
        "train": {
            "records": len(train_df),
            "start_date": str(train_df["Date"].min().date()),
            "end_date": str(train_df["Date"].max().date()),
        },
        "validation": {
            "records": len(validation_df),
            "start_date": str(validation_df["Date"].min().date()),
            "end_date": str(validation_df["Date"].max().date()),
            "baseline_average_precision": float(baseline_score),
        },
        "permutation_importance": {
            "scoring_metric": "Average Precision",
            "n_repeats": args.n_repeats,
            "random_state": args.random_state,
            "input_feature_groups": len(importance_report),
        },
        "model_threshold": float(bundle["threshold"]),
        "output_directory": str(args.output_dir),
    }

    with (
        args.output_dir / "analysis_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n=== Top Validation Permutation Importances ===")

    print(
        importance_report[
            ["feature", "importance_mean", "importance_std"]
        ].head(10).to_string(index=False)
    )

    print("\nAnalysis completed.")
    print("Output directory:", args.output_dir.resolve())


if __name__ == "__main__":
    main()
