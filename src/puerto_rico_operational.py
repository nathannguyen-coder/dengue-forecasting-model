"""Puerto Rico-wide dengue outbreak training, promotion, and scoring.

The historical DengAI/San Juan model remains useful as a benchmark, but its
target is not interchangeable with Puerto Rico-wide surveillance counts.  This
module trains a separate operational classifier using official island-wide
case labels and weather sampled across six parts of Puerto Rico.

The model registry follows a challenger/champion pattern:

* a newly trained candidate is evaluated with expanding, time-held-out years;
* the candidate is promoted automatically only after enough new finalized
  labels exist and its alert metrics stay inside configured guardrails; and
* weekly prediction jobs load only the current champion.

Recent surveillance values are allowed as prediction features, but the newest
four weeks are never used as training labels.  This separates fast provisional
signals from the slower, more stable truth needed for retraining.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_pinball_loss,
    median_absolute_error,
    precision_score,
    recall_score,
)

from dengue_forecast_model import seasonal_threshold_table
from near_realtime_outbreak_detection import (
    CASE_FEATURE_COLUMNS,
    DAILY_WEATHER_COLUMNS,
    OPEN_METEO_ARCHIVE_URL,
    OPEN_METEO_FORECAST_URL,
    WEATHER_LAGS,
    CityConfig,
    TrainedOutbreakDetector,
    _detector_from_payload,
    _detector_to_payload,
    add_expanding_outbreak_labels,
    add_historical_case_features,
    add_weather_features,
    aggregate_daily_to_weeks,
    combine_daily_weather,
    fetch_json_with_cache,
    fit_time_aware_detector,
    live_case_features,
    parse_open_meteo_daily,
    weather_feature_columns,
)


MODEL_SCHEMA_VERSION = 3
CASE_FORECAST_SCHEMA_VERSION = 1
CASE_QUANTILES = (0.50, 0.80, 0.90)
PREDICTION_COLUMNS = [
    "geography",
    "geography_name",
    "generated_at_utc",
    "as_of_date",
    "week_start_date",
    "lead_weeks",
    "time_scope",
    "model_version",
    "model_variant",
    "predicted_cases_p50",
    "predicted_cases_p80",
    "predicted_cases_p90",
    "case_forecast_reliability",
    "case_risk_level",
    "p50_above_threshold",
    "p80_above_threshold",
    "p90_above_threshold",
    "held_out_case_mae",
    "held_out_normal_week_mae",
    "held_out_outbreak_week_mae",
    "outbreak_probability",
    "alert_gate",
    "outbreak_alert",
    "historical_outbreak_threshold_cases",
    "outbreak_definition",
    "held_out_precision",
    "held_out_recall",
    "held_out_f1",
    "held_out_pr_auc",
    "held_out_brier",
    "training_data_cutoff",
    "case_source_publication_date",
    "latest_case_week",
    "case_data_age_weeks",
    "weather_days_available",
    "forecast_input_days",
    "weather_sources",
    "actual_cases",
    "absolute_case_error",
    "actual_outbreak",
    "evaluated_at_utc",
]


@dataclass(frozen=True)
class PromotionDecision:
    """A reviewable guarded-promotion result."""

    promote: bool
    reasons: list[str]


@dataclass
class CaseForecastBundle:
    """Three fitted case-count quantile models with honest validation results.

    P50 is the median forecast used for MAE. P80 and P90 describe progressively
    more cautious upper outcomes. Keeping all three models in one bundle makes
    it impossible for live scoring to accidentally mix feature schemas.
    """

    models: dict[float, HistGradientBoostingRegressor]
    feature_columns: list[str]
    validation_metrics: dict[str, float | None]
    validation_predictions: list[dict[str, Any]]
    baseline_column: str | None = None

    def predict(self, feature_row: pd.Series | dict[str, Any]) -> dict[str, float]:
        """Return nonnegative, monotonically ordered P50/P80/P90 case forecasts."""

        matrix = pd.DataFrame([dict(feature_row)]).reindex(columns=self.feature_columns)
        baseline = (
            float(matrix.iloc[0][self.baseline_column])
            if self.baseline_column is not None
            else 0.0
        )
        raw = [
            max(0.0, baseline + float(self.models[q].predict(matrix)[0]))
            for q in CASE_QUANTILES
        ]
        ordered = np.maximum.accumulate(raw)
        return {
            "p50": float(ordered[0]),
            "p80": float(ordered[1]),
            "p90": float(ordered[2]),
        }


def load_operations_config(path: Path) -> dict[str, Any]:
    """Read the versioned operational policy shared by local and CI runs."""

    return json.loads(path.read_text(encoding="utf-8"))


def load_official_cases(path: Path, geography: str = "pr") -> pd.DataFrame:
    """Load one normalized geography and add model calendar fields."""

    if not path.exists():
        raise FileNotFoundError(
            f"Official case table does not exist: {path}. Run the ingest command first."
        )
    frame = pd.read_csv(path, parse_dates=["week_start_date"])
    frame = frame[frame["geography"] == geography].copy()
    if frame.empty:
        raise ValueError(f"Official case table has no rows for geography={geography}")
    frame["week_start_date"] = pd.to_datetime(frame["week_start_date"]).dt.normalize()
    frame["year"] = frame["week_start_date"].dt.isocalendar().year.astype(int)
    frame["weekofyear"] = frame["week_start_date"].dt.isocalendar().week.astype(int)
    frame["city"] = geography
    frame["total_cases"] = pd.to_numeric(frame["total_cases"], errors="raise")
    return frame.sort_values("week_start_date").reset_index(drop=True)


def finalized_cases(cases: pd.DataFrame, as_of: date, stabilization_weeks: int) -> pd.DataFrame:
    """Return labels whose full week ended before the stabilization buffer."""

    cutoff_date = pd.Timestamp(as_of) - pd.Timedelta(weeks=stabilization_weeks)
    finalized = cases[cases["week_start_date"] + pd.Timedelta(days=6) <= cutoff_date].copy()
    if finalized.empty:
        raise ValueError("No official case weeks are old enough to be finalized")
    return finalized


def _point_config(point: dict[str, Any], timezone_name: str) -> CityConfig:
    """Convert a JSON weather point into the existing typed API configuration."""

    return CityConfig(
        code=str(point["code"]),
        name=str(point["name"]),
        latitude=float(point["latitude"]),
        longitude=float(point["longitude"]),
        timezone_name=timezone_name,
    )


def _weather_parameters(
    point: CityConfig,
    start_date: date | None = None,
    end_date: date | None = None,
) -> dict[str, Any]:
    """Build source-consistent Open-Meteo archive or forecast parameters."""

    parameters: dict[str, Any] = {
        "latitude": point.latitude,
        "longitude": point.longitude,
        "daily": ",".join(DAILY_WEATHER_COLUMNS),
        "timezone": point.timezone_name,
    }
    if start_date is None or end_date is None:
        parameters.update({"past_days": 92, "forecast_days": 16})
    else:
        parameters.update(
            {"start_date": start_date.isoformat(), "end_date": end_date.isoformat()}
        )
    return parameters


def spatially_aggregate_daily_weather(
    point_frames: list[pd.DataFrame], expected_points: int
) -> pd.DataFrame:
    """Create one island-wide daily weather row from all configured points.

    Island mean temperature, humidity, rainfall, and evapotranspiration are
    spatial averages.  Maximum and minimum temperature preserve the hottest
    and coolest sampled values.  A date is usable only when every configured
    point supplies every weather field, preventing silent geography changes.
    """

    if not point_frames:
        raise ValueError("At least one Puerto Rico weather point is required")
    combined = pd.concat(point_frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"]).dt.normalize()
    if "weather_point" not in combined:
        raise ValueError("Island weather rows must identify their weather_point")
    complete = combined[DAILY_WEATHER_COLUMNS].notna().all(axis=1)
    available = combined.loc[complete].groupby("date")["weather_point"].nunique()

    grouped = combined.groupby("date", as_index=False).agg(
        temperature_2m_mean=("temperature_2m_mean", "mean"),
        temperature_2m_max=("temperature_2m_max", "max"),
        temperature_2m_min=("temperature_2m_min", "min"),
        precipitation_sum=("precipitation_sum", "mean"),
        relative_humidity_2m_mean=("relative_humidity_2m_mean", "mean"),
        et0_fao_evapotranspiration=("et0_fao_evapotranspiration", "mean"),
    )
    grouped["point_count"] = grouped["date"].map(available).fillna(0).astype(int)
    incomplete = grouped["point_count"] != expected_points
    grouped.loc[incomplete, DAILY_WEATHER_COLUMNS] = np.nan
    sources = sorted(combined["weather_source"].dropna().unique())
    grouped["weather_source"] = "+".join(sources) if sources else "missing"
    return grouped.sort_values("date").reset_index(drop=True)


def fetch_island_training_weather(
    cases: pd.DataFrame,
    config: dict[str, Any],
    cache_dir: Path,
    refresh: bool,
) -> tuple[pd.DataFrame, str]:
    """Fetch historical weather at every island point and aggregate by week."""

    settings = config["puerto_rico"]
    start = pd.Timestamp(cases["week_start_date"].min()).date()
    end = (pd.Timestamp(cases["week_start_date"].max()) + pd.Timedelta(days=6)).date()
    frames: list[pd.DataFrame] = []
    states: set[str] = set()
    for raw_point in settings["weather_points"]:
        point = _point_config(raw_point, settings["timezone"])
        response = fetch_json_with_cache(
            OPEN_METEO_ARCHIVE_URL,
            _weather_parameters(point, start, end),
            cache_dir,
            cache_prefix=f"pr_{point.code}_training_weather",
            max_cache_age_hours=None,
            refresh=refresh,
        )
        frame = parse_open_meteo_daily(
            response.payload, source=f"open_meteo_archive:{point.code}"
        )
        frame["weather_point"] = point.code
        frames.append(frame)
        states.add(response.cache_state)

    daily = spatially_aggregate_daily_weather(frames, len(settings["weather_points"]))
    weekly = aggregate_daily_to_weeks(daily, cases["week_start_date"].tolist())
    return weekly, "+".join(sorted(states))


def fetch_island_live_weather(
    target_starts: list[pd.Timestamp],
    as_of: date,
    config: dict[str, Any],
    cache_dir: Path,
    refresh: bool,
) -> tuple[pd.DataFrame, str]:
    """Build recent plus forecast island-wide weather for live scoring."""

    settings = config["puerto_rico"]
    earliest = min(target_starts) - pd.Timedelta(weeks=11)
    # Archive data can lag several days.  The forecast endpoint's 92-day past
    # window fills that recent overlap and is preferred when both sources exist.
    archive_end = min(as_of - timedelta(days=5), max(target_starts).date() + timedelta(days=6))
    point_frames: list[pd.DataFrame] = []
    states: set[str] = set()

    for raw_point in settings["weather_points"]:
        point = _point_config(raw_point, settings["timezone"])
        archive_response = fetch_json_with_cache(
            OPEN_METEO_ARCHIVE_URL,
            _weather_parameters(point, earliest.date(), archive_end),
            cache_dir,
            cache_prefix=f"pr_{point.code}_recent_archive",
            max_cache_age_hours=24,
            refresh=refresh,
        )
        live_response = fetch_json_with_cache(
            OPEN_METEO_FORECAST_URL,
            _weather_parameters(point),
            cache_dir,
            cache_prefix=f"pr_{point.code}_live_forecast",
            max_cache_age_hours=6,
            refresh=refresh,
        )
        archive = parse_open_meteo_daily(
            archive_response.payload, source=f"open_meteo_archive:{point.code}"
        )
        live = parse_open_meteo_daily(
            live_response.payload, source=f"open_meteo_live:{point.code}"
        )
        archive["weather_point"] = point.code
        live["weather_point"] = point.code
        combined = combine_daily_weather(archive, live)
        combined["weather_source"] = combined["weather_source"].astype(str)
        point_frames.append(combined)
        states.update({archive_response.cache_state, live_response.cache_state})

    daily = spatially_aggregate_daily_weather(
        point_frames, len(settings["weather_points"])
    )
    all_starts = pd.date_range(earliest, max(target_starts), freq="7D").tolist()
    weekly = aggregate_daily_to_weeks(daily, all_starts, as_of_date=as_of)
    return weekly, "+".join(sorted(states))


def _case_forecaster_to_payload(bundle: CaseForecastBundle) -> dict[str, Any]:
    """Serialize a trusted case-forecast bundle into stable built-in containers."""

    return {
        "models": bundle.models,
        "feature_columns": bundle.feature_columns,
        "validation_metrics": bundle.validation_metrics,
        "validation_predictions": bundle.validation_predictions,
        "baseline_column": bundle.baseline_column,
    }


def _case_forecaster_from_payload(payload: dict[str, Any]) -> CaseForecastBundle:
    """Reconstruct a case forecaster from the repository-controlled champion."""

    return CaseForecastBundle(
        models={float(key): value for key, value in payload["models"].items()},
        feature_columns=list(payload["feature_columns"]),
        validation_metrics=dict(payload["validation_metrics"]),
        validation_predictions=list(payload.get("validation_predictions", [])),
        baseline_column=payload.get("baseline_column"),
    )


def _fit_quantile_regressor(quantile: float) -> HistGradientBoostingRegressor:
    """Create a conservative boosted-tree case model for one forecast quantile."""

    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        learning_rate=0.05,
        max_iter=90,
        max_leaf_nodes=16,
        l2_regularization=0.05,
        random_state=42,
    )


def _case_forecast_metrics(predictions: pd.DataFrame) -> dict[str, float | None]:
    """Summarize point error, upper-quantile coverage, and threshold usefulness."""

    actual = predictions["actual_cases"].astype(float)
    p50 = predictions["predicted_cases_p50"].astype(float)
    p80 = predictions["predicted_cases_p80"].astype(float)
    p90 = predictions["predicted_cases_p90"].astype(float)
    outbreak = predictions["actual_outbreak"].astype(int)
    threshold_signal = p50 >= predictions["outbreak_threshold"].astype(float)
    normal = outbreak == 0
    elevated = outbreak == 1

    return {
        "held_out_rows": float(len(predictions)),
        "mae": float(mean_absolute_error(actual, p50)),
        "median_absolute_error": float(median_absolute_error(actual, p50)),
        "normal_week_mae": (
            float(mean_absolute_error(actual[normal], p50[normal])) if normal.any() else None
        ),
        "outbreak_week_mae": (
            float(mean_absolute_error(actual[elevated], p50[elevated]))
            if elevated.any()
            else None
        ),
        "p80_pinball_loss": float(mean_pinball_loss(actual, p80, alpha=0.80)),
        "p90_pinball_loss": float(mean_pinball_loss(actual, p90, alpha=0.90)),
        "p80_coverage": float((actual <= p80).mean()),
        "p90_coverage": float((actual <= p90).mean()),
        "p50_threshold_precision": float(
            precision_score(outbreak, threshold_signal, zero_division=0)
        ),
        "p50_threshold_recall": float(
            recall_score(outbreak, threshold_signal, zero_division=0)
        ),
        "persistence_mae": float(
            mean_absolute_error(actual, predictions["cases_lag_1"].astype(float))
        ),
    }


def fit_time_aware_case_forecaster(
    training_frame: pd.DataFrame,
    feature_columns: list[str],
    variant: str,
    baseline_column: str | None = None,
    n_validation_years: int = 4,
) -> CaseForecastBundle:
    """Fit P50/P80/P90 case models with expanding, later-year validation.

    The validation years match the outbreak classifier's eligible labeled
    years. The case-aware variant is a conditional evaluation: it uses actual
    earlier case weeks only because live routing selects this variant solely
    when those exact reports exist. When they do not exist, live scoring uses
    the independently validated weather-only forecaster instead.
    """

    frame = training_frame.sort_values("week_start_date").copy()
    frame = frame.dropna(subset=feature_columns + ["total_cases"])
    labeled_years = sorted(
        frame.loc[frame["outbreak_label"].notna(), "year"].astype(int).unique()
    )
    if len(labeled_years) < 4:
        raise ValueError("At least four labeled years are required for case validation")
    validation_years = labeled_years[-min(n_validation_years, len(labeled_years) - 2) :]
    held_out_parts: list[pd.DataFrame] = []

    for validation_year in validation_years:
        train = frame[frame["year"] < validation_year]
        validation = frame[
            (frame["year"] == validation_year) & frame["outbreak_label"].notna()
        ].copy()
        if len(train) < 100 or validation.empty:
            continue

        fold_predictions: list[np.ndarray] = []
        train_target = train["total_cases"].astype(float)
        if baseline_column is not None:
            train_target = train_target - train[baseline_column].astype(float)

        for quantile in CASE_QUANTILES:
            model = _fit_quantile_regressor(quantile)
            model.fit(train[feature_columns], train_target)
            validation_baseline = (
                validation[baseline_column].astype(float).to_numpy()
                if baseline_column is not None
                else 0.0
            )
            fold_predictions.append(
                np.maximum(
                    0.0,
                    validation_baseline
                    + model.predict(validation[feature_columns]),
                )
            )

        # Quantile models are fitted independently and can occasionally cross.
        # Sorting each row preserves the intended P50 <= P80 <= P90 contract.
        ordered = np.maximum.accumulate(np.column_stack(fold_predictions), axis=1)
        validation["predicted_cases_p50"] = ordered[:, 0]
        validation["predicted_cases_p80"] = ordered[:, 1]
        validation["predicted_cases_p90"] = ordered[:, 2]
        validation["actual_cases"] = validation["total_cases"].astype(float)
        validation["actual_outbreak"] = validation["outbreak_label"].astype(int)
        validation["outbreak_threshold"] = validation["outbreak_threshold"].astype(float)
        validation["forecast_variant"] = variant
        held_out_parts.append(validation)

    if not held_out_parts:
        raise ValueError("Unable to create time-held-out case-count predictions")
    held_out = pd.concat(held_out_parts, ignore_index=True).sort_values("week_start_date")
    metrics = _case_forecast_metrics(held_out)

    final_models: dict[float, HistGradientBoostingRegressor] = {}
    for quantile in CASE_QUANTILES:
        model = _fit_quantile_regressor(quantile)
        final_target = frame["total_cases"].astype(float)
        if baseline_column is not None:
            final_target = final_target - frame[baseline_column].astype(float)
        model.fit(frame[feature_columns], final_target)
        final_models[quantile] = model

    prediction_columns = [
        "week_start_date",
        "year",
        "weekofyear",
        "forecast_variant",
        "actual_cases",
        "outbreak_threshold",
        "actual_outbreak",
        "predicted_cases_p50",
        "predicted_cases_p80",
        "predicted_cases_p90",
    ]
    validation_records = held_out[prediction_columns].copy()
    validation_records["week_start_date"] = (
        validation_records["week_start_date"].dt.date.astype(str)
    )
    return CaseForecastBundle(
        models=final_models,
        feature_columns=feature_columns,
        validation_metrics=metrics,
        validation_predictions=validation_records.to_dict(orient="records"),
        baseline_column=baseline_column,
    )


def train_candidate(
    finalized: pd.DataFrame,
    config: dict[str, Any],
    cache_dir: Path,
    refresh: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train outbreak classifiers and case-forecast variants together."""

    weekly_weather, weather_cache_state = fetch_island_training_weather(
        finalized, config, cache_dir, refresh
    )
    weekly_weather["weekofyear"] = (
        weekly_weather["week_start_date"].dt.isocalendar().week.astype(int)
    )
    weather_features = add_weather_features(weekly_weather)
    labeled = add_expanding_outbreak_labels(finalized)
    cases_with_lags = add_historical_case_features(finalized)
    classifier_training = labeled.merge(
        weather_features[["week_start_date"] + weather_feature_columns()],
        on="week_start_date",
        how="inner",
        validate="one_to_one",
    ).merge(
        cases_with_lags[["week_start_date"] + CASE_FEATURE_COLUMNS],
        on="week_start_date",
        how="left",
        validate="one_to_one",
    )

    weather_columns = weather_feature_columns()
    classifier_training = classifier_training.dropna(
        subset=weather_columns + ["outbreak_label"]
    )
    weather_detector = fit_time_aware_detector(
        classifier_training,
        weather_columns,
        target_recall=float(config["target_recall"]),
    )
    case_training = classifier_training.dropna(subset=CASE_FEATURE_COLUMNS)
    case_detector = fit_time_aware_detector(
        case_training,
        weather_columns + CASE_FEATURE_COLUMNS,
        target_recall=float(config["target_recall"]),
    )

    # Case-count forecasting can learn from the early baseline years even
    # though those years cannot yet receive outbreak labels. Outbreak labels
    # and thresholds are attached only where enough prior seasonal history
    # exists, and they are used solely to break validation MAE into normal and
    # outbreak weeks.
    regression_training = finalized.merge(
        weather_features[["week_start_date"] + weather_columns],
        on="week_start_date",
        how="inner",
        validate="one_to_one",
    ).merge(
        cases_with_lags[["week_start_date"] + CASE_FEATURE_COLUMNS],
        on="week_start_date",
        how="left",
        validate="one_to_one",
    ).merge(
        labeled[
            ["week_start_date", "outbreak_threshold", "outbreak_label"]
        ],
        on="week_start_date",
        how="left",
        validate="one_to_one",
    )
    weather_case_forecaster = fit_time_aware_case_forecaster(
        regression_training,
        weather_columns,
        variant="weather_only",
    )
    recent_case_forecaster = fit_time_aware_case_forecaster(
        regression_training.dropna(subset=CASE_FEATURE_COLUMNS),
        weather_columns + CASE_FEATURE_COLUMNS,
        variant="weather_plus_recent_cases",
        baseline_column="cases_lag_1",
    )

    cutoff = pd.Timestamp(finalized["week_start_date"].max()).date().isoformat()
    fingerprint = {
        "schema": MODEL_SCHEMA_VERSION,
        "case_forecast_schema": CASE_FORECAST_SCHEMA_VERSION,
        "cutoff": cutoff,
        "rows": len(finalized),
        "case_total": int(finalized["total_cases"].sum()),
        "weather_points": config["puerto_rico"]["weather_points"],
        "target_recall": config["target_recall"],
    }
    version = "pr-" + hashlib.sha256(
        json.dumps(fingerprint, sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]
    source_publication = str(finalized["source_publication_date"].max())
    metadata = {
        "model_schema_version": MODEL_SCHEMA_VERSION,
        "case_forecast_schema_version": CASE_FORECAST_SCHEMA_VERSION,
        "model_version": version,
        "geography": "pr",
        "geography_name": "Puerto Rico",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_data_cutoff": cutoff,
        "training_rows": int(len(finalized)),
        "case_source_publication_date": source_publication,
        "training_weather_cache_state": weather_cache_state,
        "outbreak_definition": "seasonal_prior_years_q75",
        "weather_only_metrics": weather_detector.validation_metrics,
        "weather_plus_recent_cases_metrics": case_detector.validation_metrics,
        "weather_only_case_forecast_metrics": (
            weather_case_forecaster.validation_metrics
        ),
        "weather_plus_recent_cases_case_forecast_metrics": (
            recent_case_forecaster.validation_metrics
        ),
        "weather_only_alert_gate": weather_detector.alert_gate,
        "weather_plus_recent_cases_alert_gate": case_detector.alert_gate,
    }
    thresholds = seasonal_threshold_table(finalized)[
        ["weekofyear", "outbreak_threshold"]
    ].to_dict(orient="records")
    artifact = {
        "model_schema_version": MODEL_SCHEMA_VERSION,
        "case_forecast_schema_version": CASE_FORECAST_SCHEMA_VERSION,
        "metadata": metadata,
        "weather_detector": _detector_to_payload(weather_detector),
        "case_detector": _detector_to_payload(case_detector),
        "weather_case_forecaster": _case_forecaster_to_payload(
            weather_case_forecaster
        ),
        "recent_case_forecaster": _case_forecaster_to_payload(
            recent_case_forecaster
        ),
        "seasonal_thresholds": thresholds,
    }
    return artifact, metadata


def evaluate_promotion(
    candidate: dict[str, Any],
    champion: dict[str, Any] | None,
    config: dict[str, Any],
) -> PromotionDecision:
    """Apply minimum-label and non-regression guardrails to a candidate."""

    if champion is None:
        return PromotionDecision(True, ["bootstrap: no champion exists"])

    candidate_cutoff = pd.Timestamp(candidate["training_data_cutoff"])
    champion_cutoff = pd.Timestamp(champion["training_data_cutoff"])
    new_weeks = int((candidate_cutoff - champion_cutoff).days // 7)
    minimum = int(config["minimum_new_finalized_weeks"])
    schema_upgrade = (
        candidate.get("model_schema_version") != champion.get("model_schema_version")
        or candidate.get("case_forecast_schema_version")
        != champion.get("case_forecast_schema_version")
    )
    reasons = [
        f"new finalized weeks: {new_weeks} (minimum {minimum})",
        (
            "schema upgrade: label-count wait bypassed for one architecture migration"
            if schema_upgrade
            else "schema unchanged"
        ),
    ]
    passed = schema_upgrade or new_weeks >= minimum

    tolerances = config["promotion_guardrails"]
    candidate_metrics = candidate["weather_only_metrics"]
    champion_metrics = champion["weather_only_metrics"]
    rules = {
        "precision": candidate_metrics["precision"]
        >= champion_metrics["precision"] - float(tolerances["precision_tolerance"]),
        "recall": candidate_metrics["recall"]
        >= champion_metrics["recall"] - float(tolerances["recall_tolerance"]),
        "pr_auc": candidate_metrics["pr_auc"]
        >= champion_metrics["pr_auc"] - float(tolerances["pr_auc_tolerance"]),
        "brier": candidate_metrics["brier"]
        <= champion_metrics["brier"] + float(tolerances["brier_tolerance"]),
    }
    for metric, rule_passed in rules.items():
        reasons.append(
            f"{metric} guardrail: {'pass' if rule_passed else 'fail'} "
            f"(candidate={candidate_metrics[metric]:.4f}, "
            f"champion={champion_metrics[metric]:.4f})"
        )
        passed = passed and rule_passed

    # The first schema containing case forecasts establishes the MAE baseline.
    # Later candidates must preserve both the always-available weather model
    # and the stronger model used when exact recent reports are available.
    case_metric_names = (
        "weather_only_case_forecast_metrics",
        "weather_plus_recent_cases_case_forecast_metrics",
    )
    candidate_has_case_forecasts = candidate.get(case_metric_names[0]) is not None
    champion_has_case_forecasts = champion.get(case_metric_names[0]) is not None
    if candidate_has_case_forecasts and not champion_has_case_forecasts:
        reasons.append("case MAE guardrails: baselines established by this schema upgrade")
    elif champion_has_case_forecasts:
        mae_tolerance = float(tolerances["case_mae_relative_tolerance"])
        outbreak_tolerance = float(tolerances["outbreak_mae_relative_tolerance"])
        for metadata_key in case_metric_names:
            variant = metadata_key.removesuffix("_case_forecast_metrics")
            candidate_case = candidate.get(metadata_key)
            champion_case = champion.get(metadata_key)
            if candidate_case is None or champion_case is None:
                reasons.append(f"{variant} case MAE guardrails: fail (metrics missing)")
                passed = False
                continue
            case_rules = {
                "case_mae": candidate_case["mae"]
                <= champion_case["mae"] * (1 + mae_tolerance),
                "outbreak_week_mae": candidate_case["outbreak_week_mae"]
                <= champion_case["outbreak_week_mae"] * (1 + outbreak_tolerance),
            }
            for metric, rule_passed in case_rules.items():
                candidate_name = "mae" if metric == "case_mae" else metric
                reasons.append(
                    f"{variant} {metric} guardrail: "
                    f"{'pass' if rule_passed else 'fail'} "
                    f"(candidate={candidate_case[candidate_name]:.4f}, "
                    f"champion={champion_case[candidate_name]:.4f})"
                )
                passed = passed and rule_passed
    return PromotionDecision(passed, reasons)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace a small JSON registry or report file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def promote_candidate(
    artifact: dict[str, Any],
    metadata: dict[str, Any],
    registry_dir: Path,
    report_dir: Path,
    config: dict[str, Any],
) -> PromotionDecision:
    """Evaluate a candidate, save the decision report, and promote if allowed."""

    champion_json = registry_dir / "champion.json"
    champion = (
        json.loads(champion_json.read_text(encoding="utf-8"))
        if champion_json.exists()
        else None
    )
    decision = evaluate_promotion(metadata, champion, config)
    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": metadata,
        "previous_champion": champion,
        "promoted": decision.promote,
        "reasons": decision.reasons,
    }
    report_name = f"pr_retraining_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    _write_json(report_dir / report_name, report)

    if decision.promote:
        registry_dir.mkdir(parents=True, exist_ok=True)
        temporary = registry_dir / "champion.joblib.tmp"
        joblib.dump(artifact, temporary)
        temporary.replace(registry_dir / "champion.joblib")
        _write_json(champion_json, metadata)
        validation_rows = [
            *artifact["weather_case_forecaster"].get(
                "validation_predictions", []
            ),
            *artifact["recent_case_forecaster"].get(
                "validation_predictions", []
            ),
        ]
        if validation_rows:
            pd.DataFrame(validation_rows).sort_values(
                ["forecast_variant", "week_start_date"]
            ).to_csv(registry_dir / "validation_predictions.csv", index=False)
        history_path = registry_dir / "history.jsonl"
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metadata, sort_keys=True) + "\n")
    return decision


def load_champion(registry_dir: Path) -> dict[str, Any]:
    """Load only the repository-controlled champion artifact."""

    path = registry_dir / "champion.joblib"
    if not path.exists():
        raise FileNotFoundError("No Puerto Rico champion exists; run guarded training first")
    payload = joblib.load(path)
    if payload.get("model_schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError("Champion model schema is incompatible with this code")
    if payload.get("case_forecast_schema_version") != CASE_FORECAST_SCHEMA_VERSION:
        raise ValueError("Champion case-forecast schema is incompatible with this code")
    return payload


def score_champion(
    artifact: dict[str, Any],
    all_cases: pd.DataFrame,
    config: dict[str, Any],
    cache_dir: Path,
    as_of: date | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Generate current-week and next-week Puerto Rico alert rows."""

    timezone_name = config["puerto_rico"]["timezone"]
    as_of = as_of or datetime.now(ZoneInfo(timezone_name)).date()
    current_start = pd.Timestamp(as_of) - pd.Timedelta(days=pd.Timestamp(as_of).weekday())
    target_starts = [
        current_start + pd.Timedelta(weeks=lead)
        for lead in range(int(config["prediction_weeks_ahead"]) + 1)
    ]
    weekly, _ = fetch_island_live_weather(
        target_starts, as_of, config, cache_dir, refresh
    )
    weekly["weekofyear"] = weekly["week_start_date"].dt.isocalendar().week.astype(int)
    features = add_weather_features(weekly).set_index("week_start_date")
    weather_detector = _detector_from_payload(artifact["weather_detector"])
    case_detector = _detector_from_payload(artifact["case_detector"])
    weather_case_forecaster = _case_forecaster_from_payload(
        artifact["weather_case_forecaster"]
    )
    recent_case_forecaster = _case_forecaster_from_payload(
        artifact["recent_case_forecaster"]
    )
    thresholds = {
        int(row["weekofyear"]): float(row["outbreak_threshold"])
        for row in artifact["seasonal_thresholds"]
    }
    metadata = artifact["metadata"]
    latest_case = pd.Timestamp(all_cases["week_start_date"].max())
    source_publication = str(all_cases["source_publication_date"].max())
    recent = all_cases[["week_start_date", "total_cases"]].copy()

    rows: list[dict[str, Any]] = []
    generated = datetime.now(timezone.utc).isoformat()
    for lead, target in enumerate(target_starts):
        row = features.loc[target].copy()
        if int(row["weather_days_available"]) < 7:
            raise RuntimeError(
                f"Puerto Rico week {target.date()} has only "
                f"{int(row['weather_days_available'])}/7 complete island weather days"
            )
        exact_cases = live_case_features(recent, target)
        detector: TrainedOutbreakDetector
        if exact_cases is None:
            detector = weather_detector
            case_forecaster = weather_case_forecaster
            variant = "weather_only"
            case_forecast_reliability = "limited_no_exact_recent_cases"
        else:
            for name, value in exact_cases.items():
                row[name] = value
            detector = case_detector
            case_forecaster = recent_case_forecaster
            variant = "weather_plus_recent_cases"
            case_forecast_reliability = "stronger_exact_recent_cases"
        probability = detector.predict_probability(row)
        week = int(row["weekofyear"])
        threshold = thresholds[week]
        case_forecast = case_forecaster.predict(row)
        if case_forecast["p50"] >= threshold:
            case_risk_level = "expected_above_threshold"
        elif case_forecast["p80"] >= threshold:
            case_risk_level = "elevated_upper_range"
        elif case_forecast["p90"] >= threshold:
            case_risk_level = "possible_upper_tail"
        else:
            case_risk_level = "below_threshold_range"
        case_metrics = case_forecaster.validation_metrics
        rows.append(
            {
                "geography": "pr",
                "geography_name": "Puerto Rico",
                "generated_at_utc": generated,
                "as_of_date": as_of.isoformat(),
                "week_start_date": target.date().isoformat(),
                "lead_weeks": lead,
                "time_scope": "current_week" if lead == 0 else "forecast_week",
                "model_version": metadata["model_version"],
                "model_variant": variant,
                "predicted_cases_p50": case_forecast["p50"],
                "predicted_cases_p80": case_forecast["p80"],
                "predicted_cases_p90": case_forecast["p90"],
                # Delayed official reporting forces a weather-only forecast.
                # Keep its lower historical reliability visible in every row.
                "case_forecast_reliability": case_forecast_reliability,
                "case_risk_level": case_risk_level,
                "p50_above_threshold": bool(case_forecast["p50"] >= threshold),
                "p80_above_threshold": bool(case_forecast["p80"] >= threshold),
                "p90_above_threshold": bool(case_forecast["p90"] >= threshold),
                "held_out_case_mae": case_metrics["mae"],
                "held_out_normal_week_mae": case_metrics["normal_week_mae"],
                "held_out_outbreak_week_mae": case_metrics["outbreak_week_mae"],
                "outbreak_probability": probability,
                "alert_gate": detector.alert_gate,
                "outbreak_alert": bool(probability >= detector.alert_gate),
                "historical_outbreak_threshold_cases": threshold,
                "outbreak_definition": "seasonal_training_q75",
                "held_out_precision": detector.validation_metrics["precision"],
                "held_out_recall": detector.validation_metrics["recall"],
                "held_out_f1": detector.validation_metrics["f1"],
                "held_out_pr_auc": detector.validation_metrics["pr_auc"],
                "held_out_brier": detector.validation_metrics["brier"],
                "training_data_cutoff": metadata["training_data_cutoff"],
                "case_source_publication_date": source_publication,
                "latest_case_week": latest_case.date().isoformat(),
                "case_data_age_weeks": float((target - latest_case).days / 7),
                "weather_days_available": int(row["weather_days_available"]),
                "forecast_input_days": int(row["forecast_input_days"]),
                "weather_sources": row["weather_sources"],
                "actual_cases": np.nan,
                "absolute_case_error": np.nan,
                "actual_outbreak": np.nan,
                "evaluated_at_utc": None,
            }
        )
    return pd.DataFrame(rows).reindex(columns=PREDICTION_COLUMNS)


def append_predictions(new_rows: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Append alerts idempotently, replacing a same-day rerun of the same model."""

    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=PREDICTION_COLUMNS)
    existing = existing.reindex(columns=PREDICTION_COLUMNS)
    combined = pd.concat(
        [existing, new_rows.reindex(columns=PREDICTION_COLUMNS)], ignore_index=True
    )
    key = ["geography", "as_of_date", "week_start_date", "lead_weeks", "model_version"]
    combined = combined.drop_duplicates(key, keep="last").sort_values(
        ["as_of_date", "week_start_date", "lead_weeks"]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.reindex(columns=PREDICTION_COLUMNS).to_csv(path, index=False)
    return combined.reset_index(drop=True)


def reconcile_predictions(
    prediction_path: Path,
    cases: pd.DataFrame,
    as_of: date,
    stabilization_weeks: int,
    metrics_path: Path,
) -> dict[str, Any]:
    """Attach finalized outcomes to prior predictions and calculate alert metrics."""

    if not prediction_path.exists():
        metrics = {"evaluated_rows": 0, "message": "No predictions exist yet"}
        _write_json(metrics_path, metrics)
        return metrics
    predictions = pd.read_csv(prediction_path).reindex(columns=PREDICTION_COLUMNS)
    predictions["week_start_date"] = pd.to_datetime(predictions["week_start_date"])
    stable = finalized_cases(cases, as_of, stabilization_weeks)
    truth = stable.set_index("week_start_date")["total_cases"].to_dict()
    evaluated_at = datetime.now(timezone.utc).isoformat()
    for index, row in predictions.iterrows():
        target = pd.Timestamp(row["week_start_date"])
        if target not in truth:
            continue
        actual_cases = int(truth[target])
        threshold = float(row["historical_outbreak_threshold_cases"])
        predictions.at[index, "actual_cases"] = actual_cases
        if pd.notna(row.get("predicted_cases_p50")):
            predictions.at[index, "absolute_case_error"] = abs(
                actual_cases - float(row["predicted_cases_p50"])
            )
        predictions.at[index, "actual_outbreak"] = int(actual_cases >= threshold)
        predictions.at[index, "evaluated_at_utc"] = evaluated_at

    predictions["week_start_date"] = predictions["week_start_date"].dt.date.astype(str)
    predictions.to_csv(prediction_path, index=False)
    evaluated = predictions[predictions["actual_outbreak"].notna()].copy()
    if evaluated.empty:
        metrics = {"evaluated_rows": 0, "message": "No target weeks are finalized yet"}
    else:
        labels = evaluated["actual_outbreak"].astype(int)
        alerts = evaluated["outbreak_alert"].astype(str).str.lower().eq("true")
        probabilities = evaluated["outbreak_probability"].astype(float)
        metrics = {
            "evaluated_at_utc": evaluated_at,
            "evaluated_rows": int(len(evaluated)),
            "true_positives": int(((alerts == 1) & (labels == 1)).sum()),
            "false_positives": int(((alerts == 1) & (labels == 0)).sum()),
            "true_negatives": int(((alerts == 0) & (labels == 0)).sum()),
            "false_negatives": int(((alerts == 0) & (labels == 1)).sum()),
            "accuracy": float(accuracy_score(labels, alerts)),
            "precision": float(precision_score(labels, alerts, zero_division=0)),
            "recall": float(recall_score(labels, alerts, zero_division=0)),
            "f1": float(f1_score(labels, alerts, zero_division=0)),
            "pr_auc": (
                float(average_precision_score(labels, probabilities))
                if labels.nunique() == 2
                else None
            ),
            "brier": float(brier_score_loss(labels, probabilities)),
        }
        negatives = metrics["true_negatives"] + metrics["false_positives"]
        metrics["specificity"] = (
            float(metrics["true_negatives"] / negatives) if negatives else None
        )
        case_evaluated = evaluated[evaluated["predicted_cases_p50"].notna()].copy()
        if len(case_evaluated):
            actual_cases = case_evaluated["actual_cases"].astype(float)
            p50 = case_evaluated["predicted_cases_p50"].astype(float)
            p80 = case_evaluated["predicted_cases_p80"].astype(float)
            p90 = case_evaluated["predicted_cases_p90"].astype(float)
            actual_outbreak = case_evaluated["actual_outbreak"].astype(int)
            normal = actual_outbreak == 0
            outbreak = actual_outbreak == 1
            metrics["case_forecast"] = {
                "evaluated_rows": int(len(case_evaluated)),
                "mae": float(mean_absolute_error(actual_cases, p50)),
                "median_absolute_error": float(
                    median_absolute_error(actual_cases, p50)
                ),
                "normal_week_mae": (
                    float(mean_absolute_error(actual_cases[normal], p50[normal]))
                    if normal.any()
                    else None
                ),
                "outbreak_week_mae": (
                    float(mean_absolute_error(actual_cases[outbreak], p50[outbreak]))
                    if outbreak.any()
                    else None
                ),
                "p80_coverage": float((actual_cases <= p80).mean()),
                "p90_coverage": float((actual_cases <= p90).mean()),
                "p80_pinball_loss": float(
                    mean_pinball_loss(actual_cases, p80, alpha=0.80)
                ),
                "p90_pinball_loss": float(
                    mean_pinball_loss(actual_cases, p90, alpha=0.90)
                ),
            }
    _write_json(metrics_path, metrics)
    return metrics
