#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas.mood_entry_schema import MoodEntryRecord
from app.services.mood_feature_service import MoodFeatureService

DEFAULT_DATASET = ROOT.parent / "datasets" / "v2" / "serinity_mood_ml_flat_dataset_v2.csv"

LAG_ONLY_FEATURE_NAMES = [
    "avg_mood_this_week",
    "min_mood_this_week",
    "max_mood_this_week",
    "mood_std_this_week",
    "weekly_trend",
    "previous_week_avg",
    "last_2_weeks_avg",
    "last_4_weeks_avg",
    "entry_count_this_week",
    "low_mood_entry_count",
    "high_mood_entry_count",
]

BASELINE_TREND_FEATURE_NAMES = [
    "avg_mood_this_week",
    "weekly_trend",
]


@dataclass
class CandidateResult:
    model_name: str
    params: dict[str, object]
    feature_set_name: str
    feature_count: int
    weekly_rows: int
    training_samples: int
    folds: int
    baseline_mae: float | None
    model_mae: float | None
    baseline_rmse: float | None
    model_rmse: float | None
    model_r2: float | None
    accuracy_within_0_5: float | None
    train_mae: float | None
    validation_mae: float | None
    train_validation_gap: float | None
    overfit_flag: bool
    notes: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run v5 ML experiments with walk-forward validation.")
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET),
        help="Path to the v2 flat dataset CSV.",
    )
    parser.add_argument(
        "--output",
        default=str(ROOT / "reports" / "ml_experiment_results.csv"),
        help="Output CSV path for experiment results.",
    )
    parser.add_argument(
        "--save-best",
        default=str(ROOT / "models" / "serinity_v5.joblib"),
        help="Path to save best model if it beats baseline.",
    )
    return parser.parse_args()


def load_from_flat_csv(path: Path) -> list[MoodEntryRecord]:
    records: list[MoodEntryRecord] = []
    from datetime import datetime as _dt

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            row = {k.strip(): v for k, v in row.items()}
            entry_date = _dt.strptime(row["entry_date"], "%Y-%m-%d %H:%M:%S").date()
            records.append(
                MoodEntryRecord(
                    id=int(row.get("entry_id") or row.get("id") or 0),
                    user_id=row.get("user_id", "dataset-user"),
                    entry_date=entry_date,
                    moment_type=row.get("moment_type"),
                    mood_level=float(row.get("mood_level") or row.get("mood") or 3.0),
                    emotions=split_tokens(row.get("emotions", "")),
                    influences=split_tokens(row.get("influences", "")),
                )
            )
    return records


def split_tokens(value: str) -> list[str]:
    return [token.strip() for token in (value or "").split(";") if token and token.strip()]


def dataset_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def clamp_prediction(value: float, low: float = 1.0, high: float = 5.0) -> float:
    return max(low, min(high, value))


def select_top_feature_indices(train_x: list[list[float]], train_y: list[float], top_k: int | None) -> list[int] | None:
    if top_k is None:
        return None
    if not train_x:
        return None

    matrix = np.array(train_x, dtype=float)
    if matrix.shape[1] <= top_k:
        return list(range(matrix.shape[1]))

    target = np.array(train_y, dtype=float)
    target_std = float(np.std(target))
    if target_std == 0.0:
        return list(range(min(top_k, matrix.shape[1])))

    scored: list[tuple[float, int]] = []
    for idx in range(matrix.shape[1]):
        column = matrix[:, idx]
        col_std = float(np.std(column))
        if col_std == 0.0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(column, target)[0, 1])
            if not np.isfinite(corr):
                corr = 0.0
        scored.append((abs(corr), idx))

    scored.sort(reverse=True)
    return [idx for _, idx in scored[:top_k]]


def apply_feature_indices(rows: list[list[float]], indices: list[int] | None) -> list[list[float]]:
    if indices is None:
        return rows
    return [[row[i] for i in indices] for row in rows]


def apply_feature_indices_to_vector(vector: list[float], indices: list[int] | None) -> list[float]:
    if indices is None:
        return vector
    return [vector[i] for i in indices]


def build_feature_sets(feature_service: MoodFeatureService) -> dict[str, list[int] | None]:
    feature_names = feature_service.FEATURE_NAMES
    signal_names = list(feature_service.SIGNAL_KEYWORDS.keys())

    no_signal_indices = [
        idx
        for idx, name in enumerate(feature_names)
        if name not in signal_names
    ]

    return {
        "full": None,
        "top_k_12": None,
        "top_k_8": None,
        "lag_only": None,
        "no_signal_counts": no_signal_indices,
    }


def build_lag_only_vector(week, previous_weeks) -> list[float]:
    prev_week_avg = float(previous_weeks[-1].avg_mood) if previous_weeks else float(week.avg_mood)
    last_2_values = [week.avg_mood]
    if previous_weeks:
        last_2_values.append(previous_weeks[-1].avg_mood)
    last_2_avg = float(np.mean(last_2_values))

    last_4_values = [week.avg_mood]
    if previous_weeks:
        last_4_values.extend(item.avg_mood for item in previous_weeks[-3:])
    last_4_avg = float(np.mean(last_4_values))

    return [
        float(week.avg_mood),
        float(week.min_mood),
        float(week.max_mood),
        float(week.mood_std),
        float(week.weekly_trend),
        float(prev_week_avg),
        float(last_2_avg),
        float(last_4_avg),
        float(week.entry_count),
        float(week.low_mood_entry_count),
        float(week.high_mood_entry_count),
    ]


def build_lag_only_samples(weekly_rows) -> tuple[list[list[float]], list[float]]:
    x_train: list[list[float]] = []
    y_train: list[float] = []
    for index in range(1, len(weekly_rows)):
        feature_week = weekly_rows[index - 1]
        previous_weeks = weekly_rows[max(0, index - 4) : index - 1]
        x_train.append(build_lag_only_vector(feature_week, previous_weeks))
        y_train.append(float(weekly_rows[index].avg_mood))
    return x_train, y_train


def walk_forward_evaluate(
    weekly_rows,
    feature_service: MoodFeatureService,
    feature_set_name: str,
    base_feature_indices: list[int] | None,
    model_builder,
    use_lightgbm: bool,
    min_training_samples: int,
    top_k: int | None,
) -> tuple[list[float], list[float], list[float]]:
    actuals: list[float] = []
    predictions: list[float] = []
    train_maes: list[float] = []

    for test_index in range(min_training_samples + 1, len(weekly_rows)):
        train_rows = weekly_rows[:test_index]
        if feature_set_name == "lag_only":
            train_x, train_y = build_lag_only_samples(train_rows)
        else:
            train_x, train_y = feature_service.build_weekly_training_samples(train_rows)
        if len(train_x) < min_training_samples:
            continue

        if feature_set_name.startswith("top_k"):
            feature_indices = select_top_feature_indices(train_x, train_y, top_k)
        else:
            feature_indices = base_feature_indices

        train_x_sel = apply_feature_indices(train_x, feature_indices)

        model = model_builder()
        if use_lightgbm:
            # use last 10 percent for early stopping
            val_size = max(1, int(len(train_x_sel) * 0.1))
            if val_size >= len(train_x_sel):
                val_size = 1
            train_X = train_x_sel[:-val_size]
            train_Y = train_y[:-val_size]
            val_X = train_x_sel[-val_size:]
            val_Y = train_y[-val_size:]
            model.fit(train_X, train_Y, eval_set=[(val_X, val_Y)], early_stopping_rounds=25, verbose=False)
        else:
            model.fit(train_x_sel, train_y)

        train_pred = model.predict(train_x_sel)
        train_maes.append(float(mean_absolute_error(train_y, train_pred)))

        feature_week = weekly_rows[test_index - 1]
        previous_weeks = weekly_rows[max(0, test_index - 4) : test_index - 1]
        if feature_set_name == "lag_only":
            features = build_lag_only_vector(feature_week, previous_weeks)
        else:
            features = feature_service.build_weekly_feature_vector(feature_week, previous_weeks=previous_weeks)
            features = apply_feature_indices_to_vector(features, feature_indices)
        prediction = float(model.predict([features])[0])
        actual = float(weekly_rows[test_index].avg_mood)
        predictions.append(prediction)
        actuals.append(actual)

    return actuals, predictions, train_maes


def compute_metrics(actuals: list[float], predictions: list[float]) -> dict[str, float | None]:
    if not actuals:
        return {
            "mae": None,
            "rmse": None,
            "r2": None,
            "accuracy": None,
        }
    mae = float(mean_absolute_error(actuals, predictions))
    rmse = float(sqrt(mean_squared_error(actuals, predictions)))
    r2 = float(r2_score(actuals, predictions)) if len(actuals) > 1 else None
    accuracy = float(sum(abs(a - p) <= 0.5 for a, p in zip(actuals, predictions)) / len(actuals))
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "accuracy": accuracy,
    }


def feature_set_rank(name: str) -> int:
    order = {
        "baseline_with_trend": 0,
        "lag_only": 1,
        "no_signal_counts": 2,
        "top_k_8": 3,
        "top_k_12": 4,
        "full": 5,
    }
    return order.get(name, 10)


def model_rank(name: str) -> int:
    order = {
        "baseline_with_trend": 0,
        "RandomForest": 1,
        "GradientBoosting": 2,
        "HistGradientBoosting": 3,
        "LightGBM": 4,
    }
    return order.get(name, 10)


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    save_best_path = Path(args.save_best).expanduser().resolve()

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        raise SystemExit(1)

    feature_service = MoodFeatureService()
    feature_sets = build_feature_sets(feature_service)

    entries = load_from_flat_csv(dataset_path)
    weekly_rows = feature_service.aggregate_by_iso_week(entries)
    x_all, y_all = feature_service.build_weekly_training_samples(weekly_rows)
    x_all_lag_only, _ = build_lag_only_samples(weekly_rows)

    weekly_rows_count = len(weekly_rows)
    training_samples = len(x_all)
    min_training_samples = 6

    # Baseline metrics
    baseline_actuals = []
    baseline_predictions = []
    for test_index in range(min_training_samples + 1, len(weekly_rows)):
        baseline_pred = float(weekly_rows[test_index - 1].avg_mood)
        actual = float(weekly_rows[test_index].avg_mood)
        baseline_predictions.append(baseline_pred)
        baseline_actuals.append(actual)

    baseline_metrics = compute_metrics(baseline_actuals, baseline_predictions)

    baseline_trend_actuals: list[float] = []
    baseline_trend_predictions: list[float] = []
    for test_index in range(min_training_samples + 1, len(weekly_rows)):
        week = weekly_rows[test_index - 1]
        prediction = clamp_prediction(float(week.avg_mood) + 0.3 * float(week.weekly_trend))
        baseline_trend_predictions.append(prediction)
        baseline_trend_actuals.append(float(weekly_rows[test_index].avg_mood))

    baseline_trend_metrics = compute_metrics(baseline_trend_actuals, baseline_trend_predictions)

    # LightGBM availability
    use_lightgbm = False
    LGBMRegressor = None
    try:
        from lightgbm import LGBMRegressor as _LGBMRegressor

        LGBMRegressor = _LGBMRegressor
        use_lightgbm = True
    except Exception:
        print("LightGBM is not installed. Run: pip install lightgbm")

    run_id = uuid4().hex
    timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    results: list[CandidateResult] = []

    # Baseline row
    results.append(
        CandidateResult(
            model_name="Baseline",
            params={},
            feature_set_name="baseline",
            feature_count=0,
            weekly_rows=weekly_rows_count,
            training_samples=training_samples,
            folds=len(baseline_actuals),
            baseline_mae=baseline_metrics["mae"],
            model_mae=baseline_metrics["mae"],
            baseline_rmse=baseline_metrics["rmse"],
            model_rmse=baseline_metrics["rmse"],
            model_r2=None,
            accuracy_within_0_5=baseline_metrics["accuracy"],
            train_mae=None,
            validation_mae=baseline_metrics["mae"],
            train_validation_gap=None,
            overfit_flag=False,
            notes="Baseline: predict next week using current week average mood.",
        )
    )

    results.append(
        CandidateResult(
            model_name="baseline_with_trend",
            params={"trend_weight": 0.3},
            feature_set_name="baseline_with_trend",
            feature_count=len(BASELINE_TREND_FEATURE_NAMES),
            weekly_rows=weekly_rows_count,
            training_samples=training_samples,
            folds=len(baseline_trend_actuals),
            baseline_mae=baseline_metrics["mae"],
            model_mae=baseline_trend_metrics["mae"],
            baseline_rmse=baseline_metrics["rmse"],
            model_rmse=baseline_trend_metrics["rmse"],
            model_r2=baseline_trend_metrics["r2"],
            accuracy_within_0_5=baseline_trend_metrics["accuracy"],
            train_mae=None,
            validation_mae=baseline_trend_metrics["mae"],
            train_validation_gap=None,
            overfit_flag=False,
            notes="Baseline with trend: avg_mood + 0.3 * weekly_trend (clamped 1-5).",
        )
    )

    candidate_groups = [
        (
            "RandomForest",
            RandomForestRegressor,
            [
                {"n_estimators": 150, "max_depth": 3, "min_samples_leaf": 5, "random_state": 42},
                {"n_estimators": 250, "max_depth": 4, "min_samples_leaf": 6, "random_state": 42},
            ],
            False,
        ),
        (
            "GradientBoosting",
            GradientBoostingRegressor,
            [
                {"n_estimators": 150, "learning_rate": 0.02, "max_depth": 2, "random_state": 42},
                {"n_estimators": 250, "learning_rate": 0.03, "max_depth": 3, "random_state": 42},
            ],
            False,
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingRegressor,
            [
                {"max_iter": 150, "learning_rate": 0.02, "max_leaf_nodes": 7, "l2_regularization": 0.5, "random_state": 42},
                {"max_iter": 250, "learning_rate": 0.03, "max_leaf_nodes": 15, "l2_regularization": 0.5, "random_state": 42},
            ],
            False,
        ),
    ]

    if use_lightgbm and LGBMRegressor is not None:
        candidate_groups.append(
            (
                "LightGBM",
                LGBMRegressor,
                [
                    {
                        "objective": "regression",
                        "max_depth": 2,
                        "num_leaves": 7,
                        "learning_rate": 0.01,
                        "n_estimators": 400,
                        "subsample": 0.7,
                        "colsample_bytree": 0.7,
                        "min_child_samples": 20,
                        "reg_alpha": 0.2,
                        "reg_lambda": 0.5,
                        "random_state": 42,
                    },
                    {
                        "objective": "regression",
                        "max_depth": 3,
                        "num_leaves": 15,
                        "learning_rate": 0.02,
                        "n_estimators": 600,
                        "subsample": 0.7,
                        "colsample_bytree": 0.7,
                        "min_child_samples": 20,
                        "reg_alpha": 0.1,
                        "reg_lambda": 0.5,
                        "random_state": 42,
                    },
                ],
                True,
            )
        )

    for model_name, model_cls, param_grid, is_lightgbm in candidate_groups:
        for params in param_grid:
            for feature_set_name, base_indices in feature_sets.items():
                top_k = None
                if feature_set_name == "top_k_12":
                    top_k = 12
                elif feature_set_name == "top_k_8":
                    top_k = 8

                def model_builder():
                    return model_cls(**params)

                actuals, predictions, train_maes = walk_forward_evaluate(
                    weekly_rows=weekly_rows,
                    feature_service=feature_service,
                    feature_set_name=feature_set_name,
                    base_feature_indices=base_indices,
                    model_builder=model_builder,
                    use_lightgbm=is_lightgbm,
                    min_training_samples=min_training_samples,
                    top_k=top_k,
                )

                metrics = compute_metrics(actuals, predictions)
                train_mae = float(np.mean(train_maes)) if train_maes else None
                validation_mae = metrics["mae"]
                train_validation_gap = None
                if train_mae is not None and validation_mae is not None:
                    train_validation_gap = float(validation_mae - train_mae)

                overfit_flag = False
                if train_mae is not None and validation_mae is not None:
                    if validation_mae > train_mae * 1.8:
                        overfit_flag = True
                if baseline_metrics["mae"] is not None and validation_mae is not None:
                    if validation_mae > baseline_metrics["mae"]:
                        overfit_flag = True
                if metrics["r2"] is not None and metrics["r2"] < -0.1:
                    overfit_flag = True

                if feature_set_name == "lag_only":
                    feature_count = len(LAG_ONLY_FEATURE_NAMES)
                elif feature_set_name.startswith("top_k"):
                    feature_count = min(top_k or 0, len(feature_service.FEATURE_NAMES))
                elif base_indices is None:
                    feature_count = len(feature_service.FEATURE_NAMES)
                else:
                    feature_count = len(base_indices)

                notes = ""
                if feature_set_name == "lag_only":
                    notes = "Lag-only uses weekly mood stats and lag averages from prior weeks."
                elif feature_set_name == "no_signal_counts":
                    notes = "Signal count features removed."
                elif feature_set_name.startswith("top_k"):
                    notes = "Top-k selected within each training fold."

                results.append(
                    CandidateResult(
                        model_name=model_name,
                        params=params,
                        feature_set_name=feature_set_name,
                        feature_count=feature_count,
                        weekly_rows=weekly_rows_count,
                        training_samples=training_samples,
                        folds=len(actuals),
                        baseline_mae=baseline_metrics["mae"],
                        model_mae=metrics["mae"],
                        baseline_rmse=baseline_metrics["rmse"],
                        model_rmse=metrics["rmse"],
                        model_r2=metrics["r2"],
                        accuracy_within_0_5=metrics["accuracy"],
                        train_mae=train_mae,
                        validation_mae=validation_mae,
                        train_validation_gap=train_validation_gap,
                        overfit_flag=overfit_flag,
                        notes=notes,
                    )
                )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "run_id",
                "timestamp",
                "dataset_path",
                "model_name",
                "params",
                "feature_set_name",
                "feature_count",
                "weekly_rows",
                "training_samples",
                "folds",
                "baseline_mae",
                "model_mae",
                "baseline_rmse",
                "model_rmse",
                "model_r2",
                "accuracy_within_0_5",
                "train_mae",
                "validation_mae",
                "train_validation_gap",
                "overfit_flag",
                "notes",
            ]
        )
        for row in results:
            writer.writerow(
                [
                    run_id,
                    timestamp,
                    str(dataset_path),
                    row.model_name,
                    json.dumps(row.params, sort_keys=True),
                    row.feature_set_name,
                    row.feature_count,
                    row.weekly_rows,
                    row.training_samples,
                    row.folds,
                    row.baseline_mae,
                    row.model_mae,
                    row.baseline_rmse,
                    row.model_rmse,
                    row.model_r2,
                    row.accuracy_within_0_5,
                    row.train_mae,
                    row.validation_mae,
                    row.train_validation_gap,
                    row.overfit_flag,
                    row.notes,
                ]
            )

    print(f"Saved experiment results to: {output_path}")

    # Select best model
    baseline_mae = baseline_metrics["mae"]
    baseline_with_trend = next(
        (row for row in results if row.model_name == "baseline_with_trend"),
        None,
    )

    ml_candidates = [
        row
        for row in results
        if row.model_name not in ("Baseline", "baseline_with_trend")
        and row.model_mae is not None
    ]

    eligible = [
        row
        for row in ([baseline_with_trend] if baseline_with_trend else []) + ml_candidates
        if row is not None
        and row.model_mae is not None
        and not row.overfit_flag
        and baseline_mae is not None
        and row.model_mae <= baseline_mae
    ]

    selected_reason = ""
    if eligible:
        best_mae = min(row.model_mae for row in eligible if row.model_mae is not None)
        close_candidates = [
            row
            for row in eligible
            if row.model_mae is not None and row.model_mae <= best_mae + 0.03
        ]
        best = sorted(
            close_candidates,
            key=lambda row: (model_rank(row.model_name), feature_set_rank(row.feature_set_name), row.model_mae or float("inf")),
        )[0]
        selected_reason = "Selected lowest walk-forward MAE among non-overfit candidates; tie-break by model simplicity."
    else:
        if baseline_with_trend is None:
            print("No baseline_with_trend candidate available; no model saved.")
            return
        best = baseline_with_trend
        selected_reason = "All ML models were overfitted or worse than baseline; selected baseline_with_trend fallback."

    # Train best model on full dataset
    feature_set_name = best.feature_set_name
    base_indices = feature_sets.get(feature_set_name)
    if feature_set_name == "top_k_12":
        top_k = 12
    elif feature_set_name == "top_k_8":
        top_k = 8
    else:
        top_k = None

    if feature_set_name == "baseline_with_trend":
        feature_indices = None
        train_x_full = []
    elif feature_set_name == "lag_only":
        feature_indices = None
        train_x_full = x_all_lag_only
    elif feature_set_name.startswith("top_k"):
        feature_indices = select_top_feature_indices(x_all, y_all, top_k)
        train_x_full = apply_feature_indices(x_all, feature_indices)
    else:
        feature_indices = base_indices
        train_x_full = apply_feature_indices(x_all, feature_indices)

    save_best_path.parent.mkdir(parents=True, exist_ok=True)
    if best.model_name == "baseline_with_trend":
        payload = {
            "model": "baseline_with_trend",
            "trend_weight": 0.3,
            "feature_set_name": feature_set_name,
        }
        joblib.dump(payload, save_best_path)
    else:
        best_model_cls = None
        best_params = best.params
        if best.model_name == "RandomForest":
            best_model_cls = RandomForestRegressor
        elif best.model_name == "GradientBoosting":
            best_model_cls = GradientBoostingRegressor
        elif best.model_name == "HistGradientBoosting":
            best_model_cls = HistGradientBoostingRegressor
        elif best.model_name == "LightGBM" and use_lightgbm and LGBMRegressor is not None:
            best_model_cls = LGBMRegressor

        if best_model_cls is None:
            print("Best model class unavailable; skipping save.")
            return

        final_model = best_model_cls(**best_params)
        final_model.fit(train_x_full, y_all)
        payload = {
            "model": final_model,
            "feature_indices": feature_indices,
            "feature_set_name": feature_set_name,
        }
        joblib.dump(payload, save_best_path)

    rejected_models_summary = []
    for row in results:
        if row.model_name == "Baseline" or row == best:
            continue
        reasons = []
        if row.model_mae is None:
            reasons.append("no_metrics")
        if row.overfit_flag:
            reasons.append("overfit_flag")
        if baseline_mae is not None and row.model_mae is not None and row.model_mae > baseline_mae:
            reasons.append("worse_than_baseline")
        if reasons:
            rejected_models_summary.append(
                {
                    "model_name": row.model_name,
                    "feature_set_name": row.feature_set_name,
                    "model_mae": row.model_mae,
                    "overfit_flag": row.overfit_flag,
                    "reasons": reasons,
                }
            )

    metadata = {
        "model_name": "serinity_v5",
        "selected_model": best.model_name,
        "selected_parameters": best.params,
        "selected_feature_set": feature_set_name,
        "feature_names": (
            BASELINE_TREND_FEATURE_NAMES
            if feature_set_name == "baseline_with_trend"
            else LAG_ONLY_FEATURE_NAMES
            if feature_set_name == "lag_only"
            else [feature_service.FEATURE_NAMES[idx] for idx in feature_indices]
            if feature_indices is not None
            else feature_service.FEATURE_NAMES
        ),
        "dataset_path": str(dataset_path),
        "dataset_hash": dataset_hash(dataset_path),
        "train_evaluation_date": timestamp,
        "walk_forward_metrics": {
            "model_mae": best.model_mae,
            "model_rmse": best.model_rmse,
            "model_r2": best.model_r2,
            "accuracy_within_0_5": best.accuracy_within_0_5,
            "train_mae": best.train_mae,
            "validation_mae": best.validation_mae,
            "train_validation_gap": best.train_validation_gap,
        },
        "baseline_metrics": {
            "baseline_mae": baseline_metrics["mae"],
            "baseline_rmse": baseline_metrics["rmse"],
        },
        "baseline_comparison": {
            "baseline_mae": baseline_metrics["mae"],
            "selected_mae": best.model_mae,
            "mae_delta": (best.model_mae - baseline_metrics["mae"]) if best.model_mae is not None and baseline_metrics["mae"] is not None else None,
        },
        "overfit_flag": best.overfit_flag,
        "selected_reason": selected_reason,
        "rejected_models_summary": rejected_models_summary,
        "warning": "Wellness prediction prototype; not a medical diagnosis.",
    }
    metadata_path = save_best_path.with_name("serinity_v5_metadata.json")
    with metadata_path.open("w", encoding="utf-8") as meta_file:
        json.dump(metadata, meta_file, indent=2)

    print(f"Saved best model to: {save_best_path}")
    print(f"Saved metadata to: {metadata_path}")


if __name__ == "__main__":
    main()
