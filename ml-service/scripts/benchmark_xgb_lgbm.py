#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from itertools import product
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.mood_feature_service import MoodFeatureService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark XGBoost and LightGBM on mood data")
    parser.add_argument("--dataset", choices=["daily", "flat"], default="daily")
    parser.add_argument("--path", default=None)
    parser.add_argument("--save-dir", default="ml-service/reports/xgb_lgbm_benchmark")
    return parser.parse_args()


def resolve_dataset_path(dataset_name: str, explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        return path
    parent_datasets = ROOT.parent / "datasets"
    local_datasets = ROOT / "datasets"
    filename = "serinity_mood_ml_daily_dataset.csv" if dataset_name == "daily" else "serinity_mood_ml_flat_dataset.csv"
    for folder in (parent_datasets, local_datasets):
        candidate = folder / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not locate {filename}. Pass --path if needed.")


def load_from_daily_csv(path: Path):
    from app.schemas.mood_entry_schema import MoodEntryRecord

    records = []
    synthetic_id = 1
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            entry_date = datetime.strptime(row["date"], "%Y-%m-%d").date()
            avg_mood = float(row.get("avg_mood_level") or row.get("avg_mood") or 3.0)
            entry_count = max(1, int(float(row.get("entry_count", 1))))
            emotions = [token.strip() for token in (row.get("daily_emotions") or "").split(";") if token.strip()]
            influences = [token.strip() for token in (row.get("daily_influences") or "").split(";") if token.strip()]
            records.append(MoodEntryRecord(id=synthetic_id, user_id="dataset-user", entry_date=entry_date, moment_type="DAY", mood_level=avg_mood, emotions=emotions, influences=influences))
            synthetic_id += 1
            for _ in range(entry_count - 1):
                records.append(MoodEntryRecord(id=synthetic_id, user_id="dataset-user", entry_date=entry_date, moment_type="MOMENT", mood_level=avg_mood, emotions=emotions, influences=influences))
                synthetic_id += 1
    return records


def walk_forward_eval(weekly_rows, feature_service, estimator_factory, min_training_samples=6):
    actuals = []
    preds = []
    for test_index in range(min_training_samples + 1, len(weekly_rows)):
        train_rows = weekly_rows[:test_index]
        x_train, y_train = feature_service.build_weekly_training_samples(train_rows)
        if len(x_train) < min_training_samples:
            continue
        est = estimator_factory()
        est.fit(x_train, y_train)
        feature_week = weekly_rows[test_index - 1]
        previous_weeks = weekly_rows[max(0, test_index - 4) : test_index - 1]
        features = feature_service.build_weekly_feature_vector(feature_week, previous_weeks=previous_weeks)
        pred = float(est.predict([features])[0])
        actual = float(weekly_rows[test_index].avg_mood)
        preds.append(pred)
        actuals.append(actual)
    if not actuals:
        return None
    return {
        "mae": mean_absolute_error(actuals, preds),
        "rmse": mean_squared_error(actuals, preds) ** 0.5,
        "r2": r2_score(actuals, preds) if len(actuals) > 1 else None,
        "acc": sum(abs(a - p) <= 0.5 for a, p in zip(actuals, preds)) / len(actuals),
        "n": len(actuals),
    }


def safe_imports():
    try:
        from xgboost import XGBRegressor
    except Exception as exc:
        XGBRegressor = None
        xgb_error = exc
    else:
        xgb_error = None

    try:
        from lightgbm import LGBMRegressor
    except Exception as exc:
        LGBMRegressor = None
        lgb_error = exc
    else:
        lgb_error = None

    return XGBRegressor, LGBMRegressor, xgb_error, lgb_error


def manual_grid_search(model_factory, param_grid: dict[str, list], X, y, cv: TimeSeriesSplit):
    keys = list(param_grid.keys())
    best_params = None
    best_score = None
    for values in product(*[param_grid[key] for key in keys]):
        params = dict(zip(keys, values))
        fold_scores = []
        for train_idx, val_idx in cv.split(X):
            est = model_factory(**params)
            est.fit(X[train_idx], y[train_idx])
            pred = est.predict(X[val_idx])
            fold_scores.append(mean_absolute_error(y[val_idx], pred))
        score = float(np.mean(fold_scores))
        if best_score is None or score < best_score:
            best_score = score
            best_params = params
    return best_params, best_score


def main() -> None:
    args = parse_args()
    dataset_path = resolve_dataset_path(args.dataset, args.path)
    feature_service = MoodFeatureService()
    entries = load_from_daily_csv(dataset_path)
    weekly_rows = feature_service.aggregate_by_iso_week(entries)
    x_train, y_train = feature_service.build_weekly_training_samples(weekly_rows)
    x_train = np.array(x_train)

    XGBRegressor, LGBMRegressor, xgb_error, lgb_error = safe_imports()
    results = []

    if XGBRegressor is not None:
        xgb_params, xgb_score = manual_grid_search(
            lambda **params: XGBRegressor(
                objective="reg:squarederror",
                random_state=42,
                n_estimators=200,
                tree_method="hist",
                **params,
            ),
            {
                "max_depth": [2, 3],
                "learning_rate": [0.03, 0.05],
                "subsample": [0.7, 1.0],
                "colsample_bytree": [0.7, 1.0],
            },
            x_train,
            np.array(y_train),
            TimeSeriesSplit(n_splits=min(5, max(2, len(x_train) - 2))),
        )
        xgb_model = XGBRegressor(objective="reg:squarederror", random_state=42, n_estimators=200, tree_method="hist", **xgb_params)
        xgb_model.fit(x_train, y_train)
        xgb_eval = walk_forward_eval(weekly_rows, feature_service, lambda: xgb_model)
        results.append(("xgboost", xgb_params, xgb_score, xgb_eval, xgb_error))
    else:
        results.append(("xgboost", None, None, None, xgb_error))

    if LGBMRegressor is not None:
        lgb_params, lgb_score = manual_grid_search(
            lambda **params: LGBMRegressor(random_state=42, verbosity=-1, **params),
            {
                "n_estimators": [100, 200],
                "learning_rate": [0.03, 0.05],
                "max_depth": [2, 3],
                "num_leaves": [7, 15],
                "min_child_samples": [5, 10],
                "subsample": [0.7, 1.0],
                "colsample_bytree": [0.7, 1.0],
            },
            x_train,
            np.array(y_train),
            TimeSeriesSplit(n_splits=min(5, max(2, len(x_train) - 2))),
        )
        lgb_model = LGBMRegressor(random_state=42, verbosity=-1, **lgb_params)
        lgb_model.fit(x_train, y_train)
        lgb_eval = walk_forward_eval(weekly_rows, feature_service, lambda: lgb_model)
        results.append(("lightgbm", lgb_params, lgb_score, lgb_eval, lgb_error))
    else:
        results.append(("lightgbm", None, None, None, lgb_error))

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    for name, best_params, cv_mae, wf_eval, err in results:
        report.append(f"{name}: params={best_params}, cv_mae={cv_mae}, wf={wf_eval}, import_error={err}")
    report_text = "\n".join(report)
    (out_dir / "benchmark_summary.txt").write_text(report_text, encoding="utf-8")
    print(report_text)


if __name__ == "__main__":
    main()
