#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from math import sqrt
from pathlib import Path
import joblib

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, learning_curve
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.mood_feature_service import MoodFeatureService
from app.services.mood_weekly_model import WeeklyMoodModelRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and tune model v3 (reduced complexity + time-series CV)")
    parser.add_argument("--dataset", choices=["daily", "flat"], default="daily")
    parser.add_argument("--path", default=None)
    parser.add_argument("--save-model", default="ml-service/models/serinity_v3.joblib")
    return parser.parse_args()


def resolve_dataset_path(dataset_name: str, explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        return path

    parent_datasets = ROOT.parent / "datasets"
    local_datasets = ROOT / "datasets"
    filename = (
        "serinity_mood_ml_daily_dataset.csv"
        if dataset_name == "daily"
        else "serinity_mood_ml_flat_dataset.csv"
    )

    for folder in (parent_datasets, local_datasets):
        candidate = folder / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not locate {filename}. Expected in {parent_datasets} or {local_datasets}, or pass --path."
    )


def load_from_daily_csv(path: Path):
    from app.schemas.mood_entry_schema import MoodEntryRecord

    records: list[MoodEntryRecord] = []
    synthetic_id = 1
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            entry_date = datetime.strptime(row["date"], "%Y-%m-%d").date()
            avg_mood = float(row.get("avg_mood_level") or row.get("avg_mood") or 3.0)
            entry_count = max(1, int(float(row.get("entry_count", 1))))
            emotions = split_tokens(row.get("daily_emotions", ""))
            influences = split_tokens(row.get("daily_influences", ""))

            records.append(
                MoodEntryRecord(
                    id=synthetic_id,
                    user_id="dataset-user",
                    entry_date=entry_date,
                    moment_type="DAY",
                    mood_level=avg_mood,
                    emotions=emotions,
                    influences=influences,
                )
            )
            synthetic_id += 1

            for _ in range(entry_count - 1):
                records.append(
                    MoodEntryRecord(
                        id=synthetic_id,
                        user_id="dataset-user",
                        entry_date=entry_date,
                        moment_type="MOMENT",
                        mood_level=avg_mood,
                        emotions=emotions,
                        influences=influences,
                    )
                )
                synthetic_id += 1
    return records


def split_tokens(value: str) -> list[str]:
    return [token.strip() for token in (value or "").split(";") if token.strip()]


def evaluate_walk_forward_with_estimator(weekly_rows, feature_service, estimator_factory, min_training_samples=6):
    actuals = []
    preds = []
    for test_index in range(min_training_samples + 1, len(weekly_rows)):
        train_rows = weekly_rows[:test_index]
        train_x, train_y = feature_service.build_weekly_training_samples(train_rows)
        if len(train_x) < min_training_samples:
            continue
        est = estimator_factory()
        est.fit(train_x, train_y)

        feature_week = weekly_rows[test_index - 1]
        previous_weeks = weekly_rows[max(0, test_index - 4) : test_index - 1]
        features = feature_service.build_weekly_feature_vector(feature_week, previous_weeks=previous_weeks)
        pred = float(est.predict([features])[0])
        actual = float(weekly_rows[test_index].avg_mood)
        preds.append(pred)
        actuals.append(actual)

    if not actuals:
        return None
    mae = mean_absolute_error(actuals, preds)
    rmse = sqrt(mean_squared_error(actuals, preds))
    r2 = r2_score(actuals, preds) if len(actuals) > 1 else None
    acc = sum(abs(a - p) <= 0.5 for a, p in zip(actuals, preds)) / len(actuals)
    return {"mae": mae, "rmse": rmse, "r2": r2, "acc": acc, "preds": preds, "actuals": actuals}


def plot_learning_curve(estimator, X, y, cv, save_path: Path):
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, scoring="neg_mean_absolute_error", train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=1
    )
    train_scores = -train_scores
    test_scores = -test_scores
    train_mean = np.mean(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)

    plt.figure()
    plt.plot(train_sizes, train_mean, label="Train MAE")
    plt.plot(train_sizes, test_mean, label="CV MAE")
    plt.xlabel("Training examples")
    plt.ylabel("MAE")
    plt.legend()
    plt.grid(True)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def main():
    args = parse_args()
    feature_service = MoodFeatureService()
    dataset_path = resolve_dataset_path(args.dataset, args.path)
    entries = load_from_daily_csv(dataset_path)
    weekly_rows = feature_service.aggregate_by_iso_week(entries)

    X, y = feature_service.build_weekly_training_samples(weekly_rows)
    print(f"Weekly rows: {len(weekly_rows)}, samples: {len(X)}")

    # Baseline reduced-complexity RandomForest
    baseline = RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=4, random_state=42)
    baseline_eval = evaluate_walk_forward_with_estimator(weekly_rows, feature_service, lambda: RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=4, random_state=42))
    print("Baseline reduced RF evaluation:")
    print(baseline_eval)

    # TimeSeriesSplit for CV
    n_splits = min(5, max(2, len(X) - 2))
    tscv = TimeSeriesSplit(n_splits=n_splits)

    # Grid search RandomForest
    rf = RandomForestRegressor(random_state=42)
    rf_param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [3, 5],
        "min_samples_leaf": [2, 4],
    }
    print("Running GridSearchCV for RandomForest...")
    rf_gs = GridSearchCV(rf, rf_param_grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=2)
    rf_gs.fit(X, y)
    print("RF best params:", rf_gs.best_params_, "best score:", -rf_gs.best_score_)

    # Grid search GradientBoosting
    gb = GradientBoostingRegressor(random_state=42)
    gb_param_grid = {
        "n_estimators": [100, 200],
        "learning_rate": [0.01, 0.05],
        "max_depth": [3, 5],
    }
    print("Running GridSearchCV for GradientBoosting...")
    gb_gs = GridSearchCV(gb, gb_param_grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=2)
    gb_gs.fit(X, y)
    print("GB best params:", gb_gs.best_params_, "best score:", -gb_gs.best_score_)

    # Evaluate best estimators with walk-forward
    best_rf = rf_gs.best_estimator_
    best_gb = gb_gs.best_estimator_
    rf_eval = evaluate_walk_forward_with_estimator(weekly_rows, feature_service, lambda: rf_gs.best_estimator_)
    gb_eval = evaluate_walk_forward_with_estimator(weekly_rows, feature_service, lambda: gb_gs.best_estimator_)
    print("RF walk-forward:", rf_eval)
    print("GB walk-forward:", gb_eval)

    # Choose best by validation MAE
    candidates = [("rf", rf_eval, best_rf), ("gb", gb_eval, best_gb)]
    candidates = [c for c in candidates if c[1] is not None]
    if not candidates:
        print("No valid candidates found.")
        return
    best = min(candidates, key=lambda t: t[1]["mae"])
    name, best_eval, best_estimator = best
    print(f"Selected best: {name} with MAE {best_eval['mae']:.3f}")

    # Train on all data and save model v3
    best_estimator.fit(X, y)
    out_path = Path(args.save_model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_estimator, "training_samples": len(X), "weekly_rows": len(weekly_rows)}, out_path)
    print(f"Saved model v3 to: {out_path}")

    # Learning curve plot
    lc_path = out_path.parent / "learning_curve_v3.png"
    plot_learning_curve(best_estimator, X, y, cv=tscv, save_path=lc_path)
    print(f"Learning curve saved to: {lc_path}")

    # Basic feature leakage check: ensure no feature name contains 'future' or 'next'
    try:
        feature_names = getattr(feature_service, "FEATURE_NAMES", None) or getattr(feature_service.__class__, "FEATURE_NAMES", [])
    except Exception:
        feature_names = []
    leakage_flags = [name for name in feature_names if any(tok in name.lower() for tok in ("future", "next", "target"))]
    print("Feature leakage heuristic flags:", leakage_flags)


if __name__ == "__main__":
    main()
