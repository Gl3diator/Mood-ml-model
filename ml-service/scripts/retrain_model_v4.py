#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
import joblib

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.mood_feature_service import MoodFeatureService


def parse_args():
    parser = argparse.ArgumentParser(description="Retrain model v4 with feature selection and stronger regularization")
    parser.add_argument("--dataset", choices=["daily", "flat"], default="daily")
    parser.add_argument("--path", default=None)
    parser.add_argument("--save-model", default="ml-service/models/serinity_v4.joblib")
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
            emotions = (row.get("daily_emotions") or "").split(";")
            influences = (row.get("daily_influences") or "").split(";")
            records.append(MoodEntryRecord(id=synthetic_id, user_id="dataset-user", entry_date=entry_date, moment_type="DAY", mood_level=avg_mood, emotions=emotions, influences=influences))
            synthetic_id += 1
            for _ in range(entry_count - 1):
                records.append(MoodEntryRecord(id=synthetic_id, user_id="dataset-user", entry_date=entry_date, moment_type="MOMENT", mood_level=avg_mood, emotions=emotions, influences=influences))
                synthetic_id += 1
    return records


def walk_forward_eval_with_indices(weekly_rows, feature_service, model_factory, selected_indices, min_training_samples=6):
    actuals = []
    preds = []
    for test_index in range(min_training_samples + 1, len(weekly_rows)):
        train_rows = weekly_rows[:test_index]
        X_train, y_train = feature_service.build_weekly_training_samples(train_rows)
        if len(X_train) < min_training_samples:
            continue
        X_train = np.array(X_train)[:, selected_indices]
        est = model_factory()
        est.fit(X_train, y_train)

        feature_week = weekly_rows[test_index - 1]
        previous_weeks = weekly_rows[max(0, test_index - 4) : test_index - 1]
        features = np.array(feature_service.build_weekly_feature_vector(feature_week, previous_weeks=previous_weeks))[selected_indices]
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
        "preds": preds,
        "actuals": actuals,
    }


def main():
    args = parse_args()
    dataset_path = resolve_dataset_path(args.dataset, args.path)
    feature_service = MoodFeatureService()
    entries = load_from_daily_csv(dataset_path)
    weekly_rows = feature_service.aggregate_by_iso_week(entries)

    X_list, y = feature_service.build_weekly_training_samples(weekly_rows)
    X = np.array(X_list)
    print(f"Weekly rows: {len(weekly_rows)}, samples: {len(X)}")

    # Step 1: quick low-complexity RF to compute feature importances
    rf = RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=5, random_state=42)
    rf.fit(X, y)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]

    # choose top features that cover 95% importance or at most top 20
    cum = np.cumsum(importances[indices])
    k = int(np.searchsorted(cum, 0.95) + 1)
    k = min(k, 20)
    selected_indices = sorted(indices[:k])
    selected_names = [feature_service.FEATURE_NAMES[i] for i in selected_indices]
    print(f"Selected top {k} features: {selected_names}")

    # Step 2: Grid search with stronger regularization (shallower trees, subsample)
    tscv = TimeSeriesSplit(n_splits=min(5, max(2, len(X) - 2)))
    gb = GradientBoostingRegressor(random_state=42)
    param_grid = {
        "n_estimators": [100, 200],
        "learning_rate": [0.01, 0.03],
        "max_depth": [2, 3],
        "subsample": [0.7, 1.0],
    }
    gs = GridSearchCV(gb, param_grid, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=2)
    # use reduced feature set for CV
    X_sel = X[:, selected_indices]
    gs.fit(X_sel, y)
    print("GridSearch best params:", gs.best_params_, "best MAE:", -gs.best_score_)

    best = gs.best_estimator_

    # Step 3: walk-forward evaluate best estimator using selected features
    def model_factory():
        return GradientBoostingRegressor(**gs.best_params_, random_state=42)

    wf = walk_forward_eval_with_indices(weekly_rows, feature_service, model_factory, selected_indices)
    print("Walk-forward evaluation (v4):", wf)

    # Train final on all data and save
    best.fit(X_sel, y)
    out = Path(args.save_model)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best, "training_samples": len(X), "weekly_rows": len(weekly_rows), "selected_indices": selected_indices}, out)
    print(f"Saved model v4 to: {out}")

    # Diagnostics: predicted vs actual and residuals from walk-forward
    if wf is not None:
        preds = wf["preds"]
        actuals = wf["actuals"]
        plt.figure()
        plt.scatter(actuals, preds, alpha=0.7)
        plt.plot([min(actuals), max(actuals)], [min(actuals), max(actuals)], color="k", linestyle="--")
        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title("Predicted vs Actual (v4)")
        plt.savefig(out.parent / "predicted_vs_actual_v4.png")

        plt.figure()
        residuals = np.array(actuals) - np.array(preds)
        plt.hist(residuals, bins=20)
        plt.title("Residuals (v4)")
        plt.savefig(out.parent / "residuals_v4.png")


if __name__ == "__main__":
    main()
