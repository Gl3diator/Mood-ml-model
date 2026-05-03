#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas.mood_entry_schema import MoodEntryRecord
from app.services.mood_feature_service import MoodFeatureService
from app.services.mood_weekly_model import WeeklyMoodModelRunner
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose overfitting for weekly model")
    parser.add_argument("--dataset", choices=["daily", "flat"], default="daily")
    parser.add_argument("--path", default=None)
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


def load_from_daily_csv(path: Path) -> list[MoodEntryRecord]:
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


def main() -> None:
    args = parse_args()
    feature_service = MoodFeatureService()
    runner = WeeklyMoodModelRunner(feature_service=feature_service, random_state=42, min_training_samples=6)

    dataset_path = resolve_dataset_path(args.dataset, args.path)
    entries = load_from_daily_csv(dataset_path)
    weekly_rows = feature_service.aggregate_by_iso_week(entries)

    # Walk-forward evaluation
    eval_result = runner.evaluate_walk_forward(weekly_rows)

    # Train final model on all training samples and compute in-sample metrics
    x_train, y_train = feature_service.build_weekly_training_samples(weekly_rows)
    trained = runner.train_from_weekly_rows(weekly_rows)
    train_preds = list(trained.model.predict(x_train))

    mae_train = float(mean_absolute_error(y_train, train_preds))
    rmse_train = float(sqrt(mean_squared_error(y_train, train_preds)))
    r2_train = float(r2_score(y_train, train_preds)) if len(y_train) > 1 else None

    print("=== Overfitting diagnostic ===")
    print(f"Dataset: {dataset_path}")
    print(f"Weekly rows: {len(weekly_rows)}")
    print(f"Training samples (used to fit final model): {len(x_train)}")
    print("")
    if eval_result.mae is not None:
        print("-- Walk-forward (validation) metrics --")
        print(f"Validation MAE: {eval_result.mae:.3f}")
        print(f"Validation RMSE: {eval_result.rmse:.3f}")
        print(f"Validation R2:  {eval_result.r2:.3f}" if eval_result.r2 is not None else "Validation R2: n/a")
        print(f"Validation accuracy within 0.5: {eval_result.accuracy_within_half_point:.1%}")
    else:
        print("Not enough data for walk-forward validation.")

    print("")
    print("-- In-sample (training) metrics --")
    print(f"Train MAE: {mae_train:.3f}")
    print(f"Train RMSE: {rmse_train:.3f}")
    print(f"Train R2:  {r2_train:.3f}" if r2_train is not None else "Train R2: n/a")

    # Simple heuristic check
    verdict = assess_overfitting(r2_train, eval_result.r2, mae_train, eval_result.mae)
    print("")
    print(f"Verdict: {verdict}")


def assess_overfitting(r2_train, r2_val, mae_train, mae_val) -> str:
    # If validation metrics are much worse than training, flag possible overfitting.
    if r2_train is None or r2_val is None or mae_train is None or mae_val is None:
        return "Insufficient data to determine overfitting reliably."

    r2_delta = r2_train - r2_val
    mae_ratio = (mae_val / mae_train) if mae_train > 0 else float('inf')

    if r2_delta > 0.25 and mae_ratio > 1.5:
        return "Likely overfitting (training much better than validation)."
    if r2_delta > 0.15 and mae_ratio > 1.25:
        return "Possible overfitting (some gap between training and validation)."
    return "No strong evidence of overfitting based on these metrics."


if __name__ == "__main__":
    main()
