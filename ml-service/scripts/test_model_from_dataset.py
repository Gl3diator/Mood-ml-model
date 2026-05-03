#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas.mood_entry_schema import MoodEntryRecord
from app.services.mood_feature_service import MoodFeatureService
from app.services.mood_weekly_model import WeeklyMoodModelRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dataset-only weekly model test (development/debugging only).")
    parser.add_argument(
        "--dataset",
        choices=["daily", "flat"],
        default="daily",
        help="Choose which CSV dataset to load.",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Optional custom CSV path. If omitted, default datasets folder is used.",
    )
    parser.add_argument(
        "--save-model",
        default=None,
        help="Path to save the trained model after evaluation.",
    )
    parser.add_argument(
        "--load-model",
        default=None,
        help="Path to load a pre-trained model (skips training and dataset loading).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    feature_service = MoodFeatureService()
    runner = WeeklyMoodModelRunner(feature_service=feature_service, random_state=42, min_training_samples=6)

    # Load pre-trained model if provided
    if args.load_model:
        print("=== Serinity ML dataset mode (development/debugging only) ===")
        print("This script never connects to production DB and never writes to any database.")
        try:
            trained_model = runner.load_model(args.load_model)
            print(f"Loaded model from: {args.load_model}")
            print(f"Training samples: {trained_model.training_samples}")
            print(f"Weekly rows: {trained_model.weekly_rows}")
        except FileNotFoundError as e:
            print(f"Error: {e}")
            sys.exit(1)
        return

    # Load dataset and train model
    dataset_path = resolve_dataset_path(args.dataset, args.path)
    entries = load_entries_from_dataset(dataset_path, args.dataset)
    weekly_rows = feature_service.aggregate_by_iso_week(entries)
    evaluation = runner.evaluate_with_holdout(weekly_rows)
    sample_prediction = build_sample_prediction(weekly_rows, feature_service, runner)

    print("=== Serinity ML dataset mode (development/debugging only) ===")
    print("This script never connects to production DB and never writes to any database.")
    print(f"Loaded dataset: {dataset_path}")
    print(f"Weekly rows: {evaluation.weekly_rows}")
    print(f"Training samples: {evaluation.training_samples}")
    print(f"Sample next-week prediction: {sample_prediction:.2f}/5")
    if evaluation.mae is None:
        print("MAE (walk-forward): not available (not enough weekly samples)")
        print("RMSE: not available")
        print("R2: not available")
        print("Accuracy: not available")
    else:
        print(f"MAE (walk-forward): {evaluation.mae:.3f}")
        print(f"RMSE (walk-forward): {evaluation.rmse:.3f}")
        if evaluation.r2 is None:
            print("R2 (walk-forward): not available")
        else:
            print(f"R2 (walk-forward): {evaluation.r2:.3f}")
        if evaluation.accuracy_within_half_point is None:
            print("Accuracy within 0.5 mood points: not available")
        else:
            print(f"Accuracy within 0.5 mood points: {evaluation.accuracy_within_half_point:.1%}")

    # Save model if requested
    if args.save_model:
        trained_model = runner.train_from_weekly_rows(weekly_rows)
        runner.save_model(trained_model, args.save_model)
        print(f"\nModel saved to: {args.save_model}")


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
        f"Could not locate {filename}. Expected in {parent_datasets} or {local_datasets}, "
        "or pass --path."
    )


def load_entries_from_dataset(path: Path, dataset_name: str) -> list[MoodEntryRecord]:
    if dataset_name == "flat":
        return load_from_flat_csv(path)
    return load_from_daily_csv(path)


def load_from_flat_csv(path: Path) -> list[MoodEntryRecord]:
    records: list[MoodEntryRecord] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            # Normalize column names by stripping whitespace
            row = {k.strip(): v for k, v in row.items()}
            entry_date = datetime.strptime(row["entry_date"], "%Y-%m-%d %H:%M:%S").date()
            records.append(
                MoodEntryRecord(
                    id=int(row["entry_id"]),
                    user_id=row["user_id"],
                    entry_date=entry_date,
                    moment_type=row.get("moment_type"),
                    mood_level=float(row["mood_level"]),
                    emotions=split_tokens(row.get("emotions", "")),
                    influences=split_tokens(row.get("influences", "")),
                )
            )
    return records


def load_from_daily_csv(path: Path) -> list[MoodEntryRecord]:
    records: list[MoodEntryRecord] = []
    synthetic_id = 1
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            entry_date = datetime.strptime(row["date"], "%Y-%m-%d").date()
            avg_mood = float(row.get("avg_mood_level") or row.get("avg_mood") or 3.0)
            entry_count = max(1, int(float(row["entry_count"])))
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


def build_sample_prediction(
    weekly_rows,
    feature_service: MoodFeatureService,
    runner: WeeklyMoodModelRunner,
) -> float:
    try:
        trained = runner.train_from_weekly_rows(weekly_rows)
        previous_weeks = weekly_rows[max(0, len(weekly_rows) - 4) : len(weekly_rows) - 1]
        features = feature_service.build_weekly_feature_vector(weekly_rows[-1], previous_weeks=previous_weeks)
        prediction = float(trained.model.predict([features])[0])
        return max(1.0, min(5.0, prediction))
    except Exception:
        if not weekly_rows:
            return 3.0
        return max(1.0, min(5.0, weekly_rows[-1].avg_mood))


def split_tokens(value: str) -> list[str]:
    return [token.strip() for token in value.split(";") if token.strip()]


if __name__ == "__main__":
    main()
