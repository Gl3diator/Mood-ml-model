#!/usr/bin/env python3
from __future__ import annotations

import joblib
import csv
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.mood_feature_service import MoodFeatureService


def load_daily(path: Path):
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


def evaluate_model_on_weekly(saved_path: Path, weekly_rows, feature_service, min_training_samples=6):
    obj = joblib.load(saved_path)
    # saved object may be dict or TrainedWeeklyModel
    model = obj.get("model") if isinstance(obj, dict) else getattr(obj, "model", obj)

    # sanity: check expected feature count
    expected_n = getattr(model, "n_features_in_", None)

    actuals = []
    preds = []
    for test_index in range(min_training_samples + 1, len(weekly_rows)):
        feature_week = weekly_rows[test_index - 1]
        previous_weeks = weekly_rows[max(0, test_index - 4) : test_index - 1]
        features = feature_service.build_weekly_feature_vector(feature_week, previous_weeks=previous_weeks)
        if expected_n is not None and len(features) != expected_n:
            # incompatible feature dimension for this saved model
            return {"error": f"incompatible feature dim: model expects {expected_n}, got {len(features)}"}
        pred = float(model.predict([features])[0])
        actual = float(weekly_rows[test_index].avg_mood)
        preds.append(pred)
        actuals.append(actual)

    if not actuals:
        return None
    acc = sum(abs(a - p) <= 0.5 for a, p in zip(actuals, preds)) / len(actuals)
    return {"accuracy": acc, "n": len(actuals)}


def main():
    models_dir = ROOT / "models"
    candidates = list(models_dir.glob("*.joblib"))
    if not candidates:
        print("No saved models found in", models_dir)
        return
    dataset = ROOT.parent / "serinity_ml_dataset_v2" / "serinity_mood_ml_daily_dataset_v2.csv"
    if not dataset.exists():
        dataset = ROOT.parent / "datasets" / "v2" / "serinity_mood_ml_daily_dataset_v2.csv"
    if not dataset.exists():
        print("v2 daily dataset not found; pass dataset path in code")
        return

    feature_service = MoodFeatureService()
    entries = load_daily(dataset)
    weekly_rows = feature_service.aggregate_by_iso_week(entries)

    for m in candidates:
        res = evaluate_model_on_weekly(m, weekly_rows, feature_service)
        print(f"{m.name}: {res}")


if __name__ == "__main__":
    main()
