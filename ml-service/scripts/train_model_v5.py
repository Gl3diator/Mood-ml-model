#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from math import sqrt
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas.mood_entry_schema import MoodEntryRecord
from app.services.mood_feature_service import MoodFeatureService

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATASET_REL_PATH = Path(__file__).resolve().parents[2] / "datasets" / "v2" / "serinity_mood_ml_flat_dataset_v2.csv"


def load_from_flat_csv(path: Path) -> list[MoodEntryRecord]:
    records: list[MoodEntryRecord] = []
    from datetime import datetime as _dt

    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            row = {k.strip(): v for k, v in row.items()}
            # support timestamps like the other loader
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


def main() -> None:
    path = DATASET_REL_PATH
    if not path.exists():
        print(f"Dataset not found at expected location: {path}")
        raise SystemExit(1)

    feature_service = MoodFeatureService()

    entries = load_from_flat_csv(path)
    weekly_rows = feature_service.aggregate_by_iso_week(entries)

    # supervised samples
    x_all, y_all = feature_service.build_weekly_training_samples(weekly_rows)

    # Basic counts
    weekly_rows_count = len(weekly_rows)
    supervised_samples = len(x_all)

    min_training_samples = 6

    # Walk-forward baseline (predict next week = this week avg_mood)
    baseline_actuals = []
    baseline_predictions = []
    for test_index in range(min_training_samples + 1, len(weekly_rows)):
        # baseline uses last week's avg as prediction
        baseline_pred = float(weekly_rows[test_index - 1].avg_mood)
        actual = float(weekly_rows[test_index].avg_mood)
        baseline_predictions.append(baseline_pred)
        baseline_actuals.append(actual)

    if baseline_actuals:
        baseline_mae = float(mean_absolute_error(baseline_actuals, baseline_predictions))
        baseline_rmse = float(sqrt(mean_squared_error(baseline_actuals, baseline_predictions)))
    else:
        baseline_mae = None
        baseline_rmse = None

    # Try LightGBM first, otherwise fallback to sklearn HistGradientBoostingRegressor
    use_lightgbm = False
    try:
        from lightgbm import LGBMRegressor

        use_lightgbm = True
    except Exception:
        LGBMRegressor = None

    if use_lightgbm:
        model_name = "LightGBM"
        base_params = {
            "n_estimators": 1000,
            "random_state": 42,
        }
        param_grid = [
            {
                "max_depth": 2,
                "num_leaves": 7,
                "learning_rate": 0.01,
                "subsample": 0.7,
                "colsample_bytree": 0.7,
                "min_child_samples": 10,
            },
            {
                "max_depth": 2,
                "num_leaves": 7,
                "learning_rate": 0.03,
                "subsample": 0.7,
                "colsample_bytree": 0.7,
                "min_child_samples": 20,
            },
            {
                "max_depth": 3,
                "num_leaves": 15,
                "learning_rate": 0.01,
                "subsample": 0.6,
                "colsample_bytree": 0.6,
                "min_child_samples": 20,
            },
            {
                "max_depth": 3,
                "num_leaves": 15,
                "learning_rate": 0.02,
                "subsample": 0.7,
                "colsample_bytree": 0.7,
                "min_child_samples": 20,
            },
        ]
    else:
        from sklearn.ensemble import HistGradientBoostingRegressor

        model_name = "HistGradientBoosting"
        base_params = {
            "early_stopping": False,
            "random_state": 42,
        }
        param_grid = [
            {
                "max_iter": 200,
                "learning_rate": 0.02,
                "max_leaf_nodes": 7,
            },
            {
                "max_iter": 300,
                "learning_rate": 0.02,
                "max_leaf_nodes": 15,
            },
            {
                "max_iter": 200,
                "learning_rate": 0.03,
                "max_leaf_nodes": 7,
            },
            {
                "max_iter": 300,
                "learning_rate": 0.03,
                "max_leaf_nodes": 15,
            },
        ]

    top_k_options = [None, 12]

    def evaluate_candidate(params: dict[str, float | int], top_k: int | None) -> dict[str, float | int | None]:
        model_actuals: list[float] = []
        model_predictions: list[float] = []

        for test_index in range(min_training_samples + 1, len(weekly_rows)):
            train_rows = weekly_rows[:test_index]
            train_x, train_y = feature_service.build_weekly_training_samples(train_rows)
            if len(train_x) < min_training_samples:
                continue

            feature_indices = select_top_feature_indices(train_x, train_y, top_k)
            train_x = apply_feature_indices(train_x, feature_indices)

            val_size = max(1, int(len(train_x) * 0.1))
            if val_size >= len(train_x):
                val_size = 1
            train_X = train_x[:-val_size]
            train_Y = train_y[:-val_size]
            val_X = train_x[-val_size:]
            val_Y = train_y[-val_size:]

            if use_lightgbm:
                model = LGBMRegressor(**{**base_params, **params})
                model.fit(train_X, train_Y, eval_set=[(val_X, val_Y)], early_stopping_rounds=25, verbose=False)
            else:
                from sklearn.ensemble import HistGradientBoostingRegressor

                model = HistGradientBoostingRegressor(**{**base_params, **params})
                model.fit(train_X, train_Y)

            feature_week = weekly_rows[test_index - 1]
            previous_weeks = weekly_rows[max(0, test_index - 4) : test_index - 1]
            features = feature_service.build_weekly_feature_vector(feature_week, previous_weeks=previous_weeks)
            features = apply_feature_indices_to_vector(features, feature_indices)
            prediction = float(model.predict([features])[0])
            actual = float(weekly_rows[test_index].avg_mood)
            model_predictions.append(prediction)
            model_actuals.append(actual)

        if not model_actuals:
            return {
                "mae": None,
                "rmse": None,
                "r2": None,
                "accuracy": None,
                "evaluation_points": 0,
            }

        mae = float(mean_absolute_error(model_actuals, model_predictions))
        rmse = float(sqrt(mean_squared_error(model_actuals, model_predictions)))
        r2 = float(r2_score(model_actuals, model_predictions)) if len(model_actuals) > 1 else None
        accuracy = float(sum(abs(a - p) <= 0.5 for a, p in zip(model_actuals, model_predictions)) / len(model_actuals))
        return {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "accuracy": accuracy,
            "evaluation_points": len(model_actuals),
        }

    # Candidate search (small, constrained)
    candidate_results: list[dict[str, object]] = []
    for params in param_grid:
        for top_k in top_k_options:
            metrics = evaluate_candidate(params, top_k)
            candidate_results.append({
                "params": params,
                "top_k": top_k,
                "metrics": metrics,
            })

    # Select best by MAE
    best_candidate = None
    for result in candidate_results:
        metrics = result["metrics"]
        if metrics["mae"] is None:
            continue
        if best_candidate is None or metrics["mae"] < best_candidate["metrics"]["mae"]:
            best_candidate = result

    if best_candidate is None:
        print("Insufficient samples for model evaluation.")
        raise SystemExit(0)

    model_mae = best_candidate["metrics"]["mae"]
    model_rmse = best_candidate["metrics"]["rmse"]
    model_r2 = best_candidate["metrics"]["r2"]
    accuracy_within_half = best_candidate["metrics"]["accuracy"]
    evaluation_points = int(best_candidate["metrics"]["evaluation_points"]) if best_candidate["metrics"]["evaluation_points"] else 0
    best_params = best_candidate["params"]
    best_top_k = best_candidate["top_k"]

    # Train model on full available supervised samples to compute train MAE
    train_in_sample_mae = None
    full_model = None
    full_feature_indices = None
    try:
        if supervised_samples >= min_training_samples:
            full_feature_indices = select_top_feature_indices(x_all, y_all, best_top_k)
            x_train_full = apply_feature_indices(x_all, full_feature_indices)
            if use_lightgbm:
                full_model = LGBMRegressor(**{**base_params, **best_params})
                full_model.fit(x_train_full, y_all)
            else:
                from sklearn.ensemble import HistGradientBoostingRegressor

                full_model = HistGradientBoostingRegressor(**{**base_params, **best_params})
                full_model.fit(x_train_full, y_all)
            preds = full_model.predict(x_train_full)
            train_in_sample_mae = float(mean_absolute_error(y_all, preds))
    except Exception:
        train_in_sample_mae = None

    # Compute train vs validation gap if possible (validation - train)
    train_val_gap = None
    if train_in_sample_mae is not None and model_mae is not None:
        train_val_gap = float(model_mae - train_in_sample_mae)

    # Print required outputs
    print("=== Serinity v5 evaluation (time-aware walk-forward) ===")
    print(f"Dataset: {path}")
    print(f"Dataset SHA256: {dataset_hash(path)[:12]} (truncated)")
    print(f"Number of weekly rows: {weekly_rows_count}")
    print(f"Number of supervised samples: {supervised_samples}")
    print(f"Number of walk-forward folds: {evaluation_points}")
    print(f"Best model type: {model_name}")
    print(f"Best params: {best_params}")
    print(f"Best top_k features: {best_top_k}")
    if baseline_mae is None:
        print("Baseline MAE: not available")
    else:
        print(f"Baseline MAE: {baseline_mae:.4f}")
    if model_mae is None:
        print("Model MAE: not available")
    else:
        print(f"Model MAE: {model_mae:.4f}")

    if baseline_rmse is None:
        print("Baseline RMSE: not available")
    else:
        print(f"Baseline RMSE: {baseline_rmse:.4f}")
    if model_rmse is None:
        print("Model RMSE: not available")
    else:
        print(f"Model RMSE: {model_rmse:.4f}")

    if model_r2 is None:
        print("Model R2: not available")
    else:
        print(f"Model R2: {model_r2:.4f}")

    if accuracy_within_half is None:
        print("Accuracy within +/- 0.5 mood points: not available")
    else:
        print(f"Accuracy within +/- 0.5 mood points: {accuracy_within_half:.1%}")

    if train_in_sample_mae is None:
        print("Train MAE: not available")
    else:
        print(f"Train MAE: {train_in_sample_mae:.4f}")
    if train_val_gap is None:
        print("Train vs validation MAE gap: not available")
    else:
        print(f"Train vs validation MAE gap: {train_val_gap:.4f}")

    # Simple overfitting heuristic
    overfitted = False
    if train_in_sample_mae is not None and model_mae is not None:
        # if validation error is much higher than train error (ratio > 4) or absolute gap > 0.1
        ratio = model_mae / train_in_sample_mae if train_in_sample_mae > 0 else float("inf")
        if ratio > 4.0 or (train_val_gap is not None and train_val_gap > 0.1):
            overfitted = True

    print(f"Appears overfitted: {overfitted}")

    # Decide whether to save model (simple rule: better than baseline and not overfitted)
    save_model = False
    if model_mae is not None and baseline_mae is not None and model_mae < baseline_mae and not overfitted:
        save_model = True

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if save_model:
        target_model_path = models_dir / "serinity_v5.joblib"
        metadata_path = models_dir / "serinity_v5_metadata.json"
        # Save the final model trained on full supervised set
        payload = {
            "model": full_model,
            "feature_indices": full_feature_indices,
        }
        joblib.dump(payload, target_model_path)
        selected_feature_names = (
            [feature_service.FEATURE_NAMES[idx] for idx in full_feature_indices]
            if full_feature_indices is not None
            else feature_service.FEATURE_NAMES
        )
        metadata = {
            "model_name": "serinity_v5",
            "model_type": model_name,
            "dataset_path": str(path),
            "dataset_hash": dataset_hash(path),
            "training_date": datetime.utcnow().isoformat() + "Z",
            "feature_names": selected_feature_names,
            "model_parameters": {**base_params, **best_params},
            "feature_selection": {
                "top_k": best_top_k,
                "indices": full_feature_indices,
            },
            "walk_forward_metrics": {
                "model_mae": model_mae,
                "model_rmse": model_rmse,
                "model_r2": model_r2,
                "accuracy_within_half": accuracy_within_half,
            },
            "baseline_metrics": {
                "baseline_mae": baseline_mae,
                "baseline_rmse": baseline_rmse,
            },
            "week_range": {
                "first_week": f"{weekly_rows[0].iso_year}-W{weekly_rows[0].iso_week}" if weekly_rows else None,
                "last_week": f"{weekly_rows[-1].iso_year}-W{weekly_rows[-1].iso_week}" if weekly_rows else None,
            },
            "warning": "This is a prototype wellness prediction model. Not clinical."
        }
        with metadata_path.open("w", encoding="utf-8") as mf:
            json.dump(metadata, mf, indent=2)
        print(f"Saved v5 model to: {target_model_path}")
        print(f"Saved metadata to: {metadata_path}")
    else:
        print("v5 not saved: did not improve baseline or appears overfitted.")


if __name__ == "__main__":
    main()
