#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.schemas.mood_entry_schema import MoodEntryRecord
from app.services.mood_feature_service import MoodFeatureService

DEFAULT_DATASET = ROOT.parent / "datasets" / "v2" / "serinity_mood_ml_flat_dataset_v2.csv"
DEFAULT_RESULTS = ROOT / "reports" / "ml_experiment_results.csv"
DEFAULT_METADATA = ROOT / "models" / "serinity_v5_metadata.json"
DEFAULT_OUT_DIR = ROOT / "reports" / "v5_presentation"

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate v5 presentation assets.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--results-csv", default=str(DEFAULT_RESULTS))
    parser.add_argument("--metadata", default=str(DEFAULT_METADATA))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--style", choices=["academic", "bold"], default="academic")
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


def clamp_prediction(value: float, low: float = 1.0, high: float = 5.0) -> float:
    return max(low, min(high, value))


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
        "baseline_with_trend": None,
    }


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


def build_full_samples(weekly_rows, feature_service: MoodFeatureService) -> tuple[list[list[float]], list[float]]:
    return feature_service.build_weekly_training_samples(weekly_rows)


def compute_metrics(actuals: list[float], predictions: list[float]) -> dict[str, float | None]:
    if not actuals:
        return {"mae": None, "rmse": None, "r2": None, "accuracy": None}
    mae = float(mean_absolute_error(actuals, predictions))
    rmse = float(sqrt(mean_squared_error(actuals, predictions)))
    r2 = float(r2_score(actuals, predictions)) if len(actuals) > 1 else None
    accuracy = float(sum(abs(a - p) <= 0.5 for a, p in zip(actuals, predictions)) / len(actuals))
    return {"mae": mae, "rmse": rmse, "r2": r2, "accuracy": accuracy}


def setup_style(style: str) -> None:
    if style == "bold":
        sns.set_theme(style="white", font_scale=1.2)
        plt.rcParams.update({"axes.titleweight": "bold"})
    else:
        sns.set_theme(style="whitegrid", font_scale=1.0)


def make_weekly_heatmap(weekly_rows, out_dir: Path) -> None:
    rows = [
        {"year": r.iso_year, "week": r.iso_week, "avg_mood": r.avg_mood}
        for r in weekly_rows
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        return
    pivot = df.pivot(index="week", columns="year", values="avg_mood").sort_index()
    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="vlag", center=3.0)
    plt.title("Weekly average mood heatmap (week vs year)")
    plt.ylabel("ISO Week")
    plt.tight_layout()
    plt.savefig(out_dir / "heatmap_weekly_avg_mood.png")
    plt.close()


def make_correlation_heatmap(weekly_rows, feature_service: MoodFeatureService, out_dir: Path) -> None:
    x_all, y_all = build_full_samples(weekly_rows, feature_service)
    if not x_all:
        return
    df = pd.DataFrame(x_all, columns=feature_service.FEATURE_NAMES)
    df["target_next_week_avg"] = y_all
    corr = df.corr(numeric_only=True)
    target_corr = corr["target_next_week_avg"].sort_values(ascending=False)
    top_features = target_corr.index[:15].tolist()
    corr_subset = corr.loc[top_features, top_features]

    plt.figure(figsize=(9, 7))
    sns.heatmap(corr_subset, annot=False, cmap="vlag", center=0.0)
    plt.title("Correlation heatmap (top features + target)")
    plt.tight_layout()
    plt.savefig(out_dir / "correlation_heatmap.png")
    plt.close()


def make_prediction_plots(actuals, predictions, week_labels, out_dir: Path, title_suffix: str) -> None:
    if not actuals:
        return
    plt.figure(figsize=(6, 6))
    plt.scatter(actuals, predictions, alpha=0.7)
    maxv = max(max(actuals), max(predictions))
    minv = min(min(actuals), min(predictions))
    plt.plot([minv, maxv], [minv, maxv], linestyle="--", color="gray")
    plt.xlabel("Actual next-week avg mood")
    plt.ylabel("Predicted next-week avg mood")
    plt.title(f"Predicted vs Actual ({title_suffix})")
    plt.tight_layout()
    plt.savefig(out_dir / "predicted_vs_actual.png")
    plt.close()

    residuals = np.array(predictions) - np.array(actuals)
    plt.figure(figsize=(6, 4))
    sns.histplot(residuals, kde=True)
    plt.title(f"Residuals (predicted - actual) {title_suffix}")
    plt.xlabel("Residual (mood points)")
    plt.tight_layout()
    plt.savefig(out_dir / "residuals_hist.png")
    plt.close()

    plt.figure(figsize=(10, 4))
    plt.plot(week_labels, actuals, label="Actual", linewidth=2)
    plt.plot(week_labels, predictions, label="Predicted", linewidth=2)
    plt.title(f"Predicted vs Actual over time ({title_suffix})")
    plt.xlabel("Week")
    plt.ylabel("Avg mood")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "predictions_over_time.png")
    plt.close()


def make_feature_importance_plot(feature_names: list[str], importances: list[float], out_dir: Path, title: str) -> None:
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).head(20)
    plt.figure(figsize=(8, max(4, 0.25 * len(df))))
    sns.barplot(x="importance", y="feature", data=df)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance.png")
    plt.close()


def make_model_table(results_csv: Path, out_dir: Path) -> None:
    df = pd.read_csv(results_csv)
    df = df.sort_values("model_mae")
    columns = [
        "model_name",
        "feature_set_name",
        "model_mae",
        "baseline_mae",
        "overfit_flag",
    ]
    table_df = df[columns].head(12)
    table_df.to_csv(out_dir / "model_comparison_table.csv", index=False)

    fig, axis = plt.subplots(figsize=(10, 4))
    axis.axis("off")
    table = axis.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.2)
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison_table.png")
    plt.close()


def walk_forward_predict(
    weekly_rows,
    feature_service: MoodFeatureService,
    model_name: str,
    params: dict[str, object],
    feature_set_name: str,
) -> tuple[list[float], list[float], list[str]]:
    min_training_samples = 6
    actuals: list[float] = []
    predictions: list[float] = []
    week_labels: list[str] = []

    if model_name == "baseline_with_trend":
        for test_index in range(min_training_samples + 1, len(weekly_rows)):
            week = weekly_rows[test_index - 1]
            actual = float(weekly_rows[test_index].avg_mood)
            prediction = clamp_prediction(float(week.avg_mood) + 0.3 * float(week.weekly_trend))
            actuals.append(actual)
            predictions.append(prediction)
            week_labels.append(f"{week.iso_year}-W{week.iso_week}")
        return actuals, predictions, week_labels

    use_lightgbm = False
    LGBMRegressor = None
    try:
        from lightgbm import LGBMRegressor as _LGBMRegressor

        LGBMRegressor = _LGBMRegressor
        use_lightgbm = True
    except Exception:
        LGBMRegressor = None

    if model_name == "RandomForest":
        model_cls = RandomForestRegressor
    elif model_name == "GradientBoosting":
        model_cls = GradientBoostingRegressor
    elif model_name == "HistGradientBoosting":
        model_cls = HistGradientBoostingRegressor
    elif model_name == "LightGBM" and use_lightgbm and LGBMRegressor is not None:
        model_cls = LGBMRegressor
    else:
        raise ValueError(f"Model class unavailable for {model_name}.")

    feature_sets = build_feature_sets(feature_service)
    base_indices = feature_sets.get(feature_set_name)

    for test_index in range(min_training_samples + 1, len(weekly_rows)):
        train_rows = weekly_rows[:test_index]
        if feature_set_name == "lag_only":
            train_x, train_y = build_lag_only_samples(train_rows)
        else:
            train_x, train_y = build_full_samples(train_rows, feature_service)

        top_k = None
        if feature_set_name == "top_k_12":
            top_k = 12
        elif feature_set_name == "top_k_8":
            top_k = 8

        if feature_set_name.startswith("top_k"):
            feature_indices = select_top_feature_indices(train_x, train_y, top_k)
        else:
            feature_indices = base_indices

        train_x = apply_feature_indices(train_x, feature_indices)

        model = model_cls(**params)
        if model_name == "LightGBM":
            val_size = max(1, int(len(train_x) * 0.1))
            if val_size >= len(train_x):
                val_size = 1
            train_X = train_x[:-val_size]
            train_Y = train_y[:-val_size]
            val_X = train_x[-val_size:]
            val_Y = train_y[-val_size:]
            model.fit(train_X, train_Y, eval_set=[(val_X, val_Y)], early_stopping_rounds=25, verbose=False)
        else:
            model.fit(train_x, train_y)

        feature_week = weekly_rows[test_index - 1]
        previous_weeks = weekly_rows[max(0, test_index - 4) : test_index - 1]
        if feature_set_name == "lag_only":
            features = build_lag_only_vector(feature_week, previous_weeks)
        else:
            features = feature_service.build_weekly_feature_vector(feature_week, previous_weeks=previous_weeks)
            features = apply_feature_indices_to_vector(features, feature_indices)
        prediction = float(model.predict([features])[0])
        actual = float(weekly_rows[test_index].avg_mood)

        actuals.append(actual)
        predictions.append(prediction)
        week_labels.append(f"{feature_week.iso_year}-W{feature_week.iso_week}")

    return actuals, predictions, week_labels


def build_feature_importance(
    model_name: str,
    params: dict[str, object],
    feature_set_name: str,
    weekly_rows,
    feature_service: MoodFeatureService,
) -> tuple[list[str], list[float], str]:
    if model_name == "baseline_with_trend":
        return BASELINE_TREND_FEATURE_NAMES, [1.0, 0.3], "Baseline weights (not learned)"

    use_lightgbm = False
    LGBMRegressor = None
    try:
        from lightgbm import LGBMRegressor as _LGBMRegressor

        LGBMRegressor = _LGBMRegressor
        use_lightgbm = True
    except Exception:
        LGBMRegressor = None

    if model_name == "RandomForest":
        model_cls = RandomForestRegressor
    elif model_name == "GradientBoosting":
        model_cls = GradientBoostingRegressor
    elif model_name == "HistGradientBoosting":
        model_cls = HistGradientBoostingRegressor
    elif model_name == "LightGBM" and use_lightgbm and LGBMRegressor is not None:
        model_cls = LGBMRegressor
    else:
        raise ValueError(f"Model class unavailable for {model_name}.")

    if feature_set_name == "lag_only":
        x_train, y_train = build_lag_only_samples(weekly_rows)
        feature_names = LAG_ONLY_FEATURE_NAMES
    else:
        x_train, y_train = build_full_samples(weekly_rows, feature_service)
        feature_names = feature_service.FEATURE_NAMES

    if feature_set_name == "top_k_12":
        feature_indices = select_top_feature_indices(x_train, y_train, 12)
    elif feature_set_name == "top_k_8":
        feature_indices = select_top_feature_indices(x_train, y_train, 8)
    elif feature_set_name == "no_signal_counts":
        feature_indices = build_feature_sets(feature_service)["no_signal_counts"]
    else:
        feature_indices = None

    x_train = apply_feature_indices(x_train, feature_indices)
    if feature_indices is not None:
        feature_names = [feature_names[idx] for idx in feature_indices]

    model = model_cls(**params)
    model.fit(x_train, y_train)

    if hasattr(model, "feature_importances_"):
        importances = list(model.feature_importances_)
        return feature_names, importances, "Feature importance"

    result = permutation_importance(model, x_train, y_train, n_repeats=10, random_state=42)
    importances = list(result.importances_mean)
    return feature_names, importances, "Permutation importance"


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset).expanduser().resolve()
    results_csv = Path(args.results_csv).expanduser().resolve()
    metadata_path = Path(args.metadata).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_style(args.style)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if not results_csv.exists():
        raise FileNotFoundError(f"Results CSV not found: {results_csv}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as meta_file:
        metadata = json.load(meta_file)

    feature_service = MoodFeatureService()
    entries = load_from_flat_csv(dataset_path)
    weekly_rows = feature_service.aggregate_by_iso_week(entries)

    make_weekly_heatmap(weekly_rows, out_dir)
    make_correlation_heatmap(weekly_rows, feature_service, out_dir)
    make_model_table(results_csv, out_dir)

    model_name = metadata.get("selected_model", "baseline_with_trend")
    params = metadata.get("selected_parameters", {})
    feature_set_name = metadata.get("selected_feature_set", "baseline_with_trend")

    actuals, predictions, week_labels = walk_forward_predict(
        weekly_rows,
        feature_service,
        model_name,
        params,
        feature_set_name,
    )

    metrics = compute_metrics(actuals, predictions)
    title_suffix = f"{model_name} (MAE {metrics['mae']:.3f})" if metrics["mae"] is not None else model_name
    make_prediction_plots(actuals, predictions, week_labels, out_dir, title_suffix)

    feature_names, importances, title = build_feature_importance(
        model_name,
        params,
        feature_set_name,
        weekly_rows,
        feature_service,
    )
    make_feature_importance_plot(feature_names, importances, out_dir, title)

    summary = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "dataset": str(dataset_path),
        "results_csv": str(results_csv),
        "selected_model": model_name,
        "selected_feature_set": feature_set_name,
        "metrics": metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Presentation assets saved to: {out_dir}")


if __name__ == "__main__":
    main()
