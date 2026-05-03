#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.mood_feature_service import MoodFeatureService
from app.schemas.mood_entry_schema import MoodEntryRecord
from app.services.mood_weekly_model import WeeklyMoodModelRunner

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Generate model report and visualizations")
    parser.add_argument("--dataset", choices=["daily", "flat"], default="daily")
    parser.add_argument("--path", default=None, help="Optional custom CSV path")
    parser.add_argument(
        "--compare-path",
        default=None,
        help="Optional second dataset path to compare side by side. Defaults to the v2 daily dataset when available.",
    )
    parser.add_argument("--load-model", default=None, help="Path to load pre-trained model")
    parser.add_argument("--save-report-dir", default="./reports", help="Directory to save report PNGs")
    return parser.parse_args()


def resolve_dataset_path(dataset_name: str, explicit_path: str | None) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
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
    raise FileNotFoundError(filename)


def load_entries(dataset_path: Path, dataset_name: str):
    if dataset_name == "flat":
        return load_from_flat_csv(dataset_path)
    return load_from_daily_csv(dataset_path)


def resolve_compare_path(explicit_path: str | None, base_dataset_path: Path) -> Path | None:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return path if path != base_dataset_path else None

    default_v2 = ROOT.parent / "serinity_ml_dataset_v2" / "serinity_mood_ml_daily_dataset_v2.csv"
    if default_v2.exists() and default_v2 != base_dataset_path:
        return default_v2
    return None


def load_from_flat_csv(path: Path) -> list[MoodEntryRecord]:
    records: list[MoodEntryRecord] = []
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            normalized = {key.strip(): value for key, value in row.items()}
            entry_date = datetime.strptime(normalized["entry_date"], "%Y-%m-%d %H:%M:%S").date()
            records.append(
                MoodEntryRecord(
                    id=int(normalized["entry_id"]),
                    user_id=normalized["user_id"],
                    entry_date=entry_date,
                    moment_type=normalized.get("moment_type"),
                    mood_level=float(normalized["mood_level"]),
                    emotions=split_tokens(normalized.get("emotions", "")),
                    influences=split_tokens(normalized.get("influences", "")),
                )
            )
    return records


def load_from_daily_csv(path: Path) -> list[MoodEntryRecord]:
    records: list[MoodEntryRecord] = []
    synthetic_id = 1
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            normalized = {key.strip(): value for key, value in row.items()}
            date_value = normalized.get("date") or normalized.get("entry_date")
            mood_value = normalized.get("avg_mood_level") or normalized.get("avg_mood")
            entry_count_value = normalized.get("entry_count") or "1"
            emotions_value = normalized.get("daily_emotions") or normalized.get("emotions", "")
            influences_value = normalized.get("daily_influences") or normalized.get("influences", "")
            top_emotion = normalized.get("top_emotion")
            top_influence = normalized.get("top_influence")

            if date_value is None or mood_value is None:
                raise KeyError("Daily dataset must contain either (date, avg_mood_level) or (date, avg_mood) columns.")

            entry_date = datetime.strptime(date_value, "%Y-%m-%d").date()
            avg_mood = float(mood_value)
            entry_count = max(1, int(float(entry_count_value)))
            emotions = split_tokens(emotions_value)
            influences = split_tokens(influences_value)
            if top_emotion:
                emotions.append(str(top_emotion).strip())
            if top_influence:
                influences.append(str(top_influence).strip())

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


def make_heatmap(weekly_rows, out_path: Path):
    # Build DataFrame of year, week, avg_mood
    rows = [
        {"year": r.iso_year, "week": r.iso_week, "avg_mood": r.avg_mood, "week_start": r.week_start}
        for r in weekly_rows
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    pivot = df.pivot(index="week", columns="year", values="avg_mood").sort_index()
    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="vlag", center=3.0)
    plt.title("Weekly average mood heatmap (week vs year)")
    plt.ylabel("ISO Week")
    plt.tight_layout()
    plt.savefig(out_path / "heatmap_weekly_avg_mood.png")
    plt.close()


def make_feature_importance(trained_model, feature_names, out_path: Path):
    importances = trained_model.model.feature_importances_
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).head(30)
    plt.figure(figsize=(8, max(4, 0.25 * len(df))))
    sns.barplot(x="importance", y="feature", data=df)
    plt.title("Feature importance (top features)")
    plt.tight_layout()
    plt.savefig(out_path / "feature_importance.png")
    plt.close()


def make_prediction_plots(evaluation, out_path: Path):
    if not evaluation.actuals:
        return

    # Predictions vs Actual
    plt.figure(figsize=(6, 6))
    plt.scatter(evaluation.actuals, evaluation.predictions, alpha=0.7)
    maxv = max(max(evaluation.actuals), max(evaluation.predictions))
    minv = min(min(evaluation.actuals), min(evaluation.predictions))
    plt.plot([minv, maxv], [minv, maxv], linestyle="--", color="gray")
    plt.xlabel("Actual next-week avg mood")
    plt.ylabel("Predicted next-week avg mood")
    plt.title("Predicted vs Actual (walk-forward validation)")
    plt.tight_layout()
    plt.savefig(out_path / "predicted_vs_actual.png")
    plt.close()

    # Error histogram
    residuals = np.array(evaluation.predictions) - np.array(evaluation.actuals)
    plt.figure(figsize=(6, 4))
    sns.histplot(residuals, kde=True)
    plt.title("Prediction residuals (predicted - actual)")
    plt.xlabel("Residual (mood points)")
    plt.tight_layout()
    plt.savefig(out_path / "residuals_hist.png")
    plt.close()


def split_tokens(value: str) -> list[str]:
    return [token.strip() for token in value.split(";") if token.strip()]


def evaluate_dataset(
    dataset_path: Path,
    dataset_name: str,
    feature_service: MoodFeatureService,
    runner: WeeklyMoodModelRunner,
) -> dict:
    entries = load_entries(dataset_path, dataset_name)
    weekly_rows = feature_service.aggregate_by_iso_week(entries)
    evaluation = runner.evaluate_with_holdout(weekly_rows)
    trained_model = runner.train_from_weekly_rows(weekly_rows)
    return {
        "path": dataset_path,
        "entries": entries,
        "weekly_rows": weekly_rows,
        "evaluation": evaluation,
        "trained_model": trained_model,
    }


def write_summary(report_dir: Path, base_result: dict, compare_result: dict | None) -> None:
    lines = [
        f"generatedAt: {datetime.now(timezone.utc).isoformat()}",
        f"baseDataset: {base_result['path']}",
        f"baseWeeklyRows: {len(base_result['weekly_rows'])}",
        f"baseTrainingSamples: {base_result['trained_model'].training_samples}",
        f"baseMAE: {base_result['evaluation'].mae}",
        f"baseRMSE: {base_result['evaluation'].rmse}",
        f"baseR2: {base_result['evaluation'].r2}",
        f"baseAccuracyWithinHalfPoint: {base_result['evaluation'].accuracy_within_half_point}",
    ]
    if compare_result is not None:
        lines.extend(
            [
                f"compareDataset: {compare_result['path']}",
                f"compareWeeklyRows: {len(compare_result['weekly_rows'])}",
                f"compareTrainingSamples: {compare_result['trained_model'].training_samples}",
                f"compareMAE: {compare_result['evaluation'].mae}",
                f"compareRMSE: {compare_result['evaluation'].rmse}",
                f"compareR2: {compare_result['evaluation'].r2}",
                f"compareAccuracyWithinHalfPoint: {compare_result['evaluation'].accuracy_within_half_point}",
            ]
        )
    (report_dir / "summary.txt").write_text("\n".join(lines))


def make_comparison_plot(base_result: dict, compare_result: dict, out_path: Path) -> None:
    metrics = [
        ("MAE", base_result["evaluation"].mae, compare_result["evaluation"].mae),
        ("RMSE", base_result["evaluation"].rmse, compare_result["evaluation"].rmse),
        ("R2", base_result["evaluation"].r2, compare_result["evaluation"].r2),
        (
            "Accuracy",
            base_result["evaluation"].accuracy_within_half_point,
            compare_result["evaluation"].accuracy_within_half_point,
        ),
    ]
    labels = [Path(base_result["path"]).stem, Path(compare_result["path"]).stem]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()
    for axis, (metric_name, base_value, compare_value) in zip(axes, metrics):
        values = [base_value, compare_value]
        axis.bar(labels, values, color=["#4c78a8", "#f58518"])
        axis.set_title(metric_name)
        axis.tick_params(axis="x", rotation=20)
        if metric_name == "Accuracy":
            axis.set_ylim(0, 1.0)
            axis.yaxis.set_major_formatter(PercentFormatter(1.0))
        axis.grid(axis="y", alpha=0.25)
        for idx, value in enumerate(values):
            if value is None:
                text = "n/a"
            elif metric_name == "Accuracy":
                text = f"{value:.1%}"
            else:
                text = f"{value:.3f}"
            axis.text(idx, (value or 0) + 0.02 if value is not None else 0.02, text, ha="center", va="bottom", fontsize=9)
    plt.suptitle("V1 vs V2 dataset metrics (walk-forward validation)")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path / "comparison_metrics.png")
    plt.close()

    comparison_rows = []
    for metric_name, base_value, compare_value in metrics:
        comparison_rows.append(
            {
                "metric": metric_name,
                "base": base_value,
                "compare": compare_value,
                "delta": None if base_value is None or compare_value is None else compare_value - base_value,
            }
        )
    pd.DataFrame(comparison_rows).to_csv(out_path / "comparison_metrics.csv", index=False)


def print_metrics(label: str, evaluation) -> None:
    print(f"\n[{label}]")
    print(f"Weekly rows: {evaluation.weekly_rows}")
    print(f"Training samples: {evaluation.training_samples}")
    print(f"Validation mode: {evaluation.validation_mode}")
    print(f"Evaluation points: {evaluation.evaluation_points}")
    if evaluation.mae is None:
        print("MAE: not available")
        print("RMSE: not available")
        print("R2: not available")
        print("Accuracy within 0.5 mood points: not available")
        return
    print(f"MAE: {evaluation.mae:.3f}")
    print(f"RMSE: {evaluation.rmse:.3f}")
    if evaluation.r2 is None:
        print("R2: not available")
    else:
        print(f"R2: {evaluation.r2:.3f}")
    if evaluation.accuracy_within_half_point is None:
        print("Accuracy within 0.5 mood points: not available")
    else:
        print(f"Accuracy within 0.5 mood points: {evaluation.accuracy_within_half_point:.1%}")


def main():
    args = parse_args()
    report_dir = Path(args.save_report_dir).expanduser().resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    feature_service = MoodFeatureService()
    runner = WeeklyMoodModelRunner(feature_service=feature_service)

    # Load data and build weekly rows
    dataset_path = resolve_dataset_path(args.dataset, args.path)
    compare_path = resolve_compare_path(args.compare_path, dataset_path)

    base_result = evaluate_dataset(dataset_path, args.dataset, feature_service, runner)
    compare_result = evaluate_dataset(compare_path, args.dataset, feature_service, runner) if compare_path else None

    print("=== Serinity ML model report ===")
    print(f"Base dataset: {dataset_path}")
    if compare_result is not None:
        print(f"Compare dataset: {compare_result['path']}")
    print_metrics("Base", base_result["evaluation"])
    if compare_result is not None:
        print_metrics("Compare", compare_result["evaluation"])

    write_summary(report_dir, base_result, compare_result)

    # Generate plots
    weekly_rows = base_result["weekly_rows"]
    trained = base_result["trained_model"]
    make_heatmap(weekly_rows, report_dir)
    feature_names = MoodFeatureService.FEATURE_NAMES
    make_feature_importance(trained, feature_names, report_dir)
    make_prediction_plots(base_result["evaluation"], report_dir)

    if compare_result is not None:
        make_comparison_plot(base_result, compare_result, report_dir)

    print(f"Report generated in: {report_dir}")


if __name__ == "__main__":
    main()
