import csv
import joblib
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import mean, pstdev
from threading import Lock
from typing import Any, TYPE_CHECKING

from app.core.config import Settings
from app.schemas.mood_entry_schema import MoodEntryRecord
from app.schemas.mood_prediction_schema import (
    DailyForecastItem,
    IncomingMoodEntry,
    MoodPredictionRequest,
    MoodPredictionResponse,
)
from app.services.mood_feature_service import MoodFeatureService, WeeklyMoodAggregate
if TYPE_CHECKING:
    from app.services.mood_weekly_model import TrainedWeeklyModel


@dataclass
class PredictionRuntimeState:
    dataset_status: str = "missing"
    model_status: str = "not_loaded"
    model_mode: str = "not_loaded"
    training_samples: int = 0
    warning: str | None = None


class MoodPredictionService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.feature_service = MoodFeatureService()
        self.model_runner: Any | None = None
        self._lock = Lock()
        self._trained_model: Any | None = None
        self._v5_artifact: dict[str, object] | None = None
        self._state = PredictionRuntimeState()

    def get_health_status(self) -> dict[str, str]:
        self._refresh_dataset_status()
        return {
            "status": "ok",
            "model": self._state.model_status,
            "mode": self._state.model_mode,
            "dataset": self._state.dataset_status,
        }

    def load_or_train_model(self) -> Any | dict[str, object] | None:
        """Load the v5 artifact first; fall back to dataset training only if no artifact exists.

        v5 currently stores a validated baseline_with_trend strategy in joblib:
        prediction = avg_mood_this_week + trend_weight * weekly_trend.
        This keeps deployment reproducible and avoids retraining on the server.
        """
        with self._lock:
            if self._v5_artifact is not None:
                self._state.model_status = "loaded"
                self._state.model_mode = str(self._v5_artifact.get("model", "v5_artifact"))
                return self._v5_artifact

            if self._trained_model is not None:
                self._state.model_status = "loaded"
                self._state.model_mode = "legacy_trained_model"
                return self._trained_model

            artifact_file = self._resolve_model_artifact_file()
            if artifact_file is not None:
                try:
                    artifact = joblib.load(artifact_file)
                    if isinstance(artifact, dict):
                        self._v5_artifact = artifact
                        self._state.model_status = "loaded"
                        self._state.model_mode = str(artifact.get("model", "v5_artifact"))
                        self._state.warning = None
                        return self._v5_artifact
                    self._state.warning = f"Model artifact exists but has unsupported format: {artifact_file}"
                except Exception as exc:
                    self._state.warning = f"Model artifact loading failed: {exc}"

            self._refresh_dataset_status()
            if self._state.dataset_status == "missing":
                self._state.warning = self._state.warning or "Dataset files are missing; using fallback predictions."
                self._state.model_status = "not_loaded"
                self._state.model_mode = "fallback"
                return None

            try:
                from app.services.mood_weekly_model import WeeklyMoodModelRunner

                if self.model_runner is None:
                    self.model_runner = WeeklyMoodModelRunner(
                        feature_service=self.feature_service,
                        random_state=self.settings.random_state,
                        min_training_samples=self.settings.min_training_samples,
                    )
                dataset_entries = self._load_dataset_entries()
                weekly_rows = self.feature_service.aggregate_by_iso_week(dataset_entries)
                self._trained_model = self.model_runner.train_from_weekly_rows(weekly_rows)
                self._state.training_samples = self._trained_model.training_samples
                self._state.model_status = "loaded"
                self._state.model_mode = "legacy_trained_model"
                self._state.warning = None
            except Exception as exc:
                self._trained_model = None
                self._state.model_status = "not_loaded"
                self._state.model_mode = "fallback"
                self._state.warning = f"Dataset training failed: {exc}"
            return self._trained_model

    def predict_from_payload(self, payload: MoodPredictionRequest) -> MoodPredictionResponse:
        entries = self._to_entry_records(payload.entries, payload.userId or "incoming-user")
        input_entries = len(entries)
        next_week_start = payload.weekEnd + timedelta(days=1)

        if input_entries == 0:
            return self._build_fallback_response(
                next_week_start=next_week_start,
                input_entries=0,
                weekly_score=3.0,
                weekly_trend=0.0,
                confidence=18,
                warning="No incoming entries provided. Returning neutral fallback prediction.",
            )

        incoming_week = self.feature_service.aggregate_for_week_range(
            entries=entries,
            week_start=payload.weekStart,
            week_end=payload.weekEnd,
        )
        if incoming_week.entry_count == 0:
            return self._build_fallback_response(
                next_week_start=next_week_start,
                input_entries=input_entries,
                weekly_score=3.0,
                weekly_trend=0.0,
                confidence=20,
                warning="Incoming entries are outside the provided week range. Returning neutral fallback prediction.",
            )

        model = self.load_or_train_model()
        base_warning = self._state.warning
        incoming_too_few = incoming_week.entry_count < 3

        if incoming_too_few:
            predicted_week_score = self._clamp(incoming_week.avg_mood + (0.20 * incoming_week.weekly_trend))
            mode = "fallback-few-inputs"
            warning = "Too few incoming entries. Using input average + simple trend fallback."
        elif model is None:
            predicted_week_score = self._clamp(incoming_week.avg_mood + (0.20 * incoming_week.weekly_trend))
            mode = "fallback-model-unavailable"
            warning = base_warning or "Model unavailable. Using safe fallback prediction."
        elif isinstance(model, dict) and model.get("model") == "baseline_with_trend":
            trend_weight = float(model.get("trend_weight", 0.3))
            predicted_week_score = self._clamp(incoming_week.avg_mood + (trend_weight * incoming_week.weekly_trend))
            mode = "v5-baseline-with-trend"
            warning = base_warning
        elif hasattr(model, "model") and hasattr(model.model, "predict"):
            features = self.feature_service.build_weekly_feature_vector(incoming_week)
            predicted_week_score = self._clamp(float(model.model.predict([features])[0]))
            mode = "legacy-dataset-model"
            warning = base_warning
        else:
            predicted_week_score = self._clamp(incoming_week.avg_mood + (0.20 * incoming_week.weekly_trend))
            mode = "fallback-model-unavailable"
            warning = base_warning or "Unsupported model artifact. Using safe fallback prediction."

        daily_values = self._derive_daily_forecast(predicted_week_score, incoming_week.weekly_trend)
        trend = self._trend(daily_values)
        label = self._mood_label(predicted_week_score)
        volatility = pstdev(daily_values) if len(daily_values) > 1 else 0.0
        confidence = self._confidence(
            mode=mode,
            training_samples=self._state.training_samples,
            input_entries=input_entries,
            volatility=volatility,
        )
        insights = self.feature_service.detect_pattern_insights([incoming_week])
        recommendations = self._recommendations(confidence=confidence)
        forecast = [
            DailyForecastItem(
                date=next_week_start + timedelta(days=i),
                predictedMoodLevel=round(value, 2),
                label=self._mood_label(value),
            )
            for i, value in enumerate(daily_values)
        ]

        return MoodPredictionResponse(
            success=True,
            model=self.settings.model_name,
            generatedAt=datetime.now(timezone.utc),
            inputEntries=input_entries,
            predictedNextWeekScore=round(predicted_week_score, 2),
            nextWeekAverage=round(mean(daily_values), 2),
            trend=trend,
            confidence=confidence,
            label=label,
            dailyForecast=forecast,
            insights=insights,
            recommendations=recommendations,
            warning=warning,
        )

    def _build_fallback_response(
        self,
        next_week_start: date,
        input_entries: int,
        weekly_score: float,
        weekly_trend: float,
        confidence: int,
        warning: str,
    ) -> MoodPredictionResponse:
        daily_values = self._derive_daily_forecast(weekly_score, weekly_trend)
        return MoodPredictionResponse(
            success=True,
            model=self.settings.model_name,
            generatedAt=datetime.now(timezone.utc),
            inputEntries=input_entries,
            predictedNextWeekScore=round(weekly_score, 2),
            nextWeekAverage=round(mean(daily_values), 2),
            trend=self._trend(daily_values),
            confidence=confidence,
            label=self._mood_label(weekly_score),
            dailyForecast=[
                DailyForecastItem(
                    date=next_week_start + timedelta(days=i),
                    predictedMoodLevel=round(value, 2),
                    label=self._mood_label(value),
                )
                for i, value in enumerate(daily_values)
            ],
            insights=["Insufficient signal in input week. Keep consistent daily tracking for better pattern detection."],
            recommendations=self._recommendations(confidence=confidence),
            warning=warning,
        )

    def _resolve_model_artifact_file(self) -> Path | None:
        root = Path(__file__).resolve().parents[2]
        candidates: list[Path] = []
        if self.settings.model_artifact_path:
            candidates.append(Path(self.settings.model_artifact_path).expanduser().resolve())
        candidates.extend([
            root / "models" / "serinity_v5.joblib",
            root.parent / "models" / "serinity_v5.joblib",
        ])
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _refresh_dataset_status(self) -> None:
        self._state.dataset_status = "available" if self._resolve_dataset_file("flat") or self._resolve_dataset_file("daily") else "missing"

    def _load_dataset_entries(self) -> list[MoodEntryRecord]:
        flat_file = self._resolve_dataset_file("flat")
        if flat_file:
            return self._load_entries_from_flat_csv(flat_file)
        daily_file = self._resolve_dataset_file("daily")
        if daily_file:
            return self._load_entries_from_daily_csv(daily_file)
        raise FileNotFoundError("No dataset CSV found in configured dataset folders.")

    def _resolve_dataset_file(self, dataset_name: str) -> Path | None:
        root = Path(__file__).resolve().parents[2]
        candidates: list[Path] = []
        if self.settings.datasets_dir:
            candidates.append(Path(self.settings.datasets_dir).expanduser().resolve())
        candidates.extend([root / "datasets", root.parent / "datasets"])

        filenames = (
            ["serinity_mood_ml_flat_dataset_v2.csv", "serinity_mood_ml_flat_dataset.csv"]
            if dataset_name == "flat"
            else ["serinity_mood_ml_daily_dataset_v2.csv", "serinity_mood_ml_daily_dataset.csv"]
        )
        for folder in candidates:
            for filename in filenames:
                target = folder / filename
                if target.exists():
                    return target
            v2_folder = folder / "v2"
            for filename in filenames:
                target = v2_folder / filename
                if target.exists():
                    return target
        return None

    def _load_entries_from_flat_csv(self, path: Path) -> list[MoodEntryRecord]:
        records: list[MoodEntryRecord] = []
        with path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                entry_dt = datetime.strptime(row["entry_date"], "%Y-%m-%d %H:%M:%S")
                records.append(
                    MoodEntryRecord(
                        id=int(row["entry_id"]),
                        user_id=row.get("user_id", "dataset-user"),
                        entry_date=entry_dt.date(),
                        moment_type=row.get("moment_type"),
                        mood_level=float(row["mood_level"]),
                        emotions=self._split_tokens(row.get("emotions", "")),
                        influences=self._split_tokens(row.get("influences", "")),
                    )
                )
        return records

    def _load_entries_from_daily_csv(self, path: Path) -> list[MoodEntryRecord]:
        records: list[MoodEntryRecord] = []
        synthetic_id = 1
        with path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                entry_date = datetime.strptime(row["date"], "%Y-%m-%d").date()
                avg_mood = float(row["avg_mood_level"])
                entry_count = max(1, int(float(row["entry_count"])))
                emotions = self._split_tokens(row.get("daily_emotions", ""))
                influences = self._split_tokens(row.get("daily_influences", ""))
                for index in range(entry_count):
                    records.append(
                        MoodEntryRecord(
                            id=synthetic_id,
                            user_id="dataset-user",
                            entry_date=entry_date,
                            moment_type="DAY_REFLECTION" if index == 0 else "MOMENT",
                            mood_level=avg_mood,
                            emotions=emotions,
                            influences=influences,
                        )
                    )
                    synthetic_id += 1
        return records

    def _to_entry_records(self, entries: list[IncomingMoodEntry], user_id: str) -> list[MoodEntryRecord]:
        records: list[MoodEntryRecord] = []
        for index, item in enumerate(entries, start=1):
            records.append(
                MoodEntryRecord(
                    id=index,
                    user_id=user_id,
                    entry_date=item.entryDate.date(),
                    moment_type=item.momentType,
                    mood_level=float(item.moodLevel),
                    emotions=[token.strip() for token in item.emotions if token and token.strip()],
                    influences=[token.strip() for token in item.influences if token and token.strip()],
                )
            )
        return records

    @staticmethod
    def _split_tokens(value: str) -> list[str]:
        return [token.strip() for token in value.split(";") if token.strip()]

    @staticmethod
    def _derive_daily_forecast(weekly_score: float, weekly_trend: float) -> list[float]:
        trend_component = max(-0.20, min(0.20, weekly_trend * 0.30))
        pattern = [-0.07, -0.04, -0.01, 0.00, 0.02, 0.04, 0.06]
        daily: list[float] = []
        for index in range(7):
            slope_offset = trend_component * ((index - 3) / 3.0)
            daily.append(max(1.0, min(5.0, weekly_score + pattern[index] + slope_offset)))
        return daily

    @staticmethod
    def _trend(daily_values: list[float]) -> str:
        delta = daily_values[-1] - daily_values[0]
        if delta >= 0.3:
            return "improving"
        if delta <= -0.3:
            return "declining"
        return "stable"

    @staticmethod
    def _mood_label(value: float) -> str:
        if value < 2.5:
            return "fragile"
        if value < 3.5:
            return "watch"
        return "stable"

    @staticmethod
    def _clamp(value: float) -> float:
        return max(1.0, min(5.0, float(value)))

    @staticmethod
    def _recommendations(confidence: int) -> list[str]:
        recommendations = [
            "Keep tracking daily to improve prediction quality.",
            "Watch stress and sleep patterns next week.",
            "Compare exercise or relaxation days with mood changes.",
            "Use this as a wellness indicator, not a medical diagnosis.",
        ]
        if confidence < 45:
            recommendations.append("Prediction confidence is still limited; more entries will improve reliability.")
        return recommendations

    @staticmethod
    def _confidence(mode: str, training_samples: int, input_entries: int, volatility: float) -> int:
        mode_base = {
            "v5-baseline-with-trend": 64.0,
            "legacy-dataset-model": 58.0,
            "fallback-few-inputs": 28.0,
            "fallback-model-unavailable": 24.0,
        }.get(mode, 24.0)
        sample_component = min(training_samples / 20.0, 1.0) * 18.0
        input_component = min(input_entries / 14.0, 1.0) * 16.0
        volatility_penalty = min(volatility / 0.5, 1.0) * 12.0
        score = mode_base + sample_component + input_component - volatility_penalty
        return int(round(max(10.0, min(90.0, score))))


_service_instance: MoodPredictionService | None = None


def get_prediction_service(settings: Settings) -> MoodPredictionService:
    global _service_instance
    if _service_instance is None:
        _service_instance = MoodPredictionService(settings=settings)
    return _service_instance
