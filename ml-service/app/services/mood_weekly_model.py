from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.services.mood_feature_service import MoodFeatureService, WeeklyMoodAggregate


@dataclass
class TrainedWeeklyModel:
    model: RandomForestRegressor
    training_samples: int
    weekly_rows: int


@dataclass
class WeeklyEvaluationResult:
    weekly_rows: int
    training_samples: int
    mae: float | None
    rmse: float | None
    r2: float | None
    accuracy_within_half_point: float | None
    evaluation_points: int = 0
    actuals: list[float] = field(default_factory=list)
    predictions: list[float] = field(default_factory=list)
    validation_mode: str = "walk_forward"


class WeeklyMoodModelRunner:
    def __init__(self, feature_service: MoodFeatureService, random_state: int = 42, min_training_samples: int = 6) -> None:
        self.feature_service = feature_service
        self.random_state = random_state
        self.min_training_samples = min_training_samples

    def train_from_weekly_rows(self, weekly_rows: list[WeeklyMoodAggregate]) -> TrainedWeeklyModel:
        x_train, y_train = self.feature_service.build_weekly_training_samples(weekly_rows)
        if len(x_train) < self.min_training_samples:
            raise ValueError(
                f"Insufficient weekly samples for model training: required {self.min_training_samples}, got {len(x_train)}."
            )
        model = self._build_model()
        model.fit(x_train, y_train)
        return TrainedWeeklyModel(model=model, training_samples=len(x_train), weekly_rows=len(weekly_rows))

    def evaluate_with_holdout(self, weekly_rows: list[WeeklyMoodAggregate]) -> WeeklyEvaluationResult:
        return self.evaluate_walk_forward(weekly_rows)

    def evaluate_walk_forward(self, weekly_rows: list[WeeklyMoodAggregate]) -> WeeklyEvaluationResult:
        x_train, y_train = self.feature_service.build_weekly_training_samples(weekly_rows)
        if len(weekly_rows) < self.min_training_samples + 1:
            return WeeklyEvaluationResult(
                weekly_rows=len(weekly_rows),
                training_samples=len(x_train),
                mae=None,
                rmse=None,
                r2=None,
                accuracy_within_half_point=None,
                evaluation_points=0,
                actuals=[],
                predictions=[],
                validation_mode="walk_forward",
            )

        actuals: list[float] = []
        predictions: list[float] = []

        for test_index in range(self.min_training_samples + 1, len(weekly_rows)):
            train_rows = weekly_rows[:test_index]
            train_x, train_y = self.feature_service.build_weekly_training_samples(train_rows)
            if len(train_x) < self.min_training_samples:
                continue

            model = self._build_model()
            model.fit(train_x, train_y)

            feature_week = weekly_rows[test_index - 1]
            previous_weeks = weekly_rows[max(0, test_index - 4) : test_index - 1]
            features = self.feature_service.build_weekly_feature_vector(feature_week, previous_weeks=previous_weeks)
            prediction = float(model.predict([features])[0])
            actual = float(weekly_rows[test_index].avg_mood)
            predictions.append(prediction)
            actuals.append(actual)

        if not actuals:
            return WeeklyEvaluationResult(
                weekly_rows=len(weekly_rows),
                training_samples=len(x_train),
                mae=None,
                rmse=None,
                r2=None,
                accuracy_within_half_point=None,
                evaluation_points=0,
                actuals=[],
                predictions=[],
                validation_mode="walk_forward",
            )

        mae = float(mean_absolute_error(actuals, predictions))
        rmse = float(sqrt(mean_squared_error(actuals, predictions)))
        r2 = float(r2_score(actuals, predictions)) if len(actuals) > 1 else None
        accuracy_within_half_point = float(
            sum(abs(actual - predicted) <= 0.5 for actual, predicted in zip(actuals, predictions)) / len(actuals)
        )
        return WeeklyEvaluationResult(
            weekly_rows=len(weekly_rows),
            training_samples=len(x_train),
            mae=mae,
            rmse=rmse,
            r2=r2,
            accuracy_within_half_point=accuracy_within_half_point,
            evaluation_points=len(actuals),
            actuals=actuals,
            predictions=predictions,
            validation_mode="walk_forward",
        )

    def _build_model(self) -> RandomForestRegressor:
        return RandomForestRegressor(
            n_estimators=140,
            max_depth=7,
            min_samples_leaf=2,
            random_state=self.random_state,
        )

    def save_model(self, trained_model: TrainedWeeklyModel, file_path: str) -> None:
        """Persist a trained model to disk using joblib."""
        path = Path(file_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(trained_model, path)

    def load_model(self, file_path: str) -> TrainedWeeklyModel:
        """Load a previously saved model from disk."""
        path = Path(file_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        return joblib.load(path)
