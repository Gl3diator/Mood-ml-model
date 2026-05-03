from dataclasses import dataclass, field
from datetime import date, timedelta
from statistics import mean, pstdev

from app.schemas.mood_entry_schema import MoodEntryRecord


@dataclass
class WeeklyMoodAggregate:
    iso_year: int
    iso_week: int
    week_start: date
    week_end: date
    avg_mood: float
    min_mood: float
    max_mood: float
    mood_std: float
    entry_count: int
    low_mood_entry_count: int
    high_mood_entry_count: int
    moment_entry_count: int
    day_reflection_count: int
    first_half_week_avg: float
    second_half_week_avg: float
    weekly_trend: float
    signal_counts: dict[str, int] = field(default_factory=dict)


class MoodFeatureService:
    FEATURE_NAMES = [
        "avg_mood_this_week",
        "min_mood_this_week",
        "max_mood_this_week",
        "mood_std_this_week",
        "entry_count_this_week",
        "low_mood_entry_count",
        "high_mood_entry_count",
        "moment_entry_count",
        "day_reflection_count",
        "first_half_week_avg",
        "second_half_week_avg",
        "weekly_trend",
        "stress_count",
        "tired_count",
        "anxious_count",
        "sad_count",
        "calm_count",
        "happy_count",
        "motivated_count",
        "sleep_count",
        "school_work_count",
        "exercise_count",
        "music_count",
        "friends_count",
        "family_count",
        "social_media_count",
        "caffeine_count",
        "relaxation_count",
        "lag_1_avg_mood",
        "lag_2_avg_mood",
        "lag_3_avg_mood",
        "lag_1_weekly_trend",
        "lag_2_weekly_trend",
        "lag_3_weekly_trend",
        "rolling_3_avg_mood",
        "rolling_3_std_mood",
        "rolling_3_trend",
    ]

    SIGNAL_KEYWORDS = {
        "stress_count": {"stress", "stressed", "pressure", "overwhelmed"},
        "tired_count": {"tired", "fatigue", "exhausted", "sleepy"},
        "anxious_count": {"anxious", "anxiety", "worried", "nervous"},
        "sad_count": {"sad", "down", "low", "hopeless", "lonely"},
        "calm_count": {"calm", "peaceful", "settled", "relaxed"},
        "happy_count": {"happy", "joy", "content", "grateful"},
        "motivated_count": {"motivated", "inspired", "confident", "hopeful", "proud"},
        "sleep_count": {"sleep", "insomnia", "rest", "nap", "tired"},
        "school_work_count": {"school", "work", "study", "exam", "deadline", "class", "job"},
        "exercise_count": {"exercise", "gym", "walk", "run", "yoga", "sport", "workout"},
        "music_count": {"music"},
        "friends_count": {"friends", "friend", "hangout"},
        "family_count": {"family"},
        "social_media_count": {"social media", "instagram", "tiktok", "facebook", "twitter"},
        "caffeine_count": {"caffeine", "coffee", "energy drink"},
        "relaxation_count": {"relaxation", "relax", "meditation", "breathing"},
    }

    def aggregate_by_iso_week(self, entries: list[MoodEntryRecord]) -> list[WeeklyMoodAggregate]:
        weekly_entries: dict[tuple[int, int], list[MoodEntryRecord]] = {}
        for entry in entries:
            iso = entry.entry_date.isocalendar()
            key = (iso.year, iso.week)
            weekly_entries.setdefault(key, []).append(entry)

        weekly_rows: list[WeeklyMoodAggregate] = []
        for (year, week), week_group in sorted(weekly_entries.items()):
            week_start = min(week_group, key=lambda item: item.entry_date).entry_date
            week_start = week_start - timedelta(days=week_start.isoweekday() - 1)
            weekly_rows.append(
                self.aggregate_for_week_range(
                    entries=week_group,
                    week_start=week_start,
                    week_end=week_start + timedelta(days=6),
                )
            )
        return weekly_rows

    def aggregate_for_week_range(
        self,
        entries: list[MoodEntryRecord],
        week_start: date,
        week_end: date,
    ) -> WeeklyMoodAggregate:
        filtered = [entry for entry in entries if week_start <= entry.entry_date <= week_end]
        moods = [float(entry.mood_level) for entry in filtered]
        first_half = [float(entry.mood_level) for entry in filtered if entry.entry_date.weekday() <= 2]
        second_half = [float(entry.mood_level) for entry in filtered if entry.entry_date.weekday() >= 3]
        safe_avg = self._safe_mean(moods, fallback=3.0)
        first_half_avg = self._safe_mean(first_half, fallback=safe_avg)
        second_half_avg = self._safe_mean(second_half, fallback=safe_avg)

        signal_counts = {name: 0 for name in self.SIGNAL_KEYWORDS}
        moment_count = 0
        day_reflection_count = 0
        low_count = 0
        high_count = 0

        for entry in filtered:
            mood = float(entry.mood_level)
            if mood < 2.5:
                low_count += 1
            if mood >= 3.5:
                high_count += 1

            moment_type = (entry.moment_type or "").strip().lower()
            if "day" in moment_type and "morning" not in moment_type and "afternoon" not in moment_type and "evening" not in moment_type:
                day_reflection_count += 1
            else:
                moment_count += 1

            token_text = self._token_text(entry)
            for signal_name, keywords in self.SIGNAL_KEYWORDS.items():
                if any(keyword in token_text for keyword in keywords):
                    signal_counts[signal_name] += 1

        iso = week_start.isocalendar()
        return WeeklyMoodAggregate(
            iso_year=iso.year,
            iso_week=iso.week,
            week_start=week_start,
            week_end=week_end,
            avg_mood=safe_avg,
            min_mood=min(moods) if moods else 3.0,
            max_mood=max(moods) if moods else 3.0,
            mood_std=float(pstdev(moods)) if len(moods) > 1 else 0.0,
            entry_count=len(filtered),
            low_mood_entry_count=low_count,
            high_mood_entry_count=high_count,
            moment_entry_count=moment_count,
            day_reflection_count=day_reflection_count,
            first_half_week_avg=first_half_avg,
            second_half_week_avg=second_half_avg,
            weekly_trend=second_half_avg - first_half_avg,
            signal_counts=signal_counts,
        )

    def build_weekly_training_samples(self, weekly_rows: list[WeeklyMoodAggregate]) -> tuple[list[list[float]], list[float]]:
        x_train: list[list[float]] = []
        y_train: list[float] = []
        for index in range(1, len(weekly_rows)):
            feature_week = weekly_rows[index - 1]
            previous_weeks = weekly_rows[max(0, index - 4) : index - 1]
            x_train.append(self.build_weekly_feature_vector(feature_week, previous_weeks=previous_weeks))
            y_train.append(float(weekly_rows[index].avg_mood))
        return x_train, y_train

    def build_weekly_feature_vector(
        self,
        week: WeeklyMoodAggregate,
        previous_weeks: list[WeeklyMoodAggregate] | None = None,
    ) -> list[float]:
        previous_weeks = previous_weeks or []
        lag_1_avg_mood = self._history_value(previous_weeks, 1, "avg_mood", week.avg_mood)
        lag_2_avg_mood = self._history_value(previous_weeks, 2, "avg_mood", lag_1_avg_mood)
        lag_3_avg_mood = self._history_value(previous_weeks, 3, "avg_mood", lag_2_avg_mood)
        lag_1_weekly_trend = self._history_value(previous_weeks, 1, "weekly_trend", week.weekly_trend)
        lag_2_weekly_trend = self._history_value(previous_weeks, 2, "weekly_trend", lag_1_weekly_trend)
        lag_3_weekly_trend = self._history_value(previous_weeks, 3, "weekly_trend", lag_2_weekly_trend)

        recent_window = [week, *reversed(previous_weeks[-2:])]
        recent_moods = [item.avg_mood for item in recent_window]
        rolling_3_avg_mood = self._safe_mean(recent_moods, fallback=week.avg_mood)
        rolling_3_std_mood = float(pstdev(recent_moods)) if len(recent_moods) > 1 else 0.0
        rolling_3_trend = recent_moods[0] - recent_moods[-1] if len(recent_moods) > 1 else 0.0

        vector = [
            week.avg_mood,
            week.min_mood,
            week.max_mood,
            week.mood_std,
            float(week.entry_count),
            float(week.low_mood_entry_count),
            float(week.high_mood_entry_count),
            float(week.moment_entry_count),
            float(week.day_reflection_count),
            week.first_half_week_avg,
            week.second_half_week_avg,
            week.weekly_trend,
        ]
        vector.extend(float(week.signal_counts.get(name, 0)) for name in self.SIGNAL_KEYWORDS)
        vector.extend(
            [
                float(lag_1_avg_mood),
                float(lag_2_avg_mood),
                float(lag_3_avg_mood),
                float(lag_1_weekly_trend),
                float(lag_2_weekly_trend),
                float(lag_3_weekly_trend),
                float(rolling_3_avg_mood),
                float(rolling_3_std_mood),
                float(rolling_3_trend),
            ]
        )
        return vector

    def detect_pattern_insights(self, weekly_rows: list[WeeklyMoodAggregate]) -> list[str]:
        if not weekly_rows:
            return ["No input patterns detected yet. Keep tracking mood entries across the week."]

        insights: list[str] = []
        recent = weekly_rows[-1]
        if recent.signal_counts.get("stress_count", 0) > 0 and recent.avg_mood < 3.3:
            insights.append("Stress signals appear with lower mood in the current week snapshot.")
        if (recent.signal_counts.get("tired_count", 0) + recent.signal_counts.get("sleep_count", 0)) > 0 and recent.avg_mood < 3.3:
            insights.append("Tiredness or sleep-related signals are present during lower mood periods.")
        if recent.signal_counts.get("school_work_count", 0) > 0 and recent.avg_mood < 3.4:
            insights.append("School/work signals may be linked with lower mood this week.")
        if (
            recent.signal_counts.get("exercise_count", 0)
            + recent.signal_counts.get("relaxation_count", 0)
            + recent.signal_counts.get("music_count", 0)
            > 0
            and recent.avg_mood >= 3.4
        ):
            insights.append("Exercise, relaxation, or music signals align with better mood this week.")
        if not insights:
            insights.append("Current weekly patterns are mild; more entries improve insight quality.")
        return insights

    @staticmethod
    def _safe_mean(values: list[float], fallback: float) -> float:
        if not values:
            return float(fallback)
        return float(mean(values))

    @staticmethod
    def _token_text(entry: MoodEntryRecord) -> str:
        raw = [*entry.emotions, *entry.influences]
        normalized = [token.strip().lower().replace("-", " ").replace("_", " ") for token in raw if token and token.strip()]
        return " ".join(normalized)

    @staticmethod
    def _history_value(
        previous_weeks: list[WeeklyMoodAggregate],
        lag: int,
        attribute_name: str,
        fallback: float,
    ) -> float:
        if len(previous_weeks) >= lag:
            return float(getattr(previous_weeks[-lag], attribute_name))
        return float(fallback)
