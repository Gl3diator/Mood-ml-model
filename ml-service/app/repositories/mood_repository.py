from collections import defaultdict
from datetime import datetime

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.schemas.mood_entry_schema import MoodEntryRecord

# Keep table and FK names in one place so adapting to schema naming differences is easy.
TABLES = {
    "mood_entry": "mood_entry",
    "emotion": "emotion",
    "influence": "influence",
    "mood_entry_emotion": "mood_entry_emotion",
    "mood_entry_influence": "mood_entry_influence",
}

COLUMNS = {
    "mood_entry": {
        "id": "id",
        "user_id": "user_id",
        "entry_date": "entry_date",
        "moment_type": "moment_type",
        "mood_level": "mood_level",
    },
    "emotion": {"id": "id", "name": "name"},
    "influence": {"id": "id", "name": "name"},
    "mood_entry_emotion": {
        "mood_entry_fk": "mood_entry_id",
        "emotion_fk": "emotion_id",
    },
    "mood_entry_influence": {
        "mood_entry_fk": "mood_entry_id",
        "influence_fk": "influence_id",
    },
}


class MoodRepository:
    def __init__(self, db: Session) -> None:
        self.db = db

    def fetch_user_mood_entries(self, user_id: str) -> list[MoodEntryRecord]:
        entries_sql = text(
            f"""
            SELECT
                me.{COLUMNS["mood_entry"]["id"]} AS mood_entry_id,
                me.{COLUMNS["mood_entry"]["user_id"]} AS user_id,
                me.{COLUMNS["mood_entry"]["entry_date"]} AS entry_date,
                me.{COLUMNS["mood_entry"]["moment_type"]} AS moment_type,
                me.{COLUMNS["mood_entry"]["mood_level"]} AS mood_level
            FROM {TABLES["mood_entry"]} me
            WHERE me.{COLUMNS["mood_entry"]["user_id"]} = :user_id
            ORDER BY me.{COLUMNS["mood_entry"]["entry_date"]} ASC, me.{COLUMNS["mood_entry"]["id"]} ASC
            """
        )
        entry_rows = self.db.execute(entries_sql, {"user_id": user_id}).mappings().all()

        if not entry_rows:
            return []

        entry_ids = [int(row["mood_entry_id"]) for row in entry_rows]
        entry_emotions = self._fetch_emotions(entry_ids)
        entry_influences = self._fetch_influences(entry_ids)

        records: list[MoodEntryRecord] = []
        for row in entry_rows:
            raw_date = row["entry_date"]
            parsed_date = (
                raw_date.date() if isinstance(raw_date, datetime) else raw_date
            )
            mood_entry_id = int(row["mood_entry_id"])
            records.append(
                MoodEntryRecord(
                    id=mood_entry_id,
                    user_id=str(row["user_id"]),
                    entry_date=parsed_date,
                    moment_type=row["moment_type"],
                    mood_level=float(row["mood_level"]),
                    emotions=entry_emotions[mood_entry_id],
                    influences=entry_influences[mood_entry_id],
                )
            )
        return records

    def _fetch_emotions(self, entry_ids: list[int]) -> dict[int, list[str]]:
        if not entry_ids:
            return defaultdict(list)
        params = {f"id_{i}": value for i, value in enumerate(entry_ids)}
        bind_names = ", ".join(f":id_{i}" for i in range(len(entry_ids)))
        emotions_sql = text(
            f"""
            SELECT
                mee.{COLUMNS["mood_entry_emotion"]["mood_entry_fk"]} AS mood_entry_id,
                e.{COLUMNS["emotion"]["name"]} AS emotion_name
            FROM {TABLES["mood_entry_emotion"]} mee
            JOIN {TABLES["emotion"]} e
              ON e.{COLUMNS["emotion"]["id"]} = mee.{COLUMNS["mood_entry_emotion"]["emotion_fk"]}
            WHERE mee.{COLUMNS["mood_entry_emotion"]["mood_entry_fk"]} IN ({bind_names})
            """
        )
        rows = self.db.execute(emotions_sql, params).mappings().all()
        mapped: dict[int, list[str]] = defaultdict(list)
        for row in rows:
            if row["emotion_name"]:
                mapped[int(row["mood_entry_id"])].append(str(row["emotion_name"]))
        return mapped

    def _fetch_influences(self, entry_ids: list[int]) -> dict[int, list[str]]:
        if not entry_ids:
            return defaultdict(list)
        params = {f"id_{i}": value for i, value in enumerate(entry_ids)}
        bind_names = ", ".join(f":id_{i}" for i in range(len(entry_ids)))
        influences_sql = text(
            f"""
            SELECT
                mei.{COLUMNS["mood_entry_influence"]["mood_entry_fk"]} AS mood_entry_id,
                i.{COLUMNS["influence"]["name"]} AS influence_name
            FROM {TABLES["mood_entry_influence"]} mei
            JOIN {TABLES["influence"]} i
              ON i.{COLUMNS["influence"]["id"]} = mei.{COLUMNS["mood_entry_influence"]["influence_fk"]}
            WHERE mei.{COLUMNS["mood_entry_influence"]["mood_entry_fk"]} IN ({bind_names})
            """
        )
        rows = self.db.execute(influences_sql, params).mappings().all()
        mapped: dict[int, list[str]] = defaultdict(list)
        for row in rows:
            if row["influence_name"]:
                mapped[int(row["mood_entry_id"])].append(str(row["influence_name"]))
        return mapped
