from dataclasses import dataclass, field
from datetime import date


@dataclass
class MoodEntryRecord:
    id: int
    user_id: str
    entry_date: date
    moment_type: str | None
    mood_level: float
    emotions: list[str] = field(default_factory=list)
    influences: list[str] = field(default_factory=list)
