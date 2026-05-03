from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field


class IncomingMoodEntry(BaseModel):
    entryDate: datetime
    momentType: str
    moodLevel: float = Field(ge=1.0, le=5.0)
    emotions: list[str] = Field(default_factory=list)
    influences: list[str] = Field(default_factory=list)


class MoodPredictionRequest(BaseModel):
    userId: str | None = None
    weekStart: date
    weekEnd: date
    entries: list[IncomingMoodEntry] = Field(default_factory=list)


class DailyForecastItem(BaseModel):
    date: date
    predictedMoodLevel: float = Field(ge=1.0, le=5.0)
    label: Literal["fragile", "watch", "stable"]


class MoodPredictionResponse(BaseModel):
    success: bool = True
    model: str
    generatedAt: datetime
    inputEntries: int
    predictedNextWeekScore: float = Field(ge=1.0, le=5.0)
    nextWeekAverage: float = Field(ge=1.0, le=5.0)
    trend: Literal["improving", "declining", "stable"]
    confidence: int = Field(ge=10, le=90)
    label: Literal["fragile", "watch", "stable"]
    dailyForecast: list[DailyForecastItem]
    insights: list[str]
    recommendations: list[str]
    warning: str | None = None
