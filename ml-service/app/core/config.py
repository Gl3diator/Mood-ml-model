from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Serinity ML Service"
    app_version: str = "5.0.0"
    model_name: str = "serinity-v5-baseline-with-trend"
    serinity_ml_api_key: str = "change-me"
    datasets_dir: str | None = None
    model_artifact_path: str | None = None
    random_state: int = 42
    min_training_samples: int = 6

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
