from fastapi import FastAPI

from app.api.mood_prediction_routes import router as mood_prediction_router
from app.core.config import get_settings
from app.services.mood_prediction_service import get_prediction_service

settings = get_settings()
app = FastAPI(title=settings.app_name, version=settings.app_version)


@app.on_event("startup")
def preload_model() -> None:
    # Best-effort preload. If training fails, request-time fallback is still available.
    get_prediction_service(settings).load_or_train_model()


@app.get("/health")
def health() -> dict[str, str]:
    return get_prediction_service(settings).get_health_status()


app.include_router(mood_prediction_router)
