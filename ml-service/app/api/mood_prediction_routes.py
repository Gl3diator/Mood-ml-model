from fastapi import APIRouter, Depends, Header, HTTPException, status

from app.core.config import get_settings
from app.schemas.mood_prediction_schema import MoodPredictionRequest, MoodPredictionResponse
from app.services.mood_prediction_service import get_prediction_service

router = APIRouter(prefix="/api/v1/mood/prediction", tags=["Mood Prediction"])


def _validate_internal_key(x_internal_api_key: str | None = Header(None, alias="X-Internal-Api-Key")) -> None:
    settings = get_settings()
    if not x_internal_api_key or x_internal_api_key != settings.serinity_ml_api_key:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid internal API key.")


@router.post("/next-week", response_model=MoodPredictionResponse)
def predict_next_week_mood(
    payload: MoodPredictionRequest,
    _: None = Depends(_validate_internal_key),
) -> MoodPredictionResponse:
    settings = get_settings()
    service = get_prediction_service(settings)
    try:
        return service.predict_from_payload(payload)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Unexpected model error.") from exc
