# Serinity ML Service (FastAPI)

This FastAPI service is a **pure JSON in / JSON out** ML microservice.

- It **does not access MariaDB**.
- Symfony reads real mood data from MariaDB and sends the latest week as JSON.
- FastAPI loads the checked-in v5 artifact from `models/serinity_v5.joblib`.
- FastAPI returns next-week mood prediction JSON using the v5 baseline-with-trend strategy.

> This prediction is a wellness indicator, not a medical diagnosis.

## Endpoints

- `GET /health`
- `POST /api/v1/mood/prediction/next-week`

## Security

Internal API key required:

- Header: `X-Internal-Api-Key`
- Env: `SERINITY_ML_API_KEY`

## Setup

```bash
cd ml-service
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Required env values:

- `SERINITY_ML_API_KEY`

Optional env values:

- `DATASETS_DIR` (override dataset folder path)
- `MODEL_NAME`
- `MODEL_ARTIFACT_PATH`
- `RANDOM_STATE`
- `MIN_TRAINING_SAMPLES`

## Run

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8005
```

## Health check

```bash
curl -s http://127.0.0.1:8005/health
```

Expected shape:

```json
{
  "status": "ok",
  "model": "loaded",
  "mode": "baseline_with_trend",
  "dataset": "available"
}
```

## Prediction request example

```bash
curl -X POST http://127.0.0.1:8005/api/v1/mood/prediction/next-week \
  -H "Content-Type: application/json" \
  -H "X-Internal-Api-Key: dev-secret-key" \
  -d '{
    "userId": "demo-user",
    "weekStart": "2026-04-20",
    "weekEnd": "2026-04-26",
    "entries": [
      {
        "entryDate": "2026-04-20T09:30:00",
        "momentType": "MORNING",
        "moodLevel": 3,
        "emotions": ["stressed", "tired"],
        "influences": ["school-work", "sleep"]
      },
      {
        "entryDate": "2026-04-21T20:10:00",
        "momentType": "EVENING",
        "moodLevel": 4,
        "emotions": ["calm"],
        "influences": ["music", "relaxation"]
      }
    ]
  }'
```

## Dataset mode for local validation

Run the local dataset script:

```bash
python scripts/test_model_from_dataset.py --dataset flat
python scripts/test_model_from_dataset.py --dataset daily
```

The script is for development/debugging only. It never connects to DB and never writes to DB.

## Important boundaries

- Do **not** import `serinity_mood_ml_seed.sql` automatically.
- FastAPI does not read or write MariaDB.
- Symfony owns DB access, authentication, UI, and workflow orchestration.
