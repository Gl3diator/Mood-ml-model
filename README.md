# Serinity Mood ML Model Service — v5

FastAPI microservice for the **Serinity Mood Control** module.

The Symfony web application keeps the real workflow, authentication, database access and UI. This service only receives mood data as JSON and returns a next-week wellness prediction as JSON.

> Academic/medical boundary: this is a wellness prediction prototype for project validation. It is **not** a medical diagnosis, therapy replacement or crisis tool.

---

## What is inside this repository

```text
datasets/                         # Generated mood datasets
datasets/v2/                      # v2 flat/daily/weekly datasets used by v5
docs/ml/MODEL_EVALUATION_V5.md    # v5 evaluation notes
ml-service/                       # FastAPI service
ml-service/app/                   # API, schemas, services
ml-service/models/serinity_v5.joblib
ml-service/models/serinity_v5_metadata.json
scripts/serinity_mood_ml.sh       # setup/run/test/git/server helper
```

---

## v5 model summary

The deployed model is:

```text
serinity-v5-baseline-with-trend
```

The saved artifact is:

```text
ml-service/models/serinity_v5.joblib
```

The v5 selection logic rejected overfitted ML candidates and selected a safer baseline-with-trend strategy:

```text
next_week_prediction = avg_mood_this_week + 0.3 * weekly_trend
```

### v5 metadata

| Item | Value |
|---|---|
| Selected model | `baseline_with_trend` |
| Trend weight | `0.3` |
| Features | `avg_mood_this_week`, `weekly_trend` |
| Evaluation date | `2026-05-02T01:41:53.739574Z` |
| Validation | Walk-forward / time-aware validation |
| Overfit flag | `False` |
| MAE | `0.1107` |
| RMSE | `0.1356` |
| R² | `0.6949` |
| Accuracy within ±0.5 | `100%` |

Selection reason from metadata:

```text
All ML models were overfitted or worse than baseline; selected baseline_with_trend fallback.
```

---

## Model visuals from the provided package

### Weekly average mood heatmap

![Weekly average mood heatmap](ml-service/reports/v2_report/heatmap_weekly_avg_mood.png)

### Feature importance

![Feature importance](ml-service/reports/v2_report/feature_importance.png)

### Predicted vs actual

![Predicted vs actual](ml-service/reports/v2_report/predicted_vs_actual.png)

### Residuals histogram

![Residuals histogram](ml-service/reports/v2_report/residuals_hist.png)

### V1 vs V2 metrics comparison

![V1 vs V2 comparison metrics](ml-service/reports/v1_vs_v2_report/comparison_metrics.png)

### Previous experiment assets

![V3 learning curve](ml-service/models/learning_curve_v3.png)

![V4 predicted vs actual](ml-service/models/predicted_vs_actual_v4.png)

![V4 residuals](ml-service/models/residuals_v4.png)

---

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Check service/model status |
| `POST` | `/api/v1/mood/prediction/next-week` | Predict next-week mood score |

The prediction endpoint requires:

```text
X-Internal-Api-Key: <SERINITY_ML_API_KEY>
```

---

## 1. Launch locally on port 8005

From the repository root:

```bash
chmod +x scripts/serinity_mood_ml.sh
./scripts/serinity_mood_ml.sh setup
PORT=8005 SERINITY_ML_API_KEY=dev-secret-key ./scripts/serinity_mood_ml.sh run
```

Open another terminal and test:

```bash
PORT=8005 ./scripts/serinity_mood_ml.sh health
PORT=8005 SERINITY_ML_API_KEY=dev-secret-key ./scripts/serinity_mood_ml.sh predict
```


Local test proof generated in this workspace:

```text
ml-service/reports/local_test_8005.json
```

Expected `/health` shape:

```json
{
  "status": "ok",
  "model": "loaded",
  "mode": "baseline_with_trend",
  "dataset": "available"
}
```

---

## 2. Manual curl test

```bash
curl -sS -X POST "http://127.0.0.1:8005/api/v1/mood/prediction/next-week" \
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
        "moodLevel": 3.0,
        "emotions": ["stressed", "tired"],
        "influences": ["school-work", "sleep"]
      },
      {
        "entryDate": "2026-04-21T20:10:00",
        "momentType": "EVENING",
        "moodLevel": 4.0,
        "emotions": ["calm"],
        "influences": ["music", "relaxation"]
      },
      {
        "entryDate": "2026-04-24T19:00:00",
        "momentType": "EVENING",
        "moodLevel": 3.5,
        "emotions": ["motivated"],
        "influences": ["friends", "exercise"]
      }
    ]
  }'
```

---

## 3. Push to GitHub

Create an empty GitHub repository, then run:

```bash
./scripts/serinity_mood_ml.sh git-push git@github.com:<your-user>/<your-repo>.git
```

Or with HTTPS:

```bash
./scripts/serinity_mood_ml.sh git-push https://github.com/<your-user>/<your-repo>.git
```

Notes:

- `.venv/` is ignored by `.gitignore`.
- `.env` is ignored by `.gitignore`.
- Keep `ml-service/.env.example` committed.
- Keep `ml-service/models/serinity_v5.joblib` committed because the server should launch v5 without retraining.

---

## 4. Curl from GitHub to server and launch

On your server:

```bash
sudo dnf install -y python3 python3-pip unzip curl git
```

Then download the GitHub archive and launch:

```bash
curl -L https://github.com/<your-user>/<your-repo>/archive/refs/heads/main.zip -o /tmp/serinity-mood-ml.zip
sudo rm -rf /opt/serinity-mood-ml /tmp/serinity-mood-ml-src
mkdir -p /tmp/serinity-mood-ml-src
unzip -q /tmp/serinity-mood-ml.zip -d /tmp/serinity-mood-ml-src
sudo mkdir -p /opt/serinity-mood-ml
sudo cp -a /tmp/serinity-mood-ml-src/*/. /opt/serinity-mood-ml/
sudo chown -R "$USER:$USER" /opt/serinity-mood-ml

cd /opt/serinity-mood-ml
./scripts/serinity_mood_ml.sh setup
PORT=8005 HOST=0.0.0.0 SERINITY_ML_API_KEY='change-this-secret' nohup ./scripts/serinity_mood_ml.sh run > serinity-mood-ml.log 2>&1 &
```

Test from the server:

```bash
curl http://127.0.0.1:8005/health
```

Test from your laptop:

```bash
curl http://<server-ip>:8005/health
```

Make sure the server firewall allows port `8005` if you need external access:

```bash
sudo firewall-cmd --add-port=8005/tcp --permanent
sudo firewall-cmd --reload
```

---

## 5. Optional systemd service

After installing the repository in `/opt/serinity-mood-ml`:

```bash
cd /opt/serinity-mood-ml
sudo SERINITY_ML_API_KEY='change-this-secret' ./scripts/serinity_mood_ml.sh install-systemd /opt/serinity-mood-ml
```

Useful systemd commands:

```bash
sudo systemctl status serinity-mood-ml
sudo journalctl -u serinity-mood-ml -f
sudo systemctl restart serinity-mood-ml
```

---

## Symfony integration notes

Your Symfony Mood module should call:

```text
POST http://127.0.0.1:8005/api/v1/mood/prediction/next-week
```

With header:

```text
X-Internal-Api-Key: <same key as SERINITY_ML_API_KEY>
```

Recommended Symfony `.env.local` values:

```dotenv
SERINITY_ML_URL=http://127.0.0.1:8005
SERINITY_ML_API_KEY=change-this-secret
```

---

## Grille S3 alignment

This service helps the Mood/Journal module with:

| Rubric proof | Evidence here |
|---|---|
| Value-added | ML-powered next-week mood forecast |
| Scenario/data | Dataset files and example JSON request |
| Performance proof | `/health` and curl commands can be used in screenshots |
| Technical mastery | Separate FastAPI microservice, API key, v5 artifact loading |
| Documentation | README, model evaluation file, scripts, visuals |
