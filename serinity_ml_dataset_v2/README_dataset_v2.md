# Serinity Mood ML Dataset v2

Purpose: offline training/debugging dataset for the Serinity FastAPI mood prediction service.

Important rules:
- Do not import this into the production/current MariaDB database.
- FastAPI should not connect to MariaDB in the JSON-in/JSON-out architecture.
- Symfony reads real mood data and sends the latest week as JSON.
- FastAPI trains from these CSV files and returns a next-week mood prediction JSON.
- This is a wellness prediction dataset, not a clinical dataset.

Files:
- `serinity_mood_ml_flat_dataset_v2.csv`: entry-level training data.
- `serinity_mood_ml_daily_dataset_v2.csv`: daily aggregate view.
- `serinity_mood_ml_weekly_dataset_v2.csv`: weekly features with `target_next_week_avg`.
- `example_fastapi_prediction_payload_v2.json`: sample JSON request body for POST `/api/v1/mood/prediction/next-week`.

Dataset size:
- Users: 8
- Weeks per user: 68
- Date range: 2025-01-06 to 2026-04-26
- Flat entries: 10460
- Daily rows: 3808
- Weekly rows: 544
- Weekly supervised samples: 536

Design notes:
- Data includes regular, deadline, exam, fatigue, social, balanced, and recovery contexts.
- Week N behavior is intentionally correlated with week N+1 mood so a supervised weekly model can learn.
- The flat file preserves entry-level emotions, influences, and moment types for feature engineering.
- Use time-based evaluation, not random split, because the task predicts a future week.

Recommended main file for training:
`serinity_mood_ml_flat_dataset_v2.csv`
