# Serinity Mood ML Demo Dataset

This package contains synthetic demo/training data for the Serinity **Mood Control** module.

## Files

- `serinity_mood_ml_seed.sql`  
  SQL seed file that inserts realistic mood history into the existing Serinity database.
- `serinity_mood_ml_flat_dataset.csv`  
  Flat ML-friendly export: one row per mood entry.
- `serinity_mood_ml_daily_dataset.csv`  
  Daily aggregate view: one row per day, useful for checking weekly forecast behavior.

## Target user

The seed uses this existing demo user ID from the current database dump:

```text
6affa2df-dda9-442d-99ee-d2a3c1e78c64
```

## Dataset size

```text
Mood entries: 291
Days covered: 106
Date range: 2026-01-15 to 2026-04-30
Mood entry IDs: 1001 to 1291
Average mood: 3.42
Min mood: 1
Max mood: 5
```

Context distribution:

```text
{
  "regular": 124,
  "deadline": 90,
  "recovery": 77
}
```

## Import command

From your Symfony project or anywhere with MySQL/MariaDB access:

```bash
mysql -u root -p serinity < serinity_mood_ml_seed.sql
```

If your database name is different:

```bash
mysql -u root -p your_database_name < serinity_mood_ml_seed.sql
```

## Why this dataset is useful for the FastAPI model

The data includes realistic repeated patterns:

- weekday school/work pressure
- deadline periods
- sleep/tiredness patterns
- exercise, music, friends, and relaxation as positive supports
- daily and moment-based entries
- enough history for a next-week forecast model

## Safety note

This dataset is synthetic and intended only for academic/demo validation.  
The prediction feature should be presented as a wellness-tracking forecast, not a medical diagnosis.
