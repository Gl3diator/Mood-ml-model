ML Docs

Quick start (v5 experiment runner)

- This runner compares multiple constrained models under walk-forward validation.
- It never connects to any database and only reads CSV datasets.

Install LightGBM (optional):

```bash
pip install lightgbm
```

Run experiments (from the ml-service folder):

```bash
python scripts/run_ml_experiments.py \
	--dataset ../datasets/v2/serinity_mood_ml_flat_dataset_v2.csv \
	--output reports/ml_experiment_results.csv \
	--save-best models/serinity_v5.joblib
```

Notes:
- Uses the v2 flat dataset by default.
- Saves the best model only if it matches or beats the baseline.
- This is a wellness prediction prototype, not a clinical model.
