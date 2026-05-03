Model Evaluation V5

Purpose:
Describe v5 experimental training using time-aware validation (walk-forward) and whether v5 improves on the baseline.

Why time-aware validation:
- The prediction target is the next week's average mood. Weeks are ordered in time; randomly shuffling breaks temporal causality and leaks future information into training.
- Walk-forward (expanding-window) validation simulates the production use-case where a model is trained on past weeks and evaluated on future weeks.

Why not shuffle:
- Shuffling assumes i.i.d. samples. Weekly mood has temporal structure (seasonality, trends, interventions). Shuffling will overestimate performance and hide overfitting.

Baseline:
- Predict next-week average mood = current-week average mood. Use MAE and RMSE to compare. Baseline is simple and strong for slowly-changing signals.
- Baseline_with_trend uses current-week average plus 0.3 * weekly_trend, clamped to [1, 5].

v5 approach:
- Dataset: `datasets/v2/serinity_mood_ml_flat_dataset_v2.csv`
- Same weekly supervised framing: X = features from week N, y = average mood in week N+1
- Features: stable weekly aggregates and lag/rolling features from `MoodFeatureService`; explicitly avoid any future-derived features or the target in inputs.
- Model: constrained LightGBM (preferred) with small `max_depth`/`num_leaves`, low `learning_rate`, `subsample`/`colsample_bytree` and early stopping. Falling back to `HistGradientBoostingRegressor` if LightGBM is not available.
- Feature selection: optional top-k (correlation on training-only folds) to prefer fewer, more stable features when validation improves.
- Validation: expanding-window / walk-forward. No shuffling.

Results (run on 2026-05-02):
- LightGBM was not available in the environment, so sklearn-only candidates were evaluated.
- Baseline (predict next week = current week avg): MAE 0.1018, RMSE 0.1296.
- Baseline_with_trend (avg + 0.3 * weekly_trend, clamped 1-5): MAE 0.1107, RMSE 0.1356.
- Best candidate MAE (sklearn): GradientBoostingRegressor with no_signal_counts and params
	{"learning_rate": 0.03, "max_depth": 3, "n_estimators": 250}.
	Walk-forward MAE 0.1201, RMSE 0.1556, R2 0.5985.
- Train vs validation gap for the best candidate: train MAE 0.0033, validation MAE 0.1201, gap 0.1168 (overfit flag true).
- Top_k_8 improved over full features in a few runs but did not beat the baseline.
- Removing signal counts helped slightly; it produced the lowest MAE among the sklearn candidates.
- Lag-only features (avg, min, max, std, trend, previous_week_avg, last_2_weeks_avg, last_4_weeks_avg, entry counts) underperformed full and no_signal_counts.
- All overfitted models were rejected by selection logic; overfit models are not promoted to v5.
- Final selection: baseline_with_trend, because all ML models were overfitted or worse than baseline.

Metrics reported by the training script (`ml-service/scripts/train_model_v5.py`):
- number of weekly rows
- number of supervised samples
- number of walk-forward folds (evaluation points)
- baseline MAE / RMSE
- model MAE / RMSE / R2
- accuracy within +/- 0.5 mood points
- train MAE (in-sample) vs validation MAE gap
- heuristic overfitting flag and final recommendation

Overfitting guidance:
- A large gap where in-sample train MAE is substantially lower than walk-forward MAE indicates overfitting. We flag when the validation MAE is more than ~4x higher or the absolute gap is > 0.1.
- If v5 is better than baseline on walk-forward and not flagged as overfitted, it is a strong candidate to iterate toward production. Otherwise keep v2 as the demo model and treat v5 as an experiment.

Recommendation:
- Current v5 experiments did not beat the baseline; keep v2 as the demo model and keep v5 as an experiment.
- If LightGBM is installed, re-run the experiment runner to compare constrained LightGBM against the baseline.
- Overfitted models were rejected from selection; if all ML models are overfitted or worse than baseline, the fallback is baseline_with_trend.
- Do not claim clinical accuracy - this is a wellness prototype and a wellness indicator, not a medical diagnosis.
