# ML Results Report (Claude Latest Curated)

## Run Context

- Input dataset: `output/raw_events_claude_latest_curated.csv`
- Rows: `512`
- Sessions: `23`
- Agents: `5`
- Scenarios: `fixed_scenario`, `scenario_project`
- Outputs directory: `output/figures_claude_latest_curated/`

## Technique Results

### Technique 1 — Random Forest (Action Type Prediction)

- Accuracy (with personality features): `0.6931`
- Accuracy (without personality features): `0.6436`
- Personality signal gap: `+0.0495` (~`+5.0pp`)

Top RF feature importances:

1. `cognitive_load` (`0.0813`)
2. `wound_pressure` (`0.0718`)
3. `total_wound_magnitude` (`0.0662`)
4. `stress_level` (`0.0621`)
5. `hero_access` (`0.0596`)
6. `function_access_gap` (`0.0553`)
7. `scarcity` (`0.0552`)
8. `session_progress` (`0.0528`)
9. `rest_deprivation` (`0.0514`)
10. `stress_slope_3` (`0.0509`)

### Technique 2 — Logistic Regression (Shadow Escalation)

- Accuracy: `0.7426`

Largest-magnitude coefficients:

1. `stress_level` (`+1.4627`)
2. `session_progress` (`-0.7035`)
3. `tertiary_access` (`-0.6620`)
4. `stress_slope_3` (`+0.3821`)
5. `stat_CON` (`+0.2809`)
6. `active_wound_count` (`+0.2613`)

### Technique 3 — LSTM (Stress Forecasting)

- LSTM RMSE: `0.1885`
- Linear baseline RMSE: `0.1166`
- Sequences used: `19`

Result: On this dataset, LSTM underperformed the linear baseline.

### Technique 4 — K-Means (Session Clustering)

- Best `k`: `2`
- Best silhouette score: `0.3553`
- Session feature rows clustered: `23`

### Technique 5 — UMAP (Behavior Space)

- Embedded sessions: `23`
- Export: `output/figures_claude_latest_curated/umap_embedding.csv`

## Artifacts Generated

- Metrics JSON: `output/figures_claude_latest_curated/ml_results.json`
- Engineered events: `output/figures_claude_latest_curated/engineered_events.csv`
- Session features: `output/figures_claude_latest_curated/session_features.csv`
- UMAP embedding: `output/figures_claude_latest_curated/umap_embedding.csv`
- Plots: `plot_01_...png` through `plot_21_...png`

## Practical Readout

1. Personality signal is present but moderate (`~5pp` gain).
2. Stress and wound-derived variables dominate predictive importance.
3. Shadow escalation is predictable with current features.
4. Sequence modeling is likely data-limited at current session count (LSTM < linear baseline).
