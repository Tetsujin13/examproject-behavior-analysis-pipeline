# ML Results Report (Multi-Agent Task07)

## Run Context

- Input dataset: `output/multi_agent_events_task07_all9_clean_text.csv`
- Rows: `1728`
- Sessions: `9`
- Agents: `8`
- Scenario: `scenario_game` only
- Output directory: `output/figures_multi_agent_task07/`

Data distribution snapshot:

- Action type distribution:
  - `investigate`: `45.3%`
  - `support`: `36.3%`
  - `retreat`: `5.7%`
  - `defend`: `4.5%`
  - `attack`: `4.5%`
  - `deceive`: `3.8%`
- Outcome distribution:
  - `failure`: `42.4%`
  - `success`: `29.0%`
  - `neutral`: `28.6%`

## Technique Results

### Technique 1 — Random Forest (Action Type Prediction)

- Accuracy with personality features: `0.9967`
- Accuracy without personality features: `0.9961`
- Personality signal gap: `+0.0007` (`+0.1pp`)

Top RF feature importances:

1. `total_wound_magnitude` (`0.0674`)
2. `cognitive_load` (`0.0659`)
3. `wound_pressure` (`0.0648`)
4. `function_access_gap` (`0.0450`)
5. `discipline` (`0.0424`)
6. `stress_slope_3` (`0.0405`)
7. `stress_level` (`0.0398`)
8. `hero_access` (`0.0398`)
9. `turns_since_rest` (`0.0387`)
10. `session_progress` (`0.0382`)

Interpretation:
- Accuracy is extremely high in this single-scenario slice.
- Personality features add minimal incremental value over non-personality features in this run.

### Technique 2 — Logistic Regression (Shadow Escalation)

- Accuracy: `0.9089`

Largest-magnitude coefficients:

1. `rest_deprivation` (`-7.1107`)
2. `stress_level` (`+4.2243`)
3. `zone_encoded` (`+2.1035`)
4. `cognitive_load` (`+1.4312`)
5. `auxiliary_access` (`-0.5935`)
6. `scarcity` (`+0.5463`)

Interpretation:
- Escalation is strongly tied to stress/load variables and deprivation dynamics.

### Technique 3 — LSTM (Stress Forecasting)

- LSTM RMSE: `0.0875`
- Linear baseline RMSE: `0.0702`
- Sequences used: `136`

Interpretation:
- LSTM underperformed the linear baseline on this dataset.

### Technique 4 — K-Means (Session Clustering)

- Best `k`: `2`
- Best silhouette score: `0.8088`
- Silhouette scores decline steadily for larger `k`.

Interpretation:
- Session structure is strongly separable into two clusters in this batch.

### Technique 5 — UMAP (Behavior Space)

- Embedded sessions: `9`
- Embedding file: `output/figures_multi_agent_task07/umap_embedding.csv`

## Artifacts

- Metrics JSON: `output/figures_multi_agent_task07/ml_results.json`
- Engineered events: `output/figures_multi_agent_task07/engineered_events.csv`
- Session features: `output/figures_multi_agent_task07/session_features.csv`
- UMAP embedding: `output/figures_multi_agent_task07/umap_embedding.csv`
- Plots: `plot_01_...png` through `plot_21_...png`

## Practical Readout

1. The multi-agent dataset is large enough to run all five techniques cleanly.
2. In this single-scenario subset, behavior is predicted almost perfectly even without personality features.
3. Stress/wound/cognitive-load variables dominate explanatory signal.
4. For exam interpretation, combine this with the curated solo/cooperative run to assess personality signal under broader scenario diversity.
