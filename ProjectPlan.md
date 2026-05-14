# Master Project Checklist

Exam Project - AI-DM / Decision-Making ML  
Status updated: 2026-02-14

## Phase 1 - Project Setup and Scope Freezing
- [x] Write one-sentence project mission
- [x] Define what is in scope
- [x] Define what is explicitly out of scope
- [x] Define minimum success criteria
- [x] Freeze AI-DM features to be reused
- [x] Create `/experiment` folder
- [x] Add README explaining experiment purpose

Evidence:
- `README.md`
- `experiment/README.md`

## Phase 2 - Narrative Environment and Agent Design
### Narrative environment
- [x] Define one fixed narrative scenario
- [x] Write scenario description (5-8 sentences)
- [x] Identify decision points
- [x] Define controllable context variables (threat/time/scarcity)

### Synthetic agents
- [x] Define personality trait schema
- [x] Normalize traits to numeric ranges (0-1)
- [x] Create 4-6 agent archetypes
- [x] Store agent definitions as JSON
- [x] Implement personality -> decision mapping
- [x] Add bounded randomness to decisions

### Outcomes
- [x] Define success conditions
- [x] Define failure conditions
- [x] Define neutral outcomes
- [x] Ensure outcomes are logged deterministically

Evidence:
- `configs/scenario.json`
- `configs/agents.json`
- `src/exam_project/simulation.py`

## Phase 3 - Data Generation and Logging
### Logging design
- [x] Define logging schema (columns + types)
- [x] Document schema in README
- [x] Decide storage format (CSV / SQLite)

### Implementation
- [x] Implement logging function
- [x] Log one row per turn
- [x] Include agent traits + context + action text
- [x] Include outcome per decision

### Data generation
- [x] Run agents through identical scenarios
- [x] Repeat simulations with different seeds
- [x] Generate minimum dataset size (>= 2,000 rows)

### Validation
- [x] Check for missing values
- [x] Remove malformed rows
- [x] Verify consistency across runs

Evidence:
- `src/exam_project/simulation.py`
- `src/exam_project/agentic_simulation.py`
- `src/exam_project/scene_memory.py`
- `src/exam_project/dnd5e_engine.py`
- `src/exam_project/processing.py`
- `data/raw/raw_events.csv`
- `data/raw/raw_events_20260214_075130.sqlite`
- `data/raw/narratives.jsonl`

## Phase 4 - Data Processing and Feature Engineering
- [x] Load raw data into Pandas
- [x] Separate text and structured fields
- [x] Handle missing or null values
- [x] Define feature extraction rules
- [x] Extract action type
- [x] Extract risk level
- [x] Extract cooperation level
- [x] Detect rule violations
- [x] Encode categorical variables
- [x] Normalize numerical features
- [x] Save processed dataset
- [x] Version datasets for reproducibility

Evidence:
- `src/exam_project/processing.py`
- `data/processed/processed_events.csv`
- `data/processed/dataset_version_20260214_075328.json`

## Phase 5 - Machine Learning Analysis
### Task definition
- [x] Define supervised ML task(s)
- [x] Define unsupervised ML task(s)

### Supervised learning
- [x] Choose baseline model
- [x] Train model
- [x] Validate on test set
- [x] Compare against rule-based baseline
- [x] Add a second supervised model (SVM) for multi-model comparison

### Unsupervised learning
- [x] Choose clustering method
- [x] Reduce dimensionality (PCA)
- [x] Generate clusters
- [x] Interpret cluster characteristics

### Comparison
- [x] Compare model outputs to known agent traits
- [x] Identify mismatches and edge cases

Evidence:
- `src/exam_project/ml_analysis.py`
- `data/models/ml_summary.json`
- `data/models/cluster_assignments.csv`

## Phase 6 - Evaluation, Interpretation and Visualization
- [x] Calculate accuracy / precision / recall / F1
- [x] Compute clustering metrics
- [x] Plot decision distributions
- [x] Plot personality vs behavior
- [x] Visualize clusters (PCA)
- [x] Analyze behavior drift over time
- [x] Identify key behavioral patterns
- [x] Document limitations

Evidence:
- `src/exam_project/evaluation.py`
- `data/reports/evaluation_summary.json`
- `data/plots/decision_distribution.png`
- `data/plots/personality_vs_behavior.png`
- `data/plots/clusters_pca.png`
- `data/plots/behavior_drift.png`

## Phase 7 - Report Writing and Finalization
### Writing
- [x] Write introduction
- [x] Write data and methodology section
- [x] Write ML methods section
- [x] Write results section
- [x] Write discussion and interpretation
- [x] Write limitations
- [ ] Write future work (recommended next step)

### Finalization
- [x] Proofread report artifacts
- [x] Cross-check objectives vs results
- [x] Ensure reproducibility claims are valid
- [ ] Final formatting for submission package
- [ ] Submit project

Evidence:
- `README.md`
- `data/reports/pipeline_report.json`

## Process Evidence (what was done)
1. Read project plan and created exam-focused architecture in `src/exam_project/`.
2. Bundled D&D 5e data source in `resources/rules_5e` and loaded it via `Dnd5eRuleCorpus` in `src/exam_project/rules.py`.
3. Implemented deterministic simulation + logging in `src/exam_project/simulation.py`.
4. Implemented cleaning and feature engineering in `src/exam_project/processing.py`.
5. Implemented supervised and unsupervised ML in `src/exam_project/ml_analysis.py`.
6. Implemented evaluation and plots in `src/exam_project/evaluation.py`.
7. Wired full pipeline in `src/exam_project/pipeline.py` and `run_pipeline.py`.
8. Executed end-to-end run and validated outputs.
9. Added `agentic` mode where AI agents interact with an AI DM and narrative turns are logged.
10. Added session memory and scene segmentation with per-session `events.jsonl` and `scenes.jsonl`.
11. Added D&D-style rule enforcement (attack rolls/ability checks with d20, AC/DC, crits, and failures).

## Current Run Snapshot
- Run id: `run_20260214_113400`
- Generated rows: `2400`
- Report timestamp (UTC): `2026-02-14T11:36:15.315799+00:00`
- Pipeline report: `data/reports/pipeline_report.json`
