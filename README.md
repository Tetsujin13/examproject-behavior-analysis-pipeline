# ExamProject: Data Pipeline

This project runs a full behavioral data pipeline:

1. Read raw event data
2. Process and encode features
3. Run ML analysis (supervised + clustering)
4. Generate evaluation outputs (JSON + plots)

## Project Structure

Main folders:

- `data_pipeline/src/exam_project/` - core pipeline code
- `data_pipeline/data/input/raw/` - raw input CSV files
- `data_pipeline/data/processed/` - processed dataset + version metadata
- `data_pipeline/data/models/` - ML outputs (`ml_summary.json`, cluster assignments)
- `data_pipeline/data/plots/` - generated figures
- `data_pipeline/data/reports/` - final report JSON outputs

## Core Code Files

Inside `data_pipeline/src/exam_project/`:

- `processing.py`  
  Reads raw CSV, enforces schema, engineers/normalizes features, writes processed CSV and dataset-version JSON.

- `ml_analysis.py`  
  Reads processed CSV, trains supervised models, runs KMeans/PCA, writes model artifacts.

- `evaluation.py`  
  Reads raw CSV + ML artifacts, computes key findings/limitations, writes evaluation summary and plots.

- `pipeline.py`  
  Orchestrates end-to-end execution across stages.

- `__init__.py`  
  Package marker.

## Required Input Location

Default pipeline input file:

`data_pipeline/data/input/raw/raw_events.csv`

If `raw_events.csv` is placed directly in `data_pipeline/`, it will not be used by default.

## Setup

From project root (`ExamProject`):

```powershell
python -m pip install -r requirements.txt
```

## Run End-to-End

Set Python path and run the package pipeline:

```powershell
$env:PYTHONPATH = ".\data_pipeline\src"
python -m exam_project.pipeline
```

## Run Stages Manually

```python
from pathlib import Path
from exam_project.processing import process_dataset
from exam_project.ml_analysis import run_ml
from exam_project.evaluation import run_evaluation

base = Path("data_pipeline/data")
raw_csv = base / "input/raw/raw_events.csv"
processed_csv = base / "processed/processed_events.csv"
models_dir = base / "models"
plots_dir = base / "plots"
reports_dir = base / "reports"

process_dataset(
    raw_csv=raw_csv,
    output_csv=processed_csv,
    version_dir=base / "processed",
)

run_ml(
    processed_csv=processed_csv,
    model_dir=models_dir,
)

run_evaluation(
    raw_csv=raw_csv,
    ml_summary_json=models_dir / "ml_summary.json",
    cluster_csv=models_dir / "cluster_assignments.csv",
    plot_dir=plots_dir,
    report_dir=reports_dir,
)
```

## Folder Creation Behavior

- `processing.py` creates output folders for processed CSV/version JSON.
- `ml_analysis.py` creates `model_dir`.
- `evaluation.py` creates `plot_dir` and `report_dir`.

Only the input `raw_events.csv` must exist before running.