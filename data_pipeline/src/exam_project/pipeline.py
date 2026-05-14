import json
import os
from datetime import datetime
from pathlib import Path

from .evaluation import run_evaluation
from .ml_analysis import run_ml
from .processing import process_dataset

# Returns the directory structure used by the pipeline.
def get_paths(project_root):
    data_root = project_root / "data"
    return {
        "input_raw_dir": data_root / "input" / "raw",
        "processed_dir": data_root / "processed",
        "models_dir": data_root / "models",
        "reports_dir": data_root / "reports",
        "plots_dir": data_root / "plots",
    }

# Runs the complete processing, ML, and evaluation pipeline.
def run_pipeline():

    # Finds the project root. Using Path(__file__) avoids hardcoded paths.
    project_root = Path(__file__).parent.parent.parent
    paths = get_paths(project_root)

    # Uses the default raw CSV path, but allows override via environment variable so that execution can be done across datasets.
    default_raw_csv = paths["input_raw_dir"] / "raw_events.csv"
    raw_csv_env = os.getenv("EXAM_PIPELINE_RAW_CSV")

    # selects the raw csv source.
    # path() converts the environment variable string into a filesystem path object.
    if raw_csv_env:
        raw_csv = Path(raw_csv_env)
    else:
        raw_csv = default_raw_csv

    # stops the execution if the raw input dataset does not exist.
    # validates that the pipeline doesnt have errors.
    if not raw_csv.exists():
        raise FileNotFoundError(
            "Raw input file not found: " + str(raw_csv) + ". "
            "Place a raw CSV at " + str(default_raw_csv) +
            " or set EXAM_PIPELINE_RAW_CSV."
        )

    # defines the standard processed dataset output location.
    processed_csv = paths["processed_dir"] / "processed_events.csv"

    # Step 1: preprocesses the raw dataset and derives ML-ready features.
    # the process also creates metadata.
    processing_result = process_dataset(
        raw_csv=raw_csv,
        output_csv=processed_csv,
        version_dir=paths["processed_dir"],
    )

    # Step 2: runs the supervised and unsupervised ML analysis.
    # This generates model metrics, clustering results, and information about leakage.
    ml_result = run_ml(
        processed_csv=processed_csv,
        model_dir=paths["models_dir"],
    )

    # Step 3: creates plots and the final evaluation report.
    # The evaluation step combines ML outputs with visual information and findings.
    evaluation_result = run_evaluation(
        raw_csv=raw_csv,
        ml_summary_json=paths["models_dir"] / "ml_summary.json",
        cluster_csv=paths["models_dir"] / "cluster_assignments.csv",
        plot_dir=paths["plots_dir"],
        report_dir=paths["reports_dir"],
    )

    # Combines the outputs from all pipeline stages into one final report object.
    final_report = {
        "created_at_utc": datetime.utcnow().isoformat(),
        "raw_csv": str(raw_csv),
        "processing": processing_result,
        "ml": ml_result,
        "evaluation": evaluation_result,
    }

    # Saves the final pipeline report as JSON.
    # Parent directories are created if missing.
    report_path = paths["reports_dir"] / "pipeline_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Exports the final report into a readable format.
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2)

    return final_report