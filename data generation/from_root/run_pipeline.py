from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _load_run_pipeline():
    module = importlib.import_module("exam_project.pipeline")
    return module.run_pipeline


def _run_prepare_inputs():
    module = importlib.import_module("prepare_raw_inputs")
    module.main()


if __name__ == "__main__":
    skip_prepare = os.getenv("EXAM_SKIP_PREPARE", "").strip().lower() in {"1", "true", "yes"}
    if not skip_prepare:
        print("Preparing raw inputs...")
        _run_prepare_inputs()

    run_pipeline = _load_run_pipeline()
    report = run_pipeline()
    print(json.dumps({"raw_csv": report["raw_csv"]}, indent=2))
    print("Pipeline completed. Full report: data/reports/pipeline_report.json")
