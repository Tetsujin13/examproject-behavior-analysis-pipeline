"""
settings.py
-----------
Central path resolution for pipeline artifacts and optional external 5e sources.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Paths:
    project_root: Path
    source_5e_dir: Path
    raw_dir: Path
    processed_dir: Path
    models_dir: Path
    reports_dir: Path
    plots_dir: Path


def get_paths() -> Paths:
    """Resolve project directories, create expected output folders, and return typed paths."""
    project_root = Path(__file__).resolve().parents[2]
    source_env = os.getenv("DND5E_SOURCE_DIR", "").strip()
    default_source = project_root / "resources" / "rules_5e"
    source_5e_dir = Path(source_env) if source_env else default_source

    data_dir = project_root / "data"
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    models_dir = data_dir / "models"
    reports_dir = data_dir / "reports"
    plots_dir = data_dir / "plots"

    for directory in (raw_dir, processed_dir, models_dir, reports_dir, plots_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return Paths(
        project_root=project_root,
        source_5e_dir=source_5e_dir,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        models_dir=models_dir,
        reports_dir=reports_dir,
        plots_dir=plots_dir,
    )
