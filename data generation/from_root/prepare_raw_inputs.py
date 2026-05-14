from __future__ import annotations

"""
Simple raw-data preparation script (intentionally beginner-friendly).

What it does:
1) Finds raw event CSV files in project_sessions.
2) Merges all of them into one big CSV.
3) Also makes one CSV per story.
4) Writes outputs into data_pipeline/data/input/raw.

Notes:
- This script does NOT do fancy cleaning.
- It only stacks rows together and keeps a source_file column for traceability.
"""

import argparse
from pathlib import Path

import pandas as pd


def guess_story_label(file_path: Path) -> str:
    """
    Tries to map a file path to story1/story2/story3.
    If no match, returns 'unknown_story'.
    """
    p = str(file_path).lower()

    # Common folder patterns in this project
    if "fixed_scenario" in p or "story1_fixed_scenario" in p:
        return "story1"
    if "scenario_project" in p or "story2_scenario_project" in p:
        return "story2"
    if "scenario_game" in p or "story3_scenario_game" in p:
        return "story3"

    return "unknown_story"


def collect_input_files(source_root: Path) -> list[Path]:
    """
    Collects the canonical raw event files from project_sessions.
    """
    files: list[Path] = []
    files.extend(source_root.rglob("raw_events.csv"))
    files.extend(source_root.rglob("multi_agent_events.csv"))

    # Remove duplicates while preserving order
    unique_files: list[Path] = []
    seen: set[str] = set()
    for f in files:
        key = str(f.resolve())
        if key not in seen:
            seen.add(key)
            unique_files.append(f)
    return unique_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare merged raw inputs for data pipeline.")
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path(r"/ExamProject/data/raw/project_sessions"),
        help="Folder that contains raw project session data.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(r"/ExamProject/data_pipeline/data/input/raw"),
        help="Folder where merged raw files should be written.",
    )
    args = parser.parse_args()

    source_root = args.source_root
    output_root = args.output_root
    merged_dir = output_root / "merged"

    if not source_root.exists():
        raise FileNotFoundError(f"Source root not found: {source_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    input_files = collect_input_files(source_root)
    if not input_files:
        raise FileNotFoundError(f"No raw_events.csv or multi_agent_events.csv found under {source_root}")

    print(f"Found {len(input_files)} input files.")

    all_frames: list[pd.DataFrame] = []

    for file_path in input_files:
        try:
            df = pd.read_csv(file_path)
        except Exception as exc:
            print(f"Skipping unreadable file: {file_path} ({exc})")
            continue

        # Add simple trace columns so you can track origin later
        df["source_file"] = str(file_path)
        df["story_label"] = guess_story_label(file_path)
        all_frames.append(df)

    if not all_frames:
        raise RuntimeError("No readable CSV data found.")

    full_df = pd.concat(all_frames, ignore_index=True, sort=False)

    # Main merged file for pipeline default
    all_csv = merged_dir / "raw_events_all.csv"
    full_df.to_csv(all_csv, index=False)

    # Also write a copy to the default pipeline input name
    default_pipeline_csv = output_root / "raw_events.csv"
    full_df.to_csv(default_pipeline_csv, index=False)

    # Story-level outputs
    story_counts: dict[str, int] = {}
    for story_label, chunk in full_df.groupby("story_label", dropna=False):
        safe_story = str(story_label).strip() or "unknown_story"
        story_csv = merged_dir / f"raw_events_{safe_story}.csv"
        chunk.to_csv(story_csv, index=False)
        story_counts[safe_story] = len(chunk)

    print("\nDone.")
    print(f"Master merged CSV: {all_csv}")
    print(f"Default pipeline CSV: {default_pipeline_csv}")
    print("\nRows per story:")
    for k, v in sorted(story_counts.items()):
        print(f"  {k}: {v}")
    print(f"\nTotal rows: {len(full_df)}")


if __name__ == "__main__":
    main()

