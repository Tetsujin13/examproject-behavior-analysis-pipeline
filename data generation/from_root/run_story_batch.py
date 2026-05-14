from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd

from src.exam_project.agentic_simulation import run_agentic_simulation
from src.exam_project.multi_agent_simulation import run_multi_agent_session
from src.exam_project.rules import Dnd5eRuleCorpus


SOLO_AGENTS = ["a_mediator", "a_enforcer", "a_strategist", "a_catalyst", "a_advocate"]
GAME_AGENTS = [
    "a_advocate",
    "a_mediator",
    "a_catalyst",
    "a_enforcer",
    "a_connector",
    "a_strategist",
    "a_operator",
    "a_steward",
]
SOLO_FULL_ROWS = 24
GAME_FULL_ROWS = 192


def _append_rows(master_csv: Path, new_csv: Path) -> None:
    if not new_csv.exists():
        return
    new_df = pd.read_csv(new_csv)
    if master_csv.exists():
        old_df = pd.read_csv(master_csv)
        merged = pd.concat([old_df, new_df], ignore_index=True)
        subset = [c for c in ["session_id", "agent_id", "turn_index"] if c in merged.columns]
        if subset:
            merged = merged.drop_duplicates(subset=subset, keep="last")
        merged.to_csv(master_csv, index=False)
    else:
        new_df.to_csv(master_csv, index=False)


def _load_env(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        k, v = raw.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")


def _full_solo_sessions(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    df = pd.read_csv(csv_path)
    if "session_id" not in df.columns:
        return 0
    counts = df.groupby("session_id").size()
    return int((counts >= SOLO_FULL_ROWS).sum())


def _full_game_sessions(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    df = pd.read_csv(csv_path)
    if not {"seed", "session_id"}.issubset(df.columns):
        return 0
    counts = df.groupby(["seed", "session_id"]).size()
    return int((counts >= GAME_FULL_ROWS).sum())


def _used_game_seeds(csv_path: Path) -> set[int]:
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    if "seed" not in df.columns:
        return set()
    return {int(s) for s in df["seed"].dropna().astype(int).unique().tolist()}


def _scenario_data(config_dir: Path, story_id: str) -> dict:
    if story_id == "fixed_scenario":
        data = json.loads((config_dir / "scenario.json").read_text(encoding="utf-8"))
        data["scenario_id"] = "fixed_scenario"
        return data
    return json.loads((config_dir / "scenarios" / f"{story_id}.json").read_text(encoding="utf-8"))


def _run_with_retries(fn, *, label: str, attempts: int = 3) -> None:
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            fn()
            return
        except Exception as exc:
            last_exc = exc
            print(f"[{label}] attempt {attempt}/{attempts} failed: {exc}")
            if attempt < attempts:
                time.sleep(2.0 * attempt)
    if last_exc is not None:
        raise last_exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run story dataset batch with resume-aware counting.")
    parser.add_argument("--batch-root", type=Path, default=Path("output") / "batch_2026-04-21_remaining_72")
    parser.add_argument("--batch-name", required=True, help="Example: batch_002_10sessions")
    parser.add_argument("--fixed", type=int, default=0, help="Target full sessions for fixed_scenario in this batch")
    parser.add_argument("--project", type=int, default=0, help="Target full sessions for scenario_project in this batch")
    parser.add_argument("--game", type=int, default=0, help="Target full sessions for scenario_game in this batch")
    parser.add_argument("--game-seed-start", type=int, default=51000)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    _load_env(root / ".env")

    config_dir = root / "configs"
    rules = Dnd5eRuleCorpus(root / "resources" / "rules_5e")

    batch_dir = args.batch_root / args.batch_name
    fixed_dir = batch_dir / "fixed_scenario"
    project_dir = batch_dir / "scenario_project"
    game_dir = batch_dir / "scenario_game"
    for d in [fixed_dir, project_dir, game_dir]:
        d.mkdir(parents=True, exist_ok=True)

    fixed_csv = fixed_dir / "raw_events.csv"
    project_csv = project_dir / "raw_events.csv"
    game_csv = game_dir / "multi_agent_events.csv"

    planned_total = args.fixed + args.project + args.game
    print(f"Batch: {args.batch_name}")
    print(f"Plan: fixed={args.fixed}, project={args.project}, game={args.game}, total={planned_total}")

    if args.dry_run:
        print(f"Dry run only. Output folder prepared: {batch_dir}")
        return

    # Story 1
    fixed_data = _scenario_data(config_dir, "fixed_scenario")
    idx = 0
    while _full_solo_sessions(fixed_csv) < args.fixed:
        aid = SOLO_AGENTS[idx % len(SOLO_AGENTS)]
        print(f"[fixed] running one session with {aid}")
        tmp_csv: Path | None = None
        tmp_db: Path | None = None
        tmp_jsonl: Path | None = None
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            nonce = time.time_ns()
            tmp_csv = fixed_dir / f"_tmp_fixed_{idx:04d}_{attempt}_{nonce}.csv"
            tmp_db = fixed_dir / f"_tmp_fixed_{idx:04d}_{attempt}_{nonce}.sqlite"
            tmp_jsonl = fixed_dir / f"_tmp_fixed_{idx:04d}_{attempt}_{nonce}.jsonl"
            try:
                run_agentic_simulation(
                    config_dir=config_dir,
                    output_csv=tmp_csv,
                    output_db=tmp_db,
                    output_narratives_jsonl=tmp_jsonl,
                    rule_corpus=rules,
                    num_seeds=1,
                    agent_ids=[aid],
                    scenario_data=fixed_data,
                )
                break
            except Exception as exc:
                last_exc = exc
                print(f"[fixed] attempt {attempt}/3 failed: {exc}")
                if attempt < 3:
                    time.sleep(2.0 * attempt)
            finally:
                for p in [tmp_db, fixed_dir / f"{tmp_db.name}-wal", fixed_dir / f"{tmp_db.name}-shm"]:
                    if p and p.exists():
                        p.unlink()
        else:
            if last_exc is not None:
                raise last_exc
        _append_rows(fixed_csv, tmp_csv)
        if tmp_csv.exists():
            tmp_csv.unlink()
        if tmp_db and tmp_db.exists():
            tmp_db.unlink()
        if tmp_jsonl.exists():
            tmp_jsonl.unlink()
        idx += 1
        print(f"[fixed] full sessions now: {_full_solo_sessions(fixed_csv)}/{args.fixed}")

    # Story 2
    project_data = _scenario_data(config_dir, "scenario_project")
    idx = 0
    while _full_solo_sessions(project_csv) < args.project:
        aid = SOLO_AGENTS[idx % len(SOLO_AGENTS)]
        print(f"[project] running one session with {aid}")
        tmp_csv: Path | None = None
        tmp_db: Path | None = None
        tmp_jsonl: Path | None = None
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            nonce = time.time_ns()
            tmp_csv = project_dir / f"_tmp_project_{idx:04d}_{attempt}_{nonce}.csv"
            tmp_db = project_dir / f"_tmp_project_{idx:04d}_{attempt}_{nonce}.sqlite"
            tmp_jsonl = project_dir / f"_tmp_project_{idx:04d}_{attempt}_{nonce}.jsonl"
            try:
                run_agentic_simulation(
                    config_dir=config_dir,
                    output_csv=tmp_csv,
                    output_db=tmp_db,
                    output_narratives_jsonl=tmp_jsonl,
                    rule_corpus=rules,
                    num_seeds=1,
                    agent_ids=[aid],
                    scenario_data=project_data,
                )
                break
            except Exception as exc:
                last_exc = exc
                print(f"[project] attempt {attempt}/3 failed: {exc}")
                if attempt < 3:
                    time.sleep(2.0 * attempt)
            finally:
                for p in [tmp_db, project_dir / f"{tmp_db.name}-wal", project_dir / f"{tmp_db.name}-shm"]:
                    if p and p.exists():
                        p.unlink()
        else:
            if last_exc is not None:
                raise last_exc
        _append_rows(project_csv, tmp_csv)
        if tmp_csv.exists():
            tmp_csv.unlink()
        if tmp_db and tmp_db.exists():
            tmp_db.unlink()
        if tmp_jsonl.exists():
            tmp_jsonl.unlink()
        idx += 1
        print(f"[project] full sessions now: {_full_solo_sessions(project_csv)}/{args.project}")

    # Story 3
    used_seeds = _used_game_seeds(game_csv)
    next_seed = args.game_seed_start
    while _full_game_sessions(game_csv) < args.game:
        while next_seed in used_seeds:
            next_seed += 1
        print(f"[game] running one session with seed={next_seed}")
        _run_with_retries(
            lambda: run_multi_agent_session(
                config_dir=config_dir,
                agent_ids=GAME_AGENTS,
                scenario_id="scenario_game",
                session_type="group_competitive",
                designated_leader=None,
                seed=next_seed,
                output_dir=game_dir,
            ),
            label="game",
        )
        used_seeds.add(next_seed)
        next_seed += 1
        print(f"[game] full sessions now: {_full_game_sessions(game_csv)}/{args.game}")

    print("Batch complete.")
    print(f"Output: {batch_dir}")


if __name__ == "__main__":
    main()
