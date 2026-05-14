"""
pipeline.py
-----------
Top-level orchestration for the exam project data pipeline.

Execution flow:
1) Resolve paths/config and select scenario + generation mode.
2) Run simulation (synthetic or agentic) to produce raw events.
3) Optionally run personality replay/checkpoint analysis.
4) Run processing/ML/evaluation stages when dependencies are available.
5) Persist report artifacts and return a unified pipeline summary payload.
"""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .agentic_simulation import run_agentic_simulation
from .narrative_summary import write_story_summary
from .personality_engine import PersonalityEngine, AgentPersonalityState, ContextSnapshot
from .quality_report import run_quality_report
from .rules import Dnd5eRuleCorpus
from .scoring import PersonalitySelector
from .settings import get_paths
from .simulation import run_simulation


def _load_scenario(config_dir: Path, scenario_id: str) -> dict[str, Any]:
    """Load scenario configuration, with an explicit synthetic fallback for openworld ids."""
    if scenario_id.lower().startswith("openworld"):
        return {
            "scenario_id": scenario_id,
            "title": "Open World",
            "description": "A uniquely generated world and conflict web, created at pipeline start.",
            "opening_scene": "",
            "narrative_pillars": [],
            "npc_cast": [],
            "challenges": [],
            "contexts": {},
            "decision_points": [],
        }
    scenario_file = config_dir / "scenarios" / f"{scenario_id}.json"
    if scenario_file.exists():
        with scenario_file.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    with (config_dir / "scenario.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


class PersonalityPipeline:
    """
    Full pipeline for personality-driven agent management.
    """

    def __init__(self, seed: Optional[int] = None, output_dir: str | None = None):
        self.engine = PersonalityEngine()
        self.selector = PersonalitySelector(seed=seed)
        self.agents: dict[str, AgentPersonalityState] = {}
        default_output = Path(__file__).resolve().parents[2] / "output"
        self.output_dir = output_dir or str(default_output)
        os.makedirs(self.output_dir, exist_ok=True)

    def initialize_cast(
        self,
        agents: list[dict[str, Any]],
        genre: str = "literary_drama",
        selection_mode: str = "top_k",
    ) -> dict[str, Any]:
        ensemble = self.selector.select_ensemble(agents, genre, selection_mode)
        for agent_def in agents:
            aid = agent_def["agent_id"]
            assignment = ensemble[aid]
            type_code = assignment["type_code"]
            type_data = self.engine.get_type_data(type_code)
            state = AgentPersonalityState(
                agent_id=aid,
                agent_name=agent_def.get("agent_name", aid),
                core_type_code=type_code,
                core_type_data=type_data,
            )
            self.agents[aid] = state
        return ensemble

    def assign_specific_type(
        self,
        agent_id: str,
        agent_name: str,
        type_code: str,
    ) -> AgentPersonalityState:
        type_data = self.engine.get_type_data(type_code)
        if not type_data:
            raise ValueError(f"Unknown personality type: {type_code}")
        state = AgentPersonalityState(
            agent_id=agent_id,
            agent_name=agent_name,
            core_type_code=type_code,
            core_type_data=type_data,
        )
        self.agents[agent_id] = state
        return state

    def set_context(
        self,
        agent_id: str,
        checkpoint_id: str = "pre_story",
        physical_setting: str = "familiar_safe",
        temporal_pressure: str = "none",
        resource_scarcity: str = "adequate",
        group_dynamics: str = "alone",
        power_differential: str = "equal",
        relationship_stakes: str = "none",
        social_norms_strength: str = "moderate",
        stress_level: float = 0.2,
        emotional_state: str = "neutral",
        physical_state: str = "healthy_rested",
        cognitive_load: str = "minimal",
        story_arc_position: str = "exposition",
        character_growth_stage: str = "pre_awareness",
        stakes: str = "trivial",
    ) -> dict[str, Any]:
        if agent_id not in self.agents:
            raise ValueError(f"Agent {agent_id} not initialized. Call initialize_cast or assign_specific_type first.")

        snapshot = ContextSnapshot(
            checkpoint_id=checkpoint_id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            narrative_position=story_arc_position,
            physical_setting=physical_setting,
            temporal_pressure=temporal_pressure,
            resource_scarcity=resource_scarcity,
            group_dynamics=group_dynamics,
            power_differential=power_differential,
            relationship_stakes=relationship_stakes,
            social_norms_strength=social_norms_strength,
            stress_level=stress_level,
            emotional_state=emotional_state,
            physical_state=physical_state,
            cognitive_load=cognitive_load,
            story_arc_position=story_arc_position,
            character_growth_stage=character_growth_stage,
            stakes=stakes,
        )

        state = self.agents[agent_id]
        profile = self.engine.process_checkpoint(state, snapshot)
        return profile

    def update_checkpoint(self, agent_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.set_context(agent_id, **kwargs)

    def get_instructions(self, agent_id: str) -> str:
        if agent_id not in self.agents:
            raise ValueError(f"Agent {agent_id} not initialized.")
        state = self.agents[agent_id]
        if not state.effective_profile:
            self.engine.compose_effective_profile(state)
        return self.engine.generate_custom_instructions(state)

    def get_state(self, agent_id: str) -> dict[str, Any]:
        if agent_id not in self.agents:
            raise ValueError(f"Agent {agent_id} not initialized.")
        return self.agents[agent_id].to_dict()

    def get_all_states(self) -> dict[str, Any]:
        return {aid: state.to_dict() for aid, state in self.agents.items()}

    def save_state(self, filename: str = "pipeline_state.json") -> str:
        path = os.path.join(self.output_dir, filename)
        data = {
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "agents": self.get_all_states(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return path

    def save_instructions(self, agent_id: str, filename: str | None = None) -> str:
        instructions = self.get_instructions(agent_id)
        if filename is None:
            filename = f"instructions_{agent_id}.md"
        path = os.path.join(self.output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(instructions)
        return path

    def save_all_instructions(self) -> list[str]:
        return [self.save_instructions(aid) for aid in self.agents]

    def diagnose(self, agent_id: str) -> dict[str, Any]:
        if agent_id not in self.agents:
            raise ValueError(f"Agent {agent_id} not initialized.")
        state = self.agents[agent_id]
        core = state.core_type_data
        return {
            "agent": state.agent_name,
            "core_type": f"{state.core_type_code} - {core.get('name', '')}",
            "total_deviation": state.total_deviation_magnitude,
            "checkpoints_processed": len(state.context_snapshots),
            "active_deviations": [
                {
                    "trigger": d.trigger_id,
                    "category": d.category,
                    "magnitude": d.magnitude,
                    "direction": d.direction,
                    "recovery_speed": d.recovery_speed,
                    "context": d.source_context,
                    "still_active": d.active,
                }
                for d in state.active_deviations
            ],
            "context_history": [
                {
                    "checkpoint": s.checkpoint_id,
                    "stress": s.stress_level,
                    "emotion": s.emotional_state,
                    "arc_position": s.story_arc_position,
                    "stakes": s.stakes,
                }
                for s in state.context_snapshots
            ],
            "personality_integrity": round(1.0 - state.total_deviation_magnitude, 3),
            "grip_active": state.effective_profile.get("grip_active", False),
            "dominant_layer": state.effective_profile.get("dominant_layer", "core"),
        }


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _bucket(value: float, edges: list[float], labels: list[str]) -> str:
    for edge, label in zip(edges, labels):
        if value <= edge:
            return label
    return labels[-1]


def _arc_position(turn_index: int, total_turns: int) -> str:
    if total_turns <= 1:
        return "exposition"
    progress = turn_index / total_turns
    if progress <= 0.15:
        return "exposition"
    if progress <= 0.35:
        return "rising_action"
    if progress <= 0.55:
        return "midpoint"
    if progress <= 0.75:
        return "crisis"
    if progress <= 0.92:
        return "climax"
    return "resolution"


def _growth_stage(turn_index: int, total_turns: int) -> str:
    if total_turns <= 1:
        return "pre_awareness"
    progress = turn_index / total_turns
    if progress <= 0.18:
        return "pre_awareness"
    if progress <= 0.36:
        return "awareness"
    if progress <= 0.54:
        return "resistance"
    if progress <= 0.72:
        return "experimentation"
    if progress <= 0.9:
        return "integration"
    return "mastery"


def _derive_context_from_row(row: dict[str, str], turn_index: int, total_turns: int) -> dict[str, Any]:
    """Map raw event features into ContextSnapshot-compatible categorical context fields."""
    def _f(key: str, default: float = 0.0) -> float:
        try:
            return float((row.get(key) or "").strip())
        except (TypeError, ValueError):
            return default

    threat = _f("threat", 0.5)
    time_pressure = _f("time_pressure", 0.5)
    scarcity = _f("scarcity", 0.5)
    risk_level = _f("risk_level", 0.5)
    cooperation = _f("cooperation_level", 0.5)
    outcome = (row.get("outcome_label") or "neutral").strip().lower()
    action_type = (row.get("action_type") or "").strip().lower()

    temporal_pressure = _bucket(time_pressure, [0.05, 0.25, 0.5, 0.75], ["none", "low", "moderate", "high", "critical"])
    resource_scarcity = _bucket(scarcity, [0.2, 0.45, 0.65, 0.82], ["abundant", "adequate", "limited", "scarce", "desperate"])
    physical_setting = _bucket(threat, [0.2, 0.4, 0.6, 0.8], ["familiar_safe", "familiar_public", "unfamiliar_safe", "unfamiliar_threatening", "hostile"])
    social_norms = _bucket(cooperation, [0.2, 0.4, 0.7, 0.9], ["absent", "weak", "moderate", "strong", "rigid"])
    group_dynamics = "small_trusted_group" if cooperation >= 0.7 else ("mixed_group" if cooperation >= 0.4 else "strangers")
    power_differential = "contested" if threat >= 0.65 else "equal"

    emotional_state = "neutral"
    if outcome == "failure":
        emotional_state = "desperate" if risk_level >= 0.75 else "fearful"
    elif outcome == "success":
        emotional_state = "neutral"
    elif action_type in {"deceive", "attack"} and risk_level >= 0.7:
        emotional_state = "angry"

    cognitive_load = _bucket(time_pressure + risk_level / 2.0, [0.35, 0.65, 0.9], ["minimal", "moderate", "high", "overwhelmed"])
    stakes = _bucket(max(threat, risk_level), [0.12, 0.28, 0.45, 0.62, 0.76, 0.9], ["trivial", "minor", "moderate", "major", "severe", "survival", "others_survival"])

    return {
        "physical_setting": physical_setting,
        "temporal_pressure": temporal_pressure,
        "resource_scarcity": resource_scarcity,
        "group_dynamics": group_dynamics,
        "power_differential": power_differential,
        "relationship_stakes": "colleague",
        "social_norms_strength": social_norms,
        "stress_level": round(max(0.0, min(1.0, risk_level)), 3),
        "emotional_state": emotional_state,
        "physical_state": "healthy_rested",
        "cognitive_load": cognitive_load,
        "story_arc_position": _arc_position(turn_index=turn_index, total_turns=total_turns),
        "character_growth_stage": _growth_stage(turn_index=turn_index, total_turns=total_turns),
        "stakes": stakes,
    }


def _apply_runtime_checkpoints(
    pipeline: PersonalityPipeline,
    raw_csv: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Replay raw events as personality checkpoints and export per-agent timelines."""
    rows_by_agent: dict[str, list[dict[str, str]]] = {}
    with raw_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            aid = (row.get("agent_id") or "").strip()
            if not aid or aid not in pipeline.agents:
                continue
            rows_by_agent.setdefault(aid, []).append(row)

    timeline_paths: dict[str, str] = {}
    summary: dict[str, Any] = {}
    for aid, rows in rows_by_agent.items():
        rows.sort(key=lambda r: (r.get("session_id", ""), int(r.get("turn_index", "0") or "0"), int(r.get("turn_id", "0") or "0")))
        total_turns = len(rows)
        timeline: list[dict[str, Any]] = []
        max_deviation = 0.0
        for idx, row in enumerate(rows, start=1):
            context_kwargs = _derive_context_from_row(row=row, turn_index=idx, total_turns=total_turns)
            profile = pipeline.update_checkpoint(
                aid,
                checkpoint_id=f"{row.get('session_id', 'session')}#t{row.get('turn_index', idx)}",
                **context_kwargs,
            )
            state = pipeline.agents[aid]
            active = [d for d in state.active_deviations if d.active]
            max_deviation = max(max_deviation, state.total_deviation_magnitude)
            timeline.append(
                {
                    "checkpoint_id": row.get("turn_index", idx),
                    "session_id": row.get("session_id", ""),
                    "decision_point": row.get("decision_point", ""),
                    "outcome_label": row.get("outcome_label", ""),
                    "context": context_kwargs,
                    "total_deviation": round(state.total_deviation_magnitude, 4),
                    "dominant_layer": profile.get("dominant_layer", "core"),
                    "grip_active": bool(profile.get("grip_active", False)),
                    "active_deviations": [
                        {
                            "trigger": d.trigger_id,
                            "category": d.category,
                            "magnitude": d.magnitude,
                            "direction": d.direction,
                            "why": d.source_context,
                        }
                        for d in active
                    ],
                }
            )

        timeline_path = Path(pipeline.output_dir) / f"timeline_{aid}.json"
        with timeline_path.open("w", encoding="utf-8") as f:
            json.dump(timeline, f, indent=2, ensure_ascii=False)
        timeline_paths[aid] = str(timeline_path)
        summary[aid] = {
            "checkpoints_processed": total_turns,
            "max_deviation": round(max_deviation, 4),
            "final_deviation": round(pipeline.agents[aid].total_deviation_magnitude, 4),
            "final_dominant_layer": pipeline.agents[aid].effective_profile.get("dominant_layer", "core"),
            "active_deviation_count": len([d for d in pipeline.agents[aid].active_deviations if d.active]),
        }

    return summary, timeline_paths


def _run_personality_pipeline(
    config_dir: Path,
    project_root: Path,
    scenario_title: str,
    agent_ids: list[str] | None,
    raw_csv: Path | None = None,
) -> dict[str, Any]:
    """Build cast assignments, apply baseline + runtime checkpoints, and export diagnostics."""
    all_agents = _load_json(config_dir / "agents.json")
    personas = _load_json(config_dir / "agent_personas.json")
    persona_by_id = {p.get("agent_id"): p for p in personas if isinstance(p, dict)}
    if agent_ids:
        wanted = set(agent_ids)
        all_agents = [a for a in all_agents if a.get("agent_id") in wanted]

    cast_input: list[dict[str, Any]] = []
    for agent in all_agents:
        aid = str(agent.get("agent_id", ""))
        if not aid:
            continue
        persona = persona_by_id.get(aid, {})
        affinities = {}
        mbti = persona.get("mbti_profile", {})
        if isinstance(mbti, dict) and isinstance(mbti.get("state_weights"), dict):
            affinities = dict(mbti["state_weights"])
        cast_input.append(
            {
                "agent_id": aid,
                "agent_name": str(persona.get("name", aid)),
                "role": str(persona.get("role", "support_character")),
                "affinities": affinities or None,
                "trait_biases": None,
            }
        )

    if not cast_input:
        return {"skipped": True, "reason": "No agents available for personality pipeline."}

    seed_env = os.getenv("EXAM_PERSONALITY_SEED", "").strip()
    seed = int(seed_env) if seed_env else None
    genre = os.getenv("EXAM_PERSONALITY_GENRE", "").strip() or "literary_drama"
    mode = os.getenv("EXAM_PERSONALITY_SELECTION_MODE", "top_k").strip() or "top_k"
    output_dir = project_root / "output" / "personality"
    pipeline = PersonalityPipeline(seed=seed, output_dir=str(output_dir))
    ensemble = pipeline.initialize_cast(cast_input, genre=genre, selection_mode=mode)

    for agent in cast_input:
        pipeline.set_context(
            agent_id=agent["agent_id"],
            checkpoint_id="pre_story",
            physical_setting="familiar_safe",
            temporal_pressure="none",
            resource_scarcity="adequate",
            group_dynamics="alone",
            power_differential="equal",
            relationship_stakes="none",
            social_norms_strength="moderate",
            stress_level=0.2,
            emotional_state="neutral",
            physical_state="healthy_rested",
            cognitive_load="minimal",
            story_arc_position="exposition",
            character_growth_stage="pre_awareness",
            stakes="trivial",
        )

    runtime_summary: dict[str, Any] = {}
    timeline_paths: dict[str, str] = {}
    if raw_csv and raw_csv.exists():
        runtime_summary, timeline_paths = _apply_runtime_checkpoints(pipeline=pipeline, raw_csv=raw_csv)

    state_path = pipeline.save_state("pipeline_state.json")
    instruction_paths = pipeline.save_all_instructions()
    diagnostics = {aid: pipeline.diagnose(aid) for aid in pipeline.agents}

    return {
        "skipped": False,
        "genre": genre,
        "selection_mode": mode,
        "scenario_title": scenario_title,
        "ensemble": ensemble,
        "state_path": state_path,
        "instruction_paths": instruction_paths,
        "diagnostics": diagnostics,
        "runtime_context_summary": runtime_summary,
        "timeline_paths": timeline_paths,
    }


def run_pipeline() -> dict[str, object]:
    """Execute the full project pipeline and write `pipeline_report.json`."""
    # ------------------------------------------------------------------
    # Resolve runtime settings and scenario selection
    # ------------------------------------------------------------------
    paths = get_paths()
    config_dir = paths.project_root / "configs"

    rule_corpus = Dnd5eRuleCorpus(paths.source_5e_dir)

    raw_csv = paths.raw_dir / "raw_events.csv"
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    raw_db = paths.raw_dir / f"raw_events_{run_stamp}.sqlite"
    narratives_jsonl = paths.raw_dir / "narratives.jsonl"
    generation_mode = os.getenv("EXAM_DATA_MODE", "agentic").strip().lower()
    agent_filter_raw = os.getenv("EXAM_AGENT_ID", "a_mediator").strip()
    agent_ids = None if agent_filter_raw.lower() in {"", "all", "*"} else [token.strip() for token in agent_filter_raw.split(",") if token.strip()]
    scenario_id = os.getenv("EXAM_SCENARIO_ID", "openworld_generated").strip() or "openworld_generated"
    if scenario_id == "famine_ledger":
        scenario_id = "openworld_generated"
    scenario_data = _load_scenario(config_dir=config_dir, scenario_id=scenario_id)
    personality_enabled = os.getenv("EXAM_ENABLE_PERSONALITY_PIPELINE", "1").strip().lower() not in {"0", "false", "no"}

    # ------------------------------------------------------------------
    # Stage 1: Raw event generation
    # ------------------------------------------------------------------
    if generation_mode == "synthetic":
        simulation_result = run_simulation(
            config_dir=config_dir,
            output_csv=raw_csv,
            output_db=raw_db,
            rule_corpus=rule_corpus,
            num_seeds=1,
            agent_ids=agent_ids,
            scenario_data=scenario_data,
        )
    else:
        agentic_seeds = int(os.getenv("EXAM_AGENTIC_SEEDS", "1"))
        simulation_result = run_agentic_simulation(
            config_dir=config_dir,
            output_csv=raw_csv,
            output_db=raw_db,
            output_narratives_jsonl=narratives_jsonl,
            rule_corpus=rule_corpus,
            num_seeds=agentic_seeds,
            agent_ids=agent_ids,
            scenario_data=scenario_data,
        )

    processing_result: dict[str, Any] = {"skipped": True}
    ml_result: dict[str, Any] = {"skipped": True}
    evaluation_result: dict[str, Any] = {"skipped": True}
    story_summary: dict[str, Any] = {"skipped": True}
    personality_result: dict[str, Any] = {"skipped": True}
    pipeline_warnings: list[str] = []

    # ------------------------------------------------------------------
    # Stage 2: Personality replay/diagnostics (optional)
    # ------------------------------------------------------------------
    if personality_enabled:
        try:
            personality_result = _run_personality_pipeline(
                config_dir=config_dir,
                project_root=paths.project_root,
                scenario_title=str(scenario_data.get("title", scenario_id)),
                agent_ids=agent_ids,
                raw_csv=raw_csv,
            )
        except Exception as exc:
            warning = f"Personality pipeline skipped: {exc}"
            pipeline_warnings.append(warning)
            personality_result = {"skipped": True, "reason": warning}

    # ------------------------------------------------------------------
    # Stage 3: Processing + ML + Evaluation (optional dependencies)
    # ------------------------------------------------------------------
    try:
        from .processing import process_dataset
        from .ml_analysis import run_ml
        from .evaluation import run_evaluation

        processed_csv = paths.processed_dir / "processed_events.csv"
        processing_result = process_dataset(
            raw_csv=raw_csv,
            output_csv=processed_csv,
            version_dir=paths.processed_dir,
        )

        ml_result = run_ml(processed_csv=processed_csv, model_dir=paths.models_dir)
        evaluation_result = run_evaluation(
            raw_csv=raw_csv,
            ml_summary_json=paths.models_dir / "ml_summary.json",
            cluster_csv=paths.models_dir / "cluster_assignments.csv",
            plot_dir=paths.plots_dir,
            report_dir=paths.reports_dir,
        )
    except ModuleNotFoundError as exc:
        missing = getattr(exc, "name", str(exc))
        warning = (
            "Optional analysis stages skipped because dependency is missing: "
            f"{missing}. Raw simulation completed successfully."
        )
        pipeline_warnings.append(warning)
        processing_result = {"skipped": True, "reason": warning}
        ml_result = {"skipped": True, "reason": warning}
        evaluation_result = {"skipped": True, "reason": warning}

    # ------------------------------------------------------------------
    # Stage 4: Human-readable reports
    # ------------------------------------------------------------------
    story_summary = write_story_summary(
        raw_csv=raw_csv,
        personas_path=config_dir / "agent_personas.json",
        output_md=paths.reports_dir / "story_summary.md",
        scenario_id=scenario_id,
        scenario_title=str(scenario_data.get("title", scenario_id)),
    )
    try:
        quality_report = run_quality_report(
            raw_csv=raw_csv,
            output_json=paths.reports_dir / "quality_report.json",
            output_md=paths.reports_dir / "quality_report.md",
        )
    except Exception as exc:
        warning = f"Quality report skipped: {exc}"
        pipeline_warnings.append(warning)
        quality_report = {"skipped": True, "reason": warning}

    # ------------------------------------------------------------------
    # Stage 5: Final report assembly
    # ------------------------------------------------------------------
    final_report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "simulation": simulation_result,
        "processing": processing_result,
        "ml": ml_result,
        "evaluation": evaluation_result,
        "story_summary": story_summary,
        "personality": personality_result,
        "quality_report": quality_report,
        "generation_mode": generation_mode,
        "agent_filter": agent_ids or ["all"],
        "scenario_id": scenario_id,
        "warnings": pipeline_warnings,
    }
    report_path = paths.reports_dir / "pipeline_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(final_report, handle, indent=2)

    return final_report
