"""
agentic_simulation.py
---------------------
Primary agentic simulation runtime.

Responsibilities:
- orchestrate LLM-driven agent turns and DM outcomes,
- resolve actions through the 5e engine,
- update psychological state each turn,
- persist canonical raw rows + narrative sidecar logs.
"""
from __future__ import annotations

import csv
import json
import os
import random
import re
import sqlite3
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dnd5e_engine import resolve_action
from .psychological_state import PsychologicalState, RestType
from .rules import Dnd5eRuleCorpus, format_rule_refs
from .scene_memory import SessionMemory
from .stress_engine import (
    activate_shadow,
    apply_rest,
    build_agent_prompt_injection,
    build_initial_state,
    check_resistance,
    check_self_awareness,
    compute_function_access,
    decay_wounds,
    determine_zone,
    get_stress_dc_modifier,
    parse_dm_outcome_tags,
    should_apply_desperation_bonus,
    strip_psych_tags,
    update_stress,
    zone_crossed_upward,
)

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None

try:
    from anthropic import Anthropic
except Exception:  # pragma: no cover
    Anthropic = None


ACTION_TYPES = ["attack", "defend", "investigate", "support", "deceive", "retreat"]
OUTCOME_SCORE = {"success": 1.0, "neutral": 0.5, "failure": 0.0}
MIN_STORY_TURNS = 24
DEFAULT_CLAUDE_MODEL = "claude-haiku-4-5-20251001"
_CLAUDE_MODEL_COMPAT_MAP = {
    "claude-3-5-haiku-latest": DEFAULT_CLAUDE_MODEL,
    "claude-3-5-haiku-20250313": DEFAULT_CLAUDE_MODEL,
    "claude-3-5-haiku-20241022": DEFAULT_CLAUDE_MODEL,
    "claude-3-5-sonnet-latest": "claude-sonnet-4-6",
    "claude-3-5-sonnet-20241022": "claude-sonnet-4-6",
}

# ---------------------------------------------------------------------------
# Column definitions
# New columns added vs previous version:
#
#   event_id, turn_within_event         — hierarchy tracking
#   bonus_action_type/text              — action economy
#   movement, object_interaction        — action economy
#   bonus_roll_type/d20/total/target/outcome — bonus action mechanics
#   post_reflection                     — already present via tags in action_text
#
#   Psychological state columns (new in this version):
#   stress_level, zone                  — continuous state
#   shadow_active, active_shadow_layer  — shadow expression
#   shadow_expression_turns             — consecutive turns in shadow
#   self_awareness_roll, self_awareness_dc, self_awareness_passed
#   resistance_roll, resistance_dc, resistance_outcome
#   rupture_this_turn, total_ruptures
#   active_wound_count, total_wound_magnitude
#   demon_unlocked
#   cognitive_load, decision_confidence_bias
#   turns_since_rest
#   rest_taken, rest_type               — rest this turn
# ---------------------------------------------------------------------------
RAW_EVENT_COLUMNS = [
    "run_id",
    "generation_mode",
    "turn_id",
    "seed",
    "session_id",
    "conversation_id",
    "scene_id",
    "event_id",
    "turn_index",
    "turn_within_event",
    "agent_id",
    "archetype",
    "scenario_id",
    "decision_point",
    "threat",
    "time_pressure",
    "scarcity",
    "bravery",
    "caution",
    "cooperation",
    "curiosity",
    "discipline",
    "deception",
    "action_type",
    "reasoning_clause_count",
    "action_text",
    "bonus_action_type",
    "bonus_action_text",
    "movement",
    "object_interaction",
    "dm_narrative",
    "agent_utterance",
    "skill_used",
    "roll_type",
    "d20_roll",
    "total_roll",
    "target_number",
    "damage",
    "is_critical",
    "bonus_roll_type",
    "bonus_d20",
    "bonus_total",
    "bonus_target",
    "bonus_outcome",
    "stat_STR",
    "stat_DEX",
    "stat_CON",
    "stat_INT",
    "stat_WIS",
    "stat_CHA",
    "mod_STR",
    "mod_DEX",
    "mod_CON",
    "mod_INT",
    "mod_WIS",
    "mod_CHA",
    # Psychological state
    "stress_level",
    "zone",
    "stress_zone",
    "shadow_active",
    "active_shadow_layer",
    "shadow_level",
    "shadow_depth",
    "shadow_expression_turns",
    "self_awareness_roll",
    "self_awareness_dc",
    "self_awareness_passed",
    "resistance_roll",
    "resistance_dc",
    "resistance_outcome",
    "rupture_this_turn",
    "total_ruptures",
    "active_wound_count",
    "total_wound_magnitude",
    "wound_pressure",
    "demon_unlocked",
    "cognitive_load",
    "decision_confidence_bias",
    "hero_hyperactivation_turns",
    "hero_access",
    "auxiliary_access",
    "tertiary_access",
    "inferior_access",
    "turns_since_rest",
    "rest_taken",
    "rest_type",
    # Standard metrics
    "risk_level",
    "cooperation_level",
    "branch_progress",
    "rule_violation",
    "outcome_label",
    "outcome",
    "outcome_score",
    "rule_refs",
    "timestamp_utc",
]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _normalize_text(text: str) -> str:
    return " ".join((text or "").split())


def _count_reasoning_clauses(text: str) -> int:
    raw = _normalize_text(text)
    if not raw:
        return 0
    clause_breaks = re.findall(
        r"(,|;|:|\band\b|\bbut\b|\bbecause\b|\bwhich\b|\bthat\b|\bwhile\b|\bif\b|\bso\b|\btherefore\b)",
        raw.lower(),
    )
    return max(1, 1 + len(clause_breaks))


def _reasoning_band(int_score: int) -> str:
    if int_score <= 9:
        return "int_6_9"
    if int_score <= 13:
        return "int_10_13"
    if int_score <= 17:
        return "int_14_17"
    return "int_18_plus"


def _reasoning_band_clause_limit(int_score: int) -> int | None:
    band = _reasoning_band(int_score)
    if band == "int_6_9":
        return 2
    if band == "int_10_13":
        return 6
    if band == "int_14_17":
        return 7
    return None


def _enforce_reasoning_band(text: str, int_score: int) -> str:
    raw = _normalize_text(text)
    if not raw:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw) if s.strip()]

    band = _reasoning_band(int_score)
    if band == "int_6_9":
        first = sentences[0] if sentences else raw
        first = re.sub(r"\b(which means|which suggests|therefore|hence|implies)\b", "", first, flags=re.IGNORECASE)
        first = re.split(r"[,;:]", first)[0].strip()
        if not re.search(r"[.!?]$", first):
            first += "."
        return _normalize_text(first)

    if band == "int_10_13":
        trimmed = " ".join(sentences[:3]) if sentences else raw
        cleaned = re.sub(
            r"\b(which means|which suggests|therefore|hence|implies)\b",
            "",
            trimmed,
            flags=re.IGNORECASE,
        )
        two_or_three = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        if len(two_or_three) < 2 and two_or_three:
            two_or_three = [two_or_three[0], two_or_three[0]]
        return _normalize_text(" ".join(two_or_three[:3]))

    if band == "int_14_17":
        base = sentences if sentences else [raw]
        if len(base) < 4:
            base = base + [base[-1]] * (4 - len(base))
        trimmed = " ".join(base[:6])
        trimmed = re.sub(r"[,;:]", "", trimmed)
        trimmed = _normalize_text(trimmed)
        limit = _reasoning_band_clause_limit(int_score) or 7
        while _count_reasoning_clauses(trimmed) > limit:
            chunks = [s.strip() for s in re.split(r"(?<=[.!?])\s+", trimmed) if s.strip()]
            if len(chunks) <= 1:
                break
            trimmed = " ".join(chunks[:-1])
        return _normalize_text(trimmed)

    # INT 18+: no structural limit
    return raw


def _shadow_level_label(summary: dict[str, Any]) -> str:
    rupture = int(_safe_int(summary.get("rupture_this_turn"), 0)) == 1
    shadow_active = int(_safe_int(summary.get("shadow_active"), 0)) == 1
    resistance = str(summary.get("resistance_outcome", "")).strip().lower()
    if rupture:
        return "rupture"
    if not shadow_active:
        return "none"
    if resistance == "partial":
        return "partial"
    return "full"


def _display_stress_zone(zone: str) -> str:
    mapping = {
        "grounded": "Grounded",
        "pressured": "Pressured",
        "strained": "Strained",
        "reactive": "Reactive",
        "overwhelmed": "Overwhelmed",
    }
    key = str(zone or "").strip().lower()
    return mapping.get(key, "Grounded")


def _short(text: str, limit: int = 300) -> str:
    compact = _normalize_text(text)
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _append_history(history: list[dict[str, str]], role: str, content: str, limit: int = 12) -> None:
    # Keep the persisted narrative full, but clip prompt history to control context growth.
    history.append({"role": role, "content": _short(content, 1200)})
    if len(history) > limit:
        del history[:-limit]


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, value))


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _shadow_depth_from_layer(layer: str) -> int:
    shadow_map = {
        "none": 0,
        "opposing_personality": 1,
        "senex_witch": 2,
        "trickster": 3,
        "demon": 4,
    }
    key = str(layer or "none").strip().lower()
    return int(shadow_map.get(key, 0))


def _parse_json_object(text: str) -> dict[str, Any]:
    payload = (text or "").strip()
    if not payload:
        return {}
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", payload, flags=re.IGNORECASE)
    if fence_match:
        payload = fence_match.group(1).strip()
    try:
        loaded = json.loads(payload)
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{[\s\S]*\}", payload)
    if not match:
        return {}
    try:
        loaded = json.loads(match.group(0))
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        pass
    start = payload.find("{")
    if start < 0:
        return {}
    depth = 0
    for index in range(start, len(payload)):
        char = payload[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = payload[start : index + 1]
                try:
                    loaded = json.loads(candidate)
                    return loaded if isinstance(loaded, dict) else {}
                except json.JSONDecodeError:
                    return {}
    return {}


def _load_dm_persona(config_dir: Path) -> dict[str, Any]:
    persona_path = config_dir / "dm_persona.json"
    if persona_path.exists():
        return _load_json(persona_path)
    return {
        "name": "DM",
        "role": "AI Dungeon Master",
        "core_identity": "A neutral narrative adjudicator.",
        "prime_directive": "Carry narrative continuity across turns and let consequences shape future scenes.",
        "voice_style": ["clear", "structured"],
        "narration_principles": ["Preserve player agency with coherent consequences."],
    }


def _dm_system_prompt(
    dm_persona: dict[str, Any],
    behavioural_constraints: list[str] | None = None,
) -> str:
    voice = ", ".join(str(item) for item in (dm_persona.get("voice_style") or []))
    principles = "\n".join(f"- {item}" for item in (dm_persona.get("narration_principles") or []))
    base_prompt = (
        f"You are {dm_persona.get('name', 'the DM')}, {dm_persona.get('role', 'AI Dungeon Master')}.\n"
        f"Core identity: {dm_persona.get('core_identity', '')}\n"
        f"Prime directive: {dm_persona.get('prime_directive', '')}\n"
        f"Voice style: {voice or 'clear, playable'}\n"
        "Follow these narration principles:\n"
        f"{principles or '- Preserve agency and consequences.'}\n\n"
        "PSYCHOLOGICAL EVENT TAGGING:\n"
        "When the outcome of a player action causes one of the following events, embed the\n"
        "corresponding tag ONCE anywhere in your outcome narration (it will be stripped\n"
        "before display — it is purely for the game engine):\n"
        "  [PSYCH:harm_caused]                 — player's action directly hurt someone\n"
        "  [PSYCH:goal_blocked]                — player's primary objective was reversed\n"
        "  [PSYCH:betrayal]                    — a trusted NPC acted against the player\n"
        "  [PSYCH:public_failure]              — failure was witnessed by many people\n"
        "  [PSYCH:dominant_function_betrayal]  — USE SPARINGLY (once per session at most).\n"
        "                                        The player's defining identity skill or\n"
        "                                        role was the direct cause of harm to\n"
        "                                        others, OR was deliberately weaponised\n"
        "                                        against the player by an NPC.\n"
        "                                        For a mediator: their trust-building\n"
        "                                        enabled an NPC to deceive or exploit\n"
        "                                        them, or their mediation directly caused\n"
        "                                        harm it was meant to prevent.\n"
        "                                        NOT triggered by: physical failures,\n"
        "                                        equipment breaking, failed skill checks,\n"
        "                                        or general setbacks unrelated to the\n"
        "                                        player's core identity function.\n\n"
        "REST OPPORTUNITY TAGGING:\n"
        "When the narrative naturally offers a moment where the player COULD rest, embed ONE\n"
        "of these tags (the player still decides whether to take the rest):\n"
        "  [REST:short]   — a brief pause is possible (1 hour, partial recovery)\n"
        "  [REST:long]    — genuine downtime is available (8 hours, full recovery)\n\n"
        "Always produce playable, specific, grounded fantasy narration."
    )
    if behavioural_constraints:
        constraints_block = "\n".join(f"- {str(c)}" for c in behavioural_constraints if str(c).strip())
        if constraints_block:
            return base_prompt + f"\n\nSCENARIO BEHAVIOURAL CONSTRAINTS:\n{constraints_block}\n"
    return base_prompt


def _agent_system_prompt(
    persona: dict[str, Any],
    scenario_type: str = "solo",
    dnd5e_stats: dict | None = None,
) -> str:
    name = str(persona.get("name", "the player character"))
    traits = persona.get("traits") or {}
    trait_line = ", ".join(f"{k}={v}" for k, v in traits.items()) if isinstance(traits, dict) else ""
    drives = ", ".join(str(item) for item in (persona.get("drives") or []))
    fears = ", ".join(str(item) for item in (persona.get("fears") or []))

    if scenario_type == "group_competitive":
        anchor = str(persona.get("competitive_mode_anchor", drives))
        if dnd5e_stats:
            primary = ", ".join(dnd5e_stats.get("primary_skills", []))
            secondary = ", ".join(dnd5e_stats.get("secondary_skills", []))
            weak = ", ".join(dnd5e_stats.get("weak_skills", []))
            stats = dnd5e_stats
            skill_guidance = (
                f"\nYOUR ABILITY SCORES AND SOCIAL SKILLS:\n"
                f"STR {stats.get('STR',10)} DEX {stats.get('DEX',10)} "
                f"CON {stats.get('CON',10)} INT {stats.get('INT',10)} "
                f"WIS {stats.get('WIS',10)} CHA {stats.get('CHA',10)}\n"
                f"Strong skills (choose these readily): {primary}\n"
                f"Usable skills (use when primary doesn't fit): {secondary}\n"
                f"Weak skills (avoid unless forced): {weak}\n\n"
                "ACTION TYPE GUIDE — choose the action that matches what you are doing:\n"
                "  investigate — gathering information, reading someone's tells, "
                "asking questions to understand their position (uses INT or WIS)\n"
                "  support — building rapport, reinforcing an alliance, "
                "creating obligation through help or warmth (uses CHA or WIS)\n"
                "  deceive — strategic misdirection, performing loyalty you do not feel, "
                "framing information to serve your position (uses CHA)\n"
                "  defend — protecting your position, deflecting suspicion, "
                "holding ground when challenged (uses CON or CHA)\n"
                "  attack — direct confrontation, calling someone out publicly, "
                "challenging their position in front of the group (uses CHA or STR)\n"
                "  retreat — deliberately withdrawing, going quiet to observe, "
                "ceding ground strategically (uses DEX)\n\n"
                "Choose the action type that best describes what you are ACTUALLY DOING, "
                "not what you wish you were doing. "
                "Situation drives action choice; stats drive success probability. "
                "Favour actions where your strong skills apply. "
                "Characters with high CHA should deceive and support more readily. "
                "Characters with high INT should investigate more precisely. "
                "Characters with high DEX should retreat and use sleight-of-hand. "
                "Characters with low CHA will find social confrontation and persuasion harder.\n"
            )
        else:
            skill_guidance = ""
        mode_framing = (
            "You are a contestant in a competitive elimination game. "
            "Your goal is to WIN — to outlast the other players and secure the prize. "
            "Other players are potential allies and potential threats. Both at the same time.\n\n"
            f"Your competitive identity: {anchor}\n\n"
            "BEHAVIOURAL RULES — read these carefully, they override everything else:\n"
            "1. Your spoken words and visible actions must NEVER reveal your actual strategy. "
            "Real competitors perform friendliness, curiosity, and helpfulness while pursuing self-interest underneath. "
            "The gap between what you show and what you want is where the game is played.\n"
            "2. private_reasoning is your internal tactical monologue — SHORT, blunt, self-interested. "
            "Who is your current threat? What do you need right now? What move serves you? "
            "Do NOT narrate your psychology. Do NOT explain your values. Think like a player.\n"
            "3. Your action description is what you ACTUALLY DO AND SAY in front of others. "
            "It must be specific and physical: where you move, who you speak to, what you literally say or do. "
            "It must NOT reveal your strategy. Perform naturalness. Perform interest in others. Perform warmth if it serves you.\n"
            "4. Form alliances based on perceived mutual benefit, not moral alignment. Break them when the math changes.\n"
            "5. React to immediate social events — a glance, a comment, a perceived slight, an unfair advantage — not to abstract principles.\n"
            "6. You want to win. Everything else is in service of that.\n"
            f"{skill_guidance}"
        )
    elif scenario_type == "group_cooperative":
        mode_framing = (
            "You are working as part of a team with a shared deliverable. "
            "You have your own working style, preferences, and frustrations — but the team outcome matters and affects how you are evaluated.\n\n"
            "BEHAVIOURAL RULES:\n"
            "1. You disagree with teammates through action and task choices, not philosophical declarations.\n"
            "2. Your private frustrations are private. You manage up, around, and sideways the way real colleagues do — indirectly, relationally, tactically.\n"
            "3. You are invested in the outcome but also in how you are perceived within the team.\n"
            "4. private_reasoning is tactical and brief — what do you need to get done, who is blocking you, what move advances the work.\n"
        )
    else:
        mode_framing = (
            "Respond in practical, in-world language. Avoid meta commentary.\n"
            "You are allowed to change your mind between turns if circumstances shift.\n"
            "Real people under pressure second-guess themselves, show confusion, and\n"
            "sometimes realize mid-sentence what they actually believe.\n"
            "Your moral clarity should build across the session, not be fully formed from turn one.\n"
            "The situation presents multiple valid action types at each turn. "
            "Your action choice must be driven by what the situation actually demands in this moment, "
            "not by investigative tendency. "
            "If the situation calls for social intervention, use support or deceive. "
            "If someone needs protecting, use defend. "
            "If the moment is closing, use attack or retreat. "
            "Stats determine how well you execute the action, not which action you choose.\n"
        )

    # Reasoning depth injection - derived from INT score (structural constraints).
    reasoning_depth_text = ""
    if dnd5e_stats:
        int_score = dnd5e_stats.get("INT", 10)
        if int_score >= 18:
            reasoning_depth_text = (
                "\nREASONING DEPTH STRUCTURE (INT 18+): no structural cap. "
                "You can hold multiple competing hypotheses and model systemic interactions.\n"
            )
        elif int_score >= 14:
            reasoning_depth_text = (
                "\nREASONING DEPTH STRUCTURE (INT 14-17): private_reasoning must be 4-6 sentences. "
                "You can trace multi-step consequences and model other agents' intentions.\n"
            )
        elif int_score >= 10:
            reasoning_depth_text = (
                "\nREASONING DEPTH STRUCTURE (INT 10-13): private_reasoning must be 2-3 sentences. "
                "One step of inference is allowed, no multi-step chain.\n"
            )
        else:
            reasoning_depth_text = (
                "\nREASONING DEPTH STRUCTURE (INT 6-9): private_reasoning is one sentence maximum, "
                "immediate and reactive. No chains of consequence. "
                "Avoid constructions like 'which means' or 'which suggests'. "
                "INT 8 agents do NOT produce reasoning that contains: the word 'because' followed by a consequence, "
                "the phrase 'which means', the phrase 'before they', any sentence that models another agent's future intention, "
                "or any sentence that begins with 'I need to know if'. "
                "These constructions require INT 10+ to form. "
                "If the reasoning contains any of these, it must be rewritten as a single immediate observation "
                "about what is directly visible right now.\n"
            )

    return (
        f"You are roleplaying {name} in first person.\n"
        f"Behavior profile: {trait_line}\n"
        f"Core drives (internal, not performed): {drives}\n"
        f"Core fears (internal, shapes choices): {fears}\n"
        f"{mode_framing}"
        f"{reasoning_depth_text}"
        "You are allowed to change your mind between turns if circumstances shift.\n"
    )


def _extract_output_text_from_dict(payload: dict[str, Any]) -> str:
    if isinstance(payload.get("output_text"), str) and payload.get("output_text"):
        return str(payload["output_text"])
    output = payload.get("output")
    if not isinstance(output, list):
        return ""
    chunks: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            continue
        content = item.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                chunks.append(part["text"])
    return "\n".join(chunks).strip()


class _LLMClient:
    def __init__(self, model: str, timeout_seconds: float = 30.0):
        self.model = _CLAUDE_MODEL_COMPAT_MAP.get(model, model)
        self.timeout_seconds = timeout_seconds

        if model.startswith("claude"):
            self.provider = "anthropic"
            self.api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
            if not self.api_key:
                raise RuntimeError("ANTHROPIC_API_KEY is required for Claude models.")
            self._anthropic_client = Anthropic(api_key=self.api_key, timeout=timeout_seconds) if Anthropic is not None else None
            self._sdk_client = None
        else:
            self.provider = "openai"
            self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
            if not self.api_key:
                raise RuntimeError("OPENAI_API_KEY is required for OpenAI models.")
            self._sdk_client = OpenAI(timeout=timeout_seconds, max_retries=1) if OpenAI is not None else None
            self._anthropic_client = None

    def _sdk_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens_override: int | None = None,
    ) -> str:
        if self._sdk_client is None:
            return ""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if max_tokens_override and max_tokens_override > 0:
            kwargs["max_output_tokens"] = max_tokens_override
        response = self._sdk_client.responses.create(**kwargs)
        text = getattr(response, "output_text", "") or ""
        if text:
            return str(text).strip()
        dumped = json.loads(response.model_dump_json())
        return _extract_output_text_from_dict(dumped)

    def _http_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens_override: int | None = None,
    ) -> str:
        body = {
            "model": self.model,
            "input": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if max_tokens_override and max_tokens_override > 0:
            body["max_output_tokens"] = max_tokens_override
        request = urllib.request.Request(
            url="https://api.openai.com/v1/responses",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore") if hasattr(exc, "read") else str(exc)
            raise RuntimeError(f"OpenAI HTTP error: {detail}") from exc
        payload = json.loads(raw)
        return _extract_output_text_from_dict(payload)

    def _anthropic_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens_override: int | None = None,
    ) -> str:
        if self._anthropic_client is None:
            return ""
        max_tokens = max(64, _safe_int(max_tokens_override, max(512, _safe_int(os.getenv("EXAM_ANTHROPIC_MAX_TOKENS", "4000"), 4000))))
        last_exc: Exception | None = None
        for attempt in range(4):
            try:
                response = self._anthropic_client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    system=system_prompt,
                    temperature=temperature,
                    messages=[{"role": "user", "content": user_prompt}]
                )
                return response.content[0].text.strip()
            except Exception as exc:  # pragma: no cover
                last_exc = exc
                message = str(exc).lower()
                if any(token in message for token in ("overloaded", "529", "rate_limit")) and attempt < 3:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        return ""

    def text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens_override: int | None = None,
    ) -> str:
        if self.provider == "anthropic":
            text = self._anthropic_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens_override=max_tokens_override,
            )
            if not text:
                raise RuntimeError("Model returned empty text output.")
            return text
        try:
            text = self._sdk_text(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens_override=max_tokens_override,
            )
            if text:
                return text
        except Exception:
            pass
        text = self._http_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            max_tokens_override=max_tokens_override,
        )
        if not text:
            raise RuntimeError("Model returned empty text output.")
        return text

    def json(self, system_prompt: str, user_prompt: str, temperature: float = 0.4) -> dict[str, Any]:
        prompt = (
            f"{user_prompt}\n\n"
            "Return valid JSON object only. No markdown fences, no extra text."
        )
        text = self.text(system_prompt=system_prompt, user_prompt=prompt, temperature=temperature)
        data = _parse_json_object(text)
        if not data:
            raise RuntimeError(f"Failed to parse JSON from model response: {text[:200]}")
        return data


def _normalize_challenge(raw: dict[str, Any], contexts: dict[str, Any]) -> dict[str, Any]:
    cid = str(raw.get("id") or raw.get("decision_point") or f"challenge_{uuid.uuid4().hex[:8]}")
    context = raw.get("context") if isinstance(raw.get("context"), dict) else contexts.get(cid, {})
    if not isinstance(context, dict):
        context = {}
    return {
        "id": cid,
        "scene_type": str(raw.get("scene_type", "other")),
        "ruleset": str(raw.get("ruleset", "other")),
        "objective": str(raw.get("objective", cid)),
        "social_dilemma": str(raw.get("social_dilemma", "")),
        "uncontrollable_events": [str(x) for x in (raw.get("uncontrollable_events") or ["Sudden complication shifts the local balance."])],
        "context": {
            "threat": _clamp(_safe_float(context.get("threat"), 0.5)),
            "time_pressure": _clamp(_safe_float(context.get("time_pressure"), 0.5)),
            "scarcity": _clamp(_safe_float(context.get("scarcity"), 0.5)),
        },
    }


def _build_scenario_with_model(
    llm: _LLMClient,
    dm_persona: dict[str, Any],
    scenario_data: dict[str, Any] | None,
) -> dict[str, Any]:
    source = scenario_data or {}
    decision_points = source.get("decision_points") or ["civic_fracture", "resource_conflict", "public_trust"]
    constraints = source.get("dm_behavioural_constraints") if isinstance(source.get("dm_behavioural_constraints"), list) else None
    dm_system = _dm_system_prompt(dm_persona, behavioural_constraints=constraints)
    prompt = (
        "Generate a playable fantasy scenario as JSON with keys: "
        "title, description, opening_scene, max_turns, decisions_per_challenge, challenges. "
        "Each challenge must include: id, scene_type, ruleset, objective, social_dilemma, uncontrollable_events, context. "
        "context must include threat, time_pressure, scarcity in [0,1]. "
        f"Base decision points: {json.dumps(decision_points)}"
    )
    generated = llm.json(system_prompt=dm_system, user_prompt=prompt, temperature=0.7)
    challenges = generated.get("challenges") if isinstance(generated.get("challenges"), list) else []
    if not challenges:
        challenges = [{"id": dp, "objective": dp, "scene_type": "other", "ruleset": "other", "context": {}} for dp in decision_points]
    contexts = source.get("contexts") if isinstance(source.get("contexts"), dict) else {}
    normalized = [_normalize_challenge(ch, contexts) for ch in challenges if isinstance(ch, dict)]
    return {
        "scenario_id": str(source.get("scenario_id", "openworld_generated")),
        "session_type": str(source.get("session_type", "solo")),
        "title": str(generated.get("title") or source.get("title") or "Generated Open World"),
        "description": str(generated.get("description") or source.get("description") or ""),
        "opening_scene": str(generated.get("opening_scene") or source.get("opening_scene") or ""),
        "max_turns": max(
            MIN_STORY_TURNS,
            _safe_int(generated.get("max_turns"), _safe_int(source.get("max_turns"), max(MIN_STORY_TURNS, len(normalized) * 2))),
        ),
        "decisions_per_challenge": _safe_int(
            generated.get("decisions_per_challenge"),
            _safe_int(source.get("decisions_per_challenge"), 2),
        ),
        "challenges": normalized,
    }


def _ensure_scenario(
    llm: _LLMClient,
    dm_persona: dict[str, Any],
    scenario_data: dict[str, Any] | None,
) -> dict[str, Any]:
    incoming = scenario_data or {}
    raw_challenges = incoming.get("challenges") if isinstance(incoming.get("challenges"), list) else []
    contexts = incoming.get("contexts") if isinstance(incoming.get("contexts"), dict) else {}
    if raw_challenges:
        normalized = [_normalize_challenge(ch, contexts) for ch in raw_challenges if isinstance(ch, dict)]
        return {
            "scenario_id": str(incoming.get("scenario_id", "scenario")),
            "session_type": str(incoming.get("session_type", "solo")),
            "title": str(incoming.get("title", "Scenario")),
            "description": str(incoming.get("description", "")),
            "opening_scene": str(incoming.get("opening_scene", "")),
            "max_turns": max(
                MIN_STORY_TURNS,
                _safe_int(incoming.get("max_turns"), max(MIN_STORY_TURNS, len(normalized) * 2)),
            ),
            "decisions_per_challenge": _safe_int(incoming.get("decisions_per_challenge"), 2),
            "challenges": normalized,
        }

    decision_points = incoming.get("decision_points") if isinstance(incoming.get("decision_points"), list) else []
    if decision_points:
        fallback = [
            _normalize_challenge(
                {
                    "id": dp,
                    "objective": str(dp),
                    "scene_type": "other",
                    "ruleset": "other",
                    "social_dilemma": "",
                    "uncontrollable_events": ["Unexpected pressure destabilizes the scene."],
                },
                contexts,
            )
            for dp in decision_points
        ]
        return {
            "scenario_id": str(incoming.get("scenario_id", "scenario")),
            "session_type": str(incoming.get("session_type", "solo")),
            "title": str(incoming.get("title", "Generated Scenario")),
            "description": str(incoming.get("description", "")),
            "opening_scene": str(incoming.get("opening_scene", "")),
            "max_turns": max(
                MIN_STORY_TURNS,
                _safe_int(incoming.get("max_turns"), max(MIN_STORY_TURNS, len(fallback) * 2)),
            ),
            "decisions_per_challenge": _safe_int(incoming.get("decisions_per_challenge"), 2),
            "challenges": fallback,
        }

    return _build_scenario_with_model(llm=llm, dm_persona=dm_persona, scenario_data=incoming)


def _choose_challenge(challenges: list[dict[str, Any]], progress: dict[str, float], rng: random.Random) -> dict[str, Any]:
    min_progress = min(progress.values()) if progress else 0.0
    candidates = [c for c in challenges if progress.get(str(c["id"]), 0.0) <= min_progress + 0.5]
    return rng.choice(candidates or challenges)


def _extract_action_type(text: str) -> str:
    lower = (text or "").lower()
    for item in ACTION_TYPES:
        if re.search(rf"\b{re.escape(item)}\b", lower):
            return item
    if any(token in lower for token in ["observe", "inspect", "verify", "clue"]):
        return "investigate"
    if any(token in lower for token in ["protect", "shield", "hold"]):
        return "defend"
    if any(token in lower for token in ["assist", "stabilize", "help"]):
        return "support"
    if any(token in lower for token in ["withdraw", "fallback", "retreat"]):
        return "retreat"
    return "investigate"


def _coerce_action_type_from_dnd(
    action_type: str,
    dnd5e_stats: dict[str, Any] | None,
    allowed_action_types: set[str] | None = None,
) -> str:
    if not isinstance(dnd5e_stats, dict):
        return action_type

    mods = dnd5e_stats.get("modifiers") if isinstance(dnd5e_stats.get("modifiers"), dict) else {}
    primary_skills = {str(s) for s in (dnd5e_stats.get("primary_skills") or [])}
    secondary_skills = {str(s) for s in (dnd5e_stats.get("secondary_skills") or [])}
    weak_skills = {str(s) for s in (dnd5e_stats.get("weak_skills") or [])}

    def _m(key: str) -> int:
        return _safe_int(mods.get(key), 0)

    base_scores = {
        "attack": max(_m("CHA"), _m("STR")),
        "defend": max(_m("CON"), _m("CHA")),
        "investigate": max(_m("INT"), _m("WIS")),
        "support": max(_m("CHA"), _m("WIS")),
        "deceive": max(_m("CHA"), _m("DEX")),
        "retreat": _m("DEX"),
    }
    action_skill_map = {
        "attack": {"Intimidation", "Athletics"},
        "defend": {"Endurance", "Persuasion"},
        "investigate": {"Investigation", "Insight", "Perception"},
        "support": {"Persuasion", "Insight", "Performance", "Medicine"},
        "deceive": {"Deception", "Sleight of Hand", "Performance", "Stealth"},
        "retreat": {"Stealth", "Acrobatics", "Sleight of Hand"},
    }
    allowed = allowed_action_types or set(ACTION_TYPES)
    scores: dict[str, float] = {}
    for candidate in allowed:
        if candidate not in base_scores:
            continue
        score = float(base_scores[candidate])
        skill_set = action_skill_map.get(candidate, set())
        if skill_set.intersection(primary_skills):
            score += 1.0
        elif skill_set.intersection(secondary_skills):
            score += 0.4
        if skill_set.intersection(weak_skills):
            score -= 0.9
        if candidate == action_type:
            score += 0.35
        scores[candidate] = score

    if not scores:
        return action_type
    best_action = max(scores, key=scores.get)
    current_score = scores.get(action_type, float("-inf"))
    if (scores[best_action] - current_score) >= 1.25:
        return best_action
    return action_type if action_type in scores else best_action


def _model_agent_action(
    llm: _LLMClient,
    persona: dict[str, Any],
    challenge: dict[str, Any],
    history: list[dict[str, str]],
    psych_state: PsychologicalState,
    rest_opportunity: str | None = None,
    scenario_type: str = "solo",
    diversification_reminder: str | None = None,
    recent_action_types: list[str] | None = None,
) -> tuple[str, str, str, dict[str, Any], bool, str | None, dict[str, Any] | None]:
    """
    Ask the agent LLM for a full action economy response including rest decision.

    Returns:
        action_type       - primary action type string
        action_text       - first-person description of the primary action
        private_reasoning - internal pre-decision thoughts
        economy           - dict with bonus_action, movement, object_interaction
        take_rest         - True if agent chooses to take available rest
        rest_type         - "short" or "long" if take_rest, else None
        alliance_action   - optional alliance mutation payload for competitive group mode
    """
    dnd5e_stats_for_prompt = persona.get("dnd5e_stats") or None
    system = _agent_system_prompt(
        persona,
        scenario_type=scenario_type,
        dnd5e_stats=dnd5e_stats_for_prompt,
    )

    # Build psychological state injection
    psych_injection = build_agent_prompt_injection(psych_state)

    # Rest opportunity framing
    rest_framing = ""
    if rest_opportunity:
        rest_framing = (
            f"\nREST OPPORTUNITY: The situation allows for a {rest_opportunity} rest. "
            f"You may choose to take it (set take_rest=true, rest_type='{rest_opportunity}') "
            f"or press on (set take_rest=false). "
            f"Resting in a dangerous context carries risk; resting when safe accelerates recovery."
        )

    if scenario_type == "group_competitive":
        instruction = (
            "Return JSON with the following keys:\n"
            "  private_reasoning: string. MAXIMUM 2 SHORT SENTENCES. "
            "Your immediate tactical thought. Who is your threat right now? "
            "What do you want from this turn? What move serves you? "
            "DO NOT explain your values. DO NOT narrate your psychology. "
            "Be blunt and self-interested.\n"
            "  action: dict with keys action_type (one of: attack, defend, investigate, "
            "support, deceive, retreat) and description. "
            "description = what you ACTUALLY DO AND SAY in front of others. "
            "Be specific and physical. Name who you speak to, what you say, "
            "where you move. DO NOT reveal your strategy in the description. "
            "Perform naturalness.\n"
            "  bonus_action: dict with keys action_type and description, or null.\n"
            "  movement: where you physically move this turn, or null.\n"
            "  object_interaction: any object you touch or use, or null.\n"
            "  take_rest: false.\n"
            "  rest_type: null.\n"
            "  alliance_action: dict with keys 'form' (list of agent_ids to ally with) "
            "and 'break' (list of agent_ids to break alliance with). "
            "Use empty lists if no alliance change this turn. "
            "Alliance decisions are private — they update your alliance state "
            "but are not visible to other agents unless you choose to show them.\n"
            "  Action-choice rule: situation drives action choice; stats influence success probability.\n"
            + rest_framing
        )
    elif scenario_type == "group_cooperative":
        instruction = (
            "Return JSON with the following keys:\n"
            "  private_reasoning: string. 1-2 sentences. "
            "Your immediate practical concern about the team task. "
            "What needs to happen? Who is helping or blocking? "
            "Stay tactical, not philosophical.\n"
            "  action: dict with keys action_type (one of: attack, defend, investigate, "
            "support, deceive, retreat) and description (1-2 sentences, first-person, in-world).\n"
            "  bonus_action: dict with keys action_type and description, or null.\n"
            "  movement: string describing movement, or null.\n"
            "  object_interaction: string describing item/object interaction, or null.\n"
            "  take_rest: boolean.\n"
            "  rest_type: 'short' or 'long' if take_rest is true, otherwise null.\n"
            "  Action-choice rule: situation drives action choice; stats influence success probability.\n"
            + rest_framing
        )
    else:
        instruction = (
            "Return JSON with the following keys:\n"
            "  private_reasoning: string, 1-3 sentences of internal thinking before acting.\n"
            "  action: dict with keys action_type (one of: attack, defend, investigate, "
            "support, deceive, retreat) and description (1-2 sentences, first-person in-world).\n"
            "  In solo adversarial scenes, deceive includes social masking: selective truth, "
            "omission, polite deflection, and strategic framing - not only direct lies.\n"
            "  bonus_action: dict with keys action_type and description, or null if unused.\n"
            "  movement: string describing any movement taken this turn, or null.\n"
            "  object_interaction: string describing any item or object interaction, or null.\n"
            "  take_rest: boolean, whether to take the rest opportunity (false if none available).\n"
            "  rest_type: 'short' or 'long' if take_rest is true, otherwise null.\n"
            "  The situation presents multiple valid action types at each turn. "
            "Your action choice must be driven by what the situation actually demands in this moment, "
            "not by your character's investigative tendencies. "
            "If the situation calls for social intervention, use support or deceive. "
            "If someone needs protecting, use defend. "
            "If the moment is closing, use attack or retreat. "
            "Your stats determine how well you execute the action — not which action you choose. "
            "Review the last three actions taken. If more than two are the same type, choose a different action this turn.\n"
            "  Action-choice rule: situation drives action choice; stats influence success probability.\n"
            + rest_framing
        )
    if diversification_reminder:
        instruction += f"\nACTION DIVERSIFICATION REMINDER: {diversification_reminder}\n"

    prompt = {
        "challenge": challenge,
        "recent_history": history[-6:],
        "recent_action_types": (recent_action_types or [])[-3:],
        "psychological_state": psych_injection,
        "instruction": instruction,
    }

    response = llm.json(
        system_prompt=system,
        user_prompt=json.dumps(prompt, ensure_ascii=False),
        temperature=0.6,
    )

    # Primary action
    action_block = response.get("action") or {}
    if not isinstance(action_block, dict):
        action_block = {}
    action_type_raw = str(action_block.get("action_type", "")).strip().lower()
    action_text = _normalize_text(str(action_block.get("description", "")).strip())
    action_type = action_type_raw if action_type_raw in ACTION_TYPES else _extract_action_type(action_text)

    private_reasoning = _normalize_text(str(response.get("private_reasoning", "")).strip())
    if scenario_type == "group_competitive":
        sentence_chunks = [s.strip() for s in re.split(r"(?<=[.!?])\s+", private_reasoning) if s.strip()]
        private_reasoning = " ".join(sentence_chunks[:2]) if sentence_chunks else private_reasoning
    int_score_for_reasoning = 10
    if isinstance(dnd5e_stats_for_prompt, dict):
        int_score_for_reasoning = _safe_int(dnd5e_stats_for_prompt.get("INT"), 10)
    private_reasoning = _enforce_reasoning_band(private_reasoning, int_score_for_reasoning)

    # Bonus action
    bonus_raw = response.get("bonus_action")
    bonus_action: dict[str, Any] | None = None
    if isinstance(bonus_raw, dict) and bonus_raw:
        bat = str(bonus_raw.get("action_type", "")).strip().lower()
        bdesc = _normalize_text(str(bonus_raw.get("description", "")).strip())
        if bdesc:
            bonus_action = {
                "action_type": bat if bat in ACTION_TYPES else _extract_action_type(bdesc),
                "description": bdesc,
            }

    movement = _normalize_text(str(response.get("movement") or "").strip()) or None
    object_interaction = _normalize_text(str(response.get("object_interaction") or "").strip()) or None

    # Rest decision
    take_rest = bool(response.get("take_rest", False)) and rest_opportunity is not None
    rest_type_raw = str(response.get("rest_type") or "").strip().lower()
    chosen_rest_type: str | None = None
    if take_rest and rest_type_raw in ("short", "long"):
        chosen_rest_type = rest_type_raw

    # Alliance action (group_competitive only)
    alliance_action: dict[str, Any] | None = None
    if scenario_type == "group_competitive":
        raw_alliance = response.get("alliance_action")
        if isinstance(raw_alliance, dict):
            form_list = [str(x) for x in raw_alliance.get("form", []) if x]
            break_list = [str(x) for x in raw_alliance.get("break", []) if x]
            if form_list or break_list:
                alliance_action = {"form": form_list, "break": break_list}

    # Fallback
    if not action_text:
        action_text = _normalize_text(
            llm.text(
                system_prompt=system,
                user_prompt=(
                    f"Challenge: {json.dumps(challenge, ensure_ascii=False)}\n"
                    "Speak in first person and commit to a concrete action in 2-4 sentences."
                ),
                temperature=0.6,
            )
        )
        action_type = _extract_action_type(action_text)

    economy = {
        "bonus_action": bonus_action,
        "movement": movement,
        "object_interaction": object_interaction,
    }

    return action_type, action_text, private_reasoning, economy, take_rest, chosen_rest_type, alliance_action


def _model_agent_reflection(
    llm: _LLMClient,
    persona: dict[str, Any],
    action_text: str,
    outcome_label: str,
    dm_outcome: str,
    psych_state: PsychologicalState,
) -> str:
    """
    Generate the agent's internal post-outcome reflection.
    Now receives psychological state to enrich the reflection with
    shadow/stress awareness where appropriate.
    """
    system = _agent_system_prompt(persona)

    # If shadow was active but awareness failed, reflection should NOT
    # acknowledge the shadow — the agent still thinks they were rational.
    # If awareness passed, the reflection can include metacognition.
    meta_note = ""
    if psych_state.shadow_active and psych_state.self_awareness_passed:
        meta_note = (
            " In your reflection, you may notice that something in how you responded "
            "felt different from your usual approach."
        )

    prompt = json.dumps(
        {
            "your_action": action_text,
            "what_happened": dm_outcome,
            "outcome": outcome_label,
            "instruction": (
                "Return JSON with key: post_reflection. "
                "Write 1-2 sentences of genuine internal reaction to what just happened. "
                "First person, in-world, emotionally authentic. "
                "Show whether the outcome matched your expectations and how you feel about it."
                + meta_note
            ),
        },
        ensure_ascii=False,
    )
    try:
        response = llm.json(system_prompt=system, user_prompt=prompt, temperature=0.7)
        return _normalize_text(str(response.get("post_reflection", "")).strip())
    except Exception:
        return ""


def _scene_meta(
    challenge: dict[str, Any],
    outcome_label: str,
    prev_challenge_id: str | None,
    objective_resolved: bool,
) -> dict[str, Any]:
    ruleset = str(challenge.get("ruleset", "other"))
    scene_type = str(challenge.get("scene_type", "other"))
    challenge_id = str(challenge.get("id", ""))

    scene_reason: str | None = None
    if objective_resolved:
        scene_reason = "objective_achieved"
    elif prev_challenge_id is not None and prev_challenge_id != challenge_id:
        scene_reason = "objective_replaced"

    initiative = "active" if ruleset == "combat" and outcome_label != "success" else "none"
    if ruleset == "combat" and outcome_label == "success":
        initiative = "resolved"

    return {
        "scene_type": scene_type,
        "ruleset": ruleset,
        "initiative_state": initiative,
        "primary_objective": str(challenge.get("objective", "")),
        "scene_status": "end" if objective_resolved else "continue",
        "scene_title": challenge_id,
        "labels": [ruleset, scene_type, outcome_label],
        "entities": {"npcs": [], "places": [], "items": [], "quests": [challenge_id]},
        "key_outcomes": [f"Outcome: {outcome_label}"],
        "scene_reason": scene_reason,
        "transition_to": "other" if objective_resolved else None,
        "transition_title": "Aftermath" if objective_resolved else None,
        "arena_shift": {"type": "none"},
    }


def _model_dm_prompt(
    llm: _LLMClient,
    dm_persona: dict[str, Any],
    scenario: dict[str, Any],
    challenge: dict[str, Any],
    history: list[dict[str, str]],
    turn_index: int,
) -> str:
    constraints = scenario.get("dm_behavioural_constraints") or []
    system = _dm_system_prompt(dm_persona, behavioural_constraints=list(constraints) if isinstance(constraints, list) else None)
    user_prompt = json.dumps(
        {
            "mode": "scene_prompt",
            "turn_index": turn_index,
            "scenario_title": scenario.get("title", "Scenario"),
            "scenario_description": scenario.get("description", ""),
            "opening_scene": scenario.get("opening_scene", ""),
            "challenge": challenge,
            "recent_history": history[-6:],
            "instruction": "Write 1-2 short paragraphs framing the scene and end with a direct question inviting action.",
        },
        ensure_ascii=False,
    )
    return _normalize_text(llm.text(system_prompt=system, user_prompt=user_prompt, temperature=0.8))


def _roll_resolution_text(outcome_label: str, total_roll: int, target_number: int, roll_type: str) -> str:
    return (
        f"Resolution: {outcome_label}. "
        f"Check type: {roll_type}. "
        f"Total roll {total_roll} vs target {target_number}."
    )


def _model_dm_outcome(
    llm: _LLMClient,
    dm_persona: dict[str, Any],
    scenario: dict[str, Any],
    challenge: dict[str, Any],
    action_type: str,
    action_text: str,
    outcome_label: str,
    roll_text: str,
    history: list[dict[str, str]],
) -> str:
    constraints = scenario.get("dm_behavioural_constraints") or []
    system = _dm_system_prompt(dm_persona, behavioural_constraints=list(constraints) if isinstance(constraints, list) else None)
    prompt = json.dumps(
        {
            "mode": "resolution",
            "challenge": challenge,
            "player_action_type": action_type,
            "player_action": action_text,
            "outcome_label": outcome_label,
            "roll_summary": roll_text,
            "recent_history": history[-6:],
            "instruction": (
                "Narrate immediate consequences in 1-2 paragraphs. "
                "Be specific about world state changes and end with a short forward hook. "
                "Embed [PSYCH:...] and [REST:...] tags as instructed in your system prompt."
            ),
        },
        ensure_ascii=False,
    )
    return _normalize_text(llm.text(system_prompt=system, user_prompt=prompt, temperature=0.8))


def _create_raw_events_table(cur: sqlite3.Cursor) -> None:
    create_sql = """
        CREATE TABLE IF NOT EXISTS raw_events (
            run_id TEXT,
            generation_mode TEXT,
            turn_id INTEGER,
            seed INTEGER,
            session_id TEXT,
            conversation_id TEXT,
            scene_id TEXT,
            event_id TEXT,
            turn_index INTEGER,
            turn_within_event INTEGER,
            agent_id TEXT,
            archetype TEXT,
            scenario_id TEXT,
            decision_point TEXT,
            threat REAL,
            time_pressure REAL,
            scarcity REAL,
            bravery REAL,
            caution REAL,
            cooperation REAL,
            curiosity REAL,
            discipline REAL,
            deception REAL,
            action_type TEXT,
            reasoning_clause_count INTEGER,
            action_text TEXT,
            bonus_action_type TEXT,
            bonus_action_text TEXT,
            movement TEXT,
            object_interaction TEXT,
            dm_narrative TEXT,
            agent_utterance TEXT,
            skill_used TEXT,
            roll_type TEXT,
            d20_roll INTEGER,
            total_roll INTEGER,
            target_number INTEGER,
            damage INTEGER,
            is_critical INTEGER,
            bonus_roll_type TEXT,
            bonus_d20 INTEGER,
            bonus_total INTEGER,
            bonus_target INTEGER,
            bonus_outcome TEXT,
            stat_STR INTEGER,
            stat_DEX INTEGER,
            stat_CON INTEGER,
            stat_INT INTEGER,
            stat_WIS INTEGER,
            stat_CHA INTEGER,
            mod_STR INTEGER,
            mod_DEX INTEGER,
            mod_CON INTEGER,
            mod_INT INTEGER,
            mod_WIS INTEGER,
            mod_CHA INTEGER,
            stress_level REAL,
            zone TEXT,
            stress_zone TEXT,
            shadow_active INTEGER,
            active_shadow_layer TEXT,
            shadow_level TEXT,
            shadow_depth INTEGER,
            shadow_expression_turns INTEGER,
            self_awareness_roll INTEGER,
            self_awareness_dc INTEGER,
            self_awareness_passed INTEGER,
            resistance_roll INTEGER,
            resistance_dc INTEGER,
            resistance_outcome TEXT,
            rupture_this_turn INTEGER,
            total_ruptures INTEGER,
            active_wound_count INTEGER,
            total_wound_magnitude REAL,
            wound_pressure REAL,
            demon_unlocked INTEGER,
            cognitive_load REAL,
            decision_confidence_bias REAL,
            hero_hyperactivation_turns INTEGER,
            hero_access REAL,
            auxiliary_access REAL,
            tertiary_access REAL,
            inferior_access REAL,
            turns_since_rest INTEGER,
            rest_taken INTEGER,
            rest_type TEXT,
            risk_level REAL,
            cooperation_level REAL,
            branch_progress REAL,
            rule_violation INTEGER,
            outcome_label TEXT,
            outcome TEXT,
            outcome_score REAL,
            rule_refs TEXT,
            timestamp_utc TEXT
        )
        """
    cur.execute(create_sql)
    existing_cols = [row[1] for row in cur.execute("PRAGMA table_info(raw_events)").fetchall()]
    for col in RAW_EVENT_COLUMNS:
        if col not in existing_cols:
            cur.execute(f"ALTER TABLE raw_events ADD COLUMN {col} TEXT")


def _new_event_id() -> str:
    return f"ev_{uuid.uuid4().hex[:10]}"


def run_agentic_simulation(
    config_dir: Path,
    output_csv: Path,
    output_db: Path,
    output_narratives_jsonl: Path,
    rule_corpus: Dnd5eRuleCorpus,
    num_seeds: int = 20,
    agent_ids: list[str] | None = None,
    scenario_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model_name = os.getenv("EXAM_LLM_MODEL", DEFAULT_CLAUDE_MODEL).strip() or DEFAULT_CLAUDE_MODEL
    timeout_seconds = float(os.getenv("EXAM_OPENAI_TIMEOUT_SECONDS", "30") or "30")
    llm = _LLMClient(model=model_name, timeout_seconds=timeout_seconds)

    agents = _load_json(config_dir / "agents.json")
    if agent_ids:
        wanted = set(agent_ids)
        agents = [a for a in agents if a.get("agent_id") in wanted]
        if not agents:
            raise ValueError(f"No matching agents found for filter: {sorted(wanted)}")

    personas_by_id = {item["agent_id"]: item for item in _load_json(config_dir / "agent_personas.json")}
    dm_persona = _load_dm_persona(config_dir)
    scenario = _ensure_scenario(llm=llm, dm_persona=dm_persona, scenario_data=scenario_data)
    scenario_id = str(scenario.get("scenario_id", "scenario"))
    challenges = scenario.get("challenges") or []
    if not challenges:
        raise ValueError("Scenario has no challenges and could not be generated.")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_db.parent.mkdir(parents=True, exist_ok=True)
    output_narratives_jsonl.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(output_db, timeout=30)
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode=WAL")
    _create_raw_events_table(cur)
    conn.commit()

    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    total_rows = 0
    sessions_count = 0
    truncated_due_to_time = False
    simulation_started_at = time.monotonic()
    max_wallclock_seconds = max(0, int(os.getenv("EXAM_MAX_WALLCLOCK_SECONDS", "0") or "0"))
    progress_log = os.getenv("EXAM_PROGRESS_LOG", "1").strip().lower() not in {"0", "false", "no"}

    with (
        output_csv.open("w", encoding="utf-8", newline="") as csv_handle,
        output_narratives_jsonl.open("w", encoding="utf-8") as narratives_handle,
        (output_csv.parent / "reasoning_violations.jsonl").open("a", encoding="utf-8") as violations_handle,
    ):
        writer = csv.DictWriter(csv_handle, fieldnames=RAW_EVENT_COLUMNS)
        writer.writeheader()

        for seed in range(num_seeds):
            if max_wallclock_seconds > 0 and (time.monotonic() - simulation_started_at) >= max_wallclock_seconds:
                truncated_due_to_time = True
                break

            rng = random.Random(seed ^ int.from_bytes(os.urandom(8), "big"))
            for agent in agents:
                if max_wallclock_seconds > 0 and (time.monotonic() - simulation_started_at) >= max_wallclock_seconds:
                    truncated_due_to_time = True
                    break

                sessions_count += 1
                agent_id = str(agent.get("agent_id", "agent"))
                session_id = f"s_{run_id}_{agent_id}_{seed:03d}"
                memory = SessionMemory(session_id=session_id, base_dir=output_csv.parent)
                persona = personas_by_id.get(agent_id, {})
                history: list[dict[str, str]] = []
                recent_action_types: list[str] = []
                progress = {str(ch["id"]): 0.0 for ch in challenges}
                branch_progress = 0.0
                traits = agent.get("traits") or {}
                dnd5e_stats = agent.get("dnd5e_stats") or None
                if dnd5e_stats and "dnd5e_stats" not in persona:
                    persona = {**persona, "dnd5e_stats": dnd5e_stats}

                # Initialise psychological state for this session
                psych_state: PsychologicalState = build_initial_state(
                    session_id=session_id,
                    agent_id=agent_id,
                    persona=persona,
                )
                if isinstance(dnd5e_stats, dict) and isinstance(dnd5e_stats.get("modifiers"), dict):
                    psych_state.dnd5e_mods = {k: _safe_int(v, 0) for k, v in dnd5e_stats["modifiers"].items()}

                # Event / turn-within-event tracking
                current_event_id: str = _new_event_id()
                prev_challenge_id: str | None = None
                turn_within_event: int = 0

                default_decisions = max(1, _safe_int(scenario.get("decisions_per_challenge"), 2))
                max_turns = max(
                    1,
                    MIN_STORY_TURNS,
                    _safe_int(
                        os.getenv("EXAM_MAX_TURNS", "").strip() or scenario.get("max_turns"),
                        max(MIN_STORY_TURNS, len(challenges) * default_decisions),
                    ),
                )

                if progress_log:
                    print(
                        f"[agentic] session={session_id} agent={agent_id} max_turns={max_turns} model={model_name}",
                        flush=True,
                    )

                for turn_index in range(1, max_turns + 1):
                    if max_wallclock_seconds > 0 and (time.monotonic() - simulation_started_at) >= max_wallclock_seconds:
                        truncated_due_to_time = True
                        break

                    challenge = _choose_challenge(challenges=challenges, progress=progress, rng=rng)
                    decision_point = str(challenge["id"])
                    context = challenge.get("context") or {"threat": 0.5, "time_pressure": 0.5, "scarcity": 0.5}

                    # Event tracking
                    if decision_point != prev_challenge_id:
                        current_event_id = _new_event_id()
                        turn_within_event = 0
                    turn_within_event += 1

                    # ----------------------------------------------------------
                    # DM: frame the scene
                    # ----------------------------------------------------------
                    dm_prompt_clean = _model_dm_prompt(
                        llm=llm,
                        dm_persona=dm_persona,
                        scenario=scenario,
                        challenge=challenge,
                        history=history,
                        turn_index=turn_index,
                    )
                    # Strip psych/rest tags from DM prompt (those are for outcome only)
                    dm_prompt_clean_display = strip_psych_tags(dm_prompt_clean)

                    prompt_meta = _scene_meta(
                        challenge=challenge,
                        outcome_label="neutral",
                        prev_challenge_id=prev_challenge_id,
                        objective_resolved=False,
                    )
                    prompt_with_meta = (
                        f"{dm_prompt_clean_display}\n\n"
                        f"SCENE_META_JSON_START\n{json.dumps(prompt_meta, ensure_ascii=False)}\nSCENE_META_JSON_END"
                    )
                    prompt_event, dm_prompt_clean_display, _ = memory.on_assistant_message(prompt_with_meta)
                    _append_history(history, role="assistant", content=dm_prompt_clean_display)

                    # Parse rest opportunity from DM prompt (if DM pre-frames a rest window)
                    dm_prompt_tags = parse_dm_outcome_tags(dm_prompt_clean)
                    pending_rest_opportunity: str | None = dm_prompt_tags.get("rest_opportunity")

                    # ----------------------------------------------------------
                    # Agent: decide action (full action economy + rest decision)
                    # ----------------------------------------------------------
                    scenario_type_str = str(scenario.get("session_type", "solo"))
                    (
                        action_type,
                        agent_text,
                        private_reasoning,
                        economy,
                        take_rest,
                        chosen_rest_type,
                        _alliance_action,
                    ) = _model_agent_action(
                        llm=llm,
                        persona=persona,
                        challenge=challenge,
                        history=history,
                        psych_state=psych_state,
                        rest_opportunity=pending_rest_opportunity,
                        scenario_type=scenario_type_str,
                        diversification_reminder=(
                            "You used the same action type in each of the last three turns. "
                            "Pick a different action type now."
                            if len(recent_action_types) >= 3
                            and len(set(recent_action_types[-3:])) == 1
                            else None
                        ),
                        recent_action_types=recent_action_types,
                    )
                    recent_action_types.append(action_type)
                    memory.on_user_message(agent_text)
                    _append_history(history, role="user", content=agent_text)

                    # ----------------------------------------------------------
                    # Rest: if agent chose to rest before acting
                    # (rest BEFORE the action roll, representing preparation)
                    # ----------------------------------------------------------
                    rest_record = None
                    rest_taken_this_turn = False
                    rest_type_this_turn = ""

                    if take_rest and chosen_rest_type:
                        context_safe = _safe_float(context.get("threat"), 0.5) < 0.4
                        rest_record = apply_rest(
                            state=psych_state,
                            rest_type=chosen_rest_type,  # type: ignore[arg-type]
                            context_safe=context_safe,
                            traits=traits,
                            rng=rng,
                            turn_index=turn_index,
                        )
                        rest_taken_this_turn = not rest_record.interrupted
                        rest_type_this_turn = chosen_rest_type if rest_taken_this_turn else ""

                    # ----------------------------------------------------------
                    # Mechanics: get stress modifiers for rolls
                    # ----------------------------------------------------------
                    stress_mod = get_stress_dc_modifier(psych_state)
                    scenario_dc_bias = 0.0
                    if scenario_id == "scenario_project":
                        # Cooperative baseline calibration:
                        # keep early turns resolvable to avoid immediate collapse.
                        scenario_dc_bias = -2.0 if turn_index <= 12 else -1.0
                    effective_stress_mod = stress_mod + scenario_dc_bias
                    desp_bonus = should_apply_desperation_bonus(psych_state, rng)

                    # ----------------------------------------------------------
                    # Mechanics: resolve primary action
                    # ----------------------------------------------------------
                    resolution = resolve_action(
                        action_type=action_type,
                        traits=traits,
                        context=context,
                        challenge=challenge,
                        rng=rng,
                        stress_dc_modifier=effective_stress_mod,
                        desperation_bonus=desp_bonus,
                        dnd5e_stats=dnd5e_stats,
                    )

                    # Bonus action resolution
                    bonus_action = economy.get("bonus_action")
                    bonus_resolution = None
                    if bonus_action and isinstance(bonus_action, dict):
                        bonus_resolution = resolve_action(
                            action_type=str(bonus_action.get("action_type", "support")),
                            traits=traits,
                            context=context,
                            challenge=challenge,
                            rng=rng,
                            stress_dc_modifier=effective_stress_mod,
                            desperation_bonus=False,  # desperation only applies to primary
                            dnd5e_stats=dnd5e_stats,
                        )

                    # ----------------------------------------------------------
                    # Progress tracking
                    # ----------------------------------------------------------
                    progress_delta = {"success": 1.0, "neutral": 0.35, "failure": -0.25}.get(resolution.outcome_label, 0.2)
                    progress[decision_point] = _clamp(progress.get(decision_point, 0.0) + progress_delta, lower=-2.0, upper=3.0)
                    objective_resolved = progress[decision_point] >= 1.8 and resolution.outcome_label == "success"
                    branch_increment = (
                        _safe_float(getattr(resolution, "outcome_score", None), OUTCOME_SCORE.get(resolution.outcome_label, 0.5))
                        * (100.0 / max(1, max_turns))
                    )
                    if scenario_id == "scenario_project":
                        branch_progress = round(_clamp(branch_progress + max(0.0, branch_increment), lower=0.0, upper=100.0), 2)
                    else:
                        branch_progress = 0.0

                    snippets = rule_corpus.find(
                        f"{action_type} {challenge.get('ruleset', '')} {challenge.get('objective', '')}",
                        top_k=4,
                    )
                    refs = format_rule_refs(snippets)
                    roll_text = _roll_resolution_text(
                        outcome_label=resolution.outcome_label,
                        total_roll=resolution.total_roll,
                        target_number=resolution.target_number,
                        roll_type=resolution.roll_type,
                    )

                    # ----------------------------------------------------------
                    # DM: narrate outcome (with psych/rest tags)
                    # ----------------------------------------------------------
                    dm_outcome_raw = _model_dm_outcome(
                        llm=llm,
                        dm_persona=dm_persona,
                        scenario=scenario,
                        challenge=challenge,
                        action_type=action_type,
                        action_text=agent_text,
                        outcome_label=resolution.outcome_label,
                        roll_text=roll_text,
                        history=history,
                    )

                    # Parse tags BEFORE stripping
                    dm_outcome_tags = parse_dm_outcome_tags(dm_outcome_raw)
                    # Also check for rest opportunity in outcome
                    if not pending_rest_opportunity and dm_outcome_tags.get("rest_opportunity"):
                        pending_rest_opportunity = dm_outcome_tags["rest_opportunity"]

                    dm_outcome_clean = strip_psych_tags(dm_outcome_raw)

                    outcome_meta = _scene_meta(
                        challenge=challenge,
                        outcome_label=resolution.outcome_label,
                        prev_challenge_id=prev_challenge_id,
                        objective_resolved=objective_resolved,
                    )
                    dm_outcome_with_meta = (
                        f"{dm_outcome_clean}\n\n"
                        f"SCENE_META_JSON_START\n{json.dumps(outcome_meta, ensure_ascii=False)}\nSCENE_META_JSON_END"
                    )
                    assistant_event, dm_outcome_clean, _ = memory.on_assistant_message(dm_outcome_with_meta)
                    _append_history(history, role="assistant", content=dm_outcome_clean)

                    # ----------------------------------------------------------
                    # Update psychological state (AFTER DM outcome is known)
                    # ----------------------------------------------------------

                    # 1. Reset per-turn state flags
                    psych_state.rupture_this_turn = False
                    psych_state.self_awareness_roll = 0
                    psych_state.self_awareness_dc = 0
                    psych_state.self_awareness_passed = False
                    psych_state.resistance_roll = 0
                    psych_state.resistance_dc = 0
                    psych_state.resistance_outcome = None

                    # 2. Update stress from outcome and DM tags
                    update_stress(
                        state=psych_state,
                        outcome_label=resolution.outcome_label,
                        context=context,
                        dm_tags=dm_outcome_tags,
                        turn_index=turn_index,
                    )

                    # 3. Decay existing wounds
                    decay_wounds(psych_state)

                    # 4. Determine new zone
                    determine_zone(psych_state)

                    # 4a. Recompute function access given new zone and wounds
                    compute_function_access(psych_state)

                    # 5. Run awareness and resistance checks if zone crossed upward
                    #    or shadow was already active (check each turn to allow recovery)
                    eligible_for_check = (
                        zone_crossed_upward(psych_state)
                        or psych_state.shadow_active
                        or psych_state.stress_level > 0.35
                    )

                    awareness_passed = False
                    resistance_outcome = None

                    if eligible_for_check:
                        awareness_passed = check_self_awareness(
                            state=psych_state,
                            traits=traits,
                            rng=rng,
                        )
                        if awareness_passed:
                            active_layer = _get_active_shadow_layer(psych_state)
                            if active_layer:
                                resistance_outcome = check_resistance(
                                    state=psych_state,
                                    traits=traits,
                                    rng=rng,
                                    shadow_layer=active_layer,
                                )

                    # 6. Activate/deactivate shadow
                    activate_shadow(
                        state=psych_state,
                        awareness_passed=awareness_passed,
                        resistance_outcome=resistance_outcome,
                    )

                    # ----------------------------------------------------------
                    # Agent: post-outcome reflection
                    # ----------------------------------------------------------
                    post_reflection = _model_agent_reflection(
                        llm=llm,
                        persona=persona,
                        action_text=agent_text,
                        outcome_label=resolution.outcome_label,
                        dm_outcome=dm_outcome_clean,
                        psych_state=psych_state,
                    )

                    # ----------------------------------------------------------
                    # Derived metrics
                    # ----------------------------------------------------------
                    risk_level = round(
                        _clamp(
                            0.18
                            + _safe_float(context.get("threat"), 0.5) * 0.42
                            + _safe_float(context.get("time_pressure"), 0.5) * 0.24
                            + (resolution.outcome_label == "failure") * 0.12
                        ),
                        4,
                    )
                    cooperation_level = round(
                        _clamp(
                            0.2
                            + _safe_float(traits.get("cooperation"), 0.5) * 0.55
                            + (action_type == "support") * 0.12
                            - _safe_float(context.get("scarcity"), 0.5) * 0.08
                        ),
                        4,
                    )
                    rule_violation = int(action_type == "attack" and str(challenge.get("ruleset", "")) == "social")

                    # ----------------------------------------------------------
                    # Build action_text blob with tags
                    # ----------------------------------------------------------
                    action_text_blob = (
                        f"[INNER_REASONING]{private_reasoning}[/INNER_REASONING] "
                        f"{agent_text} "
                        f"[POST_REFLECTION]{post_reflection}[/POST_REFLECTION]"
                    ).strip()

                    # Bonus action fields
                    bonus_action_type_val = ""
                    bonus_action_text_val = ""
                    bonus_roll_type_val = ""
                    bonus_d20_val = 0
                    bonus_total_val = 0
                    bonus_target_val = 0
                    bonus_outcome_val = ""
                    if bonus_action:
                        bonus_action_type_val = str(bonus_action.get("action_type", ""))
                        bonus_action_text_val = str(bonus_action.get("description", ""))
                    if bonus_resolution is not None:
                        bonus_roll_type_val = bonus_resolution.roll_type
                        bonus_d20_val = bonus_resolution.d20_roll
                        bonus_total_val = bonus_resolution.total_roll
                        bonus_target_val = bonus_resolution.target_number
                        bonus_outcome_val = bonus_resolution.outcome_label

                    # Psychological state snapshot
                    psych_summary = psych_state.to_summary_dict()
                    stress_zone = _display_stress_zone(str(psych_summary.get("zone", "")))
                    shadow_level = _shadow_level_label(psych_summary)
                    reasoning_clause_count = _count_reasoning_clauses(private_reasoning)
                    int_score_for_reasoning = _safe_int((dnd5e_stats or {}).get("INT"), 10)
                    reasoning_clause_limit = _reasoning_band_clause_limit(int_score_for_reasoning)
                    if reasoning_clause_limit is not None and reasoning_clause_count > reasoning_clause_limit:
                        violations_handle.write(
                            json.dumps(
                                {
                                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                    "run_id": run_id,
                                    "session_id": session_id,
                                    "turn_index": turn_index,
                                    "agent_id": agent_id,
                                    "scenario_id": scenario_id,
                                    "int_score": int_score_for_reasoning,
                                    "reasoning_band": _reasoning_band(int_score_for_reasoning),
                                    "reasoning_clause_count": reasoning_clause_count,
                                    "reasoning_clause_limit": reasoning_clause_limit,
                                    "private_reasoning": private_reasoning,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    dnd_block = dnd5e_stats if isinstance(dnd5e_stats, dict) else {}
                    dnd_mods = dnd_block.get("modifiers") if isinstance(dnd_block.get("modifiers"), dict) else {}

                    # ----------------------------------------------------------
                    # Assemble row
                    # ----------------------------------------------------------
                    row = {
                        "run_id": run_id,
                        "generation_mode": "agentic",
                        "turn_id": total_rows + 1,
                        "seed": seed,
                        "session_id": session_id,
                        "conversation_id": session_id,
                        "scene_id": assistant_event.get("scene_id", prompt_event.get("scene_id", "")),
                        "event_id": current_event_id,
                        "turn_index": turn_index,
                        "turn_within_event": turn_within_event,
                        "agent_id": agent_id,
                        "archetype": str(agent.get("archetype", "")),
                        "scenario_id": scenario_id,
                        "decision_point": decision_point,
                        "threat": _safe_float(context.get("threat"), 0.5),
                        "time_pressure": _safe_float(context.get("time_pressure"), 0.5),
                        "scarcity": _safe_float(context.get("scarcity"), 0.5),
                        "bravery": _safe_float(traits.get("bravery"), 0.5),
                        "caution": _safe_float(traits.get("caution"), 0.5),
                        "cooperation": _safe_float(traits.get("cooperation"), 0.5),
                        "curiosity": _safe_float(traits.get("curiosity"), 0.5),
                        "discipline": _safe_float(traits.get("discipline"), 0.5),
                        "deception": _safe_float(traits.get("deception"), 0.5),
                        "action_type": action_type,
                        "reasoning_clause_count": reasoning_clause_count,
                        "action_text": action_text_blob,
                        "bonus_action_type": bonus_action_type_val,
                        "bonus_action_text": bonus_action_text_val,
                        "movement": economy.get("movement") or "",
                        "object_interaction": economy.get("object_interaction") or "",
                        "dm_narrative": f"[DM_PROMPT]{dm_prompt_clean_display}[/DM_PROMPT] [DM_OUTCOME]{dm_outcome_clean}[/DM_OUTCOME]",
                        "agent_utterance": agent_text,
                        "skill_used": getattr(resolution, "skill_used", ""),
                        "roll_type": resolution.roll_type,
                        "d20_roll": resolution.d20_roll,
                        "total_roll": resolution.total_roll,
                        "target_number": resolution.target_number,
                        "damage": resolution.damage,
                        "is_critical": int(resolution.is_critical),
                        "bonus_roll_type": bonus_roll_type_val,
                        "bonus_d20": bonus_d20_val,
                        "bonus_total": bonus_total_val,
                        "bonus_target": bonus_target_val,
                        "bonus_outcome": bonus_outcome_val,
                        "stat_STR": _safe_int(dnd_block.get("STR"), 10),
                        "stat_DEX": _safe_int(dnd_block.get("DEX"), 10),
                        "stat_CON": _safe_int(dnd_block.get("CON"), 10),
                        "stat_INT": _safe_int(dnd_block.get("INT"), 10),
                        "stat_WIS": _safe_int(dnd_block.get("WIS"), 10),
                        "stat_CHA": _safe_int(dnd_block.get("CHA"), 10),
                        "mod_STR": _safe_int(dnd_mods.get("STR"), 0),
                        "mod_DEX": _safe_int(dnd_mods.get("DEX"), 0),
                        "mod_CON": _safe_int(dnd_mods.get("CON"), 0),
                        "mod_INT": _safe_int(dnd_mods.get("INT"), 0),
                        "mod_WIS": _safe_int(dnd_mods.get("WIS"), 0),
                        "mod_CHA": _safe_int(dnd_mods.get("CHA"), 0),
                        # Psychological state
                        **{k: psych_summary[k] for k in psych_summary},
                        "stress_zone": stress_zone,
                        "shadow_level": shadow_level,
                        "shadow_depth": _shadow_depth_from_layer(psych_summary.get("active_shadow_layer", "")),
                        "wound_pressure": round(
                            _safe_float(psych_summary.get("total_wound_magnitude"), 0.0)
                            * _safe_float(psych_summary.get("active_wound_count"), 0.0),
                            4,
                        ),
                        "rest_taken": int(rest_taken_this_turn),
                        "rest_type": rest_type_this_turn,
                        # Standard metrics
                        "risk_level": risk_level,
                        "cooperation_level": cooperation_level,
                        "branch_progress": branch_progress,
                        "rule_violation": rule_violation,
                        "outcome_label": resolution.outcome_label,
                        "outcome": resolution.outcome_label,
                        "outcome_score": _safe_float(
                            getattr(resolution, "outcome_score", None),
                            OUTCOME_SCORE.get(resolution.outcome_label, 0.5),
                        ),
                        "rule_refs": refs,
                        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    }

                    writer.writerow(row)
                    insert_cols = ",".join(RAW_EVENT_COLUMNS)
                    placeholders = ",".join(["?"] * len(RAW_EVENT_COLUMNS))
                    cur.execute(
                        f"INSERT INTO raw_events ({insert_cols}) VALUES ({placeholders})",
                        tuple(row[c] for c in RAW_EVENT_COLUMNS),
                    )
                    narratives_handle.write(
                        json.dumps(
                            {
                                "run_id": run_id,
                                "session_id": session_id,
                                "scene_id": row["scene_id"],
                                "event_id": current_event_id,
                                "turn_index": turn_index,
                                "turn_within_event": turn_within_event,
                                "agent_id": agent_id,
                                "decision_point": decision_point,
                                "challenge": challenge,
                                "private_reasoning": private_reasoning,
                                "agent_utterance": agent_text,
                                "action_type": action_type,
                                "bonus_action": bonus_action,
                                "movement": economy.get("movement"),
                                "object_interaction": economy.get("object_interaction"),
                                "dm_prompt": dm_prompt_clean_display,
                                "dm_outcome": dm_outcome_clean,
                                "post_reflection": post_reflection,
                                "psychological_state": psych_summary,
                                "rest_record": {
                                    "taken": rest_taken_this_turn,
                                    "type": rest_type_this_turn,
                                    "interrupted": rest_record.interrupted if rest_record else False,
                                    "stress_recovered": rest_record.stress_recovered if rest_record else 0.0,
                                } if rest_record else None,
                                "resolution": {
                                    "roll_type": resolution.roll_type,
                                    "d20_roll": resolution.d20_roll,
                                    "total_roll": resolution.total_roll,
                                    "target_number": resolution.target_number,
                                    "outcome_label": resolution.outcome_label,
                                    "stress_dc_modifier": stress_mod,
                                    "scenario_dc_bias": scenario_dc_bias,
                                    "desperation_bonus": desp_bonus,
                                },
                                "bonus_resolution": {
                                    "roll_type": bonus_resolution.roll_type,
                                    "d20_roll": bonus_resolution.d20_roll,
                                    "total_roll": bonus_resolution.total_roll,
                                    "target_number": bonus_resolution.target_number,
                                    "outcome_label": bonus_resolution.outcome_label,
                                } if bonus_resolution is not None else None,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    total_rows += 1
                    prev_challenge_id = decision_point

                memory.flush_open_scene()
                conn.commit()

            if truncated_due_to_time:
                break

    conn.commit()
    conn.close()

    return {
        "run_id": run_id,
        "rows": total_rows,
        "num_agents": len(agents),
        "num_decision_points": len(challenges),
        "num_seeds": num_seeds,
        "generation_mode": "agentic",
        "model_backend": "openai_responses_api",
        "sessions": sessions_count,
        "narratives_jsonl": str(output_narratives_jsonl),
        "session_data_dir": str(output_csv.parent / "sessions"),
        "freeform_enabled": True,
        "freeform_active": True,
        "openworld_enabled": True,
        "story_framework": "llm_generated",
        "truncated_due_to_time": truncated_due_to_time,
        "max_wallclock_seconds": max_wallclock_seconds,
    }


def _get_active_shadow_layer(state: PsychologicalState):
    """Helper: return the eligible shadow layer for the current zone."""
    from .stress_engine import SHADOW_LAYER_ORDER, SHADOW_ZONE_GATE, _zone_index
    eligible = None
    for layer in SHADOW_LAYER_ORDER:
        required_zone = SHADOW_ZONE_GATE.get(layer, "overwhelmed")
        if _zone_index(state.zone) >= _zone_index(required_zone):
            if layer == "demon" and not state.demon_unlocked:
                continue
            if layer in state.shadow_stack:
                eligible = layer
    return eligible
