"""
personality_engine.py — Core engine for personality-driven agent behavior.

Manages the multi-layer personality system:
  Layer 0: Core Type       — Immutable MBTI base (the 'true self')
  Layer 1: Adaptive Mask   — Social/environmental persona adjustments
  Layer 2: Emotional State  — Temporary emotional shifts
  Layer 3: Narrative Arc   — Story-driven growth and change
  Layer 4: Deviation       — Active deviations from core personality

The final behavioral profile is a composite of all layers.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Optional
from copy import deepcopy

_MODULE_DIR = os.path.dirname(__file__)
_PROJECT_ROOT = os.path.abspath(os.path.join(_MODULE_DIR, "..", ".."))
_CONFIG_DIR = os.path.join(_PROJECT_ROOT, "configs")
_LEGACY_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def load_json(filename: str) -> dict:
    primary = os.path.join(_CONFIG_DIR, filename)
    fallback = os.path.join(_LEGACY_DATA_DIR, filename)
    path = primary if os.path.exists(primary) else fallback
    with open(path, 'r', encoding="utf-8") as f:
        return json.load(f)


# ── Data Loaders ──────────────────────────────────────────────────────────

_PERSONALITIES = None
_CONTEXTUAL_FACTORS = None
_DEVIATION_FRAMEWORK = None
_AGENT_SCORING = None


def get_personalities() -> dict:
    global _PERSONALITIES
    if _PERSONALITIES is None:
        _PERSONALITIES = load_json('personalities.json')
    return _PERSONALITIES


def get_contextual_factors() -> dict:
    global _CONTEXTUAL_FACTORS
    if _CONTEXTUAL_FACTORS is None:
        _CONTEXTUAL_FACTORS = load_json('contextual_factors.json')
    return _CONTEXTUAL_FACTORS


def get_deviation_framework() -> dict:
    global _DEVIATION_FRAMEWORK
    if _DEVIATION_FRAMEWORK is None:
        _DEVIATION_FRAMEWORK = load_json('deviation_framework.json')
    return _DEVIATION_FRAMEWORK


def get_agent_scoring() -> dict:
    global _AGENT_SCORING
    if _AGENT_SCORING is None:
        _AGENT_SCORING = load_json('agent_scoring.json')
    return _AGENT_SCORING


# ── Data Classes ──────────────────────────────────────────────────────────

@dataclass
class PersonalityLayer:
    """A single layer in the personality stack."""
    name: str
    traits_modifier: dict = field(default_factory=dict)
    values_modifier: dict = field(default_factory=dict)
    communication_modifier: dict = field(default_factory=dict)
    decision_modifier: dict = field(default_factory=dict)
    magnitude: float = 0.0  # 0-1, how strongly this layer affects output
    active: bool = True
    source: str = ""  # What triggered this layer


@dataclass
class ActiveDeviation:
    """Tracks an active deviation from core personality."""
    trigger_id: str
    category: str
    direction: str
    magnitude: float
    max_magnitude: float
    affects: list
    duration_type: str
    recovery_speed: float
    source_context: str
    active: bool = True


@dataclass
class ContextSnapshot:
    """A snapshot of all contextual factors at a given checkpoint."""
    checkpoint_id: str
    timestamp: str
    narrative_position: str

    # Environmental
    physical_setting: str = "familiar_safe"
    temporal_pressure: str = "none"
    resource_scarcity: str = "adequate"

    # Social
    group_dynamics: str = "alone"
    power_differential: str = "equal"
    relationship_stakes: str = "none"
    social_norms_strength: str = "moderate"

    # Internal
    stress_level: float = 0.2
    emotional_state: str = "neutral"
    physical_state: str = "healthy_rested"
    cognitive_load: str = "minimal"

    # Narrative
    story_arc_position: str = "exposition"
    character_growth_stage: str = "pre_awareness"
    stakes: str = "trivial"


@dataclass
class AgentPersonalityState:
    """Complete personality state of an agent at any point in a story."""
    agent_id: str
    agent_name: str

    # Layer 0: Core type (immutable)
    core_type_code: str = ""
    core_type_data: dict = field(default_factory=dict)

    # Layers 1-4 (mutable)
    layers: list = field(default_factory=list)  # List[PersonalityLayer]

    # Active deviations
    active_deviations: list = field(default_factory=list)  # List[ActiveDeviation]

    # Context history
    context_snapshots: list = field(default_factory=list)  # List[ContextSnapshot]

    # Computed state
    effective_profile: dict = field(default_factory=dict)
    total_deviation_magnitude: float = 0.0
    custom_instructions: str = ""

    def to_dict(self) -> dict:
        """Serialize full state for storage / inspection."""
        return {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "core_type_code": self.core_type_code,
            "layers": [
                {
                    "name": l.name,
                    "magnitude": l.magnitude,
                    "active": l.active,
                    "source": l.source,
                    "traits_modifier": l.traits_modifier,
                    "communication_modifier": l.communication_modifier,
                    "decision_modifier": l.decision_modifier,
                }
                for l in self.layers
            ],
            "active_deviations": [
                {
                    "trigger_id": d.trigger_id,
                    "category": d.category,
                    "magnitude": d.magnitude,
                    "direction": d.direction,
                    "active": d.active,
                    "source_context": d.source_context,
                }
                for d in self.active_deviations
            ],
            "context_snapshots": [
                {
                    "checkpoint_id": s.checkpoint_id,
                    "stress_level": s.stress_level,
                    "emotional_state": s.emotional_state,
                    "story_arc_position": s.story_arc_position,
                    "stakes": s.stakes,
                }
                for s in self.context_snapshots
            ],
            "total_deviation_magnitude": self.total_deviation_magnitude,
            "effective_profile_summary": self._profile_summary(),
            "custom_instructions": self.custom_instructions,
        }

    def _profile_summary(self) -> dict:
        """Quick summary of current effective profile."""
        ep = self.effective_profile
        if not ep:
            return {}
        return {
            "communication_tone": ep.get("communication_style", {}).get("tone", ""),
            "risk_tolerance": ep.get("decision_making", {}).get("risk_tolerance", 0),
            "active_shadow_traits": ep.get("active_shadow_traits", []),
            "dominant_layer": ep.get("dominant_layer", "core"),
        }


# ── Personality Engine ────────────────────────────────────────────────────

class PersonalityEngine:
    """
    Core engine that manages agent personality state through
    the full pipeline: assignment → context evaluation → deviation
    calculation → profile composition → custom instruction generation.
    """

    def __init__(self):
        self.personalities = get_personalities()
        self.contextual_factors = get_contextual_factors()
        self.deviation_framework = get_deviation_framework()
        self.agent_scoring = get_agent_scoring()

    def get_type_data(self, type_code: str) -> dict:
        """Get full personality data for a type code."""
        return self.personalities["types"].get(type_code, {})

    def get_all_type_codes(self) -> list:
        """Get all 16 type codes."""
        return list(self.personalities["types"].keys())

    # ── Context Evaluation ────────────────────────────────────────────

    def evaluate_context(self, snapshot: ContextSnapshot) -> dict:
        """
        Evaluate a context snapshot and compute derived pressure values.
        Returns a dict of computed modifiers.
        """
        cf = self.contextual_factors

        # Resolve environmental factors
        env = cf["environmental_factors"]
        setting = env["physical_setting"]["options"].get(snapshot.physical_setting, {})
        temporal = env["temporal_pressure"]["options"].get(snapshot.temporal_pressure, {})
        resources = env["resource_scarcity"]["options"].get(snapshot.resource_scarcity, {})

        # Resolve social factors
        soc = cf["social_factors"]
        group = soc["group_dynamics"]["options"].get(snapshot.group_dynamics, {})
        power = soc["power_differential"]["options"].get(snapshot.power_differential, {})
        rel = soc["relationship_stakes"]["options"].get(snapshot.relationship_stakes, {})
        norms = soc["social_norms_strength"]["options"].get(snapshot.social_norms_strength, {})

        # Resolve internal factors
        internal = cf["internal_state_factors"]
        emotional = internal["emotional_state"]["options"].get(snapshot.emotional_state, {})
        physical = internal["physical_state"]["options"].get(snapshot.physical_state, {})
        cognitive = internal["cognitive_load"]["options"].get(snapshot.cognitive_load, {})

        # Compute stress threshold for grip risk
        stress_thresholds = internal["stress_level"]["thresholds"]
        grip_risk = 0.0
        for level_name, level_data in stress_thresholds.items():
            if snapshot.stress_level <= level_data["max"]:
                grip_risk = level_data["grip_risk"]
                break

        # Resolve narrative factors
        narr = cf["narrative_factors"]
        arc = narr["story_arc_position"]["options"].get(snapshot.story_arc_position, {})
        growth = narr["character_growth_stage"]["options"].get(snapshot.character_growth_stage, {})
        stakes = narr["stakes"]["options"].get(snapshot.stakes, {})

        # Compute aggregate pressures
        total_stress = min(1.0, max(0.0,
            snapshot.stress_level
            + setting.get("stress_modifier", 0)
            + temporal.get("stress_modifier", 0)
            + resources.get("stress_modifier", 0)
            + physical.get("stress_modifier", 0)
        ))

        conformity_pressure = min(1.0, max(0.0,
            group.get("conformity_pressure", 0)
            * norms.get("conformity_multiplier", 0.5)
        ))

        social_masking = group.get("social_masking", 0)
        adaptation_pressure = setting.get("adaptation_pressure", 0)
        emotional_deviation = emotional.get("deviation_modifier", 0)
        impulsivity = max(
            temporal.get("impulsivity_boost", 0),
            emotional.get("impulsivity_modifier", 0),
        )
        self_awareness_reduction = cognitive.get("self_awareness_reduction", 0)
        habitual_behavior_boost = cognitive.get("habitual_behavior_boost", 0)
        change_pressure = arc.get("change_pressure", 0)
        intensity_multiplier = stakes.get("intensity_multiplier", 0)
        emotional_weight = rel.get("emotional_weight", 0)
        people_pleasing_pressure = rel.get("people_pleasing_pressure", 0)
        authenticity_freedom = power.get("authenticity_freedom", 0.5)
        survival_mode = resources.get("survival_mode", 0)
        deviation_openness = growth.get("deviation_openness", 0)

        return {
            "total_stress": round(total_stress, 3),
            "grip_risk": round(grip_risk, 3),
            "conformity_pressure": round(conformity_pressure, 3),
            "social_masking": round(social_masking, 3),
            "adaptation_pressure": round(adaptation_pressure, 3),
            "emotional_deviation": round(emotional_deviation, 3),
            "impulsivity": round(impulsivity, 3),
            "self_awareness_reduction": round(self_awareness_reduction, 3),
            "habitual_behavior_boost": round(habitual_behavior_boost, 3),
            "change_pressure": round(change_pressure, 3),
            "intensity_multiplier": round(intensity_multiplier, 3),
            "emotional_weight": round(emotional_weight, 3),
            "people_pleasing_pressure": round(people_pleasing_pressure, 3),
            "authenticity_freedom": round(authenticity_freedom, 3),
            "survival_mode": round(survival_mode, 3),
            "deviation_openness": round(deviation_openness, 3),
        }

    # ── Deviation Calculation ─────────────────────────────────────────

    def calculate_deviations(
        self,
        type_code: str,
        context_eval: dict,
        snapshot: ContextSnapshot,
    ) -> list:
        """
        Given a personality type and evaluated context, determine which
        deviation triggers are active and compute their magnitudes.
        Returns a list of ActiveDeviation objects.
        """
        type_data = self.get_type_data(type_code)
        susceptibility = type_data.get("deviation_susceptibility", {})
        df = self.deviation_framework["deviation_categories"]
        active = []

        # ── Social Pressure & Adaptation ──
        spa = df["social_pressure_and_adaptation"]["triggers"]

        # Fear of rejection
        fof = spa["fear_of_rejection"]
        soc_susc = susceptibility.get("social_pressure", 0)
        if (context_eval["emotional_weight"] >= 0.3
            and soc_susc >= 0.3
            and context_eval["conformity_pressure"] >= 0.3):
            mag = min(
                fof["behavioral_shift"]["max_magnitude"],
                soc_susc * context_eval["conformity_pressure"] * context_eval["emotional_weight"]
            )
            if mag > 0.05:
                active.append(ActiveDeviation(
                    trigger_id="fear_of_rejection",
                    category="SPA",
                    direction="toward_social_norm",
                    magnitude=round(mag, 3),
                    max_magnitude=fof["behavioral_shift"]["max_magnitude"],
                    affects=fof["behavioral_shift"]["affects"],
                    duration_type="situation_bound",
                    recovery_speed=fof["recovery_speed"],
                    source_context=f"social_pressure={soc_susc:.2f}, conformity={context_eval['conformity_pressure']:.2f}",
                ))

        # People pleasing
        pp = spa["people_pleasing"]
        if (context_eval["emotional_weight"] >= 0.4
            and context_eval["people_pleasing_pressure"] >= 0.3
            and soc_susc >= 0.4):
            mag = min(
                pp["behavioral_shift"]["max_magnitude"],
                soc_susc * context_eval["emotional_weight"] * context_eval["people_pleasing_pressure"]
            )
            if mag > 0.05:
                active.append(ActiveDeviation(
                    trigger_id="people_pleasing",
                    category="SPA",
                    direction="toward_others_preference",
                    magnitude=round(mag, 3),
                    max_magnitude=pp["behavioral_shift"]["max_magnitude"],
                    affects=pp["behavioral_shift"]["affects"],
                    duration_type="relationship_bound",
                    recovery_speed=pp["recovery_speed"],
                    source_context=f"emotional_weight={context_eval['emotional_weight']:.2f}",
                ))

        # Environmental mirroring
        em = spa["environmental_mirroring"]
        sit_adapt = susceptibility.get("situational_adaptation", 0)
        if (context_eval["conformity_pressure"] >= 0.4
            and context_eval["self_awareness_reduction"] >= 0.1):
            self_aware_remain = 1.0 - context_eval["self_awareness_reduction"]
            norm_mult = context_eval["conformity_pressure"]
            mag = min(
                em["behavioral_shift"]["max_magnitude"],
                sit_adapt * norm_mult * (1 - self_aware_remain)
            )
            if mag > 0.05:
                active.append(ActiveDeviation(
                    trigger_id="environmental_mirroring",
                    category="SPA",
                    direction="toward_environmental_norm",
                    magnitude=round(mag, 3),
                    max_magnitude=em["behavioral_shift"]["max_magnitude"],
                    affects=em["behavioral_shift"]["affects"],
                    duration_type="environment_bound",
                    recovery_speed=em["recovery_speed"],
                    source_context=f"adaptation={sit_adapt:.2f}, mirroring_pressure={norm_mult:.2f}",
                ))

        # ── Psychological & Internal Drivers ──
        pid = df["psychological_and_internal_drivers"]["triggers"]

        # Defense mechanism (grip)
        dm = pid["defense_mechanism"]
        stress_dev_mag = susceptibility.get("stress_deviation_magnitude", 0)
        if (context_eval["total_stress"] >= 0.5
            and context_eval["grip_risk"] >= 0.1):
            mag = min(
                dm["behavioral_shift"]["max_magnitude"],
                context_eval["total_stress"] * context_eval["grip_risk"] * stress_dev_mag
            )
            if mag > 0.05:
                active.append(ActiveDeviation(
                    trigger_id="defense_mechanism_grip",
                    category="PID",
                    direction="toward_inferior_function",
                    magnitude=round(mag, 3),
                    max_magnitude=dm["behavioral_shift"]["max_magnitude"],
                    affects=dm["behavioral_shift"]["affects"],
                    duration_type="threat_bound",
                    recovery_speed=dm["recovery_speed"],
                    source_context=f"stress={context_eval['total_stress']:.2f}, grip_risk={context_eval['grip_risk']:.2f}",
                ))

        # Self-awareness failure
        saf = pid["self_awareness_failure"]
        if (context_eval["self_awareness_reduction"] >= 0.4
            and context_eval["total_stress"] >= 0.6):
            mag = min(
                saf["behavioral_shift"]["max_magnitude"],
                context_eval["self_awareness_reduction"] * context_eval["total_stress"] * context_eval["habitual_behavior_boost"]
            )
            if mag > 0.05:
                active.append(ActiveDeviation(
                    trigger_id="self_awareness_failure",
                    category="PID",
                    direction="toward_habitual_shadow_traits",
                    magnitude=round(mag, 3),
                    max_magnitude=saf["behavioral_shift"]["max_magnitude"],
                    affects=saf["behavioral_shift"]["affects"],
                    duration_type="overload_bound",
                    recovery_speed=saf["recovery_speed"],
                    source_context=f"awareness_loss={context_eval['self_awareness_reduction']:.2f}",
                ))

        # Emotional regulation failure
        erf = pid["emotional_regulation_failure"]
        emo_override = susceptibility.get("emotional_override", 0)
        emotional_states_trigger = {"angry", "jealous", "ashamed", "desperate", "grieving"}
        if (snapshot.emotional_state in emotional_states_trigger
            and emo_override >= 0.3):
            mag = min(
                erf["behavioral_shift"]["max_magnitude"],
                emo_override * context_eval["emotional_deviation"] * max(context_eval["impulsivity"], 0.1)
            )
            if mag > 0.05:
                active.append(ActiveDeviation(
                    trigger_id="emotional_regulation_failure",
                    category="PID",
                    direction="toward_emotion_driven_behavior",
                    magnitude=round(mag, 3),
                    max_magnitude=erf["behavioral_shift"]["max_magnitude"],
                    affects=erf["behavioral_shift"]["affects"],
                    duration_type="emotion_bound",
                    recovery_speed=erf["recovery_speed"],
                    source_context=f"emotion={snapshot.emotional_state}, override={emo_override:.2f}",
                ))

        # ── Situational & Goal-Oriented ──
        sgo = df["situational_and_goal_oriented"]["triggers"]

        # Situationist override
        so = sgo["situationist_override"]
        rigidity = susceptibility.get("overall_rigidity", 0.5)
        if (context_eval["intensity_multiplier"] >= 0.6
            and context_eval["change_pressure"] >= 0.5
            and context_eval["adaptation_pressure"] >= 0.5):
            mag = min(
                so["behavioral_shift"]["max_magnitude"],
                context_eval["intensity_multiplier"] * context_eval["change_pressure"] * (1 - rigidity)
            )
            if mag > 0.05:
                active.append(ActiveDeviation(
                    trigger_id="situationist_override",
                    category="SGO",
                    direction="toward_situational_demand",
                    magnitude=round(mag, 3),
                    max_magnitude=so["behavioral_shift"]["max_magnitude"],
                    affects=so["behavioral_shift"]["affects"],
                    duration_type="situation_bound",
                    recovery_speed=so["recovery_speed"],
                    source_context=f"intensity={context_eval['intensity_multiplier']:.2f}, rigidity={rigidity:.2f}",
                ))

        # Apply compound deviation rules
        active = self._apply_compound_rules(active, context_eval)

        return active

    def _apply_compound_rules(self, deviations: list, context_eval: dict) -> list:
        """Apply stacking, conflict, and saturation rules."""
        rules = self.deviation_framework["compound_deviation_rules"]

        # Group by direction
        by_direction = {}
        for d in deviations:
            by_direction.setdefault(d.direction, []).append(d)

        # Check for conflicting directions
        directions = list(by_direction.keys())
        conflict_pairs = 0
        for i in range(len(directions)):
            for j in range(i + 1, len(directions)):
                if directions[i] != directions[j]:
                    conflict_pairs += 1

        # Increase stress from conflicts
        if conflict_pairs > 0:
            stress_increase = conflict_pairs * 0.15
            context_eval["total_stress"] = min(1.0, context_eval["total_stress"] + stress_increase)

        # Saturation cap
        total_mag = sum(d.magnitude for d in deviations)
        if total_mag > 0.95:
            scale = 0.95 / total_mag
            for d in deviations:
                d.magnitude = round(d.magnitude * scale, 3)

        return deviations

    # ── Profile Composition ───────────────────────────────────────────

    def compose_effective_profile(self, state: AgentPersonalityState) -> dict:
        """
        Compose the effective behavioral profile from all layers.
        Starts with core type and applies layers in order.
        """
        core = deepcopy(state.core_type_data)
        profile = {
            "type_code": state.core_type_code,
            "type_name": core.get("name", ""),
            "communication_style": deepcopy(core.get("communication_style", {})),
            "decision_making": deepcopy(core.get("decision_making", {})),
            "core_traits": deepcopy(core.get("core_traits", {})),
            "values": list(core.get("values", [])),
            "narrative_voice": deepcopy(core.get("narrative_voice", {})),
            "active_shadow_traits": [],
            "dominant_layer": "core",
            "deviation_summary": [],
        }

        # Track the strongest deviation to determine dominant layer
        max_dev_magnitude = 0.0
        dominant_source = "core"

        # Apply active deviations
        for dev in state.active_deviations:
            if not dev.active:
                continue

            profile["deviation_summary"].append({
                "trigger": dev.trigger_id,
                "magnitude": dev.magnitude,
                "direction": dev.direction,
            })

            if dev.magnitude > max_dev_magnitude:
                max_dev_magnitude = dev.magnitude
                dominant_source = dev.trigger_id

            # Apply grip behavior if defense mechanism is strong
            if dev.trigger_id == "defense_mechanism_grip" and dev.magnitude > 0.3:
                grip = core.get("stress_behavior", {}).get("grip_response", "")
                profile["grip_active"] = True
                profile["grip_description"] = grip
                profile["active_shadow_traits"] = list(core.get("core_traits", {}).get("shadow", []))

                # Shift communication toward stress mode
                profile["communication_style"]["tone"] = "strained, uncharacteristic"
                profile["communication_style"]["conflict_approach"] = "reactive, inferior-function driven"

            # Apply shadow traits if self-awareness failure
            if dev.trigger_id == "self_awareness_failure" and dev.magnitude > 0.2:
                profile["active_shadow_traits"] = list(core.get("core_traits", {}).get("shadow", []))

            # Modify risk tolerance based on impulsivity deviations
            if "risk_tolerance" in (dev.affects or []) or "decision_making" in (dev.affects or []):
                base_risk = profile["decision_making"].get("risk_tolerance", 0.5)
                if dev.direction == "toward_emotion_driven_behavior":
                    profile["decision_making"]["risk_tolerance"] = min(1.0, base_risk + dev.magnitude * 0.3)
                elif dev.direction == "toward_social_norm":
                    profile["decision_making"]["risk_tolerance"] = max(0.0, base_risk - dev.magnitude * 0.2)

        # Set dominant layer
        if max_dev_magnitude > 0.3:
            profile["dominant_layer"] = dominant_source
        elif max_dev_magnitude > 0.1:
            profile["dominant_layer"] = f"core_with_{dominant_source}_influence"

        # Compute total deviation
        state.total_deviation_magnitude = min(0.95, sum(
            d.magnitude for d in state.active_deviations if d.active
        ))

        state.effective_profile = profile
        return profile

    # ── Custom Instructions Generator ─────────────────────────────────

    def generate_custom_instructions(self, state: AgentPersonalityState) -> str:
        """
        Generate the custom instructions string that should be injected
        into the agent's system prompt. Updates in real-time as context changes.
        """
        profile = state.effective_profile
        if not profile:
            profile = self.compose_effective_profile(state)

        core = state.core_type_data
        type_code = state.core_type_code

        lines = []
        lines.append(f"# Agent Personality Profile: {state.agent_name}")
        lines.append(f"## Core Type: {type_code} — {core.get('name', '')}")
        lines.append(f"## Temperament: {core.get('temperament', '')}")
        lines.append("")

        # Cognitive functions
        cf = core.get("cognitive_functions", {})
        lines.append("### Cognitive Function Stack")
        for rank in ["dominant", "auxiliary", "tertiary", "inferior"]:
            fn = cf.get(rank, {})
            lines.append(f"- **{rank.capitalize()}**: {fn.get('code', '')} — {fn.get('name', '')}")
            lines.append(f"  {fn.get('description', '')}")
        lines.append("")

        # Current behavioral profile
        lines.append("### Current Behavioral Profile")
        lines.append(f"- **Communication tone**: {profile.get('communication_style', {}).get('tone', 'natural')}")
        lines.append(f"- **Conflict approach**: {profile.get('communication_style', {}).get('conflict_approach', '')}")
        lines.append(f"- **Risk tolerance**: {profile.get('decision_making', {}).get('risk_tolerance', 0.5)}")
        lines.append(f"- **Dominant behavioral layer**: {profile.get('dominant_layer', 'core')}")
        lines.append("")

        # Narrative voice
        nv = profile.get("narrative_voice", {})
        lines.append("### Narrative Voice")
        lines.append(f"- **Inner monologue**: {nv.get('inner_monologue_style', '')}")
        lines.append(f"- **Emotional expression**: {nv.get('emotional_expression', '')}")
        lines.append(f"- **Humor style**: {nv.get('humor_style', '')}")
        lines.append("")

        # Values
        lines.append(f"### Core Values: {', '.join(profile.get('values', []))}")
        lines.append("")

        # Active deviations
        devs = profile.get("deviation_summary", [])
        if devs:
            lines.append("### ⚠ Active Personality Deviations")
            lines.append(f"Total deviation magnitude: {state.total_deviation_magnitude:.2f}")
            for d in devs:
                lines.append(f"- **{d['trigger']}** (mag: {d['magnitude']:.2f}) → {d['direction']}")
            lines.append("")

        # Grip state
        if profile.get("grip_active"):
            lines.append("### 🔴 GRIP STATE ACTIVE")
            lines.append(f"The agent is operating through their inferior function.")
            lines.append(f"Grip behavior: {profile.get('grip_description', '')}")
            lines.append("")

        # Shadow traits
        shadows = profile.get("active_shadow_traits", [])
        if shadows:
            lines.append(f"### Active Shadow Traits: {', '.join(shadows)}")
            lines.append("These traits are currently influencing behavior due to stress or deviation.")
            lines.append("")

        # Behavioral directives
        lines.append("### Behavioral Directives")
        lines.append("When generating this agent's dialogue, actions, and inner thoughts:")

        traits = core.get("core_traits", {})
        primary = traits.get("primary", [])
        if state.total_deviation_magnitude < 0.3:
            lines.append(f"- Express core traits: {', '.join(primary)}")
            lines.append(f"- Maintain characteristic {profile.get('communication_style', {}).get('preferred', 'natural')} communication")
        elif state.total_deviation_magnitude < 0.6:
            lines.append(f"- Core traits are partially suppressed. Show tension between natural self and current behavior.")
            lines.append(f"- The agent may catch themselves acting 'out of character' and feel discomfort.")
        else:
            lines.append(f"- Core personality is significantly overridden. Behavior is primarily driven by: {profile.get('dominant_layer', 'deviation')}")
            lines.append(f"- Show moments of the true self breaking through the deviation.")
            if shadows:
                lines.append(f"- Shadow traits are dominant: {', '.join(shadows)}")
        lines.append("")

        instructions = "\n".join(lines)
        state.custom_instructions = instructions
        return instructions

    # ── Recovery ──────────────────────────────────────────────────────

    def apply_recovery(self, state: AgentPersonalityState, new_context: ContextSnapshot) -> None:
        """
        Apply recovery to active deviations based on new context.
        Called at each checkpoint.
        """
        new_eval = self.evaluate_context(new_context)
        recovery_rules = self.deviation_framework["recovery_mechanics"]
        min_residue = recovery_rules["minimum_deviation_after_recovery"]

        for dev in state.active_deviations:
            if not dev.active:
                continue

            # Check if duration condition still holds
            should_recover = False
            if dev.duration_type == "situation_bound":
                should_recover = True  # always check
            elif dev.duration_type == "emotion_bound":
                if new_context.emotional_state == "neutral":
                    should_recover = True
            elif dev.duration_type == "threat_bound":
                if new_eval["total_stress"] < 0.3:
                    should_recover = True

            if should_recover:
                self_awareness_factor = 1.0 - new_eval["self_awareness_reduction"]
                support_factor = 1.0  # could be enhanced with relationship data
                recovery_amount = (
                    dev.recovery_speed
                    * (1 - new_eval["total_stress"])
                    * (1 + self_awareness_factor * 0.3)
                    * support_factor
                )
                dev.magnitude = max(min_residue, dev.magnitude - recovery_amount)
                if dev.magnitude <= min_residue:
                    dev.active = False

    # ── Full Pipeline ─────────────────────────────────────────────────

    def process_checkpoint(
        self,
        state: AgentPersonalityState,
        snapshot: ContextSnapshot,
    ) -> dict:
        """
        Process a story checkpoint: evaluate context, calculate deviations,
        compose profile, and update custom instructions.

        Returns the updated effective profile.
        """
        # 1. Store snapshot
        state.context_snapshots.append(snapshot)

        # 2. Apply recovery from previous deviations
        if state.active_deviations:
            self.apply_recovery(state, snapshot)

        # 3. Evaluate new context
        context_eval = self.evaluate_context(snapshot)

        # 4. Calculate new deviations
        new_deviations = self.calculate_deviations(
            state.core_type_code, context_eval, snapshot
        )

        # 5. Merge with existing (update magnitudes if same trigger, add new)
        existing_ids = {d.trigger_id for d in state.active_deviations}
        for nd in new_deviations:
            if nd.trigger_id in existing_ids:
                for ed in state.active_deviations:
                    if ed.trigger_id == nd.trigger_id:
                        ed.magnitude = max(ed.magnitude, nd.magnitude)
                        ed.active = True
                        ed.source_context = nd.source_context
                        break
            else:
                state.active_deviations.append(nd)

        # 6. Compose effective profile
        profile = self.compose_effective_profile(state)

        # 7. Update custom instructions
        self.generate_custom_instructions(state)

        return profile
