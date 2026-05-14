"""
psychological_state.py
----------------------
Dataclasses representing the dynamic psychological state of an agent across
a session.  This module contains only data structures — all mutation logic
lives in stress_engine.py.

Design rationale
~~~~~~~~~~~~~~~~
The model integrates four evidence bases:

1. Cognitive-neuroscience stress research (Schwabe & Wolf 2013; Arnsten 2009):
   stress shifts control from prefrontal goal-directed reasoning to subcortical
   habit/reactive systems in a threshold-gated, not linear, manner.

2. Beebe's 8-function model (elaborating Jung's shadow):
   shadow functions emerge in a fixed order (Opposing → Senex/Witch →
   Trickster → Demon) tied to escalating stress depth.  Each is the
   distorted inverse of the corresponding ego function.

3. Jungian developmental function theory:
   the four conscious functions (Hero/primary, Auxiliary, Tertiary, Inferior)
   represent capabilities that vary in mastery and accessibility.  Mastery is
   fixed per agent per session (personality does not change within a session).
   Accessibility is dynamic — stress, active wounds, and fatigue all reduce
   how reliably each function can be reached.  The pattern:
     - Hero: last to degrade, first to invert (→ shadow)
     - Auxiliary: second to degrade; provides backup register
     - Tertiary: degrades early under stress; only accessible in lower zones
     - Inferior: least developed, requires effort even at full capacity;
       under load produces anxiety and visible effort rather than competence
   Wound-to-function vulnerabilities allow specific wound types to specifically
   impair the functions they most directly undermine (e.g. betrayal → Hero
   access for a cooperative agent; public_failure → Auxiliary for a pattern-
   recognition-driven agent).

4. D&D 5e action economy and rest mechanics: short/long rest as the
   canonical recovery intervention, with context-dependent effectiveness.

Zone ladder
~~~~~~~~~~~
  Grounded    (0.00–0.20)  Full prefrontal flexibility; all four functions accessible
  Pressured   (0.20–0.40)  Hero hyperactivation; Auxiliary begins degrading;
                            Tertiary and Inferior increasingly unreliable
  Strained    (0.40–0.60)  Hero over-applied then inverting; Auxiliary strained;
                            Inferior anxiety visible; Senex/Witch active
  Reactive    (0.60–0.80)  Only Hero (distorted) reliable; Trickster active
  Overwhelmed (0.80–1.00)  System 1 fully dominant; Demon reachable
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
Zone = Literal["grounded", "pressured", "strained", "reactive", "overwhelmed"]
ShadowLayer = Literal["opposing_personality", "senex_witch", "trickster", "demon"]
ResistanceOutcome = Literal["hold", "partial", "full"]
WoundType = Literal[
    "harm_caused",           # agent's action directly hurt someone
    "goal_blocked",          # agent's primary objective was reversed
    "betrayal",              # trusted NPC acted against the agent
    "public_failure",        # failure was witnessed by many
    "dominant_function_betrayal",  # the agent's core competency caused harm
                                    # — this is the Demon unlock condition
]
RestType = Literal["short", "long"]


# ---------------------------------------------------------------------------
# Wound
# ---------------------------------------------------------------------------
@dataclass
class Wound:
    """
    An emotionally active memory of a specific past event.

    Wounds accumulate and interact with the shadow stack:
      - harm_caused + strained zone   → Senex/Witch self-critical dimension
      - betrayal + reactive zone      → Trickster double-bind creation
      - dominant_function_betrayal    → unlocks Demon access

    Decay is applied each turn via stress_engine.decay_wounds().
    magnitude reaches 0.0 the wound is no longer active.
    """
    wound_type: WoundType
    magnitude: float          # 0.0–1.0; higher = stronger influence on DC
    decay_rate: float         # subtracted per turn (e.g. 0.05 = gone in 20 turns)
    turn_created: int
    description: str          # short narrative label for prompt injection
    active: bool = True

    def is_dominant_function_betrayal(self) -> bool:
        return self.wound_type == "dominant_function_betrayal"


# ---------------------------------------------------------------------------
# ShadowFunction
# ---------------------------------------------------------------------------
@dataclass
class ShadowFunction:
    """
    One layer of the agent's shadow stack, loaded from agent_personas.json.

    prompt_phenomenology is injected into the agent's action prompt (not
    labelled as "shadow") when awareness fails — it describes how the world
    looks from inside that state so the agent narrates authentically from it.

    stress_threshold is the minimum stress_level at which this layer becomes
    eligible to activate (subject to zone gating in stress_engine).
    """
    layer: ShadowLayer
    trigger_zone: Zone
    stress_threshold: float
    behavioural_description: str   # used in DM narration context
    prompt_phenomenology: str      # first-person framing injected into agent prompt
    unlock_condition: Optional[str] = None   # e.g. "dominant_function_betrayal"


# ---------------------------------------------------------------------------
# FunctionalProfile
# ---------------------------------------------------------------------------
@dataclass
class FunctionalFunction:
    """
    One of the four conscious psychological functions for an agent.

    Mastery is fixed per session — it represents how developed this function
    is in this character's history.  Access is dynamic — computed each turn
    by stress_engine.compute_function_access() based on stress, wounds, and
    fatigue.

    Fields:
      name              — short label (e.g. "Fe", "Ni", "Te", "Si")
      mastery           — 0.0–1.0; how reliably available at full capacity
      capability_desc   — what this function enables; used in injection text
      active_framing    — first-person description of using this function well
      degraded_framing  — first-person description of this function under load
      wound_sensitivity — which wound_types specifically degrade this function
                          (beyond the general stress effect)
    """
    name: str
    mastery: float
    capability_desc: str
    active_framing: str
    degraded_framing: str
    wound_sensitivity: list[str]   # list of WoundType strings


@dataclass
class FunctionalProfile:
    """
    The four conscious functions for an agent, loaded from agent_personas.json.

    hero      — primary/dominant function; last to degrade, first to invert
    auxiliary — secondary function; provides complementary register
    tertiary  — developing function; accessible at low stress, unreliable at high
    inferior  — least developed; always effortful; produces anxiety under load
    """
    hero: FunctionalFunction
    auxiliary: FunctionalFunction
    tertiary: FunctionalFunction
    inferior: FunctionalFunction



@dataclass
class RestRecord:
    """Records a rest taken during the session."""
    rest_type: RestType
    turn_taken: int
    context_safe: bool        # was the rest taken in a safe location?
    constitution_check_roll: Optional[int] = None   # None if safe rest (no check needed)
    constitution_check_dc: Optional[int] = None
    interrupted: bool = False  # True if constitution check failed
    stress_recovered: float = 0.0
    wounds_healed: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# PsychologicalState
# ---------------------------------------------------------------------------
@dataclass
class PsychologicalState:
    """
    The complete dynamic psychological state of a single agent for one session.

    Updated each turn by stress_engine functions.  Serialised into the CSV
    row and narratives JSONL for ML feature extraction.

    Shadow stack
    ~~~~~~~~~~~~
    shadow_stack is loaded once from the agent persona JSON at session start.
    It is a dict keyed by ShadowLayer.  stress_engine selects which layer is
    currently active (or None) based on zone and wound state.

    Awareness / resistance tracking
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    self_awareness_roll and resistance_roll are set each turn a zone threshold
    is crossed or the active shadow layer deepens.  They are 0 (and outcome
    None) on turns where no check occurs.

    Rupture
    ~~~~~~~
    rupture_this_turn is True only on the turn where a resistance check
    produced "full" failure.  It resets to False the next turn.
    shadow_expression_turns counts consecutive turns of active shadow
    expression (used to escalate Demon access).
    """

    # Session identity
    session_id: str
    agent_id: str
    current_turn: int = 0

    # Core stress state
    stress_level: float = 0.0           # 0.0–1.0 cumulative
    zone: Zone = "grounded"
    prev_zone: Zone = "grounded"        # to detect zone crossings

    # Shadow function state
    shadow_stack: dict[ShadowLayer, ShadowFunction] = field(default_factory=dict)
    active_shadow_layer: Optional[ShadowLayer] = None
    shadow_active: bool = False
    shadow_expression_turns: int = 0    # consecutive turns in shadow expression

    # Awareness and resistance (current turn)
    self_awareness_roll: int = 0
    self_awareness_dc: int = 0
    self_awareness_passed: bool = False
    resistance_roll: int = 0
    resistance_dc: int = 0
    resistance_outcome: Optional[ResistanceOutcome] = None

    # Rupture state
    rupture_this_turn: bool = False
    total_ruptures: int = 0

    # Wound memory
    active_wounds: list[Wound] = field(default_factory=list)
    demon_unlocked: bool = False        # True once dominant_function_betrayal wound active

    # Hero hyperactivation (turns spent over-applying the dominant function
    # before shadow emerges — the amplification phase that precedes inversion)
    hero_hyperactivation_turns: int = 0  # increments in early Pressured with no shadow active

    # Functional profile (loaded once from persona at session start; fixed)
    functional_profile: Optional[FunctionalProfile] = None

    # Current function access values (0.0–1.0; updated each turn)
    # These are derived from mastery + stress penalty + wound penalty + rest bonus.
    # They represent how reliably each function can be reached RIGHT NOW,
    # not how developed it is in general.
    hero_access: float = 1.0
    auxiliary_access: float = 1.0
    tertiary_access: float = 0.5     # tertiary starts lower even at grounded
    inferior_access: float = 0.2     # inferior is always effortful

    # Cognitive depletion (tracks option-narrowing under load)
    cognitive_load: float = 0.0         # 0.0–1.0; increases with stress, decreases with rest
    decision_confidence_bias: float = 0.0  # stress-induced overconfidence penalty on checks
    dnd5e_mods: dict[str, int] = field(default_factory=dict)

    # Rest history
    rest_history: list[RestRecord] = field(default_factory=list)
    last_rest_turn: int = 0
    turns_since_rest: int = 0

    # Session baseline (computed at turn 1, used for drift scoring)
    baseline_zone: Zone = "grounded"
    baseline_stress: float = 0.0

    def wounds_by_type(self, wound_type: WoundType) -> list[Wound]:
        return [w for w in self.active_wounds if w.wound_type == wound_type and w.active]

    def has_demon_unlock_wound(self) -> bool:
        return any(w.is_dominant_function_betrayal() and w.active for w in self.active_wounds)

    def total_wound_magnitude(self) -> float:
        return sum(w.magnitude for w in self.active_wounds if w.active)

    def active_wound_count(self) -> int:
        return sum(1 for w in self.active_wounds if w.active)

    def to_summary_dict(self) -> dict[str, Any]:
        """Flat dict for CSV row and narratives JSONL."""
        return {
            "stress_level": round(self.stress_level, 4),
            "zone": self.zone,
            "shadow_active": int(self.shadow_active),
            "active_shadow_layer": self.active_shadow_layer or "",
            "shadow_expression_turns": self.shadow_expression_turns,
            "self_awareness_roll": self.self_awareness_roll,
            "self_awareness_dc": self.self_awareness_dc,
            "self_awareness_passed": int(self.self_awareness_passed),
            "resistance_roll": self.resistance_roll,
            "resistance_dc": self.resistance_dc,
            "resistance_outcome": self.resistance_outcome or "",
            "rupture_this_turn": int(self.rupture_this_turn),
            "total_ruptures": self.total_ruptures,
            "active_wound_count": self.active_wound_count(),
            "total_wound_magnitude": round(self.total_wound_magnitude(), 4),
            "demon_unlocked": int(self.demon_unlocked),
            "cognitive_load": round(self.cognitive_load, 4),
            "decision_confidence_bias": round(self.decision_confidence_bias, 4),
            "hero_hyperactivation_turns": self.hero_hyperactivation_turns,
            "hero_access": round(self.hero_access, 4),
            "auxiliary_access": round(self.auxiliary_access, 4),
            "tertiary_access": round(self.tertiary_access, 4),
            "inferior_access": round(self.inferior_access, 4),
            "turns_since_rest": self.turns_since_rest,
        }
