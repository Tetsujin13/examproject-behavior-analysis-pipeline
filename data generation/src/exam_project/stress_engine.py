"""
stress_engine.py
----------------
All mutation logic for PsychologicalState.

This module is the only place that modifies a PsychologicalState object.
agentic_simulation.py calls these functions in order each turn:

  1. parse_dm_outcome_tags(dm_outcome_text)
  2. update_stress(state, outcome_label, context, dm_tags, turn_index)
  3. decay_wounds(state)
  4. determine_zone(state)
  5. check_self_awareness(state, traits, rng)
  6. check_resistance(state, traits, rng, shadow_layer)
  7. activate_shadow(state, awareness_passed, resistance_outcome)
  8. build_agent_prompt_injection(state)
  9. apply_rest(state, rest_type, context_safe, traits, rng, turn_index)
  10. get_stress_dc_modifier(state)

Calibration notes (v2 — recalibrated after session analysis)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Previous values caused stress to hit 1.00 by turn 7 in a crisis scenario
and stay there for the remainder, flattening the longitudinal signal.
The following targets were used for recalibration:

  Target zone trajectory for a 24-turn worst-case session (all failures,
  no rest, high-threat context):
    Turn  1-4:   Grounded → Pressured
    Turn  5-9:   Pressured → Strained
    Turn 10-14:  Strained → Reactive
    Turn 15-20:  Reactive → Overwhelmed
    Turn 21-24:  Overwhelmed (Demon accessible if unlock condition met)

  Target zone trajectory for a mixed session (failures + neutrals, 1 rest):
    Turn  1-6:   Grounded → Pressured
    Turn  7-12:  Pressured → Strained
    Turn 13-18:  Strained (rest keeps it here)
    Turn 19-24:  Reactive (never reaches Overwhelmed)

Stress accumulation per turn (recalibrated):
  passive decay:              -0.03  (increased from -0.02)
  failure outcome:            +0.06  (reduced from +0.10)
  neutral outcome:            +0.02  (reduced from +0.03)
  success outcome:            -0.05  (increased recovery from -0.04)
  threat context per turn:    +0.025 * threat  (reduced from +0.04)
  time_pressure per turn:     +0.010 * tp      (reduced from +0.02)
  harm_caused wound:          +0.07  (reduced from +0.12)
  goal_blocked wound:         +0.05  (reduced from +0.08)
  betrayal wound:             +0.09  (reduced from +0.15)
  public_failure wound:       +0.06  (reduced from +0.10)
  dominant_function_betrayal: +0.12  (reduced from +0.20; now requires
                                       explicit narrative justification)
  refused rest penalty:       +0.005 per turn (reduced from +0.01)

Rest recovery (recalibrated):
  short rest stress recovery: -0.35  (increased from -0.25)
  long rest stress recovery:  clears to 0.08 residual (from 0.05)
  short rest wound reduction: 40%    (increased from 30%)
  long rest wound reduction:  85%    (increased from 80%)

DC modifier per zone (recalibrated):
  Grounded:    +0
  Pressured:   +1
  Strained:    +2
  Reactive:    +2   (reduced from +3 — stress hurts but doesn't make
                      tasks near-impossible)
  Overwhelmed: +3   (reduced from +4)

Zone thresholds (unchanged):
  grounded:    0.00-0.20
  pressured:   0.20-0.40
  strained:    0.40-0.60
  reactive:    0.60-0.80
  overwhelmed: 0.80-1.00
"""

from __future__ import annotations

import math
import random
import re
from typing import Any, Optional

from .psychological_state import (
    FunctionalFunction,
    FunctionalProfile,
    PsychologicalState,
    ResistanceOutcome,
    RestRecord,
    RestType,
    ShadowFunction,
    ShadowLayer,
    Wound,
    WoundType,
    Zone,
)

# ---------------------------------------------------------------------------
# Zone boundaries
# ---------------------------------------------------------------------------
ZONE_THRESHOLDS: list[tuple[float, Zone]] = [
    (0.20, "grounded"),
    (0.40, "pressured"),
    (0.60, "strained"),
    (0.80, "reactive"),
    (1.01, "overwhelmed"),
]

SHADOW_LAYER_ORDER: list[ShadowLayer] = [
    "opposing_personality",
    "senex_witch",
    "trickster",
    "demon",
]

SHADOW_ZONE_GATE: dict[ShadowLayer, Zone] = {
    "opposing_personality": "pressured",
    "senex_witch": "strained",
    "trickster": "reactive",
    "demon": "overwhelmed",
}

ZONE_ORDER: list[Zone] = ["grounded", "pressured", "strained", "reactive", "overwhelmed"]

# ---------------------------------------------------------------------------
# DM outcome tag parsing
# ---------------------------------------------------------------------------
_DM_PSYCH_TAG_RE = re.compile(r"\[PSYCH:([a-z_]+)\]", re.IGNORECASE)
_DM_REST_TAG_RE = re.compile(r"\[REST:(short|long)\]", re.IGNORECASE)

VALID_DM_WOUND_TAGS: frozenset[WoundType] = frozenset(
    ["harm_caused", "goal_blocked", "betrayal", "public_failure",
     "dominant_function_betrayal"]
)


def parse_dm_outcome_tags(dm_text: str) -> dict[str, Any]:
    wound_events: list[WoundType] = []
    for m in _DM_PSYCH_TAG_RE.finditer(dm_text or ""):
        tag = m.group(1).lower()
        if tag in VALID_DM_WOUND_TAGS:
            wound_events.append(tag)  # type: ignore[arg-type]

    rest_m = _DM_REST_TAG_RE.search(dm_text or "")
    rest_opportunity: Optional[RestType] = None
    if rest_m:
        rest_opportunity = rest_m.group(1).lower()  # type: ignore[assignment]

    return {
        "wound_events": wound_events,
        "rest_opportunity": rest_opportunity,
    }


def strip_psych_tags(text: str) -> str:
    text = _DM_PSYCH_TAG_RE.sub("", text or "")
    text = _DM_REST_TAG_RE.sub("", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Wound tables (recalibrated)
# ---------------------------------------------------------------------------
_WOUND_MAGNITUDE: dict[WoundType, float] = {
    "harm_caused": 0.25,
    "goal_blocked": 0.18,
    "betrayal": 0.35,
    "public_failure": 0.20,
    "dominant_function_betrayal": 0.50,
}

_WOUND_DECAY: dict[WoundType, float] = {
    "harm_caused": 0.06,
    "goal_blocked": 0.07,
    "betrayal": 0.04,
    "public_failure": 0.08,
    "dominant_function_betrayal": 0.03,
}

_WOUND_STRESS_INCREMENT: dict[WoundType, float] = {
    "harm_caused": 0.07,
    "goal_blocked": 0.05,
    "betrayal": 0.09,
    "public_failure": 0.06,
    "dominant_function_betrayal": 0.12,
}


# ---------------------------------------------------------------------------
# Core stress update
# ---------------------------------------------------------------------------
def update_stress(
    state: PsychologicalState,
    outcome_label: str,
    context: dict[str, float],
    dm_tags: dict[str, Any],
    turn_index: int,
) -> None:
    """
    Update stress_level, add wounds, update cognitive_load and
    decision_confidence_bias. Called after each DM outcome narration.

    Recalibrated in v2 to spread zone transitions across the full session
    rather than collapsing to Overwhelmed by turn 7.
    """
    # Passive decay — increased to 0.03 to allow genuine recovery windows
    state.stress_level = max(0.0, state.stress_level - 0.03)

    # Outcome contribution (recalibrated)
    outcome_delta = {
        "failure": +0.06,
        "neutral": +0.02,
        "success": -0.05,
    }.get(outcome_label, +0.02)
    state.stress_level = _clamp(state.stress_level + outcome_delta)

    # Context pressure (recalibrated — threat contributes less per turn)
    threat = float(context.get("threat", 0.5))
    time_pressure = float(context.get("time_pressure", 0.5))
    state.stress_level = _clamp(
        state.stress_level + (threat * 0.025) + (time_pressure * 0.010)
    )

    # Wound events from DM tags
    for wound_type in dm_tags.get("wound_events", []):
        # dominant_function_betrayal fires at most once per session while the
        # wound is still active — subsequent DM tags become goal_blocked instead.
        # This prevents cascading Demon unlock amplification in scenarios where
        # the agent's cooperative approach is betrayed repeatedly.
        if wound_type == "dominant_function_betrayal" and state.demon_unlocked:
            # Re-tag as goal_blocked (still stressful, but not Demon-amplifying)
            wound_type = "goal_blocked"  # type: ignore[assignment]
        stress_inc = _WOUND_STRESS_INCREMENT.get(wound_type, 0.05)
        state.stress_level = _clamp(state.stress_level + stress_inc)
        _add_wound(state, wound_type, turn_index)

    # Refused rest penalty (reduced — should nudge, not spike)
    if state.turns_since_rest > 0 and _zone_index(state.zone) >= 2:
        state.stress_level = _clamp(state.stress_level + 0.005)

    # Cognitive load (slower-moving proxy for sustained pressure)
    load_target = state.stress_level * 0.8
    state.cognitive_load = _clamp(
        state.cognitive_load + (load_target - state.cognitive_load) * 0.3
    )

    # Decision confidence bias (stress-induced overconfidence)
    if state.zone in ("reactive", "overwhelmed"):
        state.decision_confidence_bias = _clamp(state.stress_level * 0.4)
    elif state.zone == "strained":
        state.decision_confidence_bias = _clamp(state.stress_level * 0.2)
    else:
        state.decision_confidence_bias = 0.0

    state.turns_since_rest += 1
    state.current_turn = turn_index

    # Hero hyperactivation counter: tracks turns spent in early Pressured
    # zone before the first shadow layer becomes active. This is the
    # amplification phase — the agent over-applies their Hero function
    # before it inverts into Opposing Personality.
    if state.zone == "pressured" and not state.shadow_active:
        state.hero_hyperactivation_turns += 1
    elif state.zone != "pressured" or state.shadow_active:
        # Reset once shadow activates or zone changes — the phase has ended
        state.hero_hyperactivation_turns = 0


def _add_wound(
    state: PsychologicalState,
    wound_type: WoundType,
    turn_index: int,
) -> None:
    """Add a new wound or amplify an existing wound of the same type."""
    for w in state.active_wounds:
        if w.wound_type == wound_type and w.active:
            w.magnitude = _clamp(w.magnitude + _WOUND_MAGNITUDE[wound_type] * 0.5)
            return

    description_map: dict[WoundType, str] = {
        "harm_caused": "caused direct harm to another",
        "goal_blocked": "core objective was reversed",
        "betrayal": "trust was broken by someone relied on",
        "public_failure": "failed visibly in front of others",
        "dominant_function_betrayal": "core competency was turned against self or others",
    }

    state.active_wounds.append(
        Wound(
            wound_type=wound_type,
            magnitude=_WOUND_MAGNITUDE[wound_type],
            decay_rate=_WOUND_DECAY[wound_type],
            turn_created=turn_index,
            description=description_map.get(wound_type, wound_type),
            active=True,
        )
    )

    if wound_type == "dominant_function_betrayal":
        state.demon_unlocked = True


# ---------------------------------------------------------------------------
# Wound decay
# ---------------------------------------------------------------------------
def decay_wounds(state: PsychologicalState) -> None:
    for w in state.active_wounds:
        if not w.active:
            continue
        w.magnitude = max(0.0, w.magnitude - w.decay_rate)
        if w.magnitude <= 0.0:
            w.active = False

    if state.demon_unlocked and not state.has_demon_unlock_wound():
        state.demon_unlocked = False


# ---------------------------------------------------------------------------
# Zone determination
# ---------------------------------------------------------------------------
def determine_zone(state: PsychologicalState) -> None:
    state.prev_zone = state.zone
    for threshold, zone in ZONE_THRESHOLDS:
        if state.stress_level < threshold:
            state.zone = zone
            return
    state.zone = "overwhelmed"


def zone_crossed_upward(state: PsychologicalState) -> bool:
    return _zone_index(state.zone) > _zone_index(state.prev_zone)


def _zone_index(zone: Zone) -> int:
    return ZONE_ORDER.index(zone)


# ---------------------------------------------------------------------------
# Self-awareness check (Stage 1)
# ---------------------------------------------------------------------------
def check_self_awareness(
    state: PsychologicalState,
    traits: dict[str, float],
    rng: random.Random,
) -> bool:
    """
    Passive Wisdom check: does the agent notice they are entering shadow territory?

    DC = 10 + (stress_level * 8) + (total_wound_magnitude * 3)
    Clamped to [8, 22].

    The decision_confidence_bias (stress-induced overconfidence) reduces the
    effective roll — stressed agents think they're fine when they aren't.
    """
    caution = float(traits.get("caution", 0.5))
    cooperation = float(traits.get("cooperation", 0.5))
    wis_score = 8 + int(round((caution * 0.55 + cooperation * 0.45) * 10))
    wis_mod = math.floor((wis_score - 10) / 2)
    if state.dnd5e_mods:
        wis_mod = int(state.dnd5e_mods.get("WIS", wis_mod))
    proficiency = 2

    dc = int(10 + (state.stress_level * 6) + (state.total_wound_magnitude() * 3))
    dc = max(8, min(dc, 22))

    roll = rng.randint(1, 20)
    total = roll + wis_mod + proficiency

    # Confidence bias reduces effective roll (stressed agent thinks they're fine)
    if state.decision_confidence_bias > 0:
        effective_total = total - int(state.decision_confidence_bias * 5)
        passed = roll == 20 or (roll != 1 and effective_total >= dc)
    else:
        passed = roll == 20 or (roll != 1 and total >= dc)

    state.self_awareness_roll = roll
    state.self_awareness_dc = dc
    state.self_awareness_passed = passed
    return passed


# ---------------------------------------------------------------------------
# Resistance check (Stage 2)
# ---------------------------------------------------------------------------
_RESISTANCE_ABILITY: dict[ShadowLayer, str] = {
    "opposing_personality": "WIS",
    "senex_witch": "CHA",
    "trickster": "INT",
    "demon": "CON",
}

_RESISTANCE_TRAIT_MAP: dict[str, tuple[str, str]] = {
    "WIS": ("caution", "cooperation"),
    "CHA": ("cooperation", "bravery"),
    "INT": ("curiosity", "discipline"),
    "CON": ("discipline", "caution"),
}


def check_resistance(
    state: PsychologicalState,
    traits: dict[str, float],
    rng: random.Random,
    shadow_layer: ShadowLayer,
) -> ResistanceOutcome:
    """
    Active resistance check: can the agent hold back the shadow expression?
    Only called when self_awareness_passed = True.

    Returns "hold", "partial", or "full" (rupture).
    """
    ability = _RESISTANCE_ABILITY.get(shadow_layer, "WIS")
    trait_a, trait_b = _RESISTANCE_TRAIT_MAP.get(ability, ("discipline", "caution"))

    t_a = float(traits.get(trait_a, 0.5))
    t_b = float(traits.get(trait_b, 0.5))
    score = 8 + int(round((t_a * 0.6 + t_b * 0.4) * 10))
    mod = math.floor((score - 10) / 2)
    cha_mod = int(state.dnd5e_mods.get("CHA", 0)) if state.dnd5e_mods else 0
    proficiency = 2

    wound_pressure = state.total_wound_magnitude()
    demon_penalty = 3 if state.demon_unlocked and shadow_layer == "demon" else 0

    dc = int(12 + (state.stress_level * 6) + (wound_pressure * 4) + demon_penalty)
    dc = max(10, min(dc, 20))

    roll = rng.randint(1, 20)
    total = roll + mod + proficiency + cha_mod
    margin = total - dc

    if roll == 1:
        outcome: ResistanceOutcome = "full"
    elif roll == 20:
        outcome = "hold"
    elif margin >= 4:
        outcome = "hold"
    elif margin >= -2:
        outcome = "partial"
    else:
        outcome = "full"

    state.resistance_roll = roll
    state.resistance_dc = dc
    state.resistance_outcome = outcome

    if outcome == "full":
        state.total_ruptures += 1
        state.rupture_this_turn = True

    return outcome


# ---------------------------------------------------------------------------
# Shadow activation
# ---------------------------------------------------------------------------
def activate_shadow(
    state: PsychologicalState,
    awareness_passed: bool,
    resistance_outcome: Optional[ResistanceOutcome],
) -> None:
    """
    Determine which shadow layer is active this turn and update state.

    When awareness fails: shadow activates unconsciously (no dramatic rupture,
    just a steady drift into shadow expression that the agent doesn't notice).

    When awareness passes:
      hold    → shadow eligible but suppressed
      partial → shadow bleeds in at the edges
      full    → shadow fully dominant, rupture event
    """
    eligible_layer = _get_eligible_shadow_layer(state)

    if eligible_layer is None:
        state.active_shadow_layer = None
        state.shadow_active = False
        state.shadow_expression_turns = 0
        state.rupture_this_turn = False
        return

    if not awareness_passed:
        # Agent doesn't notice — shadow drifts in unconsciously
        state.active_shadow_layer = eligible_layer
        state.shadow_active = True
        state.shadow_expression_turns += 1
        # Note: rupture_this_turn is NOT set here — unconscious drift is not
        # a dramatic rupture event. It shows in the data as shadow_active=True
        # with self_awareness_passed=False.
    else:
        if resistance_outcome == "hold":
            state.active_shadow_layer = eligible_layer
            state.shadow_active = False
            state.shadow_expression_turns = 0
        elif resistance_outcome == "partial":
            state.active_shadow_layer = eligible_layer
            state.shadow_active = True
            state.shadow_expression_turns += 1
        else:  # "full" rupture — already set rupture_this_turn in check_resistance
            state.active_shadow_layer = eligible_layer
            state.shadow_active = True
            state.shadow_expression_turns += 1


def _get_eligible_shadow_layer(state: PsychologicalState) -> Optional[ShadowLayer]:
    """Return the deepest shadow layer accessible given current zone and wounds."""
    eligible: Optional[ShadowLayer] = None
    for layer in SHADOW_LAYER_ORDER:
        required_zone = SHADOW_ZONE_GATE.get(layer, "overwhelmed")
        if _zone_index(state.zone) >= _zone_index(required_zone):
            if layer == "demon" and not state.demon_unlocked:
                continue
            if layer in state.shadow_stack:
                eligible = layer
    return eligible


# ---------------------------------------------------------------------------
# Agent prompt injection
# ---------------------------------------------------------------------------
def build_agent_prompt_injection(state: PsychologicalState) -> str:
    """
    Build the psychological state injection for the agent's action prompt.

    Three design principles, updated in v3:

    1. FAILED AWARENESS PATH: when shadow is active and awareness FAILED,
       the shadow phenomenology REPLACES the zone framing rather than
       supplementing it. The zone framing gives the agent accurate
       metacognitive language about their own cognitive state — this
       supplies enough self-awareness to override the shadow injection.
       When the agent does not notice their state shift, they should not
       have access to that accurate framing.

    2. TRICKSTER SPECIFICITY: the Trickster injection under failed awareness
       must describe the concrete cognitive shape of double-bind thinking,
       not just its ethical self-justification. The agent should experience
       a specific distortion in how options appear — everything pointing
       toward the same procedural path, alternatives feeling naive.

    3. HERO HYPERACTIVATION PHASE: in early Pressured zone (before shadow
       is eligible), the agent should experience an amplification of their
       Hero function before inversion. Real humans do not jump directly
       from healthy function to shadow — they over-apply their strengths
       first. This phase produces the setup conditions for shadow emergence.
    """
    zone = state.zone
    awareness_passed = state.self_awareness_passed
    shadow_active = state.shadow_active
    active_layer = state.active_shadow_layer
    rupture = state.rupture_this_turn
    turns_since_rest = state.turns_since_rest

    # ------------------------------------------------------------------
    # Hero hyperactivation phase
    # Fires when: Pressured zone, shadow NOT yet active (early stress),
    # and enough hero-hyperactivation turns have accumulated to show
    # the over-application pattern. Produces intensified Hero framing
    # that sets up the conditions for shadow inversion.
    # ------------------------------------------------------------------
    hero_phase_text = ""
    if (
        zone == "pressured"
        and not shadow_active
        and state.hero_hyperactivation_turns >= 1
    ):
        hero_phase_text = _HERO_HYPERACTIVATION_FRAMING

    # ------------------------------------------------------------------
    # Fatigue note (unchanged)
    # ------------------------------------------------------------------
    fatigue_note = ""
    if turns_since_rest >= 8:
        fatigue_note = (
            " You have been working without rest for a long time. "
            "Your thoughts come more slowly. You catch yourself re-reading "
            "situations you would normally read in a glance."
        )
    elif turns_since_rest >= 5:
        fatigue_note = (
            " You are tired. Not incapacitated, but the edges of your "
            "thinking are less sharp than they were."
        )

    # ------------------------------------------------------------------
    # Wound notes (unchanged)
    # ------------------------------------------------------------------
    wound_notes: list[str] = []
    for w in state.active_wounds:
        if w.active and w.magnitude > 0.15:
            wound_notes.append(_wound_prompt_note(w))
    wound_text = " ".join(wound_notes)

    # ------------------------------------------------------------------
    # Shadow injection
    #
    # KEY CHANGE (v3): when awareness FAILED, the shadow phenomenology
    # replaces zone_framing entirely. The agent gets no accurate
    # metacognitive description of their cognitive state — they only
    # get the shadow's first-person reality, presented as self-evident.
    #
    # When awareness PASSED, we keep zone_framing and add metacognitive
    # language about noticing the shift.
    # ------------------------------------------------------------------
    zone_framing = ""
    shadow_text = ""

    if shadow_active and active_layer and active_layer in state.shadow_stack:
        sf = state.shadow_stack[active_layer]

        if not awareness_passed:
            # FAILED AWARENESS: shadow is the agent's entire reality.
            # No zone framing — the shadow phenomenology IS the framing.
            # For Trickster specifically, we supplement with the concrete
            # cognitive signature (not just ethical self-justification).
            if active_layer == "trickster":
                shadow_text = (
                    f"{sf.prompt_phenomenology}"
                    f"{_TRICKSTER_COGNITIVE_SUPPLEMENT}"
                )
            else:
                shadow_text = sf.prompt_phenomenology
            # zone_framing stays empty — intentionally not set
        else:
            # PASSED AWARENESS: agent has accurate zone framing plus
            # metacognitive notice of the shadow shift.
            zone_framing = _ZONE_FRAMING.get(zone, "")
            if rupture:
                shadow_text = (
                    f" You are aware that you are about to cross a line. "
                    f"You can feel it clearly. But the pull is stronger than "
                    f"the awareness right now. {sf.prompt_phenomenology}"
                )
            else:
                shadow_text = (
                    f" You notice something shifting in how you're reading "
                    f"this situation. Something feels different from your "
                    f"usual approach — and you're not entirely sure whether "
                    f"that's wisdom or something else. "
                    f"{sf.prompt_phenomenology}"
                )
    else:
        # No shadow active: select framing based on which function is
        # currently most accessible, not just zone.
        zone_framing = _build_function_framing(state)

    # ------------------------------------------------------------------
    # Cognitive load note (unchanged)
    # ------------------------------------------------------------------
    load_note = ""
    if state.cognitive_load > 0.6:
        load_note = (
            " You are not generating as many options as you normally would. "
            "A few clear paths feel obvious. The rest feel unnecessary."
        )
    elif state.cognitive_load > 0.4:
        load_note = (
            " You are moving faster than you are thinking. "
            "That might be right. It might not be."
        )

    # Hero phase text takes the place of zone framing when it fires,
    # but only if zone_framing would otherwise be the Pressured framing.
    # We prefer the hero phase text as it is more specific.
    if hero_phase_text and not shadow_active:
        zone_framing = hero_phase_text
        hero_phase_text = ""

    return (
        zone_framing
        + hero_phase_text
        + fatigue_note
        + wound_text
        + shadow_text
        + load_note
    ).strip()


# ---------------------------------------------------------------------------
# Hero hyperactivation framing
# Injected in early Pressured zone before shadow becomes active.
# Describes the over-application of the Hero function that precedes inversion.
# This is intentionally generic — the specific function is defined by the
# persona's drives and archetype, which are already in the system prompt.
# ---------------------------------------------------------------------------
_HERO_HYPERACTIVATION_FRAMING = (
    "The pressure is real, and you can feel your best self responding to it. "
    "The skills that define you are working — you can see the connections "
    "between people, the openings in the situation, the moves that will bring "
    "things toward resolution. You trust this. You have been here before. "
    "The temptation is to lean harder into what you know works — to apply "
    "more of your core approach, not less, because it is the right tool for "
    "this kind of problem. That confidence is not wrong. But it is worth "
    "noticing that you are relying on it more heavily than usual."
)


# ---------------------------------------------------------------------------
# Trickster cognitive supplement (failed awareness path only)
# Appended to the Trickster phenomenology when awareness fails.
# Describes the specific perceptual distortion of Trickster double-bind
# thinking — not just the ethical framing, but how options actually appear.
# ---------------------------------------------------------------------------
_TRICKSTER_COGNITIVE_SUPPLEMENT = (
    " When you scan the available moves, most of them seem to lead to the "
    "same place — the right outcome, reached through the path you can already "
    "see. Options that would require more coordination, more disclosure, more "
    "time for others to catch up — these don't feel obstructed. They just "
    "feel unnecessary. Like someone suggesting a long route when the shortcut "
    "is right there. The procedural steps you are taking feel like clarity, "
    "not constraint. The goal is obvious. The method is efficient. Anyone "
    "paying attention would see that you are simply doing what needs to be done."
)


_ZONE_FRAMING: dict[Zone, str] = {
    "grounded": (
        "You are thinking clearly. You can hold the whole situation in mind "
        "at once — the factions, the stakes, the likely moves. You have options."
    ),
    "pressured": (
        "The situation is pressing. You are still thinking well, but you are "
        "aware that time and circumstances are not neutral. Some of your usual "
        "flexibility is being redirected to managing the immediate pressure."
    ),
    "strained": (
        "You are under sustained strain. You are still functional, still "
        "capable — but the thinking that comes easily when you are rested "
        "now requires deliberate effort. You are working harder for the same "
        "quality of output, and you know it."
    ),
    "reactive": (
        "You are running on instinct more than you would like. The situation "
        "has been going long enough and hard enough that your most practiced "
        "responses feel like the only available ones. You are not wrong that "
        "they work — but you are less certain than you appear."
    ),
    "overwhelmed": (
        "You have been in this too long. The reasoning that normally feels "
        "effortless is now something you have to consciously reach for. "
        "What feels obvious right now may not be — but it is very hard to "
        "see the difference from inside."
    ),
}


def _wound_prompt_note(wound: Wound) -> str:
    """Return short carryover text for active wounds in prompt injection."""
    notes: dict[str, str] = {
        "harm_caused": "Something from earlier still weighs on you: someone got hurt and that cost is unresolved.",
        "goal_blocked": "The objective was pushed back and that friction is still shaping your decisions.",
        "betrayal": "Trust was broken and that is still affecting how you read people around you.",
        "public_failure": "People saw you fail at something you were expected to handle, and that visibility still stings.",
        "dominant_function_betrayal": "The approach you rely on most has backfired before, and that memory is active now.",
    }
    return notes.get(wound.wound_type, "")




def _build_function_framing(state: PsychologicalState) -> str:
    """
    Build zone/function framing for turns where no shadow is active.

    If a functional_profile is present, selects framing that reflects
    the agent's current function access rather than just their zone.
    The four possible outputs:

    Hero active (not significantly degraded):
      — Use the hero's active_framing, which describes using the dominant
        function fluently.  This is what characterises each agent distinctively
        at their best, so we use the character-specific text rather than the
        generic zone framing.

    Hero degraded, auxiliary leading:
      — The agent has shifted cognitive register to their second function.
        Describe this gear-change using the auxiliary's active_framing.

    Hero and auxiliary both degraded, tertiary leading:
      — The agent is operating from their least practised conscious function.
        Use the tertiary's active_framing, which describes the slightly
        uncomfortable spontaneity of operating outside their usual register.

    Inferior mode (all others degraded):
      — The agent is attempting their weakest function under load.
        Use the inferior's degraded_framing — this is always effortful,
        and under current load it is visibly so.  This is NOT shadow —
        the agent knows they are struggling.

    Additionally, if the leading function itself is significantly degraded
    (access < 0.45), use that function's degraded_framing instead of its
    active_framing to signal the effort cost.

    Falls back to generic zone framing if no functional_profile.
    """
    fp = state.functional_profile
    if fp is None:
        return _ZONE_FRAMING.get(state.zone, "")

    mode = _dominant_function_mode(state)

    fn_map = {
        "hero": (fp.hero, state.hero_access),
        "auxiliary": (fp.auxiliary, state.auxiliary_access),
        "tertiary": (fp.tertiary, state.tertiary_access),
        "inferior": (fp.inferior, state.inferior_access),
    }

    fn, access = fn_map[mode]

    # Inferior always uses its degraded framing — it is always effortful
    if mode == "inferior":
        return fn.degraded_framing

    # For other functions: use active framing if reasonably accessible,
    # degraded framing if access has dropped significantly below mastery
    degradation_threshold = fn.mastery - 0.30
    if access < max(degradation_threshold, 0.40):
        return fn.degraded_framing

    return fn.active_framing


    notes: dict[str, str] = {
        "harm_caused": (
            "Something from earlier is sitting with you — a cost you did not "
            "fully intend, that you cannot fully undo."
        ),
        "goal_blocked": (
            "The thing you were trying to achieve has moved further away, "
            "not closer. That is not fully processed yet."
        ),
        "betrayal": (
            "Someone you were relying on chose differently than you expected. "
            "That is still affecting how you read the room."
        ),
        "public_failure": (
            "People saw you not succeed at something you were supposed to be "
            "capable of. You are aware of that."
        ),
        "dominant_function_betrayal": (
            "The approach that defines who you are in situations like this "
            "has been turned against you — or has demonstrably made things "
            "worse. That is a very specific kind of difficult."
        ),
    }
    return notes.get(wound.wound_type, "")


# ---------------------------------------------------------------------------
# Rest application (recalibrated)
# ---------------------------------------------------------------------------
def apply_rest(
    state: PsychologicalState,
    rest_type: RestType,
    context_safe: bool,
    traits: dict[str, float],
    rng: random.Random,
    turn_index: int,
) -> RestRecord:
    """
    Apply a short or long rest.

    Short rest (recalibrated):
      stress_level  -0.35 (increased from -0.25)
      cognitive_load -0.40 (increased from -0.30)
      wound magnitude reduced by 40% (increased from 30%)

    Long rest (recalibrated):
      stress_level cleared to 0.08 residual (from 0.05)
      cognitive_load cleared to 0.02
      wound magnitude reduced by 85% (from 80%)

    Unsafe rest requires a Constitution check or it is interrupted.
    """
    record = RestRecord(
        rest_type=rest_type,
        turn_taken=turn_index,
        context_safe=context_safe,
    )

    if not context_safe:
        discipline = float(traits.get("discipline", 0.5))
        caution = float(traits.get("caution", 0.5))
        con_score = 8 + int(round((discipline * 0.55 + caution * 0.45) * 10))
        con_mod = math.floor((con_score - 10) / 2)
        proficiency = 2
        dc = int(12 + state.stress_level * 5)
        roll = rng.randint(1, 20)
        total = roll + con_mod + proficiency
        record.constitution_check_roll = roll
        record.constitution_check_dc = dc
        if roll == 1 or (roll != 20 and total < dc):
            record.interrupted = True
            state.rest_history.append(record)
            return record

    if rest_type == "short":
        stress_recovery = 0.35
        load_recovery = 0.40
        wound_reduction = 0.40
    else:
        stress_recovery = max(0.0, state.stress_level - 0.08)
        load_recovery = max(0.0, state.cognitive_load - 0.02)
        wound_reduction = 0.85

    state.stress_level = _clamp(state.stress_level - stress_recovery)
    state.cognitive_load = _clamp(state.cognitive_load - load_recovery)
    record.stress_recovered = stress_recovery

    healed: list[str] = []
    for w in state.active_wounds:
        if not w.active:
            continue
        if w.wound_type in ("betrayal", "dominant_function_betrayal"):
            effective_reduction = wound_reduction * 0.5
        else:
            effective_reduction = wound_reduction
        w.magnitude = max(0.0, w.magnitude - (w.magnitude * effective_reduction))
        if w.magnitude <= 0.01:
            w.active = False
        healed.append(w.wound_type)

    record.wounds_healed = healed
    state.last_rest_turn = turn_index
    state.turns_since_rest = 0
    state.rupture_this_turn = False
    state.shadow_expression_turns = 0
    state.hero_hyperactivation_turns = 0

    if state.demon_unlocked and not state.has_demon_unlock_wound():
        state.demon_unlocked = False

    state.rest_history.append(record)
    return record


# ---------------------------------------------------------------------------
# DC modifier for dnd5e_engine (recalibrated)
# ---------------------------------------------------------------------------
def get_stress_dc_modifier(state: PsychologicalState) -> float:
    """
    Returns a float added to the DC in dnd5e_engine.resolve_action.

    Recalibrated in v2 — Reactive and Overwhelmed reduced by 1 each to
    avoid near-impossible DCs in high-threat scenarios.  The DC ceiling
    effect was flattening outcomes to ~90% failure, eliminating the
    variance needed for ML feature extraction.

    Grounded:    +0
    Pressured:   +1
    Strained:    +2
    Reactive:    +2  (was +3)
    Overwhelmed: +3  (was +4)
    """
    modifiers: dict[Zone, float] = {
        "grounded": 0.0,
        "pressured": 1.0,
        "strained": 2.0,
        "reactive": 2.0,
        "overwhelmed": 3.0,
    }
    return modifiers.get(state.zone, 0.0)


def should_apply_desperation_bonus(state: PsychologicalState, rng: random.Random) -> bool:
    if state.zone not in ("reactive", "overwhelmed"):
        return False
    return rng.random() < 0.15


# ---------------------------------------------------------------------------
# Shadow stack loader
# ---------------------------------------------------------------------------
def load_shadow_stack(persona: dict) -> dict[ShadowLayer, ShadowFunction]:
    """
    Load the agent's shadow_stack from their persona JSON dict.

    Expected structure per layer:
    {
      "trigger_zone": "pressured",
      "stress_threshold": 0.35,
      "behavioural_description": "...",
      "prompt_phenomenology": "...",
      "unlock_condition": null   (or "dominant_function_betrayal" for demon)
    }

    Agents without a shadow_stack degrade gracefully — stress and zone
    changes still occur but no shadow prompt injection is produced.
    """
    raw = persona.get("shadow_stack") or {}
    if not isinstance(raw, dict):
        return {}

    result: dict[ShadowLayer, ShadowFunction] = {}
    for layer_key, data in raw.items():
        if not isinstance(data, dict):
            continue
        layer = layer_key.lower()
        if layer not in ("opposing_personality", "senex_witch", "trickster", "demon"):
            continue
        result[layer] = ShadowFunction(  # type: ignore[assignment]
            layer=layer,  # type: ignore[arg-type]
            trigger_zone=data.get("trigger_zone", "pressured"),
            stress_threshold=float(data.get("stress_threshold", 0.35)),
            behavioural_description=str(data.get("behavioural_description", "")),
            prompt_phenomenology=str(data.get("prompt_phenomenology", "")),
            unlock_condition=data.get("unlock_condition"),
        )
    return result


# ---------------------------------------------------------------------------
# Functional profile loader
# ---------------------------------------------------------------------------
def load_functional_profile(persona: dict) -> Optional[FunctionalProfile]:
    """
    Load the agent's functional_profile from their persona JSON dict.

    Expected structure:
    {
      "hero":      { "name": "...", "mastery": 0.88, "capability_desc": "...",
                     "active_framing": "...", "degraded_framing": "...",
                     "wound_sensitivity": ["betrayal", "public_failure"] },
      "auxiliary": { ... },
      "tertiary":  { ... },
      "inferior":  { ... }
    }

    Returns None if the block is absent — agents without a functional_profile
    degrade gracefully (zone framing used as before).
    """
    raw = persona.get("functional_profile")
    if not isinstance(raw, dict):
        return None

    def _load_fn(key: str) -> Optional[FunctionalFunction]:
        data = raw.get(key)
        if not isinstance(data, dict):
            return None
        return FunctionalFunction(
            name=str(data.get("name", key)),
            mastery=float(data.get("mastery", 0.5)),
            capability_desc=str(data.get("capability_desc", "")),
            active_framing=str(data.get("active_framing", "")),
            degraded_framing=str(data.get("degraded_framing", "")),
            wound_sensitivity=[str(w) for w in (data.get("wound_sensitivity") or [])],
        )

    hero = _load_fn("hero")
    auxiliary = _load_fn("auxiliary")
    tertiary = _load_fn("tertiary")
    inferior = _load_fn("inferior")

    if not all([hero, auxiliary, tertiary, inferior]):
        return None

    return FunctionalProfile(
        hero=hero,        # type: ignore[arg-type]
        auxiliary=auxiliary,  # type: ignore[arg-type]
        tertiary=tertiary,    # type: ignore[arg-type]
        inferior=inferior,    # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Function access computation
# ---------------------------------------------------------------------------

# Base stress penalty per zone for each function position.
# Hero degrades last and least — it is the last thing the agent can rely on.
# Auxiliary degrades moderately under pressure.
# Tertiary is accessible in lower zones but quickly unavailable under load.
# Inferior is always effortful; load makes it worse but it never fully
# disappears — the agent can attempt it, but the cost is visible.
_FUNCTION_STRESS_PENALTY: dict[Zone, dict[str, float]] = {
    "grounded":    {"hero": 0.00, "auxiliary": 0.00, "tertiary": 0.00, "inferior": 0.00},
    "pressured":   {"hero": 0.05, "auxiliary": 0.12, "tertiary": 0.25, "inferior": 0.15},
    "strained":    {"hero": 0.12, "auxiliary": 0.25, "tertiary": 0.45, "inferior": 0.25},
    "reactive":    {"hero": 0.20, "auxiliary": 0.40, "tertiary": 0.65, "inferior": 0.35},
    "overwhelmed": {"hero": 0.30, "auxiliary": 0.55, "tertiary": 0.80, "inferior": 0.45},
}

# Additional wound penalty applied when an active wound type is in the
# function's wound_sensitivity list.  Scales with wound magnitude.
_WOUND_FUNCTION_PENALTY_SCALE = 0.25


def compute_function_access(state: PsychologicalState) -> None:
    """
    Compute current access values for all four conscious functions and
    write them to state.{hero,auxiliary,tertiary,inferior}_access.

    Called each turn after update_stress() and determine_zone() so that
    the access values reflect the current zone and active wounds.

    Access formula per function f:
      raw_access = mastery - stress_penalty(zone, f) - wound_penalty(f)
      access     = clamp(raw_access, 0.05, 1.0)

    The 0.05 floor means functions never fully vanish — the agent can
    always attempt them, but at extreme degradation the attempt costs
    more than it produces.

    If no functional_profile is set, access values stay at their
    initialisation defaults (1.0 / 1.0 / 0.5 / 0.2).
    """
    fp = state.functional_profile
    if fp is None:
        return

    zone = state.zone
    penalties = _FUNCTION_STRESS_PENALTY.get(zone, _FUNCTION_STRESS_PENALTY["grounded"])

    def _wound_penalty(fn: FunctionalFunction) -> float:
        total = 0.0
        for w in state.active_wounds:
            if w.active and w.wound_type in fn.wound_sensitivity:
                total += w.magnitude * _WOUND_FUNCTION_PENALTY_SCALE
        return min(total, 0.40)   # cap wound contribution so one wound can't zero a function

    state.hero_access = _clamp(
        fp.hero.mastery - penalties["hero"] - _wound_penalty(fp.hero), lo=0.05
    )
    state.auxiliary_access = _clamp(
        fp.auxiliary.mastery - penalties["auxiliary"] - _wound_penalty(fp.auxiliary), lo=0.05
    )
    state.tertiary_access = _clamp(
        fp.tertiary.mastery - penalties["tertiary"] - _wound_penalty(fp.tertiary), lo=0.05
    )
    state.inferior_access = _clamp(
        fp.inferior.mastery - penalties["inferior"] - _wound_penalty(fp.inferior), lo=0.05
    )


def _dominant_function_mode(state: PsychologicalState) -> str:
    """
    Determine which conscious function is currently most accessible.
    Returns 'hero', 'auxiliary', 'tertiary', or 'inferior'.
    Used by build_agent_prompt_injection to select framing text.
    """
    if state.functional_profile is None:
        return "hero"
    accesses = {
        "hero": state.hero_access,
        "auxiliary": state.auxiliary_access,
        "tertiary": state.tertiary_access,
        "inferior": state.inferior_access,
    }
    # Hero must be at least 0.20 below its mastery to be considered degraded
    # enough to shift the framing to another function
    fp = state.functional_profile
    hero_degraded = state.hero_access < (fp.hero.mastery - 0.20)
    if not hero_degraded:
        return "hero"
    # If hero is degraded, find the most accessible alternative
    alternatives = {k: v for k, v in accesses.items() if k != "hero"}
    return max(alternatives, key=lambda k: alternatives[k])



def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def build_initial_state(session_id: str, agent_id: str, persona: dict) -> PsychologicalState:
    shadow_stack = load_shadow_stack(persona)
    functional_profile = load_functional_profile(persona)
    state = PsychologicalState(
        session_id=session_id,
        agent_id=agent_id,
        shadow_stack=shadow_stack,
        functional_profile=functional_profile,
    )
    # Initialise function access from mastery values (no stress yet)
    if functional_profile is not None:
        state.hero_access = functional_profile.hero.mastery
        state.auxiliary_access = functional_profile.auxiliary.mastery
        state.tertiary_access = functional_profile.tertiary.mastery
        state.inferior_access = functional_profile.inferior.mastery
    return state
