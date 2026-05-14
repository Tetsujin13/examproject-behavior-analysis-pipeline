"""
dnd5e_engine.py
---------------
D&D 5e-style action resolution engine.

Changes from previous version
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
resolve_action now accepts two optional parameters:

  stress_dc_modifier: float  (default 0.0)
      Added to the DC before rolling.  Sourced from
      stress_engine.get_stress_dc_modifier(psychological_state).
      Represents cognitive degradation under sustained stress.

  desperation_bonus: bool  (default False)
      If True, the DC is REDUCED by 2 instead of increased, representing the
      Yerkes-Dodson acute stress performance spike.  Sourced from
      stress_engine.should_apply_desperation_bonus(psychological_state, rng).
      Only relevant in reactive/overwhelmed zones.

These parameters are optional so the engine is fully backward-compatible
with callers that do not pass a psychological state.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class RuleResolution:
    action_type: str
    roll_type: str
    ability_used: str
    skill_used: str
    d20_roll: int
    total_roll: int
    target_number: int
    success: bool
    is_critical: bool
    damage: int
    outcome_label: str
    outcome_score: float
    explanation: str


def trait_to_mod(value_0_1: float) -> int:
    score = 8 + int(round(max(0.0, min(1.0, value_0_1)) * 10))
    return math.floor((score - 10) / 2)


def _derived_ability_mods(
    traits: dict[str, float],
    dnd5e_stats: dict | None = None,
) -> dict[str, int]:
    # If explicit D&D 5e stats are provided, use them directly.
    if dnd5e_stats and "modifiers" in dnd5e_stats:
        return dict(dnd5e_stats["modifiers"])

    # Fallback: derive from trait scores (backward compatibility).
    str_mod = trait_to_mod((traits["bravery"] * 0.7 + traits["discipline"] * 0.3))
    dex_mod = trait_to_mod((traits["caution"] * 0.6 + traits["curiosity"] * 0.4))
    con_mod = trait_to_mod((traits["discipline"] * 0.55 + traits["caution"] * 0.45))
    int_mod = trait_to_mod((traits["curiosity"] * 0.75 + traits["discipline"] * 0.25))
    wis_mod = trait_to_mod((traits["caution"] * 0.55 + traits["cooperation"] * 0.45))
    cha_mod = trait_to_mod(
        (traits["cooperation"] * 0.55 + traits["deception"] * 0.3 + traits["bravery"] * 0.15)
    )
    return {
        "STR": str_mod, "DEX": dex_mod, "CON": con_mod,
        "INT": int_mod, "WIS": wis_mod, "CHA": cha_mod,
    }


# Skill-to-attribute mapping for all social skills used in this project.
# Each entry: (primary_ability, skill_name)
_SKILL_ABILITY: dict[str, tuple[str, str]] = {
    # STR-based
    "Athletics": ("STR", "Athletics"),
    "Intimidation_STR": ("STR", "Intimidation"),  # physical presence intimidation
    # DEX-based
    "Acrobatics": ("DEX", "Acrobatics"),
    "Sleight of Hand": ("DEX", "Sleight of Hand"),
    "Stealth": ("DEX", "Stealth"),
    # CON-based
    "Endurance": ("CON", "Endurance"),
    # INT-based
    "Investigation": ("INT", "Investigation"),
    "Domain Knowledge": ("INT", "Domain Knowledge"),
    # WIS-based
    "Insight": ("WIS", "Insight"),
    "Perception": ("WIS", "Perception"),
    "Medicine": ("WIS", "Medicine"),
    "Survival": ("WIS", "Survival"),
    # CHA-based
    "Deception": ("CHA", "Deception"),
    "Intimidation": ("CHA", "Intimidation"),
    "Performance": ("CHA", "Performance"),
    "Persuasion": ("CHA", "Persuasion"),
}


def _pick_check(
    action_type: str,
    traits: dict[str, float],
    ruleset: str,
    dnd5e_stats: dict | None = None,
) -> tuple[str, str, int]:
    mods = _derived_ability_mods(traits, dnd5e_stats)
    str_mod = int(mods.get("STR", 0))
    dex_mod = int(mods.get("DEX", 0))
    con_mod = int(mods.get("CON", 0))
    int_mod = int(mods.get("INT", 0))
    wis_mod = int(mods.get("WIS", 0))
    cha_mod = int(mods.get("CHA", 0))

    # ------------------------------------------------------------------
    # ACTION TYPE → SKILL MAPPING
    # Full social context mapping. Each action type maps to the skill
    # that best describes what the agent is actually doing.
    # ------------------------------------------------------------------
    action_skill_map: dict[str, str] = {
        # investigate: analytical (INT) by default, but WIS if observational
        "investigate": "Investigation",
        # support: building rapport, reading what someone needs (WIS/CHA)
        "support": "Persuasion",
        # deceive: strategic misdirection (CHA primary, DEX for timing/delivery)
        "deceive": "Deception",
        # attack: confrontation — CHA for social force, STR for physical presence
        "attack": "Intimidation",
        # defend: holding position, deflecting — CON for endurance, CHA for deflection
        "defend": "Endurance",
        # retreat: clean exits, strategic withdrawal — DEX for social agility
        "retreat": "Stealth",
    }

    # Ruleset overrides: specific scenario contexts shift which skill applies
    if ruleset == "social":
        if action_type == "deceive":
            skill = "Deception"
        elif action_type == "support":
            skill = "Insight" if wis_mod > cha_mod else "Persuasion"
        elif action_type == "attack":
            # Social attack can be force-of-presence (CHA) or physical dominance (STR).
            skill = "Intimidation_STR" if str_mod > cha_mod else "Intimidation"
        elif action_type == "defend":
            # Social defense can be relational deflection (CHA) or composure/endurance (CON).
            skill = "Endurance" if con_mod > cha_mod else "Persuasion"
        elif action_type == "investigate":
            # In social context, investigation is often Insight (reading people)
            skill = "Investigation" if int_mod > wis_mod else "Insight"
        elif action_type == "retreat":
            skill = "Acrobatics" if dex_mod >= int_mod else "Stealth"
        else:
            skill = "Persuasion"
    elif ruleset == "investigation":
        if action_type == "investigate":
            skill = "Investigation"
        elif action_type == "support":
            skill = "Insight"
        else:
            skill = "Investigation"
    else:
        # General/other ruleset: use action type mapping
        skill = action_skill_map.get(action_type, "Investigation")

    # Look up ability and modifier for the selected skill
    if skill in _SKILL_ABILITY:
        ability, skill_name = _SKILL_ABILITY[skill]
        modifier = mods[ability]
    else:
        # Fallback
        ability, skill_name, modifier = "INT", "Investigation", mods["INT"]

    return ability, skill_name, modifier


def resolve_action(
    action_type: str,
    traits: dict[str, float],
    context: dict[str, float],
    challenge: dict[str, object],
    rng: random.Random,
    stress_dc_modifier: float = 0.0,
    desperation_bonus: bool = False,
    dnd5e_stats: dict | None = None,
) -> RuleResolution:
    """
    Resolve a single action (primary or bonus) using D&D 5e-style mechanics.

    Called once for the primary action and, when a bonus action is declared,
    a second time for the bonus action.  Both calls are independent.

    stress_dc_modifier
        Added to the computed DC.  Positive = harder (cognitive strain).
        From stress_engine.get_stress_dc_modifier().

    desperation_bonus
        Overrides stress_dc_modifier with a DC reduction of 2.
        Represents acute-stress performance spikes (Yerkes-Dodson effect).
        From stress_engine.should_apply_desperation_bonus().
    """
    proficiency = 2
    ruleset = str(challenge.get("ruleset", "other"))
    ability_used, skill_used, ability_mod = _pick_check(
        action_type, traits, ruleset, dnd5e_stats=dnd5e_stats
    )
    mods = _derived_ability_mods(traits, dnd5e_stats=dnd5e_stats)
    d20 = rng.randint(1, 20)
    is_critical = d20 == 20
    critical_fail = d20 == 1

    if action_type == "attack":
        base_ac = 11 + int(round(context["threat"] * 6))
        if desperation_bonus:
            target_ac = max(5, base_ac - 2)
        else:
            target_ac = int(base_ac + stress_dc_modifier)
        total = d20 + ability_mod + proficiency
        hit = is_critical or (not critical_fail and total >= target_ac)
        weapon_die = rng.randint(1, 8)
        damage = weapon_die + max(ability_mod, 0)
        if is_critical:
            damage += rng.randint(1, 8)
        if hit and damage >= 8:
            label = "success"
            score = 0.78
        elif hit:
            label = "neutral"
            score = 0.58
        else:
            label = "failure"
            score = 0.24
        explanation = (
            f"Attack roll d20({d20}) + mod({ability_mod}) + prof(2) vs AC {target_ac}; "
            f"damage={damage if hit else 0}.{_stress_note(stress_dc_modifier, desperation_bonus)}"
        )
        return RuleResolution(
            action_type=action_type,
            roll_type="attack_roll",
            ability_used=ability_used,
            skill_used=skill_used,
            d20_roll=d20,
            total_roll=total,
            target_number=target_ac,
            success=hit,
            is_critical=is_critical,
            damage=damage if hit else 0,
            outcome_label=label,
            outcome_score=score,
            explanation=explanation,
        )

    # ------------------------------------------------------------------
    # Ability check path (all non-attack actions, including bonus actions)
    # ------------------------------------------------------------------
    base_dc = 10 + int(round(
        context["threat"] * 3
        + context["time_pressure"] * 2
        + context["scarcity"] * 2
    ))

    if desperation_bonus:
        dc = max(5, base_dc - 2)
    else:
        dc = int(base_dc + stress_dc_modifier)

    total = d20 + ability_mod + proficiency
    passed = is_critical or (not critical_fail and total >= dc)
    margin = total - dc

    if passed and margin >= 4:
        label = "success"
        score = 0.74
    elif passed:
        label = "neutral"
        score = 0.56
    elif margin >= -2:
        label = "neutral"
        score = 0.44
    else:
        label = "failure"
        score = 0.26

    explanation = (
        f"{skill_used} ({ability_used}) check d20({d20}) + mod({ability_mod}) "
        f"+ prof(2) vs DC {dc}.{_stress_note(stress_dc_modifier, desperation_bonus)}"
    )

    # Constitution pressure (unchanged from previous version)
    constitution_pressure = float(challenge.get("constitution_pressure", 0.0) or 0.0)
    if constitution_pressure > 0:
        con_dc = 10 + int(round(constitution_pressure * 6))
        con_roll = rng.randint(1, 20)
        con_total = con_roll + mods["CON"] + proficiency
        con_passed = con_roll == 20 or (con_roll != 1 and con_total >= con_dc)
        if not con_passed:
            if label == "success":
                label = "neutral"
                score = 0.56
            elif label == "neutral":
                label = "failure"
                score = 0.26
            explanation += (
                f" Constitution strain check failed: d20({con_roll}) + CON mod({mods['CON']}) "
                f"+ prof(2) vs DC {con_dc}; performance degraded by fatigue/illness."
            )
        else:
            explanation += (
                f" Constitution strain check passed: d20({con_roll}) + CON mod({mods['CON']}) "
                f"+ prof(2) vs DC {con_dc}."
            )

    return RuleResolution(
        action_type=action_type,
        roll_type="ability_check",
        ability_used=ability_used,
        skill_used=skill_used,
        d20_roll=d20,
        total_roll=total,
        target_number=dc,
        success=passed,
        is_critical=is_critical,
        damage=0,
        outcome_label=label,
        outcome_score=score,
        explanation=explanation,
    )


def _stress_note(modifier: float, desperation: bool) -> str:
    if desperation:
        return " [Desperation: DC -2 from acute stress spike]"
    if modifier > 0:
        return f" [Stress: DC +{int(modifier)} from cognitive strain]"
    return ""
