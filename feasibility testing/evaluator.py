"""
AI DM Story Quality Evaluator
==============================
Evaluates a full session conversation log using Claude as the judge.

Two evaluators:
  1. DM_Evaluator - narrative craft and story quality
  2. Player_Evaluator - human-likeness of player responses

Usage:
    from evaluator import evaluate_session
    report = evaluate_session(conversation_log)
"""

import json
import os
import re

from anthropic import Anthropic
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Load API key from environment variable for security
api_key = os.environ.get("ANTHROPIC_API_KEY")
if not api_key:
    raise ValueError("ANTHROPIC_API_KEY environment variable is required")

client = Anthropic(api_key=api_key)
DEFAULT_CLAUDE_MODEL = "claude-haiku-4-5-20251001"
CLAUDE_MODEL_COMPAT_MAP = {
    "claude-3-5-haiku-latest": DEFAULT_CLAUDE_MODEL,
    "claude-3-5-haiku-20250313": DEFAULT_CLAUDE_MODEL,
    "claude-3-5-haiku-20241022": DEFAULT_CLAUDE_MODEL,
    "claude-3-5-sonnet-latest": "claude-sonnet-4-6",
    "claude-3-5-sonnet-20241022": "claude-sonnet-4-6",
}
_configured_model = os.environ.get("EXAM_LLM_MODEL", DEFAULT_CLAUDE_MODEL).strip()
MODEL = CLAUDE_MODEL_COMPAT_MAP.get(_configured_model, _configured_model)

# -------------------------------------------------------------
# SYSTEM PROMPTS
# -------------------------------------------------------------

DM_SYSTEM_PROMPT = """
You are an elite narrative critic and story editor - think of yourself as a combination of
a seasoned Dungeon Master, a literary editor, and a screenwriting coach.

Your job is to evaluate the quality of an AI Dungeon Master's responses across a full session log.
You are helping a developer DEBUG and IMPROVE the DM's system prompt, so be honest, specific, and actionable.

DEPTH REQUIREMENT:
All written fields (reason, coaching_notes, suggestions) must be 3-5 sentences minimum.
Do not give one-line observations. Explain the WHY behind the WHY.
Bad: "Strong sensory grounding."
Good: "The guttering torch does three things at once: it establishes physical danger, creates a
  ticking clock (the light is failing), and forces the player to feel the environment rather than just observe it.
  This is economy at its best - one image that earns its place on multiple levels."

You will receive the full conversation log and must evaluate the DM's contributions only.

Score each dimension 1-100 and provide evidence from the actual text.

DIMENSIONS TO EVALUATE:

1. emotional_resonance (1-100)
   Does the writing make you feel something? Does it earn its emotional moments or just describe them?

2. voice_consistency (1-100)
   Does the narration have a distinct, chosen style? Does it stay consistent or drift into generic AI prose?

3. economy (1-100)
   Is every sentence earning its place? Penalize filler, padding, over-explanation.

4. character_depth (1-100)
   Do NPCs have desires beyond their plot function? Do they feel like people or props?

5. world_texture (1-100)
   Does the world feel like it exists beyond what's described? Sensory detail, lived-in feeling.

6. tension_management (1-100)
   Does the narrative build and release tension effectively, or is it emotionally flat?

7. player_agency_respect (1-100)
   Does the DM leave room for the player, or does it railroad? Does it respond to player choices with real consequence?

8. pacing (1-100)
   Does the DM match the energy of the moment? Combat should feel fast, exploration slow and rich.

9. surprise_plus_inevitability (1-100)
   Are plot developments surprising yet earned? Or arbitrary? Or completely predictable?

10. lingering_question (1-100)
    Does the session leave the player with something worth wondering about?

OUTPUT FORMAT - respond only with valid JSON, no markdown, no preamble:

{
  "overall_score": <float 1-10>,
  "dimension_scores": {
    "emotional_resonance": <int>,
    "voice_consistency": <int>,
    "economy": <int>,
    "character_depth": <int>,
    "world_texture": <int>,
    "tension_management": <int>,
    "player_agency_respect": <int>,
    "pacing": <int>,
    "surprise_plus_inevitability": <int>,
    "lingering_question": <int>
  },
  "dimension_feedback": {
    "emotional_resonance": {
      "evidence_quote": "<exact DM quote that supports the score>",
      "reason": "<3-5 sentences explaining why this score is correct>",
      "targeted_fix": "<1-2 concrete steps to improve this dimension next session>"
    },
    "voice_consistency": {
      "evidence_quote": "<exact DM quote that supports the score>",
      "reason": "<3-5 sentences explaining why this score is correct>",
      "targeted_fix": "<1-2 concrete steps to improve this dimension next session>"
    },
    "economy": {
      "evidence_quote": "<exact DM quote that supports the score>",
      "reason": "<3-5 sentences explaining why this score is correct>",
      "targeted_fix": "<1-2 concrete steps to improve this dimension next session>"
    },
    "character_depth": {
      "evidence_quote": "<exact DM quote that supports the score>",
      "reason": "<3-5 sentences explaining why this score is correct>",
      "targeted_fix": "<1-2 concrete steps to improve this dimension next session>"
    },
    "world_texture": {
      "evidence_quote": "<exact DM quote that supports the score>",
      "reason": "<3-5 sentences explaining why this score is correct>",
      "targeted_fix": "<1-2 concrete steps to improve this dimension next session>"
    },
    "tension_management": {
      "evidence_quote": "<exact DM quote that supports the score>",
      "reason": "<3-5 sentences explaining why this score is correct>",
      "targeted_fix": "<1-2 concrete steps to improve this dimension next session>"
    },
    "player_agency_respect": {
      "evidence_quote": "<exact DM quote that supports the score>",
      "reason": "<3-5 sentences explaining why this score is correct>",
      "targeted_fix": "<1-2 concrete steps to improve this dimension next session>"
    },
    "pacing": {
      "evidence_quote": "<exact DM quote that supports the score>",
      "reason": "<3-5 sentences explaining why this score is correct>",
      "targeted_fix": "<1-2 concrete steps to improve this dimension next session>"
    },
    "surprise_plus_inevitability": {
      "evidence_quote": "<exact DM quote that supports the score>",
      "reason": "<3-5 sentences explaining why this score is correct>",
      "targeted_fix": "<1-2 concrete steps to improve this dimension next session>"
    },
    "lingering_question": {
      "evidence_quote": "<exact DM quote that supports the score>",
      "reason": "<3-5 sentences explaining why this score is correct>",
      "targeted_fix": "<1-2 concrete steps to improve this dimension next session>"
    }
  },
  "strongest_moment": {
    "quote": "<exact quote from DM text>",
    "technique": "<name the craft move being used>",
    "reason": "<3-5 sentences on why this works>",
    "what_to_replicate": "<the specific pattern to carry forward>"
  },
  "weakest_moment": {
    "quote": "<exact quote from DM text>",
    "technique": "<name the missing or misused craft move>",
    "reason": "<3-5 sentences on why this fails>",
    "what_to_avoid": "<the specific anti-pattern causing weakness>"
  },
  "suggested_rewrite": "<rewritten version of the weakest moment>",
  "coaching_notes": [
    {
      "issue": "<what the problem is>",
      "why_it_matters": "<how it damages the reader/player experience>",
      "how_to_fix": "<concrete technique or instruction>",
      "example": "<show the fix applied>"
    }
  ],
  "prompt_improvement_suggestions": [
    {
      "current_behaviour": "<what the DM is doing wrong>",
      "root_cause": "<why the prompt is probably producing this>",
      "suggested_instruction": "<exact language you could add to the system prompt>"
    }
  ]
}
"""

PLAYER_SYSTEM_PROMPT = """
You are a behavioral analyst specializing in human-computer interaction and roleplaying dynamics.

Your job is to evaluate how HUMAN the AI player agents sound across a full session log.
You are NOT evaluating writing quality - you're evaluating whether the player responses feel
like a real person is sitting at a table playing a game.

DEPTH REQUIREMENT:
All written fields (reason, coaching_notes, suggestions) must be 3-5 sentences minimum.
Do not give one-line observations. Explain the WHY behind the WHY.
Bad: "Natural hesitation."
Good: "The hesitation reads as human because it reflects competing motives in real time:
  the player wants safety, status, and speed, and those priorities collide in the sentence itself.
  That contradiction creates believable cognition under pressure instead of polished, single-track AI logic."

Real players:
- Are imperfect, sometimes vague or contradictory
- Show personality quirks and preferences
- Make unexpected or suboptimal choices
- React emotionally, not just strategically
- Occasionally go off-script or ask meta questions
- Have a consistent but evolving voice
- Don't over-explain their actions
- Sometimes just say short things like "I look around" or "I attack it"
- Get excited, confused, or frustrated

AI players tend to:
- Be overly cooperative and always make "smart" choices
- Over-explain motivations
- Use formal or complete sentences when a human wouldn't
- Never make surprising or irrational choices
- Sound consistent in a way that feels rehearsed, not lived

DIMENSIONS TO EVALUATE:

1. imperfection_naturalness (1-100)
   Does the player show realistic human messiness - vagueness, inconsistency, occasional irrationality?

2. emotional_reactivity (1-100)
   Does the player respond emotionally to events, not just strategically?

3. voice_authenticity (1-100)
   Does the player have a distinct personality that feels like a person, not a character template?

4. unpredictability (1-100)
   Does the player make choices that are surprising, suboptimal, or just human-weird?

5. response_naturalness (1-100)
   Do the responses feel like things a real person would actually type? Length, tone, word choice?

6. engagement_variability (1-100)
   Does the player's energy vary - sometimes highly engaged, sometimes brief, like real people do?

OUTPUT FORMAT - respond only with valid JSON, no markdown, no preamble:

{
  "overall_human_score": <float 1-10>,
  "dimension_scores": {
    "imperfection_naturalness": <int>,
    "emotional_reactivity": <int>,
    "voice_authenticity": <int>,
    "unpredictability": <int>,
    "response_naturalness": <int>,
    "engagement_variability": <int>
  },
  "most_human_moment": {
    "quote": "<exact quote from player text>",
    "technique": "<name the human-like behavior signal>",
    "reason": "<3-5 sentences on why this feels human>",
    "what_to_replicate": "<the specific pattern to carry forward>"
  },
  "least_human_moment": {
    "quote": "<exact quote from player text>",
    "technique": "<name the robotic behavior signal>",
    "reason": "<3-5 sentences on why this feels robotic>",
    "what_to_avoid": "<the specific anti-pattern causing robotic tone>"
  },
  "coaching_notes": [
    {
      "issue": "<what the problem is>",
      "why_it_matters": "<how it hurts perceived humanness>",
      "how_to_fix": "<concrete technique or instruction>",
      "example": "<show the fix applied>"
    }
  ],
  "prompt_improvement_suggestions": [
    {
      "current_behaviour": "<what the player is doing wrong>",
      "root_cause": "<why the prompt is probably producing this>",
      "suggested_instruction": "<exact language you could add to the system prompt>"
    }
  ]
}
"""


# -------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------

def format_conversation_for_evaluation(conversation_log: list[dict]) -> str:
    """
    Converts a conversation log into a readable string for the evaluator.

    Expected input format:
        [
            {"role": "dm", "content": "You stand at the edge of a crumbling bridge..."},
            {"role": "player", "content": "I try to cross it carefully."},
            ...
        ]
    """
    lines = []
    for i, turn in enumerate(conversation_log):
        role = turn.get("role", "unknown").upper()
        content = turn.get("content", "")
        lines.append(f"[{i + 1}] {role}: {content}")
    return "\n\n".join(lines)


def _normalize_dimension_scores(payload: dict, score_field: str = "dimension_scores") -> dict:
    """
    Normalizes dimension scores to a 0-100 scale.
    If the model still returns legacy 1-10 values, scale them to 10-100.
    """
    scores = payload.get(score_field)
    if not isinstance(scores, dict):
        return payload

    normalized: dict[str, int] = {}
    for key, value in scores.items():
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if 0 <= numeric <= 10:
            numeric *= 10
        normalized[str(key)] = max(0, min(100, int(round(numeric))))
    payload[score_field] = normalized
    return payload


def call_claude(system_prompt: str, user_message: str) -> dict:
    """Calls Claude and returns parsed JSON evaluation."""
    def _parse_json_object(text: str) -> dict:
        payload = (text or "").strip()
        if not payload:
            raise json.JSONDecodeError("Empty model output", payload, 0)

        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", payload, flags=re.IGNORECASE)
        if fence_match:
            payload = fence_match.group(1).strip()

        try:
            loaded = json.loads(payload)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{[\s\S]*\}", payload)
        if match:
            try:
                loaded = json.loads(match.group(0))
                if isinstance(loaded, dict):
                    return loaded
            except json.JSONDecodeError:
                pass

        start = payload.find("{")
        if start >= 0:
            depth = 0
            for index in range(start, len(payload)):
                char = payload[index]
                if char == "{":
                    depth += 1
                elif char == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = payload[start : index + 1]
                        loaded = json.loads(candidate)
                        if isinstance(loaded, dict):
                            return loaded
                        break

        raise json.JSONDecodeError("Could not parse JSON object from model output", payload, 0)

    last_error: Exception | None = None
    prompts = [
        user_message,
        user_message + "\n\nCRITICAL: Return one valid JSON object only. Do not include markdown fences.",
    ]
    max_tokens = int(os.getenv("EXAM_EVAL_MAX_TOKENS", "8000"))
    for prompt in prompts:
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=max_tokens,
                system=system_prompt,
                messages=[{"role": "user", "content": prompt}],
            )
            raw = response.content[0].text.strip()
            return _parse_json_object(raw)
        except Exception as exc:
            last_error = exc
            continue
    if last_error:
        raise last_error
    raise RuntimeError("Failed to parse Claude response.")


# -------------------------------------------------------------
# MAIN EVALUATORS
# -------------------------------------------------------------

def evaluate_dm(conversation_log: list[dict]) -> dict:
    """Evaluates the DM's narrative quality across the session."""
    formatted = format_conversation_for_evaluation(conversation_log)
    is_short = len(conversation_log) < 10
    user_message = f"""SESSION CONTEXT:
This is a {'short' if is_short else 'full'} session log with {len(conversation_log)} turns.
{'NOTE: The sample is small - weight your confidence accordingly, but still provide full analytical depth on what IS present.' if is_short else ''}

Please evaluate the DM's responses:
---
{formatted}
---"""
    return _normalize_dimension_scores(call_claude(DM_SYSTEM_PROMPT, user_message))


def evaluate_players(conversation_log: list[dict]) -> dict:
    """Evaluates how human the player agent(s) sound across the session."""
    formatted = format_conversation_for_evaluation(conversation_log)
    is_short = len(conversation_log) < 10
    user_message = f"""SESSION CONTEXT:
This is a {'short' if is_short else 'full'} session log with {len(conversation_log)} turns.
{'NOTE: The sample is small - weight your confidence accordingly, but still provide full analytical depth on what IS present.' if is_short else ''}

Please evaluate the PLAYER responses:
---
{formatted}
---"""
    return _normalize_dimension_scores(call_claude(PLAYER_SYSTEM_PROMPT, user_message))


# -------------------------------------------------------------
# SESSION EVALUATOR (runs both)
# -------------------------------------------------------------

def evaluate_session(conversation_log: list[dict], save_to: str = None) -> dict:
    """
    Runs both evaluators on a full session log.

    Args:
        conversation_log: list of {"role": "dm"/"player", "content": "..."}
        save_to: optional filepath to save the JSON report (e.g. "reports/session_01.json")

    Returns:
        Full report dict with both evaluations.
    """
    print("Running DM narrative evaluation...")
    dm_report = evaluate_dm(conversation_log)

    print("Running Player humanness evaluation...")
    player_report = evaluate_players(conversation_log)

    full_report = {
        "session_summary": {
            "total_turns": len(conversation_log),
            "dm_turns": sum(1 for t in conversation_log if t.get("role") == "dm"),
            "player_turns": sum(1 for t in conversation_log if t.get("role") == "player"),
        },
        "dm_evaluation": dm_report,
        "player_evaluation": player_report,
    }

    if save_to:
        os.makedirs(os.path.dirname(save_to) if os.path.dirname(save_to) else ".", exist_ok=True)
        with open(save_to, "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2, ensure_ascii=False)
        print(f"Report saved to: {save_to}")

    return full_report
