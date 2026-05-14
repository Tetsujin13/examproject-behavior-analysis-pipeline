from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DimensionScore:
    name: str
    score_0_100: int
    rationale: list[str]
    evidence: list[str]
    improvements: list[str]


def _to_int(value: str, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _load_rows(raw_csv: Path) -> list[dict[str, str]]:
    with raw_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [dict(row) for row in reader]
    rows.sort(key=lambda r: (r.get("session_id", ""), _to_int(r.get("turn_index", "0")), _to_int(r.get("turn_id", "0"))))
    return rows


def _sample(rows: list[dict[str, str]], field: str, pattern: str, limit: int = 3) -> list[str]:
    out: list[str] = []
    rx = re.compile(pattern, flags=re.IGNORECASE)
    for row in rows:
        text = row.get(field, "")
        if rx.search(text):
            snippet = " ".join(text.split())[:220]
            out.append(f"{row.get('session_id','')}#t{row.get('turn_index','?')}: {snippet}")
            if len(out) >= limit:
                break
    return out


def _sentence_stats(dm_texts: list[str]) -> tuple[int, float]:
    total_sentences = 0
    malformed = 0
    for text in dm_texts:
        total_sentences += max(1, len([s for s in re.split(r"[.!?]\s+", text) if s.strip()]))
        malformed += len(re.findall(r"\.\.|,,|!!\!| \.| \,", text))
    malformed_ratio = (malformed / total_sentences) if total_sentences else 0.0
    return total_sentences, malformed_ratio


def _coherence(rows: list[dict[str, str]]) -> DimensionScore:
    dm = [r.get("dm_narrative", "") for r in rows]
    continuity = sum(bool(re.search(r"\bA moment ago, you chose to\b", t)) for t in dm)
    bridge = sum(bool(re.search(r"\bbefore|aftermath|pressure point|calls for you|drags your attention\b", t, flags=re.IGNORECASE)) for t in dm)
    questions = sum(t.strip().endswith("SCENE_META_JSON_END") for t in dm)  # row text has meta stripped before save
    # stored narratives end with question in body; detect directly:
    question_prompts = sum(bool(re.search(r"\bWhat do you do next\?\s*$", t.strip())) for t in dm)
    abrupt = 0
    weak_situation_setup = 0
    hard_fail_fragments = 0
    prev_dp = None
    for row in rows:
        dm_text = row.get("dm_narrative", "")
        dp = row.get("decision_point", "")
        if prev_dp and dp != prev_dp:
            if not re.search(r"\bbefore|aftermath|corner of the district|pressure|spill|window|aftermath\b", dm_text, flags=re.IGNORECASE):
                abrupt += 1
        has_where = bool(re.search(r"\bYou are in\b|\bat\b|\bnear\b|\bsquare\b|\bgate\b|\bstreet\b|\bwarehouse\b", dm_text, flags=re.IGNORECASE))
        has_who = bool(re.search(r"Captain|Sister|Councillor|guard|crowd|bystander|witness", dm_text, flags=re.IGNORECASE))
        has_trigger = bool(re.search(r"\bMoments ago\b|\bwhen\b|\bbecause\b|\bafter\b|\btrigger\b", dm_text, flags=re.IGNORECASE))
        if not (has_where and has_who and has_trigger):
            weak_situation_setup += 1
        if re.search(r"\bThere is no spare second left in the room\b|\bAt the heart of it:\b", dm_text, flags=re.IGNORECASE):
            hard_fail_fragments += 1
        prev_dp = dp

    score = 100
    if continuity < len(rows):
        score -= (len(rows) - continuity) * 2
    if bridge < len(rows) * 0.9:
        score -= 10
    if question_prompts < len(rows):
        score -= 20
    if abrupt > 0:
        score -= min(30, abrupt * 8)
    if weak_situation_setup > 0:
        score -= min(40, weak_situation_setup * 4)
    if hard_fail_fragments > 0:
        score -= min(80, hard_fail_fragments * 20)
    score = max(0, min(100, score))

    return DimensionScore(
        name="Coherence",
        score_0_100=score,
        rationale=[
            f"Continuity callbacks: {continuity}/{len(rows)} turns.",
            f"Bridge language presence: {bridge}/{len(rows)} turns.",
            f"Prompt closure ('What do you do next?'): {question_prompts}/{len(rows)} turns.",
            f"Abrupt unbridged decision-point shifts: {abrupt}.",
            f"Weak situation setup turns (missing where/who/trigger): {weak_situation_setup}.",
            f"Hard-fail fragment markers found: {hard_fail_fragments}.",
        ],
        evidence=_sample(rows, "dm_narrative", r"A moment ago, you chose to|Moments ago|because|after|What do you do next\?|You are in", limit=5),
        improvements=[
            "Require one unresolved-thread callback at every challenge transition.",
            "Add causal bridge when decision_point changes and prior outcome was failure.",
        ],
    )


def _consistency(rows: list[dict[str, str]]) -> DimensionScore:
    dm = [r.get("dm_narrative", "") for r in rows]
    agent = [r.get("agent_utterance", "") for r in rows]
    dm_name_hits = sum(bool(re.search(r"^The Narrator:", t.strip())) for t in dm)
    npc_quotes = sum(t.count('"') >= 2 for t in dm)
    tone_breaks = sum(bool(re.search(r"\b(system|pipeline|dataset|internal logic|ruleset:)\b", t, flags=re.IGNORECASE)) for t in dm)
    contradiction_like = sum(bool(re.search(r"\bI decide to\b", t) and re.search(r"\bI cannot decide\b", t)) for t in agent)
    repeated_decision_pairs = 0
    for i in range(1, len(agent)):
        prev_match = re.search(r"\bI decide to\s+([^.?!]+)", agent[i - 1], flags=re.IGNORECASE)
        curr_match = re.search(r"\bI decide to\s+([^.?!]+)", agent[i], flags=re.IGNORECASE)
        if prev_match and curr_match:
            if prev_match.group(1).strip().lower() == curr_match.group(1).strip().lower():
                repeated_decision_pairs += 1
    # Setting consistency can be carried by place terms or recurring in-world actors.
    setting_anchor = sum(
        bool(
            re.search(
                r"\bMerrow|district|watch|ledger|convoy|council|captain|sister|councillor|dock|chapel\b",
                t,
                flags=re.IGNORECASE,
            )
        )
        for t in dm
    )

    score = 100
    if dm_name_hits < len(dm):
        score -= 10
    if npc_quotes < len(dm) * 0.8:
        score -= 12
    if tone_breaks > 0:
        score -= min(30, tone_breaks * 10)
    if contradiction_like > 0:
        score -= min(20, contradiction_like * 8)
    if repeated_decision_pairs >= 2:
        score -= min(35, repeated_decision_pairs * 7)
    if setting_anchor < len(dm) * 0.95:
        score -= 10
    score = max(0, min(100, score))

    return DimensionScore(
        name="Consistency",
        score_0_100=score,
        rationale=[
            f"Stable narrator identity turns: {dm_name_hits}/{len(dm)}.",
            f"NPC dialogue-rich turns: {npc_quotes}/{len(dm)}.",
            f"Meta/tone breaks: {tone_breaks}.",
            f"Setting-anchor turns: {setting_anchor}/{len(dm)}.",
            f"Apparent self-contradictory agent clauses: {contradiction_like}.",
            f"Consecutive identical decision clauses: {repeated_decision_pairs}.",
        ],
        evidence=_sample(rows, "dm_narrative", r"The Narrator:|Merrow|ledger|convoy|council|watch", limit=5),
        improvements=[
            "Track NPC emotional state per scene and enforce voice continuity.",
            "Inject setting anchors in any turn that currently lacks place/social references.",
        ],
    )


def _fluency(rows: list[dict[str, str]]) -> DimensionScore:
    dm = [r.get("dm_narrative", "") for r in rows]
    agent = [r.get("agent_utterance", "") for r in rows]
    _, malformed_dm = _sentence_stats(dm)
    _, malformed_agent = _sentence_stats(agent)
    malformed = malformed_dm + malformed_agent
    overlong = sum(len(t.split()) > 420 for t in dm)
    too_short = sum(len(t.split()) < 80 for t in dm)
    # Newlines and paragraph breaks are intentional; only flag spacing artifacts inside lines.
    odd_spacing = 0
    for text in dm + agent:
        linewise = text.replace("\r", "")
        if re.search(r"[ \t]{2,}| \.| ,| \?| \!", linewise):
            odd_spacing += 1

    score = 100
    if malformed > 0.015:
        score -= 24
    elif malformed > 0.008:
        score -= 12
    if overlong > 0:
        score -= min(10, overlong * 2)
    if too_short > 0:
        score -= min(10, too_short * 2)
    if odd_spacing > 0:
        score -= min(20, odd_spacing)
    score = max(0, min(100, score))

    return DimensionScore(
        name="Fluency",
        score_0_100=score,
        rationale=[
            f"Malformed punctuation ratio (DM+agent): {malformed:.3f}.",
            f"Overlong DM turns (>420 words): {overlong}.",
            f"Too-short DM turns (<80 words): {too_short}.",
            f"Odd spacing/punctuation artifacts: {odd_spacing}.",
        ],
        evidence=_sample(rows, "agent_utterance", r"\.\.| \.| ,| \?| \!", limit=5),
        improvements=[
            "Apply final prose normalizer to collapse punctuation artifacts.",
            "Enforce soft turn length bounds with sentence-level truncation guards.",
        ],
    )


def _relevance(rows: list[dict[str, str]], scenario_id: str) -> DimensionScore:
    dm = [r.get("dm_narrative", "") for r in rows]
    scenario_terms = {
        "ledger_crisis_legacy": r"\bMerrow|ledger|ration|queue|convoy|council|district\b",
        "ash_below_chapel": r"\bchapel|ward|infirmary|ritual|doctrine|archive\b",
        "quiet_accord": r"\baccord|ratification|inspection|memo|delegate|leak\b",
        "lantern_shift": r"\bdock|shift|dispatch|storm|relief crew|route\b",
    }.get(scenario_id, r"\bscene|district|objective\b")
    term_hits = sum(bool(re.search(scenario_terms, t, flags=re.IGNORECASE)) for t in dm)
    free_choice = sum(bool(re.search(r"\bYou are free|free to choose|not locked to menu|define your own\b", t, flags=re.IGNORECASE)) for t in dm)
    roll_presence = sum(bool(re.search(r"\broll lands now\b", t, flags=re.IGNORECASE)) for t in dm)
    decision_alignment = sum(bool(r.get("decision_point", "")) for r in rows)

    score = 100
    if term_hits < len(dm):
        score -= (len(dm) - term_hits) * 2
    if free_choice < len(dm):
        score -= (len(dm) - free_choice) * 3
    if roll_presence < len(dm):
        score -= (len(dm) - roll_presence) * 2
    if decision_alignment < len(rows):
        score -= 10
    score = max(0, min(100, score))

    return DimensionScore(
        name="Relevance",
        score_0_100=score,
        rationale=[
            f"Scenario-term anchored turns: {term_hits}/{len(dm)}.",
            f"Free-choice framing turns: {free_choice}/{len(dm)}.",
            f"Roll narration turns: {roll_presence}/{len(dm)}.",
            f"Rows with decision-point mapping: {decision_alignment}/{len(rows)}.",
        ],
        evidence=_sample(rows, "dm_narrative", scenario_terms + r"|You are free|roll lands now", limit=5),
        improvements=[
            "Tie free-choice prompt wording to immediate scene entities for stronger prompt adherence.",
            "Force scenario-term anchor insertion when missing for a turn.",
        ],
    )


def _engagement(rows: list[dict[str, str]]) -> DimensionScore:
    dm = [r.get("dm_narrative", "") for r in rows]
    sensory = sum(bool(re.search(r"\bsmell|sound|clang|mud|ink|lamp|breath|cold|mist|shouts|voices\b", t, flags=re.IGNORECASE)) for t in dm)
    emotional = sum(bool(re.search(r"\bfear|panic|relief|shame|anger|trust|strain|urgency|hesitate\b", t, flags=re.IGNORECASE)) for t in dm)
    dialogue = sum(t.count('"') >= 2 for t in dm)
    action_diversity = len({r.get("action_type", "") for r in rows if r.get("action_type", "")})
    prompt_questions = sum(bool(re.search(r"\?$", t.strip())) for t in dm)

    score = 100
    if sensory < len(dm) * 0.85:
        score -= 12
    if emotional < len(dm) * 0.85:
        score -= 12
    if dialogue < len(dm) * 0.8:
        score -= 12
    if action_diversity < 4:
        score -= 18
    if prompt_questions < len(dm):
        score -= 10
    score = max(0, min(100, score))

    return DimensionScore(
        name="Engagement",
        score_0_100=score,
        rationale=[
            f"Sensory-rich turns: {sensory}/{len(dm)}.",
            f"Emotion-bearing turns: {emotional}/{len(dm)}.",
            f"Dialogue-bearing turns: {dialogue}/{len(dm)}.",
            f"Action diversity count: {action_diversity}.",
            f"Question-ended turns: {prompt_questions}/{len(dm)}.",
        ],
        evidence=_sample(rows, "dm_narrative", r"smell|clang|fear|panic|trust|\".+?\"|What do you do next\?", limit=5),
        improvements=[
            "Increase bystander and secondary NPC lines during high-crowd scenes.",
            "Inject micro-reveals after failed rolls to keep curiosity alive.",
        ],
    )


def _write_markdown(
    output_md: Path,
    scenario_id: str,
    run_id: str,
    dimensions: list[DimensionScore],
    strict_pass: bool,
) -> None:
    lines: list[str] = []
    lines.append("# Human Quality Review")
    lines.append("")
    lines.append(f"- Scenario: `{scenario_id}`")
    lines.append(f"- Run: `{run_id}`")
    lines.append(f"- Strict pass mode: `{strict_pass}` (all dimensions must be 100)")
    lines.append("")
    for dim in dimensions:
        lines.append(f"## {dim.name}: {dim.score_0_100}/100")
        lines.append("")
        lines.append("Rationale:")
        for item in dim.rationale:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("Evidence:")
        for item in dim.evidence:
            lines.append(f"- {item}")
        lines.append("")
        lines.append("Improvements:")
        for item in dim.improvements:
            lines.append(f"- {item}")
        lines.append("")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def run_quality_review(
    raw_csv: Path,
    story_summary_md: Path,
    personas_path: Path,
    dm_persona_path: Path,
    output_json: Path,
    output_md: Path,
    scenario_id: str,
    run_id: str,
) -> dict[str, Any]:
    rows = _load_rows(raw_csv)
    _ = story_summary_md.exists()
    _ = personas_path.exists()
    _ = dm_persona_path.exists()

    dimensions = [
        _coherence(rows),
        _consistency(rows),
        _fluency(rows),
        _relevance(rows, scenario_id=scenario_id),
        _engagement(rows),
    ]
    strict_pass = all(d.score_0_100 == 100 for d in dimensions)
    result = {
        "scenario_id": scenario_id,
        "run_id": run_id,
        "strict_pass_required": "all_dimensions_100",
        "strict_pass": strict_pass,
        "dimensions": [
            {
                "name": d.name,
                "score_0_100": d.score_0_100,
                "rationale": d.rationale,
                "evidence": d.evidence,
                "improvements": d.improvements,
            }
            for d in dimensions
        ],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    _write_markdown(
        output_md=output_md,
        scenario_id=scenario_id,
        run_id=run_id,
        dimensions=dimensions,
        strict_pass=strict_pass,
    )
    return {
        "strict_pass": strict_pass,
        "scores": {d.name.lower(): d.score_0_100 for d in dimensions},
        "output_json": str(output_json),
        "output_md": str(output_md),
    }
