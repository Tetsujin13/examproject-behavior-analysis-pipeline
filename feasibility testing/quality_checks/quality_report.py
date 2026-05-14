from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any


def _load_conversation_from_raw_csv(raw_csv: Path, max_rows: int | None = None) -> list[dict[str, str]]:
    conversation: list[dict[str, str]] = []
    with raw_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for i, row in enumerate(reader):
            if max_rows is not None and i >= max_rows:
                break
            player_text = (row.get("agent_utterance") or "").strip()
            dm_text = (row.get("dm_narrative") or "").strip()
            if player_text:
                conversation.append({"role": "player", "content": player_text})
            if dm_text:
                conversation.append({"role": "dm", "content": dm_text})
    return conversation


def _resolve_max_rows(value: str) -> int | None:
    raw = (value or "").strip().lower()
    if raw in {"", "0", "all", "none", "unlimited"}:
        return None
    try:
        parsed = int(raw)
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def _to_score_0_100(value: Any) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0
    if 0 <= numeric <= 10:
        numeric *= 10
    score = int(round(numeric))
    return max(0, min(100, score))


def _render_structured_items(items: Any) -> list[str]:
    if not isinstance(items, list) or not items:
        return ["- None"]
    lines: list[str] = []
    for item in items:
        if isinstance(item, dict):
            issue = str(item.get("issue", "")).strip()
            why = str(item.get("why_it_matters", "")).strip()
            how = str(item.get("how_to_fix", "")).strip()
            example = str(item.get("example", "")).strip()
            current = str(item.get("current_behaviour", "")).strip()
            root = str(item.get("root_cause", "")).strip()
            instruction = str(item.get("suggested_instruction", "")).strip()
            if issue or why or how or example:
                lines.append(f"- Issue: {issue or 'N/A'}")
                lines.append(f"  Why it matters: {why or 'N/A'}")
                lines.append(f"  How to fix: {how or 'N/A'}")
                lines.append(f"  Example: {example or 'N/A'}")
                continue
            if current or root or instruction:
                lines.append(f"- Current behavior: {current or 'N/A'}")
                lines.append(f"  Root cause: {root or 'N/A'}")
                lines.append(f"  Suggested instruction: {instruction or 'N/A'}")
                continue
        text = str(item).strip()
        if text:
            lines.append(f"- {text}")
    return lines or ["- None"]


def _moment_lines(title: str, payload: Any) -> list[str]:
    moment = payload if isinstance(payload, dict) else {}
    quote = str(moment.get("quote", "N/A"))
    technique = str(moment.get("technique", "")).strip()
    reason = str(moment.get("reason", "N/A"))
    replicate = str(moment.get("what_to_replicate", "")).strip()
    avoid = str(moment.get("what_to_avoid", "")).strip()

    lines = [f"### {title}", "", f"> {quote}", ""]
    if technique:
        lines.append(f"Technique: {technique}")
    lines.append(f"Reason: {reason}")
    if replicate:
        lines.append(f"What to replicate: {replicate}")
    if avoid:
        lines.append(f"What to avoid: {avoid}")
    return lines


def _dimension_feedback_lines(dimension_scores: dict[str, Any], dimension_feedback: Any) -> list[str]:
    if not isinstance(dimension_feedback, dict):
        return ["Per-dimension feedback unavailable."]
    lines: list[str] = []
    for dimension, score in dimension_scores.items():
        entry = dimension_feedback.get(dimension, {})
        if not isinstance(entry, dict):
            entry = {}
        lines.extend(
            [
                f"### {dimension} ({_to_score_0_100(score)}/100)",
                "",
                f"Evidence quote: {str(entry.get('evidence_quote', 'N/A'))}",
                "",
                f"Reason: {str(entry.get('reason', 'N/A'))}",
                "",
                f"Targeted fix: {str(entry.get('targeted_fix', 'N/A'))}",
                "",
            ]
        )
    return lines


def _write_markdown_report(report: dict[str, Any], output_md: Path) -> None:
    dm = report["dm_evaluation"]
    pl = report["player_evaluation"]
    lines = [
        "# Quality Report",
        "",
        f"- Total turns evaluated: `{report['session_summary']['total_turns']}`",
        f"- DM turns: `{report['session_summary']['dm_turns']}`",
        f"- Player turns: `{report['session_summary']['player_turns']}`",
        "",
        "## DM Narrative Quality",
        f"- Overall score: `{dm['overall_score']}/10`",
        "",
        "Dimension scores:",
    ]
    lines.extend(f"- `{k}`: `{_to_score_0_100(v)}/100`" for k, v in dm["dimension_scores"].items())
    lines.extend(
        [
            "",
        ]
    )
    lines.extend(_moment_lines("Strongest Moment", dm.get("strongest_moment")))
    lines.extend(
        [
            "",
        ]
    )
    lines.extend(_moment_lines("Weakest Moment", dm.get("weakest_moment")))
    lines.extend(
        [
            "",
            "Suggested rewrite:",
            dm.get("suggested_rewrite", "N/A"),
            "",
            "Coaching notes:",
        ]
    )
    lines.extend(_render_structured_items(dm.get("coaching_notes")))
    lines.extend(
        [
            "",
            "Prompt improvement suggestions:",
        ]
    )
    lines.extend(_render_structured_items(dm.get("prompt_improvement_suggestions")))
    lines.extend(["", "## DM Dimension-by-Dimension Feedback", ""])
    lines.extend(_dimension_feedback_lines(dm.get("dimension_scores", {}), dm.get("dimension_feedback")))
    lines.extend(
        [
            "",
            "## Player Humanness",
            f"- Overall score: `{pl['overall_human_score']}/10`",
            "",
            "Dimension scores:",
        ]
    )
    lines.extend(f"- `{k}`: `{_to_score_0_100(v)}/100`" for k, v in pl["dimension_scores"].items())
    lines.extend([""])
    lines.extend(_moment_lines("Most Human Moment", pl.get("most_human_moment")))
    lines.extend([""])
    lines.extend(_moment_lines("Least Human Moment", pl.get("least_human_moment")))
    lines.extend(["", "Coaching notes:"])
    lines.extend(_render_structured_items(pl.get("coaching_notes")))
    lines.extend(["", "Prompt improvement suggestions:"])
    lines.extend(_render_structured_items(pl.get("prompt_improvement_suggestions")))
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")


def run_quality_report(raw_csv: Path, output_json: Path, output_md: Path) -> dict[str, Any]:
    from evaluator import evaluate_session

    max_rows = _resolve_max_rows(os.getenv("EXAM_QUALITY_MAX_ROWS", "0"))
    conversation = _load_conversation_from_raw_csv(raw_csv=raw_csv, max_rows=max_rows)
    if not conversation:
        return {
            "skipped": True,
            "reason": "No conversation content found in raw CSV.",
        }

    report = evaluate_session(conversation_log=conversation, save_to=str(output_json))
    _write_markdown_report(report=report, output_md=output_md)
    return {
        "skipped": False,
        "output_json": str(output_json),
        "output_md": str(output_md),
        "session_summary": report["session_summary"],
        "dm_overall_score": report["dm_evaluation"]["overall_score"],
        "player_overall_human_score": report["player_evaluation"]["overall_human_score"],
    }
