from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluator import evaluate_session


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _score_row(name: str, value: Any) -> str:
    score = _safe_int(value, 0)
    if 0 <= score <= 10:
        score *= 10
    score = max(0, min(100, score))
    return f"| {name} | {score}/100 |"


def _list_lines(items: Any) -> list[str]:
    if not isinstance(items, list):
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


def report_to_markdown(report: dict[str, Any]) -> str:
    summary = report.get("session_summary", {})
    dm = report.get("dm_evaluation", {})
    pl = report.get("player_evaluation", {})
    dm_scores = dm.get("dimension_scores", {})
    pl_scores = pl.get("dimension_scores", {})

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines: list[str] = [
        "# AI Story and Writing Assessment Report",
        "",
        f"Generated: {generated_at}",
        "",
        "## Session Summary",
        "",
        f"- Total turns: {_safe_int(summary.get('total_turns'), 0)}",
        f"- DM turns: {_safe_int(summary.get('dm_turns'), 0)}",
        f"- Player turns: {_safe_int(summary.get('player_turns'), 0)}",
        "",
        "## DM Narrative Evaluation",
        "",
        f"- Overall score: {_safe_float(dm.get('overall_score'), 0.0):.2f}/10",
        "",
        "| Dimension | Score |",
        "|---|---|",
    ]

    for key, value in dm_scores.items():
        lines.append(_score_row(str(key), value))

    strongest = dm.get("strongest_moment", {}) if isinstance(dm.get("strongest_moment"), dict) else {}
    weakest = dm.get("weakest_moment", {}) if isinstance(dm.get("weakest_moment"), dict) else {}
    lines += [
        "",
        "### Strongest Moment",
        "",
        f"> {str(strongest.get('quote', 'N/A'))}",
        "",
        f"Technique: {str(strongest.get('technique', 'N/A'))}",
        "",
        f"Reason: {str(strongest.get('reason', 'N/A'))}",
        "",
        f"What to replicate: {str(strongest.get('what_to_replicate', 'N/A'))}",
        "",
        "### Weakest Moment",
        "",
        f"> {str(weakest.get('quote', 'N/A'))}",
        "",
        f"Technique: {str(weakest.get('technique', 'N/A'))}",
        "",
        f"Reason: {str(weakest.get('reason', 'N/A'))}",
        "",
        f"What to avoid: {str(weakest.get('what_to_avoid', 'N/A'))}",
        "",
        "### Suggested Rewrite",
        "",
        str(dm.get("suggested_rewrite", "N/A")),
        "",
        "### Coaching Notes",
        "",
    ]
    lines.extend(_list_lines(dm.get("coaching_notes")))
    lines += [
        "",
        "### Prompt Improvement Suggestions",
        "",
    ]
    lines.extend(_list_lines(dm.get("prompt_improvement_suggestions")))
    lines += [
        "",
        "## DM Dimension-by-Dimension Feedback",
        "",
    ]
    dimension_feedback = dm.get("dimension_feedback", {}) if isinstance(dm.get("dimension_feedback"), dict) else {}
    for key, value in dm_scores.items():
        display_score = _safe_int(value, 0)
        if 0 <= display_score <= 10:
            display_score *= 10
        display_score = max(0, min(100, display_score))
        entry = dimension_feedback.get(key, {}) if isinstance(dimension_feedback.get(key), dict) else {}
        lines += [
            f"### {str(key)} ({display_score}/100)",
            "",
            f"Evidence quote: {str(entry.get('evidence_quote', 'N/A'))}",
            "",
            f"Reason: {str(entry.get('reason', 'N/A'))}",
            "",
            f"Targeted fix: {str(entry.get('targeted_fix', 'N/A'))}",
            "",
        ]

    lines += [
        "",
        "## Player Humanness Evaluation",
        "",
        f"- Overall human score: {_safe_float(pl.get('overall_human_score'), 0.0):.2f}/10",
        "",
        "| Dimension | Score |",
        "|---|---|",
    ]

    for key, value in pl_scores.items():
        lines.append(_score_row(str(key), value))

    most = pl.get("most_human_moment", {}) if isinstance(pl.get("most_human_moment"), dict) else {}
    least = pl.get("least_human_moment", {}) if isinstance(pl.get("least_human_moment"), dict) else {}
    lines += [
        "",
        "### Most Human Moment",
        "",
        f"> {str(most.get('quote', 'N/A'))}",
        "",
        f"Technique: {str(most.get('technique', 'N/A'))}",
        "",
        f"Reason: {str(most.get('reason', 'N/A'))}",
        "",
        f"What to replicate: {str(most.get('what_to_replicate', 'N/A'))}",
        "",
        "### Least Human Moment",
        "",
        f"> {str(least.get('quote', 'N/A'))}",
        "",
        f"Technique: {str(least.get('technique', 'N/A'))}",
        "",
        f"Reason: {str(least.get('reason', 'N/A'))}",
        "",
        f"What to avoid: {str(least.get('what_to_avoid', 'N/A'))}",
        "",
        "### Coaching Notes",
        "",
    ]
    lines.extend(_list_lines(pl.get("coaching_notes")))
    lines += [
        "",
        "### Prompt Improvement Suggestions",
        "",
    ]
    lines.extend(_list_lines(pl.get("prompt_improvement_suggestions")))
    lines.append("")
    return "\n".join(lines)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a Markdown AI story assessment report from a conversation log or JSON evaluation report."
    )
    parser.add_argument(
        "--conversation",
        type=Path,
        help="Path to JSON conversation log: list of {'role': 'dm/player', 'content': '...'}",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        help="Path to existing JSON report from evaluate_session (skips API call).",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=Path("reports") / "story_assessment_report.md",
        help="Markdown output path.",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=Path("reports") / "story_assessment_report.json",
        help="Where to save JSON report when --conversation is used.",
    )
    args = parser.parse_args()

    if not args.conversation and not args.report_json:
        parser.error("Provide --conversation or --report-json.")

    if args.conversation and args.report_json:
        parser.error("Use either --conversation or --report-json, not both.")

    if args.report_json:
        report = _load_json(args.report_json)
    else:
        conversation = _load_json(args.conversation)
        if not isinstance(conversation, list):
            raise ValueError("--conversation JSON must be a list of turn objects.")
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        report = evaluate_session(conversation_log=conversation, save_to=str(args.save_json))

    markdown = report_to_markdown(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(markdown, encoding="utf-8")
    print(f"Markdown report written: {args.out_md}")
    if args.conversation:
        print(f"JSON report written: {args.save_json}")


if __name__ == "__main__":
    main()
