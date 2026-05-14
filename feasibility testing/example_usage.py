"""
example_usage.py
================
Shows how to use the evaluator with a sample session log.
Run this to test your setup.
"""

from evaluator import evaluate_session

sample_session = [
    {
        "role": "dm",
        "content": (
            "The village of Ashford sits quiet under a bruised sky. "
            "You arrive as the last cart of the day rattles through the gate - "
            "the driver won't meet your eyes. The inn ahead is warm, lit from within, "
            "but the sign above the door has been recently repainted. Someone scratched "
            "through the old name. You can still read it if you try: The Silver Fox. "
            "Now it just says: Rooms."
        ),
    },
    {
        "role": "player",
        "content": "I go inside and order an ale. Maybe ask the innkeeper what happened to the old name.",
    },
    {
        "role": "dm",
        "content": (
            "The common room is half-empty for a Friday. An old man stares into his cup. "
            "Two farmers speak in low voices that stop when you enter. "
            "The innkeeper - a broad woman with flour on her apron and something careful in her eyes - "
            "slides a tankard across the bar without being asked. "
            "'Sign? Paint peels,' she says. 'What else do you need to know?'"
        ),
    },
    {
        "role": "player",
        "content": "I lean in and say quietly: 'I'm not from the guild. I'm just passing through. But I can tell when a town is scared.'",
    },
    {
        "role": "dm",
        "content": (
            "She doesn't answer right away. Wipes the bar. Wipes it again. "
            "When she finally looks at you, it's the look of someone calculating how much the truth costs. "
            "'There's a boy missing,' she says. 'Third one this season. "
            "Constable says they ran off to the city.' "
            "She pauses. 'Constable's wrong.'"
        ),
    },
    {
        "role": "player",
        "content": "I ask her name and tell her mine. Then: 'Tell me about the first boy.'",
    },
]


def _score_0_100(value: object) -> int:
    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        return 0
    if 0 <= score <= 10:
        score *= 10
    return max(0, min(100, score))


def _print_structured_list(items: list[object]) -> None:
    for item in items:
        if isinstance(item, dict):
            issue = item.get("issue")
            why = item.get("why_it_matters")
            how = item.get("how_to_fix")
            ex = item.get("example")
            current = item.get("current_behaviour")
            root = item.get("root_cause")
            instruction = item.get("suggested_instruction")
            if issue or why or how or ex:
                print(f"  - Issue: {issue}")
                print(f"    Why: {why}")
                print(f"    Fix: {how}")
                print(f"    Example: {ex}")
                continue
            if current or root or instruction:
                print(f"  - Current behavior: {current}")
                print(f"    Root cause: {root}")
                print(f"    Suggested instruction: {instruction}")
                continue
        print(f"  - {item}")


def print_report(report: dict) -> None:
    print("\n" + "=" * 70)
    print("SESSION EVALUATION REPORT")
    print("=" * 70)

    summary = report["session_summary"]
    print(f"\nSession: {summary['total_turns']} turns ({summary['dm_turns']} DM / {summary['player_turns']} Player)")

    dm = report["dm_evaluation"]
    print("\n" + "-" * 70)
    print(f"DM NARRATIVE QUALITY - Overall: {dm['overall_score']}/10")
    print("-" * 70)

    print("\nDimension Scores:")
    for dim, score in dm["dimension_scores"].items():
        print(f"  {dim:<30} {_score_0_100(score)}/100")

    strongest = dm.get("strongest_moment", {})
    weakest = dm.get("weakest_moment", {})
    print("\nStrongest Moment:")
    print(f"  \"{strongest.get('quote', 'N/A')}\"")
    print(f"  Technique: {strongest.get('technique', 'N/A')}")
    print(f"  Reason: {strongest.get('reason', 'N/A')}")
    print(f"  Replicate: {strongest.get('what_to_replicate', 'N/A')}")

    print("\nWeakest Moment:")
    print(f"  \"{weakest.get('quote', 'N/A')}\"")
    print(f"  Technique: {weakest.get('technique', 'N/A')}")
    print(f"  Reason: {weakest.get('reason', 'N/A')}")
    print(f"  Avoid: {weakest.get('what_to_avoid', 'N/A')}")

    print("\nSuggested Rewrite:")
    print(f"  {dm.get('suggested_rewrite', 'N/A')}")

    print("\nCoaching Notes:")
    _print_structured_list(dm.get("coaching_notes", []))

    print("\nPrompt Improvement Suggestions:")
    _print_structured_list(dm.get("prompt_improvement_suggestions", []))

    pl = report["player_evaluation"]
    print("\n" + "-" * 70)
    print(f"PLAYER HUMANNESS - Overall: {pl['overall_human_score']}/10")
    print("-" * 70)

    print("\nDimension Scores:")
    for dim, score in pl["dimension_scores"].items():
        print(f"  {dim:<30} {_score_0_100(score)}/100")

    most = pl.get("most_human_moment", {})
    least = pl.get("least_human_moment", {})
    print("\nMost Human Moment:")
    print(f"  \"{most.get('quote', 'N/A')}\"")
    print(f"  Technique: {most.get('technique', 'N/A')}")
    print(f"  Reason: {most.get('reason', 'N/A')}")
    print(f"  Replicate: {most.get('what_to_replicate', 'N/A')}")

    print("\nLeast Human Moment:")
    print(f"  \"{least.get('quote', 'N/A')}\"")
    print(f"  Technique: {least.get('technique', 'N/A')}")
    print(f"  Reason: {least.get('reason', 'N/A')}")
    print(f"  Avoid: {least.get('what_to_avoid', 'N/A')}")

    print("\nCoaching Notes:")
    _print_structured_list(pl.get("coaching_notes", []))

    print("\nPrompt Improvement Suggestions:")
    _print_structured_list(pl.get("prompt_improvement_suggestions", []))
    print("\n" + "=" * 70)


if __name__ == "__main__":
    report = evaluate_session(conversation_log=sample_session, save_to="reports/example_session.json")
    print_report(report)
