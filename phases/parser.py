import json
import re


def _parse_phase1_clarification_action(phase1_response: str) -> tuple[bool, list[dict]]:
    raw = phase1_response.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s*```\s*$", "", raw)
    raw = raw.strip()
    if raw == "":
        return False, []

    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return False, []

        needs_supp = bool(obj.get("needs_supplementary_instruction", False))
        gaps = obj.get("logic_gaps", [])
        if not isinstance(gaps, list):
            return needs_supp, []

        results = []
        for item in gaps:
            if not isinstance(item, dict):
                continue

            gap_description = item.get("gap_description", "").strip()
            clarification_question = item.get("clarification_question", "").strip()
            if not gap_description and not clarification_question:
                continue

            results.append({
                "gap_description": gap_description,
                "clarification_question": clarification_question,
            })
        return needs_supp, results
    except json.JSONDecodeError:
        return False, []
