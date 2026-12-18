

from __future__ import annotations

import json
import re
from typing import Any






_PROMPT_TEMPLATE = """Inspect the reference code. Answer the sub-question about what business rule to apply.

Schema:
{schema}

Sub-question: {sub_question}
Original question: {question}
Reference code:
{gold_code}

Output (strict JSON, no markdown):
{{
    "answer": "YES | NO",
    "condition": "The business rule that SHOULD be applied (semantic, no code)",
    "confidence": "confirmed | absent | ambiguous"
}}

answer = YES: the sub-question's response is correct. condition = that response.
answer = NO: the sub-question's response is wrong. condition = the CORRECT response (what reference code actually uses).

Examples:
- SubQ: "Use district-level average?" → NO | "output the district of the top-scoring school directly"
- SubQ: "Use FRPM Count (5-17)?" → NO | "use Free Meal Count (ages 5-17)"
- SubQ: "Rank ties with min method?" → YES | "exclude zero-enrollment schools from ranking"

Rules:
- condition: positive response, no pandas code, no column/function names
- Answer ONLY what the sub-question asks"""






def execute(
    gap_description: str,
    sub_question: str,
    question: str,
    gold_code: str,
    oracle_client,
    oracle_model: str,
    schema: str = "",
    enable_thinking: bool = False,
) -> dict[str, Any]:
    
    safe_gold = gold_code if gold_code and gold_code.strip() not in ("", "N/A", "null") else ""

    prompt = _PROMPT_TEMPLATE.format(
        question=question,
        sub_question=sub_question,
        gold_code=safe_gold or "(no reference code available)",
        schema=schema,
    )

    messages = [
        {"role": "system", "content": "You are a business logic auditor. Inspect the reference code carefully. Output ONLY a valid JSON object with answer, condition, and confidence."},
        {"role": "user", "content": prompt},
    ]

    raw_response = ""
    thinking = ""
    try:
        extra_kwargs = {}
        if enable_thinking and oracle_model in {"qwen3-max", "qwen3.6-27b", "qwen3-32b", "qwen3-8b", "qwq-32b"}:
            extra_kwargs["extra_body"] = {"enable_thinking": True}
        response = oracle_client.chat.completions.create(
            model=oracle_model,
            messages=messages,
            max_tokens=8000,
            temperature=0.001,
            stream=True,
            **extra_kwargs,
        )
        reasoning_buf = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta
                content_piece = getattr(delta, 'content', '') or ''
                reasoning_piece = getattr(delta, 'reasoning_content', '') or ''
                raw_response += content_piece
                reasoning_buf += reasoning_piece
        thinking = reasoning_buf.strip()
    except Exception as e:
        return {
            "evidence": f"[DECISION_RESOLUTION error] {type(e).__name__}: {e}",
            "answer": "NO",
            "condition": "(LLM call failed)",
            "resolved": False,
            "function_called": "DECISION_RESOLUTION",
            "raw_prompt": prompt,
            "raw_response": str(e),
            "thinking": "",
        }

    parsed = _parse_response(raw_response)

    answer = parsed.get("answer", "NO").strip().upper()
    if answer not in ("YES", "NO"):
        answer = "NO"

    condition = parsed.get("condition", "").strip()
    if not condition or condition.lower() in ("null", "none", ""):
        condition = "(no business rule found in reference code)"

    confidence = parsed.get("confidence", "ambiguous").strip().lower()
    if confidence not in ("confirmed", "absent", "ambiguous"):
        confidence = "ambiguous"

    evidence = f"[DECISION] {answer} | {condition}"

    return {
        "evidence": evidence,
        "answer": answer,
        "condition": condition,
        "confidence": confidence,
        "resolved": True,
        "function_called": "DECISION_RESOLUTION",
        "raw_prompt": prompt,
        "raw_response": raw_response,
        "thinking": thinking,
    }






def _parse_response(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    cleaned = cleaned.strip()
    try:
        obj = json.loads(cleaned)
        if not isinstance(obj, dict):
            return {}
        return {
            "answer": _strip_field(obj.get("answer", "")),
            "condition": _strip_field(obj.get("condition", "")),
            "confidence": _strip_field(obj.get("confidence", "")),
        }
    except json.JSONDecodeError:
        return {}


def _strip_field(value: Any) -> str:
    if value is None:
        return ""
    s = str(value).strip()
    if s.lower() in ("null", "none", ""):
        return ""
    return s
