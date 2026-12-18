

from __future__ import annotations

import json
import re
from typing import Any






_PROMPT_TEMPLATE = """Task: Answer the sub-question using the reference code as evidence.

## Schema
{schema}

## Input
- Gap description: {gap_description}
- Sub-question (atomic question derived from Phase 1 clarification_question): {sub_question}
- Original question: {question}
- Reference code: {gold_code}

## Output (strict JSON):
{{
    "answer": "<direct answer to the sub-question>",
    "confidence": "confirmed | absent | ambiguous"
}}

## Answer rules:
- Answer the sub-question directly and positively
- Describe the operational method in business/data terms, NOT as pandas code
- If the sub-question asks "how to do X", answer with the method used in the reference code
- If the sub-question asks "which column/table to use", name the specific column/table
- If the sub-question asks "how to join/link X and Y", describe the join key and logic
- Do NOT output any pandas code, function calls, or column names as code

## Confidence semantics:
- confirmed: the answer is found in the reference code
- absent: no relevant code found in the reference code
- ambiguous: relevant code exists but the answer is unclear

## Constraints:
- Answer ONLY what the sub-question asks
- Do not introduce details not present in the sub-question
- Do not output pandas code or function names
"""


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
        gap_description=gap_description,
        sub_question=sub_question,
        gold_code=safe_gold or "(no reference code available)",
        schema=schema,
    )

    messages = [
        {"role": "system", "content": "You are an operation method assistant. Answer directly without code."},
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
            "evidence": f"[EXECUTION_BLINDNESS error] {type(e).__name__}: {e}",
            "answer": "(LLM call failed)",
            "confidence": "ambiguous",
            "resolved": False,
            "function_called": "EXECUTION_BLINDNESS",
            "raw_prompt": prompt,
            "raw_response": str(e),
            "thinking": "",
        }

    parsed = _parse_response(raw_response)

    answer = parsed.get("answer", "").strip()
    if not answer or answer.lower() in ("null", "none", ""):
        answer = "(no answer found in reference code)"

    evidence = f"[Answer] {answer}"

    return {
        "evidence": evidence,
        "answer": answer,
        "confidence": parsed.get("confidence", "ambiguous").strip().lower(),
        "resolved": True,
        "function_called": "EXECUTION_BLINDNESS",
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
