

from __future__ import annotations

import re
from typing import Any

from . import FACT_RETRIEVAL
from . import PREFERENCE_RESOLUTION as DECISION_RESOLUTION
from . import METHOD_SPECIFICATION as EXECUTION_BLINDNESS

_GAP_CLASSIFIER_BATCH_PROMPT = r"""Given Phase-1 gaps, split clarification_question into atomic sub-questions and classify each.

## Schema
{schema}

## Question
{question}

## Gaps
{gaps_block}

## Core Rule
Generate sub_questions ONLY from clarification_question. NEVER introduce new questions. NEVER use gap_description as source.

## TYPE 1 — FACT_RETRIEVAL (data facts, CSV queries)
Signal: asks "what does the data contain?" or "does X exist?"
Rule: Only generate query actions when table AND column names are explicitly in the Schema. Otherwise → PREFERENCE_RESOLUTION or METHOD_SPECIFICATION (see Decision Rule 0), action = null.
→ query_column(table, column, what)  what: null_count, zero_count, nunique, enum, sample, min, max, mean, median, exists
  → exists: column exists in table schema (bool)
→ query_filter(table, conditions, what)  what: count, exists
  → conditions: exact match {"col": "val"} OR operator {"col": {"op": "==|!=|>|<|>|<=", "val": x}} OR cross-table {"fk_col": {"from_result_of": <gap_index>}}
→ query_cross_column(source_table, source_column, target_table, target_column, what)  what: can_join, overlap, cardinality
  → can_join: bool (any overlap exists)
  → overlap: shared value count + sample values
  → cardinality: 1:1 / 1:N / N:1 / N:N
Evidence format: {column}: stat=value | filter_count({table}): N rows where [...] | can_join(...): True/False | cross_overlap(...): N/M shared values | cardinality(...): 1:N
Examples:
  "Does satscores have Virtual column?" → query_column(table="satscores", column="Virtual", what="exists")
  "Unique count of schools.CDSCode?" → query_column(table="schools", column="CDSCode", what="nunique")
  "Can satscores.cds join schools.CDSCode?" → query_cross_column(source_table="satscores", source_column="cds", target_table="schools", target_column="CDSCode", what="can_join")
  "Nulls in frpm.County Name?" → query_column(table="frpm", column="County Name", what="null_count")
  "Shared values between frpm.CDSCode and schools.CDSCode?" → query_cross_column(source_table="frpm", source_column="CDSCode", target_table="schools", target_column="CDSCode", what="overlap")
  "Count rows where enrollment > 0?" → query_filter(table="schools", conditions={"enrollment": {"op": ">", "val": 0}}, what="count")
  "Orders for customer C001?" → query_filter(table="orders", conditions={"customer_id": "C001"}, what="count")

## TYPE 2 — PREFERENCE_RESOLUTION
Criterion: clarification_question presents **explicit alternatives (A or B?)**.

When CQ offers options → split into separate sub-questions, answer each YES/NO:
  CQ: "Should I use A or B?" → SubQ1: "Should A be used?" + SubQ2: "Should B be used?"
When CQ asks preference without alternatives → single sub-question with YES/NO.

Output: answer (YES|NO) + condition (semantic rule, no code)

Examples:
  q0: "Which column: 'County Name' in frpm OR 'County' in schools?" → split:
    SubQ: "Should 'County Name' in frpm be used?" → YES | "filter using 'County Name' in frpm"
    SubQ: "Should 'County' in schools be used?" → NO | "filter using 'County Name' in frpm"
  q0: "How to handle zero/null enrollment when computing rate?" → single:
    SubQ: "Should zero/null enrollment rows be excluded?" → YES | "exclude rows where enrollment ≤ 0 or null"

## TYPE 3 — METHOD_SPECIFICATION
Criterion: asks for **direct mapping or method**, NO alternatives presented.

Output: answer (direct answer based on user's confirmed solution, name table.column or method)

Examples:
  q1: "Which column identifies continuation schools?" → "Use 'Educational Option Type' in frpm with value 'Continuation School'"
  q1: "How are ties in nsmallest(3) handled?" → "Return exactly 3 rows, keep first encountered in ties"
  q2: "Should output include unique zip codes or duplicates?" → "Output without duplicates (implicit .unique() or no duplication)"

## Bans (override all)
1. Join feasibility checks ("Can X join Y?") — forbidden unless CQ explicitly asks
2. DATA REFERENCE: CQ asks "which column for X?" → TYPE 3 only, NEVER add existence checks
3. Same gap: no duplicate join directions
4. No invented sub-questions beyond CQ scope

## Routing Rules
Rule 0: Column/table identity question → TYPE 3 (never TYPE 1)
Rule 1: Two-table relationship → TYPE 1 (query_cross_column)
Rule 2: Single-column stats → TYPE 1 (query_column/filter)
Rule 3: Alternative hypotheses → TYPE 2 (split + YES/NO each)
Rule 4: Inclusion/exclusion → TYPE 2
Rule 5: Method/how-to → TYPE 3

## User's Confirmed Solution
{gold_code}

## Output Format
[
  {{
    "index": 0,
    "original_gap": {{"gap_description": "...", "clarification_question": "..."}},
    "sub_questions": [
      {{
        "sub_question": "...",
        "domain": "FACT_RETRIEVAL | PREFERENCE_RESOLUTION | METHOD_SPECIFICATION",
        "action": {{"function": "query_column|query_filter|query_cross_column|null", "params": {{...}}}} | null,
        "reasoning": "...",
        "answer": "YES|NO|(direct answer)|null",
        "condition": "(semantic description)|null"
      }}
    ]
  }}
]"""


def _fallback_classification(
    gap_description: str,
    clarification_question: str,
    gap_group: str | None,
    error: str,
) -> dict:
    
    q = clarification_question.lower()
    d = gap_description.lower()
    text = f"{q} {d}"

    
    
    
    _DECISION_PATTERNS = [
        r'^should\s',           
        r'^how\s+should',      
        r'\s+or\s+',           
        r'\bwhich\s+(approach|method|way|option)\b',  
        r'\bshould\s+.*\s+or\s+.*\s+(be|use|return)',  
    ]
    for pattern in _DECISION_PATTERNS:
        if re.search(pattern, q):
            return {
                "original_gap": {
                    "gap_description": gap_description,
                    "clarification_question": clarification_question,
                    "gap_group": gap_group,
                },
                "sub_questions": [{
                    "sub_question": clarification_question,
                    "domain": "PREFERENCE_RESOLUTION",
                    "action": None,
                    "reasoning": f"Fallback: matches decision pattern '{pattern}' -> PREFERENCE_RESOLUTION ({error})",
                    "answer": "(fallback: LLM unavailable, answer not generated)",
                    "condition": "(fallback: LLM unavailable, condition not generated)",
                }],
            }

    
    
    _EXEC_PATTERNS = [
        r'^how\s+to\b',           
        r'^what\s+method\b',       
        r'^which\s+column\s+maps?\s+to',  
        r'^how\s+are\s+ties?\s+',  
    ]
    for pattern in _EXEC_PATTERNS:
        if re.search(pattern, q):
            return {
                "original_gap": {
                    "gap_description": gap_description,
                    "clarification_question": clarification_question,
                    "gap_group": gap_group,
                },
                "sub_questions": [{
                    "sub_question": clarification_question,
                    "domain": "METHOD_SPECIFICATION",
                    "action": None,
                    "reasoning": f"Fallback: matches execution pattern '{pattern}' -> METHOD_SPECIFICATION ({error})",
                    "answer": "(fallback: LLM unavailable, answer not generated)",
                    "condition": None,
                }],
            }

    
    
    
    _CROSS_PATTERNS = [
        (re.compile(r'^can\s+.*\s+join\b', re.I), "can_join"),
        (re.compile(r'^(do\s+)?.*\s+share\s+(any\s+)?values?\b', re.I), "overlap"),
        (re.compile(r'^what\s+is\s+the\s+cardinality\b', re.I), "cardinality"),
    ]
    for pattern, implied_what in _CROSS_PATTERNS:
        if pattern.search(q):
            return {
                "original_gap": {
                    "gap_description": gap_description,
                    "clarification_question": clarification_question,
                    "gap_group": gap_group,
                },
                "sub_questions": [{
                    "sub_question": clarification_question,
                    "domain": "FACT_RETRIEVAL",
                    "action": {"function": "query_cross_column",
                               "params": {"source_table": "_UNKNOWN_", "source_column": "_UNKNOWN_",
                                          "target_table": "_UNKNOWN_", "target_column": "_UNKNOWN_",
                                          "what": implied_what}},
                    "reasoning": f"Fallback: matches cross-table pattern '{pattern.pattern}' -> query_cross_column ({error})",
                    "answer": None,
                    "condition": None,
                }],
            }

    
    
    _FACT_PATTERNS = [
        (re.compile(r'\bhow\s+many\b'), "count"),
        (re.compile(r'\bhow\s+much\b'), "count"),
        (re.compile(r'\bdoes\s+.*\s+exist'), "exists"),
        (re.compile(r'\bwhat\s+(is|are)\s+the\s+(enum|distinct|unique)\s+'), "enum"),
        (re.compile(r'\bnull\s+count\b', re.I), "null_count"),
        (re.compile(r'\bsample\s+values?\b', re.I), "sample"),
    ]
    for pattern, implied_what in _FACT_PATTERNS:
        if pattern.search(q):
            return {
                "original_gap": {
                    "gap_description": gap_description,
                    "clarification_question": clarification_question,
                    "gap_group": gap_group,
                },
                "sub_questions": [{
                    "sub_question": clarification_question,
                    "domain": "FACT_RETRIEVAL",
                    "action": {"function": "query_column", "params": {"column": "_AUTO_", "what": implied_what}},
                    "reasoning": f"Fallback: matches fact pattern '{pattern.pattern}' -> FACT_RETRIEVAL ({error})",
                    "answer": None,
                    "condition": None,
                }],
            }

    
    
    return {
        "original_gap": {
            "gap_description": gap_description,
            "clarification_question": clarification_question,
            "gap_group": gap_group,
        },
        "sub_questions": [{
            "sub_question": clarification_question,
            "domain": "PREFERENCE_RESOLUTION",
            "action": None,
            "reasoning": f"Fallback: default to PREFERENCE_RESOLUTION ({error})",
            "answer": "(fallback: LLM unavailable, answer not generated)",
            "condition": "(fallback: LLM unavailable, condition not generated)",
        }],
    }






def _compress_evidence(text: str, head: int = 200, tail: int = 50) -> str:
    if not isinstance(text, str):
        text = str(text)
    total = head + tail + 3
    if len(text) <= total:
        return text
    return text[:head] + "..." + text[-tail:]






def _build_gaps_block(ambiguity_list: list[dict]) -> str:
    lines = []
    for i, a in enumerate(ambiguity_list):
        gap_desc = a.get("gap_description", "").strip()
        cq = a.get("clarification_question", "").strip()
        lines.append(f"--- Gap {i} ---")
        lines.append(f"gap_description: {gap_desc or '(none)'}")
        lines.append(f"clarification_question: {cq}")
        lines.append("")
    return "\n".join(lines)


def _classify_all_gaps_with_llm(
    ambiguity_list: list[dict],
    question: str,
    gold_code: str,
    schema: str,
    oracle_client,
    oracle_model: str,
    enable_thinking: bool = False,
) -> tuple[list[dict], str, str, str]:
    
    safe_gold = gold_code if gold_code and gold_code.strip() not in ("", "N/A", "null") else "(user's confirmed solution not available)"
    gaps_block = _build_gaps_block(ambiguity_list)

    prompt = (
        _GAP_CLASSIFIER_BATCH_PROMPT
        .replace("{schema}", schema)
        .replace("{question}", question)
        .replace("{gaps_block}", gaps_block)
        .replace("{gold_code}", safe_gold)
    )

    messages = [
        {"role": "system", "content": "You are a logic gap classification expert. Output ONLY a valid JSON array."},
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
        return _fallback_all_gaps(ambiguity_list, question, str(e)), raw_response, prompt, thinking

    parsed = _parse_batch_classifier_response(raw_response)
    if parsed is None:
        return _fallback_all_gaps(ambiguity_list, question, "parse failed"), raw_response, prompt, thinking

    return parsed, raw_response, prompt, thinking


def _parse_batch_classifier_response(raw_response: str) -> list[dict] | None:
    import json

    cleaned = raw_response.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        return None

    if not isinstance(obj, list):
        return None

    _VALID_DOMAINS = ("FACT_RETRIEVAL", "PREFERENCE_RESOLUTION", "METHOD_SPECIFICATION")
    results = []

    for item in obj:
        if not isinstance(item, dict):
            continue

        idx = item.get("index", len(results))
        original_gap = item.get("original_gap", {})
        if not isinstance(original_gap, dict):
            continue

        gap_desc = str(original_gap.get("gap_description", "")).strip()
        gap_cq = str(original_gap.get("clarification_question", "")).strip()
        sub_questions_raw = item.get("sub_questions", [])
        if not isinstance(sub_questions_raw, list):
            sub_questions_raw = []

        parsed_subs = []
        for sub in sub_questions_raw:
            if not isinstance(sub, dict):
                continue
            sub_q = str(sub.get("sub_question", "")).strip()
            if not sub_q:
                continue

            domain = str(sub.get("domain", "")).strip()
            if domain not in _VALID_DOMAINS:
                domain = "FACT_RETRIEVAL"

            
            action = sub.get("action")
            if domain != "FACT_RETRIEVAL":
                action = None
            elif action is not None and not isinstance(action, dict):
                action = None
            elif action is not None:
                func = str(action.get("function", "")).strip().lower()
                if func not in ("query_column", "query_filter", "query_cross_column"):
                    action = None

            reasoning = str(sub.get("reasoning", "")).strip()
            if not reasoning:
                reasoning = "(no reasoning provided)"

            
            answer = sub.get("answer")
            condition = sub.get("condition")

            
            if domain == "PREFERENCE_RESOLUTION":
                ans_raw = str(answer).strip().upper() if answer is not None else ""
                if ans_raw not in ("YES", "NO"):
                    answer = None
                else:
                    answer = ans_raw
                condition = str(condition).strip() if condition is not None else None
            elif domain == "METHOD_SPECIFICATION":
                answer = str(answer).strip() if answer is not None else None
                condition = None
            else:
                
                answer = None
                condition = None

            parsed_subs.append({
                "sub_question": sub_q,
                "domain": domain,
                "action": action,
                "reasoning": reasoning,
                "answer": answer,
                "condition": condition,
            })

        if not parsed_subs:
            continue

        results.append({
            "index": idx,
            "original_gap": {
                "gap_description": gap_desc,
                "clarification_question": gap_cq,
            },
            "sub_questions": parsed_subs,
        })

    return results if results else None


def _fallback_all_gaps(
    ambiguity_list: list[dict],
    question: str,
    error: str,
) -> list[dict]:
    results = []
    for i, a in enumerate(ambiguity_list):
        result = _fallback_classification(
            gap_description=a.get("gap_description", ""),
            clarification_question=a.get("clarification_question", ""),
            gap_group=a.get("gap_group"),
            error=error,
        )
        results.append({
            "index": i,
            "original_gap": result["original_gap"],
            "sub_questions": result["sub_questions"],
        })
    return results






def run_phase2(
    ambiguity_list: list[dict],
    question: str,
    gold_code: str,
    csv_path: str,
    oracle_client,
    oracle_model: str,
    schema: str = "",
    enable_business_logic: bool = True,
    enable_thinking: bool = False,
) -> tuple[str, dict[str, Any]]:
    
    if not ambiguity_list:
        return _build_oracle_answer([]), {
            "original_ambiguity_list": [],
            "ambiguity_states": [],
            "classifier_outputs": [],
            "oracle_answer": "[Phase2] No ambiguities to resolve.",
        }

    
    ambiguity_states = []
    classifier_outputs = []
    batch_results, raw_llm_response, classifier_prompt, _ = _classify_all_gaps_with_llm(
        ambiguity_list=ambiguity_list,
        question=question,
        gold_code=gold_code,
        schema=schema,
        oracle_client=oracle_client,
        oracle_model=oracle_model,
        enable_thinking=enable_thinking,
    )

    for i, classified in enumerate(batch_results):
        original_gap = classified.get("original_gap", {})
        sub_questions = classified.get("sub_questions", [])
        orig_a = ambiguity_list[i] if i < len(ambiguity_list) else {}
        gap_description = original_gap.get("gap_description", orig_a.get("gap_description", ""))
        clarification_question = original_gap.get("clarification_question", orig_a.get("clarification_question", ""))
        gap_group = orig_a.get("gap_group")

        classifier_outputs.append({
            "gap_description": gap_description,
            "clarification_question": clarification_question,
            "gap_group": gap_group,
            "classifier_prompt": classifier_prompt,
            "raw_llm_response": raw_llm_response,
            "parsed": classified,
        })

        for sub in sub_questions:
            ambiguity_states.append({
                "gap_description": gap_description,
                "original_clarification_question": clarification_question,
                "gap_group": gap_group,
                "sub_question": sub["sub_question"],
                "domain": sub["domain"],
                "classification_reasoning": sub["reasoning"],
                "llm_action": sub["action"],
                "answer": sub.get("answer"),
                "condition": sub.get("condition"),
                "resolved": False,
                "evidence": None,
            })

    
    resolve_result = _resolve_ambiguities(
        ambiguity_states,
        question=question,
        gold_code=gold_code,
        csv_path=csv_path,
        oracle_client=oracle_client,
        oracle_model=oracle_model,
        enable_business_logic=enable_business_logic,
        schema=schema,
        enable_thinking=enable_thinking,
    )
    ambiguity_states = resolve_result["ambiguity_states"]
    action_calls = resolve_result["action_calls"]

    
    evidence_list = []
    for a in ambiguity_states:
        ev = a.get("evidence", "")
        if ev:
            evidence_list.append(_compress_evidence(ev))

    oracle_answer = _build_oracle_answer(evidence_list)

    cleaned_states = []
    for state in ambiguity_states:
        cleaned_states.append({
            "gap_description": state.get("gap_description", ""),
            "original_clarification_question": state.get("original_clarification_question", ""),
            "gap_group": state.get("gap_group"),
            "sub_question": state.get("sub_question", ""),
            "domain": state.get("domain", ""),
            "classification_reasoning": state.get("classification_reasoning", ""),
            "llm_action": state.get("llm_action"),
            "answer": state.get("answer"),
            "condition": state.get("condition"),
            "evidence": _compress_evidence(state.get("evidence", "")),
            "resolved": state.get("resolved", False),
        })

    
    cleaned_classifier_outputs = []
    for co in classifier_outputs:
        cleaned = {
            "gap_description": co.get("gap_description", ""),
            "clarification_question": co.get("clarification_question", ""),
            "parsed": co.get("parsed"),
        }
        cleaned_classifier_outputs.append(cleaned)

    
    phase2_detail: dict[str, Any] = {
        "_classifier_prompt": classifier_prompt,
        "_raw_llm": raw_llm_response,
        "original_ambiguity_list": ambiguity_list,
        "ambiguity_states": cleaned_states,
        "classifier_outputs": cleaned_classifier_outputs,
        "oracle_answer": oracle_answer,
    }

    return oracle_answer, phase2_detail


def _resolve_ambiguities(
    ambiguity_states: list[dict],
    question: str,
    gold_code: str,
    csv_path: str,
    oracle_client,
    oracle_model: str,
    enable_business_logic: bool = True,
    schema: str = "",
    enable_thinking: bool = False,
) -> dict:
    
    fr_cache: dict[int, dict] = {}
    action_calls: list[dict] = [None] * len(ambiguity_states)

    
    for i, state in enumerate(ambiguity_states):
        domain = state.get("domain", "PREFERENCE_RESOLUTION")
        gap_description = state.get("gap_description", "")
        sub_question = state.get("sub_question", "")
        original_cq = state.get("original_clarification_question", "")

        if not gap_description and not sub_question:
            state["resolved"] = True
            state["evidence"] = "No gap description or sub_question available."
            action_calls[i] = {
                "index": i,
                "domain": domain,
                "gap_description": gap_description,
                "original_clarification_question": original_cq,
                "sub_question": sub_question,
                "classification_reasoning": state.get("classification_reasoning", ""),
                "llm_action": state.get("llm_action"),
                "answer": state.get("answer"),
                "condition": state.get("condition"),
                "evidence": "No gap description or sub_question available.",
                "resolved": True,
            }
            continue

        if domain == "FACT_RETRIEVAL":
            action_result = _execute_action_for_domain(
                domain=domain,
                gap_description=gap_description,
                clarification_question=sub_question,
                question=question,
                gold_code=gold_code,
                csv_path=csv_path,
                oracle_client=oracle_client,
                oracle_model=oracle_model,
                enable_business_logic=enable_business_logic,
                fr_cache=fr_cache,
                fr_index=i,
                llm_action=state.get("llm_action"),
                schema=schema,
                enable_thinking=enable_thinking,
            )

            if action_result.get("resolved"):
                result_data = action_result.get("raw_response", {})
                if isinstance(result_data, dict):
                    res = result_data.get("result")
                    if action_result.get("function_called") == "query_column" and res is not None:
                        fr_cache[i] = {
                            "result": res,
                            "column": result_data.get("column", ""),
                            "table": result_data.get("table", ""),
                        }

            state["evidence"] = action_result.get("evidence", "")
            state["resolved"] = action_result.get("resolved", False)
            action_calls[i] = {
                "index": i,
                "domain": domain,
                "gap_description": gap_description,
                "original_clarification_question": original_cq,
                "sub_question": sub_question,
                "classification_reasoning": state.get("classification_reasoning", ""),
                "llm_action": state.get("llm_action"),
                "answer": state.get("answer"),
                "condition": state.get("condition"),
                "evidence": action_result.get("evidence", ""),
                "resolved": action_result.get("resolved", False),
            }
            continue

        
        if domain in ("PREFERENCE_RESOLUTION", "METHOD_SPECIFICATION"):
            answer = state.get("answer")
            condition = state.get("condition")

            if domain == "PREFERENCE_RESOLUTION":
                if answer and condition:
                    evidence = f"[PREFERENCE] {answer} | {condition}"
                elif answer:
                    evidence = f"[PREFERENCE] {answer} | (no condition found)"
                else:
                    evidence = "[PREFERENCE] (answer not generated)"
                resolved = bool(answer and condition)
            else:  
                if answer:
                    evidence = f"[METHOD] {answer}"
                else:
                    evidence = "[METHOD] (answer not generated)"
                resolved = bool(answer)

            state["evidence"] = evidence
            state["resolved"] = resolved
            action_calls[i] = {
                "index": i,
                "domain": domain,
                "gap_description": gap_description,
                "original_clarification_question": original_cq,
                "sub_question": sub_question,
                "classification_reasoning": state.get("classification_reasoning", ""),
                "llm_action": state.get("llm_action"),
                "answer": answer,
                "condition": condition,
                "evidence": evidence,
                "resolved": resolved,
            }

    return {
        "ambiguity_states": ambiguity_states,
        "action_calls": action_calls,
    }


def _execute_action_for_domain(
    domain: str,
    gap_description: str,
    clarification_question: str,
    question: str,
    gold_code: str,
    csv_path: str,
    oracle_client,
    oracle_model: str,
    enable_business_logic: bool = True,
    fr_cache: dict | None = None,
    fr_index: int = 0,
    llm_action: dict | None = None,
    schema: str = "",
    enable_thinking: bool = False,
    pre_answer: str | None = None,
    pre_condition: str | None = None,
) -> dict[str, Any]:
    

    if domain == "FACT_RETRIEVAL":
        if llm_action and isinstance(llm_action, dict):
            result = FACT_RETRIEVAL.execute(
                clarification_action=llm_action,
                csv_path=csv_path,
                resolution_cache=fr_cache,
                table_schema=schema,
            )
            result["domain"] = domain
            return result

        action_dict = _parse_fact_action_from_text(gap_description, clarification_question)
        if action_dict is None:
            return {
                "evidence": "[FACT_RETRIEVAL] Could not parse action from gap description.",
                "resolved": False,
                "function_called": "parse_failed",
                "domain": domain,
                "raw_response": {},
            }
        result = FACT_RETRIEVAL.execute(
            clarification_action=action_dict,
            csv_path=csv_path,
            resolution_cache=fr_cache,
            table_schema=schema,
        )
        result["domain"] = domain
        return result

    elif domain == "PREFERENCE_RESOLUTION":
        
        
        answer = pre_answer
        condition = pre_condition
        if not enable_business_logic or not gold_code:
            return {
                "evidence": "User's confirmed solution not available.",
                "resolved": False,
                "function_called": "PREFERENCE_RESOLUTION_skipped",
                "domain": domain,
                "raw_prompt": "",
                "raw_response": "",
            }
        if answer and condition:
            evidence = f"[PREFERENCE] {answer} | {condition}"
            resolved = True
        elif answer:
            evidence = f"[PREFERENCE] {answer} | (no condition found)"
            resolved = False
        else:
            evidence = "[PREFERENCE] (answer not generated)"
            resolved = False
        return {
            "evidence": evidence,
            "resolved": resolved,
            "function_called": "PREFERENCE_RESOLUTION",
            "domain": domain,
            "answer": answer,
            "condition": condition,
            "raw_prompt": "",
            "raw_response": "",
        }

    elif domain == "METHOD_SPECIFICATION":
        
        
        answer = pre_answer
        if not gold_code:
            return {
                "evidence": "User's confirmed solution not available.",
                "resolved": False,
                "function_called": "METHOD_SPECIFICATION_skipped",
                "domain": domain,
                "raw_prompt": "",
                "raw_response": "",
            }
        if answer:
            evidence = f"[METHOD] {answer}"
            resolved = True
        else:
            evidence = "[METHOD] (answer not generated)"
            resolved = False
        return {
            "evidence": evidence,
            "resolved": resolved,
            "function_called": "METHOD_SPECIFICATION",
            "domain": domain,
            "answer": answer,
            "raw_prompt": "",
            "raw_response": "",
        }

    else:
        return {
            "evidence": f"Unknown domain: {domain}.",
            "resolved": False,
            "function_called": "unknown",
            "domain": domain,
            "raw_prompt": "",
            "raw_response": "",
        }


def _parse_fact_action_from_text(gap_description: str, clarification_question: str) -> dict | None:
    
    text = f"{gap_description} {clarification_question}".lower()

    col_match = re.search(r'`?([A-Za-z_][A-Za-z0-9_]*)`?(?:\s+(?:column|col|field|variable|table))?', text)
    column = col_match.group(1) if col_match else ""
    if not column or len(column) < 2:
        column_match = re.search(r'(?:in|of|for|column)\s+[`"]?([A-Za-z_][A-Za-z0-9_]*)[`"]?', text)
        if column_match:
            column = column_match.group(1)

    what = None
    if re.search(r'\bnull\b', text) or re.search(r'\bnan\b', text) or re.search(r'\bmissing\b', text):
        what = "null_count"
    elif re.search(r'\bzero\b', text) and re.search(r'\bcount\b', text):
        what = "zero_count"
    elif re.search(r'\bexist', text):
        what = "exists"
    elif re.search(r'\benum', text) or (re.search(r'\bdistinct\b', text) and not re.search(r'\bcount\b', text)):
        what = "enum"
    elif re.search(r'\bsample', text):
        what = "sample"
    elif re.search(r'\bmin\b', text) and not re.search(r'\bmax\b', text):
        what = "min"
    elif re.search(r'\bmax\b', text) and not re.search(r'\bmin\b', text):
        what = "max"
    elif re.search(r'\bmean\b', text):
        what = "mean"
    elif re.search(r'\bmedian\b', text):
        what = "median"
    elif re.search(r'\bhow many\b', text) or re.search(r'\bcount\b', text):
        what = "count"

    if what and column:
        return {"function": "query_column", "params": {"column": column, "what": what}}
    elif what:
        return None
    return None


def _build_oracle_answer(evidence_list: list[str]) -> str:
    if evidence_list:
        evidence_text = "\n".join(f"- {e}" for e in evidence_list)
        return f"[Phase2 Evidence ({len(evidence_list)} ambiguities resolved)]\n{evidence_text}"
    return "[Phase2] No evidence collected."


def _build_phase3_context(ambiguity_states: list[dict]) -> str:
    
    if not ambiguity_states:
        return "(no logic gaps identified)"

    
    gap_map: dict[str, list[dict]] = {}
    for state in ambiguity_states:
        gd = state.get("gap_description", "")
        if gd not in gap_map:
            gap_map[gd] = []
        gap_map[gd].append(state)

    lines = []
    for gap_desc, states in gap_map.items():
        lines.append(f"## Gap: {gap_desc.strip()}")
        for state in states:
            sub_q = state.get("sub_question", "").strip()
            evidence = state.get("evidence", "").strip()
            if sub_q:
                lines.append(f"  Sub-q: {sub_q}")
            if evidence:
                
                lines.append(f"  Evidence: {evidence}")
        lines.append("")

    return "\n".join(lines).strip()
