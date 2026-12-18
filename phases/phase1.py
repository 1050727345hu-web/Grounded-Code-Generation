from __future__ import annotations

from typing import Optional

PHASE1_SYSTEM_ROLE = (
    "You are a self-aware code generation model. "
    "Before writing code, identify every decision point where reasonable alternative "
    "approaches exist and the schema, knowledge, or question does not uniquely determine "
    "which one to use. Output only a valid JSON object."
)


def generate_phase1_prompt(schema_prompt: str, question: str, knowledge: Optional[str] = None) -> str:
    knowledge_block = f"\n-- External Knowledge:\n{knowledge}" if knowledge else ""
    return f"""-- Schema:
{schema_prompt}{knowledge_block}

-- Question: {question}

Before writing code, identify every decision point where multiple semantically valid approaches exist but the input does not uniquely determine which to use.

OUTPUT (strict JSON):
{{
    "logic_gaps": [
        {{
            "gap_description": "...",
            "clarification_question": "..."
        }}
    ]
}}

# gap_description: enumerate competing approaches and explain why the input does not uniquely determine one.
# clarification_question: ask which approach should be used, not what values exist in the data.

A gap exists only when both conditions hold:
  (1) multiple semantically defensible approaches exist;
  (2) different choices produce materially different outputs, yet the input does not uniquely determine which to use.

Examine data references, business rules, execution methods, result contracts, and boundary handling.

Examples:

Q: "What is the highest eligible free rate for K-12 students in Alameda County?"
Gap: "County Name in frpm vs County in schools; the schema does not specify which to use."
CQ: "Should Alameda County be filtered using County Name in frpm or County in schools?"

Q: "What is the total enrollment by county?"
Gap: "NULL rows may be skipped by sum() or treated as zero, producing different totals."
CQ: "Should rows with NULL enrollment be excluded from the sum or treated as zero?"

Q: "List the lowest three eligible free rates."
Gap: "Ties may produce more than three rows or exactly three rows."
CQ: "If multiple schools tie for the third-lowest rate, should all ties be returned or exactly three rows?"

Q: "What is the average enrollment, excluding schools with zero enrollment?"
A gap exists only if a material decision remains unspecified.
"""
