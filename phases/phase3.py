from __future__ import annotations


PHASE3_SYSTEM_ROLE = (
    "You are a pandas code generator. "
    "Generate code that implements the question using the schema and evidence_set provided. "
    "Output only code. Use pandas. No SQL. No def/class/lambda. "
    "Use variable 'result', end with print(result)."
)


_EVIDENCE_PREAMBLE = """\
evidence_set - implement each evidence item in your code:
  ## Gap: ...                                 -> logic gap from Phase 1; resolve by following evidence below.
  [FACT_RETRIEVAL] <fact>                     -> data fact; use directly (e.g., column exists, enum values, null count).
  [PREFERENCE_RESOLUTION] YES | <rule>        -> confirmed preference; implement the rule in code.
  [PREFERENCE_RESOLUTION] NO  | <rule>        -> rejected preference; do NOT implement; use the rule as stated instead.
  [METHOD_SPECIFICATION] <method>             -> execution method; implement using pandas operations.
"""


_CONSTRAINTS = """\
Constraints:
  1. import pandas as pd; read via pd.read_csv('<table>.csv') only.
  2. Use only column/table names from the schema. No SQL keywords.
  3. Store the final result in variable 'result' and print(result).
  4. No 'def', 'lambda', or 'class'.
  5. Generate code based solely on the schema, question, evidence_set, and constraints provided above.
"""


def generate_phase3_prompt(
    schema_prompt: str,
    question: str,
    knowledge: str | None,
    phase3_context: str,
    supplementary_instruction: str,
) -> str:
    lines = []
    lines.append("# Schema")
    lines.append(schema_prompt)
    lines.append("")
    lines.append(f"# Question: {question}")
    lines.append("")
    lines.append(_EVIDENCE_PREAMBLE)
    evidence_block = phase3_context if phase3_context else "(no logic gaps identified - evidence_set is empty)"
    lines.append(evidence_block)
    lines.append("")
    lines.append(f"# Output Format Constraint:\n# {supplementary_instruction}")
    lines.append("")
    if knowledge:
        lines.append(f"# External Knowledge:\n# {knowledge}")
        lines.append("")
    lines.append(_CONSTRAINTS)
    lines.append("")
    lines.append("CODE ")
    return "\n".join(lines)
