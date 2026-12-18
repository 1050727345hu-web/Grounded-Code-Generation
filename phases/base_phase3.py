BASE_SYSTEM_ROLE = (
    "You are a pandas code generator. Output only code. "
    "Use pandas. No SQL. No def/class/lambda. Use variable 'result', end with print(result)."
)





def generate_base_phase3_prompt(
    schema_prompt: str,
    question: str,
    knowledge: str | None,
) -> str:
    lines = []
    lines.append("# Schema:")
    lines.append(schema_prompt)
    lines.append("# Task Description:")
    lines.append("# Generate runnable pandas code only. No explanations, no markdown, no JSON.")
    lines.append("# Requirements:")
    lines.append("# 1) Use: import pandas as pd")
    lines.append("# 2) Read tables strictly via pd.read_csv('<table>.csv')")
    lines.append("# 3) Do NOT use or mention SQL/SELECT/JOIN/CREATE/WHERE/etc.")
    lines.append("# 4) Do NOT define functions or classes (no 'def', 'lambda', 'class')")
    lines.append("# 5) Prefer clear variable names; keep code executable end-to-end")
    lines.append("# 6) Use result to record the final result, and finally print(result) to print the final result.")
    lines.append(f"# External Knowledge: Evidence: {knowledge if knowledge else ''}")
    lines.append(f"# Question: {question}")
    lines.append("CODE ")
    return "\n".join(lines)
