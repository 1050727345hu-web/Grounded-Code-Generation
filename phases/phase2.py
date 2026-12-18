import warnings
from typing import Any

from Action.Phase2 import run_phase2 as _action_run_phase2


def run_phase2(
    ambiguity_list: list[dict],
    question: str,
    gold_code: str,
    csv_path: str,
    oracle_client,
    oracle_model: str,
    table_schema: str = "",
    enable_business_logic: bool = True,
) -> tuple[str, dict[str, Any]]:
    warnings.warn(
        "phases.phase2.run_phase2 is deprecated. Import from Action.Phase2 instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _action_run_phase2(
        ambiguity_list=ambiguity_list,
        question=question,
        gold_code=gold_code,
        csv_path=csv_path,
        oracle_client=oracle_client,
        oracle_model=oracle_model,
        table_schema=table_schema,
        enable_business_logic=enable_business_logic,
    )
