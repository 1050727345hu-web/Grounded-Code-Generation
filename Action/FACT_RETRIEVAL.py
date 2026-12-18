

from __future__ import annotations

import hashlib
import os
import warnings
from typing import Any

import pandas as pd

from phases.schema import infer_full_dtype






_VALID_WHAT_COLUMN = frozenset({
    "null_count", "zero_count", "min", "max",
    "nunique", "sample", "enum", "mean", "median",
    "exists",
})


def query_column(
    csv_path: str,
    table: str,
    column: str,
    what: str,
    dtype_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    
    df = _load_table(csv_path, table, dtype_map)
    if df is None:
        return _error_result(table, column, what, "table not found")
    if column not in df.columns:
        return _error_result(table, column, what, f"column '{column}' not found in table '{table}'")

    col = df[column]
    num_col = pd.to_numeric(col, errors="coerce")
    what_lower = what.lower().strip()

    if what_lower == "null_count":
        val = int(col.isna().sum())
        formatted = f"{column}: null_count={val}"
    elif what_lower == "zero_count":
        val = int((num_col == 0).sum())
        formatted = f"{column}: zero_count={val}"
    elif what_lower == "exists":
        val = column in df.columns
        formatted = f"{column}: exists={val}"
    elif what_lower == "min":
        val = num_col.min()
        val = None if pd.isna(val) else float(val)
        formatted = f"{column}: min={_fmt(val)}"
    elif what_lower == "max":
        val = num_col.max()
        val = None if pd.isna(val) else float(val)
        formatted = f"{column}: max={_fmt(val)}"
    elif what_lower == "nunique":
        val = int(col.dropna().nunique())
        formatted = f"{column}: nunique={val}"
    elif what_lower == "sample":
        distinct_vals = col.dropna().drop_duplicates().tolist()
        total_distinct = len(distinct_vals)
        if total_distinct == 0:
            vals = []
        elif total_distinct <= 5:
            vals = [str(v) for v in distinct_vals]
        else:
            
            
            sorted_by_hash = sorted(distinct_vals, key=lambda v: hashlib.md5(str(v).encode()).hexdigest())
            vals = [str(v) for v in sorted_by_hash[:5]]
        val = vals
        total_rows = len(col)
        if vals:
            if total_distinct <= 5:
                formatted = f"sample values from {column}: [{', '.join(vals)}]"
            else:
                formatted = f"sample values from {column} (from {total_distinct} distinct / {total_rows} rows): [{', '.join(vals)}, ...]"
        else:
            formatted = f"sample values from {column}: (all null)"
    elif what_lower == "enum":
        distinct = [str(v) for v in col.dropna().drop_duplicates().tolist()]
        val = distinct
        if len(distinct) <= 8:
            formatted = f"enum values from {column}: [{', '.join(distinct)}]"
        else:
            sample = distinct[:5]
            formatted = f"enum values from {column}: [{', '.join(sample)} ...] (total {len(distinct)})"
    elif what_lower == "mean":
        val = num_col.mean()
        val = None if pd.isna(val) else float(val)
        formatted = f"{column}: mean={_fmt(val)}"
    elif what_lower == "median":
        val = num_col.median()
        val = None if pd.isna(val) else float(val)
        formatted = f"{column}: median={_fmt(val)}"
    else:
        return _error_result(table, column, what, f"unknown 'what': '{what}' — valid: {', '.join(sorted(_VALID_WHAT_COLUMN))}")

    return {
        "column": column,
        "table": table,
        "what": what_lower,
        "result": val,
        "formatted": formatted,
        "error": None,
    }






_VALID_WHAT_FILTER = frozenset({"count", "exists"})


def query_filter(
    csv_path: str,
    table: str,
    conditions: dict,
    what: str,
    resolution_cache: dict[int, list] | None = None,
    dtype_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    
    df = _load_table(csv_path, table, dtype_map)
    if df is None:
        return _filter_error_result(table, conditions, what, "table not found")

    what_lower = what.lower().strip()
    if what_lower not in _VALID_WHAT_FILTER:
        return _filter_error_result(table, conditions, what, f"unknown 'what': '{what}' — valid: count, exists")

    resolved_refs = []
    resolved_conditions = {}

    for col, cond in conditions.items():
        if col not in df.columns:
            return _filter_error_result(table, conditions, what, f"column '{col}' not found in table '{table}'")

        if isinstance(cond, dict) and "from_result_of" in cond:
            ref_idx = cond["from_result_of"]
            if resolution_cache is not None and ref_idx in resolution_cache:
                ref_result = resolution_cache[ref_idx]
                ref_values = ref_result.get("result", [])
                if isinstance(ref_values, list) and ref_values:
                    resolved_conditions[col] = {"op": "in", "val": ref_values}
                    resolved_refs.append(ref_idx)
                else:
                    return _filter_error_result(
                        table, conditions, what,
                        f"from_result_of[{ref_idx}] returned empty list"
                    )
            else:
                return _filter_error_result(
                    table, conditions, what,
                    f"from_result_of[{ref_idx}] not found in resolution cache — "
                    f"cross-table lookups must reference a previous query_column result"
                )
        elif isinstance(cond, dict):
            resolved_conditions[col] = cond
        else:
            resolved_conditions[col] = str(cond)

    mask = pd.Series([True] * len(df), index=df.index)

    for col, cond in resolved_conditions.items():
        target = df[col]
        num_target = pd.to_numeric(target, errors="coerce")

        if isinstance(cond, dict):
            op = cond.get("op", "==")
            val = cond.get("val")

            if op == ">":
                mask &= (num_target > val)
            elif op == "<":
                mask &= (num_target < val)
            elif op == ">=":
                mask &= (num_target >= val)
            elif op == "<=":
                mask &= (num_target <= val)
            elif op == "==":
                mask &= (target.astype(str) == str(val))
            elif op == "!=":
                mask &= (target.astype(str) != str(val))
            elif op == "in":
                val_list = val if isinstance(val, list) else [val]
                mask &= target.astype(str).isin([str(v) for v in val_list])
            elif op == "not in":
                val_list = val if isinstance(val, list) else [val]
                mask &= ~target.astype(str).isin([str(v) for v in val_list])
        else:
            mask &= (target.astype(str) == str(cond))

    matched_rows = df[mask]
    count = int(mask.sum())

    if what_lower == "count":
        result = count
        cond_desc = _format_conditions_for_display(resolved_conditions)
        formatted = f"filter_count({table}): {count} rows where [{cond_desc}]"
    else:  
        result = count > 0
        formatted = f"exists_check({table}): {'EXISTS' if result else 'NOT FOUND'} ({count} rows)"

    return {
        "table": table,
        "conditions": conditions,
        "resolved_conditions": resolved_conditions,
        "what": what_lower,
        "result": result,
        "formatted": formatted,
        "resolved_refs": resolved_refs,
        "error": None,
    }






_VALID_WHAT_CROSS = frozenset({"can_join", "overlap", "cardinality"})


def query_cross_column(
    csv_path: str,
    source_table: str,
    source_column: str,
    target_table: str,
    target_column: str,
    what: str,
    dtype_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    
    df_src = _load_table(csv_path, source_table, dtype_map)
    if df_src is None:
        return _cross_error_result(source_table, source_column, target_table, target_column, what,
                                   f"source table '{source_table}' not found")

    df_tgt = _load_table(csv_path, target_table, dtype_map)
    if df_tgt is None:
        return _cross_error_result(source_table, source_column, target_table, target_column, what,
                                   f"target table '{target_table}' not found")

    if source_column not in df_src.columns:
        return _cross_error_result(source_table, source_column, target_table, target_column, what,
                                   f"column '{source_column}' not found in '{source_table}'")

    if target_column not in df_tgt.columns:
        return _cross_error_result(source_table, source_column, target_table, target_column, what,
                                   f"column '{target_column}' not found in '{target_table}'")

    col_src = df_src[source_column].dropna().astype(str).unique()
    col_tgt = df_tgt[target_column].dropna().astype(str).unique()

    src_vals = set(col_src)
    tgt_vals = set(col_tgt)
    overlap_vals = src_vals & tgt_vals
    n_overlap = len(overlap_vals)
    n_unique_src = len(src_vals)
    n_unique_tgt = len(tgt_vals)

    what_lower = what.lower().strip()

    if what_lower not in _VALID_WHAT_CROSS:
        return _cross_error_result(source_table, source_column, target_table, target_column, what,
                                   f"unknown 'what': '{what}' — valid: {', '.join(sorted(_VALID_WHAT_CROSS))}")

    if what_lower == "can_join":
        result = n_overlap > 0
        formatted = (f"can_join({source_table}.{source_column} ↔ {target_table}.{target_column}): "
                     f"{str(result).upper()} ({n_overlap}/{min(n_unique_src, n_unique_tgt)} overlap)")

    elif what_lower == "overlap":
        sorted_overlap = sorted(overlap_vals, key=lambda v: hashlib.md5(str(v).encode()).hexdigest())
        if n_overlap == 0:
            overlap_list = []
            formatted = (f"cross_overlap({source_table}.{source_column} ↔ {target_table}.{target_column}): "
                         f"0/{min(n_unique_src, n_unique_tgt)} overlap "
                         f"(src unique={n_unique_src}, tgt unique={n_unique_tgt})")
        elif n_overlap <= 5:
            overlap_list = list(overlap_vals)
            formatted = (f"cross_overlap({source_table}.{source_column} ↔ {target_table}.{target_column}): "
                         f"{n_overlap}/{min(n_unique_src, n_unique_tgt)} overlap "
                         f"(src unique={n_unique_src}, tgt unique={n_unique_tgt}), "
                         f"shared values: [{', '.join(sorted_overlap)}]")
        else:
            sample_overlap = sorted_overlap[:5]
            overlap_list = sorted_overlap
            formatted = (f"cross_overlap({source_table}.{source_column} ↔ {target_table}.{target_column}): "
                         f"{n_overlap}/{min(n_unique_src, n_unique_tgt)} overlap "
                         f"(src unique={n_unique_src}, tgt unique={n_unique_tgt}), "
                         f"shared values: [{', '.join(sample_overlap)}, ...]")
        result = {
            "n_overlap": n_overlap,
            "overlap_values": overlap_list,
            "n_unique_src": n_unique_src,
            "n_unique_tgt": n_unique_tgt,
        }

    else:  
        if n_overlap == 0:
            result = "UNJOINABLE"
            formatted = (f"cardinality({source_table}.{source_column} ↔ {target_table}.{target_column}): "
                         f"UNJOINABLE (no overlap)")
        else:
            
            
            
            
            

            src_overlap_df = df_src[df_src[source_column].astype(str).isin(overlap_vals)]
            tgt_overlap_df = df_tgt[df_tgt[target_column].astype(str).isin(overlap_vals)]

            src_counts = src_overlap_df[source_column].astype(str).value_counts()
            tgt_counts = tgt_overlap_df[target_column].astype(str).value_counts()

            src_max_count = int(src_counts.max()) if len(src_counts) > 0 else 1
            tgt_max_count = int(tgt_counts.max()) if len(tgt_counts) > 0 else 1

            
            src_is_unique = (src_max_count == 1)
            tgt_is_unique = (tgt_max_count == 1)

            if src_is_unique and tgt_is_unique:
                result = "1:1"
            elif src_is_unique and not tgt_is_unique:
                result = "1:N"
            elif not src_is_unique and tgt_is_unique:
                result = "N:1"
            else:
                result = "N:N"

            formatted = (f"cardinality({source_table}.{source_column} ↔ {target_table}.{target_column}): "
                         f"{result} (src max count={src_max_count}, tgt max count={tgt_max_count}, "
                         f"overlap={n_overlap})")

    return {
        "source_table": source_table,
        "source_column": source_column,
        "target_table": target_table,
        "target_column": target_column,
        "what": what_lower,
        "result": result,
        "formatted": formatted,
        "error": None,
    }


def _cross_error_result(
    src_t: str, src_c: str, tgt_t: str, tgt_c: str, what: str, msg: str
) -> dict[str, Any]:
    return {
        "source_table": src_t,
        "source_column": src_c,
        "target_table": tgt_t,
        "target_column": tgt_c,
        "what": what,
        "result": None,
        "formatted": f"[FACT_RETRIEVAL] query_cross_column ERROR: {msg}",
        "error": msg,
    }

def _load_table(
    csv_path: str,
    table: str,
    dtype_map: dict[str, dict[str, str]] | None = None,
) -> pd.DataFrame | None:
    
    if os.path.isfile(csv_path) and csv_path.endswith(".csv"):
        try:
            if dtype_map:
                
                table_dtypes = dtype_map.get(os.path.splitext(os.path.basename(csv_path))[0], {})
                return pd.read_csv(csv_path, dtype=table_dtypes)
            return pd.read_csv(csv_path)
        except Exception:
            return None

    csv_dir = csv_path
    if os.path.isdir(csv_dir):
        csv_file = os.path.join(csv_dir, f"{table}.csv")
        if os.path.isfile(csv_file):
            try:
                if dtype_map and table in dtype_map:
                    return pd.read_csv(csv_file, dtype=dtype_map[table])
                return pd.read_csv(csv_file)
            except Exception:
                pass

        for fname in os.listdir(csv_dir):
            if fname.endswith(".csv") and os.path.splitext(os.path.basename(fname))[0] == table:
                try:
                    if dtype_map and table in dtype_map:
                        return pd.read_csv(os.path.join(csv_dir, fname), dtype=dtype_map[table])
                    return pd.read_csv(os.path.join(csv_dir, fname))
                except Exception:
                    pass

    return None


def _fmt(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.4g}"
    return str(val)


def _format_conditions_for_display(conditions: dict) -> str:
    parts = []
    for col, cond in conditions.items():
        if isinstance(cond, dict):
            op = cond.get("op", "==")
            val = cond.get("val", "")
            if isinstance(val, list):
                if len(val) <= 3:
                    val_str = ", ".join(str(v) for v in val)
                else:
                    val_str = f"{', '.join(str(v) for v in val[:3])} ..."
                parts.append(f"{col} {op} [{val_str}]")
            else:
                parts.append(f"{col} {op} {val}")
        else:
            parts.append(f"{col}={cond}")
    return ", ".join(parts)


def _error_result(table: str, column: str, what: str, msg: str) -> dict[str, Any]:
    return {
        "column": column,
        "table": table,
        "what": what,
        "result": None,
        "formatted": f"[FACT_RETRIEVAL] ERROR: {msg}",
        "error": msg,
    }


def _filter_error_result(table: str, conditions: dict, what: str, msg: str) -> dict[str, Any]:
    cond_desc = _format_conditions_for_display(conditions)
    return {
        "table": table,
        "conditions": conditions,
        "what": what,
        "result": None,
        "formatted": f"[FACT_RETRIEVAL] ERROR: {msg}; conditions: [{cond_desc}]",
        "error": msg,
    }






def parse_action(action_struct: dict | None) -> dict[str, Any]:
    
    if not isinstance(action_struct, dict):
        return {
            "function": "",
            "params": {},
            "error": f"action_struct must be a dict, got {type(action_struct).__name__}",
            "resolved": False,
        }

    func = str(action_struct.get("function", "")).strip().lower()
    params = action_struct.get("params", {})

    if not func:
        return {
            "function": "",
            "params": params,
            "error": "function field is missing or empty",
            "resolved": False,
        }

    if func not in ("query_column", "query_filter", "query_cross_column"):
        return {
            "function": func,
            "params": params,
            "error": f"unknown function '{func}' — valid: query_column, query_filter, query_cross_column",
            "resolved": False,
        }

    
    if func == "query_column":
        table = _str_field(params.get("table"))
        column = _str_field(params.get("column"))
        what = _str_field(params.get("what", ""))

        errors = []
        if not table:
            errors.append("table is required")
        if not column:
            errors.append("column is required")
        if not what:
            errors.append("what is required")
        elif what.lower().strip() not in _VALID_WHAT_COLUMN:
            errors.append(f"invalid what='{what}' — valid: {', '.join(sorted(_VALID_WHAT_COLUMN))}")

        if errors:
            return {
                "function": func,
                "params": params,
                "error": "; ".join(errors),
                "resolved": False,
            }

        return {
            "function": "query_column",
            "params": {
                "table": table,
                "column": column,
                "what": what.lower().strip(),
            },
            "error": None,
            "resolved": True,
        }

    
    if func == "query_cross_column":
        source_table = _str_field(params.get("source_table"))
        source_column = _str_field(params.get("source_column"))
        target_table = _str_field(params.get("target_table"))
        target_column = _str_field(params.get("target_column"))
        what = _str_field(params.get("what", ""))

        errors = []
        if not source_table:
            errors.append("source_table is required")
        if not source_column:
            errors.append("source_column is required")
        if not target_table:
            errors.append("target_table is required")
        if not target_column:
            errors.append("target_column is required")
        if not what:
            errors.append("what is required")
        elif what.lower().strip() not in _VALID_WHAT_CROSS:
            errors.append(f"invalid what='{what}' — valid: {', '.join(sorted(_VALID_WHAT_CROSS))}")

        if errors:
            return {
                "function": func,
                "params": params,
                "error": "; ".join(errors),
                "resolved": False,
            }

        return {
            "function": "query_cross_column",
            "params": {
                "source_table": source_table,
                "source_column": source_column,
                "target_table": target_table,
                "target_column": target_column,
                "what": what.lower().strip(),
            },
            "error": None,
            "resolved": True,
        }
    if func == "query_filter":
        table = _str_field(params.get("table"))
        conditions = params.get("conditions", {})
        what = _str_field(params.get("what", ""))

        errors = []
        if not table:
            errors.append("table is required")
        if not conditions:
            errors.append("conditions is required and cannot be empty")
        elif not isinstance(conditions, dict):
            errors.append("conditions must be a dict")
        if not what:
            errors.append("what is required")
        elif what.lower().strip() not in _VALID_WHAT_FILTER:
            errors.append(f"invalid what='{what}' — valid: {', '.join(sorted(_VALID_WHAT_FILTER))}")

        if errors:
            return {
                "function": func,
                "params": params,
                "error": "; ".join(errors),
                "resolved": False,
            }

        
        for col, cond in conditions.items():
            if isinstance(cond, dict) and "from_result_of" in cond:
                ref_idx = cond["from_result_of"]
                if not isinstance(ref_idx, int):
                    errors.append(f"from_result_of must be an integer, got {type(ref_idx).__name__}")

        if errors:
            return {
                "function": func,
                "params": params,
                "error": "; ".join(errors),
                "resolved": False,
            }

        return {
            "function": "query_filter",
            "params": {
                "table": table,
                "conditions": conditions,
                "what": what.lower().strip(),
            },
            "error": None,
            "resolved": True,
        }

    
    return {
        "function": func,
        "params": params,
        "error": f"unhandled function '{func}'",
        "resolved": False,
    }


def _str_field(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()






def _enrich_result(
    primitive_result: dict[str, Any],
    parsed: dict[str, Any],
) -> dict[str, Any]:
    
    error = primitive_result.get("error")
    func_name = parsed.get("function", "")

    evidence = ""
    if error:
        evidence = f"[FACT_RETRIEVAL] {error}"
    else:
        fmt = primitive_result.get("formatted", "")
        evidence = f"[FACT_RETRIEVAL]\n  {fmt}" if fmt else ""

    return {
        "evidence": evidence,
        "result": primitive_result.get("result"),
        "function_called": func_name,
        "params": parsed.get("params", {}),
        "resolved": error is None,
        "raw_prompt": f"parse_action → {func_name}({parsed.get('params', {})})",
        "raw_response": primitive_result,
        "thinking": "",
    }






def execute(
    clarification_action: dict | list | str,
    csv_path: str,
    oracle_client=None,
    oracle_model: str = "",
    table_schema: str = "",
    resolution_cache: dict[int, dict] | None = None,
) -> dict[str, Any]:
    
    
    
    dtype_map: dict[str, dict[str, str]] = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dtype_map = infer_full_dtype(csv_path)
    except Exception:
        pass  

    
    if isinstance(clarification_action, str):
        return {
            "evidence": f"[FACT_RETRIEVAL] LEGACY_FORMAT: string action no longer supported — use structured format: {clarification_action[:80]}",
            "result": None,
            "function_called": None,
            "params": {},
            "resolved": False,
            "raw_prompt": f"string action (legacy): '{clarification_action[:100]}'",
            "raw_response": "",
            "thinking": "",
        }

    
    if isinstance(clarification_action, dict):
        parsed = parse_action(clarification_action)
        if not parsed.get("resolved"):
            return {
                "evidence": f"[FACT_RETRIEVAL] VALIDATION_FAILED: {parsed.get('error', 'unknown')}",
                "result": None,
                "function_called": parsed.get("function", ""),
                "params": parsed.get("params", {}),
                "resolved": False,
                "raw_prompt": f"parse_action({clarification_action}) → error: {parsed.get('error')}",
                "raw_response": "",
                "thinking": "",
            }

        return _enrich_result(
            _execute_primitive(
                func_name=parsed["function"],
                params=parsed["params"],
                csv_path=csv_path,
                resolution_cache=resolution_cache,
                dtype_map=dtype_map,
            ),
            parsed,
        )

    
    if isinstance(clarification_action, list):
        results = []
        cache: dict[int, dict] = {}
        evidence_parts = []

        for i, item in enumerate(clarification_action):
            if not isinstance(item, dict):
                results.append({
                    "index": i,
                    "error": f"item {i} must be dict, got {type(item).__name__}",
                })
                continue

            parsed = parse_action(item)
            if not parsed.get("resolved"):
                results.append({
                    "index": i,
                    "error": parsed.get("error"),
                    "function": parsed.get("function", ""),
                })
                evidence_parts.append(f"[FACT_RETRIEVAL] VALIDATION_FAILED[{i}]: {parsed.get('error')}")
                continue

            func_name = parsed["function"]
            params = parsed["params"]

            
            if func_name == "query_filter":
                resolved_cache: dict[int, list] = {
                    idx: {"result": cache[idx]["result"]["result"], "column": cache[idx]["result"]["column"]}
                    for idx in cache
                    if "result" in cache[idx] and cache[idx]["result"].get("result") is not None
                }
            else:
                resolved_cache = None

            result_dict = _execute_primitive(
                func_name,
                params,
                csv_path,
                resolved_cache,
                dtype_map,
            )

            cache[i] = {"result": result_dict, "params": params}

            results.append({
                "index": i,
                "function": func_name,
                "params": params,
                "result": result_dict.get("result"),
                "formatted": result_dict.get("formatted", ""),
            })

            if result_dict.get("formatted"):
                evidence_parts.append(f"[{i}] {result_dict['formatted']}")

        merged_evidence = "\n".join(evidence_parts) if evidence_parts else "(no results)"
        return {
            "evidence": f"[FACT_RETRIEVAL]\n{merged_evidence}",
            "result": results,
            "function_called": "query_column+query_filter (batch)",
            "params": {"batch_size": len(clarification_action)},
            "resolved": all(
                r.get("error") is None for r in results
                if isinstance(r, dict) and "error" in r
            ),
            "raw_prompt": f"batch execute {len(clarification_action)} actions",
            "raw_response": str(results),
            "thinking": "",
        }

    
    return {
        "evidence": f"[FACT_RETRIEVAL] UNKNOWN_FORMAT: expected dict or list, got {type(clarification_action).__name__}",
        "result": None,
        "function_called": None,
        "params": {},
        "resolved": False,
        "raw_prompt": f"type={type(clarification_action).__name__}",
        "raw_response": "",
        "thinking": "",
    }


def _execute_primitive(
    func_name: str,
    params: dict,
    csv_path: str,
    resolution_cache: dict[int, list] | None = None,
    dtype_map: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    table = params.get("table", "")
    column = params.get("column", "")
    what = params.get("what", "")
    conditions = params.get("conditions", {})

    try:
        if func_name == "query_column":
            result_dict = query_column(csv_path, table, column, what, dtype_map)
            return result_dict

        elif func_name == "query_filter":
            result_dict = query_filter(
                csv_path=csv_path,
                table=table,
                conditions=conditions,
                what=what,
                resolution_cache=resolution_cache,
                dtype_map=dtype_map,
            )
            return result_dict

        elif func_name == "query_cross_column":
            result_dict = query_cross_column(
                csv_path=csv_path,
                source_table=params.get("source_table", ""),
                source_column=params.get("source_column", ""),
                target_table=params.get("target_table", ""),
                target_column=params.get("target_column", ""),
                what=params.get("what", ""),
                dtype_map=dtype_map,
            )
            return result_dict

        else:
            return {
                "formatted": f"[FACT_RETRIEVAL] UNKNOWN_FUNCTION: {func_name}",
                "error": f"unhandled function: {func_name}",
            }

    except Exception as e:
        return {
            "formatted": f"[FACT_RETRIEVAL] EXECUTION_ERROR: {type(e).__name__}: {e}",
            "error": f"{type(e).__name__}: {e}",
        }
