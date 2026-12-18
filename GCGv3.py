
import json
import os
import sys
import time
from datetime import datetime, timedelta
from openai import OpenAI

QWEN_BASE_URL = "https://llm-17kyef3me6crkph1.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"

from core import (
    _INTERRUPTED,
    _sigint_handler,
    ManifestManager,
)
from core.interrupt import setup_interrupt_handler
from phases import (
    _parse_phase1_clarification_action,
    generate_phase1_prompt,
    generate_phase3_prompt,
    generate_schema_prompt,
    run_phase2,
    PHASE1_SYSTEM_ROLE,
    PHASE3_SYSTEM_ROLE,
)
from Action.Phase2 import _build_phase3_context
from utils import (
    PhaseLogger,
    decouple_question_schema,
    get_model_response,
    get_gpt_aggregator_base_url,
    get_gemini_aggregator_base_url,
    is_gemini_aggregator_model,
    make_client,
)


setup_interrupt_handler()





def new_directory(path: str) -> None:
    
    if not os.path.exists(path):
        os.makedirs(path)


def load_supplemented_index(supplemented_path: str) -> dict:
    
    if not supplemented_path or not os.path.isfile(supplemented_path):
        return {}
    with open(supplemented_path, encoding="utf-8") as f:
        data = json.load(f)
    out: dict = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        qid = row.get("question_id")
        if qid is None:
            continue
        supp = row.get("supplementary_instruction", "")
        if supp:
            out[str(qid)] = str(supp).strip()
    return out


def load_logic_specs_index(logic_specs_path: str) -> dict:
    
    if not logic_specs_path or not os.path.isfile(logic_specs_path):
        return {}
    with open(logic_specs_path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        return {}
    out: dict = {}
    for row in data:
        if not isinstance(row, dict):
            continue
        qid = row.get("question_id")
        if qid is None:
            continue
        out[str(qid)] = row
    return out


def load_error_question_ids(eva_detail_path: str) -> set[str]:
    
    if not eva_detail_path or not os.path.isfile(eva_detail_path):
        print(f"[Warning] eva_detail.json not found at {eva_detail_path}, will process all questions.")
        return set()
    with open(eva_detail_path, encoding="utf-8") as f:
        data = json.load(f)
    details = data.get("details", []) if isinstance(data, dict) else []
    error_ids = set()
    for item in details:
        if isinstance(item, dict) and str(item.get("result", "")).casefold() in {"incorrect", "error", "wrong"}:
            qid = str(item.get("question_id", ""))
            if qid:
                error_ids.add(qid)
    print(f"[Filter] Found {len(error_ids)} error question_ids from {eva_detail_path}")
    return error_ids


def load_correct_question_ids(eva_detail_path: str) -> set[str]:
    
    if not eva_detail_path or not os.path.isfile(eva_detail_path):
        print(f"[Warning] eva_detail.json not found at {eva_detail_path}, will process all questions.")
        return set()
    with open(eva_detail_path, encoding="utf-8") as f:
        data = json.load(f)
    details = data.get("details", []) if isinstance(data, dict) else []
    correct_ids = set()
    for item in details:
        if isinstance(item, dict) and str(item.get("result", "")).casefold() in {"correct", "right"}:
            qid = str(item.get("question_id", ""))
            if qid:
                correct_ids.add(qid)
    print(f"[Filter] Found {len(correct_ids)} correct question_ids from {eva_detail_path}")
    return correct_ids


def filter_lists_by_ids(
    question_id_list: list,
    question_list: list,
    db_path_list: list,
    knowledge_list: list | None,
    gold_code_list: list | None,
    target_ids: set[str],
) -> tuple[list, list, list, list | None, list | None]:
    
    filtered_qids, filtered_qs, filtered_paths = [], [], []
    filtered_know = [] if knowledge_list else None
    filtered_gold = [] if gold_code_list else None

    for idx, qid in enumerate(question_id_list):
        if str(qid) in target_ids:
            filtered_qids.append(qid)
            filtered_qs.append(question_list[idx])
            filtered_paths.append(db_path_list[idx])
            if knowledge_list:
                filtered_know.append(knowledge_list[idx])
            if gold_code_list:
                filtered_gold.append(gold_code_list[idx])

    return filtered_qids, filtered_qs, filtered_paths, filtered_know, filtered_gold


def _write_final_outputs(
    data_output_path: str,
    question_list: list,
    question_id_list: list,
    gold_code_list: list,
    manifest_mgr,
) -> None:
    
    mode = 'dev'
    new_directory(data_output_path)

    manifest = manifest_mgr.manifest
    entries = manifest.get("entries", [])
    total_entries = len(entries)

    
    
    
    completed_entries = []
    for entry in entries:
        if entry.get("status") == "completed" and entry.get("snapshot"):
            snap = entry["snapshot"]
            completed_entries.append((entry["index"], snap))

    completed_entries.sort(key=lambda x: x[0])
    n_completed = len(completed_entries)

    
    output_name = os.path.join(data_output_path, f'predict_{mode}.json')
    cleaned_responses = []
    for _, snap in completed_entries:
        resp = snap.get("response", {})
        cleaned_entry = {
            'question': snap.get('question', ''),
            'code': resp.get('code', ''),
            'db_id': snap.get('db_id', ''),
            'question_id': snap.get('question_id', ''),
        }
        cleaned_responses.append(cleaned_entry)

    tmp_out = output_name + f".{total_entries:03d}.tmp"
    with open(tmp_out, 'w', encoding='utf-8') as f:
        json.dump(cleaned_responses, f, indent=4, ensure_ascii=False)
    os.replace(tmp_out, output_name)

    
    full_log_path = os.path.join(data_output_path, f'full_log_{mode}.json')
    full_data = {}
    for ordinal, (idx, snap) in enumerate(completed_entries):
        phase2_details = snap.get("phase2_details", {})
        ambiguity_states = phase2_details.get("ambiguity_states", [])

        cleaned_states = []
        for state in ambiguity_states:
            cleaned_states.append({
                "gap_description": state.get("gap_description", ""),
                "original_clarification_question": state.get("original_clarification_question", ""),
                "sub_question": state.get("sub_question", ""),
                "domain": state.get("domain", ""),
                "classification_reasoning": state.get("classification_reasoning", ""),
                "llm_action": state.get("llm_action"),
                "answer": state.get("answer"),
                "condition": state.get("condition"),
                "confidence": state.get("confidence", "ambiguous"),
                "evidence": state.get("evidence", ""),
                "resolved": state.get("resolved", False),
            })

        domains = list(set(a.get("domain", "?") for a in cleaned_states if a.get("domain")))
        resp = snap.get("response", {})

        full_data[str(ordinal)] = {
            "question": snap.get("question", ""),
            "question_id": snap.get("question_id", ""),
            "gold_code": snap.get("gold_code", ""),
            "answer_Phase1": snap.get("answer_Phase1", ""),
            "answer_Phase2_merged": snap.get("answer_Phase2", ""),
            "phase2_domains": domains,
            "phase2_ambiguity_count": len(cleaned_states),
            "phase2_resolved_count": sum(1 for a in cleaned_states if a.get("resolved")),
            "phase2_ambiguity_states": cleaned_states,
            "phase2_classifier_outputs": phase2_details.get("classifier_outputs", []),
            "final_code": resp.get("code", ""),
            "supplementary_instruction": snap.get("supplementary_instruction", ""),
        }

    tmp_log = full_log_path + f".{total_entries:03d}.tmp"
    with open(tmp_log, 'w', encoding='utf-8') as f:
        json.dump(full_data, f, indent=4, ensure_ascii=False)
    os.replace(tmp_log, full_log_path)

    print(f'Results saved to: {output_name}  ({n_completed}/{total_entries} entries)')
    print(f'Full logs saved to: {full_log_path}')






def collect_response_from_gpt_3phase_thinking(
    db_path_list: list[str],
    question_list: list[str],
    question_id_list: list[int],
    api_key: str,
    engine: str,
    knowledge_list: list[str] | None = None,
    limit_count: int | None = None,
    logic_specs_by_id: dict | None = None,
    oracle_model: str | None = None,
    enable_business_logic: bool = True,
    data_output_path: str = "./exp_result",
    gold_code_list: list[str] | None = None,
    enable_thinking: bool = True,
    supp_by_qid: dict | None = None,
    deepseek_client=None,
    deepseek_engine: str | None = None,
    deepseek_thinking: bool = False,
    oracle_thinking: bool = False,
    gpt_client=None,
    gpt_engine: str | None = None,
    gpt_thinking: bool = False,
    gemini_client=None,
    gemini_engine: str | None = None,
    gemini_thinking: bool = False,
    qwen_client=None,
    qwen_engine: str | None = None,
    qwen_thinking: bool = False,
    oracle_engine: str = "",
):
    
    response_list = []
    phase1_results: list = []
    phase2_results: list = []
    phase2_detail_results: list = []
    supplementary_instruction_list: list = []
    timing_records: list[dict] = []
    logic_specs_by_id = logic_specs_by_id or {}
    gold_code_list = gold_code_list or []
    oracle_model = oracle_model or engine

    
    
    
    
    target_client = None
    oracle_client = None
    if qwen_client is not None and oracle_model == qwen_engine:
        target_client = qwen_client
        oracle_client = qwen_client
        
    elif deepseek_client is not None and oracle_model == deepseek_engine:
        target_client = deepseek_client
        oracle_client = deepseek_client
    elif gpt_client is not None and oracle_model == gpt_engine:
        target_client = gpt_client
        oracle_client = gpt_client
    elif gemini_client is not None and oracle_model == gemini_engine:
        target_client = gemini_client
        oracle_client = gemini_client

    if oracle_client is None:
        
        local_target = make_client(engine)
        if local_target is not None:
            target_client = local_target
            
            oracle_client = make_client(oracle_model) or local_target
        else:
            target_client = OpenAI(api_key=api_key, base_url=QWEN_BASE_URL)
            oracle_client = OpenAI(api_key=api_key, base_url=QWEN_BASE_URL)

    max_questions = limit_count if limit_count is not None else len(question_list)
    question_list = question_list[:max_questions]
    db_path_list = db_path_list[:max_questions]
    question_id_list = question_id_list[:max_questions]
    if knowledge_list:
        knowledge_list = knowledge_list[:max_questions]
    if gold_code_list:
        gold_code_list = gold_code_list[:max_questions]

    
    
    
    oracle_suffix_fn = f'_oracle-{oracle_model}' if oracle_engine else ''
    logs_dir = f'./logs/{engine}_thinking{str(enable_thinking).lower()}_gcg{oracle_suffix_fn}'
    manifest_mgr = ManifestManager(logs_dir, engine, enable_thinking, oracle_model=oracle_model)
    start_idx = manifest_mgr.load_or_init(len(question_list), [int(q) for q in question_id_list])

    
    if args.reset_all:
        counts = manifest_mgr.reset_all()
        total = sum(counts.values())
        print(f"[Reset] All {total} entries reset to pending: {counts}")
        start_idx = 0

    if start_idx == 0 and not os.path.exists(manifest_mgr.manifest_path):
        print(f"Starting fresh run: engine={engine} thinking={enable_thinking}")
    elif start_idx < len(question_list):
        summary = manifest_mgr.summary()
        print(f"Resuming: engine={engine} thinking={enable_thinking}")
        print(f"  Status: completed={summary['completed']}  error={summary['error']}  pending={summary['pending']}  skipped={summary['skipped']}")
        print(f"  Starting from index {start_idx}")
    else:
        print(f"Run engine={engine} thinking={enable_thinking} already completed all {len(question_list)} entries.")
        return [], [], [], [], [], [], manifest_mgr

    total_questions = len(question_list)
    start_time = time.time()

    gold_code_by_qid: dict = {}
    for idx, qid in enumerate(question_id_list):
        if idx < len(gold_code_list):
            gold_code_by_qid[str(qid)] = gold_code_list[idx]
        else:
            gold_code_by_qid[str(qid)] = ""

    for i in range(start_idx, total_questions):
        
        if _INTERRUPTED:
            print(f"\n[Interrupt] Stopping at index {i}. Saving state...")
            manifest_mgr.update_entry(i, "in_progress")
            _write_final_outputs(
                data_output_path,
                question_list, question_id_list, gold_code_list,
                manifest_mgr,
            )
            print(f"[Interrupt] Manifest saved to: {manifest_mgr.manifest_path}")
            print("[Interrupt] Exiting now.")
            sys.exit(0)

        qid = question_id_list[i]
        question = question_list[i]
        db_path = db_path_list[i]
        knowledge = knowledge_list[i] if knowledge_list else None

        elapsed_time = time.time() - start_time
        avg_time = elapsed_time / (i - start_idx + 1) if i > start_idx else 0
        remaining = avg_time * (total_questions - i - 1)
        print(f"\n[Progress: {i+1}/{total_questions}]  qid={qid}  Remaining: {str(timedelta(seconds=int(remaining)))}")
        print(f"Question: {question[:80]}...")

        n_done = len(timing_records)
        if n_done > 0:
            sums = [0.0] * 6
            for r in timing_records:
                sums[0] += r.get("phase1_s", 0)
                sums[1] += r.get("phase2_total_s", 0)
                sums[2] += r.get("fact_s", 0)
                sums[3] += r.get("decision_s", 0)
                sums[4] += r.get("exec_s", 0)
                sums[5] += r.get("phase3_s", 0)
            avgs = [s / n_done for s in sums]
            total_avg = avgs[0] + avgs[1] + avgs[5]
            print(f"  Running avg ({n_done}q): P1={avgs[0]:.2f}s  P2={avgs[1]:.2f}s(f={avgs[2]:.2f}+d={avgs[3]:.2f}+e={avgs[4]:.2f})  P3={avgs[5]:.2f}s  Total={total_avg:.2f}s")

        logger = PhaseLogger(engine, qid, logs_dir)

        try:
            
            schema_prompt = generate_schema_prompt(db_path)
            logger.save_schema(schema_prompt)

            
            p1_start = time.time()
            p1_prompt = generate_phase1_prompt(schema_prompt, question, knowledge)
            if use_deepseek:
                ans_phase1 = get_model_response(
                    deepseek_client, p1_prompt, model_name=deepseek_engine,
                    system_content=PHASE1_SYSTEM_ROLE, enable_thinking=deepseek_thinking
                )
            elif use_gpt:
                ans_phase1 = get_model_response(
                    gpt_client, p1_prompt, model_name=gpt_engine,
                    system_content=PHASE1_SYSTEM_ROLE, enable_thinking=gpt_thinking
                )
            elif use_gemini:
                ans_phase1 = get_model_response(
                    gemini_client, p1_prompt, model_name=gemini_engine,
                    system_content=PHASE1_SYSTEM_ROLE, enable_thinking=gemini_thinking
                )
            elif use_qwen:
                ans_phase1 = get_model_response(
                    qwen_client, p1_prompt, model_name=qwen_engine,
                    system_content=PHASE1_SYSTEM_ROLE, enable_thinking=qwen_thinking
                )
            else:
                ans_phase1 = get_model_response(target_client, p1_prompt, model_name=engine, system_content=PHASE1_SYSTEM_ROLE, enable_thinking=enable_thinking)
            p1_time = time.time() - p1_start
            logger.save_phase1(p1_prompt, str(ans_phase1))
            phase1_results.append(ans_phase1)
            print(f"  -> Phase 1 Inquiry: {str(ans_phase1)[:100]}...")

            supp_by_qid = supp_by_qid or {}
            needs_supp, ambiguity_list = _parse_phase1_clarification_action(str(ans_phase1))
            gold_code = gold_code_by_qid.get(str(qid), "")
            supplementary_instruction = supp_by_qid.get(str(qid), "") if supp_by_qid else ""
            supplementary_instruction_list.append(supplementary_instruction)

            
            p2_start = time.time()
            oracle_answer, phase2_detail = run_phase2(
                ambiguity_list=ambiguity_list,
                question=question,
                gold_code=gold_code,
                csv_path=db_path,
                oracle_client=oracle_client,
                oracle_model=oracle_model,
                schema=schema_prompt,
                enable_business_logic=enable_business_logic,
                enable_thinking=oracle_thinking,
            )
            p2_time = time.time() - p2_start

            raw_llm_output = phase2_detail.pop("_raw_llm", "")
            classifier_prompt = phase2_detail.pop("_classifier_prompt", "")

            ambiguity_states = phase2_detail.get("ambiguity_states", [])
            if classifier_prompt:
                logger.save_phase2(classifier_prompt, raw_llm_output)
            logger.save_phase2_detail(phase2_detail)

            phase2_results.append(oracle_answer)
            phase2_detail_results.append(phase2_detail)
            n_ambiguities = len(ambiguity_states)
            n_resolved = sum(1 for a in ambiguity_states if a.get("resolved"))
            print(f"  -> Phase 2 [{n_resolved}/{n_ambiguities} resolved] {oracle_answer[:100]}...")

            
            p3_start = time.time()
            phase3_context = _build_phase3_context(ambiguity_states)
            p3_prompt = generate_phase3_prompt(schema_prompt, question, knowledge, phase3_context, supplementary_instruction)
            if use_deepseek:
                resp_p3 = get_model_response(
                    deepseek_client, p3_prompt, model_name=deepseek_engine,
                    is_code_generation=True, system_content=PHASE3_SYSTEM_ROLE, enable_thinking=deepseek_thinking
                )
            elif use_gpt:
                resp_p3 = get_model_response(
                    gpt_client, p3_prompt, model_name=gpt_engine,
                    is_code_generation=True, system_content=PHASE3_SYSTEM_ROLE, enable_thinking=gpt_thinking
                )
            elif use_gemini:
                resp_p3 = get_model_response(
                    gemini_client, p3_prompt, model_name=gemini_engine,
                    is_code_generation=True, system_content=PHASE3_SYSTEM_ROLE, enable_thinking=gemini_thinking
                )
            elif use_qwen:
                resp_p3 = get_model_response(
                    qwen_client, p3_prompt, model_name=qwen_engine,
                    is_code_generation=True, system_content=PHASE3_SYSTEM_ROLE, enable_thinking=qwen_thinking
                )
            else:
                resp_p3 = get_model_response(target_client, p3_prompt, model_name=engine, is_code_generation=True, system_content=PHASE3_SYSTEM_ROLE, enable_thinking=enable_thinking)
            p3_time = time.time() - p3_start

            timing_records.append({
                "qid": qid,
                "phase1_s": round(p1_time, 3),
                "phase2_total_s": round(p2_time, 3),
                "phase3_s": round(p3_time, 3),
            })

            code = resp_p3.get('code', '').strip()
            thinking = resp_p3.get('thinking', '').strip()

            db_id = os.path.basename(db_path.rstrip('/\\'))
            code_entry = {
                'question': question,
                'code': code,
                'thinking': thinking,
                'db_id': db_id,
                'question_id': qid,
            }
            response_list.append(code_entry)

            logger.save_phase3(p3_prompt, json.dumps({"code": code, "thinking": thinking}, ensure_ascii=False))
            logger.save_code(code)
            if thinking:
                logger.save_thinking(thinking)

        except Exception as e:
            print(f"Error at index {i}: {e}")
            import traceback
            traceback.print_exc()
            db_id = os.path.basename(db_path.rstrip('/\\'))
            error_entry = {
                'question': question,
                'code': '',
                'thinking': f'Processing failed: {str(e)}',
                'db_id': db_id,
                'question_id': qid,
                'error': str(e)
            }
            response_list.append(error_entry)
            snapshot_data = {
                "index": i,
                "question_id": str(qid),
                "question": question,
                "db_id": db_id,
                "status": "error",
                "error": str(e),
                "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            manifest_mgr.update_entry(i, "error", snapshot_data, error=str(e))

        else:
            
            cleaned_phase2_detail = {k: v for k, v in phase2_detail_results[-1].items()
                                    if k not in ("_raw_llm", "_classifier_prompt")}
            snapshot_data = {
                "index": i,
                "question_id": str(qid),
                "question": question,
                "db_id": db_id,
                "gold_code": gold_code_by_qid.get(str(qid), ""),
                "response": code_entry,
                "answer_Phase1": ans_phase1,
                "answer_Phase2": oracle_answer,
                "phase2_details": cleaned_phase2_detail,
                "supplementary_instruction": supplementary_instruction_list[-1] if supplementary_instruction_list else "",
                "status": "completed",
                "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            manifest_mgr.update_entry(i, "completed", snapshot_data)

    print(f"Processing completed. Manifest: {manifest_mgr.manifest_path}")
    return response_list, phase1_results, phase2_results, phase2_detail_results, timing_records, supplementary_instruction_list, manifest_mgr






if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='GCGv3:  LGI-EDC （Phase1 + Phase2  + Phase3 ）')
    parser.add_argument('--engine', type=str, default='qwen3.6-27b',
                        help='（ qwen3.6-27b）')
    parser.add_argument('--oracle_model', type=str, default='qwen3.6-27b',
                        help='Oracle （ engine）')
    parser.add_argument('--oracle_engine', type=str, default='',
                        help='Oracle （； Phase2 Oracle ，'
                             ' Phase1/3  MaaS/DeepSeek 。'
                             '= --oracle_model  qwen3-max；'
                             '：qwen3.5-27b / deepseek-v4-pro  Phase1/3 。'
                             'Oracle  thinking 。')
    parser.add_argument('--enable_thinking', action='store_true',
                        help='（）')
    parser.add_argument('--disable_thinking', action='store_true',
                        help='')
    parser.add_argument('--oracle_thinking', action='store_true',
                        help='Phase2 Oracle （）')
    parser.add_argument('--limit', type=int, default=0,
                        help='（0=，0）')
    parser.add_argument('--filter_mode', type=str, default='all',
                        choices=['all', 'error', 'correct'],
                        help="（ all）")
    parser.add_argument('--eva_detail', type=str, default='',
                        help='eva_detail.json （filter_mode  error/correct ）')
    parser.add_argument('--eval_path', type=str,
                        default='./final_bird_pandas.json',
                        help='')
    parser.add_argument('--db_root', type=str,
                        default='./excel_database/',
                        help='')
    parser.add_argument('--api_key', type=str,
                        default='sk-ws-H.RYXIRMY.9Idt.MEYCIQDI9gLVdN1s1AO6fESjskFrttp9TdodaiKPVDVBMbk2DwIhAPA1U7TqkkXqZdThkY0AX02Xszoyd10KymVqqmTq6Xp9',
                        help='API Key')
    parser.add_argument('--use_knowledge', type=str, default='True',
                        choices=['True', 'False'],
                        help='（ True）')
    parser.add_argument('--deepseek_engine', type=str, default='',
                        help='Phase1/3  DeepSeek （ deepseek-v4-pro），')
    parser.add_argument('--deepseek_api_key', type=str, default='',
                        help='DeepSeek API Key（ deepseek_engine ）')
    parser.add_argument('--deepseek_thinking', action='store_true',
                        help='DeepSeek Phase1/3 （）')
    parser.add_argument('--disable_deepseek_thinking', action='store_true',
                        help=' DeepSeek ')
    parser.add_argument('--deepseek_base_url', type=str, default='',
                        help='DeepSeek API base_url（）')
    parser.add_argument('--gpt_engine', type=str, default='',
                        help='GPT （ gpt-5.4-mini），')
    parser.add_argument('--gpt_api_key', type=str, default='',
                        help='GPT  API Key（ gpt_engine ）')
    parser.add_argument('--gpt_base_url', type=str, default='',
                        help='GPT  base_url（ https://api.ofox.ai/v1）')
    parser.add_argument('--gpt_thinking', action='store_true',
                        help='GPT  Phase1/3 （； gpt-5.4-mini ）')
    parser.add_argument('--disable_gpt_thinking', action='store_true',
                        help=' GPT ')
    parser.add_argument('--gemini_engine', type=str, default='',
                        help='Gemini （ gemini-3-flash-preview），')
    parser.add_argument('--gemini_api_key', type=str, default='',
                        help='Gemini  API Key（ gemini_engine ）')
    parser.add_argument('--gemini_base_url', type=str, default='',
                        help='Gemini  base_url（ https://cloud.dataeyes.ai/v1）')
    parser.add_argument('--gemini_thinking', action='store_true',
                        help='Gemini  Phase1/3 （； gemini-3-flash-preview ）')
    parser.add_argument('--disable_gemini_thinking', action='store_true',
                        help=' Gemini ')
    parser.add_argument('--qwen_engine', type=str, default='',
                        help='Qwen MaaS （ qwen3.5-27b），')
    parser.add_argument('--qwen_api_key', type=str, default='',
                        help='Qwen MaaS API Key（ qwen_engine ）')
    parser.add_argument('--qwen_base_url', type=str, default='',
                        help='Qwen MaaS base_url（ https://llm-docux8b3stt003rm.cn-beijing.maas.aliyuncs.com/compatible-mode/v1）')
    parser.add_argument('--qwen_thinking', action='store_true',
                        help='Qwen MaaS Phase1/3 （）')
    parser.add_argument('--disable_qwen_thinking', action='store_true',
                        help=' Qwen MaaS ')
    parser.add_argument('--reset_all', action='store_true',
                        help=' pending，（）')
    args = parser.parse_args()

    
    _here = os.path.dirname(os.path.abspath(__file__))
    mode = 'dev'
    engine = args.engine
    oracle_model = args.oracle_model
    api_key = args.api_key
    enable_thinking = args.enable_thinking and not args.disable_thinking
    oracle_thinking = args.oracle_thinking
    limit_count = args.limit if args.limit > 0 else None
    use_knowledge = args.use_knowledge
    eval_path = args.eval_path
    db_root_path = args.db_root
    filter_mode = args.filter_mode
    eva_detail_path = args.eva_detail
    enable_type_b_probes = True
    deepseek_engine = args.deepseek_engine
    deepseek_api_key = args.deepseek_api_key
    deepseek_thinking = args.deepseek_thinking and not args.disable_deepseek_thinking
    deepseek_base_url = args.deepseek_base_url or "https://api.deepseek.com"
    use_deepseek = bool(deepseek_engine)

    gpt_engine = args.gpt_engine
    gpt_api_key = args.gpt_api_key
    gpt_base_url = args.gpt_base_url or get_gpt_aggregator_base_url()
    gpt_thinking = args.gpt_thinking and not args.disable_gpt_thinking
    use_gpt = bool(gpt_engine)

    gemini_engine = args.gemini_engine
    gemini_api_key = args.gemini_api_key
    gemini_base_url = args.gemini_base_url or get_gemini_aggregator_base_url()
    gemini_thinking = args.gemini_thinking and not args.disable_gemini_thinking
    use_gemini = bool(gemini_engine)

    qwen_engine = args.qwen_engine
    qwen_api_key = args.qwen_api_key
    qwen_base_url = args.qwen_base_url or QWEN_BASE_URL
    qwen_thinking = args.qwen_thinking and not args.disable_qwen_thinking
    use_qwen = bool(qwen_engine)

    
    deepseek_client = None
    if use_deepseek:
        from openai import OpenAI as DeepSeekOpenAI
        deepseek_client = DeepSeekOpenAI(
            api_key=deepseek_api_key,
            base_url=deepseek_base_url
        )
        print(f"[DeepSeek] engine={deepseek_engine}, base_url={deepseek_base_url}, thinking={deepseek_thinking}")

    
    gpt_client = None
    if use_gpt:
        from openai import OpenAI as GPTAggregatorOpenAI
        gpt_client = GPTAggregatorOpenAI(
            api_key=gpt_api_key,
            base_url=gpt_base_url,
        )
        print(f"[GPT-Aggregator] engine={gpt_engine}, base_url={gpt_base_url}, thinking={gpt_thinking}")

    
    
    gemini_client = None
    if use_gemini:
        if is_gemini_aggregator_model(gemini_engine) and not args.gemini_base_url:
            gemini_base_url = get_gemini_aggregator_base_url()
        import httpx
        from openai import OpenAI as GeminiAggregatorOpenAI
        gemini_http_client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=180.0, write=30.0, pool=30.0)
        )
        gemini_client = GeminiAggregatorOpenAI(
            api_key=gemini_api_key,
            base_url=gemini_base_url,
            http_client=gemini_http_client,
        )
        print(f"[Gemini-Aggregator] engine={gemini_engine}, base_url={gemini_base_url}, thinking={gemini_thinking}")

    
    
    qwen_client = None
    if use_qwen:
        from openai import OpenAI as QwenOpenAI
        qwen_client = QwenOpenAI(
            api_key=qwen_api_key,
            base_url=qwen_base_url,
        )
        print(f"[Qwen-MaaS] engine={qwen_engine}, base_url={qwen_base_url}, thinking={qwen_thinking}")

    
    
    
    
    
    
    
    _MAAS_QWEN_VARIANTS = frozenset({"qwen3.5-27b", "qwen3.5-35b-a3b"})
    if args.oracle_engine:
        oe = args.oracle_engine
        if use_qwen and oe == qwen_engine:
            oracle_model = oe
            oracle_thinking = qwen_thinking
        elif use_qwen and oe in _MAAS_QWEN_VARIANTS:
            
            oracle_model = oe
            oracle_thinking = qwen_thinking
        elif use_deepseek and oe == deepseek_engine:
            oracle_model = oe
            oracle_thinking = deepseek_thinking
        elif oe == engine:
            
            oracle_model = oe
            oracle_thinking = enable_thinking
        else:
            raise ValueError(
                f"--oracle_engine={oe!r}  Phase1/3 "
                f"（qwen_engine={qwen_engine!r}, deepseek_engine={deepseek_engine!r}, "
                f"gpt_engine={gpt_engine!r}, gemini_engine={gemini_engine!r}, engine={engine!r}）。"
                " --qwen_engine / --deepseek_engine / --gpt_engine / --gemini_engine 。"
            )
        print(f"[Oracle-Override] oracle_engine={oracle_model}, oracle_thinking={oracle_thinking}")

    
    
    oracle_suffix = f'_oracle-{oracle_model}' if args.oracle_engine else ''
    data_output_path = f'./exp_result/{engine}_thinking{str(enable_thinking).lower()}_gcg{oracle_suffix}'
    logic_specs_path = os.path.join(
        _here,
        'qwen3-max-code-new',
        'exp_result',
        'logic_specs.json',
    )
    supplemented_path = os.path.join(_here, '..', 'final_bird_pandas_supplemented.json')

    print(f"Loading data from {eval_path}...")
    eval_data = json.load(open(eval_path, 'r', encoding="utf-8"))

    question_id_list, question_list, db_path_list, knowledge_list, gold_code_list = decouple_question_schema(
        datasets=eval_data,
        db_root_path=db_root_path
    )

    
    if filter_mode in ('error', 'correct'):
        if not os.path.isfile(eva_detail_path):
            print(f"[Warning] eva_detail.json not found at {eva_detail_path}, will process all questions.")
        else:
            if filter_mode == 'error':
                target_qids = load_error_question_ids(eva_detail_path)
                if target_qids:
                    question_id_list, question_list, db_path_list, knowledge_list, gold_code_list = filter_lists_by_ids(
                        question_id_list, question_list, db_path_list, knowledge_list, gold_code_list, target_qids
                    )
            elif filter_mode == 'correct':
                target_qids = load_correct_question_ids(eva_detail_path)
                if target_qids:
                    question_id_list, question_list, db_path_list, knowledge_list, gold_code_list = filter_lists_by_ids(
                        question_id_list, question_list, db_path_list, knowledge_list, gold_code_list, target_qids
                    )
    else:
        print(f"[Filter] filter_mode='{filter_mode}', skipping eva_detail.json filtering, processing all questions.")

    logic_specs_by_id = load_logic_specs_index(logic_specs_path)
    print(f"Loaded logic_specs: {len(logic_specs_by_id)} entries from {logic_specs_path}")
    supp_by_qid = load_supplemented_index(supplemented_path)
    print(f"Loaded supplementary instructions: {len(supp_by_qid)} entries from {supplemented_path}")
    total_available = len(question_list)
    print(f"limit_count={limit_count} -> processing {'all' if limit_count == 0 else limit_count} of {total_available} questions")

    print(f"Starting 3-Phase Protocol v3 (filter_mode={filter_mode})...")
    print(f"Target Model: {engine}")
    
    effective_target_thinking = (
        qwen_thinking if use_qwen else
        deepseek_thinking if use_deepseek else
        gpt_thinking if use_gpt else
        gemini_thinking if use_gemini else
        enable_thinking
    )
    print(f"Oracle Model: {oracle_model}")
    print(f"Target Thinking Mode: {effective_target_thinking}  |  Oracle Thinking Mode: {oracle_thinking}")
    if use_deepseek:
        print(f"DeepSeek Engine: {deepseek_engine}, Thinking Mode: {deepseek_thinking}")
    if use_gpt:
        print(f"GPT Aggregator Engine: {gpt_engine}, Thinking Mode: {gpt_thinking}")
    if use_gemini:
        print(f"Gemini Aggregator Engine: {gemini_engine}, Thinking Mode: {gemini_thinking}")
    if use_qwen:
        print(f"Qwen MaaS Engine: {qwen_engine}, Thinking Mode: {qwen_thinking}")

    responses, p1_res, p2_res, p2_details, timing_records, supp_instr_list, manifest_mgr = collect_response_from_gpt_3phase_thinking(
        db_path_list=db_path_list,
        question_list=question_list,
        question_id_list=question_id_list,
        api_key=api_key,
        engine=engine,
        knowledge_list=knowledge_list if use_knowledge == 'True' else None,
        limit_count=limit_count,
        logic_specs_by_id=logic_specs_by_id,
        oracle_model=oracle_model,
        enable_business_logic=enable_type_b_probes,
        data_output_path=data_output_path,
        gold_code_list=gold_code_list,
        enable_thinking=enable_thinking,
        supp_by_qid=supp_by_qid,
        deepseek_client=deepseek_client,
        deepseek_engine=deepseek_engine,
        deepseek_thinking=deepseek_thinking,
        oracle_thinking=oracle_thinking,
        gpt_client=gpt_client,
        gpt_engine=gpt_engine,
        gpt_thinking=gpt_thinking,
        gemini_client=gemini_client,
        gemini_engine=gemini_engine,
        gemini_thinking=gemini_thinking,
        qwen_client=qwen_client,
        qwen_engine=qwen_engine,
        qwen_thinking=qwen_thinking,
        oracle_engine=args.oracle_engine,
    )

    
    n = len(timing_records)
    if n > 0:
        sums = {"phase1_s": 0.0, "phase2_total_s": 0.0, "phase3_s": 0.0}
        for r in timing_records:
            for k in sums:
                sums[k] += r.get(k, 0.0)
        avg = {k: round(sums[k] / n, 3) for k in sums}
        total_avg = round(sum(avg[k] for k in sums), 3)
        time_log = {
            "engine": engine,
            "oracle_model": oracle_model,
            "thinking": enable_thinking,
            "oracle_thinking": oracle_thinking,
            "count": n,
            "avg_phase1_s": avg["phase1_s"],
            "avg_phase2_total_s": avg["phase2_total_s"],
            "avg_phase3_s": avg["phase3_s"],
            "avg_total_s": total_avg,
            "per_question": timing_records,
        }
        time_log_path = os.path.join(data_output_path, "time_log.json")
        atomic_write_json(time_log_path, time_log)
        print(f"Time log saved to: {time_log_path}")
        print(f"  avg Phase1: {avg['phase1_s']}s  Phase2: {avg['phase2_total_s']}s  Phase3: {avg['phase3_s']}s  Total: {total_avg}s")

    _write_final_outputs(
        data_output_path,
        question_list, question_id_list, gold_code_list,
        manifest_mgr,
    )

    print(f'Successfully collected results from {engine} (thinking={enable_thinking}) for {mode} evaluation')
    print(f'Manifest and snapshots kept in: ./logs/{engine}_thinking{str(enable_thinking).lower()}_gcg/')
