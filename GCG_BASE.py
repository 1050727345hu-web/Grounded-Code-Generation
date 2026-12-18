
import argparse

import json
import os
import sys
import time
from datetime import datetime, timedelta
from openai import OpenAI

QWEN_BASE_URL = "https://llm-docux8b3stt003rm.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"

from core import _INTERRUPTED
from core.interrupt import setup_interrupt_handler
from core.manifest import ManifestManager
from phases import (
    generate_schema_prompt,
    generate_base_phase3_prompt,
    BASE_SYSTEM_ROLE,
)
from utils import (
    decouple_question_schema,
    get_model_response,
    get_gpt_aggregator_base_url,
    is_gpt_aggregator_model,
    get_gemini_aggregator_base_url,
    is_gemini_aggregator_model,
)

setup_interrupt_handler()





def new_directory(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path)


def _write_final_outputs(
    data_output_path: str,
    manifest_mgr: ManifestManager,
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
        resp = snap.get("response", {})
        full_data[str(ordinal)] = {
            "question": snap.get("question", ""),
            "question_id": snap.get("question_id", ""),
            "gold_code": snap.get("gold_code", ""),
            "final_code": resp.get("code", ""),
        }

    tmp_log = full_log_path + f".{total_entries:03d}.tmp"
    with open(tmp_log, 'w', encoding='utf-8') as f:
        json.dump(full_data, f, indent=4, ensure_ascii=False)
    os.replace(tmp_log, full_log_path)

    print(f'Results saved to: {output_name}  ({n_completed}/{total_entries} entries)')
    print(f'Full logs saved to: {full_log_path}')


def _interrupt_to_partial_outputs(
    data_output_path: str,
    manifest_mgr: ManifestManager,
) -> None:
    
    _write_final_outputs(data_output_path, manifest_mgr)
    print(f"[Interrupt] Manifest saved to: {manifest_mgr.manifest_path}")
    sys.exit(0)






def collect_response_from_gpt_base_thinking(
    db_path_list: list[str],
    question_list: list[str],
    question_id_list: list[int],
    api_key: str,
    engine: str,
    knowledge_list: list[str] | None = None,
    limit_count: int | None = None,
    data_output_path: str = "./exp_result",
    gold_code_list: list[str] | None = None,
    enable_thinking: bool = True,
    deepseek_client=None,
    deepseek_engine: str | None = None,
    deepseek_thinking: bool = False,
    gpt_client=None,
    gpt_engine: str | None = None,
    gpt_thinking: bool = False,
    gemini_client=None,
    gemini_engine: str | None = None,
    gemini_thinking: bool = False,
    qwen_client=None,
    qwen_engine: str | None = None,
    qwen_thinking: bool = False,
):
    
    gold_code_list = gold_code_list or []

    use_deepseek = deepseek_client is not None
    use_gpt = gpt_client is not None
    use_gemini = gemini_client is not None
    use_qwen = qwen_client is not None
    if not use_deepseek and not use_gpt and not use_gemini and not use_qwen:
        target_client = OpenAI(api_key=api_key, base_url=QWEN_BASE_URL)

    max_questions = limit_count if limit_count is not None else len(question_list)
    question_list = question_list[:max_questions]
    db_path_list = db_path_list[:max_questions]
    question_id_list = question_id_list[:max_questions]
    if knowledge_list:
        knowledge_list = knowledge_list[:max_questions]
    if gold_code_list:
        gold_code_list = gold_code_list[:max_questions]

    logs_dir = f'./logs/{engine}_thinking{str(enable_thinking or gemini_thinking or gpt_thinking or deepseek_thinking or qwen_thinking).lower()}_base'
    new_directory(logs_dir)

    
    manifest_mgr = ManifestManager(logs_dir, engine, enable_thinking)
    start_idx = manifest_mgr.load_or_init(len(question_list), [int(q) for q in question_id_list])

    if start_idx == 0 and not os.path.exists(manifest_mgr.manifest_path):
        print(f"Starting fresh run: engine={engine} thinking={enable_thinking}")
    elif start_idx < len(question_list):
        summary = manifest_mgr.summary()
        print(f"Resuming: engine={engine} thinking={enable_thinking}")
        print(f"  Status: completed={summary['completed']}  error={summary['error']}  pending={summary['pending']}  skipped={summary['skipped']}")
        print(f"  Starting from index {start_idx}")
    else:
        print(f"Run engine={engine} thinking={enable_thinking} already completed all {len(question_list)} entries.")
        return manifest_mgr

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
            _interrupt_to_partial_outputs(data_output_path, manifest_mgr)

        qid = question_id_list[i]
        question = question_list[i]
        db_path = db_path_list[i]
        knowledge = knowledge_list[i] if knowledge_list else None

        elapsed_time = time.time() - start_time
        avg_time = elapsed_time / (i - start_idx + 1) if i > start_idx else 0
        remaining = avg_time * (total_questions - i - 1)
        print(f"\n[Progress: {i+1}/{total_questions}]  qid={qid}")
        print(f"Remaining: {str(timedelta(seconds=int(remaining)))}")
        print(f"Question: {question[:80]}...")

        try:
            
            schema_prompt = generate_schema_prompt(db_path)

            
            code_prompt = generate_base_phase3_prompt(
                schema_prompt=schema_prompt,
                question=question,
                knowledge=knowledge,
            )
            if use_deepseek:
                resp = get_model_response(
                    deepseek_client, code_prompt, model_name=deepseek_engine,
                    is_code_generation=True, system_content=BASE_SYSTEM_ROLE,
                    enable_thinking=deepseek_thinking,
                )
            elif use_gpt:
                resp = get_model_response(
                    gpt_client, code_prompt, model_name=gpt_engine,
                    is_code_generation=True, system_content=BASE_SYSTEM_ROLE,
                    enable_thinking=gpt_thinking,
                )
            elif use_gemini:
                resp = get_model_response(
                    gemini_client, code_prompt, model_name=gemini_engine,
                    is_code_generation=True, system_content=BASE_SYSTEM_ROLE,
                    enable_thinking=gemini_thinking,
                )
            elif use_qwen:
                resp = get_model_response(
                    qwen_client, code_prompt, model_name=qwen_engine,
                    is_code_generation=True, system_content=BASE_SYSTEM_ROLE,
                    enable_thinking=qwen_thinking,
                )
            else:
                resp = get_model_response(
                    target_client, code_prompt, model_name=engine,
                    is_code_generation=True, system_content=BASE_SYSTEM_ROLE,
                    enable_thinking=enable_thinking,
                )
            code = resp.get('code', '').strip()
            thinking = resp.get('thinking', '').strip()

            db_id = os.path.basename(db_path.rstrip('/\\'))
            code_entry = {
                'question': question,
                'code': code,
                'thinking': thinking,
                'db_id': db_id,
                'question_id': qid,
            }

        except Exception as e:
            print(f"Error at index {i}: {e}")
            import traceback
            traceback.print_exc()
            db_id = os.path.basename(db_path.rstrip('/\\'))
            snapshot_data = {
                "index": i,
                "question_id": str(qid),
                "question": question,
                "db_id": db_id,
                "gold_code": gold_code_by_qid.get(str(qid), ""),
                "response": {
                    "question": question,
                    "code": "",
                    "thinking": f"Processing failed: {str(e)}",
                    "db_id": db_id,
                    "question_id": qid,
                    "error": str(e),
                },
                "status": "error",
                "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            manifest_mgr.update_entry(i, "error", snapshot_data, error=str(e))
            continue

        
        snapshot_data = {
            "index": i,
            "question_id": str(qid),
            "question": question,
            "db_id": db_id,
            "gold_code": gold_code_by_qid.get(str(qid), ""),
            "response": code_entry,
            "status": "completed",
            "completed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        manifest_mgr.update_entry(i, "completed", snapshot_data)

    print(f"Processing completed. Manifest: {manifest_mgr.manifest_path}")
    return manifest_mgr






if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GCG_BASE: ')
    parser.add_argument('--engine', type=str, default='qwen3.6-27b',
                        help='（ qwen3.6-27b）')
    parser.add_argument('--oracle_model', type=str, default='qwen3.6-27b',
                        help='Oracle （ engine）')
    parser.add_argument('--enable_thinking', action='store_true',
                        help='（）')
    parser.add_argument('--disable_thinking', action='store_true',
                        help='')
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
                        help=' DeepSeek （ deepseek-v4-pro）， DashScope')
    parser.add_argument('--deepseek_api_key', type=str, default='',
                        help='DeepSeek API Key（ deepseek_engine ）')
    parser.add_argument('--deepseek_thinking', action='store_true',
                        help='DeepSeek （）')
    parser.add_argument('--disable_deepseek_thinking', action='store_true',
                        help=' DeepSeek ')
    parser.add_argument('--deepseek_base_url', type=str, default='',
                        help='DeepSeek API base_url（ https://api.deepseek.com）')
    parser.add_argument('--gpt_engine', type=str, default='',
                        help='GPT （ gpt-5.4-mini），')
    parser.add_argument('--gpt_api_key', type=str, default='',
                        help='GPT  API Key（ gpt_engine ）')
    parser.add_argument('--gpt_base_url', type=str, default='',
                        help='GPT  base_url（ https://api.ofox.ai/v1）')
    parser.add_argument('--gpt_thinking', action='store_true',
                        help='GPT （； gpt-5.4-mini ）')
    parser.add_argument('--disable_gpt_thinking', action='store_true',
                        help=' GPT ')
    parser.add_argument('--gemini_engine', type=str, default='',
                        help='Gemini （ gemini-3-flash-preview），')
    parser.add_argument('--gemini_api_key', type=str, default='',
                        help='Gemini  API Key（ gemini_engine ）')
    parser.add_argument('--gemini_base_url', type=str, default='',
                        help='Gemini  base_url（ https://cloud.dataeyes.ai/v1）')
    parser.add_argument('--gemini_thinking', action='store_true',
                        help='Gemini （； gemini-3-flash-preview ）')
    parser.add_argument('--disable_gemini_thinking', action='store_true',
                        help=' Gemini ')
    parser.add_argument('--qwen_engine', type=str, default='',
                        help='Qwen MaaS （ qwen3.5-27b），')
    parser.add_argument('--qwen_api_key', type=str, default='',
                        help='Qwen MaaS API Key（ qwen_engine ）')
    parser.add_argument('--qwen_base_url', type=str, default='',
                        help='Qwen MaaS base_url（）')
    parser.add_argument('--qwen_thinking', action='store_true',
                        help='Qwen MaaS （）')
    parser.add_argument('--disable_qwen_thinking', action='store_true',
                        help=' Qwen MaaS ')
    args = parser.parse_args()

    
    _here = os.path.dirname(os.path.abspath(__file__))
    mode = 'dev'
    engine = args.engine
    oracle_model = args.oracle_model
    api_key = args.api_key
    enable_thinking = args.enable_thinking and not args.disable_thinking
    limit_count = args.limit if args.limit > 0 else None
    use_knowledge = args.use_knowledge
    eval_path = args.eval_path
    db_root_path = args.db_root
    filter_mode = args.filter_mode
    eva_detail_path = args.eva_detail
    deepseek_engine = args.deepseek_engine
    deepseek_api_key = args.deepseek_api_key
    deepseek_thinking = args.deepseek_thinking and not args.disable_deepseek_thinking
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
            base_url=args.deepseek_base_url or "https://api.deepseek.com",
        )
        print(f"[DeepSeek] engine={deepseek_engine}, thinking={deepseek_thinking}")

    
    gpt_client = None
    if use_gpt:
        if is_gpt_aggregator_model(gpt_engine) and not args.gpt_base_url:
            gpt_base_url = get_gpt_aggregator_base_url()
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

    
    effective_thinking = enable_thinking or gemini_thinking or gpt_thinking or deepseek_thinking or qwen_thinking
    data_output_path = f'./exp_result/{engine}_thinking{str(effective_thinking).lower()}_base'
    print(f"Loading data from {eval_path}...")
    eval_data = json.load(open(eval_path, 'r', encoding="utf-8"))

    question_id_list, question_list, db_path_list, knowledge_list, gold_code_list = decouple_question_schema(
        datasets=eval_data,
        db_root_path=db_root_path
    )

    total_available = len(question_list)
    print(f"limit_count={limit_count if limit_count else 'all'} -> processing {'all' if limit_count is None else limit_count} of {total_available} questions")

    print("Starting BASE Protocol (Schema + Direct Code Generation)...")
    print(f"Target Model: {engine}")
    print(f"Thinking Mode: {enable_thinking}  |  Oracle Thinking Mode: N/A (no Oracle)")
    if use_deepseek:
        print(f"DeepSeek Engine: {deepseek_engine}, Thinking Mode: {deepseek_thinking}")
    if use_gpt:
        print(f"GPT Aggregator Engine: {gpt_engine}, Thinking Mode: {gpt_thinking}")
    if use_gemini:
        print(f"Gemini Aggregator Engine: {gemini_engine}, Thinking Mode: {gemini_thinking}")
    if use_qwen:
        print(f"Qwen MaaS Engine: {qwen_engine}, Thinking Mode: {qwen_thinking}")

    manifest_mgr = collect_response_from_gpt_base_thinking(
        db_path_list=db_path_list,
        question_list=question_list,
        question_id_list=question_id_list,
        api_key=api_key,
        engine=engine,
        knowledge_list=knowledge_list if use_knowledge == 'True' else None,
        limit_count=limit_count,
        data_output_path=data_output_path,
        gold_code_list=gold_code_list,
        enable_thinking=enable_thinking,
        deepseek_client=deepseek_client,
        deepseek_engine=deepseek_engine,
        deepseek_thinking=deepseek_thinking,
        gpt_client=gpt_client,
        gpt_engine=gpt_engine,
        gpt_thinking=gpt_thinking,
        gemini_client=gemini_client,
        gemini_engine=gemini_engine,
        gemini_thinking=gemini_thinking,
        qwen_client=qwen_client,
        qwen_engine=qwen_engine,
        qwen_thinking=qwen_thinking,
    )

    _write_final_outputs(data_output_path, manifest_mgr)

    print(f'Successfully collected results from {engine} (thinking={enable_thinking}) for {mode} evaluation (BASE)')
    print(f'Manifest and snapshots kept in: ./logs/{engine}_thinking{str(enable_thinking).lower()}_base/manifest.json')
