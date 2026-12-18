

import argparse
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.path.basename(SCRIPT_DIR)  
LOGIC_SPEC_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))  


ORACLE_API_KEY = os.environ.get("ORACLE_API_KEY", "your_oracle_api_key")
ORACLE_MODEL_DEFAULT = "qwen3-max"


QWEN_BASE_URL = "https://llm-17kyef3me6crkph1.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
QWEN_API_KEY = os.environ.get("QWEN_API_KEY", "your_qwen_api_key")
QWEN_ENGINE = "qwen3.5-27b"


DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "your_deepseek_api_key")


def build_oracle_kwargs(oracle_engine: str) -> tuple[list[str], str]:
    
    if not oracle_engine:
        return [], ORACLE_MODEL_DEFAULT

    if oracle_engine == QWEN_ENGINE:
        return [
            "--oracle_engine", oracle_engine,
            "--qwen_engine", QWEN_ENGINE,
            "--qwen_api_key", QWEN_API_KEY,
            "--qwen_base_url", QWEN_BASE_URL,
            "--qwen_thinking",
        ], oracle_engine

    if oracle_engine == "qwen3.5-35b-a3b":
        
        
        return [
            "--oracle_engine", oracle_engine,
            "--qwen_engine", QWEN_ENGINE,
            "--qwen_api_key", QWEN_API_KEY,
            "--qwen_base_url", QWEN_BASE_URL,
            "--qwen_thinking",
        ], oracle_engine

    if oracle_engine == "deepseek-v4-pro":
        return [
            "--oracle_engine", oracle_engine,
            "--deepseek_engine", oracle_engine,
            "--deepseek_api_key", DEEPSEEK_API_KEY,
            "--deepseek_base_url", DEEPSEEK_BASE_URL,
            "--deepseek_thinking",
        ], oracle_engine

    raise ValueError(
        f"Unsupported --oracle_engine={oracle_engine!r}. "
        f"：{''!r}（ qwen3-max）、{QWEN_ENGINE!r}、'deepseek-v4-pro'。"
    )


def main():
    parser = argparse.ArgumentParser(description="qwen3.5-27b GCG ")
    parser.add_argument(
        "--oracle_engine", type=str, default=os.environ.get("GCG_ORACLE_ENGINE", ""),
        help="Phase2 Oracle （ ''= qwen3-max）。"
             "：qwen3.5-27b | qwen3.5-35b-a3b | deepseek-v4-pro。"
    )
    args = parser.parse_args()

    oracle_args, oracle_model = build_oracle_kwargs(args.oracle_engine)

    cmd = [
        sys.executable,
        os.path.join(LOGIC_SPEC_DIR, "GCGv3.py"),
        "--engine", QWEN_ENGINE,
        "--oracle_model", oracle_model,
        "--filter_mode", "all",
        "--limit", "0",
        "--eval_path", "./final_bird_pandas.json",
        "--db_root", "./excel_database/",
        "--api_key", QWEN_API_KEY,
        "--use_knowledge", "True",
        "--qwen_engine", QWEN_ENGINE,
        "--qwen_api_key", QWEN_API_KEY,
        "--qwen_base_url", QWEN_BASE_URL,
        
        "--qwen_thinking",
        *oracle_args,
    ]
    oracle_suffix = f"_oracle-{oracle_model}" if args.oracle_engine else ""
    output_dir = f"./exp_result/{QWEN_ENGINE}_thinkingtrue_gcg{oracle_suffix}"
    logs_dir = f"./logs/{QWEN_ENGINE}_thinkingtrue_gcg{oracle_suffix}"
    print(f"[GCG] Phase1/3={QWEN_ENGINE}(qwen_thinking=True) Phase2_oracle={oracle_model}"
          f"{'(oracle_thinking=True, oracle_client=reuse)' if args.oracle_engine else '(thinking=False)'}")
    print(f"[GCG] Qwen base_url: {QWEN_BASE_URL}")
    print(f"[GCG] Phase1/3 thinking enabled via extra_body={{enable_thinking: True}} (qwen_thinking flag)")
    print(f"[GCG] output: {output_dir}/")
    print(f"[GCG] logs:   {logs_dir}/")
    subprocess.run(cmd, cwd=LOGIC_SPEC_DIR)


if __name__ == "__main__":
    main()
