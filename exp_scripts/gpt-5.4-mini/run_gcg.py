

import subprocess
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.path.basename(SCRIPT_DIR)  
LOGIC_SPEC_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))  
ORACLE_MODEL = "qwen3-max"


ORACLE_API_KEY = os.environ.get("ORACLE_API_KEY", "your_oracle_api_key")
ORACLE_BASE_URL = "https://llm-17kyef3me6crkph1.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"


GPT_API_KEY = os.environ.get("GPT_API_KEY", "your_gpt_api_key")
GPT_BASE_URL = "https://uuapi.net/v1"
GPT_ENGINE = "gpt-5.4-mini"


def main():
    cmd = [
        sys.executable,
        os.path.join(LOGIC_SPEC_DIR, "GCGv3.py"),
        "--engine", MODEL_NAME,
        "--oracle_model", ORACLE_MODEL,
        "--filter_mode", "all",
        "--limit", "0",
        "--eval_path", "./final_bird_pandas.json",
        "--db_root", "./excel_database/",
        "--api_key", ORACLE_API_KEY,
        "--use_knowledge", "True",
        "--gpt_engine", GPT_ENGINE,
        "--gpt_api_key", GPT_API_KEY,
        "--gpt_base_url", GPT_BASE_URL,
        "--qwen_base_url", ORACLE_BASE_URL,
        
    ]
    output_dir = f"./exp_result/{GPT_ENGINE}_thinkingfalse_gcg"
    logs_dir = f"./logs/{GPT_ENGINE}_thinkingfalse_gcg"
    print(f"[GCG] Phase1/3={GPT_ENGINE}(thinking=False) Phase2_oracle={ORACLE_MODEL}(thinking=False)")
    print(f"[GCG] Phase1/3 GPT base_url: {GPT_BASE_URL}")
    print(f"[GCG] Phase2 Oracle base_url: {ORACLE_BASE_URL}")
    print(f"[GCG] output: {output_dir}/")
    print(f"[GCG] logs:   {logs_dir}/")
    subprocess.run(cmd, cwd=LOGIC_SPEC_DIR)


if __name__ == "__main__":
    main()