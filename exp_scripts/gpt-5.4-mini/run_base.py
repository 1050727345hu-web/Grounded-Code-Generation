

import subprocess
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.path.basename(SCRIPT_DIR)  
LOGIC_SPEC_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))  


GPT_API_KEY = os.environ.get("GPT_API_KEY", "your_gpt_api_key")
GPT_BASE_URL = "https://uuapi.net/v1"
GPT_ENGINE = "gpt-5.4-mini"


def main():
    cmd = [
        sys.executable,
        os.path.join(LOGIC_SPEC_DIR, "GCG_BASE.py"),
        "--engine", MODEL_NAME,
        "--oracle_model", "qwen3-max",
        "--filter_mode", "all",
        "--limit", "0",
        "--eval_path", "./final_bird_pandas.json",
        "--db_root", "./excel_database/",
        "--api_key", GPT_API_KEY,
        "--use_knowledge", "True",
        "--gpt_engine", GPT_ENGINE,
        "--gpt_api_key", GPT_API_KEY,
        "--gpt_base_url", GPT_BASE_URL,
        
    ]
    output_dir = f"./exp_result/{GPT_ENGINE}_thinkingfalse_base"
    logs_dir = f"./logs/{GPT_ENGINE}_thinkingfalse_base"
    print(f"[BASE] model={GPT_ENGINE}(thinking=False) filter_mode=all")
    print(f"[BASE] GPT base_url: {GPT_BASE_URL}")
    print(f"[BASE] output: {output_dir}/")
    print(f"[BASE] logs:   {logs_dir}/")
    subprocess.run(cmd, cwd=LOGIC_SPEC_DIR)


if __name__ == "__main__":
    main()