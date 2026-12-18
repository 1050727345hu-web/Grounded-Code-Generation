

import subprocess
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.path.basename(SCRIPT_DIR)  
LOGIC_SPEC_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))  
ORACLE_MODEL = "qwen3-max"
ORACLE_API_KEY = os.environ.get("ORACLE_API_KEY", "your_oracle_api_key")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "your_deepseek_api_key")
DEEPSEEK_ENGINE = "deepseek-v4-pro"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"


def main():
    cmd = [
        sys.executable,
        os.path.join(LOGIC_SPEC_DIR, "GCGv3.py"),
        "--engine", DEEPSEEK_ENGINE,
        "--oracle_model", ORACLE_MODEL,
        "--filter_mode", "all",
        "--limit", "0",
        "--eval_path", "./final_bird_pandas.json",
        "--db_root", "./excel_database/",
        "--api_key", ORACLE_API_KEY,
        "--use_knowledge", "True",
        "--deepseek_engine", DEEPSEEK_ENGINE,
        "--deepseek_api_key", DEEPSEEK_API_KEY,
        "--deepseek_base_url", DEEPSEEK_BASE_URL,
        "--deepseek_thinking",
    ]
    output_dir = f"./exp_result/{DEEPSEEK_ENGINE}_thinkingtrue_gcg"
    logs_dir = f"./logs/{DEEPSEEK_ENGINE}_thinkingtrue_gcg"
    print(f"[GCG] Phase1/3={DEEPSEEK_ENGINE}(thinking=True) Phase2_oracle={ORACLE_MODEL}(thinking=False)")
    print(f"[GCG] output: {output_dir}/")
    print(f"[GCG] logs:   {logs_dir}/")
    subprocess.run(cmd, cwd=LOGIC_SPEC_DIR)


if __name__ == "__main__":
    main()
