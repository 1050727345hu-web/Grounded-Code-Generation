

import subprocess
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.path.basename(SCRIPT_DIR)  
LOGIC_SPEC_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))  
ORACLE_MODEL = "qwen3-max"


ORACLE_API_KEY = os.environ.get("ORACLE_API_KEY", "your_oracle_api_key")


GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "your_gemini_api_key")
GEMINI_BASE_URL = "https://uuapi.net/v1"
GEMINI_ENGINE = "gemini-3.1-pro-preview"


def main():
    cmd = [
        sys.executable,
        os.path.join(LOGIC_SPEC_DIR, "GCGv3.py"),
        "--engine", MODEL_NAME,
        "--oracle_model", ORACLE_MODEL,
        "--filter_mode", "all",
        "--limit", "1",
        "--eval_path", "./final_bird_pandas.json",
        "--db_root", "./excel_database/",
        "--api_key", ORACLE_API_KEY,
        "--use_knowledge", "True",
        "--gemini_engine", GEMINI_ENGINE,
        "--gemini_api_key", GEMINI_API_KEY,
        "--gemini_base_url", GEMINI_BASE_URL,
        
        "--gemini_thinking",
    ]
    output_dir = f"./exp_result/{GEMINI_ENGINE}_thinkingtrue_gcg"
    logs_dir = f"./logs/{GEMINI_ENGINE}_thinkingtrue_gcg"
    print(f"[GCG] Phase1/3={GEMINI_ENGINE}(thinking=True) Phase2_oracle={ORACLE_MODEL}(thinking=False)")
    print(f"[GCG] Gemini base_url: {GEMINI_BASE_URL}")
    print(f"[GCG] thinking_config: include_thoughts=True, thinking_level=high")
    print(f"[GCG] output: {output_dir}/")
    print(f"[GCG] logs:   {logs_dir}/")
    subprocess.run(cmd, cwd=LOGIC_SPEC_DIR)


if __name__ == "__main__":
    main()