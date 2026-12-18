

import subprocess
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.path.basename(SCRIPT_DIR)
LOGIC_SPEC_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))  
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "your_deepseek_api_key")
DEEPSEEK_ENGINE = "deepseek-v4-pro"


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
        "--api_key", DEEPSEEK_API_KEY,
        "--use_knowledge", "True",
        "--deepseek_engine", DEEPSEEK_ENGINE,
        "--deepseek_api_key", DEEPSEEK_API_KEY,
        "--deepseek_thinking",
    ]
    output_dir = f"./exp_result/{MODEL_NAME}_thinkingtrue_base"
    logs_dir = f"./logs/{MODEL_NAME}_thinkingtrue_base"
    print(f"[BASE] model={DEEPSEEK_ENGINE}(thinking=True) filter_mode=all")
    print(f"[BASE] output: {output_dir}/")
    print(f"[BASE] logs:   {logs_dir}/")
    subprocess.run(cmd, cwd=LOGIC_SPEC_DIR)


if __name__ == "__main__":
    main()
