

import subprocess
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = os.path.basename(SCRIPT_DIR)  
LOGIC_SPEC_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))  


QWEN_BASE_URL = "https://llm-docux8b3stt003rm.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
QWEN_API_KEY = os.environ.get("QWEN_API_KEY", "your_qwen_api_key")
QWEN_ENGINE = "qwen3.5-27b"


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
        "--api_key", QWEN_API_KEY,
        "--use_knowledge", "True",
        "--qwen_engine", QWEN_ENGINE,
        "--qwen_api_key", QWEN_API_KEY,
        "--qwen_base_url", QWEN_BASE_URL,
        
        "--qwen_thinking",
    ]
    output_dir = f"./exp_result/{QWEN_ENGINE}_thinkingtrue_base"
    logs_dir = f"./logs/{QWEN_ENGINE}_thinkingtrue_base"
    print(f"[BASE] model={QWEN_ENGINE}(thinking=True) filter_mode=all")
    print(f"[BASE] Qwen base_url: {QWEN_BASE_URL}")
    print(f"[BASE] thinking enabled via extra_body={{enable_thinking: True}}")
    print(f"[BASE] output: {output_dir}/")
    print(f"[BASE] logs:   {logs_dir}/")
    subprocess.run(cmd, cwd=LOGIC_SPEC_DIR)


if __name__ == "__main__":
    main()
