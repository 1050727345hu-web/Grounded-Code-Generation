import json
import os


class PhaseLogger:
    _FILE_MAP = {
        "schema": ("00_schema.txt", False),
        "Phase1": ("01_phase1.txt", False),
        "Phase2_prompt": ("02_phase2.txt", False),
        "Phase2_raw": ("02_phase2_raw.txt", False),
        "Phase2_Detail": ("02_phase2_detail.json", True),
        "Phase3": ("03_phase3.txt", False),
        "Phase3_code": ("03_code.py", False),
    }

    def __init__(self, engine: str, question_id: int, logs_dir: str | None = None):
        self.engine = engine
        self.question_id = question_id
        root = logs_dir or f'./logs/{engine}_origin_prompt'
        self.qdir = os.path.join(root, f"q_{question_id}")
        os.makedirs(self.qdir, exist_ok=True)

    def _write(self, phase_name: str, content: str | dict | list) -> None:
        info = self._FILE_MAP.get(phase_name)
        if info is None:
            filename = f"{phase_name}.txt"
        else:
            filename, _ = info
        path = os.path.join(self.qdir, filename)
        try:
            if info and info[1]:
                if isinstance(content, str):
                    try:
                        data = json.loads(content)
                    except Exception:
                        data = {"raw": content}
                else:
                    data = content
                with open(path, 'w', encoding='utf-8') as file:
                    json.dump(data, file, ensure_ascii=False, indent=2)
            else:
                text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                with open(path, 'w', encoding='utf-8') as file:
                    file.write(text)
        except Exception as error:
            print(f"  [PhaseLogger warning] Failed to write {path}: {error}")

    def save_schema(self, text: str) -> None:
        self._write("schema", text)

    def save_phase1(self, prompt: str, response: str) -> None:
        content = f"===== PROMPT =====\n{prompt}\n\n===== RESPONSE =====\n{response}"
        self._write("Phase1", content)

    def save_phase2(self, prompt: str, raw_llm_output: str) -> None:
        self._write("Phase2_prompt", prompt)
        self._write("Phase2_raw", raw_llm_output)

    def save_phase2_detail(self, detail: dict) -> None:
        self._write("Phase2_Detail", detail)

    def save_phase3(self, prompt: str, response: str) -> None:
        content = f"===== PROMPT =====\n{prompt}\n\n===== RESPONSE =====\n{response}"
        self._write("Phase3", content)

    def save_code(self, code: str) -> None:
        self._write("Phase3_code", code)

    def save_thinking(self, thinking: str) -> None:
        self._write("Phase3_thinking", thinking)


def save_single_phase_log(
    engine: str, question_id: int, phase_name: str, prompt: str, response: str,
    logs_dir: str | None = None,
) -> None:
    logger = PhaseLogger(engine, question_id)
    if "Phase1" in phase_name and "Classifier" not in phase_name and "TypeB" not in phase_name:
        content = f"===== PROMPT =====\n{prompt}\n\n===== RESPONSE =====\n{response}"
        logger._write("Phase1", content)
    elif "Phase2_Classifier" in phase_name:
        if "prompt" in phase_name:
            logger._write("Phase2_prompt", prompt)
        else:
            logger._write("Phase2_raw", response)
    elif "Phase3" in phase_name:
        if "prompt" in phase_name:
            content = f"===== PROMPT =====\n{prompt}\n\n===== RESPONSE =====\n{response}"
            logger._write("Phase3", content)
        elif "code" in phase_name:
            logger._write("Phase3_code", response)
        else:
            logger._write("Phase3", f"===== PROMPT =====\n{prompt}\n\n===== RESPONSE =====\n{response}")
    else:
        logs_dir = logs_dir or f'./logs/{engine}_origin_prompt'
        os.makedirs(logs_dir, exist_ok=True)
        path = os.path.join(logs_dir, f'{question_id}_{phase_name}.txt')
        with open(path, 'w', encoding='utf-8') as file:
            file.write(f"---PROMPT---\n{prompt}\n---RESPONSE---\n{response}")
