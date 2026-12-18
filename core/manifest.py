

import json
import os
import tempfile
from datetime import datetime
from typing import Any






def atomic_write_json(path: str, obj: Any) -> None:
    
    d = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(d, exist_ok=True)
    try:
        fd, tmp = tempfile.mkstemp(prefix=".mft_", suffix=".tmp", dir=d)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise






class ManifestManager:
    

    VALID_STATUSES = {"pending", "in_progress", "completed", "error", "skipped"}

    def __init__(self, logs_dir: str, engine: str, thinking: bool, oracle_model: str = ""):
        self.logs_dir = logs_dir
        self.engine = engine
        self.thinking = thinking
        self.oracle_model = oracle_model
        self.manifest_path = os.path.join(logs_dir, "manifest.json")
        self.manifest: dict = {}
        self._loaded = False

    def _init_manifest(self, total_questions: int, question_ids: list[int]) -> None:
        entries = []
        for idx, qid in enumerate(question_ids):
            entries.append({
                "index": idx,
                "question_id": str(qid),
                "status": "pending",
                "snapshot": None,
                "completed_at": None,
                "error": None,
            })
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.manifest = {
            "engine": self.engine,
            "thinking": self.thinking,
            "oracle_model": self.oracle_model,
            "created_at": now,
            "updated_at": now,
            "total_questions": total_questions,
            "entries": entries,
        }
        atomic_write_json(self.manifest_path, self.manifest)
        self._loaded = True

    def load_or_init(self, total_questions: int, question_ids: list[int]) -> int:

        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, encoding="utf-8") as f:
                self.manifest = json.load(f)
            self._loaded = True

            
            
            saved_engine = self.manifest.get("engine")
            saved_thinking = self.manifest.get("thinking")
            saved_oracle = self.manifest.get("oracle_model", "")
            
            normalized_saved_oracle = saved_oracle or "qwen3-max"
            normalized_current_oracle = self.oracle_model or "qwen3-max"
            if (
                saved_engine != self.engine
                or saved_thinking != self.thinking
                or normalized_saved_oracle != normalized_current_oracle
            ):
                print(
                    f"[Manifest] Mismatch detected at {self.manifest_path}: "
                    f"saved=(engine={saved_engine!r}, thinking={saved_thinking!r}, oracle={saved_oracle!r}) "
                    f"current=(engine={self.engine!r}, thinking={self.thinking!r}, oracle={self.oracle_model!r}). "
                    f"Discarding stale manifest and starting fresh."
                )
                self.manifest = {}
                self._init_manifest(total_questions, question_ids)
                return 0

            
            
            existing_count = len(self.manifest.get("entries", []))
            if total_questions > existing_count:
                print(f"[Manifest] Expanding manifest: {existing_count} -> {total_questions} entries")
                for idx in range(existing_count, total_questions):
                    qid = question_ids[idx] if idx < len(question_ids) else str(idx)
                    self.manifest["entries"].append({
                        "index": idx,
                        "question_id": str(qid),
                        "status": "pending",
                        "snapshot": None,
                        "completed_at": None,
                        "error": None,
                    })
                self.manifest["total_questions"] = total_questions
                self.manifest["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                atomic_write_json(self.manifest_path, self.manifest)

            for i, entry in enumerate(self.manifest.get("entries", [])):
                status = entry.get("status", "pending")
                if status not in ("completed", "skipped"):
                    return i
            return total_questions
        else:
            self._init_manifest(total_questions, question_ids)
            return 0

    def update_entry(
        self,
        index: int,
        status: str,
        snapshot_data: dict | None = None,
        error: str | None = None,
    ) -> None:

        if not self._loaded:
            raise RuntimeError("ManifestManager not loaded. Call load_or_init() first.")
        if status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {self.VALID_STATUSES}.")

        entry = self.manifest["entries"][index]
        entry["status"] = status
        entry["snapshot"] = snapshot_data  
        entry["completed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S") if status in ("completed", "error") else None
        entry["error"] = error

        self.manifest["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(self.manifest_path, self.manifest)

    def reset_pending(self) -> dict:

        if not self._loaded:
            raise RuntimeError("ManifestManager not loaded. Call load_or_init() first.")
        counts = {"error": 0, "in_progress": 0, "skipped": 0}
        for entry in self.manifest.get("entries", []):
            status = entry.get("status", "pending")
            if status == "error":
                entry["status"] = "pending"
                entry["error"] = None
                entry["completed_at"] = None
                counts["error"] += 1
            elif status == "in_progress":
                entry["status"] = "pending"
                entry["completed_at"] = None
                counts["in_progress"] += 1
            elif status == "skipped":
                counts["skipped"] += 1
        self.manifest["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(self.manifest_path, self.manifest)
        return counts

    def reset_all(self) -> dict:

        if not self._loaded:
            raise RuntimeError("ManifestManager not loaded. Call load_or_init() first.")
        counts = {"completed": 0, "error": 0, "in_progress": 0, "skipped": 0}
        for entry in self.manifest.get("entries", []):
            status = entry.get("status", "pending")
            if status in counts:
                entry["status"] = "pending"
                entry["completed_at"] = None
                entry["error"] = None
                entry["snapshot"] = None
                counts[status] += 1
        self.manifest["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        atomic_write_json(self.manifest_path, self.manifest)
        return counts

    def get_next_pending_index(self, from_index: int = 0) -> int | None:
        entries = self.manifest.get("entries", [])
        for i in range(from_index, len(entries)):
            status = entries[i].get("status", "pending")
            if status not in ("completed", "skipped"):
                return i
        return None

    def summary(self) -> dict:
        entries = self.manifest.get("entries", [])
        counts = {"completed": 0, "error": 0, "pending": 0, "in_progress": 0, "skipped": 0}
        for e in entries:
            counts[e.get("status", "pending")] = counts.get(e.get("status", "pending"), 0) + 1
        return {
            "engine": self.engine,
            "thinking": self.thinking,
            "total": len(entries),
            **counts,
        }
