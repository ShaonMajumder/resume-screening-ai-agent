from datetime import datetime
import json
from pathlib import Path
import re
from context_selector import approx_tokens


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (value or "").strip()).strip("_")
    return (slug[:36] or "batch").lower()


class BatchRunLogger:
    def __init__(self, logs_root: Path, role_title: str = ""):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        label = _slugify(role_title)
        self.run_id = f"{stamp}_{label}"
        self.run_dir = logs_root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir = self.run_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_dir / "stream_events.ndjson"
        self.events_path.write_text("", encoding="utf-8")

    def save_uploaded_file(self, candidate_id: str, filename: str, raw_bytes: bytes) -> Path:
        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", filename or "resume.txt")
        dest = self.uploads_dir / f"{candidate_id}_{safe_name}"
        dest.write_bytes(raw_bytes)
        return dest

    def write_jd(self, jd_text: str, role_title: str = ""):
        content = (
            f"Run ID: {self.run_id}\n"
            f"Role Title: {role_title or 'Not specified'}\n"
            f"Chars: {len(jd_text)} | Approx Tokens: {approx_tokens(jd_text)}\n"
            f"{'=' * 72}\n\n{jd_text}\n"
        )
        (self.run_dir / "00_job_description.txt").write_text(content, encoding="utf-8")

    def append_event(self, event_obj: dict):
        line = json.dumps(event_obj, ensure_ascii=False) + "\n"
        with self.events_path.open("a", encoding="utf-8") as f:
            f.write(line)

    def write_candidate_result(self, candidate_id: str, payload: dict):
        out_path = self.run_dir / f"{candidate_id}_evaluation.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def write_final_shortlist(self, ranked_candidates: list[dict]):
        out_path = self.run_dir / "shortlist_ranked.json"
        out_path.write_text(json.dumps(ranked_candidates, indent=2, ensure_ascii=False), encoding="utf-8")
