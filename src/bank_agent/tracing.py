"""Structured run tracing (JSONL), with personal data masked before anything is written."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from bank_agent.guardrails import mask_pii


class Tracer:
    def __init__(self, directory: str | None):
        self._dir = Path(directory) if directory else None
        if self._dir:
            self._dir.mkdir(parents=True, exist_ok=True)

    def event(self, thread_id: str, kind: str, **data: Any) -> None:
        if not self._dir:
            return
        record = {"ts": round(time.time(), 3), "thread": thread_id, "kind": kind, **data}
        line = mask_pii(json.dumps(record, default=str, ensure_ascii=False))
        with (self._dir / f"{thread_id}.jsonl").open("a", encoding="utf-8") as f:
            f.write(line + "\n")
