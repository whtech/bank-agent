"""Long-term memory of past cases per customer (SQLite).

Short-term memory, the conversation within one case, is the LangGraph checkpointer, keyed by thread.
Long-term memory is what the agent should know when the same customer comes back: earlier
disputes, decisions and credits. It is loaded at the start of each case.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


class CaseMemory:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                category TEXT,
                decision TEXT,
                summary TEXT,
                action TEXT
            )"""
        )
        self._db.commit()

    def save(
        self, *, customer_id: str, thread_id: str, category: str, decision: str, summary: str, action: dict | None
    ) -> None:
        self._db.execute(
            "INSERT INTO cases (customer_id, thread_id, created_at, category, decision, summary, action) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                customer_id,
                thread_id,
                datetime.now(UTC).isoformat(timespec="seconds"),
                category,
                decision,
                summary,
                json.dumps(action) if action else None,
            ),
        )
        self._db.commit()

    def recent(self, customer_id: str, limit: int = 5) -> list[dict]:
        rows = self._db.execute(
            "SELECT created_at, category, decision, summary, action FROM cases WHERE customer_id = ? "
            "ORDER BY id DESC LIMIT ?",
            (customer_id, limit),
        ).fetchall()
        return [
            {
                "date": r[0][:10],
                "category": r[1],
                "decision": r[2],
                "summary": r[3],
                "action": json.loads(r[4]) if r[4] else None,
            }
            for r in rows
        ]
