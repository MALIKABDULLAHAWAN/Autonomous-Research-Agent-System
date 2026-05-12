"""
Feedback Logger — Drift Monitoring & Feedback Loops (Lab 12)

Persists user feedback (Good / Bad) for every agent interaction.
- Primary store: feedback_log.json   (human-readable, version-controllable)
- Mirror store : feedback_log.csv    (spreadsheet / Excel friendly)
- Optional    : feedback_log.db     (SQLite, for SQL-style analytics)

Thread-safe via a process-level lock; safe to call from Streamlit reruns
and from concurrent FastAPI workers.
"""

from __future__ import annotations

import csv
import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

_LOCK = threading.Lock()

LOG_PATH = Path("feedback_log.json")
CSV_PATH = Path("feedback_log.csv")
DB_PATH = Path("feedback_log.db")

# Canonical schema for every record
SCHEMA_FIELDS = [
    "id",
    "timestamp",
    "session_id",
    "user_input",
    "agent_response",
    "feedback",          # "good" | "bad" | "pending"
    "category",          # optional failure tag (incomplete, off-topic, slow, ...)
    "comment",           # optional free-text user comment
    "duration_seconds",
    "quality_score",
    "model",             # which LLM produced the response
]

FAILURE_CATEGORIES = [
    "incomplete",
    "incorrect",
    "off-topic",
    "too-slow",
    "missing-citations",
    "other",
]


# ── internal helpers ─────────────────────────────────────────────────────────

def _load_json() -> list[dict]:
    if LOG_PATH.exists():
        try:
            with open(LOG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return []
    return []


def _save_json(records: list[dict]) -> None:
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def _write_csv_mirror(records: list[dict]) -> None:
    """Rewrite the CSV mirror — guarantees both stores stay in sync."""
    with open(CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCHEMA_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            row = {k: rec.get(k, "") for k in SCHEMA_FIELDS}
            writer.writerow(row)


def _ensure_sqlite() -> None:
    """Create the SQLite mirror table on first access."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id TEXT PRIMARY KEY,
                timestamp TEXT,
                session_id TEXT,
                user_input TEXT,
                agent_response TEXT,
                feedback TEXT,
                category TEXT,
                comment TEXT,
                duration_seconds REAL,
                quality_score REAL,
                model TEXT
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_value ON feedback(feedback)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_ts ON feedback(timestamp)")


def _upsert_sqlite(record: dict) -> None:
    _ensure_sqlite()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO feedback (id, timestamp, session_id, user_input, agent_response,
                                  feedback, category, comment, duration_seconds,
                                  quality_score, model)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                feedback=excluded.feedback,
                category=excluded.category,
                comment=excluded.comment
            """,
            (
                record.get("id"),
                record.get("timestamp"),
                record.get("session_id", ""),
                record.get("user_input", ""),
                record.get("agent_response", ""),
                record.get("feedback", "pending"),
                record.get("category", ""),
                record.get("comment", ""),
                float(record.get("duration_seconds", 0.0)),
                float(record.get("quality_score", 0.0)),
                record.get("model", ""),
            ),
        )


# ── public API ───────────────────────────────────────────────────────────────

def log_interaction(
    user_input: str,
    agent_response: str,
    feedback: str = "pending",
    session_id: str = "",
    duration_seconds: float = 0.0,
    quality_score: float = 0.0,
    category: str = "",
    comment: str = "",
    model: str = "",
) -> dict:
    """Append one interaction record. Returns the saved record dict."""
    record = {
        "id": datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f"),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "session_id": session_id,
        "user_input": user_input,
        "agent_response": agent_response,
        "feedback": feedback,
        "category": category,
        "comment": comment,
        "duration_seconds": round(duration_seconds, 2),
        "quality_score": round(quality_score, 3),
        "model": model,
    }
    with _LOCK:
        records = _load_json()
        records.append(record)
        _save_json(records)
        _write_csv_mirror(records)
        _upsert_sqlite(record)
    return record


def update_feedback(
    record_id: str,
    feedback: str,
    category: str = "",
    comment: str = "",
) -> bool:
    """Update feedback (and optional category/comment) for an existing record."""
    with _LOCK:
        records = _load_json()
        for rec in records:
            if rec.get("id") == record_id:
                rec["feedback"] = feedback
                if category:
                    rec["category"] = category
                if comment:
                    rec["comment"] = comment
                _save_json(records)
                _write_csv_mirror(records)
                _upsert_sqlite(rec)
                return True
    return False


def load_all() -> list[dict]:
    """Return a copy of all records."""
    with _LOCK:
        return list(_load_json())


def stats_snapshot() -> dict:
    """Cheap real-time stats for dashboards."""
    recs = load_all()
    total = len(recs)
    good = sum(1 for r in recs if r.get("feedback") == "good")
    bad = sum(1 for r in recs if r.get("feedback") == "bad")
    return {
        "total": total,
        "good": good,
        "bad": bad,
        "pending": total - good - bad,
        "negative_rate_pct": round(bad / total * 100, 1) if total else 0.0,
    }
