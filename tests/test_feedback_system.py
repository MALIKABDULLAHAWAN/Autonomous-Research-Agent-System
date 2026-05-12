"""
Unit tests for the Lab 12 Drift-Monitoring & Feedback-Loop subsystem.

Covers:
    - feedback_logger.log_interaction / update_feedback / load_all
    - JSON, CSV, and SQLite mirror stay in sync
    - analyze.analyse returns correct counts, top-3, and drift signal
    - query_expander.expand_query applies curated + heuristic rewrites
"""

from __future__ import annotations

import csv
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest


# ── shared isolation: redirect store paths into tmp_path ─────────────────────

@pytest.fixture(autouse=True)
def _isolated_stores(tmp_path, monkeypatch):
    """Point every store path at tmp_path so tests cannot pollute the repo log."""
    import feedback_logger as fl
    monkeypatch.setattr(fl, "LOG_PATH", tmp_path / "feedback_log.json")
    monkeypatch.setattr(fl, "CSV_PATH", tmp_path / "feedback_log.csv")
    monkeypatch.setattr(fl, "DB_PATH", tmp_path / "feedback_log.db")
    yield


# ── feedback_logger ───────────────────────────────────────────────────────────

def test_log_interaction_creates_record_with_required_fields():
    import feedback_logger as fl

    rec = fl.log_interaction(
        user_input="What is AI?",
        agent_response="AI is a field of computer science.",
        feedback="good",
        session_id="s1",
        quality_score=0.8,
        duration_seconds=4.2,
    )

    # required fields per assignment
    for field in ("user_input", "agent_response", "feedback"):
        assert field in rec and rec[field] != ""

    assert rec["feedback"] == "good"
    assert rec["session_id"] == "s1"
    assert rec["quality_score"] == 0.8
    assert "id" in rec and "timestamp" in rec


def test_log_persisted_to_json_csv_and_sqlite():
    import feedback_logger as fl

    fl.log_interaction("q1", "r1", "good", session_id="s1")
    fl.log_interaction("q2", "r2", "bad", session_id="s2",
                       category="incomplete", comment="too short")

    # JSON
    with open(fl.LOG_PATH) as f:
        data = json.load(f)
    assert len(data) == 2
    assert {r["feedback"] for r in data} == {"good", "bad"}

    # CSV mirror
    with open(fl.CSV_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[1]["category"] == "incomplete"

    # SQLite mirror
    with sqlite3.connect(fl.DB_PATH) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        bad_comment = conn.execute(
            "SELECT comment FROM feedback WHERE feedback='bad'"
        ).fetchone()[0]
    assert cnt == 2
    assert bad_comment == "too short"


def test_update_feedback_mutates_existing_record():
    import feedback_logger as fl

    rec = fl.log_interaction("q1", "r1", "pending")
    assert fl.update_feedback(rec["id"], "bad", category="off-topic") is True

    updated = next(r for r in fl.load_all() if r["id"] == rec["id"])
    assert updated["feedback"] == "bad"
    assert updated["category"] == "off-topic"


def test_update_feedback_unknown_id_returns_false():
    import feedback_logger as fl
    assert fl.update_feedback("does-not-exist", "good") is False


def test_stats_snapshot_negative_rate():
    import feedback_logger as fl

    for _ in range(3):
        fl.log_interaction("q", "r", "good")
    fl.log_interaction("q", "r", "bad")

    snap = fl.stats_snapshot()
    assert snap["total"] == 4
    assert snap["good"] == 3
    assert snap["bad"] == 1
    assert snap["negative_rate_pct"] == 25.0


# ── analyze.py ────────────────────────────────────────────────────────────────

def test_analyse_counts_and_top3(tmp_path):
    import analyze

    now = datetime.now(timezone.utc)
    records = (
        [
            {"id": f"r{i}", "timestamp": now.isoformat(), "user_input": "what is AI",
             "agent_response": "x", "feedback": "bad", "quality_score": 0.1,
             "duration_seconds": 1.0}
            for i in range(3)
        ]
        + [
            {"id": f"r1{i}", "timestamp": now.isoformat(), "user_input": "explain RAG",
             "agent_response": "x", "feedback": "bad", "quality_score": 0.2,
             "duration_seconds": 2.0}
            for i in range(2)
        ]
        + [
            {"id": f"r2{i}", "timestamp": now.isoformat(), "user_input": "quantum entanglement",
             "agent_response": "x", "feedback": "good", "quality_score": 0.9,
             "duration_seconds": 12.0}
            for i in range(4)
        ]
    )
    path = tmp_path / "log.json"
    path.write_text(json.dumps(records))

    stats = analyze.analyse(str(path))
    assert stats["total_responses"] == 9
    assert stats["good_feedback"] == 4
    assert stats["bad_feedback"] == 5
    top1 = stats["top3_failed_queries"][0]
    assert top1[0] == "what is AI"
    assert top1[1] == 3


def test_analyse_drift_detection_signal(tmp_path):
    import analyze

    now = datetime.now(timezone.utc)
    last_week = now - timedelta(days=3)
    prev_week = now - timedelta(days=10)

    # Previous week: 0% bad. Current week: 50% bad -> DRIFT
    records = [
        {"id": "a1", "timestamp": prev_week.isoformat(), "user_input": "q1",
         "agent_response": "r", "feedback": "good", "quality_score": 0.9,
         "duration_seconds": 5},
        {"id": "a2", "timestamp": prev_week.isoformat(), "user_input": "q2",
         "agent_response": "r", "feedback": "good", "quality_score": 0.9,
         "duration_seconds": 5},
        {"id": "b1", "timestamp": last_week.isoformat(), "user_input": "q3",
         "agent_response": "r", "feedback": "bad", "quality_score": 0.1,
         "duration_seconds": 1},
        {"id": "b2", "timestamp": last_week.isoformat(), "user_input": "q4",
         "agent_response": "r", "feedback": "good", "quality_score": 0.8,
         "duration_seconds": 5},
    ]
    p = tmp_path / "log.json"
    p.write_text(json.dumps(records))

    stats = analyze.analyse(str(p))
    assert stats["drift"]["signal"] == "DRIFT-DETECTED"
    assert stats["drift"]["delta_pct_points"] > 0


# ── query_expander ────────────────────────────────────────────────────────────

def test_curated_expansion_applied_for_known_query():
    from query_expander import expand_query

    out = expand_query("what is AI")
    assert "machine learning" in out.lower()
    assert out != "what is AI"


def test_generic_expansion_for_vague_input():
    from query_expander import expand_query

    out = expand_query("Tell me about hydrogen")
    assert "comprehensive overview" in out.lower()


def test_specific_query_passes_through_unchanged():
    from query_expander import expand_query

    specific = "Compare LoRA and QLoRA for fine-tuning 70B parameter Llama models in 2025"
    assert expand_query(specific) == specific


def test_prepare_query_returns_full_bundle():
    from query_expander import prepare_query

    bundle = prepare_query("what is AI")
    assert bundle["was_expanded"] is True
    assert "minimum" in bundle["system_prompt"].lower()
    assert bundle["expanded_query"] != "what is AI"
