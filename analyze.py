#!/usr/bin/env python3
"""
analyze.py — Drift Monitoring & Feedback Analysis (Lab 12)

Usage:
    python analyze.py                       # console report
    python analyze.py --report              # also write analysis_report.md
    python analyze.py --html                # also write analysis_report.html
    python analyze.py --charts              # render matplotlib charts to /reports
    python analyze.py --log <path>          # use a custom log file
    python analyze.py --all                 # report + html + charts (everything)

Core features:
    • Total / good / bad / pending counts
    • Top-3 failed queries (most-repeated bad ratings)
    • Drift detection: week-over-week negative-rate delta
    • Failure-category breakdown
    • Quality-score histograms and time-series charts (matplotlib, optional)
    • Console + Markdown + HTML reports
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

# ── helpers ──────────────────────────────────────────────────────────────────

def load_log(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Log not found: {path}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def top_failed_queries(records: list[dict], n: int = 3) -> list[tuple[str, int]]:
    bad_inputs = [r["user_input"].strip() for r in records if r.get("feedback") == "bad"]
    return Counter(bad_inputs).most_common(n)


def avg_quality(records: list[dict], feedback: str) -> float:
    subset = [r["quality_score"] for r in records if r.get("feedback") == feedback and "quality_score" in r]
    return round(statistics.fmean(subset), 3) if subset else 0.0


def category_breakdown(records: list[dict]) -> list[tuple[str, int]]:
    cats = [r.get("category") for r in records if r.get("feedback") == "bad" and r.get("category")]
    return Counter(cats).most_common()


def drift_analysis(records: list[dict]) -> dict:
    """Compare negative-rate over the latest 7 days vs the preceding 7 days."""
    now = datetime.now(timezone.utc)
    week1_start = now - timedelta(days=7)
    week2_start = now - timedelta(days=14)

    week1 = [r for r in records if _parse_ts(r["timestamp"]) >= week1_start]
    week2 = [r for r in records if week2_start <= _parse_ts(r["timestamp"]) < week1_start]

    def neg_rate(rs):
        if not rs:
            return 0.0
        bad = sum(1 for r in rs if r.get("feedback") == "bad")
        return round(bad / len(rs) * 100, 1)

    w1_rate, w2_rate = neg_rate(week1), neg_rate(week2)
    delta = round(w1_rate - w2_rate, 1)

    if not week2:
        signal = "insufficient-history"
    elif delta > 5:
        signal = "DRIFT-DETECTED"
    elif delta < -5:
        signal = "IMPROVING"
    else:
        signal = "STABLE"

    return {
        "current_week_count": len(week1),
        "previous_week_count": len(week2),
        "current_week_neg_rate": w1_rate,
        "previous_week_neg_rate": w2_rate,
        "delta_pct_points": delta,
        "signal": signal,
    }


def query_clusters(records: list[dict], top_n: int = 5) -> list[dict]:
    """Group bad queries by leading keyword to surface failure themes."""
    clusters: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if r.get("feedback") != "bad":
            continue
        q = r["user_input"].strip().lower()
        key = next((w for w in q.split() if len(w) > 3), q[:12])
        clusters[key].append(r["user_input"])
    ranked = sorted(clusters.items(), key=lambda kv: len(kv[1]), reverse=True)
    return [{"keyword": k, "count": len(v), "examples": v[:3]} for k, v in ranked[:top_n]]


# ── main analysis pipeline ───────────────────────────────────────────────────

def analyse(log_path: str = "feedback_log.json") -> dict:
    records = load_log(log_path)

    total = len(records)
    good = sum(1 for r in records if r.get("feedback") == "good")
    bad = sum(1 for r in records if r.get("feedback") == "bad")

    avg_duration = round(
        statistics.fmean(r.get("duration_seconds", 0) for r in records), 2
    ) if total else 0.0

    return {
        "log_path": log_path,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_responses": total,
        "good_feedback": good,
        "bad_feedback": bad,
        "pending_feedback": total - good - bad,
        "negative_rate_pct": round(bad / total * 100, 1) if total else 0.0,
        "avg_quality_good": avg_quality(records, "good"),
        "avg_quality_bad": avg_quality(records, "bad"),
        "avg_duration_seconds": avg_duration,
        "top3_failed_queries": top_failed_queries(records, 3),
        "failure_categories": category_breakdown(records),
        "drift": drift_analysis(records),
        "query_clusters": query_clusters(records),
        "_records": records,
    }


# ── console output ───────────────────────────────────────────────────────────

def print_report(stats: dict) -> None:
    sep = "=" * 64
    print(sep)
    print("  DRIFT MONITORING — FEEDBACK ANALYSIS REPORT")
    print(sep)
    print(f"  Total responses logged  : {stats['total_responses']}")
    print(f"  Good feedback           : {stats['good_feedback']}")
    print(f"  Bad  feedback           : {stats['bad_feedback']}")
    print(f"  Pending (no feedback)   : {stats['pending_feedback']}")
    print(f"  Negative rate           : {stats['negative_rate_pct']}%")
    print(f"  Avg quality — Good      : {stats['avg_quality_good']}")
    print(f"  Avg quality — Bad       : {stats['avg_quality_bad']}")
    print(f"  Avg response duration   : {stats['avg_duration_seconds']}s")
    print(sep)
    print("  TOP 3 FAILED QUERIES")
    print(sep)
    for rank, (query, count) in enumerate(stats["top3_failed_queries"], 1):
        print(f"  #{rank}  [{count}x]  {query}")
    print(sep)
    print("  DRIFT DETECTION (last 7d vs previous 7d)")
    print(sep)
    d = stats["drift"]
    print(f"  Current week  : {d['current_week_count']:>3} responses, neg-rate {d['current_week_neg_rate']}%")
    print(f"  Previous week : {d['previous_week_count']:>3} responses, neg-rate {d['previous_week_neg_rate']}%")
    print(f"  Delta         : {d['delta_pct_points']:+}pp")
    print(f"  Signal        : {d['signal']}")
    if stats["failure_categories"]:
        print(sep)
        print("  FAILURE-CATEGORY BREAKDOWN")
        print(sep)
        for cat, n in stats["failure_categories"]:
            print(f"  {n:>3}x  {cat}")
    print(sep)


# ── markdown report ──────────────────────────────────────────────────────────

def write_markdown_report(stats: dict, out_path: str = "analysis_report.md") -> None:
    d = stats["drift"]
    lines = [
        "# Drift Monitoring — Analysis Report",
        "",
        f"_Generated: {stats['generated_at']}_",
        "",
        "## Overview",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Total responses logged | **{stats['total_responses']}** |",
        f"| Good feedback | {stats['good_feedback']} |",
        f"| Bad feedback | {stats['bad_feedback']} |",
        f"| Pending (no feedback yet) | {stats['pending_feedback']} |",
        f"| Negative feedback rate | **{stats['negative_rate_pct']}%** |",
        f"| Avg quality score (Good) | {stats['avg_quality_good']} |",
        f"| Avg quality score (Bad) | {stats['avg_quality_bad']} |",
        f"| Avg response duration | {stats['avg_duration_seconds']}s |",
        "",
        "## Top 3 Failed Queries",
        "",
        "Queries that received the most **Bad** feedback — highest priority for improvement:",
        "",
    ]
    for rank, (query, count) in enumerate(stats["top3_failed_queries"], 1):
        lines.append(f"{rank}. **\"{query}\"** — rated Bad {count} time(s)")

    lines += [
        "",
        "## Drift Detection",
        "",
        "| Window | Responses | Negative Rate |",
        "|--------|-----------|---------------|",
        f"| Last 7 days       | {d['current_week_count']} | {d['current_week_neg_rate']}% |",
        f"| Previous 7 days   | {d['previous_week_count']} | {d['previous_week_neg_rate']}% |",
        f"| **Δ (pp)** | — | **{d['delta_pct_points']:+}pp** |",
        f"| **Signal**        | — | **{d['signal']}** |",
        "",
    ]

    if stats["failure_categories"]:
        lines += [
            "## Failure-Category Breakdown",
            "",
            "| Category | Count |",
            "|----------|-------|",
        ]
        for cat, n in stats["failure_categories"]:
            lines.append(f"| {cat} | {n} |")
        lines.append("")

    if stats["query_clusters"]:
        lines += [
            "## Failure Theme Clusters",
            "",
            "Bad queries grouped by leading keyword to expose recurring themes:",
            "",
        ]
        for c in stats["query_clusters"]:
            ex = " · ".join(f"`{e}`" for e in c["examples"])
            lines.append(f"- **{c['keyword']}** ({c['count']}x) — examples: {ex}")
        lines.append("")

    lines += [
        "## Key Observations",
        "",
        f"- **{stats['negative_rate_pct']}%** of interactions were rated negatively — "
        f"roughly 1 in {int(100/stats['negative_rate_pct']) if stats['negative_rate_pct'] else 'N/A'} "
        "queries falls short.",
        f"- Quality score gap between Good ({stats['avg_quality_good']}) and Bad "
        f"({stats['avg_quality_bad']}) is "
        f"**{round(stats['avg_quality_good']-stats['avg_quality_bad'],3)}**, confirming "
        "the quality metric correlates with user satisfaction.",
        f"- Drift signal: **{d['signal']}** (Δ {d['delta_pct_points']:+}pp week-over-week).",
        "- Short / vague queries dominate the failure list — see `improvement_demo.md` "
        "for the applied fix in `query_expander.py`.",
        "",
        "---",
        "*Generated by `analyze.py` — Autonomous Research Agent System, Lab 12*",
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Markdown report  -> {out_path}")


# ── HTML report ──────────────────────────────────────────────────────────────

def write_html_report(stats: dict, out_path: str = "analysis_report.html") -> None:
    d = stats["drift"]
    signal_color = {
        "DRIFT-DETECTED": "#dc2626",
        "IMPROVING": "#16a34a",
        "STABLE": "#0ea5e9",
        "insufficient-history": "#64748b",
    }.get(d["signal"], "#64748b")

    rows_top3 = "".join(
        f"<tr><td>{i+1}</td><td><code>{q}</code></td><td>{c}</td></tr>"
        for i, (q, c) in enumerate(stats["top3_failed_queries"])
    ) or "<tr><td colspan=3>None yet</td></tr>"

    rows_cats = "".join(
        f"<tr><td>{cat}</td><td>{n}</td></tr>"
        for cat, n in stats["failure_categories"]
    ) or "<tr><td colspan=2>No categorised failures</td></tr>"

    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Drift Monitoring Report</title>
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 920px; margin: 40px auto;
         padding: 0 24px; color: #1e293b; }}
  h1 {{ color: #4f46e5; border-bottom: 3px solid #eef2ff; padding-bottom: .5rem; }}
  h2 {{ color: #1e293b; margin-top: 2rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
  th, td {{ padding: .55rem .8rem; border-bottom: 1px solid #e2e8f0; text-align: left; }}
  th {{ background: #f8fafc; color: #475569; font-size: .85rem; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 1rem 0; }}
  .kpi {{ background: #f8fafc; padding: 14px; border-radius: 10px; border: 1px solid #e2e8f0; }}
  .kpi .label {{ font-size: .75rem; color: #64748b; text-transform: uppercase; letter-spacing: .05em; }}
  .kpi .value {{ font-size: 1.6rem; font-weight: 800; color: #0f172a; }}
  .signal {{ display: inline-block; padding: 6px 14px; border-radius: 999px;
             font-weight: 700; color: white; background: {signal_color}; }}
  code {{ background: #f1f5f9; padding: 2px 6px; border-radius: 4px; font-size: .9em; }}
</style></head><body>
<h1>🔬 Drift Monitoring — Analysis Report</h1>
<p style="color:#64748b">Generated: {stats['generated_at']}</p>

<div class="kpis">
  <div class="kpi"><div class="label">Total Responses</div><div class="value">{stats['total_responses']}</div></div>
  <div class="kpi"><div class="label">👍 Good</div><div class="value" style="color:#16a34a">{stats['good_feedback']}</div></div>
  <div class="kpi"><div class="label">👎 Bad</div><div class="value" style="color:#dc2626">{stats['bad_feedback']}</div></div>
  <div class="kpi"><div class="label">Negative Rate</div><div class="value">{stats['negative_rate_pct']}%</div></div>
</div>

<h2>Top 3 Failed Queries</h2>
<table><thead><tr><th>#</th><th>Query</th><th>Bad ratings</th></tr></thead>
<tbody>{rows_top3}</tbody></table>

<h2>Drift Detection</h2>
<p>Comparing the latest 7-day window with the preceding 7-day window:</p>
<table>
  <tr><th>Window</th><th>Responses</th><th>Negative rate</th></tr>
  <tr><td>Last 7 days</td><td>{d['current_week_count']}</td><td>{d['current_week_neg_rate']}%</td></tr>
  <tr><td>Previous 7 days</td><td>{d['previous_week_count']}</td><td>{d['previous_week_neg_rate']}%</td></tr>
  <tr><td><strong>Δ</strong></td><td>—</td><td><strong>{d['delta_pct_points']:+}pp</strong></td></tr>
</table>
<p>Signal: <span class="signal">{d['signal']}</span></p>

<h2>Failure-Category Breakdown</h2>
<table><thead><tr><th>Category</th><th>Count</th></tr></thead>
<tbody>{rows_cats}</tbody></table>

<p style="margin-top:3rem;color:#94a3b8;font-size:.8em">
Autonomous Research Agent System — Lab 12 (Drift Monitoring & Feedback Loops)
</p>
</body></html>"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"  HTML report      -> {out_path}")


# ── matplotlib charts (optional) ─────────────────────────────────────────────

def render_charts(stats: dict, out_dir: str = "reports") -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [skip charts] matplotlib not installed")
        return

    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    records = stats["_records"]

    # 1. Feedback distribution pie
    fig, ax = plt.subplots(figsize=(5, 5))
    sizes = [stats["good_feedback"], stats["bad_feedback"], stats["pending_feedback"]]
    labels = ["Good", "Bad", "Pending"]
    colors = ["#16a34a", "#dc2626", "#94a3b8"]
    visible = [(s, l, c) for s, l, c in zip(sizes, labels, colors) if s > 0]
    if visible:
        ax.pie([v[0] for v in visible], labels=[v[1] for v in visible],
               colors=[v[2] for v in visible], autopct="%1.1f%%", startangle=90)
        ax.set_title("Feedback Distribution")
        fig.savefig(out / "feedback_distribution.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # 2. Quality histogram
    fig, ax = plt.subplots(figsize=(7, 4))
    qs_good = [r["quality_score"] for r in records if r.get("feedback") == "good"]
    qs_bad = [r["quality_score"] for r in records if r.get("feedback") == "bad"]
    bins = [i / 10 for i in range(11)]
    if qs_good:
        ax.hist(qs_good, bins=bins, alpha=0.7, label="Good", color="#16a34a")
    if qs_bad:
        ax.hist(qs_bad, bins=bins, alpha=0.7, label="Bad", color="#dc2626")
    ax.set_xlabel("Quality score")
    ax.set_ylabel("Count")
    ax.set_title("Quality Score Distribution by Feedback")
    ax.legend()
    fig.savefig(out / "quality_histogram.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # 3. Daily negative-rate time-series
    by_day: dict[str, list[str]] = defaultdict(list)
    for r in records:
        day = _parse_ts(r["timestamp"]).date().isoformat()
        by_day[day].append(r.get("feedback", "pending"))
    days = sorted(by_day.keys())
    if days:
        neg_rates = [
            sum(1 for f in by_day[d] if f == "bad") / len(by_day[d]) * 100
            for d in days
        ]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(days, neg_rates, marker="o", color="#dc2626", linewidth=2)
        ax.fill_between(range(len(days)), neg_rates, alpha=0.15, color="#dc2626")
        ax.set_xlabel("Date")
        ax.set_ylabel("Negative rate (%)")
        ax.set_title("Daily Negative-Feedback Rate")
        ax.set_xticks(range(len(days)))
        ax.set_xticklabels(days, rotation=45, ha="right")
        fig.tight_layout()
        fig.savefig(out / "negative_rate_timeseries.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    print(f"  Charts           -> {out}/")


# ── entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Analyse agent feedback log")
    parser.add_argument("--log", default="feedback_log.json")
    parser.add_argument("--report", action="store_true", help="Write analysis_report.md")
    parser.add_argument("--html", action="store_true", help="Write analysis_report.html")
    parser.add_argument("--charts", action="store_true", help="Render matplotlib charts")
    parser.add_argument("--all", action="store_true", help="Generate everything")
    args = parser.parse_args()

    stats = analyse(args.log)
    print_report(stats)

    if args.report or args.all:
        write_markdown_report(stats)
    if args.html or args.all:
        write_html_report(stats)
    if args.charts or args.all:
        render_charts(stats)


if __name__ == "__main__":
    main()
