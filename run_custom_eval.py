import argparse
import asyncio
import json
import os
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv

from autonomous_research_agent.agent.research_agent import ResearchAgent
from autonomous_research_agent.models.data_models import ResearchScope


load_dotenv()


@dataclass
class EvalCase:
    id: str
    query: str
    domain: Optional[str] = None


@dataclass
class EvalResult:
    run_id: str
    run_index: int
    case_id: str
    mode: str
    scope: str
    max_sources: int
    started_at: str
    finished_at: str
    duration_seconds: float
    success: bool
    error: Optional[str]

    citations_count: int
    findings_count: int
    avg_finding_confidence: float
    quality_score: float
    sources_processed: int

    deep_docs_found: Optional[int] = None
    deep_docs_analyzed: Optional[int] = None
    deep_quality_overall: Optional[float] = None


def _parse_scope(scope: str) -> ResearchScope:
    try:
        return ResearchScope(scope)
    except Exception:
        valid = [s.value for s in ResearchScope]
        raise ValueError(f"Invalid scope '{scope}'. Valid: {valid}")


def _load_suite(path: Path) -> List[EvalCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases: List[EvalCase] = []
    for item in data:
        cases.append(
            EvalCase(
                id=str(item.get("id") or item.get("case_id") or len(cases) + 1),
                query=str(item["query"]),
                domain=item.get("domain"),
            )
        )
    return cases


def _p95(values: List[float]) -> float:
    if not values:
        return 0.0
    values_sorted = sorted(values)
    idx = int(round(0.95 * (len(values_sorted) - 1)))
    return values_sorted[idx]


def _build_summary(run_id: str, mode: str, scope: ResearchScope, max_sources: int, suite_path: Path, results: List[EvalResult]) -> Dict[str, Any]:
    durations = [r.duration_seconds for r in results if r.success]
    success_rate = (sum(1 for r in results if r.success) / len(results)) if results else 0.0

    return {
        "run_id": run_id,
        "mode": mode,
        "scope": scope.value,
        "max_sources": max_sources,
        "suite_path": str(suite_path),
        "cases_total": len(results),
        "cases_success": sum(1 for r in results if r.success),
        "success_rate": success_rate,
        "latency_seconds_mean": mean(durations) if durations else 0.0,
        "latency_seconds_median": median(durations) if durations else 0.0,
        "latency_seconds_p95": _p95(durations) if durations else 0.0,
        "avg_citations": mean([r.citations_count for r in results if r.success]) if durations else 0.0,
        "avg_findings": mean([r.findings_count for r in results if r.success]) if durations else 0.0,
        "avg_quality_score": mean([r.quality_score for r in results if r.success]) if durations else 0.0,
        "avg_sources_processed": mean([r.sources_processed for r in results if r.success]) if durations else 0.0,
        "generated_at": datetime.now().isoformat(),
    }


def _write_outputs(output_dir: Path, file_prefix: str, summary: Dict[str, Any], results: List[EvalResult]) -> Dict[str, str]:
    results_dicts = [asdict(r) for r in results]

    json_path = output_dir / f"{file_prefix}.json"
    csv_path = output_dir / f"{file_prefix}.csv"
    md_path = output_dir / f"{file_prefix}_summary.md"

    json_path.write_text(
        json.dumps({"summary": summary, "results": results_dicts}, indent=2),
        encoding="utf-8",
    )

    df = pd.DataFrame(results_dicts)
    df.to_csv(csv_path, index=False)

    md = []
    md.append("# Custom Evaluation Summary\n")
    md.append(f"- Mode: `{summary['mode']}`\n")
    md.append(f"- Scope: `{summary['scope']}`\n")
    md.append(f"- Max sources: `{summary['max_sources']}`\n")
    md.append(f"- Cases: `{summary['cases_success']}/{summary['cases_total']}`\n")
    md.append("\n## Metrics\n")
    md.append(f"- Success rate: `{summary['success_rate']:.2%}`\n")
    md.append(f"- Latency (mean/median/p95): `{summary['latency_seconds_mean']:.1f}s` / `{summary['latency_seconds_median']:.1f}s` / `{summary['latency_seconds_p95']:.1f}s`\n")
    md.append(f"- Avg citations: `{summary['avg_citations']:.1f}`\n")
    md.append(f"- Avg findings: `{summary['avg_findings']:.1f}`\n")
    md.append(f"- Avg quality score: `{summary['avg_quality_score']:.3f}`\n")
    md.append(f"- Avg sources processed: `{summary['avg_sources_processed']:.1f}`\n")

    md_path.write_text("".join(md), encoding="utf-8")

    return {
        "json_path": str(json_path),
        "csv_path": str(csv_path),
        "md_path": str(md_path),
    }


async def _run_case(agent: ResearchAgent, case: EvalCase, scope: ResearchScope, max_sources: int, mode: str) -> EvalResult:
    started = datetime.now()
    t0 = time.perf_counter()

    error: Optional[str] = None
    success = False

    citations_count = 0
    findings_count = 0
    avg_finding_conf = 0.0
    quality_score = 0.0
    sources_processed = 0

    deep_docs_found: Optional[int] = None
    deep_docs_analyzed: Optional[int] = None
    deep_quality_overall: Optional[float] = None

    try:
        agent.use_deep_research = mode == "deep"

        summary = await agent.research(
            query=case.query,
            scope=scope,
            max_sources=max_sources,
        )

        success = True
        citations_count = len(getattr(summary, "citations", []) or [])
        findings_count = len(getattr(summary, "key_findings", []) or [])

        try:
            avg_finding_conf = float(summary.get_average_confidence())
        except Exception:
            avg_finding_conf = 0.0

        try:
            quality_score = float(summary.generation_metadata.quality_score)
        except Exception:
            quality_score = 0.0

        try:
            sources_processed = int(summary.generation_metadata.sources_processed)
        except Exception:
            sources_processed = 0

        # Optional deep pipeline stats (only available when deep research is used)
        pipeline = getattr(agent, "_last_pipeline_result", None)
        if isinstance(pipeline, dict):
            search_stats = pipeline.get("search_stats", {}) or {}
            analysis = pipeline.get("analysis", {}) or {}
            quality = pipeline.get("quality", {}) or {}

            deep_docs_found = search_stats.get("unique_documents")
            deep_docs_analyzed = analysis.get("documents_analyzed")
            deep_quality_overall = (quality.get("scores", {}) or {}).get("overall")

    except Exception as e:
        error = str(e)
        success = False

    finished = datetime.now()
    duration = time.perf_counter() - t0

    return EvalResult(
        run_id="",
        run_index=0,
        case_id=case.id,
        mode=mode,
        scope=scope.value,
        max_sources=max_sources,
        started_at=started.isoformat(),
        finished_at=finished.isoformat(),
        duration_seconds=duration,
        success=success,
        error=error,
        citations_count=citations_count,
        findings_count=findings_count,
        avg_finding_confidence=avg_finding_conf,
        quality_score=quality_score,
        sources_processed=sources_processed,
        deep_docs_found=deep_docs_found,
        deep_docs_analyzed=deep_docs_analyzed,
        deep_quality_overall=deep_quality_overall,
    )


async def _run_case_with_run_meta(
    agent: ResearchAgent,
    case: EvalCase,
    scope: ResearchScope,
    max_sources: int,
    mode: str,
    run_id: str,
    run_index: int,
) -> EvalResult:
    r = await _run_case(agent, case, scope=scope, max_sources=max_sources, mode=mode)
    r.run_id = run_id
    r.run_index = run_index
    return r


async def run_eval(
    suite_path: Path,
    output_dir: Path,
    mode: str,
    scope: ResearchScope,
    max_sources: int,
    limit: Optional[int],
    run_index: int = 1,
    sleep_between_cases_seconds: float = 0.0,
) -> Dict[str, Any]:
    cases = _load_suite(suite_path)
    if limit is not None:
        cases = cases[: max(0, limit)]

    output_dir.mkdir(parents=True, exist_ok=True)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    agent = ResearchAgent()

    results: List[EvalResult] = []

    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] Running {case.id}: {case.query[:80]}...")
        r = await _run_case_with_run_meta(
            agent,
            case,
            scope=scope,
            max_sources=max_sources,
            mode=mode,
            run_id=run_id,
            run_index=run_index,
        )
        results.append(r)

        # Checkpoint after each case so partial metrics are still available
        summary_latest = _build_summary(
            run_id=run_id,
            mode=mode,
            scope=scope,
            max_sources=max_sources,
            suite_path=suite_path,
            results=results,
        )
        _write_outputs(
            output_dir=output_dir,
            file_prefix=f"eval_latest_{mode}",
            summary=summary_latest,
            results=results,
        )

        if sleep_between_cases_seconds > 0:
            await asyncio.sleep(sleep_between_cases_seconds)

    summary = _build_summary(
        run_id=run_id,
        mode=mode,
        scope=scope,
        max_sources=max_sources,
        suite_path=suite_path,
        results=results,
    )

    out_paths = _write_outputs(
        output_dir=output_dir,
        file_prefix=f"eval_{summary['run_id']}_{mode}",
        summary=summary,
        results=results,
    )

    return {
        "summary": summary,
        "results": [asdict(r) for r in results],
        "json_path": out_paths["json_path"],
        "csv_path": out_paths["csv_path"],
        "md_path": out_paths["md_path"],
    }


def _aggregate_matrix(all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    df = pd.DataFrame(all_results)

    metric_cols = [
        "duration_seconds",
        "success",
        "citations_count",
        "findings_count",
        "avg_finding_confidence",
        "quality_score",
        "sources_processed",
        "deep_docs_found",
        "deep_docs_analyzed",
        "deep_quality_overall",
    ]

    per_run = (
        df.groupby(["run_id", "run_index", "mode", "scope", "max_sources"], dropna=False)
        .agg(
            cases_total=("case_id", "count"),
            cases_success=("success", "sum"),
            success_rate=("success", "mean"),
            latency_mean=("duration_seconds", "mean"),
            latency_median=("duration_seconds", "median"),
            citations_avg=("citations_count", "mean"),
            findings_avg=("findings_count", "mean"),
            quality_avg=("quality_score", "mean"),
            sources_processed_avg=("sources_processed", "mean"),
        )
        .reset_index()
    )

    per_case = (
        df.groupby(["case_id", "mode", "scope", "max_sources"], dropna=False)
        .agg(
            repeats=("run_id", "nunique"),
            success_rate=("success", "mean"),
            latency_mean=("duration_seconds", "mean"),
            latency_std=("duration_seconds", "std"),
            citations_avg=("citations_count", "mean"),
            citations_std=("citations_count", "std"),
            findings_avg=("findings_count", "mean"),
            findings_std=("findings_count", "std"),
            quality_avg=("quality_score", "mean"),
            quality_std=("quality_score", "std"),
        )
        .reset_index()
    )

    return {
        "per_run": per_run.to_dict(orient="records"),
        "per_case": per_case.to_dict(orient="records"),
        "columns": metric_cols,
    }


async def run_matrix(
    suite_path: Path,
    output_dir: Path,
    mode: str,
    scope: ResearchScope,
    max_sources: int,
    limit: Optional[int],
    repeats: int,
    sleep_between_cases_seconds: float,
    sleep_between_runs_seconds: float,
) -> Dict[str, Any]:
    all_results: List[Dict[str, Any]] = []
    run_summaries: List[Dict[str, Any]] = []

    for run_idx in range(1, repeats + 1):
        print(f"\n=== MATRIX RUN {run_idx}/{repeats} (mode={mode}, scope={scope.value}) ===\n")
        res = await run_eval(
            suite_path=suite_path,
            output_dir=output_dir,
            mode=mode,
            scope=scope,
            max_sources=max_sources,
            limit=limit,
            run_index=run_idx,
            sleep_between_cases_seconds=sleep_between_cases_seconds,
        )
        run_summaries.append(res["summary"])
        all_results.extend(res["results"])

        # Continuously update matrix artifacts
        matrix = _aggregate_matrix(all_results)
        matrix_meta = {
            "generated_at": datetime.now().isoformat(),
            "mode": mode,
            "scope": scope.value,
            "max_sources": max_sources,
            "limit": limit,
            "repeats": repeats,
            "sleep_between_cases_seconds": sleep_between_cases_seconds,
            "sleep_between_runs_seconds": sleep_between_runs_seconds,
            "runs_completed": run_idx,
        }

        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / f"matrix_latest_{mode}.json").write_text(
            json.dumps({"meta": matrix_meta, "matrix": matrix}, indent=2),
            encoding="utf-8",
        )

        pd.DataFrame(matrix["per_run"]).to_csv(output_dir / f"matrix_latest_{mode}_per_run.csv", index=False)
        pd.DataFrame(matrix["per_case"]).to_csv(output_dir / f"matrix_latest_{mode}_per_case.csv", index=False)

        if sleep_between_runs_seconds > 0 and run_idx < repeats:
            await asyncio.sleep(sleep_between_runs_seconds)

    matrix = _aggregate_matrix(all_results)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    final_json = output_dir / f"matrix_{run_id}_{mode}.json"
    final_json.write_text(
        json.dumps(
            {
                "meta": {
                    "generated_at": datetime.now().isoformat(),
                    "mode": mode,
                    "scope": scope.value,
                    "max_sources": max_sources,
                    "limit": limit,
                    "repeats": repeats,
                    "sleep_between_cases_seconds": sleep_between_cases_seconds,
                    "sleep_between_runs_seconds": sleep_between_runs_seconds,
                },
                "matrix": matrix,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    pd.DataFrame(matrix["per_run"]).to_csv(output_dir / f"matrix_{run_id}_{mode}_per_run.csv", index=False)
    pd.DataFrame(matrix["per_case"]).to_csv(output_dir / f"matrix_{run_id}_{mode}_per_case.csv", index=False)

    return {
        "matrix_json": str(final_json),
        "per_run_csv": str(output_dir / f"matrix_{run_id}_{mode}_per_run.csv"),
        "per_case_csv": str(output_dir / f"matrix_{run_id}_{mode}_per_case.csv"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run custom evaluation for the Autonomous Research Agent")
    parser.add_argument("--suite", default=str(Path("eval") / "query_suite.json"), help="Path to query suite JSON")
    parser.add_argument("--output-dir", default=str(Path("eval_outputs")), help="Output directory")
    parser.add_argument("--mode", choices=["deep", "baseline"], default="deep", help="deep=7-agent pipeline; baseline=single-agent")
    parser.add_argument("--scope", choices=[s.value for s in ResearchScope], default=ResearchScope.MEDIUM.value)
    parser.add_argument("--max-sources", type=int, default=30)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of cases")
    parser.add_argument("--repeats", type=int, default=1, help="Repeat the suite N times to build an evaluation matrix")
    parser.add_argument("--sleep-between-cases", type=float, default=0.0, help="Sleep seconds between cases (rate-limit friendly)")
    parser.add_argument("--sleep-between-runs", type=float, default=0.0, help="Sleep seconds between repeated runs")

    args = parser.parse_args()

    suite_path = Path(args.suite)
    if not suite_path.exists():
        raise FileNotFoundError(f"Suite not found: {suite_path}")

    output_dir = Path(args.output_dir)
    scope = _parse_scope(args.scope)

    # baseline == legacy single-agent in ResearchAgent
    mode = "deep" if args.mode == "deep" else "baseline"

    if args.repeats and args.repeats > 1:
        res = asyncio.run(
            run_matrix(
                suite_path=suite_path,
                output_dir=output_dir,
                mode=mode,
                scope=scope,
                max_sources=args.max_sources,
                limit=args.limit,
                repeats=args.repeats,
                sleep_between_cases_seconds=args.sleep_between_cases,
                sleep_between_runs_seconds=args.sleep_between_runs,
            )
        )

        print("\nDone (matrix).")
        print(f"- Matrix JSON: {res['matrix_json']}")
        print(f"- Per-run CSV: {res['per_run_csv']}")
        print(f"- Per-case CSV:{res['per_case_csv']}")
    else:
        res = asyncio.run(
            run_eval(
                suite_path=suite_path,
                output_dir=output_dir,
                mode=mode,
                scope=scope,
                max_sources=args.max_sources,
                limit=args.limit,
                run_index=1,
                sleep_between_cases_seconds=args.sleep_between_cases,
            )
        )

        print("\nDone.")
        print(f"- JSON: {res['json_path']}")
        print(f"- CSV:  {res['csv_path']}")
        print(f"- MD:   {res['md_path']}")


if __name__ == "__main__":
    main()
