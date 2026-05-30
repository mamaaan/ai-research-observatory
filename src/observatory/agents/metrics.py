"""Database I/O for benchmark runs and improvement history."""
from __future__ import annotations

from observatory.storage.database import Database
from observatory.agents.benchmark import BenchmarkRun


def persist_run(db: Database, run_id: int, bench: BenchmarkRun) -> None:
    """Write each task result to benchmark_results table."""
    for r in bench.results:
        db.record_benchmark_result(
            run_id=run_id,
            task_name=r.name,
            task_type=r.task_type,
            success=r.success,
            latency_ms=r.latency_ms,
            model=r.model,
            error=r.error,
        )


def score_summary(bench: BenchmarkRun) -> str:
    passed = sum(1 for r in bench.results if r.success)
    total = len(bench.results)
    avg_latency = sum(r.latency_ms for r in bench.results) / max(1, total)
    return f"{passed}/{total} passed · avg latency {avg_latency:.0f}ms · score {bench.score():.3f}"
