"""Benchmark harness: load YAML tasks, run them via the LLM, score results."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

from observatory.agents.paths import benchmarks_dir


@dataclass
class BenchmarkTask:
    name: str
    task_type: str
    budget_seconds: float
    prompt: str
    test: str  # python source executed against `code` variable


@dataclass
class TaskResult:
    name: str
    task_type: str
    success: bool
    latency_ms: int
    model: str
    error: Optional[str] = None
    code: str = ""


@dataclass
class BenchmarkRun:
    results: list[TaskResult] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        if not self.results:
            return 0.0
        return sum(1 for r in self.results if r.success) / len(self.results)

    @property
    def avg_latency_norm(self) -> float:
        """0..1 where 1 means at-budget. Lower is better."""
        if not self.results:
            return 0.0
        return 0.0  # populated by scorer

    def score(self, latency_weight: float = 0.3) -> float:
        if not self.results:
            return 0.0
        acc = self.accuracy
        # Latency penalty (capped)
        latency_norm = 0.0
        for r in self.results:
            # budget retrieved by task lookup; assume 60s for normalization here
            latency_norm += min(1.0, r.latency_ms / 60_000)
        latency_norm /= len(self.results)
        return (1 - latency_weight) * acc + latency_weight * (1 - latency_norm)


def load_tasks() -> list[BenchmarkTask]:
    tasks = []
    for path in sorted(benchmarks_dir().glob("*.yaml")):
        with path.open() as f:
            raw = yaml.safe_load(f)
        tasks.append(BenchmarkTask(
            name=raw["name"],
            task_type=raw.get("task_type", "other"),
            budget_seconds=float(raw.get("budget_seconds", 60)),
            prompt=raw["prompt"],
            test=raw["test"],
        ))
    return tasks


# Strip markdown fences if the model adds them despite instructions
_FENCE_RE = re.compile(r"^```(?:python)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)


def _strip_fences(text: str) -> str:
    match = _FENCE_RE.match(text.strip())
    return match.group(1) if match else text.strip()


def _run_test(test_src: str, code: str) -> tuple[bool, Optional[str]]:
    """Execute the YAML test against the generated code. Returns (passed, error)."""
    ns = {"code": code}
    try:
        exec(test_src, ns)
        return True, None
    except AssertionError as e:
        return False, f"AssertionError: {e}"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def run_task(task: BenchmarkTask, llm_call, model: str,
             system_prompt: Optional[str] = None) -> TaskResult:
    """Run a single benchmark task and validate."""
    start = time.monotonic()
    try:
        raw = llm_call(task.prompt, model=model, system=system_prompt)
    except Exception as e:
        latency_ms = int((time.monotonic() - start) * 1000)
        return TaskResult(
            name=task.name, task_type=task.task_type, success=False,
            latency_ms=latency_ms, model=model, error=f"llm_error: {e}",
        )

    latency_ms = int((time.monotonic() - start) * 1000)
    code = _strip_fences(raw)
    passed, err = _run_test(task.test, code)
    return TaskResult(
        name=task.name, task_type=task.task_type, success=passed,
        latency_ms=latency_ms, model=model, error=err, code=code,
    )


def run_benchmark(llm_call, default_model: str, model_for_task=None,
                   system_prompt: Optional[str] = None,
                   tasks: Optional[list[BenchmarkTask]] = None) -> BenchmarkRun:
    """Run the full benchmark suite. `model_for_task(task) -> model` overrides default."""
    tasks = tasks or load_tasks()
    run = BenchmarkRun()
    for task in tasks:
        chosen_model = model_for_task(task) if model_for_task else default_model
        result = run_task(task, llm_call, model=chosen_model, system_prompt=system_prompt)
        run.results.append(result)
    return run
