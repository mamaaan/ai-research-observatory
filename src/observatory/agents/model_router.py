"""Per-task-type model selection and routing edits."""
from __future__ import annotations

from typing import Optional

import yaml

from observatory.agents.paths import model_routing_path
from observatory.agents.benchmark import BenchmarkTask


def load_routing() -> dict:
    p = model_routing_path()
    if not p.exists():
        return {"default": "qwen2.5-coder-fast:latest", "by_task_type": {}, "candidates": []}
    with p.open() as f:
        return yaml.safe_load(f) or {}


def save_routing(routing: dict) -> None:
    with model_routing_path().open("w") as f:
        yaml.safe_dump(routing, f, sort_keys=False)


def pick_model(task: BenchmarkTask, routing: Optional[dict] = None) -> str:
    routing = routing or load_routing()
    by_type = routing.get("by_task_type") or {}
    if task.task_type in by_type:
        return by_type[task.task_type]
    return routing.get("default", "qwen2.5-coder-fast:latest")


def set_routing(task_type: str, model: str) -> tuple[Optional[str], str]:
    """Update routing for a task type. Returns (old_model, new_model)."""
    routing = load_routing()
    routing.setdefault("by_task_type", {})
    old = routing["by_task_type"].get(task_type)
    routing["by_task_type"][task_type] = model
    save_routing(routing)
    return old, model


def add_candidate(model: str) -> bool:
    """Add a newly-pulled model to the candidate pool. Returns True if new."""
    routing = load_routing()
    candidates = routing.setdefault("candidates", [])
    if model in candidates:
        return False
    candidates.append(model)
    save_routing(routing)
    return True
