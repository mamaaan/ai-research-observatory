"""Main improvement loop.

Steps:
1. Pick a high-relevance paper from the DB
2. Run baseline benchmark
3. Propose an edit (skill / tool / routing) derived from paper.adoption_path
4. Run candidate benchmark
5. Accept iff candidate score > baseline AND no task regressed
6. Escalate to Claude after N consecutive rejects
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from observatory.analyzers.llm_analyzer import LLMAnalyzer
from observatory.storage.database import Database, Paper
from observatory.agents import benchmark as bench
from observatory.agents import skill_library, tool_library
from observatory.agents.model_router import load_routing, pick_model, set_routing
from observatory.agents.escalation import EscalationState, escalate
from observatory.agents.metrics import persist_run, score_summary


PROPOSE_PROMPT = """You are improving a local coding-agent's skill library.

Current skills:
{skills_index}

Tools available:
{tools_index}

The agent just attempted these benchmark tasks. {passed}/{total} passed.
Failed tasks: {failures}

The observatory recommends this technique (from a recent paper):
Title: {paper_title}
Technique: {technique_summary}
Adoption path: {adoption_path}

Propose ONE concrete edit. Return JSON:
{{
  "kind": "skill" or "tool" or "routing",
  "target_name": "<skill or tool name (without extension), or task_type for routing>",
  "new_content": "<full replacement content for skill/tool, OR model name for routing>",
  "rationale": "<one sentence>",
  "stuck": false
}}

Set "stuck": true ONLY if you cannot propose anything sensible. Otherwise propose ONE focused edit.
Respond with ONLY JSON, no markdown."""


@dataclass
class ProposedEdit:
    kind: str  # skill | tool | routing
    target_name: str
    new_content: str
    rationale: str
    stuck: bool = False


def _parse_json(text: str) -> Optional[dict]:
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def _pick_trigger_paper(db: Database, paper_id: Optional[int] = None) -> Optional[Paper]:
    if paper_id is not None:
        with db._conn() as conn:
            row = conn.execute("SELECT * FROM papers WHERE id = ?", (paper_id,)).fetchone()
        return db._row_to_paper(row) if row else None
    # Highest agent_relevance_score with adoption_path
    candidates = db.get_papers(limit=50, order_by="agent_relevance_score")
    for p in candidates:
        if p.adoption_path and p.agent_relevance_score >= 0.7:
            return p
    return None


def propose_edit(llm: LLMAnalyzer, paper: Paper, bench_run: bench.BenchmarkRun,
                  use_cloud: bool = False) -> Optional[ProposedEdit]:
    failures = [r.name for r in bench_run.results if not r.success] or ["(none)"]
    passed = sum(1 for r in bench_run.results if r.success)

    prompt = PROPOSE_PROMPT.format(
        skills_index="\n".join(f"- {s.name}" for s in skill_library.load_skills()),
        tools_index=tool_library.render_tools_index(),
        passed=passed,
        total=len(bench_run.results),
        failures=", ".join(failures),
        paper_title=paper.title[:200],
        technique_summary=paper.technique_summary or paper.summary or "",
        adoption_path=paper.adoption_path or "",
    )

    raw = llm.complete(prompt, json_mode=not use_cloud, use_cloud=use_cloud)
    parsed = _parse_json(raw)
    if not parsed:
        return None
    return ProposedEdit(
        kind=str(parsed.get("kind", "")).strip(),
        target_name=str(parsed.get("target_name", "")).strip(),
        new_content=str(parsed.get("new_content", "")),
        rationale=str(parsed.get("rationale", ""))[:300],
        stuck=bool(parsed.get("stuck", False)),
    )


def _no_regression(before: bench.BenchmarkRun, after: bench.BenchmarkRun) -> bool:
    """True if no task that passed before is now failing."""
    before_pass = {r.name for r in before.results if r.success}
    after_pass = {r.name for r in after.results if r.success}
    return before_pass.issubset(after_pass)


def _apply(edit: ProposedEdit) -> tuple[bool, Optional[str], Optional[str]]:
    """Apply edit. Returns (success, original_content_for_rollback, error)."""
    if edit.kind == "skill":
        skills = {s.name: s for s in skill_library.load_skills()}
        original = skills[edit.target_name].content if edit.target_name in skills else None
        skill_library.apply_skill_edit(edit.target_name, edit.new_content)
        return True, original, None
    if edit.kind == "tool":
        tools = {t.name: t for t in tool_library.load_tools()}
        original = tools[edit.target_name].content if edit.target_name in tools else None
        tool = tool_library.apply_tool_change(edit.target_name, edit.new_content)
        if not tool:
            return False, original, "syntax_error_in_tool"
        return True, original, None
    if edit.kind == "routing":
        # target_name = task_type, new_content = model name
        old, _ = set_routing(edit.target_name, edit.new_content.strip())
        return True, old, None
    return False, None, f"unknown_kind:{edit.kind}"


def _rollback(edit: ProposedEdit, original: Optional[str]) -> None:
    if edit.kind == "skill" and original is not None:
        skill_library.restore_skill(edit.target_name, original)
    elif edit.kind == "tool" and original is not None:
        tool_library.apply_tool_change(edit.target_name, original)
    elif edit.kind == "routing":
        if original is None:
            # Was unset before — remove the entry
            routing = load_routing()
            routing.get("by_task_type", {}).pop(edit.target_name, None)
            from observatory.agents.model_router import save_routing
            save_routing(routing)
        else:
            set_routing(edit.target_name, original)


def run_improvement_cycle(db: Database, llm: LLMAnalyzer,
                           paper_id: Optional[int] = None,
                           explore_models: bool = False,
                           escalation_state: Optional[EscalationState] = None,
                           verbose: bool = True) -> dict:
    """One full cycle. Returns {accepted, score_before, score_after, run_id}."""
    paper = _pick_trigger_paper(db, paper_id)
    if not paper:
        return {"error": "no_paper_with_adoption_path"}

    escalation_state = escalation_state or EscalationState()
    use_cloud = escalation_state.should_escalate()

    system_prompt = skill_library.render_skills_as_system_prompt()
    routing = load_routing()

    def llm_call(prompt: str, model: Optional[str] = None, system: Optional[str] = None) -> str:
        return llm.complete(prompt, model=model, system=system or system_prompt)

    def picker(task: bench.BenchmarkTask) -> str:
        return pick_model(task, routing)

    if verbose:
        print(f"📄 Trigger paper: {paper.title[:80]}")
        print(f"🎯 Running baseline benchmark...")

    baseline = bench.run_benchmark(llm_call, default_model=routing.get("default"),
                                    model_for_task=picker, system_prompt=system_prompt)
    if verbose:
        print(f"   baseline: {score_summary(baseline)}")

    # Open run row
    run_id = db.start_improvement_run(
        change_type="pending",
        target_file=None,
        trigger_paper_id=paper.id,
    )
    persist_run(db, run_id, baseline)

    # Propose
    edit = propose_edit(llm, paper, baseline, use_cloud=use_cloud)
    if not edit or edit.stuck:
        if verbose:
            print("   LLM is stuck / no proposal")
        if not use_cloud and llm.claude_enabled:
            if verbose:
                print("   → escalating to Claude")
            edit = propose_edit(llm, paper, baseline, use_cloud=True)
            escalation_state.total_escalations += 1
        if not edit or edit.stuck:
            db.complete_improvement_run(run_id, baseline.score(), baseline.score(),
                                         accepted=False, escalated=use_cloud,
                                         notes="no_proposal")
            return {"accepted": False, "score_before": baseline.score(),
                    "score_after": baseline.score(), "run_id": run_id, "edit": None}

    if verbose:
        print(f"   proposed {edit.kind} on '{edit.target_name}': {edit.rationale}")

    # Idempotency: don't re-apply identical content
    if edit.kind in ("skill", "tool"):
        content_hash = skill_library.hash_content(edit.new_content)
        if db.skill_version_exists(edit.target_name, content_hash):
            if verbose:
                print("   already applied previously — skipping")
            db.complete_improvement_run(run_id, baseline.score(), baseline.score(),
                                         accepted=False, escalated=use_cloud,
                                         notes="duplicate_hash")
            return {"accepted": False, "score_before": baseline.score(),
                    "score_after": baseline.score(), "run_id": run_id, "edit": edit}

    # Apply
    applied, original, err = _apply(edit)
    if not applied:
        if verbose:
            print(f"   apply failed: {err}")
        db.complete_improvement_run(run_id, baseline.score(), baseline.score(),
                                     accepted=False, escalated=use_cloud, notes=err or "apply_failed")
        return {"accepted": False, "score_before": baseline.score(),
                "score_after": baseline.score(), "run_id": run_id, "edit": edit}

    # Re-render system prompt in case skills changed
    system_prompt = skill_library.render_skills_as_system_prompt()

    if verbose:
        print(f"🔁 Re-running benchmark with edit applied...")
    candidate = bench.run_benchmark(llm_call, default_model=routing.get("default"),
                                     model_for_task=picker, system_prompt=system_prompt)
    persist_run(db, run_id, candidate)
    if verbose:
        print(f"   candidate: {score_summary(candidate)}")

    score_before = baseline.score()
    score_after = candidate.score()
    accept = score_after > score_before and _no_regression(baseline, candidate)

    # Record skill version
    if edit.kind in ("skill", "tool"):
        content_hash = skill_library.hash_content(edit.new_content)
        db.record_skill_version(
            artifact_kind=edit.kind,
            artifact_name=edit.target_name,
            version_hash=content_hash,
            content=edit.new_content,
            trigger_paper_id=paper.id,
            benchmark_score=score_after,
            accepted=accept,
            escalated=use_cloud,
        )

    if accept:
        if verbose:
            print(f"✅ ACCEPTED ({score_before:.3f} → {score_after:.3f})")
        escalation_state.record_accept()
    else:
        if verbose:
            print(f"❌ REJECTED ({score_before:.3f} → {score_after:.3f}); rolling back")
        _rollback(edit, original)
        if edit.kind == "routing" and original is not None:
            # Log routing rollback
            db.record_routing_change(edit.target_name, edit.new_content, original or "",
                                      rationale="rolled back: regression",
                                      score_delta=score_after - score_before)
        escalation_state.record_reject()

    if edit.kind == "routing" and accept:
        db.record_routing_change(edit.target_name, original, edit.new_content,
                                  rationale=edit.rationale,
                                  score_delta=score_after - score_before)

    db.complete_improvement_run(
        run_id, score_before, score_after,
        accepted=accept, escalated=use_cloud,
        notes=f"{edit.kind}:{edit.target_name}",
    )
    return {"accepted": accept, "score_before": score_before, "score_after": score_after,
            "run_id": run_id, "edit": edit}
