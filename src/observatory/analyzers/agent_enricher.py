"""Enrich papers with agent-adoption-focused analysis.

Each paper is analyzed through the lens of: "Could a local agent
use this technique to build better tools faster?"
"""
from __future__ import annotations

import json
import re
from typing import Optional

from observatory.storage.database import Database, Paper


ENRICHMENT_PROMPT = """You are advising a local-only, agent-based coding assistant
(running Claude Code + Ollama) that wants to self-improve at building tools faster.

Analyze this paper/repo and return JSON with these fields:

- is_ai_ml: true/false. Is this paper about AI/ML/LLMs/agents/deep-learning?
  Set to FALSE for: pure physics, astronomy, cosmology, pure mathematics,
  quantum computing (non-ML), chemistry, biology (non-ML), materials science,
  hardware engineering, statistics theory unrelated to ML.
  Set to TRUE for: anything involving neural networks, LLMs, agents, RAG,
  prompt engineering, training, fine-tuning, ML applications in any domain.
- technique_summary: 1-2 sentences. What concrete technique, prompt pattern,
  agent loop, evaluation method, or code pattern does this paper introduce?
  If is_ai_ml is false, write "Not AI/ML".
- adoption_path: 2-3 short bullet points (concrete steps the assistant could take)
  for how to adopt this technique. Be specific - mention which files/tools
  would change. If not actionable, write "Not actionable for local agent".
- agent_relevance_score: 0.0-1.0 - how useful is this for a local coding agent
  building developer tools? Score 0.9+ for: agent frameworks, tool-use patterns,
  code-generation techniques, evaluation harnesses, prompt optimization.
  Score 0.0 if is_ai_ml is false.
- application_domain: one of: agents, llm-training, code-gen, tool-use,
  evaluation, rag, reasoning, multimodal, robotics, theory, not-ai

Paper:
Title: {title}
Abstract: {abstract}
GitHub: {github}
Organization: {org}

Respond with ONLY a JSON object, no markdown, no explanation."""


def _parse_json_response(text: str) -> Optional[dict]:
    """Extract first JSON object from LLM response."""
    # Try direct parse
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    # Try extracting from markdown code block
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    # Try finding first balanced { } block
    match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return None


def enrich_paper(paper: Paper, llm_call) -> Optional[dict]:
    """Run LLM enrichment on a single paper. Returns dict or None."""
    abstract = paper.abstract or paper.summary or paper.title
    prompt = ENRICHMENT_PROMPT.format(
        title=paper.title,
        abstract=(abstract or "")[:2000],
        github=paper.github_repo or "none",
        org=paper.organization or "unknown",
    )

    try:
        response = llm_call(prompt)
    except Exception as e:
        print(f"  ⚠️  LLM error for paper {paper.id}: {e}")
        return None

    parsed = _parse_json_response(response)
    if not parsed:
        return None

    # Clamp and validate
    try:
        score = float(parsed.get("agent_relevance_score", 0.0))
        score = max(0.0, min(1.0, score))
    except (TypeError, ValueError):
        score = 0.0

    is_ai_ml = bool(parsed.get("is_ai_ml", True))

    return {
        "is_ai_ml": is_ai_ml,
        "technique_summary": str(parsed.get("technique_summary", ""))[:500],
        "adoption_path": str(parsed.get("adoption_path", ""))[:1000],
        "agent_relevance_score": score if is_ai_ml else 0.0,
        "application_domain": str(parsed.get("application_domain", "other"))[:50],
    }


def enrich_unanalyzed(db: Database, llm_call, limit: int = 50, verbose: bool = True,
                       delete_non_ai: bool = True) -> dict:
    """Enrich papers; returns {'enriched': N, 'deleted_non_ai': N}."""
    with db._conn() as conn:
        rows = conn.execute(
            """SELECT * FROM papers
               WHERE (agent_relevance_score IS NULL OR agent_relevance_score = 0)
               AND (abstract IS NOT NULL OR summary IS NOT NULL)
               ORDER BY hf_upvotes DESC, published_date DESC
               LIMIT ?""",
            (limit,)
        ).fetchall()

    papers = [db._row_to_paper(row) for row in rows]
    enriched = 0
    deleted = 0

    for paper in papers:
        if verbose:
            print(f"  📊 [{paper.hf_upvotes:4d}★] {paper.title[:60]}...")

        result = enrich_paper(paper, llm_call)
        if not result:
            continue

        if not result["is_ai_ml"] and delete_non_ai:
            with db._conn() as conn:
                conn.execute("DELETE FROM papers WHERE id = ?", (paper.id,))
                conn.commit()
            deleted += 1
            if verbose:
                print(f"     ❌ NOT AI/ML - deleted")
            continue

        db.update_paper_enhanced(
            paper.id,
            technique_summary=result["technique_summary"],
            adoption_path=result["adoption_path"],
            agent_relevance_score=result["agent_relevance_score"],
            application_domain=result["application_domain"],
        )
        enriched += 1

        if verbose:
            print(f"     → {result['application_domain']} (relevance: {result['agent_relevance_score']:.2f})")

    return {"enriched": enriched, "deleted_non_ai": deleted}
