"""Recommend & pull new local models from the Ollama registry."""
from __future__ import annotations

import re
import shutil
import subprocess
from typing import Optional

import httpx

from observatory.storage.database import Database, AuditLog
from observatory.analyzers.model_extractor import extract_from_paper
from observatory.agents.model_router import add_candidate


OLLAMA_API = "http://localhost:11434"
OLLAMA_LIBRARY = "https://ollama.com/library"
MIN_FREE_DISK_GB = 20


def _installed_models() -> list[str]:
    try:
        r = httpx.get(f"{OLLAMA_API}/api/tags", timeout=5.0)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


_PARAM_SUFFIX_RE = re.compile(r"-(\d+(?:\.\d+)?b|instruct|chat|base|coder|fast)$", re.I)


def _candidate_names(name: str) -> list[str]:
    """Generate progressively stripped name variants."""
    if not name:
        return []
    base = name.split(":")[0].lower().strip()
    out = [base]
    cur = base
    # Strip trailing -<param-size> / -instruct / -chat tokens iteratively
    while True:
        m = _PARAM_SUFFIX_RE.search(cur)
        if not m:
            break
        cur = cur[:m.start()]
        if cur and cur not in out:
            out.append(cur)
    return out


def _ollama_library_has(name: str) -> Optional[str]:
    """Returns the matched library base name if found, None otherwise."""
    for candidate in _candidate_names(name):
        try:
            # Ollama library doesn't support HEAD; use GET (cheap, small page)
            r = httpx.get(f"{OLLAMA_LIBRARY}/{candidate}",
                          timeout=5.0, follow_redirects=True)
            if r.status_code == 200:
                return candidate
        except Exception:
            continue
    return None


def _free_disk_gb() -> float:
    total, used, free = shutil.disk_usage("/")
    return free / (1024 ** 3)


def discover_from_recent_papers(db: Database, llm_call, limit: int = 20,
                                  min_relevance: float = 0.7,
                                  verbose: bool = True) -> int:
    """Scan high-relevance papers; create audit_log rows for model recommendations."""
    papers = db.get_papers(limit=limit * 3, order_by="agent_relevance_score")
    papers = [p for p in papers if p.agent_relevance_score >= min_relevance][:limit]

    installed = set(_installed_models())
    proposals = 0

    for paper in papers:
        # Skip if we've already proposed something for this paper
        with db._conn() as conn:
            row = conn.execute(
                "SELECT 1 FROM audit_log WHERE change_type='model_recommendation' AND trigger_paper_id=?",
                (paper.id,)
            ).fetchone()
        if row:
            continue

        extracted = extract_from_paper(paper.title or "", paper.abstract or paper.summary or "", llm_call)
        if not extracted:
            continue

        tag = extracted.get("ollama_tag_guess") or extracted["name"].lower()
        if tag in installed:
            if verbose:
                print(f"  ✓ already installed: {tag} (from {paper.title[:50]})")
            continue

        matched_base = _ollama_library_has(tag)
        if not matched_base:
            if verbose:
                print(f"  ✗ not on Ollama: {tag} (from {paper.title[:50]})")
            continue
        # Use the matched library base name as the actual pull tag
        pull_tag = matched_base if matched_base == tag else f"{matched_base}:latest"

        # Stage a recommendation
        entry = AuditLog(
            change_type="model_recommendation",
            new_value=pull_tag,
            trigger_paper_id=paper.id,
            llm_rationale=extracted["claimed_strength"],
            confidence=extracted["confidence"],
            status="pending",
        )
        db.add_audit_entry(entry)
        proposals += 1
        if verbose:
            print(f"  ⭐ proposed pull: {pull_tag} — {extracted['claimed_strength']}")

    return proposals


def pull_model(db: Database, audit_id: int, verbose: bool = True) -> bool:
    """Approve a pending recommendation and run `ollama pull`."""
    with db._conn() as conn:
        row = conn.execute(
            "SELECT * FROM audit_log WHERE id = ? AND change_type='model_recommendation'",
            (audit_id,)
        ).fetchone()
    if not row:
        if verbose:
            print(f"No model recommendation with id={audit_id}")
        return False

    tag = row["new_value"]

    free_gb = _free_disk_gb()
    if free_gb < MIN_FREE_DISK_GB:
        if verbose:
            print(f"⚠️  Free disk {free_gb:.1f}GB < {MIN_FREE_DISK_GB}GB threshold. Run `models prune` first.")
        return False

    if verbose:
        print(f"📥 Pulling {tag}... (this may take a while)")
    try:
        proc = subprocess.run(
            ["ollama", "pull", tag],
            capture_output=True, text=True, timeout=1800,
        )
    except subprocess.TimeoutExpired:
        db.update_audit_status(audit_id, "rejected", "timeout")
        return False

    if proc.returncode != 0:
        if verbose:
            print(f"❌ pull failed: {proc.stderr[:300]}")
        db.update_audit_status(audit_id, "rejected", proc.stderr[:300])
        return False

    db.update_audit_status(audit_id, "approved", "pulled")
    add_candidate(tag)
    if verbose:
        print(f"✅ Pulled {tag} and added to routing candidates")
    return True


def list_pending(db: Database) -> list[dict]:
    with db._conn() as conn:
        rows = conn.execute(
            """SELECT a.id, a.new_value AS model_tag, a.llm_rationale, a.confidence,
                      a.trigger_paper_id, p.title AS paper_title
               FROM audit_log a
               LEFT JOIN papers p ON a.trigger_paper_id = p.id
               WHERE a.change_type='model_recommendation' AND a.status='pending'
               ORDER BY a.confidence DESC, a.created_at DESC"""
        ).fetchall()
    return [dict(r) for r in rows]


def least_used_installed(db: Database) -> list[dict]:
    """List installed models ordered by least benchmark usage."""
    installed = _installed_models()
    with db._conn() as conn:
        usage = {r["model"]: r["uses"] for r in conn.execute(
            "SELECT model, COUNT(*) AS uses FROM benchmark_results GROUP BY model"
        ).fetchall()}
    rows = []
    for m in installed:
        rows.append({"model": m, "uses": usage.get(m, 0)})
    rows.sort(key=lambda x: x["uses"])
    return rows
