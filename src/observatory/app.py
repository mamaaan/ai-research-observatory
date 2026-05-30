"""Streamlit dashboard - local knowledge base for agent self-improvement."""
from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from observatory.storage.database import Database, Paper, load_config


def get_db() -> Database:
    config = load_config()
    db_path = os.path.expanduser(config.storage.database_path)
    return Database(str(db_path))


st.set_page_config(
    page_title="AI Knowledge Base",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


DOMAIN_ICONS = {
    "agents": "🤖", "llm-training": "🎓", "code-gen": "⌨️",
    "tool-use": "🔧", "evaluation": "📊", "rag": "📚",
    "reasoning": "🧮", "multimodal": "🎨", "robotics": "🦾",
    "theory": "📐", "other": "📄"
}


def main():
    st.title("🧠 AI Knowledge Base")
    st.markdown("*Trending AI/ML papers, curated for agent self-improvement*")

    db = get_db()

    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["🔥 Trending", "🎯 Adopt", "💡 By Domain", "⭐ Queue", "🚀 Improvement", "⚙️ Settings"]
    )

    if page == "🔥 Trending":
        trending_page(db)
    elif page == "🎯 Adopt":
        adopt_page(db)
    elif page == "💡 By Domain":
        domain_page(db)
    elif page == "⭐ Queue":
        queue_page(db)
    elif page == "🚀 Improvement":
        improvement_page(db)
    elif page == "⚙️ Settings":
        settings_page(db)


def _render_paper_card(paper: Paper, db: Database, idx: int = 0):
    """Render a single paper card with rating + adoption info."""
    icon = DOMAIN_ICONS.get(paper.application_domain or "other", "📄")
    code_badge = " 🐙" if paper.github_repo else ""
    title = paper.generated_title or paper.title

    header = f"{icon} **{title[:80]}**{code_badge}"
    if paper.hf_upvotes:
        header = f"[{paper.hf_upvotes}★] " + header

    with st.expander(header):
        col1, col2 = st.columns([3, 1])

        with col1:
            # Metadata row
            meta = []
            if paper.organization:
                meta.append(f"🏢 **{paper.organization}**")
            if paper.application_domain:
                meta.append(f"🏷️ {paper.application_domain}")
            if paper.agent_relevance_score:
                stars = "🟢" * int(paper.agent_relevance_score * 5)
                meta.append(f"🎯 Agent relevance: {stars} ({paper.agent_relevance_score:.0%})")
            if meta:
                st.markdown(" | ".join(meta))

            # Technique summary (LLM-generated, agent-focused)
            if paper.technique_summary:
                st.markdown("**🔬 Technique:**")
                st.markdown(paper.technique_summary)

            # Adoption path
            if paper.adoption_path:
                st.markdown("**🛠️ How to adopt:**")
                st.markdown(paper.adoption_path)

            # Original abstract (collapsed if long)
            if paper.abstract or paper.summary:
                with st.expander("Abstract"):
                    st.markdown(paper.abstract or paper.summary)

            # Links
            links = []
            if paper.url:
                links.append(f"[📄 Paper]({paper.url})")
            if paper.github_repo:
                links.append(f"[🐙 Code]({paper.github_repo})")
            if paper.project_page:
                links.append(f"[🌐 Project]({paper.project_page})")
            if links:
                st.markdown(" • ".join(links))

        with col2:
            st.markdown("**Status:**")
            current_status = paper.status or "new"
            new_status = st.selectbox(
                "Status",
                ["new", "read", "learning", "implementing", "tracking", "ignored"],
                index=["new", "read", "learning", "implementing", "tracking", "ignored"].index(current_status),
                key=f"status_{paper.id}_{idx}",
                label_visibility="collapsed"
            )
            if new_status != current_status:
                if st.button("Update", key=f"upd_{paper.id}_{idx}"):
                    with db._conn() as conn:
                        conn.execute(
                            "UPDATE papers SET status = ? WHERE id = ?",
                            (new_status, paper.id)
                        )
                        conn.commit()
                    st.rerun()

            st.markdown("**Rate:**")
            rating = st.selectbox(
                "Rating",
                [0, 1, 2, 3, 4, 5],
                index=int(paper.rating) if paper.rating else 0,
                key=f"rate_{paper.id}_{idx}",
                label_visibility="collapsed"
            )
            if rating > 0 and rating != paper.rating:
                if st.button(f"Save {rating}⭐", key=f"saverate_{paper.id}_{idx}"):
                    db.update_paper_rating(paper.id, rating)
                    st.rerun()


def trending_page(db: Database):
    """Most upvoted papers from HuggingFace community."""
    st.header("🔥 Trending on HuggingFace")
    st.markdown("Sorted by community upvotes - what the AI community is paying attention to right now")

    col1, col2 = st.columns([1, 3])
    with col1:
        only_code = st.checkbox("Only with code 🐙", value=True)
    with col2:
        days = st.slider("Days back", 1, 90, 30)

    papers = db.get_papers(limit=200, order_by="hf_upvotes")

    cutoff = datetime.now() - timedelta(days=days)

    def _in_range(p):
        if not p.published_date:
            return True
        d = p.published_date
        if d.tzinfo is not None:
            d = d.replace(tzinfo=None)
        return d >= cutoff

    papers = [p for p in papers if _in_range(p)]
    if only_code:
        papers = [p for p in papers if p.github_repo]

    st.metric("Papers shown", len(papers))

    for i, p in enumerate(papers[:40]):
        _render_paper_card(p, db, idx=i)


def adopt_page(db: Database):
    """Papers ranked by agent_relevance_score - what your local agent should adopt next."""
    st.header("🎯 Adopt Next")
    st.markdown("Techniques most relevant for a local coding agent to self-improve. Sorted by agent-relevance score.")

    col1, col2 = st.columns(2)
    with col1:
        min_relevance = st.slider("Min relevance", 0.0, 1.0, 0.5, 0.05)
    with col2:
        only_code = st.checkbox("Only with code 🐙", value=True, key="adopt_code")

    papers = db.get_papers(limit=300, order_by="agent_relevance_score")
    papers = [p for p in papers if p.agent_relevance_score >= min_relevance]
    if only_code:
        papers = [p for p in papers if p.github_repo]

    # Exclude already implemented/ignored
    papers = [p for p in papers if p.status not in ("implementing", "ignored")]

    st.metric("Adoption candidates", len(papers))

    for i, p in enumerate(papers[:30]):
        _render_paper_card(p, db, idx=i)


def domain_page(db: Database):
    """Papers grouped by application domain."""
    st.header("💡 By Domain")
    st.markdown("Browse techniques grouped by what they help with")

    papers = db.get_papers(limit=500, order_by="agent_relevance_score")

    # Group by domain
    by_domain: dict[str, list[Paper]] = {}
    for p in papers:
        d = p.application_domain or "other"
        by_domain.setdefault(d, []).append(p)

    # Sort domains by total relevance
    sorted_domains = sorted(
        by_domain.items(),
        key=lambda kv: -sum(p.agent_relevance_score for p in kv[1])
    )

    for domain, domain_papers in sorted_domains:
        icon = DOMAIN_ICONS.get(domain, "📄")
        with st.expander(f"{icon} **{domain}** ({len(domain_papers)} papers)", expanded=False):
            for i, p in enumerate(domain_papers[:15]):
                _render_paper_card(p, db, idx=f"{domain}_{i}")


def queue_page(db: Database):
    """Papers user has rated or marked for learning/implementing."""
    st.header("⭐ Your Queue")
    st.markdown("Papers you've engaged with")

    papers = db.get_papers(limit=500)
    queued = [p for p in papers if p.rating > 0 or p.status in ("learning", "implementing", "tracking")]

    if not queued:
        st.info("Nothing in your queue yet. Rate papers from Trending or Adopt to add them here.")
        return

    # Group by status
    groups = {"learning": [], "implementing": [], "tracking": [], "rated": []}
    for p in queued:
        if p.status in groups:
            groups[p.status].append(p)
        else:
            groups["rated"].append(p)

    for status, items in groups.items():
        if not items:
            continue
        st.subheader(f"{status.title()} ({len(items)})")
        for i, p in enumerate(items):
            _render_paper_card(p, db, idx=f"q_{status}_{i}")


def improvement_page(db: Database):
    """Show benchmark score trend, accepted/rejected versions, model heatmap."""
    import pandas as pd

    st.header("🚀 Improvement")
    st.markdown("Self-improvement loop progress")

    # Run history
    runs = db.get_recent_runs(limit=100)
    if not runs:
        st.info(
            "No improvement runs yet. From terminal:\n"
            "```bash\n"
            "research-observatory bench       # baseline\n"
            "research-observatory improve --max-cycles 3\n"
            "```"
        )
        return

    df = pd.DataFrame(runs)
    df = df[df["benchmark_score_after"].notna()]

    # Score trend
    if not df.empty:
        st.subheader("📈 Benchmark score over time")
        chart_df = df[["started_at", "benchmark_score_after", "accepted"]].copy()
        chart_df["started_at"] = pd.to_datetime(chart_df["started_at"])
        chart_df = chart_df.sort_values("started_at")
        st.line_chart(chart_df.set_index("started_at")["benchmark_score_after"])

    # Stats
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total runs", len(df))
    col2.metric("Accepted edits", int(df["accepted"].sum()) if not df.empty else 0)
    col3.metric("Claude escalations", int(df["escalated_to_claude"].sum()) if not df.empty else 0)
    latest = float(df["benchmark_score_after"].iloc[-1]) if not df.empty else 0.0
    col4.metric("Latest score", f"{latest:.3f}")

    # Skill versions table
    with db._conn() as conn:
        sv_rows = conn.execute(
            """SELECT artifact_kind, artifact_name, version_hash, benchmark_score,
                      accepted, escalated_to_claude, created_at
               FROM skill_versions ORDER BY created_at DESC LIMIT 30"""
        ).fetchall()
    if sv_rows:
        st.subheader("🧪 Recent edit versions")
        sv_df = pd.DataFrame([dict(r) for r in sv_rows])
        st.dataframe(sv_df, use_container_width=True)

    # Per-model performance heatmap
    stats = db.get_model_stats()
    if stats:
        st.subheader("🤖 Model performance per task type")
        m_df = pd.DataFrame(stats)
        # Success-rate pivot
        sr_pivot = m_df.pivot_table(index="task_type", columns="model",
                                     values="success_rate", aggfunc="mean")
        st.markdown("**Success rate (1.0 = always passes)**")
        st.dataframe(sr_pivot, use_container_width=True)
        lat_pivot = m_df.pivot_table(index="task_type", columns="model",
                                      values="avg_latency_ms", aggfunc="mean")
        st.markdown("**Avg latency (ms, lower is better)**")
        st.dataframe(lat_pivot, use_container_width=True)

    # Pending model recommendations
    with db._conn() as conn:
        pending = conn.execute(
            """SELECT a.id, a.new_value AS model_tag, a.llm_rationale, a.confidence,
                      p.title AS paper_title
               FROM audit_log a
               LEFT JOIN papers p ON a.trigger_paper_id = p.id
               WHERE a.change_type='model_recommendation' AND a.status='pending'
               ORDER BY a.confidence DESC"""
        ).fetchall()
    if pending:
        st.subheader("📥 Pending model pull recommendations")
        for r in pending:
            with st.container():
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(
                        f"**`{r['model_tag']}`** ({float(r['confidence'] or 0):.0%}) "
                        f"— {r['llm_rationale']}"
                    )
                    if r["paper_title"]:
                        st.caption(f"From: {r['paper_title'][:100]}")
                with col2:
                    st.code(f"research-observatory models pull {r['id']}", language="bash")
                st.markdown("---")


def settings_page(db: Database):
    st.header("⚙️ Settings")

    config = load_config()
    papers = db.get_papers(limit=1000)

    st.subheader("📊 Database stats")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total papers", len(papers))
    col2.metric("With code", sum(1 for p in papers if p.github_repo))
    col3.metric("Enriched", sum(1 for p in papers if p.agent_relevance_score > 0))
    col4.metric("Rated", sum(1 for p in papers if p.rating > 0))

    st.subheader("🔄 Scan & Enrich")
    st.markdown("""
    Run from terminal in `~/ai-research-observatory`:
    ```bash
    # Fetch latest trending papers from HuggingFace
    .venv/bin/python -m observatory.collectors.hf_scan

    # Enrich unanalyzed papers (LLM analysis)
    .venv/bin/python -c "from observatory.cli import enrich; enrich()"
    ```
    """)

    st.subheader("📡 Active sources")
    with db._conn() as conn:
        rows = conn.execute("SELECT name, source_type, url FROM sources").fetchall()
        for r in rows:
            st.markdown(f"- **{r['name']}** ({r['source_type']}) — `{r['url']}`")


if __name__ == "__main__":
    main()
