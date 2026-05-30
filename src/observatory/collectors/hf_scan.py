"""HuggingFace Papers scan pipeline - primary knowledge ingestion."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..'))

from observatory.collectors.huggingface_papers import fetch_trending_papers, fetch_daily_papers, HFPaper
from observatory.storage.database import Database, Paper, load_config


HF_SOURCE_URL = "https://huggingface.co/papers"
HF_SOURCE_NAME = "HuggingFace Papers"
HF_SOURCE_TYPE = "huggingface"


def _hf_paper_url(paper: HFPaper) -> str:
    if paper.arxiv_id:
        return f"https://arxiv.org/abs/{paper.arxiv_id}"
    return f"https://huggingface.co/papers/{paper.id}"


def ingest_hf_papers(db: Database, papers: list[HFPaper], verbose: bool = True) -> tuple[int, int]:
    """Ingest HuggingFace papers into the database. Returns (new, skipped)."""
    source_id = db.add_or_update_source(
        url=HF_SOURCE_URL,
        name=HF_SOURCE_NAME,
        source_type=HF_SOURCE_TYPE,
        reason="Primary AI/ML knowledge source - community-curated trending papers with code"
    )

    new_count = 0
    skipped_count = 0

    for hf_paper in papers:
        url = _hf_paper_url(hf_paper)
        existing = db.get_paper_by_url(url)
        if existing:
            # Update upvote count if it changed
            if hf_paper.upvotes and hf_paper.upvotes != existing.hf_upvotes:
                with db._conn() as conn:
                    conn.execute(
                        "UPDATE papers SET hf_upvotes = ? WHERE id = ?",
                        (hf_paper.upvotes, existing.id)
                    )
                    conn.commit()
            skipped_count += 1
            continue

        pub_date = hf_paper.published_at
        if pub_date and pub_date.tzinfo is not None:
            pub_date = pub_date.replace(tzinfo=None)

        paper = Paper(
            external_id=hf_paper.id,
            title=hf_paper.title,
            authors=", ".join(hf_paper.authors[:5]) if hf_paper.authors else None,
            abstract=hf_paper.summary or hf_paper.ai_summary,
            url=url,
            source_id=source_id,
            published_date=pub_date,
            summary=hf_paper.ai_summary or hf_paper.summary,
            hf_upvotes=hf_paper.upvotes or 0,
            github_repo=hf_paper.github_repo,
            project_page=hf_paper.project_page,
            organization=hf_paper.organization,
            has_code=1 if hf_paper.github_repo else 0,
        )

        db.add_paper(paper)
        new_count += 1

        if verbose:
            code_badge = "🐙" if hf_paper.github_repo else "  "
            print(f"  {code_badge} [{hf_paper.upvotes:4d}★] {hf_paper.title[:60]}...")

    return new_count, skipped_count


def run_scan(verbose: bool = True) -> dict:
    """Fetch trending + daily papers from HuggingFace and store them."""
    config = load_config()
    db_path = os.path.expanduser(config.storage.database_path)
    db = Database(db_path)

    if verbose:
        print("🤗 Fetching HuggingFace trending papers...")

    trending = fetch_trending_papers(limit=50)
    daily = fetch_daily_papers()

    # Merge, deduplicate by ID
    seen_ids: set[str] = set()
    all_papers: list[HFPaper] = []
    for p in trending + daily:
        if p.id not in seen_ids and p.title:
            seen_ids.add(p.id)
            all_papers.append(p)

    if verbose:
        print(f"   Found {len(all_papers)} papers ({len(trending)} trending, {len(daily)} daily)")
        with_code = sum(1 for p in all_papers if p.github_repo)
        print(f"   {with_code} have GitHub repos\n")

    new, skipped = ingest_hf_papers(db, all_papers, verbose=verbose)

    if verbose:
        print(f"\n✅ Done: {new} new, {skipped} already in DB")

    return {"new": new, "skipped": skipped, "total": len(all_papers)}


if __name__ == "__main__":
    run_scan()
