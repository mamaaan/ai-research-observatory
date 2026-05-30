"""HuggingFace Papers collector - primary source for the knowledge base."""
from __future__ import annotations

import httpx
from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class HFPaper:
    """HuggingFace paper representation."""
    id: str
    title: str
    summary: str
    ai_summary: str
    arxiv_id: Optional[str] = None
    github_repo: Optional[str] = None
    project_page: Optional[str] = None
    upvotes: int = 0
    published_at: Optional[datetime] = None
    authors: list[str] = None
    organization: Optional[str] = None

    def __post_init__(self):
        if self.authors is None:
            self.authors = []


def fetch_trending_papers(limit: int = 50, offset: int = 0) -> list[HFPaper]:
    """Fetch trending papers from HuggingFace API."""
    url = "https://huggingface.co/api/papers"
    params = {"limit": limit, "skip": offset}

    response = httpx.get(url, params=params, timeout=30.0)
    response.raise_for_status()

    papers_data = response.json()
    papers = []

    for paper_data in papers_data:
        # Extract authors
        authors = []
        for author in paper_data.get("authors", []):
            if author.get("name"):
                authors.append(author["name"])

        # Parse published date
        pub_date = None
        if paper_data.get("publishedAt"):
            try:
                pub_date = datetime.fromisoformat(
                    paper_data["publishedAt"].replace("Z", "+00:00")
                )
            except (ValueError, OSError):
                pass

        # Extract arxiv ID from ID (e.g., "2605.21488" -> arxiv URL)
        paper_id = paper_data.get("id", "")
        arxiv_id = None
        if paper_id and paper_id.replace(".", "").isdigit():
            arxiv_id = paper_id

        paper = HFPaper(
            id=paper_id,
            title=paper_data.get("title", ""),
            summary=paper_data.get("summary", ""),
            ai_summary=paper_data.get("ai_summary", ""),
            arxiv_id=arxiv_id,
            github_repo=paper_data.get("githubRepo"),
            project_page=paper_data.get("projectPage"),
            upvotes=paper_data.get("upvotes", 0),
            published_at=pub_date,
            authors=authors,
            organization=paper_data.get("organization", {}).get("fullname") if paper_data.get("organization") else None
        )
        papers.append(paper)

    return papers


def fetch_daily_papers() -> list[HFPaper]:
    """Fetch daily papers (curated by HF)."""
    url = "https://huggingface.co/api/daily_papers"

    response = httpx.get(url, timeout=30.0)
    response.raise_for_status()

    papers_data = response.json()
    papers = []

    for item in papers_data:
        paper_data = item.get("paper", {})
        paper_id = paper_data.get("id", "")

        # Parse date
        pub_date = None
        if item.get("publishedAt"):
            try:
                pub_date = datetime.fromisoformat(
                    item["publishedAt"].replace("Z", "+00:00")
                )
            except (ValueError, OSError):
                pass

        paper = HFPaper(
            id=paper_id,
            title=paper_data.get("title", ""),
            summary=item.get("summary", ""),
            ai_summary="",
            arxiv_id=paper_id if paper_id and paper_id.replace(".", "").isdigit() else None,
            upvotes=0,
            published_at=pub_date,
        )
        papers.append(paper)

    return papers


if __name__ == "__main__":
    # Quick test
    papers = fetch_trending_papers(limit=5)
    for p in papers:
        print(f"  {p.upvotes}★ {p.title[:60]}...")
        print(f"     GitHub: {p.github_repo}")
        print()
