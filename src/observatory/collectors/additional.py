"""Additional data collectors for HuggingFace, Reddit, Substack."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import feedparser
import httpx


@dataclass
class CollectedItem:
    """Generic collected item from any source."""
    external_id: str
    title: str
    authors: Optional[str]
    abstract: str
    url: str
    published_date: Optional[datetime]
    source_type: str
    source_name: str


class BaseCollector(ABC):
    """Abstract base for data collectors."""

    def __init__(self, rate_limit_seconds: float = 3.0):
        self.rate_limit = rate_limit_seconds
        self._last_request = 0.0

    def _rate_limit(self) -> None:
        """Apply rate limiting."""
        elapsed = time.time() - self._last_request
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self._last_request = time.time()

    @abstractmethod
    def collect(self, keywords: list[str], limit: int = 50) -> list[CollectedItem]:
        """Collect items matching keywords."""
        pass


class HackerNewsCollector(BaseCollector):
    """Collects AI-related posts from Hacker News."""

    def collect(self, keywords: list[str], limit: int = 50) -> list[CollectedItem]:
        results = []

        try:
            self._rate_limit()
            response = httpx.get("https://hacker-news.firebaseio.com/v0/topstories.json", timeout=30)
            story_ids = response.json()[:100]

            for story_id in story_ids[:limit]:
                self._rate_limit()
                story_resp = httpx.get(f"https://hacker-news.firebaseio.com/v0/item/{story_id}.json", timeout=30)
                story = story_resp.json()

                if not story or not story.get("text"):
                    continue

                text = (story.get("title", "") + " " + story.get("text", "")).lower()
                if any(kw.lower() in text for kw in keywords):
                    results.append(CollectedItem(
                        external_id=str(story_id),
                        title=story.get("title", "Untitled"),
                        authors=story.get("by", "Unknown"),
                        abstract=story.get("text", "")[:500],
                        url=story.get("url", f"https://news.ycombinator.com/item?id={story_id}"),
                        published_date=datetime.fromtimestamp(story["time"]) if story.get("time") else None,
                        source_type="hackernews",
                        source_name="top"
                    ))
        except Exception as e:
            print(f"HackerNews collection error: {e}")

        return results


class HuggingFaceCollector(BaseCollector):
    """Collects papers from HuggingFace."""

    def collect(self, keywords: list[str], limit: int = 30) -> list[CollectedItem]:
        results = []

        try:
            # Search papers API
            query = "+".join(keywords[:2])
            url = f"https://huggingface.co/api/papers?search={query}&sort=trending&direction=-1"

            self._rate_limit()
            response = httpx.get(url, timeout=30, headers={"Accept": "application/json"})

            if response.status_code == 200:
                data = response.json()
                papers = data.get("items", []) if isinstance(data, dict) else data[:limit]
                if not papers:
                    papers = data if isinstance(data, list) else []

                for paper in papers[:limit]:
                    # Handle authors - can be list of strings or dicts
                    authors_val = paper.get("authors", [])
                    if isinstance(authors_val, list):
                        author_strs = []
                        for a in authors_val:
                            if isinstance(a, str):
                                author_strs.append(a)
                            elif isinstance(a, dict):
                                author_strs.append(a.get("name", a.get("author", "Unknown")))
                        authors = ", ".join(author_strs) if author_strs else "Unknown"
                    else:
                        authors = str(authors_val) if authors_val else "Unknown"

                    results.append(CollectedItem(
                        external_id=paper.get("id", "") or paper.get("paper_id", ""),
                        title=paper.get("title", "Untitled"),
                        authors=authors,
                        abstract=paper.get("abstract", ""),
                        url=paper.get("url", f"https://huggingface.co/papers/{paper.get('id', '')}"),
                        published_date=datetime.fromisoformat(paper.get("published", "").replace("Z", "+00:00")) if paper.get("published") else None,
                        source_type="huggingface",
                        source_name="papers"
                    ))
        except Exception as e:
            print(f"HuggingFace collection error: {e}")

        # Fallback: scrape paper list page
        if not results:
            try:
                self._rate_limit()
                response = httpx.get("https://huggingface.co/papers", timeout=30)
                # Simple keyword matching in HTML would go here
            except Exception:
                pass

        return results


class RedditCollector(BaseCollector):
    """Collects posts from Reddit."""

    SUBREDDITS = ["MachineLearning", "LocalLLaMA", "ArtificialInteligence", "LLMDevs"]

    def collect(self, keywords: list[str], limit: int = 30) -> list[CollectedItem]:
        results = []

        # Note: Reddit API requires authentication for higher rates
        # Using public endpoint with limited queries
        for subreddit in self.SUBREDDITS[:1]:  # Limit to 1 to avoid rate limits
            try:
                url = f"https://www.reddit.com/r/{subreddit}/hot.json?limit={limit}"
                self._rate_limit()
                response = httpx.get(url, timeout=30, headers={"User-Agent": "AI-Research-Observatory/1.0"})

                if response.status_code == 200:
                    data = response.json()
                    posts = data.get("data", {}).get("children", [])

                    for post in posts:
                        post_data = post.get("data", {})
                        title = post_data.get("title", "").lower()
                        selftext = post_data.get("selftext", "").lower()

                        if any(kw.lower() in title or kw.lower() in selftext for kw in keywords):
                            # Get preview if available
                            preview = ""
                            if post_data.get("preview"):
                                preview_data = post_data["preview"].get("images", [])
                                if preview_data:
                                    preview = preview_data[0].get("source", {}).get("url", "")[:500]

                            results.append(CollectedItem(
                                external_id=post_data.get("id", ""),
                                title=post_data.get("title", "Untitled"),
                                authors=post_data.get("author", "Unknown"),
                                abstract=preview or post_data.get("selftext", "")[:500],
                                url=f"https://reddit.com{post_data.get('permalink', '')}",
                                published_date=datetime.fromtimestamp(post_data.get("created_utc", 0)) if post_data.get("created_utc") else None,
                                source_type="reddit",
                                source_name=subreddit
                            ))
            except Exception as e:
                print(f"Reddit r/{subreddit} collection error: {e}")

        return results


class SubstackCollector(BaseCollector):
    """Collects posts from Substack newsletters."""

    # Major AI/tech substacks
    FEEDS = {
        "the-diff": "https://the-diff.ai/feed",
        "bakzt": "https://bakztfuture.substack.com/feed",
        "zvi": "https://thezvi.substack.com/feed",
        "gradient": "https://gradient.pub/feed",
        "anthropic": "https://www.anthropic.com/feed",
        "late雒": "https://newsletter.posthog.com/feed",
    }

    def collect(self, keywords: list[str], limit: int = 30) -> list[CollectedItem]:
        results = []

        for name, feed_url in self.FEEDS.items():
            try:
                self._rate_limit()
                feed = feedparser.parse(feed_url)

                for entry in feed.entries[:limit]:
                    content = (entry.get("title", "") + " " + entry.get("description", "")).lower()
                    if any(kw.lower() in content for kw in keywords):
                        results.append(CollectedItem(
                            external_id=entry.get("id", entry.link),
                            title=entry.title,
                            authors=feed.feed.get("title", "Unknown"),
                            abstract=entry.get("description", "")[:500],
                            url=entry.link,
                            published_date=self._parse_date(entry.get("published", "")),
                            source_type="substack",
                            source_name=name
                        ))
            except Exception as e:
                print(f"Substack {name} collection error: {e}")

        return results

    def _parse_date(self, date_str: str) -> Optional[datetime]:
        """Parse various date formats."""
        if not date_str:
            return None
        try:
            from email.utils import parsedate_to_datetime
            return parsedate_to_datetime(date_str)
        except Exception:
            try:
                return datetime.fromisoformat(date_str.replace("Z", "+00:00"))
            except Exception:
                return None
