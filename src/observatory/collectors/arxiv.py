"""Data collectors for various sources."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import arxiv
import feedparser
import httpx
from bs4 import BeautifulSoup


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


class ArxivCollector(BaseCollector):
    """Collects papers from arXiv."""

    # Map our categories to arXiv categories
    CATEGORY_MAP = {
        "cs.AI": "cs.AI",
        "cs.LG": "cs.LG",
        "q-fin.PR": "q-fin.PR",
        "stat.ML": "stat.ML"
    }

    def collect(self, keywords: list[str], limit: int = 50) -> list[CollectedItem]:
        results = []
        search_query = " OR ".join(f"all:{kw}" for kw in keywords)

        try:
            client = arxiv.Client()
            search = arxiv.Search(
                query=search_query,
                max_results=limit,
                sort_by=arxiv.SortCriterion.SubmittedDate
            )

            for result in client.results(search):
                # Get primary category
                cats = result.categories if hasattr(result, 'categories') else []
                cat_name = cats[0] if cats else "unknown"

                results.append(CollectedItem(
                    external_id=result.entry_id.split("/")[-1],
                    title=result.title,
                    authors=", ".join(a.name for a in result.authors),
                    abstract=result.summary,
                    url=result.entry_id,
                    published_date=result.published,
                    source_type="arxiv",
                    source_name=cat_name
                ))
        except Exception as e:
            print(f"arXiv collection error: {e}")

        return results


class GithubCollector(BaseCollector):
    """Collects trending repos from GitHub."""

    def collect(self, keywords: list[str], limit: int = 30) -> list[CollectedItem]:
        results = []
        query = "+".join(keywords[:3])  # GitHub search limit
        url = f"https://api.github.com/search/repositories?q={query}+language:python&sort=stars&order=desc&per_page={limit}"

        try:
            self._rate_limit()
            response = httpx.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()

            for item in data.get("items", []):
                results.append(CollectedItem(
                    external_id=str(item["id"]),
                    title=item["name"],
                    authors=item["owner"]["login"],
                    abstract=item.get("description", ""),
                    url=item["html_url"],
                    published_date=datetime.fromisoformat(item["created_at"].replace("Z", "+00:00")),
                    source_type="github",
                    source_name="trending"
                ))
        except Exception as e:
            print(f"GitHub collection error: {e}")

        return results


class RSSCollector(BaseCollector):
    """Collects items from RSS feeds."""

    def collect(self, keywords: list[str], limit: int = 30) -> list[CollectedItem]:
        # This should be configured with actual feed URLs
        # For now, return empty list - will be configured via sources
        return []

    def collect_feed(self, feed_url: str, keywords: list[str], limit: int = 30) -> list[CollectedItem]:
        """Collect from a specific RSS feed."""
        results = []

        try:
            self._rate_limit()
            feed = feedparser.parse(feed_url)

            for entry in feed.entries[:limit]:
                text = (entry.get("title", "") + " " + entry.get("description", "")).lower()
                if any(kw.lower() in text for kw in keywords):
                    results.append(CollectedItem(
                        external_id=entry.get("id", entry.link),
                        title=entry.title,
                        authors=entry.get("author", "Unknown"),
                        abstract=entry.get("description", ""),
                        url=entry.link,
                        published_date=datetime(*entry.published_parsed[:6]) if entry.get("published_parsed") else None,
                        source_type="rss",
                        source_name=feed.feed.get("title", "RSS")
                    ))
        except Exception as e:
            print(f"RSS collection error from {feed_url}: {e}")

        return results


class HackerNewsCollector(BaseCollector):
    """Collects AI-related posts from Hacker News."""

    def collect(self, keywords: list[str], limit: int = 50) -> list[CollectedItem]:
        results = []

        try:
            # Get top stories
            self._rate_limit()
            response = httpx.get("https://hacker-news.firebaseio.com/v0/topstories.json", timeout=30)
            story_ids = response.json()[:100]  # Get top 100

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


def get_collector(source_type: str, rate_limit: float = 3.0) -> Optional[BaseCollector]:
    """Get appropriate collector for a source type."""
    from observatory.collectors.additional import (
        HuggingFaceCollector, RedditCollector, SubstackCollector
    )
    from observatory.collectors.web import get_collector as get_web_collector

    collectors = {
        "arxiv": ArxivCollector,
        "github": GithubCollector,
        "rss": RSSCollector,
        "hackernews": HackerNewsCollector,
        "huggingface": HuggingFaceCollector,
        "reddit": RedditCollector,
        "substack": SubstackCollector,
    }

    # Try local collectors first
    collector_class = collectors.get(source_type)
    if collector_class:
        return collector_class(rate_limit)

    # Try web collectors
    web_collector = get_web_collector(source_type, rate_limit)
    if web_collector:
        return web_collector

    return None
