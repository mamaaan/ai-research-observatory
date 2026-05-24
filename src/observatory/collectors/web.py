"""Web scraping and Google search collectors."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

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


class GoogleSearchCollector:
    """Collects results via Google Search (Serper API or scraping)."""

    # Key AI news sites to scrape directly when API not available
    DIRECT_SCRAPE_URLS = {
        "techcrunch-ai": ("https://techcrunch.com/tag/ai/", "TechCrunch AI"),
        "venturebeat-ai": ("https://venturebeat.com/ai/", "VentureBeat AI"),
        "wired-ai": ("https://www.wired.com/tag/artificial-intelligence/", "Wired AI"),
        "business-insider-ai": ("https://businessinsider.com/category/ai", "Business Insider AI"),
        "bloomberg-ai": ("https://www.bloomberg.com/technology", "Bloomberg Tech"),
    }

    def __init__(self, rate_limit_seconds: float = 5.0):
        self.rate_limit = rate_limit_seconds
        self._last_request = 0.0
        # Try to use Serper API if key available
        self.serper_api_key = None  # Set via env SERPER_API_KEY

    def _rate_limit(self) -> None:
        elapsed = time.time() - self._last_request
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self._last_request = time.time()

    def collect(self, keywords: list[str], limit: int = 20) -> list[CollectedItem]:
        results = []

        # Try Serper API first
        if self.serper_api_key:
            results.extend(self._serper_search(keywords, limit))

        # Fall back to direct scraping
        results.extend(self._direct_scrape(keywords, limit))

        return results[:limit]

    def _serper_search(self, keywords: list[str], limit: int) -> list[CollectedItem]:
        """Search via Serper API."""
        results = []
        query = " ".join(keywords[:3])

        try:
            self._rate_limit()
            response = httpx.post(
                "https://google.serper.dev/search",
                headers={"X-API-KEY": self.serper_api_key, "Content-Type": "application/json"},
                json={"q": query, "num": limit},
                timeout=30
            )

            if response.status_code == 200:
                data = response.json()
                for item in data.get("organic", [])[:limit]:
                    results.append(CollectedItem(
                        external_id=item.get("link", ""),
                        title=item.get("title", ""),
                        authors=item.get("source", ""),
                        abstract=item.get("snippet", ""),
                        url=item.get("link", ""),
                        published_date=None,
                        source_type="google",
                        source_name="serper"
                    ))
        except Exception as e:
            print(f"Serper API error: {e}")

        return results

    def _direct_scrape(self, keywords: list[str], limit: int) -> list[CollectedItem]:
        """Directly scrape AI news sites."""
        results = []

        for source_key, (url, name) in self.DIRECT_SCRAPE_URLS.items():
            try:
                self._rate_limit()
                response = httpx.get(url, timeout=30, headers={
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
                })

                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, "html.parser")

                    # Find article links and titles
                    articles = soup.find_all(["article", "div", "li"], class_=re.compile(r"post|article|card|item", re.I))

                    for article in articles[:5]:
                        title_elem = article.find(["h2", "h3", "a"]) or article
                        title = title_elem.get_text(strip=True) if title_elem else ""

                        link_elem = article.find("a", href=True)
                        link = link_elem.get("href", "") if link_elem else ""
                        if link and not link.startswith("http"):
                            link = url + link

                        # Skip if no title or not matching keywords
                        if not title or len(title) < 10:
                            continue

                        title_lower = title.lower()
                        if not any(kw.lower() in title_lower for kw in keywords):
                            continue

                        results.append(CollectedItem(
                            external_id=link,
                            title=title[:200],
                            authors=name,
                            abstract="",
                            url=link,
                            published_date=None,
                            source_type="web",
                            source_name=source_key
                        ))

            except Exception as e:
                print(f"Scrape error for {name}: {e}")

        return results


class AINewsletterCollector:
    """Collects from AI newsletters and website RSS feeds."""

    # Comprehensive RSS feeds for AI/LLM research
    RSS_FEEDS = {
        # AI Labs
        "anthropic": "https://www.anthropic.com/feed",
        "openai": "https://openai.com/blog/rss.xml",
        "deepmind": "https://deepmind.google/rss/",

        # News & Blogs
        "lastweekinai": "https://lastweekinai.subsurface.io/feed",
        "batchdrake": "https://www.batchdrake.com/feed",
        "interconnects": "https://interconnects.ai/feed",
        "AI_horizons": "https://www.aihorizons.substack.com/feed",

        # Newsletter aggregators
        "importai": "https://importai.substack.com/feed",
        "theAI": "https://theai.substack.com/feed",
        "matt_understanding": "https://matt-arity.ai/feed",
    }

    def __init__(self, rate_limit_seconds: float = 3.0):
        self.rate_limit = rate_limit_seconds
        self._last_request = 0.0

    def _rate_limit(self) -> None:
        elapsed = time.time() - self._last_request
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self._last_request = time.time()

    def collect(self, keywords: list[str], limit: int = 30) -> list[CollectedItem]:
        import feedparser

        results = []

        for name, feed_url in self.RSS_FEEDS.items():
            try:
                self._rate_limit()
                feed = feedparser.parse(feed_url)

                for entry in feed.entries[:limit]:
                    content = (entry.get("title", "") + " " + entry.get("description", "")).lower()

                    if any(kw.lower() in content for kw in keywords):
                        results.append(CollectedItem(
                            external_id=entry.get("id", entry.link),
                            title=entry.title or "Untitled",
                            authors=feed.feed.get("title", name),
                            abstract=entry.get("description", "")[:500] if entry.get("description") else "",
                            url=entry.link,
                            published_date=self._parse_date(entry.get("published", "")),
                            source_type="rss",
                            source_name=name
                        ))

            except Exception as e:
                print(f"RSS error for {name}: {e}")

        return results[:limit]

    def _parse_date(self, date_str: str) -> Optional[datetime]:
        if not date_str:
            return None
        try:
            from email.utils import parsedate_to_datetime
            return parsedate_to_datetime(date_str)
        except Exception:
            return None


class TwitterCollector:
    """Collects trending AI tweets/threads."""

    # Use Nitter instances instead of Twitter API
    NITTER_INSTANCES = [
        "nitter.net",
        "nitter.poast.org",
        "nitter.moomoo.io",
    ]

    # Key AI accounts to watch
    ACCOUNTS = [
        " AnthropicAI",
        " sama",
        " gle winters",
        " goodfellow_ian",
        " yannickdln",
        " _jhuang",
        " swyx",
        " mraryan",
    ]

    def __init__(self, rate_limit_seconds: float = 5.0):
        self.rate_limit = rate_limit_seconds
        self._last_request = 0.0

    def _rate_limit(self) -> None:
        elapsed = time.time() - self._last_request
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)
        self._last_request = time.time()

    def collect(self, keywords: list[str], limit: int = 20) -> list[CollectedItem]:
        results = []

        # Note: Without Twitter API, this is limited
        # For production, use Twitter API v2 or Nitter with authentication
        print("Twitter collector: Requires API key for production use")

        return results


def get_collector(source_type: str, rate_limit: float = 3.0):
    """Get additional collector by type."""
    collectors = {
        "google": lambda rt: GoogleSearchCollector(rt),
        "web": lambda rt: GoogleSearchCollector(rt),  # alias
        "newsletter": lambda rt: AINewsletterCollector(rt),
        "rss": lambda rt: AINewsletterCollector(rt),  # alias
        "twitter": lambda rt: TwitterCollector(rt),
    }
    collector_fn = collectors.get(source_type)
    return collector_fn(rate_limit) if collector_fn else None
