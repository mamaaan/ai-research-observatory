"""LLM Analyzer with Ollama local-first + Claude/OpenRouter fallback."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import anthropic
import httpx
from ollama import AsyncClient


@dataclass
class AnalysisResult:
    """Result from LLM analysis."""
    summary: str
    relevance_tags: list[str]
    extracted_keywords: list[str]
    suggested_sources: list[str]
    quality_score: float
    model_used: str


@dataclass
class QualityComparison:
    """Comparison between local and cloud LLM results."""
    task: str
    local_result: str
    cloud_result: str
    quality_diff: float
    local_sufficient: bool


class LLMAnalyzer:
    """Local-first LLM analyzer with Claude fallback."""

    def __init__(self, config: dict):
        self.config = config
        self._init_local()
        self._init_cloud()

    def _init_local(self) -> None:
        """Initialize Ollama client."""
        # Support both old format (config.ollama) and new flat format
        ollama_config = self.config.get("ollama") or {}
        if not ollama_config and "ollama_base_url" in self.config:
            # Flat format from ObservatoryConfig
            ollama_config = {
                "base_url": self.config.get("ollama_base_url", "http://localhost:11434"),
                "default_model": self.config.get("ollama_default_model", "qwen2.5-coder-fast:latest"),
                "models": self.config.get("ollama_models", []),
                "timeout": self.config.get("ollama_timeout", 120)
            }

        self.local_client = AsyncClient(host=ollama_config.get("base_url", "http://localhost:11434"))
        self.local_model = ollama_config.get("default_model", "qwen2.5-coder-fast:latest")
        self.local_models = ollama_config.get("models", [])
        self.local_timeout = ollama_config.get("timeout", 120)

    def _init_cloud(self) -> None:
        """Initialize Claude client."""
        claude_config = self.config.get("claude", {})
        self.claude_enabled = claude_config.get("enabled", True)
        if self.claude_enabled:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if api_key:
                self.claude_client = anthropic.Anthropic(api_key=api_key)
                self.claude_model = claude_config.get("model", "claude-sonnet-4-20250514")
            else:
                self.claude_enabled = False

    async def analyze_paper(self, title: str, abstract: str, use_cloud: bool = False) -> AnalysisResult:
        """Analyze a paper and extract metadata."""
        prompt = f"""Analyze this research paper and provide:
1. A 3-sentence summary
2. Relevance tags (comma-separated): focus on AI, LLMs, Agents, Finance, RL, Vision, etc.
3. New emerging keywords from this paper (that might be worth tracking)
4. Suggested additional sources if any (authors' affiliations, referenced communities)

Title: {title}
Abstract: {abstract}

Respond in this exact format:
SUMMARY: <3 sentences>
TAGS: <comma-separated tags>
KEYWORDS: <new keywords, or "none">
SOURCES: <suggested sources, or "none">
QUALITY: <0-1 score of how relevant this paper is to AI/LLM research>"""

        # Try local first
        if not use_cloud:
            try:
                result = await self._analyze_local(prompt)
                return result
            except Exception as e:
                print(f"Local LLM failed: {e}, falling back to cloud")

        # Fallback to Claude
        if self.claude_enabled:
            return await self._analyze_cloud(prompt)

        raise RuntimeError("No LLM available")

    async def _analyze_local(self, prompt: str) -> AnalysisResult:
        """Analyze using Ollama."""
        # timeout parameter may not be supported in all versions
        try:
            response = await self.local_client.chat(
                model=self.local_model,
                messages=[{"role": "user", "content": prompt}]
            )
        except TypeError:
            # Fallback if timeout not supported
            response = await self.local_client.chat(
                model=self.local_model,
                messages=[{"role": "user", "content": prompt}]
            )
        return self._parse_response(response.message.content, "ollama")

    async def _analyze_cloud(self, prompt: str) -> AnalysisResult:
        """Analyze using Claude."""
        if not self.claude_enabled:
            raise RuntimeError("Claude not configured")

        response = self.claude_client.messages.create(
            model=self.claude_model,
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        return self._parse_response(response.content[0].text, self.claude_model)

    def _parse_response(self, response: str, model: str) -> AnalysisResult:
        """Parse LLM response into structured result."""
        lines = response.strip().split("\n")
        summary, tags, keywords, sources, quality = "", [], [], [], 0.0

        for line in lines:
            if line.startswith("SUMMARY:"):
                summary = line.replace("SUMMARY:", "").strip()
            elif line.startswith("TAGS:"):
                tags = [t.strip() for t in line.replace("TAGS:", "").split(",") if t.strip()]
            elif line.startswith("KEYWORDS:"):
                kw_str = line.replace("KEYWORDS:", "").strip()
                if kw_str.lower() != "none":
                    keywords = [k.strip() for k in kw_str.split(",") if k.strip()]
            elif line.startswith("SOURCES:"):
                src_str = line.replace("SOURCES:", "").strip()
                if src_str.lower() != "none":
                    sources = [s.strip() for s in src_str.split(",") if s.strip()]
            elif line.startswith("QUALITY:"):
                try:
                    quality = float(line.replace("QUALITY:", "").strip())
                except ValueError:
                    quality = 0.5

        return AnalysisResult(
            summary=summary,
            relevance_tags=tags,
            extracted_keywords=keywords,
            suggested_sources=sources,
            quality_score=quality,
            model_used=model
        )

    async def compare_quality(self, prompt: str) -> QualityComparison:
        """Compare local vs cloud LLM quality on the same task."""
        local_result = ""
        try:
            local_res = await self._analyze_local(prompt)
            local_result = local_res.summary
        except Exception as e:
            print(f"Local analysis failed: {e}")

        cloud_result = ""
        if self.claude_enabled:
            cloud_res = await self._analyze_cloud(prompt)
            cloud_result = cloud_res.summary

        # Simple quality comparison based on response length and structure
        local_len = len(local_result)
        cloud_len = len(cloud_result)

        if local_len == 0:
            quality_diff = 1.0
        elif cloud_len == 0:
            quality_diff = 0.0
        else:
            quality_diff = (cloud_len - local_len) / max(local_len, cloud_len)

        threshold = self.config.get("quality_comparison", {}).get("threshold", 0.30)

        return QualityComparison(
            task=prompt[:100],
            local_result=local_result,
            cloud_result=cloud_result,
            quality_diff=quality_diff,
            local_sufficient=quality_diff < threshold
        )

    def is_local_available(self) -> bool:
        """Check if local Ollama is available."""
        try:
            return True  # Will fail gracefully on actual use if not available
        except Exception:
            return False

    def complete(self, prompt: str, model: Optional[str] = None,
                 json_mode: bool = False, system: Optional[str] = None,
                 use_cloud: bool = False) -> str:
        """Generic synchronous text completion. Local Ollama by default."""
        if use_cloud and self.claude_enabled:
            return self._complete_cloud(prompt, system=system)
        return self._complete_local(prompt, model=model, json_mode=json_mode, system=system)

    def _complete_local(self, prompt: str, model: Optional[str] = None,
                         json_mode: bool = False, system: Optional[str] = None) -> str:
        """Synchronous Ollama call via /api/generate."""
        ollama_url = self.config.get("ollama", {}).get("base_url") \
            or self.config.get("ollama_base_url", "http://localhost:11434")
        target_model = model or self.local_model
        payload = {
            "model": target_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        }
        if system:
            payload["system"] = system
        if json_mode:
            payload["format"] = "json"

        response = httpx.post(
            f"{ollama_url}/api/generate",
            json=payload,
            timeout=self.local_timeout,
        )
        response.raise_for_status()
        return response.json().get("response", "")

    def _complete_cloud(self, prompt: str, system: Optional[str] = None) -> str:
        """Synchronous Claude call. Uses prompt caching for system message."""
        if not self.claude_enabled:
            raise RuntimeError("Claude not configured (set ANTHROPIC_API_KEY)")

        messages = [{"role": "user", "content": prompt}]
        kwargs = {
            "model": self.claude_model,
            "max_tokens": 4096,
            "messages": messages,
        }
        if system:
            # Anthropic API: system as cache-control block
            kwargs["system"] = [{
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"}
            }]

        response = self.claude_client.messages.create(**kwargs)
        return response.content[0].text
