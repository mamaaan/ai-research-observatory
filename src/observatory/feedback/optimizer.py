"""Self-improvement optimizer with autonomous keyword/source discovery."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from observatory.analyzers.llm_analyzer import LLMAnalyzer
from observatory.storage.database import AuditLog, Database, Keyword, Paper, Source


@dataclass
class SuggestedChange:
    """A suggested parameter change from self-improvement."""
    change_type: str  # keyword_addition, source_addition, weight_adjustment
    value: str
    trigger_paper_id: Optional[int]
    llm_rationale: str
    confidence: float


class SelfImprovementOptimizer:
    """Analyzes feedback and suggests parameter improvements."""

    def __init__(self, db: Database, llm_analyzer: LLMAnalyzer, config: dict):
        self.db = db
        self.llm = llm_analyzer
        self.config = config.get("self_improvement", {})
        self._keyword_threshold = self.config.get("keyword_extraction_threshold", 4.0)
        self._min_confidence = self.config.get("min_keyword_confidence", 0.7)
        self._auto_discover = self.config.get("auto_source_discover", True)

    async def analyze_and_suggest(self, min_rating: float = 4.0) -> list[SuggestedChange]:
        """Analyze high-rated papers and suggest improvements."""
        changes = []

        # Get high-rated papers for keyword extraction
        papers = self.db.get_high_rated_papers(min_rating=self._keyword_threshold)

        for paper in papers:
            # Extract new keywords from high-rated papers
            if paper.abstract or paper.summary:
                result = await self.llm.analyze_paper(paper.title, paper.abstract or "")

                for keyword in result.extracted_keywords:
                    # Check if keyword already exists
                    existing = self.db.get_keywords()
                    if not any(k.term.lower() == keyword.lower() for k in existing):
                        changes.append(SuggestedChange(
                            change_type="keyword_addition",
                            value=keyword,
                            trigger_paper_id=paper.id,
                            llm_rationale=f"Extracted from high-rated paper (★{paper.rating}): appears relevant to the domain",
                            confidence=result.quality_score
                        ))

                # Suggest new sources from paper references
                if self._auto_discover and result.suggested_sources:
                    for source in result.suggested_sources:
                        existing_sources = self.db.get_sources()
                        if not any(s.name.lower() == source.lower() for s in existing_sources):
                            changes.append(SuggestedChange(
                                change_type="source_addition",
                                value=source,
                                trigger_paper_id=paper.id,
                                llm_rationale=f"Suggested by LLM analysis of paper '{paper.title}'",
                                confidence=result.quality_score * 0.8  # Slightly lower confidence
                            ))

        # Filter by confidence threshold
        return [c for c in changes if c.confidence >= self._min_confidence]

    def log_audit_entry(self, change: SuggestedChange) -> int:
        """Log a suggested change to the audit log."""
        entry = AuditLog(
            change_type=change.change_type,
            new_value=change.value,
            trigger_paper_id=change.trigger_paper_id,
            llm_rationale=change.llm_rationale,
            confidence=change.confidence,
            status="pending"
        )
        return self.db.add_audit_entry(entry)

    def apply_approved_change(self, change: SuggestedChange) -> None:
        """Apply an approved change to the database."""
        if change.change_type == "keyword_addition":
            keyword = Keyword(
                term=change.value,
                added_reason=change.llm_rationale,
                trigger_paper_id=change.trigger_paper_id,
                user_approved=True,
                active=True
            )
            self.db.add_keyword(keyword)
        elif change.change_type == "source_addition":
            source = Source(
                url=f"auto:{change.value}",
                name=change.value,
                source_type="auto_discovered",
                added_reason=change.llm_rationale,
                user_approved=True,
                active=True
            )
            self.db.add_source(source)

        # Update audit log
        pending = self.db.get_pending_changes()
        for entry in pending:
            if entry.new_value == change.value and entry.change_type == change.change_type:
                self.db.update_audit_status(entry.id, "approved")
                break
