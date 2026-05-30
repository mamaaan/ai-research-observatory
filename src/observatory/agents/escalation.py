"""Claude escalation policy + invocation helper."""
from __future__ import annotations

from dataclasses import dataclass

from observatory.analyzers.llm_analyzer import LLMAnalyzer


@dataclass
class EscalationState:
    consecutive_rejects: int = 0
    total_escalations: int = 0

    def record_reject(self) -> None:
        self.consecutive_rejects += 1

    def record_accept(self) -> None:
        self.consecutive_rejects = 0

    def should_escalate(self, llm_self_stuck: bool = False,
                        reject_threshold: int = 3) -> bool:
        return llm_self_stuck or self.consecutive_rejects >= reject_threshold


def escalate(llm: LLMAnalyzer, prompt: str, system: str | None = None) -> str:
    """Call Claude with prompt-caching on the system message."""
    if not llm.claude_enabled:
        raise RuntimeError("Claude not configured (set ANTHROPIC_API_KEY)")
    return llm.complete(prompt, system=system, use_cloud=True)
