"""Extract LLM/coder-model names + claimed strengths from papers."""
from __future__ import annotations

import json
import re
from typing import Optional


EXTRACT_PROMPT = """You are reviewing an AI paper. Determine if it introduces or
strongly recommends a SPECIFIC NAMED model (LLM, code-LLM, reasoning model).

A named model has a versioned name like "Qwen3-Coder-72B", "DeepSeek-V3.5",
"GLM-4.8-Chat", "Llama-4-Scout", "Codestral-22B-v2", "Mistral-Large-2".

Return JSON:
- If yes: {{"found": true, "name": "<canonical-name>",
   "ollama_tag_guess": "<best-guess-tag-on-ollama-registry-or-null>",
   "family": "<qwen|llama|deepseek|mistral|glm|other>",
   "claimed_strength": "<one short sentence>",
   "confidence": 0.0-1.0}}
- If no: {{"found": false}}

Paper:
Title: {title}
Abstract: {abstract}

Respond with ONLY JSON, no markdown."""


def _parse_json(text: str) -> Optional[dict]:
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    m = re.search(r'\{.*\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


def extract_from_paper(title: str, abstract: str, llm_call) -> Optional[dict]:
    """Returns a dict like {name, ollama_tag_guess, family, claimed_strength, confidence}
    if the paper introduces a named model, else None."""
    prompt = EXTRACT_PROMPT.format(title=title, abstract=(abstract or "")[:2000])
    try:
        raw = llm_call(prompt, json_mode=True)
    except Exception as e:
        print(f"[model_extractor] LLM error: {e}")
        return None
    parsed = _parse_json(raw)
    if not parsed or not parsed.get("found"):
        return None
    try:
        confidence = float(parsed.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    return {
        "name": str(parsed.get("name", ""))[:100],
        "ollama_tag_guess": str(parsed.get("ollama_tag_guess") or "")[:100] or None,
        "family": str(parsed.get("family", "other"))[:30],
        "claimed_strength": str(parsed.get("claimed_strength", ""))[:300],
        "confidence": max(0.0, min(1.0, confidence)),
    }
