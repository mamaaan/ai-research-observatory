"""Run agent-relevance enrichment on unanalyzed papers."""
import os
import sys
import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from observatory.storage.database import Database, load_config
from observatory.analyzers.agent_enricher import enrich_unanalyzed


OLLAMA_URL = "http://localhost:11434"
MODEL = "qwen2.5-coder-fast:latest"


def ollama_call(prompt: str) -> str:
    """Call Ollama with a prompt, return the text response."""
    response = httpx.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2}
        },
        timeout=90.0
    )
    response.raise_for_status()
    return response.json().get("response", "")


def main():
    config = load_config()
    db_path = os.path.expanduser(config.storage.database_path)
    db = Database(db_path)

    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    print(f"🤖 Enriching up to {limit} unanalyzed papers via Ollama ({MODEL})...\n")

    result = enrich_unanalyzed(db, ollama_call, limit=limit, verbose=True)
    print(f"\n✅ Enriched {result['enriched']} papers")
    if result['deleted_non_ai']:
        print(f"❌ Deleted {result['deleted_non_ai']} non-AI papers")


if __name__ == "__main__":
    main()
