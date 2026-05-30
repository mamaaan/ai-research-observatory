# Skill: Robust JSON-mode prompting

When calling a local LLM expecting JSON:

- Use Ollama's `"format": "json"` option OR end the prompt with `Respond with ONLY a JSON object, no markdown.`
- After response, try `json.loads()` directly. On failure:
  1. Try extracting from a ```json ... ``` fenced block.
  2. Try finding the first balanced `{...}` block via regex.
  3. If still failing, log first 200 chars of the response and return `None`.
- Always clamp numeric outputs (`max(0.0, min(1.0, value))`) — LLMs often return out-of-range.
- Always wrap in `try/except (TypeError, ValueError)` for any `float(parsed.get(...))`.
