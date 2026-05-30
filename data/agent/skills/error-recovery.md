# Skill: Error recovery

When a tool errors:

- HTTP 4xx/5xx → retry with exponential backoff up to 3 times. Stop on 4xx that's not 429.
- JSON parse error → log the offending string (truncated 200 chars) and return `None`. Don't crash.
- File not found → check parent dir exists first; create with `mkdir -p` semantics if intended.
- Subprocess timeout → kill, log stderr, return `(non_zero, "", stderr)`.
- Never swallow exceptions silently — always log to stderr with a short context line.
- Prefer narrow `except SomeError:` over bare `except:`.
