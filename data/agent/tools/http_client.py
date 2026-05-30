"""HTTP utilities for the agent."""
import time
import httpx


def get_json(url: str, retries: int = 3, timeout: float = 15.0) -> dict | list | None:
    """GET a URL and return parsed JSON. Returns None on failure."""
    last_err = None
    for attempt in range(retries):
        try:
            r = httpx.get(url, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 5))
    print(f"[get_json] giving up after {retries} attempts: {last_err}")
    return None
