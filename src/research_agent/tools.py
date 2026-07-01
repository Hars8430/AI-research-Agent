"""Web search — the agent's grounding source.

``Searcher`` is a tiny interface with a real Tavily-backed implementation and an
offline mock. The real one retries transient failures and normalizes Tavily's
response into a flat ``SearchResult`` list.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

from tenacity import retry, stop_after_attempt, wait_exponential

from .config import Settings

log = logging.getLogger(__name__)


@dataclass
class SearchResult:
    title: str
    url: str
    content: str
    score: float = 0.0


class TavilySearcher:
    """Real web search via the official ``langchain-tavily`` integration."""

    def __init__(self, settings: Settings):
        api_key = settings.tavily_api_key or os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise RuntimeError("TAVILY_API_KEY is not set (needed for live web search).")
        os.environ.setdefault("TAVILY_API_KEY", api_key)

        from langchain_tavily import TavilySearch  # lazy: not needed in mock mode

        self._tool = TavilySearch(max_results=settings.max_results, topic="general")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10), reraise=True)
    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        raw = self._tool.invoke({"query": query})
        # langchain-tavily returns a dict {"query", "results":[...], ...}; be defensive.
        rows = raw.get("results", []) if isinstance(raw, dict) else (raw or [])
        results: list[SearchResult] = []
        for r in rows:
            if not isinstance(r, dict):
                continue
            url = r.get("url", "")
            results.append(
                SearchResult(
                    title=r.get("title") or url or "Untitled",
                    url=url,
                    content=(r.get("content") or "").strip(),
                    score=float(r.get("score") or 0.0),
                )
            )
        return results[:max_results]


class MockSearcher:
    """Deterministic offline search results (no network, no key)."""

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        n = max(1, min(max_results, 3))
        stem = query.rstrip("?").strip()
        out: list[SearchResult] = []
        for i in range(1, n + 1):
            token = abs(hash((query, i))) % 100000
            out.append(
                SearchResult(
                    title=f"{stem} — reference {i}",
                    url=f"https://example.com/{token}",
                    content=(
                        f"This source examines '{stem}'. Point {i}: it outlines context, "
                        f"key mechanisms, and practical considerations. (Demo content.)"
                    ),
                    score=round(1.0 - i * 0.1, 2),
                )
            )
        return out


def get_searcher(settings: Settings):
    if settings.mock:
        log.info("Using MockSearcher (offline demo mode).")
        return MockSearcher()
    return TavilySearcher(settings)
