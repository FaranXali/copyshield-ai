"""Optional compliant live source discovery using public APIs (Wikipedia MediaWiki).

Strictly respects robots/API policies:
- Uses only the official public MediaWiki search API with a descriptive User-Agent.
- Never scrapes restricted websites, bypasses access controls, or requires paid keys.
- Returns search-result SNIPPETS clearly labeled as `live_snippet` (not full-text).
- Fails gracefully offline so the local reference library remains 100% functional.
"""

from __future__ import annotations

import re
from typing import Any

import requests

from core.config import load_config
from core.logger import get_logger
from core.semantic_matcher import IndexedPassage
from core.text_preprocessor import compute_content_hash, tokenize_words

logger = get_logger("live_discovery")

_TAG_RE = re.compile(r"<[^>]+>")
_STOP_WORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "into", "about", "such", "their", "which",
    "will", "would", "can", "could", "should", "may", "might", "also", "more", "than",
    "between", "under", "through", "over", "each", "other", "both", "used", "using",
}


def _extract_search_query(text: str, max_terms: int = 7) -> str:
    """Pick representative non-stopword terms without transmitting full submitted documents."""
    tokens = [t for t in tokenize_words(text) if len(t) >= 4 and t not in _STOP_WORDS]
    if not tokens:
        return ""
    # Preserve informative order with simple frequency weighting
    freq: dict[str, int] = {}
    for tok in tokens:
        freq[tok] = freq.get(tok, 0) + 1
    ranked = sorted(freq.items(), key=lambda pair: (-pair[1], -len(pair[0])))
    return " ".join(term for term, _count in ranked[:max_terms])


def discover_live_wikipedia_snippets(
    submitted_text: str,
    cfg: dict[str, Any] | None = None,
) -> tuple[list[IndexedPassage], str | None]:
    """Query Wikipedia's public search API for short topic snippets.

    Note: Only a short keyword query (max 7 keywords) is sent—never the full document.
    Returns (passages, optional_error_message).
    """
    config = cfg or load_config()
    live_cfg = config.get("live_discovery", {})
    if not live_cfg.get("enabled", True):
        return [], "Live discovery is disabled in configuration."

    query = _extract_search_query(submitted_text)
    if not query:
        return [], None

    api_url = str(live_cfg.get("wikipedia_api_url", "https://en.wikipedia.org/w/api.php"))
    timeout = float(live_cfg.get("timeout_seconds", 6))
    max_results = int(live_cfg.get("max_results_per_source", 3))
    user_agent = str(live_cfg.get("user_agent", "CopyShieldAI-AcademicResearch/1.0"))

    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": max_results,
        "format": "json",
        "utf8": 1,
    }

    try:
        resp = requests.get(api_url, params=params, headers={"User-Agent": user_agent}, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except Exception as exc:
        logger.warning("Live Wikipedia snippet discovery unavailable: %s", exc)
        return [], "Live source discovery could not reach Wikipedia's public API; local index results are shown."

    results = payload.get("query", {}).get("search", [])
    passages: list[IndexedPassage] = []
    for item in results:
        title = str(item.get("title", "")).strip()
        raw_snippet = str(item.get("snippet", ""))
        snippet = _TAG_RE.sub("", raw_snippet).replace("&quot;", '"').replace("&#039;", "'").strip()
        if not title or len(snippet) < 25:
            continue
        page_id = item.get("pageid", "")
        url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
        passages.append(
            IndexedPassage(
                chunk_id=f"live_wiki::{page_id}::0",
                doc_id=f"live_wiki::{page_id}",
                title=f"{title} (Wikipedia Snippet)",
                text=snippet,
                url=url,
                source_type="live_snippet",
                source_credibility="Public Encyclopedia (Search Snippet Only)",
                license="CC BY-SA 4.0",
                scope="live",
                content_hash=compute_content_hash(snippet),
            )
        )

    return passages, None
