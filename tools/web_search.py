from __future__ import annotations

import html
import re
from urllib.parse import parse_qs, unquote, urlparse

from bs4 import BeautifulSoup
import requests

_SEARCH_ENDPOINT = "https://duckduckgo.com/html/"
_DEFAULT_USER_AGENT = "CUDAOffline/1.0 (+local assistant)"
_MAX_CONTEXT_CHARS = 1500
_LOW_SIGNAL_DOMAINS = {
    "pinterest.com",
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "reddit.com",
}
_TRUSTED_DOMAIN_HINTS = (
    "bbc.",
    "reuters.com",
    "apnews.com",
    "nasa.gov",
    "who.int",
    ".gov",
    ".edu",
    "wikipedia.org",
)
_FILLER_WORDS = {
    "a",
    "an",
    "and",
    "boss",
    "can",
    "could",
    "hey",
    "i",
    "CUDA",
    "just",
    "me",
    "now",
    "ok",
    "okay",
    "please",
    "tell",
    "the",
    "to",
    "uh",
    "um",
    "what",
    "whats",
    "what's",
    "would",
    "you",
}


def improve_query(query: str) -> str:
    normalized = " ".join(query.lower().strip().split())
    if not normalized:
        return ""

    if "happening in the world" in normalized or "world right now" in normalized:
        return "current world news 2026"

    filtered_tokens = [token for token in normalized.split() if token not in _FILLER_WORDS]
    compact = " ".join(filtered_tokens).strip()
    if not compact:
        compact = normalized

    if ("news" in normalized or "happening" in normalized) and "news" not in compact:
        compact = f"{compact} news".strip()
    if "today" in normalized and "today" not in compact:
        compact = f"{compact} today".strip()
    return compact


def search_web(
    query: str,
    *,
    max_results: int = 5,
    timeout_seconds: float = 12.0,
    user_agent: str = _DEFAULT_USER_AGENT,
) -> dict[str, object]:
    effective_query = improve_query(query)
    if not effective_query:
        raise ValueError("Search query cannot be empty.")

    limit = max(1, min(10, max_results))
    try:
        response = requests.get(
            _SEARCH_ENDPOINT,
            params={"q": effective_query, "kl": "us-en"},
            timeout=timeout_seconds,
            headers={"User-Agent": user_agent},
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Internet unavailable or DuckDuckGo could not be reached."
        ) from exc

    results = _extract_results(response.text, max_results=limit)
    results = _rank_results(results, query=effective_query)
    context = aggregate_web_context(
        results=results,
        timeout_seconds=timeout_seconds,
        user_agent=user_agent,
        max_chars=_MAX_CONTEXT_CHARS,
        max_pages=2,
    )
    if len(context) < 420 and len(results) > 2:
        expanded = aggregate_web_context(
            results=results,
            timeout_seconds=timeout_seconds,
            user_agent=user_agent,
            max_chars=_MAX_CONTEXT_CHARS,
            max_pages=3,
        )
        if len(expanded) > len(context):
            context = expanded
    summary = _summarize_results(results, context=context)
    return {
        "query": query.strip(),
        "effective_query": effective_query,
        "count": len(results),
        "results": results,
        "summary": summary,
        "context": context,
    }


def fetch_page_content(
    url: str,
    *,
    timeout_seconds: float = 12.0,
    user_agent: str = _DEFAULT_USER_AGENT,
    max_chars: int = _MAX_CONTEXT_CHARS,
) -> str:
    try:
        response = requests.get(
            url,
            timeout=timeout_seconds,
            headers={"User-Agent": user_agent},
        )
        response.raise_for_status()
    except requests.RequestException:
        return ""

    content_type = str(response.headers.get("content-type", "")).lower()
    if "text/html" not in content_type:
        return ""

    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "form"]):
        tag.decompose()

    paragraphs: list[str] = []
    for node in soup.find_all("p"):
        text = " ".join(node.get_text(" ", strip=True).split())
        if len(text) < 40:
            continue
        lowered = text.lower()
        if any(skip in lowered for skip in ("cookie", "subscribe", "advertisement", "sign up")):
            continue
        paragraphs.append(text)

    combined = " ".join(paragraphs).strip()
    if not combined:
        return ""
    return combined[: max(300, max_chars)].strip()


def aggregate_web_context(
    *,
    results: list[dict[str, str]],
    timeout_seconds: float,
    user_agent: str,
    max_chars: int = _MAX_CONTEXT_CHARS,
    max_pages: int = 3,
) -> str:
    blocks: list[str] = []
    for index, result in enumerate(results[: max(1, max_pages)], start=1):
        url = result.get("url", "").strip()
        title = result.get("title", "").strip()
        if not url or not title:
            continue
        page_text = fetch_page_content(
            url,
            timeout_seconds=timeout_seconds,
            user_agent=user_agent,
            max_chars=max_chars,
        )
        if not page_text:
            continue
        blocks.append(f"[Page {index}] {title}\nURL: {url}\n{page_text}")
    return "\n\n".join(blocks).strip()


def _extract_results(html_text: str, *, max_results: int) -> list[dict[str, str]]:
    soup = BeautifulSoup(html_text, "html.parser")
    items: list[dict[str, str]] = []
    for link in soup.select("a.result__a"):
        if len(items) >= max_results:
            break

        href = str(link.get("href", "")).strip()
        title = " ".join(link.get_text(" ", strip=True).split())
        url = _decode_result_url(href)
        if not title or not url:
            continue
        if _is_low_signal_domain(url):
            continue

        snippet = ""
        parent = link.find_parent()
        if parent is not None:
            snippet_tag = parent.select_one(".result__snippet")
            if snippet_tag is None:
                snippet_tag = parent.find_next(class_="result__snippet")
            if snippet_tag is not None:
                snippet = " ".join(snippet_tag.get_text(" ", strip=True).split())

        items.append(
            {
                "title": html.unescape(title),
                "url": url,
                "snippet": html.unescape(snippet),
            }
        )
    return items


def _rank_results(results: list[dict[str, str]], *, query: str) -> list[dict[str, str]]:
    normalized_query = query.lower()
    query_tokens = {token for token in normalized_query.split() if len(token) >= 4}

    def score(item: dict[str, str]) -> tuple[int, int, int]:
        url = item.get("url", "").lower()
        title = item.get("title", "").lower()
        snippet = item.get("snippet", "").lower()
        trusted = 1 if any(hint in url for hint in _TRUSTED_DOMAIN_HINTS) else 0
        text = f"{title} {snippet}"
        query_hits = sum(1 for token in query_tokens if token in text)
        snippet_len = min(300, len(snippet))
        return (trusted, query_hits, snippet_len)

    return sorted(results, key=score, reverse=True)


def _is_low_signal_domain(url: str) -> bool:
    host = urlparse(url).hostname or ""
    host = host.lower()
    for blocked in _LOW_SIGNAL_DOMAINS:
        if host == blocked or host.endswith(f".{blocked}"):
            return True
    return False


def _decode_result_url(href: str) -> str:
    parsed = urlparse(href)
    if parsed.path.startswith("/l/"):
        uddg = parse_qs(parsed.query).get("uddg", [])
        if uddg:
            return unquote(uddg[0])
    clean_href = html.unescape(href)
    clean_href = re.sub(r"^/+", "", clean_href)
    return clean_href if clean_href.startswith(("http://", "https://")) else ""


def _summarize_results(results: list[dict[str, str]], *, context: str) -> str:
    if context.strip():
        return " ".join(context.split())[:420]
    if not results:
        return ""
    parts: list[str] = []
    for item in results[:3]:
        title = item.get("title", "").strip()
        snippet = item.get("snippet", "").strip()
        if title and snippet:
            parts.append(f"{title}: {snippet}")
        elif title:
            parts.append(title)
    return " ".join(parts)


