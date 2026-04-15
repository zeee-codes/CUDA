from __future__ import annotations

import webbrowser

import requests

from config import ToolConfig
from core.models import ToolResult
from tools.web_search import search_web


class NetworkTools:
    _user_agent = "CUDAOffline/1.0 (+local assistant)"

    def __init__(self, config: ToolConfig) -> None:
        self.timeout_seconds = config.network_timeout_seconds
        self.default_max_results = config.web_search_max_results

    def http_get(self, url: str, max_chars: int = 4000) -> ToolResult:
        target_url = self._normalize_url(url)
        try:
            response = requests.get(
                target_url,
                timeout=self.timeout_seconds,
                headers={"User-Agent": self._user_agent},
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"HTTP request failed: {exc}") from exc

        body = response.text
        clipped = body[: max(1, max_chars)]
        if len(body) > len(clipped):
            clipped += "\n\n[Output truncated]"
        summary = (
            f"URL: {target_url}\n"
            f"Status: {response.status_code}\n"
            f"Content-Type: {response.headers.get('content-type', 'unknown')}\n\n"
            f"{clipped}"
        )
        return ToolResult(
            name="http_get",
            success=True,
            output=summary,
            data={"url": target_url, "status_code": response.status_code},
        )

    def web_search(self, query: str, max_results: int | None = None) -> ToolResult:
        clean_query = query.strip()
        if not clean_query:
            raise ValueError("Search query cannot be empty.")
        limit = max(1, max_results or self.default_max_results)

        try:
            payload = search_web(
                clean_query,
                max_results=limit,
                timeout_seconds=self.timeout_seconds,
                user_agent=self._user_agent,
            )
        except RuntimeError as exc:
            raise RuntimeError(f"Web search failed: {exc}") from exc

        results = payload["results"] if isinstance(payload.get("results"), list) else []
        summary = str(payload.get("summary", "")).strip()
        context = str(payload.get("context", "")).strip()
        effective_query = str(payload.get("effective_query", clean_query)).strip() or clean_query
        if not results:
            return ToolResult(
                name="web_search",
                success=True,
                output="No search results were parsed from the response.",
                data={
                    "query": clean_query,
                    "effective_query": effective_query,
                    "count": 0,
                    "results": [],
                    "context": "",
                },
            )

        lines = []
        for idx, item in enumerate(results, 1):
            title = str(item.get("title", "")).strip()
            url = str(item.get("url", "")).strip()
            snippet = str(item.get("snippet", "")).strip()
            if snippet:
                lines.append(f"{idx}. {title} - {url}\n   {snippet}")
            else:
                lines.append(f"{idx}. {title} - {url}")

        output = "\n".join(lines)
        if summary:
            output += f"\n\nSummary: {summary}"
        if context:
            output += "\n\nContext extracted from top pages."
        return ToolResult(
            name="web_search",
            success=True,
            output=output,
            data={
                "query": clean_query,
                "effective_query": effective_query,
                "count": len(results),
                "results": results,
                "summary": summary,
                "context": context,
            },
        )

    def open_url(self, url: str) -> ToolResult:
        target_url = self._normalize_url(url)
        opened = webbrowser.open(target_url, new=2)
        if not opened:
            raise RuntimeError(f"Failed to open URL in default browser: {target_url}")
        return ToolResult(
            name="open_url",
            success=True,
            output=f"Opened URL in browser: {target_url}",
            data={"url": target_url},
        )

    def _normalize_url(self, url: str) -> str:
        target = url.strip()
        if not target:
            raise ValueError("URL cannot be empty.")
        if target.startswith("http://") or target.startswith("https://"):
            return target
        return f"https://{target}"



