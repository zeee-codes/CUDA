from __future__ import annotations

import unittest
from unittest.mock import patch

import requests

from tools.web_search import fetch_page_content, improve_query, search_web


class _FakeResponse:
    def __init__(self, text: str, *, content_type: str = "text/html; charset=utf-8") -> None:
        self.text = text
        self.headers = {"content-type": content_type}

    def raise_for_status(self) -> None:
        return None


class WebSearchTests(unittest.TestCase):
    @patch("tools.web_search.requests.get")
    def test_search_web_parses_results_and_summary(self, get_mock) -> None:
        html_doc = """
        <a class="result__a" href="/l/?uddg=https%3A%2F%2Fexample.com%2Fnews">Example News</a>
        <a class="result__snippet">Latest world update with verified facts.</a>
        <a class="result__a" href="https://example.org/article">Second Result</a>
        <div class="result__snippet">Another useful source summary.</div>
        """
        get_mock.return_value = _FakeResponse(html_doc)

        payload = search_web("latest world news", max_results=5)

        self.assertEqual(payload["count"], 2)
        results = payload["results"]
        self.assertEqual(results[0]["url"], "https://example.com/news")
        self.assertIn("verified facts", results[0]["snippet"].lower())
        self.assertIn("Example News", payload["summary"])

    def test_search_web_rejects_empty_query(self) -> None:
        with self.assertRaises(ValueError):
            search_web("   ")

    @patch("tools.web_search.requests.get", side_effect=requests.RequestException("offline"))
    def test_search_web_reports_internet_unavailable(self, _get_mock) -> None:
        with self.assertRaisesRegex(RuntimeError, "Internet unavailable"):
            search_web("latest ai news")

    @patch("tools.web_search.requests.get")
    def test_fetch_page_content_extracts_paragraphs(self, get_mock) -> None:
        html_doc = """
        <html>
          <head><script>console.log('x')</script></head>
          <body>
            <nav>menu links</nav>
            <p>Short.</p>
            <p>Major global updates indicate markets are volatile while central banks hold policy rates steady.</p>
            <p>Technology companies reported stronger-than-expected demand for AI infrastructure and cloud services.</p>
          </body>
        </html>
        """
        get_mock.return_value = _FakeResponse(html_doc)

        content = fetch_page_content("https://example.com/article")

        self.assertIn("major global updates", content.lower())
        self.assertIn("technology companies reported", content.lower())
        self.assertNotIn("menu links", content.lower())

    def test_improve_query_handles_world_happening_phrase(self) -> None:
        improved = improve_query("what is happening in the world right now")
        self.assertEqual(improved, "current world news 2026")

    @patch("tools.web_search.requests.get")
    def test_search_filters_low_signal_domains(self, get_mock) -> None:
        html_doc = """
        <a class="result__a" href="https://instagram.com/somepost">Low Signal</a>
        <a class="result__snippet">Social snippet.</a>
        <a class="result__a" href="https://www.bbc.com/news/world-1">Trusted Source</a>
        <a class="result__snippet">Trusted report snippet.</a>
        """
        get_mock.return_value = _FakeResponse(html_doc)

        payload = search_web("latest world news", max_results=5)

        results = payload["results"]
        self.assertEqual(len(results), 1)
        self.assertIn("bbc.com", results[0]["url"])


if __name__ == "__main__":
    unittest.main()

