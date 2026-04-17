"""
Google-style web search tool.
Primary:  DuckDuckGo (free, no API key needed) via duckduckgo_search
Fallback: SerpAPI (set SERPAPI_KEY env var)
"""
import os
from .base import BaseTool


class GoogleSearchTool(BaseTool):
    name = "google_search"
    description = (
        "Search the web for recent or factual information. "
        "Input: a search query string. "
        "Output: top-5 search result snippets."
    )

    def __init__(self, max_results: int = 5):
        self.max_results = max_results
        self._serpapi_key = os.getenv("SERPAPI_KEY", "")

    def run(self, context: str) -> str:
        query = context.strip()
        if not query:
            return "Error: empty search query."

        # Try SerpAPI first if key is set
        if self._serpapi_key:
            try:
                return self._serpapi_search(query)
            except Exception as e:
                pass  # fall through to DuckDuckGo

        # DuckDuckGo fallback
        try:
            return self._ddg_search(query)
        except Exception as e:
            return f"Search failed: {e}"

    def _ddg_search(self, query: str) -> str:
        from duckduckgo_search import DDGS
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=self.max_results):
                title   = r.get("title", "")
                snippet = r.get("body",  "")
                url     = r.get("href",  "")
                results.append(f"Title: {title}\nSnippet: {snippet}\nURL: {url}")
        if not results:
            return "No results found."
        return "\n\n".join(results)

    def _serpapi_search(self, query: str) -> str:
        import requests
        params = {
            "q": query,
            "api_key": self._serpapi_key,
            "num": self.max_results,
        }
        resp = requests.get("https://serpapi.com/search", params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        results = []
        for r in data.get("organic_results", [])[:self.max_results]:
            title   = r.get("title", "")
            snippet = r.get("snippet", "")
            link    = r.get("link", "")
            results.append(f"Title: {title}\nSnippet: {snippet}\nURL: {link}")
        return "\n\n".join(results) if results else "No results found."
