"""
Wikipedia search tool — returns the summary + first two sections of the best matching article.
Uses the `wikipedia` library (pip install wikipedia).
"""
from .base import BaseTool


class WikipediaSearchTool(BaseTool):
    name = "wikipedia_search"
    description = (
        "Search Wikipedia for factual information about a topic. "
        "Input: a search query or entity name. "
        "Output: Wikipedia article summary and key content."
    )

    def __init__(self, sentences: int = 8):
        self.sentences = sentences

    def run(self, context: str) -> str:
        import wikipedia
        query = context.strip()
        if not query:
            return "Error: empty query."

        try:
            # Search for most relevant articles
            search_results = wikipedia.search(query, results=3)
            if not search_results:
                return f"No Wikipedia articles found for: {query}"

            # Try the top result first, fall back to others
            for title in search_results:
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    summary = wikipedia.summary(title, sentences=self.sentences, auto_suggest=False)
                    # Also grab a bit of the full content for context
                    content_preview = page.content[:1500] if len(page.content) > len(summary) + 200 else ""
                    result = f"Wikipedia: {page.title}\n\n{summary}"
                    if content_preview and content_preview.strip() != summary.strip():
                        result += f"\n\nAdditional content:\n{content_preview}"
                    return result
                except wikipedia.exceptions.DisambiguationError as e:
                    # Pick the first option from disambiguation
                    try:
                        page = wikipedia.page(e.options[0], auto_suggest=False)
                        summary = wikipedia.summary(e.options[0], sentences=self.sentences, auto_suggest=False)
                        return f"Wikipedia: {page.title}\n\n{summary}"
                    except Exception:
                        continue
                except wikipedia.exceptions.PageError:
                    continue
                except Exception:
                    continue

            return f"Could not retrieve Wikipedia article for: {query}"

        except Exception as e:
            return f"Wikipedia search error: {e}"
