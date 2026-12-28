import os
from ddgs import DDGS  # pip install ddgs (replaces duckduckgo_search)
import requests


def retrieve_web_search(query: str, max_results: int = 4) -> list[dict]:
    provider = os.getenv("WEB_SEARCH_PROVIDER", "ddgs").strip().lower()

    if provider == "tavily" and os.getenv("TAVILY_API_KEY", "").strip():
        resp = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": os.environ["TAVILY_API_KEY"].strip(),
                "query": query,
                "max_results": max_results,
                "include_answer": False,
            },
            timeout=20,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        return [
            {
                "source": "WEB",
                "text": item.get("content", "").strip(),
                "metadata": {
                    "source_url": item.get("url", ""),
                    "title": item.get("title", ""),
                },
            }
            for item in results
            if item.get("content")
        ]

    try:
        rows = DDGS().text(query, max_results=max_results) or []
    except Exception:
        return []

    return [
        {
            "source": "WEB",
            "text": (row.get("body") or "").strip(),
            "metadata": {
                "source_url": row.get("href", ""),
                "title": row.get("title", ""),
            },
        }
        for row in rows
        if row.get("body")
    ]