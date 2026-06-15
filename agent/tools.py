"""
Tools available to the agent:
  - web_search: Tavily search API for current information
  - wikipedia_lookup: factual/background information
  - knowledge_base_search: RAG over the local pgvector knowledge base
"""

import os
from langchain_core.tools import tool
from tavily import TavilyClient
import wikipedia
from dotenv import load_dotenv

from agent.memory import search_knowledge_base

load_dotenv()

tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


@tool
def web_search(query: str) -> str:
    """Search the web for current, up-to-date information on a topic.
    Use this for recent events, news, or anything that may have changed recently."""
    try:
        results = tavily_client.search(query=query, max_results=5)
        formatted = []
        for r in results.get("results", []):
            formatted.append(f"Title: {r['title']}\nURL: {r['url']}\nContent: {r['content'][:300]}")
        return "\n\n---\n\n".join(formatted) if formatted else "No results found."
    except Exception as e:
        return f"Web search error: {e}"


@tool
def wikipedia_lookup(query: str) -> str:
    """Look up background/factual information on a well-established topic from Wikipedia.
    Use this for definitions, history, biographies, and general knowledge."""
    try:
        page = wikipedia.page(query, auto_suggest=True)
        summary = wikipedia.summary(query, sentences=5, auto_suggest=True)
        return f"Title: {page.title}\nURL: {page.url}\nSummary: {summary}"
    except wikipedia.exceptions.DisambiguationError as e:
        return f"Multiple matches found, please be more specific: {', '.join(e.options[:5])}"
    except wikipedia.exceptions.PageError:
        return f"No Wikipedia page found for '{query}'."
    except Exception as e:
        return f"Wikipedia lookup error: {e}"


@tool
def knowledge_base_search(query: str) -> str:
    """Search the local knowledge base (previously ingested documents) for relevant information.
    Use this when the question might relate to documents the user has uploaded."""
    try:
        results = search_knowledge_base(query, top_k=3)
        if not results:
            return "No relevant documents found in the local knowledge base."
        formatted = []
        for r in results:
            formatted.append(f"Source: {r['source']} (similarity: {r['similarity']:.2f})\n{r['content'][:300]}")
        return "\n\n---\n\n".join(formatted)
    except Exception as e:
        return f"Knowledge base search error: {e}"


ALL_TOOLS = [web_search, wikipedia_lookup, knowledge_base_search]
