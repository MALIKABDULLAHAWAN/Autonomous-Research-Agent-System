"""Project-specific tools for the Research Agent using LangChain/LangGraph patterns."""

import os
import asyncio
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from autonomous_research_agent.tools.web_search import WebSearchTool
from autonomous_research_agent.tools.content_extractor import ContentExtractor
from autonomous_research_agent.rag.vector_database import VectorDatabase
from autonomous_research_agent.rag.embedding_model import EmbeddingModel

# Initialize shared components
# In a real app, these might be passed in or managed by a singleton
web_search = WebSearchTool()
content_extractor = ContentExtractor()
vector_db = VectorDatabase()
embedding_model = EmbeddingModel()

class SearchInput(BaseModel):
    query: str = Field(description="The search query to look up on the web.")
    num_results: int = Field(default=5, description="Number of results to return.")

@tool("web_search_tool", args_schema=SearchInput)
async def web_search_tool(query: str, num_results: int = 5) -> str:
    """Search the web for real-time information using multiple search APIs (DuckDuckGo, Arxiv, etc.). 
    Use this tool to find up-to-date news, academic papers, and general information on the public internet.
    Returns a list of search results with titles, snippets, and credibility scores in JSON format."""
    results = await web_search.search_multiple_apis(query, num_results_per_api=num_results)
    import json
    return json.dumps([
        {
            "title": r.title,
            "url": r.url,
            "snippet": r.snippet,
            "credibility": r.source_credibility
        }
        for r in results
    ])

class IngestionInput(BaseModel):
    url: str = Field(description="The URL of the webpage to extract content from.")

@tool("extract_content_tool", args_schema=IngestionInput)
async def extract_content_tool(url: str) -> str:
    """Extract and clean full text content from a given URL.
    Use this tool after finding relevant URLs via web_search_tool to get detailed information."""
    content = await content_extractor.extract_text_from_url(url)
    if content and content.text:
        # Return truncated text to fit context window if necessary, 
        # but here we return first 5000 chars
        return content.text[:5000]
    return f"Failed to extract content from {url}"

class KnowledgeBaseInput(BaseModel):
    query: str = Field(description="The query to search for in the internal knowledge base.")
    doc_type: Optional[str] = Field(default=None, description="Optional filter for document type (e.g., 'research_paper', 'market_report').")

@tool("knowledge_base_tool", args_schema=KnowledgeBaseInput)
def knowledge_base_tool(query: str, doc_type: Optional[str] = None) -> str:
    """Search the internal knowledge base (RAG) for grounded, project-specific information.
    Use this to retrieve internal technical specs, project-alpha documents, and confidential reports 
    that are NOT available on the public web. 
    Returns a list of relevant document snippets in JSON format."""
    query_embedding = embedding_model.embed_text(query)
    filter_meta = {"doc_type": doc_type} if doc_type else None
    
    results = vector_db.similarity_search(query_embedding, k=3, filter_metadata=filter_meta)
    import json
    return json.dumps([
        {
            "content": r["document"],
            "metadata": r["metadata"],
            "score": r["similarity"]
        }
        for r in results
    ])

# Export tools list
tools = [web_search_tool, extract_content_tool, knowledge_base_tool]
