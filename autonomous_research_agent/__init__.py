"""
Autonomous Research Agent - An intelligent AI agent for comprehensive research.

This package provides an autonomous research agent that combines web search,
RAG capabilities, and Groq API integration to conduct comprehensive research
and generate structured summaries.
"""

from .agent.core import ResearchAgentCore
from .models.data_models import ResearchQuery, ResearchSummary
from .agent.research_agent import ResearchAgent

__version__ = "0.1.0"
__all__ = ["ResearchAgent", "ResearchAgentCore", "ResearchQuery", "ResearchSummary"]