"""Integration tests for the research agent."""

import pytest
import asyncio
from autonomous_research_agent.agent.research_agent import ResearchAgent
from autonomous_research_agent.models.data_models import ResearchScope

@pytest.mark.asyncio
async def test_research_agent_initialization():
    """Test that research agent initializes correctly."""
    agent = ResearchAgent()
    assert agent is not None
    assert agent.llm_manager is not None
    assert agent.rag_system is not None
    assert agent.web_search_tool is not None

@pytest.mark.asyncio
async def test_research_agent_get_system_status():
    """Test system status retrieval."""
    agent = ResearchAgent()
    status = agent.get_system_status()
    
    assert "llm_manager" in status
    assert "rag_system" in status
    assert "web_search" in status
    assert isinstance(status, dict)

@pytest.mark.asyncio
async def test_research_agent_cleanup():
    """Test agent cleanup."""
    agent = ResearchAgent()
    await agent.cleanup()
    # Should not raise any exceptions

@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_research_pipeline(mock_llm_manager, mock_rag_system, mock_web_search):
    """Test full research pipeline with mocks."""
    # This would test the full pipeline if we had proper mocks
    # For now, we'll just test that the structure works
    agent = ResearchAgent(
        llm_manager=mock_llm_manager,
        rag_system=mock_rag_system,
        web_search_tool=mock_web_search
    )
    
    # Test that agent can be created with mocks
    assert agent is not None





