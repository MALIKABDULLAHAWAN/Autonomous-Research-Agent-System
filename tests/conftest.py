"""Pytest configuration and fixtures for testing."""

import pytest
import asyncio
import os
from pathlib import Path
from unittest.mock import Mock, AsyncMock

# Set test environment variables
os.environ.setdefault("GROQ_API_KEY", "test_key")
os.environ.setdefault("LOG_LEVEL", "DEBUG")

@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()

@pytest.fixture
def mock_llm_manager():
    """Mock LLM manager for testing."""
    mock = Mock()
    mock.generate_with_fallback = AsyncMock(return_value="Mocked LLM response")
    mock.generate_stream = AsyncMock()
    return mock

@pytest.fixture
def mock_rag_system():
    """Mock RAG system for testing."""
    mock = Mock()
    mock.add_documents = AsyncMock()
    mock.search = AsyncMock(return_value=[])
    mock.get_knowledge_base_stats = Mock(return_value={"total_documents": 0})
    return mock

@pytest.fixture
def mock_web_search():
    """Mock web search tool for testing."""
    mock = Mock()
    mock.search = AsyncMock(return_value=[
        {"title": "Test Result", "url": "https://example.com", "snippet": "Test snippet"}
    ])
    return mock

@pytest.fixture
def mock_content_extractor():
    """Mock content extractor for testing."""
    mock = Mock()
    mock.extract_content = AsyncMock(return_value={
        "title": "Test Article",
        "content": "Test content",
        "url": "https://example.com"
    })
    return mock

@pytest.fixture
def temp_dir(tmp_path):
    """Create a temporary directory for test files."""
    return tmp_path

@pytest.fixture
def sample_research_query():
    """Sample research query for testing."""
    return "Artificial intelligence in healthcare 2024"

@pytest.fixture
def sample_research_result():
    """Sample research result for testing."""
    from autonomous_research_agent.models.data_models import (
        ResearchSummary, Finding, Citation, GenerationMetadata
    )
    
    return ResearchSummary(
        executive_summary="Test summary",
        key_findings=[
            Finding(
                title="Test Finding",
                description="Test description",
                confidence_score=0.9
            )
        ],
        citations=[
            Citation(
                title="Test Source",
                source_url="https://example.com"
            )
        ],
        generation_metadata=GenerationMetadata(
            processing_time_seconds=10.0,
            quality_score=0.85
        )
    )





