"""Tests for data models."""

import pytest
from datetime import datetime
from autonomous_research_agent.models.data_models import (
    ResearchQuery, ResearchScope, OutputFormat, SearchResult, 
    ExtractedContent, ContentType, Citation, CitationStyle
)


class TestResearchQuery:
    """Test ResearchQuery model."""
    
    def test_valid_query(self):
        """Test valid research query."""
        query = ResearchQuery(
            query_text="artificial intelligence in healthcare",
            scope=ResearchScope.MEDIUM,
            max_sources=10
        )
        
        assert query.validate() is True
        assert query.get_validation_error() is None
    
    def test_invalid_short_query(self):
        """Test invalid short query."""
        query = ResearchQuery(
            query_text="AI",
            scope=ResearchScope.MEDIUM,
            max_sources=10
        )
        
        assert query.validate() is False
        assert "at least 3 characters" in query.get_validation_error()
    
    def test_invalid_max_sources(self):
        """Test invalid max sources."""
        query = ResearchQuery(
            query_text="artificial intelligence",
            scope=ResearchScope.MEDIUM,
            max_sources=0
        )
        
        assert query.validate() is False
        assert "between 1 and 100" in query.get_validation_error()


class TestSearchResult:
    """Test SearchResult model."""
    
    def test_search_result_validation(self):
        """Test search result validation."""
        result = SearchResult(
            url="https://example.com",
            title="Test Article",
            snippet="This is a test snippet",
            source_credibility=1.5,  # Should be clamped to 1.0
            relevance_score=-0.5,    # Should be clamped to 0.0
            access_date=datetime.now(),
            api_source="google"
        )
        
        assert result.source_credibility == 1.0
        assert result.relevance_score == 0.0


class TestExtractedContent:
    """Test ExtractedContent model."""
    
    def test_token_count_calculation(self):
        """Test automatic token count calculation."""
        content = ExtractedContent(
            text="This is a test content with multiple words",
            metadata={},
            source_url="https://example.com",
            extraction_quality=0.8,
            content_type=ContentType.ARTICLE,
            token_count=-1  # Should be auto-calculated
        )
        
        assert content.token_count > 0
        assert content.token_count == len(content.text.split())


class TestCitation:
    """Test Citation model."""
    
    def test_apa_citation_format(self):
        """Test APA citation formatting."""
        citation = Citation(
            source_url="https://example.com/article",
            title="Test Article",
            author="John Doe",
            access_date=datetime(2024, 1, 15),
            credibility_score=0.8,
            citation_style=CitationStyle.APA
        )
        
        formatted = citation.format_citation()
        assert "John Doe" in formatted
        assert "(2024)" in formatted
        assert "Test Article" in formatted
        assert "https://example.com/article" in formatted


if __name__ == "__main__":
    pytest.main([__file__])