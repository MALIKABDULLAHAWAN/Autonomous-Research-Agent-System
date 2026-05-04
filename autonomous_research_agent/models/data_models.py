"""Core data models for the autonomous research agent system."""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
import numpy as np


class ResearchScope(Enum):
    """Defines the scope of research to be conducted."""
    NARROW = "narrow"
    MEDIUM = "medium"
    COMPREHENSIVE = "comprehensive"


class OutputFormat(Enum):
    """Supported output formats for research summaries."""
    MARKDOWN = "markdown"
    JSON = "json"
    PDF = "pdf"
    HTML = "html"


class ContentType(Enum):
    """Types of content that can be extracted."""
    ARTICLE = "article"
    BLOG_POST = "blog_post"
    ACADEMIC_PAPER = "academic_paper"
    NEWS = "news"
    DOCUMENTATION = "documentation"
    OTHER = "other"


class CitationStyle(Enum):
    """Academic citation styles supported."""
    APA = "apa"
    MLA = "mla"
    CHICAGO = "chicago"
    IEEE = "ieee"


@dataclass
class ResearchQuery:
    """Represents a research query submitted by the user."""
    query_text: str
    scope: ResearchScope = ResearchScope.MEDIUM
    max_sources: int = 10
    output_format: OutputFormat = OutputFormat.MARKDOWN
    timestamp: datetime = field(default_factory=datetime.now)

    
    def validate(self) -> bool:
        """Validate the research query format."""
        if not self.query_text or len(self.query_text.strip()) < 3:
            return False
        if self.max_sources < 1 or self.max_sources > 100:
            return False
        return True
    
    def get_validation_error(self) -> Optional[str]:
        """Get specific validation error message."""
        if not self.query_text or len(self.query_text.strip()) < 3:
            return "Query text must be at least 3 characters long"
        if self.max_sources < 1 or self.max_sources > 100:
            return "Max sources must be between 1 and 100"
        return None


@dataclass
class SearchResult:
    """Represents a search result from web search APIs."""
    url: str
    title: str
    snippet: str
    source_credibility: float
    relevance_score: float
    access_date: datetime
    api_source: str
    
    def __post_init__(self) -> None:
        """Validate search result data after initialization."""
        self.source_credibility = max(0.0, min(1.0, self.source_credibility))
        self.relevance_score = max(0.0, min(1.0, self.relevance_score))


@dataclass
class ExtractedContent:
    """Represents content extracted from a web source."""
    text: str
    metadata: Dict[str, Any]
    source_url: str
    extraction_quality: float
    content_type: ContentType
    token_count: int
    
    def __post_init__(self) -> None:
        """Validate extracted content after initialization."""
        self.extraction_quality = max(0.0, min(1.0, self.extraction_quality))
        if self.token_count < 0:
            self.token_count = len(self.text.split())


@dataclass
class TextChunk:
    """Represents a chunk of text for RAG system storage."""
    content: str
    embedding: Optional[np.ndarray]
    source_metadata: Dict[str, Any]
    chunk_id: str
    semantic_tags: List[str] = field(default_factory=list)
    
    def __post_init__(self) -> None:
        """Generate chunk ID if not provided."""
        if not self.chunk_id:
            import hashlib
            self.chunk_id = hashlib.md5(self.content.encode()).hexdigest()[:16]


@dataclass
class Citation:
    """Represents a citation for a research source."""
    source_url: str
    title: str
    author: Optional[str]
    access_date: datetime
    credibility_score: float
    citation_style: CitationStyle = CitationStyle.APA
    
    def format_citation(self) -> str:
        """Format the citation according to the specified style."""
        if self.citation_style == CitationStyle.APA:
            author_part = f"{self.author}. " if self.author else ""
            date_part = f"({self.access_date.year}). "
            return f"{author_part}{date_part}{self.title}. Retrieved from {self.source_url}"
        # Add other citation styles as needed
        return f"{self.title}. {self.source_url}"



@dataclass
class Finding:
    """Represents a key finding from research analysis."""
    title: str
    description: str
    supporting_sources: List[str]
    confidence_score: float
    category: str = "general"
    
    def __post_init__(self) -> None:
        """Validate finding data."""
        self.confidence_score = max(0.0, min(1.0, self.confidence_score))


@dataclass
class GenerationMetadata:
    """Metadata about the research summary generation process."""
    generation_time: datetime = field(default_factory=datetime.now)
    model_used: str = "groq-llama3-8b-8192"
    total_tokens: int = 0
    processing_time_seconds: float = 0.0
    sources_processed: int = 0
    quality_score: float = 0.0


@dataclass
class ResearchSummary:
    """Complete research summary with findings and metadata."""
    executive_summary: str
    key_findings: List[Finding]
    detailed_analysis: str
    citations: List[Citation]
    confidence_scores: Dict[str, float]
    generation_metadata: GenerationMetadata
    specialized_analysis: Optional[Dict[str, Any]] = None

    
    def get_total_sources(self) -> int:
        """Get the total number of unique sources cited."""
        return len(set(citation.source_url for citation in self.citations))
    
    def get_average_confidence(self) -> float:
        """Calculate average confidence score across all findings."""
        if not self.key_findings:
            return 0.0
        return sum(f.confidence_score for f in self.key_findings) / len(self.key_findings)


@dataclass
class GuardrailResult:
    """Represents the results of an LLM guardrail check."""
    is_safe: bool
    reason: Optional[str] = None
    jailbreak_type: Optional[str] = None


@dataclass
class AgentContext:
    """Maintains the context and state of the research agent."""
    current_query: Optional[ResearchQuery] = None
    search_history: List[Dict[str, Any]] = field(default_factory=list)
    retrieved_content: List[ExtractedContent] = field(default_factory=list)
    reasoning_trace: List[str] = field(default_factory=list)
    tool_usage_log: List[Dict[str, Any]] = field(default_factory=list)
    performance_metrics: Dict[str, float] = field(default_factory=dict)
    session_id: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def add_reasoning_step(self, step: str) -> None:
        """Add a reasoning step to the trace."""
        timestamp = datetime.now().isoformat()
        self.reasoning_trace.append(f"[{timestamp}] {step}")
    
    def log_tool_usage(self, tool_name: str, success: bool, details: Dict[str, Any]) -> None:
        """Log tool usage for performance tracking."""
        self.tool_usage_log.append({
            "timestamp": datetime.now().isoformat(),
            "tool": tool_name,
            "success": success,
            "details": details
        })
    
    def clear_session(self) -> None:
        """Clear the current session data."""
        self.current_query = None
        self.search_history.clear()
        self.retrieved_content.clear()
        self.reasoning_trace.clear()
        self.tool_usage_log.clear()
        self.performance_metrics.clear()
        self.session_id = datetime.now().isoformat()