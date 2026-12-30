"""Main research agent class that orchestrates all components."""

import os
from typing import Optional, Dict, Any
import structlog
from ..models.data_models import (
    ResearchQuery, ResearchSummary, ResearchScope, OutputFormat,
    Finding, Citation, GenerationMetadata
)
from ..llm.language_model_manager import LanguageModelManager
from ..rag.rag_system import RAGSystem
from ..tools.web_search import WebSearchTool
from ..tools.content_extractor import ContentExtractor
from .core import ResearchAgentCore
from .deep_research_system import DeepResearchOrchestrator
from datetime import datetime
from ..agent.base_agent import AgentResult # Need this for conversion

from guardrails_config import check_input_security

# Optional LangGraph engine
try:
    from secured_graph import secured_app
except ImportError:
    secured_app = None

logger = structlog.get_logger(__name__)


class ResearchAgent:
    """Main research agent that provides a simple interface for conducting research."""
    
    def __init__(
        self,
        llm_manager: Optional[LanguageModelManager] = None,
        rag_system: Optional[RAGSystem] = None,
        web_search_tool: Optional[WebSearchTool] = None,
        content_extractor: Optional[ContentExtractor] = None
    ):
        """Initialize research agent.
        
        Args:
            llm_manager: Language model manager. If None, creates default.
            rag_system: RAG system. If None, creates default.
            web_search_tool: Web search tool. If None, creates default.
            content_extractor: Content extractor. If None, creates default.
        """
        # Initialize components with defaults if not provided
        self.llm_manager = llm_manager or LanguageModelManager.create_default()
        self.rag_system = rag_system or RAGSystem()
        self.web_search_tool = web_search_tool or WebSearchTool()
        self.content_extractor = content_extractor or ContentExtractor(self.llm_manager)
        
        # Initialize core agent (legacy)
        self.core = ResearchAgentCore(
            llm_manager=self.llm_manager,
            rag_system=self.rag_system,
            web_search_tool=self.web_search_tool,
            content_extractor=self.content_extractor
        )
        
        # Initialize deep research orchestrator (7 agents, 30-50+ docs)
        self.deep_research = DeepResearchOrchestrator(
            llm_manager=self.llm_manager,
            web_search_tool=self.web_search_tool,
            content_extractor=self.content_extractor
        )
        
        # Use deep research by default
        self.use_deep_research = True
        # The multi-agent pipeline is the default. Set RESEARCH_ENGINE=langgraph
        # to use the two-agent LangGraph graph in secured_graph.py instead.
        self.use_industrial_engine = os.getenv("RESEARCH_ENGINE", "").lower() == "langgraph"
        
        logger.info("Research agent initialized",
                    engine="langgraph" if self.use_industrial_engine else "multi-agent")
    
    async def research(
        self,
        query: str,
        scope: ResearchScope = ResearchScope.MEDIUM,
        max_sources: int = 10,
        output_format: OutputFormat = OutputFormat.MARKDOWN
    ) -> ResearchSummary:
        """Conduct research on a given query using multi-agent system.
        
        Args:
            query: Research query string.
            scope: Scope of research (narrow, medium, comprehensive).
            max_sources: Maximum number of sources to gather.
            output_format: Desired output format.
            
        Returns:
            Complete research summary.
        """
        try:
            if self.use_industrial_engine and secured_app:
                logger.info("Starting INDUSTRIAL LangGraph research", query=query)
                from langchain_core.messages import HumanMessage
                
                # Run the LangGraph app
                config = {"configurable": {"thread_id": "streamlit-session-" + str(datetime.now().timestamp())}}
                state = await secured_app.ainvoke(
                    {"messages": [HumanMessage(content=query)]},
                    config
                )
                
                # Extract results
                last_message = state['messages'][-1]
                security_flag = state.get("security_flag", False)
                
                if security_flag:
                    return ResearchSummary(
                        executive_summary=last_message.content,
                        key_findings=[],
                        detailed_analysis=last_message.content,
                        citations=[],
                        confidence_scores={"overall": 0.0},
                        generation_metadata=GenerationMetadata(
                            processing_time_seconds=0,
                            sources_processed=0,
                            quality_score=0.0
                        ),
                        specialized_analysis={}
                    )
                
                # Extract actual citations and findings from messages
                citations = []
                sources_processed = 0
                
                from langchain_core.messages import ToolMessage
                import json
                
                for msg in state['messages']:
                    if isinstance(msg, ToolMessage):
                        sources_processed += 1
                        try:
                            content = json.loads(msg.content)
                            if isinstance(content, list): # From web_search_tool
                                for item in content:
                                    if 'url' in item:
                                        citations.append(Citation(
                                            source_url=item['url'],
                                            title=item.get('title', 'Web Source'),
                                            author=None,
                                            access_date=datetime.now(),
                                            credibility_score=item.get('credibility', 0.8)
                                        ))
                        except:
                            pass
                
                # Mock a result for UI compatibility
                return ResearchSummary(
                    executive_summary=last_message.content,
                    key_findings=[Finding(
                        title="Key Finding", 
                        description=last_message.content[:500],
                        supporting_sources=[c.source_url for c in citations[:3]],
                        confidence_score=0.9
                    )],
                    detailed_analysis=last_message.content,
                    citations=citations,
                    confidence_scores={"overall": 0.9},
                    generation_metadata=GenerationMetadata(
                        processing_time_seconds=10,
                        sources_processed=sources_processed,
                        quality_score=0.9,
                        model_used=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
                    ),
                    specialized_analysis={}
                )

            logger.info("Starting DEEP research", query=query, scope=scope.value)

            # The LangGraph engine has its own guardrail node; apply the same check here
            security_check = check_input_security(query)
            if not security_check.is_safe:
                return ResearchSummary(
                    executive_summary=f"SECURITY ALERT: {security_check.reason}",
                    key_findings=[],
                    detailed_analysis=f"SECURITY ALERT: {security_check.reason}",
                    citations=[],
                    confidence_scores={"overall": 0.0},
                    generation_metadata=GenerationMetadata(
                        processing_time_seconds=0,
                        sources_processed=0,
                        quality_score=0.0
                    ),
                    specialized_analysis={}
                )
            
            if self.use_deep_research:
                # Use deep research pipeline (7 agents, 30-50+ docs)
                result = await self.deep_research.run_deep_research(query, scope)
                
                if not result.get("success"):
                    raise Exception(result.get("error", "Deep research pipeline failed"))
                
                # Store agent trace for UI
                self._last_agent_trace = result.get("agent_trace", [])
                self._last_pipeline_result = result
                
                # Convert to ResearchSummary
                summary = self._convert_to_summary_deep(result)
                
            else:
                # Legacy single-agent approach
                research_query = ResearchQuery(
                    query_text=query,
                    scope=scope,
                    max_sources=max_sources,
                    output_format=output_format
                )
                
                if not research_query.validate():
                    raise ValueError(f"Invalid query: {research_query.get_validation_error()}")
                
                summary = await self.core.process_research_query(research_query)
            
            logger.info("Research completed", query=query, sources=len(summary.citations))
            return summary
            
        except Exception as e:
            logger.error("Research failed", query=query, error=str(e))
            raise
    
    async def ingest_local_document(self, file_path: str) -> bool:
        """Ingest a local document (PDF) into the RAG system.
        
        Args:
            file_path: Path to the document.
            
        Returns:
            True if ingestion was successful, False otherwise.
        """
        try:
            logger.info("Ingesting local document", file_path=file_path)
            
            # Extract content based on file extension
            if file_path.lower().endswith('.pdf'):
                content = await self.content_extractor.extract_text_from_pdf(file_path)
            else:
                # Basic text extraction for other formats
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
                    import os
                    from ..models.data_models import ExtractedContent, ContentType
                    content = ExtractedContent(
                        text=text,
                        metadata={"title": os.path.basename(file_path)},
                        source_url=f"file://{file_path}",
                        extraction_quality=0.7,
                        content_type=ContentType.OTHER,
                        token_count=len(text.split())
                    )
            
            if not content:
                return False
                
            # Store in RAG
            stored_ids = self.rag_system.store_content(content)
            return len(stored_ids) > 0
            
        except Exception as e:
            logger.error("Failed to ingest local document", file_path=file_path, error=str(e))
            return False

    def _convert_to_summary_deep(self, result: Dict[str, Any]) -> ResearchSummary:
        """Convert deep research result to ResearchSummary."""
        synthesis = result.get("synthesis", {})
        quality = result.get("quality", {})
        cross_ref = result.get("cross_reference", {})
        
        # Get executive summary - use full text, don't truncate
        exec_summary = synthesis.get("executive_summary", "")
        if not exec_summary or len(exec_summary) < 100:
            # Fallback to raw report if executive summary is too short
            raw_report = synthesis.get("raw_report", "")
            if raw_report:
                # Extract executive summary section from raw report
                if "EXECUTIVE SUMMARY" in raw_report.upper():
                    parts = raw_report.split("##")
                    for part in parts:
                        if "EXECUTIVE SUMMARY" in part.upper() or "SUMMARY" in part.upper():
                            exec_summary = part.replace("EXECUTIVE SUMMARY", "").strip()[:2000]
                            break
                if not exec_summary:
                    exec_summary = raw_report[:1500]
        
        # Build findings from major findings
        findings = []
        for f in synthesis.get("major_findings", []):
            if isinstance(f, dict):
                findings.append(Finding(
                    title=f.get("finding", "Finding")[:100],
                    description=f.get("finding", "") + f"\n\nEvidence: {f.get('evidence', '')}",
                    supporting_sources=[f.get("source_url", "")] if f.get("source_url") else [],
                    confidence_score=f.get("confidence", 0.8)
                ))
        
        # Add insights - always include them for more comprehensive output
        for insight in result.get("insights", [])[:15]:
            if isinstance(insight, dict) and len(findings) < 20:
                    findings.append(Finding(
                        title=insight.get("point", "Insight")[:100],
                        description=insight.get("point", "") + f"\n\nEvidence: {insight.get('evidence', '')}",
                        supporting_sources=[insight.get("source_url", "")],
                        confidence_score=insight.get("confidence", 0.75)
                    ))
        
        # Build citations from sources
        citations = []
        for src in result.get("sources", []):
            citations.append(Citation(
                source_url=src.get("url", ""),
                title=src.get("title", "Untitled"),
                author=None,
                access_date=datetime.now(),
                credibility_score=0.7
            ))
        
        # Quality scores
        scores = quality.get("scores", {})
        quality_score = scores.get("overall", 0.75)
        
        return ResearchSummary(
            executive_summary=synthesis.get("executive_summary", "Research completed."),
            key_findings=findings,
            detailed_analysis=synthesis.get("raw_report", synthesis.get("detailed_analysis", "")),
            citations=citations,
            confidence_scores={
                "overall": quality_score,
                "depth": scores.get("depth", 0.75),
                "breadth": scores.get("breadth", 0.75),
                "insights": scores.get("insights", 0.75),
                "completeness": scores.get("completeness", 0.75)
            },
            generation_metadata=GenerationMetadata(
                processing_time_seconds=result.get("total_time", 0),
                sources_processed=result.get("search_stats", {}).get("unique_documents", len(citations)),
                quality_score=quality_score,
                model_used=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
            ),
            specialized_analysis=result.get("specialized_analysis", {})
        )
    
    def get_last_agent_trace(self) -> list:
        """Get the agent trace from the last research."""
        return getattr(self, '_last_agent_trace', [])
    
    def get_last_pipeline_result(self) -> Dict[str, Any]:
        """Get the full pipeline result from the last research."""
        return getattr(self, '_last_pipeline_result', {})
    
    async def quick_research(self, query: str, max_sources: int = 5) -> ResearchSummary:
        """Conduct quick research with minimal scope.
        
        Args:
            query: Research query string.
            max_sources: Maximum number of sources (default: 5).
            
        Returns:
            Research summary.
        """
        return await self.research(
            query=query,
            scope=ResearchScope.NARROW,
            max_sources=max_sources
        )
    
    async def comprehensive_research(self, query: str, max_sources: int = 20) -> ResearchSummary:
        """Conduct comprehensive research with broad scope.
        
        Args:
            query: Research query string.
            max_sources: Maximum number of sources (default: 20).
            
        Returns:
            Research summary.
        """
        return await self.research(
            query=query,
            scope=ResearchScope.COMPREHENSIVE,
            max_sources=max_sources
        )
    
    def get_system_status(self) -> dict:
        """Get status of all system components.
        
        Returns:
            Dictionary with system status information.
        """
        try:
            return {
                "llm_manager": {
                    "primary_available": self.llm_manager.primary.is_available(),
                    "fallback_count": len(self.llm_manager.fallbacks),
                    "current_cost": self.llm_manager.current_cost,
                    "budget_remaining": self.llm_manager.check_budget_remaining()
                },
                "web_search": {
                    "available_apis": self.web_search_tool.get_available_apis(),
                    "total_apis": len(self.web_search_tool.apis)
                },
                "rag_system": self.rag_system.get_knowledge_base_stats(),
                "content_extractor": {
                    "available": True,
                    "llm_integration": self.content_extractor.llm_manager is not None
                }
            }
        except Exception as e:
            logger.error("Failed to get system status", error=str(e))
            return {"error": str(e)}
    
    def reset_session(self) -> None:
        """Reset the current research session."""
        try:
            self.core.context.clear_session()
            self.llm_manager.reset_usage()
            logger.info("Research session reset")
        except Exception as e:
            logger.error("Failed to reset session", error=str(e))
    
    def get_usage_summary(self) -> dict:
        """Get usage summary for the current session.
        
        Returns:
            Dictionary with usage statistics.
        """
        try:
            llm_usage = self.llm_manager.get_usage_summary()
            
            return {
                "llm_usage": llm_usage,
                "session_info": {
                    "session_id": self.core.context.session_id,
                    "queries_processed": len(self.core.context.search_history),
                    "content_retrieved": len(self.core.context.retrieved_content),
                    "reasoning_steps": len(self.core.context.reasoning_trace)
                }
            }
        except Exception as e:
            logger.error("Failed to get usage summary", error=str(e))
            return {"error": str(e)}
    
    async def cleanup(self) -> None:
        """Clean up resources."""
        try:
            if hasattr(self.content_extractor, 'close'):
                await self.content_extractor.close()
            logger.info("Research agent cleanup completed")
        except Exception as e:
            logger.error("Failed to cleanup research agent", error=str(e))