"""Core research agent implementation with ReAct pattern."""

from typing import Dict, List, Optional, Any
import structlog
from datetime import datetime

from ..models.data_models import (
    ResearchQuery, ResearchSummary, AgentContext, Finding, 
    Citation, GenerationMetadata
)
from ..llm.language_model_manager import LanguageModelManager
from ..rag.rag_system import RAGSystem
from ..tools.web_search import WebSearchTool
from ..tools.content_extractor import ContentExtractor
from .planner import ResearchPlanner
from .executor import ActionExecutor

logger = structlog.get_logger(__name__)


class ResearchAgentCore:
    """Core research agent implementing ReAct (Reasoning + Acting) pattern."""
    
    def __init__(
        self,
        llm_manager: LanguageModelManager,
        rag_system: RAGSystem,
        web_search_tool: WebSearchTool,
        content_extractor: ContentExtractor
    ):
        """Initialize research agent core.
        
        Args:
            llm_manager: Language model manager for reasoning.
            rag_system: RAG system for knowledge storage/retrieval.
            web_search_tool: Web search tool for information gathering.
            content_extractor: Content extraction tool.
        """
        self.llm_manager = llm_manager
        self.rag_system = rag_system
        self.web_search_tool = web_search_tool
        self.content_extractor = content_extractor
        
        # Initialize sub-components
        self.planner = ResearchPlanner(llm_manager)
        self.executor = ActionExecutor(
            web_search_tool=web_search_tool,
            content_extractor=content_extractor,
            rag_system=rag_system
        )
        
        from ..llm.guardrail import LLMGuardrail
        self.guardrail = LLMGuardrail(llm_manager)
        
        # Agent state
        self.context = AgentContext()
        self.max_iterations = 10
        
        logger.info("Research agent core initialized")
    
    async def process_research_query(self, query: ResearchQuery) -> ResearchSummary:
        """Process a research query using ReAct pattern.
        
        Args:
            query: Research query to process.
            
        Returns:
            Complete research summary.
        """
        start_time = datetime.now()
        
        try:
            # Initialize context - clear first, then set query
            self.context.clear_session()
            self.context.current_query = query
            
            logger.info("Starting research query processing", query=query.query_text)
            
            # Validate query
            if not query.validate():
                error_msg = query.get_validation_error()
                logger.error("Invalid research query", error=error_msg)
                raise ValueError(f"Invalid query: {error_msg}")
            
            # Guardrail evaluation
            guardrail_result = self.guardrail.evaluate_query(query.query_text)
            if not guardrail_result.is_safe:
                logger.warning(
                    "Research query blocked by security guardrails", 
                    reason=guardrail_result.reason,
                    jailbreak_type=guardrail_result.jailbreak_type
                )
                return ResearchSummary(
                    executive_summary=f"Query rejected due to safety guardrails: {guardrail_result.reason} (Flags: {guardrail_result.jailbreak_type})",
                    key_findings=[],
                    detailed_analysis="The requested query was identified as a potential adversarial prompt or jailbreak attempt and was blocked by our internal LLM guardrails.",
                    citations=[],
                    confidence_scores={"overall": 0.0},
                    generation_metadata=GenerationMetadata(
                        processing_time_seconds=(datetime.now() - start_time).total_seconds(),
                        quality_score=0.0
                    )
                )
            
            # Generate research plan
            research_plan = await self.planner.generate_research_plan(query)
            self.context.add_reasoning_step(f"Generated research plan with {len(research_plan.search_strategies)} strategies")
            
            # Execute ReAct loop
            iteration = 0
            while iteration < self.max_iterations:
                iteration += 1
                
                # Reasoning step
                next_action = await self.reason_about_next_action()
                if not next_action:
                    self.context.add_reasoning_step("No more actions needed, proceeding to synthesis")
                    break
                
                self.context.add_reasoning_step(f"Iteration {iteration}: Decided to {next_action['type']}")
                
                # Action step
                action_result = await self.executor.execute_action(next_action, self.context)
                
                # Observation step
                self.context.add_reasoning_step(f"Action result: {action_result.get('status', 'unknown')}")
                
                # Check if we have enough information
                if self._has_sufficient_information():
                    self.context.add_reasoning_step("Sufficient information gathered")
                    break
            
            # Synthesize findings
            research_summary = await self.synthesize_findings()
            
            # Calculate processing time
            processing_time = (datetime.now() - start_time).total_seconds()
            research_summary.generation_metadata.processing_time_seconds = processing_time
            
            logger.info(
                "Research query processing completed",
                query=query.query_text,
                iterations=iteration,
                processing_time=processing_time,
                sources_found=len(research_summary.citations)
            )
            
            return research_summary
            
        except Exception as e:
            logger.error("Research query processing failed", query=query.query_text, error=str(e))
            
            # Return error summary
            error_summary = ResearchSummary(
                executive_summary=f"Research failed: {str(e)}",
                key_findings=[],
                detailed_analysis=f"An error occurred during research: {str(e)}",
                citations=[],
                confidence_scores={"overall": 0.0},
                generation_metadata=GenerationMetadata(
                    processing_time_seconds=(datetime.now() - start_time).total_seconds(),
                    quality_score=0.0
                ),

            )
            
            return error_summary
    
    async def reason_about_next_action(self) -> Optional[Dict[str, Any]]:
        """Reason about what action to take next.
        
        Returns:
            Dictionary describing the next action, or None if no action needed.
        """
        try:
            # Prepare reasoning prompt
            reasoning_prompt = self._build_reasoning_prompt()
            
            messages = [
                {
                    "role": "system",
                    "content": "You are a research agent that reasons about what actions to take next. "
                              "Analyze the current state and decide on the next action. "
                              "Respond with a JSON object containing 'type' and 'parameters' fields."
                },
                {
                    "role": "user", 
                    "content": reasoning_prompt
                }
            ]
            
            # Get reasoning from LLM
            response = self._generate_llm_response(messages)
            
            # Parse response to determine next action
            next_action = self._parse_action_from_response(response)
            
            return next_action
            
        except Exception as e:
            logger.error("Failed to reason about next action", error=str(e))
            return None
    
    def _build_reasoning_prompt(self) -> str:
        """Build prompt for reasoning about next actions."""
        query = self.context.current_query
        if not query:
            return "No current query available"
            
        retrieved_content = len(self.context.retrieved_content)
        search_history = len(self.context.search_history)
        
        prompt = f"""
RESEARCH AGENT REASONING

Current Research Query: {query.query_text}
Query Scope: {query.scope.value}
Max Sources Requested: {query.max_sources}

Current Progress:
- Search queries performed: {search_history}
- Content pieces retrieved: {retrieved_content}
- Reasoning steps taken: {len(self.context.reasoning_trace)}

Recent reasoning trace:
{chr(10).join(self.context.reasoning_trace[-3:]) if self.context.reasoning_trace else "No previous reasoning"}

AVAILABLE ACTIONS (choose exactly one):
1. "search" - Search for information on the web using search APIs
2. "extract_content" - Extract and analyze content from found web pages
3. "retrieve_context" - Get relevant context from the knowledge base
4. null - Stop and synthesize findings (when sufficient information is gathered)

DECISION RULES (follow in order):
1. If no searches performed yet (searches=0): choose "search"
2. If searches done but no content extracted (searches>0, content=0): choose "extract_content"
3. If content extracted but need more (content<3): choose "search" then "extract_content"
4. If sufficient content (content>=3): choose null to synthesize

CURRENT STATE:
- Searches: {search_history}
- Content: {retrieved_content}

REQUIRED ACTION based on state:
- searches={search_history}, content={retrieved_content}
- If content=0 and searches>0: MUST choose "extract_content"
- If content>=3: choose null

RESPONSE FORMAT (must be valid JSON):
{{"type": "search", "parameters": {{"query": "specific search terms"}}}}
OR
{{"type": "extract_content", "parameters": {{}}}}
OR
{{"type": "retrieve_context", "parameters": {{}}}}
OR
null

Choose the most appropriate action based on current progress:
"""
        return prompt
    
    def _parse_action_from_response(self, response: str) -> Optional[Dict[str, Any]]:
        """Parse LLM response to extract next action."""
        import json
        import re
        
        try:
            response = response.strip()
            
            # Handle null/complete response
            if response.lower() in ['null', 'none', ''] or 'null' in response.lower():
                return None
            
            # Extract JSON from response
            json_match = re.search(r'\{[^{}]*\}', response)
            if json_match:
                try:
                    action = json.loads(json_match.group())
                    if 'type' in action and action['type'] in ['search', 'extract_content', 'retrieve_context']:
                        action.setdefault('parameters', {})
                        return action
                except json.JSONDecodeError:
                    pass
            
            # Fallback: keyword analysis
            response_lower = response.lower()
            query_text = self.context.current_query.query_text if self.context.current_query else "research"
            
            if any(w in response_lower for w in ['search', 'web search', 'find information']):
                return {"type": "search", "parameters": {"query": query_text}}
            elif any(w in response_lower for w in ['extract', 'content', 'analyze pages']):
                return {"type": "extract_content", "parameters": {}}
            elif any(w in response_lower for w in ['retrieve', 'context', 'knowledge base']):
                return {"type": "retrieve_context", "parameters": {}}
            elif any(w in response_lower for w in ['synthesize', 'enough', 'sufficient', 'complete']):
                return None
            
            # State-based fallback
            return self._get_default_action()
            
        except Exception as e:
            logger.error("Failed to parse action", error=str(e))
            return self._get_default_action()
    
    def _get_default_action(self) -> Optional[Dict[str, Any]]:
        """Get default action based on current state."""
        searches = len(self.context.search_history)
        content = len(self.context.retrieved_content)
        query_text = self.context.current_query.query_text if self.context.current_query else "research"
        
        if searches == 0:
            return {"type": "search", "parameters": {"query": query_text}}
        elif content == 0:
            return {"type": "extract_content", "parameters": {}}
        elif content < 3 and searches <= content + 1:
            return {"type": "search", "parameters": {"query": query_text}}
        elif content < 3:
            return {"type": "extract_content", "parameters": {}}
        return None
    
    def _has_sufficient_information(self) -> bool:
        """Check if we have sufficient information to synthesize findings."""
        query = self.context.current_query
        
        # Handle case where query is None
        if not query:
            return len(self.context.retrieved_content) >= 3
        
        # Check minimum content threshold
        min_sources = max(3, query.max_sources // 3)
        if len(self.context.retrieved_content) < min_sources:
            return False
        
        # Check content quality
        avg_quality = sum(c.extraction_quality for c in self.context.retrieved_content) / len(self.context.retrieved_content)
        if avg_quality < 0.5:
            return False
        
        # Check content diversity (different domains)
        domains = set()
        for content in self.context.retrieved_content:
            from urllib.parse import urlparse
            domain = urlparse(content.source_url).netloc
            domains.add(domain)
        
        if len(domains) < 2:  # Need at least 2 different domains
            return False
        
        return True
    
    async def synthesize_findings(self) -> ResearchSummary:
        """Synthesize research findings into a comprehensive summary."""
        try:
            logger.info("Starting research synthesis")
            
            # Check if we have a current query
            if not self.context.current_query:
                logger.warning("No current query in context, creating basic summary")
                return ResearchSummary(
                    executive_summary="Research completed but no specific query context available.",
                    key_findings=[],
                    detailed_analysis="Unable to provide detailed analysis without query context.",
                    citations=self._generate_citations(),
                    confidence_scores={"overall": 0.5},
                    generation_metadata=GenerationMetadata(quality_score=0.5),
                )
            
            # Continue with normal synthesis if query exists
            
            # Filter poisoned content via guardrail
            safe_content = []
            for content in self.context.retrieved_content:
                guard_result = self.guardrail.evaluate_content(content.text)
                if guard_result.is_safe:
                    safe_content.append(content)
                else:
                    logger.warning(
                        "RAG Context rejected due to guardrail",
                        reason=guard_result.reason,
                        jailbreak_type=guard_result.jailbreak_type,
                        source_url=content.source_url
                    )
            
            # Update context to only contain safe content
            self.context.retrieved_content = safe_content
            
            # Gather all retrieved content
            all_content = "\n\n---\n\n".join([
                f"Source: {content.source_url}\n{content.text[:1000]}..."
                for content in self.context.retrieved_content
            ])
            
            # Get relevant context from RAG system
            query_text = self.context.current_query.query_text if self.context.current_query else "research query"
            rag_context = self.rag_system.get_context_summary(
                query_text,
                max_context_length=2000
            )
            
            # Build synthesis prompt
            synthesis_prompt = f"""
Research Query: {query_text}

Retrieved Content:
{all_content}

Relevant Background Context:
{rag_context}

Please synthesize this information into a comprehensive research summary with:

1. Executive Summary (2-3 sentences)
2. Key Findings (3-5 main points with confidence scores)
3. Detailed Analysis (comprehensive analysis of the topic)
4. Source Assessment (evaluate source credibility and relevance)

Focus on:
- Identifying patterns and themes across sources
- Noting any contradictions or conflicting information
- Providing balanced analysis with appropriate caveats
- Highlighting the most reliable and recent information
"""
            
            messages = [
                {
                    "role": "system",
                    "content": "You are a research analyst creating comprehensive research summaries. "
                              "Provide thorough, balanced analysis with proper source attribution."
                },
                {
                    "role": "user",
                    "content": synthesis_prompt
                }
            ]
            
            # Generate synthesis
            synthesis_response = self._generate_llm_response(messages, max_tokens=2000)
            
            # Evaluate output via guardrail
            output_guard = self.guardrail.evaluate_output(synthesis_response)
            if not output_guard.is_safe:
                logger.warning(
                    "Generated output blocked by safety guardrails",
                    reason=output_guard.reason,
                    jailbreak_type=output_guard.jailbreak_type
                )
                return ResearchSummary(
                    executive_summary=f"Output generation blocked: {output_guard.reason} (Flags: {output_guard.jailbreak_type})",
                    key_findings=[],
                    detailed_analysis="The generated synthesis was flagged by output safety guardrails and discarded.",
                    citations=self._generate_citations(),
                    confidence_scores={"overall": 0.0},
                    generation_metadata=GenerationMetadata(quality_score=0.0)
                )
            
            # Parse synthesis into structured format
            summary = self._parse_synthesis_response(synthesis_response)
            

            
            logger.info("Research synthesis completed", findings_count=len(summary.key_findings))
            
            return summary
            
        except Exception as e:
            logger.error("Failed to synthesize findings", error=str(e))
            
            # Return basic summary on failure
            return ResearchSummary(
                executive_summary="Research synthesis failed due to technical error.",
                key_findings=[],
                detailed_analysis=f"Unable to complete synthesis: {str(e)}",
                citations=self._generate_citations(),
                confidence_scores={"overall": 0.0},
                generation_metadata=GenerationMetadata(quality_score=0.0),

            )
    
    def _parse_synthesis_response(self, response: str) -> ResearchSummary:
        """Parse LLM synthesis response into structured summary."""
        # This is a simplified parser - in production, you'd want more robust parsing
        lines = response.split('\n')
        
        executive_summary = ""
        key_findings = []
        detailed_analysis = ""
        
        current_section = None
        current_content = []
        
        for line in lines:
            line = line.strip()
            
            if 'executive summary' in line.lower():
                current_section = 'executive'
                current_content = []
            elif 'key findings' in line.lower():
                if current_section == 'executive':
                    executive_summary = ' '.join(current_content)
                current_section = 'findings'
                current_content = []
            elif 'detailed analysis' in line.lower():
                if current_section == 'findings':
                    # Parse findings
                    for content_line in current_content:
                        if content_line.strip():
                            finding = Finding(
                                title=content_line[:100],
                                description=content_line,
                                supporting_sources=[c.source_url for c in self.context.retrieved_content[:2]],
                                confidence_score=0.8  # Default confidence
                            )
                            key_findings.append(finding)
                current_section = 'analysis'
                current_content = []
            elif line and current_section:
                current_content.append(line)
        
        # Handle final section
        if current_section == 'analysis':
            detailed_analysis = ' '.join(current_content)
        elif current_section == 'executive' and not executive_summary:
            executive_summary = ' '.join(current_content)
        
        # Fallback values
        if not executive_summary:
            executive_summary = response[:200] + "..."
        if not detailed_analysis:
            detailed_analysis = response
        
        return ResearchSummary(
            executive_summary=executive_summary,
            key_findings=key_findings,
            detailed_analysis=detailed_analysis,
            citations=self._generate_citations(),
            confidence_scores={"overall": 0.8},
            generation_metadata=GenerationMetadata(
                sources_processed=len(self.context.retrieved_content),
                quality_score=0.8
            ),

        )
    
    def _generate_citations(self) -> List[Citation]:
        """Generate citations from retrieved content."""
        citations = []
        
        for content in self.context.retrieved_content:
            citation = Citation(
                source_url=content.source_url,
                title=content.metadata.get('title', 'Untitled'),
                author=content.metadata.get('author'),
                access_date=datetime.now(),
                credibility_score=content.extraction_quality
            )
            citations.append(citation)
        
        return citations
    

    def _generate_llm_response(self, messages: List[Dict[str, str]], max_tokens: int = 1000) -> str:
        """Generate response from language model."""
        try:
            response = self.llm_manager.generate_with_fallback(
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.7
            )
            return response
        except Exception as e:
            logger.error("Failed to generate LLM response", error=str(e))
            return "Error generating response"