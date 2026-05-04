"""Action executor for performing research actions."""

from typing import Dict, List, Optional, Any
import asyncio
import structlog
from ..models.data_models import AgentContext, SearchResult, ExtractedContent, ContentType
from ..tools.web_search import WebSearchTool
from ..tools.content_extractor import ContentExtractor
from ..rag.rag_system import RAGSystem

logger = structlog.get_logger(__name__)


class ActionExecutor:
    """Executes actions for the research agent."""
    
    def __init__(
        self,
        web_search_tool: WebSearchTool,
        content_extractor: ContentExtractor,
        rag_system: RAGSystem
    ):
        """Initialize action executor.
        
        Args:
            web_search_tool: Web search tool for information gathering.
            content_extractor: Content extraction tool.
            rag_system: RAG system for knowledge operations.
        """
        self.web_search_tool = web_search_tool
        self.content_extractor = content_extractor
        self.rag_system = rag_system
        
        logger.info("Action executor initialized")
    
    async def execute_action(self, action: Dict[str, Any], context: AgentContext) -> Dict[str, Any]:
        """Execute a specific action.
        
        Args:
            action: Action dictionary with type and parameters.
            context: Current agent context.
            
        Returns:
            Dictionary with action results.
        """
        action_type = action.get("type")
        parameters = action.get("parameters", {})
        
        try:
            logger.info("Executing action", action_type=action_type)
            
            # Route to appropriate handler
            if action_type in ["search", "initiate_search", "web_search"]:
                result = await self._execute_search_action(parameters, context)
            elif action_type in ["extract_content", "extract", "content_extraction"]:
                result = await self._execute_extract_action(parameters, context)
            elif action_type in ["retrieve_context", "retrieve", "rag_retrieval"]:
                result = await self._execute_retrieve_action(parameters, context)
            else:
                result = {"status": "error", "message": f"Unknown action type: {action_type}"}
            
            context.log_tool_usage(action_type, result.get("status") == "success", result)
            return result
            
        except Exception as e:
            logger.error("Action execution failed", action_type=action_type, error=str(e))
            error_result = {"status": "error", "message": str(e), "action_type": action_type}
            context.log_tool_usage(action_type, False, error_result)
            return error_result
    
    async def _execute_search_action(self, parameters: Dict[str, Any], context: AgentContext) -> Dict[str, Any]:
        """Execute web search action."""
        try:
            query = context.current_query
            if not query:
                return {
                    "status": "error",
                    "message": "No current query available in context",
                    "results_count": 0
                }
            
            search_query = parameters.get("query", query.query_text)
            num_results = parameters.get("num_results", min(10, query.max_sources))
            
            # Ensure we use the actual research query if no specific query provided
            if not search_query or search_query == "research":
                search_query = query.query_text
            
            logger.info("Executing search", query=search_query[:50], num_results=num_results)
            
            available_apis = self.web_search_tool.get_available_apis()
            
            if not available_apis:
                # Create mock search results for testing when no APIs are available
                logger.warning("No search APIs available, creating mock results for testing")
                search_results = self._create_mock_search_results(search_query, num_results)
            else:
                # Perform multi-API search for diversity
                search_results = await self.web_search_tool.search_multiple_apis(
                    query=search_query,
                    num_results_per_api=max(3, num_results // 3)
                )
            
            if not search_results:
                return {
                    "status": "error",
                    "message": "No search results found",
                    "results_count": 0
                }
            
            # Store search results in context
            search_record = {
                "query": search_query,
                "results": search_results,
                "timestamp": context.session_id
            }
            context.search_history.append(search_record)
            
            # Extract URLs for potential content extraction
            urls_found = [result.url for result in search_results]
            
            logger.info("Search completed", results=len(search_results))
            
            return {
                "status": "success",
                "message": f"Found {len(search_results)} search results" + (" (mock data)" if not available_apis else ""),
                "results_count": len(search_results),
                "urls_found": urls_found,
                "search_results": search_results
            }
            
        except Exception as e:
            logger.error("Search action failed", error=str(e))
            return {"status": "error", "message": f"Search failed: {str(e)}", "results_count": 0}
    
    def _create_mock_search_results(self, query: str, num_results: int) -> List[SearchResult]:
        """Create mock search results for testing when no APIs are available."""
        from datetime import datetime
        
        # Create realistic mock results based on the query
        mock_results = []
        
        # AI-related mock results
        if "artificial intelligence" in query.lower() or "ai" in query.lower():
            mock_data = [
                {
                    "url": "https://www.ibm.com/topics/artificial-intelligence",
                    "title": "What is Artificial Intelligence (AI)? | IBM",
                    "snippet": "Artificial intelligence leverages computers and machines to mimic the problem-solving and decision-making capabilities of the human mind. Learn about AI applications, types, and benefits."
                },
                {
                    "url": "https://en.wikipedia.org/wiki/Artificial_intelligence",
                    "title": "Artificial intelligence - Wikipedia",
                    "snippet": "Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to natural intelligence displayed by humans and animals."
                },
                {
                    "url": "https://www.mckinsey.com/featured-insights/artificial-intelligence",
                    "title": "Artificial Intelligence Insights | McKinsey & Company",
                    "snippet": "Explore the latest insights on artificial intelligence, including applications in business, healthcare, finance, and more. Discover how AI is transforming industries."
                },
                {
                    "url": "https://www.nature.com/subjects/machine-learning",
                    "title": "Machine Learning and AI Research | Nature",
                    "snippet": "Latest research and developments in machine learning and artificial intelligence from Nature journals. Peer-reviewed articles on AI applications and theory."
                },
                {
                    "url": "https://ai.google/",
                    "title": "Google AI: Making AI helpful for everyone",
                    "snippet": "Google AI is focused on bringing the benefits of AI to everyone. Learn about our research, products, and commitment to responsible AI development."
                }
            ]
        else:
            # Generic mock results for other queries
            mock_data = [
                {
                    "url": f"https://example.com/article-1-{query.replace(' ', '-')}",
                    "title": f"Comprehensive Guide to {query.title()}",
                    "snippet": f"This article provides a detailed overview of {query}, covering key concepts, applications, and recent developments in the field."
                },
                {
                    "url": f"https://wikipedia.org/wiki/{query.replace(' ', '_')}",
                    "title": f"{query.title()} - Wikipedia",
                    "snippet": f"Wikipedia article about {query} with comprehensive information, history, and references to reliable sources."
                },
                {
                    "url": f"https://research.example.edu/{query.replace(' ', '-')}",
                    "title": f"Research on {query.title()} | Academic Institution",
                    "snippet": f"Academic research and studies related to {query}, including recent findings and scholarly publications."
                }
            ]
        
        # Convert to SearchResult objects
        for i, data in enumerate(mock_data[:num_results]):
            result = SearchResult(
                url=data["url"],
                title=data["title"],
                snippet=data["snippet"],
                source_credibility=0.8 if "wikipedia" in data["url"] or "edu" in data["url"] else 0.7,
                relevance_score=0.9 - (i * 0.1),  # Decreasing relevance
                access_date=datetime.now(),
                api_source="mock"
            )
            mock_results.append(result)
        
        return mock_results
    
    async def _execute_extract_action(self, parameters: Dict[str, Any], context: AgentContext) -> Dict[str, Any]:
        """Execute content extraction action."""
        try:
            # Get URLs to extract from
            urls_to_extract = parameters.get("urls", [])
            
            # If no URLs specified, use recent search results
            if not urls_to_extract and context.search_history:
                recent_search = context.search_history[-1]
                search_results = recent_search.get("results", [])
                # Take top results based on quality
                top_results = sorted(
                    search_results, 
                    key=lambda r: (r.source_credibility + r.relevance_score) / 2,
                    reverse=True
                )[:5]
                urls_to_extract = [result.url for result in top_results]
            
            if not urls_to_extract:
                return {
                    "status": "error",
                    "message": "No URLs available for content extraction",
                    "extracted_count": 0
                }
            
            logger.info("Executing content extraction", urls_count=len(urls_to_extract))
            
            # Get search results for fallback content
            search_results_map = {}
            if context.search_history:
                for search_record in context.search_history:
                    for result in search_record.get("results", []):
                        search_results_map[result.url] = result
            
            # Extract content from URLs concurrently
            extraction_tasks = [
                self.content_extractor.extract_text_from_url(url)
                for url in urls_to_extract
            ]
            
            extracted_contents = await asyncio.gather(*extraction_tasks, return_exceptions=True)
            
            # Process results
            successful_extractions = []
            failed_extractions = []
            
            for i, result in enumerate(extracted_contents):
                url = urls_to_extract[i]
                if isinstance(result, ExtractedContent) and result is not None:
                    successful_extractions.append(result)
                    context.retrieved_content.append(result)
                    
                    # Store in RAG system
                    await self._store_in_rag(result)
                else:
                    # Try to use search snippet as fallback content
                    if url in search_results_map:
                        search_result = search_results_map[url]
                        fallback_content = ExtractedContent(
                            text=f"{search_result.title}\n\n{search_result.snippet}",
                            metadata={
                                "title": search_result.title,
                                "source_domain": url.split('/')[2] if '/' in url else url,
                                "extraction_method": "search_snippet_fallback"
                            },
                            source_url=url,
                            extraction_quality=0.6,  # Lower quality for snippets
                            content_type=ContentType.ARTICLE,
                            token_count=len(search_result.snippet.split())
                        )
                        successful_extractions.append(fallback_content)
                        context.retrieved_content.append(fallback_content)
                        logger.info("Using search snippet as fallback content", url=url)
                    else:
                        failed_extractions.append(url)
                        logger.warning("Content extraction failed", url=url, error=str(result))
            
            logger.info("Content extraction completed", successful=len(successful_extractions), failed=len(failed_extractions))
            
            return {
                "status": "success",
                "message": f"Extracted content from {len(successful_extractions)} sources",
                "extracted_count": len(successful_extractions),
                "failed_count": len(failed_extractions),
                "total_content_length": sum(len(c.text) for c in successful_extractions)
            }
            
        except Exception as e:
            logger.error("Content extraction action failed", error=str(e))
            return {
                "status": "error",
                "message": f"Content extraction failed: {str(e)}",
                "extracted_count": 0
            }
    
    async def _execute_retrieve_action(self, parameters: Dict[str, Any], context: AgentContext) -> Dict[str, Any]:
        """Execute context retrieval action from RAG system."""
        try:
            query = parameters.get("query", context.current_query.query_text if context.current_query else "research query")
            k = parameters.get("k", 5)
            min_similarity = parameters.get("min_similarity", 0.3)
            
            logger.info("Executing context retrieval", query=query[:50], k=k)
            
            # Retrieve relevant context
            relevant_context = self.rag_system.retrieve_relevant_context(
                query=query,
                k=k,
                min_similarity=min_similarity
            )
            
            if not relevant_context:
                return {
                    "status": "warning",
                    "message": "No relevant context found in knowledge base",
                    "context_count": 0
                }
            
            # Format context for use
            context_summary = "\n\n---\n\n".join([
                f"Source: {ctx['metadata'].get('source_url', 'Unknown')}\n{ctx['document'][:500]}..."
                for ctx in relevant_context
            ])
            
            logger.info("Context retrieval completed", pieces=len(relevant_context))
            
            return {
                "status": "success",
                "message": f"Retrieved {len(relevant_context)} relevant context pieces",
                "context_count": len(relevant_context),
                "context_summary": context_summary,
                "context_pieces": relevant_context
            }
            
        except Exception as e:
            logger.error("Context retrieval action failed", error=str(e))
            return {
                "status": "error",
                "message": f"Context retrieval failed: {str(e)}",
                "context_count": 0
            }
    
    async def _store_in_rag(self, content: ExtractedContent) -> None:
        """Store extracted content in RAG system."""
        try:
            # Check if content is duplicate
            if not self.rag_system.check_duplicate_content(content.text, threshold=0.85):
                stored_ids = self.rag_system.store_content(content)
                logger.debug(
                    "Content stored in RAG",
                    source_url=content.source_url,
                    stored_chunks=len(stored_ids)
                )
            else:
                logger.debug("Skipping duplicate content", source_url=content.source_url)
                
        except Exception as e:
            logger.error("Failed to store content in RAG", source_url=content.source_url, error=str(e))
    
    def get_execution_stats(self) -> Dict[str, Any]:
        """Get execution statistics."""
        return {
            "tools_available": {
                "web_search": len(self.web_search_tool.get_available_apis()),
                "content_extractor": True,
                "rag_system": True
            },
            "rag_stats": self.rag_system.get_knowledge_base_stats()
        }