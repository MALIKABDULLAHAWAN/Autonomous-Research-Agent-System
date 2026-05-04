"""Research planning component for generating search strategies."""

from dataclasses import dataclass
from typing import List, Dict, Any
import structlog
from ..models.data_models import ResearchQuery, ResearchScope
from ..llm.language_model_manager import LanguageModelManager

logger = structlog.get_logger(__name__)


@dataclass
class SearchStrategy:
    """Represents a search strategy for research."""
    query_terms: List[str]
    focus_area: str
    priority: int
    expected_sources: int


@dataclass
class ResearchPlan:
    """Complete research plan with multiple strategies."""
    search_strategies: List[SearchStrategy]
    estimated_time: int
    estimated_cost: float
    scope_assessment: str


class ResearchPlanner:
    """Generates comprehensive research plans and search strategies."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        """Initialize research planner.
        
        Args:
            llm_manager: Language model manager for planning operations.
        """
        self.llm_manager = llm_manager
        logger.info("Research planner initialized")
    
    async def generate_research_plan(self, query: ResearchQuery) -> ResearchPlan:
        """Generate a comprehensive research plan for a query.
        
        Args:
            query: Research query to plan for.
            
        Returns:
            Complete research plan with strategies.
        """
        try:
            logger.info("Generating research plan", query=query.query_text)
            
            # Generate search strategies
            search_strategies = await self._generate_search_strategies(query)
            
            # Estimate scope and resources
            scope_assessment = await self._assess_research_scope(query)
            estimated_time = self._estimate_research_time(query, len(search_strategies))
            estimated_cost = self._estimate_research_cost(query, len(search_strategies))
            
            plan = ResearchPlan(
                search_strategies=search_strategies,
                estimated_time=estimated_time,
                estimated_cost=estimated_cost,
                scope_assessment=scope_assessment
            )
            
            logger.info(
                "Research plan generated",
                strategies_count=len(search_strategies),
                estimated_time=estimated_time,
                estimated_cost=estimated_cost
            )
            
            return plan
            
        except Exception as e:
            logger.error("Failed to generate research plan", error=str(e))
            
            # Return minimal plan on failure
            return ResearchPlan(
                search_strategies=[
                    SearchStrategy(
                        query_terms=[query.query_text],
                        focus_area="general",
                        priority=1,
                        expected_sources=query.max_sources
                    )
                ],
                estimated_time=300,  # 5 minutes
                estimated_cost=1.0,
                scope_assessment="Unable to assess scope due to planning error"
            )
    
    async def _generate_search_strategies(self, query: ResearchQuery) -> List[SearchStrategy]:
        """Generate multiple search strategies for comprehensive coverage.
        
        Args:
            query: Research query to generate strategies for.
            
        Returns:
            List of search strategies.
        """
        try:
            planning_prompt = f"""
Research Query: "{query.query_text}"
Scope: {query.scope.value}
Max Sources: {query.max_sources}

Generate 3-5 different search strategies to comprehensively research this topic. 
For each strategy, provide:
1. Specific search terms/keywords
2. Focus area (what aspect of the topic)
3. Priority (1=highest, 5=lowest)
4. Expected number of relevant sources

Consider different angles:
- Academic/scholarly sources
- Recent news and developments
- Practical applications
- Historical context
- Different perspectives or viewpoints

Format your response as a structured list.
"""
            
            messages = [
                {
                    "role": "system",
                    "content": "You are a research strategist who creates comprehensive search plans. "
                              "Generate diverse search strategies that cover different aspects of the research topic."
                },
                {
                    "role": "user",
                    "content": planning_prompt
                }
            ]
            
            response = self.llm_manager.generate_with_fallback(messages, max_tokens=800)
            
            # Parse response into strategies
            strategies = self._parse_strategies_from_response(response, query)
            
            return strategies
            
        except Exception as e:
            logger.error("Failed to generate search strategies", error=str(e))
            return self._get_default_strategies(query)
    
    def _parse_strategies_from_response(self, response: str, query: ResearchQuery) -> List[SearchStrategy]:
        """Parse LLM response into search strategies."""
        strategies = []
        
        try:
            lines = response.split('\n')
            current_strategy = {}
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Look for strategy indicators
                if any(indicator in line.lower() for indicator in ['strategy', 'search', 'focus']):
                    if current_strategy:
                        # Save previous strategy
                        strategy = self._create_strategy_from_dict(current_strategy, query)
                        if strategy:
                            strategies.append(strategy)
                    current_strategy = {'text': line}
                elif current_strategy:
                    current_strategy['text'] = current_strategy.get('text', '') + ' ' + line
            
            # Save final strategy
            if current_strategy:
                strategy = self._create_strategy_from_dict(current_strategy, query)
                if strategy:
                    strategies.append(strategy)
            
            # If parsing failed, create default strategies
            if not strategies:
                strategies = self._get_default_strategies(query)
            
            # Limit number of strategies
            strategies = strategies[:5]
            
            return strategies
            
        except Exception as e:
            logger.error("Failed to parse strategies", error=str(e))
            return self._get_default_strategies(query)
    
    def _create_strategy_from_dict(self, strategy_dict: Dict[str, str], query: ResearchQuery) -> SearchStrategy:
        """Create SearchStrategy from parsed dictionary."""
        try:
            text = strategy_dict.get('text', '')
            
            # Extract search terms (simplified approach)
            query_terms = self._extract_search_terms(text, query.query_text)
            
            # Determine focus area
            focus_area = self._determine_focus_area(text)
            
            # Assign priority (simplified)
            priority = 1 if 'academic' in text.lower() or 'scholarly' in text.lower() else 2
            
            # Estimate expected sources
            expected_sources = max(1, query.max_sources // 4)
            
            return SearchStrategy(
                query_terms=query_terms,
                focus_area=focus_area,
                priority=priority,
                expected_sources=expected_sources
            )
            
        except Exception as e:
            logger.error("Failed to create strategy from dict", error=str(e))
            return None
    
    def _extract_search_terms(self, text: str, original_query: str) -> List[str]:
        """Extract search terms from strategy text."""
        # Start with original query
        terms = [original_query]
        
        # Look for quoted terms or keywords
        import re
        quoted_terms = re.findall(r'"([^"]*)"', text)
        terms.extend(quoted_terms)
        
        # Extract key phrases (simplified)
        text_lower = text.lower()
        key_phrases = []
        
        # Look for common research-related terms
        if 'recent' in text_lower or 'latest' in text_lower:
            key_phrases.append(f"{original_query} 2024")
        if 'academic' in text_lower or 'scholarly' in text_lower:
            key_phrases.append(f"{original_query} research")
        if 'practical' in text_lower or 'application' in text_lower:
            key_phrases.append(f"{original_query} applications")
        if 'history' in text_lower or 'historical' in text_lower:
            key_phrases.append(f"{original_query} history")
        
        terms.extend(key_phrases)
        
        # Remove duplicates and limit
        unique_terms = list(dict.fromkeys(terms))[:5]
        
        return unique_terms if unique_terms else [original_query]
    
    def _determine_focus_area(self, text: str) -> str:
        """Determine focus area from strategy text."""
        text_lower = text.lower()
        
        if 'academic' in text_lower or 'scholarly' in text_lower:
            return "academic"
        elif 'news' in text_lower or 'recent' in text_lower:
            return "current_events"
        elif 'practical' in text_lower or 'application' in text_lower:
            return "applications"
        elif 'history' in text_lower or 'historical' in text_lower:
            return "historical"
        elif 'perspective' in text_lower or 'viewpoint' in text_lower:
            return "perspectives"
        else:
            return "general"
    
    def _get_default_strategies(self, query: ResearchQuery) -> List[SearchStrategy]:
        """Get default search strategies when generation fails."""
        base_query = query.query_text
        
        strategies = [
            SearchStrategy(
                query_terms=[base_query, f"{base_query} research"],
                focus_area="academic",
                priority=1,
                expected_sources=query.max_sources // 3
            ),
            SearchStrategy(
                query_terms=[f"{base_query} 2024", f"latest {base_query}"],
                focus_area="current_events",
                priority=2,
                expected_sources=query.max_sources // 3
            ),
            SearchStrategy(
                query_terms=[f"{base_query} applications", f"practical {base_query}"],
                focus_area="applications",
                priority=3,
                expected_sources=query.max_sources // 3
            )
        ]
        
        return strategies
    
    async def _assess_research_scope(self, query: ResearchQuery) -> str:
        """Assess the scope and complexity of the research query."""
        try:
            scope_prompt = f"""
Research Query: "{query.query_text}"
Requested Scope: {query.scope.value}

Assess this research query and provide:
1. Complexity level (simple, moderate, complex)
2. Key challenges or considerations
3. Recommended approach
4. Potential limitations

Keep the assessment concise (2-3 sentences).
"""
            
            messages = [
                {
                    "role": "system",
                    "content": "You are a research analyst assessing the scope and complexity of research queries."
                },
                {
                    "role": "user",
                    "content": scope_prompt
                }
            ]
            
            response = self.llm_manager.generate_with_fallback(messages, max_tokens=300)
            
            return response.strip()
            
        except Exception as e:
            logger.error("Failed to assess research scope", error=str(e))
            return f"Standard {query.scope.value} research scope for topic: {query.query_text}"
    
    def _estimate_research_time(self, query: ResearchQuery, num_strategies: int) -> int:
        """Estimate research time in seconds."""
        base_time = 60  # 1 minute base
        
        # Adjust for scope
        scope_multipliers = {
            ResearchScope.NARROW: 1.0,
            ResearchScope.MEDIUM: 1.5,
            ResearchScope.COMPREHENSIVE: 2.5
        }
        
        scope_multiplier = scope_multipliers.get(query.scope, 1.5)
        
        # Adjust for number of sources and strategies
        source_time = query.max_sources * 10  # 10 seconds per source
        strategy_time = num_strategies * 30   # 30 seconds per strategy
        
        total_time = int((base_time + source_time + strategy_time) * scope_multiplier)
        
        return total_time
    
    def _estimate_research_cost(self, query: ResearchQuery, num_strategies: int) -> float:
        """Estimate research cost in USD."""
        base_cost = 0.10  # Base cost
        
        # Adjust for scope
        scope_multipliers = {
            ResearchScope.NARROW: 1.0,
            ResearchScope.MEDIUM: 1.5,
            ResearchScope.COMPREHENSIVE: 2.0
        }
        
        scope_multiplier = scope_multipliers.get(query.scope, 1.5)
        
        # Adjust for sources and strategies
        source_cost = query.max_sources * 0.05  # $0.05 per source
        strategy_cost = num_strategies * 0.10   # $0.10 per strategy
        
        total_cost = (base_cost + source_cost + strategy_cost) * scope_multiplier
        
        return round(total_cost, 2)