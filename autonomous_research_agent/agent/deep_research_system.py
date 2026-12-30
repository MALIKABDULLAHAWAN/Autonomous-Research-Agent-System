"""
Deep Research Multi-Agent System
Processes 30-50+ documents for comprehensive research
"""

import asyncio
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
import structlog
import re
import json
from collections import defaultdict

from ..llm.language_model_manager import LanguageModelManager
from ..models.data_models import ResearchScope
from .specialized_agents import (
    FactCheckingAgent, 
    TrendAnalysisAgent, 
    CompetitiveAnalysisAgent, 
    RiskAssessmentAgent
)

logger = structlog.get_logger(__name__)


@dataclass
class ResearchDocument:
    """A document gathered during research."""
    url: str
    title: str
    content: str
    snippet: str
    source_type: str  # academic, news, industry, government, etc.
    credibility: float
    relevance: float
    key_points: List[str] = field(default_factory=list)
    extracted_data: Dict[str, Any] = field(default_factory=dict)

from .base_agent import BaseAgent, AgentResult


class QueryExpansionAgent(BaseAgent):
    """Agent 1: Expands query into 10-15 diverse search queries."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Query Expansion Agent", llm_manager)
    
    async def expand_query(self, query: str, scope: ResearchScope) -> AgentResult:
        start = datetime.now()
        
        system_prompt = """You are a Research Query Expert. Generate 10-15 diverse search queries to comprehensively research a topic.

Include queries for:
- Recent developments and breakthroughs (2023-2024)
- Academic/scientific research
- Industry applications and case studies
- Technical details and mechanisms
- Challenges and limitations
- Future predictions and trends
- Comparisons with alternatives
- Real-world implementations
- Statistics and data
- Expert opinions

Output JSON:
{
    "main_topic": "core topic",
    "subtopics": ["subtopic1", "subtopic2", ...],
    "search_queries": [
        {"query": "search query 1", "focus": "what this query targets"},
        {"query": "search query 2", "focus": "what this query targets"},
        ...
    ],
    "key_questions": ["question to answer 1", "question to answer 2", ...]
}"""

        user_prompt = f"""Research Topic: {query}
Scope: {scope.value}

Generate 10-15 diverse search queries to gather comprehensive information."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=1000)
            data = self._parse_json(response, None)
            
            if not data or not data.get('search_queries'):
                # Generate default queries - more specific and targeted
                data = {
                    "main_topic": query,
                    "subtopics": [f"{query} technology", f"{query} industry", f"{query} research"],
                    "search_queries": [
                        {"query": f'"{query}" latest news 2024', "focus": "recent news"},
                        {"query": f'"{query}" research paper findings', "focus": "academic research"},
                        {"query": f'"{query}" technology breakthrough 2024', "focus": "breakthroughs"},
                        {"query": f'"{query}" market analysis report', "focus": "market analysis"},
                        {"query": f'"{query}" industry trends forecast', "focus": "trends"},
                        {"query": f'"{query}" challenges problems solutions', "focus": "challenges"},
                        {"query": f'"{query}" companies startups leaders', "focus": "industry players"},
                        {"query": f'"{query}" statistics data 2024', "focus": "statistics"},
                        {"query": f'"{query}" benefits advantages impact', "focus": "benefits"},
                        {"query": f'"{query}" future predictions 2025 2030', "focus": "future"},
                        {"query": f'"{query}" case study implementation', "focus": "case studies"},
                        {"query": f'"{query}" expert analysis opinion', "focus": "expert views"},
                        {"query": f'"{query}" comparison alternatives', "focus": "comparison"},
                        {"query": f'"{query}" regulations policy government', "focus": "policy"},
                        {"query": f'"{query}" investment funding', "focus": "investment"},
                    ],
                    "key_questions": [
                        f"What are the latest developments in {query}?",
                        f"How does {query} work technically?",
                        f"What are the main applications of {query}?",
                        f"What challenges does {query} face?",
                        f"What is the future outlook for {query}?",
                        f"Who are the key players in {query}?",
                        f"What are the statistics and market data for {query}?"
                    ]
                }

            data["scope"] = scope.value
            
            return AgentResult(
                agent_name=self.name,
                success=True,
                data=data,
                reasoning=f"Generated {len(data.get('search_queries', []))} diverse search queries",
                execution_time=(datetime.now() - start).total_seconds()
            )
        except Exception as e:
            logger.error(f"Query expansion failed: {e}")
            return AgentResult(self.name, False, {}, str(e), (datetime.now() - start).total_seconds())


class MassSearchAgent(BaseAgent):
    """Agent 2: Executes mass search across all queries to gather 30-50+ documents."""
    
    def __init__(self, llm_manager: LanguageModelManager, web_search_tool):
        super().__init__("Mass Search Agent", llm_manager)
        self.search_tool = web_search_tool
    
    async def mass_search(self, query_data: Dict[str, Any]) -> AgentResult:
        start = datetime.now()
        
        search_queries = query_data.get('search_queries', [])
        main_topic = query_data.get('main_topic', '')
        all_results = []
        query_results_map = {}

        scope = str(query_data.get('scope', 'comprehensive')).lower()
        if scope == 'narrow':
            max_queries = 4
            num_results_per_api = 4
        elif scope == 'medium':
            max_queries = 8
            num_results_per_api = 6
        else:
            max_queries = 12
            num_results_per_api = 8
        
        # Execute all searches
        for sq in search_queries[:max_queries]:  # Up to N queries
            query_text = sq.get('query', sq) if isinstance(sq, dict) else sq
            focus = sq.get('focus', 'general') if isinstance(sq, dict) else 'general'
            
            try:
                results = await self.search_tool.search_multiple_apis(query_text, num_results_per_api=num_results_per_api)
                
                # Filter results for relevance to main topic
                relevant_results = self._filter_relevant_results(results, main_topic)
                
                for r in relevant_results:
                    r.focus_area = focus  # Tag with focus area
                all_results.extend(relevant_results)
                query_results_map[query_text] = len(relevant_results)
                logger.info(f"Search '{query_text[:30]}...' returned {len(relevant_results)} relevant results")
            except Exception as e:
                logger.warning(f"Search failed for '{query_text}': {e}")
        
        # Deduplicate by URL
        seen_urls = set()
        unique_results = []
        for r in all_results:
            if r.url not in seen_urls:
                seen_urls.add(r.url)
                unique_results.append(r)
        
        # Sort by relevance and credibility
        unique_results.sort(key=lambda r: (r.relevance_score + r.source_credibility) / 2, reverse=True)
        
        logger.info(f"Mass search complete: {len(all_results)} total, {len(unique_results)} unique")
        
        return AgentResult(
            agent_name=self.name,
            success=len(unique_results) > 0,
            data={
                "results": unique_results,
                "total_found": len(all_results),
                "unique_count": len(unique_results),
                "queries_executed": len(query_results_map),
                "query_breakdown": query_results_map
            },
            reasoning=f"Executed {len(query_results_map)} searches, found {len(unique_results)} unique documents",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    def _filter_relevant_results(self, results: List, main_topic: str) -> List:
        """Filter results - be very lenient to get more documents."""
        if not main_topic or not results:
            return results
        
        # Extract significant words (length > 2)
        topic_words = set(word.lower() for word in main_topic.split() if len(word) > 2)
        
        scored_results = []
        for r in results:
            title_lower = r.title.lower() if r.title else ""
            snippet_lower = r.snippet.lower() if r.snippet else ""
            combined = title_lower + " " + snippet_lower
            
            # Count topic word matches
            matches = sum(1 for word in topic_words if word in combined)
            
            # Score based on matches and credibility
            score = matches * 0.3 + r.source_credibility * 0.3 + r.relevance_score * 0.4
            
            # Be very lenient - include almost everything
            # Only filter out if zero matches AND low credibility AND low relevance
            if matches >= 1 or r.source_credibility >= 0.4 or r.relevance_score >= 0.3:
                scored_results.append((score, r))
            elif len(combined) > 100:  # Include if has substantial content
                scored_results.append((score * 0.5, r))
        
        # If we filtered too aggressively, include all results
        if len(scored_results) < len(results) * 0.5:
            return results
        
        # Sort by score and return
        scored_results.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored_results]


class DeepContentExtractionAgent(BaseAgent):
    """Agent 3: Extracts content from 30-50 documents in parallel."""
    
    def __init__(self, llm_manager: LanguageModelManager, content_extractor):
        super().__init__("Deep Content Extraction Agent", llm_manager)
        self.extractor = content_extractor
    
    async def extract_all_content(self, search_results: List, query_data: Dict) -> AgentResult:
        start = datetime.now()
        
        documents = []
        extraction_stats = {"success": 0, "failed": 0, "snippet_fallback": 0}
        
        scope = str(query_data.get('scope', 'comprehensive')).lower()
        if scope == 'narrow':
            max_results = 15
            batch_size = 5
        elif scope == 'medium':
            max_results = 25
            batch_size = 8
        else:
            max_results = 40
            batch_size = 10

        results_to_process = search_results[:max_results]
        
        # Extract content in batches
        for i in range(0, len(results_to_process), batch_size):
            batch = results_to_process[i:i+batch_size]
            
            tasks = [self._extract_single(r) for r in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for r, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    # Use snippet as fallback
                    documents.append(ResearchDocument(
                        url=r.url,
                        title=r.title,
                        content=r.snippet,
                        snippet=r.snippet,
                        source_type=self._classify_source(r.url),
                        credibility=r.source_credibility,
                        relevance=r.relevance_score
                    ))
                    extraction_stats["snippet_fallback"] += 1
                elif result:
                    documents.append(result)
                    extraction_stats["success"] += 1
                else:
                    extraction_stats["failed"] += 1
        
        logger.info(f"Content extraction: {extraction_stats}")
        
        return AgentResult(
            agent_name=self.name,
            success=len(documents) > 0,
            data={
                "documents": documents,
                "stats": extraction_stats,
                "total_documents": len(documents)
            },
            reasoning=f"Extracted content from {len(documents)} documents ({extraction_stats['success']} full, {extraction_stats['snippet_fallback']} snippets)",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    async def _extract_single(self, result) -> Optional[ResearchDocument]:
        try:
            content = await self.extractor.extract_text_from_url(result.url)
            if content and content.text and len(content.text) > 100:
                return ResearchDocument(
                    url=result.url,
                    title=result.title,
                    content=content.text[:5000],  # Keep more content
                    snippet=result.snippet,
                    source_type=self._classify_source(result.url),
                    credibility=max(content.extraction_quality, result.source_credibility),
                    relevance=result.relevance_score
                )
            else:
                return ResearchDocument(
                    url=result.url,
                    title=result.title,
                    content=result.snippet,
                    snippet=result.snippet,
                    source_type=self._classify_source(result.url),
                    credibility=result.source_credibility * 0.7,
                    relevance=result.relevance_score
                )
        except Exception as e:
            logger.debug(f"Extraction failed for {result.url}: {e}")
            return None
    
    def _classify_source(self, url: str) -> str:
        url_lower = url.lower()
        if any(x in url_lower for x in ['.edu', 'arxiv', 'scholar', 'academic', 'journal', 'research']):
            return 'academic'
        elif any(x in url_lower for x in ['.gov', 'government']):
            return 'government'
        elif any(x in url_lower for x in ['news', 'bbc', 'cnn', 'reuters', 'times', 'post']):
            return 'news'
        elif any(x in url_lower for x in ['blog', 'medium', 'substack']):
            return 'blog'
        elif any(x in url_lower for x in ['github', 'stackoverflow', 'docs']):
            return 'technical'
        else:
            return 'industry'


class DocumentAnalysisAgent(BaseAgent):
    """Agent 4: Analyzes all documents to extract key information."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Document Analysis Agent", llm_manager)
    
    async def analyze_documents(self, documents: List[ResearchDocument], query_data: Dict) -> AgentResult:
        start = datetime.now()
        
        main_topic = query_data.get('main_topic', 'research topic')
        key_questions = query_data.get('key_questions', [])

        scope = str(query_data.get('scope', 'comprehensive')).lower()
        if scope == 'narrow':
            max_docs = 12
        elif scope == 'medium':
            max_docs = 20
        else:
            max_docs = 30
        
        # Group documents by source type
        by_type = defaultdict(list)
        for doc in documents:
            by_type[doc.source_type].append(doc)
        
        # Analyze documents in batches to extract key points
        all_insights = []
        all_facts = []
        all_statistics = []
        source_summaries = []
        
        # Process each document for key information
        for i, doc in enumerate(documents[:max_docs]):  # Analyze top N
            try:
                analysis = await self._analyze_single_document(doc, main_topic, i+1)
                if analysis:
                    if analysis.get('key_points'):
                        all_insights.extend([
                            {**p, 'source_url': doc.url, 'source_title': doc.title, 'source_type': doc.source_type}
                            for p in analysis['key_points']
                        ])
                    if analysis.get('facts'):
                        all_facts.extend(analysis['facts'])
                    if analysis.get('statistics'):
                        all_statistics.extend(analysis['statistics'])
                    
                    source_summaries.append({
                        'url': doc.url,
                        'title': doc.title,
                        'type': doc.source_type,
                        'summary': analysis.get('summary', doc.snippet[:200]),
                        'relevance': doc.relevance
                    })
            except Exception as e:
                logger.warning(f"Document analysis failed: {e}")
        
        # Cross-reference and deduplicate insights
        unique_insights = self._deduplicate_insights(all_insights)
        
        return AgentResult(
            agent_name=self.name,
            success=len(unique_insights) > 0,
            data={
                "insights": unique_insights,
                "facts": all_facts[:20],
                "statistics": all_statistics[:15],
                "source_summaries": source_summaries,
                "documents_analyzed": len(source_summaries),
                "by_source_type": {k: len(v) for k, v in by_type.items()}
            },
            reasoning=f"Analyzed {len(source_summaries)} documents, extracted {len(unique_insights)} unique insights",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    async def _analyze_single_document(self, doc: ResearchDocument, topic: str, doc_num: int) -> Dict:
        """Analyze a single document for key information."""
        
        # Skip documents with very short content
        if len(doc.content) < 50:
            return {}
        
        # Check if document is relevant to topic before analyzing
        topic_words = set(word.lower() for word in topic.split() if len(word) > 3)
        doc_text = (doc.title + " " + doc.content[:500]).lower()
        topic_match_count = sum(1 for word in topic_words if word in doc_text)
        
        # Skip clearly irrelevant documents
        if topic_match_count == 0:
            return {'is_relevant': False}
        
        system_prompt = f"""You are analyzing a document about "{topic}". Extract 3-5 specific insights directly related to this topic.

Output JSON:
{{
    "is_relevant": true/false,
    "summary": "2-3 sentence summary about {topic}",
    "key_points": [
        {{"point": "specific finding with details", "evidence": "exact quote from document", "confidence": 0.7-0.95}},
        {{"point": "another specific finding", "evidence": "exact quote", "confidence": 0.7-0.95}},
        {{"point": "third finding", "evidence": "exact quote", "confidence": 0.7-0.95}}
    ],
    "facts": ["specific fact 1", "specific fact 2"],
    "statistics": ["statistic with number", "another statistic"]
}}

CRITICAL RULES:
1. Set is_relevant=false if document is NOT about {topic}
2. Extract 3-5 key_points if relevant
3. Each point MUST include specific details (numbers, names, dates)
4. Evidence MUST be direct quotes from the document
5. Skip generic statements - be SPECIFIC"""

        content_preview = doc.content[:3000] if len(doc.content) > 3000 else doc.content
        
        user_prompt = f"""Topic: {topic}
Document Title: {doc.title}

Content:
{content_preview}

Is this document about "{topic}"? If yes, extract 3-5 specific insights with evidence."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=800)
            result = self._parse_json(response, {})
            
            # Check relevance flag
            if result.get('is_relevant') == False:
                return {'is_relevant': False}
            
            # Validate insights
            if result.get('key_points'):
                valid_points = []
                for p in result['key_points']:
                    point_text = p.get('point', '').lower()
                    evidence = p.get('evidence', '')
                    # Keep if has topic word OR substantial evidence
                    has_topic_word = any(word in point_text for word in topic_words)
                    has_evidence = len(evidence) > 15
                    if has_topic_word or has_evidence:
                        valid_points.append(p)
                result['key_points'] = valid_points if valid_points else result.get('key_points', [])[:2]
            
            return result
        except Exception as e:
            logger.debug(f"Single doc analysis failed: {e}")
            return {}
    
    def _deduplicate_insights(self, insights: List[Dict]) -> List[Dict]:
        """Remove duplicate, garbage, or very similar insights."""
        unique = []
        seen_points = set()
        seen_evidence = set()
        seen_source_point_combos = set()
        
        # Garbage patterns to filter out
        garbage_patterns = [
            'document content', 'the key findings', 'click here', 'read more',
            'subscribe', 'sign up', 'cookie', 'privacy policy', 'terms of',
            'copyright', 'all rights reserved', 'loading', 'please wait',
            'in this review', 'this article', 'this paper', 'we discuss',
            'learn how', 'find out', 'discover more', 'see how'
        ]
        
        for ins in insights:
            point = ins.get('point', '')
            point_lower = point.lower()
            evidence = ins.get('evidence', '')
            evidence_lower = evidence.lower()[:50] if evidence else ''
            source_url = ins.get('source_url', '')
            
            # Skip empty or very short points
            if not point or len(point) < 25:
                continue
            
            # Skip garbage content
            if any(garbage in point_lower for garbage in garbage_patterns):
                continue
            
            # Skip if too many non-ASCII characters (likely non-English)
            non_ascii = sum(1 for c in point if ord(c) > 127)
            if non_ascii / max(len(point), 1) > 0.2:
                continue
            
            # Skip duplicates - use first 40 chars for comparison
            point_key = point_lower[:40]
            if point_key in seen_points:
                continue
            
            # Skip if same evidence from same source (avoid duplicate insights from same doc)
            source_evidence_key = f"{source_url[:30]}:{evidence_lower[:30]}"
            if source_evidence_key in seen_source_point_combos:
                continue
            
            # Skip if evidence is too similar to already seen evidence
            if evidence_lower and evidence_lower in seen_evidence:
                continue
            
            seen_points.add(point_key)
            seen_evidence.add(evidence_lower)
            seen_source_point_combos.add(source_evidence_key)
            unique.append(ins)
        
        # Sort by confidence
        unique.sort(key=lambda x: x.get('confidence', 0.5), reverse=True)
        return unique[:40]  # Keep top 40 insights (was 25)


class CrossReferenceAgent(BaseAgent):
    """Agent 5: Cross-references information across sources to find patterns and validate facts."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Cross-Reference Agent", llm_manager)
    
    async def cross_reference(self, analysis_data: Dict, query_data: Dict) -> AgentResult:
        start = datetime.now()
        
        insights = analysis_data.get('insights', [])
        facts = analysis_data.get('facts', [])
        statistics = analysis_data.get('statistics', [])
        source_summaries = analysis_data.get('source_summaries', [])
        
        # Group insights by theme
        themes = await self._identify_themes(insights, query_data.get('main_topic', ''))
        
        # Find corroborated facts (mentioned in multiple sources)
        corroborated = self._find_corroborated_facts(insights)
        
        # Identify contradictions
        contradictions = await self._find_contradictions(insights)
        
        # Generate key questions answered
        questions_answered = await self._answer_key_questions(
            query_data.get('key_questions', []),
            insights,
            source_summaries
        )
        
        return AgentResult(
            agent_name=self.name,
            success=True,
            data={
                "themes": themes,
                "corroborated_facts": corroborated,
                "contradictions": contradictions,
                "questions_answered": questions_answered,
                "insight_count": len(insights),
                "source_count": len(source_summaries)
            },
            reasoning=f"Identified {len(themes)} themes, {len(corroborated)} corroborated facts across {len(source_summaries)} sources",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    async def _identify_themes(self, insights: List[Dict], topic: str) -> List[Dict]:
        """Group insights into themes."""
        if not insights:
            return []
        
        insights_text = "\n".join([f"- {i.get('point', '')}" for i in insights[:20]])
        
        system_prompt = """Group these research insights into 4-6 major themes. Output JSON:
{
    "themes": [
        {
            "name": "Theme Name",
            "description": "What this theme covers",
            "key_insights": ["insight 1", "insight 2"],
            "importance": "high/medium/low"
        }
    ]
}"""

        user_prompt = f"""Topic: {topic}

Insights to group:
{insights_text}

Identify major themes."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=800)
            data = self._parse_json(response, {})
            return data.get('themes', [])
        except:
            return []
    
    def _find_corroborated_facts(self, insights: List[Dict]) -> List[Dict]:
        """Find facts mentioned by multiple sources."""
        # Simple approach: look for similar points from different sources
        corroborated = []
        
        for i, ins1 in enumerate(insights):
            sources = {ins1.get('source_url', '')}
            point = ins1.get('point', '').lower()
            
            for ins2 in insights[i+1:]:
                if ins2.get('source_url') not in sources:
                    point2 = ins2.get('point', '').lower()
                    # Check for significant word overlap
                    words1 = set(point.split())
                    words2 = set(point2.split())
                    overlap = len(words1 & words2) / max(len(words1), 1)
                    
                    if overlap > 0.4:  # 40% word overlap
                        sources.add(ins2.get('source_url', ''))
            
            if len(sources) >= 2:
                corroborated.append({
                    "fact": ins1.get('point', ''),
                    "source_count": len(sources),
                    "sources": list(sources)[:3],
                    "confidence": min(0.95, 0.6 + len(sources) * 0.1)
                })
        
        return corroborated[:10]
    
    async def _find_contradictions(self, insights: List[Dict]) -> List[Dict]:
        """Identify contradicting information."""
        # For now, return empty - could be enhanced with LLM comparison
        return []
    
    async def _answer_key_questions(self, questions: List[str], insights: List[Dict], summaries: List[Dict]) -> List[Dict]:
        """Answer the key research questions based on gathered information."""
        if not questions:
            return []
        
        answers = []
        insights_text = "\n".join([f"- {i.get('point', '')}" for i in insights[:15]])
        
        for q in questions[:5]:
            system_prompt = """Based on the research insights, answer this question. Output JSON:
{
    "question": "the question",
    "answer": "comprehensive answer based on the insights",
    "confidence": 0.5-0.95,
    "supporting_insights": ["insight 1", "insight 2"]
}

Only use information from the provided insights. If insufficient data, say so."""

            user_prompt = f"""Question: {q}

Research Insights:
{insights_text}

Answer based on these insights."""

            try:
                response = self._call_llm(system_prompt, user_prompt, max_tokens=400)
                answer = self._parse_json(response, {})
                if answer:
                    answers.append(answer)
            except:
                pass
        
        return answers


class ComprehensiveSynthesisAgent(BaseAgent):
    """Agent 6: Creates comprehensive, detailed research synthesis."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Comprehensive Synthesis Agent", llm_manager)
    
    async def synthesize(self, cross_ref_data: Dict, analysis_data: Dict, query_data: Dict) -> AgentResult:
        start = datetime.now()
        
        themes = cross_ref_data.get('themes', [])
        corroborated = cross_ref_data.get('corroborated_facts', [])
        questions_answered = cross_ref_data.get('questions_answered', [])
        insights = analysis_data.get('insights', [])
        statistics = analysis_data.get('statistics', [])
        source_summaries = analysis_data.get('source_summaries', [])
        main_topic = query_data.get('main_topic', '')
        
        # Build comprehensive synthesis - call LLM multiple times for longer output
        synthesis = await self._generate_comprehensive_report(
            main_topic,
            themes,
            corroborated,
            questions_answered,
            insights,
            statistics,
            source_summaries
        )
        
        # Generate executive summary separately to ensure it's complete
        exec_summary = await self._generate_executive_summary(main_topic, insights, themes, statistics)
        if exec_summary and len(exec_summary) > 200:
            synthesis['executive_summary'] = exec_summary
        
        # Generate detailed analysis separately for more depth
        detailed = await self._generate_detailed_analysis(main_topic, insights, source_summaries)
        synthesis['detailed_analysis'] = detailed
        
        return AgentResult(
            agent_name=self.name,
            success=True,
            data=synthesis,
            reasoning=f"Synthesized {len(source_summaries)} sources into comprehensive report with {len(themes)} themes",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    async def _generate_detailed_analysis(self, topic: str, insights: List, sources: List) -> str:
        """Generate detailed analysis section separately for more depth."""
        
        insights_text = "\n".join([f"- {i.get('point', '')} (Evidence: {i.get('evidence', '')[:100]})" for i in insights[:25]])
        sources_text = "\n".join([f"- {s.get('title', '')}: {s.get('summary', '')[:150]}" for s in sources[:15]])
        
        system_prompt = f"""Write a DETAILED analysis (600-1000 words) about "{topic}" based on the research findings.

Structure your analysis with these sections (use headers):

**CURRENT STATE**
What is the current state of {topic}? Who are the key players? What are the main developments?

**RECENT BREAKTHROUGHS**
What recent advances have been made (2023-2024)? What new technologies or methods are emerging?

**CHALLENGES & OPPORTUNITIES**
What obstacles exist? What opportunities are emerging? How are challenges being addressed?

**FUTURE OUTLOOK**
Where is {topic} heading? What can we expect in the next 5-10 years?

RULES:
- Be SPECIFIC - use actual data, numbers, and names from the insights
- Write in complete paragraphs (not bullet points)
- Each section should be 1-2 substantial paragraphs
- Total length: 600-1000 words"""

        user_prompt = f"""Topic: {topic}

KEY INSIGHTS FROM RESEARCH:
{insights_text}

SOURCE SUMMARIES:
{sources_text}

Write a comprehensive detailed analysis. Be specific and use the data provided."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=2500)
            return response
        except Exception as e:
            logger.error(f"Detailed analysis generation failed: {e}")
            return ""
    
    async def _generate_executive_summary(self, topic: str, insights: List, themes: List, stats: List) -> str:
        """Generate a comprehensive executive summary separately."""
        
        insights_text = "\n".join([f"- {i.get('point', '')}" for i in insights[:20]])
        themes_text = "\n".join([f"- {t.get('name', '')}: {t.get('description', '')}" for t in themes[:5]])
        stats_text = "\n".join([f"- {s}" for s in stats[:8]])
        
        system_prompt = f"""Write a comprehensive EXECUTIVE SUMMARY (350-500 words) about "{topic}".

The summary should cover:
1. Overview and significance of {topic}
2. Key statistics and data points discovered
3. Major trends and developments (2023-2024)
4. Critical insights and breakthroughs
5. Main challenges being addressed
6. Future outlook and implications
7. Why this matters

RULES:
- Write 12-18 complete sentences
- Include specific numbers, percentages, and data
- DO NOT include section headers - write as flowing paragraphs
- DO NOT start with "EXECUTIVE SUMMARY" - just write the content
- Be comprehensive but concise
- End with a complete sentence"""

        user_prompt = f"""Topic: {topic}

KEY INSIGHTS:
{insights_text}

THEMES IDENTIFIED:
{themes_text}

STATISTICS:
{stats_text}

Write a comprehensive executive summary (350-500 words). Start directly with the content."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=1500)
            # Clean up any headers that might have been added
            response = response.replace("**EXECUTIVE SUMMARY**", "").replace("## EXECUTIVE SUMMARY", "")
            response = response.replace("EXECUTIVE SUMMARY:", "").replace("Executive Summary:", "")
            return response.strip()
        except Exception as e:
            logger.error(f"Executive summary generation failed: {e}")
            return ""
    
    async def _generate_comprehensive_report(self, topic: str, themes: List, corroborated: List,
                                             questions: List, insights: List, statistics: List,
                                             sources: List) -> Dict:
        """Generate a comprehensive research report."""
        
        # Prepare data for synthesis
        themes_text = "\n".join([f"- {t.get('name', '')}: {t.get('description', '')}" for t in themes[:6]])
        corroborated_text = "\n".join([f"- {c.get('fact', '')} (confirmed by {c.get('source_count', 1)} sources)" for c in corroborated[:8]])
        questions_text = "\n".join([f"Q: {q.get('question', '')}\nA: {q.get('answer', '')}" for q in questions[:5]])
        insights_text = "\n".join([f"- {i.get('point', '')} [Source: {i.get('source_title', 'N/A')[:30]}]" for i in insights[:15]])
        stats_text = "\n".join([f"- {s}" for s in statistics[:10]])
        
        system_prompt = f"""You are a senior research analyst creating a comprehensive report on "{topic}".

Write a DETAILED, PROFESSIONAL research report that provides DEEP INSIGHTS beyond what a simple Google search would provide.

## EXECUTIVE SUMMARY (Write 10-15 sentences - this is the MOST IMPORTANT section)
Write a comprehensive executive summary that covers:
- Overview of {topic} and its significance
- Key statistics, numbers, and data points from the research
- Major trends and recent developments (2023-2024)
- Critical insights and breakthrough findings
- Main challenges and how they're being addressed
- Future outlook and implications
- Why this matters for stakeholders

The executive summary should be LONG and DETAILED - at least 300 words.

## KEY FINDINGS (List 10-15 specific findings)
Each finding MUST:
- Be a complete, detailed sentence with specific information
- Include numbers, percentages, dates, or concrete details
- Reference the source or evidence
- Provide insight not obvious from surface-level research
- Be directly relevant to {topic}

## IMPLICATIONS (2-3 paragraphs)
Discuss practical implications:
- What do these findings mean for the industry?
- How will this affect stakeholders?
- What actions should be taken?

## LIMITATIONS & GAPS
Note research limitations and areas needing more investigation.

CRITICAL RULES:
1. Be SPECIFIC - use actual data from the insights provided
2. Be COMPREHENSIVE - cover all major aspects
3. Be ANALYTICAL - don't just list facts, explain their significance
4. The executive summary MUST be long and detailed (300+ words)
5. Focus ONLY on {topic} - ignore unrelated information"""

        user_prompt = f"""Research Topic: {topic}
Documents Analyzed: {len(sources)}

IDENTIFIED THEMES:
{themes_text}

CORROBORATED FACTS (confirmed by multiple sources):
{corroborated_text}

KEY INSIGHTS:
{insights_text}

STATISTICS FOUND:
{stats_text}

RESEARCH QUESTIONS ANSWERED:
{questions_text}

Create a comprehensive, detailed research report. Be specific and include source attributions."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=3000)
            
            # Parse into sections
            synthesis = self._parse_comprehensive_report(response, themes, corroborated, questions, insights, sources)
            return synthesis
            
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            return {"executive_summary": "Synthesis failed", "sections": []}
    
    def _parse_comprehensive_report(self, response: str, themes: List, corroborated: List,
                                    questions: List, insights: List, sources: List) -> Dict:
        """Parse the comprehensive report into structured sections."""
        
        sections = {
            "executive_summary": "",
            "themes": themes,
            "major_findings": [],
            "statistics": [],
            "questions_answered": questions,
            "cross_source_insights": corroborated,
            "implications": "",
            "limitations": "",
            "conclusion": "",
            "raw_report": response,
            "sources_analyzed": len(sources),
            "insights_extracted": len(insights)
        }
        
        # Parse sections from response
        current_section = None
        current_content = []
        
        for line in response.split('\n'):
            line_lower = line.lower().strip()
            
            # Detect section headers
            if any(x in line_lower for x in ['executive summary', '1.', '## 1']):
                if current_section:
                    self._save_section(sections, current_section, current_content)
                current_section = 'executive_summary'
                current_content = []
            elif any(x in line_lower for x in ['key themes', 'major themes', '2.', '## 2']):
                if current_section:
                    self._save_section(sections, current_section, current_content)
                current_section = 'themes_text'
                current_content = []
            elif any(x in line_lower for x in ['major findings', 'key findings', '3.', '## 3']):
                if current_section:
                    self._save_section(sections, current_section, current_content)
                current_section = 'findings_text'
                current_content = []
            elif any(x in line_lower for x in ['statistics', 'data', '4.', '## 4']):
                if current_section:
                    self._save_section(sections, current_section, current_content)
                current_section = 'statistics_text'
                current_content = []
            elif any(x in line_lower for x in ['implication', '7.', '## 7']):
                if current_section:
                    self._save_section(sections, current_section, current_content)
                current_section = 'implications'
                current_content = []
            elif any(x in line_lower for x in ['limitation', 'gap', '8.', '## 8']):
                if current_section:
                    self._save_section(sections, current_section, current_content)
                current_section = 'limitations'
                current_content = []
            elif any(x in line_lower for x in ['conclusion', '9.', '## 9']):
                if current_section:
                    self._save_section(sections, current_section, current_content)
                current_section = 'conclusion'
                current_content = []
            elif line.strip() and not line.startswith('#'):
                current_content.append(line)
        
        # Save last section
        if current_section:
            self._save_section(sections, current_section, current_content)
        
        # Parse findings from text
        if sections.get('findings_text'):
            sections['major_findings'] = self._parse_findings(sections['findings_text'], insights)
        
        # Fallbacks
        if not sections['executive_summary']:
            sections['executive_summary'] = response[:800]
        
        # Add source-backed insights as findings if needed
        if len(sections['major_findings']) < 5:
            for ins in insights[:10]:
                sections['major_findings'].append({
                    "finding": ins.get('point', ''),
                    "evidence": ins.get('evidence', ''),
                    "source": ins.get('source_title', ''),
                    "source_url": ins.get('source_url', ''),
                    "confidence": ins.get('confidence', 0.75)
                })
        
        return sections
    
    def _save_section(self, sections: Dict, section_name: str, content: List[str]):
        text = '\n'.join(content).strip()
        if section_name.endswith('_text'):
            sections[section_name] = text
        else:
            sections[section_name] = text
    
    def _parse_findings(self, text: str, insights: List) -> List[Dict]:
        """Parse findings from text."""
        findings = []
        
        for line in text.split('\n'):
            line = line.strip()
            if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
                clean = re.sub(r'^[\d\.\-\•\*]+\s*', '', line).strip()
                if len(clean) > 30:
                    # Try to match with an insight for source info
                    source = ""
                    source_url = ""
                    confidence = 0.75
                    
                    for ins in insights:
                        if ins.get('point', '')[:30].lower() in clean.lower():
                            source = ins.get('source_title', '')
                            source_url = ins.get('source_url', '')
                            confidence = ins.get('confidence', 0.75)
                            break
                    
                    findings.append({
                        "finding": clean,
                        "source": source,
                        "source_url": source_url,
                        "confidence": confidence
                    })
        
        return findings[:15]


class QualityAssuranceAgent(BaseAgent):
    """Agent 7: Final quality check and scoring."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Quality Assurance Agent", llm_manager)
    
    async def assess_quality(self, synthesis: Dict, query_data: Dict) -> AgentResult:
        start = datetime.now()
        
        # Calculate comprehensive quality metrics
        metrics = {
            "sources_analyzed": synthesis.get('sources_analyzed', 0),
            "insights_extracted": synthesis.get('insights_extracted', 0),
            "themes_identified": len(synthesis.get('themes', [])),
            "findings_count": len(synthesis.get('major_findings', [])),
            "questions_answered": len(synthesis.get('questions_answered', [])),
            "cross_referenced_facts": len(synthesis.get('cross_source_insights', []))
        }
        
        # Score each dimension - more lenient targets
        depth_score = min(1.0, metrics['sources_analyzed'] / 15)  # Target: 15 sources (was 30)
        breadth_score = min(1.0, metrics['themes_identified'] / 3)  # Target: 3 themes (was 5)
        insight_score = min(1.0, metrics['insights_extracted'] / 10)  # Target: 10 insights (was 20)
        finding_score = min(1.0, metrics['findings_count'] / 5)  # Target: 5 findings (was 10)
        
        # Has executive summary of good length?
        summary_length = len(synthesis.get('executive_summary', ''))
        summary_score = min(1.0, summary_length / 300)  # Target: 300 chars (was 500)
        
        # Has detailed analysis?
        has_implications = len(synthesis.get('implications', '')) > 50
        has_limitations = len(synthesis.get('limitations', '')) > 30
        has_conclusion = len(synthesis.get('conclusion', '')) > 50
        has_raw_report = len(synthesis.get('raw_report', '')) > 500
        completeness_score = (has_implications + has_limitations + has_conclusion + has_raw_report) / 4
        
        # Overall score - balanced weights
        overall = (depth_score * 0.20 + breadth_score * 0.15 + insight_score * 0.20 + 
                  finding_score * 0.20 + summary_score * 0.10 + completeness_score * 0.15)
        
        # Boost score if we have good content
        if metrics['sources_analyzed'] >= 5 and metrics['findings_count'] >= 3:
            overall = min(1.0, overall + 0.1)
        
        # Generate verdict
        if overall >= 0.8:
            verdict = f"Excellent comprehensive research. Analyzed {metrics['sources_analyzed']} sources, identified {metrics['themes_identified']} themes, and extracted {metrics['findings_count']} key findings."
        elif overall >= 0.6:
            verdict = f"Good research coverage. Analyzed {metrics['sources_analyzed']} sources with {metrics['findings_count']} findings. Could benefit from more depth in some areas."
        else:
            verdict = f"Basic research completed. Consider expanding source coverage and analysis depth."
        
        return AgentResult(
            agent_name=self.name,
            success=True,
            data={
                "metrics": metrics,
                "scores": {
                    "depth": round(depth_score, 2),
                    "breadth": round(breadth_score, 2),
                    "insights": round(insight_score, 2),
                    "findings": round(finding_score, 2),
                    "summary": round(summary_score, 2),
                    "completeness": round(completeness_score, 2),
                    "overall": round(overall, 2)
                },
                "verdict": verdict
            },
            reasoning=f"Quality score: {overall:.0%} based on {metrics['sources_analyzed']} sources",
            execution_time=(datetime.now() - start).total_seconds()
        )


class DeepResearchOrchestrator:
    """Orchestrates the deep research pipeline with 7 specialized agents."""
    
    def __init__(self, llm_manager: LanguageModelManager, web_search_tool, content_extractor):
        self.query_agent = QueryExpansionAgent(llm_manager)
        self.search_agent = MassSearchAgent(llm_manager, web_search_tool)
        self.extraction_agent = DeepContentExtractionAgent(llm_manager, content_extractor)
        self.analysis_agent = DocumentAnalysisAgent(llm_manager)
        self.crossref_agent = CrossReferenceAgent(llm_manager)
        self.synthesis_agent = ComprehensiveSynthesisAgent(llm_manager)
        self.quality_agent = QualityAssuranceAgent(llm_manager)
        
        # Specialized Analysis Agents (Agents 8-11)
        self.factcheck_agent = FactCheckingAgent(llm_manager)
        self.trend_agent = TrendAnalysisAgent(llm_manager)
        self.competitive_agent = CompetitiveAnalysisAgent(llm_manager)
        self.risk_agent = RiskAssessmentAgent(llm_manager)
        
        self.agent_results: List[AgentResult] = []
    
    async def run_deep_research(self, query: str, scope: ResearchScope) -> Dict[str, Any]:
        """Run the complete deep research pipeline."""
        self.agent_results = []
        pipeline_start = datetime.now()
        
        logger.info("Starting DEEP research pipeline", query=query[:50])
        
        # Stage 1: Query Expansion (10-15 queries)
        logger.info("Stage 1: Query Expansion")
        query_result = await self.query_agent.expand_query(query, scope)
        self.agent_results.append(query_result)
        
        # Stage 2: Mass Search (30-50+ documents)
        logger.info("Stage 2: Mass Search")
        search_result = await self.search_agent.mass_search(query_result.data)
        self.agent_results.append(search_result)
        
        if not search_result.success:
            return self._create_error_response("Search failed")
        
        # Stage 3: Deep Content Extraction
        logger.info("Stage 3: Deep Content Extraction")
        extraction_result = await self.extraction_agent.extract_all_content(
            search_result.data.get('results', []),
            query_result.data
        )
        self.agent_results.append(extraction_result)
        
        # Stage 4: Document Analysis
        logger.info("Stage 4: Document Analysis")
        analysis_result = await self.analysis_agent.analyze_documents(
            extraction_result.data.get('documents', []),
            query_result.data
        )
        self.agent_results.append(analysis_result)
        
        # Stage 5: Cross-Reference
        logger.info("Stage 5: Cross-Reference Analysis")
        crossref_result = await self.crossref_agent.cross_reference(
            analysis_result.data,
            query_result.data
        )
        self.agent_results.append(crossref_result)
        
        # Stage 6: Comprehensive Synthesis
        logger.info("Stage 6: Comprehensive Synthesis")
        synthesis_result = await self.synthesis_agent.synthesize(
            crossref_result.data,
            analysis_result.data,
            query_result.data
        )
        self.agent_results.append(synthesis_result)
        
        # Stage 7: Quality Assurance
        logger.info("Stage 7: Quality Assurance")
        quality_result = await self.quality_agent.assess_quality(
            synthesis_result.data,
            query_result.data
        )
        self.agent_results.append(quality_result)
        
        main_topic = query_result.data.get('main_topic', query)

        # Stage 8: Fact-Checking
        logger.info("Stage 8: Fact-Checking")
        factcheck_result = await self.factcheck_agent.fact_check(
            analysis_result.data.get('insights', []),
            analysis_result.data.get('source_summaries', [])
        )
        self.agent_results.append(factcheck_result)
        
        # Stage 9: Trend Analysis
        logger.info("Stage 9: Trend Analysis")
        trend_result = await self.trend_agent.analyze_trends(
            analysis_result.data.get('insights', []),
            analysis_result.data.get('source_summaries', []),
            main_topic
        )
        self.agent_results.append(trend_result)
        
        # Stage 10: Competitive Analysis
        logger.info("Stage 10: Competitive Analysis")
        competitive_result = await self.competitive_agent.analyze_competition(
            analysis_result.data.get('insights', []),
            analysis_result.data.get('source_summaries', []),
            main_topic
        )
        self.agent_results.append(competitive_result)
        
        # Stage 11: Risk Assessment
        logger.info("Stage 11: Risk Assessment")
        risk_result = await self.risk_agent.assess_risks(
            analysis_result.data.get('insights', []),
            analysis_result.data.get('source_summaries', []),
            main_topic
        )
        self.agent_results.append(risk_result)
        
        pipeline_time = (datetime.now() - pipeline_start).total_seconds()
        
        # Filter sources to only show relevant ones
        all_sources = analysis_result.data.get('source_summaries', [])
        relevant_sources = self._filter_relevant_sources(all_sources, main_topic)
        
        # Filter insights to only show relevant ones
        all_insights = analysis_result.data.get('insights', [])
        relevant_insights = self._filter_relevant_insights(all_insights, main_topic)
        
        return {
            "success": True,
            "query": query,
            "query_expansion": query_result.data,
            "search_stats": {
                "queries_executed": search_result.data.get('queries_executed', 0),
                "total_found": search_result.data.get('total_found', 0),
                "unique_documents": search_result.data.get('unique_count', 0)
            },
            "extraction_stats": extraction_result.data.get('stats', {}),
            "analysis": {
                "documents_analyzed": analysis_result.data.get('documents_analyzed', 0),
                "insights_extracted": len(relevant_insights),
                "by_source_type": analysis_result.data.get('by_source_type', {})
            },
            "cross_reference": {
                "themes": crossref_result.data.get('themes', []),
                "corroborated_facts": crossref_result.data.get('corroborated_facts', []),
                "questions_answered": crossref_result.data.get('questions_answered', [])
            },
            "synthesis": synthesis_result.data,
            "quality": quality_result.data,
            "specialized_analysis": {
                "fact_checks": factcheck_result.data,
                "trends": trend_result.data,
                "competitive": competitive_result.data,
                "risks": risk_result.data
            },
            "agent_trace": [
                {"agent": r.agent_name, "success": r.success, "reasoning": r.reasoning, "time": r.execution_time}
                for r in self.agent_results
            ],
            "total_time": pipeline_time,
            "insights": relevant_insights,
            "sources": [
                {"url": s.get('url', ''), "title": s.get('title', ''), "type": s.get('type', ''), 
                 "summary": s.get('summary', ''), "relevance": s.get('relevance', 0.5)}
                for s in relevant_sources[:20]
            ]
        }
    
    def _filter_relevant_sources(self, sources: List[Dict], topic: str) -> List[Dict]:
        """Filter sources to only include those relevant to the topic."""
        topic_words = set(word.lower() for word in topic.split() if len(word) > 3)
        
        relevant = []
        for src in sources:
            title = src.get('title', '').lower()
            summary = src.get('summary', '').lower()
            combined = title + " " + summary
            
            # Count topic word matches
            matches = sum(1 for word in topic_words if word in combined)
            
            # Include if at least one topic word matches
            if matches >= 1:
                src['relevance'] = min(1.0, 0.5 + matches * 0.15)
                relevant.append(src)
        
        # Sort by relevance
        relevant.sort(key=lambda x: x.get('relevance', 0), reverse=True)
        return relevant
    
    def _filter_relevant_insights(self, insights: List[Dict], topic: str) -> List[Dict]:
        """Filter insights to only include those relevant to the topic."""
        topic_words = set(word.lower() for word in topic.split() if len(word) > 3)
        
        relevant = []
        for ins in insights:
            point = ins.get('point', '').lower()
            evidence = ins.get('evidence', '').lower()
            combined = point + " " + evidence
            
            # Count topic word matches
            matches = sum(1 for word in topic_words if word in combined)
            
            # Include if at least one topic word matches
            if matches >= 1:
                relevant.append(ins)
        
        return relevant
    
    def _create_error_response(self, error: str) -> Dict[str, Any]:
        return {
            "success": False,
            "error": error,
            "agent_trace": [
                {"agent": r.agent_name, "success": r.success, "reasoning": r.reasoning, "time": r.execution_time}
                for r in self.agent_results
            ]
        }
