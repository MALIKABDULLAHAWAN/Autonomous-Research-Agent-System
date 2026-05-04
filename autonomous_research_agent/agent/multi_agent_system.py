"""
Multi-Agent Research System - Improved Version
Each agent has a specialized role using the same Groq API
"""

import asyncio
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import structlog
import re
import json

from ..llm.language_model_manager import LanguageModelManager
from ..models.data_models import ResearchScope

logger = structlog.get_logger(__name__)


@dataclass
class AgentResult:
    """Result from an agent execution."""
    agent_name: str
    success: bool
    data: Dict[str, Any]
    reasoning: str
    execution_time: float


class BaseAgent:
    """Base class for all specialized agents."""
    
    def __init__(self, name: str, llm_manager: LanguageModelManager):
        self.name = name
        self.llm = llm_manager
        
    def _call_llm(self, system_prompt: str, user_prompt: str, max_tokens: int = 1000) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        return self.llm.generate_with_fallback(messages, max_tokens=max_tokens, temperature=0.3)
    
    def _parse_json(self, response: str, default: Any = None) -> Any:
        """Safely parse JSON from LLM response."""
        try:
            # Try to find JSON object
            obj_match = re.search(r'\{[\s\S]*\}', response)
            if obj_match:
                return json.loads(obj_match.group())
            # Try to find JSON array
            arr_match = re.search(r'\[[\s\S]*\]', response)
            if arr_match:
                return json.loads(arr_match.group())
        except json.JSONDecodeError:
            pass
        return default


class QueryAnalyzerAgent(BaseAgent):
    """Agent 1: Analyzes and expands the research query."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Query Analyzer", llm_manager)
    
    async def analyze(self, query: str, scope: ResearchScope) -> AgentResult:
        start = datetime.now()
        
        system_prompt = """You are a Query Analysis Expert. Analyze the research query and output ONLY valid JSON:
{
    "intent": "clear statement of what user wants to learn",
    "key_concepts": ["concept1", "concept2", "concept3"],
    "search_queries": ["specific search query 1", "specific search query 2", "specific search query 3"],
    "aspects_to_cover": ["aspect1", "aspect2", "aspect3"],
    "required_info": ["what specific information is needed"]
}

Make search queries SPECIFIC and TARGETED to find relevant academic/industry sources."""

        user_prompt = f"Query: {query}\nScope: {scope.value}\n\nGenerate targeted search queries."

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=500)
            data = self._parse_json(response, {
                "intent": query,
                "key_concepts": query.split()[:3],
                "search_queries": [
                    f"{query} research 2024",
                    f"{query} latest developments",
                    f"{query} applications benefits"
                ],
                "aspects_to_cover": ["overview", "applications", "challenges"],
                "required_info": ["key findings", "statistics", "examples"]
            })
            
            return AgentResult(
                agent_name=self.name,
                success=True,
                data=data,
                reasoning=f"Generated {len(data.get('search_queries', []))} targeted search queries",
                execution_time=(datetime.now() - start).total_seconds()
            )
        except Exception as e:
            logger.error(f"Query analysis failed: {e}")
            return AgentResult(self.name, False, {"search_queries": [query]}, str(e), 
                             (datetime.now() - start).total_seconds())


class SearchStrategyAgent(BaseAgent):
    """Agent 2: Executes intelligent search and filters results."""
    
    def __init__(self, llm_manager: LanguageModelManager, web_search_tool):
        super().__init__("Search Strategist", llm_manager)
        self.search_tool = web_search_tool
    
    async def search(self, analysis: Dict[str, Any]) -> AgentResult:
        start = datetime.now()
        search_queries = analysis.get("search_queries", [])
        intent = analysis.get("intent", "")
        all_results = []
        
        for query in search_queries[:3]:
            try:
                results = await self.search_tool.search_multiple_apis(query, num_results_per_api=5)
                all_results.extend(results)
            except Exception as e:
                logger.warning(f"Search failed for '{query}': {e}")
        
        # Deduplicate
        seen_urls = set()
        unique_results = []
        for r in all_results:
            if r.url not in seen_urls:
                seen_urls.add(r.url)
                unique_results.append(r)
        
        # Filter for relevance using LLM
        if unique_results:
            filtered = await self._filter_relevant_results(unique_results, intent)
        else:
            filtered = unique_results
        
        return AgentResult(
            agent_name=self.name,
            success=len(filtered) > 0,
            data={"results": filtered, "total_found": len(all_results), "unique": len(filtered)},
            reasoning=f"Found {len(all_results)} results, {len(filtered)} relevant after filtering",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    async def _filter_relevant_results(self, results: List, intent: str) -> List:
        """Filter results for relevance to the research intent."""
        # Build list of results for LLM to evaluate
        results_text = "\n".join([
            f"{i+1}. Title: {r.title}\n   URL: {r.url}\n   Snippet: {r.snippet[:150]}"
            for i, r in enumerate(results[:15])
        ])
        
        system_prompt = """You are a Search Result Filter. Given search results and a research intent, 
identify which results are MOST RELEVANT. Output ONLY a JSON array of the relevant result numbers (1-indexed).
Example: [1, 3, 5, 7]

Filter OUT:
- News aggregators or general news sites unless specifically about the topic
- Unrelated content
- Low-quality or spam sites
- Results that don't match the research intent"""

        user_prompt = f"""Research Intent: {intent}

Search Results:
{results_text}

Return JSON array of relevant result numbers (most relevant first):"""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=200)
            relevant_indices = self._parse_json(response, list(range(1, min(8, len(results)+1))))
            
            if isinstance(relevant_indices, list):
                filtered = []
                for idx in relevant_indices[:8]:
                    if isinstance(idx, int) and 1 <= idx <= len(results):
                        filtered.append(results[idx-1])
                return filtered if filtered else results[:5]
        except Exception as e:
            logger.warning(f"Result filtering failed: {e}")
        
        # Fallback: return top results by score
        return sorted(results, key=lambda r: r.relevance_score, reverse=True)[:8]


class ContentAnalystAgent(BaseAgent):
    """Agent 3: Extracts and analyzes content for REAL insights from sources."""
    
    def __init__(self, llm_manager: LanguageModelManager, content_extractor):
        super().__init__("Content Analyst", llm_manager)
        self.extractor = content_extractor
    
    async def analyze_content(self, search_results: List, analysis: Dict[str, Any]) -> AgentResult:
        start = datetime.now()
        extracted_contents = []
        
        # Extract content from results
        for result in search_results[:6]:
            try:
                content = await self.extractor.extract_text_from_url(result.url)
                if content and content.text and len(content.text) > 100:
                    extracted_contents.append({
                        "url": result.url,
                        "title": result.title,
                        "content": content.text[:3000],
                        "quality": content.extraction_quality,
                        "snippet": result.snippet
                    })
                else:
                    # Use snippet as fallback
                    extracted_contents.append({
                        "url": result.url,
                        "title": result.title,
                        "content": result.snippet,
                        "quality": 0.5,
                        "snippet": result.snippet
                    })
            except Exception as e:
                extracted_contents.append({
                    "url": result.url,
                    "title": result.title,
                    "content": result.snippet,
                    "quality": 0.4,
                    "snippet": result.snippet
                })
        
        # Extract insights from ACTUAL content
        insights = await self._extract_real_insights(extracted_contents, analysis)
        
        return AgentResult(
            agent_name=self.name,
            success=len(insights) > 0,
            data={"contents": extracted_contents, "insights": insights},
            reasoning=f"Analyzed {len(extracted_contents)} sources, extracted {len(insights)} evidence-based insights",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    async def _extract_real_insights(self, contents: List[Dict], analysis: Dict) -> List[Dict]:
        """Extract insights that are ACTUALLY from the source content."""
        
        # Prepare content for analysis
        content_blocks = []
        for i, c in enumerate(contents[:4]):
            content_blocks.append(f"""
=== SOURCE {i+1} ===
Title: {c['title']}
URL: {c['url']}
Content: {c['content'][:1500]}
""")
        
        all_content = "\n".join(content_blocks)
        intent = analysis.get("intent", "research topic")
        
        system_prompt = """You are a Research Analyst. Extract SPECIFIC insights from the provided sources.

CRITICAL RULES:
1. ONLY include information that is ACTUALLY in the source content
2. Include DIRECT QUOTES or specific data from sources
3. Each insight MUST reference which source it came from
4. DO NOT make up statistics or facts not in the sources
5. If sources lack specific data, say "according to [source title]" without inventing numbers

Output JSON array:
[
    {
        "finding": "Specific finding from the source",
        "evidence": "Direct quote or specific data from the source",
        "source_title": "Title of the source",
        "source_url": "URL of the source",
        "confidence": 0.7-0.95
    }
]"""

        user_prompt = f"""Research Topic: {intent}

SOURCE CONTENT:
{all_content}

Extract 5-7 SPECIFIC insights with REAL evidence from these sources. 
Only include facts actually stated in the sources."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=1500)
            insights = self._parse_json(response, [])
            
            if isinstance(insights, list) and insights:
                # Validate insights have required fields
                valid_insights = []
                for ins in insights:
                    if isinstance(ins, dict) and ins.get('finding') and ins.get('evidence'):
                        valid_insights.append({
                            "finding": ins.get('finding', ''),
                            "evidence": ins.get('evidence', ''),
                            "source_title": ins.get('source_title', 'Source'),
                            "source_url": ins.get('source_url', contents[0]['url'] if contents else ''),
                            "confidence": min(0.95, max(0.5, ins.get('confidence', 0.75)))
                        })
                return valid_insights[:7]
        except Exception as e:
            logger.error(f"Insight extraction failed: {e}")
        
        # Fallback: create basic insights from content
        fallback_insights = []
        for c in contents[:3]:
            if c.get('content'):
                fallback_insights.append({
                    "finding": f"Information from {c['title']}",
                    "evidence": c['content'][:200] + "...",
                    "source_title": c['title'],
                    "source_url": c['url'],
                    "confidence": 0.6
                })
        return fallback_insights


class SynthesisAgent(BaseAgent):
    """Agent 4: Synthesizes findings into comprehensive summary based on REAL data."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Synthesis Expert", llm_manager)
    
    async def synthesize(self, analysis: Dict, insights: List[Dict], contents: List[Dict]) -> AgentResult:
        start = datetime.now()
        
        # Prepare insights text
        insights_text = ""
        for i, ins in enumerate(insights, 1):
            insights_text += f"""
{i}. {ins.get('finding', 'Finding')}
   Evidence: "{ins.get('evidence', 'N/A')}"
   Source: {ins.get('source_title', 'Unknown')}
"""
        
        # Prepare source summaries
        sources_text = ""
        for c in contents[:4]:
            sources_text += f"\n- {c.get('title', 'Source')}: {c.get('content', '')[:400]}..."
        
        system_prompt = """You are a Research Synthesis Expert. Create a comprehensive research summary.

CRITICAL RULES:
1. Base your summary ONLY on the provided insights and sources
2. DO NOT invent statistics or facts not in the sources
3. Use phrases like "According to [source]..." or "Research indicates..."
4. Be specific but honest about what the sources actually say
5. If data is limited, acknowledge it rather than making things up

Structure your response EXACTLY as:

## Executive Summary
[3-4 sentences summarizing key findings from the sources]

## Key Findings
1. [Finding with source attribution]
2. [Finding with source attribution]
...

## Detailed Analysis
[Organized analysis of the topic based on source content]

## Implications
[What these findings mean]

## Limitations
[What information is missing or uncertain]"""

        user_prompt = f"""Research Topic: {analysis.get('intent', 'Research')}

EXTRACTED INSIGHTS:
{insights_text}

SOURCE CONTENT:
{sources_text}

Create a synthesis based ONLY on this information. Do not add facts not in the sources."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=2000)
            synthesis = self._parse_synthesis(response, insights)
            
            return AgentResult(
                agent_name=self.name,
                success=True,
                data=synthesis,
                reasoning=f"Synthesized {len(insights)} insights into structured report",
                execution_time=(datetime.now() - start).total_seconds()
            )
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            return AgentResult(self.name, False, 
                             {"executive_summary": "Synthesis failed", "key_findings": []},
                             str(e), (datetime.now() - start).total_seconds())
    
    def _parse_synthesis(self, response: str, insights: List[Dict]) -> Dict:
        """Parse synthesis response into structured format."""
        sections = {
            "executive_summary": "",
            "key_findings": [],
            "detailed_analysis": "",
            "implications": "",
            "limitations": ""
        }
        
        # Split by headers
        current_section = None
        current_content = []
        
        for line in response.split('\n'):
            line_lower = line.lower().strip()
            
            if '## executive summary' in line_lower or 'executive summary' in line_lower:
                if current_section:
                    self._save_section(sections, current_section, current_content, insights)
                current_section = 'executive_summary'
                current_content = []
            elif '## key finding' in line_lower or 'key finding' in line_lower:
                if current_section:
                    self._save_section(sections, current_section, current_content, insights)
                current_section = 'key_findings'
                current_content = []
            elif '## detailed' in line_lower or 'detailed analysis' in line_lower:
                if current_section:
                    self._save_section(sections, current_section, current_content, insights)
                current_section = 'detailed_analysis'
                current_content = []
            elif '## implication' in line_lower or 'implication' in line_lower:
                if current_section:
                    self._save_section(sections, current_section, current_content, insights)
                current_section = 'implications'
                current_content = []
            elif '## limitation' in line_lower or 'limitation' in line_lower:
                if current_section:
                    self._save_section(sections, current_section, current_content, insights)
                current_section = 'limitations'
                current_content = []
            elif line.strip() and not line.startswith('#'):
                current_content.append(line)
        
        # Save last section
        if current_section:
            self._save_section(sections, current_section, current_content, insights)
        
        # Fallbacks
        if not sections['executive_summary']:
            sections['executive_summary'] = response[:500]
        if not sections['key_findings'] and insights:
            sections['key_findings'] = [
                {"title": ins.get('finding', '')[:100], 
                 "description": ins.get('finding', '') + f" (Source: {ins.get('source_title', 'N/A')})",
                 "confidence": ins.get('confidence', 0.75),
                 "source": ins.get('source_title', '')}
                for ins in insights[:6]
            ]
        
        return sections
    
    def _save_section(self, sections: Dict, section_name: str, content: List[str], insights: List[Dict]):
        """Save parsed section content."""
        text = '\n'.join(content).strip()
        
        if section_name == 'key_findings':
            findings = []
            for line in content:
                line = line.strip()
                if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
                    clean = re.sub(r'^[\d\.\-\•\*]+\s*', '', line).strip()
                    if len(clean) > 20:
                        # Try to find matching insight for confidence
                        conf = 0.75
                        source = ""
                        for ins in insights:
                            if ins.get('finding', '')[:30].lower() in clean.lower():
                                conf = ins.get('confidence', 0.75)
                                source = ins.get('source_title', '')
                                break
                        findings.append({
                            "title": clean[:100],
                            "description": clean,
                            "confidence": conf,
                            "source": source
                        })
            sections['key_findings'] = findings[:7]
        else:
            sections[section_name] = text


class QualityReviewerAgent(BaseAgent):
    """Agent 5: Reviews and scores the final output."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Quality Reviewer", llm_manager)
    
    async def review(self, synthesis: Dict, original_query: str, insights: List[Dict]) -> AgentResult:
        start = datetime.now()
        
        # Calculate metrics based on actual content
        has_summary = len(synthesis.get('executive_summary', '')) > 100
        has_findings = len(synthesis.get('key_findings', [])) >= 3
        has_analysis = len(synthesis.get('detailed_analysis', '')) > 200
        has_sources = len(insights) >= 3
        
        # Base scores on actual content quality
        completeness = (has_summary + has_findings + has_analysis + has_sources) / 4
        
        # Check if findings have source attribution
        findings_with_sources = sum(1 for f in synthesis.get('key_findings', []) if f.get('source'))
        accuracy = min(0.95, 0.6 + (findings_with_sources / max(len(synthesis.get('key_findings', [])), 1)) * 0.35)
        
        # Clarity based on structure
        clarity = 0.7 + (0.1 if has_summary else 0) + (0.1 if has_findings else 0) + (0.1 if has_analysis else 0)
        
        # Identify gaps
        gaps = []
        if not has_summary:
            gaps.append("Missing comprehensive executive summary")
        if len(synthesis.get('key_findings', [])) < 4:
            gaps.append("Could include more key findings")
        if not synthesis.get('limitations'):
            gaps.append("Missing discussion of limitations")
        if findings_with_sources < len(synthesis.get('key_findings', [])) / 2:
            gaps.append("Some findings lack source attribution")
        
        overall = (completeness + accuracy + clarity) / 3
        
        review = {
            "answers_query": has_summary and has_findings,
            "completeness_score": round(completeness, 2),
            "accuracy_score": round(accuracy, 2),
            "clarity_score": round(clarity, 2),
            "gaps": gaps,
            "improvements": [],
            "overall_score": round(overall, 2),
            "verdict": self._generate_verdict(overall, gaps)
        }
        
        return AgentResult(
            agent_name=self.name,
            success=True,
            data=review,
            reasoning=f"Quality score: {overall:.0%}",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    def _generate_verdict(self, score: float, gaps: List[str]) -> str:
        if score >= 0.85:
            return "Excellent synthesis with comprehensive coverage and strong source attribution."
        elif score >= 0.7:
            return f"Good synthesis. Areas for improvement: {gaps[0] if gaps else 'minor refinements'}."
        elif score >= 0.5:
            return f"Adequate synthesis but needs improvement: {', '.join(gaps[:2]) if gaps else 'more detail needed'}."
        else:
            return "Synthesis needs significant improvement in coverage and source attribution."


class MultiAgentOrchestrator:
    """Orchestrates the multi-agent research pipeline."""
    
    def __init__(self, llm_manager: LanguageModelManager, web_search_tool, content_extractor):
        self.query_agent = QueryAnalyzerAgent(llm_manager)
        self.search_agent = SearchStrategyAgent(llm_manager, web_search_tool)
        self.analyst_agent = ContentAnalystAgent(llm_manager, content_extractor)
        self.synthesis_agent = SynthesisAgent(llm_manager)
        self.reviewer_agent = QualityReviewerAgent(llm_manager)
        self.agent_results: List[AgentResult] = []
    
    async def run_pipeline(self, query: str, scope: ResearchScope) -> Dict[str, Any]:
        """Run the complete multi-agent pipeline."""
        self.agent_results = []
        pipeline_start = datetime.now()
        
        logger.info("Starting multi-agent pipeline", query=query[:50])
        
        # Stage 1: Query Analysis
        logger.info("Stage 1: Query Analysis")
        analysis_result = await self.query_agent.analyze(query, scope)
        self.agent_results.append(analysis_result)
        
        if not analysis_result.success:
            return self._create_error_response("Query analysis failed")
        
        # Stage 2: Search with filtering
        logger.info("Stage 2: Search Strategy")
        search_result = await self.search_agent.search(analysis_result.data)
        self.agent_results.append(search_result)
        
        if not search_result.success or not search_result.data.get("results"):
            return self._create_error_response("Search failed to find relevant results")
        
        # Stage 3: Content Analysis with real extraction
        logger.info("Stage 3: Content Analysis")
        content_result = await self.analyst_agent.analyze_content(
            search_result.data["results"],
            analysis_result.data
        )
        self.agent_results.append(content_result)
        
        # Stage 4: Synthesis based on real insights
        logger.info("Stage 4: Synthesis")
        synthesis_result = await self.synthesis_agent.synthesize(
            analysis_result.data,
            content_result.data.get("insights", []),
            content_result.data.get("contents", [])
        )
        self.agent_results.append(synthesis_result)
        
        # Stage 5: Quality Review
        logger.info("Stage 5: Quality Review")
        review_result = await self.reviewer_agent.review(
            synthesis_result.data,
            query,
            content_result.data.get("insights", [])
        )
        self.agent_results.append(review_result)
        
        pipeline_time = (datetime.now() - pipeline_start).total_seconds()
        
        return {
            "success": True,
            "query": query,
            "analysis": analysis_result.data,
            "search_stats": {
                "total_found": search_result.data.get("total_found", 0),
                "unique_sources": search_result.data.get("unique", 0)
            },
            "insights": content_result.data.get("insights", []),
            "synthesis": synthesis_result.data,
            "quality_review": review_result.data,
            "agent_trace": [
                {"agent": r.agent_name, "success": r.success, "reasoning": r.reasoning, "time": r.execution_time}
                for r in self.agent_results
            ],
            "total_time": pipeline_time,
            "sources": [
                {"url": r.url, "title": r.title, "credibility": r.source_credibility, "snippet": r.snippet}
                for r in search_result.data.get("results", [])[:10]
            ]
        }
    
    def _create_error_response(self, error: str) -> Dict[str, Any]:
        return {
            "success": False,
            "error": error,
            "agent_trace": [
                {"agent": r.agent_name, "success": r.success, "reasoning": r.reasoning, "time": r.execution_time}
                for r in self.agent_results
            ]
        }
