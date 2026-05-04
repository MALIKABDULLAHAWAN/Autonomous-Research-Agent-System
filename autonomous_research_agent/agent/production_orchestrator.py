"""
Production-Level Research Orchestrator
11-Agent Pipeline for Enterprise Research
"""

import asyncio
from typing import Dict, List, Any, Optional
from datetime import datetime
import structlog
from dataclasses import dataclass

from ..llm.language_model_manager import LanguageModelManager
from ..models.data_models import ResearchScope
from .deep_research_system import (
    QueryExpansionAgent, MassSearchAgent, DeepContentExtractionAgent,
    DocumentAnalysisAgent, CrossReferenceAgent, ComprehensiveSynthesisAgent,
    QualityAssuranceAgent, AgentResult
)
from .specialized_agents import (
    FactCheckingAgent, TrendAnalysisAgent, CompetitiveAnalysisAgent,
    RiskAssessmentAgent
)

logger = structlog.get_logger(__name__)


@dataclass
class ProductionResearchResult:
    """Complete production research result with all agent outputs."""
    success: bool
    query: str
    executive_summary: str
    detailed_analysis: str
    key_findings: List[Dict]
    insights: List[Dict]
    themes: List[Dict]
    fact_checks: List[Dict]
    trends: List[Dict]
    competitive_analysis: Dict
    risk_assessment: Dict
    sources: List[Dict]
    quality_metrics: Dict
    agent_trace: List[Dict]
    total_time: float
    metadata: Dict


class ProductionResearchOrchestrator:
    """Production-level orchestrator with 11 specialized agents."""
    
    def __init__(self, llm_manager: LanguageModelManager, web_search_tool, content_extractor):
        # Core 7 agents
        self.query_agent = QueryExpansionAgent(llm_manager)
        self.search_agent = MassSearchAgent(llm_manager, web_search_tool)
        self.extraction_agent = DeepContentExtractionAgent(llm_manager, content_extractor)
        self.analysis_agent = DocumentAnalysisAgent(llm_manager)
        self.crossref_agent = CrossReferenceAgent(llm_manager)
        self.synthesis_agent = ComprehensiveSynthesisAgent(llm_manager)
        self.quality_agent = QualityAssuranceAgent(llm_manager)
        
        # Specialized 4 agents
        self.fact_check_agent = FactCheckingAgent(llm_manager)
        self.trend_agent = TrendAnalysisAgent(llm_manager)
        self.competitive_agent = CompetitiveAnalysisAgent(llm_manager)
        self.risk_agent = RiskAssessmentAgent(llm_manager)
        
        self.agent_results: List[AgentResult] = []
    
    async def run_production_research(self, query: str, scope: ResearchScope = ResearchScope.COMPREHENSIVE) -> ProductionResearchResult:
        """Run the complete 11-agent production research pipeline."""
        self.agent_results = []
        pipeline_start = datetime.now()
        
        logger.info("Starting PRODUCTION research pipeline", query=query[:50], agents=11)
        
        try:
            # Phase 1: Core Research (Agents 1-7)
            core_results = await self._run_core_research(query, scope)
            
            if not core_results["success"]:
                return self._create_error_result(query, "Core research failed")
            
            # Phase 2: Specialized Analysis (Agents 8-11)
            specialized_results = await self._run_specialized_analysis(
                core_results, query
            )
            
            # Phase 3: Final Integration
            final_result = await self._integrate_results(
                core_results, specialized_results, query, pipeline_start
            )
            
            logger.info("Production research completed", 
                       query=query[:50], 
                       total_time=final_result.total_time,
                       quality=final_result.quality_metrics.get('overall', 0))
            
            return final_result
            
        except Exception as e:
            logger.error("Production research failed", query=query, error=str(e))
            return self._create_error_result(query, str(e))
    
    async def _run_core_research(self, query: str, scope: ResearchScope) -> Dict[str, Any]:
        """Run the core 7-agent research pipeline."""
        
        # Stage 1: Query Expansion
        logger.info("Stage 1/11: Query Expansion")
        query_result = await self.query_agent.expand_query(query, scope)
        self.agent_results.append(query_result)
        
        # Stage 2: Mass Search
        logger.info("Stage 2/11: Mass Search")
        search_result = await self.search_agent.mass_search(query_result.data)
        self.agent_results.append(search_result)
        
        if not search_result.success:
            return {"success": False, "error": "Search failed"}
        
        # Stage 3: Content Extraction
        logger.info("Stage 3/11: Content Extraction")
        extraction_result = await self.extraction_agent.extract_all_content(
            search_result.data.get('results', []),
            query_result.data
        )
        self.agent_results.append(extraction_result)
        
        # Stage 4: Document Analysis
        logger.info("Stage 4/11: Document Analysis")
        analysis_result = await self.analysis_agent.analyze_documents(
            extraction_result.data.get('documents', []),
            query_result.data
        )
        self.agent_results.append(analysis_result)
        
        # Stage 5: Cross-Reference
        logger.info("Stage 5/11: Cross-Reference Analysis")
        crossref_result = await self.crossref_agent.cross_reference(
            analysis_result.data,
            query_result.data
        )
        self.agent_results.append(crossref_result)
        
        # Stage 6: Synthesis
        logger.info("Stage 6/11: Comprehensive Synthesis")
        synthesis_result = await self.synthesis_agent.synthesize(
            crossref_result.data,
            analysis_result.data,
            query_result.data
        )
        self.agent_results.append(synthesis_result)
        
        # Stage 7: Quality Assurance
        logger.info("Stage 7/11: Quality Assurance")
        quality_result = await self.quality_agent.assess_quality(
            synthesis_result.data,
            query_result.data
        )
        self.agent_results.append(quality_result)
        
        return {
            "success": True,
            "query_expansion": query_result.data,
            "search_stats": search_result.data,
            "extraction_stats": extraction_result.data,
            "analysis": analysis_result.data,
            "cross_reference": crossref_result.data,
            "synthesis": synthesis_result.data,
            "quality": quality_result.data
        }
    
    async def _run_specialized_analysis(self, core_results: Dict, query: str) -> Dict[str, Any]:
        """Run the specialized 4-agent analysis pipeline."""
        
        insights = core_results["analysis"].get("insights", [])
        sources = core_results["analysis"].get("source_summaries", [])
        
        # Stage 8: Fact Checking
        logger.info("Stage 8/11: Fact Checking")
        fact_check_result = await self.fact_check_agent.fact_check(insights, sources)
        self.agent_results.append(fact_check_result)
        
        # Stage 9: Trend Analysis
        logger.info("Stage 9/11: Trend Analysis")
        trend_result = await self.trend_agent.analyze_trends(insights, sources, query)
        self.agent_results.append(trend_result)
        
        # Stage 10: Competitive Analysis
        logger.info("Stage 10/11: Competitive Analysis")
        competitive_result = await self.competitive_agent.analyze_competition(insights, sources, query)
        self.agent_results.append(competitive_result)
        
        # Stage 11: Risk Assessment
        logger.info("Stage 11/11: Risk Assessment")
        risk_result = await self.risk_agent.assess_risks(insights, sources, query)
        self.agent_results.append(risk_result)
        
        return {
            "fact_checks": fact_check_result.data,
            "trends": trend_result.data,
            "competitive": competitive_result.data,
            "risks": risk_result.data
        }
    
    async def _integrate_results(self, core_results: Dict, specialized_results: Dict, 
                               query: str, start_time: datetime) -> ProductionResearchResult:
        """Integrate all results into final production result."""
        
        total_time = (datetime.now() - start_time).total_seconds()
        
        # Extract key data
        synthesis = core_results.get("synthesis", {})
        quality = core_results.get("quality", {})
        analysis = core_results.get("analysis", {})
        
        # Build comprehensive findings
        key_findings = []
        
        # Add core findings
        for finding in synthesis.get("major_findings", [])[:10]:
            if isinstance(finding, dict):
                key_findings.append({
                    "type": "core_finding",
                    "finding": finding.get("finding", ""),
                    "evidence": finding.get("evidence", ""),
                    "confidence": finding.get("confidence", 0.8),
                    "source": finding.get("source", "")
                })
        
        # Add trend findings
        for trend in specialized_results.get("trends", {}).get("trends", [])[:5]:
            key_findings.append({
                "type": "trend",
                "finding": f"Trend: {trend.get('name', '')}",
                "evidence": trend.get("description", ""),
                "confidence": trend.get("confidence", 0.7),
                "direction": trend.get("direction", "")
            })
        
        # Add competitive findings
        competitive_map = specialized_results.get("competitive", {}).get("competitive_map", {})
        for leader in competitive_map.get("market_leaders", [])[:3]:
            key_findings.append({
                "type": "competitive",
                "finding": f"Market Leader: {leader.get('name', '')}",
                "evidence": f"Position: {leader.get('position', '')}, Strengths: {', '.join(leader.get('strengths', []))}",
                "confidence": 0.8
            })
        
        # Add risk findings
        for risk_cat in specialized_results.get("risks", {}).get("risk_categories", [])[:3]:
            for risk in risk_cat.get("risks", [])[:2]:
                key_findings.append({
                    "type": "risk",
                    "finding": f"Risk: {risk.get('risk', '')}",
                    "evidence": f"Category: {risk_cat.get('category', '')}, Severity: {risk.get('severity', '')}",
                    "confidence": 0.7,
                    "severity": risk.get("severity", "medium")
                })
        
        # Calculate enhanced quality metrics
        quality_metrics = quality.get("scores", {})
        quality_metrics.update({
            "fact_check_score": self._calculate_fact_check_score(specialized_results.get("fact_checks", {})),
            "trend_confidence": self._calculate_trend_confidence(specialized_results.get("trends", {})),
            "competitive_coverage": self._calculate_competitive_coverage(specialized_results.get("competitive", {})),
            "risk_assessment_completeness": self._calculate_risk_completeness(specialized_results.get("risks", {}))
        })
        
        return ProductionResearchResult(
            success=True,
            query=query,
            executive_summary=synthesis.get("executive_summary", ""),
            detailed_analysis=synthesis.get("detailed_analysis", ""),
            key_findings=key_findings,
            insights=analysis.get("insights", []),
            themes=core_results.get("cross_reference", {}).get("themes", []),
            fact_checks=specialized_results.get("fact_checks", {}).get("fact_checks", []),
            trends=specialized_results.get("trends", {}).get("trends", []),
            competitive_analysis=specialized_results.get("competitive", {}),
            risk_assessment=specialized_results.get("risks", {}),
            sources=self._filter_relevant_sources(analysis.get("source_summaries", []), query),
            quality_metrics=quality_metrics,
            agent_trace=[
                {"agent": r.agent_name, "success": r.success, "reasoning": r.reasoning, "time": r.execution_time}
                for r in self.agent_results
            ],
            total_time=total_time,
            metadata={
                "agents_used": 11,
                "documents_analyzed": analysis.get("documents_analyzed", 0),
                "insights_extracted": len(analysis.get("insights", [])),
                "themes_identified": len(core_results.get("cross_reference", {}).get("themes", [])),
                "trends_identified": len(specialized_results.get("trends", {}).get("trends", [])),
                "risks_identified": sum(len(cat.get("risks", [])) for cat in specialized_results.get("risks", {}).get("risk_categories", [])),
                "fact_checks_performed": len(specialized_results.get("fact_checks", {}).get("fact_checks", [])),
                "competitive_entities": specialized_results.get("competitive", {}).get("total_entities", 0)
            }
        )
    
    def _calculate_fact_check_score(self, fact_checks: Dict) -> float:
        """Calculate fact-checking quality score."""
        total_checks = fact_checks.get("total_checked", 0)
        verified = fact_checks.get("verified_claims", 0)
        
        if total_checks == 0:
            return 0.5
        
        return min(1.0, 0.5 + (verified / total_checks) * 0.5)
    
    def _calculate_trend_confidence(self, trends: Dict) -> float:
        """Calculate trend analysis confidence."""
        trend_list = trends.get("trends", [])
        if not trend_list:
            return 0.5
        
        avg_confidence = sum(t.get("confidence", 0.5) for t in trend_list) / len(trend_list)
        return avg_confidence
    
    def _calculate_competitive_coverage(self, competitive: Dict) -> float:
        """Calculate competitive analysis coverage."""
        entities = competitive.get("total_entities", 0)
        competitive_map = competitive.get("competitive_map", {})
        leaders = len(competitive_map.get("market_leaders", []))
        
        if entities == 0:
            return 0.5
        
        return min(1.0, 0.3 + (entities / 20) * 0.4 + (leaders / 10) * 0.3)
    
    def _calculate_risk_completeness(self, risks: Dict) -> float:
        """Calculate risk assessment completeness."""
        categories = len(risks.get("risk_categories", []))
        total_risks = sum(len(cat.get("risks", [])) for cat in risks.get("risk_categories", []))
        mitigation_strategies = len(risks.get("mitigation_strategies", []))
        
        if categories == 0:
            return 0.5
        
        return min(1.0, 0.3 + (categories / 6) * 0.3 + (total_risks / 20) * 0.2 + (mitigation_strategies / 10) * 0.2)
    
    def _filter_relevant_sources(self, sources: List[Dict], query: str) -> List[Dict]:
        """Filter sources to only include relevant ones."""
        topic_words = set(word.lower() for word in query.split() if len(word) > 3)
        
        relevant = []
        for src in sources:
            title = src.get('title', '').lower()
            summary = src.get('summary', '').lower()
            combined = title + " " + summary
            
            matches = sum(1 for word in topic_words if word in combined)
            if matches >= 1:
                src['relevance'] = min(1.0, 0.5 + matches * 0.15)
                relevant.append(src)
        
        relevant.sort(key=lambda x: x.get('relevance', 0), reverse=True)
        return relevant[:25]  # Top 25 relevant sources
    
    def _create_error_result(self, query: str, error: str) -> ProductionResearchResult:
        """Create error result."""
        return ProductionResearchResult(
            success=False,
            query=query,
            executive_summary=f"Research failed: {error}",
            detailed_analysis="",
            key_findings=[],
            insights=[],
            themes=[],
            fact_checks=[],
            trends=[],
            competitive_analysis={},
            risk_assessment={},
            sources=[],
            quality_metrics={"overall": 0.0},
            agent_trace=[
                {"agent": r.agent_name, "success": r.success, "reasoning": r.reasoning, "time": r.execution_time}
                for r in self.agent_results
            ],
            total_time=0.0,
            metadata={"error": error}
        )