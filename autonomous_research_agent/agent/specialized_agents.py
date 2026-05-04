"""
Specialized Research Agents for Production-Level System
Additional agents for enhanced research capabilities
"""

import asyncio
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime
import structlog
import re
import json
from collections import defaultdict

from ..llm.language_model_manager import LanguageModelManager
from .base_agent import BaseAgent, AgentResult

logger = structlog.get_logger(__name__)


class FactCheckingAgent(BaseAgent):
    """Agent 8: Fact-checks claims against multiple sources."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Fact-Checking Agent", llm_manager)
    
    async def fact_check(self, insights: List[Dict], sources: List[Dict]) -> AgentResult:
        start = datetime.now()
        
        fact_checks = []
        contradictions = []
        
        # Group insights by claim type
        claims = self._extract_claims(insights)
        
        for claim in claims[:15]:  # Check top 15 claims
            verification = await self._verify_claim(claim, sources)
            if verification:
                fact_checks.append(verification)
                if verification.get('status') == 'contradicted':
                    contradictions.append(verification)
        
        return AgentResult(
            agent_name=self.name,
            success=True,
            data={
                "fact_checks": fact_checks,
                "contradictions": contradictions,
                "verified_claims": len([f for f in fact_checks if f.get('status') == 'verified']),
                "disputed_claims": len([f for f in fact_checks if f.get('status') == 'disputed']),
                "total_checked": len(fact_checks)
            },
            reasoning=f"Fact-checked {len(fact_checks)} claims, found {len(contradictions)} contradictions",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    def _extract_claims(self, insights: List[Dict]) -> List[Dict]:
        """Extract factual claims from insights."""
        claims = []
        for insight in insights:
            point = insight.get('point', '')
            evidence = insight.get('evidence', '')
            
            # Look for numerical claims, dates, specific facts
            if any(pattern in point.lower() for pattern in ['%', 'percent', 'billion', 'million', '2024', '2023', 'study', 'research']):
                claims.append({
                    'claim': point,
                    'evidence': evidence,
                    'source': insight.get('source_url', ''),
                    'confidence': insight.get('confidence', 0.5)
                })
        
        return claims
    
    async def _verify_claim(self, claim: Dict, sources: List[Dict]) -> Optional[Dict]:
        """Verify a claim against available sources."""
        
        system_prompt = """You are a fact-checker. Analyze if the claim is supported by the sources.

Output JSON:
{
    "claim": "the claim being checked",
    "status": "verified|disputed|contradicted|insufficient",
    "supporting_sources": ["source1", "source2"],
    "contradicting_sources": ["source3"],
    "confidence": 0.0-1.0,
    "explanation": "brief explanation"
}

Status definitions:
- verified: Multiple sources support the claim
- disputed: Sources have conflicting information
- contradicted: Sources contradict the claim
- insufficient: Not enough information to verify"""

        sources_text = "\n".join([f"- {s.get('title', '')}: {s.get('summary', '')[:200]}" for s in sources[:10]])
        
        user_prompt = f"""Claim to verify: {claim.get('claim', '')}
Original evidence: {claim.get('evidence', '')}

Available sources:
{sources_text}

Verify this claim against the sources."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=500)
            result = self._parse_json(response, {})
            return result
        except Exception as e:
            logger.debug(f"Fact check failed: {e}")
            return None


class TrendAnalysisAgent(BaseAgent):
    """Agent 9: Analyzes trends and patterns over time."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Trend Analysis Agent", llm_manager)
    
    async def analyze_trends(self, insights: List[Dict], sources: List[Dict], topic: str) -> AgentResult:
        start = datetime.now()
        
        # Extract temporal information
        temporal_data = self._extract_temporal_data(insights, sources)
        
        # Identify trends
        trends = await self._identify_trends(temporal_data, topic)
        
        # Predict future developments
        predictions = await self._generate_predictions(trends, topic)
        
        return AgentResult(
            agent_name=self.name,
            success=True,
            data={
                "trends": trends,
                "predictions": predictions,
                "temporal_data": temporal_data,
                "trend_count": len(trends)
            },
            reasoning=f"Identified {len(trends)} trends with {len(predictions)} predictions",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    def _extract_temporal_data(self, insights: List[Dict], sources: List[Dict]) -> List[Dict]:
        """Extract time-based information from insights and sources."""
        temporal = []
        
        # Look for dates, years, temporal keywords
        temporal_patterns = [
            r'20(2[0-4]|1[0-9])',  # Years 2010-2024
            r'(january|february|march|april|may|june|july|august|september|october|november|december)',
            r'(recent|latest|new|emerging|future|upcoming|next)',
            r'(growth|increase|decrease|decline|rise|fall)',
            r'(\d+%|\d+\.\d+%)',  # Percentages
        ]
        
        for insight in insights:
            point = insight.get('point', '').lower()
            evidence = insight.get('evidence', '').lower()
            combined = point + " " + evidence
            
            matches = []
            for pattern in temporal_patterns:
                matches.extend(re.findall(pattern, combined, re.IGNORECASE))
            
            if matches:
                temporal.append({
                    'insight': insight.get('point', ''),
                    'evidence': insight.get('evidence', ''),
                    'temporal_markers': matches,
                    'source': insight.get('source_title', ''),
                    'confidence': insight.get('confidence', 0.5)
                })
        
        return temporal
    
    async def _identify_trends(self, temporal_data: List[Dict], topic: str) -> List[Dict]:
        """Identify trends from temporal data."""
        
        system_prompt = f"""Analyze the temporal data to identify 3-5 key trends related to "{topic}".

Output JSON:
{{
    "trends": [
        {{
            "name": "trend name",
            "description": "detailed description",
            "direction": "increasing|decreasing|stable|volatile",
            "timeframe": "timeframe of the trend",
            "evidence": ["supporting evidence 1", "evidence 2"],
            "confidence": 0.0-1.0
        }}
    ]
}}

Focus on:
- Growth patterns
- Adoption rates
- Market changes
- Technology evolution
- Investment trends"""

        data_text = "\n".join([f"- {d.get('insight', '')}: {d.get('temporal_markers', [])}" for d in temporal_data[:15]])
        
        user_prompt = f"""Topic: {topic}

Temporal data:
{data_text}

Identify key trends from this data."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=800)
            result = self._parse_json(response, {})
            return result.get('trends', [])
        except Exception as e:
            logger.debug(f"Trend analysis failed: {e}")
            return []
    
    async def _generate_predictions(self, trends: List[Dict], topic: str) -> List[Dict]:
        """Generate future predictions based on trends."""
        
        system_prompt = f"""Based on the identified trends, generate 3-5 predictions for the future of "{topic}".

Output JSON:
{{
    "predictions": [
        {{
            "prediction": "specific prediction",
            "timeframe": "when this might happen",
            "probability": "high|medium|low",
            "supporting_trends": ["trend1", "trend2"],
            "implications": "what this means"
        }}
    ]
}}"""

        trends_text = "\n".join([f"- {t.get('name', '')}: {t.get('description', '')}" for t in trends])
        
        user_prompt = f"""Topic: {topic}

Current trends:
{trends_text}

Generate future predictions based on these trends."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=600)
            result = self._parse_json(response, {})
            return result.get('predictions', [])
        except Exception as e:
            logger.debug(f"Prediction generation failed: {e}")
            return []


class CompetitiveAnalysisAgent(BaseAgent):
    """Agent 10: Analyzes competitive landscape and market positioning."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Competitive Analysis Agent", llm_manager)
    
    async def analyze_competition(self, insights: List[Dict], sources: List[Dict], topic: str) -> AgentResult:
        start = datetime.now()
        
        # Extract company/organization mentions
        entities = self._extract_entities(insights, sources)
        
        # Analyze competitive landscape
        competitive_map = await self._analyze_competitive_landscape(entities, topic)
        
        # Identify market leaders and challengers
        market_analysis = await self._analyze_market_position(competitive_map, topic)
        
        return AgentResult(
            agent_name=self.name,
            success=True,
            data={
                "entities": entities,
                "competitive_map": competitive_map,
                "market_analysis": market_analysis,
                "total_entities": len(entities)
            },
            reasoning=f"Analyzed {len(entities)} entities in competitive landscape",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    def _extract_entities(self, insights: List[Dict], sources: List[Dict]) -> List[Dict]:
        """Extract companies, organizations, and key players."""
        entities = {}
        
        # Common company patterns
        company_patterns = [
            r'\b([A-Z][a-z]+ ?(?:Inc|Corp|LLC|Ltd|Co|Company|Corporation|Technologies|Systems|Solutions|Labs|Research))\b',
            r'\b(Google|Microsoft|Apple|Amazon|Meta|Tesla|OpenAI|Anthropic|IBM|Intel|NVIDIA|AMD)\b',
            r'\b([A-Z][a-z]+(?:soft|tech|corp|sys|lab|works|ware|net|data|ai|ml))\b'
        ]
        
        for insight in insights:
            text = insight.get('point', '') + " " + insight.get('evidence', '')
            
            for pattern in company_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    entity = match if isinstance(match, str) else match[0] if match else ""
                    if entity and len(entity) > 2:
                        if entity not in entities:
                            entities[entity] = {
                                'name': entity,
                                'mentions': 0,
                                'contexts': [],
                                'sources': set()
                            }
                        entities[entity]['mentions'] += 1
                        entities[entity]['contexts'].append(insight.get('point', '')[:100])
                        entities[entity]['sources'].add(insight.get('source_url', ''))
        
        # Convert to list and sort by mentions
        entity_list = []
        for name, data in entities.items():
            data['sources'] = list(data['sources'])
            entity_list.append(data)
        
        entity_list.sort(key=lambda x: x['mentions'], reverse=True)
        return entity_list[:20]  # Top 20 entities
    
    async def _analyze_competitive_landscape(self, entities: List[Dict], topic: str) -> Dict:
        """Analyze the competitive landscape."""
        
        system_prompt = f"""Analyze the competitive landscape for "{topic}" based on the entities mentioned.

Output JSON:
{{
    "market_leaders": [
        {{
            "name": "company name",
            "position": "market leader|challenger|niche player",
            "strengths": ["strength1", "strength2"],
            "market_share_indicator": "high|medium|low"
        }}
    ],
    "key_partnerships": ["partnership1", "partnership2"],
    "market_dynamics": "description of market dynamics",
    "competitive_intensity": "high|medium|low"
}}"""

        entities_text = "\n".join([f"- {e.get('name', '')}: {e.get('mentions', 0)} mentions" for e in entities[:15]])
        
        user_prompt = f"""Topic: {topic}

Key entities mentioned:
{entities_text}

Analyze the competitive landscape."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=800)
            result = self._parse_json(response, {})
            return result
        except Exception as e:
            logger.debug(f"Competitive analysis failed: {e}")
            return {}
    
    async def _analyze_market_position(self, competitive_map: Dict, topic: str) -> Dict:
        """Analyze market positioning and opportunities."""
        
        system_prompt = f"""Based on the competitive landscape, analyze market positioning for "{topic}".

Output JSON:
{{
    "market_size": "estimated market size or growth",
    "growth_opportunities": ["opportunity1", "opportunity2"],
    "barriers_to_entry": ["barrier1", "barrier2"],
    "market_trends": ["trend1", "trend2"],
    "investment_activity": "high|medium|low",
    "regulatory_environment": "description"
}}"""

        competitive_text = json.dumps(competitive_map, indent=2)[:1000]
        
        user_prompt = f"""Topic: {topic}

Competitive landscape:
{competitive_text}

Analyze market positioning and opportunities."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=600)
            result = self._parse_json(response, {})
            return result
        except Exception as e:
            logger.debug(f"Market analysis failed: {e}")
            return {}


class RiskAssessmentAgent(BaseAgent):
    """Agent 11: Identifies risks, challenges, and mitigation strategies."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Risk Assessment Agent", llm_manager)
    
    async def assess_risks(self, insights: List[Dict], sources: List[Dict], topic: str) -> AgentResult:
        start = datetime.now()
        
        # Extract risk-related information
        risk_indicators = self._extract_risk_indicators(insights)
        
        # Categorize risks
        risk_categories = await self._categorize_risks(risk_indicators, topic)
        
        # Generate mitigation strategies
        mitigation_strategies = await self._generate_mitigation_strategies(risk_categories, topic)
        
        return AgentResult(
            agent_name=self.name,
            success=True,
            data={
                "risk_indicators": risk_indicators,
                "risk_categories": risk_categories,
                "mitigation_strategies": mitigation_strategies,
                "total_risks": len(risk_indicators)
            },
            reasoning=f"Identified {len(risk_indicators)} risk indicators across {len(risk_categories)} categories",
            execution_time=(datetime.now() - start).total_seconds()
        )
    
    def _extract_risk_indicators(self, insights: List[Dict]) -> List[Dict]:
        """Extract risk-related information from insights."""
        risk_keywords = [
            'challenge', 'problem', 'issue', 'concern', 'risk', 'threat',
            'limitation', 'barrier', 'obstacle', 'difficulty', 'failure',
            'vulnerability', 'weakness', 'gap', 'shortage', 'lack'
        ]
        
        risk_indicators = []
        for insight in insights:
            point = insight.get('point', '').lower()
            evidence = insight.get('evidence', '').lower()
            
            if any(keyword in point or keyword in evidence for keyword in risk_keywords):
                risk_indicators.append({
                    'risk_description': insight.get('point', ''),
                    'evidence': insight.get('evidence', ''),
                    'source': insight.get('source_title', ''),
                    'confidence': insight.get('confidence', 0.5)
                })
        
        return risk_indicators
    
    async def _categorize_risks(self, risk_indicators: List[Dict], topic: str) -> List[Dict]:
        """Categorize risks into different types."""
        
        system_prompt = f"""Categorize the identified risks for "{topic}" into different risk categories.

Output JSON:
{{
    "risk_categories": [
        {{
            "category": "Technical|Market|Regulatory|Financial|Operational|Strategic",
            "risks": [
                {{
                    "risk": "specific risk description",
                    "severity": "high|medium|low",
                    "probability": "high|medium|low",
                    "impact": "description of potential impact"
                }}
            ]
        }}
    ]
}}"""

        risks_text = "\n".join([f"- {r.get('risk_description', '')}" for r in risk_indicators[:15]])
        
        user_prompt = f"""Topic: {topic}

Identified risks:
{risks_text}

Categorize these risks."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=800)
            result = self._parse_json(response, {})
            return result.get('risk_categories', [])
        except Exception as e:
            logger.debug(f"Risk categorization failed: {e}")
            return []
    
    async def _generate_mitigation_strategies(self, risk_categories: List[Dict], topic: str) -> List[Dict]:
        """Generate mitigation strategies for identified risks."""
        
        system_prompt = f"""Generate mitigation strategies for the identified risk categories in "{topic}".

Output JSON:
{{
    "mitigation_strategies": [
        {{
            "risk_category": "category name",
            "strategies": [
                {{
                    "strategy": "mitigation strategy",
                    "implementation": "how to implement",
                    "effectiveness": "high|medium|low",
                    "cost": "high|medium|low"
                }}
            ]
        }}
    ]
}}"""

        categories_text = "\n".join([f"- {c.get('category', '')}: {len(c.get('risks', []))} risks" for c in risk_categories])
        
        user_prompt = f"""Topic: {topic}

Risk categories:
{categories_text}

Generate mitigation strategies."""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=800)
            result = self._parse_json(response, {})
            return result.get('mitigation_strategies', [])
        except Exception as e:
            logger.debug(f"Mitigation strategy generation failed: {e}")
            return []