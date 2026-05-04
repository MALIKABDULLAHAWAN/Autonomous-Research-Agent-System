"""
Interactive Agents for Two-Way Questioning and Conversational RAG
New agents that enable interactive questioning and conversational interactions
"""

import asyncio
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import structlog
import json
import re

from ..llm.language_model_manager import LanguageModelManager
from .deep_research_system import BaseAgent, AgentResult
from ..rag.rag_system import RAGSystem

logger = structlog.get_logger(__name__)


class QuestionGenerationAgent(BaseAgent):
    """Agent 12: Generates clarifying questions to ask the user for better research."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Question Generation Agent", llm_manager)
    
    async def generate_clarifying_questions(
        self, 
        query: str, 
        context: Optional[Dict] = None
    ) -> AgentResult:
        """Generate 2-3 clarifying questions to better understand user intent."""
        start = datetime.now()
        
        system_prompt = """You are a research assistant that asks clarifying questions to better understand user queries.
Generate 2-3 specific, helpful questions that will improve the research quality.
Questions should be:
- Specific and actionable
- Helpful for narrowing down the research scope
- Not too broad or vague
- Focused on key aspects that might be ambiguous

Output JSON format:
{
    "questions": [
        {
            "question": "What specific aspect of X are you most interested in?",
            "reason": "Helps narrow down the focus",
            "category": "scope|depth|domain|timeframe"
        }
    ],
    "confidence": 0.0-1.0,
    "reasoning": "Why these questions are important"
}"""

        context_text = ""
        if context:
            context_text = f"\nPrevious context: {json.dumps(context, indent=2)}"
        
        user_prompt = f"""User query: {query}
{context_text}

Generate clarifying questions:"""

        try:
            # Use synchronous call since _call_llm is sync
            response = self._call_llm(system_prompt, user_prompt, max_tokens=500)
            
            result = self._parse_json(response, {"questions": []})
            
            return AgentResult(
                agent_name=self.name,
                success=True,
                data=result,
                reasoning="Generated clarifying questions to improve research quality",
                execution_time=(datetime.now() - start).total_seconds()
            )
        except Exception as e:
            logger.error("Question generation failed", error=str(e))
            return AgentResult(
                agent_name=self.name,
                success=False,
                data={"questions": []},
                reasoning=f"Failed to generate questions: {str(e)}",
                execution_time=(datetime.now() - start).total_seconds()
            )


class ClarificationAgent(BaseAgent):
    """Agent 13: Processes user answers to clarifying questions and refines query."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Clarification Agent", llm_manager)
    
    async def refine_query_with_answers(
        self,
        original_query: str,
        questions: List[Dict],
        answers: Dict[str, str]
    ) -> AgentResult:
        """Refine the original query based on user answers."""
        start = datetime.now()
        
        system_prompt = """You are a research assistant that refines queries based on user clarifications.
Combine the original query with the user's answers to create a more specific, refined query.
The refined query should:
- Incorporate all the clarifications
- Be more specific than the original
- Maintain the original intent
- Be optimized for search and research"""

        qa_pairs = []
        for q in questions:
            q_id = q.get('question', '')
            if q_id in answers:
                qa_pairs.append(f"Q: {q_id}\nA: {answers[q_id]}")
        
        user_prompt = f"""Original query: {original_query}

Clarifications:
{chr(10).join(qa_pairs)}

Generate refined query:"""

        try:
            refined_query = self._call_llm(system_prompt, user_prompt, max_tokens=300)
            
            # Extract the refined query (remove markdown if present)
            refined_query = re.sub(r'^#+\s*', '', refined_query.strip())
            refined_query = re.sub(r'^Refined query:\s*', '', refined_query, flags=re.IGNORECASE)
            refined_query = refined_query.strip('"').strip("'")
            
            return AgentResult(
                agent_name=self.name,
                success=True,
                data={
                    "original_query": original_query,
                    "refined_query": refined_query,
                    "clarifications": answers
                },
                reasoning=f"Refined query based on {len(answers)} clarifications",
                execution_time=(datetime.now() - start).total_seconds()
            )
        except Exception as e:
            logger.error("Query refinement failed", error=str(e))
            return AgentResult(
                agent_name=self.name,
                success=False,
                data={"refined_query": original_query},
                reasoning=f"Failed to refine query: {str(e)}",
                execution_time=(datetime.now() - start).total_seconds()
            )


class InteractiveQuestioningAgent(BaseAgent):
    """Agent 14: Manages interactive two-way questioning during research."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Interactive Questioning Agent", llm_manager)
        self.question_agent = QuestionGenerationAgent(llm_manager)
        self.clarification_agent = ClarificationAgent(llm_manager)
    
    async def conduct_interactive_research(
        self,
        initial_query: str,
        user_responses: Optional[Dict[str, str]] = None
    ) -> Tuple[str, List[Dict]]:
        """Conduct research with interactive questioning.
        
        Returns:
            Tuple of (refined_query, questions_to_ask)
        """
        if user_responses is None:
            # First iteration - generate questions
            result = await self.question_agent.generate_clarifying_questions(initial_query)
            questions = result.data.get("questions", [])
            return initial_query, questions
        else:
            # User has answered - refine query
            # Get questions from context or regenerate
            result = await self.question_agent.generate_clarifying_questions(initial_query)
            questions = result.data.get("questions", [])
            
            refine_result = await self.clarification_agent.refine_query_with_answers(
                initial_query, questions, user_responses
            )
            
            refined_query = refine_result.data.get("refined_query", initial_query)
            return refined_query, []


class ConversationalRAGAgent(BaseAgent):
    """Agent 15: Conversational chatbot focused on RAG but can expand beyond it."""
    
    def __init__(self, llm_manager: LanguageModelManager, rag_system: RAGSystem):
        super().__init__("Conversational RAG Agent", llm_manager)
        self.rag_system = rag_system
        self.conversation_history: List[Dict[str, str]] = []
    
    async def chat(
        self,
        user_message: str,
        conversation_id: Optional[str] = None,
        use_rag: bool = True,
        max_context: int = 5
    ) -> Dict[str, Any]:
        """Have a conversational interaction with RAG context.
        
        Args:
            user_message: User's message
            conversation_id: Optional conversation ID for history
            use_rag: Whether to use RAG for context
            max_context: Maximum conversation turns to include
            
        Returns:
            Dict with response, sources, and metadata
        """
        start = datetime.now()
        
        # Add user message to history
        self.conversation_history.append({"role": "user", "content": user_message})
        
        # Retrieve RAG context if enabled
        rag_context = ""
        rag_sources = []
        
        if use_rag:
            try:
                # Search RAG for relevant context
                search_results = self.rag_system.search(user_message, top_k=3)
                
                if search_results:
                    rag_context = "\n\nRelevant Knowledge Base Context:\n"
                    for i, result in enumerate(search_results[:3], 1):
                        rag_context += f"{i}. {result.get('content', '')[:300]}...\n"
                        rag_sources.append({
                            "source": result.get('metadata', {}).get('source_url', ''),
                            "relevance": result.get('score', 0.0)
                        })
            except Exception as e:
                logger.warning("RAG search failed", error=str(e))
        
        # Build conversation context
        recent_history = self.conversation_history[-max_context:]
        conversation_context = "\n".join([
            f"{msg['role'].capitalize()}: {msg['content']}"
            for msg in recent_history[:-1]  # Exclude current message
        ])
        
        system_prompt = """You are a helpful research assistant having a one-on-one conversation.
You have access to a knowledge base (RAG) that contains research findings and information.

Guidelines:
1. **Primary Focus**: Use RAG context when available and relevant
2. **Expansion**: If the question is related to RAG content but not directly in it, use your knowledge to provide helpful related information
3. **Honesty**: If you don't know something and it's not in RAG, say so
4. **Conversational**: Be natural, helpful, and engaging
5. **Citations**: When using RAG content, mention it naturally
6. **Related Topics**: If asked about something related to RAG content, provide context and connections

Be conversational, helpful, and accurate."""

        user_prompt = f"""Conversation History:
{conversation_context}

{rag_context}

User: {user_message}
Assistant:"""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=800)
            
            # Add assistant response to history
            self.conversation_history.append({"role": "assistant", "content": response})
            
            # Determine if response used RAG
            used_rag = use_rag and len(rag_sources) > 0
            expanded_beyond_rag = use_rag and len(rag_sources) > 0 and len(response) > 200
            
            return {
                "response": response,
                "sources": rag_sources,
                "used_rag": used_rag,
                "expanded_beyond_rag": expanded_beyond_rag,
                "conversation_turns": len(self.conversation_history) // 2,
                "execution_time": (datetime.now() - start).total_seconds()
            }
        except Exception as e:
            logger.error("Conversational chat failed", error=str(e))
            return {
                "response": f"I apologize, but I encountered an error: {str(e)}",
                "sources": [],
                "used_rag": False,
                "expanded_beyond_rag": False,
                "conversation_turns": len(self.conversation_history) // 2,
                "execution_time": (datetime.now() - start).total_seconds()
            }
    
    def reset_conversation(self):
        """Reset conversation history."""
        self.conversation_history = []
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get current conversation history."""
        return self.conversation_history.copy()


class FollowUpQuestionAgent(BaseAgent):
    """Agent 16: Generates follow-up questions based on research findings."""
    
    def __init__(self, llm_manager: LanguageModelManager):
        super().__init__("Follow-Up Question Agent", llm_manager)
    
    async def generate_follow_up_questions(
        self,
        research_findings: Dict[str, Any],
        user_query: str
    ) -> AgentResult:
        """Generate follow-up questions based on research findings."""
        start = datetime.now()
        
        system_prompt = """You are a research assistant that generates insightful follow-up questions.
Based on the research findings, generate 3-5 follow-up questions that:
- Explore deeper aspects of the topic
- Connect related concepts
- Identify gaps or areas for further research
- Are thought-provoking and valuable

Output JSON:
{
    "questions": [
        {
            "question": "What are the implications of X?",
            "category": "implications|deeper_dive|related_topics|gaps",
            "reason": "Why this question is valuable"
        }
    ]
}"""

        findings_text = f"""
Research Summary: {research_findings.get('executive_summary', '')[:500]}
Key Findings: {len(research_findings.get('key_findings', []))} findings
Sources: {len(research_findings.get('citations', []))} sources
"""

        user_prompt = f"""Original Query: {user_query}

{findings_text}

Generate follow-up questions:"""

        try:
            response = self._call_llm(system_prompt, user_prompt, max_tokens=600)
            
            result = self._parse_json(response, {"questions": []})
            
            return AgentResult(
                agent_name=self.name,
                success=True,
                data=result,
                reasoning="Generated follow-up questions based on research findings",
                execution_time=(datetime.now() - start).total_seconds()
            )
        except Exception as e:
            logger.error("Follow-up question generation failed", error=str(e))
            return AgentResult(
                agent_name=self.name,
                success=False,
                data={"questions": []},
                reasoning=f"Failed to generate follow-up questions: {str(e)}",
                execution_time=(datetime.now() - start).total_seconds()
            )

