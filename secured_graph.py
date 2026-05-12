"""LangGraph implementation with Multi-Agent Orchestration and Security Guardrails."""

import os
from dotenv import load_dotenv
from typing import Annotated, List, Dict, Any, Literal
from typing_extensions import TypedDict

# Load environment variables
load_dotenv()

from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages

from tools import tools

# --- State Definition ---
class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    next_node: str
    security_flag: bool
    research_depth: int

# --- LLM Setup ---
llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), 
    temperature=0.1
)
model_with_tools = llm.bind_tools(tools)

from guardrails_config import check_input_security

# --- Node Functions ---

async def guardrail_node(state: AgentState):
    """Security Guardrail: Checks the user's initial input for safety."""
    messages = state['messages']
    user_input = messages[0].content if messages else ""
    
    security_check = check_input_security(str(user_input))
    
    if not security_check.is_safe:
        return {
            "messages": [AIMessage(content=f"SECURITY ALERT: {security_check.reason}")],
            "security_flag": True,
            "next_node": "end"
        }
    
    return {"security_flag": False, "next_node": "researcher"}

async def researcher_node(state: AgentState):
    """Researcher Agent: Responsible for gathering data and using tools."""
    messages = state['messages']
    
    # System prompt for Researcher
    researcher_prompt = SystemMessage(content=(
        "You are a Senior Research Scientist. Your goal is to gather detailed evidence "
        "using available tools. Be thorough, cite your sources, and focus on technical depth. "
        "If you have enough information, pass the work to the Analyst."
    ))
    
    # Sanitize and prepend prompt if it's the first turn
    if len(messages) <= 1:
        messages = [researcher_prompt] + messages
    
    # Ensure content is string for Groq
    for msg in messages:
        if hasattr(msg, "content") and not isinstance(msg.content, str):
            msg.content = str(msg.content)
            
    response = await model_with_tools.ainvoke(messages)
    return {"messages": [response], "research_depth": state.get("research_depth", 0) + 1}

async def analyst_node(state: AgentState):
    """Analyst Agent: Responsible for synthesizing findings into a final report."""
    messages = state['messages']
    
    analyst_prompt = SystemMessage(content=(
        "You are a Strategic Analyst. Your goal is to take the raw research data "
        "and synthesize it into a coherent, professional report. Focus on implications, "
        "trends, and executive summaries. Do NOT use tools. Provide the final answer."
    ))
    
    # Ensure content is string
    sanitized = []
    for msg in messages:
        if hasattr(msg, "content") and not isinstance(msg.content, str):
            msg.content = str(msg.content)
        sanitized.append(msg)

    response = await llm.ainvoke([analyst_prompt] + sanitized)
    return {"messages": [response]}

def router(state: AgentState) -> Literal["call_tools", "to_analyst", "end"]:
    """Routes the workflow based on the last message."""
    last_message = state['messages'][-1]
    
    if last_message.tool_calls:
        return "call_tools"
    
    # If the researcher has finished (no more tool calls), go to analyst
    # unless we already have an analyst response
    if isinstance(last_message, AIMessage) and "Strategic Analyst" not in str(last_message.content):
        if state.get("research_depth", 0) >= 1:
            return "to_analyst"
    
    return "end"

# --- Graph Construction ---
workflow = StateGraph(AgentState)

workflow.add_node("guardrail", guardrail_node)
workflow.add_node("researcher", researcher_node)
workflow.add_node("analyst", analyst_node)
workflow.add_node("tools", ToolNode(tools))

workflow.set_entry_point("guardrail")

workflow.add_conditional_edges(
    "guardrail",
    lambda x: x.get("next_node", "researcher"),
    {
        "researcher": "researcher",
        "end": END
    }
)

workflow.add_conditional_edges(
    "researcher",
    router,
    {
        "call_tools": "tools",
        "to_analyst": "analyst",
        "end": END
    }
)

workflow.add_edge("tools", "researcher")
workflow.add_edge("analyst", END)

# Compile with checkpointer support
from langgraph.checkpoint.memory import MemorySaver
memory = MemorySaver()
secured_app = workflow.compile(checkpointer=memory)

if __name__ == "__main__":
    import asyncio
    async def run():
        config = {"configurable": {"thread_id": "test-multi-agent"}}
        async for s in secured_app.astream(
            {"messages": [HumanMessage(content="Analyze the impact of quantum computing on modern cryptography.")]},
            config
        ):
            print(s)
            print("-" * 20)
            
    asyncio.run(run())
