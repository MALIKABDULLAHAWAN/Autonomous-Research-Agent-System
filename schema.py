"""Pydantic schemas for the Research Agent API."""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class ChatRequest(BaseModel):
    message: str = Field(..., example="What is the impact of quantum computing on RSA?")
    thread_id: Optional[str] = Field(None, description="Thread ID for session persistence")

class UsageStats(BaseModel):
    latency_seconds: float
    security_flag: bool
    tokens_estimate: Optional[int] = None

class ChatResponse(BaseModel):
    final_answer: str
    current_status: str
    thread_id: str
    sources: List[Dict[str, str]] = []
    metadata: Dict[str, Any] = {}
    usage: Optional[UsageStats] = None

class SystemStatus(BaseModel):
    status: str
    version: str
    components: Dict[str, bool]
