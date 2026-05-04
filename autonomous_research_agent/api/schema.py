from pydantic import BaseModel, Field, UUID4
from typing import Optional, List, Dict, Any

class ChatRequest(BaseModel):
    message: str = Field(..., description="User query or message")
    thread_id: str = Field(..., description="Thread identifier for conversation state")

class ChatResponse(BaseModel):
    answer: str = Field(..., description="Agent's final response")
    status: str = Field(..., description="Current status of the request (completed, failed, etc.)")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata from the agent")

class StreamChunk(BaseModel):
    event: str = Field(..., description="Type of event (node_start, tool_call, token, end)")
    data: Any = Field(..., description="Event data content")
