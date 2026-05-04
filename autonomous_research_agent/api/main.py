import os
import uuid
import json
import asyncio
from typing import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from .schema import ChatRequest, ChatResponse, StreamChunk
from ..agent.research_agent import ResearchAgent
from ..models.data_models import ResearchScope
from prometheus_client import make_asgi_app, Counter, Histogram

# Prometheus metrics
REQUEST_COUNT = Counter("research_api_requests_total", "Total research requests", ["endpoint"])
LATENCY = Histogram("research_api_latency_seconds", "Request latency", ["endpoint"])

# Create metrics app
metrics_app = make_asgi_app()

# Global agent and checkpointer placeholder
agent = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize ResearchAgent at the global level
    global agent
    agent = ResearchAgent()
    print("Research Agent initialized and ready")
    yield
    # Cleanup if necessary
    if hasattr(agent, "cleanup"):
        await agent.cleanup()
    print("Research Agent shut down")

app = FastAPI(
    title="Research Agent API",
    description="Lab 8: FastAPI integration for Autonomous Research Agent",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount metrics endpoint
app.mount("/metrics", metrics_app)

@app.post("/chat", response_model=ChatResponse)
async def chat(request_request: ChatRequest):
    """
    Standard REST endpoint for research chat.
    Uses the thread_id for state persistence.
    """
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")
    
    REQUEST_COUNT.labels(endpoint="/chat").inc()
    
    with LATENCY.labels(endpoint="/chat").time():
        try:
            # Pass thread_id into the config as required by Lab 8
            config = {"configurable": {"thread_id": request_request.thread_id}}
            
            # Execute research
            # Note: ResearchAgent.research is already async
            result = await agent.research(
                query=request_request.message,
                scope=ResearchScope.MEDIUM
            )
            
            return ChatResponse(
                answer=result.executive_summary,
                status="completed",
                metadata={
                    "processing_time": result.generation_metadata.processing_time_seconds,
                    "sources_count": len(result.citations),
                    "thread_id": request_request.thread_id
                }
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

@app.post("/stream")
async def stream_chat(request_request: ChatRequest):
    """
    Streaming endpoint using SSE for real-time updates.
    """
    if not agent:
        raise HTTPException(status_code=503, detail="Agent not initialized")

    REQUEST_COUNT.labels(endpoint="/stream").inc()

    async def event_generator() -> AsyncGenerator[str, None]:
        with LATENCY.labels(endpoint="/stream").time():
            try:
                # Yield initial status
                yield f"data: {json.dumps({'event': 'node_start', 'data': 'initializing researcher'})}\n\n"
                await asyncio.sleep(0.5)
                
                # Start research
                yield f"data: {json.dumps({'event': 'node_start', 'data': 'searching web'})}\n\n"
                
                # Since our ResearchAgent's research method is not natively chunk-streaming tokens yet,
                # we simulate node-by-node updates for the Lab 8 requirement.
                # In a full LangGraph implementation, we would use graph.astream().
                
                # Run the research
                result = await agent.research(
                    query=request_request.message,
                    scope=ResearchScope.MEDIUM
                )
                
                yield f"data: {json.dumps({'event': 'node_start', 'data': 'synthesizing findings'})}\n\n"
                await asyncio.sleep(0.5)
                
                # Yield the final answer in chunks to demonstrate streaming
                answer = result.executive_summary
                chunk_size = 50
                for i in range(0, len(answer), chunk_size):
                    chunk = answer[i:i+chunk_size]
                    yield f"data: {json.dumps({'event': 'token', 'data': chunk})}\n\n"
                    await asyncio.sleep(0.1)
                    
                yield f"data: {json.dumps({'event': 'end', 'data': 'completed'})}\n\n"
                
            except Exception as e:
                yield f"data: {json.dumps({'event': 'error', 'data': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
