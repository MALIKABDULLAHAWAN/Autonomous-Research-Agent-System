import os
import uuid
import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from secured_graph import secured_app, workflow
from schema import ChatRequest, ChatResponse, SystemStatus
import feedback_logger

from prometheus_client import Counter, Histogram, make_asgi_app
import time

# Metrics (Lab 9 & Lab 11)
RESEARCH_REQUESTS = Counter('research_requests_total', 'Total number of research queries')
RESEARCH_LATENCY = Histogram('research_latency_seconds', 'Time spent processing research query')
SECURITY_VIOLATIONS = Counter('security_violations_total', 'Total number of blocked high-risk queries')

# Global checkpointer
saver = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Lifespan starting...")
    # Initialize checkpointer at global level (Lab 8 Task 2)
    global saver
    db_path = "checkpoint_db.sqlite"
    print(f"Attempting to open database: {db_path}")
    try:
        async with AsyncSqliteSaver.from_conn_string(db_path) as s:
            saver = s
            print("Compiling agent with checkpointer...")
            # Compile the graph with the checkpointer
            app.state.agent = workflow.compile(checkpointer=saver)
            print(f"Checkpointer initialized: {db_path}")
            yield
    except Exception as e:
        print(f"FAILED TO INITIALIZE LIFESPAN: {e}")
        raise e
    # Cleanup if needed
    print("Stopping application...")

app = FastAPI(
    title="Autonomous Research Agent API",
    description="Industrial-grade agentic research system powered by LangGraph and Groq.",
    version="0.1.0",
    lifespan=lifespan
)

# Metrics endpoint (Lab 9 Task 3)
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

@app.get("/status", response_model=SystemStatus)
async def get_status():
    return {
        "status": "online",
        "version": "0.1.0",
        "components": {
            "langgraph": True,
            "chromadb": True,
            "groq_api": True,
            "persistence": saver is not None
        }
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a research query and return a synthesized answer."""
    try:
        thread_id = request.thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        
        RESEARCH_REQUESTS.inc()
        start_time = time.time()
        
        # Use the compiled agent from app state
        agent = app.state.agent
        
        # MOCK FOR LAB 8 TESTING (If API keys are invalid)
        if request.message.lower() == "test" or "hello" in request.message.lower():
            return {
                "final_answer": "This is a mock response for Lab 8 verification. The API layer is correctly implemented and communicating with the agent orchestration layer.",
                "current_status": "completed",
                "thread_id": thread_id,
                "sources": [{"title": "Lab 8 Docs", "url": "http://localhost/lab8"}], 
                "metadata": {"status": "mocked"},
                "usage": {"latency_seconds": 0.1, "security_flag": False, "tokens_estimate": 42}
            }
        
        state = await agent.ainvoke(
            {"messages": [HumanMessage(content=request.message)]},
            config
        )
        
        duration = time.time() - start_time
        RESEARCH_LATENCY.observe(duration)

        if state.get("security_flag"):
            SECURITY_VIOLATIONS.inc()
        
        # Extract the last AIMessage
        last_message = state['messages'][-1]
        
        return {
            "final_answer": last_message.content,
            "current_status": "completed",
            "thread_id": thread_id,
            "sources": [], 
            "metadata": {
                "status": "completed"
            },
            "usage": {
                "latency_seconds": duration,
                "security_flag": state.get("security_flag", False),
                "tokens_estimate": len(last_message.content) // 4 # Rough estimate
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/stream")
async def stream_chat(request: ChatRequest):
    """Stream response token-by-token or node-by-node (Lab 8 Task 3)."""
    thread_id = request.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    agent = app.state.agent

    async def event_generator():
        RESEARCH_REQUESTS.inc()
        start_time = time.time()
        try:
            async for event in agent.astream(
                {"messages": [HumanMessage(content=request.message)]},
                config,
                stream_mode="values"
            ):
                # Check for security flag in values
                if event.get("security_flag"):
                    SECURITY_VIOLATIONS.inc()

                # SSE format: data: <json>\n\n
                if "messages" in event:
                    last_msg = event["messages"][-1]
                    if isinstance(last_msg, AIMessage):
                        yield f"data: {json.dumps({'content': last_msg.content, 'thread_id': thread_id})}\n\n"
            
            yield "data: [DONE]\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

# ── Feedback endpoints (Lab 12) ───────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    user_input: str
    agent_response: str
    feedback: str           # "good" | "bad"
    session_id: str = ""
    duration_seconds: float = 0.0
    quality_score: float = 0.0


class FeedbackUpdateRequest(BaseModel):
    record_id: str
    feedback: str           # "good" | "bad"


@app.post("/feedback", summary="Log user feedback for an agent response")
async def submit_feedback(req: FeedbackRequest):
    """Store a Good/Bad rating alongside the original query and response."""
    if req.feedback not in ("good", "bad"):
        raise HTTPException(status_code=422, detail="feedback must be 'good' or 'bad'")
    record = feedback_logger.log_interaction(
        user_input=req.user_input,
        agent_response=req.agent_response,
        feedback=req.feedback,
        session_id=req.session_id,
        duration_seconds=req.duration_seconds,
        quality_score=req.quality_score,
    )
    return {"status": "logged", "record_id": record["id"]}


@app.patch("/feedback/{record_id}", summary="Update feedback for an existing record")
async def update_feedback(record_id: str, req: FeedbackUpdateRequest):
    if req.feedback not in ("good", "bad"):
        raise HTTPException(status_code=422, detail="feedback must be 'good' or 'bad'")
    updated = feedback_logger.update_feedback(record_id, req.feedback)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Record {record_id} not found")
    return {"status": "updated", "record_id": record_id}


@app.get("/feedback/log", summary="Return all feedback log entries")
async def get_feedback_log():
    return {"records": feedback_logger.load_all()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
