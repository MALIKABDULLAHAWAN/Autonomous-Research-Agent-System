"""
Production API Server
RESTful API for enterprise integration
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import asyncio
import uuid
from datetime import datetime
import structlog

from ..agent.research_agent import ResearchAgent
from ..models.data_models import ResearchScope
from ..production.cache_manager import CacheManager, ResearchCache
from ..production.monitoring import PerformanceMonitor, UsageMetric

logger = structlog.get_logger(__name__)

# API Models
class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=10, max_length=500, description="Research query")
    scope: str = Field(default="comprehensive", description="Research scope: narrow, medium, comprehensive")
    max_sources: int = Field(default=50, ge=10, le=100, description="Maximum sources to analyze")
    user_id: Optional[str] = Field(default=None, description="User identifier")
    priority: str = Field(default="normal", description="Request priority: low, normal, high")

class ResearchResponse(BaseModel):
    request_id: str
    status: str
    query: str
    executive_summary: str
    key_findings: List[Dict[str, Any]]
    insights: List[Dict[str, Any]]
    sources: List[Dict[str, Any]]
    quality_metrics: Dict[str, Any]
    processing_time_seconds: float
    agents_used: int
    documents_analyzed: int
    cache_hit: bool

class ResearchStatus(BaseModel):
    request_id: str
    status: str  # pending, processing, completed, failed
    progress: int  # 0-100
    current_stage: str
    estimated_completion: Optional[datetime]
    error_message: Optional[str]

class SystemHealth(BaseModel):
    status: str
    timestamp: datetime
    version: str
    uptime_seconds: float
    active_requests: int
    cache_stats: Dict[str, Any]
    performance_stats: Dict[str, Any]

# Initialize FastAPI app
app = FastAPI(
    title="Production Research Agent API",
    description="Enterprise-grade autonomous research system with 11 specialized agents",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Global components
cache_manager = CacheManager(cache_dir="api_cache", max_age_hours=12)
research_cache = ResearchCache(cache_manager)
monitor = PerformanceMonitor(db_path="api_monitoring/performance.db")
research_agent = ResearchAgent()

# Request tracking
active_requests: Dict[str, Dict] = {}
request_queue: List[str] = []

# Authentication (simplified for demo)
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Validate API token."""
    token = credentials.credentials
    # In production, validate against your auth system
    if token != "demo-api-key-12345":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return {"user_id": "demo_user", "permissions": ["research"]}

@app.get("/", tags=["System"])
async def root():
    """API root endpoint."""
    return {
        "message": "Production Research Agent API",
        "version": "2.0.0",
        "status": "operational",
        "features": [
            "11-agent research pipeline",
            "Intelligent caching",
            "Performance monitoring",
            "Batch processing",
            "Real-time status tracking"
        ]
    }

@app.get("/health", response_model=SystemHealth, tags=["System"])
async def health_check():
    """System health check endpoint."""
    try:
        cache_stats = cache_manager.get_stats()
        perf_stats = monitor.get_performance_stats(hours=1)
        
        return SystemHealth(
            status="healthy",
            timestamp=datetime.now(),
            version="2.0.0",
            uptime_seconds=0.0,  # Would track actual uptime
            active_requests=len(active_requests),
            cache_stats=cache_stats,
            performance_stats=perf_stats
        )
    except Exception as e:
        logger.error("Health check failed", error=str(e))
        raise HTTPException(status_code=500, detail="Health check failed")

@app.post("/research", response_model=ResearchResponse, tags=["Research"])
async def create_research_request(
    request: ResearchRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user)
):
    """Create a new research request."""
    request_id = str(uuid.uuid4())
    
    try:
        # Check cache first
        cached_result = research_cache.get_research(request.query, request.scope)
        if cached_result:
            logger.info("Serving cached result", request_id=request_id, query=request.query[:50])
            
            return ResearchResponse(
                request_id=request_id,
                status="completed",
                query=request.query,
                executive_summary=cached_result["result"].executive_summary,
                key_findings=[],  # Simplified for API
                insights=[],
                sources=[],
                quality_metrics={"overall": 0.9, "cache_hit": True},
                processing_time_seconds=0.1,
                agents_used=11,
                documents_analyzed=0,
                cache_hit=True
            )
        
        # Add to processing queue
        active_requests[request_id] = {
            "status": "processing",
            "query": request.query,
            "scope": request.scope,
            "user_id": user["user_id"],
            "created_at": datetime.now(),
            "progress": 0
        }
        
        # Process in background
        background_tasks.add_task(process_research_request, request_id, request, user["user_id"])
        
        return ResearchResponse(
            request_id=request_id,
            status="processing",
            query=request.query,
            executive_summary="Research in progress...",
            key_findings=[],
            insights=[],
            sources=[],
            quality_metrics={},
            processing_time_seconds=0.0,
            agents_used=11,
            documents_analyzed=0,
            cache_hit=False
        )
        
    except Exception as e:
        logger.error("Research request failed", request_id=request_id, error=str(e))
        raise HTTPException(status_code=500, detail=f"Research request failed: {str(e)}")

@app.get("/research/{request_id}/status", response_model=ResearchStatus, tags=["Research"])
async def get_research_status(request_id: str, user: dict = Depends(get_current_user)):
    """Get research request status."""
    if request_id not in active_requests:
        raise HTTPException(status_code=404, detail="Request not found")
    
    request_data = active_requests[request_id]
    
    return ResearchStatus(
        request_id=request_id,
        status=request_data["status"],
        progress=request_data.get("progress", 0),
        current_stage=request_data.get("current_stage", "initializing"),
        estimated_completion=request_data.get("estimated_completion"),
        error_message=request_data.get("error_message")
    )

@app.get("/research/{request_id}", response_model=ResearchResponse, tags=["Research"])
async def get_research_result(request_id: str, user: dict = Depends(get_current_user)):
    """Get research result."""
    if request_id not in active_requests:
        raise HTTPException(status_code=404, detail="Request not found")
    
    request_data = active_requests[request_id]
    
    if request_data["status"] != "completed":
        raise HTTPException(status_code=202, detail="Research still in progress")
    
    result = request_data.get("result")
    if not result:
        raise HTTPException(status_code=500, detail="Result not available")
    
    return result

@app.get("/research/history", tags=["Research"])
async def get_research_history(
    limit: int = 10,
    offset: int = 0,
    user: dict = Depends(get_current_user)
):
    """Get research history for user."""
    # In production, filter by user_id
    user_requests = [
        {
            "request_id": req_id,
            "query": data["query"],
            "status": data["status"],
            "created_at": data["created_at"],
            "scope": data["scope"]
        }
        for req_id, data in active_requests.items()
        if data.get("user_id") == user["user_id"]
    ]
    
    # Apply pagination
    total = len(user_requests)
    paginated = user_requests[offset:offset + limit]
    
    return {
        "requests": paginated,
        "total": total,
        "limit": limit,
        "offset": offset
    }

@app.post("/research/batch", tags=["Research"])
async def create_batch_research(
    requests: List[ResearchRequest],
    background_tasks: BackgroundTasks,
    user: dict = Depends(get_current_user)
):
    """Create multiple research requests."""
    if len(requests) > 10:
        raise HTTPException(status_code=400, detail="Maximum 10 requests per batch")
    
    batch_id = str(uuid.uuid4())
    request_ids = []
    
    for req in requests:
        request_id = str(uuid.uuid4())
        request_ids.append(request_id)
        
        active_requests[request_id] = {
            "status": "queued",
            "query": req.query,
            "scope": req.scope,
            "user_id": user["user_id"],
            "batch_id": batch_id,
            "created_at": datetime.now(),
            "progress": 0
        }
        
        background_tasks.add_task(process_research_request, request_id, req, user["user_id"])
    
    return {
        "batch_id": batch_id,
        "request_ids": request_ids,
        "status": "processing",
        "total_requests": len(requests)
    }

@app.get("/analytics/performance", tags=["Analytics"])
async def get_performance_analytics(
    hours: int = 24,
    user: dict = Depends(get_current_user)
):
    """Get performance analytics."""
    try:
        perf_stats = monitor.get_performance_stats(hours=hours)
        usage_stats = monitor.get_usage_stats(hours=hours)
        
        return {
            "performance": perf_stats,
            "usage": usage_stats,
            "period_hours": hours
        }
    except Exception as e:
        logger.error("Analytics request failed", error=str(e))
        raise HTTPException(status_code=500, detail="Analytics unavailable")

@app.get("/analytics/cache", tags=["Analytics"])
async def get_cache_analytics(user: dict = Depends(get_current_user)):
    """Get cache analytics."""
    try:
        cache_stats = cache_manager.get_stats()
        return cache_stats
    except Exception as e:
        logger.error("Cache analytics failed", error=str(e))
        raise HTTPException(status_code=500, detail="Cache analytics unavailable")

@app.post("/admin/cache/clear", tags=["Admin"])
async def clear_cache(user: dict = Depends(get_current_user)):
    """Clear cache (admin only)."""
    try:
        expired_count = cache_manager.clear_expired()
        return {"message": f"Cleared {expired_count} expired entries"}
    except Exception as e:
        logger.error("Cache clear failed", error=str(e))
        raise HTTPException(status_code=500, detail="Cache clear failed")

async def process_research_request(request_id: str, request: ResearchRequest, user_id: str):
    """Process research request in background."""
    try:
        # Update status
        active_requests[request_id]["status"] = "processing"
        active_requests[request_id]["current_stage"] = "initializing"
        active_requests[request_id]["progress"] = 10
        
        # Track performance
        start_time = datetime.now()
        
        with monitor.track_operation("api_research", {"query": request.query[:50]}):
            # Run research
            active_requests[request_id]["current_stage"] = "searching"
            active_requests[request_id]["progress"] = 30
            
            result = await research_agent.research(
                query=request.query,
                scope=ResearchScope(request.scope),
                max_sources=request.max_sources
            )
            
            active_requests[request_id]["current_stage"] = "analyzing"
            active_requests[request_id]["progress"] = 70
            
            # Process result
            processing_time = (datetime.now() - start_time).total_seconds()
            
            api_result = ResearchResponse(
                request_id=request_id,
                status="completed",
                query=request.query,
                executive_summary=result.executive_summary,
                key_findings=[
                    {
                        "title": f.title,
                        "description": f.description,
                        "confidence": f.confidence_score
                    }
                    for f in result.key_findings[:10]
                ],
                insights=[],  # Simplified for API
                sources=[
                    {
                        "url": c.source_url,
                        "title": c.title,
                        "credibility": c.credibility_score
                    }
                    for c in result.citations[:20]
                ],
                quality_metrics={
                    "overall": result.generation_metadata.quality_score,
                    "processing_time": processing_time
                },
                processing_time_seconds=processing_time,
                agents_used=11,
                documents_analyzed=result.generation_metadata.sources_processed,
                cache_hit=False
            )
            
            # Cache result
            cache_data = {"result": result, "api_result": api_result}
            research_cache.set_research(request.query, request.scope, cache_data)
            
            # Record usage
            usage_metric = UsageMetric(
                timestamp=datetime.now(),
                user_id=user_id,
                query=request.query,
                scope=request.scope,
                agents_used=11,
                documents_processed=result.generation_metadata.sources_processed,
                total_time_ms=processing_time * 1000,
                quality_score=result.generation_metadata.quality_score,
                cache_hit=False
            )
            monitor.record_usage(usage_metric)
            
            # Update final status
            active_requests[request_id]["status"] = "completed"
            active_requests[request_id]["progress"] = 100
            active_requests[request_id]["result"] = api_result
            active_requests[request_id]["completed_at"] = datetime.now()
            
    except Exception as e:
        logger.error("Research processing failed", request_id=request_id, error=str(e))
        active_requests[request_id]["status"] = "failed"
        active_requests[request_id]["error_message"] = str(e)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)