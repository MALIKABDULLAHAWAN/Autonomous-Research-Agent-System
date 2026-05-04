"""
Production Monitoring and Analytics
Performance tracking, error monitoring, and usage analytics
"""

import time
import json
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
from pathlib import Path
import structlog
import sqlite3
from contextlib import contextmanager
import threading
from collections import defaultdict, deque

logger = structlog.get_logger(__name__)


@dataclass
class PerformanceMetric:
    """Performance metric data."""
    timestamp: datetime
    operation: str
    duration_ms: float
    success: bool
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = None


@dataclass
class UsageMetric:
    """Usage metric data."""
    timestamp: datetime
    user_id: Optional[str]
    query: str
    scope: str
    agents_used: int
    documents_processed: int
    total_time_ms: float
    quality_score: float
    cache_hit: bool = False


class PerformanceMonitor:
    """Production performance monitoring."""
    
    def __init__(self, db_path: str = "monitoring/performance.db"):
        self.db_path = Path(db_path)
        # Ensure the directory exists before initializing database
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.warning(f"Could not create monitoring directory: {e}")
            # Fallback to current directory
            self.db_path = Path("performance.db")
        self._init_database()
        
        # In-memory metrics for real-time monitoring
        self._recent_metrics = deque(maxlen=1000)
        self._lock = threading.Lock()
    
    def _init_database(self):
        """Initialize monitoring database."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS performance_metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TIMESTAMP,
                        operation TEXT,
                        duration_ms REAL,
                        success BOOLEAN,
                        error_message TEXT,
                        metadata TEXT
                    )
                """)
                
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS usage_metrics (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TIMESTAMP,
                        user_id TEXT,
                        query TEXT,
                        scope TEXT,
                        agents_used INTEGER,
                        documents_processed INTEGER,
                        total_time_ms REAL,
                        quality_score REAL,
                        cache_hit BOOLEAN
                    )
                """)
                
                # Create indexes
                conn.execute("CREATE INDEX IF NOT EXISTS idx_perf_timestamp ON performance_metrics(timestamp)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_perf_operation ON performance_metrics(operation)")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_timestamp ON usage_metrics(timestamp)")
        except Exception as e:
            logger.error(f"Failed to initialize monitoring database: {e}")
    
    @contextmanager
    def track_operation(self, operation: str, metadata: Dict = None):
        """Context manager to track operation performance."""
        start_time = time.time()
        error_message = None
        success = True
        
        try:
            yield
        except Exception as e:
            success = False
            error_message = str(e)
            raise
        finally:
            duration_ms = (time.time() - start_time) * 1000
            
            metric = PerformanceMetric(
                timestamp=datetime.now(),
                operation=operation,
                duration_ms=duration_ms,
                success=success,
                error_message=error_message,
                metadata=metadata or {}
            )
            
            self.record_performance(metric)
    
    def record_performance(self, metric: PerformanceMetric):
        """Record performance metric."""
        with self._lock:
            self._recent_metrics.append(metric)
        
        # Store in database
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO performance_metrics 
                (timestamp, operation, duration_ms, success, error_message, metadata)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                metric.timestamp,
                metric.operation,
                metric.duration_ms,
                metric.success,
                metric.error_message,
                json.dumps(metric.metadata) if metric.metadata else None
            ))
    
    def record_usage(self, metric: UsageMetric):
        """Record usage metric."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO usage_metrics 
                (timestamp, user_id, query, scope, agents_used, documents_processed, 
                 total_time_ms, quality_score, cache_hit)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                metric.timestamp,
                metric.user_id,
                metric.query,
                metric.scope,
                metric.agents_used,
                metric.documents_processed,
                metric.total_time_ms,
                metric.quality_score,
                metric.cache_hit
            ))
    
    def get_performance_stats(self, hours: int = 24) -> Dict[str, Any]:
        """Get performance statistics for the last N hours."""
        try:
            since = datetime.now() - timedelta(hours=hours)
            
            with sqlite3.connect(self.db_path) as conn:
                # Overall stats
                cursor = conn.execute("""
                    SELECT 
                        COUNT(*) as total_operations,
                        AVG(duration_ms) as avg_duration_ms,
                        MIN(duration_ms) as min_duration_ms,
                        MAX(duration_ms) as max_duration_ms,
                        SUM(CASE WHEN success THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as success_rate
                    FROM performance_metrics 
                    WHERE timestamp >= ?
                """, (since,))
                
                overall = cursor.fetchone()
                
                # By operation
                cursor = conn.execute("""
                    SELECT 
                        operation,
                        COUNT(*) as count,
                        AVG(duration_ms) as avg_duration_ms,
                        SUM(CASE WHEN success THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as success_rate
                    FROM performance_metrics 
                    WHERE timestamp >= ?
                    GROUP BY operation
                    ORDER BY count DESC
                """, (since,))
                
                by_operation = [
                    {
                        "operation": row[0],
                        "count": row[1],
                        "avg_duration_ms": round(row[2], 2),
                        "success_rate": round(row[3], 2)
                    }
                    for row in cursor.fetchall()
                ]
                
                # Error analysis
                cursor = conn.execute("""
                    SELECT error_message, COUNT(*) as count
                    FROM performance_metrics 
                    WHERE timestamp >= ? AND success = 0
                    GROUP BY error_message
                    ORDER BY count DESC
                    LIMIT 10
                """, (since,))
                
                errors = [{"error": row[0], "count": row[1]} for row in cursor.fetchall()]
            
            return {
                "period_hours": hours,
                "total_operations": overall[0] or 0,
                "avg_duration_ms": round(overall[1] or 0, 2),
                "min_duration_ms": round(overall[2] or 0, 2),
                "max_duration_ms": round(overall[3] or 0, 2),
                "success_rate": round(overall[4] or 0, 2),
                "by_operation": by_operation,
                "top_errors": errors
            }
        except Exception as e:
            logger.error(f"Failed to get performance stats: {e}")
            # Return empty stats on error
            return {
                "period_hours": hours,
                "total_operations": 0,
                "avg_duration_ms": 0,
                "min_duration_ms": 0,
                "max_duration_ms": 0,
                "success_rate": 100.0,
                "by_operation": [],
                "top_errors": []
            }
    
    def get_usage_stats(self, hours: int = 24) -> Dict[str, Any]:
        """Get usage statistics for the last N hours."""
        since = datetime.now() - timedelta(hours=hours)
        
        with sqlite3.connect(self.db_path) as conn:
            # Overall usage
            cursor = conn.execute("""
                SELECT 
                    COUNT(*) as total_queries,
                    COUNT(DISTINCT user_id) as unique_users,
                    AVG(total_time_ms) as avg_processing_time_ms,
                    AVG(quality_score) as avg_quality_score,
                    AVG(documents_processed) as avg_documents,
                    SUM(CASE WHEN cache_hit THEN 1 ELSE 0 END) * 100.0 / COUNT(*) as cache_hit_rate
                FROM usage_metrics 
                WHERE timestamp >= ?
            """, (since,))
            
            overall = cursor.fetchone()
            
            # By scope
            cursor = conn.execute("""
                SELECT 
                    scope,
                    COUNT(*) as count,
                    AVG(total_time_ms) as avg_time_ms,
                    AVG(quality_score) as avg_quality
                FROM usage_metrics 
                WHERE timestamp >= ?
                GROUP BY scope
            """, (since,))
            
            by_scope = [
                {
                    "scope": row[0],
                    "count": row[1],
                    "avg_time_ms": round(row[2], 2),
                    "avg_quality": round(row[3], 2)
                }
                for row in cursor.fetchall()
            ]
            
            # Popular queries
            cursor = conn.execute("""
                SELECT query, COUNT(*) as count
                FROM usage_metrics 
                WHERE timestamp >= ?
                GROUP BY LOWER(query)
                ORDER BY count DESC
                LIMIT 10
            """, (since,))
            
            popular_queries = [{"query": row[0], "count": row[1]} for row in cursor.fetchall()]
        
        return {
            "period_hours": hours,
            "total_queries": overall[0] or 0,
            "unique_users": overall[1] or 0,
            "avg_processing_time_ms": round(overall[2] or 0, 2),
            "avg_quality_score": round(overall[3] or 0, 2),
            "avg_documents_processed": round(overall[4] or 0, 2),
            "cache_hit_rate": round(overall[5] or 0, 2),
            "by_scope": by_scope,
            "popular_queries": popular_queries
        }
    
    def get_real_time_metrics(self) -> Dict[str, Any]:
        """Get real-time metrics from in-memory cache."""
        with self._lock:
            recent = list(self._recent_metrics)
        
        if not recent:
            return {"active": False}
        
        # Last 5 minutes
        five_min_ago = datetime.now() - timedelta(minutes=5)
        recent_5min = [m for m in recent if m.timestamp >= five_min_ago]
        
        if not recent_5min:
            return {"active": False}
        
        # Calculate real-time stats
        total_ops = len(recent_5min)
        successful_ops = sum(1 for m in recent_5min if m.success)
        avg_duration = sum(m.duration_ms for m in recent_5min) / total_ops
        
        # Operations per minute
        ops_per_minute = total_ops / 5
        
        return {
            "active": True,
            "last_5_minutes": {
                "total_operations": total_ops,
                "success_rate": round((successful_ops / total_ops) * 100, 2),
                "avg_duration_ms": round(avg_duration, 2),
                "operations_per_minute": round(ops_per_minute, 2)
            }
        }


class AlertManager:
    """Production alerting system."""
    
    def __init__(self, monitor: PerformanceMonitor):
        self.monitor = monitor
        self.alert_thresholds = {
            "error_rate": 10.0,  # % errors in last hour
            "avg_duration": 300000,  # 5 minutes in ms
            "queue_size": 100,  # Max pending operations
        }
        self.alerts_sent = defaultdict(lambda: datetime(1900, 1, 1))
        self.alert_cooldown = timedelta(minutes=30)
    
    def check_alerts(self) -> List[Dict[str, Any]]:
        """Check for alert conditions."""
        alerts = []
        now = datetime.now()
        
        # Get recent performance stats
        stats = self.monitor.get_performance_stats(hours=1)
        
        # Check error rate
        if stats["success_rate"] < (100 - self.alert_thresholds["error_rate"]):
            alert_key = "high_error_rate"
            if now - self.alerts_sent[alert_key] > self.alert_cooldown:
                alerts.append({
                    "type": "error_rate",
                    "severity": "high",
                    "message": f"Error rate is {100 - stats['success_rate']:.1f}% (threshold: {self.alert_thresholds['error_rate']}%)",
                    "value": 100 - stats["success_rate"],
                    "threshold": self.alert_thresholds["error_rate"]
                })
                self.alerts_sent[alert_key] = now
        
        # Check average duration
        if stats["avg_duration_ms"] > self.alert_thresholds["avg_duration"]:
            alert_key = "slow_performance"
            if now - self.alerts_sent[alert_key] > self.alert_cooldown:
                alerts.append({
                    "type": "performance",
                    "severity": "medium",
                    "message": f"Average duration is {stats['avg_duration_ms']:.0f}ms (threshold: {self.alert_thresholds['avg_duration']}ms)",
                    "value": stats["avg_duration_ms"],
                    "threshold": self.alert_thresholds["avg_duration"]
                })
                self.alerts_sent[alert_key] = now
        
        return alerts
    
    def send_alert(self, alert: Dict[str, Any]):
        """Send alert (placeholder for actual alerting system)."""
        logger.warning("ALERT", **alert)
        # In production, this would integrate with:
        # - Email notifications
        # - Slack/Teams webhooks
        # - PagerDuty
        # - SMS alerts


class HealthChecker:
    """System health monitoring."""
    
    def __init__(self, monitor: PerformanceMonitor):
        self.monitor = monitor
    
    def check_health(self) -> Dict[str, Any]:
        """Comprehensive health check."""
        health = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "checks": {}
        }
        
        # Database connectivity
        try:
            stats = self.monitor.get_performance_stats(hours=1)
            health["checks"]["database"] = {"status": "healthy", "details": "Connected"}
        except Exception as e:
            health["checks"]["database"] = {"status": "unhealthy", "details": str(e)}
            health["status"] = "unhealthy"
        
        # Recent activity
        real_time = self.monitor.get_real_time_metrics()
        if real_time.get("active"):
            health["checks"]["activity"] = {"status": "healthy", "details": "Active requests"}
        else:
            health["checks"]["activity"] = {"status": "idle", "details": "No recent activity"}
        
        # Performance check
        if real_time.get("active") and real_time["last_5_minutes"]["success_rate"] < 90:
            health["checks"]["performance"] = {"status": "degraded", "details": "High error rate"}
            health["status"] = "degraded"
        else:
            health["checks"]["performance"] = {"status": "healthy", "details": "Normal performance"}
        
        return health