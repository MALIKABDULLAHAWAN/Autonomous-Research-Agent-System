"""
Production Cache Manager
Intelligent caching for research results and API responses
"""

import json
import hashlib
import pickle
from typing import Any, Optional, Dict, List
from datetime import datetime, timedelta
from pathlib import Path
import structlog
import sqlite3
from dataclasses import asdict

logger = structlog.get_logger(__name__)


class CacheManager:
    """Production-level cache manager with SQLite backend."""
    
    def __init__(self, cache_dir: str = "cache", max_age_hours: int = 24):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_age = timedelta(hours=max_age_hours)
        self.db_path = self.cache_dir / "cache.db"
        self._init_database()
    
    def _init_database(self):
        """Initialize SQLite cache database."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache_entries (
                    key TEXT PRIMARY KEY,
                    value BLOB,
                    created_at TIMESTAMP,
                    expires_at TIMESTAMP,
                    access_count INTEGER DEFAULT 0,
                    last_accessed TIMESTAMP,
                    size_bytes INTEGER,
                    tags TEXT
                )
            """)
            
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_expires_at ON cache_entries(expires_at)
            """)
            
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_tags ON cache_entries(tags)
            """)
    
    def _generate_key(self, query: str, params: Dict = None) -> str:
        """Generate cache key from query and parameters."""
        cache_input = {
            "query": query.lower().strip(),
            "params": params or {}
        }
        cache_string = json.dumps(cache_input, sort_keys=True)
        return hashlib.sha256(cache_string.encode()).hexdigest()
    
    def get(self, query: str, params: Dict = None) -> Optional[Any]:
        """Get cached result."""
        key = self._generate_key(query, params)
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT value, expires_at FROM cache_entries 
                WHERE key = ? AND expires_at > ?
            """, (key, datetime.now()))
            
            row = cursor.fetchone()
            if row:
                # Update access statistics
                conn.execute("""
                    UPDATE cache_entries 
                    SET access_count = access_count + 1, last_accessed = ?
                    WHERE key = ?
                """, (datetime.now(), key))
                
                try:
                    return pickle.loads(row[0])
                except Exception as e:
                    logger.warning("Cache deserialization failed", key=key, error=str(e))
                    self.delete(key)
        
        return None
    
    def set(self, query: str, value: Any, params: Dict = None, tags: List[str] = None, ttl_hours: int = None) -> bool:
        """Set cached result."""
        key = self._generate_key(query, params)
        
        try:
            serialized = pickle.dumps(value)
            size_bytes = len(serialized)
            
            # Use custom TTL or default
            ttl = timedelta(hours=ttl_hours) if ttl_hours else self.max_age
            expires_at = datetime.now() + ttl
            
            tags_str = json.dumps(tags or [])
            
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO cache_entries 
                    (key, value, created_at, expires_at, size_bytes, tags, last_accessed)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (key, serialized, datetime.now(), expires_at, size_bytes, tags_str, datetime.now()))
            
            logger.debug("Cached result", key=key[:8], size_kb=size_bytes/1024, ttl_hours=ttl.total_seconds()/3600)
            return True
            
        except Exception as e:
            logger.error("Cache serialization failed", key=key, error=str(e))
            return False
    
    def delete(self, key: str) -> bool:
        """Delete cached entry."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM cache_entries WHERE key = ?", (key,))
            return cursor.rowcount > 0
    
    def clear_expired(self) -> int:
        """Clear expired cache entries."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("DELETE FROM cache_entries WHERE expires_at <= ?", (datetime.now(),))
            count = cursor.rowcount
            
        if count > 0:
            logger.info("Cleared expired cache entries", count=count)
        
        return count
    
    def clear_by_tags(self, tags: List[str]) -> int:
        """Clear cache entries by tags."""
        count = 0
        with sqlite3.connect(self.db_path) as conn:
            for tag in tags:
                cursor = conn.execute("DELETE FROM cache_entries WHERE tags LIKE ?", (f'%"{tag}"%',))
                count += cursor.rowcount
        
        if count > 0:
            logger.info("Cleared cache entries by tags", tags=tags, count=count)
        
        return count
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("""
                SELECT 
                    COUNT(*) as total_entries,
                    SUM(size_bytes) as total_size_bytes,
                    SUM(access_count) as total_accesses,
                    AVG(access_count) as avg_accesses,
                    COUNT(CASE WHEN expires_at <= ? THEN 1 END) as expired_entries
                FROM cache_entries
            """, (datetime.now(),))
            
            row = cursor.fetchone()
            
            return {
                "total_entries": row[0] or 0,
                "total_size_mb": (row[1] or 0) / (1024 * 1024),
                "total_accesses": row[2] or 0,
                "avg_accesses": round(row[3] or 0, 2),
                "expired_entries": row[4] or 0,
                "hit_rate": self._calculate_hit_rate()
            }
    
    def _calculate_hit_rate(self) -> float:
        """Calculate cache hit rate."""
        # This would need to be tracked separately in a production system
        return 0.0  # Placeholder
    
    def optimize(self) -> Dict[str, int]:
        """Optimize cache by removing expired and least accessed entries."""
        stats = {"expired_removed": 0, "lru_removed": 0}
        
        # Remove expired entries
        stats["expired_removed"] = self.clear_expired()
        
        # Remove least recently used entries if cache is too large
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM cache_entries")
            total_entries = cursor.fetchone()[0]
            
            if total_entries > 10000:  # Max 10k entries
                cursor = conn.execute("""
                    DELETE FROM cache_entries WHERE key IN (
                        SELECT key FROM cache_entries 
                        ORDER BY last_accessed ASC 
                        LIMIT ?
                    )
                """, (total_entries - 8000,))  # Keep 8k entries
                stats["lru_removed"] = cursor.rowcount
        
        return stats


class SearchResultCache:
    """Specialized cache for search results."""
    
    def __init__(self, cache_manager: CacheManager):
        self.cache = cache_manager
    
    def get_search_results(self, query: str, api: str) -> Optional[List[Dict]]:
        """Get cached search results."""
        cache_key = f"search_{api}_{query}"
        return self.cache.get(cache_key, {"type": "search", "api": api})
    
    def set_search_results(self, query: str, api: str, results: List[Dict]) -> bool:
        """Cache search results."""
        cache_key = f"search_{api}_{query}"
        return self.cache.set(
            cache_key, 
            results, 
            {"type": "search", "api": api},
            tags=["search", api],
            ttl_hours=6  # Search results expire faster
        )


class ContentCache:
    """Specialized cache for extracted content."""
    
    def __init__(self, cache_manager: CacheManager):
        self.cache = cache_manager
    
    def get_content(self, url: str) -> Optional[str]:
        """Get cached content."""
        return self.cache.get(f"content_{url}", {"type": "content"})
    
    def set_content(self, url: str, content: str) -> bool:
        """Cache extracted content."""
        return self.cache.set(
            f"content_{url}",
            content,
            {"type": "content"},
            tags=["content"],
            ttl_hours=48  # Content can be cached longer
        )


class ResearchCache:
    """Specialized cache for complete research results."""
    
    def __init__(self, cache_manager: CacheManager):
        self.cache = cache_manager
    
    def get_research(self, query: str, scope: str) -> Optional[Dict]:
        """Get cached research result."""
        return self.cache.get(query, {"type": "research", "scope": scope})
    
    def set_research(self, query: str, scope: str, result: Dict) -> bool:
        """Cache research result."""
        return self.cache.set(
            query,
            result,
            {"type": "research", "scope": scope},
            tags=["research", scope],
            ttl_hours=12  # Research results cached for 12 hours
        )