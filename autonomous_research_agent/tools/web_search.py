"""Web search tool integration with multiple APIs."""

import os
import asyncio
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Optional
import httpx
import structlog
from tenacity import retry, stop_after_attempt, wait_exponential

from ..models.data_models import SearchResult

logger = structlog.get_logger(__name__)

# Try to import DuckDuckGo search (FREE, no API key needed)
try:
    from ddgs import DDGS
    DDGS_AVAILABLE = True
except ImportError:
    DDGS_AVAILABLE = False
    logger.warning("DuckDuckGo search not available. Install with: pip install duckduckgo-search")


class SearchAPI(ABC):
    """Abstract base class for search API implementations."""
    
    @abstractmethod
    async def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """Perform a search query."""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Get the name of the search API."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the API is available."""
        pass


class GoogleSearchAPI(SearchAPI):
    """Google Custom Search API implementation."""
    
    def __init__(self, api_key: Optional[str] = None, search_engine_id: Optional[str] = None):
        """Initialize Google Search API.
        
        Args:
            api_key: Google API key.
            search_engine_id: Custom Search Engine ID.
        """
        self.api_key = api_key or os.getenv("GOOGLE_SEARCH_API_KEY")
        self.search_engine_id = search_engine_id or os.getenv("GOOGLE_SEARCH_ENGINE_ID")
        self.base_url = "https://www.googleapis.com/customsearch/v1"
        
        if not self.api_key or not self.search_engine_id:
            logger.warning("Google Search API credentials not provided")
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """Perform Google search."""
        if not self.is_available():
            return []
        
        params = {
            "key": self.api_key,
            "cx": self.search_engine_id,
            "q": query,
            "num": min(num_results, 10)  # Google API max is 10 per request
        }
        
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(self.base_url, params=params)
                response.raise_for_status()
                
                data = response.json()
                results = []
                
                for item in data.get("items", []):
                    result = SearchResult(
                        url=item.get("link", ""),
                        title=item.get("title", ""),
                        snippet=item.get("snippet", ""),
                        source_credibility=self._assess_credibility(item.get("link", "")),
                        relevance_score=0.8,  # Default relevance for Google results
                        access_date=datetime.now(),
                        api_source="google"
                    )
                    results.append(result)
                
                logger.info("Google search completed", query=query, results_count=len(results))
                return results
                
        except Exception as e:
            logger.error("Google search failed", query=query, error=str(e))
            return []
    
    def get_name(self) -> str:
        """Get API name."""
        return "google"
    
    def is_available(self) -> bool:
        """Check if Google Search API is available."""
        if not self.api_key or not self.search_engine_id:
            return False
        # Check for placeholder values
        if 'your_' in self.api_key.lower() or 'your_' in self.search_engine_id.lower():
            return False
        return True
    
    def _assess_credibility(self, url: str) -> float:
        """Assess source credibility based on domain."""
        if not url:
            return 0.5
        
        # Simple credibility scoring based on domain
        high_credibility_domains = [
            "edu", "gov", "org", "wikipedia.org", "scholar.google.com",
            "pubmed.ncbi.nlm.nih.gov", "arxiv.org", "nature.com", "science.org"
        ]
        
        medium_credibility_domains = [
            "com", "net", "co.uk", "reuters.com", "bbc.com", "cnn.com",
            "nytimes.com", "washingtonpost.com"
        ]
        
        for domain in high_credibility_domains:
            if domain in url.lower():
                return 0.9
        
        for domain in medium_credibility_domains:
            if domain in url.lower():
                return 0.7
        
        return 0.5  # Default credibility


class BingSearchAPI(SearchAPI):
    """Bing Search API implementation."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize Bing Search API.
        
        Args:
            api_key: Bing Search API key.
        """
        self.api_key = api_key or os.getenv("BING_SEARCH_API_KEY")
        self.base_url = "https://api.bing.microsoft.com/v7.0/search"
        
        if not self.api_key:
            logger.warning("Bing Search API key not provided")
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """Perform Bing search."""
        if not self.is_available():
            return []
        
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params = {"q": query, "count": min(num_results, 50)}
        
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(self.base_url, headers=headers, params=params)
                response.raise_for_status()
                
                data = response.json()
                results = []
                
                for item in data.get("webPages", {}).get("value", []):
                    result = SearchResult(
                        url=item.get("url", ""),
                        title=item.get("name", ""),
                        snippet=item.get("snippet", ""),
                        source_credibility=self._assess_credibility(item.get("url", "")),
                        relevance_score=0.75,  # Default relevance for Bing results
                        access_date=datetime.now(),
                        api_source="bing"
                    )
                    results.append(result)
                
                logger.info("Bing search completed", query=query, results_count=len(results))
                return results
                
        except Exception as e:
            logger.error("Bing search failed", query=query, error=str(e))
            return []
    
    def get_name(self) -> str:
        """Get API name."""
        return "bing"
    
    def is_available(self) -> bool:
        """Check if Bing Search API is available."""
        if not self.api_key:
            return False
        # Check for placeholder values
        if 'your_' in self.api_key.lower():
            return False
        return True
    
    def _assess_credibility(self, url: str) -> float:
        """Assess source credibility based on domain."""
        # Reuse Google's credibility assessment logic
        return GoogleSearchAPI._assess_credibility(self, url)


class SerpAPI(SearchAPI):
    """SerpAPI implementation for Google search results."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize SerpAPI.
        
        Args:
            api_key: SerpAPI key.
        """
        self.api_key = api_key or os.getenv("SERP_API_KEY")
        self.base_url = "https://serpapi.com/search"
        
        if not self.api_key:
            logger.warning("SerpAPI key not provided")
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """Perform search using SerpAPI."""
        if not self.is_available():
            return []
        
        params = {
            "api_key": self.api_key,
            "engine": "google",
            "q": query,
            "num": min(num_results, 100)
        }
        
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(self.base_url, params=params)
                response.raise_for_status()
                
                data = response.json()
                results = []
                
                for item in data.get("organic_results", []):
                    result = SearchResult(
                        url=item.get("link", ""),
                        title=item.get("title", ""),
                        snippet=item.get("snippet", ""),
                        source_credibility=self._assess_credibility(item.get("link", "")),
                        relevance_score=0.85,  # Higher relevance for SerpAPI
                        access_date=datetime.now(),
                        api_source="serpapi"
                    )
                    results.append(result)
                
                logger.info("SerpAPI search completed", query=query, results_count=len(results))
                return results
                
        except Exception as e:
            logger.error("SerpAPI search failed", query=query, error=str(e))
            return []
    
    def get_name(self) -> str:
        """Get API name."""
        return "serpapi"
    
    def is_available(self) -> bool:
        """Check if SerpAPI is available."""
        if not self.api_key:
            return False
        # Check for placeholder values
        if 'your_' in self.api_key.lower():
            return False
        return True
    
    def _assess_credibility(self, url: str) -> float:
        """Assess source credibility based on domain."""
        # Reuse Google's credibility assessment logic
        return GoogleSearchAPI._assess_credibility(self, url)


class ArxivSearchAPI(SearchAPI):
    """Arxiv API implementation for academic papers."""
    
    def __init__(self):
        """Initialize Arxiv Search API."""
        self.base_url = "http://export.arxiv.org/api/query"
    
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    async def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """Perform search on Arxiv."""
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": num_results
        }
        
        try:
            async with httpx.AsyncClient() as client:
                response = await client.get(self.base_url, params=params)
                response.raise_for_status()
                
                # Arxiv returns XML, but for a simple research agent we can use basic parsing
                # or just look for entries.
                content = response.text
                results = []
                
                # Simple XML parsing using string splitting to avoid extra dependencies
                import re
                entries = re.findall(r'<entry>(.*?)</entry>', content, re.DOTALL)
                
                for entry in entries:
                    title_match = re.search(r'<title>(.*?)</title>', entry, re.DOTALL)
                    link_match = re.search(r'<link href="(.*?)" rel="alternate"', entry)
                    summary_match = re.search(r'<summary>(.*?)</summary>', entry, re.DOTALL)
                    
                    if title_match and link_match:
                        url = link_match.group(1)
                        title = title_match.group(1).replace('\n', ' ').strip()
                        summary = summary_match.group(1).replace('\n', ' ').strip() if summary_match else ""
                        
                        result = SearchResult(
                            url=url,
                            title=title,
                            snippet=summary[:300] + "...",
                            source_credibility=0.95,  # Arxiv is highly credible
                            relevance_score=0.9,
                            access_date=datetime.now(),
                            api_source="arxiv"
                        )
                        results.append(result)
                
                logger.info("Arxiv search completed", query=query, results_count=len(results))
                return results
                
        except Exception as e:
            logger.error("Arxiv search failed", query=query, error=str(e))
            return []
    
    def get_name(self) -> str:
        """Get API name."""
        return "arxiv"
    
    def is_available(self) -> bool:
        """Arxiv is always available (no API key)."""
        return True


class DuckDuckGoSearchAPI(SearchAPI):
    """DuckDuckGo Search API - FREE, no API key required!"""
    
    def __init__(self):
        """Initialize DuckDuckGo Search API."""
        self._available = DDGS_AVAILABLE
        if self._available:
            logger.info("DuckDuckGo search initialized (FREE - no API key needed)")
        else:
            logger.warning("DuckDuckGo search not available")
    
    async def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """Perform DuckDuckGo search."""
        if not self.is_available():
            return []
        
        try:
            # Run synchronous DDGS in executor to not block async
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None, 
                self._sync_search, 
                query, 
                num_results
            )
            return results
            
        except Exception as e:
            logger.error("DuckDuckGo search failed", query=query, error=str(e))
            return []
    
    def _sync_search(self, query: str, num_results: int) -> List[SearchResult]:
        """Synchronous search implementation with English-only results."""
        results = []
        try:
            with DDGS() as ddgs:
                # Force English results with region parameter
                search_results = list(ddgs.text(
                    query, 
                    max_results=num_results * 3,  # Get more to filter (was *2)
                    region='us-en',  # US English for better results
                    safesearch='moderate'
                ))
                
                for item in search_results:
                    url = item.get("href", "")
                    title = item.get("title", "")
                    snippet = item.get("body", "")
                    
                    # Skip non-English or irrelevant results - be more lenient
                    if self._is_irrelevant_result(url, title, snippet):
                        continue
                    
                    result = SearchResult(
                        url=url,
                        title=title,
                        snippet=snippet,
                        source_credibility=self._assess_credibility(url),
                        relevance_score=self._calculate_relevance(query, title, snippet),
                        access_date=datetime.now(),
                        api_source="duckduckgo"
                    )
                    results.append(result)
                    
                    if len(results) >= num_results:
                        break
                
            logger.info("DuckDuckGo search completed", query=query, results_count=len(results))
            
        except Exception as e:
            logger.error("DuckDuckGo sync search failed", error=str(e))
        
        return results
    
    def _is_irrelevant_result(self, url: str, title: str, snippet: str) -> bool:
        """Check if result is irrelevant (non-English, spam, etc.)."""
        # Skip Chinese/Japanese/Korean sites
        non_english_indicators = [
            'zhihu.com', 'baidu.com', 'weibo.com', 'qq.com', 'taobao.com',
            'bilibili.com', 'douyin.com', 'xiaohongshu.com', 'csdn.net',
            'yahoo.co.jp', 'rakuten.co.jp', 'naver.com', 'daum.net',
            '.cn/', '.jp/', '.kr/', '.ru/', 'scmp.com'
        ]
        
        for indicator in non_english_indicators:
            if indicator in url.lower():
                return True
        
        # Skip if title/snippet has too many non-ASCII characters (likely non-English)
        def non_ascii_ratio(text):
            if not text:
                return 0
            non_ascii = sum(1 for c in text if ord(c) > 127)
            return non_ascii / len(text)
        
        # More lenient threshold - 0.4 instead of 0.3
        if non_ascii_ratio(title) > 0.4 or non_ascii_ratio(snippet) > 0.4:
            return True
        
        # Skip spam/irrelevant domains - reduced list
        spam_domains = [
            'pinterest.com', 'facebook.com', 'instagram.com',
            'tiktok.com', 'linkedin.com/posts'
        ]
        
        for domain in spam_domains:
            if domain in url.lower():
                return True
        
        return False
    
    def _calculate_relevance(self, query: str, title: str, snippet: str) -> float:
        """Calculate relevance score based on query match."""
        query_words = set(query.lower().split())
        title_words = set(title.lower().split()) if title else set()
        snippet_words = set(snippet.lower().split()) if snippet else set()
        
        # Calculate word overlap
        title_overlap = len(query_words & title_words) / max(len(query_words), 1)
        snippet_overlap = len(query_words & snippet_words) / max(len(query_words), 1)
        
        # Weight title more heavily
        relevance = (title_overlap * 0.6) + (snippet_overlap * 0.4)
        
        # Boost for exact phrase match
        if query.lower() in title.lower():
            relevance = min(1.0, relevance + 0.2)
        if query.lower() in snippet.lower():
            relevance = min(1.0, relevance + 0.1)
        
        return max(0.3, min(1.0, relevance + 0.3))  # Base relevance of 0.3
    
    def get_name(self) -> str:
        """Get API name."""
        return "duckduckgo"
    
    def is_available(self) -> bool:
        """Check if DuckDuckGo Search is available."""
        return self._available
    
    def _assess_credibility(self, url: str) -> float:
        """Assess source credibility based on domain."""
        if not url:
            return 0.5
        
        high_credibility_domains = [
            "edu", "gov", "org", "wikipedia.org", "scholar.google.com",
            "pubmed.ncbi.nlm.nih.gov", "arxiv.org", "nature.com", "science.org"
        ]
        
        medium_credibility_domains = [
            "com", "net", "co.uk", "reuters.com", "bbc.com", "cnn.com",
            "nytimes.com", "washingtonpost.com"
        ]
        
        for domain in high_credibility_domains:
            if domain in url.lower():
                return 0.9
        
        for domain in medium_credibility_domains:
            if domain in url.lower():
                return 0.7
        
        return 0.5


class RateLimiter:
    """Simple rate limiter for API calls."""
    
    def __init__(self, max_calls: int = 100, time_window: int = 3600):
        """Initialize rate limiter.
        
        Args:
            max_calls: Maximum calls per time window.
            time_window: Time window in seconds.
        """
        self.max_calls = max_calls
        self.time_window = time_window
        self.calls = []
    
    async def acquire(self) -> None:
        """Acquire permission to make an API call."""
        now = datetime.now().timestamp()
        
        # Remove old calls outside the time window
        self.calls = [call_time for call_time in self.calls if now - call_time < self.time_window]
        
        # Check if we can make a call
        if len(self.calls) >= self.max_calls:
            sleep_time = self.time_window - (now - self.calls[0])
            logger.info("Rate limit reached, sleeping", sleep_time=sleep_time)
            await asyncio.sleep(sleep_time)
            return await self.acquire()
        
        # Record this call
        self.calls.append(now)


class WebSearchTool:
    """Web search tool that aggregates results from multiple APIs."""
    
    def __init__(self, apis: Optional[List[SearchAPI]] = None):
        """Initialize web search tool.
        
        Args:
            apis: List of search APIs to use.
        """
        self.apis = apis or [
            DuckDuckGoSearchAPI(),  # FREE - no API key needed!
            ArxivSearchAPI(),       # FREE - Academic papers
            GoogleSearchAPI(),
            BingSearchAPI(),
            SerpAPI()
        ]
        
        # Create rate limiters for each API
        self.rate_limiters = {api.get_name(): RateLimiter() for api in self.apis}
        
        # Filter to only available APIs
        self.available_apis = [api for api in self.apis if api.is_available()]
        
        logger.info(
            "Web search tool initialized",
            total_apis=len(self.apis),
            available_apis=len(self.available_apis),
            api_names=[api.get_name() for api in self.available_apis]
        )
    
    async def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        """Search using a single API (round-robin selection).
        
        Args:
            query: Search query.
            num_results: Number of results to return.
            
        Returns:
            List of search results.
        """
        if not self.available_apis:
            logger.error("No search APIs available")
            return []
        
        # Use first available API for single search
        api = self.available_apis[0]
        
        try:
            await self.rate_limiters[api.get_name()].acquire()
            results = await api.search(query, num_results)
            return self.filter_results_by_quality(results)
            
        except Exception as e:
            logger.error("Search failed", api=api.get_name(), error=str(e))
            return []
    
    async def search_multiple_apis(self, query: str, num_results_per_api: int = 5) -> List[SearchResult]:
        """Search using multiple APIs for source diversity.
        
        Args:
            query: Search query.
            num_results_per_api: Number of results per API.
            
        Returns:
            Combined and deduplicated search results.
        """
        if len(self.available_apis) == 0:
            logger.warning("No search APIs available, returning empty results")
            return []
        
        if len(self.available_apis) < 3:
            logger.warning("Less than 3 APIs available for multi-API search")
        
        # Use at least 3 APIs or all available APIs
        apis_to_use = self.available_apis[:max(3, len(self.available_apis))]
        
        tasks = []
        for api in apis_to_use:
            task = self._search_with_rate_limit(api, query, num_results_per_api)
            tasks.append(task)
        
        # Execute searches concurrently
        results_lists = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Combine results
        all_results = []
        for results in results_lists:
            if isinstance(results, list):
                all_results.extend(results)
            else:
                logger.warning("API search failed", error=str(results))
        
        # Deduplicate and filter
        deduplicated = self._deduplicate_results(all_results)
        filtered = self.filter_results_by_quality(deduplicated)
        
        logger.info(
            "Multi-API search completed",
            query=query,
            apis_used=len(apis_to_use),
            total_results=len(all_results),
            deduplicated_results=len(deduplicated),
            final_results=len(filtered)
        )
        
        return filtered
    
    async def _search_with_rate_limit(self, api: SearchAPI, query: str, num_results: int) -> List[SearchResult]:
        """Search with rate limiting."""
        try:
            await self.rate_limiters[api.get_name()].acquire()
            return await api.search(query, num_results)
        except Exception as e:
            logger.error("Rate-limited search failed", api=api.get_name(), error=str(e))
            return []
    
    def filter_results_by_quality(self, results: List[SearchResult]) -> List[SearchResult]:
        """Filter search results by quality metrics.
        
        Args:
            results: List of search results to filter.
            
        Returns:
            Filtered list of high-quality results.
        """
        if not results:
            return results
        
        # Filter criteria
        min_credibility = 0.3
        min_snippet_length = 50
        
        filtered = []
        for result in results:
            # Skip results with low credibility
            if result.source_credibility < min_credibility:
                continue
            
            # Skip results with very short snippets
            if len(result.snippet) < min_snippet_length:
                continue
            
            # Skip results without proper URLs
            if not result.url or not result.url.startswith(("http://", "https://")):
                continue
            
            filtered.append(result)
        
        # Sort by combined score (credibility + relevance)
        filtered.sort(
            key=lambda r: (r.source_credibility + r.relevance_score) / 2,
            reverse=True
        )
        
        logger.info(
            "Results filtered by quality",
            original_count=len(results),
            filtered_count=len(filtered)
        )
        
        return filtered
    
    def _deduplicate_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """Remove duplicate results based on URL.
        
        Args:
            results: List of search results.
            
        Returns:
            Deduplicated list of results.
        """
        seen_urls = set()
        deduplicated = []
        
        for result in results:
            if result.url not in seen_urls:
                seen_urls.add(result.url)
                deduplicated.append(result)
        
        return deduplicated
    
    def get_available_apis(self) -> List[str]:
        """Get list of available API names.
        
        Returns:
            List of available API names.
        """
        return [api.get_name() for api in self.available_apis]