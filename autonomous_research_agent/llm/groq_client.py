"""Groq API client for high-performance language model inference."""

import os
import time
import random
import re
import itertools
from typing import Dict, Iterator, List, Optional
import structlog
from groq import Groq, RateLimitError, APIConnectionError, APIError
from dotenv import load_dotenv

logger = structlog.get_logger(__name__)


class GroqClient:
    """Client for interacting with Groq API for language model operations."""
    
    # Groq pricing (as of 2024) - tokens per dollar
    PRICING = {
        "llama-3.1-8b-instant": {
            "input": 0.05 / 1000000,  # $0.05 per 1M input tokens
            "output": 0.08 / 1000000,  # $0.08 per 1M output tokens
        },
        "llama-3.3-70b-versatile": {
            "input": 0.59 / 1000000,  # $0.59 per 1M input tokens
            "output": 0.79 / 1000000,  # $0.79 per 1M output tokens
        },
        "mixtral-8x7b-32768": {
            "input": 0.27 / 1000000,  # $0.27 per 1M input tokens
            "output": 0.27 / 1000000,  # $0.27 per 1M output tokens
        }
    }
    
    MAX_RETRIES = 5
    BASE_DELAY = 1.0
    MAX_DELAY = 60.0
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """Initialize Groq client.
        
        Args:
            api_key: Groq API key (single) or None. 
                     Will look for GROQ_API_KEYS (comma-separated) or GROQ_API_KEY env vars.
            model: Model name to use for completions.
        """
        # Load additional env file if it exists
        load_dotenv(".env.groq")
        
        self.model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self.api_keys = []
        
        # Priority: 1. Passed arg, 2. GROQ_API_KEYS list, 3. GROQ_API_KEY single
        if api_key:
            self.api_keys = [api_key]
        else:
            env_keys = os.getenv("GROQ_API_KEYS")
            if env_keys:
                self.api_keys = [k.strip() for k in env_keys.split(',') if k.strip()]
            
            if not self.api_keys:
                single_key = os.getenv("GROQ_API_KEY")
                if single_key:
                    self.api_keys = [single_key]

        if not self.api_keys:
            raise ValueError("No Groq API keys found. Set GROQ_API_KEYS or GROQ_API_KEY.")
            
        self.key_cycle = itertools.cycle(self.api_keys)
        self.current_api_key = next(self.key_cycle)
        self.client = Groq(api_key=self.current_api_key)
        
        logger.info("Groq client initialized", model=self.model, key_count=len(self.api_keys))
        
    def _rotate_key(self):
        """Switch to next available API key."""
        if len(self.api_keys) > 1:
            old_key = self.current_api_key
            self.current_api_key = next(self.key_cycle)
            self.client = Groq(api_key=self.current_api_key)
            logger.info("Rotated Groq API key")
            return True
        return False
        
    def _model_options(self, max_tokens: int, kwargs: Dict) -> tuple:
        """Adjust a request for reasoning models.

        gpt-oss models count their reasoning against max_tokens, so a small
        limit can come back empty. Keep reasoning low and leave room for it.
        """
        if self.model.startswith("openai/gpt-oss"):
            kwargs = {"reasoning_effort": "low", **kwargs}
            max_tokens += 1024
        return max_tokens, kwargs

    def _extract_retry_after(self, error_message: str) -> Optional[float]:
        """Extract wait time from error message if available."""
        match = re.search(r"try again in (\d+(\.\d+)?)s", error_message)
        if match:
            return float(match.group(1))
        return None

    def _calculate_backoff(self, attempt: int, error_message: str = "") -> float:
        """Calculate backoff time with jitter."""
        # Try to extract explicit wait time from error
        retry_after = self._extract_retry_after(error_message)
        if retry_after:
            return retry_after + random.uniform(0.1, 1.0)  # Add small buffer
            
        # Exponential backoff with jitter
        delay = min(self.MAX_DELAY, self.BASE_DELAY * (2 ** attempt))
        return delay + random.uniform(0, 0.1 * delay)
    
    def generate_completion(
        self, 
        messages: List[Dict[str, str]], 
        max_tokens: int = 1000,
        temperature: float = 0.7,
        **kwargs
    ) -> str:
        """Generate a completion using Groq API.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content' keys.
            max_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature (0.0 to 1.0).
            **kwargs: Additional parameters for the API call.
            
        Returns:
            Generated completion text.
            
        Raises:
            Exception: If API call fails.
        """
        last_error = None

        max_tokens, kwargs = self._model_options(max_tokens, kwargs)
        
        # Allow more retries if we have multiple keys
        max_attempts = self.MAX_RETRIES + len(self.api_keys)
        
        for attempt in range(max_attempts):
            try:
                logger.debug("Generating completion", model=self.model, max_tokens=max_tokens, attempt=attempt+1)
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **kwargs
                )
                
                completion = response.choices[0].message.content or ""
                
                # Log usage metrics
                if hasattr(response, 'usage'):
                    logger.info(
                        "Completion generated",
                        model=self.model,
                        input_tokens=response.usage.prompt_tokens,
                        output_tokens=response.usage.completion_tokens,
                        total_tokens=response.usage.total_tokens
                    )
                
                return completion
                
            except (RateLimitError, APIConnectionError) as e:
                last_error = e
                error_msg = str(e)
                
                # Try rotating key first
                if isinstance(e, RateLimitError) and self._rotate_key():
                    logger.warning(
                        "Rate limit hit, rotating key and retrying immediately",
                        attempt=attempt+1
                    )
                    continue
                
                wait_time = self._calculate_backoff(attempt, error_msg)
                
                logger.warning(
                    "Groq API request failed, retrying",
                    error=error_msg,
                    attempt=attempt+1,
                    wait_time=f"{wait_time:.2f}s"
                )
                
                time.sleep(wait_time)
                
            except Exception as e:
                logger.error("Failed to generate completion", error=str(e), model=self.model)
                raise
                
        logger.error("Max retries exceeded for Groq API", error=str(last_error))
        raise last_error
    
    def generate_streaming(
        self, 
        messages: List[Dict[str, str]], 
        max_tokens: int = 1000,
        temperature: float = 0.7,
        **kwargs
    ) -> Iterator[str]:
        """Generate a streaming completion using Groq API.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content' keys.
            max_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature (0.0 to 1.0).
            **kwargs: Additional parameters for the API call.
            
        Yields:
            Chunks of generated text.
            
        Raises:
            Exception: If API call fails.
        """
        last_error = None

        max_tokens, kwargs = self._model_options(max_tokens, kwargs)
        max_attempts = self.MAX_RETRIES + len(self.api_keys)
        
        for attempt in range(max_attempts):
            try:
                logger.debug("Starting streaming completion", model=self.model, attempt=attempt+1)
                
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    stream=True,
                    **kwargs
                )
                
                for chunk in response:
                    if chunk.choices[0].delta.content is not None:
                        yield chunk.choices[0].delta.content
                return
                        
            except (RateLimitError, APIConnectionError) as e:
                last_error = e
                error_msg = str(e)
                
                # Try rotating key first
                if isinstance(e, RateLimitError) and self._rotate_key():
                    logger.warning(
                        "Rate limit hit (streaming), rotating key and retrying immediately",
                        attempt=attempt+1
                    )
                    continue
                
                wait_time = self._calculate_backoff(attempt, error_msg)
                
                logger.warning(
                    "Groq streaming request failed, retrying",
                    error=error_msg,
                    attempt=attempt+1,
                    wait_time=f"{wait_time:.2f}s"
                )
                
                time.sleep(wait_time)
                
            except Exception as e:
                logger.error("Failed to generate streaming completion", error=str(e))
                raise
                
        logger.error("Max retries exceeded for Groq streaming", error=str(last_error))
        raise last_error
    
    def count_tokens(self, text: str) -> int:
        """Estimate token count for text.
        
        Note: This is an approximation. Groq doesn't provide a tokenizer API.
        
        Args:
            text: Text to count tokens for.
            
        Returns:
            Estimated token count.
        """
        # Rough approximation: 1 token ≈ 4 characters for English text
        return len(text) // 4
    
    def get_cost_estimate(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost estimate for token usage.
        
        Args:
            input_tokens: Number of input tokens.
            output_tokens: Number of output tokens.
            
        Returns:
            Estimated cost in USD.
        """
        if self.model not in self.PRICING:
            logger.warning("Unknown model for pricing", model=self.model)
            return 0.0
        
        pricing = self.PRICING[self.model]
        input_cost = input_tokens * pricing["input"]
        output_cost = output_tokens * pricing["output"]
        
        return input_cost + output_cost
    
    def is_available(self) -> bool:
        """Check if Groq API is available.
        
        Returns:
            True if API is available, False otherwise.
        """
        try:
            # Simple test call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=1
            )
            return True
        except Exception as e:
            logger.warning("Groq API not available", error=str(e))
            return False
    
    def get_available_models(self) -> List[str]:
        """Get list of available models.
        
        Returns:
            List of available model names.
        """
        try:
            models = self.client.models.list()
            return [model.id for model in models.data]
        except Exception as e:
            logger.error("Failed to get available models", error=str(e))
            return list(self.PRICING.keys())  # Return known models as fallback