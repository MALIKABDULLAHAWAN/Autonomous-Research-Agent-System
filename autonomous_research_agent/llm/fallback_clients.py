"""Fallback language model clients for when Groq API is unavailable."""

import os
from typing import Dict, List, Optional
import structlog

logger = structlog.get_logger(__name__)


class LLMClient:
    """Base class for language model clients."""
    
    def generate_completion(
        self, 
        messages: List[Dict[str, str]], 
        max_tokens: int = 1000,
        temperature: float = 0.7,
        **kwargs
    ) -> str:
        """Generate a completion."""
        raise NotImplementedError
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        raise NotImplementedError
    
    def get_cost_estimate(self, input_tokens: int, output_tokens: int) -> float:
        """Get cost estimate for token usage."""
        raise NotImplementedError
    
    def is_available(self) -> bool:
        """Check if the client is available."""
        raise NotImplementedError


class OpenAIClient(LLMClient):
    """OpenAI API client as fallback."""
    
    PRICING = {
        "gpt-3.5-turbo": {
            "input": 0.0015 / 1000,  # $0.0015 per 1K input tokens
            "output": 0.002 / 1000,  # $0.002 per 1K output tokens
        },
        "gpt-4": {
            "input": 0.03 / 1000,    # $0.03 per 1K input tokens
            "output": 0.06 / 1000,   # $0.06 per 1K output tokens
        }
    }
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-3.5-turbo"):
        """Initialize OpenAI client."""
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        
        if self.api_key:
            try:
                import openai
                self.client = openai.OpenAI(api_key=self.api_key)
                logger.info("OpenAI fallback client initialized", model=self.model)
            except ImportError:
                logger.warning("OpenAI package not available")
                self.client = None
        else:
            logger.warning("OpenAI API key not provided")
            self.client = None
    
    def generate_completion(
        self, 
        messages: List[Dict[str, str]], 
        max_tokens: int = 1000,
        temperature: float = 0.7,
        **kwargs
    ) -> str:
        """Generate completion using OpenAI API."""
        if not self.client:
            raise RuntimeError("OpenAI client not available")
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            logger.error("OpenAI completion failed", error=str(e))
            raise
    
    def count_tokens(self, text: str) -> int:
        """Estimate token count."""
        # Rough approximation for OpenAI models
        return len(text) // 4
    
    def get_cost_estimate(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost estimate."""
        if self.model not in self.PRICING:
            return 0.0
        
        pricing = self.PRICING[self.model]
        return (input_tokens * pricing["input"]) + (output_tokens * pricing["output"])
    
    def is_available(self) -> bool:
        """Check if OpenAI API is available."""
        if not self.client:
            return False
        
        try:
            # Simple test call
            self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=1
            )
            return True
        except Exception:
            return False


class AnthropicClient(LLMClient):
    """Anthropic Claude API client as fallback."""
    
    PRICING = {
        "claude-3-haiku-20240307": {
            "input": 0.25 / 1000000,   # $0.25 per 1M input tokens
            "output": 1.25 / 1000000,  # $1.25 per 1M output tokens
        },
        "claude-3-sonnet-20240229": {
            "input": 3.0 / 1000000,    # $3.00 per 1M input tokens
            "output": 15.0 / 1000000,  # $15.00 per 1M output tokens
        }
    }
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-haiku-20240307"):
        """Initialize Anthropic client."""
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        self.model = model
        
        if self.api_key:
            try:
                import anthropic
                self.client = anthropic.Anthropic(api_key=self.api_key)
                logger.info("Anthropic fallback client initialized", model=self.model)
            except ImportError:
                logger.warning("Anthropic package not available")
                self.client = None
        else:
            logger.warning("Anthropic API key not provided")
            self.client = None
    
    def generate_completion(
        self, 
        messages: List[Dict[str, str]], 
        max_tokens: int = 1000,
        temperature: float = 0.7,
        **kwargs
    ) -> str:
        """Generate completion using Anthropic API."""
        if not self.client:
            raise RuntimeError("Anthropic client not available")
        
        try:
            # Convert messages format for Anthropic
            if messages and messages[0]["role"] == "system":
                system_message = messages[0]["content"]
                user_messages = messages[1:]
            else:
                system_message = ""
                user_messages = messages
            
            response = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_message,
                messages=user_messages,
                **kwargs
            )
            
            return response.content[0].text
            
        except Exception as e:
            logger.error("Anthropic completion failed", error=str(e))
            raise
    
    def count_tokens(self, text: str) -> int:
        """Estimate token count."""
        # Rough approximation for Claude models
        return len(text) // 4
    
    def get_cost_estimate(self, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost estimate."""
        if self.model not in self.PRICING:
            return 0.0
        
        pricing = self.PRICING[self.model]
        return (input_tokens * pricing["input"]) + (output_tokens * pricing["output"])
    
    def is_available(self) -> bool:
        """Check if Anthropic API is available."""
        if not self.client:
            return False
        
        try:
            # Simple test call
            self.client.messages.create(
                model=self.model,
                max_tokens=1,
                messages=[{"role": "user", "content": "test"}]
            )
            return True
        except Exception:
            return False