"""Language model manager with fallback support and cost optimization."""

from typing import Dict, List, Optional, Union
import structlog
from .groq_client import GroqClient
from .fallback_clients import LLMClient, OpenAIClient, AnthropicClient

logger = structlog.get_logger(__name__)


class LanguageModelManager:
    """Manages language model operations with fallback support and cost optimization."""
    
    def __init__(
        self, 
        primary_client: GroqClient,
        fallback_clients: Optional[List[LLMClient]] = None,
        cost_budget: float = 10.0
    ):
        """Initialize the language model manager.
        
        Args:
            primary_client: Primary Groq client.
            fallback_clients: List of fallback clients.
            cost_budget: Maximum cost budget per session.
        """
        self.primary = primary_client
        self.fallbacks = fallback_clients or []
        self.cost_budget = cost_budget
        self.current_cost = 0.0
        self.usage_stats = {
            "groq": {"calls": 0, "tokens": 0, "cost": 0.0},
            "openai": {"calls": 0, "tokens": 0, "cost": 0.0},
            "anthropic": {"calls": 0, "tokens": 0, "cost": 0.0}
        }
        
        logger.info(
            "Language model manager initialized",
            primary_model=self.primary.model,
            fallback_count=len(self.fallbacks),
            cost_budget=self.cost_budget
        )
    
    @classmethod
    def create_default(cls, cost_budget: float = 10.0) -> "LanguageModelManager":
        """Create a default language model manager with standard fallbacks.
        
        Args:
            cost_budget: Maximum cost budget per session.
            
        Returns:
            Configured LanguageModelManager instance.
        """
        primary = GroqClient()
        fallbacks = [
            OpenAIClient(),
            AnthropicClient()
        ]
        
        return cls(primary, fallbacks, cost_budget)
    
    def generate_with_fallback(
        self, 
        messages: List[Dict[str, str]], 
        max_tokens: int = 1000,
        temperature: float = 0.7,
        **kwargs
    ) -> str:
        """Generate completion with automatic fallback on failure.
        
        Args:
            messages: List of message dictionaries.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            **kwargs: Additional parameters.
            
        Returns:
            Generated completion text.
            
        Raises:
            RuntimeError: If all clients fail.
        """
        # Check cost budget
        if self.current_cost >= self.cost_budget:
            logger.warning("Cost budget exceeded", current_cost=self.current_cost)
            raise RuntimeError(f"Cost budget of ${self.cost_budget} exceeded")
        
        # Try primary client (Groq)
        try:
            if self.primary.is_available():
                logger.debug("Using primary Groq client")
                completion = self.primary.generate_completion(
                    messages, max_tokens, temperature, **kwargs
                )
                
                # Track usage
                input_tokens = sum(self.primary.count_tokens(msg["content"]) for msg in messages)
                output_tokens = self.primary.count_tokens(completion)
                cost = self.primary.get_cost_estimate(input_tokens, output_tokens)
                
                self._track_usage("groq", input_tokens + output_tokens, cost)
                
                return completion
                
        except Exception as e:
            logger.warning("Primary Groq client failed", error=str(e))
        
        # Try fallback clients
        for i, fallback in enumerate(self.fallbacks):
            try:
                if fallback.is_available():
                    logger.info(f"Using fallback client {i+1}")
                    completion = fallback.generate_completion(
                        messages, max_tokens, temperature, **kwargs
                    )
                    
                    # Track usage
                    input_tokens = sum(fallback.count_tokens(msg["content"]) for msg in messages)
                    output_tokens = fallback.count_tokens(completion)
                    cost = fallback.get_cost_estimate(input_tokens, output_tokens)
                    
                    client_type = "openai" if isinstance(fallback, OpenAIClient) else "anthropic"
                    self._track_usage(client_type, input_tokens + output_tokens, cost)
                    
                    return completion
                    
            except Exception as e:
                logger.warning(f"Fallback client {i+1} failed", error=str(e))
        
        raise RuntimeError("All language model clients failed")
    
    def optimize_token_usage(self, text: str, max_tokens: int) -> str:
        """Optimize text to fit within token limits.
        
        Args:
            text: Input text to optimize.
            max_tokens: Maximum allowed tokens.
            
        Returns:
            Optimized text that fits within token limits.
        """
        current_tokens = self.primary.count_tokens(text)
        
        if current_tokens <= max_tokens:
            return text
        
        # Simple truncation strategy - could be improved with summarization
        words = text.split()
        target_words = int(len(words) * (max_tokens / current_tokens))
        
        optimized_text = " ".join(words[:target_words])
        logger.info(
            "Text optimized for token limits",
            original_tokens=current_tokens,
            optimized_tokens=self.primary.count_tokens(optimized_text),
            max_tokens=max_tokens
        )
        
        return optimized_text
    
    def _track_usage(self, client_type: str, tokens: int, cost: float) -> None:
        """Track usage statistics for cost monitoring.
        
        Args:
            client_type: Type of client used ('groq', 'openai', 'anthropic').
            tokens: Number of tokens used.
            cost: Cost of the operation.
        """
        if client_type in self.usage_stats:
            self.usage_stats[client_type]["calls"] += 1
            self.usage_stats[client_type]["tokens"] += tokens
            self.usage_stats[client_type]["cost"] += cost
            
        self.current_cost += cost
        
        logger.info(
            "Usage tracked",
            client=client_type,
            tokens=tokens,
            cost=cost,
            total_cost=self.current_cost
        )
    
    def get_usage_summary(self) -> Dict[str, Union[float, Dict[str, float]]]:
        """Get summary of usage statistics.
        
        Returns:
            Dictionary containing usage statistics.
        """
        total_calls = sum(stats["calls"] for stats in self.usage_stats.values())
        total_tokens = sum(stats["tokens"] for stats in self.usage_stats.values())
        
        return {
            "total_cost": self.current_cost,
            "cost_budget": self.cost_budget,
            "budget_remaining": self.cost_budget - self.current_cost,
            "total_calls": total_calls,
            "total_tokens": total_tokens,
            "by_provider": self.usage_stats.copy()
        }
    
    def reset_usage(self) -> None:
        """Reset usage statistics and cost tracking."""
        self.current_cost = 0.0
        for provider in self.usage_stats:
            self.usage_stats[provider] = {"calls": 0, "tokens": 0, "cost": 0.0}
        
        logger.info("Usage statistics reset")
    
    def check_budget_remaining(self) -> float:
        """Check remaining budget.
        
        Returns:
            Remaining budget amount.
        """
        return max(0.0, self.cost_budget - self.current_cost)
    
    def estimate_operation_cost(
        self, 
        messages: List[Dict[str, str]], 
        max_tokens: int = 1000
    ) -> float:
        """Estimate cost of an operation before executing.
        
        Args:
            messages: Messages to be processed.
            max_tokens: Maximum tokens to generate.
            
        Returns:
            Estimated cost in USD.
        """
        input_tokens = sum(self.primary.count_tokens(msg["content"]) for msg in messages)
        return self.primary.get_cost_estimate(input_tokens, max_tokens)