
import unittest
from unittest.mock import MagicMock, patch
import time
from groq import RateLimitError
from autonomous_research_agent.llm.groq_client import GroqClient

class TestGroqRetry(unittest.TestCase):
    @patch('autonomous_research_agent.llm.groq_client.Groq')
    @patch('autonomous_research_agent.llm.groq_client.time.sleep')
    def test_retry_on_rate_limit(self, mock_sleep, mock_groq_class):
        # Setup mock client
        mock_client = MagicMock()
        mock_groq_class.return_value = mock_client
        
        # Initialize GroqClient
        client = GroqClient(api_key="test_key")
        
        # Configure the mock to raise RateLimitError 3 times, then succeed
        error_response = MagicMock(message="Rate limit reached", body={"message": "try again in 1s"})
        # We need to construct a proper RateLimitError mock or just use the class if possible.
        # Since we mocked the whole module import in the file potentially, 
        # let's just use SideEffect with the imported class if available, or mock the exception 
        
        # Mocking the exception instance
        rate_limit_error = RateLimitError("Rate limit exceeded", response=MagicMock(status_code=429), body={})
        
        mock_client.chat.completions.create.side_effect = [
            rate_limit_error,
            rate_limit_error,
            rate_limit_error,
            MagicMock(choices=[MagicMock(message=MagicMock(content="Success!"))])
        ]
        
        # Run generation
        result = client.generate_completion([{"role": "user", "content": "hi"}])
        
        # Verification
        self.assertEqual(result, "Success!")
        self.assertEqual(mock_client.chat.completions.create.call_count, 4)
        self.assertEqual(mock_sleep.call_count, 3)
        print("Test passed: Retried 3 times and succeeded.")

    @patch('autonomous_research_agent.llm.groq_client.Groq')
    @patch('autonomous_research_agent.llm.groq_client.time.sleep')
    def test_max_retries_exceeded(self, mock_sleep, mock_groq_class):
        mock_client = MagicMock()
        mock_groq_class.return_value = mock_client
        client = GroqClient(api_key="test_key")
        
        rate_limit_error = RateLimitError("Rate limit exceeded", response=MagicMock(status_code=429), body={})
        mock_client.chat.completions.create.side_effect = rate_limit_error
        
        with self.assertRaises(RateLimitError):
            client.generate_completion([{"role": "user", "content": "hi"}])
            
        self.assertEqual(mock_client.chat.completions.create.call_count, 6) # Default MAX_RETRIES (5) + len(api_keys) (1)
        print("Test passed: Max retries exceeded.")

if __name__ == '__main__':
    unittest.main()
