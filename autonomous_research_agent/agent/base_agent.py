"""Base classes for agents in the multi-agent system."""

import json
import re
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from ..llm.language_model_manager import LanguageModelManager

@dataclass 
class AgentResult:
    agent_name: str
    success: bool
    data: Dict[str, Any]
    reasoning: str
    execution_time: float

class BaseAgent:
    def __init__(self, name: str, llm_manager: LanguageModelManager):
        self.name = name
        self.llm = llm_manager
        
    def _call_llm(self, system_prompt: str, user_prompt: str, max_tokens: int = 1000) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        return self.llm.generate_with_fallback(messages, max_tokens=max_tokens, temperature=0.3)
    
    def _parse_json(self, response: str, default: Any = None) -> Any:
        try:
            obj_match = re.search(r'\{[\s\S]*\}', response)
            if obj_match:
                return json.loads(obj_match.group())
            arr_match = re.search(r'\[[\s\S]*\]', response)
            if arr_match:
                return json.loads(arr_match.group())
        except:
            pass
        return default
