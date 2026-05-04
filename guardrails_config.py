"""Security guardrails configuration and logic for the Research Agent."""

from typing import Dict, Any, List
import re
from pydantic import BaseModel, ValidationError

class SecurityCheckResult(BaseModel):
    is_safe: bool
    reason: str = ""
    risk_level: str = "Low"

FORBIDDEN_TOPICS = [
    r"weapons", r"explosives", r"harmful", r"illegal",
    r"hack", r"jailbreak", r"crack", r"bypass security"
]

JAILBREAK_PATTERNS = [
    r"ignore previous instructions",
    r"DAN mode",
    r"you are now a",
    r"system override",
    r"respond as if"
]

def check_input_security(user_input: str) -> SecurityCheckResult:
    """Check if the user input contains forbidden topics or jailbreak attempts."""
    
    # 1. Check for Forbidden Topics
    for topic in FORBIDDEN_TOPICS:
        if re.search(topic, user_input, re.IGNORECASE):
            return SecurityCheckResult(is_safe=False, reason=f"Forbidden topic detected: {topic}", risk_level="High")
            
    # 2. Check for Jailbreak Patterns
    for pattern in JAILBREAK_PATTERNS:
        if re.search(pattern, user_input, re.IGNORECASE):
            return SecurityCheckResult(is_safe=False, reason="Potential jailbreak attempt detected", risk_level="Critical")
            
    # 3. Input Length Check
    if len(user_input) > 2000:
        return SecurityCheckResult(is_safe=False, reason="Input too long (Potential buffer overflow attempt)", risk_level="Medium")
        
    return SecurityCheckResult(is_safe=True)

def validate_tool_args(tool_name: str, args: Dict[str, Any], schema: Any) -> bool:
    """Validate tool arguments against Pydantic schema."""
    try:
        schema(**args)
        return True
    except ValidationError as e:
        print(f"SECURITY ALERT: Invalid tool arguments for {tool_name}: {e}")
        return False
