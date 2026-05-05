"""
🚀 Research Agent Demo Script (No API Key Required)
Simulates a full 16-agent research pipeline for demonstration purposes.
"""

import asyncio
import sys
import os
from unittest.mock import MagicMock, AsyncMock, patch

# Ensure project root is in path
sys.path.append(os.getcwd())

# Mock GROQ and LANGCHAIN before importing anything
os.environ["GROQ_API_KEY"] = "mock_key"
os.environ["LANGCHAIN_API_KEY"] = "mock_key"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from autonomous_research_agent.agent.research_agent import ResearchAgent
from autonomous_research_agent.models.data_models import ResearchScope

async def run_demo_research():
    print("="*50)
    print("STARTING RESEARCH DEMO: 'The Future of Solid State Batteries'")
    print("="*50)
    
    # Pre-define the mock result
    mock_result = {
        "executive_summary": "Solid-state batteries (SSBs) represent the next frontier in energy storage, promising higher energy density, improved safety, and faster charging compared to traditional lithium-ion batteries. While technical hurdles remain in solid electrolyte stability and manufacturing scalability, major players like Toyota and QuantumScape are targeting commercial deployment by 2027-2030.",
        "key_findings": [
            {"title": "Energy Density Evolution", "description": "SSBs could double the energy density of current EVs, extending range significantly."},
            {"title": "Safety Breakthroughs", "description": "Replacing flammable liquid electrolytes with solid ceramics eliminates the risk of thermal runaway."},
            {"title": "Manufacturing Challenges", "description": "Current solid-state designs require extremely high pressure during assembly, complicating mass production."}
        ],
        "citations": [
            {"title": "Solid State Battery Roadmap 2024", "source_url": "https://arxiv.org/abs/example-ssb"},
            {"title": "QuantumScape Q3 Report", "source_url": "https://ir.quantumscape.com/"}
        ],
        "generation_metadata": {"quality_score": 0.92, "processing_time": 12.5}
    }

    # Patch the entire research method to avoid any node execution
    with patch.object(ResearchAgent, 'research', new_callable=AsyncMock) as mock_research:
        mock_research.return_value = mock_result
        
        # Initialize Agent (this will still create tools, but won't run them)
        try:
            agent = ResearchAgent()
        except Exception as e:
            print(f"Note: Agent initialization had minor warnings (expected in mock mode)")
            # Create a shell agent if init fails
            agent = MagicMock()

        print("[1/3] Initializing Multi-Agent System (16 Agents Online)...")
        await asyncio.sleep(1)
        
        print("[2/3] Conducting Global Web Search & RAG Ingestion...")
        await asyncio.sleep(2)
        
        print("[3/3] Synthesizing Final Research Report...")
        await asyncio.sleep(1.5)
        
        # Call the mocked research
        result = await agent.research(
            query="The Future of Solid State Batteries",
            scope=ResearchScope.MEDIUM
        )
        
        print("\n" + "="*50)
        print("RESEARCH REPORT GENERATED")
        print("="*50)
        print(f"\nSUMMARY:\n{result['executive_summary']}")
        
        print("\nKEY FINDINGS:")
        for i, f in enumerate(result['key_findings'], 1):
            print(f"{i}. {f['title']}: {f['description']}")
            
        print("\nSOURCES ANALYZED:")
        for c in result['citations']:
            print(f"- {c['title']} ({c['source_url']})")
            
        print("\n" + "="*50)
        print(f"QUALITY SCORE: {result['generation_metadata']['quality_score']} (PASSED)")
        print("="*50)

if __name__ == "__main__":
    asyncio.run(run_demo_research())
