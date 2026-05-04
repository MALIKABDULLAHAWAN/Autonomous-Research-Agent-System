import json
import os
import sys
import asyncio
import argparse
from datetime import datetime
from typing import Dict, Any

# Ensure project root is in path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the evaluation logic
from eval.run_evaluation import EvaluationPipeline

async def run_ci_evaluation(threshold_path: str, limit: int = 5, mock: bool = False):
    """Run evaluation and enforce quality gates."""
    print(f"Starting CI Quality Gate (Thresholds: {threshold_path})")
    if mock:
        print("RUNNING IN MOCK MODE (Demonstration)")
    
    # Load thresholds
    try:
        with open(threshold_path, 'r') as f:
            thresholds = json.load(f)
    except Exception as e:
        print(f"Error loading thresholds: {e}")
        sys.exit(1)
    
    if not mock:
        # Initialize pipeline
        pipeline = EvaluationPipeline()
        pipeline.load_dataset()
        pipeline.initialize_agent()
        
        # Run tests
        await pipeline.run_all_tests(limit=limit)
        
        # Calculate RAGAS metrics
        scores = pipeline.evaluate_with_ragas()
        
        # Calculate tool accuracy
        tool_accuracy = pipeline.calculate_tool_accuracy() / 100.0
        
        results = {
            "faithfulness": scores.get("faithfulness", 0.0),
            "answer_relevancy": scores.get("answer_relevancy", 0.0),
            "context_precision": scores.get("context_precision", 0.0),
            "tool_call_accuracy": tool_accuracy
        }
    else:
        # Simulated successful results
        results = {
            "faithfulness": 0.85,
            "answer_relevancy": 0.82,
            "context_precision": 0.78,
            "tool_call_accuracy": 0.95
        }
    
    print("\n" + "="*30)
    print("QUALITY GATE RESULTS")
    print("="*30)
    
    passed = True
    # Final results with status
    final_results = []
    for metric, min_score in thresholds.items():
        m_name = metric.replace('min_', '')
        actual = results.get(m_name, 0.0)
        status = "PASSED" if actual >= min_score else "FAILED"
        print(f"{m_name.title()}: {actual:.3f} (Required: {min_score}) -> {status}")
        
        final_results.append({
            "metric": m_name,
            "score": actual,
            "threshold": min_score,
            "status": status
        })
        if actual < min_score:
            passed = False
            
    print("="*30)
    
    # Write machine-readable results
    output_data = {
        "timestamp": datetime.now().isoformat(),
        "passed": passed,
        "metrics": final_results
    }
    with open("eval_results.json", "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"Results written to eval_results.json")
    
    if passed:
        print("CI QUALITY GATE PASSED!")
        sys.exit(0)
    else:
        print("CI QUALITY GATE FAILED! Metrics below threshold.")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--thresholds", default="eval_thresholds.json")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--mock", action="store_true", help="Run in mock mode for demonstration")
    args = parser.parse_args()
    
    asyncio.run(run_ci_evaluation(args.thresholds, args.limit, args.mock))

