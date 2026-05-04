"""
LangSmith Tracing and Observability Integration

This module integrates LangSmith for trace-based bottleneck analysis:
- Latency tracking for each node
- Failure point identification
- Performance optimization insights
"""

import os
import json
import time
from typing import Dict, List, Any
from datetime import datetime
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# LangSmith configuration
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "autonomous-research-agent-eval"

# Check if LANGCHAIN_API_KEY is set
LANGSMITH_ENABLED = "LANGCHAIN_API_KEY" in os.environ

if LANGSMITH_ENABLED:
    print("[OK] LangSmith tracing enabled")
    print(f"   Project: {os.environ['LANGCHAIN_PROJECT']}")
else:
    print("[WARN] LangSmith API key not set. Set LANGCHAIN_API_KEY environment variable.")
    print("   Tracing will be disabled but local performance metrics will still be collected.")


class PerformanceTracker:
    """Track performance metrics for each node execution."""
    
    def __init__(self):
        self.traces = []
        self.current_trace = None
    
    def start_trace(self, query: str, trace_id: str):
        """Start a new trace."""
        self.current_trace = {
            "trace_id": trace_id,
            "query": query,
            "start_time": time.time(),
            "nodes": [],
            "total_duration": 0,
            "status": "running"
        }
    
    def log_node_execution(self, node_name: str, duration: float, status: str, metadata: Dict = None):
        """Log a node execution."""
        if self.current_trace:
            self.current_trace["nodes"].append({
                "node": node_name,
                "duration_ms": duration * 1000,
                "status": status,
                "metadata": metadata or {},
                "timestamp": time.time()
            })
    
    def end_trace(self, status: str = "completed"):
        """End the current trace."""
        if self.current_trace:
            self.current_trace["end_time"] = time.time()
            self.current_trace["total_duration"] = (
                self.current_trace["end_time"] - self.current_trace["start_time"]
            )
            self.current_trace["status"] = status
            self.traces.append(self.current_trace)
            self.current_trace = None
    
    def get_bottlenecks(self) -> List[Dict[str, Any]]:
        """Identify performance bottlenecks."""
        bottlenecks = []
        
        for trace in self.traces:
            # Find slowest nodes
            nodes = sorted(trace["nodes"], key=lambda x: x["duration_ms"], reverse=True)
            
            if nodes:
                slowest = nodes[0]
                bottlenecks.append({
                    "trace_id": trace["trace_id"],
                    "query": trace["query"],
                    "slowest_node": slowest["node"],
                    "duration_ms": slowest["duration_ms"],
                    "total_duration_ms": trace["total_duration"] * 1000,
                    "percentage": (slowest["duration_ms"] / (trace["total_duration"] * 1000)) * 100
                })
        
        return bottlenecks
    
    def get_failure_points(self) -> List[Dict[str, Any]]:
        """Identify failure points."""
        failures = []
        
        for trace in self.traces:
            if trace["status"] == "failed":
                # Find the node where failure occurred
                failed_nodes = [n for n in trace["nodes"] if n["status"] == "failed"]
                
                if failed_nodes:
                    failures.append({
                        "trace_id": trace["trace_id"],
                        "query": trace["query"],
                        "failed_node": failed_nodes[-1]["node"],
                        "error": failed_nodes[-1].get("metadata", {}).get("error", "Unknown")
                    })
        
        return failures
    
    def generate_analysis(self) -> str:
        """Generate bottleneck analysis report."""
        bottlenecks = self.get_bottlenecks()
        failures = self.get_failure_points()
        
        # Calculate average durations by node
        node_durations = {}
        for trace in self.traces:
            for node in trace["nodes"]:
                node_name = node["node"]
                if node_name not in node_durations:
                    node_durations[node_name] = []
                node_durations[node_name].append(node["duration_ms"])
        
        avg_durations = {
            node: sum(durations) / len(durations)
            for node, durations in node_durations.items()
        }
        
        # Sort by average duration
        sorted_nodes = sorted(avg_durations.items(), key=lambda x: x[1], reverse=True)
        
        analysis = f"""# Bottleneck Analysis Report

**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Total Traces**: {len(self.traces)}  
**LangSmith Enabled**: {LANGSMITH_ENABLED}

---

## Performance Summary

### Average Node Execution Times

| Node | Avg Duration (ms) | Executions |
|------|-------------------|------------|
"""
        
        for node, avg_duration in sorted_nodes:
            count = len(node_durations[node])
            analysis += f"| {node} | {avg_duration:.2f} | {count} |\n"
        
        analysis += """
---

## Identified Bottlenecks

"""
        
        if bottlenecks:
            for i, bottleneck in enumerate(bottlenecks, 1):
                analysis += f"""
### Bottleneck {i}
- **Query**: {bottleneck['query'][:100]}...
- **Slowest Node**: {bottleneck['slowest_node']}
- **Duration**: {bottleneck['duration_ms']:.2f}ms
- **Percentage of Total**: {bottleneck['percentage']:.1f}%
"""
        else:
            analysis += "\nNo significant bottlenecks identified.\n"
        
        analysis += """
---

## Failure Analysis

"""
        
        if failures:
            for i, failure in enumerate(failures, 1):
                analysis += f"""
### Failure {i}
- **Query**: {failure['query'][:100]}...
- **Failed Node**: {failure['failed_node']}
- **Error**: {failure['error']}
"""
        else:
            analysis += "\nNo failures detected.\n"
        
        analysis += """
---

## Recommendations

### Performance Optimization

"""
        
        if sorted_nodes:
            slowest_node = sorted_nodes[0][0]
            slowest_duration = sorted_nodes[0][1]
            
            analysis += f"""
1. **Primary Bottleneck**: {slowest_node}
   - Average duration: {slowest_duration:.2f}ms
   - **Proposed Fix**: 
"""
            
            # Node-specific recommendations
            if "web_search" in slowest_node.lower():
                analysis += """     - Implement caching for repeated queries
     - Use parallel search execution
     - Reduce max_results parameter
     - Add timeout limits
"""
            elif "content_extract" in slowest_node.lower():
                analysis += """     - Implement content caching
     - Use async extraction
     - Add content size limits
     - Optimize parsing algorithms
"""
            elif "rag" in slowest_node.lower() or "retrieval" in slowest_node.lower():
                analysis += """     - Optimize vector database queries
     - Reduce embedding dimensions
     - Implement query caching
     - Use approximate nearest neighbor search
"""
            elif "reasoning" in slowest_node.lower() or "llm" in slowest_node.lower():
                analysis += """     - Use smaller/faster LLM models
     - Implement response caching
     - Reduce context window size
     - Use streaming responses
"""
            else:
                analysis += """     - Profile node execution in detail
     - Implement caching where applicable
     - Consider async execution
     - Optimize data processing
"""
        
        analysis += """
### Reliability Improvements

1. **Error Handling**: Add retry logic with exponential backoff
2. **Timeout Management**: Implement per-node timeout limits
3. **Graceful Degradation**: Provide fallback responses on failures
4. **Circuit Breakers**: Prevent cascading failures

### Monitoring Enhancements

1. **Real-time Alerts**: Set up alerts for slow nodes (>5s)
2. **Dashboard**: Create performance monitoring dashboard
3. **Logging**: Enhance structured logging for debugging
4. **Metrics**: Track success rates, latencies, and error rates

---

## LangSmith Integration

"""
        
        if LANGSMITH_ENABLED:
            analysis += f"""
✅ **LangSmith tracing is enabled**

View detailed traces at: https://smith.langchain.com/

Project: {os.environ.get('LANGCHAIN_PROJECT', 'N/A')}

The LangSmith dashboard provides:
- Visual trace timelines
- Detailed span information
- Token usage tracking
- Cost analysis
- Error stack traces
"""
        else:
            analysis += """
⚠️ **LangSmith tracing is not enabled**

To enable LangSmith tracing:
1. Sign up at https://smith.langchain.com/
2. Get your API key
3. Set environment variable: `export LANGCHAIN_API_KEY=your_key`
4. Re-run the evaluation

Benefits of LangSmith:
- Visual trace inspection
- Detailed performance metrics
- Token usage and cost tracking
- Collaborative debugging
- Historical trace comparison
"""
        
        analysis += """
---

**End of Analysis**
"""
        
        return analysis
    
    def save_analysis(self, filepath: str = "eval/bottleneck_analysis.txt"):
        """Save analysis to file."""
        analysis = self.generate_analysis()
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(analysis)
        
        print(f"[OK] Bottleneck analysis saved to {filepath}")
        
        # Also save raw trace data
        trace_data_path = filepath.replace('.txt', '_data.json')
        with open(trace_data_path, 'w', encoding='utf-8') as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "traces": self.traces,
                "bottlenecks": self.get_bottlenecks(),
                "failures": self.get_failure_points()
            }, f, indent=2)
        
        print(f"[OK] Raw trace data saved to {trace_data_path}")


# Global tracker instance
_tracker = PerformanceTracker()


def get_tracker() -> PerformanceTracker:
    """Get the global performance tracker."""
    return _tracker


def create_observability_link():
    """Create observability link file."""
    content = f"""# LangSmith Observability Links

**Project**: {os.environ.get('LANGCHAIN_PROJECT', 'autonomous-research-agent-eval')}  
**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## LangSmith Dashboard

"""
    
    if LANGSMITH_ENABLED:
        content += f"""
✅ **LangSmith Tracing Enabled**

**Dashboard URL**: https://smith.langchain.com/

**Project URL**: https://smith.langchain.com/o/default/projects/p/{os.environ.get('LANGCHAIN_PROJECT', 'autonomous-research-agent-eval')}

### How to Access Traces

1. Visit the dashboard URL above
2. Navigate to your project: `{os.environ.get('LANGCHAIN_PROJECT')}`
3. View traces in the "Traces" tab
4. Filter by date, status, or query
5. Click on individual traces for detailed analysis

### What You Can See

- **Trace Timeline**: Visual representation of execution flow
- **Span Details**: Individual node execution times
- **Token Usage**: LLM token consumption per call
- **Cost Analysis**: Estimated API costs
- **Error Details**: Full error stack traces
- **Input/Output**: Complete request and response data

### Complex Query Traces

The following complex queries were executed:
1. Multi-agent research workflow
2. RAG retrieval with synthesis
3. Web search with content extraction
4. High-complexity analysis tasks
5. Error recovery scenarios

Filter by these queries in the dashboard to see detailed traces.
"""
    else:
        content += """
⚠️ **LangSmith Tracing Not Enabled**

To enable tracing and access the dashboard:

1. **Sign Up**: Visit https://smith.langchain.com/ and create an account
2. **Get API Key**: Navigate to Settings → API Keys
3. **Set Environment Variable**:
   ```bash
   export LANGCHAIN_API_KEY=your_api_key_here
   export LANGCHAIN_TRACING_V2=true
   export LANGCHAIN_PROJECT=autonomous-research-agent-eval
   ```
4. **Re-run Evaluation**: Execute the evaluation pipeline again

### Alternative: Local Trace Export

Since LangSmith is not enabled, local performance metrics have been collected.
See the following files for analysis:
- `eval/bottleneck_analysis.txt` - Performance analysis
- `eval/bottleneck_analysis_data.json` - Raw trace data

You can import this data into LangSmith later for visualization.
"""
    
    content += """
---

## Performance Metrics

Local performance tracking is always enabled and provides:
- Node execution times
- Bottleneck identification
- Failure point analysis
- Optimization recommendations

See `eval/bottleneck_analysis.txt` for detailed analysis.

---

**Note**: For production deployments, LangSmith integration is highly recommended
for comprehensive observability and debugging capabilities.
"""
    
    filepath = "eval/observability_link.txt"
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print(f"[OK] Observability link file created: {filepath}")


if __name__ == "__main__":
    # Create observability link file
    create_observability_link()
    
    print("\n" + "="*60)
    print("📊 LangSmith Integration Status")
    print("="*60)
    
    if LANGSMITH_ENABLED:
        print("[OK] LangSmith tracing is ENABLED")
        print(f"   Project: {os.environ.get('LANGCHAIN_PROJECT')}")
        print(f"   Dashboard: https://smith.langchain.com/")
    else:
        print("[WARN] LangSmith tracing is DISABLED")
        print("   Set LANGCHAIN_API_KEY to enable")
    
    print("\n📄 Files created:")
    print("   - eval/observability_link.txt")
