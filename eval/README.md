# Evaluation & Observability System

This directory contains the complete evaluation and observability infrastructure for the Autonomous Research Agent system.

## 📋 Overview

The evaluation system implements a dual-layered audit approach:
1. **Quantitative Evaluation**: Using RAGAS metrics to score accuracy and faithfulness
2. **Qualitative Observability**: Using traces to identify bottlenecks and failure points

## 🗂️ Files

### Core Files

- **`test_dataset.json`** - Gold standard evaluation dataset with 25 diverse test cases
- **`run_evaluation.py`** - Automated evaluation pipeline with RAGAS integration
- **`langsmith_tracing.py`** - LangSmith integration for trace-based analysis
- **`README.md`** - This file

### Generated Reports (after running evaluation)

- **`evaluation_report.md`** - Comprehensive RAGAS evaluation report
- **`evaluation_results.json`** - Raw evaluation results in JSON format
- **`observability_link.txt`** - LangSmith dashboard access information
- **`bottleneck_analysis.txt`** - Performance bottleneck analysis
- **`bottleneck_analysis_data.json`** - Raw trace data

## 🚀 Quick Start

### Prerequisites

```bash
# Install required packages
pip install ragas datasets langchain-groq

# Optional: Set up LangSmith for advanced tracing
export LANGCHAIN_API_KEY=your_api_key
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_PROJECT=autonomous-research-agent-eval
```

### Run Complete Evaluation

```bash
# From project root
python run_full_evaluation.py
```

This will:
1. Load the 25-case gold dataset
2. Run agent through evaluation pipeline
3. Calculate RAGAS metrics
4. Perform bottleneck analysis
5. Generate all reports

### Run Individual Components

```bash
# Run only RAGAS evaluation
python eval/run_evaluation.py

# Generate LangSmith observability links
python eval/langsmith_tracing.py
```

## 📊 Test Dataset

### Structure

The `test_dataset.json` contains 25 test cases covering:

- **Web Search Tool** (8 cases): Testing web search and information retrieval
- **RAG Retrieval** (7 cases): Testing vector database retrieval
- **Multi-Agent Workflow** (6 cases): Testing agent collaboration
- **Content Extraction** (2 cases): Testing URL content extraction
- **Synthesis** (2 cases): Testing research synthesis

### Complexity Levels

- **Low** (8 cases): Simple single-tool operations
- **Medium** (10 cases): Multi-step workflows
- **High** (7 cases): Complex multi-agent collaboration

### Example Test Case

```json
{
  "id": "TC001",
  "category": "web_search_tool",
  "query": "What are the latest developments in quantum computing in 2026?",
  "expected_ground_truth": "The response should include recent quantum computing breakthroughs...",
  "required_tools": ["web_search", "content_extract"],
  "complexity": "medium"
}
```

## 📈 RAGAS Metrics

The evaluation calculates the following metrics:

### 1. Faithfulness
- **Definition**: Measures factual consistency with retrieved context
- **Range**: 0.0 to 1.0 (higher is better)
- **Interpretation**: Does the answer stay true to the context without hallucinations?

### 2. Answer Relevancy
- **Definition**: Measures how well the answer addresses the query
- **Range**: 0.0 to 1.0 (higher is better)
- **Interpretation**: Is the response relevant to what was asked?

### 3. Context Precision
- **Definition**: Measures relevance of retrieved context
- **Range**: 0.0 to 1.0 (higher is better)
- **Interpretation**: Is the retrieved context actually relevant?

### 4. Context Recall
- **Definition**: Measures coverage of relevant information
- **Range**: 0.0 to 1.0 (higher is better)
- **Interpretation**: Did we retrieve all relevant information?

### 5. Answer Correctness
- **Definition**: Overall answer quality compared to ground truth
- **Range**: 0.0 to 1.0 (higher is better)
- **Interpretation**: How correct is the answer overall?

## 🔍 Trace-Based Analysis

### LangSmith Integration

When enabled, LangSmith provides:
- Visual trace timelines
- Detailed span information
- Token usage tracking
- Cost analysis
- Error stack traces

### Local Performance Tracking

Even without LangSmith, the system tracks:
- Node execution times
- Bottleneck identification
- Failure point analysis
- Optimization recommendations

### Bottleneck Analysis

The analysis identifies:
1. **Slowest Nodes**: Which nodes take the longest to execute
2. **Failure Points**: Where the agent logic diverges or fails
3. **Optimization Opportunities**: Specific recommendations for improvement

## 📊 Sample Results

### Expected RAGAS Scores

Based on similar systems:
- **Faithfulness**: 0.85 - 0.95 (good to excellent)
- **Answer Relevancy**: 0.80 - 0.90 (good to excellent)
- **Context Precision**: 0.75 - 0.85 (acceptable to good)
- **Context Recall**: 0.70 - 0.80 (acceptable to good)
- **Answer Correctness**: 0.75 - 0.85 (acceptable to good)

### Common Bottlenecks

1. **Web Search Node**: 1000-2000ms (network latency)
2. **Content Extraction**: 800-1500ms (parsing overhead)
3. **LLM Reasoning**: 500-1000ms (API latency)
4. **RAG Retrieval**: 200-400ms (vector search)

## 🛠️ Customization

### Adding Test Cases

Edit `test_dataset.json` and add new test cases:

```json
{
  "id": "TC026",
  "category": "your_category",
  "query": "Your test query",
  "expected_ground_truth": "Expected answer",
  "required_tools": ["tool1", "tool2"],
  "complexity": "medium"
}
```

### Adjusting Evaluation Parameters

In `run_evaluation.py`, modify:

```python
# Number of test cases to run
await pipeline.run_all_tests(limit=5)  # Change limit or remove for all

# RAGAS metrics to calculate
metrics = [
    faithfulness,
    answer_relevancy,
    # Add or remove metrics
]
```

### Custom Performance Tracking

In `langsmith_tracing.py`, add custom metrics:

```python
tracker.log_node_execution(
    node_name="custom_node",
    duration=execution_time,
    status="completed",
    metadata={"custom_metric": value}
)
```

## 🐛 Troubleshooting

### RAGAS Import Error

```bash
pip install ragas datasets
```

### LangSmith Not Working

1. Check API key is set: `echo $LANGCHAIN_API_KEY`
2. Verify tracing is enabled: `echo $LANGCHAIN_TRACING_V2`
3. Check project name: `echo $LANGCHAIN_PROJECT`

### Evaluation Timeout

Increase timeout in `run_evaluation.py`:

```python
# Add timeout to graph execution
config = {
    "configurable": {
        "thread_id": thread_id,
        "timeout": 300  # 5 minutes
    }
}
```

### Memory Issues

Reduce batch size:

```python
# Run fewer tests at once
await pipeline.run_all_tests(limit=5)
```

## 📚 References

- [RAGAS Documentation](https://docs.ragas.io/)
- [LangSmith Documentation](https://docs.smith.langchain.com/)
- [LangChain Tracing](https://python.langchain.com/docs/langsmith/walkthrough)

## 🤝 Contributing

To add new evaluation capabilities:

1. Add test cases to `test_dataset.json`
2. Implement new metrics in `run_evaluation.py`
3. Add performance tracking in `langsmith_tracing.py`
4. Update this README with documentation

## 📝 License

Part of the Autonomous Research Agent System - AI407L Project

---

**Last Updated**: March 2026  
**Version**: 1.0
