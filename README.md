# Autonomous Research Agent

A multi-agent system that takes a research question, searches the web, reads the pages it finds, cross-checks what they say and writes a report with citations. Built with Python, Groq, ChromaDB, LangGraph and Streamlit as an Agentic AI course project at GIKI.

## How it works

The default engine runs these agents in order:

| Stage | Agent | What it does |
|---|---|---|
| 1 | Query expansion | Turns the question into several search queries |
| 2 | Search | Queries DuckDuckGo and arXiv (Google, Bing and SerpAPI if keys are set) |
| 3 | Content extraction | Fetches the pages in concurrent batches and extracts the text |
| 4 | Document analysis | Pulls insights and supporting quotes from each document |
| 5 | Cross-reference | Groups themes and finds facts that more than one source supports |
| 6 | Synthesis | Writes the report |
| 7 | Quality assurance | Scores depth, breadth and completeness |

Four more analysis agents then run on the results: fact checking, trends, competitive landscape and risks.

A second, smaller engine (`secured_graph.py`) is a LangGraph graph with a guardrail node, a researcher and an analyst. Its tools include a ChromaDB knowledge base. Select it with `RESEARCH_ENGINE=langgraph`.

## Run it

You need Python 3.11 or newer and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/MALIKABDULLAHAWAN/Autonomous-Research-Agent-System.git
cd Autonomous-Research-Agent-System
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then set GROQ_API_KEY
python launch_ultra_app.py
```

The interface is at http://localhost:8503 and the API at http://localhost:8000.

## Settings

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | none | Required |
| `GROQ_MODEL` | `openai/gpt-oss-20b` (LangGraph engine: `openai/gpt-oss-120b`) | Model to use |
| `RESEARCH_ENGINE` | multi-agent | `langgraph` selects the smaller graph |

The project was first built on Llama 3.1. Groq has since retired those model IDs, so it now defaults to its recommended replacements.

## Tests

```bash
pip install pytest pytest-asyncio
pytest tests/
```

## Limits

- The knowledge base uses hashed bag-of-words vectors, not a trained embedding model, so retrieval matches on shared words rather than meaning.
- The default multi-agent engine does not read the knowledge base.
- The input guardrail is a keyword list, so it can block harmless questions.

## More

- [Architecture](ARCHITECTURE.md)
- [Project report](PROJECT_REPORT.md)
- [Evaluation scripts](eval/README.md)

## Author

Malik Abdullah Awan
