# System Architecture: Research Galaxy Pro

## 🛰 Industrial Agentic Workflow

The system utilizes a **Multi-Agent LangGraph Orchestration** to handle complex research tasks with embedded security and persistence.

```mermaid
graph TD
    %% Define Styles
    classDef security fill:#ff6400,stroke:#333,stroke-width:2px,color:#fff;
    classDef agent fill:#00d4ff,stroke:#333,stroke-width:1px;
    classDef tool fill:#dfd,stroke:#333,stroke-width:1px;
    classDef endnode fill:#ff4b4b,stroke:#333,stroke-width:1px;

    %% Nodes
    Input([User Query]) --> Guard[Guardrail Node]
    
    Guard -- "Violation" --> Block[Block & Log]
    Guard -- "Safe" --> Researcher[Researcher Agent]
    
    subgraph Iteration_Loop ["Research Reasoning Loop"]
        Researcher -- "Call Tools" --> Tools[Tool Node]
        Tools --> Researcher
    end

    Researcher -- "Grounding Complete" --> Analyst[Analyst Agent]
    
    Analyst --> Output([Final synthesized Report])
    Block --> End([End Session])
    Output --> End

    %% Assignments
    class Guard security;
    class Researcher,Analyst agent;
    class Tools tool;
    class Block,End endnode;
```

## 🏗 Component Breakdown

1.  **Guardrail Node (Security)**: The system entry point. It audits user input against forbidden topics and jailbreak patterns using regex and heuristic filters.
2.  **Researcher Agent (Data Gathering)**: A specialized persona that uses the **Web Search** and **Knowledge Base** tools to gather factual evidence. It maintains the "Research Depth" counter to ensure thoroughness.
3.  **Tool Node (Execution)**: A centralized hub that executes Python functions decorated with `@tool`, including multi-API web searching and RAG retrieval.
4.  **Analyst Agent (Synthesis)**: A strategic persona that transforms raw researcher findings into a cohesive, professional report with executive summaries and citations.
5.  **Persistence Layer (SQLite)**: Every step of the graph is checkpointed using `MemorySaver` (or `AsyncSqliteSaver` in production), allowing for full session recovery by `thread_id`.

## 📊 Observability Stack
- **Prometheus**: Real-time metric scraping of latency, throughput, and security events.
- **Grafana**: Dashboarding for visual telemetry.
- **Feedback Loop**: Integrated 👍/👎 logging for continuous model drift analysis.
