# 🎓 Industrial AI Research Agent: Viva Preparation Guide (Labs 7-10)

This guide provides the technical breakdown, talking points, and demonstration instructions for the industrialization phase of the Autonomous Research Agent project.

---

## 🔍 Lab 7: Evaluation & Observability (The Diagnostic Lab)

### **Core Concept**
Moving from subjective "vibes" to objective metrics using **LLM-as-a-Judge** and **Trace Analysis**.

### **Key Components to Explain**
1.  **Gold Dataset (`test_dataset.json`)**: A curated set of 25+ "User Query" and "Ground Truth" pairs used as the benchmark.
2.  **RAGAS Metrics**:
    - **Faithfulness**: Is the answer derived *only* from the context? (No hallucinations).
    - **Answer Relevancy**: Does the answer actually address the user's question?
3.  **Observability (LangSmith)**: Using traces to identify which node is the slowest or where the logic fails.

### **How to Demonstrate**
1.  **Show the Dataset**: Open `eval/test_dataset.json` and explain the benchmark diversity.
2.  **Show the Report**: Open `eval/evaluation_report.md` to show quantitative proof of quality.

---

## 🌐 Lab 8: The API Layer (FastAPI & LangServe)

### **Core Concept**
Transforming a local script into a **Stateful Web Service** with real-time streaming.

### **Key Components to Explain**
1.  **FastAPI Contract**: Using `schema.py` to define Request/Response models.
2.  **Persistence**: Using `AsyncSqliteSaver` to ensure conversation history survives restarts.
3.  **Streaming (SSE)**: Implementing Server-Sent Events for a responsive, modern user experience.

---

## 🐳 Lab 9: Industrial Packaging (The Docker Lab)

### **Core Concept**
Creating **Immutable Infrastructure** to ensure the agent runs the same way on any machine with zero manual setup.

### **Key Talking Points (VIVA ESSENTIALS)**
1.  **Reproducible Image**:
    - **Base Image**: `python:3.11-slim`. We chose this to minimize image size and attack surface while providing necessary runtime libraries.
    - **Multi-stage Build**: We separate the build environment (compiling dependencies) from the runtime environment to keep the production image clean.
    - **Layer Ordering**: We install `requirements.txt` *before* copying the code to leverage Docker's layer caching for 10x faster rebuilds.
2.  **Secret-Free Image**:
    - **Zero Secrets at Build Time**: No API keys are baked into the image. We use `.dockerignore` to exclude `.env` files.
    - **Runtime Injection**: Secrets are injected via environment variables at startup (demonstrated in `docker-compose.yml`).
3.  **Orchestration & Discovery**:
    - **Docker Compose**: Orchestrates the Agent API, ChromaDB (Vector Store), and Monitoring (Prometheus/Grafana) as a single unit.
    - **Service Discovery**: Services communicate via a bridge network; the agent finds ChromaDB at `http://chromadb:8000`.
    - **Persistence**: Volumes ensure that research data survives a container restart.

---

## 🚀 Lab 10: Agentic CI/CD Pipelines (Automated Quality)

### **Core Concept**
The pipeline is the "last line of defense," blocking broken or hallucinating agents from reaching production.

### **Key Talking Points (VIVA ESSENTIALS)**
1.  **CI-Ready Evaluation**:
    - `run_eval.py` runs headlessly. It returns **Exit Code 0** (Success) or **Exit Code 1** (Failure).
    - It outputs `eval_results.json`, a machine-readable summary of performance.
2.  **Threshold Justification**:
    - **Faithfulness (0.8)**: We require 80% grounding. *10% lower* would risk hallucinations; *10% higher* might be too rigid for complex synthesis.
    - **Relevancy (0.8)**: Ensures the user gets what they asked for.
3.  **Breaking Change Demo**:
    - We demonstrate that if we increase thresholds or degrade the agent, the CI pipeline turns **RED** and blocks deployment.

---

## 🛠️ Summary of Key Viva Files
| File | Lab | Purpose |
| :--- | :--- | :--- |
| `Dockerfile` | 9 | The blueprint for containerization (Multi-stage). |
| `docker-compose.yml` | 9 | Multi-service orchestration and persistence. |
| `run_eval.py` | 10 | The automated auditor (Exit codes 0/1). |
| `eval_thresholds.json` | 10 | Versioned quality gate requirements. |
| `eval_results.json` | 10 | Machine-readable proof of quality. |

---

## 📸 Evidence in Project Report
Be ready to show these in **`PROJECT_REPORT.md`**:
1.  **Docker Dashboard**: Proving orchestration.
2.  **Pipeline Screenshot**: Proving the quality gate works.
3.  **Agent UI**: Showing real-time quality metrics.
