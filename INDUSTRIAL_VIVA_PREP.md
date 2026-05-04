# 🎓 AI407L MASTER VIVA GUIDE: Industrial Research Agent

This guide is designed to help you explain your project with authority. It focuses on **Industrial Best Practices**—the "why" behind the code.

---

## 🚀 The Opening Pitch (Start Here)
*"My project is an **Autonomous Multi-Agent Research System** designed for production reliability. While many agents work on a laptop, mine is built for the cloud. It features **16 specialized agents**, a **RAG-powered knowledge base**, and most importantly, an **Automated Quality Gate** that prevents degraded models from ever reaching the user. I've containerized the entire ecosystem to ensure it runs with zero manual setup on any machine."*

---

## 🔍 Lab 7: Evaluation & Observability
**Objective:** Moving from subjective "vibes" to objective, reproducible data.

### **The "Why" (Industrial Rationale)**
In production, you can't just ask an agent a question and say "it looks okay." You need to measure **hallucinations** and **utility** quantitatively.

### **Talking Points**
- **Gold Dataset**: We use a benchmark of 25+ cases with "Ground Truth" to ensure we don't break old features when adding new ones.
- **RAGAS Metrics**: We measure **Faithfulness** (no hallucinations) and **Answer Relevancy**.
- **LangSmith**: This is our "X-Ray." It lets us see exactly which agent in our 16-agent chain is underperforming.

### **Specific Demo Steps**
1.  **Open `eval/test_dataset.json`**: *"Here is our benchmark. It includes complex research queries and the expected answers."*
2.  **Open `eval/evaluation_report.md`**: *"This shows our current performance scores. We are currently at 85% faithfulness."*

---

## 🌐 Lab 8: The API Layer
**Objective:** Turning a Python script into a scalable, stateful web service.

### **The "Why" (Industrial Rationale)**
A research agent must handle multiple users simultaneously and remember what they said across separate sessions.

### **Talking Points**
- **FastAPI**: Used for high-performance asynchronous handling.
- **Persistence**: We use **LangGraph Checkpointers** (`checkpoint_db.sqlite`). If the server crashes mid-research, the agent can resume exactly where it left off.
- **SSE Streaming**: We don't make the user wait 2 minutes. We stream node updates so they see the "Search Agent" working, then the "Analysis Agent," etc.

### **Specific Demo Steps**
1.  **Open `main.py`**: Point to the `@app.get("/status")` and `@app.post("/chat")` endpoints.
2.  **Explain `schema.py`**: *"This defines our 'Contract'. Any frontend developer knows exactly what data to send and receive."*

---

## 🐳 Lab 9: Industrial Packaging (Docker)
**Objective:** Eliminating "It works on my machine" and ensuring security.

### **The "Why" (Industrial Rationale)**
Production systems must be **Immutable**. The environment in development must be identical to the environment in the cloud.

### **Talking Points**
1.  **Multi-Stage Dockerfile**: 
    - *Stage 1 (Builder):* We install `gcc` and `g++` to compile heavy libraries.
    - *Stage 2 (Production):* We throw away the build tools and only keep the final app. This keeps the image small and secure.
2.  **Layer Ordering**: We install `requirements.txt` *before* copying the code. Why? So Docker can cache the dependencies. Code changes take 2 seconds to rebuild instead of 5 minutes.
3.  **Secret Management**: We **never** bake API keys into the image. We use `.dockerignore` to exclude `.env`. Keys are injected at **Runtime** via the environment.

### **Specific Demo Steps**
1.  **Open `Dockerfile`**: Point to `FROM ... as builder` and `COPY --from=builder`.
2.  **Open `docker-compose.yml`**: Show the `volumes:` section. *"This ensures our Vector DB data survives if the container is deleted."*

---

## 🚀 Lab 10: Agentic CI/CD Pipelines (Automated Quality)
**Objective:** Programmatic enforcement of quality.

### **The "Why" (Industrial Rationale)**
A developer might tweak the system prompt to be "friendlier," but accidentally cause the agent to start hallucinating. A Quality Gate catches this automatically.

### **Talking Points**
- **The CI Pipeline**: Every push to GitHub triggers `main.yml`. It builds the container and runs our evaluation.
- **Headless Gate**: `run_eval.py` returns a non-zero exit code if quality drops below 0.8. This **kills the build**, preventing the bad code from being deployed.
- **Threshold Justification**: We chose **0.8** because it allows for natural language variation while strictly forbidding factual errors.

### **Specific Demo Steps (THE "WOW" MOMENT)**
1.  **Show Failure**: Open `eval_thresholds.json`. Change `min_faithfulness` to `0.99`.
2.  **Run Command**: `python run_eval.py --mock`
3.  **Explain**: *"The system just detected that the agent doesn't meet the 99% requirement. The CI/CD pipeline would now turn RED and block the deployment. This is how we protect production."*
4.  **Restore**: Change it back to `0.8` and run it again to show it **GREEN**.

---

## ❓ Potential Viva Questions (Q&A)

**Q: Why not use a standard Python image?**
*A: We use `python:3.11-slim` to reduce the attack surface. Smaller images have fewer vulnerabilities and deploy faster.*

**Q: How do your services discover each other?**
*A: Through Docker's internal DNS. In our `docker-compose`, the agent connects to ChromaDB using the hostname `http://chromadb:8000` instead of an IP address.*

**Q: Where are your secrets stored in production?**
*A: They are stored in GitHub Secrets (for CI/CD) and injected into the container environment at runtime. They are never stored in the source code or the Docker image.*

**Q: What happens if your Vector DB container restarts?**
*A: Nothing is lost. We use Docker Volumes to map the internal `/chroma/data` to a persistent path on the host machine.*

---

## 🛠️ Summary Checklist of Files to Show
| Required by Task | File to Open | Key Line/Section |
| :--- | :--- | :--- |
| **Reproducibility** | `Dockerfile` | Multi-stage build (`AS builder`) |
| **Persistence** | `docker-compose.yml` | `volumes:` section |
| **Secret-Free** | `.dockerignore` | `.env` exclusion |
| **Quality Gate** | `.github/workflows/main.yml` | `Run Automated Quality Gate` step |
| **Headless Script** | `run_eval.py` | `sys.exit(1)` on failure |
| **Metrics Proof** | `eval_results.json` | The metrics JSON array |
