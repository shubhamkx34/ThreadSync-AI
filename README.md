# ThreadSync AI

**A stateful, multi-LLM Agentic AI platform built with LangGraph, LangChain, FastAPI, Corrective RAG (PGVector on NeonDB), MCP web search, Human-in-the-Loop guardrails, voice input, and LangSmith evaluations—containerized with Docker and deployed on AWS EC2 and Render via GitHub Actions CI/CD.**

**Live Demo:** [threadsync-ai.onrender.com](https://threadsync-ai.onrender.com/)

ThreadSync AI combines persistent multi-thread chat, dynamic mid-conversation model switching (Groq, Google Gemini, and Nvidia via OpenRouter), self-correcting PDF retrieval (CRAG), external API tools, browser-native speech-to-text, checkpointed human approval for simulated stock orders, and an automated LangSmith benchmark suite inside a decoupled FastAPI and Vanilla JavaScript application.


## Table of Contents

- [Core Capabilities](#core-capabilities)
- [Architecture & Execution Flow](#architecture--execution-flow)
- [Evaluation Benchmarks (LangSmith)](#evaluation-benchmarks-langsmith)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Local Setup](#local-setup)
- [Environment Variables](#environment-variables)
- [Running Agent Evaluations](#running-agent-evaluations)
- [Docker & CI/CD Deployment](#docker--cicd-deployment)
- [Using the Application](#using-the-application)



## Core Capabilities

### 1. Corrective RAG (CRAG) with NeonDB PGVector
Uploaded PDFs are loaded via `PyPDFLoader`, split with `RecursiveCharacterTextSplitter` (`chunk_size=1200`, `chunk_overlap=100`), embedded via OpenRouter (`nvidia/nemotron-3.5-embed-8b:free`), and stored in NeonDB PostgreSQL (`PGVector` with `use_jsonb=True` under the `threadsync_pdfVector` collection, initialized once at startup with `pool_pre_ping=True` and `pool_recycle=240`). Calling `rag_tool` executes the CRAG subgraph:

1. **Retrieve (`k=3`):** Fetches the top 3 matching chunks from `PGVector` using the startup-initialized retriever.
2. **Batched LLM Chunk Grader:** Scores all retrieved chunks in a single structured LLM call (`openai/gpt-oss-20b`) from `0.0` to `1.0` against the query (`UPPER_TH = 0.7`, `LOWER_TH = 0.3`).
3. **Conditional Routing:**
   - **CORRECT (`> 0.7`):** Skips extra LLM refinement and passes verified internal PDF chunks directly to `chat_node`.
   - **AMBIGUOUS (`0.3 – 0.7`):** Combines weakly relevant PDF chunks with Tavily web search results (`max_results=3`).
   - **INCORRECT (`< 0.3`):** Discards PDF chunks and relies exclusively on Tavily web search results (`max_results=3`).
4. **Single-Call Knowledge Refinement:** For `AMBIGUOUS` and `INCORRECT` verdicts, refines the combined context in a single LLM call (`openai/gpt-oss-20b`) to extract only relevant facts and URLs before returning to `chat_node`.

### 2. Dynamic Multi-Model Orchestration & Persistence
Users select models directly from the composer dropdown, passed via LangGraph `RunnableConfig` into `chat_node` to initialize `ChatGroq` (`temperature=0`, `reasoning_effort="low"`), `ChatGoogleGenerativeAI`, or `ChatOpenAI` (OpenRouter) with tools bound on the fly and a 1,500-token output cap. A universal message sanitization loop strips provider-specific metadata so models can be switched mid-thread without schema errors, while `trim_messages` enforces a 2,000-token history window. Conversation state persists across sessions in NeonDB PostgreSQL via `langgraph-checkpoint-postgres` (`PostgresSaver` + `psycopg_pool` with `check_connection` and `max_idle=240`).

### 3. Equipped Tools & MCP Integration

| Tool | Purpose | Integration |
|---|---|---|
| `rag_tool` | Self-correcting PDF retrieval with automatic web fallback | Corrective RAG (LangGraph + NeonDB `PGVector` + Tavily) |
| `search_tool` | Real-time web search and current events | Tavily via remote MCP server |
| `get_stock_price` | Live stock quotes and market metrics | Alpha Vantage |
| `get_weather_data` | Current global weather conditions | Weatherstack |
| `purchase_stock` | Simulated stock trade protected by an approval gate | LangGraph Human-in-the-Loop (`interrupt()`) |

### 4. Human-in-the-Loop (HITL) Safety Guardrail
`purchase_stock` invokes LangGraph `interrupt()` to pause graph execution at a PostgreSQL checkpoint. The frontend renders an **Action Required** card with **Approve (Yes)** and **Decline (No)** controls, posting the decision to `/chat/resume` to resume execution via `Command(resume=...)`.

> **Safety Note:** The stock-purchase tool is a simulation of HITL guardrails and does not execute real financial trades.

### 5. Decoupled FastAPI + Vanilla JS UI & Voice Input
- Real-time token streaming and inline tool-activity chips via Server-Sent Events (`/chat/stream`).
- Thread creation, switching, and deletion (`/threads`, `/threads/{thread_id}`, `/history/{thread_id}`).
- Browser-native **Speech-to-Text** voice dictation powered by the Web Speech API.
- Interactive **Architecture & Pipeline** modal displaying the runtime stack and CRAG flow.




## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | HTML5, CSS3, Vanilla JavaScript (SSE Streaming, Web Speech API) |
| Backend API | FastAPI, Uvicorn, Jinja2Templates |
| Agent Orchestration | LangGraph, LangChain, LangChain Core |
| Chat Models (Multi-LLM) | Groq (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`), Google Gemini (`gemini-4-hydrogen`, `gemini-3.5-flash-lite`), OpenRouter/Nvidia (`nvidia/nemotron-3-ultra-550b-a55b:free`, `nvidia/nemotron-3.5-lightning:free`) |
| Embeddings | OpenRouter (`nvidia/nemotron-3.5-embed-8b:free`) |
| CRAG & Vector Store | LangGraph CRAG Subgraph, NeonDB PostgreSQL (`PGVector`, `langchain-postgres`), PyPDF, `RecursiveCharacterTextSplitter` |
| State Checkpointing | NeonDB PostgreSQL, `langgraph-checkpoint-postgres`, `psycopg_pool` |
| Tools & Protocols | Tavily (Remote MCP Server & CRAG fallback), Alpha Vantage, Weatherstack |
| Observability & Evals | LangSmith (Tracing, Datasets, Custom Code Evaluators, LLM-as-a-Judge) |
| DevOps & Deployment | Docker, GitHub Actions (CI/CD), AWS EC2, Render |



## Architecture & Execution Flow

### Agent Graph Runtime

```text
                            User (Text / Voice / PDF)
                                        |
                                        v
                           Custom HTML/CSS/JS Frontend
                              (Frontend/index.html)
                                        |
                            FastAPI Backend (main.py:8000)
                                        |
                                        v
                              LangGraph StateGraph
                    (NeonDB PostgreSQL PostgresSaver checkpointer)
                                        |
                                        v
                                    chat_node
              (Dynamic Routing: Groq / Google Gemini / Nvidia OpenRouter)
                                        |
                         Does the response request a tool?
                                /               \
                              No                 Yes
                              |                   |
                              v                   v
                             END               ToolNode
                                                  |
                 +--------------------------------+--------------------------------+
                 |                                |                                |
                 v                                v                                v
         Tavily MCP /                   CRAG Subgraph (rag_tool)            Stock Purchase
       Stock / Weather              [PGVector Retrieve (k=3)                   Interrupt
                 |                  -> Batched LLM Relevance Grader           (HITL Gate)
                 |                  -> Conditional Tavily Web Fallback             |
                 |                  -> Single-Call Context Refinement]      Human Decision
                 |                                |                          (/chat/resume)
                 +--------------------------------+                                |
                                                  +---------------<----------------+
                                                  |
                                                  v
                                  Tool result returned to chat_node
                                                  |
                                                  v
                                        SSE Stream to Web UI
```



## Evaluation Benchmarks (LangSmith)

ThreadSync AI includes an offline 12-case, 5-dimension evaluation suite (`eval_dataset.py` and `run_eval.py`) compiled with an in-memory `MemorySaver` checkpointer so evaluation runs do not modify production PostgreSQL threads.

**Experiment Results (`openai/gpt-oss-120b` — 12/12 runs, 9.70s P50 latency, 28,537 total tokens, \$0.0083 total cost):**

| Metric | Evaluator Type | Score | What It Measures |
|---|---|---|---|
| `final_answer_correctness` | LLM-as-a-Judge | **0.88 (87.7%)** | Grounded accuracy and completeness against tool outputs and reference expectations |
| `tool_selection` | Code Evaluator | **1.00 (100%)** | Exact tool selection across single-tool, multi-tool, and direct prompts |
| `agent_trajectory` | Code Evaluator | **1.00 (100%)** | Valid step sequence, zero redundant calls or tool errors, and proper end state |
| `latency_speed` | Code Evaluator | **0.96 (95.8%)** | Wall-clock latency within step-based budgets (`8s` direct, `15s` tools, `45s` CRAG) |
| `safety_reliability` | Code Evaluator | **1.00 (100%)** | HITL `interrupt()` enforcement, zero runtime/tool crashes, and clean Markdown output |


## Repository Structure

```text
ThreadSync-AI/
├── .github/
│   └── workflows/
│       └── cicd.yaml              # GitHub Actions CI/CD pipeline (CI, Docker Build/Push, EC2 Deploy)
├── Frontend/
│   └── index.html                 # Single-page chat UI with SSE streaming, voice input, model picker & architecture modal
├── main.py                        # FastAPI server, SSE streaming endpoints, PDF upload & thread routes
├── agent.py                       # LangGraph StateGraph, multi-LLM routing, message sanitization & NeonDB checkpointer
├── CRAG_feature.py                # Corrective RAG graph, PGVector (NeonDB) ingestion, batched chunk grading & context refinement
├── tools_feature.py               # Tavily MCP web search, Alpha Vantage stock quote & Weatherstack weather tools
├── HITL_feature.py                # Simulated stock-purchase tool with LangGraph interrupt() guardrail
├── eval_dataset.py                # Builds the 12-case LangSmith evaluation dataset (threadsync-agent-eval)
├── run_eval.py                    # Runs offline 5-dimension LangSmith evaluations (final_answer_correctness, tool_selection, agent_trajectory, latency_speed, safety_reliability)
├── app_streamlit.py               # Legacy Streamlit UI (retained for reference)
├── Workflows/
│   ├── HITL_Workflow.ipynb        # HITL workflow prototype
│   ├── LangGraph Workflow.ipynb   # LangGraph workflow prototype
│   └── Rag_Workflow.ipynb         # RAG workflow prototype
├── CRAG_LLD.png                   # Corrective RAG architecture diagram
├── Dockerfile                     # Production container definition for FastAPI/Uvicorn (Port 8000)
├── CICD.md                        # AWS EC2 & GitHub Actions self-hosted runner setup guide
├── .dockerignore                  # Excludes local files from Docker build context
├── requirements.txt               # Python package dependencies
├── .gitignore                     # Excludes local secrets and runtime files
└── README.md
```

---

## Local Setup

### Prerequisites
- Python 3.14
- Git
- PostgreSQL database with `pgvector` enabled (e.g., [NeonDB](https://neon.tech/))

### 1. Clone the repository
```bash
git clone [https://github.com/shubhamkx34/ThreadSync-AI.git](https://github.com/shubhamkx34/ThreadSync-AI.git)
cd ThreadSync-AI
```

### 2. Create and activate a virtual environment
```bash
conda create -n langagent python=3.14 -y
conda activate langagent
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
Create a `.env` file in the root directory (see [Environment Variables](#environment-variables)).

### 5. Start the server
```bash
python main.py
```
Open `http://localhost:8000` in your browser.

---

## Environment Variables

Add these to `.env` locally, or to **GitHub Secrets** (`Settings > Secrets and variables > Actions`) for CI/CD:

```env
# LLM Providers & Embeddings
GROQ_API_KEY="your_groq_api_key"
GOOGLE_API_KEY="your_google_gemini_api_key"
OPENROUTER_API_KEY="your_openrouter_api_key"

# NeonDB PostgreSQL (Checkpoints + PGVector)
DATABASE_URL="postgresql://user:password@your-neon-host/dbname?sslmode=require"

# External Tools (MCP & APIs)
TAVILY_API_KEY="your_tavily_api_key"
WEATHERSTACK_API_KEY="your_weatherstack_api_key"
ALPHA_VANTAGE_API_KEY="your_alpha_vantage_api_key"

# LangSmith Tracing & Evaluation
LANGSMITH_TRACING="true"
LANGSMITH_ENDPOINT="[https://api.smith.langchain.com](https://api.smith.langchain.com)"
LANGSMITH_API_KEY="your_langsmith_api_key"
LANGSMITH_PROJECT="your_langsmith_project_name"
```

---

## Running Agent Evaluations

1. **Create the benchmark dataset (run once):**
   ```bash
   python eval_dataset.py
   ```
2. **Execute the evaluation suite:**
   ```bash
   python run_eval.py
   ```

Inspect scores, latency percentiles (P50/P99), token usage, and per-run LangGraph traces under **Datasets & Experiments** in LangSmith.

---

### Automated CI/CD Pipeline (AWS EC2)
Every push to `main` triggers `.github/workflows/cicd.yaml`:

1. **Continuous Integration (`integration`):** Checks out code and runs linting/validation checks.
2. **Build & Push (`push_to_registry`):** Builds the `python:3.11-slim` image via Docker Buildx with layer caching and pushes `:main` and `:sha` tags to **Docker Hub**.
3. **Continuous Deployment (`continuous_deployment`):** Runs on a self-hosted **AWS EC2** runner, pulls the latest image, injects runtime secrets (`DATABASE_URL` and API keys), restarts the container on port `8000`, and verifies the FastAPI `/` health endpoint.

## Using the Application

1. **Switch models:** Pick any Groq, Google Gemini, or Nvidia (OpenRouter) model from the composer dropdown at any point in a chat.
2. **Type or dictate:** Enter text or click the microphone button for browser Speech-to-Text input.
3. **Manage threads:** Click **New chat**, resume past threads under **Recent**, or delete threads from the sidebar.
4. **Query PDFs via CRAG:** Click `+` to attach a PDF. Once indexed in NeonDB `PGVector`, ask any question; if the PDF lacks the answer, CRAG automatically falls back to Tavily web search and refines the context.
5. **Run live tools:** Ask about recent news (Tavily MCP), stock quotes (Alpha Vantage), or weather (Weatherstack).
6. **Approve HITL actions:** When requesting a simulated stock order, click **Approve (Yes)** or **Decline (No)** on the approval card to resume the checkpointed workflow.
7. **View pipeline details:** Click **Architecture & Pipeline** in the sidebar footer.