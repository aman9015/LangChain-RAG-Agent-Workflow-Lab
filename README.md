# LangChain RAG & Agent Workflow Lab

A GitHub-ready portfolio project that demonstrates the **LangChain concepts I learned in one coherent application**:

- Prompt templates
- LCEL / Runnables
- LLM API integration with Groq
- TXT, Markdown, and PDF document loading
- Text chunking and local Hugging Face embeddings
- Persistent Chroma vector database
- Retrieval-Augmented Generation (RAG)
- A controlled LangGraph agent workflow
- Safe tool selection, ticket routing, retrieval retry, and human escalation

> **Project story:** a support copilot answers questions from policy documents. It can route a request, select a safe local tool, retrieve evidence, retry a weak search once, and stop for human review whenever an action could change an account, payment, subscription, or order.

---

## Why this is not “just a chatbot”

The project exposes every important step instead of hiding it behind a single prompt:

```text
START
  ↓
guard_input ── risky action / sensitive request ──> human_escalation ──> END
  ↓
route_request → select_tool → retrieve
                              ↓
                    strong evidence? ── yes ──> generate_answer → END
                              ↓ no
                       rewrite_query → retrieve (one retry)
                              ↓ still weak
                       human_escalation → END
```

The application does **not** execute refunds, delete accounts, submit tickets, cancel orders, or access credentials. The only ticket action is a visible, non-submitting draft for human review.

---

## Features

| Feature | Where it lives |
|---|---|
| Prompt template + output parser | `src/llm.py` |
| LCEL / Runnable demo | `app.py` and `labs/02_lcel_runnables.py` |
| Text/PDF/Markdown document loading | `src/ingestion.py` |
| Chunking + embeddings + Chroma | `src/ingestion.py` |
| Deterministic routing safety layer | `src/routing.py` |
| LangChain `@tool` functions | `src/tools.py` |
| LangGraph workflow | `src/workflow.py` |
| Streamlit visual interface | `app.py` |
| Starter support documents | `data/knowledge_base/` |
| Learning scripts | `labs/` |

---

## Folder structure

```text
langchain-rag-agent-workflow-lab/
├── app.py                         # Streamlit UI
├── requirements.txt
├── .env.example
├── run_app.bat                    # Windows one-click launcher
├── data/knowledge_base/           # Starter documents used by RAG
├── labs/                          # Small focused LangChain learning scripts
├── sample_data/                   # Example source file and test questions
├── scripts/build_index.py         # Rebuild the Chroma index
├── src/
│   ├── config.py
│   ├── ingestion.py               # loaders → chunks → local embeddings → Chroma
│   ├── llm.py                     # Groq + LCEL answer chain
│   ├── routing.py                 # safe, explainable request classifier
│   ├── tools.py                   # safe local tools
│   └── workflow.py                # LangGraph state machine
└── tests/test_routing.py
```

---

## Run locally (Windows / PowerShell)

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install packages

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add your Groq API key

Copy `.env.example` and name the copy `.env`.

```powershell
Copy-Item .env.example .env
```

Open `.env` and replace:

```text
GROQ_API_KEY=replace_with_your_groq_api_key
```

> The app starts without a key, but it deliberately shows a retrieval-only preview rather than pretending it generated an LLM answer.

### 4. Start the app

```powershell
streamlit run app.py
```

Or double-click `run_app.bat` in File Explorer.

---

## Add your own documents

Use the sidebar to upload `.txt`, `.md`, or `.pdf` files, then click **Ingest uploaded files**. The project rebuilds the persistent local Chroma index from documents in `data/knowledge_base/`.

You can also rebuild manually:

```powershell
python scripts/build_index.py
```

---

## Run the learning scripts

```powershell
python labs/01_prompt_templates.py
python labs/02_lcel_runnables.py
python labs/03_document_loading.py
python labs/04_rag_pipeline.py
python labs/05_agent_workflow.py
```

---

## Run tests

```powershell
pytest -q
```

---

## Questions to demo in an interview

```text
What is the refund window?
I paid $49.99 12 days ago. Am I inside the refund window?
I cannot log in after resetting my password.
Where is my order tracking link?
Please delete my account.
```

The final query intentionally triggers **human escalation**. That is a feature: high-risk actions should not be executed from an LLM response.

---

## Push to GitHub

```powershell
git init
git add .
git commit -m "Build LangChain RAG and agent workflow lab"
git branch -M main
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```

---

## Resume description

**LangChain RAG & Agent Workflow Lab** | Python, Streamlit, LangChain, LangGraph, ChromaDB, Hugging Face, Groq

Built a controlled agentic RAG support copilot using document loading, local embeddings, persistent Chroma retrieval, LCEL answer chains, and LangGraph routing. Added safe tool selection, retrieval retry, evidence visibility, and human escalation for account/payment-changing requests.
