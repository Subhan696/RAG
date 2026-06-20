# Company Knowledge RAG Agent

A production-grade **Retrieval-Augmented Generation (RAG)** chatbot that answers
questions using *only* your uploaded documents (PDFs, Word docs, websites), and
**cites its sources**. If the answer isn't in the knowledge base, it says so
instead of making something up.

> **RAG in one sentence:** instead of relying on what the LLM memorised during
> training, we *retrieve* the most relevant pieces of *your* documents and hand
> them to the model as context, so answers are grounded in your knowledge.

## Tech stack
| Part | Tool |
|------|------|
| Agent workflow | LangGraph |
| LLM | Google Gemini (swappable to OpenAI) |
| Embeddings | Google `gemini-embedding-001` (768-dim) |
| Vector DB | AstraDB (DataStax) |
| Reranking | Cohere Rerank (free tier) |
| Backend | FastAPI |
| Frontend | Single-page chat UI |

## Build status (built in phases)
- [x] **Phase 1** — Project setup + AstraDB connection test
- [x] **Phase 2** — Ingestion pipeline (upload → chunk → embed → store)
- [x] **Phase 3** — Basic retrieval + generation
- [x] **Phase 4** — Reranking + citations
- [x] **Phase 5** — Full LangGraph agent
- [x] **Phase 6** — FastAPI endpoints + chat UI  ← **complete!**

---

## Setup

### 1. Install Python deps
```powershell
# (optional but recommended) create a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Phase 1 only needs these two; full install also fine:
pip install astrapy==1.5.2 python-dotenv==1.0.1
# ...or install everything now:
# pip install -r requirements.txt
```

### 2. Get your API keys

**AstraDB (needed for Phase 1):**
1. Go to <https://astra.datastax.com> and sign up (free tier, no credit card).
2. Click **Create Database** → "Serverless (Vector)" → pick any name/region → Create.
   Wait ~2 minutes until status is **Active**.
3. Open the database → **Connect** tab. Copy:
   - the **API Endpoint** → put in `ASTRA_DB_API_ENDPOINT`
   - generate an **Application Token** (role: *Database Administrator*) → put in
     `ASTRA_DB_APPLICATION_TOKEN`

**Gemini (needed from Phase 3):** free key at <https://aistudio.google.com/app/apikey>
→ `GOOGLE_API_KEY`.

**Cohere (needed from Phase 4, optional):** free key at
<https://dashboard.cohere.com/api-keys> → `COHERE_API_KEY`.

### 3. Create your `.env`
```powershell
Copy-Item .env.example .env
```
Then open `.env` and paste in your values.

---

> **Note:** dependencies are installed in a virtual environment on the D: drive
> (the C: drive was full). Always call Python via the venv:
> `D:\projects\RAG\.venv\Scripts\python.exe`, or activate it once per terminal
> with `.\.venv\Scripts\Activate.ps1` and then just use `python`.

## Run the Phase 1 test
```powershell
.\.venv\Scripts\python.exe backend\test_connection.py
```
You should see `ALL CHECKS PASSED`. That confirms your machine can connect to
AstraDB, store a vector, and search it — the foundation everything else builds on.

## Run the Phase 2 ingestion
```powershell
# 1) See how a document chunks — no API key needed:
.\.venv\Scripts\python.exe -m ingestion.ingest sample_docs\handbook.txt --dry-run

# 2) Full ingest (needs GOOGLE_API_KEY in .env): embed + store in AstraDB
.\.venv\Scripts\python.exe -m ingestion.ingest sample_docs\handbook.txt

# 3) Inspect what's stored:
.\.venv\Scripts\python.exe -m ingestion.peek
```
Supports `.pdf`, `.docx`, `.txt`, and `http(s)://` URLs.

## Ask a question (Phase 3)
```powershell
.\.venv\Scripts\python.exe -m backend.rag "How many vacation days do I get?"
# add --show-chunks to see what was retrieved
.\.venv\Scripts\python.exe -m backend.rag "What is the CEO's salary?" --show-chunks
```
Answers come **only** from ingested documents; otherwise the bot replies
"I don't know based on the provided documents." The pipeline now also
**reranks** (keeps the best ~4 of 10 chunks) and prints **verified citations**
mapping `[n]` to filename + page/section.

LLM: `gemini-2.5-flash-lite` (swap to OpenAI via `LLM_PROVIDER=openai`).

## Ask the agent (Phase 5 — LangGraph)
```powershell
.\.venv\Scripts\python.exe -m backend.agent "What is the 401k match?"
.\.venv\Scripts\python.exe -m backend.agent "hello"          # small-talk path
.\.venv\Scripts\python.exe -m backend.agent "who won the 2010 world cup?"  # refused
```
The agent (in `backend/agent.py`) routes each question through explicit nodes:
`analyze → (retrieve → rerank → relevance) → generate → cite`, branching to a
small-talk reply or a "can't answer" refusal when appropriate. The printed
`[agent path: ...]` line shows which route it took.

Reranker: Gemini by default; set `RERANK_PROVIDER=cohere` (+ `COHERE_API_KEY`,
`pip install cohere`) to offload reranking and save Gemini quota.

> **Free-tier quota:** Gemini free tier limits requests *per day per model*
> (some models as low as ~20/day, and each query uses ~2 calls). If you see
> `DAILY quota is used up`, switch `GEMINI_CHAT_MODEL` in `.env` to another model
> (e.g. `models/gemini-2.5-flash`), use Cohere reranking, or enable billing.

---

## Run the web app (Phase 6)
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api:app --port 8000
```
Then open **http://localhost:8000** in your browser. Upload PDFs/DOCX/TXT or add
a URL in the sidebar, then chat. Endpoints: `POST /upload`, `POST /chat`,
`GET /sources`. (Leave this running in its own terminal.)

## Project structure
```
RAG/
├── backend/
│   ├── test_connection.py   # Phase 1 AstraDB check
│   ├── retriever.py         # vector search
│   ├── reranker.py          # relevance reranking (Gemini/Cohere)
│   ├── generator.py         # grounded answer prompt
│   ├── citations.py         # verified [n] -> source mapping
│   ├── llm.py               # swappable LLM (Gemini/OpenAI)
│   ├── rag.py               # Phase 3/4 linear CLI
│   ├── agent.py             # Phase 5 LangGraph agent
│   └── api.py               # Phase 6 FastAPI app
├── ingestion/
│   ├── loaders.py  chunker.py  embedder.py  store.py
│   ├── pipeline.py          # load->chunk->embed->store (shared)
│   ├── ingest.py            # ingest CLI
│   └── peek.py              # inspect stored chunks
├── frontend/index.html      # single-page chat UI
├── sample_docs/             # example documents to ingest
├── data/uploads/            # files uploaded via the web UI (git-ignored)
├── .env / .env.example
├── requirements.txt
└── README.md
```
