## RAG Practice – Investor & Valuation Assistant

This repo contains a **retrieval‑augmented valuation assistant** that combines:
- **Investor writings** (Buffett, Munger, Lynch)
- **Company filings and earnings call transcripts** (AMD, GOOGL, MSFT, PLTR, TSLA)
- A small but **explainable valuation engine**

The backend is a FastAPI service with a single `/chat` endpoint (plus more focused routes) that:
- Routes questions to either **investor education**, **company analysis**, or **valuation**
- Answers using a **FAISS + sentence‑transformers** vector store
- Grounds every answer in **citations** back to the original documents

This is designed to showcase **ML / AI engineering skills** relevant to perception/autonomy:
- Multi‑source “sensor fusion” (unstructured docs + structured valuation inputs)
- Robust retrieval and filtering over long documents (10‑Ks, transcripts)
- Clear separation between **retrieval**, **reasoning (LLM)**, and **domain logic**

---

## Architecture Overview

At a high level:

- **FastAPI app** (`app.py`) exposes HTTP endpoints.
- **RAGSearch** (`src/search.py`) wraps:
  - `FaissVectorStore` (`src/vectorstore.py`) over sentence‑transformers + FAISS
  - A Groq LLM (via `langchain-groq`) for answer generation with citations.
- **Dual indices**:
  - Company filings + transcripts → `faiss_store/`
  - Investor writings → `faiss_investors/`
- **Valuation engine**:
  - Uses the **company vector store**, **investor profiles**, and **per‑ticker JSON inputs** to produce conservative intrinsic value ranges.
- **Chat router** (`src/chat.py`):
  - Detects intent (learn / analyze / value)
  - Resolves tickers from free text (TSLA, PLTR, MSFT, GOOGL, AMD)
  - Clarifies when the company is ambiguous.

### Data flow

```mermaid
flowchart TD
  user[User or rag-ui frontend] --> chatEndpoint[/POST /chat/]

  chatEndpoint --> chatRouter[chat.py intent routing]

  chatRouter -->|learn| investorRAG[RAGSearch (investor index)]
  chatRouter -->|analyze| companyRAG[RAGSearch (company index)]
  chatRouter -->|value| valuationEngine[ValuationEngine]

  investorRAG --> investorFaiss[FaissVectorStore (faiss_investors/)]
  companyRAG --> companyFaiss[FaissVectorStore (faiss_store/)]

  valuationEngine --> valuationInputs[valuation_inputs/*.json]
  valuationEngine --> investorProfiles[investor_profiles]
  valuationEngine --> companyFaiss
```

- Both RAG paths return **answer text + structured citations**.
- The valuation path returns **explainable ranges** (e.g. “Conservative low / high”) grounded in investor style.

---

## Repo Layout

Only the most relevant files and directories are listed here:

- **Backend**
  - `main.py` – Backend entrypoint. Runs `uvicorn app:app` with a Windows‑friendly default.
  - `app.py` – FastAPI app and routes:
    - `/health` – simple healthcheck.
    - `/ask` – generic RAG query (routes to company or investor index).
    - `/learn` – investor education RAG over `investors/`.
    - `/analyze` – company filings / transcripts RAG over `data/`.
    - `/valuate` & `/value` – internal/public valuation endpoints.
    - `/chat` – single unified chat endpoint used by the frontend.
  - `config.py` – Central configuration:
    - Loads `.env` once (via `python-dotenv`).
    - Resolves all paths relative to the project root.
    - Exposes model names, temperature, and **logging configuration**.
  - `validate_api.py` – Lightweight integration test harness that hits the running API and verifies routing, citations, and valuation guardrails.

- **Core logic (`src/`)**
  - `src/data_loader.py` – Utilities to load PDFs / text into a common document format.
  - `src/embedding.py` – `ChunkingPipeline` based on `RecursiveCharacterTextSplitter` for long filings/transcripts.
  - `src/vectorstore.py` – `FaissVectorStore`:
    - Manages FAISS index + metadata persistence.
    - Filters out boilerplate “junk” chunks (TOCs, signatures, empty text).
    - Logs index build, load, and query operations via `config.logger`.
  - `src/search.py` – `RAGSearch`:
    - Pulls top‑k documents from the vector store.
    - Formats context with numbered citations.
    - Uses a Groq LLM to answer while enforcing citation usage.
  - `src/investor_profiles.py` – Loads and normalizes investor profiles from `investors/`.
  - `src/investor_router.py` – Simple router that picks investors (Buffett / Munger / Lynch) based on the question.
  - `src/valuation_inputs.py` – `ValuationInputsStore`:
    - Loads per‑ticker JSON from `valuation_inputs/` (supports a nested and a flat schema).
    - Validates required numeric fields (`price`, `shares`, `cash`, `debt`, `fcf`).
  - `src/valuation_engine.py` – `ValuationEngine`:
    - Combines vector search, investor profiles, and structured inputs.
    - Produces explainable intrinsic value ranges and narrative justification.
  - `src/chat.py` – Intent detection, ticker extraction, and clarify responses for `/chat`.

- **Data & samples**
  - `data/` – Sample filings and transcripts for a small set of tickers.
  - `investors/` – Buffett / Munger / Lynch writings and profiles.
  - `valuation_inputs/` – Example valuation JSONs (`AMD.json`, `TSLA.json`, etc.).

- **Evaluation (future work)**
  - `eval/gold.jsonl` – Example gold Q&A pairs for a future evaluation harness.
  - `eval/metrics.py`, `eval/run_eval.py` – **Intentional stubs**; left empty so the repo stays honest about evaluation being “next step” work instead of half‑wired code.

- **Frontend**
  - `rag-ui/` – Next.js UI that talks to `/chat`.
    - Useful to show UX, but backend stands alone as a complete ML service.

- **Project plumbing**
  - `requirements.txt`, `pyproject.toml` – Python dependencies.
  - `.env.example` – Template for required env vars (no secrets).
  - `.gitignore` – Ignores `.env`, FAISS artifacts, virtualenvs, logs, etc.
  - `Makefile` – Convenience commands for running and testing.
  - `CLEANUP_SPEC.md` – Internal note describing the refactor/cleanup steps.

---

## Setup

These steps assume **Python 3.10+** and have been tested on **Windows**.

### 1. Clone and create a virtual environment

```bash
git clone <your-fork-url> Rag_Practice
cd Rag_Practice

# Optional but recommended
python -m venv .venv
# On Windows PowerShell
.venv\\Scripts\\Activate.ps1
```

### 2. Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure environment variables

1. Copy the example env file:

   ```bash
   copy .env.example .env   # Windows (PowerShell / cmd)
   ```

2. Edit `.env` and fill in:
   - **Required**
     - `GROQ_API_KEY` – your Groq API key (used by `langchain-groq`).
   - **Optional overrides** (defaults are usually fine):
     - `PERSIST_DIR` – company FAISS index directory (`faiss_store`).
     - `INVESTOR_PERSIST_DIR` – investor FAISS index directory (`faiss_investors`).
     - `INVESTORS_DIR`, `VALUATION_INPUTS_DIR` – data directories.
     - `EMBEDDING_MODEL`, `ASK_LLM_MODEL`, `VALUATION_LLM_MODEL`, `VALUATION_TEMPERATURE`.

`config.py` loads `.env` once at startup and exposes these values to the rest of the app.

---

## Building the Vector Indices

Before querying, you need to build the FAISS indices from the sample data.

From the repo root:

```bash
# Company filings / transcripts -> faiss_store/
python build_index.py

# Investor writings -> faiss_investors/
python build_investors_index.py
```

Behind the scenes, these scripts:
- Load documents from `data/` and `investors/`.
- Chunk them using `ChunkingPipeline`.
- Filter out boilerplate “junk” chunks.
- Embed with `sentence-transformers`.
- Persist FAISS indices + metadata (paths are managed by `config.py`).

---

## Running the Backend

The canonical way to start the backend is:

```bash
python main.py
```

This starts `uvicorn app:app` on `http://0.0.0.0:8000` with a Windows‑friendly configuration (no auto‑reload multiprocessing issues).

Alternatively, you can run uvicorn directly:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

---

## Quick API Validation

Once the server is running, you can run a lightweight integration check:

```bash
python validate_api.py
```

This script:
- Hits `/health` to confirm the server is up.
- Verifies:
  - `/learn` routes to the **investor** index, returns citations from `investors/`.
  - `/analyze` routes to the **company** index, returns citations from `data/`.
  - `/value` either returns a conservative valuation range or a clear “missing inputs” guardrail message.
  - `/ask` still works and reports which store it used.
  - `/chat`:
    - Routes “teach me Buffett investing principles” to **learn** mode with investor sources.
    - Routes filings‑style questions to **analyze** mode with company sources.
    - For valuation phrasing, either:
      - Asks for clarification if no ticker is detected.
      - Or returns a valuation answer when a supported ticker is present.

This is intentionally **black‑box API validation** of an ML‑backed system—no test framework dependency, just HTTP requests and assertions.

You can also use:

```bash
make run   # python main.py
make test  # python validate_api.py
```

on systems with `make` installed.

---

## Example Requests

Assuming the backend is running on `http://127.0.0.1:8000`:

- **Investor education (learn mode)**:

```bash
curl -X POST http://127.0.0.1:8000/learn \
  -H "Content-Type: application/json" \
  -d '{ "question": "Teach me Warren Buffett investment principles", "top_k": 5 }'
```

- **Company analysis (analyze mode)**:

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{ "question": "Summarize the key risk factors in the PLTR filing you indexed", "top_k": 5 }'
```

- **Valuation (value mode)**:

```bash
curl -X POST http://127.0.0.1:8000/value \
  -H "Content-Type: application/json" \
  -d '{ "ticker": "TSLA", "question": "Is Tesla undervalued? Give a conservative intrinsic value range in Buffett style." }'
```

- **Unified chat endpoint**:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{ "message": "Is Tesla undervalued? Give a conservative intrinsic value range in Buffett style.", "top_k": 5 }'
```

The `/chat` endpoint automatically switches between learn / analyze / value based on the message and will ask you to clarify the company when needed.

---

## Engineering Choices & Quality Signals

- **Configuration**
  - All config is centralized in `config.py`:
    - Paths (`PERSIST_DIR`, `INVESTOR_PERSIST_DIR`, `INVESTORS_DIR`, `VALUATION_INPUTS_DIR`).
    - Model choices and temperatures.
    - Logging setup (`configure_logging`).
  - Modules import from `config` instead of re‑reading env vars, which keeps configuration consistent and testable.

- **Logging**
  - `config.configure_logging()` is called on app startup.
  - Core components such as `FaissVectorStore` and `RAGSearch` log:
    - Model loads.
    - Index build / load events.
    - Queries (truncated to avoid leaking full prompts).
  - This is designed to scale into structured logging and monitoring in a production setting.

- **Separation of concerns**
  - `app.py` focuses on **HTTP contracts and request validation**.
  - `src/` holds reusable, testable domain logic:
    - Retrieval & embedding.
    - Investor and valuation logic.
    - Chat intent routing.
  - File layout is consistent and paths are resolved relative to project root, so scripts and the API behave the same regardless of working directory.

- **Evaluation story (honest but incomplete)**
  - `eval/gold.jsonl` shows how realistic evaluation data could look.
  - `eval/metrics.py` and `eval/run_eval.py` are intentionally left empty, to make clear that a full offline eval harness is **future work**, not something half‑implemented.

---

## Possible Future Work

If you want to extend this project further, good next steps would be:
- Build out `eval/run_eval.py` and `eval/metrics.py` to run automatic evaluations over `gold.jsonl`.
- Add more investors and tickers, and generalize `resolve_ticker_from_text`.
- Add richer logging/telemetry (structured logs, latency histograms, retrieval diagnostics).
- Add more robust error handling and rate limiting around the LLM calls.
- Containerize the service and provide a simple `docker-compose` setup for backend + UI.

Even without these, the current repo already demonstrates:
- Solid RAG architecture over real‑world‑sized documents.
- Intent‑driven routing for a unified chat UX.
- Clean configuration, logging, and basic integration tests.
