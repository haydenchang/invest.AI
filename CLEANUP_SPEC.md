# RAG Practice — Cleanup Spec

## A) Current Structure Summary

```
Rag_Practice/
├── app.py                    # Main FastAPI app + routes (449 lines)
├── app_copy.py               # DUPLICATE of app.py (stale backup)
├── main.py                   # Placeholder "Hello" entrypoint (unused)
├── build_index.py            # Build company FAISS index
├── build_investors_index.py  # Build investor FAISS index
├── validate_api.py           # API smoke tests (calls live server)
├── requirements.txt          # Python deps (duplicate python-dotenv)
├── pyproject.toml            # Minimal uv/pip config
├── .env                      # Secrets (API key) — should not be committed
├── data/                     # Company filings, transcripts (typo: fillings vs filings)
├── investors/                # buffett, lynch, munger profiles + docs
├── valuation_inputs/         # Per-ticker JSON inputs
├── eval/
│   ├── gold.jsonl            # Gold Q&A pairs (used)
│   ├── metrics.py            # EMPTY
│   └── run_eval.py           # EMPTY
├── notebook/document.ipynb
├── rag-ui/                   # Next.js frontend (dev/start)
└── src/
    ├── __init__.py           # Empty
    ├── data_loader.py        # Document loading (PDF, TXT, etc.)
    ├── embedding.py          # ChunkingPipeline (dead import: load_all_documents)
    ├── vectorstore.py        # FaissVectorStore
    ├── search.py             # RAGSearch
    ├── investor_profiles.py  # InvestorProfileStore
    ├── investor_router.py    # route_investors
    ├── valuation_inputs.py   # ValuationInputsStore
    └── valuation_engine.py   # ValuationEngine
```

**Folder roles:**
- **app.py**: Backend API (FastAPI). Mixes routes, config loading, intent detection, ticker resolution.
- **build_*.py**: Ingestion scripts; read from data/investors, write FAISS indices.
- **validate_api.py**: Integration tests; expects server at BASE_URL.
- **eval/**: Intended for eval harness; gold.jsonl exists, run_eval.py and metrics.py are stubs.
- **rag-ui/**: Frontend; calls /chat. Entrypoint: `npm run dev`.
- **src/**: Core RAG, vectorstore, valuation logic.

---

## B) Concrete Problems List

| # | Problem | Paths |
|---|---------|-------|
| 1 | Duplicate app file | `app_copy.py` — full copy of app.py |
| 2 | Unused entrypoint | `main.py` — prints "Hello", no real entry |
| 3 | No single entrypoint / test command | No Makefile; user must remember uvicorn, validate_api, etc. |
| 4 | Config scattered across modules | `app.py` startup: PERSIST_DIR, INVESTOR_PERSIST_DIR, EMBEDDING_MODEL, ASK_LLM_MODEL, etc. `search.py`, `vectorstore.py` also read env. No central config module. |
| 5 | Hardcoded paths | `app.py` default "investors", "valuation_inputs". `InvestorProfileStore` uses __file__-based project root; `ValuationInputsStore` uses cwd — inconsistent. |
| 6 | Dead import | `src/embedding.py`: imports `load_all_documents` but never uses it |
| 7 | Dead code in validate_api.py | `test_chat_learn`, `test_chat_analyze`, `test_chat_value_clarify_or_success` defined but not in TESTS list |
| 8 | Duplicate dependency | `requirements.txt`: `python-dotenv` listed twice |
| 9 | No structured logging | `print("[INFO] ...")` scattered in search.py, vectorstore.py, etc. |
| 10 | Mixed concerns in app.py | Routes + config + `is_investor_question` + `detect_intent` + `resolve_ticker_from_text` + `chat_clarify_company` all in one 450-line file |
| 11 | Inconsistent path resolution | `InvestorProfileStore` resolves to project root via __file__; `ValuationInputsStore` uses raw path (cwd) |
| 12 | app_copy has different detect_intent | app.py has stricter value-trigger rules; app_copy.py has older/simpler logic — risk of divergence |

---

## C) Target Structure

```
Rag_Practice/
├── app.py                    # Slim FastAPI app; imports from src
├── main.py                   # Entrypoint: uvicorn app:app
├── Makefile                  # test, run, build-* targets
├── build_index.py
├── build_investors_index.py
├── validate_api.py           # API tests (TESTS list includes chat tests)
├── config.py                 # NEW: central config (env vars, paths)
├── requirements.txt
├── pyproject.toml
├── .env.example              # Template (no secrets)
├── data/
├── investors/
├── valuation_inputs/
├── eval/
│   ├── gold.jsonl
│   ├── metrics.py            # (keep empty for now)
│   └── run_eval.py           # (keep empty for now)
├── notebook/
├── rag-ui/
└── src/
    ├── __init__.py
    ├── api/                  # Optional: extract routers later — SKIP for minimal refactor
    ├── chat.py               # NEW: detect_intent, resolve_ticker, chat_clarify (extracted from app)
    ├── data_loader.py
    ├── embedding.py          # (remove dead import)
    ├── vectorstore.py
    ├── search.py
    ├── investor_profiles.py
    ├── investor_router.py
    ├── valuation_inputs.py   # (fix path resolution)
    └── valuation_engine.py
```

**Removed:**
- `app_copy.py` (dead duplicate)

**New:**
- `config.py` — single source of truth for env/config
- `src/chat.py` — extracted chat routing logic
- `Makefile` — test, run, build targets
- `.env.example` — template for required vars

---

## D) Exact Refactor Steps (Ordered)

### Step 1: Create config.py (Low risk)
- **Files:** Create `config.py`
- **Content:** Load dotenv once; define dataclass or module-level vars for PERSIST_DIR, INVESTOR_PERSIST_DIR, EMBEDDING_MODEL, ASK_LLM_MODEL, VALUATION_LLM_MODEL, VALUATION_TEMPERATURE, INVESTORS_DIR, VALUATION_INPUTS_DIR, GROQ_API_KEY; resolve paths relative to project root.
- **Interface:** `from config import settings` or similar.
- **Risk:** Low.

### Step 2: Fix ValuationInputsStore path resolution (Low risk)
- **Files:** `src/valuation_inputs.py`
- **Change:** Resolve inputs_dir relative to project root (same pattern as InvestorProfileStore) when path is relative.
- **Risk:** Low.

### Step 3: Extract chat logic to src/chat.py (Low risk)
- **Files:** Create `src/chat.py`; edit `app.py`
- **Extract:** `is_investor_question`, `detect_intent`, `resolve_ticker_from_text`, `chat_clarify_company` from app.py to src/chat.py.
- **Interface:** `from src.chat import is_investor_question, detect_intent, resolve_ticker_from_text, chat_clarify_company`
- **Risk:** Low.

### Step 4: Wire app.py to config + chat (Low risk)
- **Files:** `app.py`
- **Change:** Import config; use config in startup; import chat helpers from src.chat; remove inline definitions.
- **Risk:** Low.

### Step 5: Remove dead import from embedding.py (Trivial)
- **Files:** `src/embedding.py`
- **Change:** Remove `from src.data_loader import load_all_documents`
- **Risk:** None.

### Step 6: Add chat tests to validate_api TESTS list (Low risk)
- **Files:** `validate_api.py`
- **Change:** Add test_chat_learn, test_chat_analyze, test_chat_value_clarify_or_success to TESTS list.
- **Risk:** Low — may reveal chat routing differences (app.py vs app_copy logic); we keep app.py version.

### Step 7: Fix main.py as real entrypoint (Trivial)
- **Files:** `main.py`
- **Change:** `uvicorn.run("app:app", host="0.0.0.0", port=8000)` or subprocess call.
- **Risk:** None.

### Step 8: Create Makefile (Trivial)
- **Files:** Create `Makefile`
- **Targets:** `run`, `test`, `build-index`, `build-investors-index`
- **Risk:** None.

### Step 9: Add structured logging (Minimal) (Low risk)
- **Files:** `config.py`, `src/search.py`, `src/vectorstore.py`
- **Change:** One logger setup in config; replace `print("[INFO] ...")` with `logger.info(...)`.
- **Risk:** Low.

### Step 10: Remove app_copy.py (Low risk)
- **Files:** Delete `app_copy.py`
- **Verification:** No imports reference it (grep confirmed).
- **Risk:** Low.

### Step 11: Dedupe requirements.txt (Trivial)
- **Files:** `requirements.txt`
- **Change:** Remove duplicate `python-dotenv`.
- **Risk:** None.

### Step 12: Create .env.example (Trivial)
- **Files:** Create `.env.example`
- **Content:** GROQ_API_KEY=, PERSIST_DIR=faiss_store, etc. (no secrets).
- **Risk:** None.

---

## E) Safe Invariants to Preserve

1. **API contracts:** All endpoints (/health, /ask, /learn, /analyze, /valuate, /value, /chat) keep same request/response shapes.
2. **Intent routing:** `detect_intent` behavior must match current app.py (value_triggers, learn_triggers, analyze_triggers, investor+company => value).
3. **Path resolution:** When run from project root, `investors/` and `valuation_inputs/` resolve correctly.
4. **validate_api.py:** All tests pass against running server (health, learn, analyze, value, ask).
5. **Entrypoint:** `python -m app` or `uvicorn app:app` or `make run` starts the backend.

---

## F) Commands to Validate

```bash
# From project root
make test          # Runs validate_api.py (server must be running)
make run           # Starts uvicorn app:app
make build-index   # python build_index.py
make build-investors-index  # python build_investors_index.py
```

Or manually:

```bash
python main.py                                           # Backend (uvicorn app:app)
python validate_api.py                                   # Tests (server must run first)
cd rag-ui && npm run dev                                 # Frontend
```

---

## Migration Notes (what to update in your local run commands)

1. **Entrypoint**: Use `python main.py` or `uvicorn app:app --reload --host 0.0.0.0 --port 8000` to start the backend. The old `python -m app.main` pattern does not apply (app.py is at root, not app/main.py).

2. **Makefile**: Requires `make`. On Windows without make, run `python main.py`, `python validate_api.py`, etc. directly.

3. **Config**: All env vars now loaded by `config.py`. Copy `.env.example` to `.env` if starting fresh. Paths are resolved relative to project root.

4. **Tests**: `validate_api.py` requires the server to be running (start with `python main.py` in another terminal first).

5. **Removed**: `app_copy.py` was deleted (duplicate of app.py).
