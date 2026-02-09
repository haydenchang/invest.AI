# app.py
from __future__ import annotations

from typing import Optional, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from fastapi.middleware.cors import CORSMiddleware

import config
from src.search import RAGSearch
from src.investor_router import route_investors
from src.investor_profiles import InvestorProfileStore
from src.valuation_inputs import ValuationInputsStore
from src.valuation_engine import ValuationEngine
from src.chat import is_investor_question, detect_intent, resolve_ticker_from_text, chat_clarify_company


# ----------------------------
# Request models
# ----------------------------
class AskRequest(BaseModel):
    question: str
    top_k: int = 5


class ValuateRequest(BaseModel):
    ticker: str
    question: str
    # Optional override: if you want to control defaults from UI later
    default_investors: Optional[List[str]] = None


# ----------------------------
# App + singletons
# ----------------------------
app = FastAPI(title="RAG API", version="1.3")

rag_company: Optional[RAGSearch] = None
rag_investor: Optional[RAGSearch] = None
val_engine: Optional[ValuationEngine] = None

app.add_middleware(
    CORSMiddleware,
    allow_origins = [
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup() -> None:
    """
    Initializes:
    - rag_company: company filings (faiss_store)
    - rag_investor: investor docs (faiss_investors)
    - val_engine: valuation uses company vectorstore + investor profiles + valuation inputs
    """
    global rag_company, rag_investor, val_engine

    config.configure_logging()
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY not set in environment variables.")

    # 1) Company RAG
    rag_company = RAGSearch(
        persist_dir=config.PERSIST_DIR,
        embedding_model=config.EMBEDDING_MODEL,
        llm_model=config.ASK_LLM_MODEL,
    )

    # 2) Investor RAG
    rag_investor = RAGSearch(
        persist_dir=config.INVESTOR_PERSIST_DIR,
        embedding_model=config.EMBEDDING_MODEL,
        llm_model=config.ASK_LLM_MODEL,
    )

    # 3) Valuation engine uses company vectorstore (not investor FAISS)
    profiles = InvestorProfileStore(investors_dir=config.INVESTORS_DIR)
    inputs_store = ValuationInputsStore(inputs_dir=config.VALUATION_INPUTS_DIR)

    val_engine = ValuationEngine(
        vectorstore=rag_company.vectorstore,
        profiles=profiles,
        inputs_store=inputs_store,
        groq_api_key=config.GROQ_API_KEY,
        llm_model=config.VALUATION_LLM_MODEL,
        temperature=config.VALUATION_TEMPERATURE,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


# ----------------------------
# INTERNAL: /ask (routed)
# ----------------------------
@app.post("/ask")
def ask(req: AskRequest) -> dict:
    global rag_company, rag_investor

    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="question is empty")

    top_k = int(req.top_k or 5)
    if top_k < 1 or top_k > 20:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 20")

    if rag_company is None or rag_investor is None:
        raise HTTPException(status_code=500, detail="RAG not initialized")

    investor_mode = is_investor_question(req.question)
    rag = rag_investor if investor_mode else rag_company
    store_used = "investor" if investor_mode else "company"

    out = rag.ask(req.question, top_k=top_k)
    if isinstance(out, dict):
        out["store_used"] = store_used
        out["mode"] = "ask"
        return out

    return {"answer": out, "store_used": store_used, "mode": "ask"}


# ----------------------------
# PUBLIC: /learn (investor education)
# ----------------------------
@app.post("/learn")
def learn(req: AskRequest) -> dict:
    if rag_investor is None:
        raise HTTPException(status_code=500, detail="Investor RAG not initialized")

    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="question is empty")

    top_k = int(req.top_k or 5)
    if top_k < 1 or top_k > 20:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 20")

    out = rag_investor.ask(req.question, top_k=top_k)
    if isinstance(out, dict):
        out["store_used"] = "investor"
        out["mode"] = "learn"
        return out

    return {"answer": out, "store_used": "investor", "mode": "learn"}


# ----------------------------
# PUBLIC: /analyze (company filings Q&A)
# ----------------------------
@app.post("/analyze")
def analyze(req: AskRequest) -> dict:
    if rag_company is None:
        raise HTTPException(status_code=500, detail="Company RAG not initialized")

    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="question is empty")

    top_k = int(req.top_k or 5)
    if top_k < 1 or top_k > 20:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 20")

    out = rag_company.ask(req.question, top_k=top_k)
    if isinstance(out, dict):
        out["store_used"] = "company"
        out["mode"] = "analyze"
        return out

    return {"answer": out, "store_used": "company", "mode": "analyze"}


# ----------------------------
# INTERNAL: /valuate (keep)
# ----------------------------
@app.post("/valuate")
def valuate(req: ValuateRequest) -> dict:
    if val_engine is None:
        raise HTTPException(status_code=500, detail="Valuation engine not initialized")

    ticker = (req.ticker or "").upper().strip()
    if not ticker:
        raise HTTPException(status_code=400, detail="ticker is required")

    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="question is empty")

    route = route_investors(req.question, default_investors=req.default_investors)

    try:
        out = val_engine.valuate(
            ticker=ticker,
            investors=route.investors,
            user_question=req.question,
            mode=route.mode,
        )
        if isinstance(out, dict):
            out["mode"] = "valuate"
        return out

    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")


# ----------------------------
# PUBLIC: /value (alias of valuation)
# ----------------------------
@app.post("/value")
def value(req: ValuateRequest) -> dict:
    """
    Public valuation endpoint (same behavior as /valuate).
    Keep /valuate for debugging/tests.
    """
    out = valuate(req)
    if isinstance(out, dict):
        out["mode"] = "value"
    return out

# --------------------------------
# one ux for chat
# --------------------------------


class ChatRequest(BaseModel):
    message: str
    top_k: int = 5
    default_investors: Optional[List[str]] = None


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    """
    Single-entry chat endpoint.
    Routes internally to:
    - learn -> investor RAG
    - analyze -> company RAG
    - value -> valuation engine (requires ticker resolution)
    """
    global rag_company, rag_investor, val_engine

    message = (req.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="message is empty")

    top_k = int(req.top_k or 5)
    if top_k < 1 or top_k > 20:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 20")

    if rag_company is None or rag_investor is None or val_engine is None:
        raise HTTPException(status_code=500, detail="Backend not initialized")

    intent = detect_intent(message)

    # 1) LEARN
    if intent == "learn":
        out = rag_investor.ask(message, top_k=top_k)
        if isinstance(out, dict):
            out["mode"] = "learn"
            out["store_used"] = "investor"

        return out

    # 2) VALUE (needs ticker)
    if intent == "value":
        ticker = resolve_ticker_from_text(message)
        if not ticker:
            return chat_clarify_company()

        route = route_investors(message, default_investors=req.default_investors)

        try:
            out = val_engine.valuate(
                ticker=ticker,
                investors=route.investors,
                user_question=message,
                mode=route.mode,
            )
            if isinstance(out, dict):
                out["mode"] = "value"
                out["ticker"] = ticker
                out["answer"] = out.get("valuation") or out.get("comparison") or out.get("answer") or ""

            return out

        except FileNotFoundError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Internal error: {e}")

    # 3) ANALYZE (default)
    out = rag_company.ask(message, top_k=top_k)
    if isinstance(out, dict):
        out["mode"] = "analyze"
        out["store_used"] = "company"

    return out
