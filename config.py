# config.py — Single source of truth for configuration
"""Load env vars and expose config. Paths are resolved relative to project root."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_path(path: str | None, default: str) -> Path:
    """Resolve path to project root if relative."""
    p = path or default
    if not os.path.isabs(p):
        return _PROJECT_ROOT / p
    return Path(p)


# --- Paths ---
PERSIST_DIR = str(_resolve_path(os.getenv("PERSIST_DIR"), "faiss_store"))
INVESTOR_PERSIST_DIR = str(_resolve_path(os.getenv("INVESTOR_PERSIST_DIR"), "faiss_investors"))
INVESTORS_DIR = str(_resolve_path(os.getenv("INVESTORS_DIR"), "investors"))
VALUATION_INPUTS_DIR = str(_resolve_path(os.getenv("VALUATION_INPUTS_DIR"), "valuation_inputs"))

# --- Models ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
ASK_LLM_MODEL = os.getenv("ASK_LLM_MODEL", "llama-3.1-8b-instant")
VALUATION_LLM_MODEL = os.getenv("VALUATION_LLM_MODEL", "llama-3.3-70b-versatile")
VALUATION_TEMPERATURE = float(os.getenv("VALUATION_TEMPERATURE", "0.1"))

# --- Secrets ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# --- Logging ---
logger = logging.getLogger("rag_practice")


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logger for the app."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
