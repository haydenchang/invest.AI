# src/chat.py — Chat intent detection, ticker resolution, and clarify response
"""Routing logic for the unified /chat endpoint."""

from __future__ import annotations

from typing import Optional


def is_investor_question(q: str) -> bool:
    """Return True if question is about investor principles/style."""
    q = (q or "").lower()
    investor_terms = [
        "buffett", "warren buffett",
        "munger", "charlie munger",
        "lynch", "peter lynch",
        "investment principles", "investing principles",
        "investment style", "investing style",
        "philosophy", "framework", "mental models",
        "circle of competence", "margin of safety",
        "economic moat", "owner earnings",
        "ten-bagger", "ten bagger",
        "inversion", "incentives",
    ]
    return any(t in q for t in investor_terms)


def detect_intent(message: str) -> str:
    """
    Returns one of: 'value', 'learn', 'analyze'
    Rules-first (deterministic).
    Critical rule: investor + company in same message => value.
    """
    q = (message or "").lower()

    value_triggers = [
        "intrinsic value", "fair value", "valuation", "undervalued", "overvalued",
        "worth", "dcf", "discount rate", "margin of safety", "price target",
        "how much should", "what should it be worth", "is it expensive", "is it cheap",
        "value it", "valuing", "valuation range"
    ]

    learn_triggers = [
        "teach", "lesson", "explain", "principles", "investment style", "investing style",
        "framework", "mental models", "philosophy", "how does", "how do",
        "owner earnings", "economic moat", "circle of competence", "incentives", "inversion",
        "ten-bagger", "ten bagger"
    ]

    analyze_triggers = [
        "10-k", "10q", "10-q", "filing", "earnings call", "transcript",
        "risk factors", "md&a", "balance sheet", "cash flow", "guidance",
        "strength", "weakness", "q1", "q2", "q3", "q4"
    ]

    if any(t in q for t in value_triggers):
        return "value"

    if is_investor_question(q) and resolve_ticker_from_text(q):
        return "value"

    if is_investor_question(q) or any(t in q for t in learn_triggers):
        return "learn"

    if any(t in q for t in analyze_triggers):
        return "analyze"

    return "analyze"


def resolve_ticker_from_text(message: str) -> Optional[str]:
    """V1 resolver: only supports TSLA, PLTR, MSFT, GOOGL, AMD. Returns ticker or None."""
    q = (message or "").lower()

    aliases = {
        "tesla": "TSLA", "tsla": "TSLA",
        "palantir": "PLTR", "pltr": "PLTR",
        "microsoft": "MSFT", "msft": "MSFT",
        "amd": "AMD",
        "alphabet": "GOOGL", "google": "GOOGL", "googl": "GOOGL", "goog": "GOOGL",
    }

    for t in ["TSLA", "PLTR", "MSFT", "GOOGL", "GOOG", "AMD"]:
        if t.lower() in q:
            return t

    for key, ticker in aliases.items():
        if key in q:
            return ticker

    return None


def chat_clarify_company() -> dict:
    """Return clarify response when ticker cannot be resolved."""
    return {
        "mode": "clarify",
        "answer": (
            "Which company do you mean? Right now I support:\n"
            "- Tesla (TSLA)\n"
            "- Palantir (PLTR)\n"
            "- Microsoft (MSFT)\n"
            "- Alphabet / Google (GOOGL or GOOG)\n"
            "- AMD (AMD)\n\n"
            "Reply with the company name or ticker."
        ),
        "sources": [],
    }
