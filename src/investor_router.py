from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Literal, Optional

Mode = Literal["single", "comparison"]

@dataclass(frozen=True)
class InvestorRoute:
    mode: Mode
    investors: List[str]  # canonical keys like ["buffett"] or ["buffett","lynch"]

# minimal alias map (expand later)
_INVESTOR_ALIASES = {
    "buffett": ["buffett", "warren buffett", "warren"],
    "munger": ["munger", "charlie munger", "charlie"],
    "lynch": ["lynch", "peter lynch", "peter"],
}

DEFAULT_INVESTORS = ["buffett", "lynch"]  # keep 2 by default (cleaner UX)


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def detect_investor(query: str) -> Optional[str]:
    """Return canonical investor key if user explicitly mentions one, else None."""
    q = _normalize(query)
    for canonical, aliases in _INVESTOR_ALIASES.items():
        for a in aliases:
            # word-boundary-ish matching
            if re.search(rf"(^|[^a-z]){re.escape(a)}([^a-z]|$)", q):
                return canonical
    return None


def route_investors(query: str, default_investors: Optional[List[str]] = None) -> InvestorRoute:
    """Rules-based router: if investor named -> single; else -> comparison defaults."""
    inv = detect_investor(query)
    if inv:
        return InvestorRoute(mode="single", investors=[inv])

    defaults = default_investors or DEFAULT_INVESTORS
    return InvestorRoute(mode="comparison", investors=list(defaults))
