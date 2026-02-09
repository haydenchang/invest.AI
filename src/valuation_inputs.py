from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class ValuationInputs:
    ticker: str
    price: float
    shares: float
    cash: float
    debt: float
    fcf: float
    as_of: Optional[str] = None
    currency: Optional[str] = None


def _require(d: Dict[str, Any], path: str) -> Any:
    """
    Read nested key like 'market.price' from dict.
    Raises KeyError if missing.
    """
    cur: Any = d
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(path)
        cur = cur[part]
    return cur


def _to_float(v: Any, name: str) -> float:
    if v is None:
        raise ValueError(f"Missing required valuation input: {name} is null")
    try:
        return float(v)
    except Exception as e:
        raise ValueError(f"Valuation input '{name}' must be numeric. Got: {v!r}") from e


class ValuationInputsStore:
    """
    Supports BOTH formats:
    (A) Flat:
        { "price": ..., "shares": ..., "cash": ..., "debt": ..., "fcf": ... }
    (B) Nested (your current schema):
        market.price
        market.shares_outstanding
        balance_sheet.cash_and_equivalents
        balance_sheet.total_debt
        cash_flow.ttm_free_cash_flow
    """
    def __init__(self, inputs_dir: str = "valuation_inputs") -> None:
        base = Path(__file__).resolve().parent.parent
        self.inputs_dir = str(base / inputs_dir) if not os.path.isabs(inputs_dir) else inputs_dir

    def load(self, ticker: str) -> ValuationInputs:
        t = ticker.upper().strip()
        path = os.path.join(self.inputs_dir, f"{t}.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing valuation inputs file: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError(f"Valuation inputs must be a JSON object: {path}")

        # Detect schema: nested if "market" exists
        is_nested = "market" in data and isinstance(data.get("market"), dict)

        if is_nested:
            # Map from your nested schema
            price = _to_float(_require(data, "market.price"), "market.price")
            shares = _to_float(_require(data, "market.shares_outstanding"), "market.shares_outstanding")
            raw_cash = _require(data, "balance_sheet.cash_and_equivalents")
            cash = 0.0 if raw_cash is None else _to_float(raw_cash, "balance_sheet.cash_and_equivalents")
            debt = _to_float(_require(data, "balance_sheet.total_debt"), "balance_sheet.total_debt")
            fcf = _to_float(_require(data, "cash_flow.ttm_free_cash_flow"), "cash_flow.ttm_free_cash_flow")

            as_of = data.get("as_of")
            currency = data.get("currency")
        else:
            # Flat schema
            required = ["price", "shares", "cash", "debt", "fcf"]
            missing = [k for k in required if k not in data or data[k] is None]
            if missing:
                raise ValueError(f"Missing required valuation inputs for {t}: {missing}")

            price = _to_float(data["price"], "price")
            shares = _to_float(data["shares"], "shares")
            cash = _to_float(data["cash"], "cash")
            debt = _to_float(data["debt"], "debt")
            fcf = _to_float(data["fcf"], "fcf")

            as_of = data.get("as_of")
            currency = data.get("currency")

        # Basic sanity checks
        if price <= 0:
            raise ValueError(f"{t}: price must be > 0")
        if shares <= 0:
            raise ValueError(f"{t}: shares must be > 0")
        # fcf can be negative; allow it

        return ValuationInputs(
            ticker=t,
            price=price,
            shares=shares,
            cash=cash,
            debt=debt,
            fcf=fcf,
            as_of=as_of,
            currency=currency,
        )
