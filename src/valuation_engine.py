from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from src.vectorstore import FaissVectorStore
from src.investor_profiles import InvestorProfileStore
from src.valuation_inputs import ValuationInputs, ValuationInputsStore

# --- LLM ---
def _call_llm(prompt: str, model: str, temperature: float, groq_api_key: str) -> str:
    try:
        from langchain_groq import ChatGroq
        from langchain_core.messages import HumanMessage
    except Exception as e:
        raise RuntimeError(
            "Missing langchain_groq dependencies. Install/ensure your environment has "
            "`langchain-groq` and `langchain-core`, or replace _call_llm() with your own client."
        ) from e

    llm = ChatGroq(api_key=groq_api_key, model=model, temperature=temperature)
    resp = llm.invoke([HumanMessage(content=prompt)])
    return (resp.content or "").strip()


VALUATION_PROMPT_TEMPLATE = """
You are evaluating a company’s intrinsic value strictly using Warren Buffett’s investment principles.

This is a valuation task, not a general explanation.

You must follow the required process exactly. Do not skip steps. Do not guess missing data.

INVESTOR POLICY (authoritative):
{investor_profile}

AUTHORITATIVE INPUTS (do not hallucinate):
- Current share price: {price}
- Shares outstanding: {shares}
- Cash and equivalents: {cash}
- Total debt: {debt}
- Trailing free cash flow or owner earnings proxy: {fcf}

RETRIEVED COMPANY EVIDENCE (cite from this):
{context}

REQUIRED PROCESS:

Step 1 — Input validation
If any required input is missing, unreliable, or clearly estimated, STOP and refuse to perform valuation. Explain what is missing and why valuation is not possible.
If cash is 0 because cash_and_equivalents was missing, you must explicitly state that cash was unavailable and net cash adjustments are conservative/incomplete.

Step 2 — Business quality assessment
Using the retrieved company documents and the investor policy, assess:
- Economic moat
- Durability of competitive advantage
- Management quality and capital allocation discipline

All claims must be supported by cited evidence from the company documents.

Step 3 — Owner earnings reasoning
Evaluate whether reported free cash flow is a reasonable proxy for owner earnings.
Discuss maintenance capex, reinvestment needs, cyclicality, and capital intensity.
Do not invent numbers. Adjustments must be qualitative unless explicitly provided.

Step 4 — Conservative assumptions
Select a conservative long-term growth range justified by business quality.
Select a conservative discount rate consistent with the investor policy and margin of safety.
Explicitly justify both assumptions using the retrieved company evidence.

Step 5 — Intrinsic value range
Estimate a conservative LOW and HIGH intrinsic value per share.
Never provide a single point estimate.

Step 6 — Market comparison
Compare the intrinsic value range to the current market price.
State whether the market price implies pessimism, optimism, or reasonable expectations.

Step 7 — Uncertainty and failure modes
List at least three specific factors that could make this valuation wrong.
Include business risk, competitive risk, and capital allocation risk.

OUTPUT FORMAT (must follow exactly):

Business Quality Summary:

Owner Earnings Assessment:

Key Assumptions:
- Growth:
- Discount rate:

Intrinsic Value Range (per share):
- Conservative low:
- Conservative high:

Comparison to Current Price:

What Could Prove This Wrong:

RULES (non-negotiable):
- Never output a single intrinsic value.
- Never hallucinate financial inputs.
- If inputs are missing, refuse valuation.
- All qualitative claims must be supported by cited documents.
""".strip()


@dataclass(frozen=True)
class ValuationResult:
    investor: str
    raw_text: str
    low: Optional[str]
    high: Optional[str]
    stance: Optional[str]


class ValuationEngine:
    def __init__(
        self,
        vectorstore: FaissVectorStore,
        profiles: InvestorProfileStore,
        inputs_store: ValuationInputsStore,
        groq_api_key: str,
        llm_model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.1,
    ) -> None:
        self.vs = vectorstore
        self.profiles = profiles
        self.inputs_store = inputs_store
        self.groq_api_key = groq_api_key
        self.llm_model = llm_model
        self.temperature = temperature

    def _build_context(self, ticker: str, user_question: str, top_k: int = 6) -> str:
        # Retrieve from the COMPANY vectorstore (FAISS index)
        # We bias retrieval with ticker in the query to reduce cross-company bleed.
        q = f"[{ticker.upper()}] {user_question}"
        results = self.vs.query(q, top_k=top_k)

        # Format with citations
        lines: List[str] = []
        for r in results:
            md = (r.get("metadata") or {})
            text = (md.get("text") or "").strip()
            source = md.get("source") or md.get("file_path") or "unknown_source"
            page = md.get("page")
            if page is not None:
                cite = f"[{source} p.{page}]"
            else:
                cite = f"[{source}]"
            if text:
                lines.append(f"{cite} {text}")

        return "\n\n".join(lines) if lines else "(No relevant context retrieved.)"

    # --- Step 4 guardrail: post-validate the model output ---
    def _validate_output(self, output: str) -> None:
        required_markers = [
            "Business Quality Summary:",
            "Owner Earnings Assessment:",
            "Key Assumptions:",
            "Intrinsic Value Range (per share):",
            "Comparison to Current Price:",
            "What Could Prove This Wrong:",
            "Conservative low:",
            "Conservative high:",
            "- Growth:",
            "- Discount rate:",
        ]
        missing = [m for m in required_markers if m not in output]
        if missing:
            raise ValueError(f"Valuation output violated required structure. Missing: {missing}")

    def _extract_key_fields(self, output: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        low = None
        high = None
        stance = None

        m_low = re.search(r"Conservative low:\s*(.+)", output)
        m_high = re.search(r"Conservative high:\s*(.+)", output)
        if m_low:
            low = m_low.group(1).strip()
        if m_high:
            high = m_high.group(1).strip()

        # stance: take the first non-empty line after "Comparison to Current Price:"
        m_cmp = re.search(r"Comparison to Current Price:\s*\n(.+)", output)
        if m_cmp:
            stance = m_cmp.group(1).strip()

        return low, high, stance

    def valuate_single(self, ticker: str, investor: str, user_question: str) -> ValuationResult:
        # --- Step 4 guardrail: pre-validate inputs (refuse before calling LLM) ---
        vi: ValuationInputs = self.inputs_store.load(ticker)
        profile = self.profiles.load_profile(investor)
        context = self._build_context(ticker, user_question)

        prompt = VALUATION_PROMPT_TEMPLATE.format(
            investor_profile=profile,
            price=vi.price,
            shares=vi.shares,
            cash=vi.cash,
            debt=vi.debt,
            fcf=vi.fcf,
            context=context,
        )

        out = _call_llm(
            prompt=prompt,
            model=self.llm_model,
            temperature=self.temperature,
            groq_api_key=self.groq_api_key,
        )

        # --- Step 4 guardrail: post-validate output ---
        self._validate_output(out)

        low, high, stance = self._extract_key_fields(out)
        if low is None or high is None:
            raise ValueError("Valuation output missing low/high range after validation (unexpected).")

        return ValuationResult(investor=investor, raw_text=out, low=low, high=high, stance=stance)

    def valuate(
        self,
        ticker: str,
        investors: List[str],
        user_question: str,
        mode: str,
    ) -> Dict[str, object]:
        if mode == "single":
            inv = investors[0]
            res = self.valuate_single(ticker, inv, user_question)
            return {
                "mode": "single",
                "ticker": ticker.upper(),
                "investor": inv,
                "valuation": res.raw_text,
            }

        # comparison mode: run each investor, then format short snapshots
        results: List[ValuationResult] = []
        for inv in investors:
            results.append(self.valuate_single(ticker, inv, user_question))

        comparison_text = self._format_comparison(ticker, results)
        return {
            "mode": "comparison",
            "ticker": ticker.upper(),
            "investors": investors,
            "comparison": comparison_text,
        }

    def _format_comparison(self, ticker: str, results: List[ValuationResult]) -> str:
        # Keep it short by design.
        # Focus line is fixed per investor (avoid making the LLM summarize itself again).
        focus_map = {
            "buffett": "Focus: durability, owner earnings, margin of safety.",
            "munger": "Focus: incentives, avoidance of stupidity, robustness.",
            "lynch": "Focus: business clarity, earnings trajectory, balance sheet.",
        }

        lines: List[str] = []
        lines.append("Valuation perspectives (examples):")
        lines.append(f"Ticker: {ticker.upper()}")
        lines.append("")

        for r in results:
            focus = focus_map.get(r.investor, "Focus: investor-specific policy.")
            lines.append(f"{r.investor.title()}:")
            lines.append(f"- {focus}")
            lines.append(f"- Intrinsic value range: {r.low} – {r.high}")
            if r.stance:
                lines.append(f"- Price read: {r.stance}")
            lines.append("- Biggest risk: see full valuation for details.")
            lines.append("")

        lines.append('Note: Say "do a full valuation in [investor] style" for a deeper analysis.')
        return "\n".join(lines).strip()
