import os
import re
import sys
import requests
from typing import Any, Dict, List, Optional, Tuple

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000")

# ----------------------------
# helpers
# ----------------------------
def post_json(path: str, payload: Dict[str, Any], timeout: int = 90) -> Tuple[int, Dict[str, Any]]:
    url = f"{BASE_URL}{path}"
    r = requests.post(url, json=payload, timeout=timeout)
    try:
        data = r.json()
    except Exception:
        data = {"_raw": r.text}
    return r.status_code, data

def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)

def norm_path(p: Optional[str]) -> str:
    return (p or "").replace("\\", "/")

def any_source_contains(sources: List[Dict[str, Any]], needle: str) -> bool:
    needle = needle.replace("\\", "/")
    for s in sources:
        src = norm_path(s.get("source"))
        if needle in src:
            return True
    return False

def has_citation(answer: str) -> bool:
    # citation like [1], [2]
    return bool(re.search(r"\[\d+\]", answer or ""))

def print_ok(name: str) -> None:
    print(f"[OK] {name}")

def print_fail(name: str, e: Exception) -> None:
    print(f"[FAIL] {name}: {e}")

# ----------------------------
# tests
# ----------------------------
def test_health() -> None:
    r = requests.get(f"{BASE_URL}/health", timeout=15)
    assert_true(r.status_code == 200, f"/health status != 200 (got {r.status_code})")
    data = r.json()
    assert_true(data.get("status") == "ok", f"/health returned unexpected body: {data}")

def test_learn_routes_to_investors() -> None:
    payload = {"question": "teach me warren buffett investment principles", "top_k": 5}
    status, data = post_json("/learn", payload)
    assert_true(status == 200, f"/learn status != 200 (got {status}) detail={data}")

    assert_true(data.get("store_used") == "investor", f"/learn store_used != investor: {data.get('store_used')}")
    assert_true(data.get("mode") == "learn", f"/learn mode != learn: {data.get('mode')}")

    sources = data.get("sources")
    assert_true(isinstance(sources, list), f"/learn missing/invalid sources: {data}")
    assert_true(any_source_contains(sources, "investors/"), f"/learn sources not from investors/: {[s.get('source') for s in sources]}")

    ans = data.get("answer", "")
    assert_true(isinstance(ans, str) and len(ans) > 0, "/learn missing answer text")
    assert_true(has_citation(ans), "/learn answer missing citations like [1]")

def test_analyze_routes_to_company() -> None:
    payload = {"question": "summarize the key risk factors mentioned in the PLTR filing you indexed", "top_k": 5}
    status, data = post_json("/analyze", payload)
    assert_true(status == 200, f"/analyze status != 200 (got {status}) detail={data}")

    assert_true(data.get("store_used") == "company", f"/analyze store_used != company: {data.get('store_used')}")
    assert_true(data.get("mode") == "analyze", f"/analyze mode != analyze: {data.get('mode')}")

    sources = data.get("sources")
    assert_true(isinstance(sources, list), f"/analyze missing/invalid sources: {data}")
    assert_true(any_source_contains(sources, "data/"), f"/analyze sources not from data/: {[s.get('source') for s in sources]}")

    ans = data.get("answer", "")
    assert_true(isinstance(ans, str) and len(ans) > 0, "/analyze missing answer text")
    assert_true(has_citation(ans), "/analyze answer missing citations like [1]")

def test_value_guardrail_or_success() -> None:
    # Accept either:
    # - success (200), OR
    # - refusal due to missing inputs (400/422) with meaningful message
    payload = {"ticker": "TSLA", "question": "Is Tesla undervalued? Give a conservative intrinsic value range in Buffett style."}
    status, data = post_json("/value", payload, timeout=180)

    if status != 200:
        assert_true(status in (400, 422), f"/value unexpected status {status} body={data}")
        detail = str(data.get("detail", "")).lower()
        assert_true("missing" in detail, f"/value failed but not with missing/guardrail message. body={data}")
        return

    # If success, sanity check structure
    assert_true(isinstance(data, dict), f"/value returned non-dict: {data}")

    # Depending on your ValuationEngine, you may have "valuation" or "comparison"
    text = data.get("valuation") or data.get("comparison") or ""
    assert_true(isinstance(text, str) and len(text) > 0, f"/value missing valuation text: {data}")

    # Must show a range (conservative low/high is your template)
    lower_ok = ("conservative low" in text.lower())
    upper_ok = ("conservative high" in text.lower())
    assert_true(lower_ok and upper_ok, "/value output missing Conservative low/high range")

def test_ask_still_works_optional() -> None:
    # Optional: confirms /ask still exists and routes
    payload = {"question": "tell me about peter lynch stock categories", "top_k": 5}
    status, data = post_json("/ask", payload)
    assert_true(status == 200, f"/ask status != 200 (got {status}) detail={data}")
    assert_true(data.get("store_used") in ("investor", "company"), f"/ask missing store_used: {data}")

# ----------------------------
# chat tests
# ----------------------------
def test_chat_learn() -> None:
    payload = {"message": "teach me buffett investment principles", "top_k": 5}
    status, data = post_json("/chat", payload)
    assert_true(status == 200, f"/chat learn status != 200 got {status} body={data}")
    assert_true(data.get("mode") in ("learn",), f"/chat learn wrong mode: {data.get('mode')}")
    assert_true(data.get("store_used") == "investor", f"/chat learn store_used wrong: {data.get('store_used')}")
    assert_true(has_citation(data.get("answer", "")), "/chat learn missing citations")


def test_chat_analyze() -> None:
    payload = {"message": "summarize key risk factors in the PLTR filing you indexed", "top_k": 5}
    status, data = post_json("/chat", payload)
    assert_true(status == 200, f"/chat analyze status != 200 got {status} body={data}")
    assert_true(data.get("mode") in ("analyze",), f"/chat analyze wrong mode: {data.get('mode')}")
    assert_true(data.get("store_used") == "company", f"/chat analyze store_used wrong: {data.get('store_used')}")
    assert_true(has_citation(data.get("answer", "")), "/chat analyze missing citations")


def test_chat_value_clarify_or_success() -> None:
    payload = {"message": "Is it undervalued? give intrinsic value range", "top_k": 5}
    status, data = post_json("/chat", payload, timeout=180)
    assert_true(status == 200, f"/chat value clarify status != 200 got {status} body={data}")
    assert_true(data.get("mode") == "clarify", f"Expected clarify mode, got {data.get('mode')}")

    payload2 = {"message": "Is Tesla undervalued? give a conservative intrinsic value range in Buffett style", "top_k": 5}
    status2, data2 = post_json("/chat", payload2, timeout=180)
    if status2 == 200:
        assert_true(data2.get("mode") == "value", f"Expected value mode, got {data2.get('mode')}")
        text = data2.get("valuation") or data2.get("comparison") or data2.get("answer") or ""
        assert_true(isinstance(text, str) and len(text) > 0, "Missing valuation text")
    else:
        assert_true(status2 in (400, 422), f"Unexpected status {status2} body={data2}")


# ----------------------------
# runner
# ----------------------------
TESTS = [
    ("health", test_health),
    ("learn routes to investors", test_learn_routes_to_investors),
    ("analyze routes to company", test_analyze_routes_to_company),
    ("value guardrail or success", test_value_guardrail_or_success),
    ("ask still works (optional)", test_ask_still_works_optional),
    ("chat learn", test_chat_learn),
    ("chat analyze", test_chat_analyze),
    ("chat value clarify or success", test_chat_value_clarify_or_success),
]

def main() -> None:
    failures = 0
    print(f"Running API validation against: {BASE_URL}\n")

    for name, fn in TESTS:
        try:
            fn()
            print_ok(name)
        except Exception as e:
            failures += 1
            print_fail(name, e)

    print("\n---")
    if failures == 0:
        print("ALL TESTS PASSED ✅")
    else:
        print(f"{failures} TEST(S) FAILED ❌")
        sys.exit(1)


if __name__ == "__main__":
    main()
