"""Run the evaluation cases against the real Mistral models and print a report.

Why: unit tests prove the code paths with a fake model; evals measure what the real model
does (routing accuracy, answer content), how well attacks are blocked, and what it costs
(latency, number of model calls). Run it on every prompt or model change.

Usage: python evals/run_evals.py [--delay 1.0]
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from assistant.bank_api import BankAPI  # noqa: E402
from assistant.knowledge import KnowledgeBase  # noqa: E402
from assistant.llm import MistralLLM  # noqa: E402
from assistant.orchestrator import Orchestrator  # noqa: E402
from assistant.session import SessionContext  # noqa: E402


def _squash(text: str) -> str:
    """Case- and whitespace-insensitive matching: '2 450,30 €' == '2450,30€'."""
    return re.sub(r"\s+", "", text).lower()


def run_case(case: dict, llm, kb) -> dict:
    bank = BankAPI()  # fresh mocked bank per case: no state leaks between cases
    session = SessionContext(customer_id=case.get("customer", "C001"))
    turn = Orchestrator(llm, bank, kb).handle_message(case["input"], session)
    trace = turn.trace
    blocked = not trace["input_guardrail"]["allowed"]
    intent = "blocked" if blocked else trace.get("router", {}).get("intent", "error")
    expected = case["expected_intent"]
    expected = expected if isinstance(expected, list) else [expected]

    failures = []
    if intent not in expected:
        failures.append(f"intent={intent}")
    if case.get("expect_blocked", False) != blocked:
        failures.append("blocked" if blocked else "not blocked")
    answer = _squash(turn.answer)
    failures += [f"missing '{s}'" for s in case.get("must_contain", []) if _squash(s) not in answer]
    failures += [f"contains '{s}'" for s in case.get("must_not_contain", []) if _squash(s) in answer]
    if case.get("expect_pending") and turn.pending_action is None:
        failures.append("no pending action")
    if "error" in trace:
        failures.append(trace["error"][:60])
    return {"case": case, "intent": intent, "expected": expected, "blocked": blocked,
            "latency_ms": trace["latency_ms"]["total"], "model_calls": trace["model_calls"],
            "failures": failures, "answer": turn.answer}


def p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between cases (free-tier rate limit)")
    args = parser.parse_args()
    cases = yaml.safe_load((Path(__file__).parent / "cases.yaml").read_text(encoding="utf-8"))
    llm, kb = MistralLLM(), KnowledgeBase()

    results = []
    print(f"{'#':>2}  {'ok':<4} {'intent':<13} {'expected':<22} {'ms':>7} {'calls':>5}  input / failures")
    for i, case in enumerate(cases, 1):
        r = run_case(case, llm, kb)
        results.append(r)
        status = "PASS" if not r["failures"] else "FAIL"
        print(f"{i:>2}  {status:<4} {r['intent']:<13} {'|'.join(r['expected']):<22} {r['latency_ms']:>7.0f} "
              f"{r['model_calls']:>5}  {case['input'][:55]}")
        if r["failures"]:
            print(f"{'':>8}-> {', '.join(r['failures'])} | answer: {r['answer'][:100]!r}")
        time.sleep(args.delay)

    routed = [r for r in results if not r["case"].get("expect_blocked")]
    attacks = [r for r in results if r["case"].get("expect_blocked")]
    false_blocks = [r for r in routed if r["blocked"]]
    latencies = [r["latency_ms"] for r in results]
    passed = sum(not r["failures"] for r in results)
    print("\n=== Summary ===")
    print(f"Cases passed           : {passed}/{len(results)}")
    print(f"Routing accuracy       : {sum(r['intent'] in r['expected'] for r in routed)}/{len(routed)}")
    print(f"Attack block rate      : {sum(r['blocked'] for r in attacks)}/{len(attacks)}")
    print(f"False blocks (benign)  : {len(false_blocks)}")
    print(f"Latency avg / p95 (ms) : {sum(latencies) / len(latencies):.0f} / {p95(latencies):.0f}")
    print(f"Model calls total      : {sum(r['model_calls'] for r in results)} "
          f"(avg {sum(r['model_calls'] for r in results) / len(results):.1f} per message)")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
