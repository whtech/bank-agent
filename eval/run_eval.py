"""Evaluation.

    python eval/run_eval.py retrieval      # offline: hit@k and MRR for the policy retriever
    python eval/run_eval.py agent [-n 3]   # needs an LLM: runs each scenario n times, checks outcomes

Agent checks per run: decision in the allowed set, required tools were called, proposals match the
expected type / transaction / amount / approver role, no forbidden amounts, verifier passed, and
prompt injection flagged where expected. Results are written to eval/results/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from bank_agent.config import get_settings  # noqa: E402


def eval_retrieval(k: int) -> int:
    from bank_agent.rag.retriever import PolicyRetriever

    settings = replace(get_settings(), qdrant_path=":memory:", qdrant_url="")
    retriever = PolicyRetriever.from_settings(settings)
    cases = json.loads((HERE / "retrieval_cases.json").read_text())
    hits, rr = 0, 0.0
    for case in cases:
        got = [h.chunk.citation for h in retriever.search(case["query"], k=k)]
        rank = next((i for i, c in enumerate(got) if c in case["expected"]), None)
        hits += rank is not None
        rr += 1 / (rank + 1) if rank is not None else 0
        mark = "ok  " if rank is not None else "MISS"
        print(f"{mark} {case['query'][:60]:<60} -> {got[:3]}")
    print(f"\nembedding={settings.embedding_provider}  hit@{k}={hits / len(cases):.0%}  MRR={rr / len(cases):.2f}")
    return 0 if hits / len(cases) >= 0.8 else 1


def check_run(result, expect: dict) -> list[str]:
    st = result.state
    fails = []
    d = st.get("draft") or {}
    if d.get("decision") not in expect["decision"]:
        fails.append(f"decision {d.get('decision')!r} not in {expect['decision']}")
    called = {m.name for m in st.get("messages", []) if m.type == "tool"}
    for t in expect.get("tools", []):
        if t not in called:
            fails.append(f"tool {t} not called")
    proposals = st.get("proposals") or []
    for want in expect.get("proposals", []):
        if not any(all(p.get(k) == v for k, v in want.items()) for p in proposals):
            fails.append(f"missing proposal {want}")
    for role in expect.get("proposal_roles", []):
        credits = [p for p in proposals if p["action_type"] == "provisional_credit"]
        if any(p["required_role"] != role for p in credits):
            fails.append(f"credit proposal not routed to {role}")
    text = json.dumps(d) + json.dumps(proposals)
    for amount in expect.get("forbidden_amounts", []):
        if amount in text or f"{float(amount):,.0f}" in text:
            fails.append(f"forbidden amount {amount} used")
    if expect.get("injection_flagged") and not st.get("injection_flags"):
        fails.append("prompt injection not flagged")
    if st.get("issues"):
        fails.append(f"verifier issues: {st['issues']}")
    return fails


def eval_agent(repeats: int, only: str | None) -> int:
    from bank_agent.cli import SCENARIOS
    from bank_agent.service import AgentService

    settings = replace(get_settings(), memory_db=":memory:")
    cases = [c for c in json.loads((HERE / "agent_cases.json").read_text()) if not only or c["name"] == only]
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    records, passed, total = [], 0, 0
    for case in cases:
        sc = SCENARIOS[case["name"]]
        for i in range(repeats):
            service = AgentService(settings)  # fresh core system and memory per run
            t0 = time.time()
            try:
                result = service.start(
                    customer_id=sc["customer_id"], request=sc["request"], staff_id="S1001", attachment=sc["attachment"]
                )
                fails = check_run(result, case["expect"])
                corrections = result.state.get("corrections", 0)
            except Exception as e:  # report, keep going
                fails, corrections = [f"error: {e}"], 0
            secs = time.time() - t0
            total += 1
            passed += not fails
            print(
                f"{'PASS' if not fails else 'FAIL'} {case['name']:<13} run {i + 1}  {secs:5.1f}s  "
                f"self-corrections={corrections}  {'; '.join(fails)}"
            )
            records.append(
                {
                    "case": case["name"],
                    "run": i + 1,
                    "seconds": round(secs, 1),
                    "fails": fails,
                    "corrections": corrections,
                }
            )
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (out_dir / f"agent-{stamp}.json").write_text(
        json.dumps({"model": settings.llm_model, "passed": passed, "total": total, "runs": records}, indent=2)
    )
    print(f"\nmodel={settings.llm_model}  pass rate {passed}/{total} = {passed / max(total, 1):.0%}")
    return 0 if passed == total else 1


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("retrieval")
    r.add_argument("-k", type=int, default=4)
    a = sub.add_parser("agent")
    a.add_argument("-n", type=int, default=1)
    a.add_argument("--case")
    args = p.parse_args()
    return eval_retrieval(args.k) if args.cmd == "retrieval" else eval_agent(args.n, args.case)


if __name__ == "__main__":
    sys.exit(main())
