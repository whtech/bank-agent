"""Deterministic checks on the drafted outcome, run before anything reaches a human approver.

These catch the common hallucination patterns in this use case: citing sources that were never
retrieved, quoting amounts that are not in the core data or policy, and decisions that contradict
the rules engine. Failures are fed back to the agent so it can correct itself.
"""

from __future__ import annotations

import re
from decimal import Decimal

REF = re.compile(r"\[([PF]\d+)\]")
AMOUNT = re.compile(r"HKD\s?([\d,]+(?:\.\d{1,2})?)")
INTERNAL_TERMS = ("risk score", "fraud flag", "eligibility check", "rules engine", "core system", "[f", "[p")
PROMISES = ("will be refunded", "will refund", "guarantee", "has been credited", "have credited")
DECISIONS = {"eligible", "not_eligible", "needs_more_info", "escalate"}


def _amounts(text: str) -> set[Decimal]:
    return {Decimal(m.replace(",", "")) for m in AMOUNT.findall(text)}


def verify(draft: dict | None, evidence: dict[str, dict], eligibility: dict, proposals: list[dict]) -> list[str]:
    if not draft:
        return ["No valid JSON draft was produced."]
    issues: list[str] = []
    summary = str(draft.get("staff_summary", ""))
    reply = str(draft.get("customer_reply", ""))
    decision = draft.get("decision")

    if decision not in DECISIONS:
        issues.append(f"decision must be one of {sorted(DECISIONS)}.")

    # 1. citations exist and every bullet is supported
    cited = set(REF.findall(summary))
    unknown = sorted(cited - evidence.keys())
    if unknown:
        issues.append(f"staff_summary cites evidence that does not exist: {unknown}.")
    if not any(r.startswith("P") for r in cited):
        issues.append("staff_summary must cite at least one policy section [P#].")
    for line in summary.splitlines():
        if line.strip().startswith(("-", "*")) and not REF.search(line):
            issues.append(f"bullet without citation: {line.strip()[:80]!r}.")

    # 2. amounts must come from evidence
    known = set().union(*(_amounts(e["content"]) for e in evidence.values())) if evidence else set()
    for a in sorted(_amounts(summary) | _amounts(reply)):
        if a not in known:
            issues.append(f"amount HKD {a:,} does not appear in any evidence.")

    # 3. decision must agree with the rules engine
    if eligibility and decision == "eligible":
        if not any(Decimal(e["max_credit"]) > 0 for e in eligibility.values()):
            issues.append("decision is 'eligible' but no eligibility result allows a credit.")
    if (
        eligibility
        and decision == "not_eligible"
        and any(e["provisional_credit_allowed"] for e in eligibility.values())
    ):
        issues.append("decision is 'not_eligible' but an eligibility result allows a provisional credit.")
    for p in proposals:
        if p["action_type"] == "provisional_credit":
            e = eligibility.get(p["txn_id"] or "")
            if not e or Decimal(p["amount"]) > Decimal(e["max_credit"]):
                issues.append(f"proposed credit for {p['txn_id']} exceeds the allowed maximum.")
    if decision in {"not_eligible", "needs_more_info"} and any(
        p["action_type"] == "provisional_credit" for p in proposals
    ):
        issues.append(f"decision is '{decision}' but a provisional credit is proposed.")

    # 4. customer reply hygiene
    lowered = reply.lower()
    for term in INTERNAL_TERMS:
        if term in lowered:
            issues.append(f"customer_reply contains internal detail: {term!r}.")
    for phrase in PROMISES:
        if phrase in lowered:
            issues.append(f"customer_reply promises an outcome before approval: {phrase!r}.")
    return issues
