"""Tools the agent can call.

Design rules:
- Least privilege: every tool is scoped to the customer of the current case.
- Read tools return facts as numbered evidence the model must cite; the IDs are assigned by the tool node.
- There is no tool that moves money. ``propose_action`` only records a proposal, validated against the
  deterministic rules; execution happens later, after a human approves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from bank_agent.core_banking.client import CoreBankingClient, CoreBankingError
from bank_agent.rag.retriever import PolicyRetriever
from bank_agent.rules import CATEGORIES, assess_dispute, assess_late_fee_waiver


def hkd(amount: Decimal | str) -> str:
    return f"HKD {Decimal(amount):,.2f}"


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOL_SCHEMAS = [
    _schema(
        "get_customer_profile",
        "Get the case customer's profile from the core system, including disputes "
        "and fee waivers in the last 12 months.",
        {"customer_id": {"type": "string"}},
        ["customer_id"],
    ),
    _schema(
        "list_cards",
        "List the case customer's cards with status and days past due.",
        {"customer_id": {"type": "string"}},
        ["customer_id"],
    ),
    _schema(
        "get_card_transactions",
        "Get posted transactions for one of the customer's cards.",
        {"card_id": {"type": "string"}, "days": {"type": "integer", "description": "Look-back, default 180"}},
        ["card_id"],
    ),
    _schema(
        "search_policy",
        "Search the bank's policies and procedures. Use specific queries, e.g. "
        "'filing window unauthorised transaction' or 'provisional credit above HKD 5,000'. Call several times "
        "for different questions.",
        {"query": {"type": "string"}},
        ["query"],
    ),
    _schema(
        "check_dispute_eligibility",
        "Run the deterministic dispute rules for one transaction: filing window, "
        "good standing, duplicate detection, provisional-credit limit and approver role. Always call this "
        "before proposing a credit.",
        {
            "card_id": {"type": "string"},
            "txn_id": {"type": "string"},
            "category": {"type": "string", "enum": list(CATEGORIES)},
            "disputed_amount_hkd": {"type": "number", "description": "Only for incorrect_amount: the difference"},
        },
        ["card_id", "txn_id", "category"],
    ),
    _schema(
        "check_late_fee_waiver",
        "Check whether a late payment fee can be waived.",
        {"card_id": {"type": "string"}, "days_late": {"type": "integer"}},
        ["card_id", "days_late"],
    ),
    _schema(
        "propose_action",
        "Propose an action for human approval. This does NOT execute anything. "
        "Allowed types: provisional_credit (needs a prior eligibility check), fee_waiver, block_card.",
        {
            "action_type": {"type": "string", "enum": ["provisional_credit", "fee_waiver", "block_card"]},
            "card_id": {"type": "string"},
            "txn_id": {"type": "string"},
            "amount_hkd": {"type": "number"},
            "reason": {"type": "string"},
        },
        ["action_type", "card_id", "reason"],
    ),
]


@dataclass
class ToolResult:
    content: str  # shown to the model; "{ref}" placeholders are replaced with evidence IDs
    evidence: list[dict] = field(default_factory=list)  # each: {"kind": "fact"|"policy", "label", "content"}
    updates: dict[str, Any] = field(default_factory=dict)
    error: bool = False


class Toolbox:
    def __init__(self, core: CoreBankingClient, retriever: PolicyRetriever, today: date):
        self.core = core
        self.retriever = retriever
        self.today = today

    def run(self, name: str, args: dict, state: dict) -> ToolResult:
        handler = getattr(self, f"_t_{name}", None)
        if handler is None:
            return ToolResult(f"Unknown tool '{name}'.", error=True)
        try:
            return handler(state=state, **args)
        except CoreBankingError as e:
            return ToolResult(f"Core system error: {e}. Tell the staff member; do not guess the data.", error=True)
        except (TypeError, ValueError, InvalidOperation) as e:
            return ToolResult(f"Invalid arguments for {name}: {e}", error=True)

    # -- scoping -----------------------------------------------------------------------------------
    def _own_card(self, state: dict, card_id: str):
        for card in self.core.get_cards(state["customer_id"]):
            if card.card_id == card_id.upper():
                return card
        raise ValueError(f"card {card_id} does not belong to case customer {state['customer_id']}")

    def _check_customer(self, state: dict, customer_id: str) -> None:
        if customer_id.upper() != state["customer_id"]:
            raise ValueError(f"access is limited to the case customer {state['customer_id']}")

    # -- read tools ----------------------------------------------------------------------------------
    def _t_get_customer_profile(self, state: dict, customer_id: str) -> ToolResult:
        self._check_customer(state, customer_id)
        c = self.core.get_customer(customer_id)
        text = (
            f"Customer {c.customer_id} {c.name}, segment {c.segment}, customer since {c.customer_since}, "
            f"disputes in last 12 months: {c.disputes_last_12m}, fee waivers in last 12 months: "
            f"{c.fee_waivers_last_12m}"
        )
        return ToolResult("{ref} " + text, [{"kind": "fact", "label": f"customer {c.customer_id}", "content": text}])

    def _t_list_cards(self, state: dict, customer_id: str) -> ToolResult:
        self._check_customer(state, customer_id)
        lines, evidence = [], []
        for k in self.core.get_cards(customer_id):
            text = (
                f"Card {k.card_id} {k.masked_pan}, status {k.status} ({'active' if k.status == 'A' else 'blocked'}), "
                f"{k.days_past_due} days past due, good standing: {'yes' if k.in_good_standing else 'no'}"
            )
            evidence.append({"kind": "fact", "label": f"card {k.card_id}", "content": text})
            lines.append("{ref} " + text)
        return ToolResult("\n".join(lines), evidence)

    def _t_get_card_transactions(self, state: dict, card_id: str, days: int = 180) -> ToolResult:
        self._own_card(state, card_id)
        lines, evidence = [], []
        for t in self.core.get_transactions(card_id, days):
            text = (
                f"Transaction {t.txn_id} on card {t.card_id}: posted {t.posted}, {hkd(t.amount)}, "
                f"merchant {t.merchant}, status {t.status}"
            )
            evidence.append({"kind": "fact", "label": f"txn {t.txn_id}", "content": text})
            lines.append("{ref} " + text)
        return ToolResult("\n".join(lines) or "No transactions in the period.", evidence)

    def _t_search_policy(self, state: dict, query: str) -> ToolResult:
        lines, evidence = [], []
        for hit in self.retriever.search(query, k=4):
            c = hit.chunk
            text = f"{c.citation} ({c.heading_path}): {c.text}"
            evidence.append({"kind": "policy", "label": c.citation, "content": text})
            lines.append("{ref} " + text)
        return ToolResult("\n\n".join(lines), evidence)

    def _t_check_dispute_eligibility(
        self, state: dict, card_id: str, txn_id: str, category: str, disputed_amount_hkd: float | None = None
    ) -> ToolResult:
        card = self._own_card(state, card_id)
        customer = self.core.get_customer(state["customer_id"])
        history = self.core.get_transactions(card.card_id, 180)
        txn = next((t for t in history if t.txn_id == txn_id.upper()), None)
        if txn is None:
            raise ValueError(f"transaction {txn_id} not found on card {card_id}")
        amount = Decimal(str(disputed_amount_hkd)) if disputed_amount_hkd is not None else None
        e = assess_dispute(
            txn=txn,
            card=card,
            customer=customer,
            category=category,
            history=history,
            today=self.today,
            disputed_amount=amount,
        )
        text = (
            f"Eligibility for {e.txn_id} ({e.category}): within filing window: {'yes' if e.within_window else 'no'} "
            f"({e.days_since_posting} of {e.filing_window_days} days); good standing: "
            f"{'yes' if e.good_standing else 'no'}; provisional credit allowed without supervisor: "
            f"{'yes' if e.provisional_credit_allowed else 'no'}; maximum credit {hkd(e.max_credit)}; "
            f"approver role required: {e.required_role}"
            + (f"; duplicate of {', '.join(e.duplicate_of)}" if e.duplicate_of else "")
            + (f"; required actions: {', '.join(e.actions_required)}" if e.actions_required else "")
            + ". Reasons: "
            + " ".join(e.reasons)
        )
        eligibility = dict(state.get("eligibility") or {})
        eligibility[e.txn_id] = e.to_dict()
        return ToolResult(
            "{ref} " + text,
            [{"kind": "fact", "label": f"eligibility {e.txn_id}", "content": text}],
            {"eligibility": eligibility},
        )

    def _t_check_late_fee_waiver(self, state: dict, card_id: str, days_late: int) -> ToolResult:
        card = self._own_card(state, card_id)
        r = assess_late_fee_waiver(
            customer=self.core.get_customer(state["customer_id"]), card=card, days_late=int(days_late)
        )
        text = (
            f"Late fee waiver for card {card.card_id}: allowed: {'yes' if r['waiver_allowed'] else 'no'}; "
            f"fee {hkd(r['fee_amount'])}; approver role: {r['required_role']}. Reasons: " + " ".join(r["reasons"])
        )
        return ToolResult(
            "{ref} " + text,
            [{"kind": "fact", "label": f"fee waiver {card.card_id}", "content": text}],
            {"fee_waiver": {card.card_id: r}},
        )

    # -- proposal (no execution) -----------------------------------------------------------------------
    def _t_propose_action(
        self,
        state: dict,
        action_type: str,
        card_id: str,
        reason: str,
        txn_id: str | None = None,
        amount_hkd: float | None = None,
    ) -> ToolResult:
        self._own_card(state, card_id)
        proposals = list(state.get("proposals") or [])
        amount = Decimal(str(amount_hkd)).quantize(Decimal("0.01")) if amount_hkd is not None else Decimal("0")

        if action_type == "provisional_credit":
            e = (state.get("eligibility") or {}).get((txn_id or "").upper())
            if not e:
                return ToolResult("Rejected: run check_dispute_eligibility for this transaction first.", error=True)
            if Decimal(e["max_credit"]) <= 0:
                return ToolResult("Rejected: the eligibility check does not allow a provisional credit.", error=True)
            if amount <= 0 or amount > Decimal(e["max_credit"]):
                return ToolResult(
                    f"Rejected: amount must be between HKD 0.01 and {hkd(e['max_credit'])} (§5.4).", error=True
                )
            role = e["required_role"]
        elif action_type == "fee_waiver":
            w = (state.get("fee_waiver") or {}).get(card_id.upper())
            if not w or not w["waiver_allowed"]:
                return ToolResult("Rejected: run check_late_fee_waiver first; the waiver must be allowed.", error=True)
            amount, role = Decimal(w["fee_amount"]), w["required_role"]
        elif action_type == "block_card":
            amount, role = Decimal("0"), "officer"
        else:
            return ToolResult(f"Rejected: unknown action type {action_type}.", error=True)

        proposal = {
            "action_type": action_type,
            "card_id": card_id.upper(),
            "txn_id": (txn_id or "").upper() or None,
            "amount": str(amount),
            "required_role": role,
            "reason": reason,
        }
        proposals = [
            p for p in proposals if not (p["action_type"] == action_type and p["txn_id"] == proposal["txn_id"])
        ]
        proposals.append(proposal)
        return ToolResult(
            f"Proposal recorded for human approval: {action_type} {hkd(amount) if amount else ''} "
            f"(approver role: {role}). Nothing has been executed.",
            updates={"proposals": proposals},
        )
