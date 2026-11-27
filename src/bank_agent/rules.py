"""Deterministic policy rules.

The LLM decides *which* rule applies and explains the outcome; the arithmetic (days since posting,
thresholds, duplicate detection) is done here in code, where it can be unit-tested and audited.
Each threshold carries the policy section it comes from, so results can be cited.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from decimal import Decimal
from typing import Literal

from bank_agent.core_banking.client import Card, Customer, Transaction

Category = Literal["unauthorised", "duplicate_charge", "goods_not_received", "incorrect_amount"]
CATEGORIES: tuple[str, ...] = ("unauthorised", "duplicate_charge", "goods_not_received", "incorrect_amount")

FILING_WINDOW_DAYS = 60  # POL-CARD-DSP-007 §4.1
UNAUTHORISED_WINDOW_DAYS = 120  # §4.2
PROVISIONAL_CREDIT_LIMIT = Decimal("5000")  # §5.1(3), §5.2
MAX_DISPUTES_12M = 3  # §5.1(4)
DUPLICATE_WINDOW_DAYS = 3  # §3.2

LATE_FEE = Decimal("300")  # GL-CARD-FEE-002 §2.1
LATE_FEE_MAX_DAYS_LATE = 7  # §2.2(2)


@dataclass
class Eligibility:
    txn_id: str
    category: str
    disputed_amount: Decimal
    days_since_posting: int
    filing_window_days: int
    within_window: bool
    good_standing: bool
    disputes_last_12m: int
    provisional_credit_allowed: bool
    requires_supervisor: bool
    max_credit: Decimal
    required_role: str
    duplicate_of: list[str] = field(default_factory=list)
    actions_required: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["disputed_amount"] = str(self.disputed_amount)
        d["max_credit"] = str(self.max_credit)
        return d


def find_duplicates(txn: Transaction, history: list[Transaction]) -> list[str]:
    return [
        t.txn_id
        for t in history
        if t.txn_id != txn.txn_id
        and t.merchant == txn.merchant
        and t.amount == txn.amount
        and abs((t.posted - txn.posted).days) <= DUPLICATE_WINDOW_DAYS
    ]


def assess_dispute(
    *,
    txn: Transaction,
    card: Card,
    customer: Customer,
    category: str,
    history: list[Transaction],
    today: date,
    disputed_amount: Decimal | None = None,
) -> Eligibility:
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {CATEGORIES}")
    amount = disputed_amount if disputed_amount is not None else txn.amount
    reasons: list[str] = []
    actions: list[str] = []

    window = UNAUTHORISED_WINDOW_DAYS if category == "unauthorised" else FILING_WINDOW_DAYS
    days = (today - txn.posted).days
    within = days <= window
    ref = "§4.2" if category == "unauthorised" else "§4.1"
    reasons.append(
        f"Posted {days} days ago; filing window is {window} days ({ref}): "
        + ("within window." if within else "outside window.")
    )

    good = card.in_good_standing
    reasons.append(
        f"Card status {card.status}, {card.days_past_due} days past due: "
        + ("good standing (§2)." if good else "NOT in good standing (§2).")
    )

    duplicates: list[str] = []
    if category == "duplicate_charge":
        duplicates = find_duplicates(txn, history)
        reasons.append(
            f"Duplicate check (§3.2): matching postings {duplicates}."
            if duplicates
            else "Duplicate check (§3.2): no matching posting within 3 days, duplicate NOT confirmed."
        )
    if category == "unauthorised":
        actions.append("block_card")
        reasons.append("Unauthorised category: card must be blocked before continuing (§3.1).")
    if category == "incorrect_amount" and disputed_amount is None:
        reasons.append("Incorrect amount: only the difference may be disputed; agreed amount needed (§3.4, §6).")

    if amount > txn.amount:
        amount = txn.amount
        reasons.append("Disputed amount capped at the posted amount (§5.4).")

    few_disputes = customer.disputes_last_12m < MAX_DISPUTES_12M
    if not few_disputes:
        reasons.append(f"{customer.disputes_last_12m} disputes in last 12 months: escalate to supervisor (§5.1, §10).")

    duplicate_ok = category != "duplicate_charge" or bool(duplicates)
    base_ok = within and good and few_disputes and duplicate_ok
    over_limit = amount > PROVISIONAL_CREDIT_LIMIT
    allowed = base_ok and not over_limit
    supervisor = over_limit or not few_disputes
    if base_ok and over_limit:
        reasons.append(
            f"Amount above HKD {PROVISIONAL_CREDIT_LIMIT:,}: provisional credit needs supervisor approval (§5.2)."
        )

    return Eligibility(
        txn_id=txn.txn_id,
        category=category,
        disputed_amount=amount,
        days_since_posting=days,
        filing_window_days=window,
        within_window=within,
        good_standing=good,
        disputes_last_12m=customer.disputes_last_12m,
        provisional_credit_allowed=allowed,
        requires_supervisor=supervisor,
        max_credit=amount if (allowed or (base_ok and over_limit)) else Decimal("0"),
        required_role="supervisor" if supervisor else "officer",
        duplicate_of=duplicates,
        actions_required=actions,
        reasons=reasons,
    )


def assess_late_fee_waiver(*, customer: Customer, card: Card, days_late: int) -> dict:
    reasons = []
    ok_history = customer.fee_waivers_last_12m == 0
    reasons.append(f"{customer.fee_waivers_last_12m} waivers in last 12 months (GL-CARD-FEE-002 §2.2(1)).")
    ok_days = days_late <= LATE_FEE_MAX_DAYS_LATE
    reasons.append(f"Payment {days_late} days late; limit {LATE_FEE_MAX_DAYS_LATE} days (§2.2(2)).")
    ok_standing = card.status == "A"
    allowed = ok_history and ok_days and ok_standing
    return {
        "waiver_allowed": allowed,
        "fee_amount": str(LATE_FEE),
        "required_role": "officer",
        "reasons": reasons,
    }
