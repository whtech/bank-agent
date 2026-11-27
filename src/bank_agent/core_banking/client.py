"""Adapter between the agent and the legacy core card system.

Responsibilities that belong here, not in the LLM:
- authentication, timeouts and retries with backoff on host-unavailable responses
- parsing pipe-delimited records into typed models (cents -> Decimal, YYYYMMDD -> date)
- idempotency keys so a retried credit is never posted twice
- masking: full card numbers never leave the core system
"""

from __future__ import annotations

import time
from datetime import date, datetime
from decimal import Decimal

import httpx
from pydantic import BaseModel

from bank_agent.config import Settings


class CoreBankingError(RuntimeError):
    def __init__(self, rc: str, message: str):
        super().__init__(f"core system RC={rc}: {message}")
        self.rc = rc


class Customer(BaseModel):
    customer_id: str
    name: str
    segment: str
    customer_since: date
    email: str
    disputes_last_12m: int
    fee_waivers_last_12m: int


class Card(BaseModel):
    card_id: str
    customer_id: str
    masked_pan: str
    status: str  # A = active, B = blocked
    days_past_due: int

    @property
    def in_good_standing(self) -> bool:
        return self.status == "A" and self.days_past_due <= 30


class Transaction(BaseModel):
    txn_id: str
    card_id: str
    posted: date
    currency: str
    amount: Decimal
    merchant: str
    status: str


class Adjustment(BaseModel):
    adj_id: str
    txn_id: str
    amount: Decimal
    adj_type: str
    replayed: bool


def _date(s: str) -> date:
    return datetime.strptime(s, "%Y%m%d").date()


def _money(cents: str) -> Decimal:
    return (Decimal(int(cents)) / 100).quantize(Decimal("0.01"))


class CoreBankingClient:
    RETRYABLE = {"91"}

    def __init__(self, http: httpx.Client, api_key: str, retries: int = 3, backoff: float = 0.2):
        self._http = http
        self._key = api_key
        self._retries = retries
        self._backoff = backoff

    @classmethod
    def from_settings(cls, settings: Settings, core_state=None) -> CoreBankingClient:
        if settings.core_base_url == "inproc":
            from fastapi.testclient import TestClient

            from bank_agent.core_banking.legacy_app import CoreState, create_app

            state = core_state or CoreState.from_seed(settings.seed_file, settings.today())
            http = TestClient(create_app(state, settings.core_api_key))
        else:
            http = httpx.Client(base_url=settings.core_base_url, timeout=5.0)
        return cls(http, settings.core_api_key)

    # -- transport --------------------------------------------------------------------------------
    def _call(self, method: str, path: str, **kwargs) -> list[list[str]]:
        last: CoreBankingError | None = None
        for attempt in range(self._retries):
            resp = self._http.request(method, path, headers={"X-Api-Key": self._key}, **kwargs)
            resp.raise_for_status()
            head, *lines = resp.text.strip().splitlines()
            rc = head.removeprefix("RC=")
            records = [line.split("|") for line in lines]
            if rc == "00":
                return records
            message = records[0][1] if records and len(records[0]) > 1 else "unknown error"
            last = CoreBankingError(rc, message)
            if rc not in self.RETRYABLE:
                raise last
            time.sleep(self._backoff * (2**attempt))
        assert last is not None
        raise last

    # -- inquiries --------------------------------------------------------------------------------
    def get_customer(self, customer_id: str) -> Customer:
        (r,) = self._call("GET", "/legacy/v1/CUSTINQ", params={"cust": customer_id})
        return Customer(
            customer_id=r[1],
            name=r[2],
            segment=r[3],
            customer_since=_date(r[4]),
            email=r[5],
            disputes_last_12m=int(r[6]),
            fee_waivers_last_12m=int(r[7]),
        )

    def get_cards(self, customer_id: str) -> list[Card]:
        rows = self._call("GET", "/legacy/v1/CARDINQ", params={"cust": customer_id})
        return [
            Card(card_id=r[1], customer_id=r[2], masked_pan=r[3], status=r[4], days_past_due=int(r[5])) for r in rows
        ]

    def get_transactions(self, card_id: str, days: int = 180) -> list[Transaction]:
        rows = self._call("GET", "/legacy/v1/TXNHIST", params={"card": card_id, "days": days})
        return [
            Transaction(
                txn_id=r[1],
                card_id=r[2],
                posted=_date(r[3]),
                currency=r[4],
                amount=_money(r[5]),
                merchant=r[6],
                status=r[7],
            )
            for r in rows
        ]

    # -- money movement (only ever called after human approval) ------------------------------------
    def post_adjustment(
        self, card_id: str, txn_id: str, amount: Decimal, adj_type: str, approver: str, idem_key: str
    ) -> Adjustment:
        (r,) = self._call(
            "POST",
            "/legacy/v1/CRADJ",
            data={
                "card": card_id,
                "txn": txn_id,
                "amount_cents": int(amount * 100),
                "adj_type": adj_type,
                "approver": approver,
                "idem_key": idem_key,
            },
        )
        return Adjustment(adj_id=r[1], txn_id=r[2], amount=_money(r[3]), adj_type=r[4], replayed=r[5] == "DUP")

    def block_card(self, card_id: str) -> None:
        self._call("POST", "/legacy/v1/CARDBLK", data={"card": card_id})
