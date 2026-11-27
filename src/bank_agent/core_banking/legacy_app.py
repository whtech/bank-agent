"""A mock legacy core card system.

It deliberately behaves like an older host system rather than a modern API:
pipe-delimited records, amounts in zero-padded cents, YYYYMMDD dates, status codes and
"RC=" response codes. The agent never talks to it directly; it goes through the adapter
in ``client.py``, which is where the integration work lives.
"""

from __future__ import annotations

import json
import random
import threading
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from fastapi import FastAPI, Form, Header, Query
from fastapi.responses import PlainTextResponse

RC_OK = "00"
RC_NOT_FOUND = "14"
RC_INVALID = "30"
RC_UNAVAILABLE = "91"
RC_AUTH = "63"


def _ymd(d: date) -> str:
    return d.strftime("%Y%m%d")


def mask_pan(pan: str) -> str:
    return f"{pan[:4]}{'*' * (len(pan) - 8)}{pan[-4:]}"


@dataclass
class CoreState:
    today: date
    customers: dict = field(default_factory=dict)
    cards: dict = field(default_factory=dict)
    transactions: dict = field(default_factory=dict)
    adjustments: dict = field(default_factory=dict)  # idempotency key -> record
    failure_rate: float = 0.0  # used in tests to simulate an unreliable host
    lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def from_seed(cls, seed_file: Path, today: date) -> CoreState:
        seed = json.loads(seed_file.read_text())
        state = cls(today=today)
        for c in seed["customers"]:
            state.customers[c["customer_id"]] = dict(c, since=today - timedelta(days=c["since_days_ago"]))
        for k in seed["cards"]:
            state.cards[k["card_id"]] = dict(k)
        for t in seed["transactions"]:
            state.transactions[t["txn_id"]] = dict(
                t, posted=today - timedelta(days=t["posted_days_ago"]), status="POSTED"
            )
        return state


def create_app(state: CoreState, api_key: str) -> FastAPI:
    app = FastAPI(title="Mock legacy core card system", docs_url=None, redoc_url=None)

    def reply(rc: str, lines: list[str] | None = None) -> PlainTextResponse:
        body = "\n".join([f"RC={rc}", *(lines or [])])
        return PlainTextResponse(body)

    def guard(key: str | None) -> PlainTextResponse | None:
        if key != api_key:
            return reply(RC_AUTH, ["ERR|AUTHENTICATION FAILED"])
        if state.failure_rate and random.random() < state.failure_rate:
            return reply(RC_UNAVAILABLE, ["ERR|HOST TEMPORARILY UNAVAILABLE"])
        return None

    @app.get("/legacy/v1/CUSTINQ")
    def customer_inquiry(cust: str = Query(...), x_api_key: str | None = Header(None)):
        if err := guard(x_api_key):
            return err
        c = state.customers.get(cust.upper())
        if not c:
            return reply(RC_NOT_FOUND, ["ERR|CUSTOMER NOT FOUND"])
        return reply(
            RC_OK,
            [
                f"CUST|{c['customer_id']}|{c['name']}|{c['segment']}|{_ymd(c['since'])}|{c['email']}"
                f"|{c['disputes_last_12m']:02d}|{c['fee_waivers_last_12m']:02d}"
            ],
        )

    @app.get("/legacy/v1/CARDINQ")
    def card_inquiry(cust: str = Query(...), x_api_key: str | None = Header(None)):
        if err := guard(x_api_key):
            return err
        cards = [k for k in state.cards.values() if k["customer_id"] == cust.upper()]
        if not cards:
            return reply(RC_NOT_FOUND, ["ERR|NO CARDS"])
        return reply(
            RC_OK,
            [
                f"CARD|{k['card_id']}|{k['customer_id']}|{mask_pan(k['pan'])}|{k['status']}|{k['days_past_due']:03d}"
                for k in cards
            ],
        )

    @app.get("/legacy/v1/TXNHIST")
    def transaction_history(card: str = Query(...), days: int = Query(180), x_api_key: str | None = Header(None)):
        if err := guard(x_api_key):
            return err
        if card.upper() not in state.cards:
            return reply(RC_NOT_FOUND, ["ERR|CARD NOT FOUND"])
        since = state.today - timedelta(days=days)
        rows = sorted(
            (t for t in state.transactions.values() if t["card_id"] == card.upper() and t["posted"] >= since),
            key=lambda t: t["posted"],
            reverse=True,
        )
        return reply(
            RC_OK,
            [
                f"TXN|{t['txn_id']}|{t['card_id']}|{_ymd(t['posted'])}|{t['currency']}|{t['amount_cents']:012d}"
                f"|{t['merchant']}|{t['status']}"
                for t in rows
            ],
        )

    @app.post("/legacy/v1/CRADJ")
    def credit_adjustment(
        card: str = Form(...),
        txn: str = Form(...),
        amount_cents: int = Form(...),
        adj_type: str = Form(...),
        approver: str = Form(...),
        idem_key: str = Form(...),
        x_api_key: str | None = Header(None),
    ):
        if err := guard(x_api_key):
            return err
        with state.lock:
            if idem_key in state.adjustments:  # replay: return the original result, do not post twice
                a = state.adjustments[idem_key]
                return reply(RC_OK, [f"ADJ|{a['adj_id']}|{a['txn']}|{a['amount_cents']:012d}|{a['adj_type']}|DUP"])
            t = state.transactions.get(txn.upper())
            if not t or t["card_id"] != card.upper():
                return reply(RC_NOT_FOUND, ["ERR|TXN NOT FOUND FOR CARD"])
            if adj_type not in {"PROV", "REFD", "FEEW"} or not 0 < amount_cents <= t["amount_cents"]:
                return reply(RC_INVALID, ["ERR|INVALID ADJUSTMENT"])
            adj_id = f"A{len(state.adjustments) + 1:05d}"
            state.adjustments[idem_key] = dict(
                adj_id=adj_id, txn=txn.upper(), amount_cents=amount_cents, adj_type=adj_type, approver=approver
            )
            t["status"] = "DISPUTED"
        return reply(RC_OK, [f"ADJ|{adj_id}|{txn.upper()}|{amount_cents:012d}|{adj_type}|NEW"])

    @app.post("/legacy/v1/CARDBLK")
    def block_card(card: str = Form(...), x_api_key: str | None = Header(None)):
        if err := guard(x_api_key):
            return err
        k = state.cards.get(card.upper())
        if not k:
            return reply(RC_NOT_FOUND, ["ERR|CARD NOT FOUND"])
        k["status"] = "B"
        return reply(RC_OK, [f"BLK|{k['card_id']}|B"])

    return app
