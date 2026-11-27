from decimal import Decimal

import pytest

from bank_agent.core_banking.client import CoreBankingClient, CoreBankingError
from tests.conftest import TODAY


def test_parses_legacy_records(core):
    customer = core.get_customer("C001")
    assert customer.name == "CHAN TAI MAN" and customer.disputes_last_12m == 0
    (card,) = core.get_cards("C001")
    assert card.masked_pan == "4111********1111" and card.in_good_standing
    txns = core.get_transactions("K001")
    assert txns[0].txn_id == "T1002"  # newest first
    assert txns[0].amount == Decimal("1580.00")
    assert (TODAY - txns[0].posted).days == 11


def test_full_card_number_never_returned(core):
    for card in core.get_cards("C001"):
        assert "2222" not in card.masked_pan


def test_unknown_customer_raises(core):
    with pytest.raises(CoreBankingError) as e:
        core.get_customer("C999")
    assert e.value.rc == "14"


def test_wrong_api_key_rejected(settings, core_state):
    bad = CoreBankingClient.from_settings(settings, core_state=core_state)
    bad._key = "wrong"
    with pytest.raises(CoreBankingError) as e:
        bad.get_customer("C001")
    assert e.value.rc == "63"


def test_retries_when_host_unavailable(core, core_state, monkeypatch):
    calls = {"n": 0}
    original = core._http.request

    def flaky(*args, **kwargs):
        calls["n"] += 1
        core_state.failure_rate = 1.0 if calls["n"] < 3 else 0.0
        return original(*args, **kwargs)

    monkeypatch.setattr(core._http, "request", flaky)
    core._backoff = 0
    assert core.get_customer("C001").customer_id == "C001"
    assert calls["n"] == 3


def test_adjustment_is_idempotent(core, core_state):
    a = core.post_adjustment("K001", "T1002", Decimal("1580"), "PROV", "S2001", "key-1")
    b = core.post_adjustment("K001", "T1002", Decimal("1580"), "PROV", "S2001", "key-1")
    assert a.adj_id == b.adj_id and not a.replayed and b.replayed
    assert len(core_state.adjustments) == 1


def test_adjustment_cannot_exceed_transaction(core):
    with pytest.raises(CoreBankingError) as e:
        core.post_adjustment("K001", "T1002", Decimal("99999"), "PROV", "S2001", "key-2")
    assert e.value.rc == "30"
