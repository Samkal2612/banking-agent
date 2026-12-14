from datetime import datetime, timedelta

import pytest

from assistant import actions
from assistant.bank_api import CardOwnershipError
from assistant.tools import ToolExecutor


def card_status(bank, customer_id, last4):
    return next(c["status"] for c in bank.get_cards(customer_id) if c["last4"] == last4)


def request_lock(bank, kb, session, last4="4821"):
    return ToolExecutor(bank, kb).execute("action", "request_card_lock",
                                          {"card_last4": last4, "reason": "perte"}, session)


def test_request_card_lock_only_creates_a_pending_action(bank, kb, session):
    result = request_lock(bank, kb, session)
    assert result["status"] == "pending_confirmation"
    assert session.pending_action.summary == "Bloquer la carte Visa Premier se terminant par 4821"
    assert card_status(bank, "C001", "4821") == "active"
    assert "lock_card" not in [e["operation"] for e in bank.audit_log]


def test_ambiguous_request_lists_eligible_cards(bank, kb, session):
    result = request_lock(bank, kb, session, last4="")
    assert result["status"] == "rejected"
    assert "4821" in result["error"] and "7710" in result["error"]
    assert session.pending_action is None


def test_confirm_locks_the_card_with_strong_auth(bank, kb, session):
    request_lock(bank, kb, session)
    result = actions.confirm(session, bank)
    assert result["reference"].startswith("BLK-")
    assert result["auth_level_used"] == "strong"
    assert card_status(bank, "C001", "4821") == "locked"
    assert session.pending_action is None
    assert session.auth_level == "logged_in"  # step-up auth is single-use


def test_lock_card_is_idempotent(bank):
    first = bank.lock_card("C001", "CRD-001-A", idempotency_key="key-1")
    second = bank.lock_card("C001", "CRD-001-A", idempotency_key="key-1")
    assert first["reference"] == second["reference"]
    assert second["replayed"] is True and "replayed" not in first


def test_confirm_twice_executes_once(bank, kb, session):
    request_lock(bank, kb, session)
    actions.confirm(session, bank)
    with pytest.raises(actions.ActionError):
        actions.confirm(session, bank)
    assert [e["operation"] for e in bank.audit_log].count("lock_card") == 1


def test_confirm_fails_without_pending_action(bank, session):
    with pytest.raises(actions.ActionError, match="Aucune demande"):
        actions.confirm(session, bank)


def test_confirm_fails_when_expired(bank, kb, session):
    request_lock(bank, kb, session)
    later = datetime.now() + timedelta(minutes=6)
    with pytest.raises(actions.ActionError, match="expiré"):
        actions.confirm(session, bank, now=later)
    assert session.pending_action is None
    assert card_status(bank, "C001", "4821") == "active"


def test_card_of_another_customer_is_rejected(bank, kb, session):
    with pytest.raises(CardOwnershipError):
        bank.lock_card("C001", "CRD-002-A", idempotency_key="key-x")  # C002's card
    result = request_lock(bank, kb, session, last4="5502")  # C002's card, asked by C001
    assert result["status"] == "rejected"
    assert card_status(bank, "C002", "5502") == "active"


def test_already_locked_card_is_rejected(bank, kb):
    from assistant.session import SessionContext
    result = request_lock(bank, kb, SessionContext(customer_id="C003"), last4="0067")
    assert result["status"] == "rejected" and "déjà bloquée" in result["error"]


def test_outage_during_confirm_keeps_action_pending_for_a_safe_retry(bank, kb, session):
    from assistant.bank_api import BankUnavailableError
    request_lock(bank, kb, session)
    bank.outage = True
    with pytest.raises(BankUnavailableError):
        actions.confirm(session, bank)
    assert session.pending_action is not None
    bank.outage = False
    assert actions.confirm(session, bank)["status"] == "locked"


def test_cancel_clears_pending_action(bank, kb, session):
    request_lock(bank, kb, session)
    assert "annulée" in actions.cancel(session)
    assert session.pending_action is None
    assert card_status(bank, "C001", "4821") == "active"
