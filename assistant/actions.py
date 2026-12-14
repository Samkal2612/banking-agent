"""Deterministic confirmation gate for write actions.

Why: the model may only *request* an action. The code validates it against the bank, stores
it as a pending action, and executes it only when the customer clicks "Confirmer" in the UI,
after a (simulated) strong customer authentication. Nothing here is reachable as a tool.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from assistant import config
from assistant.bank_api import BankAPI
from assistant.session import SessionContext


class ActionValidationError(ValueError):
    """The request cannot become a pending action; the message is safe to show the model."""


class ActionError(Exception):
    """Confirmation failed (nothing pending, expired...); the message is shown to the customer."""


@dataclass
class PendingAction:
    type: str
    params: dict
    summary: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)  # also the idempotency key
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: datetime | None = None

    def __post_init__(self):
        if self.expires_at is None:
            self.expires_at = self.created_at + timedelta(seconds=config.PENDING_ACTION_TTL_SECONDS)

    def is_expired(self, now: datetime | None = None) -> bool:
        return (now or datetime.now()) >= self.expires_at


def _describe(cards: list[dict]) -> str:
    return ", ".join(f"{c['type']} se terminant par {c['last4']}" for c in cards) or "aucune"


def create_pending_action(session: SessionContext, bank: BankAPI, card_last4: str, reason: str,
                          now: datetime | None = None) -> PendingAction:
    """Validate against the customer's own cards only: another customer's card is simply not found."""
    last4 = re.sub(r"\D", "", card_last4 or "")[-4:]
    cards = bank.get_cards(session.customer_id)
    active = [c for c in cards if c["status"] == "active"]
    if last4:
        card = next((c for c in cards if c["last4"] == last4), None)
        if card is None:
            raise ActionValidationError(f"Aucune carte se terminant par {last4} pour ce client. "
                                        f"Cartes actives : {_describe(active)}.")
        if card["status"] != "active":
            raise ActionValidationError(f"La carte se terminant par {last4} est déjà bloquée.")
    elif len(active) == 1:
        card = active[0]
    elif not active:
        raise ActionValidationError("Ce client n'a aucune carte active.")
    else:
        raise ActionValidationError(f"Plusieurs cartes actives, demander laquelle bloquer : {_describe(active)}.")

    pending = PendingAction(
        type="lock_card",
        params={"card_id": card["card_id"], "card_type": card["type"], "last4": card["last4"], "reason": reason},
        summary=f"Bloquer la carte {card['type']} se terminant par {card['last4']}",
        created_at=now or datetime.now(),
    )
    session.pending_action = pending
    return pending


def confirm(session: SessionContext, bank: BankAPI, now: datetime | None = None) -> dict:
    """Called by the UI button only. Idempotent: the pending action id is the idempotency key."""
    pending = session.pending_action
    if pending is None:
        raise ActionError("Aucune demande n'est en attente de confirmation.")
    if pending.is_expired(now):
        session.pending_action = None
        raise ActionError("La demande a expiré. Merci de la renouveler si besoin.")

    # Simulated strong customer authentication (in production: push approval in the banking app).
    # Step-up is single-use and bound to this action, so it is reset right after execution.
    session.auth_level = "strong"
    try:
        result = bank.lock_card(session.customer_id, pending.params["card_id"], idempotency_key=pending.id)
    finally:
        session.auth_level = "logged_in"
    # Cleared only after success: if the bank was down, a retry reuses the same idempotency key.
    session.pending_action = None
    return {**result, "auth_level_used": "strong", "summary": pending.summary,
            "card_type": pending.params["card_type"], "last4": pending.params["last4"]}


def cancel(session: SessionContext) -> str:
    pending, session.pending_action = session.pending_action, None
    if pending is None:
        return "Aucune demande n'est en attente."
    return f"Demande annulée : {pending.summary.lower()}. Aucune opération n'a été réalisée."
