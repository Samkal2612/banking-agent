"""Mock of a legacy core banking system: read APIs, one write API, audit log.

Why simulate latency and outages: legacy back-ends are slow and sometimes down; the
assistant must stay polite and truthful when that happens. Every call goes through a single
choke point (`_call`), the way an API gateway would sit in front of the real core.
"""
from __future__ import annotations

import copy
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from assistant import config
from assistant.guardrails import mask_data


class BankAPIError(Exception):
    """Business error the assistant can explain (unknown customer, card not owned...)."""


class CardOwnershipError(BankAPIError):
    pass


class BankUnavailableError(Exception):
    """Technical failure: deliberately NOT a BankAPIError so it is never fed back to the model."""


class BankAPI:
    def __init__(self, data_path: Path = config.DATA_DIR / "bank_data.json",
                 latency_ms: int = config.BANK_LATENCY_MS, outage: bool = config.BANK_OUTAGE):
        self._data = json.loads(Path(data_path).read_text(encoding="utf-8"))
        self.latency_ms = latency_ms
        self.outage = outage
        self.audit_log: list[dict] = []
        self._idempotency: dict[str, dict] = {}

    def customers(self) -> dict[str, str]:
        """Used only by the simulated login screen."""
        return {cid: c["display_name"] for cid, c in self._data["customers"].items()}

    # --- Read APIs -------------------------------------------------------------------
    def get_accounts(self, customer_id: str) -> list[dict]:
        return self._call(customer_id, "get_accounts", {},
                          lambda: copy.deepcopy(self._customer(customer_id)["accounts"]))

    def get_cards(self, customer_id: str) -> list[dict]:
        return self._call(customer_id, "get_cards", {},
                          lambda: copy.deepcopy(self._customer(customer_id)["cards"]))

    def get_branch(self, customer_id: str) -> dict:
        return self._call(customer_id, "get_branch", {}, lambda: copy.deepcopy(
            self._data["branches"][self._customer(customer_id)["branch_id"]]))

    # --- Write API -------------------------------------------------------------------
    def lock_card(self, customer_id: str, card_id: str, idempotency_key: str) -> dict:
        """Idempotent: a retried request with the same key returns the first result, no second write."""
        def execute() -> dict:
            if idempotency_key in self._idempotency:
                return {**self._idempotency[idempotency_key], "replayed": True}
            card = self._owned_card(customer_id, card_id)
            card["status"] = "locked"
            result = {"card_id": card_id, "status": "locked",
                      "reference": f"BLK-{uuid.uuid4().hex[:8].upper()}"}
            self._idempotency[idempotency_key] = result
            return dict(result)
        params = {"card_id": card_id, "idempotency_key": idempotency_key}
        return self._call(customer_id, "lock_card", params, execute)

    # --- Internals -------------------------------------------------------------------
    def _customer(self, customer_id: str) -> dict:
        customer = self._data["customers"].get(customer_id)
        if customer is None:
            raise BankAPIError(f"Unknown customer {customer_id}")
        return customer

    def _owned_card(self, customer_id: str, card_id: str) -> dict:
        for card in self._customer(customer_id)["cards"]:
            if card["card_id"] == card_id:
                return card
        raise CardOwnershipError("This card does not belong to the authenticated customer")

    def _call(self, customer_id: str, operation: str, params: dict, fn: Callable[[], Any]) -> Any:
        time.sleep(self.latency_ms / 1000)
        try:
            if self.outage:
                raise BankUnavailableError("Core banking unavailable (simulated outage)")
            result = fn()
        except Exception as exc:
            self._audit(customer_id, operation, params, "error", f"{type(exc).__name__}: {exc}")
            raise
        self._audit(customer_id, operation, params, "ok", result)
        return result

    def _audit(self, customer_id: str, operation: str, params: dict, status: str, result: Any) -> None:
        summary = f"{len(result)} item(s)" if isinstance(result, list) else result
        self.audit_log.append({
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "customer_id": customer_id, "operation": operation,
            "params": mask_data(params), "status": status, "result": mask_data(summary),
        })
