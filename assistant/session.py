"""Per-conversation state owned by the code, never by the model.

Why it matters: `customer_id` comes from the authenticated session (here a simulated
login). Tools read it from here, so no prompt, however crafted, can make the assistant act
on behalf of another customer.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from assistant import config

if TYPE_CHECKING:
    from assistant.actions import PendingAction


@dataclass
class SessionContext:
    customer_id: str
    auth_level: Literal["logged_in", "strong"] = "logged_in"
    pending_action: PendingAction | None = None
    conversation_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    # Only masked user text and final answers are kept: never raw tool payloads.
    history: list[dict] = field(default_factory=list)
    # One structured event per turn (blocked ones included), used for the adviser hand-off.
    events: list[dict] = field(default_factory=list)

    def recent_history(self, n: int = config.HISTORY_MESSAGES) -> list[dict]:
        return self.history[-n:]
