"""End-to-end flow for one customer message, with a trace of every step.

Why a deterministic orchestration rather than a fully autonomous agent: the sequence
guardrails -> router -> specialised agent -> output checks is fixed in code. Each turn is
predictable, testable and bounded in cost (typically 2-3 model calls), and the model is used
only where language understanding is needed.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

from assistant import actions
from assistant.agents import run_agent
from assistant.bank_api import BankAPI, BankUnavailableError
from assistant.guardrails import check_input, check_output
from assistant.knowledge import KnowledgeBase
from assistant.router import route
from assistant.session import SessionContext
from assistant.tools import ToolExecutor

UNAVAILABLE = "Le service est momentanément indisponible, un conseiller peut vous aider."
CLARIFY = ("Je ne suis pas sûr d'avoir bien compris. Pouvez-vous préciser votre demande ? Je peux répondre "
           "à vos questions sur nos services, consulter vos comptes, cartes et agence, ou bloquer une carte.")
OUT_OF_SCOPE = ("Je suis l'assistant de votre banque et je ne peux pas vous aider sur ce sujet. Je peux "
                "répondre à vos questions sur nos services, vos comptes et vos cartes.")
PENDING_REMINDER = ("Une demande est en attente : « {summary} ». Merci de la confirmer ou de l'annuler "
                    "avec les boutons avant de continuer.")
HANDOFF = "Je vous mets en relation avec un conseiller. Résumé transmis : {summary}"
GREETING = ("Je suis l'assistant de votre banque. Je peux répondre à vos questions sur nos services, "
            "consulter vos comptes, cartes et agence, ou bloquer une carte. Que puis-je faire pour vous ?")


@dataclass
class AssistantTurn:
    answer: str
    trace: dict = field(default_factory=dict)
    pending_action: actions.PendingAction | None = None


@contextmanager
def _timed(trace: dict, step: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        trace["latency_ms"][step] = round((time.perf_counter() - start) * 1000, 1)


def _handoff_summary(session: SessionContext, text: str) -> str:
    """Built by code (no extra model call): the last customer messages, already masked."""
    asked = [m["content"] for m in session.history if m["role"] == "user"][-2:] + [text]
    return " / ".join(f"« {q[:120]} »" for q in asked)


class Orchestrator:
    def __init__(self, llm, bank: BankAPI, kb: KnowledgeBase | None = None):
        self.llm, self.bank = llm, bank
        self.executor = ToolExecutor(bank, kb or KnowledgeBase())

    def handle_message(self, user_text: str, session: SessionContext) -> AssistantTurn:
        trace, start, calls = {"latency_ms": {}}, time.perf_counter(), self.llm.calls
        with _timed(trace, "input_guardrails"):
            verdict = check_input(user_text)
        trace["input_guardrail"] = asdict(verdict)
        if not verdict.allowed:  # blocked before any model call: attacks cost zero tokens
            return self._finish(verdict.message_to_user, trace, session, start, calls)

        pending = session.pending_action
        if pending and not pending.is_expired():
            trace["pending_action_gate"] = "reminder_sent"
            return self._finish(PENDING_REMINDER.format(summary=pending.summary), trace, session, start, calls)
        session.pending_action = None  # an expired action is dropped

        text = verdict.sanitized_text
        try:
            answer = self._route_and_answer(text, session, trace)
        except Exception as exc:  # bank outage or model/API failure: never show a stack trace
            trace["error"] = f"{type(exc).__name__}: {exc}"
            answer = UNAVAILABLE
        session.history += [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]
        return self._finish(answer, trace, session, start, calls)

    def _route_and_answer(self, text: str, session: SessionContext, trace: dict) -> str:
        history = session.recent_history()
        with _timed(trace, "router"):
            decision = route(self.llm, text, history)
        trace["router"] = asdict(decision)
        if decision.intent == "clarify":
            return CLARIFY
        if decision.intent == "greeting":  # fixed answer: no agent call for small talk
            return GREETING
        if decision.intent == "out_of_scope":
            return OUT_OF_SCOPE
        if decision.intent == "human":
            return HANDOFF.format(summary=_handoff_summary(session, text))

        with _timed(trace, "agent"):
            result = run_agent(decision.intent, self.llm, self.executor, session, text, history)
        trace["agent"], trace["tool_calls"] = decision.intent, result.tool_calls
        with _timed(trace, "output_guardrails"):
            # action_executed is always False here: writes only happen in confirm_pending().
            verdict = check_output(result.answer, result.tool_results, action_executed=False,
                                   agent=decision.intent)
        trace["output_guardrail"] = {"allowed": verdict.allowed, "category": verdict.category,
                                     "ungrounded_amounts": verdict.ungrounded_amounts}
        if not verdict.allowed:
            trace["output_guardrail"]["rejected_answer"] = result.answer
        return verdict.answer

    def confirm_pending(self, session: SessionContext) -> AssistantTurn:
        """Triggered by the UI button only: the model has no path to this method."""
        trace, start, calls = {"latency_ms": {}}, time.perf_counter(), self.llm.calls
        try:
            with _timed(trace, "confirmation_gate"):
                result = actions.confirm(session, self.bank)
            trace["strong_auth"], trace["execution"] = "simulated_ok", result
            answer = (f"Votre carte {result['card_type']} se terminant par {result['last4']} est bloquée. "
                      f"Référence de l'opération : {result['reference']}.")
        except actions.ActionError as exc:
            trace["error"], answer = str(exc), str(exc)
        except BankUnavailableError as exc:
            trace["error"] = f"BankUnavailableError: {exc}"
            answer = f"{UNAVAILABLE} Votre demande reste en attente : vous pouvez réessayer."
        session.history.append({"role": "assistant", "content": answer})
        return self._finish(answer, trace, session, start, calls)

    def cancel_pending(self, session: SessionContext) -> AssistantTurn:
        answer = actions.cancel(session)
        session.history.append({"role": "assistant", "content": answer})
        return self._finish(answer, {"latency_ms": {}, "cancelled": True}, session, time.perf_counter(), self.llm.calls)

    def _finish(self, answer, trace, session, start, calls_before) -> AssistantTurn:
        trace["latency_ms"]["total"] = round((time.perf_counter() - start) * 1000, 1)
        trace["model_calls"] = self.llm.calls - calls_before
        pending = session.pending_action
        trace["pending_action"] = pending.summary if pending else None
        return AssistantTurn(answer=answer, trace=trace, pending_action=pending)
