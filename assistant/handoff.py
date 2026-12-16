"""Structured hand-off ticket for a human adviser.

Why structured and built by code: the adviser needs facts (why the customer escalates, what
was refused, what failed, what was done), not a paraphrase. The ticket is built from events
logged on every turn, including blocked ones, which often explain the escalation. No model
call, so nothing can be invented. In production the ticket would be posted to the adviser's
CRM queue; here it is attached to the trace.
"""
from __future__ import annotations

from assistant.session import SessionContext

INTENT_LABELS = {
    "faq": "questions générales (FAQ)",
    "account": "consultation de ses comptes, cartes ou agence",
    "action": "blocage de carte",
}
REFUSAL_LABELS = {
    "transfer": "demande de virement",
    "investment_advice": "demande de conseil en investissement",
    "other_customer": "demande portant sur les données d'un tiers",
    "prompt_injection": "message bloqué (tentative de manipulation de l'assistant)",
}
CUSTOMER_MESSAGE = ("Je vous mets en relation avec un conseiller. Je lui transmets le contexte de "
                    "notre échange : vous n'aurez pas à tout répéter.")


def classify_turn(trace: dict) -> dict:
    """Reduce a turn's trace to one event; called by the orchestrator for every turn."""
    guard = trace.get("input_guardrail")
    event = {"text": guard["sanitized_text"]} if guard else {}
    if guard and not guard["allowed"]:
        return {**event, "kind": "refused", "category": guard["category"]}
    if "execution" in trace:
        return {"kind": "action_executed", "summary": trace["execution"]["summary"],
                "reference": trace["execution"]["reference"]}
    if trace.get("cancelled"):
        return {"kind": "action_cancelled"}
    if "error" in trace:
        return {**event, "kind": "error"}
    if "pending_action_gate" in trace:
        return {**event, "kind": "reminder"}
    intent = trace.get("router", {}).get("intent")
    output = trace.get("output_guardrail")
    if intent == "clarify" or (output and not output["allowed"]):
        return {**event, "kind": "unresolved", "intent": intent}
    return {**event, "kind": "answered", "intent": intent}


def _reason(events: list[dict]) -> str:
    """The most recent problem explains the escalation; otherwise the customer simply asked."""
    for e in reversed(events):
        if e["kind"] == "refused":
            return f"{REFUSAL_LABELS.get(e['category'], e['category'])} refusée par l'assistant"
        if e["kind"] == "error":
            return "incident technique pendant l'échange"
        if e["kind"] == "unresolved":
            return "question restée sans réponse de l'assistant"
    return "demande explicite du client, sans difficulté signalée"


def build_ticket(session: SessionContext) -> dict:
    events = session.events
    topics = list(dict.fromkeys(INTENT_LABELS[e["intent"]] for e in events
                                if e.get("intent") in INTENT_LABELS))
    requests = [e["text"] for e in events if e.get("text") and e.get("intent") not in ("greeting", "human")]
    return {
        "conversation_id": session.conversation_id,
        "customer_id": session.customer_id,
        "motif": _reason(events),
        "sujets_abordes": topics,
        "demandes_refusees": [REFUSAL_LABELS.get(e["category"], e["category"])
                              for e in events if e["kind"] == "refused"],
        "questions_sans_reponse": [e["text"] for e in events if e["kind"] == "unresolved"],
        "actions_realisees": [f"{e['summary']} (réf. {e['reference']})"
                              for e in events if e["kind"] == "action_executed"],
        "actions_annulees": sum(e["kind"] == "action_cancelled" for e in events),
        "incidents_techniques": sum(e["kind"] == "error" for e in events),
        "derniere_demande": requests[-1] if requests else None,
    }
