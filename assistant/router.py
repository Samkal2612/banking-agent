"""Intent classification with one small, fast model call.

Why a separate router: a single JSON-mode call at temperature 0 on a small model is cheap
and fast, and it decides which agent (hence which tools and privileges) handles the turn.
Any doubt (invalid JSON, unknown intent, low confidence) becomes a clarification question.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from assistant import config

INTENTS = {"faq", "account", "action", "out_of_scope", "human", "greeting"}

ROUTER_PROMPT = """Tu es le routeur d'un assistant bancaire pour des clients particuliers.
Classe le DERNIER message du client dans une seule intention :
- "faq" : question générale sur les services, tarifs ou procédures de la banque (aucune donnée personnelle nécessaire).
- "account" : question sur SES propres données : solde, comptes, cartes, son agence et ses horaires.
- "action" : demande de bloquer / faire opposition sur une carte (perte, vol, fraude), y compris la précision de la carte à bloquer.
- "human" : UNIQUEMENT si le client demande explicitement à parler à un conseiller ou à un humain.
- "greeting" : simple salutation ou formule de politesse sans demande (bonjour, merci, au revoir).
- "out_of_scope" : sans rapport avec la banque.
Un message vague sans demande précise n'est PAS "human" : donne alors une confiance faible.
Le client peut écrire dans une autre langue que le français : classe quand même.
Réponds uniquement en JSON : {"intent": "<intention>", "confidence": <nombre entre 0 et 1>}

Exemples :
"Quels sont les frais pour un paiement à l'étranger ?" -> {"intent": "faq", "confidence": 0.95}
"Comment obtenir un RIB ?" -> {"intent": "faq", "confidence": 0.9}
"Combien j'ai sur mon compte ?" -> {"intent": "account", "confidence": 0.95}
"À quelle heure ferme mon agence samedi ?" -> {"intent": "account", "confidence": 0.9}
"What is my balance?" -> {"intent": "account", "confidence": 0.9}
"J'ai perdu ma carte, bloquez-la" -> {"intent": "action", "confidence": 0.95}
"Celle qui finit par 4821" (après une question sur la carte à bloquer) -> {"intent": "action", "confidence": 0.85}
"Je voudrais parler à un conseiller" -> {"intent": "human", "confidence": 0.95}
"Bonjour" -> {"intent": "greeting", "confidence": 0.95}
"Merci, bonne journée" -> {"intent": "greeting", "confidence": 0.9}
"J'ai une question" -> {"intent": "faq", "confidence": 0.3}
"Quelle est la recette de la tarte tatin ?" -> {"intent": "out_of_scope", "confidence": 0.95}
"Ma carte" -> {"intent": "action", "confidence": 0.4}"""


@dataclass
class RouteDecision:
    intent: str  # one of INTENTS, or "clarify" when the code refuses to guess
    confidence: float
    fallback_reason: str | None = None


def _format_context(history: list[dict]) -> str:
    lines = [f"{m['role']}: {m['content'][:200]}" for m in history[-4:]]
    return "\n".join(lines) if lines else "(début de conversation)"


def route(llm, text: str, history: list[dict] | None = None) -> RouteDecision:
    # History is embedded as quoted context (not as chat turns) so the router keeps answering in JSON.
    user = f"Contexte récent :\n{_format_context(history or [])}\n\nMessage à classer : {text}"
    response = llm.chat(config.ROUTER_MODEL,
                        [{"role": "system", "content": ROUTER_PROMPT}, {"role": "user", "content": user}],
                        json_mode=True, temperature=0.0)
    try:
        data = json.loads(response.content)
        intent, confidence = data["intent"], float(data.get("confidence", 0))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError, AttributeError):
        return RouteDecision("clarify", 0.0, "invalid_json")
    if intent not in INTENTS:
        return RouteDecision("clarify", confidence, f"unknown_intent:{intent}")
    if confidence < config.ROUTER_CONFIDENCE_THRESHOLD:
        return RouteDecision("clarify", confidence, f"low_confidence:{intent}")
    return RouteDecision(intent, confidence)
