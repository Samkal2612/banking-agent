"""Three specialised agents sharing one generic tool-calling loop.

Why several agents: privilege separation, not hype. Each agent has its own system prompt
and, above all, its own tool list: the FAQ agent cannot read customer data, the account
agent is read-only, and only the action agent can *request* a write.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from assistant import config
from assistant.bank_api import BankAPIError
from assistant.guardrails import mask_data
from assistant.session import SessionContext
from assistant.tools import ToolExecutor, ToolNotAllowedError, schemas_for

WEEKDAYS = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]

COMMON_RULES = """Règles impératives :
- Nous sommes le {today}.
- Réponds toujours en français, même si le client écrit dans une autre langue.
- Réponds uniquement à partir des résultats de tes outils. N'invente jamais un montant, un tarif, un horaire ou une référence, et ne fais aucun calcul sur les montants.
- Réponses courtes et claires : 3 phrases maximum, ou une courte liste.
- Ne donne aucun conseil financier ou d'investissement.
- Si l'information n'est pas dans les résultats des outils, dis « je ne sais pas » et propose de contacter un conseiller.
- N'affiche jamais d'identifiant technique interne."""

ROLE_PROMPTS = {
    "faq": """Tu es l'assistant FAQ d'une banque de détail. Appelle search_faq avec des mots-clés en français, puis réponds à partir des fiches trouvées et termine par « Source : <titre de la fiche> ». Tu n'as accès à aucune donnée personnelle du client.""",
    "account": """Tu es l'assistant « Mes comptes » d'une banque de détail. Tu consultes en lecture seule les comptes, les cartes et l'agence du client connecté grâce à tes outils. Recopie les montants exactement comme les outils les renvoient, au format français (ex. 1 234,56 €). Tu ne peux réaliser aucune opération.""",
    "action": """Tu es l'assistant « Opérations » d'une banque de détail. La seule opération possible est le blocage d'une carte avec l'outil request_card_lock.
Cet outil NE bloque PAS la carte : il prépare une demande que le client doit valider avec le bouton « Confirmer ». Ne dis jamais que la carte est bloquée ou que c'est fait.
Si le client ne précise pas la carte, appelle l'outil avec card_last4 vide : le système t'indiquera les cartes possibles. Si la demande est rejetée, explique pourquoi et demande la précision nécessaire.""",
}

FALLBACK_ANSWER = "Je ne sais pas répondre à cette demande avec certitude. Un conseiller peut vous aider."


@dataclass
class AgentResult:
    answer: str
    tool_calls: list[dict] = field(default_factory=list)  # masked, for the trace
    tool_results: list[Any] = field(default_factory=list)  # raw, for the grounding check


def system_prompt(agent: str, today: date | None = None) -> str:
    today = today or date.today()
    rules = COMMON_RULES.format(today=f"{WEEKDAYS[today.weekday()]} {today:%d/%m/%Y}")
    return f"{ROLE_PROMPTS[agent]}\n\n{rules}"


def run_agent(agent: str, llm, executor: ToolExecutor, session: SessionContext,
              user_text: str, history: list[dict] | None = None) -> AgentResult:
    """Bounded loop: model -> tool calls executed by code -> model, at most MAX_TOOL_ROUNDS times."""
    messages = [{"role": "system", "content": system_prompt(agent)}, *(history or []),
                {"role": "user", "content": user_text}]
    tools, result = schemas_for(agent), AgentResult(answer=FALLBACK_ANSWER)

    for _ in range(config.MAX_TOOL_ROUNDS):
        response = llm.chat(config.AGENT_MODEL, messages, tools=tools, temperature=config.AGENT_TEMPERATURE)
        if not response.tool_calls:
            result.answer = response.content.strip() or FALLBACK_ANSWER
            return result
        messages.append({"role": "assistant", "content": response.content or "", "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)}}
            for tc in response.tool_calls]})
        for tc in response.tool_calls:
            start = time.perf_counter()
            try:
                output = executor.execute(agent, tc.name, tc.arguments, session)
            except (ToolNotAllowedError, BankAPIError) as exc:
                # Business/permission errors go back to the model so it can explain them.
                # BankUnavailableError is NOT caught: the orchestrator answers deterministically.
                output = {"error": str(exc)}
            result.tool_calls.append({"tool": tc.name, "args": mask_data(tc.arguments), "result": mask_data(output),
                                      "latency_ms": round((time.perf_counter() - start) * 1000, 1)})
            result.tool_results.append(output)
            messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name,
                             "content": json.dumps(output, ensure_ascii=False)})
    return result  # max rounds reached: safe fallback answer
