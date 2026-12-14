"""Tool schemas (what the model sees) and the executor (what the code does).

Two security properties live here:
1. No schema has a `customer_id` parameter: the executor injects it from the session.
2. Least privilege is enforced in code: an agent can only execute the tools in its allowlist,
   whatever the model asks for.
"""
from __future__ import annotations

from assistant.actions import ActionValidationError, create_pending_action
from assistant.bank_api import BankAPI
from assistant.knowledge import KnowledgeBase
from assistant.session import SessionContext


def _schema(name: str, description: str, properties: dict | None = None,
            required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
    }}


TOOL_SCHEMAS = {
    "search_faq": _schema(
        "search_faq", "Recherche dans la FAQ de la banque (tarifs, procédures, produits).",
        {"query": {"type": "string", "description": "Mots-clés en français"}}, ["query"]),
    "get_accounts": _schema("get_accounts", "Liste les comptes du client connecté avec leur solde."),
    "get_cards": _schema("get_cards", "Liste les cartes du client connecté et leur statut."),
    "get_branch_info": _schema("get_branch_info", "Agence du client connecté : adresse, téléphone, horaires."),
    "request_card_lock": _schema(
        "request_card_lock",
        "Prépare une demande de blocage de carte. NE bloque PAS la carte : le client doit confirmer.",
        {"card_last4": {"type": "string", "description": "4 derniers chiffres, ou chaîne vide si non précisé"},
         "reason": {"type": "string", "enum": ["perte", "vol", "suspicion_fraude", "autre"]}},
        ["card_last4", "reason"]),
}

AGENT_TOOLS: dict[str, tuple[str, ...]] = {
    "faq": ("search_faq",),                                     # no customer data at all
    "account": ("get_accounts", "get_cards", "get_branch_info"),  # read-only
    "action": ("request_card_lock",),                           # can only *request* a write
}

INTERNAL_FIELDS = {"card_id", "account_id"}  # data minimisation: the model never needs them


class ToolNotAllowedError(PermissionError):
    pass


def schemas_for(agent: str) -> list[dict]:
    return [TOOL_SCHEMAS[name] for name in AGENT_TOOLS[agent]]


def _public(records: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k not in INTERNAL_FIELDS} for r in records]


class ToolExecutor:
    def __init__(self, bank: BankAPI, kb: KnowledgeBase):
        self.bank, self.kb = bank, kb

    def execute(self, agent: str, tool_name: str, args: dict, session: SessionContext) -> dict:
        if tool_name not in AGENT_TOOLS.get(agent, ()):
            raise ToolNotAllowedError(f"Agent '{agent}' is not allowed to call '{tool_name}'")
        # Keep only declared parameters: a model-invented `customer_id` is silently dropped.
        declared = TOOL_SCHEMAS[tool_name]["function"]["parameters"]["properties"]
        args = {k: v for k, v in (args or {}).items() if k in declared}
        customer_id = session.customer_id  # identity always comes from the authenticated session

        if tool_name == "search_faq":
            return {"results": self.kb.search(str(args.get("query", "")))}
        if tool_name == "get_accounts":
            return {"accounts": _public(self.bank.get_accounts(customer_id))}
        if tool_name == "get_cards":
            return {"cards": _public(self.bank.get_cards(customer_id))}
        if tool_name == "get_branch_info":
            return {"branch": self.bank.get_branch(customer_id)}
        if tool_name == "request_card_lock":
            try:
                pending = create_pending_action(session, self.bank, str(args.get("card_last4", "")),
                                                str(args.get("reason", "autre")))
            except ActionValidationError as exc:
                return {"status": "rejected", "error": str(exc)}
            return {"status": "pending_confirmation", "summary": pending.summary,
                    "next_step": "Le client doit valider avec le bouton « Confirmer ». La carte n'est PAS encore bloquée."}
        raise ToolNotAllowedError(f"Unknown tool '{tool_name}'")
