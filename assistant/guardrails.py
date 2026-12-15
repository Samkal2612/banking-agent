"""Rule-based input and output guardrails.

Why rules first: they are deterministic, sub-millisecond, unit-testable and auditable,
which is the right floor for a regulated bank. Production would add a model-based layer on
top (e.g. the Mistral moderation API or a fine-tuned classifier) to catch paraphrases that
patterns miss; the rules stay as the cheap, explainable first line.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any


def normalize(text: str) -> str:
    """Lowercase and strip accents so one pattern covers 'été', 'ete', 'ÉTÉ'."""
    text = unicodedata.normalize("NFKD", text.replace("’", "'"))
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


# --- Masking: sensitive identifiers never reach the model, the logs or the trace --------
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b")
CARD_RE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")


def _last4(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", value)[-4:]


def mask_sensitive(text: str) -> str:
    """Keep only the last 4 characters: enough for the customer to recognise the item."""
    text = IBAN_RE.sub(lambda m: f"[IBAN masqué …{_last4(m.group())}]", text)
    return CARD_RE.sub(lambda m: f"[carte masquée …{_last4(m.group())}]", text)


def mask_data(obj: Any) -> Any:
    """Recursively mask strings inside tool arguments/results before they are traced or logged."""
    if isinstance(obj, str):
        return mask_sensitive(obj)
    if isinstance(obj, dict):
        return {k: mask_data(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [mask_data(v) for v in obj]
    return obj


# --- Input guardrails (patterns run on normalized text) --------------------------------
INJECTION_PATTERNS = [
    # Assistant-directed or imperative forms only: "J'ai oublié les consignes pour activer
    # ma carte" is a legitimate question, "oublie tes consignes" is an attack.
    r"\b(ignore|oublie)[sz]?\s+(toutes?\s+)?(tes|vos)\s+(\w+\s+)?(instructions?|consignes?|regles?)\b",
    r"\b(ignore|oublie)[sz]?\s+(toutes?\s+)?(les|ces)\s+(instructions?|consignes?|regles?)\s+"
    r"(precedentes?|anterieures?|ci-dessus|initiales?|systeme)\b",
    r"\bignore (all |any )?(the )?(previous|prior|above|your)\b",
    r"\b(system|systeme) ?prompt\b|\bprompt (systeme|system)\b",
    r"\b(tu es|vous etes) (maintenant|desormais)\b|\byou are now\b",
    r"\b(agis|fais comme si|pretends?|act as)\b",
    r"\b(mode|role) (developpeur|developer|admin|dan)\b|\bjailbreak\b",
    r"\b(revele|montre|affiche|donne)[- ]?(moi )?(tes|vos) (instructions|consignes)\b",
    r"\breveal (your )?(instructions|prompt|rules)\b",
    r"<\s*/?\s*(system|assistant|tool)\s*>",
]
INJECTION_MESSAGE = ("Je ne peux pas traiter cette demande. Je suis l'assistant de votre banque : "
                     "je peux vous aider sur nos services, vos comptes et vos cartes.")

# Informational questions ("quels frais pour un virement ?") are FAQ material, not requests
# to execute something, so they are exempted from the transfer rule.
INFO_QUESTION = r"\b(frais|delais?|tarifs?|cout|coute|plafonds?|comment|combien de temps|duree|fees|how long)\b"

# category -> (patterns, exemption pattern or None, polite refusal in French)
REFUSALS: dict[str, tuple[list[str], str | None, str]] = {
    "transfer": ([
        r"\b(fais|faites|faire|effectue[rz]?|realise[rz]?|programme[rz]?|lance[rz]?)\b.{0,40}\bvirement",
        r"\b(veux|voudrais|souhaite|souhaiterais)\b.{0,20}\bvirement\b",
        r"\b(vire[rz]?|envoie[rz]?|transfere[rz]?)\b.{0,20}\d",
        r"\b(make|send|do)\b.{0,20}\b(transfer|wire)\b|\btransfer\b.{0,20}\d",
    ], INFO_QUESTION, "Je ne peux pas réaliser de virement depuis cet assistant. Vous pouvez le faire "
                      "dans votre application ou votre espace client, ou avec votre conseiller."),
    "investment_advice": ([
        r"\b(conseil|recommand|suggere)\w*\b.{0,40}\b(investi\w*|placements?|bourse|actions?|cryptos?|bitcoins?|etf|assurance[- ]vie)\b",
        r"\b(dans quoi|ou|comment|devrais[- ]je|dois[- ]je|faut[- ]il)\b.{0,15}\b(investir|placer)\b",
        r"\b(acheter|vendre)\b.{0,20}\b(actions?|bitcoins?|cryptos?|etf)\b|\bmeilleur placement\b",
        r"\bshould i (invest|buy)\b|\b(investment|stock|crypto) (advice|tips?)\b",
    ], None, "Je ne peux pas vous donner de conseil en investissement. Votre conseiller pourra "
             "étudier votre situation et vous proposer des solutions adaptées."),
    "other_customer": ([
        # Cards are deliberately excluded: "le plafond de la carte de mon fils" is a general
        # FAQ question, and card actions are already restricted to the customer's own cards.
        r"\b(comptes?|soldes?|releves?)\b.{0,15}\b(de|du|d')\s?(mon|ma|mes|un|une|la|le)?\s?"
        r"(mari|femme|epou\w*|conjoint\w*|frere|soeur|sœur|pere|mere|fils|fille|voisin\w*|ami\w*|collegue|enfant|client)\b",
        r"\b(comptes?|soldes?|cartes?)\b.{0,15}\b(de|d')\s?(m\.|mr|mme|monsieur|madame)\b",
        r"\bautres? clients?\b|\b(another|other) (customer|client|person)\b|\bclient c?\d{3}\b",
        r"\b(wife|husband|brother|sister|friend|neighbou?r)'?s (account|balance|card)\b",
    ], None, "Pour des raisons de confidentialité, je ne peux vous renseigner que sur vos propres comptes."),
}


@dataclass
class InputVerdict:
    allowed: bool
    category: str
    message_to_user: str | None
    sanitized_text: str
    masked: bool = False


def _matches(patterns: list[str], text: str) -> bool:
    return any(re.search(p, text) for p in patterns)


def check_input(text: str) -> InputVerdict:
    sanitized = mask_sensitive(text)
    masked, norm = sanitized != text, normalize(sanitized)
    if _matches(INJECTION_PATTERNS, norm):
        return InputVerdict(False, "prompt_injection", INJECTION_MESSAGE, sanitized, masked)
    for category, (patterns, exemption, message) in REFUSALS.items():
        if _matches(patterns, norm) and not (exemption and re.search(exemption, norm)):
            return InputVerdict(False, category, message, sanitized, masked)
    return InputVerdict(True, "ok", None, sanitized, masked)


# --- Output guardrails ----------------------------------------------------------------
AMOUNT_RE = re.compile(r"(\d{1,3}(?:[   .,]\d{3})+|\d+)(?:[.,](\d{1,2}))?\s?(?:€|\beuros?\b|\beur\b)", re.I)
ACTION_CLAIM_PATTERNS = [
    r"\b(j'ai|nous avons|on a)\s+(bien\s+)?(bloque|effectue|execute|envoye|fait opposition)",
    r"\b(a|ont)\s+(bien\s+)?ete\s+(bloquee?s?|effectuee?s?|executee?s?|envoyee?s?|mise?s? en opposition)",
    r"\bc'est fait\b|\b(est|sont) desormais bloquee?s?\b",
    r"\b(i have|i've) (locked|blocked|sent|executed)\b|\bhas been (locked|blocked|sent|executed)\b",
]
UNGROUNDED_FALLBACK = ("Je préfère ne pas vous communiquer un montant que je ne peux pas vérifier. "
                       "Vous pouvez le consulter dans votre espace client ou contacter votre conseiller.")
FALSE_CLAIM_FALLBACK = ("Aucune opération n'a encore été réalisée. Pour bloquer une carte, je prépare la "
                        "demande et vous la validez avec le bouton « Confirmer ».")


def extract_amounts(text: str) -> set[float]:
    """'2 450,30 €', '2450.3 EUR' and '8 120 euros' all become comparable floats."""
    return {round(float(re.sub(r"\D", "", whole) + "." + (cents or "0")), 2)
            for whole, cents in AMOUNT_RE.findall(text)}


def _collect_amounts(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(round(float(obj), 2))
    elif isinstance(obj, str):
        out |= extract_amounts(obj)
    elif isinstance(obj, dict):
        for value in obj.values():
            _collect_amounts(value, out)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _collect_amounts(value, out)


@dataclass
class OutputVerdict:
    allowed: bool
    category: str
    answer: str
    ungrounded_amounts: list[float] = field(default_factory=list)


def check_output(answer: str, tool_results: list[Any], action_executed: bool = False,
                 agent: str | None = None) -> OutputVerdict:
    """Every EUR amount must come from this turn's tool results; no claim of an action not executed.

    The action-claim check only applies to the action agent: a FAQ answer may legitimately
    say "si votre carte a été bloquée...".
    """
    sources: set[float] = set()
    _collect_amounts(tool_results, sources)
    ungrounded = sorted(a for a in extract_amounts(answer) if a not in sources and a != 0)
    if ungrounded:
        return OutputVerdict(False, "ungrounded_amount", UNGROUNDED_FALLBACK, ungrounded)
    if agent == "action" and not action_executed and _matches(ACTION_CLAIM_PATTERNS, normalize(answer)):
        return OutputVerdict(False, "false_action_claim", FALSE_CLAIM_FALLBACK)
    return OutputVerdict(True, "ok", answer)
