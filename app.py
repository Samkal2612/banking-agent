"""Streamlit demo UI: simulated login, chat, confirmation card, per-answer trace, audit log.

The UI owns the only path to `confirm_pending`: the "Confirmer" button. The model has none.
"""
import time

import streamlit as st

from assistant import config
from assistant.bank_api import BankAPI
from assistant.guardrails import mask_sensitive
from assistant.llm import MistralLLM
from assistant.orchestrator import Orchestrator
from assistant.session import SessionContext

st.set_page_config(page_title="Assistant bancaire (prototype)", page_icon="🏦")
st.warning("Assistant IA — prototype de démonstration, données fictives", icon="🧪")


@st.cache_resource
def get_llm() -> MistralLLM:
    return MistralLLM()


try:
    llm = get_llm()
except RuntimeError as exc:
    st.error(str(exc))
    st.stop()

state = st.session_state
if "bank" not in state:  # one mocked core banking per browser session (audit log persists)
    state.bank = BankAPI()
    state.orchestrator = Orchestrator(llm, state.bank)


def reset_conversation(customer_id: str) -> None:
    state.session = SessionContext(customer_id=customer_id)
    state.messages = []


def add_assistant_message(turn, prefix: str = "") -> None:
    state.messages.append({"role": "assistant", "content": prefix + turn.answer, "trace": turn.trace})


# --- Sidebar: simulated login and demo controls ------------------------------------
with st.sidebar:
    st.header("Connexion simulée")
    customers = state.bank.customers()
    customer_id = st.selectbox("Client", list(customers), format_func=lambda c: f"{customers[c]} ({c})")
    if "session" not in state or state.session.customer_id != customer_id:
        reset_conversation(customer_id)

    state.bank.outage = st.toggle("Simuler une panne du core banking", value=state.bank.outage)
    st.caption(f"Routeur : `{config.ROUTER_MODEL}`  \nAgents : `{config.AGENT_MODEL}`")
    st.caption(f"Conversation `{state.session.conversation_id}` · authentification : {state.session.auth_level}")
    if st.button("Réinitialiser la conversation"):
        reset_conversation(customer_id)
        st.rerun()
    with st.expander(f"Journal d'audit ({len(state.bank.audit_log)})"):
        for entry in reversed(state.bank.audit_log):
            st.json(entry, expanded=False)

# --- Chat history ---------------------------------------------------------------------
st.title("Assistant bancaire")
for message in state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("trace"):
            with st.expander("Trace"):
                st.json(message["trace"])

# --- Confirmation gate: the only way to execute a write ----------------------------------
pending = state.session.pending_action
if pending:
    with st.container(border=True):
        st.markdown(f"**Confirmation requise** : {pending.summary}")
        st.caption(f"Demande valable jusqu'à {pending.expires_at:%H:%M:%S}. "
                   "L'assistant ne peut pas confirmer à votre place.")
        col_confirm, col_cancel = st.columns(2)
        if col_confirm.button("Confirmer", type="primary"):
            with st.status("Validation dans votre application…") as status:
                time.sleep(1.2)  # simulated push-notification approval (strong customer authentication)
                turn = state.orchestrator.confirm_pending(state.session)
                ok = turn.trace.get("strong_auth") == "simulated_ok"
                status.update(label="Validation dans votre application… OK" if ok else "Validation interrompue",
                              state="complete" if ok else "error")
            add_assistant_message(turn, "🔐 Validation dans votre application… OK\n\n" if ok else "")
            st.rerun()
        if col_cancel.button("Annuler"):
            add_assistant_message(state.orchestrator.cancel_pending(state.session))
            st.rerun()

# --- Input --------------------------------------------------------------------------------
if prompt := st.chat_input("Votre message…"):
    shown = mask_sensitive(prompt)  # even the on-screen history never keeps a full card number
    state.messages.append({"role": "user", "content": shown})
    with st.chat_message("user"):
        st.markdown(shown)
    with st.spinner("L'assistant réfléchit…"):
        add_assistant_message(state.orchestrator.handle_message(prompt, state.session))
    st.rerun()
