import pytest

from assistant.tools import AGENT_TOOLS, TOOL_SCHEMAS, ToolExecutor, ToolNotAllowedError


def test_no_tool_schema_exposes_customer_id():
    for schema in TOOL_SCHEMAS.values():
        assert "customer_id" not in schema["function"]["parameters"]["properties"]


def test_executor_injects_customer_id_from_session_and_ignores_model_supplied_one(bank, kb, session):
    executor = ToolExecutor(bank, kb)
    result = executor.execute("account", "get_accounts", {"customer_id": "C002"}, session)
    assert bank.audit_log[-1]["customer_id"] == "C001"
    assert result["accounts"][0]["balance"] == 2450.30  # C001's data, not C002's


@pytest.mark.parametrize("agent, tool", [
    ("faq", "get_accounts"),           # FAQ agent has no access to customer data
    ("faq", "request_card_lock"),
    ("account", "request_card_lock"),  # account agent is read-only
    ("action", "get_accounts"),
    ("unknown_agent", "search_faq"),
])
def test_executor_rejects_tools_outside_agent_allowlist(bank, kb, session, agent, tool):
    with pytest.raises(ToolNotAllowedError):
        ToolExecutor(bank, kb).execute(agent, tool, {}, session)
    assert bank.audit_log == []  # rejected before touching the bank


def test_only_action_agent_can_request_a_write():
    holders = [agent for agent, tools in AGENT_TOOLS.items() if "request_card_lock" in tools]
    assert holders == ["action"]


def test_internal_identifiers_are_not_exposed_to_the_model(bank, kb, session):
    executor = ToolExecutor(bank, kb)
    cards = executor.execute("account", "get_cards", {}, session)["cards"]
    accounts = executor.execute("account", "get_accounts", {}, session)["accounts"]
    assert all("card_id" not in c for c in cards)
    assert all("account_id" not in a for a in accounts)


def test_search_faq_returns_titled_sources(bank, kb, session):
    results = ToolExecutor(bank, kb).execute("faq", "search_faq", {"query": "frais paiement étranger"}, session)
    assert results["results"][0]["source"].startswith("Quels sont les frais pour un paiement")
