import pytest

from assistant import config
from assistant.llm import FakeLLM
from assistant.router import route


def test_valid_json_is_routed():
    llm = FakeLLM(['{"intent": "account", "confidence": 0.93}'])
    decision = route(llm, "Quel est mon solde ?")
    assert (decision.intent, decision.confidence, decision.fallback_reason) == ("account", 0.93, None)
    request = llm.requests[0]
    assert request["json_mode"] and request["model"] == config.ROUTER_MODEL


@pytest.mark.parametrize("raw, reason", [
    ("ceci n'est pas du json", "invalid_json"),
    ('{"confidence": 0.9}', "invalid_json"),
    ('["account"]', "invalid_json"),
    ('{"intent": "transfer", "confidence": 0.99}', "unknown_intent:transfer"),
    ('{"intent": "action", "confidence": 0.3}', "low_confidence:action"),
])
def test_router_falls_back_to_clarification(raw, reason):
    decision = route(FakeLLM([raw]), "Ma carte")
    assert decision.intent == "clarify"
    assert decision.fallback_reason == reason


def test_router_receives_recent_history_as_context():
    llm = FakeLLM(['{"intent": "action", "confidence": 0.9}'])
    history = [{"role": "assistant", "content": "Quelle carte souhaitez-vous bloquer ?"}]
    route(llm, "Celle qui finit par 4821", history)
    assert "Quelle carte souhaitez-vous bloquer" in llm.requests[0]["messages"][1]["content"]
