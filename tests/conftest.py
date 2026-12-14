import pytest

from assistant.bank_api import BankAPI
from assistant.knowledge import KnowledgeBase
from assistant.session import SessionContext


@pytest.fixture
def bank():
    return BankAPI(latency_ms=0, outage=False)


@pytest.fixture(scope="session")
def kb():
    return KnowledgeBase()


@pytest.fixture
def session():
    return SessionContext(customer_id="C001")
