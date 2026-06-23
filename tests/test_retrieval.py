"""Tests for the retrieval layer and the agent's escalation behavior."""
from app.agent import TroubleshootingAgent, TemplateBackend
from app.retrieval import KnowledgeBase


def make_kb():
    return KnowledgeBase.from_file()


def test_relevant_query_returns_expected_solution():
    kb = make_kb()
    results = kb.search("my wifi is slow and keeps disconnecting", top_k=3)
    assert results, "expected at least one match"
    assert results[0].solution.id in {"restart_router", "forget_wifi_network", "reset_network_settings"}
    # Scores must be sorted descending.
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_printer_query_matches_printer_solution():
    kb = make_kb()
    results = kb.search("the printer is offline and won't print", top_k=1)
    assert results[0].solution.id == "reinstall_printer_driver"


def test_empty_query_returns_nothing():
    kb = make_kb()
    assert kb.search("", top_k=3) == []


def test_matched_symptoms_are_reported():
    kb = make_kb()
    results = kb.search("printer offline", top_k=1)
    assert any("printer" in s or "offline" in s for s in results[0].matched_symptoms)


def test_irrelevant_query_escalates():
    agent = TroubleshootingAgent(make_kb(), backend=TemplateBackend())
    answer = agent.diagnose("zxqv plumbing tax invoice quarterly")
    assert answer.escalate is True
    assert answer.top_solution_id is None


def test_relevant_query_does_not_escalate():
    agent = TroubleshootingAgent(make_kb(), backend=TemplateBackend())
    answer = agent.diagnose("my laptop battery drains very fast")
    assert answer.escalate is False
    assert answer.top_solution_id == "battery_health_check"
    assert answer.steps
