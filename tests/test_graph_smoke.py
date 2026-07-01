"""End-to-end smoke tests: the whole LangGraph workflow in offline mock mode.

These prove the graph compiles, executes across all nodes, handles the two
human-in-the-loop interrupts, and produces a grounded, cited report — with no
network access or API keys.
"""

import pytest

from research_agent.agent import ResearchAgent
from research_agent.config import get_settings


@pytest.fixture
def agent():
    return ResearchAgent(get_settings(mock=True, max_subquestions=3, max_revisions=1))


def test_auto_run_produces_report(agent):
    state = agent.run("retrieval-augmented generation", thread_id="t-auto")
    assert state["status"] == "done"
    assert state["report"].startswith("# Research Report:")
    assert state["findings"], "expected at least one finding"
    assert state["sources"], "expected grounding sources"
    # report is grounded: it carries a Sources section and inline citations
    assert "## Sources" in state["report"]
    assert "[1]" in state["report"]


def test_interactive_hits_two_checkpoints(agent):
    # 1) first pause = plan review
    r = agent.start("vector databases", thread_id="t-int")
    assert not r["done"]
    assert r["interrupt"]["type"] == "plan_review"
    assert isinstance(r["interrupt"]["plan"], list) and r["interrupt"]["plan"]

    # approve the plan -> runs research/write/critic -> 2) report review pause
    r = agent.resume({"action": "approve"}, r["config"])
    assert not r["done"]
    assert r["interrupt"]["type"] == "report_review"

    # approve the report -> finalize
    r = agent.resume({"action": "approve"}, r["config"])
    assert r["done"]
    assert r["state"]["status"] == "done"


def test_plan_edit_is_respected(agent):
    r = agent.start("llm evaluation", thread_id="t-edit")
    custom = ["What metrics matter?", "What benchmarks exist?"]
    r = agent.resume({"action": "edit", "plan": custom}, r["config"])
    # after approving the resulting report, the findings should match the edited plan
    r = agent.resume({"action": "approve"}, r["config"])
    subqs = [f["subquestion"] for f in r["state"]["findings"]]
    assert subqs == custom


def test_reject_plan_ends_without_report(agent):
    r = agent.start("anything", thread_id="t-reject")
    r = agent.resume({"action": "reject"}, r["config"])
    assert r["done"]
    assert r["state"].get("status") == "rejected"
    assert not r["state"].get("report")
