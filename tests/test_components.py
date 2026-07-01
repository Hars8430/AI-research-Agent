"""Unit tests for the offline stand-ins (model + searcher)."""

from research_agent.llm import MockResearchModel
from research_agent.tools import MockSearcher, SearchResult


def test_mock_searcher_shape():
    results = MockSearcher().search("what is RAG?", max_results=5)
    assert results and all(isinstance(r, SearchResult) for r in results)
    assert all(r.url.startswith("https://") for r in results)
    # deterministic
    assert MockSearcher().search("what is RAG?", 5)[0].title == results[0].title


def test_mock_model_plan_respects_cap():
    plan = MockResearchModel().plan("vector databases", 3)
    assert 1 <= len(plan) <= 3
    assert all(isinstance(q, str) and q for q in plan)


def test_mock_model_synthesize_cites_sources():
    snippets = [{"id": 1, "title": "t", "url": "u", "content": "c"},
                {"id": 2, "title": "t2", "url": "u2", "content": "c2"}]
    out = MockResearchModel().synthesize("What is X?", snippets)
    assert "[1]" in out and "[2]" in out


def test_mock_model_write_and_critique():
    findings = [{"subquestion": "What is X?", "summary": "A summary.",
                 "sources": [{"id": 1, "title": "t", "url": "u"}]}]
    sources = [{"id": 1, "title": "t", "url": "u"}]
    report = MockResearchModel().write("X", findings, sources)
    assert report.startswith("# Research Report:")
    assert "## Executive Summary" in report
    crit = MockResearchModel().critique("X", report)
    assert set(crit) == {"score", "is_sufficient", "issues", "followup_questions"}
    assert isinstance(crit["is_sufficient"], bool)
