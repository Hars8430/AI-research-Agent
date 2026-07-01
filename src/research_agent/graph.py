"""Wire the nodes into a compiled LangGraph ``StateGraph``.

Topology (── = edge, ◇ = conditional branch, ⏸ = human-in-the-loop interrupt):

    START ── planner ── review_plan ⏸ ─◇─ researcher        (approve/edit)
                                        └─ END              (reject)
    researcher ── writer ── critic ─◇─ refine_plan ── researcher   (insufficient & under cap)
                                    └─ review_report ⏸ ─◇─ writer     (edit)
                                                        ├─ finalize ── END (approve)
                                                        └─ END            (reject)

A checkpointer is required for ``interrupt()`` to work; ``InMemorySaver`` keeps state
per ``thread_id`` for the life of the process. Swap in ``SqliteSaver`` for durability.
"""

from __future__ import annotations

from typing import Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .config import Settings, get_settings
from .llm import get_model
from .nodes import (
    ResearchNodes,
    route_after_critic,
    route_after_review_plan,
    route_after_review_report,
)
from .state import ResearchState
from .tools import get_searcher


def build_builder(settings: Optional[Settings] = None, *, model=None, searcher=None) -> StateGraph:
    """Return the (uncompiled) StateGraph builder — handy for visualization/tests."""
    settings = settings or get_settings()
    model = model or get_model(settings)
    searcher = searcher or get_searcher(settings)
    nodes = ResearchNodes(model, searcher, settings)

    b = StateGraph(ResearchState)

    b.add_node("planner", nodes.planner)
    b.add_node("review_plan", nodes.review_plan)
    b.add_node("researcher", nodes.researcher)
    b.add_node("writer", nodes.writer)
    b.add_node("critic", nodes.critic)
    b.add_node("refine_plan", nodes.refine_plan)
    b.add_node("review_report", nodes.review_report)
    b.add_node("finalize", nodes.finalize)

    b.add_edge(START, "planner")
    b.add_edge("planner", "review_plan")
    b.add_conditional_edges(
        "review_plan", route_after_review_plan,
        {"researcher": "researcher", "rejected": END},
    )
    b.add_edge("researcher", "writer")
    b.add_edge("writer", "critic")
    b.add_conditional_edges(
        "critic", route_after_critic,
        {"refine": "refine_plan", "review": "review_report"},
    )
    b.add_edge("refine_plan", "researcher")
    b.add_conditional_edges(
        "review_report", route_after_review_report,
        {"revise": "writer", "finalize": "finalize", "rejected": END},
    )
    b.add_edge("finalize", END)
    return b


def build_graph(settings: Optional[Settings] = None, *, model=None, searcher=None,
                checkpointer=None):
    """Compile the graph with a checkpointer (required for human-in-the-loop)."""
    builder = build_builder(settings, model=model, searcher=searcher)
    return builder.compile(checkpointer=checkpointer or InMemorySaver())
