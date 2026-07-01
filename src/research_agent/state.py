"""The shared graph state and the structured schemas the LLM fills in.

``ResearchState`` is a ``TypedDict`` (LangGraph's channel container). Every node
returns a partial dict; unless a channel declares a reducer, the last write wins —
which is exactly what we want for the fully-replaced ``findings``/``sources`` lists.
"""

from __future__ import annotations

from typing import Any, Optional, TypedDict

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Structured LLM outputs (used with ChatModel.with_structured_output)
# --------------------------------------------------------------------------- #
class ResearchPlan(BaseModel):
    """A decomposition of the research topic into focused, searchable sub-questions."""

    subquestions: list[str] = Field(
        ...,
        description="3-6 concrete, non-overlapping sub-questions that together answer the topic.",
    )


class Critique(BaseModel):
    """The critic node's assessment of a drafted report."""

    score: float = Field(..., ge=0.0, le=1.0, description="Overall quality 0-1.")
    is_sufficient: bool = Field(..., description="True if the report adequately answers the topic.")
    issues: list[str] = Field(default_factory=list, description="Concrete gaps or weaknesses.")
    followup_questions: list[str] = Field(
        default_factory=list,
        description="New sub-questions to research if the report is insufficient.",
    )


# --------------------------------------------------------------------------- #
# Graph state
# --------------------------------------------------------------------------- #
class ResearchState(TypedDict, total=False):
    # Inputs
    topic: str

    # Planning
    plan: list[str]            # list of sub-questions
    approved_plan: bool        # set by the human-review checkpoint

    # Research (grounding evidence)
    findings: list[dict]       # [{subquestion, summary, sources:[{id,title,url}]}]
    sources: list[dict]        # deduped global source list [{id,title,url}]

    # Writing / reflection
    report: str                # markdown
    critique: dict             # serialized Critique
    feedback: str              # optional reviewer feedback fed back to the writer

    # Loop control
    revision: int
    max_revisions: int
    quality_threshold: float

    # Bookkeeping
    status: str                # human-readable stage marker
