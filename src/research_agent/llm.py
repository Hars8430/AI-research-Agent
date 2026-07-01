"""The agent's "brain".

We hide all LLM interaction behind a small ``ResearchModel`` interface with two
implementations:

* ``LLMResearchModel`` — wraps a real chat model built via LangChain's
  provider-agnostic ``init_chat_model`` (OpenAI, Groq, Anthropic, ...). It uses
  structured outputs for planning/critique and retries transient failures.
* ``MockResearchModel`` — deterministic, dependency-free stand-in so the whole
  graph runs offline (demos, CI, and the smoke test) with no API keys.

This dependency-inversion keeps the graph/nodes identical across real and mock runs;
only the leaf calls change.
"""

from __future__ import annotations

import logging
from typing import Optional, Protocol

from tenacity import retry, stop_after_attempt, wait_exponential

from .config import Settings
from .prompts import (
    CRITIC_HUMAN,
    CRITIC_SYSTEM,
    PLANNER_HUMAN,
    PLANNER_SYSTEM,
    SYNTH_HUMAN,
    SYNTH_SYSTEM,
    WRITER_HUMAN,
    WRITER_SYSTEM,
)
from .state import Critique, ResearchPlan

log = logging.getLogger(__name__)

_RETRY = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    reraise=True,
)


class ResearchModel(Protocol):
    """Interface consumed by the graph nodes."""

    def plan(self, topic: str, max_subquestions: int) -> list[str]: ...
    def synthesize(self, subquestion: str, snippets: list[dict]) -> str: ...
    def write(self, topic: str, findings: list[dict], sources: list[dict],
              feedback: Optional[str] = None) -> str: ...
    def critique(self, topic: str, report: str) -> dict: ...


# --------------------------------------------------------------------------- #
# Real model
# --------------------------------------------------------------------------- #
class LLMResearchModel:
    """Provider-agnostic implementation backed by a LangChain chat model."""

    def __init__(self, chat_model):
        self.llm = chat_model

    # -- low-level, retried calls ------------------------------------------- #
    @_RETRY
    def _chat(self, messages) -> str:
        return self.llm.invoke(messages).content

    @_RETRY
    def _structured(self, schema, messages):
        return self.llm.with_structured_output(schema).invoke(messages)

    # -- interface ---------------------------------------------------------- #
    def plan(self, topic: str, max_subquestions: int) -> list[str]:
        messages = [
            {"role": "system", "content": PLANNER_SYSTEM},
            {"role": "user", "content": PLANNER_HUMAN.format(topic=topic, n=max_subquestions)},
        ]
        result: ResearchPlan = self._structured(ResearchPlan, messages)
        return result.subquestions[:max_subquestions]

    def synthesize(self, subquestion: str, snippets: list[dict]) -> str:
        rendered = "\n".join(
            f"[{s['id']}] {s.get('title', '')} ({s.get('url', '')})\n{s.get('content', '')}"
            for s in snippets
        ) or "(no sources retrieved)"
        messages = [
            {"role": "system", "content": SYNTH_SYSTEM},
            {"role": "user", "content": SYNTH_HUMAN.format(subquestion=subquestion, sources=rendered)},
        ]
        return self._chat(messages)

    def write(self, topic, findings, sources, feedback=None) -> str:
        rendered = "\n\n".join(
            f"### {f['subquestion']}\n{f['summary']}" for f in findings
        )
        feedback_block = f"Reviewer feedback to address: {feedback}\n\n" if feedback else ""
        messages = [
            {"role": "system", "content": WRITER_SYSTEM},
            {"role": "user", "content": WRITER_HUMAN.format(
                topic=topic, findings=rendered, feedback_block=feedback_block)},
        ]
        return self._chat(messages)

    def critique(self, topic: str, report: str) -> dict:
        messages = [
            {"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user", "content": CRITIC_HUMAN.format(topic=topic, report=report)},
        ]
        result: Critique = self._structured(Critique, messages)
        return result.model_dump()


# --------------------------------------------------------------------------- #
# Offline mock model
# --------------------------------------------------------------------------- #
class MockResearchModel:
    """Deterministic stand-in. No network, no keys — used for demos and tests."""

    def plan(self, topic: str, max_subquestions: int) -> list[str]:
        templates = [
            f"What is {topic} and why does it matter?",
            f"What are the core components or approaches within {topic}?",
            f"What are the main challenges and limitations of {topic}?",
            f"What are notable real-world applications of {topic}?",
            f"What are recent developments and the future outlook for {topic}?",
        ]
        n = max(1, min(max_subquestions, len(templates)))
        return templates[:n]

    def synthesize(self, subquestion: str, snippets: list[dict]) -> str:
        cites = " ".join(f"[{s['id']}]" for s in snippets)
        stem = subquestion.rstrip("?").strip()
        return (
            f"Drawing on the retrieved sources, {stem[0].lower()}{stem[1:]} can be "
            f"characterized along a few consistent themes. The sources broadly agree on the "
            f"central definitions and provide corroborating detail on scope and trade-offs "
            f"{cites}. (Illustrative synthesis produced in offline demo mode.)"
        ).strip()

    def write(self, topic, findings, sources, feedback=None) -> str:
        parts = [
            f"# Research Report: {topic}",
            "",
            "## Executive Summary",
            f"This briefing synthesizes findings on **{topic}** across "
            f"{len(findings)} research questions, grounded in {len(sources)} distinct sources.",
            "",
        ]
        if feedback:
            parts += [f"> _Revised to address reviewer feedback: {feedback}_", ""]
        for i, f in enumerate(findings, 1):
            cites = " ".join(f"[{s['id']}]" for s in f["sources"])
            body = f["summary"]
            if cites and cites not in body:
                body = f"{body} {cites}"
            parts += [f"## {i}. {f['subquestion']}", body, ""]
        parts += [
            "## Key Takeaways",
            f"- {topic} is best understood through its core concepts, applications, and open challenges.",
            "- Findings above are grounded in the numbered sources listed below.",
            "",
        ]
        return "\n".join(parts)

    def critique(self, topic: str, report: str) -> dict:
        sufficient = report.count("## ") >= 3
        return {
            "score": 0.82 if sufficient else 0.5,
            "is_sufficient": sufficient,
            "issues": [] if sufficient else ["Coverage is too thin; add more sub-questions."],
            "followup_questions": [] if sufficient else [f"What are the key debates within {topic}?"],
        }


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def _build_chat_model(settings: Settings):
    """Instantiate a real chat model, lazily importing provider deps."""
    import os

    from langchain.chat_models import init_chat_model  # lazy: not needed in mock mode

    provider = settings.llm_provider.lower()
    if provider == "openai" and not (settings.openai_api_key or os.getenv("OPENAI_API_KEY")):
        raise RuntimeError("OPENAI_API_KEY is not set (needed for provider 'openai').")
    if provider == "groq" and not (settings.groq_api_key or os.getenv("GROQ_API_KEY")):
        raise RuntimeError("GROQ_API_KEY is not set (needed for provider 'groq').")

    # init_chat_model reads keys from the environment.
    if settings.openai_api_key:
        os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key)
    if settings.groq_api_key:
        os.environ.setdefault("GROQ_API_KEY", settings.groq_api_key)

    return init_chat_model(
        model=settings.llm_model,
        model_provider=provider,
        temperature=settings.temperature,
    )


def get_model(settings: Settings) -> ResearchModel:
    if settings.mock:
        log.info("Using MockResearchModel (offline demo mode).")
        return MockResearchModel()
    return LLMResearchModel(_build_chat_model(settings))
