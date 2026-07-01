"""A friendly wrapper around the compiled graph.

Three ways to drive the workflow:

* ``run(topic)`` — fully automatic; auto-approves every human checkpoint. Ideal for
  batch use, demos, and tests.
* ``start(topic)`` / ``resume(decision)`` — interactive; returns control at each
  ``interrupt`` so a CLI or UI can collect a human decision, then resume.
* ``stream(topic)`` — yields raw graph events for custom drivers.

A human decision is a dict like ``{"action": "approve"}``,
``{"action": "edit", "plan": [...]}``, ``{"action": "edit", "feedback": "..."}`` or
``{"action": "reject"}``.
"""

from __future__ import annotations

import uuid
from typing import Any, Iterator, Optional

from langgraph.types import Command

from .config import Settings, get_settings
from .graph import build_graph


class ResearchAgent:
    def __init__(self, settings: Optional[Settings] = None, *, graph=None, **build_kwargs):
        self.settings = settings or get_settings()
        self.graph = graph or build_graph(self.settings, **build_kwargs)

    # -- state seeding ------------------------------------------------------ #
    def _initial_state(self, topic: str) -> dict:
        return {
            "topic": topic,
            "plan": [],
            "approved_plan": False,
            "findings": [],
            "sources": [],
            "report": "",
            "critique": {},
            "feedback": "",
            "revision": 0,
            "max_revisions": self.settings.max_revisions,
            "quality_threshold": self.settings.quality_threshold,
            "status": "start",
        }

    @staticmethod
    def _config(thread_id: Optional[str]) -> dict:
        return {"configurable": {"thread_id": thread_id or uuid.uuid4().hex}}

    # -- low-level pump ----------------------------------------------------- #
    def _pump(self, stream_input, config) -> dict:
        """Advance the graph until it either interrupts or completes."""
        interrupt_payload = None
        for event in self.graph.stream(stream_input, config):
            if "__interrupt__" in event:
                interrupt_payload = event["__interrupt__"][0].value
        if interrupt_payload is not None:
            return {"done": False, "interrupt": interrupt_payload, "config": config}
        return {"done": True, "state": self.graph.get_state(config).values, "config": config}

    # -- interactive API ---------------------------------------------------- #
    def start(self, topic: str, thread_id: Optional[str] = None) -> dict:
        config = self._config(thread_id)
        return self._pump(self._initial_state(topic), config)

    def resume(self, decision: dict, config: dict) -> dict:
        return self._pump(Command(resume=decision), config)

    # -- fully automatic API ------------------------------------------------ #
    def run(self, topic: str, thread_id: Optional[str] = None,
            default_decision: Optional[dict] = None) -> dict:
        """Run start-to-finish, auto-answering every interrupt (default: approve)."""
        decision = default_decision or {"action": "approve"}
        result = self.start(topic, thread_id)
        while not result["done"]:
            result = self.resume(decision, result["config"])
        return result["state"]

    # -- raw streaming ------------------------------------------------------ #
    def stream(self, topic: str, thread_id: Optional[str] = None) -> Iterator[dict]:
        config = self._config(thread_id)
        yield from self.graph.stream(self._initial_state(topic), config)
