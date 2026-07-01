"""Graph nodes and routers.

Each node is a method on ``ResearchNodes`` (so it can close over the model, searcher,
and settings) that receives the current ``ResearchState`` and returns a partial update.

Human-in-the-loop is implemented with ``interrupt(payload)``: the graph pauses, the
payload is surfaced to the caller, and execution resumes when the caller sends
``Command(resume=<decision>)``. Because a node re-runs from the top after resuming,
the review nodes call ``interrupt`` first and keep pre-interrupt work side-effect free.
"""

from __future__ import annotations

import logging

from langgraph.types import interrupt

from .config import Settings
from .llm import ResearchModel
from .state import ResearchState

log = logging.getLogger(__name__)


class ResearchNodes:
    def __init__(self, model: ResearchModel, searcher, settings: Settings):
        self.model = model
        self.searcher = searcher
        self.settings = settings

    # --- 1. Plan ---------------------------------------------------------- #
    def planner(self, state: ResearchState) -> dict:
        topic = state["topic"]
        log.info("planner: decomposing %r", topic)
        plan = self.model.plan(topic, self.settings.max_subquestions)
        return {"plan": plan, "status": "planned"}

    # --- 2. HITL: approve/edit/reject the plan ---------------------------- #
    def review_plan(self, state: ResearchState) -> dict:
        decision = interrupt(
            {
                "type": "plan_review",
                "topic": state["topic"],
                "plan": state["plan"],
                "actions": ["approve", "edit", "reject"],
                "message": "Review the research plan before searching begins.",
            }
        ) or {}
        action = decision.get("action", "approve")
        if action == "edit" and decision.get("plan"):
            return {"plan": list(decision["plan"]), "approved_plan": True, "status": "plan_edited"}
        if action == "reject":
            return {"approved_plan": False, "status": "rejected"}
        return {"approved_plan": True, "status": "plan_approved"}

    # --- 3. Research: tool-calling loop with grounding + dedup ------------- #
    def researcher(self, state: ResearchState) -> dict:
        findings: list[dict] = list(state.get("findings", []))
        sources: list[dict] = list(state.get("sources", []))
        url_to_id = {s["url"]: s["id"] for s in sources}
        already = {f["subquestion"] for f in findings}

        for sub in state["plan"]:
            if sub in already:  # only research newly added sub-questions on revision loops
                continue
            log.info("researcher: searching %r", sub)
            results = self.searcher.search(sub, self.settings.max_results)  # retried internally
            used, snippets = [], []
            for r in results:
                if r.url and r.url not in url_to_id:
                    url_to_id[r.url] = len(sources) + 1
                    sources.append({"id": url_to_id[r.url], "title": r.title, "url": r.url})
                sid = url_to_id.get(r.url)
                if sid is None:
                    continue
                ref = {"id": sid, "title": r.title, "url": r.url}
                used.append(ref)
                snippets.append({**ref, "content": r.content})
            summary = self.model.synthesize(sub, snippets)
            findings.append({"subquestion": sub, "summary": summary, "sources": used})

        return {"findings": findings, "sources": sources, "status": "researched"}

    # --- 4. Write the report (grounded, cited) ---------------------------- #
    def writer(self, state: ResearchState) -> dict:
        log.info("writer: composing report")
        body = self.model.write(
            state["topic"],
            state.get("findings", []),
            state.get("sources", []),
            feedback=state.get("feedback") or None,
        )
        refs = "\n".join(
            f"{s['id']}. [{s['title']}]({s['url']})" for s in state.get("sources", [])
        ) or "_No sources._"
        report = f"{body.rstrip()}\n\n## Sources\n{refs}\n"
        return {"report": report, "feedback": "", "status": "drafted"}

    # --- 5. Self-critique ------------------------------------------------- #
    def critic(self, state: ResearchState) -> dict:
        log.info("critic: evaluating report")
        crit = self.model.critique(state["topic"], state["report"])
        return {"critique": crit, "status": "critiqued"}

    # --- 6. Refine: add follow-up questions, bump revision ---------------- #
    def refine_plan(self, state: ResearchState) -> dict:
        crit = state.get("critique", {})
        plan = list(state["plan"])
        for q in crit.get("followup_questions", []) or []:
            if q not in plan:
                plan.append(q)
        rev = state.get("revision", 0) + 1
        log.info("refine_plan: revision %d, plan now has %d questions", rev, len(plan))
        return {"plan": plan, "revision": rev, "status": "refining"}

    # --- 7. HITL: approve/edit/reject the final report -------------------- #
    def review_report(self, state: ResearchState) -> dict:
        decision = interrupt(
            {
                "type": "report_review",
                "topic": state["topic"],
                "report": state["report"],
                "critique": state.get("critique", {}),
                "actions": ["approve", "edit", "reject"],
                "message": "Approve the report, request edits (with feedback), or reject.",
            }
        ) or {}
        action = decision.get("action", "approve")
        if action == "edit":
            return {
                "feedback": decision.get("feedback", ""),
                "revision": state.get("revision", 0) + 1,
                "status": "report_edit",
            }
        if action == "reject":
            return {"status": "rejected"}
        return {"status": "approved"}

    # --- 8. Finalize ------------------------------------------------------ #
    def finalize(self, state: ResearchState) -> dict:
        log.info("finalize: done")
        return {"status": "done"}


# --------------------------------------------------------------------------- #
# Conditional routers (pure functions of state -> next-edge key)
# --------------------------------------------------------------------------- #
def route_after_review_plan(state: ResearchState) -> str:
    return "researcher" if state.get("approved_plan") else "rejected"


def route_after_critic(state: ResearchState) -> str:
    crit = state.get("critique", {})
    needs_work = not crit.get("is_sufficient", True) or crit.get("score", 1.0) < state.get(
        "quality_threshold", 0.7
    )
    if needs_work and state.get("revision", 0) < state.get("max_revisions", 2):
        return "refine"
    return "review"


def route_after_review_report(state: ResearchState) -> str:
    status = state.get("status")
    if status == "rejected":
        return "rejected"
    # Allow reviewer-driven edits, but cap total writer passes to avoid runaway loops.
    if status == "report_edit" and state.get("revision", 0) < state.get("max_revisions", 2) + 2:
        return "revise"
    return "finalize"
