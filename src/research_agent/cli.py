"""Command-line interface.

Examples
--------
    # Offline demo — no API keys needed:
    python -m research_agent --topic "retrieval-augmented generation" --mock

    # Fully automatic (auto-approves checkpoints):
    python -m research_agent --topic "vector databases" --mock --auto

    # Live run with OpenAI + Tavily (keys in .env):
    python -m research_agent --topic "agentic AI design patterns"

    # Live run with Groq:
    python -m research_agent --topic "LLM evaluation" --provider groq --model llama-3.3-70b-versatile
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .agent import ResearchAgent
from .config import get_settings

try:  # optional pretty output
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.panel import Panel

    _console = Console()

    def _rule(msg): _console.rule(f"[bold]{msg}")
    def _print(msg): _console.print(msg)
    def _panel(text, title): _console.print(Panel(text, title=title, expand=True))
    def _md(text): _console.print(Markdown(text))
except Exception:  # pragma: no cover - fallback when rich is absent
    def _rule(msg): print("\n" + "=" * 8, msg, "=" * 8)
    def _print(msg): print(msg)
    def _panel(text, title): print(f"\n[{title}]\n{text}")
    def _md(text): print(text)


def _ask_plan(payload: dict) -> dict:
    plan = payload.get("plan", [])
    _panel("\n".join(f"{i}. {q}" for i, q in enumerate(plan, 1)), "Proposed research plan")
    choice = input("Action — [a]pprove / [e]dit / [r]eject (default: approve): ").strip().lower()
    if choice.startswith("r"):
        return {"action": "reject"}
    if choice.startswith("e"):
        _print("Enter the revised plan, one sub-question per line. Blank line to finish:")
        edited = []
        while True:
            line = input("  - ").strip()
            if not line:
                break
            edited.append(line)
        return {"action": "edit", "plan": edited or plan}
    return {"action": "approve"}


def _ask_report(payload: dict) -> dict:
    _rule("Draft report")
    _md(payload.get("report", ""))
    crit = payload.get("critique") or {}
    if crit:
        _print(f"\n[critic] score={crit.get('score')} sufficient={crit.get('is_sufficient')}")
    choice = input("\nAction — [a]pprove / [e]dit / [r]eject (default: approve): ").strip().lower()
    if choice.startswith("r"):
        return {"action": "reject"}
    if choice.startswith("e"):
        feedback = input("What should be improved? ").strip()
        return {"action": "edit", "feedback": feedback}
    return {"action": "approve"}


def _handle_interrupt(payload: dict, auto: bool) -> dict:
    if auto:
        return {"action": "approve"}
    if payload.get("type") == "plan_review":
        return _ask_plan(payload)
    if payload.get("type") == "report_review":
        return _ask_report(payload)
    return {"action": "approve"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="research_agent", description="LangGraph AI research agent.")
    parser.add_argument("--topic", "-t", help="Research question / topic.")
    parser.add_argument("--mock", action="store_true", help="Offline mode (no API keys).")
    parser.add_argument("--auto", action="store_true", help="Auto-approve all checkpoints.")
    parser.add_argument("--provider", help="LLM provider (openai, groq, anthropic, ...).")
    parser.add_argument("--model", help="Model name for the provider.")
    parser.add_argument("--out", "-o", help="Write the final report to this markdown file.")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging.")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    topic = args.topic or input("Research topic: ").strip()
    if not topic:
        _print("No topic provided.")
        return 2

    overrides = {"mock": args.mock}
    if args.provider:
        overrides["llm_provider"] = args.provider
    if args.model:
        overrides["llm_model"] = args.model
    settings = get_settings(**overrides)

    try:
        agent = ResearchAgent(settings)
    except Exception as exc:  # e.g. missing keys in live mode
        _print(f"Failed to initialize agent: {exc}")
        _print("Tip: run with --mock for an offline demo, or set your API keys in .env.")
        return 1

    _rule(f"Researching: {topic}" + ("  (offline demo)" if args.mock else ""))
    result = agent.start(topic)
    while not result["done"]:
        decision = _handle_interrupt(result["interrupt"], args.auto)
        result = agent.resume(decision, result["config"])

    state = result["state"]
    report = state.get("report", "")
    if state.get("status") == "rejected" or not report:
        _print("\nRun ended without a final report (rejected or empty).")
        return 0

    _rule("Final report")
    _md(report)
    _print(f"\n[stats] questions={len(state.get('findings', []))} "
           f"sources={len(state.get('sources', []))} revisions={state.get('revision', 0)}")

    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        _print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
