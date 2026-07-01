"""AI Research Agent — a stateful, human-in-the-loop research workflow built on LangGraph.

The agent plans a research question into sub-questions, searches the web (Tavily) for
grounding evidence, synthesizes findings, drafts a cited report, self-critiques, and
loops if coverage is insufficient — pausing for human approval at key checkpoints.
"""

from .config import Settings
from .agent import ResearchAgent
from .graph import build_graph

__version__ = "0.1.0"
__all__ = ["Settings", "ResearchAgent", "build_graph", "__version__"]
