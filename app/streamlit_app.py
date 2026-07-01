"""Streamlit UI for the research agent — a visual driver for the human-in-the-loop flow.

Run:
    streamlit run app/streamlit_app.py

The graph pauses at two checkpoints (plan review, report review); this app surfaces
each as an approve / edit / reject card and resumes the graph with your decision.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Make ``src`` importable when running without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_agent.agent import ResearchAgent  # noqa: E402
from research_agent.config import get_settings  # noqa: E402

st.set_page_config(page_title="AI Research Agent", page_icon="🔎", layout="centered")

st.markdown(
    """
    <style>
      .stApp { background: #0f1117; }
      h1, h2, h3, p, li, label, .stMarkdown { color: #e6e8ee; }
      .pipeline { font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
                  font-size: 0.85rem; letter-spacing: .02em; color: #8b93a7; margin-bottom: 1rem; }
      .pipeline b { color: #f0f3fa; }
      .stButton>button { border-radius: 6px; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)

STAGES = ["Plan", "Review plan", "Research", "Write", "Critique", "Review report", "Done"]


def pipeline_bar(active: str) -> None:
    parts = [f"<b>{s}</b>" if s == active else s for s in STAGES]
    st.markdown('<div class="pipeline">' + "  →  ".join(parts) + "</div>", unsafe_allow_html=True)


def reset() -> None:
    for k in ("agent", "phase", "interrupt", "config", "state"):
        st.session_state.pop(k, None)


# --------------------------------------------------------------------------- #
# Sidebar — configuration
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Configuration")
    mock = st.toggle("Offline demo (no API keys)", value=True,
                     help="Uses deterministic stand-ins for the LLM and web search.")
    provider = st.selectbox("LLM provider", ["openai", "groq", "anthropic"], disabled=mock)
    model = st.text_input("Model", value="gpt-4o-mini", disabled=mock)
    max_subq = st.slider("Max sub-questions", 2, 6, 4)
    max_rev = st.slider("Max revision loops", 0, 3, 1)
    if not mock:
        st.caption("Set OPENAI_API_KEY / GROQ_API_KEY / TAVILY_API_KEY in your environment.")
    if st.button("Reset session", use_container_width=True):
        reset()
        st.rerun()

st.title("🔎 AI Research Agent")
st.caption("Plans → searches the web → synthesizes a cited report, pausing for your approval.")

phase = st.session_state.get("phase", "idle")
pipeline_bar({"idle": "Plan", "plan": "Review plan", "report": "Review report", "done": "Done"}.get(phase, "Plan"))


# --------------------------------------------------------------------------- #
# Idle — enter a topic and start
# --------------------------------------------------------------------------- #
if phase == "idle":
    topic = st.text_input("Research topic", placeholder="e.g. agentic AI design patterns")
    if st.button("Start research", type="primary", disabled=not topic):
        overrides = {"mock": mock, "max_subquestions": max_subq, "max_revisions": max_rev}
        if not mock:
            overrides.update(llm_provider=provider, llm_model=model)
        try:
            agent = ResearchAgent(get_settings(**overrides))
        except Exception as exc:
            st.error(f"Could not start: {exc}")
            st.stop()
        with st.spinner("Planning…"):
            result = agent.start(topic)
        st.session_state.update(agent=agent, config=result["config"])
        if result["done"]:
            st.session_state.update(phase="done", state=result["state"])
        else:
            st.session_state.update(phase="plan" if result["interrupt"]["type"] == "plan_review" else "report",
                                    interrupt=result["interrupt"])
        st.rerun()


# --------------------------------------------------------------------------- #
# Plan review checkpoint
# --------------------------------------------------------------------------- #
elif phase == "plan":
    payload = st.session_state["interrupt"]
    st.subheader(f"Research plan — {payload['topic']}")
    st.write("Edit the sub-questions if you like, then approve.")
    edited = st.text_area("Sub-questions (one per line)",
                          value="\n".join(payload["plan"]), height=180)

    c1, c2, c3 = st.columns(3)
    decision = None
    if c1.button("Approve", type="primary", use_container_width=True):
        new_plan = [ln.strip() for ln in edited.splitlines() if ln.strip()]
        decision = ({"action": "approve"} if new_plan == payload["plan"]
                    else {"action": "edit", "plan": new_plan})
    if c2.button("Save edits & continue", use_container_width=True):
        decision = {"action": "edit", "plan": [ln.strip() for ln in edited.splitlines() if ln.strip()]}
    if c3.button("Reject", use_container_width=True):
        decision = {"action": "reject"}

    if decision is not None:
        with st.spinner("Searching the web and drafting the report…"):
            result = st.session_state["agent"].resume(decision, st.session_state["config"])
        if result["done"]:
            st.session_state.update(phase="done", state=result["state"])
        else:
            st.session_state.update(phase="report", interrupt=result["interrupt"])
        st.rerun()


# --------------------------------------------------------------------------- #
# Report review checkpoint
# --------------------------------------------------------------------------- #
elif phase == "report":
    payload = st.session_state["interrupt"]
    crit = payload.get("critique") or {}
    if crit:
        st.info(f"Critic score: {crit.get('score')} · sufficient: {crit.get('is_sufficient')}")
    with st.container(border=True):
        st.markdown(payload["report"])
    feedback = st.text_input("Feedback for edits (optional)")

    c1, c2, c3 = st.columns(3)
    decision = None
    if c1.button("Approve", type="primary", use_container_width=True):
        decision = {"action": "approve"}
    if c2.button("Request edits", use_container_width=True):
        decision = {"action": "edit", "feedback": feedback}
    if c3.button("Reject", use_container_width=True):
        decision = {"action": "reject"}

    if decision is not None:
        with st.spinner("Applying your decision…"):
            result = st.session_state["agent"].resume(decision, st.session_state["config"])
        if result["done"]:
            st.session_state.update(phase="done", state=result["state"])
        else:
            st.session_state.update(phase="report", interrupt=result["interrupt"])
        st.rerun()


# --------------------------------------------------------------------------- #
# Done — show the final report
# --------------------------------------------------------------------------- #
elif phase == "done":
    state = st.session_state.get("state", {})
    report = state.get("report", "")
    if state.get("status") == "rejected" or not report:
        st.warning("The run ended without a final report.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Questions", len(state.get("findings", [])))
        m2.metric("Sources", len(state.get("sources", [])))
        m3.metric("Revisions", state.get("revision", 0))
        with st.container(border=True):
            st.markdown(report)
        st.download_button("Download report (.md)", report,
                           file_name="research_report.md", mime="text/markdown")
    if st.button("New research"):
        reset()
        st.rerun()
