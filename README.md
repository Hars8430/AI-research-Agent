# 🔎 AI Research Agent (LangGraph)

A stateful, **human-in-the-loop** research agent. Give it a topic; it plans the work,
searches the web for grounding evidence, synthesizes findings, drafts a **cited**
report, critiques itself, and loops until the coverage is good enough — **pausing for
your approval** at the plan and the final report.

Built with **LangGraph** (stateful graph + interrupts + checkpointer), **LangChain**
(provider-agnostic LLMs), and **Tavily** (web search). Runs fully **offline** with a
built-in mock mode, so you can try the whole flow with zero API keys.

---

## What it does

| Capability | How it's implemented |
|---|---|
| Multi-step agentic workflow | A `StateGraph` of 8 nodes: `planner → review_plan → researcher → writer → critic → (refine ↺) → review_report → finalize` |
| Autonomous plan → search → synthesize | `planner` decomposes the topic; `researcher` calls the Tavily tool per sub-question; `writer` composes a report |
| Human-in-the-loop | Two `interrupt()` checkpoints (approve / edit / reject the plan and the report), resumed with `Command(resume=...)` |
| Stateful graph + conditional branching | Typed `ResearchState` channels persisted by a checkpointer; conditional edges after the critic and each review |
| Retry logic | Search and LLM calls are wrapped with exponential-backoff retries (`tenacity`) |
| Grounded in real-time data | Every claim carries an inline `[n]` citation; a verified `## Sources` list is appended from state |
| Self-correction loop | The `critic` scores the draft; if insufficient (and under the revision cap) it adds follow-up questions and researches again |

---

## Architecture

```mermaid
graph TD
    START([start]) --> planner
    planner --> review_plan
    review_plan -. approve / edit .-> researcher
    review_plan -. reject .-> END([end])
    researcher --> writer
    writer --> critic
    critic -. insufficient & under cap .-> refine_plan
    critic -. good enough .-> review_report
    refine_plan --> researcher
    review_report -. edit .-> writer
    review_report -. approve .-> finalize
    review_report -. reject .-> END
    finalize --> END
```

- **`interrupt()`** pauses the graph and surfaces a payload to the caller; the caller
  resumes with `Command(resume=<decision>)`. A **checkpointer** (`InMemorySaver` by
  default) persists state per `thread_id`, which is what makes pause/resume work.
- Nodes are decoupled from the LLM/search via small interfaces (`ResearchModel`,
  `Searcher`), each with a **real** and a **mock** implementation — the graph is
  identical in both modes.

See [`docs/architecture.md`](docs/architecture.md) for the full walk-through.

---

## Quickstart (offline, no keys)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .

# Interactive offline demo — you'll approve the plan and the report:
python -m research_agent --topic "retrieval-augmented generation" --mock

# Or run it end-to-end automatically and save the report:
python -m research_agent --topic "vector databases" --mock --auto -o report.md
```

A sample offline output is in [`examples/sample_report.md`](examples/sample_report.md).

## Live mode (real LLM + web search)

1. Copy the env template and add your keys:

   ```bash
   cp .env.example .env
   # set OPENAI_API_KEY and TAVILY_API_KEY (get a Tavily key at tavily.com)
   ```

2. Run:

   ```bash
   # OpenAI (default)
   python -m research_agent --topic "agentic AI design patterns"

   # Groq (pip install "ai-research-agent[groq]")
   python -m research_agent --topic "LLM evaluation" --provider groq --model llama-3.3-70b-versatile
   ```

The provider is passed straight to LangChain's `init_chat_model`, so any supported
backend works (`openai`, `groq`, `anthropic`, `google_genai`, `ollama`, …).

## Web UI

```bash
pip install -e ".[ui]"
streamlit run app/streamlit_app.py
```

The UI shows the pipeline stage, renders each checkpoint as an approve / edit / reject
card, and lets you download the final report. Toggle **Offline demo** in the sidebar to
run without keys.

---

## Using it as a library

```python
from research_agent import ResearchAgent, Settings

agent = ResearchAgent(Settings(mock=True))          # or Settings() for live mode

# Fully automatic (auto-approves checkpoints):
state = agent.run("what is a vector database?")
print(state["report"])

# Or drive the checkpoints yourself:
step = agent.start("what is a vector database?")
while not step["done"]:
    payload = step["interrupt"]                     # {"type": "plan_review" | "report_review", ...}
    decision = {"action": "approve"}                # or {"action": "edit", "plan": [...]} / {"action": "reject"}
    step = agent.resume(decision, step["config"])
print(step["state"]["report"])
```

---

## Project layout

```
ai-research-agent/
├── src/research_agent/
│   ├── config.py       # env-driven settings (pydantic-settings)
│   ├── state.py        # ResearchState + structured-output schemas
│   ├── prompts.py      # planner / synth / writer / critic prompts
│   ├── llm.py          # ResearchModel: real (init_chat_model) + mock
│   ├── tools.py        # Searcher: Tavily + mock
│   ├── nodes.py        # graph nodes + conditional routers
│   ├── graph.py        # StateGraph assembly + checkpointer
│   ├── agent.py        # run / start / resume / stream wrapper
│   └── cli.py          # interactive command line
├── app/streamlit_app.py
├── tests/              # component + end-to-end smoke tests (offline)
├── docs/architecture.md
├── examples/sample_report.md
├── pyproject.toml · requirements.txt · Makefile · .env.example
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The suite runs the **entire graph offline** — both human checkpoints, plan editing,
rejection, and the report grounding — with no network calls.

## Configuration

All settings are env vars (or `.env`): `LLM_PROVIDER`, `LLM_MODEL`, `TEMPERATURE`,
`MAX_SUBQUESTIONS`, `MAX_RESULTS`, `MAX_REVISIONS`, `QUALITY_THRESHOLD`, `MOCK`, and the
API keys. CLI flags (`--provider`, `--model`, `--mock`) override them per run.

## Notes & extensions

- **Durable runs:** swap `InMemorySaver` for `langgraph.checkpoint.sqlite.SqliteSaver`
  in `graph.build_graph` to survive restarts.
- **Parallel research:** the per-question loop in `researcher` can be fanned out with
  LangGraph's `Send` for map-reduce over sub-questions.
- **Grounding:** the writer is instructed not to invent a reference list; the `## Sources`
  section is built from structured state so citations always match retrieved URLs.

## License

MIT — see [`LICENSE`](LICENSE).
