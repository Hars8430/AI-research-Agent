# Architecture

This document explains how the agent is put together and why.

## Design goals

1. **Autonomy with oversight.** The agent should do the mechanical work (planning,
   searching, synthesizing, writing) on its own, but hand judgment calls (is this plan
   right? is this report good?) back to a human.
2. **Grounded output.** No claim without a citation to a retrieved source.
3. **Robustness.** Transient API failures shouldn't sink a run; weak drafts should
   trigger more research rather than shipping.
4. **Runs anywhere.** The full workflow must be demoable and testable offline.

## The graph

The workflow is a LangGraph `StateGraph`. Nodes read the shared `ResearchState` and
return partial updates; edges (some conditional) decide what runs next.

```
START → planner → review_plan ─┬─(approve/edit)→ researcher → writer → critic ─┬─(insufficient)→ refine_plan → researcher
                               └─(reject)→ END                                 └─(sufficient)→ review_report ─┬─(approve)→ finalize → END
                                                                                                              ├─(edit)→ writer
                                                                                                              └─(reject)→ END
```

### Nodes

| Node | Role |
|---|---|
| `planner` | Decomposes the topic into ≤ `MAX_SUBQUESTIONS` searchable sub-questions (structured output). |
| `review_plan` | **Human checkpoint.** `interrupt()` surfaces the plan; the human approves, edits, or rejects. |
| `researcher` | For each *new* sub-question: retries a Tavily search, dedups sources into a global numbered list, and writes a grounded synthesis. |
| `writer` | Composes the markdown report from all findings, preserving inline `[n]` citations; the agent appends a verified `## Sources` section. |
| `critic` | Scores the draft (structured output) and, if weak, proposes follow-up sub-questions. |
| `refine_plan` | Adds the follow-ups to the plan and increments the revision counter. |
| `review_report` | **Human checkpoint.** Approve / request edits (with feedback) / reject. |
| `finalize` | Marks the run done. |

### Conditional routers

- `route_after_review_plan` → `researcher` if approved, else `END`.
- `route_after_critic` → `refine_plan` if the report is insufficient *and*
  `revision < MAX_REVISIONS`, else `review_report`. This is the self-correction loop,
  bounded so it always terminates.
- `route_after_review_report` → `writer` on edit, `finalize` on approve, `END` on reject
  (edit passes are also capped).

## State

`ResearchState` is a `TypedDict` of channels. Fields we fully replace each step
(`findings`, `sources`, `plan`, `report`) use last-write-wins semantics — no reducers
needed. Loop control lives in `revision` / `max_revisions` / `quality_threshold`.

## Human-in-the-loop mechanics

`interrupt(payload)` raises a special exception caught by the runtime; the runtime
checkpoints the full state under the current `thread_id` and returns the payload to the
caller. The caller resumes with `Command(resume=<decision>)`, and **the node re-runs
from the top** — so review nodes call `interrupt` first and keep any pre-interrupt work
side-effect free. A checkpointer is mandatory for this; we default to `InMemorySaver`
and can drop in `SqliteSaver` for durability across restarts.

The `ResearchAgent` wrapper hides the stream/resume loop behind `start()` / `resume()`
(interactive) and `run()` (auto-approve everything).

## Grounding & retries

- **Grounding:** sources are collected as structured records with stable numeric ids;
  syntheses cite those ids; the final `## Sources` section is generated from the record
  list, so citations can never drift from the URLs actually retrieved.
- **Retries:** `TavilySearcher.search` and the real model's `_chat` / `_structured`
  calls are wrapped with `tenacity` exponential backoff (3 attempts), so a flaky network
  or rate-limit blip is retried rather than fatal.

## Real vs. mock

The graph depends on two interfaces, each with a real and an offline implementation:

- `ResearchModel` → `LLMResearchModel` (LangChain `init_chat_model`) / `MockResearchModel`
- `Searcher` → `TavilySearcher` (`langchain-tavily`) / `MockSearcher`

`get_model` / `get_searcher` pick the implementation from `Settings.mock`. Because the
graph, nodes, and state are identical in both modes, the offline smoke tests exercise
the exact production code paths — only the leaf LLM/search calls change.
