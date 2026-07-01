"""Runtime configuration, loaded from environment variables or a local ``.env`` file.

All fields can be overridden by env vars of the same name in upper case, e.g.
``LLM_PROVIDER=groq``, ``MAX_REVISIONS=3``, ``MOCK=1``.
"""

from __future__ import annotations

from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM provider ---------------------------------------------------------
    # provider is passed to langchain's init_chat_model: "openai", "groq",
    # "anthropic", "google_genai", "ollama", ...
    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    temperature: float = 0.2

    # --- API keys (read from env; never hard-code) ----------------------------
    openai_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    tavily_api_key: Optional[str] = None

    # --- Workflow tuning ------------------------------------------------------
    max_subquestions: int = 4        # how many sub-questions the planner produces
    max_results: int = 5             # web results fetched per sub-question
    max_revisions: int = 2           # cap on the critic-driven research loop
    quality_threshold: float = 0.7   # critic score below which we revise (0-1)

    # --- Modes ----------------------------------------------------------------
    # When True, the agent uses deterministic offline stand-ins for the LLM and
    # web search so the entire graph runs with zero API keys (great for demos/CI).
    mock: bool = False


def get_settings(**overrides) -> "Settings":
    """Build a Settings object, applying any keyword overrides on top of the env."""
    return Settings(**overrides)
