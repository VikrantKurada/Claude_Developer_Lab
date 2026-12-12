"""
Settings for the lab: which model back end answers, and how to reach it.

WHY THIS FILE EXISTS
--------------------
Every lesson asks a language model to do something. Which model answers is a
deployment decision, not a property of the lesson, so it lives here, in one
place, outside the lesson code. This is the same separation you want in a real
product: code that says WHAT to ask, configuration that says WHO answers.

THE THREE BACK ENDS ("providers")
---------------------------------
    ollama   A model running on your own machine through Ollama. THE DEFAULT.
             Free, private, works without an account or a network connection.
    claude   The real Claude API, through the official `anthropic` Python SDK.
             Optional. Needs `pip install anthropic` and credentials.
    offline  No model at all. Each lesson carries a small script of replies and
             plays it back. Fully deterministic: the same output every run. Used
             by the tests, and handy for reading a lesson on a train.

WHERE A SETTING COMES FROM (highest priority first)
---------------------------------------------------
    1. An argument in the code, e.g. chat(..., provider="offline")
    2. A real environment variable, e.g.  $env:LAB_PROVIDER = "claude"
       (`python run.py --provider claude` sets this for you)
    3. A line in the `.env` file at the project root
    4. The default written in this file

Real environment variables beat the `.env` file on purpose. It is the same rule
most deployment platforms follow: the file holds your everyday defaults, the
environment overrides them for one run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# The project root is the folder that contains `lab/`, `lessons/` and `run.py`.
ROOT = Path(__file__).resolve().parent.parent

PROVIDERS = ("ollama", "claude", "offline")

# Defaults, gathered in one place so they are easy to find and change.
DEFAULT_PROVIDER = "ollama"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"   # where the Ollama server listens
DEFAULT_OLLAMA_MODEL = "auto"                    # "auto" = pick a suitable installed model
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"         # the current general-purpose Claude model


def load_env_file(path: Path | None = None) -> dict[str, str]:
    """Read KEY=VALUE lines from `.env` into os.environ and return what was read.

    This is a deliberately tiny parser (the popular `python-dotenv` package does
    the same job with more features) so the lab needs nothing installed.

    Rules:
      * blank lines and lines starting with `#` are ignored
      * surrounding quotes around a value are removed
      * a variable that is ALREADY set in the real environment is left alone
        (see "where a setting comes from" at the top of this file)

    SECURITY NOTE: `.env` is where an API key would live on a developer machine.
    It is listed in `.gitignore` so it is never committed. Nothing in this lab
    ever prints a value read from it.
    """
    path = path or ROOT / ".env"
    found: dict[str, str] = {}
    if not path.exists():
        return found
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if not key:
            continue
        found[key] = value
        # setdefault = "only if not already set": the real environment wins.
        os.environ.setdefault(key, value)
    return found


@dataclass(frozen=True)
class Settings:
    """A snapshot of the lab's configuration. Read-only (frozen) on purpose:
    a settings object that cannot change under you is easier to reason about."""

    provider: str             # "ollama", "claude" or "offline"
    ollama_host: str          # base URL of the Ollama server
    ollama_model: str         # a model name such as "qwen3:8b", or "auto"
    claude_model: str         # a Claude model id such as "claude-opus-5-5"
    claude_effort: str        # "" (model default), or low / medium / high / xhigh / max
    claude_refusal_fallback: bool   # ask the API to retry a declined request on another model
    show_requests: bool       # print every request body before it is sent (a debugging aid)


def _flag(name: str, default: bool) -> bool:
    """Read an on/off environment variable. Anything that is not clearly 'off' is on."""
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() not in ("0", "off", "false", "no")


def get_settings() -> Settings:
    """Build the current settings. Called on every request, so a change to the
    environment (for example by `run.py --provider ...`) takes effect at once."""
    load_env_file()
    provider = os.environ.get("LAB_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if provider not in PROVIDERS:
        raise ValueError(
            f"LAB_PROVIDER is {provider!r}; it must be one of: {', '.join(PROVIDERS)}"
        )
    return Settings(
        provider=provider,
        ollama_host=os.environ.get("LAB_OLLAMA_URL", DEFAULT_OLLAMA_HOST).rstrip("/"),
        ollama_model=os.environ.get("LAB_OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL).strip(),
        claude_model=os.environ.get("LAB_CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL).strip(),
        claude_effort=os.environ.get("LAB_CLAUDE_EFFORT", "").strip().lower(),
        claude_refusal_fallback=_flag("LAB_CLAUDE_REFUSAL_FALLBACK", True),
        show_requests=_flag("LAB_SHOW_REQUESTS", False),
    )
