"""
`lab` - the small shared toolkit behind every lesson.

    lab.llm       chat(): one function to ask a model, on any back end
    lab.config    which back end answers, read from .env and the environment
    lab.show      printing helpers so lesson output is consistent
    lab.agent     run_agent(): a readable agent loop with hooks
    lab.pricing   a price table and cost arithmetic
    lab.providers the three back ends: offline, ollama, claude

A lesson normally starts with:

    from lab import chat, show
"""

import sys

# Windows terminals often default to a legacy character encoding that cannot
# print every character a model may produce (curly quotes, accents, emoji).
# Switching standard output to UTF-8 once, here, prevents a UnicodeEncodeError
# in the middle of a lesson. `errors="replace"` means: if a character still
# cannot be shown, print a placeholder instead of crashing.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from . import show                                      # noqa: E402
from .agent import AgentResult, run_agent               # noqa: E402
from .config import ROOT, get_settings                  # noqa: E402
from .llm import (                                      # noqa: E402
    LabError,
    ProviderFeatureError,
    Reply,
    Script,
    SetupError,
    chat,
    claude_client,
    claude_model,
    claude_request,
    current_provider,
    estimate_tokens,
    text_of,
    tool_call,
)
from .notebook import in_notebook, notebook_friendly_asyncio  # noqa: E402



def run_lesson(main) -> None:
    """Run a lesson's `main()` and turn the lab's own errors into plain advice.

    Every lesson ends with:

        if __name__ == "__main__":
            run_lesson(main)

    If the model back end is not ready (Ollama not started, a package missing, no
    credentials) the lesson stops with instructions instead of a stack trace.

    In a notebook (all_lessons.ipynb) the same lesson code runs in a cell; see
    lab/notebook.py for the small differences that makes."""
    notebook = in_notebook()

    def stop(exit_code: int) -> None:
        # A script reports success or failure through its exit code (run.py and
        # the tests read it). A notebook cell has no exit code: just return.
        if not notebook:
            sys.exit(exit_code)

    try:
        if notebook:
            with notebook_friendly_asyncio():
                main()
        else:
            main()
    except SetupError as error:
        print("\nSETUP NEEDED\n" + "-" * 12)
        print(error)
        stop(2)
    except LabError as error:
        print("\nTHE LESSON STOPPED\n" + "-" * 18)
        print(error)
        stop(1)
    except KeyboardInterrupt:
        print("\nStopped.")
        if notebook:
            # Pass the interrupt on, so the cell ends as interrupted and any cells
            # queued after it (Run All) do not start, just as a script run stops.
            raise
        stop(130)


__all__ = [
    "AgentResult", "LabError", "ProviderFeatureError", "ROOT", "Reply", "Script", "SetupError",
    "chat", "claude_client", "claude_model", "claude_request", "current_provider", "estimate_tokens", "get_settings", "run_agent", "run_lesson", "show",
    "text_of", "tool_call",
]
