"""
Printing helpers, so every lesson's output looks the same and is easy to scan.

Nothing here teaches a model concept. It only keeps the lessons short: a lesson
says `show.reply(reply)` instead of repeating twenty lines of print statements.

All output is plain text. No colours and no special symbols, so it reads the
same in the VS Code terminal, in a log file, and when pasted into a document.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from typing import Any, Iterable

from .notebook import in_notebook, notebook_input

WIDTH = 88   # wrap long lines so traces stay readable in a normal terminal


def title(text: str) -> None:
    """The banner at the top of a lesson."""
    print()
    print("=" * WIDTH)
    print(text)
    print("=" * WIDTH)


def step(text: str) -> None:
    """A numbered or named stage inside a lesson.

    With `python run.py <lesson> --step` the lesson waits for Enter before each
    stage, so you can read (or listen to the walkthrough) at your own pace."""
    if os.environ.get("LAB_STEP") == "1" and sys.stdin.isatty():
        try:
            input("\n[press Enter for the next step] ")
        except EOFError:      # input was closed: carry on without pausing
            pass
    print()
    print(f"--- {text} " + "-" * max(3, WIDTH - len(text) - 5))


def say(text: str = "") -> None:
    """A paragraph of explanation, wrapped to the terminal width."""
    for paragraph in textwrap.dedent(text).strip("\n").split("\n\n"):
        print(textwrap.fill(" ".join(paragraph.split()), WIDTH))
        print()


def note(text: str) -> None:
    """A one-line aside, visually set apart from explanation text."""
    print(textwrap.fill(text, WIDTH, initial_indent="  > ", subsequent_indent="    "))


def value(label: str, content: Any) -> None:
    """`label: content` on one line, for facts worth noticing."""
    print(f"  {label + ':':<24} {content}")


def data(obj: Any, label: str | None = None) -> None:
    """Pretty-print a dict or list as indented JSON."""
    if label:
        print(f"  {label}:")
    for line in json.dumps(obj, indent=2, default=str, ensure_ascii=False).splitlines():
        print("    " + line)


def table(rows: Iterable[Iterable[Any]], headers: Iterable[str]) -> None:
    """A simple aligned text table."""
    headers = [str(h) for h in headers]
    rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  " + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("  " + "  ".join("-" * w for w in widths))
    for row in rows:
        print("  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def _clip(text: str, limit: int = 600) -> str:
    """Shorten very long text for display (the real value is never changed)."""
    text = str(text)
    return text if len(text) <= limit else text[:limit] + f" ... [{len(text) - limit} more characters]"


def block(content_block: dict, indent: str = "    ") -> None:
    """Print one content block in a compact, labelled form."""
    kind = content_block.get("type")
    if kind == "text":
        for line in _clip(content_block.get("text", "")).splitlines() or [""]:
            # Wrap long lines but keep the model's own line breaks.
            print(textwrap.fill(line, WIDTH, initial_indent=indent, subsequent_indent=indent) or indent)
    elif kind == "thinking":
        print(f"{indent}[thinking] {_clip(content_block.get('thinking') or '(not shown)', 300)}")
    elif kind == "tool_use":
        print(f"{indent}[tool_use] {content_block.get('name')}({json.dumps(content_block.get('input', {}))})"
              f"  id={content_block.get('id')}")
    elif kind == "tool_result":
        flag = " ERROR" if content_block.get("is_error") else ""
        # A tool result can span several lines (a CSV, a file). Indent the later
        # lines under the first, so a long result does not break the trace layout.
        lines = _clip(content_block.get("content"), 300).splitlines() or [""]
        print(f"{indent}[tool_result{flag}] for {content_block.get('tool_use_id')}: {lines[0]}")
        for line in lines[1:]:
            print(f"{indent}    {line}")
    elif kind == "image":
        print(f"{indent}[image] {content_block.get('source', {}).get('media_type', '')}")
    elif kind == "document":
        print(f"{indent}[document] {content_block.get('title', '')}")
    else:
        print(f"{indent}[{kind}] {_clip(json.dumps(content_block, default=str), 300)}")


def messages(history: list[dict]) -> None:
    """Print a conversation: one entry per message, blocks indented beneath it."""
    for index, message in enumerate(history, 1):
        print(f"  {index}. {message['role']}")
        content = message.get("content")
        if isinstance(content, str):
            block({"type": "text", "text": content})
        else:
            for content_block in content or []:
                block(content_block)


def reply(model_reply, label: str = "reply") -> None:
    """Print a Reply: its blocks, then the three things you should always look at:
    why it stopped, how many tokens it used, and how long it took."""
    print(f"  {label} from {model_reply.provider} ({model_reply.model}):")
    for content_block in model_reply.content:
        block(content_block)
    usage = model_reply.usage
    print(f"    stop_reason={model_reply.stop_reason}  "
          f"input_tokens={usage.get('input_tokens', 0)}  "
          f"output_tokens={usage.get('output_tokens', 0)}  "
          f"seconds={model_reply.seconds:.1f}")


def ask(prompt: str) -> str | None:
    """Ask the person running the lesson, and return what they typed.

    Returns None when nobody can answer (tests, run-all, output piped to a file,
    an automated notebook run), so the caller can take its "nobody is here" path.

    In a terminal both stdin and stdout are checked. On Windows the NUL device
    (what `< /dev/null` or subprocess.DEVNULL becomes) reports itself as a
    terminal, so stdin alone is not a reliable sign that a person is there.

    In a notebook neither is a terminal, yet a person is usually there: the
    question goes to the notebook's input box instead (lab/notebook.py)."""
    if in_notebook():
        return notebook_input(f"  {prompt} ")
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    try:
        return input(f"  {prompt} ")
    except EOFError:          # input was closed: nobody can answer
        print()
        return None


def confirm(question: str) -> bool:
    """Ask a yes/no question before doing something that costs money or takes long.

    Returns False without asking when nobody can answer (see ask()), so an
    unattended run never spends anything."""
    answer = ask(f"{question} [y/N]")
    if answer is None:
        note(f"{question} -> skipped (nobody can answer here).")
        return False
    return answer.strip().lower() in ("y", "yes")


def takeaways(points: Iterable[str]) -> None:
    """The closing list of a lesson: what to remember."""
    step("Key points")
    for point in points:
        print(textwrap.fill(point, WIDTH, initial_indent="  * ", subsequent_indent="    "))
    print()
