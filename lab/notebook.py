"""
Running lessons inside a Jupyter notebook, and building that notebook.

The lessons are ordinary scripts in lessons/. `all_lessons.ipynb` puts every one
of them in a single notebook, one code cell per lesson, so you can read and run
the whole lab from one place instead of opening 105 files. This module does two
things for that:

1. HELPS A LESSON RUN IN A NOTEBOOK (used by `run_lesson` and `show.confirm`).
   A notebook is not a terminal, and three script habits need a gentler form:

     sys.exit()     ends a script with an exit code. In a notebook it would only
                    print an alarming "SystemExit" message, so the lesson simply
                    returns instead.
     asyncio.run()  starts an event loop for async code. A notebook kernel is
                    already running its own event loop, and asyncio.run() refuses
                    to start a second one in the same thread. While a lesson runs
                    in a notebook, asyncio.run() hands the coroutine to a short-
                    lived helper thread that has no loop, runs it there and waits.
                    The lesson's code stays exactly as you would write it.
     input()        a notebook can ask a question (VS Code shows an input box at
                    the top of the window), so show.ask() and show.confirm() ask
                    there instead of assuming nobody is present. A notebook run
                    with no way to answer (an automated run of the whole file)
                    counts as "nobody", so nothing is spent.

   Stopping works too: the Interrupt button stops a lesson even while its async
   part runs in the helper thread, and the cells queued after it do not run.

2. BUILDS THE NOTEBOOK from the lesson files (`python run.py notebook`).
   The .py files stay the single source of truth: tests, the voice-over and
   `run.py` all use them. The notebook is regenerated from them, so the two
   cannot drift apart unnoticed (tests/test_notebook.py checks it is current).
   Edit a cell freely to experiment; rebuilding overwrites such edits.
"""

from __future__ import annotations

import ast
import asyncio
import json
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

NOTEBOOK_NAME = "all_lessons.ipynb"


# --------------------------------------------------------------------------- #
# 1. Running inside a notebook
# --------------------------------------------------------------------------- #

def in_notebook() -> bool:
    """True when this code runs in a Jupyter kernel (including VS Code notebooks).

    IPython is only imported if something else already imported it, so a plain
    script never pays for the check. A Jupyter kernel uses the shell class
    `ZMQInteractiveShell` (or a subclass of it, as in Colab or Spyder); the
    terminal `ipython` program does not, and it behaves like a terminal, so it
    is treated as one."""
    ipython = sys.modules.get("IPython")
    if ipython is None:
        return False
    shell = ipython.get_ipython()
    return shell is not None and any(
        cls.__name__ == "ZMQInteractiveShell" for cls in type(shell).__mro__)


@contextmanager
def notebook_friendly_asyncio() -> Iterator[None]:
    """While the `with` block runs, make asyncio.run() work inside a notebook.

    Outside a running event loop nothing changes: the real asyncio.run() is
    called. Inside one (a notebook cell), the coroutine runs to the end in a
    helper thread with its own fresh loop, and its result or exception comes
    back here exactly as asyncio.run() would return or raise it.

    If you press Interrupt meanwhile, the coroutine is cancelled inside the
    helper's loop (so a lesson stops making requests) and the interrupt is
    passed on. Code that blocks without awaiting cannot be cancelled; the
    helper then finishes on its own, but the cell still stops."""
    original = asyncio.run

    def run(main, **kwargs):
        try:
            asyncio.get_running_loop()
        except RuntimeError:                      # no loop in this thread: the normal case
            return original(main, **kwargs)
        outcome: dict = {}
        started = threading.Event()

        async def tracked():
            # Remember the task and its loop, so the main thread can cancel it.
            outcome["loop"], outcome["task"] = asyncio.get_running_loop(), asyncio.current_task()
            started.set()
            return await main

        def worker() -> None:
            try:
                # The real asyncio.run(): a fresh loop in this thread, and a clean
                # shutdown of leftover tasks when the coroutine is done.
                outcome["value"] = original(tracked(), **kwargs)
            except BaseException as error:        # hand every failure back to the caller
                outcome["error"] = error
            finally:
                started.set()

        helper = threading.Thread(target=worker, name="lab-asyncio-run", daemon=True)
        helper.start()
        try:
            # Wait in short slices: on Windows one long join() would not notice
            # the Interrupt button until the coroutine had finished by itself.
            while helper.is_alive():
                helper.join(0.1)
        except KeyboardInterrupt:
            started.wait(1)
            if "task" in outcome:
                outcome["loop"].call_soon_threadsafe(outcome["task"].cancel)
            helper.join(5)
            raise
        if "error" in outcome:
            raise outcome["error"]
        return outcome.get("value")

    asyncio.run = run
    try:
        yield
    finally:
        asyncio.run = original                    # leave the kernel as we found it


def notebook_input(prompt: str) -> str | None:
    """Ask through the notebook's input box and return what was typed.

    Returns None when this notebook run cannot ask: an automated run of the whole
    file has no input box, and input() then raises StdinNotImplementedError."""
    try:
        return input(prompt)
    except (EOFError, NotImplementedError):      # StdinNotImplementedError is one of these
        return None


# --------------------------------------------------------------------------- #
# 2. Building the notebook
# --------------------------------------------------------------------------- #

def _source(text: str) -> list[str]:
    """Notebook files store a cell's text as a list of lines."""
    lines = text.splitlines(keepends=True)
    if lines and lines[-1].endswith("\n"):
        lines[-1] = lines[-1][:-1]
    return lines


def _markdown(cell_id: str, text: str) -> dict:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": _source(text)}


def _code(cell_id: str, text: str) -> dict:
    return {"cell_type": "code", "id": cell_id, "metadata": {}, "execution_count": None,
            "outputs": [], "source": _source(text)}


def _with_preamble(code: str, relative_path: str) -> str:
    """Return the lesson's code with two lines added that set `__file__`.

    A script knows its own location through `__file__`, and the lessons use it
    to find the project root and their data/ folder. A notebook cell has no file,
    so the builder supplies it. The lines go after the docstring and any
    `from __future__` import, because Python requires those to come first."""
    tree = ast.parse(code)
    insert_after = 0                              # line number; 0 means "at the very top"
    for index, node in enumerate(tree.body):
        is_docstring = (index == 0 and isinstance(node, ast.Expr)
                        and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))
        is_future = isinstance(node, ast.ImportFrom) and node.module == "__future__"
        if not (is_docstring or is_future):
            break
        insert_after = node.end_lineno
    parts = ", ".join(repr(part) for part in Path(relative_path).parts)
    preamble = (
        "\n# Added by the notebook builder: where this lesson's file lives, so it finds its\n"
        "# data exactly as it does when run as a script. LAB_ROOT comes from the setup cell.\n"
        "from pathlib import Path as _Path\n"
        f"__file__ = str(_Path(globals().get('LAB_ROOT', '.')).resolve().joinpath({parts}))\n"
    )
    lines = code.splitlines(keepends=True)
    return "".join(lines[:insert_after]) + preamble + "".join(lines[insert_after:])


INTRO = """\
# Claude Developer Lab: every lesson in one notebook

Each code cell below is one complete lesson, with all its comments. Run a cell to run
that lesson; its output appears underneath, as it would in the terminal (long output
scrolls inside the cell).

**How to use it**

1. **Pick the kernel**: top right, *Select Kernel* > *Python Environments* > `.venv`.
   That environment has the optional packages a few lessons use.
2. **Run the setup cell** just below (Shift+Enter). It finds the project folder and
   lets you choose who answers: your local Ollama model, the offline scripted
   replies, or the Claude API.
3. **Jump between lessons** with the *Outline* view (Explorer side bar): every module
   and lesson has a heading there. The arrow beside a lesson heading folds that lesson;
   the bar to the left of a code cell collapses its code and keeps the output.
4. **Run one lesson at a time**, in any order. A lesson takes from a few seconds to a
   couple of minutes on a local model. The *Interrupt* button stops a running lesson.

When a lesson asks you something (an approval, or before spending money on the
Claude back end), the question appears in the input box at the top of VS Code.

**The lessons' comments mention terminal options.** In the notebook:

| In the comments | In this notebook |
|---|---|
| `--offline`, `--provider claude` | set `PROVIDER` in the setup cell and run it again |
| `--model NAME` | add `os.environ["LAB_OLLAMA_MODEL"] = "NAME"` (or `LAB_CLAUDE_MODEL`) to the setup cell |
| `--step` (pause between steps) | not needed: read the output at your own pace |
| `python run.py 2.3` | run the cell under the heading *Lesson 2.3* |

**This notebook is generated** from the files in `lessons/`. Experiment in the cells
freely, but `python run.py notebook` rebuilds it from the files and replaces such
edits. To keep a change, make it in the lesson's `.py` file and rebuild.
"""

SETUP = """\
# SETUP: run this cell first.
#
# Who answers the lessons below (run this cell again after changing it):
#   ""          use the setting from your .env file (the default is "ollama")
#   "ollama"    a model on this machine: free and private
#   "offline"   each lesson's scripted replies: no model needed, same output every time
#   "claude"    the Claude API: costs money; the dearer lessons ask before spending
PROVIDER = ""

import os
import sys
from pathlib import Path

# Find the project folder (the one that holds run.py), wherever this notebook runs from.
LAB_ROOT = next((folder for folder in (Path.cwd(), *Path.cwd().parents)
                 if (folder / "run.py").exists() and (folder / "lessons").is_dir()), None)
if LAB_ROOT is None:
    raise RuntimeError("Open this notebook from the Claude_Developer_Lab folder.")

os.chdir(LAB_ROOT)                          # lessons read and write paths relative to it
sys.path.insert(0, str(LAB_ROOT))           # so every lesson can `import lab`
os.environ["PYTHONPATH"] = str(LAB_ROOT)    # ...and so can helper processes some lessons start
sys.dont_write_bytecode = True              # no __pycache__ folders in the project
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
# Remember LAB_PROVIDER as it was before this cell first ran, so that "" can go
# back to it after another choice. (Other changes to .env apply after
# Restart, because a setting read once stays in this kernel's environment.)
_PROVIDER_BEFORE = globals().get("_PROVIDER_BEFORE", os.environ.get("LAB_PROVIDER"))
if PROVIDER:
    os.environ["LAB_PROVIDER"] = PROVIDER   # takes effect at once, also between lessons
elif _PROVIDER_BEFORE is None:
    os.environ.pop("LAB_PROVIDER", None)    # .env (or the default) decides again
else:
    os.environ["LAB_PROVIDER"] = _PROVIDER_BEFORE

from lab import current_provider

print("Lab folder:", LAB_ROOT)
print("Python:    ", sys.executable)    # should be the .venv inside the lab folder
print("Back end:  ", current_provider())
"""


def build_notebook(lessons: Iterable, root: Path) -> dict:
    """The notebook as a dict, ready for json.dump.

    `lessons` are the Lesson records from run.find_lessons(): each has a number
    ("2.3"), a module ("2. The Messages API and integration"), a title and a path."""
    cells = [_markdown("intro", INTRO), _code("setup", SETUP)]
    lessons = list(lessons)
    modules: dict[str, list] = {}
    for lesson in lessons:
        modules.setdefault(lesson.module, []).append(lesson)

    for module, members in modules.items():
        number = module.split(".")[0]
        listing = "\n".join(f"- Lesson {l.number}: {l.title}" for l in members)
        cells.append(_markdown(f"module-{number}", f"## Module {module}\n\n{listing}"))
        for lesson in members:
            relative = lesson.path.relative_to(root).as_posix()
            slug = lesson.number.replace(".", "-")
            cells.append(_markdown(
                f"about-lesson-{slug}",
                f"### Lesson {lesson.number}: {lesson.title}\n\n"
                f"Source file: `{relative}`. Run the cell below to run the lesson."))
            code = lesson.path.read_text(encoding="utf-8")
            cells.append(_code(f"lesson-{slug}", _with_preamble(code, relative)))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def notebook_text(lessons: Iterable, root: Path) -> str:
    """The notebook file's text, as `python run.py notebook` writes it."""
    return json.dumps(build_notebook(lessons, root), indent=1, ensure_ascii=False) + "\n"
