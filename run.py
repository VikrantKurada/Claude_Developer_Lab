"""
The front door of the lab: list the lessons and run them.

    python run.py                 a menu: pick a module, pick a lesson
    python run.py list            list every lesson with its number
    python run.py 2.3             run lesson 3 of module 2
    python run.py 2               run every lesson in module 2, in order
    python run.py all             run every lesson, in order
    python run.py check           check that this machine is ready
    python run.py notebook        rebuild all_lessons.ipynb from the lesson files

Options (work with any of the commands that run lessons):

    --offline                     no model: play back each lesson's scripted replies
    --provider NAME               ollama (the default), claude, or offline
    --model NAME                  use this model instead of the configured one
    --step                        wait for Enter before each stage of a lesson

HOW LESSONS ARE FOUND
---------------------
There is no registry to maintain. A lesson is any file

    lessons/<NN>_<module name>/<NN>_<lesson name>.py

and its number is simply "<module NN>.<lesson NN>". The title shown in the menu
is the first line of the file's docstring. Add a file that follows the pattern
and it appears in the menu.

HOW A LESSON IS RUN
-------------------
Each lesson is an ordinary script, and this file starts it in a separate Python
process, exactly as if you had opened it in VS Code and pressed Run. The chosen
back end is passed down through environment variables (see lab/config.py).
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LESSONS_DIR = ROOT / "lessons"

# "03_prompt_engineering" -> number 3, name "prompt engineering"
_NUMBERED = re.compile(r"^(\d\d)_(.+)$")

# Folder names are lower case; these words keep their usual capitals in titles.
_PROPER = {"api": "API", "mcp": "MCP", "claude": "Claude", "sdk": "SDK"}


def _module_title(folder_name: str) -> str:
    """ "02_messages_api_and_integration" -> "Messages API and integration"."""
    words = [_PROPER.get(word, word) for word in folder_name.split("_")]
    title = " ".join(words)
    title = title.replace("Claude code", "Claude Code")
    return title[0].upper() + title[1:]


@dataclass
class Lesson:
    number: str        # e.g. "2.3"
    module: str        # e.g. "Messages api"
    title: str         # first line of the docstring
    path: Path


def _docstring_title(path: Path) -> str:
    """Read a lesson's title without running it: parse the file and take the
    first line of its module docstring."""
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    except SyntaxError:
        return f"{path.stem} (does not parse)"
    first = doc.strip().splitlines()[0] if doc.strip() else path.stem
    # Lessons write "Lesson 2.3: Stop reasons"; the menu already shows the number.
    return re.sub(r"^Lesson\s+[\d.]+\s*[:\-]\s*", "", first).strip()


def find_lessons() -> list[Lesson]:
    """Scan lessons/ for files that follow the naming pattern, in order."""
    lessons: list[Lesson] = []
    if not LESSONS_DIR.exists():
        return lessons
    for folder in sorted(p for p in LESSONS_DIR.iterdir() if p.is_dir()):
        match = _NUMBERED.match(folder.name)
        if not match:
            continue
        module_number = int(match.group(1))
        module_name = _module_title(match.group(2))
        for file in sorted(folder.glob("*.py")):
            file_match = _NUMBERED.match(file.stem)
            if not file_match:
                continue          # helper files (no number) are not lessons
            lessons.append(Lesson(
                number=f"{module_number}.{int(file_match.group(1))}",
                module=f"{module_number}. {module_name}",
                title=_docstring_title(file),
                path=file,
            ))
    return lessons


def print_list(lessons: list[Lesson]) -> None:
    current_module = None
    for lesson in lessons:
        if lesson.module != current_module:
            current_module = lesson.module
            print(f"\n{current_module}")
        print(f"  {lesson.number:<5} {lesson.title}")
    print()


def run_lesson_file(lesson: Lesson, env: dict) -> int:
    """Start one lesson as its own Python process and return its exit code."""
    print(f"\n>>> Lesson {lesson.number}: {lesson.title}")
    print(f">>> {lesson.path.relative_to(ROOT)}")
    # sys.executable is the Python running this file, so a virtual environment
    # you activated is the one the lesson uses too.
    return subprocess.run([sys.executable, str(lesson.path)], cwd=ROOT, env=env).returncode


def check(env: dict) -> int:
    """Report what is ready on this machine, without changing anything."""
    os.environ.update(env)
    sys.path.insert(0, str(ROOT))
    from lab.config import get_settings          # imported here so `list` works even if lab is broken

    settings = get_settings()
    print(f"\nPython              {sys.version.split()[0]}")
    print(f"Selected back end   {settings.provider}")

    print("\nOllama (local model, the default)")
    try:
        from lab.providers import ollama
        models = ollama.installed_models(settings)
        chat_models = [m for m in models if "completion" in m["capabilities"]]
        print(f"  server            reachable at {settings.ollama_host}")
        print(f"  chat models       {len(chat_models)} installed")
        for m in chat_models:
            tools = "tools" if "tools" in m["capabilities"] else "no tools"
            print(f"    - {m['name']:<34} {m['size'] / 1024**3:5.1f} GB  {tools}")
        if chat_models:
            print(f"  lessons will use  {ollama.pick_model(settings, need_tools=True)}")
    except Exception as error:                   # noqa: BLE001 - report, do not crash a diagnostic
        print(f"  not ready: {str(error).splitlines()[0]}")
        print("  -> start the Ollama app (or `ollama serve`), or run lessons with --offline")

    print("\nClaude API (optional)")
    try:
        import anthropic
        print(f"  anthropic SDK     installed ({anthropic.__version__})")
    except ImportError:
        print("  anthropic SDK     not installed  ->  pip install anthropic")
    # Report only WHETHER a credential is present. Never print the value.
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    print(f"  credentials       {'found in the environment' if has_key else 'none in the environment (a sign-in profile from `ant auth login` also works)'}")
    print(f"  model             {settings.claude_model}")

    print("\nOptional packages used by a few lessons")
    for package, purpose in (("mcp", "building and calling MCP servers"),
                             ("claude_agent_sdk", "the Claude Agent SDK lesson")):
        try:
            __import__(package)
            print(f"  {package:<18}installed")
        except ImportError:
            print(f"  {package:<18}not installed ({purpose})")

    lessons = find_lessons()
    print(f"\nLessons found       {len(lessons)}")
    print("Offline mode always works:  python run.py 1.1 --offline\n")
    return 0


def menu(lessons: list[Lesson], env: dict) -> int:
    """A plain text menu. Type a lesson number, or q to quit."""
    while True:
        print_list(lessons)
        choice = input("Lesson number (e.g. 1.1), a module number, or q to quit: ").strip().lower()
        if choice in ("q", "quit", "exit", ""):
            return 0
        selected = select(lessons, choice)
        if not selected:
            print(f"No lesson matches {choice!r}.")
            continue
        for lesson in selected:
            run_lesson_file(lesson, env)
        input("\n[press Enter to return to the menu] ")


def build_notebook_file(lessons: list[Lesson]) -> int:
    """Write all_lessons.ipynb: every lesson as one cell (see lab/notebook.py)."""
    sys.path.insert(0, str(ROOT))
    from lab.notebook import NOTEBOOK_NAME, notebook_text

    target = ROOT / NOTEBOOK_NAME
    target.write_text(notebook_text(lessons, ROOT), encoding="utf-8", newline="\n")
    print(f"Wrote {target.name}: {len(lessons)} lessons, one cell each.")
    print("Open it in VS Code, pick the .venv kernel, and run the setup cell first.")
    return 0


def select(lessons: list[Lesson], what: str) -> list[Lesson]:
    """Turn "2.3", "2" or "all" into the lessons it means."""
    if what == "all":
        return lessons
    if re.fullmatch(r"\d+", what):                       # a whole module
        return [l for l in lessons if l.number.split(".")[0] == str(int(what))]
    if re.fullmatch(r"\d+\.\d+", what):                  # one lesson
        module, lesson = what.split(".")
        return [l for l in lessons if l.number == f"{int(module)}.{int(lesson)}"]
    return []


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the lab's lessons.",
        epilog="Examples:  python run.py   |   python run.py 2.3   |   python run.py all --offline",
    )
    parser.add_argument("what", nargs="?", default="menu",
                        help="a lesson (2.3), a module (2), all, list, check, or notebook")
    parser.add_argument("--offline", action="store_true", help="no model: scripted replies")
    parser.add_argument("--provider", choices=("ollama", "claude", "offline"),
                        help="which back end answers")
    parser.add_argument("--model", help="model name to use with the chosen back end")
    parser.add_argument("--step", action="store_true", help="pause before each stage of a lesson")
    args = parser.parse_args()

    # Options become environment variables for the lesson processes.
    env = dict(os.environ)
    # Lessons import `lab` from the project root wherever they are started from.
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    # Keep the project folders free of __pycache__ folders: lessons are short
    # scripts, so caching compiled bytecode saves nothing worth the clutter.
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    provider = "offline" if args.offline else args.provider
    if provider:
        env["LAB_PROVIDER"] = provider
    if args.model:
        env["LAB_CLAUDE_MODEL" if provider == "claude" else "LAB_OLLAMA_MODEL"] = args.model
    if args.step:
        env["LAB_STEP"] = "1"

    lessons = find_lessons()
    if args.what == "list":
        print_list(lessons)
        return 0
    if args.what == "check":
        return check(env)
    if args.what == "notebook":
        return build_notebook_file(lessons)
    if args.what == "menu":
        return menu(lessons, env)

    selected = select(lessons, args.what)
    if not selected:
        print(f"No lesson matches {args.what!r}. Try:  python run.py list")
        return 1
    failed = [l.number for l in selected if run_lesson_file(l, env) != 0]
    if len(selected) > 1:
        print(f"\nRan {len(selected)} lessons; {len(failed)} did not finish cleanly"
              + (f": {', '.join(failed)}" if failed else "."))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
