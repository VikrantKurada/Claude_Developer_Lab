"""
Lesson 5.3: Orchestrator and subagents - splitting work across context windows

WHAT YOU WILL LEARN
-------------------
* The orchestrator-worker pattern: a LEAD agent plans and writes the answer,
  WORKERS (subagents) each do one piece in a context window of their own and
  hand back only a short report.
* That the isolation runs in both directions, so two pieces of text are the
  whole interface: the BRIEF going down and the REPORT coming back.
* How to give each role only the tools it needs, and how to cap the number of
  workers, their depth and their spend in code.
* How to count what a split really costs, and the one question that decides
  whether to split at all: does the lead need the working, or only the result?
* What a new subagent in Claude Code already has when it starts (and what a
  fork copies), so you know which facts a brief must carry.

WHY IT MATTERS
--------------
"Add more agents" is a tempting answer in agent design, and often a wrong one. A split
buys a clean window for the lead and, for independent pieces, a shorter wait.
It costs more tokens in total, and the lead can no longer see how an answer was
reached. Used on the wrong task it makes the product slower, dearer and worse
at the same time. This lesson runs one task four ways so you can see each
effect in numbers, and then shows the same design in Claude's own runtimes.

HOW TO RUN
----------
    python run.py 5.3                    the lead and workers are your local model
    python run.py 5.3 --offline          scripted replies, the same every run
    python run.py 5.3 --provider claude  lead on your Claude model, workers on a cheaper one

WORDS USED
----------
orchestrator    the lead agent: it splits the work, delegates, combines results.
subagent        a worker: a second agent loop with its own, separate message list.
context window  everything a model can see in one request (lesson 1.1).
brief           the task text the lead writes for a worker. The worker's only input.
report          the worker's final message. The only thing the lead gets back.
least privilege give each role the smallest set of tools that does its job.
fork            a subagent that starts with a copy of the conversation so far,
                instead of an empty one plus a brief (Claude Code, step 8).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402

from lab import (ROOT, LabError, Script, claude_model, claude_request,  # noqa: E402
                 current_provider, estimate_tokens, pricing, run_agent, run_lesson,
                 show, text_of, tool_call)

# SOURCES for step 8 and the test-run check in step 5 (read December 2026):
#   https://code.claude.com/docs/en/sub-agents        what loads at startup, skills, forks
#   https://code.claude.com/docs/en/agent-sdk/subagents     what subagents inherit
#   https://code.claude.com/docs/en/agent-sdk/claude-code-features   setting_sources
#   https://code.claude.com/docs/en/memory            imports, comments, rules with `paths`
#   https://code.claude.com/docs/en/prompt-caching    subagents, forks and the cache

DATA = Path(__file__).resolve().parent / "data"
SCRIPTED = json.loads((DATA / "03_scripted_runs.json").read_text(encoding="utf-8"))

# The material: six short supplier contracts of a bicycle workshop. Agents see
# them under tidy paths such as "contracts/01_northgate_tyres.txt".
CONTRACTS = {"contracts/" + path.name.removeprefix("03_contract_"): path.read_text(encoding="utf-8")
             for path in sorted(DATA.glob("03_contract_*.txt"))}
BUG_PATH = "services/labour_charge.py"           # the small bug used in step 5
BUG_SOURCE = (DATA / "03_labour_charge_bug.txt").read_text(encoding="utf-8")

# A real Claude Code subagent definition from the sample repository. The lesson
# uses its text as the workers' system prompt (step 1 prints it).
AGENT_FILE = ROOT / "sample_workspace" / ".claude" / "agents" / "contract-reader.md"

# MODEL TIERS. The lead needs judgement (plan, check, combine). The workers
# mostly read, which is many input tokens and little hard reasoning, so they
# can run on the smallest tier. On the claude back end the lesson really sends
# the workers' requests to WORKER_MODEL. A local model plays both parts.
# LEAD_MODEL is your configured Claude model, or the lab's default when
# lab/pricing.py has no price for it. It names the lead's model in the price
# arithmetic of step 3 and in the shapes of step 7.
LEAD_MODEL = claude_model() if claude_model() in pricing.MODELS else "claude-opus-5-5"
WORKER_MODEL = "claude-haiku-5-5"

# Ollama picks a default context length from the graphics card's memory (4k
# tokens on cards under 24 GiB, per docs.ollama.com). When this lab's local
# server got a longer prompt it cut it WITHOUT an error (lesson 3.1 shows it;
# the Ollama docs do not describe it, so test your own version). Asking for
# 8,192 tokens keeps every request here whole.
LOCAL = {"ollama": {"options": {"num_ctx": 8192}}}

# CAPS, IN CODE. A sentence in the lead's prompt ("use at most three workers")
# is a request to one model. It is not a limit, and it never even reaches a
# worker's own loop. These numbers are checked by the harness on every spawn.
MAX_WORKERS = 3          # how many workers one task may start
FILES_PER_WORKER = 2     # how many files one brief may hand to one worker
TOKEN_BUDGET = 30_000    # tokens all workers together may use before spawning stops
REPORT_LIMIT = 1_500     # characters of a report the lead is allowed to receive

LEAD_SYSTEM = (
    "You are the lead agent for the back office of Spoke & Sprocket, a bicycle workshop. "
    "You plan the work and write the final answer. You cannot open files yourself; workers "
    "can. Hand each worker a batch of exactly two files with the delegate tool (three "
    "workers for six files), and make all the "
    "delegate calls in the same reply so the workers can run side by side. A worker knows "
    "nothing about this conversation, so every brief must stand on its own. When all "
    "reports are back, answer the user from the reports. If a report lists an obstacle, "
    "show it in your answer. Never fill a gap with a guess."
)
SINGLE_SYSTEM = ("You answer questions about the supplier contracts of Spoke & Sprocket, a bicycle "
                 "workshop. Read every contract with read_file before you answer.")
BUG_SYSTEM = ("You work on one step of a bug fix in a small Python file. Do only what the request "
              "asks. Finish with three headings: ## Findings, ## Evidence, ## Obstacles.")

# --------------------------------------------------------------------------- #
# Tools and roles
# --------------------------------------------------------------------------- #

TOOLS = {
    "read_file": {
        "name": "read_file",
        "description": "Return the full text of one file. Read-only.",
        "input_schema": {"type": "object", "required": ["path"], "properties": {
            "path": {"type": "string", "description": "The path exactly as it was given to you."}}},
    },
    "run_cases": {
        "name": "run_cases",
        "description": "Run the billing test cases against services/labour_charge.py and return each result.",
        "input_schema": {"type": "object", "properties": {}},
    },
    "edit_file": {
        "name": "edit_file",
        "description": "Replace one exact piece of text in a file with new text.",
        "input_schema": {"type": "object", "required": ["path", "old", "new"], "properties": {
            "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}},
    },
    # THE LEAD CALLS A WORKER LIKE A TOOL. From the lead's side, delegation is an
    # ordinary tool call: text in (the brief), compact text out (the report).
    # The description does two jobs, exactly as a subagent's `description` does
    # in Claude Code: it tells the lead WHEN to delegate, and it shapes the brief
    # the lead writes ("put the exact file paths in"). A vague description here
    # produces vague briefs.
    "delegate": {
        "name": "delegate",
        "description": (
            "Hand one self-contained reading task to a contract-reader worker and get back its "
            "short report (Findings / Evidence / Obstacles). The worker starts with an empty "
            "conversation: it has NOT seen the user's request or anything you know. Put in the "
            "brief: the exact file paths to read (at most two), the questions to answer for each file, any "
            "requirement from the user that changes the answer, and when the worker is done. "
            "To run workers side by side, call this tool several times in ONE reply."
        ),
        "input_schema": {"type": "object", "required": ["brief"], "properties": {
            "brief": {"type": "string", "description": "Everything the worker needs. It can see nothing else."}}},
    },
}

# LEAST PRIVILEGE PER ROLE. A role is a system prompt plus a tool list. The
# list follows the job: research reads, so it gets no tool that changes
# anything; only the role whose job is to change a file may edit. The Agent
# SDK documentation gives the same kind of sets with Claude Code's built-in
# tool names:
#   read-only analysis   Read, Grep, Glob
#   test execution       Bash, Read, Grep
#   code modification    Read, Edit, Write, Grep, Glob
# and notes that LEAVING THE LIST OUT gives a subagent every tool available
# to subagents. An omitted list is the most permissive choice, not a neutral one.
WRITE_TOOLS = {"edit_file"}
ROLES = {
    "lead":            {"tools": ["delegate"],                           "may_change_files": False, "system": LEAD_SYSTEM},
    "single-agent":    {"tools": ["read_file"],                          "may_change_files": False, "system": SINGLE_SYSTEM},
    "contract-reader": {"tools": ["read_file"],                          "may_change_files": False, "system": ""},
    "reproducer":      {"tools": ["read_file", "run_cases"],             "may_change_files": False, "system": BUG_SYSTEM},
    "diagnoser":       {"tools": ["read_file"],                          "may_change_files": False, "system": BUG_SYSTEM},
    "fixer":           {"tools": ["read_file", "edit_file"],             "may_change_files": True,  "system": BUG_SYSTEM},
    "debugger":        {"tools": ["read_file", "run_cases", "edit_file"], "may_change_files": True,  "system": BUG_SYSTEM},
}


def tools_for(role_name: str) -> list[dict]:
    """The tool definitions for a role, after a ROLE CHECK.

    The check is deliberately boring code: a read-only role with a tool that
    writes is a configuration mistake, and it is caught here, before any model
    is called. (TRY THIS 1 makes it fire.)"""
    role = ROLES[role_name]
    wrong = [name for name in role["tools"] if name in WRITE_TOOLS and not role["may_change_files"]]
    if wrong:
        raise LabError(f"Role check failed: '{role_name}' is a read-only role, but its tool list "
                       f"contains {wrong}. Remove the tool, or decide on purpose that this role "
                       "may change files and set may_change_files to True.")
    return [TOOLS[name] for name in role["tools"]]


def check_cases(source: str) -> tuple[int, str]:
    """Run the billing cases against one version of the bug file.
    Returns (number of failed cases, one line per case). This is real code, not
    a script: step 5 uses it to check what each approach actually achieved."""
    cases = SCRIPTED["bug_cases"]
    namespace: dict = {}
    try:
        exec(source, namespace)      # our own ten-line data file, in an empty namespace
        lines, failed = [], 0
        for minutes, expected in cases:
            got = namespace["labour_charge_pence"](minutes)
            failed += got != expected
            lines.append(f"minutes={minutes}: expected {expected}, got {got} -> "
                         + ("pass" if got == expected else "FAIL"))
        return failed, "\n".join(lines)
    except Exception as error:       # noqa: BLE001 - a bad edit must not stop the lesson
        return len(cases), f"the file no longer runs: {error}"


def make_handlers(files: dict) -> dict:
    """The Python behind the file tools, working on one dict of {path: text}.
    A failure is raised; the agent loop turns it into an error tool_result that
    the model can read and react to (lesson 4.2)."""
    def read_file(path: str = "") -> str:
        if path not in files:
            raise FileNotFoundError(f"There is no file at {path!r}.")
        return files[path]

    def edit_file(path: str = "", old: str = "", new: str = "") -> str:
        if path not in files or not old or old not in files[path]:
            raise ValueError("Nothing was changed: the path or the text to replace was not found.")
        files[path] = files[path].replace(old, new, 1)
        return "Edited."

    def run_cases() -> str:
        return check_cases(files[BUG_PATH])[1]

    return {"read_file": read_file, "edit_file": edit_file, "run_cases": run_cases}


# --------------------------------------------------------------------------- #
# Measuring
# --------------------------------------------------------------------------- #

def window_tokens(system: str, tools: list[dict], messages: list[dict]) -> int:
    """About how many tokens one request holds: system prompt + tool
    definitions + every message. An estimate (four characters per token), used
    on all back ends so the runs can be compared with each other."""
    return estimate_tokens(system + json.dumps(tools) + "".join(text_of(m["content"]) for m in messages))


def last_window(run, system: str, tools: list[dict]) -> int:
    """The size of the LAST request an agent sent: everything except its own
    final answer. This is the fullest its window ever was."""
    sent = run.messages[:-1] if run.messages[-1]["role"] == "assistant" else run.messages
    return window_tokens(system, tools, sent)


def billed(run) -> int:
    """Tokens a run was billed for. `usage` is summed over every request, and
    every request re-sends the whole history, so this grows much faster than
    the window does. This is the number on the invoice."""
    return run.usage["input_tokens"] + run.usage["output_tokens"]


def print_text(text: str) -> None:
    """Print a brief or a report in full, line by line. (show.block shortens
    long text, and the Obstacles section at the END of a report is the part
    this lesson most needs you to read.)"""
    for line in (text or "(empty)").splitlines() or [""]:
        show.block({"type": "text", "text": line})


def outline(messages: list[dict]) -> None:
    """Print a conversation as one line per message: who, which blocks, how big."""
    for number, message in enumerate(messages, 1):
        content = message["content"]
        blocks = [{"type": "text"}] if isinstance(content, str) else content
        kinds: dict = {}
        for block in blocks:
            kinds[block.get("type")] = kinds.get(block.get("type"), 0) + 1
        summary = ", ".join(f"{count} x {kind}" for kind, count in kinds.items())
        print(f"    {number}. {message['role']:<10}{summary:<18} about {estimate_tokens(text_of(content))} tokens")


# --------------------------------------------------------------------------- #
# The subagent
# --------------------------------------------------------------------------- #

def load_agent_file(path: Path) -> tuple[dict, str]:
    """Read a Claude Code subagent file: settings between two '---' lines (the
    front matter), then the body, which becomes the subagent's system prompt."""
    if not path.exists():
        raise LabError(f"The sample repository file {path} is missing; restore sample_workspace/.")
    _, front, body = path.read_text(encoding="utf-8").split("---", 2)
    fields = {}
    for line in front.strip().splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields, body.strip()


def run_subagent(role_name: str, brief: str, files: dict, offline, *, max_turns: int = 4,
                 replay: bool = False) -> dict:
    """Run one worker and return its report.

    THIS FUNCTION IS THE WHOLE IDEA OF A SUBAGENT. Look at what goes in:

        run_agent(brief, ...)     a NEW message list whose only entry is the brief
        system=...                the role's own system prompt, not the lead's
        tools=..., handlers=...   the role's own tools, not the lead's

    Nothing else crosses over. The lead's history, the user's request, files
    the lead knows about: the worker has none of it unless the brief says it.
    And look at what comes out: `run.final_text`. The files it read and the
    steps it took stay in `run.messages`, which the lead never sees.

    replay=True plays the scripted reply on every back end (used where the
    lesson needs one exact behaviour and says so on screen)."""
    options: dict = {}
    if replay:
        options["provider"] = "offline"
    elif current_provider() == "claude":
        # A cheaper tier for reading-heavy work. Starting a SEPARATE conversation
        # on another model is the right way to do this: switching the model in
        # the middle of one conversation throws away that conversation's prompt
        # cache (lesson 1.7), so the lead stays on one model from start to end.
        options["model"] = WORKER_MODEL
    all_handlers = make_handlers(files)
    started = time.perf_counter()
    run = run_agent(
        brief,
        tools=tools_for(role_name),
        # The worker gets a handler ONLY for the tools of its role. If a model
        # asks for a tool outside its list, there is nothing to run and the loop
        # answers "Unknown tool". The limit is what the harness will execute,
        # not what the prompt asks for (lesson 8.3).
        handlers={name: all_handlers[name] for name in ROLES[role_name]["tools"]},
        system=ROLES[role_name]["system"],
        # The worker cannot spawn workers: `delegate` is not in any worker's tool
        # list. That is the DEPTH cap, and it holds whatever a model wants.
        max_turns=max_turns, max_tokens=1000, trace=False, extra=LOCAL, offline=offline, **options,
    )
    report = run.final_text.strip()
    if run.stopped_because != "end_turn" or not report:
        # A worker can run out of turns or be cut off. The lead must be told so
        # in the same report shape, or it would treat silence as "nothing found".
        report = ("## Findings\nNo report.\n\n## Obstacles\nThe worker stopped early "
                  f"({run.stopped_because}) before it wrote a report.")
    if len(report) > REPORT_LIMIT:
        # The role's prompt ASKS for a short report. This line GUARANTEES that a
        # talkative worker cannot flood the lead's window anyway.
        report = report[:REPORT_LIMIT] + " [cut by the harness]"
    return {"role": role_name, "brief": brief, "report": report, "run": run,
            "tokens": billed(run), "seconds": time.perf_counter() - started}


# A cheap check of a brief: plain string matching, no model. It cannot tell a
# good brief from a mediocre one. It catches two common, fatal mistakes: no
# file named, and words that point at a conversation the worker has never
# seen. The lesson prints its verdict next to every brief; the delegate tool
# below also refuses, before any worker is started, a brief that names no file.
POINTERS = ("we discussed", "as above", "the above", "the remaining", "the rest of",
            "as before", "the usual", "same as last", "mentioned earlier")


def brief_problems(brief: str, files: dict) -> list[str]:
    problems = []
    if not any(path in brief for path in files):
        problems.append("names no file that the worker can open")
    for phrase in POINTERS:
        if phrase in brief.lower():
            problems.append(f'points at something the worker never saw: "{phrase}"')
    return problems


def waves(lead_messages: list[dict], workers: list[dict]) -> list[list[dict]]:
    """Group the workers by the lead reply that started them. Workers started
    by the SAME reply could run side by side; workers started by different
    replies had to wait for each other."""
    remaining, groups = list(workers), []
    for message in lead_messages:
        if message["role"] == "user" and isinstance(message["content"], list):
            ran = sum(1 for block in message["content"]
                      if block.get("type") == "tool_result" and not block.get("is_error"))
            if ran:
                groups.append(remaining[:ran])
                remaining = remaining[ran:]
    return groups


def run_orchestrator(task: str, replay: bool = False):
    """Run 2: the lead delegates through the `delegate` tool. Returns
    (the lead's run, the list of workers, seconds for the whole thing).
    replay=True plays the scripts for the lead and every worker."""
    workers: list[dict] = []

    def refuse(message: str) -> None:
        # Raising makes the agent loop send the message back to the lead as an
        # error tool_result, so the lead can adapt (re-brief, or answer from
        # what it has) instead of the whole run failing. We also print it, so
        # you can see the harness, not the model, saying no.
        print(f"    delegate call refused by the harness: {message}")
        raise RuntimeError(message)

    def delegate(brief: str = "") -> str:
        # THE CAPS, checked in code on every spawn, whatever the lead intends.
        if len(workers) >= MAX_WORKERS:
            refuse(f"Worker limit reached ({MAX_WORKERS} for one task). Answer from the reports you have.")
        if sum(worker["tokens"] for worker in workers) >= TOKEN_BUDGET:
            refuse("Budget limit reached. Answer from the reports you have.")
        # A SCOPE CHECK on the brief. A brief that hands one worker every file
        # rebuilds run 1 inside the worker (one big window) and pays for the
        # lead on top. The rule "two files per worker" is in the lead's prompt,
        # but only this line makes it true.
        named = [path for path in CONTRACTS if path in brief]
        if not named:
            refuse("The brief names no file. Give the exact paths, the questions and when to stop.")
        if len(named) > FILES_PER_WORKER:
            refuse(f"The brief names {len(named)} files; give each worker at most {FILES_PER_WORKER}.")
        number = len(workers) + 1
        scripts = SCRIPTED["worker_scripts"]
        worker = run_subagent("contract-reader", brief, CONTRACTS,
                              Script(scripts[min(number, len(scripts)) - 1]), replay=replay)
        workers.append(worker)
        print(f"    worker {number}: brief of about {estimate_tokens(brief)} tokens in, "
              f"{worker['run'].turns} model calls, report of about "
              f"{estimate_tokens(worker['report'])} tokens out")
        return worker["report"]      # becomes the tool_result the lead reads

    # Offline, the lead's first reply holds THREE delegate calls. One reply can
    # carry several tool_use blocks; a harness may run them at the same time and
    # must send all the results back together in one user message (lesson 2.2).
    lead_script = Script([[tool_call("delegate", brief=brief) for brief in SCRIPTED["lead_briefs"]],
                          SCRIPTED["final_table"]])
    started = time.perf_counter()
    lead = run_agent(task, tools=tools_for("lead"), handlers={"delegate": delegate},
                     system=LEAD_SYSTEM, max_turns=5, max_tokens=1000, trace=False,
                     extra=LOCAL, offline=lead_script, provider="offline" if replay else None)
    return lead, workers, time.perf_counter() - started


# --------------------------------------------------------------------------- #
# The delegation test
# --------------------------------------------------------------------------- #

def delegation_test(card: dict) -> tuple[str, str]:
    """Should this piece of work go to a subagent? The ORDER of the questions
    is the lesson. First what you would lose, then whether there is a gain."""
    if card["lead_needs_the_working"]:
        # A report is a summary. If the next step needs the raw output (a failing
        # test's message, a diff under review), a summary is the wrong container.
        return "KEEP IN ONE THREAD", "the next step needs the raw output, and a report would drop it"
    if card["pieces_depend_on_each_other"]:
        # No parallel gain, and detail is lost at every hand-off.
        return "KEEP IN ONE THREAD", "the pieces wait on each other: nothing runs side by side"
    if not card["gain"]:
        # A job title is not a capability. "Expert" in a system prompt gives a
        # worker nothing the lead lacks, and a second agent "for accuracy" on
        # work that fits one window adds its full cost.
        return "ONE AGENT", "no gain you can name (size, waiting time, a different prompt, tighter permissions)"
    return "DELEGATE", card["gain"]


CARDS = [
    {"work": "Read 6 (or 600) contracts, report renewal terms",
     "lead_needs_the_working": False, "pieces_depend_on_each_other": False,
     "gain": "bulky reading stays out of the lead's window; the pieces are independent"},
    {"work": "Reproduce, then diagnose, then fix one bug",
     "lead_needs_the_working": True, "pieces_depend_on_each_other": True, "gain": ""},
    {"work": "Run the tests and summarise the result",
     "lead_needs_the_working": True, "pieces_depend_on_each_other": False, "gain": ""},
    {"work": "An 'expert contract lawyer' persona, same tools",
     "lead_needs_the_working": False, "pieces_depend_on_each_other": False, "gain": ""},
    {"work": "A second agent re-checks every step 'for accuracy'",
     "lead_needs_the_working": False, "pieces_depend_on_each_other": False, "gain": ""},
    {"work": "Review the finished change once, with fresh eyes",
     "lead_needs_the_working": False, "pieces_depend_on_each_other": False,
     "gain": "a window that did not write the code, and no edit tools"},
    {"work": "Read untrusted web pages for a price list",
     "lead_needs_the_working": False, "pieces_depend_on_each_other": False,
     "gain": "tighter permissions than the lead: it can read, not send or edit"},
]


WORKSPACE = ROOT / "sample_workspace"      # step 8: what a new subagent starts with


def split_front(path: Path) -> tuple[str, str]:
    """(front matter, body) of a Markdown file, without its HTML comments: Claude
    Code strips block-level comments from CLAUDE.md before loading it. (Doing the
    same to rules, skills and imported files is this lesson's simplification.)"""
    text = re.sub(r"<!--.*?-->\n?", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    front, body = text.split("---", 2)[1:] if text.startswith("---") else ("", text)
    return front, body.strip()


def project_instructions() -> str:
    """The sample repository's CLAUDE.md and CLAUDE.local.md, their "@path" imports
    and the rules without a `paths` field: lesson 6.2's loader, much shortened."""
    parts = []
    for name in ("CLAUDE.md", "CLAUDE.local.md"):
        if not (WORKSPACE / name).exists():      # CLAUDE.local.md is personal and git-ignored
            continue
        body = split_front(WORKSPACE / name)[1]
        parts.append(body)
        parts += [split_front(WORKSPACE / line[1:].strip())[1]
                  for line in body.splitlines() if line.startswith("@")]
    for path in sorted((WORKSPACE / ".claude" / "rules").glob("*.md")):
        front, body = split_front(path)
        if "paths:" not in front:
            parts.append(body)
    return "\n".join(parts)


def starting_context(agent: dict, conversation: str) -> dict[str, str]:
    """The text a new subagent starts with, by source, following the documented
    rules. `agent` holds the fields of a subagent file, plus "prompt"."""
    if agent.get("fork"):       # the parent's conversation, which already holds its CLAUDE.md files
        return {"prompt": "", "claude_md": project_instructions(), "skills": "", "conversation": conversation}
    skills = []
    for name in agent.get("skills", []):
        front, body = split_front(WORKSPACE / ".claude" / "skills" / name / "SKILL.md")
        # A skill that only a person may start cannot be preloaded either.
        if "disable-model-invocation: true" not in front:
            skills.append(body)
    return {"prompt": agent["prompt"],
            "claude_md": "" if agent.get("omitClaudeMd") else project_instructions(),
            "skills": "\n".join(skills), "conversation": ""}


# Four facts: where each one is written down, and a phrase to find it by.
FACTS = [
    ("money is whole cents", "CLAUDE.md", "Money is a whole number of cents"),
    ("shape of a work order id", "a skill", "followed by four digits"),
    ("fees must be in GBP", "the conversation", "yearly fee in GBP"),
    ("round half up, once", "a rule with paths:", "Round half up, once"),
]


def main() -> None:
    show.title("Lesson 5.3: Orchestrator and subagents")
    table_rows = []      # one row per run, for the comparison in step 6

    # ------------------------------------------------------------------ 1 --
    show.step("1. The task, the files and the cast")
    task = SCRIPTED["question"] + "\n\nThe contracts:\n" + "\n".join("- " + path for path in CONTRACTS)
    print_text(task)
    contract_tokens = sum(estimate_tokens(text) for text in CONTRACTS.values())
    show.value("contract text", f"about {contract_tokens} tokens in {len(CONTRACTS)} files")

    # A SUBAGENT DEFINITION is a role written down. In Claude Code it is a
    # Markdown file in .claude/agents/ (project) or ~/.claude/agents/ (all your
    # projects). The front matter needs `name` and `description`; `tools` and
    # `model` are optional. The BODY becomes the subagent's system prompt: the
    # subagent gets that body (plus basic environment details such as the
    # working directory), not Claude Code's own system prompt. Lesson 6.6
    # is about writing these files. Here we borrow one as our workers' prompt.
    fields, body = load_agent_file(AGENT_FILE)
    ROLES["contract-reader"]["system"] = body
    show.data(fields, "front matter of sample_workspace/.claude/agents/contract-reader.md")
    print("  its body (the worker's system prompt) ends with the REPORT CONTRACT:")
    print_text(body[body.index("## Findings"):])
    # THE REPORT CONTRACT. A fixed output format does two things. It gives the
    # worker a stopping point: without one it cannot tell when it has done
    # enough, and it runs long. And the Obstacles section brings back what the
    # lead would otherwise have to rediscover (a clause with no number in it, a
    # fee in the wrong currency) or, worse, would never learn.
    print()
    show.table([[name, ", ".join(role["tools"]), "yes" if role["may_change_files"] else "no"]
                for name, role in ROLES.items()], ["role", "tools", "may change files"])
    for name in ROLES:
        tools_for(name)          # the role check, run over the whole cast
    show.note("Role check passed: no read-only role holds a tool that writes.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Run 1: one agent reads everything itself")
    show.note("Replayed from a script on every back end: this run is about arithmetic "
              "(what piles up in one window), which does not depend on a model's wording.")
    # To keep the comparison with run 2 fair, this agent also reads two files
    # per model call (two tool_use blocks in one reply), exactly as each worker
    # in run 2 will.
    paths = list(CONTRACTS)
    pairs = [paths[i:i + 2] for i in range(0, len(paths), 2)]
    single_script = Script([[tool_call("read_file", path=path) for path in pair] for pair in pairs]
                           + [SCRIPTED["final_table"]])
    single_tools = tools_for("single-agent")
    single = run_agent(task, tools=single_tools, handlers={"read_file": make_handlers(CONTRACTS)["read_file"]},
                       system=SINGLE_SYSTEM, max_turns=8, max_tokens=800, trace=False,
                       offline=single_script, provider="offline")
    # THE METER. Every tool result is appended to the one message list, and the
    # whole list is sent again on the next request. Watch the window after each
    # pair of files: nothing ever leaves it.
    reads = 0
    for index, message in enumerate(single.messages):
        if message["role"] == "user" and isinstance(message["content"], list):
            reads += len(message["content"])
            size = window_tokens(SINGLE_SYSTEM, single_tools, single.messages[:index + 1])
            print(f"    after {reads} files: window about {size:>5} tokens  " + "#" * (size // 80))
    single_window = last_window(single, SINGLE_SYSTEM, single_tools)
    show.value("window at the end", f"about {single_window} tokens")
    show.value("billed, all requests", f"{billed(single)} tokens in {single.turns} model calls")
    show.say(f"""
        The user's table format was stated in the first {estimate_tokens(task)} tokens. By the
        last request about {single_window - estimate_tokens(task)} more tokens, almost all of them
        contract text, sat between that instruction and the answer. With six short contracts this is harmless,
        and one agent is the right design. With six hundred it is not: the window
        grows by hundreds of thousands of tokens (and overflows a small local model's
        window long before that), early instructions lose their grip and every later request pays for
        all of it again (lessons 3.1 and 3.2). Keep these two numbers in mind.
    """)
    table_rows.append(["1 one agent", single_window, billed(single), single.turns, "one answer, one window"])

    # ------------------------------------------------------------------ 3 --
    show.step("3. Run 2: a lead and its workers")
    # ORCHESTRATOR-WORKER. The lead does not read. It writes one brief per batch
    # of files, each worker reads its batch in a window of its own, and the lead
    # writes the answer from the reports.
    #
    # THE BRIEF IS THE ONLY CHANNEL, so it carries everything, like the
    # arguments of a function call. A good one has:
    #   a scoped task        which questions to answer, for which files
    #   the paths            exactly as the worker's tool expects them
    #   the minimum context  only what changes this worker's answer. Here: "the
    #                        answer must be in GBP". Not the whole user request.
    #   earlier results      quoted in the brief when this piece builds on them.
    #                        Never "as we found before": the worker found nothing.
    #   an exit condition    when it is done, so that it stops
    # The tools are not in the brief: they belong to the role.
    #
    # COST GATE. On Claude this run is live: the lead makes up to 5 requests on
    # your Claude model and up to 3 workers make up to 4 each on WORKER_MODEL,
    # every one allowed max_tokens=1000 (thinking counts as output). Worst case
    # about 0.17 USD at list price, almost all of it the lead. So it asks first.
    # On "no", or when nobody is at the keyboard, the scripts are replayed.
    replay = current_provider() == "claude" and not show.confirm(
        f"Run 2 live: up to 17 requests (lead on {claude_model()}, 3 workers on {WORKER_MODEL}), "
        "worst case about 0.17 USD at claude-opus-5-5 list prices for the lead - send it?")
    if replay:
        show.note("Not sent: run 2 replays the scripted lead and workers instead.")
    lead, workers, seconds = run_orchestrator(task, replay=replay)
    lead_tools = tools_for("lead")
    if not workers:
        tried = any(block.get("type") == "tool_use" for message in lead.messages
                    if message["role"] == "assistant" for block in message["content"])
        why = ("every delegate call it made was refused by the harness (see above)" if tried
               else "it never called the delegate tool")
        show.note(f"No worker ran: {why}. So the lead's answer below is not based on any file. "
                  "Models do not always follow the plan in their prompt: run again, or compare "
                  "with --offline.")
    for number, worker in enumerate(workers, 1):
        print(f"\n  BRIEF {number} (written by the lead):")
        print_text(worker["brief"])
        problems = brief_problems(worker["brief"], CONTRACTS)
        show.value("brief check", "; ".join(problems) if problems else "names a file, points at nothing unseen")
        print(f"  REPORT {number} (all the lead gets back):")
        print_text(worker["report"])
    if workers:
        # ISOLATION, DIRECTION ONE: the worker's reading never enters the lead's
        # window. Below is worker 1's private conversation: the contract text is
        # in ITS tool results. The lead received only the final message.
        print("\n  Worker 1's private conversation (the lead never sees this list):")
        outline(workers[0]["run"].messages)
    print("\n  The lead's conversation:")
    outline(lead.messages)
    # Proof, not trust: take 200 characters of each contract (characters 300 to
    # 500) and search the lead's whole conversation for them. A report quotes a
    # few words of a clause, so a run of 200 characters only turns up here if
    # the raw file text reached the lead.
    lead_text = "".join(text_of(message["content"]) for message in lead.messages)
    inside =[path for path, text in CONTRACTS.items() if text[300:500] in lead_text]
    show.value("contract files in lead", f"{len(inside)} of {len(CONTRACTS)} (checked by searching its messages)")
    print("  The lead's answer:")
    print_text(lead.final_text or "(no final answer)")
    if lead.stopped_because != "end_turn":
        show.note(f"The lead stopped with '{lead.stopped_because}', not a finished answer. "
                  "Run again, or compare with --offline.")
    # When a cap fires, the run stays cheap, but the work the lead planned past
    # the cap is simply not done. Count what was covered, in code, so nobody has
    # to trust the lead's own account of it.
    covered = {path for worker in workers for path in CONTRACTS if path in worker["brief"]}
    if workers and len(covered) < len(CONTRACTS):
        show.note(f"Only {len(covered)} of {len(CONTRACTS)} contracts were handed to a worker: a cap "
                  "refused a delegate call, or the lead left files out of its briefs. Caps keep the "
                  "cost bounded; they do not finish the work. Check that the answer above says "
                  "what is missing.")

    lead_window = last_window(lead, LEAD_SYSTEM, lead_tools)
    total = billed(lead) + sum(worker["tokens"] for worker in workers)
    calls = lead.turns + sum(worker["run"].turns for worker in workers)
    print()
    show.value("lead window at the end", f"about {lead_window} tokens (run 1: {single_window})")
    show.value("billed, all agents", f"{total} tokens in {calls} model calls (run 1: {billed(single)} in {single.turns})")
    if current_provider() != "offline" and not replay:
        show.note("Run 1 was replayed, so its counts are estimates (four characters per token); "
                  "run 2's counts come from the back end. Compare the size of the gap, not the last digit.")
    if lead_window >= single_window:
        show.note("This time the lead's window did NOT end smaller than run 1's: its briefs and the "
                  "reports it received were long. Short briefs and a short report format are what "
                  "keep a lead's window small; the split alone does not.")
    # THE BILL. Every worker pays for its own system prompt, its own tool
    # definitions and its own copy of whatever it reads, and it starts cold: it
    # must be told, or re-read, what the lead already knew. The lead then pays
    # to read the reports. Count the TOTAL, never only the lead's share. On real
    # back ends the total is reported usage; run 1 is the offline estimate.
    #
    # WAITING TIME. Parallel workers buy wall-clock time, not tokens: three
    # independent workers finish in the time of the slowest one. That only works
    # when the lead starts them in the same reply. This lesson's harness runs the
    # workers one after another (a plain loop over the tool calls, on every back
    # end), so the side-by-side figure is COMPUTED.
    groups = waves(lead.messages, workers)
    in_a_row = lead.turns + sum(max(worker["run"].turns for worker in group) for group in groups)
    show.value("workers per lead reply", [len(group) for group in groups] or "none")
    show.value("model calls in a row", f"{calls} as run here; {in_a_row} if each group ran side by side (computed)")
    if current_provider() != "offline" and workers and not replay:
        waiting = sum(worker["seconds"] for worker in workers)
        side_by_side = seconds - waiting + sum(max(w["seconds"] for w in group) for group in groups)
        show.value("seconds", f"{seconds:.0f} measured one after another; about {side_by_side:.0f} side by side (computed)")
    # THE PRICE OF EACH TIER. Same token counts, two price lists: everything on
    # the lead's model, or the workers on the smallest tier. This is arithmetic
    # with list prices from lab/pricing.py, not a bill. Two simplifications:
    # different models can count the same text as a different number of tokens
    # (each has its own tokenizer), and Haiku 5.5's list price is higher for
    # prompts over 100K tokens. Neither matters at this size.
    worker_runs = [worker["run"] for worker in workers]
    lead_cost = pricing.cost_of_usage(LEAD_MODEL, lead.usage)
    same_tier = lead_cost + sum(pricing.cost_of_usage(LEAD_MODEL, run.usage) for run in worker_runs)
    # long_prompt=False: run.usage adds up several short calls, and a sum of short
    # prompts must not be billed on Haiku 5.5's long-prompt rate card.
    mixed = lead_cost + sum(pricing.cost_of_usage(WORKER_MODEL, run.usage, long_prompt=False)
                            for run in worker_runs)
    show.value("all on " + LEAD_MODEL, f"${same_tier:.4f} at list prices ({pricing.PRICE_SNAPSHOT})")
    show.value("workers on " + WORKER_MODEL, f"${mixed:.4f}")
    table_rows.append([f"2 lead + {len(workers)} workers", lead_window, total, calls,
                       "answer from reports" if workers else "no worker ran"])

    # A worker is nothing exotic on the wire: one more Messages request with its
    # own system prompt, its own tools, its own model, and a message list that
    # starts with the brief. Nothing is sent by claude_request(); it only builds
    # the request. On the claude back end the workers above really ran this way.
    first_brief = workers[0]["brief"] if workers else SCRIPTED["lead_briefs"][0]
    request = claude_request([{"role": "user", "content": first_brief}],
                             system=body[:70] + " ... (the body of contract-reader.md)",
                             tools=tools_for("contract-reader"), max_tokens=1000, model=WORKER_MODEL)
    request["messages"] = [{"role": "user", "content": first_brief[:70] + " ... (the brief, nothing else)"}]
    show.data(request, "A worker's first request as the Claude API receives it (texts shortened here)")
    if current_provider() == "claude" and workers and not replay:
        show.note(f"Live on this back end: the lead ran on {claude_model()}, each worker on {WORKER_MODEL}.")
    show.note("Not covered here: a worker that is rate-limited, crashes or reports something wrong, "
              "and two workers writing one file. Lesson 9.1 runs those waves.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Run 3: a brief that points at a conversation the worker never saw")
    # ISOLATION, DIRECTION TWO: the lead's history never reaches the worker.
    # After a long session a lead "knows" which contracts are left, and writes
    # the brief a tired colleague would write. To the worker those words refer
    # to nothing.
    vague = SCRIPTED["vague_brief"]
    show.value("the brief", vague)
    for problem in brief_problems(vague, CONTRACTS):
        show.note("brief check: " + problem)
    # Two model calls are enough to see what a worker does with this brief, and
    # keep the run short. A worker that is still searching after two calls
    # comes back with the harness's "stopped early" report instead.
    lost = run_subagent("contract-reader", vague, CONTRACTS, Script([SCRIPTED["vague_report"]]),
                        max_turns=2)
    print("  The worker's ENTIRE starting context:")
    show.value("system prompt", "the body of contract-reader.md (its role and report format)")
    show.value("tools", [tool["name"] for tool in tools_for("contract-reader")])
    show.messages(lost["run"].messages[:1])
    opened = [call for call in lost["run"].tool_calls
              if call["name"] == "read_file" and call["input"].get("path") in CONTRACTS]
    show.value("files it could open", f"{len(opened)} (tool calls it tried: {len(lost['run'].tool_calls)})")
    print("  Its report:")
    print_text(lost["report"])
    show.say(f"""
        Read the report with the count above in mind. Either the worker says it was
        given nothing to read (the Obstacles section doing its job), or it answers
        anyway, and an answer about contracts it never opened is invented. Both cost
        {lost['tokens']} tokens for nothing. The fix is not a smarter worker. It is a brief
        like the ones in step 3, and a check in code (like the one inside the delegate
        tool) that refuses a brief with no file in it. This worker was started
        directly, so nothing refused it.
    """)
    table_rows.append(["3 vague brief", "-", lost["tokens"], lost["run"].turns, "no usable result"])

    # ------------------------------------------------------------------ 5 --
    show.step("5. Run 4: a split that hurts - reproduce, diagnose, fix as a relay")
    show.note("Both versions are replayed from a script on every back end: what matters is "
              "what each step could SEE, and the harness decides that. The final check is real code.")
    # A RELAY OF DEPENDENT STEPS looks tidy on a diagram: one specialist per
    # stage. But each arrow in the diagram is a report, and a report is a
    # summary. Whatever the summary leaves out is gone for every later stage.
    relay_files = {BUG_PATH: BUG_SOURCE}
    relay, previous = [], ""
    for stage in SCRIPTED["relay"]:
        # Earlier results travel INSIDE the next brief. That is the only way.
        brief = stage["brief"] + ("\n\nReport from the step before you:\n" + previous if previous else "")
        worker = run_subagent(stage["role"], brief, relay_files, Script(stage["script"]), replay=True)
        relay.append(worker)
        previous = worker["report"]
        print(f"\n  {stage['role'].upper()} (tools: {', '.join(ROLES[stage['role']]['tools'])}) reported:")
        print_text(worker["report"])
    print("\n  What the reproducer SAW, and its report left out (it stayed in that worker's window):")
    print_text(relay[0]["run"].tool_calls[0]["result"])
    relay_failed, relay_result = check_cases(relay_files[BUG_PATH])

    # The same three steps in ONE thread: the failing case, the file and the
    # edit share a window, so no step has to guess what the one before it saw.
    thread_files = {BUG_PATH: BUG_SOURCE}
    thread = run_subagent("debugger", SCRIPTED["bug_task"], thread_files,
                          Script(SCRIPTED["one_thread_script"]), max_turns=6, replay=True)
    thread_failed, _ = check_cases(thread_files[BUG_PATH])
    print("\n  ONE THREAD reported:")
    print_text(thread["report"])
    print()
    case_count = len(SCRIPTED["bug_cases"])
    show.value("after the relay", f"{relay_failed} of {case_count} cases fail")
    print_text(relay_result)
    show.value("after one thread", f"{thread_failed} of {case_count} cases fail")
    show.say("""
        The reproducer saw "minutes=45 ... FAIL" and wrote "one case fails". The
        diagnoser, starting cold, picked the likeliest-looking line and said so under
        Obstacles. The fixer applied it and broke a second case. You could patch the
        relay by adding "failing input, expected, actual" to the report format, and
        then patch it again for the next kind of bug. One thread needs no patch: the
        raw output is simply still in its window.
    """)
    relay_tokens = sum(worker["tokens"] for worker in relay)
    relay_calls = sum(worker["run"].turns for worker in relay)
    table_rows.append(["4a relay of three", "-", relay_tokens, relay_calls, f"{relay_failed} of {case_count} cases fail"])
    table_rows.append(["4b one thread", last_window(thread["run"], BUG_SYSTEM, tools_for("debugger")),
                       thread["tokens"], thread["run"].turns, f"{thread_failed} of {case_count} cases fail"])
    # WHEN A TEST RUN MAY GO TO A SUBAGENT. The Claude Code documentation calls
    # that a good use, and step 6 will say "keep it in one thread". The requests
    # differ: the documentation asks for the failing tests WITH their error
    # messages, while "summarise the result" lets the line that matters fall out.
    # So demand the failing lines word for word, and compare them in code.
    failing = [line for line in relay[0]["run"].tool_calls[0]["result"].splitlines() if "FAIL" in line]
    missing = [line for line in failing if line not in relay[0]["report"]]
    print()
    show.value("failing lines quoted", f"{len(failing) - len(missing)} of {len(failing)} in the reproducer's report")
    show.value("cost of quoting them", f"about {estimate_tokens(chr(10).join(missing))} tokens more in the report")
    show.note("This check needs no model: refuse a test report that leaves out a failing line. "
              "Lesson 12.1 does the same audit for every hand-off of a longer run: what the "
              "sender knew, what it sent, what arrived.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Side by side, and the delegation test")
    show.table(table_rows, ["run", "lead window", "tokens billed", "model calls", "outcome"])
    # The sentence below is built from THIS run's numbers, because on a real
    # model they change from run to run.
    window_word = "smaller" if lead_window < single_window else "NOT smaller"
    total_word = "more" if total > billed(single) else "fewer"
    show.say(f"""
        In this run the lead's window ended {window_word} than the single agent's
        ({lead_window} against {single_window} tokens), and all agents together billed
        {total_word} tokens ({total} against {billed(single)}). The usual pattern is a smaller
        lead window and a larger total: every worker pays for its own prompt, tools
        and reading. Run 3 had the right split and the wrong brief. Run 4a split work
        that should never have been split. The test below asks first what you would
        LOSE, then what you gain.
    """)
    # THE DELEGATION TEST as code: see delegation_test() above. The cards are
    # judged by that function, not by a model.
    rows = []
    for card in CARDS:
        verdict, reason = delegation_test(card)
        rows.append([card["work"], verdict, reason])
    show.table(rows, ["piece of work", "verdict", "why"])
    # Two cautions that the table compresses:
    # * SPLIT BY CONTEXT, NOT BY JOB TITLE. "One agent per team" or "per kind of
    #   request", with a router in front, is a pattern written for older models. Current
    #   models hold far more in one loop; a specialist's procedure can be a skill
    #   and its actions tools (lesson 4.7). Keep a subagent for a reason you can
    #   measure or name: the window degrades, the pieces can run in parallel on
    #   context they throw away, two sets of instructions conflict, or risky work
    #   needs tighter permissions than the lead has.
    # * A REVIEWER IS NOT FREE. Fresh eyes on a FINISHED change is a good use.
    #   A reviewer at or below the lead's tier after EVERY step adds its full cost and,
    #   on work that fits one window, no matching gain.
    # A third question belongs to work that CHANGES files: do two pieces touch the
    # same file, and can one person still review everything that comes back?
    show.note("These cards mostly read. For parallel work that edits code, lesson 16.1 sorts tasks "
              "into lanes by the files they touch, gives each lane a git worktree and counts "
              "the merging and reviewing.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. The same design in Claude's runtimes: definitions and caps")
    show.note("Shapes only. Nothing in this step is sent: running them would start real agent "
              "sessions on your account. Lessons 5.4 and 5.6 build on them.")
    # (a) THE AGENT SDK (the engine of Claude Code as a Python library). The same
    # role as the Markdown file, written as an AgentDefinition:
    #   description  when the lead should use it, and a nudge that shapes the brief
    #   prompt       the subagent's system prompt
    #   tools        its whole tool list: read-only. Listing a tool here does not
    #                pre-approve it; allowed_tools on the options does that.
    #   model        an alias ("haiku", "sonnet", "opus", "fable", "inherit") or a
    #                full model id
    # The lead delegates through a built-in tool named Agent (tool_use blocks
    # from Claude Code before v2.1.63 call it Task, and the session's init
    # message still lists it as Task). Unless it is a FORK (a subagent type
    # that copies the conversation so far), the subagent starts fresh: of
    # everything the lead knows, only the prompt string of that Agent call
    # reaches it. It does not get the lead's history, tool results or system
    # prompt, and only its final message returns. By default the subagent runs
    # in the background: the Agent call returns at once and the report arrives
    # in a later turn, unless the lead's next step needs it and it waits.
    agent = {
        "description": fields["description"] + " Tell it exactly which files to read.",
        "prompt": body,
        "tools": [name.strip() for name in fields["tools"].split(",")],
        "model": fields["model"],
    }
    options = {
        "allowed_tools": ["Read", "Grep", "Glob", "Agent"],
        # THE CAPS, set in configuration, enforced by the runtime however the
        # model decides to delegate:
        #   depth        default: subagents may nest 3 layers below the main agent.
        #                "1" stops a subagent from spawning subagents of its own.
        #   concurrency  default: at least 20 running at once. At the limit the
        #                Agent tool answers "Concurrent subagent limit reached"
        #                instead of spawning.
        #   spend        max_budget_usd counts the subagents' requests too. At the
        #                cap the Agent tool answers "Budget limit reached", running
        #                background subagents are stopped, and the turn ends with
        #                the result subtype error_max_budget_usd. Default: no limit.
        # These limits need a recent SDK (Python 0.2.127 or later, per the docs).
        "env": {"CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH": "1", "CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS": "3"},
        "max_budget_usd": 1.0,
    }
    shown = dict(options, agents={fields["name"]: dict(agent, prompt=body[:60] + " ...")})
    show.data(shown, "ClaudeAgentOptions(...) with one AgentDefinition(...) under agents")
    try:
        # Building the objects (not running them) checks our field names against
        # the package that is actually installed.
        from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions
        ClaudeAgentOptions(agents={fields["name"]: AgentDefinition(**agent)}, **options)
        show.note("The installed claude-agent-sdk accepts these exact field names.")
    except ImportError:
        show.note("claude-agent-sdk is not installed in this Python, so the shape was printed "
                  "but not checked (pip install claude-agent-sdk).")
    except TypeError as error:
        show.note(f"The installed claude-agent-sdk names a field differently: {error}")

    # (b) CLAUDE MANAGED AGENTS (Anthropic runs the agent loop, and usually the
    # container too). The roster of workers is a top-level `multiagent` field on
    # the LEAD agent:
    #   predefined_agents  the workers the lead may call: a stored agent's id, or
    #                      {"type": "self"} for copies of the lead. Up to 20
    #                      entries, at most one of them "self".
    #   inline_agents      disabled = only the listed agents, nothing improvised
    #   workflows          lets the lead start a background run of many agents for
    #                      jobs with more pieces than a roster handles. With it on,
    #                      the lead's system prompt should say when to start a run.
    # Each agent works in its own thread with its own context, but all of them
    # share one container and its files, so briefs carry input AND output paths.
    # Limits set by the platform: one level of delegation (a rostered agent must
    # not have a roster of its own) and at most 25 child threads in a session AT
    # A TIME. An idle thread keeps its place until you archive it (lesson 9.1).
    # The spend cap is a budget on the session, written in cents.
    worker_id = "<id of the stored contract-reader agent>"
    show.data({
        "agents.create(...)": {
            "name": "Contract desk lead", "model": LEAD_MODEL,
            "system": "Plan the work and delegate the reading of each batch of contracts to the "
                      "contract reader. When there are more contracts than a few workers can "
                      "cover, start a workflow run. Keep the final answer for yourself.",
            "multiagent": {
                "type": "multiagent_20261001",
                "subagents": {"type": "enabled", "predefined_agents": [worker_id, {"type": "self"}],
                              "inline_agents": {"type": "disabled"}},
                "workflows": {"type": "enabled", "predefined_agents": [worker_id],
                              "inline_agents": {"type": "disabled"}},
            },
        },
        "sessions.create(...)": {"agent": "<id of the lead agent>",
                                 "environment_id": "<id of an environment>",
                                 "budget": {"type": "limit",
                                            "max_list_cost": {"amount": "500", "currency": "USD"}}},
    }, "Managed Agents: the roster on the lead, and a 5.00 USD budget on the session")

    # ------------------------------------------------------------------ 8 --
    show.step("8. What a new subagent already has, and what the brief must carry")
    # A Claude Code subagent starts fresh, but not empty. It receives:
    #   its own system prompt   the body of its file, plus environment details
    #   the delegation message  the brief, written by the lead
    #   CLAUDE.md files         every level the main conversation loads, project
    #                           rules included, unless the definition sets
    #                           omitClaudeMd: true (Claude Code 2.1.271 or later;
    #                           managed policy files still load)
    #   a git status snapshot   in a git repository
    #   preloaded skills        the FULL text of each skill in its `skills` field
    # The built-in Explore and Plan agents skip CLAUDE.md and the git status.
    # None of them receives the conversation, the files the lead has read or the
    # skills it has used. (In the Agent SDK the project files load by default, and not
    # with setting_sources=[]; lesson 5.4. The Python AgentDefinition has no
    # omitClaudeMd field.) A FORK is the exception: same system prompt, tools,
    # model and messages as its parent, and only its final result comes back.
    #
    # Both tables are computed from the real files in sample_workspace/.
    starters = {
        "contract-reader": {**fields, "prompt": body},
        "same, omitClaudeMd": {**fields, "prompt": body, "omitClaudeMd": True},
        "tool-author": {"prompt": "You add tools to the workshop MCP server.",       # made up for this step
                        "tools": "Read, Grep, Edit, Write", "skills": ["api-conventions", "deploy-staging"]},
        "fork": {"fork": True},
    }
    # The lead's conversation is the one of run 1: the task and all six contracts.
    conversation = "\n".join(text_of(message["content"]) for message in single.messages)
    contexts = {name: starting_context(agent, conversation) for name, agent in starters.items()}
    show.table([[name] + [estimate_tokens(context[source]) for source in ("prompt", "claude_md", "skills", "conversation")]
                for name, context in contexts.items()],
               ["starts as", "own prompt", "CLAUDE.md + rules", "listed skills", "conversation"])
    show.note("Estimated tokens. Not counted: the brief, environment details, git status, tool "
              "definitions and the parent's system prompt that a fork also has. tool-author lists two "
              "skills and gets one: deploy-staging sets disable-model-invocation, so it cannot be preloaded.")
    # WHAT MUST THE BRIEF SAY? Search each starting text for the four facts. A
    # rule with a `paths` field is in none of these texts: it loads when an agent
    # reads, writes or edits a file that matches. (A fork has it from the start
    # only if its parent had already done that. This lead read contracts only.)
    scoped = " ".join(split_front(path)[1] for path in (WORKSPACE / ".claude" / "rules").glob("*.md")
                      if "paths:" in split_front(path)[0])

    def status(phrase: str, context: dict) -> str:
        if phrase in " ".join(" ".join(context.values()).split()):
            return "has it"
        return "on a file match" if phrase in scoped else "BRIEF"

    print()
    show.table([[fact, place] + [status(phrase, context) for context in contexts.values()]
                for fact, place, phrase in FACTS], ["fact", "written in"] + list(contexts))
    # `skills` decides what is PRELOADED, not what is allowed. Any subagent whose
    # tool list includes Skill can still call the others by itself, except those
    # that set disable-model-invocation. A restricted
    # list that leaves Skill out, as all our files do, takes that away as well:
    # then a skill it needs must be in `skills`, or its rule in the brief.
    agent_files = [load_agent_file(path)[0] for path in sorted(AGENT_FILE.parent.glob("*.md"))]
    can_call = sum("Skill" in f.get("tools", "Skill") and "Skill" not in f.get("disallowedTools", "")
                   for f in agent_files)
    print()
    show.value("may call other skills", f"{can_call} of the {len(agent_files)} agent files in sample_workspace/")
    if workers:
        carried = sum("GBP" in worker["brief"] for worker in workers)
        show.value("run 2's briefs", f"{carried} of {len(workers)} carried the GBP rule, the fact only the lead had")
    # THE PRICE OF A FORK. Its first request reads the parent's prompt cache
    # (while that entry is alive). A fresh subagent given the same background has
    # a different prefix, so it writes a cache entry of its own. First request
    # only; list prices, and one token count for both models (a simplification).
    background = 80_000
    print("  First request over 80,000 tokens of shared background, at list prices:")
    show.value("input cost", f"fork ${pricing.cost_usd(LEAD_MODEL, cache_read_tokens=background):.3f}; "
               f"fresh on the same model ${pricing.cost_usd(LEAD_MODEL, cache_write_tokens=background):.3f}; "
               f"fresh on {WORKER_MODEL} ${pricing.cost_usd(WORKER_MODEL, cache_write_tokens=background):.3f}")
    show.say("""
        Read the second table column by column. BRIEF marks a fact this subagent does
        not start with: if its job needs that fact, the lead must write it down. So the
        decision is how much of the conversation the piece needs. A few facts: a fresh
        subagent and a brief that states them. Most of it: a fork. On the same model
        its first request is far cheaper, because it reads the parent's cache. A fresh
        subagent on a small model can be as cheap or cheaper, but the background has to
        reach it first: the lead writes it out, or the subagent reads the files again.
        A fork always runs on its parent's model with its parent's full tool list. That
        makes it the wrong choice for a role you want to restrict.
    """)

    show.takeaways([
        "A subagent trades visibility for a clean window. Use one when only the result "
        "matters, and keep the work in one thread when the next step needs the working.",
        "The brief and the report format are the whole interface. Write them like an API: "
        "paths, questions, the few facts that change the answer, when to stop, what to hand back.",
        "Split by the context each piece needs, not by job title. An 'expert' persona or a "
        "relay of dependent steps adds cost and loses detail at every hand-off.",
        "Count total tokens, not just the lead's. Parallel workers save waiting time only "
        "for independent pieces; a cheaper tier suits workers that mostly read.",
        "Give each role only the tools of its job, and put the caps on depth, number of "
        "workers and spend in code or configuration. A sentence in a prompt is not a limit.",
        "A Claude Code subagent starts with its own prompt, the CLAUDE.md files and the skills "
        "you list. Only a fork also gets the conversation. For every other subagent, what only "
        "the lead knows goes in the brief.",
    ])

    # TRY THIS
    # --------
    # 1. In ROLES, add "edit_file" to the tools of "contract-reader" and run with
    #    --offline. The role check stops the lesson before any model is called.
    # 2. Set MAX_WORKERS = 2 and run with --offline. The third delegate call comes
    #    back to the lead as an error tool_result, and the lead's scripted answer
    #    no longer matches what it was told: a cap needs a lead that reads errors.
    # 3. Open data/03_contract_04_tapwise_terminals.txt next to the report that
    #    covers it in a run on your local model. What did the report keep, and
    #    what did it drop? (Clause 8.2 is the one a careless summary loses.)
    # 4. In data/03_scripted_runs.json, add "Failing input: 45 minutes, expected
    #    3600, got 4800." to the reproducer's scripted Findings. Run --offline:
    #    the relay still fails, because the diagnoser's reply is scripted too.
    #    Which report format would a real relay need, and for how many bug types?
    # 5. In step 8, add "omitClaudeMd": True to tool-author and run --offline. Which
    #    cell of the second table changes, and what would you add to its brief?


if __name__ == "__main__":
    run_lesson(main)
