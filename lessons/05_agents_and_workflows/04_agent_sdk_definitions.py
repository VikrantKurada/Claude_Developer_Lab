"""
Lesson 5.4: Agent SDK - building and fixing agent definitions

WHAT YOU WILL LEARN
-------------------
* What the Claude Agent SDK is: the loop, tools and context handling of Claude
  Code, packaged as a library that runs in a process YOU operate.
* How to write an agent definition in Python (`ClaudeAgentOptions`): prompt,
  tools, permissions, limits, a subagent, a custom tool, setting sources.
* The two layers people mix up: which tools EXIST for the agent (availability)
  and which calls are APPROVED (permission), and the fixed order of the checks.
* How to read the stream of messages a run produces, and why you look at the
  result's `subtype` before you read its `result`.
* How to go from a symptom ("the agent ignored my config") to the one field
  that is wrong, with eight broken definitions to practise on.

WHY IT MATTERS
--------------
With the SDK you no longer write the agent loop (lesson 5.2 did that by hand).
What is left for your team to get right is the DEFINITION: a few dozen lines of
configuration that decide what the agent may touch, when it stops and what it
costs. That configuration can be reviewed like any other code. Most reports of
"the agent did something it should not" or "the agent refuses to do its job"
come down to a small set of definition mistakes, and each one has a recognisable
symptom. A product manager who can read a definition can ask the right review
questions; an engineer who knows the evaluation order can fix it in minutes.

HOW TO RUN
----------
    python run.py 5.4                    a local model gives a second opinion in step 7
    python run.py 5.4 --offline          no model: scripted replies
    python run.py 5.4 --provider claude  as above, and OFFERS a real agent run (asks first)

Nothing in steps 1 to 7 starts an agent. If the `claude-agent-sdk` package is
installed (it is in the lab's .venv), the lesson checks its definitions against
the real classes; otherwise it uses stand-in classes with the same field names.

WORDS USED
----------
agent definition   The options you hand to the SDK: everything about the agent
                   except the task itself.
built-in tool      A tool that ships with Claude Code: Read, Edit, Write, Glob,
                   Grep, Bash, WebSearch, WebFetch, Agent and others.
subagent           A second agent the main agent starts for one subtask. It
                   works in its own context window and reports back (lesson 5.3).
MCP server         A program that offers tools over the Model Context Protocol
                   (lesson 4.5). The SDK can host one inside your own process.
session            The saved conversation of one run: prompts, tool calls,
                   results. It can be resumed later by its id.
turn               One pass of the loop: Claude answers; if the answer contains
                   tool calls they are run and the results go back to Claude.
"""

import asyncio
import dataclasses
import fnmatch
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, Script, chat, current_provider, run_lesson, show  # noqa: E402
from lab.notebook import in_notebook  # noqa: E402  (True inside a Jupyter notebook)

DATA = Path(__file__).resolve().parent / "data"
WORKSPACE = ROOT / "sample_workspace"          # the pretend repository; read-only for lessons
DOCS = "code.claude.com/docs/en/agent-sdk/"    # where every rule below is documented


# =========================================================================== #
# STAND-INS for the SDK's classes
# =========================================================================== #
# The real classes live in the `claude_agent_sdk` package. So that the lesson
# also runs where that package is not installed, the few classes it needs are
# repeated here as plain dataclasses with the SAME names and the SAME field
# names (checked against claude-agent-sdk 0.2.191; the real classes have more
# optional fields). When the package is importable, the real ones are used.

@dataclasses.dataclass
class AgentDefinition:
    """One subagent. NOTE THE SPELLING: multi-word fields are camelCase
    (`maxTurns`, not `max_turns`). The SDK keeps the names used on the wire and
    in the TypeScript SDK. The top-level options class uses snake_case. Mixing
    the two up is defect number 3 in the clinic below."""
    description: str                       # required: WHEN to use this agent (Claude reads it)
    prompt: str                            # required: the subagent's system prompt
    tools: list | None = None              # tools it has; omitted = every tool subagents may have
    disallowedTools: list | None = None    # tools to take away
    model: str | None = None               # "sonnet", "opus", "haiku", "inherit" or a full model id
    # The fields below are optional and not used in this lesson. They are listed
    # so the stand-in accepts exactly the keywords the real class accepts.
    skills: list | None = None
    memory: str | None = None
    mcpServers: list | None = None
    initialPrompt: str | None = None
    maxTurns: int | None = None            # the subagent's own turn limit
    background: bool | None = None
    effort: str | int | None = None
    permissionMode: str | None = None


# The message and content-block classes a run yields (step 5 reads them).
# Each repeats the real class's required fields and a few optional ones the
# example run uses; the real classes have many more optional fields.
@dataclasses.dataclass
class TextBlock:
    text: str


@dataclasses.dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict


@dataclasses.dataclass
class ToolResultBlock:
    tool_use_id: str
    content: str | list | None = None
    is_error: bool | None = None


@dataclasses.dataclass
class SystemMessage:
    subtype: str
    data: dict


@dataclasses.dataclass
class AssistantMessage:
    content: list
    model: str
    parent_tool_use_id: str | None = None


@dataclasses.dataclass
class UserMessage:
    content: str | list
    parent_tool_use_id: str | None = None


@dataclasses.dataclass
class ResultMessage:
    subtype: str
    duration_ms: int
    duration_api_ms: int
    is_error: bool
    num_turns: int
    session_id: str
    total_cost_usd: float | None = None
    usage: dict | None = None
    result: str | None = None


def load_sdk():
    """Return (sdk, is_real). `sdk` is the real package when it can be imported,
    otherwise a small namespace holding the stand-ins above. The rest of the
    lesson writes `sdk.ResultMessage`, `sdk.AgentDefinition` and so on, exactly
    as code written against the real package would."""
    try:
        import claude_agent_sdk
        return claude_agent_sdk, True
    except ImportError:
        standins = SimpleNamespace(
            AgentDefinition=AgentDefinition, TextBlock=TextBlock, ToolUseBlock=ToolUseBlock,
            ToolResultBlock=ToolResultBlock, SystemMessage=SystemMessage,
            AssistantMessage=AssistantMessage, UserMessage=UserMessage, ResultMessage=ResultMessage,
        )
        return standins, False


# =========================================================================== #
# A CUSTOM TOOL
# =========================================================================== #
# In the SDK a custom tool is an async Python function that takes ONE dict of
# arguments and returns a dict with a "content" list (the same result shape MCP
# uses; lesson 4.5). You register it with the decorator
#
#     @tool("get_order", "Look up one work order ...", {"order_id": str})
#
# and wrap one or more tools in `create_sdk_mcp_server(name=..., tools=[...])`.
# That "server" is not a separate program: it runs inside your process, so the
# tool can use your database connections and your objects directly.
#
# One more detail: custom tools run one at a time by default. Passing
# annotations=ToolAnnotations(readOnlyHint=True) to @tool says "this tool
# changes nothing", which lets the SDK run it in parallel with other read-only
# calls (Read, Glob, Grep). The hint is a promise you make, not a check.
#
# The function below is left undecorated so the lesson can call it without the
# SDK. data/04_real_run.py shows it with the decorator.
ORDER_TOOL_DESCRIPTION = ("Look up one work order by its id. Use when the user names an "
                          "order id such as WO-1042.")


async def get_order(args: dict) -> dict:
    orders = json.loads((WORKSPACE / "data" / "workorders.json").read_text(encoding="utf-8"))
    for order in orders:
        if order["id"] == args.get("order_id"):
            parts = ", ".join(f"{part['sku']} x{part['quantity']}" for part in order["parts"])
            text = f"{order['id']}: {order['bike']}. Status: {order['status']}. Parts: {parts}."
            return {"content": [{"type": "text", "text": text}]}
    # A failed lookup is RETURNED, not raised, and marked "is_error": True, so
    # Claude reads a message it can act on. If a handler raises instead, the run
    # does not stop either: the in-process server catches the exception and
    # Claude sees the raw exception text as an error result. Returning your own
    # message is simply more useful to the model.
    text = f"No order with id {args.get('order_id')!r}. Ids look like WO-1042."
    return {"content": [{"type": "text", "text": text}], "is_error": True}


# =========================================================================== #
# THE DEFINITION UNDER REVIEW
# =========================================================================== #
# Keyword arguments for AgentDefinition: the subagent. The workspace also has a
# FILE with the same agent (.claude/agents/contract-reader.md, lesson 6.6). A
# subagent passed in code wins over a file-based one with the same name.
GOOD_AGENT = {
    "description": "Reads contracts and long agreements and answers one question with quoted "
                   "evidence. Use when a question is about what a supplier or customer "
                   "agreement says.",
    "prompt": "You read contracts for a bicycle repair workshop. Read only the documents named "
              "in the request. Quote the clauses that answer the question, with their numbers. "
              "If the documents do not answer it, say so.",
    "tools": ["Read", "Grep", "Glob"],     # read-only: it cannot edit or run commands
    "model": "haiku",                      # an alias; a cheaper model is enough for lookup work
    "maxTurns": 6,                         # camelCase (see the AgentDefinition note above)
}

# Keyword arguments for ClaudeAgentOptions: the main agent. Two values are
# written in a simplified form so the dict can be printed and checked without
# the SDK: `mcp_servers` shows the tool names instead of the server object, and
# `agents` shows the keyword dict instead of the AgentDefinition object.
GOOD_OPTIONS = {
    # WHO THE AGENT IS. Three choices, and the default surprises people:
    #   left out            a MINIMAL prompt that only covers tool calling. It is
    #                       not the prompt the claude command-line tool uses.
    #   this preset form    Claude Code's own system prompt (tool guidance and
    #                       safety instructions) with your text appended at the end.
    #   a plain string      only your text; the preset's guidance is gone.
    # Appending to the preset is the lowest-risk way to add product rules.
    "system_prompt": {
        "type": "preset", "preset": "claude_code",
        "append": "You are the service desk assistant of a bicycle workshop. Answer from the "
                  "work orders and the supplier contract. Say so when they do not hold the answer.",
    },
    # WHERE IT WORKS. Relative paths, project settings and session files all
    # hang off the working directory.
    "cwd": str(WORKSPACE),
    # WHICH FILES ON DISK CONFIGURE IT. "project" loads <cwd>/.claude/settings.json
    # (permission rules, hooks), CLAUDE.md, .claude/rules, and the project's
    # skills, commands and subagents. "user" is ~/.claude; "local" is
    # settings.local.json and CLAUDE.local.md. LEAVING THIS OUT LOADS ALL THREE,
    # exactly like the command-line tool; [] loads none (Python SDK 0.1.59 and
    # older treated [] like leaving it out). Say which you mean, so the same
    # code behaves the same on a laptop, in CI and on a server.
    "setting_sources": ["project"],
    # LAYER 1, AVAILABILITY: which built-in tools exist for the agent at all.
    # Built-ins left out are removed from the model's context: it cannot even
    # try them. "Agent" is the built-in that starts subagents: leave it out of
    # this list and Claude has no way to start one. MCP tools (including your
    # custom tools) are not affected by this list.
    "tools": ["Read", "Glob", "Grep", "Agent"],
    # LAYER 2, PERMISSION: which calls are approved without asking. This list
    # PRE-APPROVES; it does not restrict. A tool that exists but is not listed
    # here falls through to the permission mode.
    "allowed_tools": ["Read", "Glob", "Grep", "mcp__orders__get_order"],
    # Deny rules. A bare built-in name ("Bash") removes the tool (layer 1). A
    # scoped rule like this one leaves the tool in place and denies the matching
    # calls in EVERY permission mode. A path starting with one "/" is relative
    # to the working directory; "//" starts an absolute path.
    "disallowed_tools": ["Read(/secrets/**)"],
    # What happens to a call that nothing has approved. "dontAsk" turns every
    # would-be approval question into a denial: right for an unattended service.
    "permission_mode": "dontAsk",
    # LIMITS. Without them the loop runs until Claude decides it is finished.
    # max_turns counts each turn that calls tools PLUS one for the final answer.
    # max_budget_usd is checked after each model response arrives, so spend can
    # pass it by one response (plus what running subagents spend): leave headroom.
    "max_turns": 12,
    "max_budget_usd": 0.50,
    # The custom tool, hosted in-process. The dictionary KEY is the server name
    # that appears in the tool's full name: mcp__<key>__<tool name>.
    "mcp_servers": {"orders": {"tools": ["get_order"]}},
    # Subagents by name. Claude picks one by reading its `description`.
    "agents": {"contract-reader": GOOD_AGENT},
}
# Fields not used here: `hooks` (lesson 5.5), `can_use_tool` (clinic case 6),
# `resume` / `fork_session` / `continue_conversation` (step 6), `model`, and
# `env` (extra environment variables; data/04_real_run.py uses it).


# =========================================================================== #
# A WALK THROUGH THE PERMISSION CHECKS
# =========================================================================== #
BUILT_IN = {"Read", "Edit", "Write", "NotebookEdit", "Glob", "Grep", "Bash", "WebSearch",
            "WebFetch", "ToolSearch", "Agent", "Task", "Skill", "AskUserQuestion",
            "TaskCreate", "TaskUpdate"}
FILE_WRITERS = {"Edit", "Write", "NotebookEdit"}
# Calls that need no approval in the first place: file reads inside the working
# directories, and tools such as Agent that do not ask before running. (The
# documentation also lists read-only shell commands such as `ls`.) This model
# treats Glob and Grep as reads and skips the "inside the working directory"
# path check, to stay short.
NO_APPROVAL_NEEDED = {"Read", "Glob", "Grep", "Agent"}


def rule_matches(rule: str, tool: str, arg: str) -> bool:
    """Does one allow/deny entry cover this call? A bare name ("Read") covers the
    whole tool. A scoped rule ("Bash(rm *)") covers calls whose argument matches
    the pattern. The matching here is plain wildcard matching: enough to follow
    the lesson, simpler than the real matcher."""
    name, _, rest = rule.partition("(")
    pattern = rest[:-1] if rest.endswith(")") else ""
    if pattern in ("", "*"):
        return name == tool
    # Documented trap: path rules for file WRITES must be spelled Edit(path).
    # Edit(path) governs Edit, Write and NotebookEdit. A rule spelled
    # Write(path) or NotebookEdit(path) matches no call at all.
    if name in ("Write", "NotebookEdit"):
        return False
    if name == "Edit":
        return tool in FILE_WRITERS and fnmatch.fnmatchcase(arg, pattern)
    return name == tool and fnmatch.fnmatchcase(arg, pattern)


def walk_permissions(cfg: dict, tool: str, arg: str = "") -> tuple[str, str]:
    """Follow one tool call through the documented order and return
    (outcome, reason). Outcomes: "not available", "denied", "runs",
    "asks callback", and "not modelled" for the plan and auto modes.

    THIS IS A TEACHING MODEL of the order described at
    code.claude.com/docs/en/agent-sdk/permissions, not the real engine. Left out:
    hooks (step 1; this model has none, lesson 5.5 adds them), ask rules (step 3;
    they come from settings files), the plan and auto modes, and special cases
    such as reads from network paths."""
    # ---- Layer 1: availability. Is the tool in the model's context at all? ----
    if tool in BUILT_IN:
        if cfg.get("tools") is not None and tool not in cfg["tools"]:
            return "not available", "left out of `tools`: Claude never sees this tool"
        if tool in cfg.get("disallowed_tools", []):
            return "not available", "bare name in disallowed_tools removes the tool"

    # ---- Layer 2: permission. Six steps, always in this order. ----
    # Step 1, HOOKS, would run here. A hook can deny outright. A hook that says
    # "allow" does NOT skip steps 2 and 3.
    # Step 2, DENY RULES. They win over everything after them, including
    # bypassPermissions.
    for rule in cfg.get("disallowed_tools", []):
        if rule_matches(rule, tool, arg):
            return "denied", f"step 2: deny rule {rule}"
    # Step 3, ASK RULES from settings files, would send the call to your
    # callback here, even in bypassPermissions.
    # Step 4, PERMISSION MODE.
    mode = cfg.get("permission_mode") or "default"
    if mode == "bypassPermissions":
        # Approves every call that gets this far, apart from a short documented
        # list of actions no mode auto-approves (such as removing your home folder).
        return "runs", "step 4: bypassPermissions approves what reaches it"
    if mode == "acceptEdits" and tool in FILE_WRITERS:
        return "runs", "step 4: acceptEdits approves file edits in the working directory"
    if mode in ("plan", "auto"):
        return "not modelled", f"the {mode} mode has its own rules; see the documentation"
    # Step 5, ALLOW RULES (allowed_tools and settings files), plus calls that
    # never needed approval.
    for rule in cfg.get("allowed_tools", []):
        if rule_matches(rule, tool, arg):
            return "runs", f"step 5: allow rule {rule}"
    if tool in NO_APPROVAL_NEEDED:
        return "runs", "step 5: this kind of call needs no approval"
    # Step 6, YOUR CALLBACK (can_use_tool): only reached when nothing above
    # decided. dontAsk skips it and denies.
    if mode == "dontAsk":
        return "denied", "step 6: dontAsk turns the approval question into a denial"
    if cfg.get("can_use_tool"):
        return "asks callback", "step 6: nothing decided earlier, so can_use_tool decides"
    return "denied", "step 6: default mode, no callback and no rule approved it"


# =========================================================================== #
# THE CHECKER: one small rule per documented behaviour
# =========================================================================== #
def lint_definition(cfg: dict, kind: str = "options", expects: dict | None = None) -> list[dict]:
    """Return a list of findings ({"finding", "source"}) for one definition.

    `cfg` is the keyword dict; `kind` is "options" or "agent". `expects` says
    what the team wanted (for example {"tenant_isolation": True}): some defects
    are only defects relative to an intention, and a checker cannot guess it."""
    expects = expects or {}
    findings = []

    def add(finding: str, source: str) -> None:
        findings.append({"finding": finding, "source": DOCS + source})

    allowed = cfg.get("allowed_tools", [])
    denied = cfg.get("disallowed_tools", [])

    if kind == "agent":
        # RULE 3. AgentDefinition is a dataclass with camelCase field names, so a
        # snake_case keyword is an unknown argument: Python raises TypeError when
        # the object is built, before anything is sent anywhere.
        for key in cfg:
            if "_" in key:
                first, *rest = key.split("_")
                camel = first + "".join(word.capitalize() for word in rest)
                add(f"'{key}' is not a field of AgentDefinition (TypeError when it is built). "
                    f"Write '{camel}'.", "python (AgentDefinition)")
        return findings

    # RULE 1. allowed_tools pre-approves; it does not restrict. In
    # bypassPermissions the mode approves every call that reaches step 4, listed
    # or not, so the list gives a false sense of safety.
    if cfg.get("permission_mode") == "bypassPermissions" and allowed:
        add("allowed_tools does not constrain bypassPermissions: unlisted tools such as Bash, "
            "Write and Edit are approved too. Limit what EXISTS with `tools` (or deny rules) "
            "and use dontAsk.", "permissions (Allow and deny rules)")

    # RULE 2. A custom tool is called mcp__<server key>__<tool name>. An allow
    # entry with only the short name matches nothing, so the call is never
    # pre-approved.
    for entry in allowed:
        name = entry.split("(")[0]
        if name in BUILT_IN or name.startswith("mcp__") or "*" in name:
            continue
        hint = ""
        for server, spec in cfg.get("mcp_servers", {}).items():
            if name in spec.get("tools", []):
                hint = f" Write 'mcp__{server}__{name}'."
        add(f"allowed_tools entry '{entry}' names no tool. A custom tool's full name is "
            f"mcp__<server key>__<tool name>.{hint}", "custom-tools (Call a custom tool)")

    # RULE 4. Project rules, hooks and CLAUDE.md load only when "project" is among
    # the setting sources. An explicit list without it switches them off.
    sources = cfg.get("setting_sources")
    if expects.get("project_settings") and sources is not None and "project" not in sources:
        add(f"setting_sources={sources} leaves out 'project', so <cwd>/.claude/settings.json "
            "(deny rules, hooks), CLAUDE.md and the project's rules, skills and subagents are "
            "not loaded.", "claude-code-features (Control filesystem settings)")

    # RULE 5. The opposite mistake. Leaving setting_sources out is the same as
    # ["user", "project", "local"]: the agent reads ~/.claude (settings,
    # CLAUDE.md, rules, skills, subagents) of whatever account runs the process.
    if expects.get("tenant_isolation") and sources != []:
        add("setting_sources is " + ("left out, which means user + project + local" if sources is None
                                     else f"{sources}") +
            ": files from the host are loaded into every customer's agent. Pass [] and set "
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 in env. Managed policy settings and "
            "~/.claude.json are read even then, so also give each tenant its own filesystem.",
            "claude-code-features (What settingSources does not control)")

    # RULE 6. can_use_tool is the LAST step. A call approved earlier (allow rule,
    # acceptEdits, bypassPermissions) never reaches it. The walk-through above
    # tells us where a given tool is decided.
    for tool in expects.get("callback_must_see", []):
        outcome, reason = walk_permissions(cfg, tool)
        if outcome != "asks callback":
            add(f"calls to {tool} never reach can_use_tool ({reason}). Remove the allow entry, "
                "or put the check in a PreToolUse hook, which runs for approved calls too.",
                "permissions (Auto-approved tools never reach canUseTool)")

    # RULE 7. Entries that are accepted silently and match nothing.
    for rule in allowed + denied:
        if rule.startswith(("Write(", "NotebookEdit(")):
            add(f"'{rule}' matches no call. Path rules for file writes are spelled "
                f"'Edit({rule.split('(', 1)[1]}': Edit(path) also governs Write and NotebookEdit.",
                "permissions (Path patterns in rules)")
    for rule in allowed:
        if rule in ("*", "mcp__*"):
            add(f"allow entry '{rule}' is ignored: allow rules accept a wildcard only after a "
                "literal mcp__<server>__ prefix.", "permissions (Allow and deny rules)")

    # RULE 8. No ceiling. Fine at a keyboard, not for a job nobody is watching.
    if expects.get("unattended") and cfg.get("max_turns") is None and cfg.get("max_budget_usd") is None:
        add("no max_turns and no max_budget_usd: the loop runs until Claude finishes on its own. "
            "Set both, and branch on the result's subtype (step 5).",
            "agent-loop (Turns and budget)")
    return findings


# The six permission modes, as typed in the installed package (PermissionMode).
PERMISSION_MODES = ("default", "acceptEdits", "plan", "dontAsk", "bypassPermissions", "auto")


def new_names(answer: str, known_text: str) -> list[str]:
    """Names a model's answer brings in from nowhere: single words it writes in
    quotes or backticks ("ask", `strict`) that are not one of the six real
    permission modes and do not appear anywhere in `known_text` (the question
    it was asked plus the checker's finding). Such a name may be a real option
    the lesson did not mention, or one the model made up; either way, look it
    up before acting on it. A rough text match: names written without quotes
    are not seen."""
    found = re.findall(r"""["'`](\w+)["'`]""", answer)
    return sorted({name for name in found if name not in PERMISSION_MODES
                   and not re.search(rf"\b{re.escape(name)}\b", known_text)})


def show_fields(cfg: dict, label: str) -> None:
    """Print a definition one field per line (long text is shortened for display)."""
    print(f"  {label}:")
    for key, value in cfg.items():
        text = json.dumps(value)
        print(f"      {key} = {text if len(text) <= 96 else text[:93] + '...'}")


def names_in(folder: Path) -> str:
    """The entries of one .claude sub-folder, without file extensions."""
    return ", ".join(sorted(path.stem for path in folder.iterdir()))


def project_inputs(cwd: Path) -> list[list[str]]:
    """What the "project" setting source would load from a working directory.
    Only reads the folder; nothing is changed."""
    settings = json.loads((cwd / ".claude" / "settings.json").read_text(encoding="utf-8"))
    return [
        ["settings.json: deny rules", ", ".join(settings["permissions"]["deny"])],
        ["settings.json: hook events", ", ".join(settings.get("hooks", {}))],
        ["settings.json: model", settings.get("model", "(not set)")],
        ["CLAUDE.md", "present" if (cwd / "CLAUDE.md").exists() else "absent"],
        [".claude/rules", names_in(cwd / ".claude" / "rules")],
        [".claude/skills", names_in(cwd / ".claude" / "skills")],
        [".claude/agents", names_in(cwd / ".claude" / "agents")],
    ]


# =========================================================================== #
# READING THE MESSAGE STREAM
# =========================================================================== #
def build_message(record: dict, sdk):
    """Turn one line of the example file into an SDK object (real class when the
    package is installed, stand-in otherwise)."""
    fields = dict(record["fields"])
    if record["class"].endswith("Message") and isinstance(fields.get("content"), list):
        fields["content"] = [build_message(block, sdk) for block in fields["content"]]
    return getattr(sdk, record["class"])(**fields)


def replay(records: list[dict], sdk):
    """Yield the example run message by message, the way `query()` would.

    The real call is `async for message in query(prompt=..., options=...)`.
    One behaviour is imitated on purpose: a one-shot query() that ends on an
    ERROR result first yields that ResultMessage and THEN raises (in the
    installed SDK the exception is ResultError, a kind of ProcessError, and
    its text starts "Claude Code returned an error result:"). Code that does
    not wrap the loop in try/except crashes right after it was handed the
    explanation. The replay raises the real ResultError class when the
    package is installed, and a plain RuntimeError otherwise."""
    last = None
    for record in records:
        last = build_message(record, sdk)
        yield last
    if isinstance(last, sdk.ResultMessage) and last.is_error:
        text = ("Claude Code returned an error result: "
                "Reached maximum number of turns (replayed example)")
        error_class = getattr(sdk, "ResultError", None)
        if error_class is None:
            raise RuntimeError(text)
        raise error_class(text, data={"subtype": last.subtype, "session_id": last.session_id})


def handle_message(message, sdk, state: dict) -> None:
    """What an application does with each message. Written as it would be
    against the real SDK: `isinstance` checks on the message classes."""
    if isinstance(message, sdk.SystemMessage):
        # The first message of a run has subtype "init": session metadata. Other
        # system subtypes exist (for example "compact_boundary" after the SDK has
        # summarised old history), so check the subtype.
        if message.subtype == "init":
            print(f"  [init] model={message.data.get('model')}  mode={message.data.get('permissionMode')}")
            print(f"         tools in context: {', '.join(message.data.get('tools', []))}")
    elif isinstance(message, sdk.AssistantMessage):
        # A message produced INSIDE a subagent carries parent_tool_use_id: the id
        # of the Agent tool call that started that subagent.
        where = "    (inside subagent) " if message.parent_tool_use_id else "  "
        for block in message.content:
            if isinstance(block, sdk.TextBlock):
                print(f"{where}Claude: {block.text}")
            elif isinstance(block, sdk.ToolUseBlock) and block.name in ("Agent", "Task"):
                # The subagent tool is "Agent" in tool calls. Older versions
                # called it "Task", and the init tool list still does: match both.
                print(f"{where}subagent invoked: {block.input.get('subagent_type')}")
                state["subagents"] = state.get("subagents", 0) + 1
            elif isinstance(block, sdk.ToolUseBlock):
                print(f"{where}tool call: {block.name}({json.dumps(block.input)})")
    elif isinstance(message, sdk.UserMessage):
        # In this stream a "user" message is mostly not a person: it is the SDK
        # handing a tool result back to Claude.
        where = "    (inside subagent) " if message.parent_tool_use_id else "  "
        blocks = message.content if isinstance(message.content, list) else []
        for block in blocks:
            if isinstance(block, sdk.ToolResultBlock):
                # Results can span many lines; show the start on one line.
                flat = " ".join(str(block.content or "").split())
                print(f"{where}tool result: {flat[:76]}")
    elif isinstance(message, sdk.ResultMessage):
        # The last message of the loop. EVERY result carries session_id,
        # num_turns, usage and total_cost_usd. Only a "success" result carries
        # `result`, so branch on subtype first.
        state["session_id"] = message.session_id
        state["subtype"] = message.subtype
        if message.subtype == "success":
            print(f"  Done: {message.result}")
        else:
            print(f"  Stopped: {message.subtype} - session saved for resume")
        if message.total_cost_usd is not None:       # typed as optional in Python
            print(f"  turns={message.num_turns}  cost=${message.total_cost_usd:.4f}")


def build_real_options(sdk, options_kwargs: dict):
    """Build the REAL objects from the reviewed dicts (only called when the
    package is installed). Building objects starts nothing and costs nothing."""
    kwargs = dict(options_kwargs)
    order_tool = sdk.tool("get_order", ORDER_TOOL_DESCRIPTION, {"order_id": str})(get_order)
    kwargs["mcp_servers"] = {
        "orders": sdk.create_sdk_mcp_server(name="orders", version="1.0.0", tools=[order_tool]),
    }
    kwargs["agents"] = {name: sdk.AgentDefinition(**fields)
                        for name, fields in options_kwargs["agents"].items()}
    return sdk.ClaudeAgentOptions(**kwargs)


def main() -> None:
    show.title("Lesson 5.4: Agent SDK - building and fixing agent definitions")
    sdk, sdk_is_real = load_sdk()

    # ------------------------------------------------------------------ 1 --
    show.step("1. Where the loop runs, and the two ways in")
    # Three ways to build an agent on Claude differ in WHO RUNS THE LOOP:
    #
    #   Client SDK (the `anthropic` package)  You call the Messages API. You write
    #       the tool loop yourself (lesson 5.2) or let its beta tool runner
    #       drive it.
    #   Agent SDK (`claude-agent-sdk`)        A library that runs the Claude Code
    #       program inside a process you operate. The loop, the built-in tools,
    #       permissions, sessions and context handling come with it.
    #   Managed Agents                        Anthropic hosts the loop (lesson 5.6).
    #
    # So with the Agent SDK you get a finished harness, and you still own the
    # machine it runs on: its files, its network access, its credentials.
    show.table([
        ["Client SDK", "you (or its beta tool runner)", "your process", "5.2"],
        ["Agent SDK", "Claude Code, as a library", "your process", "this one"],
        ["Managed Agents", "a hosted harness", "Anthropic's cloud or your sandbox", "5.6"],
    ], ["approach", "who runs the loop", "where", "lesson"])
    print()
    # The Agent SDK has two entry points:
    #
    #   query(prompt=..., options=...)   One task. Each call starts a NEW session
    #       with no memory of earlier calls (unless you pass resume or
    #       continue_conversation). You iterate over the messages it yields.
    #   ClaudeSDKClient(options=...)     A conversation. The same session is
    #       reused across client.query() calls, and you can interrupt(), or change
    #       the permission mode or the model, while it runs.
    #
    # Both take the same ClaudeAgentOptions, which is what this lesson is about.
    show.table([
        ["query()", "a new session per call", "one-off tasks, jobs, pipelines"],
        ["ClaudeSDKClient", "one session, many exchanges", "chat interfaces, follow-ups, interrupts"],
    ], ["entry point", "session", "use it for"])
    print()
    if sdk_is_real:
        show.value("claude-agent-sdk", f"installed, version {sdk.__version__}: real classes are used")
    else:
        show.value("claude-agent-sdk", "not installed here: stand-in classes with the same fields")
        show.note("To check against the real package, run the lesson with the lab's .venv "
                  "Python (.venv/Scripts/python run.py 5.4 on Windows), or pip install "
                  "claude-agent-sdk.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. A definition, field by field")
    # The comments on GOOD_OPTIONS near the top of this file explain each field.
    # Read them next to this printout.
    show_fields(GOOD_OPTIONS, "ClaudeAgentOptions(...) for the workshop's service desk agent")
    print()
    if sdk_is_real:
        options = build_real_options(sdk, GOOD_OPTIONS)
        show.value("built with the SDK", f"{type(options).__name__} with "
                   f"{len(options.agents)} subagent and MCP server(s) {list(options.mcp_servers)}")
    # IMPORTANT LIMIT OF "IT WAS ACCEPTED": the options class checks field NAMES
    # only. It does not check that a tool name exists or that a rule can ever
    # match. That is why most defects in step 4 are silent: nothing fails, the
    # agent just behaves differently from what the team believed.
    findings = lint_definition(GOOD_OPTIONS, expects={"project_settings": True, "unattended": True})
    show.value("this lesson's checker", "no findings" if not findings else findings)

    # The custom tool is ordinary Python, so it can be tried without any agent.
    found = asyncio.run(get_order({"order_id": "WO-1042"}))
    missing = asyncio.run(get_order({"order_id": "WO-9999"}))
    show.value("get_order WO-1042", found["content"][0]["text"])
    show.value("get_order WO-9999", f"is_error={missing.get('is_error')}: {missing['content'][0]['text']}")
    show.value("name Claude calls", "mcp__orders__get_order   (mcp__<server key>__<tool name>)")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Two layers: does the tool exist, and is the call approved?")
    show.say("""
        Layer 1, availability: `tools` (and a bare name in disallowed_tools) decide
        which built-in tools the model can see. Layer 2, permission: for a tool that
        exists, each call goes through six checks in a fixed order - 1 hooks, 2 deny
        rules, 3 ask rules, 4 permission mode, 5 allow rules, 6 your can_use_tool
        callback. The first check that decides, wins. Below, a simplified model of
        that order (hooks and ask rules left out) is applied to the definition
        from step 2.
    """)
    calls = [("Read", "/docs/supplier-contract.md"), ("Read", "/secrets/keys.txt"),
             ("mcp__orders__get_order", ""), ("Agent", "contract-reader"),
             ("Bash", "rm -rf build"), ("Write", "/notes.txt")]
    rows = []
    for tool, arg in calls:
        outcome, reason = walk_permissions(GOOD_OPTIONS, tool, arg)
        rows.append([f"{tool}({arg})" if arg else tool, outcome, reason])
    show.table(rows, ["call", "outcome", "decided at"])
    print()
    # The six permission modes are: default, acceptEdits, plan, dontAsk,
    # bypassPermissions and auto (lesson 6.3 covers them for Claude Code itself).
    # The same call under three of them, with NO `tools` list so that Bash exists:
    rows = []
    for mode in ("dontAsk", "default", "bypassPermissions"):
        cfg = {"allowed_tools": ["Read", "Grep"], "permission_mode": mode}
        outcome, reason = walk_permissions(cfg, "Bash", "rm -rf build")
        rows.append([mode, outcome, reason])
    show.table(rows, ["permission_mode", "Bash(rm -rf build)", "decided at"])
    show.note("allowed_tools was ['Read', 'Grep'] in all three rows. It never removed Bash; "
              "only the mode decided. That is the first defect in the clinic.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Definition clinic: eight symptoms, eight defects")
    # Each case is a symptom as a team would report it, plus the definition that
    # caused it. For each one the lesson prints the checker's finding with the
    # documentation page it comes from, some evidence, and the corrected fields.
    # The corrected definition is checked again: it must come back clean.
    cases = json.loads((DATA / "04_broken_definitions.json").read_text(encoding="utf-8"))["cases"]
    first_findings = {}
    for case in cases:
        print(f"\n  CASE {case['id']}: {case['title']}")
        show.note("Symptom: " + case["symptom"])
        show_fields(case["broken"], "as written")
        findings = lint_definition(case["broken"], case["kind"], case["expects"])
        first_findings[case["id"]] = findings[0]["finding"] if findings else ""
        for item in findings:
            show.note(f"FINDING: {item['finding']}  [{item['source']}]")

        # Evidence, where the defect can be shown and not only described.
        if "probe" in case:
            probe = case["probe"]
            for label in ("broken", "fixed"):
                outcome, reason = walk_permissions(case[label], probe["tool"], probe["arg"])
                call = f"{probe['tool']}({probe['arg']})" if probe["arg"] else probe["tool"]
                print(f"      {label:<6} {call} -> {outcome} ({reason})")
        if case["kind"] == "agent":
            # Build the object for real: the stand-in has the real field names, so
            # the TypeError is the genuine Python error either way.
            try:
                sdk.AgentDefinition(**case["broken"])
            except TypeError as error:
                print(f"      broken raises TypeError: {error}")
            built = sdk.AgentDefinition(**case["fixed"])
            print(f"      fixed  builds: maxTurns={built.maxTurns}, disallowedTools={built.disallowedTools}")
        if case["expects"].get("project_settings"):
            print("      what the 'project' source would have loaded from sample_workspace:")
            for what, detail in project_inputs(WORKSPACE):
                print(f"        {what:<28} {detail}")

        show_fields({key: value for key, value in case["fixed"].items()
                     if case["broken"].get(key) != value}, "changed fields in the fix")
        again = lint_definition(case["fixed"], case["kind"], case["expects"])
        print(f"      checker on the fixed definition: {'clean' if not again else again}")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Reading a run: the message stream")
    # A run is a stream of typed messages. The file replayed here is an EXAMPLE
    # written for this lesson in the documented shape. It was not captured from a
    # real run, and its durations, token counts and cost are illustrative, not
    # measurements. The run it shows used the definition above with max_turns=3.
    # Two details in it follow from the definition:
    #   * The init message shows model claude-sonnet-5. The options set no
    #     `model`, and setting_sources=["project"] loaded sample_workspace's
    #     settings.json, which chooses that model. Loading a source loads ALL
    #     of it, not only the parts you were thinking of.
    #   * Subagents run in the background by default: the Agent tool result says
    #     status "async_launched" and the report arrives in a later turn. Here
    #     the prompt asked Claude to wait, so the call blocks (status
    #     "completed") and returns the subagent's report as its result.
    lines = (DATA / "04_sdk_run_max_turns.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    show.note("Example stream (illustrative, not a measurement), handled message by message:")
    state: dict = {}
    last_message = None
    try:
        for message in replay(records, sdk):
            handle_message(message, sdk, state)
            last_message = message
    except Exception as error:      # noqa: BLE001 - the documented pattern: catch, report, carry on
        # By the time this runs, the error ResultMessage has ALREADY been handled
        # above, so session_id and subtype are in `state`.
        print(f"  Session ended with an error: {error}")
    print()
    show.value("subagents started", state.get("subagents", 0))
    show.value("how it ended", state.get("subtype"))
    show.value("session_id", state.get("session_id"))
    # Why it stopped: three turns called tools (get_order, Agent, Grep). The
    # limit of 3 left no turn for the final answer, so there is none. (The
    # opening "I will look up the order first" line is not a turn of its own:
    # in this stream each content block of a response arrives as a separate
    # AssistantMessage, so that text and the get_order call are one turn.)
    # A handler that prints `message.result` without looking at the subtype
    # prints this (clinic case 8, "the report showed None"):
    show.value("naive handler prints", repr(getattr(last_message, "result", None)))

    # ------------------------------------------------------------------ 6 --
    show.step("6. After a limit: resume, do not start over")
    # A session is the saved CONVERSATION: prompts, tool calls, results. Passing
    # its id as `resume` continues it with all of that in context, so the agent
    # does not read the same files again. Three related options:
    #   resume=<id>                  return to one specific session
    #   continue_conversation=True   the most recent session in this directory
    #   fork_session=True            with resume: copy the history into a NEW
    #                                session and leave the original untouched
    # What a session does NOT hold is the filesystem: files the agent changed
    # stay changed, and resuming or forking never restores them (snapshotting
    # and reverting files is a separate SDK feature, file checkpointing).
    # Session files live on the machine that ran the agent (under
    # ~/.claude/projects/), so another host cannot resume them unless you move
    # the file or mirror sessions to your own storage (a session_store adapter).
    follow_up = dict(GOOD_OPTIONS, resume=state.get("session_id"), max_turns=30)
    show_fields({key: follow_up[key] for key in ("resume", "max_turns", "max_budget_usd")},
                "ClaudeAgentOptions for the follow-up call (other fields unchanged)")
    show.note("max_budget_usd counts only the new call's own spend; what the first run spent "
              "is not carried into the resumed call's budget.")
    if sdk_is_real:
        resumed = build_real_options(sdk, follow_up)
        show.value("built with the SDK", f"resume={resumed.resume}  max_turns={resumed.max_turns}")
    # Going further: lesson 6.1 (step 4) forks a session and shows the original
    # unchanged. Lesson 9.3 resumes a run whose world moved on (step 9) and shows
    # the fields for file checkpointing and resuming on another host (step 10).
    show.note("A resume or a fork brings back the conversation, not the files: an old tool result in "
              "it may be out of date. Lesson 9.3 shows the damage and the fix. To be able to rewind "
              "file edits later, set enable_file_checkpointing=True on the first run AND on the resume.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. A second opinion from a model (and how far to trust it)")
    # Could you just ask a model to review the definition? Try it on three of
    # the cases. The checker's findings come from documented rules; a model's
    # answer is an opinion that may be out of date or simply wrong about a
    # detail such as "Write(path) never matches". Offline, the three replies are
    # scripted for this lesson: one is right and two are confidently wrong, so
    # you can see what a wrong review looks like next to the rule.
    review_script = Script([
        "allowed_tools already limits the agent to Read and Grep, so the tool list is not the "
        "cause. Set permission_mode: \"readOnly\" so the agent can no longer run shell commands.",
        "allowed_tools lists the tool as 'get_order', but a custom tool is called by its full "
        "name. Change the entry to 'mcp__orders__get_order'.",
        "The pattern is too narrow: '/secrets/**' only covers the top folder. Use "
        "'Write(**/secrets/**)' so nested files are matched as well.",
    ])
    review_system = ("You review Python configurations for the Claude Agent SDK. In at most two "
                     "sentences, name the one setting that causes the symptom and give the fix.")
    for case_id, key_term in ((1, "bypass"), (2, "mcp__"), (7, "Edit(")):
        case = cases[case_id - 1]
        question = f"Symptom: {case['symptom']}\nDefinition: {json.dumps(case['broken'])}"
        reply = chat([{"role": "user", "content": question}], system=review_system,
                     max_tokens=200, offline=review_script)
        print(f"\n  CASE {case_id}: {case['title']}")
        answer = " ".join(reply.text.split()) or "(the model returned no text)"
        show.note(f"model ({reply.provider}): {answer}")
        show.note(f"documented rule: {first_findings[case_id]}")
        # Two crude checks, and only a first filter. (a) Does the answer even
        # mention the setting the documented rule points at? Mentioning it is
        # not the same as being right, and a correct answer may word it
        # differently. (b) Does it bring in names that are neither in the
        # definition nor real permission modes? Small models often invent
        # plausible ones, such as a mode called "ask" or "strict".
        print(f"      mentions '{key_term}': {'yes' if key_term.lower() in reply.text.lower() else 'no'}")
        unknown = new_names(reply.text, question + " " + first_findings[case_id])
        print(f"      new names to look up before trusting: {', '.join(unknown) or 'none'}")
    print()
    if current_provider() == "offline":
        show.note("Offline these replies are scripted: cases 1 and 7 are wrong on purpose.")
    show.note("Use a model's review as a prompt for where to look, then confirm against the "
              "documentation or by running the definition on a harmless task.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Running it for real (claude back end only, and only if you say yes)")
    # A real run cannot use a local model: the SDK drives Claude Code, which
    # talks to Claude. It needs the package (pip install claude-agent-sdk,
    # Python 3.10 or newer; the package normally brings its own copy of the
    # Claude Code program) and credentials in the ENVIRONMENT of the process
    # (ANTHROPIC_API_KEY, or the cloud-provider settings). The SDK does not read
    # a .env file by itself.
    script = DATA / "04_real_run.py"
    show.value("the same definition as a program", script.relative_to(ROOT).as_posix())
    show.say("""
        That file is the definition from step 2 with the real decorator, the real
        `async for message in query(...)` loop inside try/except, and the subtype
        check from step 5. Read it; it is about 140 lines.
    """)
    if current_provider() != "claude":
        show.note("Not on the claude back end, so nothing is started. To run it yourself: "
                  "set ANTHROPIC_API_KEY, then  python " + script.relative_to(ROOT).as_posix())
    elif not sdk_is_real:
        show.note("claude-agent-sdk is not installed in this Python, so nothing is started.")
    elif show.confirm("Start a real agent session now? It is capped at 12 turns and 0.50 USD "
                      "(spend can pass the cap by up to one response, plus what a running "
                      "subagent spends before it stops)."):
        # The program runs in its own process, like any script you would start.
        if not in_notebook():
            finished = subprocess.run([sys.executable, str(script)], cwd=ROOT)
            show.value("exit code", finished.returncode)
        else:
            # A notebook on Windows does not show what a child process prints
            # straight to the console, so read its output and print it here.
            env = dict(os.environ, PYTHONUNBUFFERED="1")    # lines arrive as printed
            with subprocess.Popen([sys.executable, str(script)], cwd=ROOT, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace") as child:
                for line in child.stdout:
                    print(line, end="")
            show.value("exit code", child.returncode)

    show.takeaways([
        "An agent definition is configuration you can review line by line: prompt, tools, "
        "permissions, limits, subagents, setting sources.",
        "Availability and permission are separate layers. `tools` decides what exists; "
        "allowed_tools only pre-approves. Deny rules and hooks are checked before the mode.",
        "The checks run in a fixed order: hooks, deny rules, ask rules, mode, allow rules, "
        "callback. A callback never sees a call that an earlier step approved.",
        "Always set max_turns and max_budget_usd, wrap a one-shot query() in try/except, and "
        "branch on the result's subtype before reading `result`.",
        "Write setting_sources out. Left out, it loads user, project and local files; "
        "a hosted service usually wants [].",
        "Most 'the agent ignored my config' reports are one of a small set of silent defects: "
        "the options are accepted, they just do not mean what the author thought.",
    ])

    # TRY THIS
    # --------
    # 1. In data/04_sdk_run_max_turns.jsonl change the last line to
    #    "subtype": "success", "is_error": false, "result": "Parts arrive within
    #    3 working days." and run again: the handler now prints Done, and the
    #    replay no longer raises.
    # 2. In GOOD_OPTIONS replace "mcp__orders__get_order" with "get_order" and
    #    watch step 2 (the checker) and step 3 (the table) both change.
    # 3. Add "*" to allowed_tools in clinic case 1's "fixed" definition in
    #    data/04_broken_definitions.json: rule 7 reports that it is ignored.
    # 4. Write a ninth case: `permission_mode` "default" with no can_use_tool
    #    and no allow rule for Bash. Predict the outcome of a Bash call, then
    #    check your answer with walk_permissions.


if __name__ == "__main__":
    run_lesson(main)
