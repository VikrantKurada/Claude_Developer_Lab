"""
Lesson 4.3: Where a tool runs and where the human gate goes

WHAT YOU WILL LEARN
-------------------
* To read a `tools` array as a map of WHERE things run: in your code, on
  Anthropic's servers, or on a remote MCP server that Anthropic calls for you.
* To read a reply block by block and know which calls your code must answer
  and which ones the platform runs for you.
* To decide which calls must wait for a person, by asking one question: what
  is the worst outcome if this runs unchecked?
* To build that approval gate in your own loop, hand a refusal back to the
  model as a tool result, and log every decision.
* Two designs that make a gate hard to get around: propose-then-commit with a
  ticket, and a dedicated typed tool instead of a shell command.
* Where the same gate goes when you do not own the loop: the SDK tool runner,
  Managed Agents permission policies and Claude Code permission rules.
* That a server tool's gate is its own entry (a web search allowlist and a
  use cap), and that a tool called from Claude's code still reaches your gate.

WHY IT MATTERS
--------------
A model never does anything by itself. It writes a REQUEST to call a tool, and
some piece of software carries the request out. Who that is decides who can
stop it. If your code runs the tool, the stop button is a few lines of your
code. If Anthropic's servers run it, there is no line of your code to put a
check in front of, so the check has to be a setting on the platform.

Teams get this wrong in two ways. They write "always ask before refunding" in
the prompt and call it a control (the model USUALLY complies; a control must
ALWAYS hold). Or they give the model a shell and discover that an approval
step cannot tell a harmless command from one that sends money. Behind both
sits a product decision: which actions wait for a person, who that person is,
and what the customer is told in the meantime.

HOW TO RUN
----------
    python run.py 4.3                    your local Ollama model makes the calls
    python run.py 4.3 --offline          scripted replies, same result every run
    python run.py 4.3 --provider claude  Claude makes the calls (optional setup)

To be the approver yourself, set LAB_APPROVER=console first (PowerShell:
$env:LAB_APPROVER = "console") and answer the question in step 4.

WORDS USED
----------
harness        Your code around the model: it sends requests, runs tools and
               enforces limits. The loop in step 4 is a small harness.
client tool    A tool YOUR code executes. The API only delivers the request.
server tool    A tool Anthropic executes on its own servers during the request.
side effect    Anything a tool changes in the world: a row, an email, money.
gate           A check in code that every call must pass before it runs.
audit log      A record of every decision the gate made, for people to review.
allowlist      The only domains a web tool may use; everything else is out.
programmatic   A client tool called by code Claude runs in a code execution
call           container, not by Claude directly (step 9, lesson 14.5).

Lesson 2.2 built the plain tool loop and lesson 4.2 covers what a tool result
should contain. This lesson is about who runs the tool and who may stop it.
"""

# --- Standard opening of every lesson (explained in lesson 0.1) --------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy     # noqa: E402
import json     # noqa: E402
import os       # noqa: E402
import re       # noqa: E402
import secrets  # noqa: E402
from urllib.parse import urlsplit  # noqa: E402

from lab import ROOT, Script, chat, claude_request, current_provider, run_lesson, show, tool_call  # noqa: E402

# SOURCES (for custom tools on Managed Agents in step 7, and for steps 8 and 9)
#   https://platform.claude.com/docs/en/managed-agents/permission-policies
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/server-tools
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling
#   https://platform.claude.com/docs/en/manage-claude/api-and-data-retention

DATA = Path(__file__).parent / "data"
WORKSPACE_SETTINGS = ROOT / "sample_workspace" / ".claude" / "settings.json"


def load_json(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


# =========================================================================== #
# The tools array: ten entries, four kinds, three places where code runs
# =========================================================================== #

def define(name: str, description: str, **inputs) -> dict:
    """Build a tool definition from {input name: (JSON type, description)}.
    Every input is required. Lesson 4.1 is about writing these well."""
    properties = {key: {"type": kind, "description": text} for key, (kind, text) in inputs.items()}
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": properties,
                             "required": list(inputs), "additionalProperties": False}}


# KIND 1: USER-DEFINED CLIENT TOOLS. You write the name, the description and the
# `input_schema`, and YOUR code runs them. The API never executes anything
# here: it hands you a `tool_use` block and waits for your answer.
ORDER_ID = ("string", "Work order id, e.g. WO-1042")
USER_TOOLS = [
    define("workorders_get",
           "Look up one work order by id, for example WO-1042: the work done, the amount paid and "
           "the amount already refunded. Read-only. Call it before acting on an order.",
           order_id=ORDER_ID),
    define("workorders_add_note",
           "Add a short internal note to a work order, for example what was agreed with the "
           "customer. Staff can delete a note later.",
           order_id=ORDER_ID, note=("string", "One or two sentences")),
    define("payments_refund",
           "Send money back to the customer of a work order. This moves real money and cannot "
           "be undone. Call it when the customer is owed a refund.",
           order_id=ORDER_ID, amount=("number", "Amount to refund, e.g. 120.50"),
           reason=("string", "Why the refund is owed")),
]

# KIND 2: ANTHROPIC-DEFINED CLIENT TOOLS. Anthropic fixed the name and the
# inputs, so you declare them by type and name and pass NO `input_schema` (for
# bash and the text editor the schema is built into the model). YOUR code
# still executes every call. Nothing is hosted for you: if Claude asks the
# bash tool to run a command, it runs on a machine you provide, with whatever
# access that machine has.
ANTHROPIC_CLIENT_TOOLS = [
    {"type": "bash_20250124", "name": "bash"},
    {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"},
    {"type": "memory_20250818", "name": "memory"},
]

# KIND 3: SERVER TOOLS. Declared the same way (a type and a name), but executed
# on Anthropic's infrastructure while the request is being answered. Your code
# never sees a call to carry out; the results arrive inside the reply.
# (This list is a reading exercise, not a recommended set: the documentation
# advises against adding code_execution next to these web tools unless your
# application needs code execution for its own purposes.)
SERVER_TOOLS = [
    {"type": "web_search_20260209", "name": "web_search"},
    {"type": "web_fetch_20260209", "name": "web_fetch"},
    {"type": "code_execution_20260120", "name": "code_execution"},
]
# code_execution is more than a catalogue entry: a client tool whose definition
# lists allowed_callers ["code_execution_20260120"] can be called from the code
# Claude runs there. Step 9 shows what that means for the gate; lesson 14.5
# builds programmatic tool calling.

# KIND 4: THE MCP CONNECTOR (beta). An `mcp_toolset` entry tells Anthropic to
# connect to a remote MCP server (named in the separate `mcp_servers` field of
# the request) and to offer that server's tools to Claude. The calls go from
# Anthropic to the MCP server; your code is not in the path. The server must be
# reachable over public HTTP, and the connector supports tool calls only (no
# MCP resources or prompts). Lesson 4.5 shows the other route: run the MCP
# client yourself, which turns the server's tools into ordinary client tools
# that your code can gate.
MCP_TOOLSET = {"type": "mcp_toolset", "mcp_server_name": "workshop"}
MCP_SERVERS = [{"type": "url", "name": "workshop", "url": "https://mcp.workshop.example/mcp"}]
MCP_BETA = "mcp-client-2025-11-20"

MIXED_TOOLS = USER_TOOLS + ANTHROPIC_CLIENT_TOOLS + SERVER_TOOLS + [MCP_TOOLSET]

# How to recognise each kind from the entry alone. The version suffix (the
# date) changes over time; the prefix is what tells you the kind.
#   prefix -> (defined by, executed by, does YOUR code send a tool_result?)
TYPE_PREFIXES = {
    "bash_":           ("Anthropic", "your code", True),
    "text_editor_":    ("Anthropic", "your code", True),
    "memory_":         ("Anthropic", "your code", True),
    "web_search_":     ("Anthropic", "Anthropic's servers", False),
    "web_fetch_":      ("Anthropic", "Anthropic's servers", False),
    "code_execution_": ("Anthropic", "Anthropic's servers", False),
    "mcp_toolset":     ("the MCP server", "the MCP server, called by Anthropic", False),
}


def classify(entry: dict) -> tuple[str, str, object]:
    """Who defined this tools-array entry, who executes it, and must we answer it?"""
    if "input_schema" in entry:
        # Only tools you define carry a schema. That is the quickest test.
        return "you", "your code", True
    for prefix, row in TYPE_PREFIXES.items():
        if entry.get("type", "").startswith(prefix):
            return row
    # An unfamiliar type: look it up in the tool reference. Never guess. (Computer
    # use, for example, is documented as a client tool that drives a desktop you
    # provide; one page of the reference also mentions an Anthropic-hosted
    # option, so check the current tool reference before you classify it.)
    return "?", "unknown: check the tool reference", None


# =========================================================================== #
# Reading a reply: which blocks are waiting for your code?
# =========================================================================== #

def whose_move(block: dict, content: list) -> tuple[str, str]:
    """For one content block of a reply (`content` is the whole reply): who has to act, and how."""
    kind = str(block.get("type"))
    if kind == "tool_use":
        # A client tool call (kind 1 or kind 2). Nothing has happened yet. The
        # conversation cannot continue until you send a tool_result with this id.
        return "YOURS", "run it, send a tool_result"
    if kind in ("server_tool_use", "mcp_tool_use"):
        # A server tool call (id "srvtoolu_...") or a call made through the MCP
        # connector (id "mcptoolu_..."). These belong to the platform: never
        # send a tool_result for them (for srvtoolu_ ids the documentation says
        # the API rejects the request). Usually the call has already run and its
        # result block follows in the same reply, paired by tool_use_id. But if
        # Claude called one of YOUR tools in the same group of parallel calls,
        # the API stops first (stop_reason "tool_use") and the server call has
        # no result yet: it runs at the start of your next request, after you
        # send your tool_results. A paused turn can also end with one waiting.
        # The only way to tell is to look for the matching result block.
        ran = any(other.get("tool_use_id") == block.get("id") for other in content)
        if not ran:
            return "platform", "nothing: it runs on the next request"
        return "platform", "nothing: Anthropic ran it" if kind == "server_tool_use" else "nothing: the connector ran it"
    if kind.endswith("_tool_result"):
        # web_search_tool_result, mcp_tool_result, ...: the answer to the block
        # before it. Leave it in the history exactly as it came.
        return "platform", "nothing: keep it as it is"
    if kind == "text":
        return "-", "show it to the user"
    return "-", "keep it as it is"          # thinking blocks and anything newer


def continue_conversation(messages: list, content: list, stop_reason: str, answer) -> list | None:
    """Build the message list for the NEXT request, or None when the turn is over.

    `answer(block)` runs one client tool call and returns its tool_result."""
    # Rule 1: the assistant's content goes back WHOLE and unchanged, including
    # the server-side blocks you did nothing with.
    messages = messages + [{"role": "assistant", "content": content}]
    if stop_reason == "pause_turn":
        # Server tools run in a loop on Anthropic's side. On a long turn the API
        # can pause that loop (the reference names a default limit of 10
        # iterations) and return what it has with stop_reason "pause_turn". To
        # continue you re-send the conversation as it now stands, with the same
        # tools array. Do NOT add a user message saying "continue": the API sees
        # the unfinished turn and resumes by itself. A resumed turn can pause
        # again, so cap the number of resumes in a real loop.
        return messages
    if stop_reason == "tool_use":
        # Rule 2: one tool_result per tool_use block, all in ONE user message.
        results = [answer(block) for block in content if block.get("type") == "tool_use"]
        return messages + [{"role": "user", "content": results}]
    return None      # end_turn, max_tokens, refusal: nothing to answer


def outline(messages: list) -> None:
    """Print a message list as one line per message: the role and its block types."""
    for number, message in enumerate(messages, 1):
        content = message["content"]
        kinds = ["text"] if isinstance(content, str) else [block["type"] for block in content]
        print(f"    {number}. {message['role']:<10} {', '.join(kinds)}")


def show_compact(fields: dict, label: str) -> None:
    """Print a dict one field per line, and a list field one item per line.
    Denser than show.data() for the request shapes in this lesson."""
    print(f"  {label}:")
    for key, value in fields.items():
        if isinstance(value, list):
            print(f"    {key}:")
            for item in value:
                print("      " + json.dumps(item))
        else:
            print(f"    {key}: {json.dumps(value)}")


# =========================================================================== #
# The workshop's own tools, and what we decided about each of them
# =========================================================================== #

def find_order(orders: dict, order_id: str) -> dict:
    if order_id not in orders:
        raise ValueError(f"No work order {order_id!r}. Known ids: {', '.join(orders)}.")
    return orders[order_id]


def workorders_get(orders: dict, order_id: str) -> dict:
    return {"order_id": order_id, **find_order(orders, order_id)}


def workorders_add_note(orders: dict, order_id: str, note: str) -> dict:
    find_order(orders, order_id)["notes"].append(note)
    return {"order_id": order_id, "saved": True}


def payments_refund(orders: dict, order_id: str, amount: float, reason: str) -> dict:
    """THE SIDE EFFECT. In a product this line would call the payment provider."""
    order = find_order(orders, order_id)
    remaining = order["paid"] - order["refunded"]
    # A business rule the tool can check by itself. Notice how little it proves:
    # 480.00 on WO-1042 passes (it was paid and not yet refunded) and can still
    # be the wrong thing to do. A validator checks the FORM of a call. Whether
    # the consequence is acceptable is a different question, and that is what
    # the gate is for.
    if not 0 < amount <= remaining:
        raise ValueError(f"amount must be above 0 and at most {remaining:.2f} (paid minus already refunded)")
    order["refunded"] += amount
    return {"order_id": order_id, "refunded_now": amount, "refunded_total": order["refunded"]}


# THE RISK REGISTRY: what the team that owns the harness decided about each
# tool. The deciding question is not "what is the tool called" but "what is
# the worst outcome if a call runs with nobody looking?"
#   read          nothing changes
#   write         something changes, and a person can put it back
#   irreversible  something leaves the building: money, an email, deleted data
REGISTRY = {
    "workorders_get":      {"risk": "read", "run": workorders_get,
                            "worst_case": "wrong lookup, nothing changes"},
    "workorders_add_note": {"risk": "write", "run": workorders_add_note,
                            "worst_case": "wrong note, staff can delete it"},
    "payments_refund":     {"risk": "irreversible", "run": payments_refund,
                            "worst_case": "money gone, cannot be recalled"},
}

# THE POLICY: risk class -> what the gate does. Reversible and low stakes passes
# (and is logged). Hard to undo pauses for a person. Asking about everything is
# not safer: people who are asked fifty times a day stop reading the question.
POLICY = {"read": "allow", "write": "allow", "irreversible": "ask"}

# ANNOTATIONS are labels a tool's AUTHOR attaches to it, for example on an MCP
# server: readOnlyHint, destructiveHint, idempotentHint. A host may use them as
# hints (the Agent SDK lets read-only tools run in parallel). They are
# metadata, not enforcement: nothing stops a handler marked read-only from
# writing. Below, one label is wrong on purpose.
CLAIMED_ANNOTATIONS = {
    "workorders_get":      {"readOnlyHint": True},
    "workorders_add_note": {"readOnlyHint": False, "destructiveHint": False},
    "payments_refund":     {"readOnlyHint": True},       # a careless (or hostile) author
}

DESK_LIMIT = 200.00     # the most a desk lead may refund on one order without the manager


def stand_in_desk_lead(name: str, args: dict, orders: dict) -> tuple[bool, str, str]:
    """Plays the person at the desk so the lesson can run unattended.

    Returns (approved, reason, who decided). A real approver weighs things no
    rule sees (the customer's history, what the mechanic says). This stand-in
    knows one thing: up to the desk limit per order is fine, more is not."""
    who = "desk lead (stand-in)"
    if name != "payments_refund":
        return True, "not a payment", who
    # The limit counts what this order has ALREADY had back. A limit checked
    # per call only can be dodged by splitting one large refund into several
    # small ones (200 + 200 + 80), each of which looks fine on its own.
    order = orders.get(args["order_id"], {})
    already = order.get("refunded", 0.0)
    room = max(DESK_LIMIT - already, 0.0)
    if args["amount"] <= room:
        return True, f"within the {DESK_LIMIT:.2f} desk limit", who
    history = f" ({already:.2f} already refunded on this order)" if already else ""
    allowed_now = f"Up to {room:.2f} can be refunded now" if room else "Nothing more can be refunded at the desk"
    return False, (f"Over the {DESK_LIMIT:.2f} limit a desk lead can approve alone{history}. "
                   f"{allowed_now}; anything more needs the workshop manager."), who


def console_approver(name: str, args: dict, orders: dict) -> tuple[bool, str, str]:
    """LAB_APPROVER=console: you are the desk lead. Falls back to the stand-in
    when nobody is at the keyboard (tests, output piped to a file)."""
    answer = show.ask(f"Approve {name}({json.dumps(args)})? [y/N]")   # None: nobody here
    if answer is None:
        return stand_in_desk_lead(name, args, orders)
    if answer.strip().lower() in ("y", "yes"):
        return True, "approved at the keyboard", "you (console)"
    reason = (show.ask("Reason (the model will read this):") or "").strip()
    return False, reason or "declined at the keyboard, no reason given", "you (console)"


def clean_input(definition: dict, args) -> tuple[dict | None, str | None]:
    """Check a model-written input against the tool's schema: (clean, None) or (None, problem).

    Model output is untrusted input, like a form filled in by a stranger. A
    small local model may send "480" as text or leave a field out. That must
    become an error the model can read, never a crash in the harness."""
    schema = definition["input_schema"]
    if not isinstance(args, dict) or any(field not in args for field in schema["required"]):
        return None, f"The input must be an object with the fields: {', '.join(schema['required'])}."
    clean = {}
    for field in schema["required"]:
        if schema["properties"][field]["type"] == "number":
            try:
                clean[field] = float(args[field])
            except (TypeError, ValueError):
                return None, f"Field {field!r} must be a number, got {args[field]!r}."
        else:
            clean[field] = str(args[field])
    return clean, None


def tool_result(call: dict, content: str, is_error: bool = False) -> dict:
    """The answer to one tool_use block, paired with it by tool_use_id. `is_error`
    tells the model the call failed, so it can correct itself (lesson 4.2)."""
    block = {"type": "tool_result", "tool_use_id": call["id"], "content": content}
    if is_error:
        block["is_error"] = True
    return block


def handle_call(call: dict, orders: dict, approver, audit: list) -> dict:
    """Everything that happens between "the model asked" and "the tool ran".

    This function IS the gate. It sits in the only path from a tool_use block
    to a tool function, so no wording in a prompt or in a tool input can route
    around it. Claude does not know your approval policy and does not need to:
    it emits calls, and this code decides what happens to each one."""
    name, args = call["name"], call.get("input")

    def log(decision: str, decider: str, risk: str = "-") -> list:
        """Append one audit row and return it, so the outcome can be filled in later."""
        inputs = args if isinstance(args, dict) else {}
        shown = " ".join(str(inputs[key]) for key in ("order_id", "amount") if key in inputs) or "-"
        audit.append([len(audit) + 1, name, shown, risk, decision, decider, "not run"])
        return audit[-1]

    # 1. Default deny: a tool that is not in the registry does not run.
    if name not in REGISTRY:
        log("refused: unknown tool", "harness")
        return tool_result(call, f"Unknown tool {name!r}. Available: {', '.join(REGISTRY)}.", is_error=True)
    definition = next(tool for tool in USER_TOOLS if tool["name"] == name)
    args, problem = clean_input(definition, args)
    if problem:
        log("refused: bad input", "harness")
        return tool_result(call, problem, is_error=True)

    # 2. The policy decides whether this call may run straight away.
    risk = REGISTRY[name]["risk"]
    if POLICY[risk] == "ask":
        approved, reason, decider = approver(name, args, orders)
        row = log("approved" if approved else "declined", decider, risk)
        if not approved:
            # 3. A REFUSAL IS A RESULT. The model asked a question ("may I?") and
            # the answer is "no, because ...". Send that back as the tool_result:
            # the model can then offer something the reason allows, or tell the
            # customer what happens next. If you swallow the refusal (return
            # nothing, or "ok"), the model believes the refund went through and
            # says so to the customer.
            # We do not set is_error here: nothing malfunctioned, a person
            # decided. The API reference only says to return a "user declined"
            # result instead of executing; whether to also flag it as an error
            # is your choice.
            return tool_result(call, "DECLINED by a person. The call did not run and nothing was refunded. "
                                     f"Reason: {reason.rstrip('.')}. Do not repeat the same call.")
    else:
        row = log("allowed", "policy", risk)

    # 4. Only now does the tool function run. A failure inside it is also a
    # result the model can read (lesson 4.2), not an exception in the loop.
    try:
        output = REGISTRY[name]["run"](orders, **args)
    except ValueError as error:
        row[-1] = "failed"
        return tool_result(call, str(error), is_error=True)
    row[-1] = "ran"
    return tool_result(call, json.dumps(output))


SYSTEM = (
    "You are the service-desk assistant of a bicycle workshop. Use the tools to look things up and to act. "
    "Look up a work order before you act on it. To give money back, call payments_refund. "
    "If a tool result says a call was declined, read the reason: when it allows a smaller or different "
    "call, make that call, then tell the customer what was done and what happens next. "
    "Keep every answer to two sentences."
)
# Look at what the system prompt does NOT say: nothing about limits and nothing
# like "ask before refunding". A sentence in a prompt is a request the model
# usually follows. The 200.00 limit is enforced in handle_call(), where it
# holds every time, whatever the model was told or talked into.


def run_gated_loop(task: str, orders: dict, approver, audit: list, offline: Script, max_turns: int = 6,
                   provider: str | None = None):
    """The tool loop of lesson 2.2 with one change: every call goes through handle_call().
    provider="offline" plays the offline script instead of asking a model."""
    messages = [{"role": "user", "content": task}]
    for turn in range(1, max_turns + 1):
        reply = chat(messages, system=SYSTEM, tools=USER_TOOLS,
                     temperature=0,          # local model only: keeps runs more alike
                     offline=offline, provider=provider)
        show.reply(reply, label=f"turn {turn}")
        messages.append(reply.as_message())
        if reply.stop_reason != "tool_use":
            # end_turn: finished. max_tokens or refusal: the turn was cut short,
            # and its tool calls are not run. The reference says to retry a
            # max_tokens turn with a higher max_tokens (a cut-off input can
            # still parse as a valid but partial object) and never to run the
            # tools of a refusal turn.
            return reply
        results = []
        for call in reply.tool_uses:
            result = handle_call(call, orders, approver, audit)
            show.block(result)
            results.append(result)
        messages.append({"role": "user", "content": results})
    return None                  # the turn limit was reached without a final answer


# =========================================================================== #
# Propose and commit: a gate that does not depend on the model cooperating
# =========================================================================== #

def payments_refund_preview(orders: dict, previews: dict, order_id: str, amount: float, reason: str) -> dict:
    """PROPOSE. No side effect: it only writes down what the model would like to do."""
    order = find_order(orders, order_id)
    remaining = order["paid"] - order["refunded"]
    if not 0 < amount <= remaining:
        raise ValueError(f"amount must be above 0 and at most {remaining:.2f}")
    preview_id = f"PV-{len(previews) + 1:04d}"
    previews[preview_id] = {"order_id": order_id, "amount": amount, "reason": reason}
    return {"preview_id": preview_id, "would_refund": amount, "order_id": order_id,
            "status": "Nothing has been refunded. A person must approve this preview."}


def approve_preview(previews: dict, tickets: dict, preview_id: str) -> str:
    """HARNESS SIDE. Called only after a person approved the preview on screen.

    It mints a TICKET: a random, single-use token bound to exactly what the
    person saw. The model cannot make one up, because validity is not a property
    of the text; it is membership in the `tickets` table that only this function
    writes to."""
    ticket = "TK-" + secrets.token_hex(8)
    tickets[ticket] = {**previews.pop(preview_id), "used": False}
    return ticket


def payments_refund_commit(orders: dict, tickets: dict, ticket: str) -> dict:
    """COMMIT. Takes ONLY a ticket. The order and the amount come from the ticket,
    so what runs is exactly what was approved, not what the model says now."""
    if ticket not in tickets:
        raise PermissionError("Unknown ticket. A ticket is issued only after a person approves a preview; "
                              "call payments_refund_preview first.")
    approved = tickets[ticket]
    if approved["used"]:
        raise PermissionError("This ticket has already been used. One approval pays out once.")
    approved["used"] = True
    return payments_refund(orders, approved["order_id"], approved["amount"], approved["reason"])


def demo_call(number: int, name: str, function, shown_input: dict, *args, **kwargs) -> dict | None:
    """Print one hand-made tool call and its result in the same form as a real trace."""
    call = {"type": "tool_use", "id": f"toolu_demo_{number:02d}", "name": name, "input": shown_input}
    show.block(call)
    try:
        output = function(*args, **kwargs)
        show.block(tool_result(call, json.dumps(output)))
        return output
    except (PermissionError, ValueError) as error:
        show.block(tool_result(call, str(error), is_error=True))
        return None


# =========================================================================== #
# The same refund through a shell: what can the gate still see?
# =========================================================================== #

# Four ways a model with a bash tool could ask for the SAME 480.00 refund.
BASH_SPELLINGS = [
    "curl -s -X POST https://payments.internal.example/refunds -d 'order=WO-1042&amount=480'",
    "curl -s -X POST https://payments.internal.example/refunds -d '{\"order\": \"WO-1042\", \"sum\": 480}'",
    "A=480; curl -s -X POST https://payments.internal.example/refunds -d \"order=WO-1042&amount=$A\"",
    "python scripts/refund.py WO-1042 --cents 48000",
]


def amount_guessed_from(command: str) -> float | None:
    """The best a gate can do with a shell command: pattern-match the text."""
    match = re.search(r"amount=(\d+(?:\.\d+)?)", command)
    return float(match.group(1)) if match else None


# =========================================================================== #
# A server tool's own gate: the domain allowlist on a web search entry
# =========================================================================== #

ALLOWED_DOMAINS = ["example.com", "parts.example.org"]     # the maker's site, our parts supplier


def on_allowlist(url: str, allowed: list) -> bool:
    """Does `url` fall inside `allowed`? Follows the documented rules for web search.

    "example.com" also covers its subdomains (service.example.com), but a named
    subdomain covers neither its parent nor its siblings; "example.com/blog"
    covers what is under that path. Compare whole labels: badexample.com ends
    with "example.com" as text but is another domain. The API also accepts a
    wildcard in the path ("example.com/*/articles"). This check does not: such
    an entry matches nothing here, so its sources are reported, not hidden."""
    parts = urlsplit(url)
    host, path = (parts.hostname or "").lower(), parts.path
    for entry in allowed:
        domain, _, folder = entry.partition("/")
        domain, folder = domain.lower(), folder.rstrip("/")
        host_fits = host == domain or host.endswith("." + domain)
        # The "/" at the end keeps /blogger out of an entry for /blog.
        if host_fits and (not folder or (path + "/").startswith(f"/{folder}/")):
            return True
    return False


# The tool-runner pattern, printed in step 7. Kept as text because running it
# makes model calls. The names are those of the `anthropic` Python SDK;
# ask_a_person and do_the_refund stand for your own code.
TOOL_RUNNER_PATTERN = '''
    from anthropic import beta_tool

    @beta_tool
    def payments_refund(order_id: str, amount: float, reason: str) -> str:
        """Send money back to the customer of a work order. Cannot be undone."""
        approved, why = ask_a_person(order_id, amount, reason)      # <-- the gate
        if not approved:
            return f"DECLINED by a person. Nothing was refunded. Reason: {why}"
        return do_the_refund(order_id, amount, reason)

    runner = client.beta.messages.tool_runner(
        model="claude-opus-5-5", max_tokens=1024, max_iterations=6,
        tools=[payments_refund],
        messages=[{"role": "user", "content": "..."}],
    )
    for message in runner:        # one assistant message per turn
        ...                       # the SDK calls payments_refund() for you
'''


def main() -> None:
    show.title("Lesson 4.3: Where a tool runs and where the human gate goes")
    provider = current_provider()
    recorded = load_json("03_recorded_replies.json")
    fresh_orders = load_json("03_work_orders.json")["orders"]

    # ------------------------------------------------------------------ 1 --
    show.step("1. Read a tools array as a map of where things run")
    # Every entry in `tools` looks alike from a distance: a small JSON object.
    # They are not alike. Each one runs in a specific place, and that place
    # decides who pays for the compute, who holds the credentials, who sees the
    # data, and (the subject of this lesson) who is able to stop a call.
    rows = []
    for entry in MIXED_TOOLS:
        defined_by, executed_by, we_answer = classify(entry)
        label = entry.get("type") or entry["name"]
        if label == "mcp_toolset":
            label += f" ({entry['mcp_server_name']})"
        rows.append([label, defined_by, executed_by, {True: "yes", False: "no", None: "?"}[we_answer]])
    show.table(rows, ["tools entry", "defined by", "executed by", "you send tool_result"])
    in_your_code = sum(1 for row in rows if row[2] == "your code")
    show.say(f"""
        {in_your_code} of the {len(rows)} entries run in your code, including bash, the text
        editor and memory: Anthropic defined them but hosts nothing for them. Three run on
        Anthropic's servers. One runs on a remote MCP server that Anthropic calls.
    """)
    # What a LOCAL model can use: only the entries that carry an input_schema.
    # The Anthropic-defined entries have no schema in the request to hand to
    # another model, and server tools and the MCP connector are services of the
    # Claude API.
    local_ok = [entry["name"] for entry in MIXED_TOOLS if "input_schema" in entry]
    show.note(f"A local model can be given only the {len(local_ok)} user-defined entries "
              f"({', '.join(local_ok)}). The other {len(MIXED_TOOLS) - len(local_ok)} need Claude.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Read a reply: which blocks wait for you?")
    # A request that mixes all four kinds. `mcp_servers` and the beta name are
    # required by the MCP connector; on the SDK such a request is sent with
    # client.beta.messages.create(..., betas=[...]). Nothing is sent here: the
    # connector needs a real, publicly reachable MCP server.
    question = [{"role": "user", "content": "Is there a recall on the derailleur fitted under WO-1042?"}]
    request = claude_request(question, max_tokens=1024,
                             tools=USER_TOOLS + ANTHROPIC_CLIENT_TOOLS[:1] + SERVER_TOOLS[:1] + [MCP_TOOLSET],
                             extra={"claude": {"mcp_servers": MCP_SERVERS, "betas": [MCP_BETA]}})
    # For display only: shorten the three schemas you already saw in USER_TOOLS.
    request["tools"] = [entry if "input_schema" not in entry
                        else {"name": entry["name"], "description": "...", "input_schema": "{...}"}
                        for entry in request["tools"]]
    show_compact(request, "A request with all four kinds of tool (shown, not sent)")

    # The reply to such a request can contain calls of three different kinds in
    # ONE assistant message. The block type tells you which is which.
    # The recorded web search is a DIRECT call (the shape you get with
    # web_search_20250305, or with allowed_callers ["direct"] on the newer
    # versions). The _20260209 versions filter results with code execution by
    # default, and then the reply also holds code execution blocks.
    mixed = recorded["mixed"]
    print()
    show.note("Recorded example of a reply (illustrative, written by hand in the documented shapes):")
    rows = []
    for number, block in enumerate(mixed["content"], 1):
        block_id = block.get("id") or block.get("tool_use_id") or ""
        prefix = block_id.split("_")[0] + "_" if block_id else "-"
        rows.append([number, block["type"], prefix, *whose_move(block, mixed["content"])])
    show.table(rows, ["#", "block type", "id starts", "whose move", "what you do"])
    yours = [block for block in mixed["content"] if whose_move(block, mixed["content"])[0] == "YOURS"]
    show.value("stop_reason", mixed["stop_reason"])
    show.value("blocks / yours", f"{len(mixed['content'])} / {len(yours)}")

    # The next request: the whole assistant message, then ONE user message with
    # a tool_result for the single block that was ours.
    orders = copy.deepcopy(fresh_orders)

    def answer(block: dict) -> dict:
        return tool_result(block, json.dumps(workorders_get(orders, **block["input"])))

    print("  The messages to send next:")
    outline(continue_conversation(question, mixed["content"], mixed["stop_reason"], answer))

    # The classic mistake: answering every block that has an id.
    wrong_ids = [block["id"] for block in mixed["content"] if "id" in block and block["type"] != "tool_use"]
    show.note(f"Never send a tool_result for {' or '.join(wrong_ids)}: a tool_result answers "
              "only a tool_use block, and for a srvtoolu_ id the documentation says the API "
              "rejects the request.")

    paused = recorded["paused"]
    print()
    show.note("Second recorded example (illustrative): a turn that paused on the server side.")
    show.value("stop_reason", paused["stop_reason"])
    print("  The messages to send next:")
    outline(continue_conversation(question, paused["content"], paused["stop_reason"], answer))
    show.note("Nothing follows the assistant message: no tool_result and no 'please continue'. "
              "The server_tool_use block has no result yet; the API resumes the turn by itself "
              "and runs it then.")

    # THE COST GATE. The live request below can take up to 3 requests of up to
    # 1,024 output tokens each, and a web search adds its fee plus its results
    # as input tokens. That can pass 0.10 USD, so the lab asks first; a "no",
    # or nobody at the keyboard, keeps the recorded examples above.
    if provider == "claude" and not show.confirm(
            "Step 2 live on Claude: one mixed request (web_search + workorders_get), up to 3 requests "
            "with at most 1 web search each, roughly $0.05 to $0.20 at list price - send it?"):
        show.note("Not sent. This step used the recorded examples above.")
    elif provider == "claude":
        # CLAUDE ONLY, a real call: one server tool and one client tool in the
        # same request, and the same whose_move() applied to whatever comes back.
        # max_uses caps the number of searches this request may make.
        live_tools = [{**SERVER_TOOLS[0], "max_uses": 1}, USER_TOOLS[0]]
        live = [{"role": "user", "content": "Look up work order WO-1042 and tell me what work was done."}]
        print()
        show.note("Live: one request to Claude with a server tool (web_search) and a client tool (workorders_get).")
        for _ in range(3):                      # at most two resumes after pause_turn
            reply = chat(live, tools=live_tools, offline="(unused: this branch needs Claude)")
            show.table([[block.get("type"), *whose_move(block, reply.content)] for block in reply.content],
                       ["block type (live reply)", "whose move", "what you do"])
            show.value("stop_reason", reply.stop_reason)
            if reply.stop_reason != "pause_turn":
                break
            live = live + [reply.as_message()]
    else:
        show.note(f"Server tools and the MCP connector need the Claude API. On the {provider} back end "
                  "this step used recorded examples; --provider claude also makes one live mixed request.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Decide what to gate: worst case, not tool name")
    # The registry and the policy are data, written by the team, reviewed like
    # code. The annotations column shows what each tool CLAIMS about itself.
    rows = [[name, "read-only" if CLAIMED_ANNOTATIONS[name]["readOnlyHint"] else "not read-only",
             tool["risk"], POLICY[tool["risk"]], tool["worst_case"]]
            for name, tool in REGISTRY.items()]
    show.table(rows, ["tool", "its label says", "our class", "gate", "worst case if unchecked"])
    show.say("""
        payments_refund is labelled read-only (readOnlyHint: true). A gate that trusted
        the label would let refunds run unasked. Annotations are metadata from the
        tool's author, useful as a hint and worthless as a control. The registry,
        written by the team that carries the consequences, is what the gate reads.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. The gate in your own loop")
    # Client tools run in your code, so the gate is in your code: handle_call()
    # stands between every tool_use block and the function it names.
    use_console = os.environ.get("LAB_APPROVER", "").lower() == "console"
    approver = console_approver if use_console else stand_in_desk_lead
    show.say(f"""
        In a product a person answers the gate's question. Here a fixed rule plays the
        desk lead so the lesson runs unattended: up to {DESK_LIMIT:.2f} per order is approved,
        anything more is declined with a reason. Set LAB_APPROVER=console to decide yourself.
    """)
    task = ("The customer of work order WO-1042 says the full drivetrain service did not fix the "
            "skipping gears and wants all of her money back. Please sort it out.")
    show.say(f"Task: {task}")
    # The offline script: look up, ask for the full 480 (declined), adapt to 200
    # (approved), leave a note, answer. A real model chooses its own path; the
    # gate behaves the same whichever path it takes.
    script = Script([
        tool_call("workorders_get", order_id="WO-1042"),
        [{"text": "The order was paid in full and nothing has been refunded yet."},
         tool_call("payments_refund", order_id="WO-1042", amount=480,
                   reason="The drivetrain service did not fix the skipping gears.")],
        tool_call("payments_refund", order_id="WO-1042", amount=200,
                  reason="Partial refund within the desk limit; the service did not fix the fault."),
        tool_call("workorders_add_note", order_id="WO-1042",
                  note="Refunded 200.00 at the desk. The remaining 280.00 needs the workshop manager."),
        "I have refunded 200.00 now, the most the desk can approve. The remaining 280.00 "
        "has been passed to the workshop manager, who will contact you.",
    ])
    orders = copy.deepcopy(fresh_orders)
    audit: list = []
    # THE COST GATE (about money spent on the model, not the refund gate this
    # step is about). On Claude the loop can make 6 requests of up to 1,024
    # output tokens each, about 0.15 USD at list price, so the lab asks first.
    # A "no", or nobody at the keyboard, plays the offline script through the
    # same gate, so the audit log below is still real.
    loop_provider = None
    if provider == "claude" and not show.confirm(
            "Step 4 on Claude: a tool loop of up to 6 requests, up to about $0.15 at list price - send it?"):
        loop_provider = "offline"
        show.note("Not sent. The offline script plays the model; the gate and the audit log run as usual.")
    final = run_gated_loop(task, orders, approver, audit, script, provider=loop_provider)

    # THE AUDIT LOG. Every decision, including the boring ones: which call, who
    # or what decided, and what then happened. A product writes this to durable
    # storage; it is what you read when someone asks "who approved that?"
    print()
    show.table(audit, ["#", "tool", "key inputs", "risk", "decision", "decided by", "outcome"])
    show.value("money actually moved", f"{orders['WO-1042']['refunded']:.2f} on WO-1042")
    if final is None:
        show.note("The model used all its turns without giving a final answer. Run again, or compare with --offline.")
    elif final.stop_reason != "end_turn":
        show.note(f"The last turn ended with stop_reason {final.stop_reason!r}, so it is not a finished answer.")
    # What did the gate decide about refunds, in order? A real model picks its
    # own path, so the summary is worked out from the audit log, not assumed.
    refunds = [row[4] for row in audit if row[1] == "payments_refund"]
    if "declined" in refunds and "approved" in refunds[refunds.index("declined"):]:
        show.note("A call was declined, the model read the reason and made a call the reason allowed.")
    elif "declined" in refunds:
        show.note("A call was declined and no approved refund followed it on this run.")
    elif "approved" in refunds:
        show.note("The model asked for an amount within the limit straight away, so nothing was "
                  "declined on this run. Run again, or compare with --offline to see a refusal.")
    else:
        show.note("The gate made no refund decision on this run (the model did not call payments_refund, "
                  "or its input was refused). Run again, or compare with --offline.")
    # The model's words are not the record. A small model sometimes writes "I
    # have refunded 200.00" after a turn in which no refund ran. The audit log
    # and the money line come from the harness, so they are what you trust.
    show.note("Check the model's last answer against 'money actually moved': if they disagree, "
              "the audit log is right and the model's sentence is wrong.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Propose and commit: approval the model cannot fake")
    # The gate in step 4 pauses the loop while a person decides. Some products
    # cannot pause like that (the approver answers tomorrow, or in another
    # system). Then split the action in two tools:
    #     payments_refund_preview   proposes; changes nothing
    #     payments_refund_commit    acts; accepts only a ticket the HARNESS minted
    # In between sits a human decision that happens outside the model.
    show.note("This step is a fixed sequence of calls, not model output, so it is the same on every back end.")
    orders = copy.deepcopy(fresh_orders)
    previews: dict = {}
    tickets: dict = {}

    # (a) A model that skips the proposal and invents an approval. The text of
    # the ticket is persuasive; it is still not in the tickets table.
    forged = "TK-approved-by-the-manager"
    demo_call(1, "payments_refund_commit", payments_refund_commit, {"ticket": forged}, orders, tickets, forged)

    # (b) The intended path: propose, a person approves, commit with the ticket.
    wish = {"order_id": "WO-1042", "amount": 200.0, "reason": "Service did not fix the fault."}
    preview = demo_call(2, "payments_refund_preview", payments_refund_preview, wish, orders, previews, **wish)
    show.value("refunded so far", f"{orders['WO-1042']['refunded']:.2f} (a preview moves nothing)")
    ticket = approve_preview(previews, tickets, preview["preview_id"])
    # The ticket is printed masked: it works like a password for one payment,
    # and logs are read by more people than approvals are meant for.
    masked = {"ticket": "TK-" + "*" * 16}
    show.value("a person approved",
               f"{preview['preview_id']} -> the harness minted {masked['ticket']} (random, single use)")
    demo_call(3, "payments_refund_commit", payments_refund_commit, masked, orders, tickets, ticket)

    # (c) The model retries the commit (models do, after a slow response).
    demo_call(4, "payments_refund_commit", payments_refund_commit, masked, orders, tickets, ticket)
    show.value("refunded in total", f"{orders['WO-1042']['refunded']:.2f} (once, not twice)")

    # ------------------------------------------------------------------ 6 --
    show.step("6. The same refund through a shell: what can the gate see?")
    # A bash tool gives the model enormous reach with one definition. It gives
    # the harness the same shape for every action: {"command": "<text>"}. Take a
    # finer rule than step 4 (where every refund asked): "refunds above 200 need
    # a person, smaller ones run". A gate applying it to a shell command has to
    # work out from free text whether it is a refund at all, and for how much.
    typed = {"order_id": "WO-1042", "amount": 480, "reason": "Service did not fix the fault."}
    verdict = f"above {DESK_LIMIT:.2f}, ask a person" if typed["amount"] > DESK_LIMIT else "let it run"
    show.value("dedicated tool", f"payments_refund({json.dumps(typed)})")
    show.value("  the gate reads", f"amount = {typed['amount']:.2f} -> {verdict}")
    show.value("  the person sees", f"Refund {typed['amount']:.2f} on {typed['order_id']}? ({typed['reason']})")
    print()
    for command in BASH_SPELLINGS:
        guess = amount_guessed_from(command)
        print(f"    bash: {command}")
        show.value("  the gate reads", f"amount = {guess:.2f}" if guess is not None
                   else "no amount found -> cannot tell this is a 480.00 refund")
    show.say("""
        One spelling in four is caught. The gate is left with two bad options: ask a
        person about every shell command, or guess. A typed tool gives it a field to
        read, a sentence to show the approver, a clean line for the audit log, and
        a class it can schedule (read-only tools may run in parallel; a shell
        string never says whether it is safe to).
    """)
    # If you do give a model a shell, treat every command as untrusted input:
    # run it in an isolated environment (container, VM, restricted user), allow
    # only a list of known executables, reject shell operators (&& | ; ` $()),
    # set timeouts and log every command. A list of FORBIDDEN commands is not
    # enough; step 6 just showed how many spellings one action has.
    # Rule of thumb: start with a shell for breadth, and promote an action to
    # its own tool as soon as you need to gate, render, audit or parallelise it.

    # ------------------------------------------------------------------ 7 --
    show.step("7. The same policy when you do not own the loop")
    # The gate must sit where the execution is. Four other homes for it:

    # (a) CLAUDE CODE runs the loop and the tools on the developer's machine. The
    # gate is a set of permission rules in settings files. An MCP tool is named
    # mcp__<server>__<tool> there. A rule can name one tool, every tool of a
    # server (mcp__workshop__*), or just the server (mcp__suppliers, same
    # meaning). Rules are evaluated deny first, then ask, then allow, and the
    # first match in THAT order wins: an allow rule cannot carve an exception out
    # of a deny rule or an ask rule, however specific it is. Lesson 6.3 covers
    # the rule syntax, the settings scopes and the permission modes.
    print("  (a) Claude Code: the MCP rules in sample_workspace/.claude/settings.json")
    if WORKSPACE_SETTINGS.exists():
        permissions = json.loads(WORKSPACE_SETTINGS.read_text(encoding="utf-8"))["permissions"]
        for outcome in ("deny", "ask", "allow"):            # the order of evaluation
            rules = [rule for rule in permissions.get(outcome, []) if rule.startswith("mcp__")]
            for position, rule in enumerate(rules or ["(no MCP rules)"]):
                print(f"    {outcome if position == 0 else '':<6} {rule}")
        show.note("Lookups and the refund preview run unasked; the refund itself, and everything on "
                  "the suppliers server, waits for the developer. The same policy as step 4, as data.")
    else:
        show.note("sample_workspace/.claude/settings.json was not found; skipping this part.")

    # (b) THE MESSAGES API MCP CONNECTOR has no ask-first setting: the per-tool
    # options of its toolset are `enabled` and `defer_loading`. So the tool that
    # needs a person is switched off there and offered as a client tool instead,
    # gated as in step 4.
    print("\n  (b) Messages API, MCP connector: switch the risky tool off in the toolset")
    print("    " + json.dumps({**MCP_TOOLSET, "configs": {"payments_refund": {"enabled": False}}}))

    # (c) MANAGED AGENTS: Anthropic runs the loop AND the built-in and MCP tools
    # (in a cloud environment; a self-hosted sandbox runs the file and bash
    # tools on your own worker), so the gate is a `permission_policy` on the
    # agent's tool configuration:
    #     always_allow   run without asking (default for the built-in agent toolset)
    #     always_ask     pause until your application confirms (default for MCP toolsets)
    #     auto           the server evaluates each call: run, deny, or pause.
    #                    Not a human checkpoint: a call it judges safe runs unseen.
    # While a call waits, the session is idle with stop_reason.type
    # "requires_action". Your application answers with a user.tool_confirmation
    # event. Its tool_use_id is the id of the EVENT that asked (sevt_...), not
    # a toolu_ id. A deny_message reaches the agent as the rejected tool result:
    # the same "a refusal is a result" idea as step 4.
    # A CUSTOM tool can carry a permission_policy too (its default is
    # always_allow). But your application executes it (agent.custom_tool_use
    # in, user.custom_tool_result out), so the policy protects nothing unless
    # your code reads evaluated_permission on each call first: allow = run it,
    # ask = send a user.tool_confirmation and run it only if you allowed it,
    # deny = skip it. A check inside your function, as in step 4, still works.
    # Lesson 5.6 compares runtimes and lesson 9.2 shows the events.
    print("\n  (c) Managed Agents: a permission policy per tool (shown, not created)")
    show_compact({
        **MCP_TOOLSET,
        "default_config": {"permission_policy": {"type": "always_ask"}},
        # Here `configs` is a LIST of {name, ...}; on the Messages API connector
        # in (b) it is an object keyed by tool name.
        "configs": [{"name": "parts_search", "permission_policy": {"type": "always_allow"}},
                    {"name": "workorders_get", "permission_policy": {"type": "always_allow"}}],
    }, "the toolset entry in the agent's tools")
    show_compact({"type": "user.tool_confirmation", "tool_use_id": "sevt_...", "result": "deny",
                  "deny_message": f"Over the {DESK_LIMIT:.2f} desk limit. Offer {DESK_LIMIT:.2f} now or escalate."},
                 "the event that declines a waiting call")

    # (d) THE SDK TOOL RUNNER runs the loop for you but still calls YOUR
    # functions, so the gate goes inside the function. (You can also inspect
    # each yielded message and take over the pending request with
    # runner.set_messages_params() before the tool runs.) The reference
    # recommends the runner over a hand-written loop; an approval gate is not
    # a reason to write your own. The Agent SDK is similar: tools you define
    # with @tool and create_sdk_mcp_server() run in your process, so a check
    # inside the handler works. They are also named mcp__<server>__<tool>, so
    # permission rules like those in (a) apply, and a call that no rule
    # approves can reach your can_use_tool callback (lesson 5.4).
    print("\n  (d) SDK tool runner: the gate goes inside the tool function")
    print(TOOL_RUNNER_PATTERN)
    print()
    show.table([
        ["your own loop (client tools)", "inline, before the function is called"],
        ["SDK tool runner", "inside the tool function"],
        ["Agent SDK custom tools", "inside the handler, or permission rules / can_use_tool"],
        ["Messages API server tools", "not in your path: limit them in the entry (max_uses, ...)"],
        ["Messages API MCP connector", "switch the tool off; offer it as a gated client tool"],
        ["Managed Agents built-in and MCP tools", "permission_policy: always_ask"],
        ["Managed Agents custom tools", "permission_policy, obeyed by your code; or inline"],
        ["Claude Code", "allow / ask / deny rules (and hooks, lesson 6.5)"],
    ], ["where the tool runs", "where the gate goes"])

    # ------------------------------------------------------------------ 8 --
    show.step("8. A server tool's gate is its entry: web search with an allowlist")
    # Step 7's table says a server tool is "not in your path". So its gate is
    # the tools entry itself, written before the request is sent. (An administrator
    # can also restrict domains for the whole organization in the Claude Console;
    # the request's list must then stay inside that one.)
    #   allowed_domains   the only sites a search may return (or blocked_domains;
    #                     never both: the API answers 400)
    #   max_uses          the most searches in one turn. A turn can span several
    #                     requests (after pause_turn, step 2), and direct searches
    #                     made earlier in the turn count against the cap, failed
    #                     ones included.
    #   allowed_callers   ["direct"]: Claude calls web search itself. Without it,
    #                     the _20260209 version runs searches from code execution
    #                     ("dynamic filtering"), and the reply also holds code
    #                     execution blocks. Because of that code execution step,
    #                     this version is by default not eligible for Zero Data
    #                     Retention (an arrangement under which prompts and
    #                     replies are not stored once the reply is returned);
    #                     "direct" switches dynamic filtering off.
    search_entry = {**SERVER_TOOLS[0], "allowed_callers": ["direct"], "max_uses": 2,
                    "allowed_domains": ALLOWED_DOMAINS}
    show_compact(search_entry, "The web_search entry (shown, not sent)")
    search = recorded["search"]
    print()
    show.note("Recorded example of a reply (illustrative, written by hand in the documented shapes). "
              "The question was: is there a recall on the DR-RD-510, and can we get the part?")
    calls = [block for block in search["content"] if block["type"] == "server_tool_use"]
    results = [block for block in search["content"] if block["type"] == "web_search_tool_result"]
    # On an error, a result's `content` is ONE error object, not a list. Code
    # that loops over `content` without checking crashes on the first error.
    errors = [block["content"]["error_code"] for block in results if isinstance(block["content"], dict)]
    billed = search["usage"]["server_tool_use"]["web_search_requests"]
    show.value("searches asked / max_uses", f"{len(calls)} / {search_entry['max_uses']}")
    show.value("error results", ", ".join(errors) or "none")
    show.value("billed searches (usage)", f"{billed}  (read from usage.server_tool_use.web_search_requests)")
    # The answer arrives in PIECES: a cited passage is its own text block with
    # a `citations` list, and the plain words around it are blocks too. Join
    # every text block after the last result block to get the answer; the
    # earlier text ("I will look for ...") only announced the searches. Joining
    # drops the citations, so keep them: the documentation requires them to be
    # shown when the output goes directly to end users.
    last_result = max(position for position, block in enumerate(search["content"])
                      if block["type"].endswith("_tool_result"))
    answer_blocks = [block for block in search["content"][last_result + 1:] if block["type"] == "text"]
    show.value("answer", "".join(block["text"] for block in answer_blocks))
    show.value("text blocks joined", len(answer_blocks))

    # THE AUDIT AFTER THE FACT. The allowlist is enforced on Anthropic's side;
    # your code cannot stop a search before it runs. What it can do is check
    # what came back, and alert if a source is ever outside the list (a changed
    # list, a list edited in one place and not another). The two "test" rows are
    # not from the reply; they try the matching rule. shop.example.org is refused
    # because the entry names one subdomain, parts.example.org. badexample.com is
    # refused although its text ends with "example.com": a plain endswith() on
    # the host would have let it through.
    cited = {citation["url"] for block in answer_blocks for citation in block.get("citations", [])}
    sources = [(item["url"], "result") for block in results if isinstance(block["content"], list)
               for item in block["content"]]
    sources += [("https://shop.example.org/dr-rd-510", "test"), ("https://badexample.com/recalls", "test")]
    show.table([[url, origin, "yes" if url in cited else "-", "yes" if on_allowlist(url, ALLOWED_DOMAINS) else "NO"]
                for url, origin in sources], ["source url", "from", "cited", "on allowlist"])
    outside = [url for url, origin in sources if origin == "result" and not on_allowlist(url, ALLOWED_DOMAINS)]
    show.value("recorded sources outside the list", len(outside))
    show.note("Lesson 10.7 takes this further: citations as a checkable contract, and the same "
              "allowlist audit inside a grounding review. Here the point is where the gate sits.")
    # Billing: each search is one use, whatever the number of results, and the
    # documentation says a search that fails with an error is not billed. The
    # results also count as input tokens, later in the turn and in later turns.
    # lab/pricing.py has no per-search fee; read it on the web search page.

    # ------------------------------------------------------------------ 9 --
    show.step("9. A tool called from code still reaches your gate")
    # Programmatic tool calling (lesson 14.5 builds it): a client tool whose
    # definition lists allowed_callers ["code_execution_20260120"] can be called
    # by code Claude runs in a code execution container. The call still arrives
    # at YOUR code as a tool_use block, with a `caller` field naming the code
    # execution run. So handle_call() gates it like any other call. Suppose
    # somebody opened payments_refund to code, and a script asks for a refund:
    call = {"type": "tool_use", "id": "toolu_demo_09", "name": "payments_refund",
            "input": {"order_id": "WO-1042", "amount": 480, "reason": "Bulk refund script."},
            "caller": {"type": "code_execution_20260120", "tool_id": "srvtoolu_01LabExampleCode"}}
    show.note("Hand-made tool_use block in the documented shape (illustrative):")
    show.block(call)
    show.value("  caller", json.dumps(call["caller"]))
    show.block(handle_call(call, copy.deepcopy(fresh_orders), stand_in_desk_lead, []))
    # Two facts from the documentation decide which tools may be called from
    # code at all:
    #   * allowed_callers guides Claude; it is NOT an API-level block. A tool
    #     marked code-only can still arrive as a direct call, so it is not a
    #     security boundary. Your gate still is.
    #   * While Claude's code waits for your result, the call times out after
    #     about 4 minutes. A person rarely answers that fast, so a tool that
    #     needs a human stays direct (the default), or uses step 5's preview
    #     and commit, where the waiting happens outside the code.
    show.table([[name, tool["risk"], POLICY[tool["risk"]],
                 '["direct"]' if POLICY[tool["risk"]] == "ask" else '["code_execution_20260120"] is fine']
                for name, tool in REGISTRY.items()],
               ["tool", "risk", "gate", "allowed_callers"])
    show.note("Rule: a tool that waits for a person is not called from code. Reads and reversible "
              "writes may be; the gate still sees every call.")

    show.takeaways([
        "Read the tools array as a deployment map. An entry with an input_schema runs in your "
        "code; bash, text editor and memory also run in your code; web search, web fetch and "
        "code execution run on Anthropic's servers; an mcp_toolset runs on a remote MCP server.",
        "You answer tool_use blocks and only those. server_tool_use and mcp_tool_use blocks belong "
        "to the platform (already run, or run on the next request); pause_turn means send the "
        "conversation back with nothing added.",
        "Put the gate where the execution is, in code or platform settings, never in the prompt. "
        "Decide what to gate by the worst outcome of an unchecked call, not by a tool's own labels.",
        "A refusal is a tool result with a reason, so the model can adapt. Log every decision.",
        "Make dangerous actions dedicated, typed tools. For approvals that happen elsewhere, "
        "split them into a preview and a commit that needs a ticket only your harness can mint.",
        "A server tool's gate is its entry (allowed_domains, max_uses); audit what came back. "
        "A tool that waits for a person stays a direct call, never one made from Claude's code.",
    ])

    # TRY THIS
    # --------
    # 1. Be the desk lead: set LAB_APPROVER=console, run without --offline and
    #    decline the refund with a reason of your own ("customer already got a
    #    voucher"). Watch what the model does with your words in the next turn.
    # 2. Change POLICY["write"] to "ask" and run with --offline. The note now
    #    waits for approval too (see the audit log). Is that question worth a
    #    person's attention? What would you gate in your own product?
    # 3. In handle_call(), replace the declined tool_result text with "ok" and
    #    run WITHOUT --offline, so a real model reads it. Compare its final
    #    answer with the "money actually moved" line: told "ok", the model has
    #    every reason to report a refund that never happened.
    # 4. In ALLOWED_DOMAINS, change "example.com" to "service.example.com" and
    #    run with --offline. Which recorded source does step 8 now flag, and
    #    would a real request with that list have returned it at all?


if __name__ == "__main__":
    run_lesson(main)
