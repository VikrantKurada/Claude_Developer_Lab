"""
Lesson 6.4: Headless and streaming runs - claude -p in scripts and pipelines

WHAT YOU WILL LEARN
-------------------
* How `claude -p` (print mode) runs Claude Code once, with no one at the
  keyboard, and how a script reads its exit code and output.
* The three output formats: `text` for people, `json` for one machine-readable
  result, `stream-json` for a live event log you parse line by line.
* How `--json-schema` gives you a `structured_output` field, and why your
  code must check that the field is there before using it.
* How to decide permissions up front (`--tools`, `--allowedTools`,
  `--disallowedTools`, `--permission-mode`), make runs repeatable (`--bare`,
  `--setting-sources`, `--append-system-prompt`, `--max-turns`,
  `--max-budget-usd`) and chain steps with a session id (`--resume`).
* How to check unattended work with something other than the model's words.
* How a log of result envelopes tells you which caps to set, and finds the runs
  that exit 0 but did nothing.

WHY IT MATTERS
--------------
A headless run is the same agent that edits code interactively, but nobody is
there to approve a command or notice a wrong turn. If permissions are not
decided before the run, every risky call is silently denied (or, worse, too
much is allowed). If the pipeline trusts the sentence "all tests pass", a
broken change can merge. Getting the command line and the result checks right
is what turns Claude Code into a dependable CI step instead of a demo.

HOW TO RUN
----------
    python run.py 6.4                    the model text comes from your local Ollama model
    python run.py 6.4 --offline          scripted text, same every time
    python run.py 6.4 --provider claude  the model text comes from the Claude API

This lesson NEVER starts the real `claude` program unless you choose the claude
back end, have Claude Code installed, and answer yes to the question in step 9.
Everywhere else a small EMULATOR in this file plays `claude -p`: it wraps a
model's answer in the documented output shapes so you can read real parsing
code. The emulator has no tools, hooks or permissions of its own.

WORDS USED
----------
headless / print mode  running Claude Code non-interactively with -p (--print)
envelope               the single JSON object printed by --output-format json
NDJSON                 newline-delimited JSON: one complete JSON object per line
session id             the id of a saved conversation; --resume <id> continues it
permission denial      a tool call that was refused because nothing approved it
turn                   one pass of the agent loop: a model reply and the tool calls in it
cap                    a limit for one run: --max-turns or --max-budget-usd
runaway                a run that costs many times what the typical run costs
"""

# --- Standard opening of every lesson ---------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import shlex  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import uuid  # noqa: E402

from lab import ROOT, chat, claude_request, current_provider, run_lesson, show  # noqa: E402

# SOURCES (official documentation behind step 10)
#   https://code.claude.com/docs/en/headless
#   https://code.claude.com/docs/en/cli-reference
#   https://code.claude.com/docs/en/agent-sdk/agent-loop      (turns, budget headroom)
#   https://code.claude.com/docs/en/agent-sdk/cost-tracking   (resumed and crashed runs)
#   https://code.claude.com/docs/en/agent-sdk/structured-outputs   (the StructuredOutput tool call)
#   https://code.claude.com/docs/en/monitoring-usage
#   https://code.claude.com/docs/en/agent-sdk/observability   (short-lived runs)

DATA = Path(__file__).parent / "data"
SAMPLE = ROOT / "sample_workspace"     # the pretend bicycle-workshop repository (read-only)

# The change every step reviews: a pretend diff against the workshop's
# services/billing/invoice.py. It adds an unused import and swaps the
# integer, round-half-up tax formula for float round(), which rounds halves to
# even. A good review should flag both.
DIFF = """\
--- a/services/billing/invoice.py
+++ b/services/billing/invoice.py
@@ -9,1 +9,2 @@
+import math
 TAX_RATE_PERCENT = 20          # sales tax applied to parts and labour
@@ -34,3 +35,3 @@ def invoice_total(lines, labour_minutes=0):
         net += unit_price_cents * quantity
-    tax = (net * TAX_RATE_PERCENT + 50) // 100
+    tax = round(net * TAX_RATE_PERCENT / 100.0)
     return net, tax, net + tax
"""

# Scripted model text for the offline back end (one per emulated run).
OFFLINE_REVIEW = ("Two findings: invoice.py imports math but never uses it; the tax line now "
                  "uses float round(), which rounds halves to even instead of up.")
OFFLINE_REVIEW_JSON = json.dumps({
    "findings": [
        {"file": "services/billing/invoice.py", "issue": "import math is never used", "severity": "low"},
        {"file": "services/billing/invoice.py",
         "issue": "tax uses float round(), which rounds halves to even, not up", "severity": "high"},
    ],
    "verdict": "request_changes",
})
OFFLINE_CHECKLIST = ("- Remove the unused import math.\n"
                     "- Restore the integer tax formula: (net * TAX_RATE_PERCENT + 50) // 100.")


# =========================================================================== #
# Part A. Printing a command line
# =========================================================================== #

def show_command(argv: list[str], reasons: list[tuple[str, str]], stdin_from: str = "") -> None:
    """Print a command as you would type it, then one reason per flag.

    A script should build the command as a LIST (one item per argument) and
    hand the list to subprocess.run(). No shell is involved, so a prompt full
    of quotes or a JSON schema needs no escaping. The line printed here uses
    POSIX shell quoting, like the documentation's examples; PowerShell quotes
    differently, which is one more reason to pass a list from code.
    Very long values (a whole JSON schema) are shortened for display only."""
    shown = [arg if len(arg) <= 100 else arg[:40] + f"...[{len(arg)} characters]" for arg in argv]
    # One option per printed line, joined with the shell's line continuation "\".
    groups: list[list[str]] = [[]]
    for position, arg in enumerate(shown):
        if position > 0 and arg.startswith("--"):
            groups.append([])                      # each --option starts a new line
        groups[-1].append(shlex.quote(arg))
    lines = [" ".join(group) for group in groups]
    if stdin_from:
        lines[0] = f"{stdin_from} | {lines[0]}"
    print("    $ " + " \\\n        ".join(lines))
    for flag, reason in reasons:
        print(f"        {flag:<31} {reason}")
    print()


# =========================================================================== #
# Part B. A stream-json parser
# =========================================================================== #
# With --output-format stream-json, Claude Code prints one JSON object per line
# while it works. Each line has a "type" ("system" lines also a "subtype"):
#
#   system/init      session metadata: model, tools, mcp_servers (each with name
#                    and status), plugins. plugin_errors appears when a plugin
#                    failed to load; mcp_server_errors when an --mcp-config entry
#                    was skipped as invalid. Both keys are left out when empty.
#   stream_event     a raw Messages API streaming event, ONLY with
#                    --include-partial-messages. Text arrives as
#                    event.delta.type == "text_delta" with the piece in event.delta.text
#   assistant        a complete assistant message (text and tool_use blocks)
#   user             a complete user message, e.g. the tool_result Claude Code sent back
#   system/api_retry an API call failed with a retryable error; Claude Code will retry
#   result           the end of a turn: result text, session_id, total_cost_usd,
#                    usage, permission_denials (and structured_output with --json-schema)
#
# Every line also carries session_id. assistant, user and stream_event lines
# carry parent_tool_use_id: null for the main conversation, or the id of the
# Agent/Skill tool call that started a subagent, so you can tell whose work it is.
# (A forked skill started by a "/skill-name" prompt has no tool call; its lines
# carry a value starting with "forked-command-" instead.)
# Field names follow the Agent SDK message types (SDKResultMessage and friends).
#
# Two rules make a parser robust:
#   1. Select lines by type. The LAST line is not necessarily the result: a
#      task notification can follow a result and start another turn.
#   2. Ignore what you do not recognise. New line types and fields appear in
#      new versions; a parser that crashes on them breaks your pipeline on upgrade.

def new_stream_state() -> dict:
    """What the parser remembers between lines.

    text       the streamed text pieces glued together
    text_open  True while a [text] line is being printed piece by piece
    streamed   True once the current assistant message sent text pieces
    result     the result line, once it has arrived
    counts     how many lines of each type were seen
    last       the type of the most recent JSON line"""
    return {"text": "", "text_open": False, "streamed": False, "result": None, "counts": {},
            "last": None}


def _end_text(state: dict) -> None:
    """Finish a line of streamed text before printing anything else."""
    if state["text_open"]:
        print()
        state["text_open"] = False


def handle_line(line: str, state: dict) -> None:
    """Handle ONE line of a stream-json log and print what it means."""
    line = line.strip()
    if not line:
        return
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        event = None
    if not isinstance(event, dict):
        _end_text(state)
        show.note(f"skipped a line that is not a JSON object: {line[:60]!r}")
        return

    kind, subtype = event.get("type"), event.get("subtype")
    label = f"{kind}/{subtype}" if subtype else str(kind)
    state["counts"][label] = state["counts"].get(label, 0) + 1
    state["last"] = label

    if kind == "stream_event":
        inner = event.get("event")
        delta = inner.get("delta") if isinstance(inner, dict) else None
        if isinstance(delta, dict) and delta.get("type") == "text_delta":
            # Print each piece the moment it arrives: this is what makes a
            # progress display feel live. Keep a copy to reassemble the answer.
            piece = str(delta.get("text", ""))
            state["text"] += piece
            state["streamed"] = True
            if not state["text_open"]:
                sys.stdout.write("    [text]  ")
                state["text_open"] = True
            sys.stdout.write(piece.replace("\n", "\n            "))
            sys.stdout.flush()
        # Other stream events (content_block_start, message_stop, tool input
        # deltas ...) are part of the same protocol; this parser skips them.
        return

    _end_text(state)
    if kind == "system" and subtype == "init":
        servers = [f"{s.get('name')} ({s.get('status')})" for s in event.get("mcp_servers") or []
                   if isinstance(s, dict)]
        print(f"    [init]  model={event.get('model')}  tools={len(event.get('tools') or [])}  "
              f"mcp_servers={servers or 'none'}  permissionMode={event.get('permissionMode')}")
        if event.get("plugin_errors") or event.get("mcp_server_errors"):
            print("    [init]  WARNING: a plugin failed to load or an MCP config entry was skipped")
    elif kind == "system" and subtype == "api_retry":
        print(f"    [retry] retry {event.get('attempt')} of {event.get('max_retries')} after "
              f"{event.get('retry_delay_ms')} ms: {event.get('error')} (HTTP {event.get('error_status')})")
    elif kind in ("assistant", "user"):
        # With --include-partial-messages the text of an assistant message has
        # ALREADY arrived as deltas and been printed, so it is not printed twice.
        # Without that flag there were no deltas: print the text from here, in
        # one piece. Either way the tool traffic is reported here.
        owner = "" if event.get("parent_tool_use_id") is None else f" (subagent {event['parent_tool_use_id']})"
        content = (event.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and kind == "assistant" and not state["streamed"]:
                print(f"    [text]  {block.get('text', '')}{owner}")
            elif block.get("type") == "tool_use":
                print(f"    [tool]  {block.get('name')} {json.dumps(block.get('input'))}{owner}")
            elif block.get("type") == "tool_result":
                print(f"    [done]  {str(block.get('content'))[:70]}{owner}")
        if kind == "assistant":
            state["streamed"] = False          # the next message starts fresh
    elif kind == "result":
        state["result"] = event
        print(f"    [result] subtype={event.get('subtype')}  is_error={event.get('is_error')}")
    else:
        print(f"    [skip]  {label} (not used by this parser)")


# =========================================================================== #
# Part C. Checking a json result before trusting it
# =========================================================================== #

def validate(value, schema: dict, where: str = "$") -> list[str]:
    """A small JSON Schema check: type, required, properties, additionalProperties,
    items and enum. Enough for the review schema; not a full validator.

    Claude Code already validates structured_output against the schema you
    pass. Checking again in the consumer is cheap and catches the day the
    pipeline expects a new schema but the command line still sends the old one."""
    types = {"object": dict, "array": list, "string": str, "boolean": bool,
             "integer": int, "number": (int, float)}
    expected = schema.get("type")
    if expected in types and not isinstance(value, types[expected]):
        return [f"{where} should be {expected}"]
    problems = []
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{where} is {value!r}, not one of {schema['enum']}")
    if expected == "object":
        for key in schema.get("required", []):
            if key not in value:
                problems.append(f"{where}.{key} is missing")
        properties = schema.get("properties", {})
        for key, item in value.items():
            if key in properties:
                problems += validate(item, properties[key], f"{where}.{key}")
            elif schema.get("additionalProperties") is False:
                problems.append(f"{where}.{key} is not allowed")
    if expected == "array" and "items" in schema:
        for index, item in enumerate(value):
            problems += validate(item, schema["items"], f"{where}[{index}]")
    return problems


def handle_result(exit_code: int, stdout: str, stderr: str, *, schema: dict | None = None,
                  max_cost_usd: float | None = None) -> tuple[dict | None, list[str]]:
    """Turn one `claude -p --output-format json` run into (envelope, problems).

    An empty problem list means the result may be used. Checks, in order:
      1. the exit code (0 = success). A bad flag is reported on stderr before
         the run starts; a failure INSIDE the run (missing login, say) is
         printed as the result on stdout, so stdout is still read below;
      2. stdout is one JSON object of type "result";
      3. the run says it succeeded: subtype "success" AND is_error false.
         Check both: a run whose API call failed can report subtype
         "success" with is_error true. Error subtypes are error_max_turns, error_max_budget_usd,
         error_during_execution and error_max_structured_output_retries;
      4. nothing was denied: permission_denials is empty. A denied call does
         not stop the run by itself: Claude is told and carries on, so a run
         can end with subtype "success" without having done its job;
      5. with a schema: structured_output is PRESENT and valid. It is absent
         when the run ended without valid structured output, so
         envelope["structured_output"] would raise KeyError;
      6. optional: total_cost_usd within budget (a client-side estimate)."""
    problems = []
    if exit_code != 0:
        problems.append(f"exit code {exit_code}: {stderr.strip() or 'no message on stderr'}")
    try:
        envelope = json.loads(stdout)
    except json.JSONDecodeError:
        envelope = None
    if not isinstance(envelope, dict) or envelope.get("type") != "result":
        if not problems:
            problems.append("stdout is not a result envelope")
        return None, problems
    if envelope.get("is_error") or envelope.get("subtype") != "success":
        problems.append(f"the run reported an error: subtype={envelope.get('subtype')} "
                        f"{envelope.get('errors') or ''}".strip())
    for denial in envelope.get("permission_denials") or []:
        if isinstance(denial, dict):
            problems.append(f"denied: {denial.get('tool_name')} {json.dumps(denial.get('tool_input'))}")
        else:
            problems.append(f"denied: {denial}")
    if schema is not None:
        if "structured_output" not in envelope:
            problems.append("no structured_output field: the run ended without valid structured output")
        else:
            problems += validate(envelope["structured_output"], schema, "structured_output")
    cost = envelope.get("total_cost_usd") or 0
    if max_cost_usd is not None and cost > max_cost_usd:
        problems.append(f"cost {cost} USD is above the budget of {max_cost_usd} USD")
    return envelope, problems


# =========================================================================== #
# Part D. The emulator: a stand-in for `claude -p`
# =========================================================================== #
# EMULATION, NOT CLAUDE CODE. This function reads a `claude -p` argument list,
# asks the lab's model (offline script, local model, or Claude API) for the
# answer text with ONE chat() call, and prints that text in the documented
# shape for the chosen --output-format. It has no tools, hooks or permissions,
# so it never produces a tool call or a denial. Its total_cost_usd is 0.0
# because nothing is billed here; a real run reports its own estimate.
#
# It does copy one real mechanism: sessions. Claude Code saves each
# conversation (on disk, as a transcript) under its session id, and
# `--resume <id>` loads that history and adds the new prompt. The model itself
# remembers nothing (lesson 0.1); "resume" means "send the saved history again".
# `--no-session-persistence` (print mode only) skips saving, so the id
# cannot be resumed later.

SESSIONS: dict[str, list[dict]] = {}          # session id -> saved messages
_session_numbers = itertools.count(1)
# Flags that take a value: the argument after them belongs to the flag, not
# to the prompt. Any other "-..." argument is an on/off switch.
VALUE_FLAGS ={"--output-format", "--input-format", "--json-schema", "--resume", "--tools",
               "--allowedTools", "--disallowedTools", "--permission-mode", "--max-turns",
               "--max-budget-usd", "--setting-sources", "--append-system-prompt"}


def emulated_claude_p(argv: list[str], *, offline, stdin_text: str = "",
                      on_line=None) -> tuple[int, str, str]:
    """Play `claude -p`. Returns (exit_code, stdout, stderr) like subprocess.run would."""
    prompt, flags = "", {}
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg in VALUE_FLAGS:
            flags[arg] = argv[index + 1]
            index += 2
            continue
        if arg.startswith("-"):
            flags[arg] = True
        elif not prompt:
            prompt = arg                       # the prompt is the positional argument
        index += 1

    resume = flags.get("--resume")
    if resume is not None and resume not in SESSIONS:
        # The real CLI words this differently; a script should test the exit code.
        return 1, "", f"[emulator] no saved session with id {resume}"
    # Real session ids are random UUIDs. uuid5 turns a name ("lab-6.4-1") into a
    # UUID-shaped id that is the same every time, so the offline trace is identical
    # between runs.
    session_id = resume or str(uuid.uuid5(uuid.NAMESPACE_URL, f"lab-6.4-{next(_session_numbers)}"))

    # The emulator simply appends piped stdin to the prompt. (The real CLI reads
    # piped stdin as input to the run and caps it at 10MB.)
    history = list(SESSIONS.get(session_id, []))
    history.append({"role": "user", "content": f"{prompt}\n\n{stdin_text}" if stdin_text else prompt})
    # --append-system-prompt ADDS to the built-in system prompt; --system-prompt
    # would REPLACE it entirely (and lose Claude Code's default behaviour).
    system = "You are a code reviewer running inside a script. Be brief and specific."
    if "--append-system-prompt" in flags:
        system += "\n" + flags["--append-system-prompt"]
    schema = json.loads(flags["--json-schema"]) if "--json-schema" in flags else None
    output_format = flags.get("--output-format", "text")

    lines: list[str] = []

    def emit(obj: dict) -> None:
        lines.append(json.dumps(obj))
        if on_line is not None:
            on_line(lines[-1])

    # The lines below carry only the fields this lesson's parser reads. Real
    # lines carry more (uuid on every line; cwd, apiKeySource, skills, plugins
    # ... on init; duration_ms, duration_api_ms, modelUsage ... on the result).
    streaming = output_format == "stream-json"
    if streaming:
        emit({"type": "system", "subtype": "init", "session_id": session_id,
              "model": f"{current_provider()} via lab emulator", "tools": [], "mcp_servers": [],
              "permissionMode": flags.get("--permission-mode", "default")})
    on_text = None
    if streaming and flags.get("--include-partial-messages"):
        def on_text(piece: str) -> None:
            emit({"type": "stream_event", "session_id": session_id, "parent_tool_use_id": None,
                  "event": {"type": "content_block_delta", "index": 0,
                            "delta": {"type": "text_delta", "text": piece}}})

    reply = chat(history, system=system, max_tokens=400, output_schema=schema,
                 on_text=on_text, offline=offline)

    if streaming:
        emit({"type": "assistant", "session_id": session_id, "parent_tool_use_id": None,
              "message": {"role": "assistant", "content": reply.content, "stop_reason": reply.stop_reason}})
    result = {"type": "result", "subtype": "success", "is_error": False, "num_turns": 1,
              "result": reply.text, "stop_reason": reply.stop_reason, "session_id": session_id,
              "total_cost_usd": 0.0, "usage": reply.usage, "permission_denials": []}
    if schema is not None:
        # Mirror the documented rule: structured_output appears only when the
        # output is valid for the schema; otherwise the field is left out.
        try:
            parsed = json.loads(reply.text)
        except json.JSONDecodeError:
            parsed = None
        if parsed is not None and not validate(parsed, schema):
            result["structured_output"] = parsed
    if not flags.get("--no-session-persistence"):
        SESSIONS[session_id] = history + [reply.as_message()]

    if output_format == "json":
        return 0, json.dumps(result), ""
    if streaming:
        emit(result)
        return 0, "\n".join(lines), ""
    return 0, reply.text, ""


# =========================================================================== #
# The lesson
# =========================================================================== #

def main() -> None:
    show.title("Lesson 6.4: Headless and streaming runs")
    schema = json.loads((DATA / "04_review_schema.json").read_text(encoding="utf-8"))
    schema_text = json.dumps(schema, separators=(",", ":"))

    # ------------------------------------------------------------------ 1 --
    show.step("1. Print mode: four command lines worth knowing")
    # `claude -p "prompt"` (or --print) runs the agent loop once and exits. It is
    # the same Claude Code with the same tools, minus the person who answers
    # prompts. Exit code 0 means the run succeeded, non-zero means it failed, so
    # a script can branch on it. Nothing below is executed: these are recipes.
    show.say("Recipes only (nothing runs). Each flag is followed by why it is there.")

    # Recipe 1 - text output, input on stdin. Piping the diff in means Claude
    # needs no shell permission to read it: the data is already in the prompt.
    show_command(
        ["claude", "-p", "You are a typo linter. Report filename:line and the issue. Return nothing else."],
        [("-p", "print mode: run once, print the answer, exit with a status code"),
         ("stdin", "the piped diff is input to the run (piped input is capped at 10MB)"),
         ("(no --output-format)", "text is the default: just the answer, for a person or a file")],
        stdin_from="git diff main")

    # Recipe 2 - one machine-readable result. --output-format json prints ONE
    # envelope object; --json-schema (print mode only) adds a structured_output
    # field that matches your schema. An invalid schema stops the run before it
    # starts. --no-session-persistence: a one-shot job has nothing to resume.
    show_command(
        ["claude", "-p", "Review this diff.", "--output-format", "json",
         "--json-schema", schema_text, "--no-session-persistence"],
        [("--output-format json", "one JSON envelope: result, session_id, total_cost_usd, usage ..."),
         ("--json-schema", "adds structured_output; check that the field is present"),
         ("--no-session-persistence", "do not save the session: nothing to clean up, nothing to resume")],
        stdin_from="git diff --cached")

    # Recipe 3 - live progress. stream-json prints one event per line while the
    # agent works. The documented recipe uses all three flags: stream-json,
    # --verbose, and --include-partial-messages (which needs --print and
    # stream-json). Without the last one there are no stream_event lines, so no
    # token-by-token text: only complete messages.
    show_command(
        ["claude", "-p", "Run the tests and summarise the failures", "--output-format", "stream-json",
         "--verbose", "--include-partial-messages", "--allowedTools", "Bash(python scripts/run_tests.py)"],
        [("--output-format stream-json", "newline-delimited JSON events, one per line"),
         ("--verbose", "full turn-by-turn output (part of the documented streaming recipe)"),
         ("--include-partial-messages", "adds stream_event lines: text as it is generated"),
         ("--allowedTools ...", "pre-approves exactly this one test command")])

    # Recipe 4 - a locked-down CI run. Every flag removes a source of surprise:
    #   --bare               skip auto-discovery of hooks, skills, custom commands,
    #                        subagents, MCP servers, auto memory and CLAUDE.md. Still
    #                        reads settings files and their permission rules. Claude
    #                        starts with only the Bash, file read and file edit tools.
    #                        Needs ANTHROPIC_API_KEY (or an apiKeyHelper in --settings):
    #                        it does not use a subscription login. Hooks do not run in
    #                        bare mode, so do not use it when a hook is your guardrail.
    #                        The docs recommend it for scripted calls that do not need
    #                        hooks, and say it will become the default for -p.
    #   --setting-sources    which settings files load (user, project, local), so a
    #                        CI machine's personal ~/.claude settings cannot change it.
    #                        Managed (policy) settings load whatever you pass here.
    #   --tools              which built-in tools EXIST in the session.
    #   --allowedTools       which calls run WITHOUT ASKING (permission rule syntax).
    #                        "Bash(git diff *)": the space before * matters; without it
    #                        "git diff*" would also match "git diff-index".
    #   --disallowedTools    deny rules; a bare tool name removes the tool entirely.
    #   --permission-mode dontAsk  deny every call that would otherwise prompt.
    #   --append-system-prompt     add standing instructions, keep the default prompt.
    #   --max-turns / --max-budget-usd  (print mode only) stop a run that loops. The
    #                        budget is checked against a client-side estimate and
    #                        spend can pass it, so leave headroom.
    # Cost note: in -p mode an ANTHROPIC_API_KEY in the environment is always used
    # when present, ahead of a subscription login, so CI spend lands on that key.
    show_command(
        ["claude", "-p", "Review the change on this branch and run the tests. Do not edit files.",
         "--bare", "--setting-sources", "project", "--tools", "Read,Bash",
         "--allowedTools", "Read,Bash(python scripts/run_tests.py),Bash(git diff *)",
         "--disallowedTools", "Bash(git push *)", "--permission-mode", "dontAsk",
         "--append-system-prompt", "You run in CI. Nobody can answer questions.",
         "--max-turns", "8", "--max-budget-usd", "1.00", "--no-session-persistence",
         "--output-format", "json"],
        [("--bare", "no repository hooks, MCP servers, CLAUDE.md or skills are auto-loaded"),
         ("--setting-sources project", "of user/project/local, load only .claude/settings.json"),
         ("--tools", "no Edit or Write tool exists in this run"),
         ("--allowedTools", "pre-approved calls (plus calls that never need approval)"),
         ("--disallowedTools", "a deny rule: git push is refused whatever else allows it"),
         ("--permission-mode dontAsk", "anything else that would prompt is denied"),
         ("--max-turns / --max-budget-usd", "hard stops for a run that goes round in circles")])
    # Slash commands in -p: start the prompt with /skill-name to run a skill or
    # custom command (for example `claude -p "/repair-estimate WO-1042"` inside
    # sample_workspace). Terminal-only built-ins such as /login are not available.
    # A --bare run does not discover the repository's skills, so pick one or the other.

    # ------------------------------------------------------------------ 2 --
    show.step("2. Who decides, when nobody is there to ask")
    # Lesson 6.3 covers permission modes and rules in depth. What is special
    # about -p is simple: no one can answer a prompt. With Claude Code v2.1.302
    # or later, a -p run starts in Manual (default) mode when nothing sets a
    # mode, and a call that needs approval is DENIED unless something approves
    # it (an allow rule, --allowedTools, a PermissionRequest hook or a
    # --permission-prompt-tool). Calls that never need approval, such as reads
    # inside the working directory, still run. So decide permissions up front.
    # --permission-mode accepts default (alias manual), acceptEdits, plan, auto,
    # dontAsk and bypassPermissions, and overrides defaultMode from settings files.
    show.table([
        ["--tools", "RESTRICTS: which built-in tools exist at all"],
        ["--allowedTools", "PRE-APPROVES matching calls; does not restrict anything"],
        ["--disallowedTools", "RESTRICTS: deny rules; a bare tool name removes the tool"],
        ["--permission-mode", "the baseline, e.g. dontAsk = deny whatever would prompt"],
        ["(nothing set)", "Manual mode: calls that need approval are denied"],
    ], headers=["flag", "what it does in a -p run"])
    show.note("Common mistake: using --allowedTools to LIMIT tools. It only pre-approves; "
              "every other tool is still there. Limit with --tools or --disallowedTools.")

    # The other half of "decide up front" is WHAT the run loads. Without --bare,
    # claude -p loads a repository's configuration as an interactive session
    # would, and the docs warn that it runs the hooks in the project's
    # .claude/settings.json and connects the MCP servers in its .mcp.json even in
    # a folder you never trusted, with no trust dialog. Count them for the
    # sample workspace (we only read its files).
    settings = json.loads((SAMPLE / ".claude" / "settings.json").read_text(encoding="utf-8"))
    mcp = json.loads((SAMPLE / ".mcp.json").read_text(encoding="utf-8"))
    hook_counts = {event: sum(len(group.get("hooks", [])) for group in groups)
                   for event, groups in settings.get("hooks", {}).items()}
    show.value("hook commands", f"{sum(hook_counts.values())} {hook_counts}")
    show.value("MCP servers", list(mcp.get("mcpServers", {})))
    show.say(f"""
        A plain `claude -p` started inside sample_workspace would run those
        {sum(hook_counts.values())} hook commands and connect those
        {len(mcp.get('mcpServers', {}))} MCP servers without asking. On a checkout
        you do not control (a pull request from outside, say), use --bare and pass
        what you need explicitly (--settings, --mcp-config, --append-system-prompt).
        Bare mode still reads settings files and their permission rules, so also
        leave "project" out of --setting-sources if the repository's own allow
        rules should not count.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Reading a recorded stream-json log")
    # data/04_stream_run.ndjson is an ILLUSTRATIVE recording assembled by hand
    # from the documented field names: one init line, text deltas, a tool call
    # and its result, one api_retry, more deltas, the result line, and a task
    # notification AFTER the result. It is not a capture: it holds only a
    # subset of the events a real stream carries (no message_start or
    # content_block_stop events, for example), and its numbers (cost,
    # durations, retry counts) are not measurements.
    show.note("Illustrative recording, assembled from documented field names; not a measurement.")
    recorded = (DATA / "04_stream_run.ndjson").read_text(encoding="utf-8").splitlines()
    state = new_stream_state()
    for line in recorded:
        handle_line(line, state)
    _end_text(state)
    show.value("line types seen", state["counts"])
    show.value("last line", f"{state['last']}  <- not the result: select the result line by its type")
    result = state["result"] or {}
    show.value("session_id", result.get("session_id"))
    show.value("total_cost_usd", f"{result.get('total_cost_usd')} (illustrative)")
    show.value("permission_denials", result.get("permission_denials") or "none")
    # The api_retry line tells you the run is waiting, not stuck: show it in a
    # progress UI. Its error field is a category such as rate_limit,
    # overloaded or server_error; error_status is the HTTP status (or null).

    # ------------------------------------------------------------------ 4 --
    show.step("4. The same parser, fed live by the emulator")
    # Now the lines arrive while the model is still writing: the emulator turns
    # every text piece the model streams into a stream_event line and hands it
    # straight to handle_line(). This is the shape of a real progress display.
    show.note(f"EMULATION: the lines below are built by this lesson, in the documented shape, from "
              f"a reply by the {current_provider()} back end. No Claude Code, tools, hooks or "
              "permissions are involved.")
    live = new_stream_state()
    code, stdout, _ = emulated_claude_p(
        ["claude", "-p", "Review this diff in two sentences.", "--output-format", "stream-json",
         "--verbose", "--include-partial-messages"],
        stdin_text=DIFF, offline=OFFLINE_REVIEW, on_line=lambda line: handle_line(line, live))
    _end_text(live)
    final_text = (live["result"] or {}).get("result", "")
    show.value("exit code", code)
    show.value("stream_event lines", live["counts"].get("stream_event", 0))
    # The pieces glued together must equal the result line's text: True means
    # the live display showed the whole answer and lost nothing on the way.
    show.value("deltas == result text", live["text"] == final_text)
    if not final_text.strip():
        show.note("The model returned no text this time. Run again or compare with --offline.")

    # --input-format stream-json is the other direction: your program writes
    # user messages to stdin, one JSON object per line, and reads stream-json
    # events back. stdin stays open, so one process can take several prompts
    # in a row (a "bidirectional" session). This is how the Agent SDK drives the
    # CLI. Each message must be a single newline-terminated line.
    # --replay-user-messages echoes each received user message back on stdout.
    show.say("Bidirectional mode: what a program would write to stdin, line by line:")
    show_command(["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json",
                  "--verbose"], [("--input-format stream-json", "read user messages from stdin as JSON lines")])
    print("      stdin (one JSON object per line, stdin stays open between prompts):")
    for text in ("Review the diff in services/billing/invoice.py.", "Now list only the high-severity findings."):
        print("      " + json.dumps({"type": "user", "message": {"role": "user", "content": text},
                                     "parent_tool_use_id": None}))

    # ------------------------------------------------------------------ 5 --
    show.step("5. JSON envelopes: check before you trust")
    # Four recorded outputs (illustrative, data/04_json_results.json) go through
    # handle_result(). Look at case 3: exit code 0, valid structured output,
    # verdict "approve" - and the tests were never run because the call was
    # denied. Only the permission_denials check catches it.
    cases = json.loads((DATA / "04_json_results.json").read_text(encoding="utf-8"))["cases"]
    for number, case in enumerate(cases, 1):
        stdout = case["stdout"] if isinstance(case["stdout"], str) else json.dumps(case["stdout"])
        envelope, problems = handle_result(case["exit_code"], stdout, case["stderr"], schema=schema)
        print(f"  case {number}: {case['name']}  (exit code {case['exit_code']})")
        if problems:
            for problem in problems:
                print(f"      REJECT  {problem}")
        else:
            findings = envelope["structured_output"]["findings"]
            print(f"      ACCEPT  verdict={envelope['structured_output']['verdict']}  "
                  f"findings={len(findings)}  session_id={envelope['session_id']}")

    # ------------------------------------------------------------------ 6 --
    show.step("6. A live structured result (emulated --json-schema)")
    # The emulator asks the model for JSON matching the schema and, like the
    # real CLI, includes structured_output only when the answer is valid. A small
    # local model sometimes returns JSON that breaks the schema (a severity of
    # "critical", say); then the field is missing and handle_result says so.
    argv = ["claude", "-p", "Review this diff. Report each finding with file, issue and severity.",
            "--output-format", "json", "--json-schema", schema_text, "--no-session-persistence"]
    code, stdout, stderr = emulated_claude_p(argv, stdin_text=DIFF, offline=OFFLINE_REVIEW_JSON)
    envelope, problems = handle_result(code, stdout, stderr, schema=schema)
    one_shot_session = (envelope or {}).get("session_id", "")
    if problems:
        for problem in problems:
            print(f"      REJECT  {problem}")
        show.note("The answer did not match the schema, so structured_output was left out and "
                  "the run is rejected. On a local model, run again or compare with --offline.")
    else:
        for finding in envelope["structured_output"]["findings"]:
            print(f"      [{finding['severity']:<6}] {finding['file']}: {finding['issue']}")
        show.value("verdict", envelope["structured_output"]["verdict"])
        # A valid shape is not a sound judgement. Small models in particular
        # sometimes "approve" a change they just flagged as high severity.
        severities = [finding["severity"] for finding in envelope["structured_output"]["findings"]]
        if envelope["structured_output"]["verdict"] == "approve" and "high" in severities:
            show.note("The model approved a change with a high-severity finding. Valid JSON is not "
                      "a sound verdict: the gate should be tests and rules (step 8), not this field.")
    # The Messages API has the same idea in output_config.format (lessons 2.2
    # and 3.6). This is the request shape chat() used here on the claude back end:
    request = claude_request([{"role": "user", "content": "..."}], output_schema=schema, max_tokens=400)
    request["output_config"]["format"]["schema"] = "<the review schema>"
    show.data({"output_config": request["output_config"]}, "Messages API equivalent")

    # ------------------------------------------------------------------ 7 --
    show.step("7. A two-step pipeline linked by session_id")
    # Multi-step automation: step 1 reviews, step 2 continues THAT conversation.
    #   --resume <id>  continue a specific session (works from any directory on
    #                  the machine; the id stays the same unless you add --fork-session)
    #   --continue     continue the most recent conversation in the current
    #                  directory; fine by hand, risky when several jobs run at
    #                  once - capture the id instead.
    # In shell:  session_id=$(claude -p "..." --output-format json | jq -r '.session_id')
    #            claude -p "..." --resume "$session_id"
    # The job fails on ANY problem from handle_result (non-zero exit, error
    # subtype, a denial, over budget). In a real CI script that is sys.exit(1).
    # Cost note: a resumed run reports the conversation's whole total, earlier
    # runs included, so do not add the steps' totals together. (--max-budget-usd
    # works the other way: totals restored from earlier runs do not count toward
    # the cap of the resumed run.)
    code, stdout, stderr = emulated_claude_p(
        ["claude", "-p", "Review this diff and list the findings.", "--output-format", "json",
         "--permission-mode", "dontAsk", "--max-turns", "4"],
        stdin_text=DIFF, offline=OFFLINE_REVIEW)
    first, problems = handle_result(code, stdout, stderr, max_cost_usd=0.50)
    if problems:
        show.note("JOB WOULD FAIL at step 1: " + "; ".join(problems))
    else:
        session_id = first["session_id"]
        show.value("step 1 session_id", session_id)
        print("    step 1 result (first 400 characters):")
        show.block({"type": "text", "text": first["result"][:400]}, indent="      ")
        code, stdout, stderr = emulated_claude_p(
            ["claude", "-p", "Turn your findings into a short checklist for the author.",
             "--resume", session_id, "--output-format", "json"],
            offline=OFFLINE_CHECKLIST)
        second, problems = handle_result(code, stdout, stderr, max_cost_usd=0.50)
        if problems:
            show.note("JOB WOULD FAIL at step 2: " + "; ".join(problems))
        else:
            show.value("step 2 session_id", f"{second['session_id']} (same conversation)")
            print("    step 2 result:")
            show.block({"type": "text", "text": second["result"]}, indent="      ")

    # The pitfall: step 6 ran with --no-session-persistence, so its id was never
    # saved. Resuming it fails, and the exit code says so before any parsing.
    code, stdout, stderr = emulated_claude_p(
        ["claude", "-p", "Continue.", "--resume", one_shot_session, "--output-format", "json"],
        offline="(not used)")
    _, problems = handle_result(code, stdout, stderr)
    show.value("resume a one-shot id", f"JOB WOULD FAIL: {problems[0]}")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Verify the work with something other than the model's words")
    # The recording in step 3 says "All 11 tests pass". A gate should not
    # believe a sentence: it runs the check itself and reads the exit code.
    # Here that is the sample workspace's real test runner. It writes a small
    # marker file into the folder named by WORKSHOP_HOOK_STATE_DIR, so we point
    # that at a temporary folder under .lab_output and the workspace stays untouched.
    # The pretend diff is NOT applied to the workspace, so the tests run on the
    # unchanged code and pass. This shows the mechanism only: a real gate runs
    # the tests on the changed checkout.
    output_root = ROOT / ".lab_output"
    output_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_root) as state_dir:
        env = dict(os.environ, WORKSHOP_HOOK_STATE_DIR=state_dir, PYTHONDONTWRITEBYTECODE="1")
        try:
            tests = subprocess.run([sys.executable, "scripts/run_tests.py"], cwd=SAMPLE, env=env,
                                   capture_output=True, text=True, encoding="utf-8", timeout=60)
            # unittest prints its summary ("Ran 11 tests in 0.01s") on stderr.
            ran = [line for line in tests.stderr.splitlines() if line.startswith("Ran ")]
            summary = ran[0].split(" in ")[0] if ran else "(no 'Ran N tests' line)"
            show.value("tests exit code", tests.returncode)
            show.value("test runner says", f"{summary} | {tests.stdout.strip()}")
            show.note("The gate passes on exit code 0 from the tests, not on the text of the result field.")
        except (OSError, subprocess.TimeoutExpired) as error:
            show.note(f"Could not run the workshop tests here: {error}")
    # Other independent checks for unattended runs: a Stop hook that refuses to
    # finish until the tests passed (lesson 6.5), a review of the diff, and the
    # permission_denials list, num_turns and total_cost_usd in the envelope.
    # Green tests do not notice an edit that nobody asked for: compare the files
    # in the diff with the files of the task (lesson 16.1 assigns and checks
    # them). Lesson 16.3 decides how much checking a change deserves, from its
    # size and the paths it touches, and calibrates a second, independent reviewer.

    # ------------------------------------------------------------------ 9 --
    show.step("9. A real run (claude back end only, asks first)")
    # Running `claude -p` for real needs Claude Code installed and signed in;
    # no local model can stand in for it. It runs in the lab root (which has no
    # .claude folder or CLAUDE.md of its own; your user settings in ~/.claude
    # still load), with read-only tools, a turn limit and a budget. The task
    # fits the tools: listing file names by pattern is exactly what Glob does.
    # Billing: in -p mode ANTHROPIC_API_KEY is always used when it is set, and
    # the lab puts a key from .env into the environment, which the subprocess
    # inherits. So with a key set, the run is billed to that key, not to a
    # subscription login.
    real_argv = ["claude", "-p", "List the names of the Python files directly under lessons/06_claude_code/.",
                 "--output-format", "json", "--tools", "Read,Glob", "--allowedTools", "Read,Glob",
                 "--permission-mode", "dontAsk", "--max-turns", "4", "--max-budget-usd", "0.25",
                 "--no-session-persistence"]
    executable = shutil.which("claude")
    if current_provider() != "claude":
        show.say("Skipped: choose --provider claude to be offered a real run. The command would be:")
        show_command(real_argv, [])
    elif executable is None:
        show.note("Claude Code is not installed on this machine (no `claude` on PATH). Skipped.")
    elif show.confirm("Run claude -p for real? It costs money: billed to ANTHROPIC_API_KEY if that is "
                      "set here, otherwise to your Claude Code login. --max-budget-usd 0.25 stops it "
                      "once the estimate reaches 0.25 USD (spend can pass the cap)."):
        try:
            done = subprocess.run([executable] + real_argv[1:], cwd=ROOT, capture_output=True,
                                  text=True, encoding="utf-8", timeout=300)
            envelope, problems = handle_result(done.returncode, done.stdout, done.stderr, max_cost_usd=0.25)
            show.value("exit code", done.returncode)
            show.value("result", (envelope or {}).get("result", "")[:300])
            show.value("total_cost_usd", (envelope or {}).get("total_cost_usd"))
            show.value("problems", problems or "none")
        except (OSError, subprocess.TimeoutExpired) as error:
            show.note(f"The real run did not complete: {error}")

    # ----------------------------------------------------------------- 10 --
    show.step("10. Thirty envelopes: set the caps from your own log")
    # The gate in step 5 judges ONE run. Append every envelope to a log and the
    # same JSON answers the questions about the job as a whole: what a run
    # costs, which runs went wrong quietly, and which caps to set. The log here
    # is invented: the review job ran once per push, must run the tests (so it
    # must call Bash), and had no caps (neither limit is on by default). Beside
    # each envelope it keeps tool_calls: the tool_use blocks in that run's
    # stream-json events, counted by name. The envelope itself does not list
    # them, so this job ran with stream-json and kept its `result` line.
    log = json.loads((DATA / "04_run_log.json").read_text(encoding="utf-8"))
    runs = log["runs"]
    show.note("SIMULATED: a made-up log of one review job. Field names are the documented ones; "
              "tool_calls is our own summary; the numbers are not measurements.")

    # Money first. total_cost_usd on a run that resumed a session (Claude Code
    # v2.1.277 or later) includes what the session had already spent, so adding
    # up the column counts that part twice. A run's OWN cost is its total minus
    # the previous total of the same session id. A total of 0 is a run that does
    # not know its cost (see below), so it must not turn into a negative amount.
    session_total: dict[str, float] = {}
    for run in runs:
        envelope = run["stdout"]
        session, total = envelope["session_id"], envelope["total_cost_usd"]
        earlier = session_total.get(session, 0.0)
        run["own_cost"] = max(0.0, total - earlier)
        session_total[session] = max(total, earlier)
        run["turns"] = envelope["num_turns"]
        _, run["problems"] = handle_result(run["exit_code"], json.dumps(envelope), "", schema=schema)
    column_sum = sum(run["stdout"]["total_cost_usd"] for run in runs)
    spent = sum(run["own_cost"] for run in runs)
    show.value("sum of the column", f"{column_sum:.2f} USD")
    show.value("spend by session",
               f"at least {spent:.2f} USD  (a resumed run repeats its session's earlier spend)")

    # The mean hides the story: look at the middle, the tail and the largest.
    def nearest_rank(values: list[float], q: float) -> float:
        return sorted(values)[max(0, math.ceil(q * len(values)) - 1)]
    costs = [run["own_cost"] for run in runs if run["stdout"]["total_cost_usd"]]   # known costs only
    rows = []
    for label, values, form in [
            ("turns", [run["turns"] for run in runs], "{:.0f}"),
            ("seconds", [run["stdout"]["duration_ms"] / 1000 for run in runs], "{:.0f}"),
            ("own cost, USD", costs, "{:.2f}")]:
        rows.append([label] + [form.format(v) for v in (
            nearest_rank(values, 0.5), nearest_rank(values, 0.9), max(values))])
    show.table(rows, headers=["per run", "median", "p90", "largest"])
    typical = nearest_rank(costs, 0.5)
    runaways = [run for run in runs if run["own_cost"] > 4 * typical]
    for run in runaways:
        print(f"    runaway: run {run['run']}, {run['turns']} turns, {run['own_cost']:.2f} USD, "
              f"{run['own_cost'] / spent:.0%} of all spend; gate: "
              + ("; ".join(run["problems"]) or "ACCEPT"))

    # Three kinds of run that no cost chart shows:
    #   - a failed run. After a crash of Claude Code the final
    #     error_during_execution result may carry zeroed cost fields. Zero there
    #     means "unknown", not "free": a run that fails midway has spent tokens.
    #   - a run that exits 0, says success, returns valid output and did nothing.
    #     The turn count does not find it. With --json-schema, Claude Code adds a
    #     tool named StructuredOutput and the model hands in its answer by calling
    #     it, again if the first try does not match the schema. So even a run that
    #     opened no file has a tool call. Ask for the tool the job cannot do
    #     without, here Bash for the tests. (That proves little on its own: some
    #     command ran, not necessarily the tests.)
    #   - a run that left no envelope (killed, or never started). Nothing in the
    #     log can show it; only the list of triggers can. Count both.
    needed = "Bash"
    quiet = [run for run in runs if not run["problems"] and needed not in run["tool_calls"]]
    no_cost = [run["run"] for run in runs if not run["stdout"]["total_cost_usd"]]
    missing = sorted(set(range(1, log["triggered"] + 1)) - {run["run"] for run in runs})
    show.value("failed, cost unknown", f"run {no_cost} reports 0 USD")
    show.value("accepted, did nothing",
               f"runs {[run['run'] for run in quiet]}: exit 0, valid output, no {needed} call")
    for run in quiet:
        print(f"    run {run['run']}: turns {run['turns']}, tool calls {run['tool_calls']}")
    show.value("no envelope at all", f"run {missing}: {log['triggered']} pushes, {len(runs)} envelopes")

    # Now the caps. A useful run passed the gate and called Bash. For each
    # candidate cap, count the ordinary useful runs it would have cut off and
    # the spend it would have saved on the runaways. Two approximations: cost is
    # spread evenly over the turns, and a budget stops exactly at the cap. Really
    # the reply that reaches the budget still completes and is paid for, so spend
    # passes it a little. --max-budget-usd counts a run's own spend, not the
    # totals restored from earlier runs of the session. And the documentation does
    # not say whether num_turns counts exactly what --max-turns counts: compare
    # the two on one capped run of your own.
    useful = [run for run in runs if not run["problems"] and needed in run["tool_calls"]]
    ordinary = [run for run in useful if run not in runaways]
    rows, chosen = [], {}
    for flag, key, caps in [("--max-turns", "turns", (5, 8, 12, 20)),
                            ("--max-budget-usd", "own_cost", (0.20, 0.50, 1.00))]:
        for cap in caps:
            over = [run for run in runs if run[key] > cap]
            saved = sum(run["own_cost"] * (1 - cap / run[key]) for run in over if run in runaways)
            cut = sum(run in ordinary for run in over)
            if cut == 0:
                chosen.setdefault(flag, cap)
            shown = cap if key == "turns" else f"{cap:.2f}"
            rows.append([f"{flag} {shown}", cut, sum(run in runaways for run in over), f"{saved:.2f} USD"])
    show.table(rows, headers=["cap", "ordinary runs cut", "runaways cut", "saved on runaways"])
    turn_cap, cost_cap = chosen.get("--max-turns", math.inf), chosen.get("--max-budget-usd", math.inf)
    lost = [run["run"] for run in runaways if run in useful]
    price = (f"A good cap has a price too: the gate accepted run {lost}, and the cap gives up that review. "
             "Read such a run before you decide whether it was a loop or a large change." if lost else "")
    show.say(f"""
        Rule: the smallest cap in the table that cuts no ordinary run, here
        {turn_cap} turns and {cost_cap:.2f} USD. A cap that is too low is not a saving: the
        run is paid for up to the cap and delivers no review. {price}
        Leave some room above the largest ordinary run, and set the caps again
        when the prompt, the model or the size of the repository changes.
    """)

    # A cap stops the run; the gate still has to judge what came out. Add the two
    # checks this log taught us. Compare the run's OWN cost with the limit:
    # handle_result(max_cost_usd=...) sees total_cost_usd, which on a resumed run
    # includes the session's earlier spend.
    before = [run for run in runs if not run["problems"]]
    after = [run for run in before if run["own_cost"] <= cost_cap and needed in run["tool_calls"]]
    show.value("gate from step 5", f"accepts {len(before)} of {len(runs)}")
    show.value("plus cost and Bash call", f"accepts {len(after)} of {len(runs)}")
    show.value("cost per useful run",
               f"{spent / len(useful):.2f} USD for {len(useful)} useful runs; the median run costs {typical:.2f} USD")

    # One log file is enough for one job. With many jobs and people, let Claude
    # Code export its own records (OpenTelemetry). Two things to know first.
    # Prompt text stays out of the export unless somebody opts in, for example
    # with OTEL_LOG_USER_PROMPTS=1 (lesson 11.2). And a run exports in batches: a
    # run that is killed loses the batch still waiting, so keep the envelope too.
    show.say("""
        Next: CLAUDE_CODE_ENABLE_TELEMETRY=1 plus an exporter sends cost, token and
        tool-call records to a collector (lessons 11.1 to 11.3; prompt text is
        opt-in); lesson 16.2 reads such an export for a whole team. Lesson 16.4
        chooses where an unattended job runs (cloud schedule, CI, your own machine)
        and gives it a goal, a stop rule and a result contract.
    """)

    show.takeaways([
        "Headless is the same agent with no one to answer prompts: decide permissions up front. "
        "--allowedTools pre-approves; --tools and --disallowedTools restrict.",
        "text for people, json for one machine-readable result, stream-json (with --verbose "
        "and --include-partial-messages) for live progress and observability.",
        "Check in order: exit code, result subtype, permission_denials, then the PRESENCE of "
        "structured_output before you read it.",
        "In a stream, select the result line by type and ignore line types you do not know.",
        "session_id links multi-step automation; --no-session-persistence makes a run impossible to resume.",
        "--bare gives reproducible CI behaviour at the price of dropping project context "
        "(CLAUDE.md, skills, hooks, MCP servers).",
        "Verify unattended work with tests, hooks or a diff review, never with the model's own claim.",
        "Keep every envelope: set --max-turns and --max-budget-usd from the log, flag runs that "
        "never called the tool the job needs, and compare the number of envelopes with the number of triggers.",
    ])

    # TRY THIS
    # --------
    # 1. Add a line {"type": "rate_limit_event"} anywhere in
    #    data/04_stream_run.ndjson (a copy is fine) and rerun: the parser reports
    #    it as skipped instead of crashing. Then add a line that is not JSON.
    # 2. In OFFLINE_REVIEW_JSON near the top, change "low" to "minor" and run
    #    with --offline: the scripted answer no longer matches the schema's enum,
    #    structured_output is left out, and step 6 rejects the run with a clear message.
    # 3. In step 4, remove "--include-partial-messages" from the argument list:
    #    no stream_event lines arrive, the text is printed in one piece from the
    #    assistant line, and "deltas == result text" turns False (nothing streamed).
    # 4. On the local model, delete "--resume", session_id from step 7's second
    #    argument list: the second step starts a new conversation and no longer
    #    knows which findings "your findings" means.
    # 5. In step 10, put a 3 into the tuple of turn caps: the table shows how many
    #    reviews a cap that looks thrifty would have cut off. Then give run 22 in
    #    data/04_run_log.json 9 turns and 0.31 USD: what is left to save?


if __name__ == "__main__":
    run_lesson(main)
