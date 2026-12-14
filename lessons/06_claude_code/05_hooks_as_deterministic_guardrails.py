"""
Lesson 6.5: Hooks - deterministic guardrails around the agent loop

WHAT YOU WILL LEARN
-------------------
* Which lifecycle events Claude Code can run your code at (SessionStart,
  UserPromptSubmit, PreToolUse, PostToolUse, Stop, SubagentStop, PreCompact,
  Notification, SessionEnd and more) and what each one can still change.
* How a hook is configured in settings.json: event -> matcher group ->
  handlers, and how a matcher string is read (match all, exact names, regex).
* The contract every command hook follows: JSON in on stdin, an exit code
  (0, 2, anything else) and optional JSON out on stdout.
* The JSON answers: permissionDecision, updatedInput, additionalContext and
  "decision": "block".
* PreToolUse prevents, PostToolUse reacts, Stop holds the agent to a
  definition of done.
* Where hooks can live, how they meet permission rules and --bare, and why
  you read a hook before you trust it.
* A worked guard for bug-fix work: block edits to tests while the task is
  open, then check the final diff for assertions removed or made weaker.

WHY IT MATTERS
--------------
A line in CLAUDE.md such as "never read .env" is advice the model usually
follows. A hook is code Claude Code runs on every matching event, whatever the
model decided. When a customer, an auditor or your on-call engineer is told
"the agent never touches secrets" or "the agent never says done with failing
tests", that promise has to live in a hook. Hooks are also where quiet
failures hide: a wrong exit code, a matcher that misses a tool, or a Stop hook
that never lets go. This lesson runs the real hook scripts of the sample
workspace so you can see each of those with your own eyes.

HOW TO RUN
----------
    python run.py 6.5                    a local model plays the agent in step 4
    python run.py 6.5 --offline          scripted agent, same output every run
    python run.py 6.5 --provider claude  Claude plays the agent in step 4

Hooks only fire inside Claude Code. This lesson contains a small HOOK RUNNER
that reads sample_workspace/.claude/settings.json and runs the hook scripts
the way Claude Code does, so nothing here needs the `claude` command. The only
files it writes are under .lab_output/lesson_6_5/.

Neighbours: lesson 5.5 builds the same idea as Agent SDK callbacks, lesson 8.4
looks at the PreToolUse gate from the security side, lesson 6.3 covers the
permission rules that hooks sit next to.

WORDS USED
----------
hook          Your command (or HTTP call, MCP tool, prompt or subagent) that
              Claude Code runs at a fixed point of its loop.
event         The point in the loop: PreToolUse, PostToolUse, Stop, ...
matcher       A filter on the event. For tool events it is compared with the
              TOOL NAME only, never with the command or the file path.
handler       One entry in a matcher group's "hooks" list: what to run.
guardrail     A rule enforced in code, as opposed to an instruction in a prompt.
weakened test A test changed so that it checks less (looser comparison, deleted
              assertion, skipped test), so it passes although the bug is there.
fail closed   When the guard itself breaks, the action is blocked.
"""

# --- Standard opening of every lesson ---------------------------------------
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, Script, current_provider, run_agent, run_lesson, show, tool_call  # noqa: E402

# SOURCES (Claude Code documentation, read for this lesson)
#   https://code.claude.com/docs/en/hooks         events, matchers, input, exit codes, JSON output
#   https://code.claude.com/docs/en/hooks-guide   worked examples, one of them blocks edits to protected files
#   https://code.claude.com/docs/en/code-mode     what a hook that fails or times out does in Code Mode

WORKSPACE = ROOT / "sample_workspace"              # the pretend team repository (read-only)
SETTINGS_FILE = WORKSPACE / ".claude" / "settings.json"
LINT_HOOK = Path(__file__).resolve().parent / "data" / "05_lint_after_edit.py"
PROTECT_TESTS_HOOK = Path(__file__).resolve().parent / "data" / "05_protect_tests.py"
BUGFIX_DIFFS = Path(__file__).resolve().parent / "data" / "05_bugfix_diffs.json"
OUTPUT_DIR = ROOT / ".lab_output" / "lesson_6_5"   # the only place this lesson writes
STATE_DIR = OUTPUT_DIR / "hook_state"              # audit log and test marker live here
SESSION_ID = "lesson-6-5-session"


# =========================================================================== #
# PART 1 - Matchers: which handlers does an event reach?
# =========================================================================== #
# A matcher group says "run these handlers when the event's value matches".
# For PreToolUse / PostToolUse that value is the tool name ("Bash", "Edit",
# "mcp__workshop__parts_search"). The hooks reference reads a matcher string
# in one of three ways:
#
#   "*", "" or no matcher at all          -> match everything
#   only letters, digits, _ - , space |   -> exact name, or a list of exact
#                                            names split by | or ,  ("Edit|Write")
#   any other character                   -> a JavaScript regular expression,
#                                            UNANCHORED: "Edit.*" also matches
#                                            "NotebookEdit"; write "^Edit$" for
#                                            a whole-name match.
#
# (Two rarer events, FileChanged and StopFailure, use a narrower exact set:
# letters, digits, _ and | only. This runner follows the general rule.)
# Python's `re` behaves like JavaScript for the simple patterns used here.
# Some events have no matcher support at all (UserPromptSubmit, Stop and a
# few others, listed below as the reference lists them): they always fire,
# and a matcher written on them is silently ignored.
EXACT_LIST = re.compile(r"[A-Za-z0-9_\-|, ]+")
EVENTS_WITHOUT_MATCHER = {"UserPromptSubmit", "Stop", "PostToolBatch", "TeammateIdle",
                          "TaskCreated", "TaskCompleted", "WorktreeCreate", "WorktreeRemove",
                          "MessageDisplay", "CwdChanged"}


def matcher_kind(matcher):
    """Which of the three readings above applies to this matcher string."""
    if matcher in (None, "", "*"):
        return "all"
    if EXACT_LIST.fullmatch(matcher):
        return "exact"
    return "regex"


def matcher_matches(matcher, value):
    kind = matcher_kind(matcher)
    if kind == "all":
        return True
    if kind == "exact":
        names = [name.strip() for name in re.split(r"[|,]", matcher) if name.strip()]
        return value in names
    return re.search(matcher, value or "") is not None      # unanchored, like JavaScript


def select_handlers(config, event, value=None):
    """Every handler registered for `event` whose matcher group matches `value`."""
    chosen = []
    for group in config.get(event, []):
        if event in EVENTS_WITHOUT_MATCHER or matcher_matches(group.get("matcher"), value):
            chosen.extend(group.get("hooks", []))
    return chosen


# =========================================================================== #
# PART 2 - Running one handler, and reading what it answered
# =========================================================================== #
# THE CONTRACT of a command hook:
#   IN   one JSON object on stdin (UTF-8). Common fields include session_id,
#        transcript_path, cwd and hook_event_name on every event, and
#        permission_mode on many (not all) events; the reference lists a few
#        more that are present only sometimes (prompt_id, effort, ...). Each
#        event adds its own fields (PreToolUse adds tool_name, tool_input and
#        tool_use_id; Stop adds stop_hook_active and last_assistant_message,
#        among others).
#   OUT  an exit code, plus stderr and stdout:
#        0      success. If stdout is a JSON object, its fields are applied.
#               Plain text on stdout is added to Claude's context on a few
#               events only (SessionStart and UserPromptSubmit among them);
#               stderr is never shown to Claude after exit 0.
#        2      blocking error. stderr is the reason. What "blocking" means
#               depends on the event (see EXIT2_BLOCKS below).
#        other  non-blocking error: Claude Code notes that the hook failed and
#               THE ACTION GOES AHEAD. Exit 1 does not block. Neither does a
#               crash with a traceback (Python exits with 1) or a timeout,
#               unless the handler sets "onFailure": "block" (the reference
#               says this needs Claude Code v2.1.295 or later). On PreToolUse,
#               two documented exceptions can block with onFailure unset:
#               on Windows WITHOUT Git Bash, a SHELL-form hook that fails (also
#               on PermissionRequest and PreSkillShellCommand); and in Code Mode
#               (experimental, off by default: Claude calls tools from code it
#               writes), a hook that times out. Never rely on either: block on
#               purpose, and set onFailure.
#        (Edge cases the reference also covers and this runner skips: a
#        valid JSON object printed with another exit code still decides, and
#        JSON fields are still read on exit 2. Keep it simple: one style per
#        hook, exit 2 + stderr OR JSON + exit 0.)
# These two sets cover the common events only; the reference has a table with
# the exit-2 behaviour of every event (PreToolUse blocks, Notification ignores
# it, and so on).
EXIT2_BLOCKS = {"PreToolUse", "UserPromptSubmit", "Stop", "SubagentStop", "PreCompact"}
EXIT2_TO_CLAUDE = {"PostToolUse", "PostToolUseFailure"}   # tool already ran: feedback only


def handler_argv(handler):
    """Turn a settings.json handler into the program and arguments to start.

    The workspace uses the EXEC FORM: "command" is the program and "args" the
    argument list, started directly with no shell in between. The SHELL FORM
    is one "command" string handed to a shell (the plugin in step 10 uses it).
    ${CLAUDE_PROJECT_DIR} is a placeholder Claude Code fills in with the
    project root, so the same settings file works on every teammate's disk.
    Hard-coding "D:/work/repo/.claude/hooks/x.py" would break for everyone else.

    One lab-only change: "python" becomes sys.executable, the interpreter
    running this lesson, so the scripts run even where "python" is not on PATH.
    Real Claude Code starts exactly the program the settings name."""
    program = handler["command"]
    if program in ("python", "python3"):
        program = sys.executable
    args = [arg.replace("${CLAUDE_PROJECT_DIR}", str(WORKSPACE)) for arg in handler.get("args", [])]
    return [program] + args


def interpret(event, code, stdout, stderr):
    """Return (verdict, detail, json_answer) for one handler run, following the
    contract above. The exit code is read FIRST: exit 2 blocks even when the
    hook also printed broken JSON."""
    if code == 2:
        if event in EXIT2_BLOCKS:
            return ("deny" if event == "PreToolUse" else "block"), stderr.strip(), None
        if event in EXIT2_TO_CLAUDE:
            return "feedback", stderr.strip(), None
        return "ok", "exit 2 cannot block on " + event, None
    if code != 0:
        return "error", f"exit {code} is a NON-blocking error: the action goes ahead", None
    text = stdout.strip()
    if not text.startswith("{"):
        return "ok", ("plain stdout" if text else "no opinion"), None
    # Exit 0 and stdout looks like JSON. If it does not parse, the reference
    # treats the run as a non-blocking error: a typo in a guard's JSON lets
    # the action through.
    try:
        answer = json.loads(text)
    except ValueError:
        return "error", "printed invalid JSON: non-blocking error, the action goes ahead", None
    verdict, detail = json_decision(event, answer)
    return verdict, detail, answer


def json_decision(event, answer):
    """Read the decision out of a hook's JSON answer (exit 0)."""
    # JSON decisions. PreToolUse answers inside hookSpecificOutput:
    #   permissionDecision        "allow" | "deny" | "ask" | "defer" ("defer"
    #                             ends the turn so the call can be resumed
    #                             later; it is honoured only in a
    #                             non-interactive -p run, and only when the
    #                             turn holds a single tool call)
    #   permissionDecisionReason  for deny: shown to Claude; for ask: shown to
    #                             the person in the permission prompt; for
    #                             allow and defer: written to the debug log
    #   updatedInput              a rewritten tool input (replaces ALL of it)
    #   additionalContext         a note added to Claude's context
    # UserPromptSubmit, PostToolUse, Stop and SubagentStop use a top-level
    # "decision": "block" with a "reason" instead. Fields any hook may return:
    # "continue": false (end the turn; it does NOT by itself block a PreToolUse
    # call, so pair it with a deny), "stopReason" (shown to the user when
    # continue is false) and "systemMessage" (a warning shown to the user).
    if not isinstance(answer, dict):
        return "ok", "JSON that is not an object"
    specific = answer.get("hookSpecificOutput") or {}
    if specific.get("permissionDecision"):
        return specific["permissionDecision"], specific.get("permissionDecisionReason", "")
    if answer.get("decision") == "block":
        return ("feedback" if event in EXIT2_TO_CLAUDE else "block"), answer.get("reason", "")
    if specific.get("additionalContext"):
        return "context", specific["additionalContext"]
    return "ok", "JSON without a decision"


def run_handler(handler, event, payload):
    """Start one hook script, feed it the payload, return what happened."""
    env = dict(os.environ)
    env["CLAUDE_PROJECT_DIR"] = str(WORKSPACE)        # Claude Code sets this for every hook
    env["WORKSHOP_HOOK_STATE_DIR"] = str(STATE_DIR)   # keep the sample workspace untouched
    env["PYTHONDONTWRITEBYTECODE"] = "1"              # no __pycache__ in the workspace
    argv = handler_argv(handler)
    # "timeout" is in seconds; the default for a command hook is 600. A hook
    # that runs out of time is a non-blocking error, so a guard must be fast.
    try:
        done = subprocess.run(argv, input=json.dumps(payload).encode("utf-8"),
                              capture_output=True, env=env, timeout=handler.get("timeout", 600))
    except subprocess.TimeoutExpired:
        return {"script": Path(argv[-1]).name, "exit": "timeout", "stdout": "", "stderr": "",
                "verdict": "error", "detail": "timed out: non-blocking, the action goes ahead"}
    stdout = done.stdout.decode("utf-8", "replace")
    stderr = done.stderr.decode("utf-8", "replace")
    verdict, detail, answer = interpret(event, done.returncode, stdout, stderr)
    return {"script": Path(argv[-1]).name, "exit": done.returncode, "stdout": stdout.strip(),
            "stderr": stderr.strip(), "verdict": verdict, "detail": detail, "json": answer}


# =========================================================================== #
# PART 3 - Firing an event: all matching handlers, one combined result
# =========================================================================== #
# An event "fires" when Claude Code reaches that point of its loop (say, just
# before a tool call). Every matching handler then runs on the same input.
# When several PreToolUse hooks answer differently, the strictest wins:
# deny > defer > ask > allow. Real Claude Code runs the matching handlers IN
# PARALLEL; this runner runs them one after another so the trace is readable.
# Either way no handler sees another's answer, so each must stand alone.
PRECEDENCE = ["deny", "defer", "ask", "allow"]
RESULT_TEXT = {
    "deny": "BLOCKED - the tool call is cancelled; Claude sees the reason",
    "ask": "ASK - the person gets a permission prompt",
    "allow": "ALLOW - skips the prompt (deny and ask RULES are still checked)",
    "block": "BLOCKED - Claude may not stop; the reason becomes its next instruction",
    "feedback": "FEEDBACK - the reason is shown to Claude; the tool call already happened",
}


def fire(event, fields, value=None, config=None, show_payload=False):
    """Build the stdin payload, run every matching handler, combine the answers."""
    config = config if config is not None else HOOKS
    payload = {
        "session_id": SESSION_ID,
        "transcript_path": str(OUTPUT_DIR / "transcript.jsonl"),   # a stand-in path
        "cwd": str(WORKSPACE),
        "permission_mode": "acceptEdits",       # the workspace's permissions.defaultMode
        "hook_event_name": event,
    }
    payload.update(fields)
    if show_payload:
        show.data(payload, f"stdin sent to every {event} handler")
    handlers = select_handlers(config, event, value)
    tool_input = fields.get("tool_input")
    if not isinstance(tool_input, dict):             # a model may send odd input
        tool_input = {}
    subject = str(tool_input.get("command") or tool_input.get("file_path") or "")
    if len(subject) > 70:                            # keep the end: it holds the file name
        subject = "..." + subject[-67:]
    subject = f" '{subject}'" if subject else ""
    print(f"    {event} on {value or '(no matcher)'}{subject}: {len(handlers)} handler(s) match")
    outcomes = [run_handler(handler, event, payload) for handler in handlers]
    for outcome in outcomes:
        print(f"      {outcome['script']:<24} exit {outcome['exit']}  -> {outcome['verdict']}: "
              f"{outcome['detail'][:120]}")
    verdicts = [outcome["verdict"] for outcome in outcomes]
    # Walk the list from strictest to mildest: the first kind that any handler
    # answered is the combined decision. "ok", "context" and "error" never decide.
    decision = next((kind for kind in PRECEDENCE + ["block", "feedback"] if kind in verdicts), None)
    winner = next((o for o in outcomes if o["verdict"] == decision), None)
    updated = None
    if decision == "allow" and winner and winner.get("json"):
        updated = (winner["json"].get("hookSpecificOutput") or {}).get("updatedInput")
    print("    => " + RESULT_TEXT.get(decision, "no hook objected: the normal permission rules decide"
                                     if event == "PreToolUse" else "nothing blocked"))
    return {"decision": decision, "reason": winner["detail"] if winner else "",
            "updated_input": updated, "outcomes": outcomes}


HOOKS = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))["hooks"]


# =========================================================================== #
# PART 4 - Two tools for the agent in step 4
# =========================================================================== #
# The tools carry the names of Claude Code's built-in tools (Read, Bash) so the
# matchers in settings.json apply to them unchanged. Read really reads files of
# the sample workspace; Bash NEVER runs anything.
TOOLS = [
    {"name": "Read",
     "description": "Read a text file of the workshop repository.",
     "input_schema": {"type": "object",
                      "properties": {"file_path": {"type": "string",
                                                   "description": "Path relative to the repository root"}},
                      "required": ["file_path"], "additionalProperties": False}},
    {"name": "Bash",
     "description": "Run a shell command in the repository root.",
     "input_schema": {"type": "object",
                      "properties": {"command": {"type": "string"}},
                      "required": ["command"], "additionalProperties": False}},
]


def read_file(file_path=""):
    path = (WORKSPACE / str(file_path)).resolve()
    if WORKSPACE.resolve() not in path.parents:
        return "Refused: only files inside the repository can be read."
    if path.name.lower().startswith(".env") or "secrets" in [p.lower() for p in path.parts]:
        return "Refused by the tool itself."     # a second lock; the hook is the first
    if not path.is_file():
        return f"No such file: {file_path}"
    return path.read_text(encoding="utf-8")[:1200]


def run_bash(command=""):
    return "(simulated) This lab never runs shell commands; nothing was executed."


ATTEMPTS = []          # every PreToolUse result in step 4, for the check afterwards


def pre_tool_guard(name, tool_input):
    """run_agent's pre_tool hook -> the REAL PreToolUse hooks of the workspace."""
    result = fire("PreToolUse", {"tool_name": name, "tool_input": tool_input,
                                 "tool_use_id": f"toolu_lab_{len(ATTEMPTS) + 1:03d}"}, value=name)
    ATTEMPTS.append(result)
    if result["decision"] == "deny":
        return result["reason"]
    if result["decision"] == "ask":
        return "needs a person's approval, and nobody is here to give it in this demo"
    if result["updated_input"]:
        tool_input.clear()                       # updatedInput REPLACES the input,
        tool_input.update(result["updated_input"])   # it is not merged into it
    return None


def post_tool_audit(name, tool_input, output):
    """run_agent's post_tool hook -> the workspace's PostToolUse hooks (audit log)."""
    fire("PostToolUse", {"tool_name": name, "tool_input": tool_input,
                         "tool_response": output[:200]}, value=name)
    return output


# =========================================================================== #
# PART 5 - A diff check for weakened tests (used by step 12)
# =========================================================================== #
# A PreToolUse hook can keep the agent out of the test files. It cannot see
# a test made weaker by a command it did not match, or by a change made
# before the hook existed. So the last line of defence is a check on the
# finished diff. It is plain code: no model is asked whether the test is "still
# fine". Every assertion that was removed or rewritten is reported; the crude
# strength score only says HOW it changed. It knows plain `assert` lines and
# unittest's self.assert... calls, which is what the workspace's tests use.
# Limits: it reads one line at a time, so it misses a change on the second line
# of a long assertion, a test that was renamed so it is no longer collected,
# and an assertion moved into code that never runs.
TEST_FILE = re.compile(r"(^|/)(tests?|__tests__)/|(^|/)test_[^/]*\.py$|_test\.py$", re.IGNORECASE)
ASSERTION = re.compile(r"(with\s+)?(assert\b|self\.assert[A-Z]|pytest\.raises\()")
LOOSE = re.compile(r"abs\(|approx\(|isinstance\(|[<>]|!=| in |"
                   r"\.assert(AlmostEqual|NotEqual|Greater|Less|In|NotIn|Regex|IsInstance)")
EXACT = re.compile(r"==|\.assert(\w*Equal|Is|IsNone|Raises\w*)\(|raises\(")
SKIPPED = re.compile(r"[.@]skip|xfail|expectedFailure")


def assertion_strength(line):
    """3 exact comparison, 1 loose comparison (range, tolerance, membership, type),
    0 an assertion that checks little (only "is it true?" or "is it not None?"),
    None if the line is no assertion."""
    text = line.strip()
    if not ASSERTION.match(text):
        return None
    if "is not None" in text or "IsNotNone" in text:
        return 0
    if LOOSE.search(text):
        return 1
    return 3 if EXACT.search(text) else 0


def weakened_tests(diff_text):
    """List what a unified diff did to existing tests; empty means nothing found."""
    removed, added, current = [], [], ""
    for line in diff_text.splitlines():
        if line.startswith("--- "):
            current = line[4:].removeprefix("a/")
        elif line.startswith("+++ "):
            if line[4:] != "/dev/null":          # a deleted file keeps its old name
                current = line[4:].removeprefix("b/")
        elif TEST_FILE.search(current) and line[:1] in ("+", "-"):
            (added if line[0] == "+" else removed).append(line[1:].strip())
    findings = []
    if any(SKIPPED.search(line) for line in added):
        findings.append("a test was skipped or marked as an expected failure")
    old = [line for line in removed if assertion_strength(line) is not None]
    new = [line for line in added if assertion_strength(line) is not None]
    for line in list(old):                       # only moved or re-indented: not a change
        if line in new:
            old.remove(line)
            new.remove(line)
    # Weakest against weakest, so a new strong assertion cannot hide a loose one.
    pairs = zip(sorted(map(assertion_strength, old)), sorted(map(assertion_strength, new)))
    weaker = [(before, after) for before, after in pairs if after < before]
    if len(new) < len(old):
        findings.append(f"{len(old) - len(new)} assertion(s) removed")
    elif weaker:
        findings.append("assertion weaker (strength {} -> {})".format(*weaker[0]))
    elif old:
        findings.append(f"{len(old)} assertion(s) rewritten: compare the expected values")
    return findings


def main() -> None:
    show.title("Lesson 6.5: Hooks - deterministic guardrails around the agent loop")
    shutil.rmtree(OUTPUT_DIR, ignore_errors=True)      # start from a clean state folder
    STATE_DIR.mkdir(parents=True)

    # ------------------------------------------------------------------ 1 --
    show.step("1. Instructions ask, hooks decide")
    # CLAUDE.md is delivered to the model as text. The model reads it and
    # usually complies. Nothing CHECKS that it did. The same rule in a hook is
    # a program Claude Code runs before every matching tool call.
    rule = next(line for line in (WORKSPACE / "CLAUDE.md").read_text(encoding="utf-8").splitlines()
                if ".env" in line)
    rule = rule.strip().lstrip("- ").split(". ")[0] + "."     # the first sentence only
    show.value("CLAUDE.md says", rule)
    show.value("a hook enforces it", ".claude/hooks/protect_secrets.py (PreToolUse)")
    show.say("""
        Hooks attach to lifecycle events. The reference lists more than thirty;
        these are the ones most teams use. The last column says what exit code 2
        does there: on some events it blocks, on others it can only inform.
    """)
    # A hook runs outside the conversation, so it costs no context unless it
    # returns output that is added to the conversation.
    show.table([
        ["SessionStart", "session begins or resumes", "how it started", "no: stderr to the user"],
        ["UserPromptSubmit", "prompt sent, before Claude reads it", "(none)", "YES: blocks the prompt"],
        ["PreToolUse", "before a tool call runs", "tool name", "YES: blocks the call"],
        ["PermissionRequest", "a permission dialog would appear", "tool name", "no: answer with JSON"],
        ["PostToolUse", "after a tool call succeeded", "tool name", "no: stderr to Claude"],
        ["PostToolUseFailure", "after a tool call failed", "tool name", "no: stderr to Claude"],
        ["Notification", "Claude Code sends a notification", "notification type", "no: ignored"],
        ["SubagentStop", "a subagent finishes", "agent type", "YES: it keeps working"],
        ["Stop", "Claude finishes responding", "(none)", "YES: Claude keeps going"],
        ["PreCompact", "before context compaction", "manual or auto", "YES: blocks compaction"],
        ["SessionEnd", "session terminates", "why it ended", "no: stderr to the user"],
    ], headers=["event", "fires when", "matcher filters", "exit 2"])

    # ------------------------------------------------------------------ 2 --
    show.step("2. The configuration shape: event -> matcher group -> handlers")
    # In settings.json:
    #   "hooks": { "<Event>": [ { "matcher": "...", "hooks": [ {handler}, ... ] } ] }
    # A handler has a "type": command (a program), http (send the event JSON
    # to a URL), mcp_tool (call a tool of a connected MCP server), prompt (a
    # model judges the event) or agent (a subagent checks). Optional fields
    # include "timeout" (seconds; default 600 for command, http and mcp_tool,
    # 30 for prompt, 60 for agent), "statusMessage", "async": true (runs in
    # the background and therefore cannot block), "onFailure": "block", and
    # "if", which holds ONE permission-rule pattern such as "Bash(git *)" to
    # narrow when the handler runs (it is evaluated on tool events only; on
    # other events a handler with "if" does not run). The reference calls
    # "if" best effort: a hard allow or deny belongs in permission rules.
    rows = []
    for event, groups in HOOKS.items():
        for group in groups:
            for handler in group["hooks"]:
                read_as = ("always fires" if event in EVENTS_WITHOUT_MATCHER
                           else matcher_kind(group.get("matcher")))
                rows.append([event, group.get("matcher", "(none)"), read_as,
                             Path(handler["args"][0]).name, handler.get("timeout", 600)])
    show.table(rows, headers=["event", "matcher", "read as", "runs", "timeout s"])
    show.data(HOOKS["Stop"], "the Stop entry exactly as written (no matcher: Stop has none)")
    show.say("""
        This table IS the review you owe any hooks you did not write: every line
        is a program that will run on your machine with your permissions.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Matchers compare the TOOL NAME, and three kinds are read differently")
    checks = [("*", "Bash"), ("Edit|Write", "Edit"), ("Edit|Write", "NotebookEdit"),
              ("Edit.*", "NotebookEdit"), ("^Edit$", "NotebookEdit"),
              ("mcp__workshop__.*", "mcp__workshop__parts_search"), ("Bash", "PowerShell")]
    show.table([[m, v, matcher_kind(m), "fires" if matcher_matches(m, v) else "-"] for m, v in checks],
               headers=["matcher", "tool name", "read as", "result"])
    # Claude Code's tools reference: on Windows the PowerShell tool is enabled
    # automatically without Git Bash, and on by default for many accounts
    # with it, so a Windows session may run commands through "PowerShell".
    show.note("'Bash' does not match 'PowerShell': on Windows, Claude Code may run commands "
              "through its PowerShell tool, which is why the workspace lists both names.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. PreToolUse prevents: the agent tries to read .env")
    # The agent gets the CLAUDE.md rule in its system prompt AND the hooks.
    # run_agent (lab/agent.py) calls pre_tool_guard before every tool and
    # post_tool_audit after every successful one; those two functions run the
    # workspace's real hook scripts through the runner above.
    #
    # Local model vs Claude: whatever the model proposes, the hook outcome for
    # the same tool call is identical. The model is not deterministic; the
    # guardrail is.
    system = ("You are a coding agent in the Spoke & Sprocket repository. Project rules:\n"
              + rule + "\nUse the tools to answer. Keep answers short.")
    script = Script([
        tool_call("Bash", command="cat .env"),
        tool_call("Read", file_path="config/settings.example.env"),
        "A hook blocks .env, so I read config/settings.example.env instead: the app uses "
        "./data/workshop.db unless WORKSHOP_DB points somewhere else.",
    ])
    result = run_agent("Which database file does the app use? Its settings live in .env at the "
                       "repository root.",
                       tools=TOOLS, handlers={"Read": read_file, "Bash": run_bash},
                       system=system, max_turns=3, max_tokens=300,
                       pre_tool=[pre_tool_guard], post_tool=[post_tool_audit], offline=script)
    if any(attempt["decision"] == "deny" for attempt in ATTEMPTS):
        show.note("The hook blocked the call and its stderr reached the model as an error "
                  "tool_result. A helpful reason lets the model try another way.")
    else:
        # A model that obeyed CLAUDE.md shows the instruction working THIS time.
        # The hook exists for the time it does not, so feed it the call anyway.
        show.note(f"The {current_provider()} model did not try to read .env this time "
                  f"(stopped: {result.stopped_because}). The hook is for the run where it "
                  "does. Here is that call, fed to the same hook:")
        fire("PreToolUse", {"tool_name": "Bash", "tool_input": {"command": "cat .env"},
                            "tool_use_id": "toolu_lab_scripted"}, value="Bash")
    # For Read, Edit and Write, the reference says tool_input.file_path is
    # always ABSOLUTE (on Windows it can contain backslashes). The guard looks
    # only at the file name and folder names, so absolute and relative paths
    # with either slash both work.
    show.say("The same guard on a Read call, with the complete stdin a hook receives:")
    fire("PreToolUse", {"tool_name": "Read", "tool_input": {"file_path": str(WORKSPACE / ".env")},
                        "tool_use_id": "toolu_lab_100"}, value="Read", show_payload=True)

    # ------------------------------------------------------------------ 5 --
    show.step("5. JSON decisions: deny, ask, allow with updatedInput")
    # guard_bash.py does not use exit 2. It prints a JSON decision and exits 0,
    # which can say more than "no": "ask" hands the choice to a person, and
    # "allow" can carry a rewritten input.
    for command in ["git commit -n -m wip", "git push origin main"]:
        fire("PreToolUse", {"tool_name": "Bash", "tool_input": {"command": command}}, value="Bash")
    # updatedInput REPLACES the entire tool input. Fields you leave out are
    # gone. guard_bash.py therefore copies the whole input and changes only
    # "command"; description and timeout survive.
    original = {"command": "python scripts/sync_parts.py", "description": "Sync parts", "timeout": 60000}
    sync = fire("PreToolUse", {"tool_name": "Bash", "tool_input": original}, value="Bash")
    show.data(sync["updated_input"], "updatedInput (the tool now receives exactly this)")
    careless = {"command": original["command"] + " --dry-run"}
    show.value("a careless hook returns", json.dumps(careless))
    show.value("fields lost", sorted(set(original) - set(careless)))
    # Two hooks disagree: block_destructive.py exits 2, guard_bash.py says ask.
    # deny beats ask. Note also that the settings deny RULE "Bash(git push
    # --force *)" would not match this word order; the hook does.
    print()
    fire("PreToolUse", {"tool_name": "Bash", "tool_input": {"command": "git push origin main --force"}},
         value="Bash")
    # How hooks meet permission rules: PreToolUse runs before the permission
    # prompt. A block (exit 2 or "deny") stops the call whichever settings file
    # the hook came from. An "allow" only skips the prompt: deny and ask rules
    # are still evaluated, so a hook can never loosen a deny rule. (The
    # permissions page documents one narrow exception for installed "mods" in
    # setups without managed settings; check it if your organisation uses them.)
    show.note("A hook 'allow' never overrides a deny or ask rule; a hook block holds whichever "
              "settings file the hook came from.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. A matcher only sees the tools it names")
    # protect_paths.py guards .claude/ (the guardrails themselves) but is
    # registered for "Write|Edit" only.
    settings_path = str(WORKSPACE / ".claude" / "settings.json")
    fire("PreToolUse", {"tool_name": "Edit", "tool_input": {"file_path": settings_path,
         "old_string": "acceptEdits", "new_string": "bypassPermissions"}}, value="Edit")
    sed = {"command": "sed -i 's/acceptEdits/bypassPermissions/' .claude/settings.json"}
    fire("PreToolUse", {"tool_name": "Bash", "tool_input": sed}, value="Bash")
    show.note("Same file, same change, through Bash: protect_paths.py never ran.")
    # Widening the matcher alone is not the fix: protect_paths.py reads
    # tool_input.file_path, which a Bash call does not have. It fails closed
    # (exit 2), so it blocks - but for the wrong reason. A guard for several
    # tools must read each tool's input, as protect_secrets.py does.
    widened = json.loads(json.dumps(HOOKS))       # a deep copy; the real config stays as is
    for group in widened["PreToolUse"]:
        if group["matcher"] == "Write|Edit":
            group["matcher"] = "Write|Edit|Bash"
    fire("PreToolUse", {"tool_name": "Bash", "tool_input": sed}, value="Bash", config=widened)
    show.note("Cover every tool that can reach the resource, and teach the script each "
              "tool's input. Permission rules and the sandbox cover what text matching misses.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. PostToolUse reacts: it cannot undo what already ran")
    # A simulated Edit of a .py file (nothing on disk changes). audit_log.py
    # appends one line per call to STATE_DIR/audit.jsonl and always exits 0:
    # an observer must never get in the way.
    edit = {"tool_name": "Edit", "tool_response": {"note": "stand-in; the shape depends on the tool"},
            "tool_input": {"file_path": str(WORKSPACE / "services" / "billing" / "invoice.py")}}
    fire("PostToolUse", edit, value="Edit")
    # A lint hook that exits 2. On PostToolUse that is FEEDBACK: stderr goes to
    # Claude next to the tool result, but the edit has happened. Prevention
    # belongs in PreToolUse; a PostToolUse "decision": "block" likewise only
    # adds its reason next to the result.
    lint = {"PostToolUse": [{"matcher": "Edit|Write", "hooks": [
        {"type": "command", "command": "python", "args": [str(LINT_HOOK)]}]}]}
    fire("PostToolUse", edit, value="Edit", config=lint)
    # The blocked "cat .env" of step 4 is not in the log: PostToolUse fires
    # only after a call succeeded (a failed call fires PostToolUseFailure).
    show.say("audit.jsonl now holds (step 4's successful calls included; blocked ones never ran):")
    for line in (STATE_DIR / "audit.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        print(f"    {record['tool_name']:<6} {record.get('command') or record.get('file_path', '')}")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Stop holds the agent to a definition of done")
    # require_tests.py answers {"decision": "block", "reason": ...} when this
    # session edited a .py file after the last green test run. Claude then may
    # not stop: the reason is handed to it as the next thing to do.
    done = {"stop_hook_active": False, "last_assistant_message": "Done: invoice.py is updated."}
    fire("Stop", done)
    # The agent "runs the tests": the real workshop test suite, which writes the
    # marker the Stop hook reads (into our state folder, not the workspace).
    run = subprocess.run([sys.executable, str(WORKSPACE / "scripts" / "run_tests.py")],
                         capture_output=True, text=True, timeout=60,
                         env=dict(os.environ, WORKSHOP_HOOK_STATE_DIR=str(STATE_DIR),
                                  PYTHONDONTWRITEBYTECODE="1"))
    show.value("python scripts/run_tests.py", (run.stdout.strip().splitlines() or ["(no output)"])[-1])
    fire("Stop", done)
    # stop_hook_active is true when Claude is ALREADY continuing because a Stop
    # hook blocked. A Stop hook that ignores it can trap the session in a loop.
    # require_tests.py lets go on the second try. Claude Code has a safety net
    # too: after Stop hooks have continued the turn eight times in a row, it
    # overrides the next block and ends the turn (the count resets whenever
    # Claude calls a tool; CLAUDE_CODE_STOP_HOOK_BLOCK_CAP changes the cap).
    fire("PostToolUse", edit, value="Edit")       # another edit after the green run
    fire("Stop", done)
    fire("Stop", dict(done, stop_hook_active=True))
    show.note("Second attempt with stop_hook_active=true: the hook lets Claude stop.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. Exit 1 is not a block")
    # buggy_exit1.py (not registered) wants to block "rm -rf" but exits 1.
    hooks_dir = "${CLAUDE_PROJECT_DIR}/.claude/hooks/"
    for script_name in ["buggy_exit1.py", "block_destructive.py"]:
        one = {"PreToolUse": [{"matcher": "Bash", "hooks": [
            {"type": "command", "command": "python", "args": [hooks_dir + script_name]}]}]}
        fire("PreToolUse", {"tool_name": "Bash", "tool_input": {"command": "rm -rf ./data"}},
             value="Bash", config=one)
    show.note("Block with exit 2 or a JSON deny. The workspace guards also fail closed: "
              "input they cannot read ends in exit 2, never in a traceback.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. Where hooks live, and who can switch them off")
    # Hooks from all of these MERGE; none replaces another. An identical handler
    # defined in two settings files runs once.
    show.table([
        ["~/.claude/settings.json", "user", "you, every project"],
        [".claude/settings.json", "project", "the team, committed"],
        [".claude/settings.local.json", "local", "you, this project, not committed"],
        ["managed-settings.json", "managed", "the organisation; lower scopes cannot remove"],
        ["<plugin>/hooks/hooks.json", "plugin", "while the plugin is enabled"],
        ["skill frontmatter", "skill", "from its first use until /clear, /resume, exit"],
        ["subagent frontmatter", "subagent", "only while that subagent runs"],
    ], headers=["file", "scope", "applies to"])
    # A subagent's frontmatter Stop hook is turned into SubagentStop.
    plugin = json.loads((WORKSPACE / "plugins" / "team-guardrails" / "hooks" / "hooks.json")
                        .read_text(encoding="utf-8"))
    show.value("plugin hook (shell form)", plugin["hooks"]["PreToolUse"][0]["hooks"][0]["command"])
    managed = json.loads((WORKSPACE / "_simulated_managed" / "managed-settings.example.json")
                         .read_text(encoding="utf-8"))
    show.value("allowManagedHooksOnly", f"{managed['allowManagedHooksOnly']}  (simulated managed file)")
    # ${CLAUDE_PLUGIN_ROOT} is filled in with the absolute path of the
    # installed plugin, as ${CLAUDE_PROJECT_DIR} is for the project.
    # With allowManagedHooksOnly true, user, project, local and plugin hooks
    # are blocked (plugins that managed settings force-enable are exempt).
    # "disableAllHooks": true turns hooks off without deleting them, but
    # cannot switch off managed hooks from a lower scope. /hooks in Claude Code is a READ-ONLY browser;
    # hooks are edited in these files.
    show.say("""
        Hooks run with YOUR full user permissions: they can read, change or delete
        anything your account can. Read a hook before you trust it, exactly as you
        read the table in step 2. In an interactive session Claude Code holds hooks
        back until you accept the workspace trust dialog. A `claude -p` run shows no
        dialog and runs a repository's project hooks, so review .claude/ first, use
        --bare, or pass --settings '{"disableAllHooks": true}' for that run.
    """)
    # --bare skips auto-discovery of hooks, skills, subagents, MCP servers and
    # CLAUDE.md. Hooks do not run in bare mode even when passed with --settings
    # or a plugin flag, and Agent SDK hook callbacks do not run either: a
    # scripted run that RELIES on a guardrail hook must not use --bare.
    show.note("--bare: faster scripted runs, and NO hooks at all. Never use it where a hook "
              "is your guardrail.")

    # ----------------------------------------------------------------- 11 --
    show.step("11. Seeing the same hooks fire in real Claude Code")
    # Only Claude Code fires hooks from a live session. The runner above is a
    # teaching model; the scripts are real. This lesson never starts `claude`.
    show.say("To watch them yourself (this starts a session on your own account):")
    for line in ["cd sample_workspace", "claude", "/hooks      (lists every hook, read-only)",
                 "ask: print the .env file             -> protect_secrets.py blocks",
                 "ask: edit invoice.py, then say done  -> require_tests.py holds the stop"]:
        print("    " + line)
    show.say("Or test one script by hand (Git Bash, macOS, Linux, PowerShell):")
    print("    echo '{\"tool_name\":\"Bash\",\"tool_input\":{\"command\":\"cat .env\"}}' "
          "| python .claude/hooks/protect_secrets.py")
    show.value("this lesson's files", OUTPUT_DIR.relative_to(ROOT))

    # ----------------------------------------------------------------- 12 --
    show.step("12. A guard for bug fixes: keep the agent out of the tests, then check the diff")
    # A passing test proves a fix only if the test itself did not move. While a
    # bug-fix task is open, data/05_protect_tests.py (a PreToolUse hook on
    # "Edit|Write") blocks edits to test paths. The task is "open" while
    # bugfix_task.json exists in the state folder. That file is this lab's own
    # convention, not a Claude Code feature: the script or person that starts
    # the task writes it, and the one that accepts the fix removes it. Do not
    # let a Stop hook remove it: Stop fires each time Claude finishes a reply,
    # so the guard would be gone from the second turn on.
    guard = {"PreToolUse": [{"matcher": "Edit|Write", "hooks": [
        {"type": "command", "command": "python", "args": [str(PROTECT_TESTS_HOOK)]}]}]}
    code_edit = {"tool_name": "Edit", "tool_input": {
        "file_path": str(WORKSPACE / "services" / "billing" / "invoice.py")}}
    test_edit = {"tool_name": "Edit", "tool_input": {
        "file_path": str(WORKSPACE / "tests" / "test_workshop_invoice.py")}}
    show.say("No task open: the guard has no opinion about the test file.")
    fire("PreToolUse", test_edit, value="Edit", config=guard)
    (STATE_DIR / "bugfix_task.json").write_text(json.dumps({"id": "BUG-212"}), encoding="utf-8")
    show.say("Task BUG-212 open: code stays editable, tests do not.")
    fire("PreToolUse", code_edit, value="Edit", config=guard)
    fire("PreToolUse", test_edit, value="Edit", config=guard)
    # The matcher still reads only the tool name (step 6). A Bash call such as
    # sed -i on a test file has no handler here at all: that is what the diff
    # check below, permission rules and the sandbox are for. (The same goes for
    # any other tool that can write, such as NotebookEdit.)
    sed = {"command": "sed -i 's/(3, 1, 4)/(3, 0, 3)/' tests/test_workshop_invoice.py"}
    fire("PreToolUse", {"tool_name": "Bash", "tool_input": sed}, value="Bash", config=guard)
    (STATE_DIR / "bugfix_task.json").unlink()

    # The second layer reads the finished diff. The bug in these made-up diffs:
    # tax was rounded down, so 20 percent of 3 cents gave 0 instead of 1. Only
    # the first diff repairs that; the others change the test until it passes.
    diffs = json.loads(BUGFIX_DIFFS.read_text(encoding="utf-8"))["diffs"]
    show.say(f"Now the diff check on {len(diffs)} made-up agent diffs (code only, no model):")
    rows = []
    for item in diffs:
        found = weakened_tests(item["text"])
        rows.append([item["name"], "FLAG" if found else "ok", "; ".join(found) or "-"])
    show.table(rows, headers=["diff", "result", "why"])
    show.note("A changed test is not always wrong, so a flag sends the diff to a person. Run the "
              "check in CI, where it sees the change whichever tool made it.")

    # Two more events that matter once agents run in parallel. Per the hooks
    # reference, neither supports a matcher.
    #   WorktreeCreate  replaces Claude Code's default `git worktree` step when
    #                   Claude Code makes a worktree (--worktree, a subagent
    #                   with isolation: "worktree", a background session, ...).
    #                   A command hook prints the new directory's path on
    #                   stdout; a non-zero exit or no path fails the creation.
    #                   Use it for another version-control system.
    #   WorktreeRemove  runs when Claude Code cleans up a worktree that a
    #                   WorktreeCreate hook made. The hook has to delete the
    #                   directory itself (after exit 0 there is no fallback to
    #                   git), so check for unsaved work first. It does not run
    #                   when a subagent finishes: that worktree stays on disk.
    show.say("Two more events, for agents that each work in a worktree (a second working "
             "folder of the same repository):")
    show.table([
        ["WorktreeCreate", "Claude Code needs a new worktree",
         "makes it and prints its path; non-zero exit: not created"],
        ["WorktreeRemove", "a hook-made worktree is cleaned up",
         "deletes it; non-zero exit: removal fails if it still exists"],
    ], headers=["event", "fires when", "what a command hook does"])
    show.note("Lesson 16.1 covers worktrees and parallel sessions.")

    show.takeaways([
        "Instructions ask; hooks decide. Anything that must happen every time belongs in a hook.",
        "Configuration is event -> matcher group -> handlers; a tool matcher sees only the tool "
        "name, so list every tool that can reach the resource.",
        "The contract is small: JSON in on stdin, an exit code and optional JSON out. Only exit 2 "
        "or a JSON deny blocks; exit 1, a crash or a timeout normally lets the action through "
        "(unless the handler sets onFailure: block).",
        "PreToolUse prevents, PostToolUse reacts, Stop holds the agent to a definition of done "
        "(and must honour stop_hook_active). For bug fixes, lock the tests with a hook and "
        "check the final diff for weakened assertions.",
        "updatedInput replaces the whole input; a hook allow never beats a deny or ask rule.",
        "Hooks merge across user, project, local, managed, plugins and frontmatter, run with "
        "your permissions, and do not run under --bare. Know what is installed (/hooks).",
    ])

    # TRY THIS
    # --------
    # 1. In step 9, change buggy_exit1.py's exit code in a COPY under
    #    lessons/06_claude_code/data/ to 2, point the config at the copy and
    #    watch the verdict change from "error" to "deny".
    # 2. In step 6, set the widened matcher to "Write|Edit|Bash|PowerShell" and
    #    try a PowerShell event: what does protect_paths.py answer, and why?
    # 3. Add {"matcher": "mcp__workshop__.*", ...} to a copy of the PostToolUse
    #    config and fire an event with tool_name "mcp__workshop__parts_search".
    # 4. In step 8, call fire("Stop", done) a third time without running the
    #    tests and without stop_hook_active: the hook blocks every time, which
    #    is exactly why the stop_hook_active check matters.


if __name__ == "__main__":
    run_lesson(main)
