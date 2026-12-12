#!/usr/bin/env python3
"""require_tests.py - do not let Claude say "done" after code changed
unless the tests passed afterwards.

EVENT      Stop (runs when Claude has finished responding. It does not run
           when a person interrupts the turn.)
MATCHER    none. Stop does not support matchers; the entry has no "matcher".
STYLE      JSON decision on stdout, exit code 0. (Exit code 2 with the
           reason on stderr blocks a stop as well; this script uses the JSON
           form so the lessons show both styles.)

INPUT (one JSON object on stdin). Fields this script reads:
    session_id                 to find this session's edits in the audit log
    stop_hook_active           true when Claude is ALREADY continuing because
                               a Stop hook blocked. Checking it prevents an
                               endless loop: block once, then let go.
                               (Claude Code has a safety net of its own: after
                               eight continuations in a row caused by Stop
                               hooks it ends the turn anyway.)

HOW IT KNOWS
    audit_log.py (PostToolUse) writes every Edit/Write to audit.jsonl.
    scripts/run_tests.py writes tests_passed.json when the suite is green.
    Both files live in the hook state folder (WORKSHOP_HOOK_STATE_DIR, or
    <workspace>/.claude/hook_state/). If this session edited a .py file
    after the last green run (or there never was one), the hook blocks.

OUTPUT
    to block:  {"decision": "block", "reason": "tests have not passed ..."}
               Claude does not stop; the reason is given to it as the next
               thing to act on.
    to allow:  nothing at all.

EXIT CODES
    0  always. The decision is in the JSON. On unreadable input the hook
       allows the stop: trapping a session forever would be worse than
       missing one check (the opposite choice from the PreToolUse guards,
       which fail closed).

WHY A HOOK AND NOT A LINE IN CLAUDE.md
    "Run the tests before you finish" in CLAUDE.md is followed most of the
    time. A Stop hook makes "most of the time" into "every time".

LIMIT: it only knows about edits made with the Edit and Write tools, because
that is what the audit log records. A file changed by a shell command is
not noticed.

HARMLESS: reads two files in the state folder. Writes nothing.

TRY IT (from the sample_workspace folder)
    Command Prompt (cmd.exe), exactly as written:
        echo {"session_id":"s1","stop_hook_active":true} | python .claude/hooks/require_tests.py
    PowerShell, Git Bash, macOS, Linux: put the JSON in single quotes:
        echo '{"session_id":"s1","stop_hook_active":true}' | python .claude/hooks/require_tests.py
"""
import json
import os
import sys


def state_dir():
    """The hook state folder: the override variable, else .claude/hook_state."""
    override = os.environ.get("WORKSHOP_HOOK_STATE_DIR")
    if override:
        return override
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "hook_state")


def last_code_edit(folder, session_id):
    """Timestamp text of this session's newest .py edit, or None."""
    newest = None
    try:
        with open(os.path.join(folder, "audit.jsonl"), encoding="utf-8") as log:
            for line in log:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue  # one damaged line must not hide the others
                if (isinstance(record, dict)
                        and record.get("session_id") == session_id
                        and record.get("tool_name") in ("Edit", "Write")
                        and str(record.get("file_path", "")).endswith(".py")
                        and isinstance(record.get("ts"), str)):
                    newest = max(newest or "", record["ts"])
    except OSError:
        return None  # no log yet: nothing was edited
    return newest


def last_green_run(folder):
    """Timestamp text of the last passing test run, or None."""
    try:
        with open(os.path.join(folder, "tests_passed.json"), encoding="utf-8") as marker:
            stamp = json.load(marker).get("ts")
            return stamp if isinstance(stamp, str) else None
    except (OSError, ValueError, AttributeError):
        return None


def main():
    try:
        # Decode the bytes as UTF-8 ourselves: on Windows Python would use
        # the system code page. "utf-8-sig" also drops a byte order mark that
        # some shells add when you pipe text by hand.
        event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
        if event.get("stop_hook_active"):
            sys.exit(0)  # already blocked once in this turn: let Claude stop
        session_id = event.get("session_id")
    except Exception:
        sys.exit(0)

    folder = state_dir()
    edited = last_code_edit(folder, session_id)
    green = last_green_run(folder)
    # Both stamps are UTC ISO-8601 text from the same clock, so plain string
    # comparison orders them correctly.
    if edited and (green is None or green < edited):
        print(json.dumps({
            "decision": "block",
            "reason": "tests have not passed since the last code edit. "
                      "Run: python scripts/run_tests.py",
        }))
    sys.exit(0)


if __name__ == "__main__":
    main()
