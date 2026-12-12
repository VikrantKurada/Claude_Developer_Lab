#!/usr/bin/env python3
"""buggy_exit1.py - A DELIBERATELY WRONG hook. Do not copy it.

It is NOT registered in .claude/settings.json. It exists so a lesson can run
it next to block_destructive.py and compare the exit codes.

EVENT      PreToolUse (if it were registered, on "Bash|PowerShell").
INPUT      tool_input.command, exactly like block_destructive.py.

THE BUG
    The author wanted to block recursive deletes and wrote sys.exit(1),
    because "1 means failure" in most command-line tools.

    Claude Code reads hook exit codes differently:
        0      success
        2      blocking error  -> the tool call is cancelled
        other  non-blocking error -> a "hook failed" notice is shown and
               THE TOOL CALL STILL RUNS

    So this script prints a stern message and the "rm -rf" runs anyway.
    The same thing happens to any guard that crashes with a traceback:
    Python exits with code 1.

THE FIX
    Exit with 2 (as block_destructive.py does), or print a JSON decision
    with permissionDecision "deny" and exit 0 (as guard_bash.py does).
    The hook entry in settings can also carry "onFailure": "block", which
    turns a failed or timed-out hook into a block (the hooks reference says
    this needs Claude Code v2.1.295 or later).

ONE EXCEPTION, so nobody relies on it: on Windows WITHOUT Git Bash, the
    hooks reference says a PreToolUse hook that is started through a shell
    (a "command" string with no "args") and fails can block the call. The
    same script on a machine with Git Bash, or on macOS or Linux, lets the
    call run. A guard has to block on purpose, with exit 2 or a "deny".

HARMLESS: reads stdin, prints, exits. It blocks nothing, which is the point.

TRY IT (from the sample_workspace folder)
    Command Prompt (cmd.exe), exactly as written:
        echo {"tool_name":"Bash","tool_input":{"command":"rm -rf ./data"}} | python .claude/hooks/buggy_exit1.py
        echo %ERRORLEVEL%
    PowerShell: put the JSON in single quotes, then:  echo $LASTEXITCODE
    Git Bash, macOS, Linux: put the JSON in single quotes, then:  echo $?
    (the exit code is 1, not 2)
"""
import json
import re
import sys


def main():
    # No try/except on purpose: unreadable input raises an exception, and an
    # uncaught exception is a second way to exit with code 1.
    event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
    command = event.get("tool_input", {}).get("command", "")
    if re.search(r"\brm\s+-[a-z]*r", command):
        print("Refusing recursive delete!", file=sys.stderr)
        sys.exit(1)  # WRONG: should be 2. Exit 1 does not block.
    sys.exit(0)


if __name__ == "__main__":
    main()
