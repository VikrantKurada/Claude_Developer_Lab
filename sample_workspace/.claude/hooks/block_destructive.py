#!/usr/bin/env python3
"""block_destructive.py - refuse shell commands that destroy things.

EVENT      PreToolUse.
MATCHER    "Bash|PowerShell" in .claude/settings.json. Both names are listed
           because on Windows without Git Bash the shell tool is PowerShell.
STYLE      Exit codes only. The settings entry gives it "timeout": 30.

INPUT (one JSON object on stdin). Fields this script reads:
    tool_input.command         the full command line Claude wants to run

BLOCKED (exit 2)
    recursive deletes          rm -rf ./data      rm data --recursive
                               Remove-Item -Recurse x      rd /s /q x
    force pushes               git push --force   git push -f
                               git push origin +main
    download piped to a shell  curl https://x | sh
    dropping database objects  DROP TABLE parts

EXIT CODES
    0  allow (for example "pytest -q").
    2  BLOCK. stderr is shown to Claude as the reason.
    other  NOT a block. Claude Code reports that the hook failed and runs the
           command anyway. See buggy_exit1.py for that mistake on purpose.

    A hook that runs out of time is not a block either: after the timeout
    the command goes on to the normal permission rules. So a guard must be
    fast (this one only matches text), and the hook entry in settings can
    carry "onFailure": "block" to turn a failure or a timeout into a block.

WHY A HOOK AND NOT A LINE IN CLAUDE.md
    An instruction can be forgotten in a long session or argued around by
    text inside a file the agent reads. A PreToolUse hook sees every command
    before it runs and cannot be talked out of its answer.

LIMIT: this is pattern matching on text. It catches accidents, not a
determined attacker (a script file can hide the same command), and it
sometimes blocks a harmless command that merely mentions one of these
(for example a commit message containing "drop table"). Pair it with
permission rules and the sandbox; see the README.

HARMLESS: reads stdin, prints, exits. Runs nothing, writes nothing.

TRY IT (from the sample_workspace folder)
    Command Prompt (cmd.exe), exactly as written:
        echo {"tool_name":"Bash","tool_input":{"command":"pytest -q"}} | python .claude/hooks/block_destructive.py
        echo {"tool_name":"Bash","tool_input":{"command":"rm -rf ./data"}} | python .claude/hooks/block_destructive.py
    PowerShell, Git Bash, macOS, Linux: put the JSON in single quotes:
        echo '{"tool_name":"Bash","tool_input":{"command":"rm -rf ./data"}}' | python .claude/hooks/block_destructive.py
"""
import json
import re
import sys

# (label, pattern). re.IGNORECASE because SQL and PowerShell ignore case.
# "[^|;&]*" means "anything up to the next command separator", so a flag is
# found wherever it stands in the same command: "rm -rf x" and "rm x -rf".
RULES = [
    # rm with a single-dash flag group that contains r (-r, -rf, -fR ...)
    # or with the long flag --recursive.
    ("recursive delete",
     r"\brm\b[^|;&]*\s(-[a-z]*r[a-z]*|--recursive)\b"),
    # PowerShell and cmd.exe: Remove-Item and its short names with -Recurse
    # (PowerShell accepts shortened forms such as -r and -rec), or rd /s.
    ("recursive delete",
     r"\b(remove-item|rmdir|rd|del|erase|ri)\b[^|;&]*\s(-r[ecurs]*|/s)\b"),
    # --force, --force-with-lease, a flag group containing f, or a branch
    # name with a plus sign in front ("+main"), which also forces the push.
    ("force push",
     r"\bgit\s+push\b[^|;&]*\s(--force\b|-[a-z]*f[a-z]*\b|\+[\w./-]+)"),
    ("download piped into a shell",
     r"\b(curl|wget|iwr|invoke-webrequest)\b[^;&]*\|\s*(sudo\s+)?(ba|z|k)?sh\b"),
    ("download piped into a shell",
     r"\b(iwr|invoke-webrequest|curl)\b[^;&]*\|\s*(iex|invoke-expression)\b"),
    ("dropping a database object",
     r"\bdrop\s+(table|database|schema)\b"),
]


def read_event():
    """Read the hook input: one JSON object, sent as UTF-8 text on stdin.

    The bytes are decoded here instead of trusting sys.stdin, because on
    Windows Python would otherwise use the system code page and garble any
    non-English character. "utf-8-sig" also drops a byte order mark, which
    some shells (Windows PowerShell among them) can put in front of text
    that you pipe by hand.
    """
    event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
    if not isinstance(event, dict):
        raise ValueError("hook input must be a JSON object")
    return event


def find_violation(command):
    """Return the label of the first rule the command breaks, else None."""
    for label, pattern in RULES:
        if re.search(pattern, command, re.IGNORECASE):
            return label
    return None


def main():
    try:
        event = read_event()
        command = event["tool_input"]["command"]
        if not isinstance(command, str):
            raise ValueError("command must be text")
    except Exception as error:  # fail closed: a guard that crashes must block
        print("block_destructive: unreadable hook input (%s)" % error, file=sys.stderr)
        sys.exit(2)

    label = find_violation(command)
    if label:
        print(
            "Blocked (%s). This workspace does not allow that command. "
            "Describe what you need and let a person run it." % label,
            file=sys.stderr,
        )
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
