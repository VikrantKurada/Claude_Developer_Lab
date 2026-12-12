#!/usr/bin/env python3
"""05_lint_after_edit.py - a PostToolUse hook used by lesson 6.5.

It pretends to lint the file that was just edited and ALWAYS reports a
problem, so the lesson can show what exit code 2 means after a tool ran.

EVENT      PostToolUse (runs after a tool call succeeded).
INPUT      one JSON object on stdin; reads tool_input.file_path.
EXIT CODE  2, with the finding on stderr.

On PostToolUse, exit 2 cannot undo anything: the edit has already happened.
Claude Code shows the stderr text to Claude next to the tool result, so
Claude can fix the problem on its next turn. That is feedback, not a block.

HARMLESS: reads stdin, prints one line to stderr, exits. Writes nothing.

TRY IT (from the project root; PowerShell, Git Bash, macOS, Linux):
    echo '{"tool_name":"Edit","tool_input":{"file_path":"services/billing/invoice.py"}}' | python lessons/06_claude_code/data/05_lint_after_edit.py
"""
import json
import sys


def main():
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
        file_path = str(event.get("tool_input", {}).get("file_path", "the edited file"))
    except Exception:
        file_path = "the edited file"
    print("Lint: %s: a price is stored as a float; use whole cents." % file_path,
          file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
