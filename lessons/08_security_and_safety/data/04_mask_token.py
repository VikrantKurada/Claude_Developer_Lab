#!/usr/bin/env python3
"""04_mask_token.py - a PreToolUse hook for lesson 8.4 that REWRITES a command.

EVENT      PreToolUse, for the Bash tool.
STYLE      JSON decision on stdout, exit 0.

WHAT IT DOES
    When a Bash command contains a literal workshop token (wsk_ followed by
    12 hexadecimal characters), the hook swaps the token for a reference to
    the environment variable $WORKSHOP_TOKEN, so the command that runs, and
    the one shown in the permission prompt, no longer spell out the secret.
    It answers "ask", so a person still approves the call and sees the
    REWRITTEN command in the prompt.

    LIMITS: the model's original request, token included, is already in the
    conversation; and the shell expands $WORKSHOP_TOKEN, so the program it
    starts (curl here) still receives the real value in its arguments.

TWO MODES, to show a common mistake (pass the mode as the first argument)
    wrong   returns updatedInput = {"command": <new command>} only.
            updatedInput REPLACES the whole tool input, so "description",
            "timeout" and "run_in_background" are silently dropped.
    right   copies the original tool_input and changes only "command".

EXIT CODES
    0  on any readable event (no output = no opinion).
    2  when the input cannot be read: fail closed, reason on stderr.

Runs nothing, writes nothing. Invented for teaching; not part of the
sample workspace.
"""
import json
import re
import sys

TOKEN = re.compile(r"\bwsk_[0-9a-f]{12}\b")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "right"
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
        tool_input = event["tool_input"]
        command = tool_input["command"]
        if not isinstance(command, str):
            raise ValueError("command must be text")
    except Exception as error:  # fail closed
        print("mask_token: unreadable hook input (%s)" % error, file=sys.stderr)
        sys.exit(2)

    if not TOKEN.search(command):
        sys.exit(0)  # no token: no opinion

    new_command = TOKEN.sub("$WORKSHOP_TOKEN", command)
    if mode == "wrong":
        updated = {"command": new_command}          # MISTAKE: other fields lost
    else:
        updated = dict(tool_input)                   # keep every original field
        updated["command"] = new_command

    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "ask",
            "permissionDecisionReason": "A literal token was replaced by $WORKSHOP_TOKEN; "
                                        "confirm the rewritten command.",
            "updatedInput": updated,
        }
    }))
    sys.exit(0)


if __name__ == "__main__":
    main()
