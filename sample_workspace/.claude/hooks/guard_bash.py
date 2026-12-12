#!/usr/bin/env python3
"""guard_bash.py - a PreToolUse hook that answers with JSON, not exit codes.

EVENT      PreToolUse.
MATCHER    "Bash|PowerShell" in .claude/settings.json.
STYLE      JSON decision on stdout, exit code 0. Exit 0 is the intended exit
           code for a hook that prints JSON. (If such a hook exits 2 instead,
           a PreToolUse call stays blocked whatever the JSON says; with any
           other exit code Claude Code normally lets the JSON decide. Keep
           it simple: print JSON, exit 0.)

INPUT (one JSON object on stdin). Fields this script reads:
    tool_input                 the whole object (copied when rewriting)
    tool_input.command         the command line

WHAT IT DECIDES (hookSpecificOutput.permissionDecision)
    "deny"   git commit --no-verify (or its short form, git commit -n)
             skipping the checks is never allowed
    "ask"    git push ...                  a person confirms every push
    "allow"  python scripts/sync_parts.py  ...but only after REWRITING the
             command to add --dry-run. The rewrite travels in "updatedInput",
             which replaces the entire tool input, so the script copies every
             original field and changes only "command".
             The rewrite happens only when the WHOLE command is that one
             script run. "cat scripts/sync_parts.py", or the script chained
             to something else with && or a pipe, gets no answer from this
             hook: an "allow" would approve the rest of the line as well.
    (no output) everything else: exit 0 with empty stdout means "no opinion",
             and the normal permission rules decide.

    When several hooks answer, the strictest wins: deny, then defer, then
    ask, then allow. A hook "allow" does not switch off deny or ask rules in
    settings; those are still evaluated.

EXIT CODES
    0  always on a readable event; the decision is in the JSON.
    2  only when the input cannot be read (fail closed; stderr = reason).

WHY A HOOK AND NOT A LINE IN CLAUDE.md
    CLAUDE.md can say "always sync with --dry-run first". Only a hook can
    make the flag appear on the command even when the model left it out.

LIMIT: this is pattern matching on text; see block_destructive.py.

HARMLESS: reads stdin, prints JSON, exits. Runs nothing, writes nothing.

TRY IT (from the sample_workspace folder)
    Command Prompt (cmd.exe), exactly as written:
        echo {"tool_name":"Bash","tool_input":{"command":"git push origin main"}} | python .claude/hooks/guard_bash.py
        echo {"tool_name":"Bash","tool_input":{"command":"python scripts/sync_parts.py"}} | python .claude/hooks/guard_bash.py
    PowerShell, Git Bash, macOS, Linux: put the JSON in single quotes:
        echo '{"tool_name":"Bash","tool_input":{"command":"git push origin main"}}' | python .claude/hooks/guard_bash.py
"""
import json
import re
import sys

# "git commit" followed, before the next command separator, by --no-verify
# or by a single-dash flag group that contains n (-n, -an, -nm ...).
NO_VERIFY = re.compile(r"\bgit\s+commit\b[^|;&]*\s(--no-verify\b|-[a-zA-Z]*n[a-zA-Z]*\b)")

# The parts sync and nothing else: an optional Python launcher, the script
# path, then only plain arguments. Any character a shell could use to start
# a second command or a redirect is refused (; & | < > ` $ ( ) and newlines).
SYNC_ONLY = re.compile(
    r"^[ \t]*(python|python3|py)(\.exe)?[ \t]+(\./|\.\\)?scripts[/\\]sync_parts\.py"
    r"([ \t][^;&|<>`$()\r\n]*)?\Z",
    re.IGNORECASE,
)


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


def decision(kind, reason, updated_input=None):
    """Build the documented PreToolUse JSON answer."""
    output = {
        "hookEventName": "PreToolUse",
        "permissionDecision": kind,
        "permissionDecisionReason": reason,
    }
    if updated_input is not None:
        output["updatedInput"] = updated_input
    return {"hookSpecificOutput": output}


def decide(tool_input):
    """Return a decision dict, or None for "no opinion"."""
    command = tool_input["command"]
    if NO_VERIFY.search(command):
        return decision("deny", "Commits must run the checks; remove --no-verify (or -n).")
    if re.search(r"\bgit\s+push\b", command):
        return decision("ask", "Pushing publishes work; a person confirms each push.")
    if SYNC_ONLY.match(command) and "--dry-run" not in command:
        rewritten = dict(tool_input)  # keep description, timeout, ...
        rewritten["command"] = command.rstrip() + " --dry-run"
        return decision(
            "allow", "Added --dry-run: the parts sync is rehearsed first.", rewritten
        )
    return None


def main():
    try:
        event = read_event()
        tool_input = event["tool_input"]
        if not isinstance(tool_input, dict) or not isinstance(tool_input.get("command"), str):
            raise ValueError("tool_input.command must be text")
    except Exception as error:
        print("guard_bash: unreadable hook input (%s)" % error, file=sys.stderr)
        sys.exit(2)

    answer = decide(tool_input)
    if answer is not None:
        print(json.dumps(answer))
    sys.exit(0)


if __name__ == "__main__":
    main()
