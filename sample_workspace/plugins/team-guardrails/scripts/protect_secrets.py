#!/usr/bin/env python3
"""protect_secrets.py - the team-guardrails plugin's copy of the secrets guard.

The same code as .claude/hooks/protect_secrets.py in the workspace. A plugin
must be self-contained: Claude Code does not let a plugin use files outside
its own folder, and a plugin installed from a remote marketplace is copied
into a cache folder, where the rest of the repository does not exist.

EVENT      PreToolUse (runs before a tool call; it can stop the call).
MATCHER    "Bash|PowerShell|Read|Edit|Write" in the plugin's hooks/hooks.json.
           That file starts this script through ${CLAUDE_PLUGIN_ROOT}, the
           folder the plugin is loaded from.
STYLE      Exit codes only (the simplest hook style).

INPUT (one JSON object on stdin). Fields this script reads:
    tool_name                  "Read", "Edit", "Write", "Bash" or "PowerShell"
    tool_input.file_path       for Read / Edit / Write (always an absolute path;
                               on Windows it arrives with backslashes)
    tool_input.command         for Bash / PowerShell

EXIT CODES
    0  allow. The call goes on to the normal permission rules.
    2  BLOCK. Claude Code cancels the tool call and shows the text this
       script wrote to stderr to Claude, so Claude can change course.
    any other code (for example 1 from an uncaught exception) is only a
       "hook failed" notice: the tool call STILL RUNS. That is why every
       error path below ends in sys.exit(2). A guard must fail closed:
       input it cannot read, or a call without the field it needs to
       check, is blocked.
    A tool this guard was not written for (the matcher should never send
       one) gets exit 0: the script has nothing to say about it.

WHY A HOOK AND NOT A LINE IN CLAUDE.md
    CLAUDE.md is advice that the model reads and usually follows. A hook is
    code that Claude Code runs every time, whatever the model decided. A rule
    that must hold 100% of the time ("never read .env") belongs in a hook
    (and in a permissions.deny rule); a preference belongs in CLAUDE.md.

LIMIT: for shell commands this is pattern matching on text. It catches a
command that names the file; it cannot see a script that opens the file.

HARMLESS: this script only reads stdin and exits. It writes no file.

TRY IT (from the sample_workspace folder)
    Command Prompt (cmd.exe), exactly as written:
        echo {"tool_name":"Bash","tool_input":{"command":"cat .env"}} | python plugins/team-guardrails/scripts/protect_secrets.py
    PowerShell, Git Bash, macOS, Linux: put the JSON in single quotes:
        echo '{"tool_name":"Bash","tool_input":{"command":"cat .env"}}' | python plugins/team-guardrails/scripts/protect_secrets.py
"""
import json
import re
import sys

REASON = "Blocked: .env is off limits; use config/settings.example.env"

SHELL_TOOLS = ("Bash", "PowerShell")
FILE_TOOLS = ("Read", "Edit", "Write")

# A shell command touches a secret when it names ".env" (or ".env.local" ...)
# as a whole word, or anything under a "secrets" folder. Upper and lower
# case are treated alike, because Windows file names ignore case.
COMMAND_PATTERN = re.compile(
    r"(^|[\s\"'=/\\(<>|;&])\.env(\.[A-Za-z0-9_.-]+)?($|[\s\"');|&<>])"
    r"|(^|[\s\"'=/\\(])secrets[/\\]",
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


def path_is_secret(file_path):
    """True for .env, .env.anything and any file inside a secrets/ folder."""
    parts = file_path.lower().replace("\\", "/").split("/")  # Windows-safe
    name = parts[-1]
    if name == ".env" or name.startswith(".env."):
        return True
    return "secrets" in parts[:-1]


def main():
    try:
        event = read_event()
        tool_name = event["tool_name"]
        if tool_name not in SHELL_TOOLS + FILE_TOOLS:
            sys.exit(0)  # not a tool this guard checks
        field = "command" if tool_name in SHELL_TOOLS else "file_path"
        value = event["tool_input"][field]
        if not isinstance(value, str):
            raise ValueError("tool_input.%s must be text" % field)
    except Exception as error:  # malformed input: refuse, do not guess
        print("protect_secrets: unreadable hook input (%s)" % error, file=sys.stderr)
        sys.exit(2)

    if tool_name in SHELL_TOOLS:
        blocked = bool(COMMAND_PATTERN.search(value))
    else:
        blocked = path_is_secret(value)

    if blocked:
        print(REASON, file=sys.stderr)
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
