#!/usr/bin/env python3
"""protect_paths.py - stop edits to files that must never be machine-edited.

EVENT      PreToolUse.
MATCHER    "Write|Edit" in .claude/settings.json (two exact tool names).
STYLE      Exit codes only.

INPUT (one JSON object on stdin). Fields this script reads:
    tool_name                  "Write" or "Edit"
    tool_input.file_path       absolute path of the file about to change.
                               On Windows it uses backslashes, so the script
                               turns "\\" into "/" before looking at it.
    cwd                        the folder Claude Code is working in.

ALSO READS the environment variable CLAUDE_PROJECT_DIR, which Claude Code
    sets for every hook to the project root where the session started.

    The script judges the path relative to the project root, so a project
    that merely lives under some folder called ".git" or ".claude" is not
    blocked. The root is CLAUDE_PROJECT_DIR when it is set, otherwise "cwd".
    The variable is preferred because "cwd" can move during a session (after
    a "cd" into .claude/, a path measured from there would look harmless).
    When you run the script by hand the variable is not set, so "cwd" from
    your JSON is used.

PROTECTED (upper and lower case alike, because Windows ignores case)
    .env and .env.*   secrets
    secrets/          secrets
    .git/             repository internals
    .claude/          the configuration that contains these very guardrails
                      (otherwise the first thing a confused agent could do is
                      edit the guard away)

EXIT CODES
    0  allow.
    2  BLOCK. stderr goes to Claude as the reason.
    other  non-blocking error: the edit would still happen. So malformed
           input ends in exit 2 here, never in a traceback.

WHY A HOOK AND NOT A LINE IN CLAUDE.md
    "Do not edit .claude/" in CLAUDE.md is a request. This is enforcement:
    it runs outside the model, on every Write and Edit, in every permission
    mode. Claude Code has a built-in check of its own for .git and .claude
    (it asks first in the default and acceptEdits modes), but
    bypassPermissions lets those writes through, and acceptEdits approves
    an edit to an ordinary file such as secrets/notes.txt without asking.
    An exit 2 from this hook blocks in all of those cases.

LIMIT: it only sees the Write and Edit tools. A shell command can still
change a file; permission rules and the sandbox cover that side.

HARMLESS: reads stdin, prints, exits. Writes nothing.

TRY IT (from the sample_workspace folder)
    Command Prompt (cmd.exe), exactly as written:
        echo {"tool_name":"Write","cwd":"/repo","tool_input":{"file_path":"/repo/notes.md"}} | python .claude/hooks/protect_paths.py
        echo {"tool_name":"Edit","cwd":"/repo","tool_input":{"file_path":"/repo/.env"}} | python .claude/hooks/protect_paths.py
    PowerShell, Git Bash, macOS, Linux: put the JSON in single quotes:
        echo '{"tool_name":"Edit","cwd":"/repo","tool_input":{"file_path":"/repo/.env"}}' | python .claude/hooks/protect_paths.py
"""
import json
import os
import sys

PROTECTED_FOLDERS = ("secrets", ".git", ".claude")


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


def protected_reason(file_path, root):
    """Return a reason string when the path is protected, else None."""
    # Lower case throughout: Windows paths are not case sensitive.
    path = file_path.replace("\\", "/").lower()
    root = root.replace("\\", "/").rstrip("/").lower()
    if root and path.startswith(root + "/"):
        path = path[len(root) + 1:]  # now relative to the project
    parts = [part for part in path.split("/") if part]
    if not parts:
        return None
    name = parts[-1]
    if name == ".env" or name.startswith(".env."):
        return "%s holds secrets" % name
    for folder in PROTECTED_FOLDERS:
        # Any position counts, the last one too: a Write aimed at a path
        # that IS the protected folder is refused like a file inside it.
        if folder in parts:
            return "%s/ is a protected folder" % folder
    return None


def main():
    try:
        event = read_event()
        file_path = event["tool_input"]["file_path"]
        root = os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or ""
        if not isinstance(file_path, str) or not isinstance(root, str):
            raise ValueError("file_path and cwd must be text")
    except Exception as error:
        print("protect_paths: unreadable hook input (%s)" % error, file=sys.stderr)
        sys.exit(2)

    reason = protected_reason(file_path, root)
    if reason:
        print(
            "Blocked edit: %s. Ask a person to change this file by hand." % reason,
            file=sys.stderr,
        )
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
