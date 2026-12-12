#!/usr/bin/env python3
"""audit_log.py - write one line per finished tool call.

EVENT      PostToolUse (runs after a tool call completed successfully; a
           failed call fires a different event, PostToolUseFailure).
MATCHER    "*" in .claude/settings.json, which means every tool.
STYLE      Exit codes only, and the code is always 0.

INPUT (one JSON object on stdin). Fields this script reads:
    session_id                 which session made the call
    hook_event_name            copied into the log line
    tool_name                  for example "Edit" or "mcp__workshop__parts_search"
    tool_input.file_path       logged when present
    tool_input.command         logged when present, cut to 200 characters
    (tool_input.content and tool_response are NOT logged: an audit trail
    should say what happened without copying file contents into a log.)

OUTPUT
    One JSON line appended to audit.jsonl in the hook state folder:
        the folder named by the WORKSHOP_HOOK_STATE_DIR environment
        variable if it is set, otherwise <workspace>/.claude/hook_state/
    (that folder is listed in .gitignore).

EXIT CODES
    0  always. The tool already ran, so there is nothing left to block; a
       PostToolUse exit 2 would only show stderr to Claude. An observer must
       never get in the way, so even unreadable input ends in exit 0.

WHY A HOOK AND NOT A LINE IN CLAUDE.md
    "Please keep a log of what you do" depends on the model remembering.
    A PostToolUse hook records every call, including the ones the model
    would not think worth mentioning.

HARMLESS: it appends to its own log file and touches nothing else.

TRY IT (from the sample_workspace folder; it appends one line to
.claude/hook_state/audit.jsonl unless WORKSHOP_HOOK_STATE_DIR points elsewhere)
    Command Prompt (cmd.exe), exactly as written:
        echo {"session_id":"s1","hook_event_name":"PostToolUse","tool_name":"Edit","tool_input":{"file_path":"/repo/a.py"}} | python .claude/hooks/audit_log.py
    PowerShell, Git Bash, macOS, Linux: put the JSON in single quotes:
        echo '{"session_id":"s1","hook_event_name":"PostToolUse","tool_name":"Edit","tool_input":{"file_path":"/repo/a.py"}}' | python .claude/hooks/audit_log.py
"""
import datetime
import json
import os
import sys


def state_dir():
    """Where hook state lives. Lessons point this at a temporary folder."""
    override = os.environ.get("WORKSHOP_HOOK_STATE_DIR")
    if override:
        return override
    here = os.path.dirname(os.path.abspath(__file__))  # .../.claude/hooks
    return os.path.join(os.path.dirname(here), "hook_state")


def build_record(event):
    """Pick the few fields worth logging out of the hook input."""
    tool_input = event.get("tool_input")
    if not isinstance(tool_input, dict):
        tool_input = {}
    record = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds"),
        "session_id": event.get("session_id"),
        "event": event.get("hook_event_name"),
        "tool_name": event.get("tool_name"),
    }
    if "file_path" in tool_input:
        record["file_path"] = str(tool_input["file_path"]).replace("\\", "/")
    if "command" in tool_input:
        record["command"] = str(tool_input["command"])[:200]
    return record


def main():
    try:
        # Decode the bytes as UTF-8 ourselves: on Windows Python would use
        # the system code page and garble non-English text in the log.
        # "utf-8-sig" also drops a byte order mark that some shells add
        # when you pipe text by hand.
        event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
        if not isinstance(event, dict):
            raise ValueError("hook input must be a JSON object")
        folder = state_dir()
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "audit.jsonl"), "a", encoding="utf-8") as log:
            log.write(json.dumps(build_record(event)) + "\n")
    except Exception as error:
        # Say what went wrong, but never disturb the session.
        print("audit_log: could not write (%s)" % error, file=sys.stderr)
    sys.exit(0)


if __name__ == "__main__":
    main()
