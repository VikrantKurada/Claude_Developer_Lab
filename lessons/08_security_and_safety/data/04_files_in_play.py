#!/usr/bin/env python3
"""04_files_in_play.py - a SessionStart hook for lesson 8.4.

EVENT      SessionStart, matcher "compact" (runs after a compaction).
STYLE      Plain text on stdout, exit 0: Claude Code adds the text to
           Claude's context.

Prints which files this session changed, newest first, read from the
audit.jsonl that audit_log.py (PostToolUse) keeps in WORKSHOP_HOOK_STATE_DIR.
It prints facts, not orders, and only file paths: commands and file contents
could carry text that somebody planted, and this output goes straight back to
the model.

It is a helper and not a guard, so on any problem it prints nothing and exits 0.
Invented for teaching; not part of the sample workspace. Writes nothing.
"""
import json
import os
import sys

LIMIT = 10  # keep it short: every line costs context


def main():
    try:
        session = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))["session_id"]
        with open(os.path.join(os.environ["WORKSHOP_HOOK_STATE_DIR"], "audit.jsonl"),
                  encoding="utf-8") as log:
            records = [json.loads(line) for line in log if line.strip()]
        edits = {}
        for record in records:
            if record.get("session_id") == session and record.get("tool_name") in ("Edit", "Write"):
                path = record["file_path"]
                edits[path] = edits.pop(path, 0) + 1  # re-insert: the newest goes last
    except Exception:
        return
    if edits:
        print("Files changed in this session before the compaction, newest first:")
        for path in list(reversed(edits))[:LIMIT]:
            print("- %s (%d edit%s)" % (path, edits[path], "" if edits[path] == 1 else "s"))


if __name__ == "__main__":
    main()
