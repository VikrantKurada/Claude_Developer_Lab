#!/usr/bin/env python3
"""05_protect_tests.py - a PreToolUse hook used by lesson 6.5, step 12.

While a bug-fix task is open, the agent may change the code under repair but
not the tests that judge it. A fix that edits its own judge proves nothing.

EVENT      PreToolUse, registered for the matcher "Edit|Write".
INPUT      one JSON object on stdin; reads tool_input.file_path, which is an
           absolute path (with backslashes on Windows).
ROOT       CLAUDE_PROJECT_DIR, else the input's "cwd". The path is judged
           relative to it, so a project that merely lives under some folder
           called "tests" is not locked as a whole.
STATE      "bugfix_task.json" in the folder named by WORKSHOP_HOOK_STATE_DIR,
           else in <root>/.claude/hook_state, as for the workspace's hooks.
           If the file is missing, no task is open and the hook has no opinion.
EXIT CODE  0 to let the call go on, 2 (reason on stderr) to block it.
           It fails closed: input or a task file it cannot read ends in exit 2.

LIMIT: it only sees the tools its matcher names. A shell command can still
change a test file, or delete the task file.

HARMLESS: reads stdin and one small file, prints one line, writes nothing.
"""
import json
import os
import re
import sys

TEST_PATH = re.compile(r"(^|/)(tests?|__tests__)/|(^|/)test_[^/]*\.py$|_test\.py$|\.(test|spec)\.[jt]sx?$",
                       re.IGNORECASE)          # Windows paths are not case sensitive


def relative_path(file_path, root):
    """The path with forward slashes, seen from the project root."""
    path = file_path.replace("\\", "/")
    root = root.replace("\\", "/").rstrip("/")
    if root and path.lower().startswith(root.lower() + "/"):
        path = path[len(root) + 1:]
    return path


def main():
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig"))
        root = os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or ""
        path = relative_path(event["tool_input"]["file_path"], root)
        folder = os.environ.get("WORKSHOP_HOOK_STATE_DIR") or os.path.join(root, ".claude", "hook_state")
        marker = os.path.join(folder, "bugfix_task.json")
        if not os.path.isfile(marker):
            sys.exit(0)                        # no task open: no opinion
        with open(marker, encoding="utf-8") as handle:
            task_id = json.load(handle)["id"]
    except Exception:                          # sys.exit above is not an Exception
        print("protect_tests: cannot read the tool input or the task file; blocking to be safe.",
              file=sys.stderr)
        sys.exit(2)
    if TEST_PATH.search(path):
        print("Bug fix %s is open, so tests are read-only. Fix the code, or ask a person "
              "to change the test." % task_id, file=sys.stderr)
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
