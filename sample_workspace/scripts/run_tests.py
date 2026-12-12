#!/usr/bin/env python3
"""run_tests.py - run the workshop's unit tests and record a green run.

Usage (from the workspace root):   python scripts/run_tests.py

When every test passes, this script writes tests_passed.json into the hook
state folder. The Stop hook .claude/hooks/require_tests.py reads that marker
to decide whether Claude may finish after editing code.

State folder: the WORKSHOP_HOOK_STATE_DIR environment variable if set,
otherwise <workspace>/.claude/hook_state/ (ignored by git).

Standard library only, so it runs the same on Windows, macOS and Linux.
"""
import datetime
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def state_dir():
    override = os.environ.get("WORKSHOP_HOOK_STATE_DIR")
    return override or os.path.join(ROOT, ".claude", "hook_state")


def main():
    # Do not leave __pycache__ folders behind: this workspace is read by many
    # lessons and should look the same after a test run as before it.
    sys.dont_write_bytecode = True
    sys.path.insert(0, ROOT)  # so tests can import the "services" package
    suite = unittest.defaultTestLoader.discover(os.path.join(ROOT, "tests"))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful() or result.testsRun == 0:
        print("Tests failed: no marker written.")
        return 1
    folder = state_dir()
    os.makedirs(folder, exist_ok=True)
    marker = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds"),
        "tests_run": result.testsRun,
    }
    with open(os.path.join(folder, "tests_passed.json"), "w", encoding="utf-8") as out:
        json.dump(marker, out)
    print("All %d tests passed. Marker written." % result.testsRun)
    return 0


if __name__ == "__main__":
    sys.exit(main())
