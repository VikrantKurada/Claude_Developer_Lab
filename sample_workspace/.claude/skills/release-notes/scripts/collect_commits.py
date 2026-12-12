#!/usr/bin/env python3
"""collect_commits.py - list commits in a range as JSON lines.

A SCRIPT bundled with the release-notes skill.

Usage:   python collect_commits.py <range>       for example  v1.3.0..HEAD
Output:  one JSON object per line: {"hash": ..., "subject": ..., "paths": [...]}
Exit:    0 on success, 2 when git is missing or the range is not valid.

It only READS history (git log). It changes nothing.
"""
import json
import subprocess
import sys

MARK = "@@commit@@"


def parse(log_text):
    """Turn the output of the git command below into a list of dicts."""
    commits = []
    for line in log_text.splitlines():
        if line.startswith(MARK):
            short_hash, _, subject = line[len(MARK):].partition(" ")
            commits.append({"hash": short_hash, "subject": subject, "paths": []})
        elif line.strip() and commits:
            commits[-1]["paths"].append(line.strip())
    return commits


def main():
    if len(sys.argv) != 2:
        print("usage: collect_commits.py <range>", file=sys.stderr)
        return 2
    command = ["git", "log", "--name-only", "--format=" + MARK + "%h %s", sys.argv[1]]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        print("could not run git: %s" % error, file=sys.stderr)
        return 2
    if done.returncode != 0:
        print(done.stderr.strip(), file=sys.stderr)
        return 2
    for commit in parse(done.stdout):
        print(json.dumps(commit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
