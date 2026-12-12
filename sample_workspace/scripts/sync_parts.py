#!/usr/bin/env python3
"""sync_parts.py - pretend to push the local parts list to the supplier.

Usage:   python scripts/sync_parts.py [--dry-run]

This script exists so the hook .claude/hooks/guard_bash.py has something to
rewrite: when Claude runs it WITHOUT --dry-run, the hook adds the flag.

It is a stand-in. With or without the flag it only reads data/parts.json and
prints what a real sync would send. It contacts nothing and changes nothing.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    dry_run = "--dry-run" in sys.argv[1:]
    with open(os.path.join(ROOT, "data", "parts.json"), encoding="utf-8") as source:
        parts = json.load(source)
    mode = "DRY RUN" if dry_run else "LIVE (pretend)"
    print("[%s] would sync %d parts to the supplier catalogue" % (mode, len(parts)))
    for part in parts:
        print("  %s  stock=%d" % (part["sku"], part["stock"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
