---
name: release-notes
description: Draft release notes from merged changes. Use when the user asks for a changelog, release notes or a summary of what shipped.
allowed-tools: Bash(git log *) Read
---

# Release notes

Draft release notes for the range the user names (`$ARGUMENTS`). If no range
was given, ask for one; do not guess.

1. List the commits. Prefer the bundled script, which prints one JSON object
   per commit:

   ```bash
   python "${CLAUDE_SKILL_DIR}/scripts/collect_commits.py" <range>
   ```

   Running it needs approval, because only `git log` and `Read` are
   pre-approved for this skill. `git log --oneline <range>` also works.
2. Read `references/style.md` in this skill's folder and follow it.
3. Group the changes under the headings the style file lists. Leave out a
   heading that has no entries.
4. Mention anything that touches `services/billing/` under its own bullet,
   so the person who checks money changes can find it.
5. Output Markdown only. Do not write a file unless asked.
