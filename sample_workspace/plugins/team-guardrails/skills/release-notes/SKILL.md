---
name: release-notes
description: Draft release notes from merged changes. Use when the user asks for a changelog, release notes or a summary of what shipped.
allowed-tools: Bash(git log *) Read
---

# Release notes (plugin edition)

Inside a plugin a skill is namespaced by the plugin name, so this one is
`/team-guardrails:release-notes`. It cannot clash with the project's own
`/release-notes` in `.claude/skills/`.

Draft release notes for the range the user names (`$ARGUMENTS`). If no range
was given, ask for one.

1. List the commits with `git log --oneline <range>`.
2. Group them under New, Changed, Fixed and Internal. Leave out a heading
   with no entries.
3. One line per change, written for the person using the software.
4. No commit hashes, no author names, no customer names.
5. Output Markdown only. Do not write a file unless asked.
