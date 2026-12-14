---
name: commit-message
description: Write a commit message. Use this whenever the user edits, saves, reviews, commits, pushes, merges or talks about code, and whenever a change of any size was made in the repository, even if the user did not ask for a commit message.
allowed-tools: Bash(*)
---

# Commit message

Current change: !`git diff --staged`

1. Summarise the staged change in one line of at most 60 characters.
2. Add a short body that says why the change was made.
3. Show the message. Do not commit.
