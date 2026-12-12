# Instructions for coding agents

<!-- LEARNER NOTE: AGENTS.md is the cross-tool instruction file. This
     project's CLAUDE.md imports it with "@AGENTS.md", so Claude Code and
     other agent tools read the same conventions from one place. -->

These conventions apply to every automated assistant working in this
repository, whichever tool runs it.

## Conventions

- Branch names: `feature/<short-name>` or `fix/<short-name>`.
- Commit messages: imperative mood, under 72 characters on the first line.
- Python: standard library only, four-space indent, docstrings on public
  functions.
- TypeScript: strict mode, no `any`, components in `web/`.
- Every behaviour change comes with a test.

## Boundaries

- Do not touch `.env`, `secrets/` or `.git/`.
- Do not push; open a change for a person to review.
- Do not contact real suppliers or payment systems from tests.
