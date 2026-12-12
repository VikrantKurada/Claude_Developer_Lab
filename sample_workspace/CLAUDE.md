<!-- LEARNER NOTE (not sent to the model: Claude Code strips block-level HTML
     comments from CLAUDE.md before it adds the file to the conversation).
     This is PROJECT memory: committed, shared by the team, loaded at the
     start of every session in this folder. It is guidance, not enforcement.
     Hard rules also live in .claude/settings.json (permissions, hooks). -->

# Spoke & Sprocket service desk

Software for a small bicycle repair workshop: work orders, parts, invoices.

## Layout

- `services/workorders/` - work orders and the parts list (Python)
- `services/billing/` - invoices and refunds (Python; has its own CLAUDE.md)
- `web/` - front-desk screen (TypeScript, React)
- `mcp_server/` - the `workshop` MCP server that exposes parts and work orders
- `data/` - small JSON files that stand in for the database

<!-- LEARNER NOTE: the two lines below are IMPORTS. "@path" pulls another
     file into this one, relative to this file. Imports may nest, to a depth
     of four hops. The first one makes this project work for tools that read
     AGENTS.md as well; the second keeps the command list out of this file. -->

@AGENTS.md
@docs/commands.md

## Rules that matter

- Never issue a refund above 100.00 without approval from the shift lead.
  Preview first with `payments_refund_preview`, then ask.
- Money is a whole number of cents. Never use floats for money.
- Never read or print `.env` or anything under `secrets/`. Variable names
  are documented in `config/settings.example.env`.
- Python code uses the standard library only. Do not add dependencies.
- After changing Python code, run `python scripts/run_tests.py`.

## How we work

- Small changes, one concern per change, with a test.
- Customer names never appear in logs, commit messages or test data.
- If a task touches `services/billing/`, say so in the summary.
