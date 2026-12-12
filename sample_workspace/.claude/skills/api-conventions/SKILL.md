---
name: api-conventions
description: Naming and error conventions for the workshop MCP tools and service functions. Use when adding or changing a tool in mcp_server/ or a public function in services/.
user-invocable: false
---

# Interface conventions

`user-invocable: false` hides this skill from the `/` menu. It is background
knowledge: Claude loads it when the description matches the task, and a
person has no reason to run it as a command.

- Tool names are `noun_verb`, lower case, with underscores.
- A tool that changes something has a read-only twin ending in `_preview`.
- Inputs are flat: strings and whole numbers. Money is `amount_cents`.
- Errors are text that starts with `Error:` and says what to do next.
- A work order id looks like `WO-` followed by four digits.
- Update `.claude/settings.json` permission rules when a tool is added:
  read-only tools may be allowed, tools that move money must be asked about.
