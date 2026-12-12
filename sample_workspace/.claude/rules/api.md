---
paths:
  - "mcp_server/**/*.py"
  - "services/**/api*.py"
---

# Interfaces other programs call

<!-- LEARNER NOTE: "paths" may also be a YAML list of several patterns. -->

- Tool names are `noun_verb` in lower case: `parts_search`, `workorders_get`.
- A tool that changes something has a read-only twin ending in `_preview`.
- Every tool returns text the model can read; errors start with `Error:`.
- Never remove or rename a tool without a release note: other people's
  permission rules name it (`mcp__workshop__parts_search`).
