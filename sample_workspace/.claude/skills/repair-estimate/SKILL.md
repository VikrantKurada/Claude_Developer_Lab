---
name: repair-estimate
description: Prepare a repair estimate for a work order with parts, labour, tax and a total. Use when the user asks what a repair will cost or asks for a quote for a work order such as WO-1042.
argument-hint: "[work-order-id]"
allowed-tools:
  - Read
  - Bash(python "${CLAUDE_SKILL_DIR}/scripts/validate_estimate.py" *)
---

# Repair estimate

Everything below the frontmatter is sent to the model when the skill runs,
so it is written as instructions. Notes for learners are in the workspace
README, not here: text in this file costs tokens on every use.

Prepare an estimate for work order `$ARGUMENTS`.

1. Get the work order with the `workorders_get` tool of the `workshop` MCP
   server. If that server is not connected, read `data/workorders.json`.
2. Price each part with `parts_search` (or `data/parts.json`).
3. Read `references/pricing-rules.md` in this skill's folder for the labour
   rate, the tax rate and the rounding rule. Do not guess them.
4. Write the estimate as JSON in the shape shown in that reference file and
   save it to the scratch location the user names (ask if none was given).
5. Check it. Run exactly:

   ```bash
   python "${CLAUDE_SKILL_DIR}/scripts/validate_estimate.py" <path-to-estimate.json>
   ```

   If the script reports a problem, fix the estimate and run it again.
6. Present the estimate as a short table with a total, and state which parts
   are out of stock.

Never promise a completion date. Never apply a discount unless the user
states one.
