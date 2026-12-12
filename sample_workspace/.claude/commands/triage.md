---
description: Triage a ticket and suggest who should pick it up and how urgent it is.
argument-hint: "[ticket-id] [priority]"
allowed-tools: Read, Grep, Glob
---

Triage ticket $0 with reported priority $1.

(Everything typed after the command name is also available in one piece as:
$ARGUMENTS)

This file is a COMMAND in the older single-file form: `.claude/commands/`
plus a file name gives the command `/triage`. It works like a skill but
cannot carry reference files or scripts. Example: `/triage BILL-482 high`.

1. Search the code for the area the ticket id points at. A `BILL-` prefix
   means `services/billing/`, `WO-` means `services/workorders/`, `WEB-`
   means `web/`.
2. Read the most likely file and the tests next to it.
3. Answer in exactly this shape:

   - Area:
   - Likely cause (one sentence):
   - Files to look at:
   - Suggested priority, and whether you agree with "$1":
   - First step:

Do not change any file. This command only reads.
