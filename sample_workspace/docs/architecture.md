# Architecture in one page

This file is NOT imported by CLAUDE.md. Claude reads it only when a task
needs it, which keeps it out of every session's starting context.

```text
front desk (web/)  --->  workorders service  --->  data/*.json
                              |
                              v
                        billing service  (invoices, refunds)

Claude Code  --MCP-->  workshop server (mcp_server/)  ---> the same services
```

## Decisions

- **Cents, not floats.** Every amount is an integer number of cents.
- **Refund limit.** Refunds above 100.00 need a named approver. The rule is
  stated in CLAUDE.md, asked about by a permission rule, and checked again
  in `services/billing/invoice.py`.
- **JSON files instead of a database.** Enough for a teaching repository.
- **One MCP server for the workshop's own data, one remote server for the
  supplier.** See `.mcp.json`.
