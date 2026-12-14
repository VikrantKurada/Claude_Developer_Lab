# Review: wrong parts in repair quotes (first draft, written the evening of 13 November)

Summary: Quotes had wrong parts for a few days. It is fixed now.

Cause: Release r212 changed the quote e-mail template and broke the part names. Tom should have tested it properly before deploying late on a Friday.

Priya carelessly renamed a column in the parts export without telling anyone.

Detection: Support failed to notice the tickets for days.

Actions:
- Everyone must be more careful with deploys.
- Priya to double-check catalogue edits in future.
- Improve monitoring.
- Remember to read the release notes.
