---
paths: services/billing/**/*.py
---

# Money handling

<!-- LEARNER NOTE: a PATH-SCOPED rule. "paths" is the only frontmatter field
     a rule file has. This rule enters the conversation only when Claude
     works with a file that matches the pattern, so it costs nothing in
     sessions that never touch billing code. -->

- Amounts are integers in cents: `1850`, not `18.50`.
- Never call `float()` or `round()` on money. Use integer arithmetic.
- Round half up, once, at the end of a calculation.
- Name variables with the unit: `total_cents`, not `total`.
- Refund logic stays in `check_refund`.
