<!-- LEARNER NOTE: a NESTED CLAUDE.md. Files in subfolders are not loaded at
     startup; Claude Code adds this one the first time Claude reads, writes
     or edits another file in services/billing/. It adds to the root
     CLAUDE.md, it does not replace it. -->

# Billing service

Extra care is needed here: mistakes cost real money.

- Every amount is an `int` number of cents. A `float` in this folder is a bug.
- Tax is added once, at the end of `invoice_total`, rounded half up.
- `check_refund` is the only place that decides whether a refund is allowed.
  Do not copy its limit into other files; import the constant.
- New behaviour needs a test in `tests/test_workshop_invoice.py` that uses
  exact cent values.
- Never log a customer name or a payment reference.
