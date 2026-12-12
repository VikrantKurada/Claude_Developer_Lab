"""Invoice arithmetic for the workshop.

Rules this file follows (see .claude/rules/billing-money.md):
  * money is a whole number of cents (int), never a float
  * tax is added once, at the very end, and rounded half up
  * a refund above the approval limit needs a named approver
"""

TAX_RATE_PERCENT = 20          # sales tax applied to parts and labour
LABOUR_CENTS_PER_HOUR = 6000   # 60.00 per hour
REFUND_APPROVAL_LIMIT_CENTS = 10000  # refunds above 100.00 need approval


class RefundNeedsApproval(Exception):
    """Raised when a refund above the limit has no approver."""


def labour_cents(minutes):
    """Price of labour for a number of minutes, rounded half up to a cent."""
    if minutes < 0:
        raise ValueError("minutes cannot be negative")
    return (minutes * LABOUR_CENTS_PER_HOUR + 30) // 60


def invoice_total(lines, labour_minutes=0):
    """Return (net, tax, gross) in cents.

    lines is a list of (unit_price_cents, quantity) pairs.
    """
    net = labour_cents(labour_minutes)
    for unit_price_cents, quantity in lines:
        if quantity < 0 or unit_price_cents < 0:
            raise ValueError("prices and quantities cannot be negative")
        net += unit_price_cents * quantity
    tax = (net * TAX_RATE_PERCENT + 50) // 100
    return net, tax, net + tax


def check_refund(amount_cents, approved_by=None):
    """Validate a refund request and return a small record of it.

    A refund of more than 100.00 must name who approved it. The same rule is
    written in CLAUDE.md as guidance and asked about by a permission rule on
    the mcp__workshop__payments_refund tool; this function is the last line.
    """
    if amount_cents <= 0:
        raise ValueError("a refund must be a positive amount")
    if amount_cents > REFUND_APPROVAL_LIMIT_CENTS and not approved_by:
        raise RefundNeedsApproval(
            "refund of %d cents is above the limit and has no approver" % amount_cents
        )
    return {"amount_cents": amount_cents, "approved_by": approved_by}
