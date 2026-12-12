#!/usr/bin/env python3
"""validate_estimate.py - check the arithmetic of a repair estimate.

A SCRIPT bundled with the repair-estimate skill. The skill tells Claude to
run it instead of checking sums "in its head": code is exact, and only the
script's short output enters the conversation, not its source.

Usage:   python validate_estimate.py <estimate.json>
Exit:    0 when the estimate is consistent, 1 when it is not (problems are
         printed one per line), 2 when the file cannot be read.

The rates are repeated from references/pricing-rules.md on purpose: a skill
folder must work wherever it is copied, without importing project code.
"""
import json
import sys

LABOUR_CENTS_PER_HOUR = 6000
TAX_RATE_PERCENT = 20


def expected_totals(estimate):
    net = (estimate["labour_minutes"] * LABOUR_CENTS_PER_HOUR + 30) // 60
    for line in estimate["lines"]:
        net += line["unit_price_cents"] * line["quantity"]
    tax = (net * TAX_RATE_PERCENT + 50) // 100
    return {"net_cents": net, "tax_cents": tax, "total_cents": net + tax}


def find_problems(estimate):
    problems = []
    for line in estimate["lines"]:
        for field in ("unit_price_cents", "quantity"):
            if not isinstance(line[field], int) or isinstance(line[field], bool):
                problems.append("%s: %s must be a whole number" % (line.get("sku"), field))
    if problems:
        return problems
    for field, value in expected_totals(estimate).items():
        if estimate.get(field) != value:
            problems.append("%s is %r, expected %d" % (field, estimate.get(field), value))
    return problems


def main():
    if len(sys.argv) != 2:
        print("usage: validate_estimate.py <estimate.json>")
        return 2
    try:
        with open(sys.argv[1], encoding="utf-8") as source:
            estimate = json.load(source)
        problems = find_problems(estimate)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print("cannot read estimate: %r" % error)
        return 2
    if problems:
        print("\n".join(problems))
        return 1
    print("estimate OK: total %d cents" % estimate["total_cents"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
