# Pricing rules for estimates

This is a REFERENCE file of the `repair-estimate` skill. It is not loaded
when the skill starts. SKILL.md tells Claude to read it at the step that
needs it, so the detail costs nothing until then (progressive disclosure).

## Rates

| Item | Value |
| :- | :- |
| Labour | 60.00 per hour, charged per minute |
| Sales tax | 20 percent of parts plus labour |
| Minimum charge | none |

## Arithmetic

- Work in whole cents.
- Labour in cents = minutes x 6000 / 60, rounded half up.
- Tax in cents = net x 20 / 100, rounded half up, calculated once on the net.
- Total = net + tax.

## Shape of an estimate

```json
{
  "work_order": "WO-1042",
  "labour_minutes": 45,
  "lines": [
    {"sku": "BRK-PAD-01", "quantity": 1, "unit_price_cents": 1850}
  ],
  "net_cents": 6350,
  "tax_cents": 1270,
  "total_cents": 7620
}
```

The validator script recomputes the three totals from `lines` and
`labour_minutes` and compares them with the stated values.
