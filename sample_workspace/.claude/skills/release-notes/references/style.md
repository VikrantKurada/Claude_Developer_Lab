# Release note style

Reference file of the `release-notes` skill, read on demand.

## Headings, in this order

1. **New** - things a user can now do
2. **Changed** - behaviour that is different
3. **Fixed** - bugs that are gone
4. **Internal** - refactors, tests, tooling (keep to one line each)

## Sentences

- One line per change, written for the person at the front desk, not for a
  programmer. "Estimates now show out-of-stock parts", not "add stock flag".
- Start with the thing that changed, not with a verb in the past tense.
- No commit hashes, no author names, no ticket numbers in the text.
- Amounts are written as 18.50, never as cents.

## Never include

- Customer names or anything from a work order.
- Changes that were reverted inside the same range.
