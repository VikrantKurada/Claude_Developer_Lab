# Review instructions for pricing-service

## What Important means here

Important is for a problem that would charge a wrong amount, lose or leak
customer data, double-book a stand, or make a release impossible to undo.
Style, naming, structure and missing comments are Nit at most.

## Evidence

Every finding names one line of the change and says what goes wrong there,
with an example input. No line, no finding. "May", "might" and "possible"
without an example are not findings.

## Cap the nits

Report at most 3 Nits per review. If there are more, keep the most useful.

## Do not report

- Anything CI already checks: lint, formatting, types, unused imports
- Generated files under `src/gen/`
- Lock files: `*.lock`

## Always check

- Prices are rounded once, at the end, after tax
- Log lines and exports contain no email address, phone number or password
- Every query is limited to the caller's workshop
