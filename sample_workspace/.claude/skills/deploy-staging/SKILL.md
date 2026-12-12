---
name: deploy-staging
description: Deploy the current branch to the staging environment and report the result.
disable-model-invocation: true
argument-hint: "[branch]"
---

# Deploy to staging

`disable-model-invocation: true` means only a person can start this skill,
by typing `/deploy-staging`. Claude never starts it on its own judgement,
which is what you want for anything with side effects.

Deploy branch `$ARGUMENTS` (the current branch when no name is given).

1. Run `python scripts/run_tests.py`. Stop if anything fails.
2. Show the list of commits that would be deployed and wait for a yes.
3. Rehearse the parts sync: `python scripts/sync_parts.py --dry-run`.
4. This teaching repository has no staging environment. Say so, list the
   steps a real deployment would take next, and stop.
