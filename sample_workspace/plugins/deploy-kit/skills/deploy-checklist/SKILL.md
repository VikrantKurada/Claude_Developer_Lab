---
name: deploy-checklist
description: Walk through the workshop's deployment checklist before a release.
disable-model-invocation: true
---

# Deployment checklist

Started by a person as `/deploy-kit:deploy-checklist`.

1. Confirm the tests passed: `python scripts/run_tests.py`.
2. Confirm the release notes exist for this version.
3. Confirm no file under `services/billing/` changed without a reviewer.
4. List what is still open and stop. This checklist deploys nothing.
