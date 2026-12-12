# Commands

<!-- Imported by CLAUDE.md with "@docs/commands.md". Keeping the list here
     means it can change without touching the main memory file. -->

| Task | Command | Where |
| :- | :- | :- |
| Run the Python tests | `python scripts/run_tests.py` | repository root |
| Run one test file | `python -m unittest tests/test_workshop_invoice.py` | repository root |
| Rehearse the parts sync | `python scripts/sync_parts.py --dry-run` | repository root |
| Install front-end packages | `pnpm install` | `web/` |
| Run the front-end tests | `pnpm test` | `web/` |
| Start the front-desk screen | `pnpm dev` | `web/` |

The package manager for `web/` is **pnpm**. Do not use npm or yarn there.

The Python side has no package manager at all: standard library only.
