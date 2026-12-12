# Testing

<!-- LEARNER NOTE: a rule file with NO frontmatter. Every .md file under
     .claude/rules/ without a "paths" field loads at the start of every
     session, like CLAUDE.md. Rules split a long CLAUDE.md into topics. -->

- Tests use `unittest` from the standard library.
- Test files are named `tests/test_workshop_<area>.py`.
- Assert exact values. For money, assert exact cents.
- A test never reads `.env`, never needs the network and never writes
  outside a temporary folder.
- Run everything with `python scripts/run_tests.py` before saying a task is
  finished.
