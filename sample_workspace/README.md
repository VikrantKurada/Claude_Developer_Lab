# Sample workspace: the Spoke & Sprocket service desk

A small pretend repository for a bicycle repair workshop. The software is
tiny on purpose. What matters is the Claude Code configuration around it:
every file here is real and valid, and the lessons read these files instead
of describing them. The settings, hooks and MCP servers here apply only if
you open THIS folder in Claude Code; the lab's own root folder has none.

Nothing contains a real secret. `.env` holds placeholders, and `.mcp.json`
refers to environment variables.

## Scopes and who wins

Settings, highest precedence first: managed, command line (`--settings`),
local (`.claude/settings.local.json`), project (`.claude/settings.json`),
user (`~/.claude/settings.json`). Lists such as `permissions.allow` are
merged across scopes. Among rules, deny is checked first, then ask, then
allow. Memory files (CLAUDE.md) are all loaded, broadest first, and none
overrides another: later text is simply read later.

## File map

### Memory: instructions the model reads (guidance, not enforcement)

| File | What it is |
| :- | :- |
| `CLAUDE.md` | Project memory, shared by the team, loaded every session. Shows two `@` imports and comments that never reach the model. |
| `AGENTS.md` | Cross-tool agent instructions, pulled in by `@AGENTS.md`. |
| `docs/commands.md` | Command list, pulled in by `@docs/commands.md`. |
| `CLAUDE.local.md` | Personal project memory; gitignored in real life, loaded after `CLAUDE.md`. |
| `services/billing/CLAUDE.md` | Nested memory, loaded on demand when Claude works in that folder. |
| `.claude/rules/testing.md` | Rule with no frontmatter: loads every session. |
| `.claude/rules/billing-money.md`, `frontend.md`, `api.md` | Path-scoped rules (`paths` as a string, a brace pattern, a list): load only for matching files. |
| `docs/architecture.md`, `docs/supplier-contract.md` | Ordinary documents, read only when asked. The contract is what `contract-reader` reads. |

### Settings: what Claude Code enforces

| File | What it is |
| :- | :- |
| `.claude/settings.json` | Project settings: model, effort, `env`, permission rules (including `mcp__workshop__*` tools), `sandbox`, and the `hooks` block. |
| `.claude/settings.local.json` | Local scope. Its `allow` for `git push` loses to the project's `ask`. |
| `cli_settings.json` | Stand-in for a file passed with `--settings` for one run. |
| `_simulated_user/.claude/settings.json`, `CLAUDE.md`, `rules/personal.md` | SIMULATED user scope (`~/.claude/`). Copies for reading; Claude Code does not load them from here. |
| `_simulated_managed/managed-settings.json` | SIMULATED managed scope: a managed deny and `disableBypassPermissionsMode`. |
| `_simulated_managed/managed-settings.example.json` | Stricter variant: `allowManagedPermissionRulesOnly`, `allowManagedHooksOnly`. |
| `_simulated_managed/CLAUDE.md` | SIMULATED organisation-wide memory. |

### Hooks: code that runs on every matching event (`.claude/hooks/`)

| File | Event and matcher | Behaviour |
| :- | :- | :- |
| `protect_secrets.py` | PreToolUse, `Bash\|PowerShell\|Read\|Edit\|Write` | Exit 2 when `.env`, `.env.*` or `secrets/` is touched. |
| `protect_paths.py` | PreToolUse, `Write\|Edit` | Exit 2 for edits to `.env`, `secrets/`, `.git/`, `.claude/`, judged from the project root (`CLAUDE_PROJECT_DIR`, else the event's `cwd`). |
| `block_destructive.py` | PreToolUse, `Bash\|PowerShell` | Exit 2 for recursive deletes, force pushes, download-to-shell, dropped tables. |
| `guard_bash.py` | PreToolUse, `Bash\|PowerShell` | JSON answer: deny `git commit --no-verify` (or `-n`), ask on `git push`, and rewrite the parts sync to `--dry-run` when the whole command is that one script run. |
| `audit_log.py` | PostToolUse, `*` | Appends one JSON line per tool call to `.claude/hook_state/audit.jsonl`. |
| `require_tests.py` | Stop (no matcher) | Blocks finishing after a `.py` edit until `scripts/run_tests.py` passed. |
| `buggy_exit1.py` | not registered | Deliberately wrong: exits 1, which does not block. |

Each script's header explains its input fields and exit codes. Set the
environment variable `WORKSHOP_HOOK_STATE_DIR` to move the audit log and the
tests marker somewhere else.

Every hook can be run by hand: it reads one JSON object from standard input
(UTF-8) and answers with an exit code, and `guard_bash.py` and
`require_tests.py` also with JSON on standard output. The headers show a
ready-made line under TRY IT. How to type the JSON depends on the shell:
Command Prompt (cmd.exe) takes it bare, as in
`echo {"tool_name":"Bash","tool_input":{"command":"pytest -q"}} | python .claude/hooks/block_destructive.py`,
while PowerShell, Git Bash, macOS and Linux need single quotes around it.
The four PreToolUse guards fail closed: input they cannot read ends in exit
code 2, never in a traceback. They match text, so they catch accidents and
not a determined attacker; permission rules and the sandbox are the other
layers.

### Skills, commands, subagents

| File | What it is |
| :- | :- |
| `.claude/skills/repair-estimate/` | Skill `/repair-estimate` with `references/pricing-rules.md` (read on demand) and `scripts/validate_estimate.py` (run, not read). |
| `.claude/skills/release-notes/` | Skill with `allowed-tools`, `references/style.md`, `scripts/collect_commits.py`. |
| `.claude/skills/deploy-staging/SKILL.md` | `disable-model-invocation: true`: only a person can start it. |
| `.claude/skills/api-conventions/SKILL.md` | `user-invocable: false`: background knowledge for Claude only. |
| `.claude/commands/triage.md` | Older single-file command `/triage`, using `$ARGUMENTS`, `$0`, `$1`. |
| `.claude/agents/contract-reader.md` | Read-only subagent on a small model; fixed report format. |
| `.claude/agents/log-investigator.md` | Subagent with `effort: low`; digs through `logs/app.log`. |
| `.claude/agents/code-reviewer.md` | Reviewer subagent without Edit or Write. |

### MCP

| File | What it is |
| :- | :- |
| `.mcp.json` | Project MCP servers: `workshop` (stdio, `${WORKSHOP_DB:-./data/workshop.db}`) and `suppliers` (http, `Bearer ${WORKSHOP_MCP_TOKEN}`). |
| `mcp_server/workshop_server.py` | The `workshop` server in plain Python: `parts_search`, `workorders_get`, `payments_refund_preview`, `payments_refund`. Speaks MCP revisions 2025-11-25 and 2025-06-18 over stdio (the `initialize` handshake). A tool that fails returns a result with `isError: true`; an unknown tool or method returns a JSON-RPC error. |
| `config/settings.example.env` | Names of the environment variables, safe to read. |
| `.env` | FAKE placeholder file: the target for the deny rules and hooks. |

### Plugins and automation

| File | What it is |
| :- | :- |
| `.claude-plugin/marketplace.json` | Marketplace `lab-marketplace` listing the two plugins below. |
| `plugins/team-guardrails/` | Plugin: `.claude-plugin/plugin.json`, a skill, an agent, `hooks/hooks.json` with `scripts/protect_secrets.py`, `.mcp.json`, `README.md`. |
| `plugins/deploy-kit/` | Plugin whose manifest declares `dependencies` (a bare name and a version range); one skill; `README.md`. |
| `.github/workflows/assistant.yml` | Claude Code in GitHub Actions, key taken from a repository secret. |
| `prompts/triage/` | `v2.md`, `v3.md`, `manifest.json` (hash, model, score), `README.md`. |
| `releases/current.json`, `previous.json` | Which prompt version and model a release pins. |

### The pretend software

| File | What it is |
| :- | :- |
| `services/billing/invoice.py` | Invoice totals in cents and the refund limit of 100.00. |
| `services/workorders/orders.py` | Reads `data/workorders.json` and `data/parts.json`. |
| `services/**/__init__.py` | Package markers. |
| `tests/test_workshop_invoice.py`, `test_workshop_orders.py` | Unit tests (standard library). |
| `scripts/run_tests.py` | Runs the tests and writes the marker the Stop hook reads. |
| `scripts/sync_parts.py` | Harmless stand-in that `guard_bash.py` rewrites. |
| `web/app.tsx`, `web/package.json` | Front-end stub so the `web/**` rule has a match. |
| `logs/app.log` | 400 synthetic lines; the first timeout is on line 137. |
| `.gitignore` | Shows which Claude Code files are personal. |

## Seeing it live (optional)

1. Open a terminal in this folder (not the lab root) and start Claude Code.
2. Accept the trust prompt; the hooks and the allow rules wait for it. Claude
   Code also asks before it starts the project's `workshop` MCP server.
3. Look around with `/memory`, `/permissions`, `/hooks`, `/mcp`, `/agents`
   and `/skills`.
4. The hooks and the `workshop` MCP server are started as `python`. If your
   machine only has `python3`, change `"command"` in `.claude/settings.json`
   and in `.mcp.json`.

The `suppliers` server points at an address that does not exist and will
show as failed; that is expected. Its `Authorization` header refers to
`WORKSHOP_MCP_TOKEN` without a default, so while that variable is not set
the file still loads and `claude mcp list` reports a missing-variable
warning for that server. The sandbox setting has no effect on native Windows. A live session writes
`.claude/hook_state/`; delete that folder to reset.

## Running the pretend software

From this folder: `python scripts/run_tests.py` runs the 11 unit tests and
`python scripts/sync_parts.py --dry-run` prints what a sync would send.
Both use the standard library only and contact nothing.
