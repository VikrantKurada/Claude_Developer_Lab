# team-guardrails plugin

A plugin packages Claude Code configuration so a whole team installs the
same thing. This one bundles four kinds of component.

| Path | Component | Name once installed |
| :- | :- | :- |
| `.claude-plugin/plugin.json` | manifest (only `name` is required) | `team-guardrails` |
| `skills/release-notes/SKILL.md` | skill | `/team-guardrails:release-notes` |
| `agents/log-investigator.md` | subagent | `team-guardrails:log-investigator` |
| `hooks/hooks.json` | hook configuration | fires on every matching tool call |
| `scripts/protect_secrets.py` | script the hook runs | - |
| `.mcp.json` | MCP server definition | `plugin:team-guardrails:team-status` |

Only the manifest lives in `.claude-plugin/`. Every component sits at the
plugin root.

## What changes when configuration moves into a plugin

- Skills and agents gain the plugin name as a prefix.
- Hook commands find their scripts through `${CLAUDE_PLUGIN_ROOT}`, not
  `${CLAUDE_PROJECT_DIR}`. `hooks/hooks.json` uses the shell form here, so
  the path is wrapped in double quotes; the project's own
  `.claude/settings.json` shows the exec form with `args`.
- A plugin agent cannot set `hooks`, `mcpServers` or `permissionMode` in its
  frontmatter. Those fields are ignored for plugin agents.
- Tools of a plugin's MCP server are named
  `mcp__plugin_<plugin>_<server>__<tool>`.

## Environment variables

| Variable | Needed | Purpose |
| :- | :- | :- |
| `TEAM_STATUS_MCP_URL` | no | Address of the status server. Falls back to a placeholder address that does not exist. |

No credential is stored in this plugin. The placeholder server needs none.

## Trying it

The marketplace file at the workspace root, `.claude-plugin/marketplace.json`,
lists this plugin under the marketplace name `lab-marketplace`, so its
install id is `team-guardrails@lab-marketplace`. The documentation describes
`claude --plugin-dir <folder>` for loading a plugin for one session and
`claude plugin validate <folder>` for checking it. Both are optional here.
