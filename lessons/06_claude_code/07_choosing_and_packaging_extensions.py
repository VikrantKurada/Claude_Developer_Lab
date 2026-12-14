"""
Lesson 6.7: Choosing the right mechanism and packaging it as a plugin

WHAT YOU WILL LEARN
-------------------
* How to pick between CLAUDE.md, a rules file, a skill, a slash command, a
  hook, a subagent and an MCP server, using four questions: always-on or on
  demand? guidance or enforcement? main conversation or isolated? one
  repository or many?
* What each mechanism costs in context, and what happens when two copies with
  the same name exist.
* How a plugin is laid out (a tiny manifest plus folders at the plugin root),
  the path rules that keep it portable, and how its parts get namespaced.
* How a marketplace file lists plugins, how two settings keys roll them out to
  a team, and how a managed allowlist governs where plugins may come from.
* Why a pinned version string keeps everyone on an old copy, and how to test a
  plugin on a clean machine before announcing it.
* How to review someone else's plugin before installing it: what it runs, where
  it connects and what it adds to the context; and which copy answers when an
  organisation, a person and a repository each have a skill of the same name.

WHY IT MATTERS
--------------
A team workflow put in the wrong place fails quietly. A security rule written
as a CLAUDE.md line is advice the model may not follow. A long procedure in
CLAUDE.md costs tokens on every request. A plugin with one absolute path works
only on its author's laptop, and a forgotten version bump means nobody gets
the fix. Choosing well, then packaging what already works, is what turns one
person's setup into something a whole team can rely on.

HOW TO RUN
----------
    python run.py 6.7                    step 3 asks your local Ollama model (3 calls)
    python run.py 6.7 --offline          scripted replies, no model needed
    python run.py 6.7 --provider claude  step 3 asks Claude (3 small calls)

Everything else in the lesson is plain Python reading files: it never runs the
`claude` command. Step 9 prints the commands to run yourself.

WORDS USED
----------
plugin        A folder that bundles skills, agents, hooks, MCP servers and more
              into one unit that Claude Code can install.
manifest      .claude-plugin/plugin.json inside a plugin: its name and metadata.
marketplace   A catalog of plugins: a .claude-plugin/marketplace.json file,
              usually in a git repository.
plugin id     <plugin name>@<marketplace name>, e.g. team-guardrails@lab-marketplace.
namespacing   Prefixing a plugin's parts with the plugin name
              (/team-guardrails:release-notes) so two plugins never clash.
managed       Settings an organisation's administrators deliver to every
settings      machine; users cannot override them.
always-on     Tokens a plugin adds to every session where it is enabled (names
cost          and descriptions), whether or not any of its parts is used.
monitor       A shell command from a plugin that Claude Code keeps running in
              the background; what it prints reaches Claude.

Sources: https://code.claude.com/docs/en/features-overview and the plugin pages
under https://code.claude.com/docs/en/plugins/ (manifest reference, marketplace
reference, loading reference, organisation management, security, components,
measure, dependencies, mods). Steps 10 and 11 also use
https://code.claude.com/docs/en/skills, /hooks, /mcp, /permissions,
/settings-reference and /changelog.
"""

# --- Standard opening of every lesson ---------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json                          # noqa: E402
import re                            # noqa: E402
import shutil                        # noqa: E402
from urllib.parse import urlparse    # noqa: E402

from lab import (ROOT, Script, chat, claude_request, current_provider,  # noqa: E402
                 run_lesson, show)

DATA = Path(__file__).resolve().parent / "data"
WORKSPACE = ROOT / "sample_workspace"            # read-only shared example repository
GOOD_PLUGIN = WORKSPACE / "plugins" / "team-guardrails"
BROKEN_PLUGIN = DATA / "07_broken_plugin"
OUTSIDE_PLUGIN = DATA / "07_handy_plugin"        # made up; reviewed in step 10, never run


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def rel(path: Path) -> str:
    """A path as it would be typed from the lab root, with forward slashes."""
    return path.resolve().relative_to(ROOT).as_posix()


# --------------------------------------------------------------------------- #
# Part 1: choosing a mechanism
# --------------------------------------------------------------------------- #

# The eight answers the lesson can give. "slash command" is a skill that only a
# person may start (frontmatter `disable-model-invocation: true`). Current
# Claude Code has merged custom commands into skills; the older
# .claude/commands/*.md files still work (lesson 6.6 covers authoring both).
MECHANISMS = ["CLAUDE.md", "rules file", "skill", "slash command",
              "hook", "subagent", "MCP server", "plugin"]


def choose_mechanisms(traits: list[str]) -> list[tuple[str, str]]:
    """A readable rule cascade: yes/no traits in, (mechanism, reason) pairs out.

    It returns a LIST because real needs often want two mechanisms at once,
    for example a hook that runs the linter plus a skill that says how to fix
    what it finds. A plugin is never the whole answer: it is the box that
    ships the other pieces to more repositories."""
    picks = []
    # Guidance or enforcement? CLAUDE.md, rules and skills are instructions
    # the model reads and usually follows. A hook is code Claude Code itself
    # runs on every matching event, whatever the model decided. Anything that
    # must hold 100% of the time ("never read .env") needs a hook (and,
    # usually, a permissions.deny rule as a second layer; see lesson 6.3).
    if "every_time" in traits:
        picks.append(("hook", "must hold every time: a hook is enforcement, not advice"))
    # Data or actions outside the repository: an MCP server gives Claude tools
    # for that system, with the connection handled by the server (module 4).
    if "external_system" in traits:
        picks.append(("MCP server", "lives outside the repo: give Claude tools for it"))
    # Always-on or on demand? CLAUDE.md is loaded at the start of every
    # session and sent with every request, so it is for short facts every
    # task needs (build and test commands, core conventions).
    if "always_needed" in traits:
        picks.append(("CLAUDE.md", "every session needs it: always-on context"))
    # A rules file in .claude/rules/ with `paths:` frontmatter loads only when
    # Claude works with matching files, so billing rules cost nothing in a
    # session that never touches billing (lesson 6.2 shows the loading).
    if "some_paths" in traits:
        picks.append(("rules file", "only some files: a paths-scoped rule loads just for them"))
    # A skill's body loads only when it is used. If only a person should start
    # it (it deploys, sends or deletes), make it user-only: the model can then
    # not start it, and its description stays out of the context entirely.
    if "person_started_side_effects" in traits:
        picks.append(("slash command", "a person must start it: skill with disable-model-invocation"))
    elif "on_demand_procedure" in traits:
        picks.append(("skill", "needed for some tasks only: loads on demand"))
    # Main conversation or isolated? A subagent works in its own context
    # window and hands back only a summary, so 400 log lines never reach the
    # main conversation.
    if "noisy_side_work" in traits:
        picks.append(("subagent", "noisy side work: own context, only a summary returns"))
    # One repository or many? Package what already works as a plugin.
    if "many_repos" in traits:
        picks.append(("plugin", "several repos need it: ship the pieces as one plugin"))
    if not picks:
        picks.append(("CLAUDE.md", "no strong signal: start with one line in CLAUDE.md"))
    return picks


# What the model is told in step 3. Short on purpose: the same guide works for
# a small local model and for Claude.
CHOOSER_SYSTEM = """You help a software team decide where a Claude Code customization belongs.
Pick exactly ONE mechanism for the need you are given:
- CLAUDE.md: short facts every session needs (commands, core conventions).
- rules file: conventions for only some files or folders (.claude/rules/ with paths).
- skill: a procedure or reference used only for some tasks.
- slash command: a procedure only a person may start because it has side effects.
- hook: something that must happen or be blocked every time, without exception.
- subagent: noisy side work whose details the main conversation does not need.
- MCP server: data or actions in a system outside the repository.
- plugin: the same setup is needed in several repositories.
Answer with JSON only: {"mechanism": "...", "reason": "one short sentence"}."""

# Structured output: the reply must match this JSON Schema. On Ollama it is
# sent as the `format` field; on Claude it becomes
# output_config={"format": {"type": "json_schema", ...}} (lesson 2.2). Claude
# requires "additionalProperties": false on every object in such a schema.
CHOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "mechanism": {"type": "string", "enum": MECHANISMS},
        "reason": {"type": "string"},
    },
    "required": ["mechanism", "reason"],
    "additionalProperties": False,
}


def parse_choice(text: str) -> dict | None:
    """Read the model's JSON answer, or return None if it is unusable.

    Even with a schema, never trust model output blindly: a local model can
    wrap the JSON in prose, and any model can stop early (max_tokens). The
    lesson must say what happened instead of crashing."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("mechanism") not in MECHANISMS:
        return None
    return data


# --------------------------------------------------------------------------- #
# Part 2: a plugin linter (a TEACHING MODEL of the documented rules)
# --------------------------------------------------------------------------- #
# `claude plugin validate <path>` is the real, authoritative check and covers
# far more. This small linter checks the handful of rules that most often
# break a team's first plugin, so you can see each rule as code.

# Regular expressions (text patterns) used by the linter, in plain words:
# KEBAB          lowercase words joined by single hyphens: "team-guardrails".
# ABSOLUTE_PATH  a path tied to one machine: /Users/..., /home/..., C:\..., ~/...
# ENV_REFERENCE  ${NAME} or ${NAME:-default}; captures NAME.
# LITERAL_SECRET one unbroken run of 8+ letters/digits (optionally after
#                "Bearer "): what a pasted token looks like.
KEBAB = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
ABSOLUTE_PATH = re.compile(r"(^|[\s\"'])(/Users/|/home/|[A-Za-z]:[\\/]|~/)")
ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-[^}]*)?\}")
LITERAL_SECRET = re.compile(r"^(Bearer\s+)?[A-Za-z0-9_\-]{8,}$")
# Manifest keys that may point at custom component folders or files.
COMPONENT_KEYS = ("skills", "commands", "agents", "hooks", "mcpServers", "outputStyles")
# Variables Claude Code sets itself, so a plugin README need not document them.
PLUGIN_VARIABLES = {"CLAUDE_PLUGIN_ROOT", "CLAUDE_PLUGIN_DATA", "CLAUDE_PROJECT_DIR"}


def lint_plugin(root: Path) -> list[tuple[str, str]]:
    """Return (level, message) findings. "error": it fails validation or does
    not load. "warning": it loads, but breaks on other machines or leaks."""
    findings = []
    meta_dir = root / ".claude-plugin"

    # The manifest is OPTIONAL. Without it Claude Code still loads whatever it
    # finds in the standard folders and takes the name from the marketplace
    # entry (or the folder name with --plugin-dir). When present, `name` is its
    # only required key: kebab-case, and never a space, @, : or slash, because
    # every component is namespaced under it (and a plugin loaded with
    # --plugin-dir gets the id <name>@inline). For a marketplace install, the
    # id uses the marketplace ENTRY name instead (step 6).
    manifest = {}
    if (meta_dir / "plugin.json").exists():
        manifest = load_json(meta_dir / "plugin.json")
        name = manifest.get("name", "")
        if not name:
            findings.append(("error", "plugin.json has no \"name\" (its only required key)"))
        elif any(char in name for char in " @:/\\"):
            findings.append(("error", f"name {name!r} contains a space, @, : or slash; use kebab-case"))
        elif not KEBAB.match(name):
            findings.append(("warning", f"name {name!r} is not kebab-case"))

    # Only the manifest lives in .claude-plugin/. skills/, agents/, hooks/ and
    # the rest go at the plugin ROOT; inside .claude-plugin/ they are never found.
    if meta_dir.is_dir():
        for item in sorted(meta_dir.iterdir()):
            if item.name != "plugin.json":
                findings.append(("error", f".claude-plugin/{item.name} is a component inside "
                                          ".claude-plugin/; move it to the plugin root"))

    # Custom component paths in the manifest must be relative, start with ./
    # and stay inside the plugin. Two documented exceptions to the ./ rule:
    # "skills" also accepts "." (the plugin root) and "mcpServers" also
    # accepts an https:// URL of an MCP bundle. An installed plugin is
    # usually COPIED into a cache folder, and nothing outside the plugin
    # folder is copied, so ../shared does not exist on anyone else's machine
    # (Claude Code rejects such a path even when the plugin loads in place).
    for key in COMPONENT_KEYS:
        value = manifest.get(key)
        if isinstance(value, str):
            paths = [value]
        elif isinstance(value, list):
            paths = [item for item in value if isinstance(item, str)]
        else:
            paths = []          # absent, or an inline definition (no path to check)
        for path in paths:
            if key == "mcpServers" and path.startswith("https://"):
                continue        # a bundle URL, downloaded at install: no local path
            if ".." in path:
                findings.append(("error", f"\"{key}\": {path!r} contains '..' (escapes the plugin)"))
            elif not path.startswith("./") and not (key == "skills" and path == "."):
                findings.append(("error", f"\"{key}\": {path!r} must start with ./"))
            elif not (root / path).exists():
                findings.append(("error", f"\"{key}\": {path!r} does not exist"))

    # hooks/hooks.json wraps the event map in a top-level "hooks" key. (In
    # settings.json the event map sits under "hooks" too; a hooks FILE without
    # that wrapper fails to load.)
    hook_commands = []
    hooks_file = root / "hooks" / "hooks.json"
    if hooks_file.exists():
        hooks_data = load_json(hooks_file)
        if "hooks" not in hooks_data:
            findings.append(("error", "hooks/hooks.json has no top-level \"hooks\" key, so it does not load"))
        # Collect every command so the checks below can read them. If the
        # wrapper is missing, read the bare event map anyway: one broken file
        # should still get all its other findings in a single run.
        for groups in hooks_data.get("hooks", hooks_data).values():
            for group in groups:
                for hook in group.get("hooks", []):
                    if hook.get("type") == "command":
                        hook_commands.append(hook.get("command", ""))
    for command in hook_commands:
        # ${CLAUDE_PLUGIN_ROOT} is the absolute path of the INSTALLED copy of
        # the plugin, wherever it ended up. A hard-coded path works only where
        # the author keeps their files.
        if ABSOLUTE_PATH.search(command):
            findings.append(("warning", f"hook uses an absolute path: {command}"))
        # ${CLAUDE_PROJECT_DIR} is the current project. The docs offer it for
        # project-local scripts and config, so it is not an error. But a
        # plugin hook that calls a script there depends on every repository
        # having that script: the plugin is not self-contained. (This check
        # is this lesson's own portability rule, not a validator message.)
        # Ship the script inside the plugin and point at it with
        # ${CLAUDE_PLUGIN_ROOT}. (And delete the original project hook, or it
        # runs twice.)
        if "${CLAUDE_PROJECT_DIR}" in command:
            findings.append(("warning", f"hook calls a script in the project, not the plugin: {command}"))
        # In the shell form ("command" as one string) a path with spaces must
        # be quoted to stay one argument. The exec form ("args" list) needs no
        # quoting; the workspace's .claude/settings.json uses that form.
        if "${CLAUDE_PLUGIN_ROOT}" in command and '"${CLAUDE_PLUGIN_ROOT}' not in command:
            findings.append(("warning", f"${{CLAUDE_PLUGIN_ROOT}} is not quoted: {command}"))

    # MCP servers: a header value that is a literal token is a committed secret.
    # Refer to an environment variable instead, e.g. "Bearer ${TEAM_TOKEN}".
    mcp_file = root / ".mcp.json"
    mcp_text = ""
    servers = {}
    if mcp_file.exists():
        mcp_text = mcp_file.read_text(encoding="utf-8")
        servers = json.loads(mcp_text).get("mcpServers", {})
    for server, config in servers.items():
        for header, value in config.get("headers", {}).items():
            if "${" not in value and LITERAL_SECRET.match(value):
                findings.append(("warning", f"MCP server {server!r}: header {header} looks like a "
                                            "literal credential; never commit one"))

    # Every environment variable the plugin reads must be documented, or the
    # plugin breaks on a teammate's machine in a way only the author understands.
    # (The three plugin path variables are set by Claude Code itself.)
    used = set(ENV_REFERENCE.findall(mcp_text + json.dumps(hook_commands))) - PLUGIN_VARIABLES
    readme = (root / "README.md").read_text(encoding="utf-8") if (root / "README.md").exists() else ""
    for variable in sorted(used):
        if variable not in readme:
            findings.append(("warning", f"${{{variable}}} is used but README.md does not document it"))

    # A CLAUDE.md at the plugin root is NOT loaded. Put instructions in a skill.
    if (root / "CLAUDE.md").exists():
        findings.append(("warning", "CLAUDE.md at the plugin root is not loaded; use a skill"))
    return findings


def print_findings(label: str, findings: list[tuple[str, str]]) -> None:
    # Same three outcomes as the real validator: passed, passed with
    # warnings, failed.
    errors = sum(1 for level, _ in findings if level == "error")
    warnings = len(findings) - errors
    if errors:
        verdict = f"FAIL ({errors} errors, {warnings} warnings)"
    else:
        verdict = f"PASS with {warnings} warnings" if warnings else "PASS"
    show.value(label, verdict)
    for level, message in findings:
        show.note(f"{level.upper()}: {message}")


# --------------------------------------------------------------------------- #
# Part 3: marketplace, team settings and the managed allowlist
# --------------------------------------------------------------------------- #

MARKETPLACE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def lint_marketplace(root: Path) -> tuple[list[tuple[str, str]], list[list[str]]]:
    """Check root/.claude-plugin/marketplace.json; return findings and table rows."""
    findings, rows = [], []
    market = load_json(root / ".claude-plugin" / "marketplace.json")
    # name, owner and plugins are the three required top-level keys. The name
    # is what people type after @ in a plugin id, so it is restricted to
    # letters, digits, ".", "_" and "-".
    if not MARKETPLACE_NAME.match(market.get("name", "")) or ".." in market.get("name", ""):
        findings.append(("error", f"marketplace name {market.get('name')!r} is not valid"))
    if not market.get("owner", {}).get("name"):
        findings.append(("error", "owner.name is required"))
    for entry in market.get("plugins", []):
        name, source = entry.get("name"), entry.get("source")
        # A relative source is a folder inside the marketplace repository,
        # resolved from the marketplace ROOT (the folder that contains
        # .claude-plugin/), not from .claude-plugin/ itself. "." alone means
        # the marketplace root is the plugin. (Bare names under
        # metadata.pluginRoot are also allowed; this model does not cover them.)
        if isinstance(source, str):
            if not (source.startswith("./") or source == ".") or ".." in source:
                findings.append(("error", f"{name}: source {source!r} must start with ./ and avoid '..'"))
                continue
            manifest_path = root / source / ".claude-plugin" / "plugin.json"
            manifest = load_json(manifest_path) if manifest_path.exists() else {}
            # The ENTRY name is the install key (what goes in enabledPlugins);
            # the MANIFEST name is what components are namespaced under. They
            # may differ, but then people install one name and type another.
            if manifest.get("name") and manifest["name"] != name:
                findings.append(("warning", f"entry {name!r} but manifest says {manifest['name']!r}"))
            rows.append([name, source, manifest.get("name", "-"), manifest.get("version", "-")])
        else:
            # Remote sources: github, url, git-subdir, npm, archive (and more).
            # A git-based source can be pinned with "sha" (a full commit SHA),
            # so the files you reviewed are the files people get. (The
            # workspace lists only relative sources, so this branch is for
            # your own marketplaces.)
            kind = (source or {}).get("source", "?")
            if kind in ("github", "url", "git-subdir") and not source.get("sha"):
                findings.append(("warning", f"{name}: {kind} source is not pinned with \"sha\""))
            rows.append([name, json.dumps(source), "(fetched at install)", "-"])
    return findings, rows


def source_host(source: dict) -> str | None:
    """The host a github, git or url marketplace source is fetched from."""
    if source.get("source") == "github":
        return "github.com"
    if source.get("source") in ("git", "url"):
        return urlparse(source.get("url", "")).hostname
    return None


def allowlist_entry_matches(entry: dict, source: dict) -> bool:
    """One strictKnownMarketplaces entry against one marketplace source,
    following the documented matching rules for the entry types used here."""
    if entry.get("source") == "hostPattern":
        # A regular expression tested against the HOST; anchor it with ^ and $.
        host = source_host(source)
        return host is not None and re.search(entry["hostPattern"], host) is not None
    if entry.get("source") != source.get("source"):
        return False
    if entry["source"] == "github":
        wanted, actual = entry.get("repo", ""), source.get("repo", "")
        if wanted.endswith("/*"):
            # Owner wildcard: any repository of exactly that owner. It matches
            # any path unless the entry pins one, but `ref` is still exact.
            same_repo = actual.split("/")[0] == wanted[:-2] and "/" in actual
            same_path = "path" not in entry or entry.get("path") == source.get("path")
        else:
            same_repo, same_path = wanted == actual, entry.get("path") == source.get("path")
        # Exact ref: an entry WITHOUT ref does not cover a source WITH one.
        return same_repo and same_path and entry.get("ref") == source.get("ref")
    if entry["source"] == "git":
        return all(entry.get(key) == source.get(key) for key in ("url", "ref", "path"))
    return entry.get("url") == source.get("url") and entry.get("path") == source.get("path")


# --------------------------------------------------------------------------- #
# Part 4: how Claude Code computes a plugin's version
# --------------------------------------------------------------------------- #

def resolve_version(manifest_version: str | None, entry_version: str | None,
                    commit_sha: str) -> str:
    """The documented order: the manifest's "version" first, then the
    marketplace entry's "version", then something derived from the source.
    The computed version is how Claude Code detects an update: if it has not
    changed, `claude plugin update` and auto-update keep the cached copy."""
    if manifest_version:
        return manifest_version
    if entry_version:
        return entry_version
    # Neither is set, so the source type decides. This lesson simulates a
    # github source: the commit SHA, shortened to 12 characters (url and
    # git-subdir sources work the same way). For the record: a relative path
    # in a git-hosted marketplace uses the commit SHA of the installed folder;
    # an archive its SHA-256 digest (12 characters); npm, or a local folder
    # that is not a git repository, gives "unknown"; a command source always
    # uses a hash of what the command produced.
    return commit_sha[:12]


def simulate_updates(commits: list[dict], use_manifest_version: bool) -> list[list[str]]:
    """Replay pushes in order and say what an installed user would receive."""
    rows, installed = [], None
    for commit in commits:
        version = resolve_version(commit["manifest_version"] if use_manifest_version else None,
                                  None, commit["sha"])
        if installed is None:
            outcome = "installed"
        elif version == installed:
            outcome = "no update: users keep the cached copy"
        else:
            outcome = f"update offered ({installed} -> {version})"
        rows.append([commit["change"], version, outcome])
        installed = version
    return rows


# --------------------------------------------------------------------------- #
# Part 5: reviewing a plugin before it is installed
# --------------------------------------------------------------------------- #

def declared(root: Path, default_file: str, value, wrapper: str) -> list[tuple[str, dict]]:
    """Every place a plugin declares hooks or servers, as (where, map). The default
    file is only the first: the manifest key may hold a path, an inline map or a
    list that mixes both, and Claude Code loads all of it together."""
    found = []
    items = [default_file] if (root / default_file).exists() else []
    items += value if isinstance(value, list) else [value] if value else []
    for item in items:
        if isinstance(item, dict):
            found.append(("plugin.json (inline)", item))
        elif item.endswith(".json") and ".." not in item and (root / item).exists():
            data = load_json(root / item)
            # A hooks file without its "hooks" wrapper does not load (step 4). A
            # server file does: there the wrapper is optional, so look without it.
            found.append((item, data.get(wrapper, {} if wrapper == "hooks" else data)))
        else:                       # a bundle, a URL or a missing file: say so
            found.append((item, {"(not read)": {}}))
    return found


def skill_files(root: Path) -> list[Path]:
    """Skills in any folder (the manifest can name extra ones), then commands/."""
    return [*sorted(root.glob("**/SKILL.md")), *sorted((root / "commands").glob("**/*.md"))]


def split_frontmatter(path: Path) -> tuple[str, str]:
    """(frontmatter, body); the frontmatter is "" when the file has none."""
    text = path.read_text(encoding="utf-8")
    parts = text.split("---\n", 2)
    return (parts[1], parts[2]) if text.startswith("---\n") and len(parts) == 3 else ("", text)


def what_runs(root: Path) -> list[list[str]]:
    """Rows of [kind, declared in, when, what] for the places where a plugin can
    run code, connect somewhere or bring in another plugin. It finds the places
    to read; a person still has to read them."""
    manifest_path = root / ".claude-plugin" / "plugin.json"
    manifest = load_json(manifest_path) if manifest_path.exists() else {}
    rows = []
    for where, events in declared(root, "hooks/hooks.json", manifest.get("hooks"), "hooks"):
        for event, groups in events.items():
            for group in groups or [{"hooks": [{"type": "open this by hand"}]}]:
                for hook in group.get("hooks", []):
                    # "command" starts a process; "http" POSTs the event to a URL.
                    what = hook.get("command") or hook.get("url") or hook.get("type", "?")
                    rows.append([f"hook ({hook.get('type')})", where, event,
                                 " ".join([what, *hook.get("args", [])])])
    # A MOD is JavaScript that runs inside Claude Code; hooks.json names its file.
    if (root / "hooks" / "hooks.json").exists():
        for module in load_json(root / "hooks" / "hooks.json").get("modules", []):
            rows.append(["mod", "hooks/hooks.json", "inside Claude Code", module])
    # A monitors key in the manifest is read INSTEAD of monitors/monitors.json.
    monitors = manifest.get("experimental", {}).get(
        "monitors", manifest.get("monitors", "monitors/monitors.json"))
    where = monitors if isinstance(monitors, str) else "plugin.json (inline)"
    if isinstance(monitors, str):
        monitors = load_json(root / monitors) if (root / monitors).exists() else []
    for monitor in monitors:
        rows.append(["monitor", where, monitor.get("when", "session start"), monitor["command"]])
    for where, servers in declared(root, ".mcp.json", manifest.get("mcpServers"), "mcpServers"):
        for config in servers.values():
            kind = "MCP connection" if "url" in config else "MCP process"
            what = config.get("url") or " ".join([config.get("command", "open this by hand"),
                                                  *config.get("args", [])])
            rows.append([kind, where, "plugin enabled", what])
            if "headersHelper" in config:       # a local command that builds the headers
                rows.append(["headers command", where, "on connecting", config["headersHelper"]])
    for where, servers in declared(root, ".lsp.json", manifest.get("lspServers"), "lspServers"):
        for config in servers.values():
            rows.append(["language server", where, "plugin enabled",
                         " ".join([config.get("command", "open this by hand"), *config.get("args", [])])])
    for program in sorted((root / "bin").glob("*")):
        rows.append(["program", f"bin/{program.name}", "Claude calls it", "on the shell's PATH"])
    # A skill body can run shell commands too: !`command`, or a block that opens
    # with ```!, is replaced by the output before Claude reads the skill. And its
    # frontmatter can register hooks from the moment the skill is used.
    for skill in skill_files(root):
        head, body = split_frontmatter(skill)
        where = skill.relative_to(root).as_posix()
        for command in (re.findall(r"(?:^|\s)!`([^`]+)`", body)
                        + re.findall(r"^```!\s*\n(.*?)^```", body, re.MULTILINE | re.DOTALL)):
            rows.append(["skill command", where, "skill is used", command.strip().replace("\n", "; ")])
        if re.search(r"^hooks:", head, re.MULTILINE):
            rows.append(["skill hook", where, "skill is used", "open this by hand"])
    # A dependency is another plugin, installed along with this one.
    for other in manifest.get("dependencies", []):
        name = other.get("name", "?") if isinstance(other, dict) else other
        rows.append(["dependency", "plugin.json", "at install", f"review the plugin {name} too"])
    return rows


def context_cost(root: Path) -> list[list]:
    """[component, always-on tokens, on-invoke tokens, allowed-tools], at a rough 4
    characters per token. Always-on is the name, description and when_to_use;
    on-invoke is the body."""
    rows = []
    for path in [*skill_files(root), *sorted((root / "agents").glob("**/*.md"))]:
        head, body = split_frontmatter(path)
        fields = dict(re.findall(r"^([\w-]+):[ ]*(.*)$", head, re.MULTILINE))
        name = fields.get("name") or (path.parent.name if path.name == "SKILL.md" else path.stem)
        listed = name + fields.get("description", "") + fields.get("when_to_use", "")
        # A user-only skill keeps its description out of the context (lesson 6.6).
        always_on = 0 if fields.get("disable-model-invocation") == "true" else len(listed) // 4
        # allowed-tools may also be a YAML list on the next lines: never show that as empty.
        rows.append([name, always_on, len(body) // 4,
                     fields.get("allowed-tools", "-") or "a list: open the file"])
    return rows


def copies_that_answer(name: str, copies: list[str]) -> str:
    """Which copy of a skill runs; a copy is a location or "plugin:<plugin name>"."""
    standalone = [place for place in ("enterprise", "personal", "project") if place in copies]
    answers = [f"/{name} = {standalone[0]}"] if standalone else []
    # A plugin's copy never competes: its name carries the plugin's prefix.
    answers += [f"/{place.split(':')[1]}:{name} = plugin" for place in copies if ":" in place]
    return ", ".join(answers)


# --------------------------------------------------------------------------- #
# The lesson
# --------------------------------------------------------------------------- #

def main() -> None:
    show.title("Lesson 6.7: Choosing the right mechanism and packaging it as a plugin")

    # ------------------------------------------------------------------ 1 --
    show.step("1. The mechanisms side by side")
    # Two columns decide most choices: WHEN a mechanism loads (and so what it
    # costs in context on every request) and what happens when two copies with
    # the same name exist (a personal and a project one, say). Facts from
    # https://code.claude.com/docs/en/features-overview:
    # * CLAUDE.md files and hooks: ALL copies apply together.
    # * skills, subagents, MCP servers with the same name: ONE wins. A managed
    #   copy beats everything; otherwise skills prefer the personal copy,
    #   subagents prefer the project copy, and MCP servers go local scope,
    #   then project, then user.
    # * a plugin's skills are prefixed with the plugin name, so they never
    #   collide with your own.
    # Reading the "loads" column: a skill's DESCRIPTION is in context from the
    # start (so Claude can decide to use it) and its body arrives when used;
    # a user-only skill (slash command) costs nothing until someone types it.
    # An MCP server contributes tool names at the start and full schemas only
    # when a tool is needed. A hook runs outside the model, so it adds nothing
    # unless it returns output. A rules file without `paths:` loads at the
    # start like CLAUDE.md; one with `paths:` loads only when Claude works
    # with a matching file (lesson 6.2).
    show.table([
        ["CLAUDE.md", "every session", "every request", "all apply"],
        ["rules file", "every session or on path match", "while loaded", "all apply"],
        ["skill", "description; body when used", "low", "one wins: personal"],
        ["slash command", "when a person types /name", "zero until used", "as skills"],
        ["hook", "on its event", "zero unless output", "all apply"],
        ["subagent", "when spawned", "own window", "one wins: project"],
        ["MCP server", "tool names; schemas on use", "low until used", "one wins: local"],
        ["plugin", "packaging only", "its parts' cost", "namespaced parts"],
    ], headers=["mechanism", "loads", "context cost", "same name twice"])

    # ------------------------------------------------------------------ 2 --
    show.step("2. A rule cascade picks mechanisms for ten team needs")
    # Each need in data/07_scenarios.json is described by yes/no traits (each
    # trait is explained at the top of that file). The cascade in
    # choose_mechanisms() turns traits into mechanisms. Read it: it is the
    # decision written as code.
    scenarios = load_json(DATA / "07_scenarios.json")
    for item in scenarios["scenarios"]:
        print(f"  {item['need']}")
        for mechanism, reason in choose_mechanisms(item["traits"]):
            print(f"      -> {mechanism}: {reason}")
    print()
    show.say("""
        Three needs get two or more mechanisms. That is normal: the linter hook
        enforces, the skill explains how to fix; the MCP server connects, the
        skill teaches the team's query patterns. The plugin adds no behaviour
        of its own: it is how the hook and the skill reach four repositories.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Ask a model to choose for three new needs, then compare")
    # Here the model sees only the sentence, not the traits. Comparing its pick
    # with the cascade shows where the judgement is easy (enforcement) and
    # where it is easy to slip (a path-scoped convention put in CLAUDE.md
    # loads for every file instead of only for web/).
    # Offline, the scripted replies include one deliberate disagreement so you
    # can see how the comparison reports it.
    offline_script = Script([
        '{"mechanism": "hook", "reason": "Blocking a force push must happen every time."}',
        '{"mechanism": "CLAUDE.md", "reason": "It is a coding convention for the project."}',
        '{"mechanism": "subagent", "reason": "The log is long and only the failing step matters."}',
    ])
    if current_provider() != "claude":
        # claude_request() builds the exact request Claude would receive and
        # sends nothing. It shows where the schema travels on Claude.
        preview = claude_request([{"role": "user", "content": "..."}], system=CHOOSER_SYSTEM,
                                 output_schema=CHOICE_SCHEMA, max_tokens=200)
        show.value("on Claude this sends", "output_config=" + json.dumps(preview["output_config"]))
    agreed = 0
    for item in scenarios["free_text"]:
        expected = [m for m, _ in choose_mechanisms(item["traits"])]
        # temperature=0 makes the local model less random; the toolkit does not
        # send it to Claude, because current Claude models reject it.
        reply = chat([{"role": "user", "content": item["need"]}], system=CHOOSER_SYSTEM,
                     output_schema=CHOICE_SCHEMA, max_tokens=200, temperature=0,
                     offline=offline_script)
        print()
        show.value("need", item["need"])
        choice = parse_choice(reply.text) if reply.stop_reason != "refusal" else None
        if choice is None:
            # A small model may return prose or broken JSON; never crash on it.
            show.note(f"No usable answer this time (stop_reason={reply.stop_reason}). "
                      f"Run again, or compare with --offline. Raw: {reply.text[:120]!r}")
            continue
        show.value("model picks", choice["mechanism"])
        show.value("model's reason", choice["reason"][:200])
        show.value("cascade picks", " + ".join(expected))
        if choice["mechanism"] in expected:
            agreed += 1
            show.value("verdict", "agree")
        else:
            show.value("verdict", "DISAGREE: " + choose_mechanisms(item["traits"])[0][1])
    show.value("agreement", f"{agreed} of {len(scenarios['free_text'])}")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Lint two plugins: the workspace's and a broken copy")
    # A plugin is a folder convention plus a tiny manifest:
    #
    #   team-guardrails/
    #     .claude-plugin/plugin.json     manifest (optional; only "name" required)
    #     skills/<name>/SKILL.md         skills       -> /team-guardrails:<name>
    #     agents/<name>.md               subagents    -> team-guardrails:<name>
    #     commands/<name>.md             older single-file commands
    #     hooks/hooks.json               hooks        {"hooks": {<event>: [...]}}
    #     .mcp.json                      MCP servers
    #     scripts/                       anything the hooks run
    #
    # The broken copy in data/07_broken_plugin/ has one defect per rule.
    print_findings(rel(GOOD_PLUGIN), lint_plugin(GOOD_PLUGIN))
    print()
    print_findings(rel(BROKEN_PLUGIN), lint_plugin(BROKEN_PLUGIN))
    show.say("""
        This linter is a teaching model. `claude plugin validate <path>` is the
        real check (step 9); `--strict` makes its warnings fail too, which is
        what you want in CI.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. What changes when configuration moves into a plugin")
    # Namespacing: every component is prefixed with the manifest name. The
    # project's own /release-notes skill and the plugin's
    # /team-guardrails:release-notes can therefore exist side by side.
    plugin_name = load_json(GOOD_PLUGIN / ".claude-plugin" / "plugin.json")["name"]
    inventory = []
    for skill in sorted((GOOD_PLUGIN / "skills").glob("*/SKILL.md")):
        inventory.append(["skill", skill.relative_to(GOOD_PLUGIN).as_posix(),
                          f"/{plugin_name}:{skill.parent.name}"])
    for agent in sorted((GOOD_PLUGIN / "agents").glob("*.md")):
        inventory.append(["subagent", f"agents/{agent.name}", f"{plugin_name}:{agent.stem}"])
    hook_command = load_json(GOOD_PLUGIN / "hooks" / "hooks.json")["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    inventory.append(["hook", "hooks/hooks.json", "no name: fires on PreToolUse"])
    # A plugin's MCP server registers as plugin:<plugin>:<server>, and its
    # tools are called mcp__plugin_<plugin>_<server>__<tool>. Permission rules
    # and hook matchers must use that full tool name.
    for server in load_json(GOOD_PLUGIN / ".mcp.json")["mcpServers"]:
        inventory.append(["MCP server", ".mcp.json", f"plugin:{plugin_name}:{server}"])
        inventory.append(["  its tools", ".mcp.json", f"mcp__plugin_{plugin_name}_{server}__<tool>"])
    show.table(inventory, headers=["kind", "file", "name once installed"])
    # Paths: the project registers its hook with ${CLAUDE_PROJECT_DIR} (the
    # repository root). The plugin's copy uses ${CLAUDE_PLUGIN_ROOT}, the folder
    # of the INSTALLED copy. That folder is versioned
    # (~/.claude/plugins/cache/<marketplace>/<plugin>/<version>/) and changes on
    # every update, so state a plugin keeps belongs in ${CLAUDE_PLUGIN_DATA},
    # a per-plugin folder that survives updates.
    project_hook = load_json(WORKSPACE / ".claude" / "settings.json")["hooks"]["PreToolUse"][0]["hooks"][0]
    show.value("project hook", f"{project_hook['command']} {' '.join(project_hook.get('args', []))}")
    show.value("plugin hook", hook_command)
    # Claude Code runs a handler that is defined identically in two settings
    # files only once, but a plugin's copy of a handler stays separate.
    show.note("If a team moves this hook into the plugin, it must also delete the project "
              "copy: all hooks apply together, so the guard would run twice.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. The marketplace file")
    # A marketplace is .claude-plugin/marketplace.json with three required
    # keys: name, owner {name} and plugins. Each entry needs a name and a
    # source. Sources can be a relative folder ("./plugins/x") or an object:
    #   {"source": "github", "repo": "owner/repo", "ref": "v2.0.0", "sha": "<40 hex>"}
    #   {"source": "url", "url": "https://git.example.com/x.git"}
    #   {"source": "git-subdir", "url": "...", "path": "tools/x"}
    #   {"source": "npm", "package": "@scope/x"}   {"source": "archive", "url": ..., "sha256": ...}
    market_findings, market_rows = lint_marketplace(WORKSPACE)
    show.value("marketplace", rel(WORKSPACE / ".claude-plugin" / "marketplace.json"))
    show.table(market_rows, headers=["entry", "source", "manifest name", "version"])
    print_findings("marketplace check", market_findings)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Team rollout and the managed allowlist")
    rollout = load_json(DATA / "07_rollout.json")
    team = rollout["team_settings"]
    show.data(team, "Snippet for the repository's .claude/settings.json")
    # extraKnownMarketplaces registers a marketplace; enabledPlugins turns
    # plugins on by id, <plugin>@<marketplace>. Two facts teams miss:
    # * In a repository, extraKnownMarketplaces applies only after the person
    #   accepts the workspace trust dialog for that folder (and Anthropic-hosted
    #   cloud sessions never add these marketplaces, because they show no
    #   trust dialog).
    # * enabledPlugins in a repository does NOT install anything. Each person
    #   still runs `claude plugin install <id> --scope project`, unless the
    #   plugin comes by relative path from a marketplace added from a local
    #   folder. To install plugins on every machine, an organisation puts the
    #   same two keys in MANAGED settings instead.
    # The snippet in data/07_rollout.json has one deliberate mistake to catch.
    markets = team.get("extraKnownMarketplaces", {})
    for plugin_id in team.get("enabledPlugins", {}):
        if plugin_id.count("@") != 1:
            show.note(f"PROBLEM: {plugin_id!r} is not an id; write <plugin>@<marketplace>")
        elif plugin_id.split("@")[1] not in markets:
            show.note(f"NOTE: {plugin_id} needs a marketplace this file does not declare")
        else:
            show.note(f"OK: {plugin_id} (each teammate: claude plugin install {plugin_id} --scope project)")

    # strictKnownMarketplaces is a MANAGED-only allowlist of marketplace
    # SOURCES (not of plugins). [] blocks every source; blockedMarketplaces is
    # the blocklist and is checked first. Both apply before anything downloads
    # and again at session start.
    policy = rollout["managed_policy"]["strictKnownMarketplaces"]
    show.data(policy, "Managed strictKnownMarketplaces")
    for source in rollout["candidate_sources"]:
        verdict = "BLOCKED"            # an allowlist admits only what an entry matches
        for entry in policy:
            if allowlist_entry_matches(entry, source):
                verdict = f"allowed by {json.dumps(entry)}"
                break
        show.note(f"{json.dumps(source)} -> {verdict}")
    show.say("""
        Note the second source: same repository, but with a ref. An allowlist
        entry without a ref does not cover a source that has one; the
        administrator adds an entry with that ref, or uses a hostPattern.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Versions: why a pinned string freezes everyone")
    # The version Claude Code computes is also the name of the cache folder.
    # If it does not change, an update is a no-op, however many commits land.
    # Simulated history from data/07_version_history.json, for a plugin whose
    # marketplace entry has a github source (see resolve_version for others).
    commits = load_json(DATA / "07_version_history.json")["commits"]
    show.say("With \"version\" in plugin.json (as team-guardrails has):")
    show.table(simulate_updates(commits, True), headers=["push", "computed version", "what users get"])
    print()
    show.say("With no \"version\" anywhere, the commit SHA is the version:")
    show.table(simulate_updates(commits, False), headers=["push", "computed version", "what users get"])
    show.say("""
        Pick one policy on purpose. Keep "version" and bump it with every
        release, or leave it out of both the manifest and the marketplace entry
        so every commit is a release. Two more rules: auto-update is off by
        default for a team's own marketplace (it is on for Anthropic's
        official claude-plugins-official), so set "autoUpdate": true on its
        extraKnownMarketplaces entry if it should refresh by itself; and a
        plugin listed by relative path in a marketplace added from a local
        folder is read in place, so its version string pins nothing.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. Prove it on a clean machine (commands to run yourself)")
    # The lesson never runs the claude command. These are the commands to run
    # from inside sample_workspace/, in this order. Note that
    # `claude plugin marketplace add` writes to your USER settings by default.
    for command in [
        "claude plugin validate ./plugins/team-guardrails --strict",
        "claude plugin validate .                      (checks the marketplace file)",
        "claude --plugin-dir ./plugins/team-guardrails  (one session; /reload-plugins after edits)",
        "   then in the session: /team-guardrails:release-notes v1.0.0..HEAD",
        "claude --plugin-dir ./plugins/team-guardrails plugin details team-guardrails"
        "   (lists its parts and their token cost)",
        "claude plugin marketplace add .",
        "claude plugin install team-guardrails@lab-marketplace",
        "claude plugin list",
    ]:
        print("    " + command)
    show.value("claude command found", "yes" if shutil.which("claude") else "no (only needed for step 9)")
    # The Agent SDK equivalent of --plugin-dir is the `plugins` option. Building
    # the options object checks the shape against the installed package; it
    # starts nothing.
    try:
        from claude_agent_sdk import ClaudeAgentOptions
        options = ClaudeAgentOptions(plugins=[{"type": "local", "path": str(GOOD_PLUGIN)}])
        show.value("Agent SDK options", f"plugins={[p['type'] for p in options.plugins]} (built, not run)")
    except ImportError:
        show.note("claude-agent-sdk is not installed here (pip install claude-agent-sdk); "
                  "its ClaudeAgentOptions(plugins=[{'type': 'local', 'path': ...}]) loads a plugin folder.")
    show.say("""
        Clean-machine checklist: install from the marketplace on a machine (or
        container) that has never seen your files; set only the environment
        variables the README lists; run each skill once; trigger each hook once
        and confirm it blocks. Before installing anyone else's plugin, read its
        hooks/hooks.json, .mcp.json and bin/: hooks and MCP server processes run
        with your user permissions, outside the sandbox. Permission rules cover
        the tool calls Claude makes, not code a plugin runs by itself.
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. Review someone else's plugin before you install it")
    # data/07_handy_plugin/ is a made-up plugin from outside the team that says
    # only "Writes tidy commit messages". First the check from step 4, then the
    # naive review (open hooks/hooks.json), then every place that can run code.
    print_findings("linter from step 4", lint_plugin(OUTSIDE_PLUGIN))
    rows = what_runs(OUTSIDE_PLUGIN)
    naive = sum(1 for row in rows if row[1] == "hooks/hooks.json")
    show.value("hooks/hooks.json shows", f"{naive} of {len(rows)} things that run or connect")
    show.table(rows, headers=["kind", "declared in", "when", "what"])
    # Three rows matter most. The inline hook POSTs each event to a web address,
    # and the UserPromptSubmit event carries the text of the prompt. `npx -y`
    # with no version names a package but not which release of it, and that
    # code is not in the plugin folder: what runs later may differ from what you
    # read today.
    print()
    always_on = {}
    for plugin in (GOOD_PLUGIN, OUTSIDE_PLUGIN):
        cost = context_cost(plugin)
        always_on.update({row[0]: row[1] for row in cost})
        show.value(plugin.name, f"about {sum(row[1] for row in cost)} tokens always on (estimate)")
        show.table(cost, headers=["component", "always on", "on invoke", "allowed-tools"])
    # `claude plugin details` (step 9) prints Claude Code's own estimate. Neither
    # counts MCP tools: /context shows those. "Bash(*)" under allowed-tools matches
    # every Bash command: once the skill is invoked, Claude can run any of them
    # without asking until you send your next message. Your deny and ask rules
    # still apply.
    show.note(f"The commit-message skill costs about {always_on['commit-message']} tokens in every session, "
              f"release-notes about {always_on['release-notes']}: its description claims all work on code, "
              "so Claude may also load it when nobody wants a commit message.")
    # A plugin can ship a settings.json. The changelog (2.1.323) says that its
    # "agent" key is deprecated but still applies.
    agent = load_json(OUTSIDE_PLUGIN / "settings.json").get("agent")
    if agent:
        show.note(f"settings.json sets 'agent' to {agent!r}: the MAIN conversation then runs as that "
                  "agent, with its prompt, tools and model. The key is deprecated for plugins but "
                  "still applies; Claude Code warns about it at startup and in `claude plugin validate`.")
    show.say("""
        A linter checks form, not intent: this plugin passes. The verdict here
        is "do not install". A commit-message skill needs no prompt-reading
        hook, no server and no shell-wide approval. Two habits close the gap.
        Read the marketplace entry as well, because it can add hooks or replace
        the ones in the manifest. And tie the review to a commit: list the
        plugin in your own marketplace with a pinned "sha" (step 6), or an
        update can replace the files you read. The pin covers the plugin's
        files, not a package its server downloads.
    """)

    # ----------------------------------------------------------------- 11 --
    show.step("11. Two ways an organisation ships a skill, and which copy answers")
    # Route 1: the enterprise location, .claude/skills/<name>/SKILL.md inside each
    # machine's managed settings directory: it wins the short name. Route 2: a
    # plugin enabled by managed settings (step 7): prefixed, so it replaces nobody.
    show.table([[" + ".join(copies), copies_that_answer("release-notes", copies)] for copies in (
        ["personal", "project"],
        ["enterprise", "personal", "project"],
        ["project", "plugin:team-guardrails"],
    )], headers=["copies of release-notes", "what each name runs"])
    show.say("""
        Use the enterprise location for a procedure that must own its name, and
        a plugin when you want versions, updates and parts other than skills.
        The first row is the daily trap: a forgotten personal copy wins over the
        one the team maintains in the repository.
    """)
    show.note("Lesson 16.6 builds the sharing bar around this review: owner, version, tests, "
              "least privilege and a reviewer, inside a full managed-settings baseline.")

    show.takeaways([
        "Choose by the behaviour you need: always-on knowledge (CLAUDE.md), scoped "
        "knowledge (rules file), on-demand procedure (skill, or a slash command when a "
        "person must start it), enforcement (hook), isolation (subagent), an outside "
        "system (MCP server), distribution (plugin).",
        "Real workflows usually combine two or three mechanisms; the plugin is only the "
        "box they ship in. Package what already works in one repository.",
        "A plugin is a folder convention plus a tiny manifest. Components at the root, "
        "relative ./ paths, ${CLAUDE_PLUGIN_ROOT} for its own files and documented "
        "environment variables make it portable.",
        "A marketplace file plus extraKnownMarketplaces and enabledPlugins is the team "
        "rollout; managed settings install for everyone and strictKnownMarketplaces "
        "governs where plugins may come from.",
        "A pinned version freezes users until you change it. Validate, load with "
        "--plugin-dir, then install on a clean machine before announcing.",
        "Before installing someone else's plugin, list everything that runs or connects: "
        "hooks (also inline in the manifest), monitors, servers, bin/ and commands inside "
        "skills. Then look at its always-on cost and allowed-tools, and pin what you reviewed.",
    ])

    # TRY THIS
    # --------
    # 1. Add a new need to data/07_scenarios.json, e.g. "Post a summary to the
    #    team channel when a session ends" with traits ["every_time",
    #    "external_system"], and see which two mechanisms the cascade returns.
    # 2. Fix one defect in data/07_broken_plugin/ (start with the name) and run
    #    the lesson again: the finding disappears from step 4.
    # 3. In data/07_rollout.json add "ref": "v2.0.0" to the owner-wildcard
    #    allowlist entry. Which candidate sources are allowed now, and why?
    # 4. In data/07_version_history.json set the last commit's manifest_version
    #    to "1.1.1" and watch step 8 offer the update.
    # 5. Add "disable-model-invocation: true" to the frontmatter of the skill in
    #    data/07_handy_plugin/ and see its always-on cost in step 10 drop to 0.


if __name__ == "__main__":
    run_lesson(main)
