"""
Lesson 2.7: Configuration artefacts, pinned versions and a release pipeline you can reason about

WHAT YOU WILL LEARN
-------------------
* How to work out, from files alone, what an assistant will actually do:
  which instruction files it reads, which setting wins, which model answers.
* Why a model ALIAS moves and a full model IDENTIFIER does not, and what a
  release has to record so that it can be repeated and rolled back.
* How a prompt becomes a versioned artefact: a file, a hash, a model, a score.
* How plugin version ranges resolve, and what a pipeline must check before it
  trusts an unattended ("headless") run.
* How to walk one change through every environment that will receive it.
* How to lint the way a workflow starts the Claude Code GitHub Action: its
  triggers, the phrase it answers, who may start it, and how it signs in.

WHY IT MATTERS
--------------
"It works on my machine" has a new form. Your laptop has personal settings, a
trusted folder and a shell variable you forgot about. The build server has
none of them. A colleague has different ones. If the behaviour of the product
depends on something that is not in the repository, a change can pass review
and still behave differently in every place it lands. The cure is dull and
effective: know the order in which configuration is read, pin what must not
move, and let a pipeline refuse a release that does not prove itself.

HOW TO RUN
----------
    python run.py 2.7                    step 4 is scored by your local model
    python run.py 2.7 --offline          scripted replies, same output every run
    python run.py 2.7 --provider claude  step 4 is scored by Claude (optional)

Everything except step 4 is plain file reading and gives the same result on
every back end. Nothing here needs Claude Code installed: the lesson reads the
pretend repository in sample_workspace/ and never changes it.

WORDS USED
----------
artefact     A file that decides behaviour: an instruction file, a settings
             file, a prompt, a plugin manifest, a pipeline definition.
scope        Who a settings file applies to: the organisation (managed), one
             run (command line), you in this project (local), the team
             (project) or you everywhere (user).
alias        A short model name such as "sonnet" that is re-pointed to a newer
             model over time. A full identifier such as "claude-sonnet-5"
             always means the same model (until that model retires).
headless     Claude Code run without a person: `claude -p "..."` in a script.
gate         A check that must pass before a pipeline carries on.
trigger      The text (default "@claude") that the GitHub Action waits for in a
phrase       comment, a review or a new issue when the workflow gives it no prompt.
OIDC token   A short-lived signed token that GitHub issues to a job which has
             `id-token: write`; a cloud provider exchanges it for access.
auto mode    A Claude Code permission mode: a safety review, not a person, decides
             on the tool calls that no rule covers.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, claude_client, claude_request, current_provider, run_lesson, show  # noqa: E402

WORKSPACE = ROOT / "sample_workspace"                 # the pretend repository (read only)
DATA = Path(__file__).resolve().parent / "data"       # this lesson's own small data files
OUTPUT = ROOT / ".lab_output" / "lesson_2_7"          # the only place this lesson writes

# SOURCES for step 8 (read 2026-12-14):
#   https://code.claude.com/docs/en/github-actions
#   https://code.claude.com/docs/en/github-actions-cloud-providers
#   https://code.claude.com/docs/en/permission-modes
#   https://code.claude.com/docs/en/headless
#   https://code.claude.com/docs/en/cli-reference
#   https://github.com/anthropics/claude-code-action/blob/main/docs/usage.md
#   https://github.com/anthropics/claude-code-action/blob/main/docs/security.md


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- Settings: one small resolver ----------------------------------------------

def flatten(settings: dict, prefix: str = "") -> dict:
    """{"env": {"A": "1"}} becomes {"env.A": "1"}, so that every setting has ONE
    name and two files can be compared key by key. Lists stay whole."""
    flat = {}
    for key, value in settings.items():
        if isinstance(value, dict):
            flat.update(flatten(value, prefix + key + "."))
        else:
            flat[prefix + key] = value
    return flat


def resolve(layers: list) -> dict:
    """Combine settings files. `layers` is a list of (scope, settings) with the
    LOWEST precedence first. Returns {key: (effective value, who supplied it)}.

    Two rules, both from the Claude Code settings documentation:
      * a plain value from a higher layer REPLACES the value below it;
      * a list (permissions.allow, permissions.deny ...) is MERGED: every layer
        adds its entries and nobody removes another layer's entries.
    One exception is modelled: when managed settings define `availableModels`,
    that list is used as it is. (A few keys have rules of their own, mostly the
    ones that hold model lists; the settings reference says so key by key.)"""
    effective = {}
    for scope, settings in layers:
        for key, value in flatten(settings).items():
            managed_model_list = scope == "managed" and key == "availableModels"
            if isinstance(value, list) and key in effective and not managed_model_list:
                merged = list(effective[key][0])
                merged += [item for item in value if item not in merged]
                effective[key] = (merged, effective[key][1] + " + " + scope)
            else:
                effective[key] = (value, scope)
    return effective


def starting_model(from_files, shell: dict | None = None, flag: str | None = None) -> tuple:
    """Which model a NEW session starts on, and what decided it.

    Environment variables are not a layer in the settings stack. Each one is
    paired with a key and has its own rule. For the model the order is, highest
    first: the --model flag, ANTHROPIC_MODEL exported in the shell, the `model`
    key from the settings files, and last ANTHROPIC_DEFAULT_MODEL (used only
    when nothing else chose). Inside a session, /model beats all of them.
    `from_files` is the (value, scope) pair that resolve() found, or None."""
    shell = shell or {}
    if flag:
        return flag, "the --model flag"
    if shell.get("ANTHROPIC_MODEL"):
        return shell["ANTHROPIC_MODEL"], "ANTHROPIC_MODEL in the shell"
    if from_files:
        return from_files[0], f"the {from_files[1]} settings file"
    if shell.get("ANTHROPIC_DEFAULT_MODEL"):
        return shell["ANTHROPIC_DEFAULT_MODEL"], "ANTHROPIC_DEFAULT_MODEL in the shell"
    return "(account default)", "nothing in files, shell or flags"


# --- Models and prompts --------------------------------------------------------

def classify_model(name: str, table: dict) -> str:
    """Label a model string using the dated snapshot in data/07_model_table.json."""
    if name in table["retired"]:
        return f"RETIRED {table['retired'][name]}"
    if name in table["retiring"]:
        return f"retires {table['retiring'][name]}"
    if name in table["moving_aliases"]:
        return "moving alias"
    # Before the 4.6 generation, a short API name such as "claude-haiku-4-5" is
    # a convenience pointer to a dated snapshot. Dateless IDs from 4.6 on are
    # snapshots themselves.
    if name in table["pointer_aliases"]:
        return "API alias for " + table["pointer_aliases"][name]
    if name in table["full_ids"]:
        return "pinned identifier"
    return "not a model id"


def brittle_parse(text: str) -> str:
    """The parser a hurried team ships: 'the reply is JSON and nothing else'."""
    return json.loads(text)["category"]


def sha256_lf(data: bytes) -> str:
    """SHA-256 of a file with Unix line endings. A hash is a fingerprint: change
    one character of the prompt and the fingerprint is completely different.
    Normalising line endings first keeps Windows and Linux in agreement."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def pick_category(text: str, categories: list) -> str | None:
    """Read ONE category out of a reply, whatever shape the reply has. It never
    raises: a model may answer with JSON, a bare word, or a paragraph. A
    "category": "..." pair is trusted first; otherwise the reply must name
    exactly one category as a whole word (so "otherwise" is not "other")."""
    text = text.lower()
    pair = re.search(r'"category"\s*:\s*"([a-z]+)"', text)
    words = [pair.group(1)] if pair else re.findall(r"[a-z]+", text)
    named = sorted({word for word in words if word in categories})
    return named[0] if len(named) == 1 else None      # none, or several = no clear answer


def evaluate(prompt_text: str, version: str, cases: dict, model: str | None) -> tuple:
    """Run every case with `prompt_text` as the system prompt.
    Returns (the category read from each reply, the model that answered)."""
    answers, answered_by = [], ""
    for case in cases["cases"]:
        reply = chat(
            [{"role": "user", "content": case["message"]}],
            system=prompt_text,
            max_tokens=60,
            # A gate must score the same way twice. On a local model that means
            # temperature 0 and a fixed seed. Claude does not accept sampling
            # parameters, so the lab does not send them there; on Claude the
            # prompt and the pinned model are what keep the scoring steady.
            temperature=0,
            seed=7,
            model=model,
            offline=case["offline_" + version],
        )
        answers.append(pick_category(reply.text, cases["categories"]))
        answered_by = reply.model
    return answers, answered_by


# --- Plugin dependencies -------------------------------------------------------

def parse_version(text: str) -> tuple:
    """'2.1' -> (2, 1, 0). Tuples compare the way versions should."""
    parts = [int(part) for part in text.split(".")]
    return tuple(parts + [0] * (3 - len(parts)))


def in_range(version: str, wanted: str) -> bool:
    """A SIMPLIFIED semantic-version range check, enough for this lesson:
        ""        any version            "=2.1.0"  exactly 2.1.0
        ">=1.4"   1.4.0 or later         "~2.1.0"  2.1.x only (patch releases)
        "^2.0"    2.x only (same major version)
    Claude Code follows the full node-semver rules (pre-releases, 0.x versions,
    combined ranges); use the real tool for anything beyond these forms."""
    if not wanted:
        return True
    have = parse_version(version)
    for operator in (">=", "=", "~", "^"):
        if wanted.startswith(operator):
            base = parse_version(wanted[len(operator):])
            if operator == "=":
                return have == base
            if operator == ">=":
                return have >= base
            same = 2 if operator == "~" else 1      # ~ keeps major.minor, ^ keeps major
            return have >= base and have[:same] == base[:same]
    return have == parse_version(wanted)


def highest_match(name: str, ranges: list, tags: list) -> str | None:
    """The highest release of `name` that satisfies EVERY range asked of it.
    Releases are found as git tags named <plugin-name>--v<version>."""
    versions = [tag.split("--v")[1] for tag in tags if tag.startswith(name + "--v")]
    for version in sorted(versions, key=parse_version, reverse=True):
        if all(in_range(version, wanted) for wanted in ranges):
            return version
    return None


def check_dependencies(plugins: list, tags: list, allowed_marketplaces: list) -> list:
    """One table row per dependency: who asks for it, and what it resolves to."""
    asked = {}                                  # dependency -> [(plugin, range)]
    for plugin in plugins:
        for entry in plugin.get("dependencies", []):
            if isinstance(entry, str):          # "audit-logger" or "name@marketplace": any version
                name, _, marketplace = entry.partition("@")
                entry = {"name": name, "marketplace": marketplace}
            # The same name in another marketplace is a DIFFERENT plugin, so the
            # marketplace is part of the key.
            key = (entry["name"], entry.get("marketplace", ""))
            asked.setdefault(key, []).append((plugin["name"], entry.get("version", "")))
    rows = []
    for (name, marketplace), askers in asked.items():
        ranges = [wanted for _, wanted in askers if wanted]
        version = highest_match(name, ranges, tags)
        if marketplace and marketplace not in allowed_marketplaces:
            verdict = f"NOT INSTALLED: marketplace '{marketplace}' is not on the allowlist"
        elif version:
            verdict = "resolves to " + version
        elif ranges and all(highest_match(name, [wanted], tags) for wanted in ranges):
            verdict = "CONFLICT: each range has a release, but no release fits them all"
        else:
            verdict = "UNSATISFIED: no release tag is inside the range"
        who = ", ".join(f"{plugin} {wanted or 'any'}" for plugin, wanted in askers)
        rows.append([name + ("@" + marketplace if marketplace else ""), who, verdict])
    return rows


# --- Pipeline checks -----------------------------------------------------------

def ci_gate(run: dict, required_plugins: list, pinned_model: str) -> list:
    """Reasons to FAIL a pipeline step after a headless run. Empty list = pass.

    The trap this function exists for: `claude -p` exits with code 0 when the
    run itself completed, even if a plugin or an MCP server never loaded. The
    run then did its work WITHOUT the guardrail or tool you were counting on.
    With --output-format stream-json the `system/init` event (normally the
    first event in the stream; SessionStart hook events can come before it)
    says what actually loaded, so the gate reads that as well as the exit code."""
    init, result = run["init"], run["result"]
    problems = []
    if run["exit_code"] != 0:
        problems.append(f"exit code {run['exit_code']}")
    # `plugin_errors` and `mcp_server_errors` are left out when there is nothing
    # to report, so "key missing" and "empty list" both mean no errors here.
    for error in init.get("plugin_errors", []):
        problems.append(f"plugin {error['plugin']} did not load: {error['message']}")
    # `mcp_server_errors` lists --mcp-config entries skipped by config
    # validation. A server that was configured but could not start or connect
    # shows up instead in `mcp_servers`, with a status such as "failed".
    for error in init.get("mcp_server_errors", []):
        problems.append(f"MCP server {error['name']} was skipped: {error['message']}")
    for server in init.get("mcp_servers", []):
        if server.get("status") == "failed":
            problems.append(f"MCP server {server['name']} failed to connect")
    # A missing error list is not proof of a clean load, so also check that the
    # plugins this job depends on are in the list of plugins that DID load.
    loaded = [plugin["name"] for plugin in init.get("plugins", [])]
    for name in required_plugins:
        if name not in loaded:
            problems.append(f"required plugin {name} is not among the loaded plugins")
    if result.get("is_error"):
        problems.append("the result is marked as an error")
    # `modelUsage` has one entry per model that actually answered. If the pinned
    # model is not among them, the run did not test what the release will ship.
    # (Compare by prefix: how a platform spells the name can differ.)
    if not any(name.startswith(pinned_model) for name in result.get("modelUsage", {})):
        problems.append(f"the pinned model {pinned_model} is not among the models that answered")
    # --json-schema puts the validated object in `structured_output`. When the
    # run ends without valid structured output the field is simply absent.
    if "structured_output" not in result:
        problems.append("no structured_output field: nothing to act on")
    return problems


def lint_workflow(path: Path, table: dict) -> list:
    """Four line-level checks on a GitHub Actions workflow. Comment lines are
    ignored. This is text matching for teaching, not a YAML parser."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if not line.strip().startswith("#")]
    text = "\n".join(lines)
    problems = []
    for line in lines:
        # A key belongs in the platform's secret store and is REFERENCED here.
        if "anthropic_api_key:" in line and "${{ secrets." not in line:
            problems.append("the API key is written into the file")
    model = re.search(r"--model\s+([\w.\[\]-]+)", text)
    if not model:
        problems.append("no --model: the job follows whatever the default model is")
    elif model.group(1) in table["moving_aliases"]:
        problems.append(f"--model {model.group(1)} is a moving alias, not a pinned identifier")
    if "--max-turns" not in text:
        problems.append("no --max-turns: one run has no cap on its work")
    if "timeout-minutes" not in text:
        problems.append("no timeout-minutes on the job")
    return problems


def lint_action_setup(path: Path) -> list:
    """Step 8: checks on HOW the Claude Code GitHub Action is wired into a
    workflow - triggers, the phrase it answers, who may start it, permissions
    and sign-in. Text matching again; comment lines are ignored. The rules follow
    the action's documentation and how GitHub Actions works; the ones marked
    house rule are only good practice."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if not line.strip().startswith("#")]
    text = "\n".join(lines)

    def has(pattern: str) -> bool:
        return re.search(pattern, text, flags=re.M) is not None

    automation = has(r"^\s+prompt:")                 # a prompt input = runs without a mention
    comment_trigger = has(r"^\s+(issue_comment|pull_request_review_comment):")
    cloud = re.search(r"use_(bedrock|vertex|foundry):\s*[\"']?true", text)
    problems = []
    # Triggers. A schedule carries no comment, so it needs a prompt; and a job
    # nobody can start by hand cannot be tested before the next night.
    if has(r"^\s+schedule:") and not automation:
        problems.append("schedule with no prompt: the action would wait for a mention no schedule carries")
    if has(r"^\s+schedule:") and not has(r"workflow_dispatch"):
        problems.append("schedule without workflow_dispatch: nobody can run it by hand to test it (house rule)")
    # The phrase. The `if:` filter decides whether a runner starts at all; the
    # action then checks `trigger_phrase` (default @claude). They must agree.
    phrase = re.search(r"trigger_phrase:\s*[\"']?([^\"'\s]+)", text)
    phrase = phrase.group(1) if phrase else "@claude"
    in_filter = re.search(r"contains\([^,]+,\s*'([^']+)'\)", text)
    if in_filter and not automation and in_filter.group(1) != phrase:
        problems.append(f"the if: filter looks for {in_filter.group(1)}, the action answers {phrase}: "
                        "a mention of either one alone gets no reply")
    if automation and "trigger_phrase:" in text:
        problems.append("prompt and trigger_phrase together: with a prompt the phrase is never waited for")
    # Who may start it. The action refuses bot actors unless allowed_bots lists
    # them, which is what stops a bot (its own included) from re-firing the job.
    if "allowed_bots:" in text and comment_trigger:
        problems.append("allowed_bots on a comment trigger: if that bot is this job's own, a comment "
                        "of its own with the phrase in it can start the job again")
    # Unattended runs. Nobody is there to approve a tool call. By default the
    # action runs Claude in auto mode, where a safety review decides on calls
    # that no rule covers; in dontAsk mode such a call is denied. Either way the
    # file should name the tools the job needs (a `settings` input can do that
    # too, so it is accepted), and never switch the checks off.
    if automation and not re.search(r"--allowed-?[tT]ools", text) and not has(r"^\s+settings:"):
        problems.append("prompt but no --allowedTools: the file does not say which tools the job needs "
                        "(house rule)")
    if "bypassPermissions" in text or "--dangerously-skip-permissions" in text:
        problems.append("bypassPermissions skips the permission checks (documented for isolated "
                        "containers and VMs only); use dontAsk with a narrow --allowedTools")
    # Permissions and sign-in. The block may sit on the job or at the top of the
    # file. id-token: write lets GitHub issue the OIDC token that three sign-ins
    # exchange: the default GitHub App, a cloud provider, and workload identity
    # federation with the Claude API (which needs it even with a github_token).
    if not has(r"^\s*permissions:"):
        problems.append("no permissions block: the job gets the repository's default token permissions")
    needs_oidc = [who for who, needed in [
        ("the cloud provider", cloud),
        ("workload identity federation", "anthropic_federation_rule_id:" in text),
        ("the Claude GitHub App", "github_token:" not in text)] if needed]
    if needs_oidc and not has(r"id-token:\s*write"):
        problems.append(f"no id-token: write: the sign-in with {' and '.join(needs_oidc)} "
                        "needs the OIDC token it allows")
    if cloud and "anthropic_api_key:" in text:
        problems.append(f"anthropic_api_key with use_{cloud.group(1)}: the action does not use it there, "
                        "so a secret is handed over for nothing")
    return problems


# --- One change, five environments ---------------------------------------------

def lands(change: str, place: dict, project_model: tuple, table: dict) -> tuple:
    """Does `change` take effect in `place`? Returns (outcome, reason).
    Every branch is one of the rules shown in steps 1 to 6."""
    if change in ("allow rule", "deny rule") and place.get("managed_rules_only"):
        return "ignored", "managed policy: only the administrator's rules count"
    if change == "deny rule":
        return "applies", "at once: a rule that only restricts needs no trust"
    if change == "allow rule":
        if place["trusted"]:
            return "applies", "this person already trusted the folder"
        if place["interactive"]:
            return "waits", "until this person accepts the trust dialog"
        return "not used", place["no_dialog"]
    if change == "local setting":
        if place["authors_machine"]:
            return "applies", "local beats the committed file, for you only"
        return "never arrives", "settings.local.json is not in git"
    if change == "CLAUDE.md rule":
        if place["reads_claude_md"]:
            return "applies", "read at the next session start; guidance, not a lock"
        return "not read", "--bare skips CLAUDE.md"
    if change == "alias moves":
        model, source = starting_model(project_model, place.get("shell"), place.get("flag"))
        if model in table["moving_aliases"]:
            return "model changes", f"{source} holds the alias '{model}'"
        return "no change", f"{source} pins {model}"
    if change == "plugin range":
        if place["has_plugin"]:
            return "applies", "when deploy-kit is next updated, if a 3.x release tag exists"
        return "never arrives", place["no_plugin"]
    raise ValueError(change)


def main() -> None:
    show.title("Lesson 2.7: Configuration artefacts, pinned versions and a release pipeline")
    table = read_json(DATA / "07_model_table.json")

    # ------------------------------------------------------------------ 1 --
    show.step("1. Instruction files: all of them are read, none replaces another")
    # CLAUDE.md files are INSTRUCTIONS FOR THE MODEL, written in plain language.
    # There are four scopes and they are read broadest first:
    #   managed  an organisation-wide file installed by an administrator
    #   user     ~/.claude/CLAUDE.md, your own preferences in every project
    #   project  ./CLAUDE.md (or ./.claude/CLAUDE.md), committed, shared by the team
    #   local    ./CLAUDE.local.md, yours in this project, kept out of git
    # The important rule: the files are CONCATENATED. A nearer file does not
    # override a farther one; it is simply read later. If two files disagree,
    # nothing decides the winner and the model may follow either.
    # Three more kinds appear in the table. An "@path" line inside CLAUDE.md is
    # an IMPORT: the named file loads together with the file that imports it.
    # A NESTED CLAUDE.md in a subfolder loads on demand, when work reaches that
    # folder. A RULE file in .claude/rules/ loads at start, unless its `paths`
    # frontmatter limits it to matching files.
    # (The workspace keeps COPIES of the managed and user files so the lesson can
    # read them; lesson 6.2 covers imports, rules and nested files in depth.)
    instruction_files = [
        ("managed", "_simulated_managed/CLAUDE.md", "session start"),
        ("user", "_simulated_user/.claude/CLAUDE.md", "session start"),
        ("project", "CLAUDE.md", "session start"),
        ("  @import", "AGENTS.md", "with CLAUDE.md"),
        ("  @import", "docs/commands.md", "with CLAUDE.md"),
        ("local", "CLAUDE.local.md", "right after CLAUDE.md"),
        ("nested", "services/billing/CLAUDE.md", "on first work in that folder"),
        ("rule", ".claude/rules/testing.md", "session start (no `paths`)"),
        ("rule", ".claude/rules/api.md", "when a matching file is touched"),
    ]
    rows, about_commits = [], []
    for scope, name, loads in instruction_files:
        text = (WORKSPACE / name).read_text(encoding="utf-8")
        # Block-level HTML comments are removed before the file reaches the
        # model, so they are notes for people and cost nothing. (Comments
        # inside code blocks are kept. This simple regex removes every comment,
        # which is fine here: the workspace files only have block-level ones.)
        seen_by_model = [line for line in re.sub(r"<!--.*?-->", "", text, flags=re.S).splitlines()
                         if line.strip()]
        rows.append([scope, name, len(seen_by_model), loads])
        about_commits += [(scope.strip(), line.strip()) for line in seen_by_model
                          if "commit" in line.lower()]
    show.table(rows, ["scope", "file", "lines", "when it is read"])
    show.say("""
        Every file above ends up in the same context. Search them for one subject,
        "commit", and you find instructions from different authors side by side:
    """)
    for scope, line in about_commits:
        show.note(f"{scope}: {line}")
    show.say("""
        One line says never commit; another explains how to write commit messages,
        which assumes the assistant does commit. Both are in front of the model and
        position does not settle it. Keep the files short (the documentation
        suggests under 200 lines each) and consistent, and put anything that must
        NEVER happen in a deny rule or a hook: an instruction file is guidance,
        settings are enforced.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Settings: the effective value is computed, not read from one file")
    # Settings files are JSON that Claude Code ENFORCES. Precedence, highest
    # first: managed, command line (--settings), local, project, user.
    user = read_json(WORKSPACE / "_simulated_user" / ".claude" / "settings.json")
    project = read_json(WORKSPACE / ".claude" / "settings.json")
    local = read_json(WORKSPACE / ".claude" / "settings.local.json")
    one_run = read_json(WORKSPACE / "cli_settings.json")          # stands in for --settings
    managed = read_json(WORKSPACE / "_simulated_managed" / "managed-settings.json")
    laptop = [("user", user), ("project", project), ("local", local)]
    on_laptop = resolve(laptop)
    one_off = resolve(laptop + [("--settings", one_run)])
    full = resolve(laptop + [("--settings", one_run), ("managed", managed)])
    # Note `env.WORKSHOP_ENV` in the table: an `env` block inside a settings
    # file is an ordinary key and follows the same order as everything else.
    shown = ["model", "effortLevel", "env.WORKSHOP_ENV", "permissions.defaultMode", "cleanupPeriodDays"]
    # One row per key: its winning value and source, first on the laptop alone,
    # then for the run that adds --settings.
    show.table([[key] + [f"{effective[key][0]} ({effective[key][1]})" for effective in (on_laptop, one_off)]
                for key in shown],
               ["key", "your laptop", "one run with --settings"])
    show.say("""
        The name in brackets is the file that supplied the value. The right-hand
        column is the same laptop for ONE run started with
        `--settings cli_settings.json`. No single file shows you this table; it
        has to be worked out.
    """)
    # Managed settings sit above everything. Nothing in your own files, and no
    # --settings flag, overrides a key that the organisation has set (the
    # documentation lists a few exceptions where a STRICTER lower value is kept).
    show.note("What a managed-settings file adds on top of that run:")
    show.table([[key, f"a list of {len(value)}" if isinstance(value, list) else value]
                for key, (value, scope) in full.items() if scope == "managed"],
               ["key set by the organisation", "value"])
    print()

    # Lists merge. So the question for a permission rule is never "which file
    # wins" but "which LIST is it in": deny is checked first, then ask, then allow.
    show.table([[kind, len(full[f"permissions.{kind}"][0]), full[f"permissions.{kind}"][1]]
                for kind in ("deny", "ask", "allow")],
               ["permission list", "rules", "merged from"])
    print()
    push = "Bash(git push *)"
    lists_with_push = [kind for kind in ("deny", "ask", "allow") if push in full[f"permissions.{kind}"][0]]
    show.say(f"""
        {push} is in these merged lists: {', '.join(lists_with_push)}. The local file
        allowed it, the project file says ask. Ask is checked before allow, so the
        push still prompts. The managed layer added a deny for `Bash(curl *)` and
        no lower file can take it out again.
    """)

    # Variables and flags sit OUTSIDE that stack (see starting_model above).
    files_say = full.get("model")
    show.table([[label, *starting_model(files_say, shell, flag)] for label, shell, flag in [
        ("settings files only", {}, None),
        ("+ ANTHROPIC_MODEL=haiku in the shell", {"ANTHROPIC_MODEL": "haiku"}, None),
        ("+ the flag --model claude-sonnet-5", {"ANTHROPIC_MODEL": "haiku"}, "claude-sonnet-5"),
    ]], ["a new session started with", "starts on", "decided by"])
    show.say("""
        A forgotten export in a shell profile beats the `model` key of every
        settings file, and no diff will ever show it. `model` is read once, when
        the session starts.
    """)

    # Not every committed key is live the moment someone clones the repository.
    # A key that GRANTS something waits until that person has accepted the
    # "trust this folder" dialog (WORKSPACE TRUST: a one-time "I trust what this
    # repository asks for"); a key that only restricts applies at once.
    show.note("When a key in the committed .claude/settings.json starts to apply:")
    show.table([
        ["permissions.deny, permissions.ask", "at once: they only restrict"],
        ["permissions.allow, permissions.additionalDirectories", "after that person trusts the folder"],
        ["extraKnownMarketplaces, most env values", "after that person trusts the folder"],
        ["defaultMode auto / bypassPermissions", "never from project or local files"],
    ], ["key", "applies"])

    # ------------------------------------------------------------------ 3 --
    show.step("3. Model names: an alias moves, a full identifier pins")
    # Collect every model string the repository contains, then label each one.
    manifest = read_json(WORKSPACE / "prompts" / "triage" / "manifest.json")
    current = read_json(WORKSPACE / "releases" / "current.json")
    previous = read_json(WORKSPACE / "releases" / "previous.json")
    workflow = WORKSPACE / ".github" / "workflows" / "assistant.yml"
    strings = [("user settings", user["model"]), ("project settings", project["model"])]
    strings += [("project availableModels", name) for name in project["availableModels"]]
    strings += [("releases/current.json", current["model"])]
    strings += [("CI workflow --model", name)
                for name in re.findall(r"--model\s+([\w.\[\]-]+)", workflow.read_text(encoding="utf-8"))]
    for agent in sorted((WORKSPACE / ".claude" / "agents").glob("*.md")):
        found = re.search(r"^model:\s*(\S+)", agent.read_text(encoding="utf-8"), flags=re.M)
        if found:
            strings.append((f"subagent {agent.stem}", found.group(1)))
    strings += [(extra["where"], extra["model"]) for extra in table["extra_strings_to_audit"]]
    show.table([[where, name, classify_model(name, table)] for where, name in strings],
               ["where", "model string", "what it is"])
    show.say(f"""
        A moving alias is re-pointed to a newer model over time. A pinned
        identifier always names the same model, until that model retires: after
        the date, requests to it fail, so even a pin needs a calendar. "inherit"
        is not a model id: that subagent follows the session's model. The labels
        come from a snapshot read on {table['read_on']}; check the current model
        documentation before acting on them.
    """)
    show.note(table["retirement_note"])

    # An alias is also not the same model everywhere. Claude Code resolves it to
    # "the recommended version for your provider".
    show.note("What the alias 'sonnet' meant on three platforms on that day:")
    show.table(list(table["sonnet_alias_by_provider"].items()), ["platform", "'sonnet' resolves to"])
    # To pin: write the full model name, or set ANTHROPIC_DEFAULT_SONNET_MODEL
    # (the workspace does both in .claude/settings.json). `availableModels`
    # limits what can be chosen at all; its entries match by prefix unless exact
    # matching is switched on, so read its documentation before relying on it.

    # What a moving alias costs. THIS IS A SIMULATION with hand-written replies
    # (see data/07_model_table.json): it shows the mechanism, not a real model.
    drift = table["drift_demo"]
    show.note(f"Simulation (not a measurement): the alias '{drift['alias']}' before and after a move.")
    rows = []
    for target in drift["targets"]:
        try:
            outcome = "parsed, category = " + brittle_parse(target["reply"])
        except (ValueError, KeyError, TypeError) as error:
            outcome = f"PARSER FAILED ({type(error).__name__})"
        rows.append([target["when"], target["resolves_to"], outcome])
    show.table(rows, ["when", "alias resolves to", "the application's parser"])
    print()
    show.say("""
        Same request, same code, same prompt, no commit. The reply after the move
        is still correct, it is only wrapped differently, and the brittle parser
        breaks. (Lesson 3.6 builds the tolerant parser.) The release question is:
        what do you roll back TO? Step 4 answers it.
    """)

    # The API can tell you what an identifier means today. Besides the limits,
    # the answer carries the model's `lifecycle` ("active", "deprecated" or
    # "retired") and `retires_at` (null until a retirement is scheduled): the
    # calendar a pin needs, read live. A retired model stays in the catalogue
    # with lifecycle "retired"; it is inference requests naming it that fail.
    if current_provider() == "claude":
        import anthropic                      # present: the claude back end needs it
        try:
            info = claude_client().models.retrieve(current["model"])
            show.value("Models API", f"{info.id}: input {info.max_input_tokens}, output {info.max_tokens} tokens, "
                                     f"lifecycle {info.lifecycle}, retires_at {info.retires_at}")
        except anthropic.APIError as error:
            show.note(f"The Models API gave no answer for '{current['model']}' here "
                      f"({type(error).__name__}). A mistyped identifier answers 'not found'; "
                      "not every platform or test server offers this endpoint.")
    else:
        show.note(f"On the claude back end this step calls client.models.retrieve(\"{current['model']}\") "
                  "and prints the model's live limits and lifecycle. Its answer has this shape:")
        show.data({"type": "model", "id": "claude-sonnet-5", "display_name": "Claude Sonnet 5",
                   "created_at": "...", "lifecycle": "active", "deprecated_at": None, "retires_at": None,
                   "max_input_tokens": 1000000, "max_tokens": 128000, "capabilities": {"...": "..."}},
                  "Recorded example (illustrative: field names from the installed SDK, limits from "
                  "the documentation's model table)")

    # ------------------------------------------------------------------ 4 --
    show.step("4. A prompt is a release artefact: file, hash, model, score")
    # prompts/triage/ keeps each prompt version as its own file. manifest.json
    # records, per version: the file's SHA-256, the model it was evaluated with,
    # and its score. A score belongs to that exact PAIR of prompt and model.
    # Change either and the score is unknown until you measure again.
    cases = read_json(DATA / "07_eval_cases.json")
    by_version = {entry["version"]: entry for entry in manifest["versions"]}
    live = by_version[previous["prompt"]["version"]]           # v2: what ran before
    candidate = by_version[current["prompt"]["version"]]       # v3: what replaced it
    prompt_dir = WORKSPACE / "prompts" / "triage"
    live_bytes = (prompt_dir / live["file"]).read_bytes()
    candidate_bytes = (prompt_dir / candidate["file"]).read_bytes()
    show.say(f"""
        The releases/ folder says: release {previous['release']} ran prompt
        {live['version']}, release {current['release']} runs {candidate['version']}.
        This step replays the decision in between: may {candidate['version']} replace
        {live['version']}?
    """)
    show.table([[entry["version"], entry["file"], entry["sha256"][:12] + "...", entry["model"]]
                for entry in (live, candidate)], ["version", "file", "sha256", "evaluated with"])

    # This is the request a release record turns into. On the Claude API the
    # things it pins are visible in one place: the model identifier, the system
    # prompt (the bytes with that hash) and the limits.
    request = claude_request([{"role": "user", "content": cases["cases"][0]["message"]}],
                             system=candidate_bytes.decode("utf-8"), model=candidate["model"], max_tokens=60)
    request["system"] = f"<the {len(request['system'])} characters of {candidate['file']}, unchanged>"
    show.data(request, "What the candidate release pins, as a Claude Messages API request (nothing is sent)")

    # GATE, PART 1: is the file the one that was reviewed? Someone "just fixing a
    # typo" in v3.md changes behaviour without changing the version number. The
    # hash catches it before any model is called.
    edited_in_place = candidate_bytes + b"\nWhen unsure, answer brakes.\n"
    for label, data in [("v3.md edited in place", edited_in_place), ("v3.md as committed", candidate_bytes)]:
        matches = sha256_lf(data) == candidate["sha256"]
        show.value(label, "hash matches the manifest" if matches else "HASH MISMATCH: refused, nothing evaluated")

    # GATE, PART 2: does the candidate score at least as well as the live prompt
    # on the same cases, with the same model? Here the cases are answered by the
    # back end you are running on. On Claude the lesson asks for the model the
    # release pins; a local model uses its own configured name.
    pinned = candidate["model"] if current_provider() == "claude" else None
    live_answers, _ = evaluate(live_bytes.decode("utf-8"), live["version"], cases, pinned)
    new_answers, answered_by = evaluate(candidate_bytes.decode("utf-8"), candidate["version"], cases, pinned)
    expected = [case["expected"] for case in cases["cases"]]
    show.table([[case["message"][:44] + "...", want, old or "(unclear)", new or "(unclear)"]
                for case, want, old, new in zip(cases["cases"], expected, live_answers, new_answers)],
               ["customer message", "expected", live["version"], candidate["version"]])
    total = len(expected)
    live_score = sum(got == want for got, want in zip(live_answers, expected))
    new_score = sum(got == want for got, want in zip(new_answers, expected))
    minimum = total - 1                       # a floor, so "both bad" never promotes
    promoted = new_score >= live_score and new_score >= minimum
    show.value("scores", f"{live['version']} {live_score}/{total}, {candidate['version']} "
                         f"{new_score}/{total}, answered by {answered_by}")
    show.value("gate rule", f"candidate not below the live prompt, and at least {minimum}/{total}")
    # The score belongs to a prompt AND a model. Off the claude back end the
    # answers came from another model, so say so: this run shows the mechanics,
    # and a real gate would compare like with like.
    if not answered_by.startswith(candidate["model"]):
        show.note(f"Practice run: these scores come from {answered_by}, not from {candidate['model']}, "
                  "the model the manifest names. A release record written from them names the "
                  "model that really answered.")
    if promoted:
        # Promotion writes TWO records: the new release and the one it replaces.
        # The record names the model that actually produced the score.
        OUTPUT.mkdir(parents=True, exist_ok=True)
        release = {"prompt": {"name": "triage", "version": candidate["version"], "sha256": candidate["sha256"]},
                   "model": answered_by, "evaluation": {"cases": total, "passed": new_score}}
        (OUTPUT / "previous.json").write_text(json.dumps(previous, indent=2), encoding="utf-8")
        (OUTPUT / "current.json").write_text(json.dumps(release, indent=2), encoding="utf-8")
        show.note(f"PROMOTED. Wrote current.json and previous.json to {OUTPUT.relative_to(ROOT).as_posix()}/")
        if new_score == live_score:
            show.note("A tie counts as 'not worse' here. A stricter gate asks for more cases or a real gain.")
        # ROLLBACK is boring on purpose: make the kept record the live one again.
        # Rehearse it while nothing is on fire; an untried rollback is a hope.
        restored = read_json(OUTPUT / "previous.json")
        (OUTPUT / "current.json").write_text(json.dumps(restored, indent=2), encoding="utf-8")
        show.value("rollback rehearsal", f"live again: prompt {restored['prompt']['version']} "
                                         f"({restored['prompt']['sha256'][:12]}...) on {restored['model']}")
    else:
        show.note("REFUSED. Nothing was written, so the live release is untouched and there is "
                  "nothing to roll back.")
        if current_provider() != "offline":
            show.note("A small model or a test server can fail these cases. Run again, or "
                      "compare with --offline. The gate did its job either way.")
    show.say("""
        A rollback is one file copy only because the previous record was KEPT and
        because it names a hash and a full model identifier. If both records said
        "sonnet", rolling back after the alias moved would restore the same moved
        model. Four cases show the mechanics, not a trustworthy score; lessons 1.5
        and 7.4 build the larger evaluation suite that a real gate needs.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Plugin dependencies: ranges, release tags and what fails")
    # A plugin lists other plugins it needs in the `dependencies` array of
    # .claude-plugin/plugin.json. An entry is a bare name (any version), or an
    # object with `name`, an optional `version` RANGE and an optional
    # `marketplace`. Versions are written MAJOR.MINOR.PATCH (semantic
    # versioning): by convention a new MAJOR number means "may break you".
    # A range is a promise: "I tested against these versions".
    # Without one, any new release of the dependency reaches every user who
    # updates, whether or not the plugin was tested against it.
    deploy_kit = read_json(WORKSPACE / "plugins" / "deploy-kit" / ".claude-plugin" / "plugin.json")
    marketplace = read_json(WORKSPACE / ".claude-plugin" / "marketplace.json")
    allowed = marketplace.get("allowCrossMarketplaceDependenciesOn", [])
    tag_data = read_json(DATA / "07_plugin_tags.json")
    installed = [deploy_kit] + tag_data["other_installed_plugins"]
    show.data(deploy_kit["dependencies"], "deploy-kit declares")
    # A release is a git tag named <plugin-name>--v<version>, for example
    # secrets-vault--v2.1.3. The tags below are invented for this lesson.
    released = {}
    for tag in tag_data["tags"]:
        released.setdefault(tag.split("--v")[0], []).append(tag.split("--v")[1])
    show.table([[name, ", ".join(versions)] for name, versions in released.items()],
               ["plugin", "released versions (invented tags)"])
    # When several installed plugins constrain the same dependency, the highest
    # tag that satisfies ALL of them is used: here 2.1.3, not 2.2.0 or 3.0.0.
    show.table(check_dependencies(installed, tag_data["tags"], allowed),
               ["dependency", "asked for by", "result"])
    for extra in tag_data["what_if"]:
        touched = extra["dependencies"][0]["name"]
        for name, who, verdict in check_dependencies(installed + [extra], tag_data["tags"], allowed):
            if name.split("@")[0] == touched:
                show.note(f"What if {extra['label']}?")
                print(f"      {name}, asked for by: {who}")
                print(f"      -> {verdict}")
    show.say("""
        Every failing case ends the same way: something is not installed or does
        not load, and Claude Code says why. Ranges that do not overlap: installing
        the newcomer is refused and the others stay as they were. No tag in range,
        or a dependency that is missing or disabled: the install fails or the
        dependent plugin stays disabled. A dependency from another marketplace is
        installed only when the root marketplace lists that marketplace in
        `allowCrossMarketplaceDependenciesOn` (this workspace lists none), unless
        the user already installed and enabled it at the same scope. Lesson
        6.7 packages a plugin; here the point is that a range is a release
        decision someone must widen on purpose, after testing.
    """)

    # A plugin is copied to a different folder on every machine, and a
    # repository is cloned to a different one. So nothing may hold an absolute
    # path: hooks start from a variable that Claude Code fills in on each machine.
    plugin_hooks = (WORKSPACE / "plugins" / "team-guardrails" / "hooks" / "hooks.json").read_text(encoding="utf-8")
    for label, text, anchor in [("project hooks", json.dumps(project["hooks"]), "${CLAUDE_PROJECT_DIR}"),
                                ("plugin hooks", plugin_hooks, "${CLAUDE_PLUGIN_ROOT}")]:
        show.value(label, f"script paths that start from {anchor}: {text.count(anchor)}")

    # ------------------------------------------------------------------ 6 --
    show.step("6. The pipeline: headless runs, a gate, and secrets by reference")
    # A pipeline runs Claude Code with no person present. The lesson PRINTS two
    # typical commands and never runs them:
    #   -p               headless: answer the prompt and exit. Nobody can be asked,
    #                    so a tool call that would need approval is denied
    #                    (unless a hook or a permission-prompt tool approves it)
    #   --bare           skip auto-discovery of hooks, skills, custom commands,
    #                    subagents, MCP servers, auto memory and CLAUDE.md. The
    #                    settings files and their permission rules are still
    #                    read; anything else must be named on the command line
    #   --model          a full identifier: the job must not follow a default
    #   --allowedTools   what may run without a prompt
    #   --max-turns      a cap on the work of one run
    #   --output-format json + --json-schema   a result a script can read
    # Bare mode does not use a claude.ai login: the key comes from the
    # ANTHROPIC_API_KEY environment variable (or an apiKeyHelper passed with
    # --settings), which the pipeline fills from its secret store.
    show.note("A review job that needs nothing from the repository's configuration:")
    print('      git diff main | claude --bare -p "Review this diff" --model claude-sonnet-5 \\')
    print('          --allowedTools "Read" --max-turns 5 --output-format json --json-schema \'{...}\'')
    show.note("A job that relies on a plugin names it, and asks for the event stream:")
    print('      claude -p "Run the release checklist" --plugin-dir ./plugins/deploy-kit \\')
    print('          --model claude-sonnet-5 --max-turns 5 --json-schema \'{...}\' \\')
    print('          --output-format stream-json --verbose')
    print()
    runs = read_json(DATA / "07_headless_runs.json")
    show.note("Three SYNTHETIC records of the second job (field names from the documentation, "
              "values invented):")
    for run in runs["runs"]:
        # The model to look for is the one the release record pins.
        problems = ci_gate(run, runs["required_plugins"], current["model"])
        show.value(run["name"], f"exit code {run['exit_code']}, gate {'FAIL' if problems else 'PASS'}: "
                                f"{run['situation']}")
        for problem in problems:
            show.note("  - " + problem)
    show.say("""
        All three runs exited with code 0. Only the gate tells them apart. Note
        run C: the gate PASSES although the review verdict inside is "fail". The
        gate decides whether the run can be trusted; what the verdict means for
        the merge is the next step's decision. Lesson 6.4 covers headless runs.
    """)

    # The workflow file is an artefact too. The key is never in it: the file
    # holds a REFERENCE (${{ secrets.NAME }}) and the platform supplies the value.
    for name, path in [("workspace workflow", workflow), ("careless copy", DATA / "07_workflow_careless.yml")]:
        problems = lint_workflow(path, table)
        show.value(name, "no findings" if not problems else f"{len(problems)} findings")
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(("anthropic_api_key:", "claude_args:")):
                print("      " + line.strip())
        for problem in problems:
            show.note("  - " + problem)
    # .mcp.json follows the same rule: ${VARIABLE} references (with an optional
    # ${VARIABLE:-default}), resolved on each machine from its own environment.
    # The file is safe to commit; a pasted token would not be.
    mcp = read_json(WORKSPACE / ".mcp.json")
    for server_name, server in mcp["mcpServers"].items():
        for header, value in server.get("headers", {}).items():
            by_reference = "${" in value
            show.value(f".mcp.json {server_name}", f"{header}: {value}  "
                       f"({'by reference' if by_reference else 'INLINE SECRET'})")

    # ------------------------------------------------------------------ 7 --
    show.step("7. One change, five environments")
    # The habit this lesson is for: before merging a configuration change, ask
    # where it will land. Each environment is described by a few facts, all
    # taken from the rules above.
    strict = read_json(WORKSPACE / "_simulated_managed" / "managed-settings.example.json")
    places = [
        {"name": "laptop", "about": "your own machine, folder trusted, deploy-kit installed",
         "authors_machine": True, "interactive": True, "trusted": True, "reads_claude_md": True,
         "has_plugin": True},
        {"name": "teammate", "about": "a colleague's fresh clone; ANTHROPIC_MODEL=haiku in their shell",
         "authors_machine": False, "interactive": True, "trusted": False, "reads_claude_md": True,
         "has_plugin": True, "shell": {"ANTHROPIC_MODEL": "haiku"}},
        # Bare mode still reads the settings files and their permission rules.
        # A -p run never shows the trust dialog, so committed allow rules are
        # skipped (with a "workspace has not been trusted" warning on stderr).
        {"name": "CI", "about": "claude --bare -p ... --model claude-sonnet-5 on a build server",
         "authors_machine": False, "interactive": False, "trusted": False, "reads_claude_md": False,
         "has_plugin": False, "flag": "claude-sonnet-5",
         "no_dialog": "claude -p shows no trust dialog: the rule is skipped",
         "no_plugin": "this job loads no plugins"},
        # With ONE repository it reads the committed project settings; it never
        # sees your user or local files. (Self-hosted cloud environments and
        # sessions with several repositories have rules of their own.)
        {"name": "cloud", "about": "an Anthropic-hosted cloud session on a fresh clone of this repository",
         "authors_machine": False, "interactive": False, "trusted": False, "reads_claude_md": True,
         "has_plugin": False,
         "no_dialog": "a cloud session starts without workspace trust",
         "no_plugin": "plugins enabled in your user settings stay on your machine"},
        {"name": "managed", "about": "a company laptop under the strict managed-settings example",
         "authors_machine": False, "interactive": True, "trusted": True, "reads_claude_md": True,
         "has_plugin": True, "managed_rules_only": strict.get("allowManagedPermissionRulesOnly", False)},
    ]
    for place in places:
        show.value(place["name"], place["about"])
    changes = [
        ("allow rule", "Add an ALLOW rule to the committed .claude/settings.json"),
        ("deny rule", "Add a DENY rule to the committed .claude/settings.json"),
        ("local setting", "Set effortLevel in your .claude/settings.local.json"),
        ("CLAUDE.md rule", "Add a rule to the project CLAUDE.md"),
        ("alias moves", "The 'haiku' alias is re-pointed (no commit at all): the session's starting model"),
        ("plugin range", "Raise deploy-kit's secrets-vault range from ~2.1.0 to ^3.0"),
    ]
    project_model = resolve([("project", project)]).get("model")
    matrix = []
    for change, description in changes:
        results = [lands(change, place, project_model, table) for place in places]
        matrix.append([change] + [outcome for outcome, _ in results])
        print()
        show.note(description)
        show.table([[place["name"], outcome, why] for place, (outcome, why) in zip(places, results)],
                   ["environment", "outcome", "why"])
    print()
    show.note("The same answers as one matrix:")
    show.table(matrix, ["change"] + [place["name"] for place in places])
    show.say("""
        Read the matrix by rows. Restrictions travel and permissions wait: the
        deny rule works almost everywhere on the day it merges, the allow rule on
        one machine. A local setting never leaves your laptop. The alias moved the
        one session that was not pinned, with no commit to review; it also moves
        the two subagents that step 3 found with `model: haiku`, wherever
        subagents load. None of this is visible in a diff, which is why it has to
        be reasoned through.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Wiring the GitHub Action: triggers, phrase, permissions and sign-in")
    # Step 6 checked what the Claude Code command line is TOLD (key, model,
    # caps). A workflow also decides WHEN the action runs, WHO may start it and
    # HOW it signs in, and a mistake there is just as invisible in a diff:
    # the job runs for the wrong event, never answers, starts itself again, or
    # carries a secret it does not use. lint_action_setup() checks those parts.
    # Two new files: a nightly report and the assistant moved to Amazon
    # Bedrock (its model id is the cross-region form the Bedrock page shows).
    files = [("workspace workflow", workflow), ("careless copy", DATA / "07_workflow_careless.yml"),
             ("nightly report", DATA / "07_workflow_nightly.yml"),
             ("Bedrock variant", DATA / "07_workflow_bedrock.yml")]
    findings = {name: lint_action_setup(path) for name, path in files}
    show.table([[name, len(lint_workflow(path, table)), len(findings[name])] for name, path in files],
               ["workflow", "step 6 findings", "wiring findings"])
    for name, _ in files[1:]:
        print()
        show.note(name + ":")
        for problem in findings[name]:
            print("      - " + problem)
    print()
    # The fix for the Bedrock file, as the cloud-provider page sets it up:
    # sign-in through OIDC (no Claude API key at all), and one phrase in both
    # places. Deleting allowed_bots puts the action's bot check back in charge.
    show.data({"permissions": {"contents": "write", "pull-requests": "write", "issues": "write",
                               "id-token": "write"},
               "if": "contains(github.event.comment.body, '@workshop')",
               "with": {"github_token": "${{ steps.app-token.outputs.token }}",
                        "use_bedrock": "true", "trigger_phrase": "@workshop",
                        "claude_args": "--model us.anthropic.claude-sonnet-4-6 --max-turns 5"}},
              "Bedrock variant, corrected (the permissions, the filter and the action's inputs)")
    show.note("Two inputs are gone: anthropic_api_key and allowed_bots.")
    show.say("""
        The workspace workflow passes both linters. The careless copy, which step 6
        already failed four times, also has no permissions block and so no
        id-token. A missing id-token at least fails loudly, at sign-in. The other
        findings are quiet: a job that answers neither phrase on its own, a nightly run
        with its checks switched off, a bot that can start itself, a key that sits
        unused. Run both linters in the pipeline that changes the workflow, so a
        reviewer is not the only check.

        One trap when you repair the nightly report: --allowedTools approves tools in
        advance, but it is not a strict list on its own. By default the action
        runs Claude in auto mode, and there a safety review can let other calls
        through. Add --permission-mode dontAsk and a call that would
        need approval is denied unless a rule allows it.
    """)
    # Neighbouring lessons own the deeper versions of these checks.
    show.note("Further: lesson 16.5 stops a CI agent from re-triggering itself and handles "
              "failure events; lesson 15.5 replaces the stored key with workload identity; "
              "lesson 16.4 sets permissions for a run with no approver; lesson 10.5 compares "
              "the configuration of several environments and platforms, and lesson 10.4 does "
              "that for tool servers.")

    show.takeaways([
        "The effective configuration is computed: instruction files are concatenated, settings "
        "are layered (managed, command line, local, project, user) and lists are merged.",
        "Shell variables and flags sit outside the settings stack, and committed keys that grant "
        "something wait for workspace trust. A setting on your laptop proves nothing about CI "
        "or the cloud.",
        "Pin the full model identifier, version the prompt with a hash, promote only through an "
        "evaluation gate, and keep the previous release so that rollback is one step.",
        "Give plugin dependencies tested version ranges, and make the pipeline fail when a plugin "
        "or MCP server did not load: exit code 0 is not enough.",
        "Keys are referenced, never written into a workflow or an MCP file. Lint the workflow's "
        "triggers, phrase, permissions and sign-in too: most of those mistakes fail quietly.",
        "Before merging a configuration change, walk it through every environment that receives it.",
    ])

    # TRY THIS
    # --------
    # 1. In step 2, drop ("local", local) from `laptop` and watch effortLevel
    #    and env.WORKSHOP_ENV fall back to the project file: that is what your
    #    teammate and the build server have always been running.
    # 2. In data/07_eval_cases.json, inside two of the `offline_v3` replies,
    #    change the category to wheels. Run with --offline and see the gate
    #    refuse and write nothing.
    # 3. Run step 4 on two different local models (python run.py 2.7 --model
    #    <name>, see `ollama list`). The prompt files did not change; the scores
    #    may. That is what an unpinned alias does to a product.
    # 4. In step 7, remove "flag" from the CI environment and read the alias row
    #    again: which file now decides the model there? If Claude Code is
    #    installed, open sample_workspace/ in it, run /status, and compare its
    #    "Setting sources" line with the table in step 2.


if __name__ == "__main__":
    run_lesson(main)
