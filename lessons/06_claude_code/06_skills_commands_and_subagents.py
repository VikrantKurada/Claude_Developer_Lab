"""
Lesson 6.6: Authoring skills, slash commands and subagents

WHAT YOU WILL LEARN
-------------------
* What a skill is on disk (a folder with SKILL.md plus optional references/
  and scripts/), and how its frontmatter decides who may start it.
* Progressive disclosure: why only the description is paid for all the time.
* How to write a description that triggers, and what a vague one does.
* Custom slash commands: today they are skills; .claude/commands/*.md is the
  older single-file spelling. Arguments ($ARGUMENTS, $0, $1) and
  ${CLAUDE_SKILL_DIR}, and which file wins when two share a name.
* What a subagent is on disk (.claude/agents/<name>.md), what it receives,
  what it returns, and why it gets a narrow tool list.
* Skill or subagent (or both, with `context: fork`), and where skills run
  outside Claude Code: the Agent SDK and the Messages API.
* How a subagent gets a skill it depends on, and the one-line `tools:` change
  that takes the skill away.
* Why the conversation that wrote a change should not be the one that checks
  it, and what `isolation` and `background` change for the checker.

WHY IT MATTERS
--------------
A team that repeats the same long prompt every week should write it once. A
skill does that, but only if its description makes Claude pick it at the right
moment and never at the wrong one: a deploy that starts itself is an incident.
A subagent keeps a 400-line log out of the main conversation and hands back
five lines, so the main session stays fast, cheap and focused. Both are plain
text files you can review, lint and version like code.

HOW TO RUN
----------
    python run.py 6.6                    your local Ollama model picks skills and writes the subagent summary
    python run.py 6.6 --offline          scripted replies, no model
    python run.py 6.6 --provider claude  the same on Claude (optional setup)

Everything here reads sample_workspace/ and never writes to it. Nothing starts
Claude Code. Commands to try in a real Claude Code session are printed at the end.

WORDS USED
----------
skill          A folder with a SKILL.md file: frontmatter (settings between two
               "---" lines, in YAML) and a body of instructions for the model.
frontmatter    The block of `key: value` lines at the top of the file.
listing        The short list of skill names and descriptions that Claude Code
               keeps in the model's context so the model knows what exists.
slash command  Something you type, like /release-notes v2.3, to start a skill.
subagent       A separate model conversation with its own system prompt and
               tools. The main conversation hands it a task and gets back
               only its final answer.
delegation     Handing a task to a subagent. The hand-off message is all the
               subagent knows about the task.
preload        Put a skill's full text into a subagent's context at its start.
fresh context  A conversation that begins with the hand-off message (plus what
               every subagent loads, step 6) and none of the author's reasoning.
worktree       A second working folder of one git repository (lesson 16.1).
"""

# --- Standard opening of every lesson ---------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json    # noqa: E402
import re      # noqa: E402
import shlex   # noqa: E402

from lab import (ROOT, Script, chat, claude_request, current_provider,  # noqa: E402
                 estimate_tokens, run_lesson, show, tool_call)

WORKSPACE = ROOT / "sample_workspace"          # read-only pretend team repository
CLAUDE_DIR = WORKSPACE / ".claude"
DATA = Path(__file__).resolve().parent / "data"

# Frontmatter keys Claude Code knows (code.claude.com/docs/en/skills and /sub-agents).
# Note the CASING. Skill keys are lower case with hyphens (except when_to_use);
# subagent keys are camelCase. Claude Code silently IGNORES a key it does not
# know, so `disableModelInvocation: true` in a skill does nothing at all.
SKILL_KEYS = {"name", "description", "when_to_use", "argument-hint", "arguments",
              "disable-model-invocation", "user-invocable", "allowed-tools",
              "disallowed-tools", "model", "effort", "context", "agent", "background",
              "hooks", "paths", "shell", "license", "compatibility", "metadata"}
AGENT_KEYS = {"name", "description", "tools", "disallowedTools", "model", "permissionMode",
              "maxTurns", "autoCompactWindow", "skills", "mcpServers", "hooks", "memory",
              "background", "omitClaudeMd", "effort", "isolation", "color",
              "initialPrompt", "experimental"}
# A skill uploaded to the Claude API or claude.ai may only use these keys; any
# other key is a hard error there. Claude Code accepts them all.
UPLOAD_KEYS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
LISTING_CAP = 1536      # characters of description + when_to_use kept in the listing
# Phrases that show a description says WHEN to use the skill, not just what it
# is. The lint below looks for one of them; it is a rough check, not a rule
# Claude Code applies.
WHEN_CUES = ("use when", "use for", "use after", "use proactively", "when the user")


# --------------------------------------------------------------------------- #
# Reading the files: a tiny frontmatter parser
# --------------------------------------------------------------------------- #
# Real YAML is large; these files use three shapes only: `key: value`,
# `key: "quoted"`, and a key followed by indented `- item` lines. Handling just
# those keeps the parser readable. (Claude Code uses a full YAML parser. If the
# YAML is malformed, the docs say the skill still loads but with EMPTY metadata,
# so Claude can no longer match its description.)
# Boolean settings: the skills docs say true/false and also yes/no/on/off
# (any letter case) are accepted, so the parser maps all six. (They accept 1 and
# 0 as well; this parser cannot tell those from a number such as maxTurns: 1.)
BOOLEANS = {"true": True, "yes": True, "on": True, "false": False, "no": False, "off": False}


def unquote(text):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        return text[1:-1]
    return text


def parse_file(path):
    """Return (frontmatter dict, body text, total line count) for one Markdown file."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    fields, body_start, current = {}, 0, None
    if lines and lines[0].strip() == "---":
        for index in range(1, len(lines)):
            line = lines[index]
            if line.strip() == "---":
                body_start = index + 1
                break
            if line.startswith((" ", "\t")) and line.strip().startswith("- ") and current:
                if not isinstance(fields[current], list):
                    fields[current] = []
                fields[current].append(unquote(line.strip()[2:]))
            elif ":" in line:
                key, _, value = line.partition(":")
                current = key.strip()
                value = unquote(value)
                fields[current] = BOOLEANS.get(value.lower(), value)
    return fields, "\n".join(lines[body_start:]).strip("\n"), len(lines)


def split_tools(value):
    """A tool list may be a YAML list, "Read, Grep" (subagent files) or
    "Bash(git log *) Read" (the release-notes skill). Spaces inside (...) belong
    to the rule, so we only split on commas and spaces outside parentheses."""
    if isinstance(value, list):
        return [unquote(v) for v in value]
    tools, depth, word = [], 0, ""
    for char in str(value or ""):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if char in ", " and depth == 0:
            if word:
                tools.append(word)
            word = ""
        else:
            word += char
    return tools + ([word] if word else [])


def load_all():
    """Every skill, command and subagent the workspace defines, as plain dicts."""
    items = []
    for path in sorted((CLAUDE_DIR / "skills").glob("*/SKILL.md")):
        items.append(make_item("skill", path, "project"))
    for path in sorted((CLAUDE_DIR / "commands").glob("*.md")):
        items.append(make_item("command", path, "project"))
    for path in sorted((WORKSPACE / "plugins").glob("*/skills/*/SKILL.md")):
        items.append(make_item("skill", path, "plugin:" + path.parents[2].name))
    for path in sorted((CLAUDE_DIR / "agents").glob("*.md")):
        items.append(make_item("agent", path, "project"))
    return items


def make_item(kind, path, location):
    fields, body, line_count = parse_file(path)
    # A skill's name defaults to its FOLDER name; a command's name is its FILE
    # name (commands do not accept `name`). Plugin skills are namespaced
    # plugin-name:skill-name, so they can never clash with a project skill.
    default = path.parent.name if kind == "skill" else path.stem
    name = fields.get("name") or default
    if location.startswith("plugin:"):
        name = location.split(":", 1)[1] + ":" + name
    return {"kind": kind, "path": path, "location": location, "name": name,
            "fields": fields, "body": body, "lines": line_count}


def who_can_start(item):
    """The invocation matrix from the docs, as code.

        (default)                        you: yes   Claude: yes            description listed
        disable-model-invocation: true   you: yes   Claude: not on its own description NOT listed
        user-invocable: false            you: no    Claude: yes            description listed

    "Not on its own": Claude Code blocks Claude from running the skill unless
    your own message contains /name (for example "go ahead and /deploy-staging").
    """
    fields = item["fields"]
    if item["kind"] == "agent":
        return "Claude, or you with @agent-..."
    you = fields.get("user-invocable", True) is not False
    claude = fields.get("disable-model-invocation", False) is not True
    return {(True, True): "you and Claude", (True, False): "only you",
            (False, True): "only Claude", (False, False): "nobody"}[(you, claude)]


# --------------------------------------------------------------------------- #
# The linter: names, descriptions, sizes and file references are all checkable
# --------------------------------------------------------------------------- #

def lint(item):
    """Return a list of problems for one file. Each check names the failure it prevents."""
    fields, body, problems = item["fields"], item["body"], []
    short = item["name"].split(":")[-1]
    description = str(fields.get("description", ""))
    known = AGENT_KEYS if item["kind"] == "agent" else SKILL_KEYS

    # Unknown keys are ignored WITHOUT an error. The usual cause is the other
    # file type's casing: disableModelInvocation in a skill, disallowed-tools
    # in a subagent. The setting you think you wrote does not exist.
    for key in fields:
        if key not in known:
            problems.append(f"unknown key '{key}' is silently ignored (check the casing)")

    # No description: the model has nothing written for matching requests.
    # No "when": the description says what the skill IS, not WHEN to use it,
    # a common reason a skill never triggers (the docs' first fix for "skill
    # not triggering" is a description with the words users would say).
    # (A skill only a person can start is never matched, so it is exempt.)
    if item["kind"] == "agent" and "name" not in fields:
        # The sub-agents docs: a file with no `name` is treated as
        # documentation kept next to the agents, not as a subagent.
        problems.append("no name: Claude Code treats the file as documentation, not a subagent")
    if not description and item["kind"] == "agent":
        # Both name and description are required for a subagent: with a name
        # but no description, Claude Code skips the file (reason in --debug).
        problems.append("no description: Claude Code skips this subagent file")
    elif not description:
        # For a skill, Claude Code then uses the first non-empty line of the
        # body as the description, which rarely says when to use the skill.
        problems.append("no description: the body's first line stands in, and rarely says when")
    elif (not any(cue in description.lower() for cue in WHEN_CUES)
          and fields.get("disable-model-invocation") is not True):
        problems.append("description says what, not when (add 'Use when ...')")
    listed = description + " " + str(fields.get("when_to_use", ""))
    if len(listed) > LISTING_CAP:
        problems.append(f"description + when_to_use over {LISTING_CAP} chars: the end is cut off")

    if item["kind"] == "agent":
        # A subagent with no `tools` line inherits every tool available to
        # subagents (built-in tools such as Edit, Write and Bash, plus MCP
        # tools): a log reader that can also edit and push.
        if "tools" not in fields:
            problems.append("no tools line: inherits all available tools (grant by role instead)")
        if ":" in short or short.startswith("-") or len(short) > 256:
            problems.append("subagent name may not contain ':', start with '-' or pass 256 characters")
        model = str(fields.get("model", "inherit"))
        if model not in ("sonnet", "opus", "haiku", "fable", "inherit") and not model.startswith("claude-"):
            problems.append(f"model '{model}' is not an alias, a full model id or inherit")
        return problems

    # Skills and commands from here on.
    # Side effects must be started by a person. A deploy, a send or a delete
    # that Claude may start on its own judgement is an accident waiting.
    risky = re.search(r"deploy|publish|send|delete|refund|post ", (short + " " + body).lower())
    if risky and fields.get("disable-model-invocation") is not True:
        problems.append("side effects but Claude may start it: set disable-model-invocation: true")
    if item["kind"] == "skill":
        # The portable name rule (what the API upload enforces): lower case,
        # digits and hyphens, at most 64 characters. Claude Code itself is more
        # lenient, but a portable name never surprises anyone.
        if not re.fullmatch(r"[a-z0-9-]+", short) or len(short) > 64:
            problems.append(f"name '{short}' is not lowercase-hyphen (max 64)")
        # Keep SKILL.md under 500 lines; detail belongs in supporting files.
        if item["lines"] >= 500:
            problems.append(f"SKILL.md has {item['lines']} lines (keep it under 500)")
        # A reference to a supporting file that does not exist fails only when
        # the model follows it, mid-task. Check it now instead. A path may be
        # relative to the skill's folder or to the project root, so try both.
        for ref in sorted(set(re.findall(r"\b((?:references|scripts|assets)/[\w.-]+)", body))):
            if not (item["path"].parent / ref).exists() and not (WORKSPACE / ref).exists():
                problems.append(f"refers to {ref}, which does not exist")
    return problems


def upload_blockers(item):
    """Keys and names the Claude API / claude.ai would reject on upload."""
    fields, short = item["fields"], item["name"].split(":")[-1]
    blockers = [f"key '{k}'" for k in fields if k not in UPLOAD_KEYS]
    if "anthropic" in short or "claude" in short:
        blockers.append("reserved word in name")
    if len(str(fields.get("description", ""))) > 1024:
        blockers.append("description over 1,024 chars")
    if re.search(r"<[^>]+>", short + " " + str(fields.get("description", ""))):
        blockers.append("XML tag in name or description")
    return blockers


# --------------------------------------------------------------------------- #
# Progressive disclosure and argument substitution
# --------------------------------------------------------------------------- #

def build_listing(items):
    """The always-in-context part: one line per model-invocable skill.

    This is a sketch of the idea, not Claude Code's exact text. What matters is
    WHAT goes in: name + description (+ when_to_use), capped per entry, and
    nothing at all for a skill with disable-model-invocation: true."""
    lines = []
    for item in items:
        if item["kind"] == "agent" or item["location"] != "project":
            continue                      # plugin skills list only when the plugin is enabled
        if item["fields"].get("disable-model-invocation") is True:
            continue
        text = (str(item["fields"].get("description", "")) + " "
                + str(item["fields"].get("when_to_use", ""))).strip()
        lines.append(f"- {item['name']}: {text[:LISTING_CAP]}")
    return "\n".join(lines)


def render(body, typed, skill_dir, named=()):
    """What the model receives when you type `/<name> <typed>`.

        $ARGUMENTS      everything you typed, as typed
        $ARGUMENTS[N]   argument N, counting from 0 (shell-style quoting:
        $N              "/x 'two words' b" gives $0 = two words, $1 = b)
        $name           a named argument declared in `arguments:` (by position)
        ${CLAUDE_SKILL_DIR}   the folder that holds SKILL.md
        ${CLAUDE_SESSION_ID}  the current session id

    An indexed placeholder with no matching argument stays literal; a named one
    becomes empty (and still counts as having received input). If NO
    placeholder received your input, Claude Code appends
    "ARGUMENTS: <your input>" so it is never lost. A backslash escapes a
    placeholder: \\$1.00 stays "$1.00". Text you type is inserted literally,
    never expanded a second time, which is why this is ONE pass over the body.
    (A line like !`git status` would also be run before sending and replaced
    by its output; this sketch leaves such lines alone because it never runs
    commands.) The docs list a few more variables, such as
    ${CLAUDE_PROJECT_DIR} and ${CLAUDE_EFFORT}; this sketch skips them."""
    try:
        args = shlex.split(typed)
    except ValueError:                       # an unbalanced quote: fall back to spaces
        args = typed.split()
    named = list(named)
    received = []

    # One pattern for every placeholder: an optional escaping backslash, then
    # $ARGUMENTS[N], $ARGUMENTS, $N or $<declared name>.
    pattern = r"(?:(?<!\\)(\\))?\$(?:ARGUMENTS\[(\d+)\]|(ARGUMENTS)|(\d+)"
    if named:
        pattern += r"|(" + "|".join(re.escape(n) for n in sorted(named, key=len, reverse=True)) + r")\b"
    pattern += ")"

    def substitute(match):
        escape, index_a, everything, index_b = match.group(1, 2, 3, 4)
        if escape:                              # \$1 -> a literal $1
            return match.group(0)[1:]
        if everything:
            received.append("all")
            return typed
        if index_a or index_b:
            n = int(index_a or index_b)
            if n < len(args):
                received.append(n)
                return args[n]
            return match.group(0)               # no such argument: stays as written
        name = match.group(5)
        received.append(name)
        position = named.index(name)
        return args[position] if position < len(args) else ""

    text = re.sub(pattern, substitute, body)
    # ${CLAUDE_*} variables are replaced after the arguments are inserted.
    text = text.replace("${CLAUDE_SKILL_DIR}", str(skill_dir))
    text = text.replace("${CLAUDE_SESSION_ID}", "<session-id>")
    if typed and not received:
        text += f"\n\nARGUMENTS: {typed}"
    return text


# --------------------------------------------------------------------------- #
# Stand-ins for Claude Code's Read / Grep / Glob tools (read-only, workspace only)
# --------------------------------------------------------------------------- #
# The subagent in step 6 needs tools. These three functions imitate the
# built-in tools of the same names closely enough for the demonstration. They
# are NOT Claude Code's implementations. They refuse paths outside the
# workspace and skip .env files and secrets/ (the workspace's deny rules).

TOOL_SCHEMAS = {
    "Read": {"name": "Read", "description": "Read lines of a text file in the repository.",
             "input_schema": {"type": "object", "properties": {
                 "file_path": {"type": "string", "description": "Path relative to the repository root."},
                 "offset": {"type": "integer", "description": "First line to read, counting from 1."},
                 "limit": {"type": "integer", "description": "How many lines (at most 100)."}},
                 "required": ["file_path"]}},
    "Grep": {"name": "Grep", "description": "Search files for a regular expression (case-insensitive). "
                                            "Returns path:line:text for each match.",
             "input_schema": {"type": "object", "properties": {
                 "pattern": {"type": "string", "description": "Regular expression to look for."},
                 "path": {"type": "string", "description": "File or folder to search; default the whole repository."}},
                 "required": ["pattern"]}},
    "Glob": {"name": "Glob", "description": "List repository files matching a glob pattern such as logs/*.log.",
             "input_schema": {"type": "object", "properties": {
                 "pattern": {"type": "string", "description": "Glob pattern."}},
                 "required": ["pattern"]}},
}


def inside_workspace(relative):
    path = (WORKSPACE / str(relative or ".")).resolve()
    if path != WORKSPACE.resolve() and WORKSPACE.resolve() not in path.parents:
        raise ValueError(f"{relative} is outside the repository")
    if path.name.startswith(".env") or "secrets" in path.parts:
        raise ValueError(f"{relative} is off limits")
    return path


def run_tool(name, tool_input):
    """Run one tool call. Returns (text, is_error). Never raises: a bad call
    from the model becomes an error result the model can read and correct."""
    try:
        if name == "Read":
            path = inside_workspace(tool_input.get("file_path"))
            lines = path.read_text(encoding="utf-8").splitlines()
            start = max(1, int(tool_input.get("offset") or 1))
            count = min(100, max(1, int(tool_input.get("limit") or 40)))
            chunk = lines[start - 1:start - 1 + count]
            return "\n".join(f"{start + i}: {line}" for i, line in enumerate(chunk)) or "(no lines)", False
        if name == "Grep":
            pattern = re.compile(str(tool_input.get("pattern", "")), re.IGNORECASE)
            root = inside_workspace(tool_input.get("path"))
            files = [root] if root.is_file() else sorted(
                p for p in root.rglob("*") if p.is_file() and p.suffix in (".log", ".md", ".py", ".json"))
            hits = []
            for file in files:
                rel = file.relative_to(WORKSPACE).as_posix()
                if rel.startswith(".env") or "secrets" in file.parts:
                    continue
                for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
                    if pattern.search(line):
                        hits.append(f"{rel}:{number}:{line}")
            if not hits:
                return "No matches.", False
            # Cap the result at 30 lines so one broad search cannot flood the
            # subagent's context; say how many were left out.
            text = "\n".join(hits[:30])
            if len(hits) > 30:
                text += f"\n({len(hits) - 30} more)"
            return text, False
        if name == "Glob":
            found = sorted(p.relative_to(WORKSPACE).as_posix()
                           for p in WORKSPACE.glob(str(tool_input.get("pattern", ""))) if p.is_file())
            return "\n".join(found[:50]) or "No files matched.", False
        return f"Error: no tool named {name}.", True
    except FileNotFoundError:
        return "Error: no such file. Use Glob to find the right path.", True
    except (ValueError, OSError, re.error, TypeError) as error:
        return f"Error: {error}", True


# --------------------------------------------------------------------------- #
# Steps 9 to 11: a subagent's skills, a fresh verifier, an isolated checkout
# --------------------------------------------------------------------------- #
# SOURCES: code.claude.com/docs/en/ sub-agents, worktrees, skills, best-practices.

def skill_access(fields, skills):
    """(preloaded names, {name: why it is skipped}, can it look skills up itself?)"""
    preloaded, skipped = [], {}
    for name in split_tools(fields.get("skills")):
        if name not in skills:
            skipped[name] = "no such skill"
        elif skills[name]["fields"].get("disable-model-invocation") is True:
            skipped[name] = "only a person may start it"
        else:
            preloaded.append(name)
    tools = {tool.split("(")[0] for tool in split_tools(fields.get("tools"))}
    denied = {tool.split("(")[0] for tool in split_tools(fields.get("disallowedTools"))}
    return preloaded, skipped, (not tools or "Skill" in tools) and "Skill" not in denied


def lint_skill_needs(fields, body, skills):
    """The rule: every skill the subagent's text relies on must be able to reach it."""
    preloaded, skipped, can_look_up = skill_access(fields, skills)
    problems = [f"skills: {name} is not preloaded ({why})" for name, why in skipped.items()]
    for name, skill in skills.items():
        if name in preloaded or name in skipped or not re.search(rf"\b{re.escape(name)}\b", body):
            continue
        # The Skill tool does not help with a skill the model may not start.
        if skill["fields"].get("disable-model-invocation") is True:
            problems.append(f"relies on {name}, which only a person may start")
        elif not can_look_up:
            problems.append(f"relies on {name}, but no Skill tool and no skills: line")
    return problems


# A small change to check. SPEC is what the workshop asked for; FEE_CODE is what
# the author wrote. Step 10 gives this same text to the model AND runs it.
SPEC = ("Storage fee for a repaired bike nobody collects. days = full days since the ready date. "
        "The first 7 days are free. From day 8 on, charge 250 cents for each day after day 7. "
        "The fee never exceeds 5000 cents.")
FEE_CODE = """def storage_fee_cents(days):
    if days < 7:
        return 0
    return min((days - 6) * 250, 5000)"""


def checkout_seen(isolation, base_ref="fresh"):
    """Which version of the repository a subagent reads, following the worktrees page.
    (Without a remote to branch from, "fresh" falls back to the last local commit too.)"""
    if isolation != "worktree":
        return "working tree"
    return "remote default branch" if base_ref == "fresh" else "last local commit"


# --------------------------------------------------------------------------- #
# The lesson
# --------------------------------------------------------------------------- #

def main() -> None:
    show.title("Lesson 6.6: Authoring skills, slash commands and subagents")
    show.value("back end", current_provider())
    items = load_all()
    by_name = {item["name"]: item for item in items}

    # ------------------------------------------------------------------ 1 --
    show.step("1. What is on disk: skills, a command and subagents")
    # SKILL ANATOMY. A skill is a FOLDER: .claude/skills/<name>/SKILL.md, plus
    # optional supporting files the body points to:
    #     references/   documents the model READS when a step needs them
    #     scripts/      programs the model RUNS; only their output enters context
    #     assets/       templates and other files used in the output
    # WHERE SKILLS LIVE: personal ~/.claude/skills/, project .claude/skills/,
    # a plugin's skills/ folder (named plugin:skill), and enterprise-managed.
    # A COMMAND in .claude/commands/<name>.md is the older single-file form of
    # the same thing: it still works, but cannot carry supporting files.
    # A SUBAGENT is one file, .claude/agents/<name>.md (or ~/.claude/agents/):
    # frontmatter, then a body that becomes the subagent's SYSTEM PROMPT.
    rows = []
    for item in items:
        tools = " ".join(split_tools(item["fields"].get("allowed-tools") or item["fields"].get("tools")))
        tools = (tools[:30] + "...") if len(tools) > 33 else tools
        rows.append([item["kind"], item["name"], item["location"], who_can_start(item),
                     tools or "(not set)", item["fields"].get("model", "-")])
    show.table(rows, ["kind", "name", "where", "who can start it", "tools line", "model"])
    release = by_name["release-notes"]
    show.say("""The release-notes skill, verbatim. Everything above the second '---' is
        frontmatter; the body below it is what the model reads when the skill runs.""")
    for line in release["path"].read_text(encoding="utf-8").splitlines()[:10]:
        print("    " + line)
    print("    ... (the rest of the steps)")
    # `allowed-tools` PRE-APPROVES the listed tools while the skill is active
    # (no permission prompt for `git log ...` or Read). It does NOT restrict:
    # Claude may still call other tools under the normal permission rules.
    # To take tools AWAY while a skill runs, use `disallowed-tools`.
    show.note("allowed-tools = no prompt for these while the skill is active. It is not a whitelist; "
              "disallowed-tools removes tools.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Lint the files like code")
    # Every rule in lint() is a mistake that fails silently in real use: the
    # skill never triggers, a setting is ignored, a referenced file is missing
    # only when the model reaches that step. Two deliberately broken files in
    # this lesson's data folder show what the checks catch.
    broken = [make_item("skill", DATA / "06_broken_skill" / "SKILL.md", "project"),
              make_item("agent", DATA / "06_broken_agent.md", "project")]
    rows = []
    for item in items + broken:
        problems = lint(item) or ["ok"]
        for index, problem in enumerate(problems):
            label = item["name"] + (" (lab example)" if item in broken else "")
            rows.append([label if index == 0 else "", problem])
    show.table(rows, ["file", "finding"])
    # The triage finding is real. A command is mostly typed by a person, but
    # the docs say Claude can also invoke command files on its own, so its
    # description is used for matching too unless disable-model-invocation is set.
    show.note("triage: commands can be started by Claude too, so a description without 'when' "
              "matters there as well.")
    # UPLOAD CHECK. The same SKILL.md can be uploaded to the Claude API or
    # claude.ai, but there only name, description, license, compatibility,
    # metadata and allowed-tools are accepted; the name must be lowercase,
    # digits and hyphens (max 64, no "anthropic" or "claude") and the
    # description at most 1,024 characters. Claude Code extras fail the upload.
    show.table([[i["name"], ", ".join(upload_blockers(i)) or "uploads as is"]
                for i in items if i["kind"] == "skill" and i["location"] == "project"],
               ["skill", "upload to the API / claude.ai"])

    # ------------------------------------------------------------------ 3 --
    show.step("3. Progressive disclosure: what is paid for, and when")
    # Three levels, three moments:
    #   1. the LISTING (name + description) is in context from session start,
    #      on every request, for every model-invocable skill;
    #   2. the BODY enters the conversation when the skill is invoked, as one
    #      message that stays there on later turns (Claude Code does not
    #      re-read the file later, so write standing instructions). When a
    #      long session is auto-compacted (summarised to free space), Claude
    #      Code re-attaches only the first 5,000 tokens of each recent skill,
    #      within a shared budget, and older skills can drop out: put the most
    #      important lines first;
    #   3. SUPPORTING FILES cost nothing until the model reads one; a script
    #      costs only its output.
    # So the description is the only always-paid cost, which is why it must be
    # short and precise. Counts below are rough estimates (4 characters/token).
    listing = build_listing(items)
    rows = []
    for item in items:
        if item["kind"] == "agent" or item["location"] != "project":
            continue
        listed = f"- {item['name']}:" in listing
        files = [p for p in item["path"].parent.rglob("*") if p.is_file() and p.name != "SKILL.md"] \
            if item["kind"] == "skill" else []
        rows.append([item["name"], estimate_tokens(item["name"] + str(item["fields"].get("description")))
                     if listed else "0 (not listed)", estimate_tokens(item["body"]),
                     sum(estimate_tokens(p.read_text(encoding="utf-8")) for p in files)])
    show.table(rows, ["skill or command", "listing (always)", "body (on use)", "files (on demand)"])
    show.say("The listing a model would see (a sketch of the content, not Claude Code's exact text):")
    print("    " + listing.replace("\n", "\n    "))
    show.note("deploy-staging is absent: disable-model-invocation: true removes it from the listing, "
              "so Claude cannot start it on its own. It runs when a person types /deploy-staging.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Does the description trigger? A routing test")
    # When Claude decides to use a skill, all it knows about the skill is its
    # listing entry. We imitate that decision: send the listing and a request,
    # ask for one skill name or "none". The output_schema with an `enum`
    # forces a valid name on every back end, so we test the CHOICE, not the
    # spelling. Small local models pick less reliably than Claude; treat a
    # local result as indicative and run it a few times.
    def route(listing_text, request, scripted):
        names = re.findall(r"^- ([\w:-]+):", listing_text, flags=re.MULTILINE)
        schema = {"type": "object", "properties": {"skill": {"type": "string", "enum": names + ["none"]}},
                  "required": ["skill"], "additionalProperties": False}
        reply = chat([{"role": "user", "content": f"Request: {request}"}],
                     system="You decide which skill, if any, should handle a request. Available skills:\n"
                            + listing_text + "\nAnswer with the one skill whose description fits the "
                            "request, or none if no description fits.",
                     output_schema=schema, max_tokens=60, temperature=0,
                     offline=json.dumps({"skill": scripted}))
        # temperature=0 makes the local model as repeatable as it can be. The
        # lab does not send it to Claude: current Claude models reject sampling
        # parameters. offline= is the scripted answer used with --offline.
        # Even with a schema, a small model can return something unreadable,
        # so a bad reply is reported instead of crashing the lesson.
        try:
            choice = json.loads(reply.text).get("skill", "?")
        except (ValueError, AttributeError):
            choice = f"(unreadable reply: {reply.text[:60]!r})"
        return choice

    expected = [("draft the changelog for v2.3", "release-notes"),
                ("what is the capital of Peru?", "none"),
                ("deploy my branch to staging", "none")]
    results = [[request, want, route(listing, request, want)] for request, want in expected]
    show.table([row + ["yes" if row[1] == row[2] else "NO"] for row in results],
               ["request", "expected", "model chose", "match"])
    if any(row[1] != row[2] for row in results):
        show.note("A NO means this model, seeing only the listing, chose differently. Reword the "
                  "description or run again: one run is indicative, not a measurement.")
    show.say("""The staging request should get 'none': the deploy skill is not in the
        listing, so the model cannot choose it. That is the point of the flag.""")

    # Now break the description. "Helps with releases." says what the skill is
    # about but not WHEN to use it or what it produces, and a competing skill
    # with a precise description now sits next to it.
    vague = listing.replace(str(release["fields"]["description"]), "Helps with releases.")
    vague += ("\n- release-checklist: Run the pre-release checklist (tests, version bump, tag). "
              "Use when the user is preparing, cutting or tagging a release.")
    choice = route(vague, "draft the changelog for v2.3", "release-checklist")
    show.value("vague description", "release-notes: Helps with releases.")
    show.value("model chose", choice)
    if choice == "release-notes":
        show.note("This time the model still found release-notes. Vague wording makes routing a coin "
                  "flip, not always wrong: run again, or compare with --offline.")
    elif choice == "release-checklist":
        show.note("The precise competitor won. Name the trigger ('changelog', 'release notes'), the "
                  "output and the materials, and put the key use case first.")
    else:
        show.note(f"The model picked {choice}: with no description naming the request, the choice is "
                  "close to arbitrary.")
    # Once a skill is chosen, its body is loaded. That is the level-2 cost.
    show.value("body loaded on use", f"~{estimate_tokens(release['body'])} tokens (release-notes)")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Slash commands, arguments and name clashes")
    # A slash command is a USER-invoked skill: /triage BILL-482 high. Here is
    # the older single-file command, rendered the way Claude Code would fill
    # in $0, $1 and $ARGUMENTS before the model sees it.
    triage = by_name["triage"]
    prompt = render(triage["body"], "BILL-482 high", triage["path"].parent)
    show.say("/triage BILL-482 high  ->  the first lines the model receives:")
    print("    " + "\n    ".join(prompt.splitlines()[:5]))
    # The same command as a SKILL: move it to .claude/skills/triage/SKILL.md.
    # Same frontmatter (a command cannot set `name` or `paths`; a skill can),
    # and now it may carry references/ and scripts/ next to it.
    # (The folder is shown relative to the lab root to keep the line short;
    # Claude Code substitutes the full path.)
    skill_dir = (CLAUDE_DIR / "skills" / "triage").relative_to(ROOT).as_posix()
    show.say(f"Same text as a skill in {skill_dir}/SKILL.md; "
             "${CLAUDE_SKILL_DIR} becomes that folder, so a bundled script is found from any working "
             "directory:")
    print("    " + render('python "${CLAUDE_SKILL_DIR}/scripts/x.py" $0', "BILL-482 high", skill_dir))
    # No placeholder at all? The input is appended, never dropped.
    print("    " + render("Summarise the ticket.", "BILL-482", skill_dir).replace("\n\n", "  |  "))

    # NAME CLASHES. Skills: enterprise beats personal beats project, and any
    # skill beats a same-named command. Plugin skills cannot clash: they are
    # always plugin:name. Careful, SUBAGENTS rank the other way round for
    # personal vs project: managed, --agents flag, project, user, plugin.
    show.table([
        ["/triage", "project command + new project skill 'triage'", "the skill"],
        ["/release-notes", "project skill + ~/.claude/skills/release-notes", "the personal one"],
        ["/team-guardrails:release-notes", "plugin skill", "the plugin's (its own name)"],
        ["@agent-log-investigator", "project agent + ~/.claude/agents/ copy", "the project one"],
    ], ["you type", "files that exist", "what runs"])
    # Skills can also be governed with permission rules: Skill(deploy-staging)
    # matches the exact name, Skill(deploy-staging *) the name with any
    # arguments (the docs call it a prefix match), and a bare Skill deny rule
    # disables all skills. Agent(name) in a deny rule blocks one subagent (the
    # Agent tool was renamed from Task in Claude Code 2.1.63; Task(...) still
    # works as an alias).
    show.data({"permissions": {"deny": ["Skill(deploy-staging *)", "Agent(code-reviewer)"],
                               "allow": ["Skill(release-notes)"]}},
              "Example permission rules (settings.json shape)")

    # ------------------------------------------------------------------ 6 --
    show.step("6. A subagent: clean context in, five lines out")
    # The main conversation needs ONE fact from a 400-line log. Option A reads
    # the log right there: every line stays in the main context for the rest
    # of the session. Option B delegates to log-investigator.
    agent = by_name["log-investigator"]
    log_text = (WORKSPACE / "logs" / "app.log").read_text(encoding="utf-8")
    question = "Why did the supplier sync fail this morning? I only need the first timeout."
    main_tokens = estimate_tokens(question)
    show.value("A: log read in main", f"~{main_tokens + estimate_tokens(log_text)} tokens in the main context")

    # WHAT A SUBAGENT RECEIVES: its own system prompt (the file's body, plus
    # environment details such as the working directory), the delegation
    # message, the CLAUDE.md files (some built-in agents such as Explore and
    # Plan skip them; omitClaudeMd: true keeps only managed policy files), a git
    # status snapshot (Explore and Plan skip it too), and the full text of any
    # skills listed in its `skills:` line. It does NOT receive the main
    # conversation. So the delegation message must carry everything: which
    # file, what to find, what form the answer takes.
    delegation = ("In logs/app.log, find the FIRST supplier-sync timeout, how often it repeats and the "
                  "line just before it. Reply in your five-line format.")
    # LEAST PRIVILEGE: only the tools named in its frontmatter are passed in.
    # A log reader needs Read, Grep and Glob; it has no reason to edit files.
    # (On macOS, Linux and WSL the main conversation may have no separate
    # Grep and Glob tools and search through Bash instead; the sub-agents docs
    # say a subagent can still receive Glob and Grep there.)
    allowed = split_tools(agent["fields"].get("tools"))
    sub_tools = [TOOL_SCHEMAS[name] for name in allowed if name in TOOL_SCHEMAS]
    show.value("subagent system prompt", f"body of {agent['path'].name} (~{estimate_tokens(agent['body'])} tokens)")
    show.value("subagent tools", [t["name"] for t in sub_tools])
    show.value("subagent model", f"{agent['fields'].get('model')} (in Claude Code; here the lab back end)")
    show.value("delegation message", delegation)

    # The offline back end replays this Script, one entry per model call: a
    # Grep request, then a Read request, then the final five-line answer. On
    # a real model these entries are ignored and the model decides.
    script = Script([
        tool_call("Grep", pattern="timeout", path="logs/app.log"),
        tool_call("Read", file_path="logs/app.log", offset=135, limit=3),
        "- Failure: supplier-sync calls to suppliers.example.com time out after 30000ms\n"
        "- First seen: 2026-03-02T08:51:00Z, line 137\n"
        "- Count: 10 times\n"
        "- Just before: \"2026-03-02T08:50:56Z WARN  supplier-sync connection pool at 9 of 10\"\n"
        "- Confidence: high, the lines are quoted from the log",
    ])
    # THE SUBAGENT'S LOOP. Each turn: send the conversation so far. If the
    # model asks for tools (stop_reason "tool_use"), run each call and send
    # the output back as a tool_result block that names the request's id, so
    # the model knows which answer belongs to which call. A failed call is
    # sent back with is_error so the model can correct itself. The loop ends
    # when the model answers in plain text. Note the conversation starts with
    # the delegation message alone: nothing from the main session is in it.
    sub_messages = [{"role": "user", "content": delegation}]
    reply = None
    # COST GATE (claude back end only). Every turn re-sends the growing
    # conversation, tool results included. Usually that is a few cents, but a
    # model that reads the log in several 100-line chunks per turn can push four
    # turns to about 0.30 USD. Declined (or nobody at the keyboard): the scripted
    # replies play the subagent, exactly as with --offline.
    sub_provider = None
    if current_provider() == "claude" and not show.confirm(
            "Run the log-investigator subagent on Claude: up to 4 requests sending parts of "
            "logs/app.log, usually a few cents, at most about 0.30 USD - send it?"):
        sub_provider = "offline"
        show.note("Not sent: the scripted subagent replies (the --offline ones) are used instead.")
    for turn in range(1, 5):             # like maxTurns: a hard cap on the subagent's loop
        reply = chat(sub_messages, system=agent["body"], tools=sub_tools, max_tokens=400,
                     temperature=0, offline=script, provider=sub_provider)
        show.reply(reply, label=f"subagent turn {turn}")
        sub_messages.append(reply.as_message())
        if reply.stop_reason != "tool_use" or not reply.tool_uses:
            break
        results = []
        for use in reply.tool_uses:
            text, is_error = run_tool(use["name"], use.get("input") or {})
            block = {"type": "tool_result", "tool_use_id": use["id"], "content": text}
            if is_error:
                block["is_error"] = True
            results.append(block)
            lines = text.splitlines()
            print(f"    [tool_result{' ERROR' if is_error else ''}] {len(lines)} line(s), first ones:")
            for line in lines[:3]:
                print("      " + line[:100])
        sub_messages.append({"role": "user", "content": results})

    summary = reply.text.strip() if reply else ""
    if not summary or reply.stop_reason == "tool_use":
        summary = summary or "(the subagent ran out of turns without a final answer)"
        show.note("The subagent did not finish within its turn cap. In Claude Code, maxTurns stops it the same "
                  "way and returns its output marked as partial.")
    tools_used = [block["name"] for message in sub_messages if message["role"] == "assistant"
                  for block in message["content"] if block.get("type") == "tool_use"]
    if not tools_used:
        show.note("The model answered without using a tool this time, so its summary is not grounded in "
                  "the log. Run again, or compare with --offline.")
    # Only the final answer crosses back. In Claude Code the delegation is a
    # call to the Agent tool and this text comes back as that call's result.
    # The last reply's usage is the size of the subagent's whole context at the
    # end (system prompt, tools, hand-off, tool results, answer). All of it is
    # thrown away when the subagent finishes.
    sub_tokens = (reply.usage.get("input_tokens", 0) + reply.usage.get("output_tokens", 0)) if reply else 0
    show.value("subagent context used", f"{sub_tokens} tokens at the end (discarded when it finishes)")
    show.value("B: main context now", f"~{main_tokens + estimate_tokens(delegation) + estimate_tokens(summary)}"
                                      " tokens (question + hand-off + summary)")
    # You only see the summary, so check it. Here the truth is cheap to compute
    # from the log; in real use, spot-check a subagent's claims the same way.
    # \b...\b matches the number as a whole word, so "137" does not count as
    # found inside "1370".
    hits = [n for n, line in enumerate(log_text.splitlines(), 1) if "timeout" in line.lower()]
    count_line = next((line for line in summary.splitlines() if "count" in line.lower()), "")
    first_ok = re.search(rf"\b{hits[0]}\b", summary) is not None
    count_ok = re.search(rf"\b{len(hits)}\b", count_line) is not None
    show.value("first timeout correct", f"yes (line {hits[0]})" if first_ok
               else f"no - the log says line {hits[0]}")
    show.value("count correct", f"yes ({len(hits)})" if count_ok
               else f"no - the log has {len(hits)}; the summary says: {count_line.strip() or '(no count line)'}")
    if not (first_ok and count_ok):
        show.note("The main conversation would have taken this summary at face value: it never sees "
                  "the log. Ask for quoted evidence in the format, and check what matters.")

    # Least privilege across all subagents: a reviewer that can Edit or Write
    # is no longer a second opinion. A missing tools line means every tool
    # available to subagents, Edit and Write included. Bash (or PowerShell)
    # can change files too, through shell commands, so a reviewer that runs
    # the tests with Bash still needs permission rules or hooks around it.
    rows = []
    for item in items + broken:
        if item["kind"] != "agent":
            continue
        tools = split_tools(item["fields"].get("tools"))
        names = {tool.split("(")[0] for tool in tools}     # "Bash(git log *)" -> "Bash"
        if not tools or names & {"Edit", "Write", "NotebookEdit"}:     # no list = all tools
            can_write = "yes"
        elif names & {"Bash", "PowerShell"}:
            can_write = "yes, through shell commands"
        else:
            can_write = "no"
        rows.append([item["name"], ", ".join(tools) or "all available (no tools line)", can_write])
    show.table(rows, ["subagent", "tools", "can change files?"])

    # ------------------------------------------------------------------ 7 --
    show.step("7. Skill or subagent? And context: fork, which is both")
    # A SKILL is a procedure loaded INTO the current conversation: it sees the
    # history, and its steps and their output stay in the main context.
    # A SUBAGENT is an isolated worker: fresh context, own tools and model, and
    # only its result comes back. The sub-agents docs suggest a subagent when
    # the work produces verbose output you do not need in the main context,
    # needs its own tool restrictions, or is self-contained and can return a
    # summary; and the main conversation when the task needs back-and-forth,
    # when several phases share a lot of context, or for a quick targeted
    # change. `context: fork` in a skill runs the skill's content as the
    # prompt of a NEW subagent (type from `agent:`, general-purpose if unset).
    # It does not see the conversation history. The name misleads: this is not a
    # FORK of the conversation, the subagent type of lesson 5.3 that starts with
    # a copy of everything said so far. The docs say it runs in the
    # background by default; `background: false` waits for its result. The
    # opposite direction, a subagent that USES a skill, is step 9.
    show.table([
        ["skill", "main conversation", "yes", "everything it does", "procedure you repeat"],
        ["subagent", "own fresh context", "no", "its final answer", "noisy digging, review"],
        ["skill + context: fork", "a new subagent", "no", "its final answer", "a repeatable noisy job"],
    ], ["mechanism", "runs in", "sees history?", "what stays in main", "good for"])
    print("    ---\n    name: log-digest\n    description: Summarise errors in a log file. Use when the user "
          "asks what went wrong in a log.\n    context: fork\n    agent: log-investigator\n    ---\n"
          "    Summarise the errors in $ARGUMENTS.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Skills and subagents outside Claude Code")
    # AGENT SDK. The same files load in your own agent built on the Agent SDK.
    # setting_sources says which filesystem settings load: "user", "project",
    # "local". Left out, the SDK loads all three (lesson 5.4), with one
    # exception: when `skills` is set, as below, only user and project load, so
    # name "local" yourself if you need it. [] loads none. If you
    # set it, include "project" for .claude/skills/ and "user" for
    # ~/.claude/skills/. `skills` says which skills Claude may invoke ("all",
    # a list of names, or [] for none). It is a filter, not a sandbox: the
    # model does not see unlisted skills, but their files stay readable, and
    # a prompt that starts with /<name> still runs a user-invocable skill
    # that the list leaves out. A subagent can also be defined in code with AgentDefinition,
    # whose fields mirror the frontmatter (prompt = the file's body).
    # Constructing these objects runs nothing; lesson 5.4 goes deeper.
    try:
        from claude_agent_sdk import AgentDefinition, ClaudeAgentOptions
    except ImportError:
        show.note("claude-agent-sdk is not installed (pip install claude-agent-sdk); skipping the SDK part.")
    else:
        definition = AgentDefinition(description=agent["fields"]["description"], prompt=agent["body"],
                                     tools=allowed, model=agent["fields"].get("model"),
                                     effort=agent["fields"].get("effort"))
        options = ClaudeAgentOptions(cwd=str(WORKSPACE), setting_sources=["project"],
                                     skills=["release-notes"], agents={"log-investigator": definition})
        show.data({"cwd": "sample_workspace", "setting_sources": options.setting_sources,
                   "skills": options.skills,
                   "agents": {"log-investigator": {"tools": definition.tools, "model": definition.model,
                                                   "effort": definition.effort}}},
                  "ClaudeAgentOptions built from the workspace files (not run)")

    # MESSAGES API. On the API, skills run inside the code execution tool's
    # container: list them in `container.skills` and add the code execution
    # tool. Neither needs a beta header (the older code-execution and skills
    # headers are still accepted). Custom skills are uploaded through
    # /v1/skills; GET /v1/skills lists them. This cannot run on a local model.
    api_messages = [{"role": "user", "content": "Create a one-slide deck titled Spoke & Sprocket."}]
    api_options = {"tools": [{"type": "code_execution_20260521", "name": "code_execution"}],
                   "max_tokens": 4000,
                   "extra": {"claude": {"container": {"skills": [{"type": "anthropic", "skill_id": "pptx",
                                                                  "version": "latest"}]}}}}
    show.data(claude_request(api_messages, **api_options), "Messages API request that enables a skill")
    # max_tokens=4000 on the default model is up to 0.08 USD of output alone,
    # plus the skill and code-execution context it reads, so say so honestly.
    if current_provider() == "claude" and show.confirm(
            "This skills request: 1 request with code execution, up to 4000 output tokens, "
            "roughly 0.10 to 0.25 USD - send it?"):
        result = chat(api_messages, offline="(not used)", **api_options)
        show.reply(result)
        show.note("Files the skill creates come back as file ids; download them with the Files API.")
    else:
        show.note("Not sent. On Claude the reply would describe the work, and each created file "
                  "comes back as a file id you download with the Files API.")

    show.say("""To see the real thing, open sample_workspace in Claude Code and try:
        /skills, /release-notes v2.3, /deploy-staging, /triage BILL-482 high,
        @agent-log-investigator find the first timeout in logs/app.log.
        Subagents are plain files: edit .claude/agents/ directly (in current
        versions /agents only points you there). Skill and agent files are
        watched: edits apply in the running session (if a new skill does not
        appear, /reload-skills rescans).""")

    # ------------------------------------------------------------------ 9 --
    show.step("9. A subagent that depends on a skill")
    # A subagent does not see the skills the main conversation has already used.
    # `skills:` in its frontmatter PRELOADS the full text at startup; the Skill
    # tool lets it LOOK skills UP while it works. The trap is a short `tools:`
    # list without Skill: it switches looking up off while the body still says
    # "follow the api-conventions skill". And `skills:` is not a permission: it
    # decides what is preloaded, not what may be used. A listed skill that is
    # missing is skipped, with a warning in the debug log only.
    skills = {i["name"]: i for i in items if i["kind"] == "skill" and i["location"] == "project"}
    body = "Add the MCP tool you are asked for. Follow the api-conventions skill."
    variants = [
        ("short tools list", {"tools": "Read, Edit"}, body),
        ("+ Skill", {"tools": "Read, Edit, Skill"}, body),
        ("+ skills: line", {"tools": "Read, Edit", "skills": ["api-conventions"]}, body),
        ("preloads a deploy", {"tools": "Read, Bash", "skills": ["deploy-staging"]}, "Deploy the branch."),
        ("looks up a deploy", {"tools": "Read, Bash, Skill"}, "Follow the deploy-staging skill."),
    ] + [(i["name"], i["fields"], i["body"]) for i in items if i["kind"] == "agent"]
    show.say("""The first three subagents below carry the same text, "Follow the api-conventions
        skill", and differ only in their tools: and skills: lines.""")
    rows = []
    for label, fields, text in variants:
        preloaded, _, can_look_up = skill_access(fields, skills)
        rows.append([label, sum(estimate_tokens(skills[name]["body"]) for name in preloaded),
                     "yes" if can_look_up else "no",
                     "; ".join(lint_skill_needs(fields, text, skills)) or "ok"])
    show.table(rows, ["subagent", "preloaded tokens", "can look up?", "finding"])
    # A preloaded skill is paid for at every start of the subagent, used or not.
    show.note("Preload what every run needs, allow Skill for what some runs need. Built-in subagents such "
              "as Explore and Plan preload no skills: put the rule in the hand-off message.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. A verifier that has not seen the author's reasoning")
    # The second reason for a clean context, besides saving tokens. Whoever wrote
    # a change also holds the assumption behind its bug, and tests written from
    # that assumption pass. Here the author counted the ready date as day 1. The
    # same check is asked for twice: at the end of the author's conversation, and
    # in a fresh one that gets only the specification and the code. Neither
    # verdict is trusted: each reviewer must name test cases, and we RUN them.
    verifier = ("You check code you did not write against its specification. Work out each expected value "
                "from the specification, not from the code. Test the values around each limit. Report only "
                "gaps that affect correctness; skip style.")
    schema = {"type": "object", "additionalProperties": False, "required": ["cases", "verdict"], "properties": {
        "cases": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["days", "expected_cents"],
            "properties": {"days": {"type": "integer"}, "expected_cents": {"type": "integer"}}}},
        "verdict": {"type": "string", "enum": ["pass", "fail"]}}}
    task = f"Specification: {SPEC}\n\nCode:\n{FEE_CODE}\n\nGive three test cases, then your verdict."
    authoring = [{"role": "user", "content": f"Write storage_fee_cents(days). {SPEC}"},
                 {"role": "assistant", "content": "I count the ready date as day 1, so the free week is over once 7 "
                  f"full days have passed and charging starts at days=7.\n\n{FEE_CODE}\n\nChecked: 3 days give 0, "
                  "10 days give 1000, 40 days give 5000. All correct."}]
    scripted = {"author's context": {"cases": [{"days": 3, "expected_cents": 0}, {"days": 10, "expected_cents": 1000},
                                               {"days": 40, "expected_cents": 5000}], "verdict": "pass"},
                "fresh context": {"cases": [{"days": 7, "expected_cents": 0}, {"days": 8, "expected_cents": 250},
                                            {"days": 40, "expected_cents": 5000}], "verdict": "fail"}}

    def owed(days):                      # the specification, as arithmetic
        return min(max(0, days - 7) * 250, 5000)

    namespace = {}
    exec(FEE_CODE, namespace)            # our own constant above, never model output
    fee = namespace["storage_fee_cents"]
    wrong = [days for days in range(61) if fee(days) != owed(days)]
    show.say("What was asked for: " + SPEC + " What the author wrote:")
    print("    " + FEE_CODE.replace("\n", "\n    "))
    rows, verdicts = [], {}
    for where, history in (("author's context", authoring), ("fresh context", [])):
        reply = chat(history + [{"role": "user", "content": task}], system=verifier, output_schema=schema,
                     max_tokens=1500, temperature=0, offline=json.dumps(scripted[where]))
        try:                             # a small model may answer in another shape
            answer = json.loads(reply.text)
            cases = [(int(c["days"]), int(c["expected_cents"])) for c in answer["cases"]][:6]
            verdicts[where] = str(answer["verdict"])
        except (ValueError, KeyError, TypeError, OverflowError):
            cases, verdicts[where] = [], "(unreadable)"
        if not cases:
            rows.append([where, len(history)] + ["-"] * 5 + [verdicts[where]])
        for index, (days, expected) in enumerate(cases):
            rows.append([where if index == 0 else "", len(history) if index == 0 else "", days, expected, fee(days),
                         "agrees" if fee(days) == expected else "FAILS",
                         "yes" if expected == owed(days) else "NO", verdicts[where] if index == 0 else ""])
    show.table(rows, ["checked in", "earlier turns", "days", "expected", "code gives", "the run",
                      "expectation right?", "verdict"])
    if current_provider() == "offline":
        show.note("The replies are scripted to show the pattern; 'code gives', 'the run' and 'expectation "
                  "right?' are computed. The author's check at 10 days repeats the author's own miscount, so "
                  "code and test agree and both are wrong. The fresh check tests day 7 and the code fails.")
    else:
        fact = (f"The code charges too much on days {wrong[0]} to {wrong[-1]}, so the right verdict is fail."
                if wrong else "The code matches the specification, so the right verdict is pass.")
        show.note(f"{fact} Yours: {verdicts}. Where a row FAILS and its expectation is right, trust the run over "
                  "the verdict. Where the expectation is wrong, the reviewer miscounted, not necessarily the code: "
                  "work that value out from the specification yourself. One try proves nothing, so repeat it and "
                  "count how often each context misses the bug.")
    # KEEPING IT FRESH. The hand-off never carries the author's conclusion: "I
    # count from day 1, please confirm" passes the bug on. Use a normal subagent,
    # not a conversation fork (lesson 5.3), which inherits the whole conversation;
    # a skill with `context: fork` does start fresh (step 7). (In the terminal,
    # /code-review reviews the diff in a fresh subagent.) It is a fresh pair of
    # eyes, not a smarter one, so ask for evidence. Lesson 9.1 handles a worker
    # that is confident and wrong; lesson 16.3 calibrates an AI code reviewer.

    # ----------------------------------------------------------------- 11 --
    show.step("11. Which copy does it read? isolation and background")
    # `background`: your own subagents start in the background already when Claude
    # calls them from the main conversation; `background: true` keeps it so even
    # if Claude asks to wait. The result arrives in a later turn, and fewer
    # built-in tools are available.
    # So several can run at once, in ONE folder, and two writers can overwrite
    # each other (lesson 9.1, step 6). `isolation: worktree` gives a subagent its
    # own checkout; its edits stay there until somebody merges them (lesson 16.1:
    # lanes, merge order, what a worktree does not isolate). The trap is where
    # that copy starts: by default it is NOT your current work.
    show.say("""`background: true` keeps a subagent running beside the main conversation even when
        Claude asks to wait for it. `isolation` decides which copy of the files it reads. Suppose
        the storage fee was committed on a feature branch, not pushed, and edited again today.""")
    versions = {"remote default branch": "no storage fee at all",
                "last local commit": "the fee, without today's edit",
                "working tree": "the fee with today's edit (not committed)"}
    rows = []
    for setting, where in [("(no isolation line)", checkout_seen(None)),
                           ("isolation: worktree", checkout_seen("worktree")),
                           ("... and worktree.baseRef: head", checkout_seen("worktree", "head"))]:
        rows.append([setting, where, versions[where], "yes" if where == "working tree" else "NO"])
    show.table(rows, ["setting", "starts from", "storage fee code it finds", "can check today's edit?"])
    show.note("A read-only verifier of work in progress needs no isolation; with it, the check would run on "
              "a version without today's edit. Isolate subagents that WRITE at the same time, and commit first "
              "(with worktree.baseRef set to head) if they must build on your work. More: lesson 16.1.")

    show.takeaways([
        "A skill is instructions on demand. The description is the trigger and the only cost "
        "paid on every request: say what it does AND when to use it, key use case first.",
        "A slash command today is a user-invoked skill; .claude/commands/ is the older spelling, "
        "and a same-named skill wins.",
        "Two flags decide who may start a skill: disable-model-invocation (only you; for anything "
        "with side effects) and user-invocable: false (only Claude).",
        "allowed-tools pre-approves; it does not restrict. Unknown keys are ignored silently, so "
        "watch the casing: skills use hyphens, subagents use camelCase.",
        "A subagent buys a clean context and a narrow toolset; you pay with a complete hand-off "
        "message and get back only a summary.",
        "Lint these files like code: names, descriptions, tool lists and file references are all checkable.",
        "Check a change in a fresh context that gets the specification and the code, not the author's "
        "reasoning. Make it name test cases, and make sure it can read the skill and the version it needs.",
    ])

    # TRY THIS
    # --------
    # 1. In step 4, change the vague description to "Draft release notes. Use
    #    when the user asks for a changelog." and rerun on your local model a
    #    few times: does release-notes win again?
    # 2. Copy data/06_broken_skill/ to a new folder, point the `broken` list
    #    in step 2 at the copy, and fix it until step 2 prints "ok" for it
    #    (lowercase-hyphen name, add "Use when ...", fix the key casing, and
    #    remove or create the missing references/runbook.md).
    # 3. In step 6, remove "logs/app.log" from the delegation message and run on
    #    the local model: the subagent no longer knows where to look, because it
    #    never saw the main conversation.
    # 4. Delete the `tools:` line from a copy of log-investigator.md (outside
    #    sample_workspace) and add the copy to the `broken` list in step 2:
    #    the lint now says it "inherits all available tools".
    # 5. In step 10, change FEE_CODE to `days <= 7` and `(days - 7)`. Which of the
    #    author's own cases fails now? (The one whose expected value was wrong.)
    #    Offline, the verdicts and the note stay scripted for the old code.


if __name__ == "__main__":
    run_lesson(main)
