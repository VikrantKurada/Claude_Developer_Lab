"""
Lesson 6.2: CLAUDE.md hierarchy, imports and path-scoped rules

WHAT YOU WILL LEARN
-------------------
* The four places Claude Code reads instruction files from (managed policy,
  user, project, local) and the order they arrive in.
* That the files are JOINED, not overridden: a "more specific" file does not
  cancel a broader one.
* Which files load when a session starts and which load later, on demand,
  when Claude touches a file in a subfolder or a file a rule's `paths` matches.
* How `@path` imports work (relative to the importing file, at most four hops)
  and why they do not save any context.
* How `.claude/rules/*.md` files split a long CLAUDE.md by topic, the AGENTS.md
  fallback, auto memory, and the 200-line size target.
* Why all of this is guidance: settings and hooks are what Claude Code enforces.

WHY IT MATTERS
--------------
Instruction files are the cheapest way to make Claude Code behave like a member
of your team. They are also easy to get wrong in ways nobody notices: a rule
that never loads, two files that contradict each other, a 400-line file whose
important line is ignored, or a security rule written as prose and trusted to
hold. Every always-loaded line is sent with every request, so a bloated file
costs money on every turn as well as attention.

HOW TO RUN
----------
    python run.py 6.2                    step 8 asks your local Ollama model
    python run.py 6.2 --offline          scripted replies, no model needed
    python run.py 6.2 --provider claude  step 8 asks Claude (two small calls)

WORDS USED
----------
instruction file   A markdown file Claude Code adds to the conversation so the
                   model sees your conventions (CLAUDE.md, CLAUDE.local.md,
                   .claude/rules/*.md, or AGENTS.md).
working directory  The folder you start Claude Code in.
import             A line `@path/to/file` inside an instruction file: the named
                   file is pulled in as well.
path-scoped rule   A rules file with a `paths:` list of glob patterns; it loads
                   only when Claude works with a matching file.
glob               A file pattern: `*` matches inside one folder name, `**`
                   matches any number of folders, `{ts,tsx}` means "either".

IMPORTANT: this lesson does not run Claude Code. Real discovery happens inside
Claude Code. The small loader below is a TEACHING MODEL of the documented rules
(https://code.claude.com/docs/en/memory), applied to the files in
sample_workspace/. Step 9 shows how to check the real thing.
"""

# --- Standard opening of every lesson ---------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json        # noqa: E402
import os          # noqa: E402
import re          # noqa: E402
import subprocess  # noqa: E402
import tempfile    # noqa: E402

from lab import ROOT, chat, current_provider, estimate_tokens, run_lesson, show  # noqa: E402

WS = ROOT / "sample_workspace"                       # the pretend team repository (read-only)
SIM_USER = WS / "_simulated_user" / ".claude"        # stands in for ~/.claude/
SIM_MANAGED = WS / "_simulated_managed"              # stands in for the managed policy folder
DATA = Path(__file__).resolve().parent / "data"      # this lesson's own files (02_*)
SIZE_TARGET = 200                                    # documented target: under 200 lines per file


def rel(path: Path) -> str:
    """A short display name: the path inside sample_workspace/ (or data/), with / separators."""
    for base in (WS, DATA.parent):
        try:
            return path.relative_to(base).as_posix()
        except ValueError:
            pass
    return path.name


# ============================================================================
# THE TEACHING LOADER: small functions, one documented rule each
# ============================================================================

def strip_html_comments(text: str) -> str:
    # Block-level HTML comments (<!-- ... -->) are removed BEFORE the file
    # reaches the model, so they are free notes for human maintainers. Comments
    # inside fenced code blocks are kept. The sample files use this for their
    # "LEARNER NOTE" comments, which therefore cost no tokens. (The docs state
    # the stripping for CLAUDE.md files. This loader applies it to every
    # instruction file, rules and imported files included; the docs do not
    # spell that out, so check with /context in your version if it matters.)
    parts = re.split(r"(^```.*?^```)", text, flags=re.S | re.M)   # odd items are code fences
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"^[ \t]*<!--.*?-->[ \t]*\n?", "", parts[i], flags=re.S | re.M)
    return "".join(parts)


def expand_imports(path: Path, log: list, depth: int = 0) -> str:
    # An import is `@path` on its own or inside a sentence. Documented rules:
    #   * a relative path resolves against the file that CONTAINS the import,
    #     not against the working directory (absolute and ~/ paths also work);
    #   * imported files may import others, to a maximum depth of four hops;
    #   * text inside `code spans` and fenced code blocks is never an import;
    #   * in a PROJECT file, an import that resolves outside the working
    #     directory is "external": the first time, Claude Code shows a
    #     one-time approval dialog (decline, and those imports stay off).
    #     Imports in your own user-scope files load without the dialog.
    # The docs say imported files are "expanded and loaded into context
    # alongside" the importing file. This loader pastes each one in at its @
    # line, the simplest model of that. Note what this means for cost: the
    # imported text is sent IN FULL. Imports organise a file; they save nothing.
    text = strip_html_comments(path.read_text(encoding="utf-8"))
    out = []
    in_fence = False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        out.append(line)                                      # every line is kept; an import follows its @ line
        if in_fence:
            continue                                          # inside ``` ... ```: never an import
        no_spans = re.sub(r"`[^`]*`", "", line)               # code spans are not imports
        for target in re.findall(r"(?:^|(?<=\s))@([^\s`]+)", no_spans):
            child = (path.parent / target).resolve()          # relative to THIS file
            if depth + 1 > 4:
                log.append((depth + 1, rel(child), "skipped: depth limit is 4 hops"))
            elif not child.is_file():
                log.append((depth + 1, target, "no such file (this loader ignores it)"))
            else:
                log.append((depth + 1, rel(child), "imported"))
                out.append(expand_imports(child, log, depth + 1))
    return "\n".join(out).strip()


def read_rule(path: Path) -> tuple[list | None, str]:
    # A rules file may start with YAML frontmatter between two "---" lines.
    # `paths` is the ONLY field Claude Code reads from it. It accepts a YAML
    # list or a comma-separated string of globs. The frontmatter is removed
    # before the rule reaches the model. If the YAML does not parse, Claude
    # Code ignores the frontmatter and loads the rule at launch, as if it had
    # no `paths` (`claude --debug` shows the parse error). This tiny reader
    # understands only the two forms the sample files use. It also treats a
    # comma inside {a,b} as part of one pattern; the docs do not say how a
    # comma-separated string with braces is split, so a YAML list is the
    # unambiguous choice when a pattern contains braces.
    text = path.read_text(encoding="utf-8")
    match = re.match(r"---\n(.*?)\n---\n", text, flags=re.S)
    if not match:
        return None, strip_html_comments(text).strip()
    header, body = match.group(1).splitlines(), text[match.end():]
    patterns: list[str] = []
    for i, line in enumerate(header):
        if line.startswith("paths:"):
            value = line[len("paths:"):].strip().strip("\"'")
            if value:   # comma-separated string; this reader keeps commas inside {a,b} in the pattern
                patterns = [p.strip() for p in re.split(r",(?![^{]*\})", value)]
            else:       # YAML list on the following lines
                for item in header[i + 1:]:
                    if not item.strip().startswith("- "):
                        break
                    patterns.append(item.strip()[2:].strip().strip("\"'"))
    return (patterns or None), strip_html_comments(body).strip()


def glob_matches(pattern: str, file_rel: str) -> bool:
    # Patterns are relative to the rule's base directory: for a project rule,
    # the folder that contains its .claude/ folder (the workspace root here).
    # From the documented examples: `**/*.ts` and `*.md` match anywhere,
    # `/*.md` only directly in the base folder, `src/**/*` anything under src/.
    # Braces multiply: `*.{ts,tsx}` is two patterns. The code below turns the
    # glob into a regular expression (a text pattern Python's `re` can test):
    # `**/` becomes "any folders or none", `*` becomes "anything but a /".
    brace = re.search(r"\{([^{}]*)\}", pattern)
    if brace:
        return any(glob_matches(pattern[:brace.start()] + option + pattern[brace.end():], file_rel)
                   for option in brace.group(1).split(","))
    if pattern.startswith("/"):
        pattern, regex = pattern[1:], ""
    else:
        regex = "" if "/" in pattern else "(?:.*/)?"           # bare `*.md` = anywhere
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            regex, i = regex + "(?:.*/)?", i + 3
        elif pattern.startswith("**", i):
            regex, i = regex + ".*", i + 2
        else:
            char = pattern[i]
            regex += {"*": "[^/]*", "?": "[^/]"}.get(char, re.escape(char))
            i += 1
    return re.fullmatch(regex, file_rel) is not None


def plain(path: Path) -> str:
    """A file's text as the model would get it: HTML comments removed (no imports followed)."""
    return strip_html_comments(path.read_text(encoding="utf-8")).strip()


def entry(scope: str, path: Path, text: str, note: str = "") -> dict:
    """One loaded file: its scope label, display name, line count on disk and the text sent."""
    return {"scope": scope, "file": rel(path), "lines": len(path.read_text(encoding="utf-8").splitlines()),
            "text": text, "note": note}


def launch_set(*, project_file: Path | None = None, hide_claude_md: bool = False) -> list[dict]:
    # What loads at launch for a session started at the workspace root, in
    # context order (broadest first). Documented anchors for the order:
    #   managed -> user -> project -> local; user rules before project rules;
    #   rules without `paths` load at launch "with the same priority as
    #   .claude/CLAUDE.md"; CLAUDE.local.md comes after CLAUDE.md in a folder.
    # Where two files share a level, this loader picks one order. `/context all`
    # in Claude Code lists the order your version really uses.
    files = [entry("managed policy", SIM_MANAGED / "CLAUDE.md", plain(SIM_MANAGED / "CLAUDE.md")),
             entry("user", SIM_USER / "CLAUDE.md", plain(SIM_USER / "CLAUDE.md"))]
    for rule in sorted((SIM_USER / "rules").rglob("*.md")):
        patterns, body = read_rule(rule)
        if patterns is None:
            files.append(entry("user rule", rule, body))
    if hide_claude_md:
        # AGENTS.md fallback (default setting): read ONLY when no CLAUDE.md,
        # .claude/CLAUDE.md or CLAUDE.local.md exists at or above the working
        # directory. The user and managed CLAUDE.md and .claude/rules/ files do
        # not count for that check, and they keep loading alongside AGENTS.md.
        log: list = []
        files.append(entry("project (AGENTS.md)", WS / "AGENTS.md", expand_imports(WS / "AGENTS.md", log)))
    else:
        project = project_file or WS / "CLAUDE.md"
        log = []
        text = expand_imports(project, log)
        imported = ", ".join(name for depth, name, status in log if status == "imported")
        files.append(entry("project", project, text, f"imports: {imported}" if imported else ""))
    for rule in sorted((WS / ".claude" / "rules").rglob("*.md")):        # recursive discovery
        patterns, body = read_rule(rule)
        if patterns is None:
            files.append(entry("project rule", rule, body))
    if not hide_claude_md:
        files.append(entry("local", WS / "CLAUDE.local.md", plain(WS / "CLAUDE.local.md")))
    return files


def on_demand(file_rel: str, already: set) -> list[dict]:
    # Two kinds of file load LATER, during the session:
    #   1. CLAUDE.md / CLAUDE.local.md in a SUBFOLDER of the working directory,
    #      when Claude reads, writes or edits another file in that subfolder;
    #   2. a rule with `paths`, when Claude uses Read, Write or Edit on a
    #      matching file (a single-file `cat` or `head` counts as a read too).
    # This model adds each such file only the first time (the `already` set).
    # The docs imply this (after /compact these files "load again on demand")
    # but do not spell it out; the InstructionsLoaded hook in step 9 shows
    # every real load if you need to be sure.
    new = []
    folder = WS
    for part in Path(file_rel).parent.parts:
        folder = folder / part
        for name in ("CLAUDE.md", "CLAUDE.local.md"):
            candidate = folder / name
            if candidate.is_file() and rel(candidate) not in already:
                new.append(entry("nested, on demand", candidate, plain(candidate)))
    for rule in sorted((WS / ".claude" / "rules").rglob("*.md")):
        patterns, body = read_rule(rule)
        if patterns and rel(rule) not in already and any(glob_matches(p, file_rel) for p in patterns):
            new.append(entry("path rule, on demand", rule, body))
    already.update(item["file"] for item in new)
    return new


def print_load_table(files: list[dict]) -> int:
    rows, total = [], 0
    for number, item in enumerate(files, 1):
        tokens = estimate_tokens(item["text"])
        total += tokens
        rows.append([number, item["scope"], item["file"], item["lines"], tokens, item["note"]])
    show.table(rows, ["#", "scope", "file", "lines", "~tokens sent", "note"])
    return total


def joined(files: list[dict]) -> str:
    # Concatenation is the whole merge strategy: one text, broadest first.
    return "\n\n".join(item["text"] for item in files)


# ============================================================================
# THE LESSON
# ============================================================================

QUESTION = "Which package manager and which command do I use to run the front-end tests in web/?"
SYSTEM = ("You are a coding assistant working inside a repository. The first user message holds "
          "the project's instruction files. Answer the question in one or two sentences.")


def main() -> None:
    show.title("Lesson 6.2: CLAUDE.md hierarchy, imports and path-scoped rules")
    show.value("back end", current_provider())
    show.value("workspace", "sample_workspace/ (read-only)")

    # ------------------------------------------------------------------ 1 --
    show.step("1. Four places instructions come from")
    # Broadest scope first. The real locations:
    #   MANAGED POLICY  installed by IT for every user of the machine:
    #                   Windows C:\Program Files\ClaudeCode\CLAUDE.md,
    #                   macOS /Library/Application Support/ClaudeCode/CLAUDE.md,
    #                   Linux and WSL /etc/claude-code/CLAUDE.md.
    #                   (A `claudeMd` key in managed settings can hold the same
    #                   text.) Developers cannot skip it with the
    #                   claudeMdExcludes setting (a session started with
    #                   CLAUDE.md loading turned off skips it too, though).
    #   USER            ~/.claude/CLAUDE.md and ~/.claude/rules/: your own
    #                   preferences, in every project.
    #   PROJECT         ./CLAUDE.md or ./.claude/CLAUDE.md plus .claude/rules/:
    #                   committed, so the whole team gets them.
    #   LOCAL           ./CLAUDE.local.md: your notes for THIS project; add it to
    #                   .gitignore so it is never committed. Teammates never see it.
    # sample_workspace keeps copies of the managed and user files in
    # _simulated_managed/ and _simulated_user/ so we can read them safely.
    # Claude Code itself never loads them from there.
    ignored = (WS / ".gitignore").read_text(encoding="utf-8").splitlines()
    show.table([
        ["managed policy", "_simulated_managed/CLAUDE.md", "everyone on the machine", "no (IT deploys it)"],
        ["user", "_simulated_user/.claude/CLAUDE.md", "only you, every project", "no (your home folder)"],
        ["project", "CLAUDE.md, .claude/rules/", "the team", "yes"],
        ["local", "CLAUDE.local.md", "only you, this project",
         "no: listed in .gitignore" if "CLAUDE.local.md" in ignored else "CHECK: not in .gitignore!"],
    ], ["scope", "file in sample_workspace", "who sees it", "committed?"])

    # ------------------------------------------------------------------ 2 --
    show.step("2. A session starts at the workspace root: what loads, in order")
    # Everything found is CONCATENATED into one block of context. Nothing
    # overrides anything: a project line does not cancel a user line, it is
    # simply read later. If two files disagree, the model receives both and
    # "may pick one arbitrarily" (the docs' words). Fix contradictions in the
    # files; do not rely on order.
    files = launch_set()
    total = print_load_table(files)
    show.value("always-loaded total", f"about {total} tokens, sent with EVERY request")
    # "~tokens" is the lab's rough estimate (about 4 characters per token).
    # The HTML "LEARNER NOTE" comments in these files are stripped before
    # sending (documented for CLAUDE.md files; this loader strips them from
    # every file, see strip_html_comments). Here is what that saves, counted
    # without the imports.
    on_disk = [(WS / item["file"]).read_text(encoding="utf-8") for item in files]
    with_notes = sum(estimate_tokens(text) for text in on_disk)
    without_notes = sum(estimate_tokens(strip_html_comments(text)) for text in on_disk)
    show.value("HTML comments", f"~{with_notes} tokens on disk -> ~{without_notes} after stripping "
                                "(these files only, imports not counted)")
    show.say("The start of each piece, in the order the model reads them:")
    for item in files:
        first = next((line for line in item["text"].splitlines() if line.strip()), "")
        print(f"    [{item['scope']}] {first[:70]}")
    # Some instruction files exist but are NOT in this list: services/billing/
    # CLAUDE.md and the three rules that have `paths`. They wait for step 5.

    # ------------------------------------------------------------------ 3 --
    show.step("3. Start in a subfolder and the launch set changes")
    # Claude Code walks from the working directory UP, loading CLAUDE.md and
    # CLAUDE.local.md from each folder (it skips the filesystem root itself),
    # highest folder first. Started in services/billing/, the billing file is
    # therefore loaded at launch instead of on demand. (Our walk stops at the
    # workspace root; a real session keeps going up, so a CLAUDE.md in a
    # parent folder of your repository would load too.)
    rows = []
    for start in ("", "services/billing"):
        folder, folders = WS, [WS]                 # the workspace root, then each folder down to `start`
        for part in Path(start).parts:
            folder = folder / part
            folders.append(folder)
        chain = [rel(f / name) for f in folders for name in ("CLAUDE.md", "CLAUDE.local.md")
                 if (f / name).is_file()]
        rows.append([start or "(workspace root)", " -> ".join(chain)])
    show.table(rows, ["started in", "CLAUDE.md files loaded at launch, in order"])
    show.note("This view lists only the CLAUDE.md and CLAUDE.local.md files found by the walk. "
              "Managed and user files load in both cases.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. @imports: relative paths, a four-hop limit, and no savings")
    log: list = []
    expand_imports(WS / "CLAUDE.md", log)
    show.say("The workspace CLAUDE.md imports two files, resolved from CLAUDE.md's own folder:")
    for depth, name, status in log:
        print(f"    hop {depth}: {name:<22} {status}")
    alone = estimate_tokens(plain(WS / "CLAUDE.md"))
    show.value("CLAUDE.md alone", f"~{alone} tokens")
    project_entry = next(item for item in files if item["scope"] == "project")
    show.value("with its imports", f"~{estimate_tokens(project_entry['text'])} tokens  (imports add, never save)")

    # A chain of five files, each importing the next, from this lesson's data/.
    chain_log: list = []
    chain_text = expand_imports(DATA / "02_chain_root.md", chain_log)
    show.say("A deliberately deep chain (data/02_chain_*.md):")
    for depth, name, status in chain_log:
        print(f"    hop {depth}: {name:<26} {status}")
    show.value("hop 5 text present?", "Hop 5" in chain_text)
    show.value("code span left as text", "`@README.md`" in chain_text)
    show.value("fenced block left as text", "@docs/never-imported.md" in chain_text)

    # ------------------------------------------------------------------ 5 --
    show.step("5. On demand: nested CLAUDE.md files and path-scoped rules")
    # .claude/rules/ splits a long CLAUDE.md into one file per topic. Every .md
    # under it is found, subfolders included. A rule WITHOUT `paths` loads at
    # launch (testing.md, already in step 2). A rule WITH `paths` costs nothing
    # until Claude works with a matching file. Pitfall: such a rule is NOT in
    # effect before that moment, e.g. while Claude is still planning.
    rule_rows = []
    for rule in sorted((WS / ".claude" / "rules").rglob("*.md")):
        patterns, _ = read_rule(rule)
        rule_rows.append([rel(rule), ", ".join(patterns) if patterns else "(none: loads at launch)"])
    show.table(rule_rows, ["rule file", "paths"])

    loaded = {item["file"] for item in files}
    for touched in ("services/billing/invoice.py", "services/billing/__init__.py",
                    "web/app.tsx", "mcp_server/workshop_server.py", "README.md"):
        new = on_demand(touched, loaded)
        names = ", ".join(f"{item['file']} ({item['scope']})" for item in new) or "nothing new"
        print(f"    Claude reads {touched:<31} -> {names}")
    show.note("The second billing file adds nothing: this model loads each on-demand file once. "
              "After /compact, the project-root CLAUDE.md is re-read from disk; nested files and "
              "path rules load again only when a matching file is touched again.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. AGENTS.md: the fallback, and the @AGENTS.md bridge")
    # AGENTS.md is a cross-tool instruction file. By default Claude Code reads
    # it only when there is NO CLAUDE.md, .claude/CLAUDE.md or CLAUDE.local.md
    # at or above the working directory (Claude Code v2.1.277 or later). This
    # workspace has a CLAUDE.md, so AGENTS.md would be skipped on its own... but
    # CLAUDE.md contains `@AGENTS.md`, so it arrives through the import, once.
    # That bridge is the documented way to keep one shared file. (The default
    # can be changed with the "Project instructions" setting in /config.)
    fallback = launch_set(hide_claude_md=True)
    show.say("Pretend the project had no CLAUDE.md and no CLAUDE.local.md:")
    print_load_table(fallback)
    show.say("With the real files, AGENTS.md comes in through the import instead:")
    show.value("AGENTS.md text in launch set", "Instructions for coding agents" in joined(files))
    show.value("loaded how many times", joined(files).count("# Instructions for coding agents"))

    # ------------------------------------------------------------------ 7 --
    show.step("7. Size: every always-loaded line is paid on every request")
    # The docs set a target of under 200 lines per CLAUDE.md: longer files use
    # more context AND reduce adherence (the model follows them less reliably).
    # Claude Code warns at startup and in /status when a file is over the
    # recommended length. The fix is not imports (they load in full) but moving
    # topic-specific guidance into path-scoped rules or skills.
    bloated = DATA / "02_bloated_CLAUDE.md"
    rows = []
    for path in [WS / f["file"] for f in files] + [bloated]:
        count = len(path.read_text(encoding="utf-8").splitlines())
        rows.append([rel(path), count, "OVER TARGET" if count >= SIZE_TARGET else "ok"])
    show.table(rows, ["file", "lines", f"target < {SIZE_TARGET}"])
    bloated_lines = bloated.read_text(encoding="utf-8").splitlines()
    rule_line = next(n for n, line in enumerate(bloated_lines, 1) if "pnpm" in line)
    stale_line = next(n for n, line in enumerate(bloated_lines, 1) if "npm test" in line)
    show.note(f"In the bloated file the current front-end rule sits at line {rule_line}; a stale "
              f"2023 line saying the opposite sits at line {stale_line}. Long files collect such "
              "leftovers because nobody re-reads them.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Guidance, not enforcement: ask a model with each version")
    # Claude Code delivers instruction files as a USER message after the system
    # prompt, not inside the system prompt (for system-level text there is the
    # --append-system-prompt flag). We copy that position: short system prompt,
    # then a user message with the files, then the question. Claude Code's own
    # wrapper text is internal; only the position is documented.
    # On a real model this is a real experiment, and answers can vary from run
    # to run. Whatever one run shows, the point stands: instructions SHAPE
    # behaviour, they do not CONTROL it. When a rule must hold every time, the
    # enforcement goes somewhere else (shown right after the two calls).
    lean_text = joined(files)
    # For the bloated trial we leave CLAUDE.local.md out. It restates
    # "`pnpm test` inside `web/`" and is read last, so it would hand the model
    # the answer and hide what the bloated file alone does. (A rule copied into
    # several files is a common accidental fix, and a new conflict the day
    # one copy goes stale.)
    bloated_text = joined([item for item in launch_set(project_file=bloated) if item["scope"] != "local"])
    trials = [
        ("lean (real launch set)", lean_text,
         "Use pnpm: run `pnpm test` inside web/."),
        ("bloated file, no local", bloated_text,
         # Scripted to show the failure the bloated file invites (illustrative,
         # not a measurement): the stale early line wins over the buried rule.
         "Run `npm test` inside the web/ folder."),
    ]
    followed = []                                  # one True/False per trial: did it say pnpm only?
    for label, instructions, scripted in trials:
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "<project-instructions>\n" + instructions + "\n</project-instructions>"},
            {"type": "text", "text": QUESTION},
        ]}]
        reply = chat(messages, system=SYSTEM, max_tokens=150, offline=scripted)
        answer = " ".join(reply.text.split()) or "(no text in the reply)"   # one line, for printing
        lower = answer.lower()
        says_pnpm = "pnpm" in lower
        says_npm = re.search(r"(?<![a-z])npm\b", lower) is not None   # "npm" but not "pnpm"
        followed.append(says_pnpm and not says_npm)
        if says_pnpm and not says_npm:
            verdict = "followed the current rule (pnpm)"
        elif says_npm and not says_pnpm:
            verdict = "followed the STALE line (npm): the dilution and conflict effect"
        elif says_pnpm and says_npm:
            verdict = "mentioned both: read the answer to see which it recommends"
        else:
            verdict = "named neither tool: read the answer above"
        # input_tokens is what the whole request cost in input: offline it is
        # the lab's estimate, on a real model it is the model's own count.
        show.value(label, f"input_tokens={reply.usage.get('input_tokens')}")
        print(f"    answer:  {answer[:300]}")
        print(f"    verdict: {verdict}")
        if reply.stop_reason == "max_tokens":
            show.note("The reply was cut off by max_tokens.")
    if current_provider() == "offline":
        show.note("Offline replies are scripted (illustrative, not a measurement). "
                  "Run without --offline to try a real model.")
    else:
        # Be honest about what a real run shows. Capable models often find the
        # buried rule anyway (the stale line is older and says so). A long file
        # LOWERS THE ODDS of the right behaviour; it does not guarantee failure.
        # Its tokens, however, are paid on every request whatever the outcome.
        if all(followed):
            show.note("Both versions answered pnpm: the model found the buried rule this time. "
                      "Bloat lowers the odds rather than guaranteeing failure, and the larger "
                      "input_tokens is paid on every request either way.")
        else:
            show.note("At least one answer did not clearly follow the current rule. Run again: "
                      "the same files can give a different answer next time.")

    # The workspace CLAUDE.md says "Never read or print .env". That is a
    # request to the model. The ENFORCEMENT lives elsewhere: deny rules in
    # .claude/settings.json and a PreToolUse hook that runs before every Read,
    # whatever the model decided. Lessons 6.3 and 6.5 cover both in depth.
    settings = json.loads((WS / ".claude" / "settings.json").read_text(encoding="utf-8"))
    deny = [rule for rule in settings["permissions"]["deny"] if ".env" in rule or "secrets" in rule]
    show.value("settings deny rules", ", ".join(deny))
    hook = WS / ".claude" / "hooks" / "protect_secrets.py"
    event = {"tool_name": "Read", "tool_input": {"file_path": ".env"}}
    with tempfile.TemporaryDirectory() as state:   # the hooks keep any state here, never in the workspace
        env = {**os.environ, "WORKSHOP_HOOK_STATE_DIR": state, "PYTHONDONTWRITEBYTECODE": "1"}
        result = subprocess.run([sys.executable, str(hook)], input=json.dumps(event).encode("utf-8"),
                                capture_output=True, env=env, timeout=30)
    show.value("hook on Read(.env)", f"exit {result.returncode}: "
               f"{result.stderr.decode('utf-8', 'replace').strip()}")
    show.note("Exit code 2 blocks the tool call no matter what the instruction files said.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. Seeing the real thing inside Claude Code")
    # None of this runs here: these are commands to try yourself after opening
    # sample_workspace/ in Claude Code (the table below). A nested CLAUDE.md is
    # not listed under "Memory files" in /context all, because it loads on
    # demand; when it loads, a "Loaded" line with its path appears instead.
    # AUTO MEMORY is a separate store that CLAUDE writes, not you:
    # ~/.claude/projects/<project>/memory/, with a MEMORY.md index whose first
    # 200 lines or 25KB load at session start. Turn it off with the
    # autoMemoryEnabled setting or CLAUDE_CODE_DISABLE_AUTO_MEMORY=1.
    # SUBAGENTS: the built-in Explore and Plan subagents start WITHOUT your
    # CLAUDE.md files. Your own subagents load them, unless their definition
    # sets `omitClaudeMd: true`, which skips the user, project and local files
    # (managed policy files still load). Either way, a subfolder's CLAUDE.md
    # and matching path rules still load when the subagent works there.
    # Restate a must-know rule in the delegation prompt.
    # EXCLUDING files: the claudeMdExcludes setting (globs against absolute
    # paths, any settings layer, arrays merge) skips unwanted files, but never
    # the managed CLAUDE.md.
    show.table([
        ["/context all", "which files loaded at launch (Memory files)"],
        ["/memory", "open or edit instruction files; auto memory toggle"],
        ["/init", "draft a CLAUDE.md, or suggest improvements to one"],
        ["ask Claude to read services/billing/invoice.py", "watch the nested file and rule load"],
        ["/memory, then the auto memory folder", "notes Claude saved itself (MEMORY.md index)"],
    ], ["try this in Claude Code", "what it shows"])
    # The InstructionsLoaded hook event fires when a CLAUDE.md or
    # .claude/rules/*.md file loads, at session start and lazily later. Its
    # matcher filters by load reason ("a|b" is a list of exact values). It
    # cannot block (its exit code is ignored), so it is for logging.
    # Below is a settings fragment you could add to log path-rule and nested
    # loads; log_instructions.py is a script you would write (not in the
    # workspace). Check the hooks reference for the exact input fields.
    show.data({"hooks": {"InstructionsLoaded": [{
        "matcher": "path_glob_match|nested_traversal",
        "hooks": [{"type": "command", "command": "python",
                   "args": ["${CLAUDE_PROJECT_DIR}/.claude/hooks/log_instructions.py"]}],
    }]}}, "Example settings fragment (not applied anywhere)")
    show.note("Other load reasons for the matcher: session_start, include, compact.")

    show.takeaways([
        "Order is managed, user, project, local, then on-demand nested files and path rules; "
        "everything is joined, nothing overrides.",
        "A rules file is a piece of CLAUDE.md split out by topic; its paths globs decide when it "
        "loads, and it is not active until a matching file is touched.",
        "@imports are relative to the importing file, stop after four hops, and load in full: "
        "they organise, they do not save context.",
        "Every always-loaded line is paid for on every request: keep each file under 200 lines "
        "and specific.",
        "If a rule must hold every time, put it in settings or a hook, not in prose.",
        "/context all and /memory are the ground truth for what actually loaded.",
    ])

    # TRY THIS
    # --------
    # 1. In step 5, add "web/components/Button.ts" and "web/styles.css" to the
    #    touched files. Predict each result before running (look at
    #    frontend.md's pattern, and remember web/app.tsx was read earlier).
    # 2. In expand_imports(), change `if depth + 1 > 4` to `> 2` and watch the
    #    chain in step 4 stop earlier. (The real limit stays four hops.)
    # 3. Step 8 on a real model usually answers pnpm for both versions. Copy
    #    data/02_bloated_CLAUDE.md, delete lines 288-289 (the current rule)
    #    from the COPY, point `bloated` at the copy and run again: with only
    #    the stale line left, the model now tends to say npm. It follows stale
    #    text as readily as current text. Then remove the "local" filter
    #    from bloated_text and run once more: the pnpm line in CLAUDE.local.md
    #    is back in the files the model reads.


if __name__ == "__main__":
    run_lesson(main)
