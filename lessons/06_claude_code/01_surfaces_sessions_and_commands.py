"""
Lesson 6.1: One engine, many surfaces: sessions and built-in commands

WHAT YOU WILL LEARN
-------------------
* Which Claude Code SURFACE (terminal, IDE, desktop, web, CI, SDK ...) fits a
  job, and why the choice does not change your project configuration.
* What a SESSION is on disk, and what continue, resume, fork (branch), clear,
  compact and rewind each do to it.
* What a resumed session gets back, and which launch flags you must repeat.
* How to tell a built-in command from a bundled skill and from your own
  skills, and why a command only counts at the start of a message.
* What /rewind cannot take back after a session worked without you, and the
  restore point to make before you leave it alone.

WHY IT MATTERS
--------------
Most "Claude Code forgot everything" and "Claude Code undid the wrong thing"
reports are really session mistakes: /clear taken for deletion, a resume that
silently lost its MCP servers, one session typed into from two terminals, or
/rewind trusted to undo a shell command. Knowing the few file operations
behind these commands turns surprises into choices you make on purpose.

HOW TO RUN
----------
    python run.py 6.1                    conversation and summaries by your local model
    python run.py 6.1 --offline          scripted replies, same output every run
    python run.py 6.1 --provider claude  the same calls answered by Claude

Nothing here starts the claude command-line tool. Step 8 lists what to try
yourself once Claude Code is installed.

WORDS USED
----------
surface        a way of running Claude Code: terminal, IDE, desktop, web, CI ...
session        a saved conversation tied to one project directory
transcript     the file a session is saved in: JSONL, one JSON object per line
compaction     replacing old turns with a summary so the context has room again
checkpoint     a restore point Claude Code makes at each prompt, for edited files
built-in       a command whose behaviour is fixed code inside Claude Code
bundled skill  a prompt that ships with Claude Code and is handed to Claude
custom skill   a skill you or your team wrote (.claude/skills/<name>/SKILL.md)
unattended     a session that keeps working while nobody is watching it
"""

# --- Standard opening of every lesson (see lesson 0.1) ----------------------
import itertools
import json
import re
import shutil
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, Script, chat, current_provider, estimate_tokens, run_lesson, show  # noqa: E402

# SOURCES for step 9 (pages under https://code.claude.com/docs/en/):
#   commands          /goal is a built-in command, /loop a bundled skill
#   checkpointing     what /rewind restores, and its limitations
#   goal              how /goal decides to start another turn
#   scheduled-tasks   /loop: fixed and self-paced loops, and when they expire

DATA = Path(__file__).resolve().parent / "data"     # this lesson's files start with 01_
WORKSPACE = ROOT / "sample_workspace"               # the pretend team repository (read-only)
OUT = ROOT / ".lab_output" / "lesson_6_1"           # everything this lesson writes goes here
FAILING_TESTS = ["test_tax_rounds_half_up", "test_totals_are_whole_cents"]
FOCUS = "keep the failing test names"             # the /compact focus instruction in step 5


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- Part 1 helper: choosing a surface ---------------------------------------
def pick_surface(job: dict) -> str:
    """Pick a surface from three facts about a job: what starts it, which device
    the person is on, and whether the repository is on this machine.
    The order of the checks matters: "who starts it" decides first."""
    if job["trigger"] == "repo event":       # a comment, a pull request, a push
        return "CI (GitHub Actions, GitLab CI/CD)"
    if job["trigger"] == "script":           # a program wants text or JSON back
        return "Headless CLI (claude -p)"
    if job["trigger"] == "our product":      # the agent lives inside your own app
        return "Agent SDK"
    if job["device"] == "phone" and job["repo_on_this_machine"]:
        return "Remote Control"
    if not job["repo_on_this_machine"]:
        return "Web and mobile"
    if job["device"] == "editor":
        return "VS Code / JetBrains"
    return "Terminal CLI"


# --- Part 2 helpers: a miniature session store --------------------------------
# Claude Code keeps every session as a transcript file:
#
#     ~/.claude/projects/<project>/<session-id>.jsonl
#
# <project> is the working directory path with every character that is not a
# letter or digit replaced by "-" (very long names are cut to 200 characters
# and a hash of the full path is added). So sessions are filed BY DIRECTORY:
# start Claude Code in another folder and you see other sessions.
# Default retention is 30 days; the setting cleanupPeriodDays changes it.
#
# The functions below imitate that layout under .lab_output, never in your real
# home folder. The LINE FORMAT is this lab's own simplification: the real one
# is internal to Claude Code and changes between versions, so scripts should
# not parse real transcripts. Use /export, or `claude -p --output-format json`
# (lesson 6.4), when a program needs session data.
_clock = itertools.count(1)        # a logical clock, so "most recent" is exact
_ids = itertools.count(1)          # counter behind the stable session ids


def project_slug(path: Path) -> str:
    return re.sub(r"[^A-Za-z0-9]", "-", str(path))


def new_id() -> str:
    # Real session ids are random UUIDs. These are derived from a counter so
    # the trace reads the same on every run.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"lab-6.1-session-{next(_ids)}"))


def session_file(store: Path, cwd: Path, sid: str) -> Path:
    return store / project_slug(cwd) / f"{sid}.jsonl"


def write_line(path: Path, entry: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(entry, t=next(_clock))           # t: when it was written, on the logical clock
    with path.open("a", encoding="utf-8") as f:   # append: a transcript only grows
        f.write(json.dumps(entry) + "\n")


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def new_session(store: Path, cwd: Path, *, origin: str, model: str, mode: str, name: str = "") -> str:
    """Start a session: its first line records how it was started."""
    sid = new_id()
    write_line(session_file(store, cwd, sid), {
        "type": "meta", "session_id": sid, "cwd": str(cwd), "origin": origin,
        "model": model, "permission_mode": mode, "name": name,
    })
    return sid


def all_sessions(store: Path, cwd: Path) -> dict[str, list[dict]]:
    folder = store / project_slug(cwd)
    return {p.stem: read_lines(p) for p in sorted(folder.glob("*.jsonl"))}


def continue_latest(store: Path, cwd: Path) -> str:
    """`claude --continue`: the most recent session IN THIS DIRECTORY.
    Sessions created by `claude -p` or the Agent SDK are skipped, as the real
    picker and interactive --continue skip them. (`claude -p --continue`, the
    headless form, does include them; this imitation does not model that.)"""
    candidates = {sid: lines for sid, lines in all_sessions(store, cwd).items()
                  if lines[0]["origin"] == "interactive"}
    return max(candidates, key=lambda sid: candidates[sid][-1]["t"])


def resume(store: Path, cwd: Path, handle: str) -> str:
    """`claude --resume <name or session-id>`: one session, chosen by you.
    A session id finds headless sessions too; that is how you reopen them.
    (The real one also looks for an id in your other projects; this imitation
    looks only in this directory.)"""
    for sid, lines in all_sessions(store, cwd).items():
        if handle in (sid, lines[0]["name"]):
            return sid
    raise KeyError(handle)


def fork(store: Path, cwd: Path, sid: str) -> str:
    """`/branch` or `--fork-session`: a NEW id with a copy of the history.
    The original file is not touched, so both lines of work survive."""
    copy_id = new_id()
    lines = read_lines(session_file(store, cwd, sid))
    meta = dict(lines[0], session_id=copy_id, forked_from=sid)
    for entry in [meta] + lines[1:]:
        entry = {k: v for k, v in entry.items() if k != "t"}   # write_line stamps a fresh time
        write_line(session_file(store, cwd, copy_id), entry)
    return copy_id


def model_history(lines: list[dict]) -> list[dict]:
    """Rebuild the messages a model would be sent from a transcript. If the
    session was compacted, only the LAST summary and what came after it count;
    the older lines stay in the file but no longer fill the context."""
    start = 0
    for i, entry in enumerate(lines):
        if entry["type"] == "compact_summary":
            start = i
    history = []
    for entry in lines[start:]:
        if entry["type"] == "compact_summary":
            history.append({"role": "user", "content": "Summary of the earlier conversation:\n" + entry["text"]})
        elif entry["type"] in ("user", "assistant"):
            history.append({"role": entry["type"], "content": entry["text"]})
    return history


def context_tokens(history: list[dict]) -> int:
    return sum(estimate_tokens(m["content"]) for m in history)


def safe_text(reply) -> str:
    """A local model can return nothing at all. Never let that crash the lesson."""
    text = reply.text.strip()
    if reply.stop_reason == "max_tokens":
        show.note("The reply hit max_tokens and was cut off; the cut text is used as it is.")
    return text or "(the model returned no text this time)"


# --- Part 3 helpers: checkpoints ---------------------------------------------
# A checkpoint is made each time you send a prompt. Claude Code snapshots the
# files that ITS EDIT TOOLS change; a file that only a shell command changed is
# never snapshotted, so /rewind cannot restore it.
def new_checkpoint(cp: dict, prompt: str) -> None:
    snapshot = {p: p.read_text(encoding="utf-8") for p in cp["first"]}   # tracked files only
    cp["checkpoints"].append({"prompt": prompt, "files": snapshot})


def edit_tool_write(cp: dict, path: Path, text: str) -> None:
    if path not in cp["first"]:                        # first edit: remember the original
        cp["first"][path] = path.read_text(encoding="utf-8")
    path.write_text(text, encoding="utf-8")


def shell_write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")            # no snapshot: invisible to checkpoints


def restore_code(cp: dict, index: int) -> None:
    """Rewind files to how they were just BEFORE prompt number `index` (1-based)."""
    target = cp["checkpoints"][index - 1]["files"]
    for path, original in cp["first"].items():
        path.write_text(target.get(path, original), encoding="utf-8")


# --- Part 4 helpers: what kind of thing did the person type? -------------------
def frontmatter(skill_md: Path) -> dict:
    """The key: value lines between the two '---' lines at the top of a SKILL.md."""
    lines = skill_md.read_text(encoding="utf-8").splitlines()
    fields = {}
    for line in lines[1:lines.index("---", 1)]:
        if ":" in line and not line.startswith(" "):
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
    return fields


def custom_commands(workspace: Path) -> dict[str, str]:
    """Every name a person could type in the sample workspace, with a description."""
    found = {}
    for skill in sorted((workspace / ".claude" / "skills").glob("*/SKILL.md")):
        fields = frontmatter(skill)
        if fields.get("user-invocable") == "false":
            found[skill.parent.name] = "custom skill, user-invocable: false -> typing it does NOT run it"
        elif fields.get("disable-model-invocation") == "true":
            found[skill.parent.name] = "custom skill, only a person can start it"
        else:
            found[skill.parent.name] = "custom skill (project, .claude/skills/)"
    for command in sorted((workspace / ".claude" / "commands").glob("*.md")):
        found[command.stem] = "custom command, older .claude/commands/ form"
    for manifest in sorted(workspace.glob("plugins/*/.claude-plugin/plugin.json")):
        plugin = read_json(manifest)["name"]
        for skill in sorted(manifest.parent.parent.glob("skills/*/SKILL.md")):
            found[f"{plugin}:{skill.parent.name}"] = "plugin skill (once the plugin is enabled)"
    return found


def classify(typed: str, builtins: dict, custom: dict) -> tuple[str, str]:
    if typed.startswith("!"):
        return "shell mode", "runs the command directly and adds its output to the session"
    if not typed.startswith("/"):
        detail = "a prompt for Claude"
        if typed.startswith("@"):
            detail += "; @path points Claude at that file"
        if re.search(r"\s/[a-z]", typed):          # a /word somewhere after the start
            detail += "; the /command inside is just words"
        return "plain text", detail
    name, _, args = typed[1:].partition(" ")
    # Custom names are checked first: in a local terminal session, your skill
    # named like a built-in replaces that built-in (its aliases still run the
    # built-in, which this order also gets right). A skill named like a
    # bundled skill replaces it too, unless Claude Code reserves the name.
    # Example: a project skill named "doctor" replaces /doctor, while the
    # alias /checkup still runs the bundled one.
    if name in custom:
        return "custom", custom[name]
    if name in builtins:
        entry = builtins[name]
        label = "built-in" if entry["kind"] == "builtin" else "bundled skill"
        alias = "" if name == entry["name"] else f" (alias of /{entry['name']})"
        return label, entry["purpose"] + alias + (f"; arguments: {args!r}" if args else "")
    return "unknown", "not a command here; type / or run /help to see what exists"


def main() -> None:
    show.title("Lesson 6.1: One engine, many surfaces: sessions and built-in commands")
    surfaces = read_json(DATA / "01_surfaces.json")

    # ------------------------------------------------------------------ 1 --
    show.step("1. Surfaces: the same engine behind every window")
    # Every surface connects to the same Claude Code engine. That is why a
    # repository's CLAUDE.md files, settings and MCP servers work in the
    # terminal, the IDE, the desktop app and the web alike: the configuration
    # belongs to the REPOSITORY, not to the window you type in. Surfaces differ
    # in ergonomics (diff views, phones, no human at all) and in some features
    # (the terminal is the full-featured CLI; a few commands exist only in
    # the desktop app or cloud sessions), not in the engine or the project
    # configuration. (Slack and Chrome integrations exist too.)
    for s in surfaces["surfaces"]:
        print(f"  {s['surface']}")
        print(f"      runs in:  {s['runs_in']}")
        print(f"      good for: {s['good_for']}")
    print()
    show.table([[job["job"], pick_surface(job)] for job in surfaces["jobs"]], ["job", "pick"])
    # The project files every surface reads, taken from the sample workspace:
    shared = ["CLAUDE.md", ".claude/settings.json", ".mcp.json"]
    show.value("read by every surface", ", ".join(f for f in shared if (WORKSPACE / f).exists()))
    # The CI surface is just Claude Code started by a workflow. Its flags are
    # ordinary command-line flags, passed through `claude_args`:
    workflow = (WORKSPACE / ".github" / "workflows" / "assistant.yml").read_text(encoding="utf-8")
    show.value("CI flags (assistant.yml)", re.search(r'claude_args: "(.*)"', workflow).group(1))
    # Hand-offs between surfaces keep the conversation: `claude --teleport`
    # pulls a cloud (web) session into the terminal, /desktop moves a terminal session
    # to the desktop app, /remote-control lets a phone drive a local session,
    # and `claude --cloud "task"` starts a cloud session (--remote is the
    # deprecated old name of that flag).

    # ------------------------------------------------------------------ 2 --
    show.step("2. A session is a file filed under its directory")
    shutil.rmtree(OUT, ignore_errors=True)             # this lesson's own output from a previous run
    home = OUT / "home"                                # stands in for your home folder (~)
    store = home / ".claude" / "projects"              # stands in for ~/.claude/projects
    cwd = WORKSPACE                                    # "we started Claude Code in sample_workspace"
    settings = read_json(WORKSPACE / ".claude" / "settings.json")
    show.value("working directory", cwd)
    show.value("project folder name", project_slug(cwd))

    # `claude -n billing-fix` starts an interactive session with a name, so it
    # can be resumed by name later. The model comes from the project settings.
    billing = new_session(store, cwd, origin="interactive", model=settings["model"],
                          mode=settings["permissions"]["defaultMode"], name="billing-fix")
    first_prompt = (f"Two tests in tests/test_workshop_invoice.py fail after my change: "
                    f"{FAILING_TESTS[0]} and {FAILING_TESTS[1]}. I replaced the tax line with "
                    f"tax = round(net * 0.2, 2). Why? Answer in at most four sentences.")
    system = "You are a careful Python reviewer. Money is kept in whole cents. Be brief."
    reply = chat([{"role": "user", "content": first_prompt}], system=system, max_tokens=300,
                 offline="round(net * 0.2, 2) keeps two decimal places of a cent, so the tax is "
                         "no longer a whole number of cents and test_totals_are_whole_cents fails. "
                         "It also never rounds to a whole cent, so a half cent is not rounded up "
                         "as test_tax_rounds_half_up expects. Go back to integer arithmetic: "
                         "tax = (net * 20 + 50) // 100.")
    path = session_file(store, cwd, billing)
    write_line(path, {"type": "user", "text": first_prompt})
    write_line(path, {"type": "assistant", "text": safe_text(reply)})
    show.reply(reply)
    show.note("Judge the answer if you like, but watch what is saved: two lines were "
              "appended to the transcript, one for the prompt and one for the reply.")

    # A headless run (`claude -p "..."` from a script) is saved too. This one is
    # written directly by the lesson, without a model call, to show the rule
    # in step 3.
    nightly = new_session(store, cwd, origin="print", model=settings["model"], mode="default")
    write_line(session_file(store, cwd, nightly), {"type": "user", "text": "Summarise logs/app.log"})
    write_line(session_file(store, cwd, nightly), {"type": "assistant", "text": "First timeout on line 137."})

    # Both sessions sit side by side in the same project folder, listed in file
    # name (id) order, not by age. The folder does not say which is which: the
    # first line inside each file does.
    labels = {"interactive": "interactive session", "print": "headless (claude -p)"}
    for sid, lines in all_sessions(store, cwd).items():
        where = session_file(store, cwd, sid).relative_to(home).as_posix()
        print(f"  {labels[lines[0]['origin']]}, {len(lines)} lines:")
        print(f"    ~/{where}")
    show.note("The headless session was written by this script, without a model call.")
    show.data(read_lines(path)[0], "first line of the billing-fix transcript (this lab's format)")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Continue, resume, and what a resume gives back")
    # You closed the terminal. Coming back:
    #   claude --continue (-c)     -> the most recent session in THIS directory
    #   claude --resume            -> a picker
    #   claude --resume <name|id>  -> that one session (/resume <name|id> inside)
    # The headless run is NEWER, but --continue and the picker leave out -p and
    # Agent SDK sessions. Reopen those by id (or from a script with
    # `claude -p --continue`, which does include them).
    latest = continue_latest(store, cwd)
    latest_name = read_lines(session_file(store, cwd, latest))[0]["name"]   # stored in the meta line
    show.value("--continue picks", f"{latest}  ({latest_name}, not the newer headless run)")
    show.value("--resume <id> finds", f"{resume(store, cwd, nightly)}  (the headless run)")
    resumed = resume(store, cwd, "billing-fix")
    meta = read_lines(session_file(store, cwd, resumed))[0]

    # A resume restores the conversation history, the model, and (when resumed
    # from a terminal with -c or --resume <id|name>, without -p) the permission
    # mode. The picker, /resume and `claude -p --resume` follow other rules,
    # and there are exceptions; the main one: a session that was in
    # bypassPermissions comes back in the mode a new session would start in
    # (the sessions page of the docs has the full table).
    # Launch flags are NOT stored, so pass them again: --mcp-config,
    # --plugin-dir, --add-dir, --settings, --fallback-model, --tools,
    # --allowedTools, --disallowedTools. Forget --mcp-config and the resumed
    # session simply has no such servers; nothing warns you.
    launched_with = ["-n billing-fix", "--mcp-config extra-mcp.json", "--add-dir ../shared"]
    not_restored = ("--mcp-config", "--plugin-dir", "--add-dir", "--settings", "--fallback-model",
                    "--tools", "--allowedTools", "--disallowedTools")
    show.value("restored", f"history, model={meta['model']}, permission mode={meta['permission_mode']}")
    # startswith() given a tuple is True when the text starts with ANY of them,
    # so this keeps exactly the launch flags that a resume does not bring back.
    show.value("pass again", " ".join(f for f in launched_with if f.startswith(not_restored)))

    # The model is stateless (lesson 0.1): "resuming" means re-sending the
    # history read back from the transcript. That is all this second turn does.
    history = model_history(read_lines(session_file(store, cwd, resumed)))
    history.append({"role": "user", "content": "Which line restores the old behaviour, and how do I confirm it?"})
    reply = chat(history, system=system, max_tokens=300,
                 offline="Put back tax = (net * TAX_RATE_PERCENT + 50) // 100, then run "
                         "python scripts/run_tests.py and check that test_tax_rounds_half_up and "
                         "test_totals_are_whole_cents both pass.")
    write_line(path, {"type": "user", "text": history[-1]["content"]})
    write_line(path, {"type": "assistant", "text": safe_text(reply)})
    show.value("messages re-sent", len(history))
    show.reply(reply, label="reply after resume")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Fork instead of sharing one session between two terminals")
    # Resume the SAME session in two terminals and both write to one transcript;
    # when you resume it later, messages from one of them can be missing. To try
    # a second idea, fork: `/branch try-alt` inside a session, or
    # `claude --continue --fork-session` from the shell. A fork gets a new id
    # and a copy of the history; the original stays on disk and in the picker.
    # One difference: "Allow for this session" approvals carry over with
    # /branch (same process) but not with --fork-session (a new process).
    # Do not confuse /branch with /fork: /fork copies the conversation into a
    # new BACKGROUND session and leaves you where you are.
    branch = fork(store, cwd, billing)
    write_line(session_file(store, cwd, branch),
               {"type": "user", "text": "Try a Decimal-based version instead."})
    show.value("original", f"{billing}  {len(read_lines(path))} lines (unchanged)")
    show.value("fork", f"{branch}  {len(read_lines(session_file(store, cwd, branch)))} lines")

    # ------------------------------------------------------------------ 5 --
    show.step("5. /context, /compact and /clear: three answers to a full window")
    # /context shows what fills the window. The real one also counts the system
    # prompt, MCP tools, CLAUDE.md files, auto memory and skill descriptions,
    # which load before you type anything; this one counts only
    # the messages, with the rough 4-characters-per-token estimate.
    lines = read_lines(path)
    history = model_history(lines)
    show.table([[i, m["role"], estimate_tokens(m["content"])] for i, m in enumerate(history, 1)],
               ["#", "role", "est. tokens"])
    before = context_tokens(history)

    # /compact [instructions] replaces the history with a summary, in place:
    # same session, smaller context. The focus instruction decides what the
    # summary keeps. Here we compact twice, without and with an instruction,
    # and check whether the failing test names survived.
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    script = Script([
        "The user changed the invoice tax line and two tests failed.\nThe cause was rounding to "
        "decimal places instead of whole cents.\nThe fix restores the integer formula.\n"
        "Next: rerun the test script.",
        f"Failing tests: {FAILING_TESTS[0]}, {FAILING_TESTS[1]}.\nCause: round(net * 0.2, 2) "
        "leaves fractions of a cent.\nFix: tax = (net * TAX_RATE_PERCENT + 50) // 100.\n"
        "Next: python scripts/run_tests.py.",
    ])
    summaries = {}
    for instructions in ["", FOCUS]:
        focus = f" Follow this instruction: {instructions}." if instructions else ""
        summary_reply = chat(
            [{"role": "user", "content": f"Summarise this conversation so the work can continue.{focus}"
                                         f"\n\n<conversation>\n{transcript}\n</conversation>"}],
            system="You compress coding conversations. At most four short plain-text lines.",
            max_tokens=200, offline=script)
        summaries[instructions] = safe_text(summary_reply)
    for instructions, summary in summaries.items():
        kept = [name for name in FAILING_TESTS if name in summary]
        show.value("/compact " + (instructions or "(no instruction)"),
                   f"{estimate_tokens(summary)} est. tokens; test names kept: {len(kept)} of 2")
        show.block({"type": "text", "text": summary})
        if instructions and len(kept) < 2 and current_provider() != "offline":
            show.note("The model did not keep both test names this time, despite the focus "
                      "instruction; run again or compare with --offline.")
    if current_provider() == "offline":
        show.note("Offline, both summaries are scripted to show the typical difference.")

    # Keep the directed summary. In this imitation it is APPENDED to the
    # transcript: the old lines stay in the file, but the next request starts
    # from the summary. That mirrors the documented resume rule (a resumed
    # session continues from the LAST compaction's summary, the messages that
    # compaction left unsummarised, and everything since), and the docs say the
    # rewind menu's Summarize options keep the original messages in the
    # transcript. Exactly what a real transcript holds after /compact is
    # internal: check the current documentation before relying on it. (This
    # imitation summarises everything and keeps no recent messages.)
    write_line(path, {"type": "compact_summary", "instructions": FOCUS, "text": summaries[FOCUS]})
    after = context_tokens(model_history(read_lines(path)))
    show.value("context before -> after", f"{before} -> {after} est. tokens")
    if after >= before:
        show.note("This conversation is so short that the summary saved nothing; on a long "
                  "session the saving is large.")
    show.value("transcript lines", f"{len(lines)} -> {len(read_lines(path))} (nothing deleted)")

    # /clear (aliases /reset, /new) is for a NEW TOPIC: it starts a new, empty
    # session. It deletes nothing: the old session stays on disk and /resume
    # brings it back. Use /clear between unrelated tasks, /compact when one task
    # has outgrown the window.
    fresh = new_session(store, cwd, origin="interactive", model=meta["model"], mode=meta["permission_mode"])
    show.value("/clear starts", fresh)
    show.value("sessions on disk", len(all_sessions(store, cwd)))

    # ------------------------------------------------------------------ 6 --
    show.step("6. Checkpoints and /rewind: edit-tool changes only")
    # Every prompt that starts a turn creates a checkpoint (a message typed
    # while Claude is still working gets none); snapshots are kept for the 100 most
    # recent ones in a session, and they survive a resume. /rewind (aliases
    # /checkpoint, /undo), or Esc twice on an empty prompt, opens a menu:
    #   Restore code and conversation | Restore conversation | Restore code |
    #   Summarize from here | Summarize up to here | Never mind
    # Limits: a file only a shell command changed is not tracked; edits made by
    # subagents are usually not captured; changes outside Claude Code to a file
    # Claude edited can be overwritten by a restore. It is session-level
    # recovery. Git remains the real history.
    repo = OUT / "repo"
    repo.mkdir(parents=True)
    invoice, cache = repo / "invoice.py", repo / "parts_cache.json"
    invoice.write_text("tax = round(net * 0.2, 2)\n", encoding="utf-8")
    cache.write_text('{"parts": 12}\n', encoding="utf-8")
    original = {p: p.read_text(encoding="utf-8").strip() for p in (invoice, cache)}

    # The checkpoint store: "checkpoints" is one snapshot per prompt, in order;
    # "first" maps each file the edit tool has touched to its content before
    # that first edit. Only files in "first" are tracked at all.
    cp = {"checkpoints": [], "first": {}}
    new_checkpoint(cp, "Fix the tax rounding")                       # prompt 1
    edit_tool_write(cp, invoice, "tax = (net * 20 + 50) // 100\n")   # Claude's Edit tool
    new_checkpoint(cp, "Refresh the parts cache and tidy up")        # prompt 2
    shell_write(cache, '{"parts": 15}\n')                            # a Bash command
    shell_write(invoice, "tax = (net * 20 + 50) // 100  # tidied\n")  # Bash, on an edited file
    now = {p: p.read_text(encoding="utf-8").strip() for p in (invoice, cache)}

    restore_code(cp, 2)                                              # "Restore code" before prompt 2
    rewound = {p: p.read_text(encoding="utf-8").strip() for p in (invoice, cache)}
    show.value("rewind chosen", 'Restore code, at prompt 2 ("Refresh the parts cache ...")')
    for p in (invoice, cache):
        tracked = "tracked (Claude's edit tool touched it)" if p in cp["first"] else "NOT tracked"
        print(f"  {p.name}: {tracked}")
        print(f"      at start:        {original[p]}")
        print(f"      after prompt 2:  {now[p]}")
        print(f"      after rewind:    {rewound[p]}")
    # invoice.py: Claude had edited it with its edit tool, so it is tracked, and
    # the later shell change to it IS undone. parts_cache.json: only a shell
    # command touched it, so it stays changed. The same goes for anything a
    # command did outside files: a database write or a git push stays done.
    show.note("Rewind restored the tracked file; the file only the shell changed stayed changed.")
    show.note("Nor does rewind undo what a command did outside the files: a database write, a push "
              "or an email stays done. Step 9 counts what that leaves behind after an unattended run.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Built-in command, bundled skill, custom skill or plain text?")
    # BUILT-IN commands run fixed code inside Claude Code (/clear, /compact).
    # BUNDLED skills (/doctor, /code-review, /loop) ship with Claude Code but are
    # prompts handed to Claude, like skills you write. CUSTOM skills live in
    # .claude/skills/<name>/SKILL.md (project), ~/.claude/skills/ (personal)
    # or a plugin, where they are namespaced as /plugin-name:skill-name. Files
    # in .claude/commands/ are the older form; they still work, and a skill of
    # the same name wins. A command is only recognised at the START of a
    # message; anywhere else it is just words for Claude to read.
    builtins = {}
    for entry in read_json(DATA / "01_builtin_commands.json")["commands"]:
        for name in [entry["name"]] + entry["aliases"]:
            builtins[name] = entry
    custom = custom_commands(WORKSPACE)          # read from the sample workspace's files
    typed = [
        "/compact keep the failing test names",
        "/new",
        "/undo",
        "/doctor",
        "/repair-estimate WO-1042",
        "/triage T-88 high",
        "/deploy-staging main",
        "/api-conventions",
        "/team-guardrails:release-notes v1.4..v1.5",
        "Please run /compact when the window gets full",
        "!python scripts/run_tests.py",
        "@services/billing/invoice.py why is tax rounded here?",
    ]
    for text in typed:
        kind, detail = classify(text, builtins, custom)
        print(f"  {text}")
        show.note(f"{kind}: {detail}")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Try it in real Claude Code")
    # These only exist inside Claude Code; no model API reproduces them, so the
    # lesson prints them instead of running them (it never starts `claude`).
    # Verification first: `claude --version` prints the version, `claude doctor`
    # prints read-only install and settings diagnostics without starting a
    # session, and /status inside a session shows version, model, account and
    # connectivity. /doctor (a bundled skill) goes further and proposes fixes.
    for line in [
        "claude --version                  installed?",
        "claude doctor                     install and settings diagnostics",
        "cd sample_workspace; claude -n billing-fix",
        "  /status   /context   /compact keep the failing test names",
        "  /branch try-alt   /rewind (or Esc Esc)   /clear",
        "claude -c                         most recent session here",
        "claude --resume billing-fix       by name (or by id, for -p sessions)",
        "claude --continue --fork-session  a copy with a new id",
    ]:
        print("    " + line)
    show.say("""
        Watch Shift+Tab cycle the permission modes (lesson 6.3) and Esc interrupt
        a turn without losing the work done so far.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. Before you leave a session alone: make your own restore point")
    # Two commands keep a session working without a new prompt from you:
    #   /goal <condition>   after each turn a small model judges from the
    #                       conversation alone whether the condition holds; if
    #                       not yet, another turn starts. /goal clear ends it early.
    #   /loop [5m] <prompt> repeats a prompt, at a fixed interval or at one
    #                       Claude picks, while the session stays open.
    # Lesson 16.4 is about running them well: conditions a check can verify,
    # budgets and stop rules. This step is about the morning after.
    #
    # Checkpoints are made at the prompts YOU send, and a goal or a loop needs
    # only one. The documentation does not say whether the turns that start
    # without you get checkpoints of their own, so count on a single one: the
    # state before the whole run. The simulation below assumes exactly that.
    show.say("""
        Simulated: you type one prompt, "/goal all billing tests pass", and leave. /goal
        starts turn after turn until a small model judges from the conversation that the
        condition is met (or impossible), or an error you must fix ends it. Checkpoints are
        made at the prompts you send, and you sent one, so count on one. Can you get back
        to where you were?
    """)
    yard = OUT / "unattended"
    yard.mkdir()
    names = {"edited": "invoice.py", "reformatted": "parts.py", "helper": "labels.py",
             "database": "bookings.db", "new": "report.txt"}
    files = {key: yard / name for key, name in names.items()}
    for key in ("edited", "reformatted", "helper", "database"):          # report.txt does not exist yet
        files[key].write_text("as you left it\n", encoding="utf-8")
    outbox = []                                        # the world outside the folder

    # YOUR restore point. A copy of three files stands in for a Git commit.
    # bookings.db is missing from it on purpose: it is listed in .gitignore, as
    # local databases usually are, so `git add -A` skips it without a warning.
    commit = {files[key]: files[key].read_text(encoding="utf-8")
              for key in ("edited", "reformatted", "helper")}

    # The run: one prompt from you, then six actions, invented for this lesson.
    run = {"checkpoints": [], "first": {}}
    new_checkpoint(run, "/goal all billing tests pass")
    edit_tool_write(run, files["edited"], "changed by the Edit tool\n")
    shell_write(files["reformatted"], "changed by a formatter\n")
    # A subagent does use the edit tools, but its edits are usually not captured
    # in your session's checkpoints. So: a plain write, unknown to `run`.
    files["helper"].write_text("changed by a subagent\n", encoding="utf-8")
    shell_write(files["new"], "written by a script\n")
    shell_write(files["database"], "migrated by a script\n")
    outbox.append("Your bike is ready")                # a script mailed a customer

    def put_back() -> dict[str, bool]:
        """For each action: is the world as it was before the run?"""
        state = {key: path.read_text(encoding="utf-8") == "as you left it\n"
                 for key, path in files.items() if key != "new"}
        return dict(state, new=not files["new"].exists(), email=not outbox)

    restore_code(run, 1)                               # /rewind, Restore code, the only prompt
    after_rewind = put_back()
    # Now the commit as well. It also holds invoice.py, so git alone, without
    # the rewind before it, would give the same result.
    for path, text in commit.items():                  # git reset --hard <your commit>
        path.write_text(text, encoding="utf-8")
    after_git = put_back()

    actions = [
        ("edited", "Edit tool changed invoice.py", "-"),
        ("reformatted", "a formatter (Bash) changed parts.py", "-"),
        ("helper", "a subagent edited labels.py", "-"),
        ("new", "a script created report.txt", "git status lists it: delete it"),
        ("database", "a script migrated bookings.db", "a copy made BEFORE the run"),
        ("email", "a script emailed a customer", "nothing: block it BEFORE the run"),
    ]
    word = {True: "undone", False: "STILL THERE"}
    show.table([[what, word[after_rewind[key]], word[after_git[key]], rest] for key, what, rest in actions],
               ["what the run did (simulated)", "/rewind", "git reset", "what is left to do"])
    show.value("restore points", f"{len(run['checkpoints'])} from Claude Code, 1 commit from you")
    show.value("undone by /rewind", f"{sum(after_rewind.values())} of {len(actions)}")
    show.value("undone with the commit", f"{sum(after_git.values())} of {len(actions)}")
    # `git reset --hard <commit>` also works when the run made commits of its
    # own, but it throws away EVERY uncommitted change to the files Git tracks.
    # That is safe only because you committed your own work first.
    #
    # The last two rows decide whether the run may start at all. What no restore
    # point holds must be copied first, or put out of reach: permission rules
    # (lesson 6.3), a hook (lesson 6.5), no production credentials in the shell.
    show.say("""
        So before you walk away: commit (on a branch of its own), copy the data Git
        ignores, and block every action that reaches other people or other systems.
        Anything the run can touch should be in the commit, in a copy, or out of reach.
    """)
    show.note("Goals, loops, schedules and their stop rules: lesson 16.4. One worktree per parallel "
              "session: lesson 16.1. Actions that must not happen twice after a resume: lesson 9.3.")
    # A forgotten loop does end by itself, but late: a recurring task expires 30
    # days after it was created (7 days before Claude Code v2.1.330). Cancel a
    # loop when its work is done; do not rely on the expiry.

    show.takeaways([
        "Surfaces differ in ergonomics, not in engine or project configuration: the "
        "repository's CLAUDE.md, settings and MCP servers follow you everywhere.",
        "A session is a JSONL transcript filed under its directory; continue, resume and "
        "fork are operations on that file. Re-pass launch flags such as --mcp-config on resume.",
        "/clear, /compact and /rewind solve three different problems: new topic, full "
        "window, wrong turn. /clear deletes nothing.",
        "Checkpoints cover edit-tool changes only; Git remains the safety net.",
        "Built-in commands are fixed code; bundled and custom skills share the slash syntax "
        "but are prompts. A command counts only at the start of a message.",
        "Before a session works without you, make the restore point yourself: commit, copy what "
        "Git ignores, and block what nothing can undo.",
    ])

    # TRY THIS
    # --------
    # 1. Change FOCUS at the top to "keep only the fix" and see which facts
    #    the summary drops. Run on the local model to compare.
    # 2. In step 6, call restore_code(cp, 1) instead of 2: invoice.py goes back
    #    to its very first content, parts_cache.json still does not.
    # 3. Add "/stats" and "/clear is handy" to the typed list in step 7 and
    #    predict the kind before you run it.
    # 4. Open .lab_output/lesson_6_1/home/.claude/projects/ and read the JSONL
    #    files: the compact summary is the last line, the old turns are still there.
    # 5. In step 9, add "database" to the keys that go into `commit` (as if the
    #    file were not ignored) and predict the two counts. Then let the run
    #    start with edit_tool_write on files["reformatted"] as well: what does
    #    /rewind undo now, and why does the later shell change not matter?


if __name__ == "__main__":
    run_lesson(main)
