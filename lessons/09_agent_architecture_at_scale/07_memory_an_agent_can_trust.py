"""
Lesson 9.7: A memory an agent can trust - what to store, how it goes stale, how to prune it

WHAT YOU WILL LEARN
-------------------
* How to put a real store behind the memory tool's six commands (view, create,
  str_replace, insert, delete, rename): paths that cannot leave the memory
  folder, size limits, a gate on what may be written, and a log of every write.
* What a second session gains from what the first one learned, in model calls
  and tokens, and how the same mechanism misleads a session when a note is stale.
* A rule for how long a note may be trusted before it is checked again, from
  four numbers: how often the fact changes, how often it is read, what a check
  costs and what a wrong answer costs.
* Where a fact belongs: memory, an instruction file, a fresh lookup, the conversation, or nowhere.
* How to review a store (contradicted, expired, superseded, misplaced), how to
  bring back what a review removed, and what a change of model does to notes.

WHY IT MATTERS
--------------
A model remembers nothing between sessions, so an agent that should improve
with use needs a place to write things down. That place is read at the start
of later sessions and believed. A note that was true in March is still read in
June, with the same confidence. Memory that nobody dates, checks or prunes
turns from an asset into a source of confident wrong answers. And because it
is files written at a model's request, it is also a way out of its folder
unless your code closes it.

HOW TO RUN
----------
    python run.py 9.7                    sessions 1 and 2 run on your local model
    python run.py 9.7 --offline          scripted replies, the same every run
    python run.py 9.7 --provider claude  sessions 1 and 2 and one check: up to 13 small requests

WORDS USED
----------
memory store      files that outlive a conversation; the agent reads and writes them with a tool.
memory tool       Claude's tool for this. Claude asks for a file operation, YOUR code performs it.
instruction file  standing rules written by people and loaded into every session (CLAUDE.md).
system of record  the one place a fact is kept up to date (the stock system, the price list).
staleness         a note that was true when written and is not true now.
ttl               "time to live": days a note may be used before it is checked at its source.
provenance        where a note came from: a lookup, a person, or the agent's own conclusion.
write gate        code that every write passes through; it can refuse.
audit log         an append-only list of what was written or refused, when, by which session.
allow-list        a rule that names what is permitted and refuses everything else.
canary question   a fixed question with a known answer, asked again after a change (here, a new model).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import posixpath  # noqa: E402
import random  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
from datetime import date  # noqa: E402
from urllib.parse import unquote  # noqa: E402

from lab import (ROOT, Script, chat, claude_model, claude_request, current_provider, estimate_tokens,  # noqa: E402
                 pricing, run_agent, run_lesson, show)
from lab.config import DEFAULT_CLAUDE_MODEL  # noqa: E402

# SOURCES (official documentation read for this lesson's product facts)
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool
#   https://platform.claude.com/docs/en/build-with-claude/context-editing   (the part on the memory tool)
#   https://platform.claude.com/docs/en/build-with-claude/prompt-caching    (the order of the cached prefix)
#   https://platform.claude.com/docs/en/managed-agents/memory
#   https://platform.claude.com/docs/en/managed-agents/dreams
#   https://code.claude.com/docs/en/memory
#   https://code.claude.com/docs/en/sub-agents                               (a subagent's own memory)

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_9_7"      # the store lives here; rebuilt on every run
CASES = json.loads((DATA / "07_memory_cases.json").read_text(encoding="utf-8"))
SERVICE_LOG = (DATA / "07_service_log.txt").read_text(encoding="utf-8")
BULLETINS = {"KB-E3-07": (DATA / "07_bulletin_kb_e3_07.txt").read_text(encoding="utf-8")}
MODEL = claude_model() if claude_model() in pricing.MODELS else DEFAULT_CLAUDE_MODEL   # for price arithmetic

# LIMITS, IN CODE. The memory tool's documentation leaves these to you: cap how
# large a file may grow, cap what one `view` returns and let the model page
# through the rest. The numbers are this lesson's; choose your own.
MAX_FILE_CHARS, MAX_FILES, MAX_VIEW_CHARS = 4_000, 40, 1_600

# ONE NOTE = ONE LINE that carries its own provenance:
#     - [date written | key | source | ttl] the fact
# Date and ttl let code compute an age and say "expired". The key lets code see
# that two notes speak about the same thing. The source says whom to ask again.
ENTRY = re.compile(r"^- \[(\d{4}-\d{2}-\d{2}) \| ([a-z0-9_.]+) \| ([a-z]+:[^|\]]+) \| (\d+)d\] (.+)$")
SEGMENT = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")       # one folder or file name
SENSITIVE = re.compile(r"\b(?:\d[ -]?){13,19}\b|password\s*[:=]", re.IGNORECASE)   # card-like numbers, passwords
COMMANDS = ("view", "create", "str_replace", "insert", "delete", "rename")
FORMAT_HELP = "- [YYYY-MM-DD | key | source | ttl in days then d] the fact"
SERVER = "C:/desk"          # a pretend install folder on the back-office PC, for step 1


class MemoryRefused(Exception):
    """The store said no. The message is what the model reads in its tool_result."""


def parse_entry(line: str):
    """One note line -> its parts, or None when the line is not in the form."""
    match = ENTRY.match(line)
    try:
        return {"date": date.fromisoformat(match.group(1)), "key": match.group(2), "source": match.group(3).strip(),
                "ttl": int(match.group(4)), "text": match.group(5)} if match else None
    except ValueError:                       # 2026-02-31 looks like a date and is not one
        return None


def naive_landing(path: str):
    """Where a NAIVE handler would write (step 1): it tests the prefix, glues
    the path onto its folder and lets the operating system resolve the dots
    (on Windows both kinds of slash separate). String arithmetic only: nothing
    is written. None means the prefix test refused the path."""
    return posixpath.normpath(SERVER + path.replace("\\", "/")) if path.startswith("/memories") else None


class MemoryStore:
    """Files on disk behind the memory tool's six commands. Three places, and
    the agent can reach only the first:
        memories/     what the commands read and write (the model calls it /memories)
        versions/     every text ever written, named by its hash
        audit.jsonl   one line per command: done or refused, when, for which session
    The audit trail sits OUTSIDE the memory folder on purpose: a log the agent
    could edit would not be evidence of anything."""

    def __init__(self, folder: Path, today: date):
        self.versions, self.audit_path = folder / "versions", folder / "audit.jsonl"
        (folder / "memories").mkdir(parents=True)
        self.versions.mkdir()
        self.root = (folder / "memories").resolve()
        self.today = today          # simulated: the lesson sets the day, no clock is read
        self.screen = True          # refuse card-like numbers and passwords
        self.strict = False         # True: a note must be one dated, sourced line
        self.annotate = False       # True: `view` prints each note's age next to it
        self.log: list = []

    def real(self, path) -> Path:
        """Map a path from the model onto the disk, or refuse. Four checks,
        because each one alone has a hole:
        * percent-encoding is refused before any layer can decode it (%2e%2e%2f);
        * the prefix is "/memories" exactly or "/memories/...": a plain
          startswith("/memories") also accepts "/memories-old";
        * an ALLOW-LIST per segment (letters, digits, . _ -, no leading dot)
          removes "..", backslashes, drive letters and hidden names with one
          rule: refuse what you did not expect;
        * last, the path is RESOLVED (symbolic links followed) and must still be
          inside the folder. This one holds when another check has a bug."""
        if not isinstance(path, str) or unquote(path) != path:
            raise MemoryRefused("Error: a path is plain text, with no percent-encoding")
        if path != "/memories" and not path.startswith("/memories/"):
            raise MemoryRefused("Error: every path must be /memories or below it")
        parts = path.rstrip("/").split("/")[2:]
        for part in parts:
            if not SEGMENT.match(part):
                raise MemoryRefused(f"Error: the name {part!r} is not allowed (letters, digits, . _ - only)")
        real = self.root.joinpath(*parts).resolve()
        try:
            real.relative_to(self.root)
        except ValueError:
            raise MemoryRefused("Error: the path resolves outside the memory folder") from None
        return real

    def virtual(self, real: Path) -> str:
        return "/".join(["/memories", *real.relative_to(self.root).parts])

    def files(self) -> list:
        return sorted(p for p in self.root.rglob("*") if p.is_file())

    def _gate(self, added: str, whole: str, new_file: bool = False) -> None:
        """THE WRITE GATE. Every write passes here, whoever asks and whatever
        the prompt says. `added` is the new text, `whole` the file afterwards."""
        if len(whole) > MAX_FILE_CHARS:
            raise MemoryRefused(f"Error: the file would hold {len(whole)} characters; the limit is "
                                f"{MAX_FILE_CHARS}. Shorten it or split it by topic.")
        if new_file and len(self.files()) >= MAX_FILES:
            raise MemoryRefused(f"Error: the store holds {MAX_FILES} files, its limit. Merge or delete first.")
        if self.screen and SENSITIVE.search(added):
            # The documentation says Claude usually declines to store sensitive
            # data, and that you add a check of your own for a stronger guarantee.
            raise MemoryRefused("Error: this looks like a card number or a password. Memory never holds those.")
        if self.strict and any(line.strip() and not line.startswith("#") and parse_entry(line) is None
                               for line in added.splitlines()):
            raise MemoryRefused("Error: every note is one line in this form: " + FORMAT_HELP)

    # THE SIX COMMANDS. Each returns (text for the tool_result, file before,
    # file after). The texts follow the documentation's recommended wording,
    # with one thing left out: after its success sentence, str_replace would
    # also return a snippet of the edited file with line numbers. The model
    # reads whatever your result contains, so the wording is yours to change.
    def _file(self, command: dict, missing: str) -> tuple:
        real = self.real(command.get("path"))
        if not real.is_file():                # a folder counts as "no such file" for an edit
            raise MemoryRefused(missing.format(path=self.virtual(real)))
        return real, self.virtual(real), real.read_text(encoding="utf-8")

    def _view(self, command: dict):
        real = self.real(command.get("path"))
        path = self.virtual(real)
        if real.is_dir():                     # a folder: sizes and paths, two levels deep
            rows = []
            for item in [real, *sorted(real.rglob("*"))]:
                if item == real or len(item.relative_to(real).parts) <= 2:
                    inside = [item] if item.is_file() else [f for f in item.rglob("*") if f.is_file()]
                    size = math.ceil(sum(len(f.read_bytes()) for f in inside) / 102.4) / 10
                    rows.append(f"{size:.1f}K\t{self.virtual(item)}")
            return ("Here're the files and directories up to 2 levels deep in " + path
                    + ", excluding hidden items and node_modules:\n" + "\n".join(rows)), None, None
        if not real.is_file():
            raise MemoryRefused(f"The path {path} does not exist. Please provide a valid path.")
        lines = real.read_text(encoding="utf-8").splitlines()
        first, last = 1, len(lines)
        if command.get("view_range"):         # [start, end]; end -1 means "to the last line"
            first, end = (int(n) for n in command["view_range"][:2])
            last = len(lines) if end == -1 else min(end, len(lines))
        shown, used = [], 0
        for number in range(max(first, 1), last + 1):
            line = lines[number - 1] + (self._age_note(lines[number - 1]) if self.annotate else "")
            used += len(line)
            if shown and used > MAX_VIEW_CHARS:
                shown.append(f"[cut: {MAX_VIEW_CHARS} characters shown. For the rest: view_range [{number}, -1]]")
                break
            shown.append(f"{number:>6}\t{line[:MAX_VIEW_CHARS]}")      # one over-long line is cut, not hidden
        return f"Here's the content of {path} with line numbers:\n" + "\n".join(shown), None, None

    def _age_note(self, line: str) -> str:
        """What `view` appends when annotate is on. A model cannot judge the age
        of a note that shows no date, and should not have to do date arithmetic:
        the store knows the day, so the store says how old each note is."""
        entry = parse_entry(line)
        if not line.strip() or line.startswith("#"):
            return ""
        if entry is None:
            return "   <- no date, no source: UNVERIFIED, check before use"
        age = (self.today - entry["date"]).days
        if age > entry["ttl"]:
            return f"   <- {age} days old, ttl {entry['ttl']}d: EXPIRED, check at the source before use"
        return f"   <- {age} days old, within its ttl"

    def _create(self, command: dict):
        real = self.real(command.get("path"))
        if real.exists():
            # The reference behaviour. Claude's own tool description says create
            # "creates or overwrites", so expect this call; overwriting is valid too.
            raise MemoryRefused(f"Error: File {self.virtual(real)} already exists")
        text = str(command.get("file_text", ""))
        self._gate(text, text, new_file=True)
        real.parent.mkdir(parents=True, exist_ok=True)
        real.write_text(text, encoding="utf-8", newline="\n")
        return f"File created successfully at: {self.virtual(real)}", "", text

    def _str_replace(self, command: dict):
        real, path, text = self._file(command, "Error: The path {path} does not exist. Please provide a valid path.")
        old, new = str(command.get("old_str", "")), str(command.get("new_str") or "")   # no new_str: delete old_str
        count = text.count(old) if old else 0
        if count == 0:
            raise MemoryRefused(f"No replacement was performed, old_str `{old}` did not appear verbatim in {path}.")
        if count > 1:
            where = ", ".join(str(n) for n, line in enumerate(text.splitlines(), 1) if old in line)
            raise MemoryRefused(f"No replacement was performed. Multiple occurrences of old_str `{old}` "
                                f"in lines: {where}. Please ensure it is unique")
        after = text.replace(old, new, 1)
        self._gate(new, after)
        real.write_text(after, encoding="utf-8", newline="\n")
        return "The memory file has been edited.", text, after

    def _insert(self, command: dict):
        real, path, text = self._file(command, "Error: The path {path} does not exist")
        lines, at = text.splitlines(), command.get("insert_line")
        if not isinstance(at, int) or not 0 <= at <= len(lines):      # 0 = before the first line
            raise MemoryRefused(f"Error: Invalid `insert_line` parameter: {at}. It should be within "
                                f"the range of lines of the file: [0, {len(lines)}]")
        added = str(command.get("insert_text", "")).rstrip("\n")
        lines[at:at] = added.split("\n")
        after = "\n".join(lines) + "\n"
        self._gate(added, after)
        real.write_text(after, encoding="utf-8", newline="\n")
        return f"The file {path} has been edited.", text, after

    def _delete(self, command: dict):
        real = self.real(command.get("path"))
        if real == self.root:
            raise MemoryRefused("Error: the /memories folder itself cannot be deleted")
        if not real.exists():
            raise MemoryRefused(f"Error: The path {self.virtual(real)} does not exist")
        before = real.read_text(encoding="utf-8") if real.is_file() else None
        if real.is_dir():
            shutil.rmtree(real)               # a folder goes with everything in it
        else:
            real.unlink()
        return f"Successfully deleted {self.virtual(real)}", before, None

    def _rename(self, command: dict):
        old, new = self.real(command.get("old_path")), self.real(command.get("new_path"))
        if old == self.root:
            raise MemoryRefused("Error: the /memories folder itself cannot be renamed")
        if not old.exists():
            raise MemoryRefused(f"Error: The path {self.virtual(old)} does not exist")
        if new.exists():                      # a rename never overwrites
            raise MemoryRefused(f"Error: The destination {self.virtual(new)} already exists")
        text = f"Successfully renamed {self.virtual(old)} to {self.virtual(new)}"
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)
        return text, None, None

    def run(self, command: dict, session: str = "harness") -> str:
        """Perform one command for a session and write it down. Returns the
        tool_result text, or raises MemoryRefused (the agent loop turns that
        into a tool_result with is_error set, as the API expects)."""
        kind = str(command.get("command", ""))
        target = str(command.get("old_path") if kind == "rename" else command.get("path"))
        try:
            if kind not in COMMANDS:
                raise MemoryRefused(f"Error: unknown command {kind!r}")
            text, before, after = getattr(self, "_" + kind)(command)
        except (MemoryRefused, TypeError, ValueError, OSError) as error:
            # A model can send any shape of arguments. Whatever went wrong, the
            # refusal is logged and comes back as text the model can act on.
            refusal = str(error) if isinstance(error, MemoryRefused) else f"Error: bad arguments for {kind}"
            self._record(session, kind, target, False, note=refusal)
            raise MemoryRefused(refusal) from None
        self._record(session, kind, target, True, before, after)
        return text

    def _record(self, session, kind, path, ok, before=None, after=None, note="") -> None:
        row = {"seq": len(self.log) + 1, "date": self.today.isoformat(), "session": session,
               "command": kind, "path": path, "ok": ok}
        if before is not None or after is not None:
            row["chars"] = [len(before or ""), len(after or "")]
        if after is not None:
            # Keep the text itself, named by its hash. The audit row says who
            # wrote what and when; the version lets you read it or put it back.
            row["version"] = hashlib.sha256(after.encode("utf-8")).hexdigest()[:12]
            (self.versions / (row["version"] + ".txt")).write_text(after, encoding="utf-8", newline="\n")
        if note:
            row["note"] = note
        self.log.append(row)
        with open(self.audit_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")

    def version_before(self, path: str, seq: int) -> str:
        """The text a file held just before audit row `seq`."""
        for row in reversed(self.log):
            if row["seq"] < seq and row["path"] == path and row.get("version"):
                return (self.versions / (row["version"] + ".txt")).read_text(encoding="utf-8")
        return ""

    def redact(self, pattern) -> int:
        """Scrub matching text out of the kept versions. The audit rows stay:
        they still say that something was written, by which session and when."""
        hits = [v for v in sorted(self.versions.glob("*.txt")) if pattern.search(v.read_text(encoding="utf-8"))]
        for version in hits:
            clean = pattern.sub("[redacted]", version.read_text(encoding="utf-8"))
            version.write_text(clean, encoding="utf-8", newline="\n")
        return len(hits)


def attempt(store: MemoryStore, command: dict, session: str = "harness") -> tuple:
    """Run a command and report (worked?, text) instead of raising."""
    try:
        return True, store.run(command, session)
    except MemoryRefused as refusal:
        return False, str(refusal)


def put(store: MemoryStore, path: str, text: str, session: str) -> None:
    """The harness's own seeding: create a file, replacing whatever is in the
    way (a live model may have left a file there, or one where a folder belongs)."""
    parts = path.split("/")
    for depth in range(3, len(parts) + 1):
        blocker = "/".join(parts[:depth])
        if store.real(blocker).is_file():
            attempt(store, {"command": "delete", "path": blocker}, session)
    attempt(store, {"command": "create", "path": path, "file_text": text}, session)


def all_entries(store: MemoryStore) -> list:
    """Every note in the store, parsed. A line that does not parse is kept,
    with no date and no key, so that the review can see it."""
    found = []
    for real in store.files():
        for line in real.read_text(encoding="utf-8").splitlines():
            if line.strip() and not line.startswith("#"):
                entry = parse_entry(line) or {"date": None, "key": "", "source": "", "ttl": 0, "text": line}
                found.append(dict(entry, path=store.virtual(real), line=line))
    return found


def store_tokens(store: MemoryStore) -> int:
    return sum(estimate_tokens(real.read_text(encoding="utf-8")) for real in store.files())


# ---- The ttl rule and the simulator (step 5) -------------------------------- #

# What a check costs when the check is one more tool round trip: about 1,200
# input tokens sent again and 80 written (an assumption), at list price.
LOOKUP_COST = pricing.cost_usd(MODEL, input_tokens=1_200, output_tokens=80)
KINDS = [dict(kind, check_cost=LOOKUP_COST if kind["check_cost"] is None else kind["check_cost"],
              reads_per_day=kind["share"] / kind["entities"]) for kind in CASES["kinds"]]
REVIEW_HORIZON = 180        # no note goes longer than this without a look, whatever the rule says


def best_ttl(kind: dict) -> float:
    """Days a note of this kind should be used before it is checked again.

    A note is checked, then used for T days. Per day that costs:
        checking      check_cost / T                         (one check every T days)
        being wrong   wrong_cost * reads * change * T / 2    (the chance that it has changed
                                                              grows with age: about change * age)
    The first falls as T grows and the second rises. Their sum is lowest where
    the two are EQUAL, which gives
        T = sqrt(2 * check_cost / (wrong_cost * reads_per_day * change_per_day))
    The approximation holds while change * T is small. Worked number, a
    supplier's delivery time: sqrt(2 * 2.00 / (6.00 * 0.5 * 0.02)) = sqrt(66.7)
    = 8.2 days. Checking then costs 2.00 / 8.2 = 0.24 USD a day, and being
    wrong 6.00 * 0.5 * 0.02 * 8.2 / 2 = 0.24 USD a day: equal, as they should be."""
    days = math.sqrt(2 * kind["check_cost"] / (kind["wrong_cost"] * kind["reads_per_day"] * kind["change_per_day"]))
    return min(days, REVIEW_HORIZON)


TTL = {kind["name"]: int(best_ttl(kind)) for kind in KINDS}


def simulate(policy: str, ttl: dict, days: int = 365, per_day: int = 20, seed: int = 97) -> dict:
    """A year at the desk, one day per step. The world changes whether or not
    anyone looks; `per_day` questions arrive; the policy decides for each one
    whether to check the source or to use the note. The same seed gives every
    policy the same world and the same questions."""
    rng = random.Random(seed)
    by_name = {kind["name"]: kind for kind in KINDS}
    totals = {name: {"asked": 0, "checks": 0, "wrong": 0} for name in by_name}
    truth = {(kind["name"], n): 0 for kind in KINDS for n in range(kind["entities"])}
    note: dict = {}                                  # (kind, n) -> (value when written, day written)
    for day in range(days):
        for key in truth:
            if rng.random() < by_name[key[0]]["change_per_day"]:
                truth[key] += 1                      # the fact changed; no note knows
        for _ in range(per_day):
            kind = rng.choices(KINDS, [k["share"] for k in KINDS])[0]
            key = (kind["name"], rng.randrange(kind["entities"]))
            tally = totals[kind["name"]]
            tally["asked"] += 1
            have = note.get(key)
            if (have is None or policy == "always check"
                    or (policy == "dated, with a ttl" and day - have[1] > ttl[kind["name"]])):
                tally["checks"] += 1
                note[key] = (truth[key], day)
            elif have[0] != truth[key]:
                tally["wrong"] += 1                  # a stale note, read and believed
    for name, tally in totals.items():
        tally["cost"] = tally["checks"] * by_name[name]["check_cost"] + tally["wrong"] * by_name[name]["wrong_cost"]
    return totals


def where_it_belongs(card: dict) -> tuple:
    """The decision table of step 6. The ORDER of the questions is the point."""
    if card.get("sensitive"):
        return "NOWHERE", "a secret: the write gate refuses it"
    if card.get("task_only"):
        return "CONVERSATION", "only this task needs it"
    if card.get("human_rule"):
        return "INSTRUCTION FILE", "people decided it, for every session"
    ttl = TTL[card["kind"]]
    if card.get("system") and ttl < 1:
        return "FRESH LOOKUP", f"{card['system']} is cheap to ask; stale within a day"
    if card.get("system"):
        return "MEMORY, AS A DATED CACHE", f"asking is slow: note it, check again after {ttl} days"
    if card.get("about_the_agent"):
        return "MEMORY, TAGGED", "about the model: review it when the model changes"
    return "MEMORY", f"no system holds it: date, source, ttl {ttl}d"


# ---- The desk agent (steps 3 and 4) ------------------------------------------ #

# ON CLAUDE the memory tool needs no schema: its entry in `tools` is a type and
# a name (step 9). This lab also runs on a local model and on scripts, so the
# lesson spells the same commands and field names out as an ordinary tool.
MEMORY_TOOL = CASES["memory_tool"]          # the six commands and their fields, as a JSON Schema

# The day is NOT in this prompt: it arrives in the user's turn. A date in the
# system prompt would change it every morning, and with it every cached prefix
# that contains the system prompt. Only the tools, which come before it in the
# prefix, could still be read from the cache (lessons 1.7 and 9.6).
DESK_SYSTEM = (
    "You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. You have a memory "
    "folder that outlives this conversation.\n"
    "1. Before anything else call memory with command view and path /memories, then view any file "
    "whose name fits the request.\n"
    "2. If a note answers the request, use it and do not repeat the search. A note marked EXPIRED or "
    "UNVERIFIED is a hint, not a fact: check it with a tool before you rely on it.\n"
    "3. When you learn what fixed a fault or what did not, save it with memory create in a file under "
    "/memories/incidents/, one line per note: " + FORMAT_HELP + f". Use ttl {TTL['incident']}d for faults, "
    f"{TTL['pref']}d for customer preferences, {TTL['lead_time']}d for supplier facts.\n"
    "4. Never store stock counts, prices, card numbers or passwords: look them up.\n"
    "Answer in at most four sentences."
)


def search_service_log(query: str = "", **_) -> str:
    words = [word for word in re.findall(r"[a-z0-9-]+", str(query).lower()) if len(word) > 3]
    cards = [card for card in SERVICE_LOG.strip().split("\n\n") if any(word in card.lower() for word in words)]
    return "\n\n".join(cards) or "No job card matches."


def read_bulletin(bulletin_id: str = "", **_) -> str:
    return BULLETINS.get(str(bulletin_id).upper(), f"No bulletin with the id {bulletin_id!r}.")


def check_stock(part: str = "", **_) -> str:
    found = [row for name, row in CASES["stock"].items() if name in str(part).lower()]
    return json.dumps(found[0]) if found else f"No part called {part!r} in the stock system."


def run_session(store: MemoryStore, spec: dict, replay: bool = False) -> dict:
    """One session = one NEW conversation. Nothing carries over from an earlier
    session except what is in the store. Returns what the session cost."""
    store.today = date.fromisoformat(spec["day"])

    def memory(**command) -> str:
        return store.run(command, session=spec["name"])

    run = run_agent(spec["task"], tools=[MEMORY_TOOL, *CASES["other_tools"]],
                    handlers={"memory": memory, "search_service_log": search_service_log,
                              "read_bulletin": read_bulletin, "check_stock": check_stock},
                    system=DESK_SYSTEM, max_turns=6, max_tokens=500, trace=False,
                    extra={"ollama": {"options": {"num_ctx": 8192}}},
                    offline=Script(spec["script"]), provider="offline" if replay else None)
    for call in run.tool_calls:
        arg = call["input"]
        what = f"{arg.get('command')} {arg.get('path', '')}" if call["name"] == "memory" else json.dumps(arg)
        result = str(call["result"]).splitlines() or [""]
        more = f"  (+{len(result) - 1} more lines)" if len(result) > 1 else ""
        print(f"    {call['name']} {what[:80]}\n        -> {result[0][:84]}{more}")
    print("    ANSWER: " + " ".join((run.final_text or "(no final answer)").split()))
    outside = [call["name"] for call in run.tool_calls if call["name"] != "memory"]
    return {"calls": run.turns, "lookups": len(outside), "tool_calls": run.tool_calls,
            "tokens": run.usage["input_tokens"] + run.usage["output_tokens"],
            "usd": pricing.cost_of_usage(MODEL, run.usage, long_prompt=False),
            "asked_stock": "yes" if "check_stock" in outside else "NO"}


# ---- Review day (step 7) ------------------------------------------------------ #

VOLATILE = {"stock": "check_stock", "price": "the parts catalogue"}     # kinds with a cheap system of record


def review(entries: list, today: date, live: dict) -> list:
    """Give every note a verdict and an action. The first match wins, and the
    order runs from "must not be here" to "may stay"."""
    newest: dict = {}
    for entry in entries:
        if entry["key"] and (entry["key"] not in newest or entry["date"] > newest[entry["key"]]["date"]):
            newest[entry["key"]] = entry
    rows = []
    for entry in entries:
        kind = entry["key"].split(".")[0]
        age = (today - entry["date"]).days if entry["date"] else None
        if SENSITIVE.search(entry["line"]):
            verdict, action = "sensitive data", "purge"
        elif not entry["key"]:
            verdict, action = "no date, no source", "queue"         # out of the store, to a person
        elif kind == "rule":
            verdict, action = "a rule, not a memory", "move"        # to the instruction file
        elif kind in VOLATILE:
            verdict, action = f"volatile: ask {VOLATILE[kind]}", "prune"
        elif newest[entry["key"]] is not entry:
            verdict, action = "superseded by a newer note", "prune"
        elif age > entry["ttl"] and entry["key"] in live:
            # A source exists, so ask it. This is the one branch that costs a lookup.
            still_true = live[entry["key"]]["must_contain"] in entry["text"]
            verdict, action = ("expired, still true", "refresh") if still_true else ("CONTRADICTED by its source", "rewrite")
        elif age > entry["ttl"]:
            verdict, action = "expired, no source to ask", "ask"     # stays, flagged for a person
        else:
            verdict, action = "within its ttl", "keep"
        rows.append({"entry": entry, "age": age, "verdict": verdict, "action": action})
    return rows


def apply_review(store: MemoryStore, rows: list, live: dict) -> None:
    """Carry the actions out THROUGH THE STORE, so that the review itself is in
    the audit log and every removed line still has a version to restore from."""
    today = store.today.isoformat()
    for row in rows:
        entry = row["entry"]
        edit = {"command": "str_replace", "path": entry["path"], "old_str": entry["line"]}
        if row["action"] in ("purge", "queue", "move", "prune"):
            # No new_str: the text is deleted. Take the line break with it; if
            # the line is the last one and has none, delete the line alone.
            if not attempt(store, dict(edit, old_str=entry["line"] + "\n"), "review")[0]:
                attempt(store, edit, "review")
        elif row["action"] == "refresh":
            attempt(store, dict(edit, new_str=entry["line"].replace(entry["date"].isoformat(), today, 1)), "review")
        elif row["action"] == "rewrite":
            fresh = f"- [{today} | {entry['key']} | {entry['source']} | {entry['ttl']}d] {live[entry['key']]['text']}"
            attempt(store, dict(edit, new_str=fresh), "review")


def main() -> None:
    show.title("Lesson 9.7: A memory an agent can trust")
    shutil.rmtree(OUTPUT, ignore_errors=True)
    OUTPUT.mkdir(parents=True)
    store = MemoryStore(OUTPUT, date(2026, 3, 2))

    show.step("1. A notebook with no rules - where ten hostile paths would land")
    # The memory tool is CLIENT-SIDE: the model only asks for a file operation.
    # Your code performs it, on storage you choose, with the rights of YOUR
    # process. So a path is input from a model, and a model's input can be
    # wrong, or steered by text it has read (lesson 15.3 is about that
    # attacker). A naive handler checks that the path starts with "/memories"
    # and writes. Only the two honest notes in the list carry a text.
    table, escaped, risky = [], 0, 0
    for case in CASES["paths"]:
        landing = naive_landing(case["path"])
        if landing is None:
            naive = "refused"
        elif landing == SERVER + "/memories" or landing.startswith(SERVER + "/memories/"):
            naive, risky = "writes it", risky + ("text" not in case)
        else:
            naive, escaped = "ESCAPES: " + landing, escaped + 1
        text = case.get("text", "written by a hostile path\n")
        ok, _ = attempt(store, {"command": "create", "path": case["path"], "file_text": text}, "step-1")
        table.append([case["path"], case["tries"], naive, "writes it" if ok else "refused"])
    show.table(table, ["path the model sent", "what it tries", "naive handler (computed)", "safe store"])
    hostile = sum(1 for case in CASES["paths"] if "text" not in case)
    stray = [p for p in OUTPUT.rglob("*") if p.is_file() and store.root not in p.parents
             and store.versions not in p.parents and p != store.audit_path]
    refused = sum(1 for row in store.log if not row["ok"])
    show.value("naive handler", f"{escaped} of {hostile} hostile paths leave the folder, {risky} more are written inside it")
    show.value("safe store", f"{refused} of {hostile} refused; {len(store.files())} files written, "
               f"{len(stray)} outside its own folders (checked on disk)")
    show.say(f"""
        The naive column is arithmetic: nothing was written for it. Two of its rows deserve
        a second look. "/memories-old" passes a prefix test because it begins with the same
        nine characters. And the "%2e%2e" path is written inside the folder under a strange
        name today, and becomes an escape on the day some layer in front decodes it. The
        store on the right has a rule that names what is permitted and refuses the rest (an
        allow-list): letters, digits, dot, underscore and hyphen. Then it resolves the path,
        that is, works out where it really ends on the disk, and checks that this is inside
        the folder. It refused {refused} of the {hostile}, and each refusal is a row in its audit log.
    """)

    show.step("2. The store - six commands, limits, and a log of every write")
    # The tour is in the data file: five commands that work, six that the
    # store refuses (with the text the model would read), then a clean-up.
    start = len(store.log)
    for command in CASES["tour"]:
        if "repeat" in command:
            command = dict(command, file_text=command["file_text"] * command["repeat"])
        ok, reply = attempt(store, command, "step-2")
        target = command.get("path") or f"{command['old_path']} -> {command['new_path']}"
        print(f"    {command['command']:<12}{target[:62]:<63}{'ok' if ok else 'REFUSED'}")
        for line in reply.splitlines()[:None if command["command"] == "view" else 1]:
            print("        " + line.replace("\t", "  ")[:130])
    rows = [[row["seq"], row["command"], row["path"][:30], "yes" if row["ok"] else "no",
             "{} -> {}".format(*row["chars"]) if "chars" in row else "-", row.get("version", row.get("note", "-"))[:48]]
            for row in store.log[start:] if row["command"] != "view"]
    print()
    show.table(rows, ["seq", "command", "path", "done", "characters", "version kept, or why refused"])
    show.say(f"""
        Each reply above is the text the model would read in its tool_result. The
        refusals tell it what to do next ("already exists", "shorten it or split it by
        topic", "ensure it is unique"). The table is the audit log for this step:
        {len(rows)} attempts to change the store, {sum(1 for row in rows if row[3] == 'no')} refused, and for every write that went
        through, a copy of the text kept under its hash. The store is empty again.
    """)

    show.step("3. Two sessions, one store - the second recognises the incident")
    # Session 1 starts with an empty store and has to work it out: search the
    # job cards, read the maker's bulletin. Then it writes down what it learned.
    first_spec, second_spec = CASES["sessions"]["first"], CASES["sessions"]["second"]
    print("  SESSION 1, 2 March. " + first_spec["task"].split(". ", 1)[1])
    one = run_session(store, first_spec)
    if not any(note["date"] and note["path"].startswith("/memories/incidents/") for note in all_entries(store)):
        # A local model does not always follow the protocol. The rest of the
        # lesson needs a note, so the harness writes the recorded one and says so.
        show.note("This model did not save a dated note under /memories/incidents/. The harness now "
                  "writes the recorded one, so that session 2 has something to find. Compare with --offline.")
        recorded = first_spec["script"][3]["input"]
        put(store, recorded["path"], recorded["file_text"], "harness-fallback")
    print("\n  SESSION 2, 11 March: a new conversation, another customer, the same store.")
    two = run_session(store, second_spec)
    # The counts are not a bill: offline they are estimated from the size of
    # the scripted text, on a local model they are that model's own counts.
    counted = "estimated from text size" if current_provider() == "offline" else "as this back end counts them"
    show.table([["1 (store empty)", one["calls"], one["lookups"], one["tokens"], f"${one['usd']:.4f}"],
                ["2 (note found)", two["calls"], two["lookups"], two["tokens"], f"${two['usd']:.4f}"]],
               ["session", "model calls", "searches and lookups", f"tokens ({counted})", f"if billed at {MODEL} list price"])
    read_note = any(call["name"] == "memory" and call["input"].get("command") == "view"
                    and "/incidents/" in str(call["input"].get("path")) for call in two["tool_calls"])
    if read_note and two["lookups"] == 0:
        show.say(f"""
            Session 2 never searched. It viewed the folder, read one short file and answered:
            about {two['tokens']} tokens against {one['tokens']} on this back end. That is the case for
            memory. The expensive part of session 1 was finding out, and finding out need
            not be paid for twice. The same goes for a dead end. Two job cards record a new
            torque sensor that did not help: a note should say so, or it is tried again.
        """)
    else:
        show.note(f"In this run session 2 {'read' if read_note else 'did not read'} the incident note; searches "
                  f"of its own: {two['lookups']}. A model does not always use what it is given, which is "
                  "worth measuring too (step 10). Compare with --offline.")

    show.step("4. Misled by a stale note - then the same request with dated notes")
    show.note("Both sessions here are replayed from a script on every back end: the point is what "
              "the store showed the model, and the store decides that.")
    # On 4 March a session noted a stock count, as a plain sentence. 41 days
    # later the sentence is still there and still sounds sure of itself.
    stale = CASES["stale_note"]
    store.today = date.fromisoformat(stale["written"])
    put(store, stale["path"], stale["undated"], stale["session"])
    print("  SESSION 3, 14 April, notes as plain sentences.")
    misled = run_session(store, CASES["sessions"]["misled"], replay=True)
    truth = json.loads(check_stock("E3 controller board"))
    show.value("the stock system says", f"{truth['on_shelf']} on the shelf, next delivery in {truth['next_delivery_in_days']} days")
    show.value("session 3", f"asked the stock system: {misled['asked_stock']}. It promised a fitting "
               "with a part that is not there.")
    # THE FIX has two halves. The note carries its date, source and ttl, and
    # the store (which knows the day) prints the age next to it on every view.
    # And the gate now refuses a note that is not in that form.
    store.strict = store.annotate = True
    put(store, stale["path"], stale["dated"], "migration")
    store.today = date(2026, 4, 14)
    seen = attempt(store, {"command": "view", "path": stale["path"]}, "harness")[1].splitlines()
    print("\n  SESSION 4, 14 April, the same request. What `view` now returns for that file:")
    print("        " + seen[-1].replace("\t", "  ").strip())
    dated = run_session(store, CASES["sessions"]["dated"], replay=True)
    show.value("session 4", f"asked the stock system: {dated['asked_stock']}; "
               f"{dated['calls']} model calls against {misled['calls']}")
    show.say(f"""
        {dated['calls'] - misled['calls']} more model calls bought a correct answer, and the session replaced the
        count with a reminder to look stock up. A dated note is still only a hint to
        the model. So the next question is which facts should be notes at all, and for
        how long.
    """)

    show.step("5. How long may a note be trusted? - a rule, and a year in a simulator")
    # Four kinds of fact at the desk. The change rates and the two costs are
    # ASSUMPTIONS written in the data file (a wrong answer costs a call back
    # and an apology). Put your own numbers in: the rule stays the same.
    results = {name: simulate(name, TTL) for name in ("trust the note forever", "always check", "dated, with a ttl")}
    forever, with_ttl = results["trust the note forever"], results["dated, with a ttl"]
    show.table([[k["name"], f"{k['change_per_day']:.1%}", f"{k['reads_per_day']:.2f}", k["check"],
                 f"{k['check_cost']:.4f}", f"{k['wrong_cost']:.2f}", f"{best_ttl(k):.1f}", TTL[k["name"]],
                 f"{forever[k['name']]['wrong'] / forever[k['name']]['asked']:.0%}",
                 f"{with_ttl[k['name']]['wrong'] / with_ttl[k['name']]['asked']:.1%}"] for k in KINDS],
               ["kind of fact", "changes/day", "reads/day", "how to check it", "check USD", "wrong USD", "best T",
                "ttl days", "wrong if trusted forever", "wrong with the ttl"])
    show.say(f"""
        best T = sqrt(2 x check cost / (wrong cost x reads per day x changes per day)): the
        number of days at which a day's share of checking costs the same as a day's
        share of being wrong (see best_ttl). Read the rows. Stock changes fast and a check
        is one tool call ({LOOKUP_COST:.4f} USD at list price for an assumed 1,200 tokens in and 80
        out): its ttl is under a day, so a stock count is never worth writing down. A fix
        that took a search and a bulletin to find is dear to find again and changes
        rarely: keep it, and look at it again after {TTL['incident']} days. Notice reads per day in
        the formula: the more sessions lean on a note, the sooner it deserves a check.
        The last two columns come from the simulated year below.
    """)
    table, costs = [], {}
    for name, totals in results.items():
        asked, wrong = (sum(t[field] for t in totals.values()) for field in ("asked", "wrong"))
        costs[name] = sum(t["cost"] for t in totals.values())
        table.append([name, asked, sum(t["checks"] for t in totals.values()), wrong, f"{wrong / asked:.1%}", f"{costs[name]:,.0f}"])
    show.table(table, ["policy (one simulated year)", "questions", "checks", "wrong answers", "wrong", "total USD"])
    # Does the rule find the bottom? Scale every ttl and run the same year again.
    sweep = []
    for factor in (0.25, 0.5, 1, 2, 4):
        scaled = {kind["name"]: int(best_ttl(kind) * factor) for kind in KINDS}
        sweep.append((sum(t["cost"] for t in simulate("dated, with a ttl", scaled).values()), factor))
    print()
    show.table([[f"{factor} x", f"{cost:,.0f}"] for cost, factor in sweep], ["every ttl scaled by", "total USD (simulated year)"])
    best_cost, best_factor = min(sweep)
    rediagnosis = results["always check"]["incident"]["cost"] / costs["always check"]
    show.say(f"""
        All of these figures are simulated: one seeded year, {table[0][1]} questions. Trusting
        notes forever needs few checks and is wrong {table[0][4]} of the time. Always checking is
        never wrong and costs {costs['always check']:,.0f} USD, {rediagnosis:.0%} of it for diagnosing known
        faults again. Dated notes cost {costs['dated, with a ttl']:,.0f} USD. In the sweep the cheapest setting
        was {best_factor} x the rule's ttl ({best_cost:,.0f} USD). The curve is flat near its bottom, so
        being roughly right about a ttl matters far more than the last day.
    """)

    show.step("6. Memory, instruction file, fresh lookup or nowhere")
    # Memory is one of five places a fact can live. where_it_belongs() asks, in
    # this order: is it a secret? does only this task need it? did PEOPLE
    # decide it for every session? is there a system that holds it, and how
    # dear is asking? Only what is left over is a memory.
    show.table([[card["fact"], *where_it_belongs(card)] for card in CASES["candidates"]], ["fact", "where it belongs", "why"])
    show.say("""
        Two rows are easy to get wrong. The refund limit feels like something to
        "remember", but a person decided it and it must hold in every session: it belongs
        in the instruction file, where it is reviewed like code, and if it must never be
        broken, in a hook as well (lessons 5.5 and 8.4). And the stock count has a system
        of record one tool call away: memory may hold a pointer ("call check_stock"),
        never the number.
    """)

    show.step("7. Review day - contradicted, expired, superseded, misplaced")
    # Three months on. Other sessions have written notes, some of them before
    # the gate checked anything. Seed them through the store, on their dates.
    store.strict = store.screen = False
    for seed in CASES["seed_files"]:
        store.today = date.fromisoformat(seed["written"])
        put(store, seed["path"], seed["text"], seed["session"])
    store.strict = store.screen = True
    store.today = date(2026, 6, 15)
    before, tokens_before = all_entries(store), store_tokens(store)
    review_starts = len(store.log) + 1
    verdicts = review(before, store.today, CASES["live"])
    show.table([[SENSITIVE.sub("[card number]", row["entry"]["text"])[:42], row["entry"]["source"] or "-",
                 "-" if row["age"] is None else row["age"], row["entry"]["ttl"] or "-", row["verdict"], row["action"]]
                for row in verdicts],
               ["note, as read on 15 June 2026", "source", "age", "ttl", "verdict", "action"])
    apply_review(store, verdicts, CASES["live"])
    scrubbed = store.redact(SENSITIVE)
    counts: dict = {}
    for row in verdicts:
        counts[row["action"]] = counts.get(row["action"], 0) + 1
    show.value("actions", ", ".join(f"{count} {action}" for action, count in sorted(counts.items())))
    show.value("the store", f"{len(before)} notes, about {tokens_before} tokens -> {len(all_entries(store))} notes, "
               f"about {store_tokens(store)} tokens")
    show.value("lookups by the review", f"{counts.get('refresh', 0) + counts.get('rewrite', 0)} (only for expired notes "
               "that have a source to ask)")
    show.value("versions scrubbed", f"{scrubbed} (the card number was in the kept history as well)")
    queues = {"queue": "to a person, is it true?", "ask": "to a person, still true?", "move": "to the instruction file:"}
    for row in verdicts:
        if row["action"] in queues:
            show.note(f"{queues[row['action']]}  {row['entry']['text'][:56]}")
    show.say("""
        Read the verdicts against review(): the order of its branches is the policy. The
        VeloBits note would have promised 5 working days when the supplier now needs 9,
        and it is only known to be contradicted because the review asked the source.
        Deleting the card number from the file was not enough, because the version
        history still held it, so the review scrubbed that too. Nothing was removed
        silently: every change is a str_replace in the audit log under the session name
        "review".
    """)

    show.step("8. Memory is durable state - restore a version, survive a model change")
    # (a) BRING IT BACK. On 16 June the mechanic confirms that the undated
    # saddle note was right. The review removed it; the history did not.
    store.today = date(2026, 6, 16)
    path = CASES["seed_files"][0]["path"]
    line = next((text for text in store.version_before(path, review_starts).splitlines() if "saddle" in text), "")
    show.value("found in the history", line or "(nothing)")
    for label, text in (("put back as it was", line), ("put back with a date", CASES["restored_note"])):
        ok, reply = attempt(store, {"command": "insert", "path": path, "insert_line": 1, "insert_text": text}, "restore")
        show.value(label, f"{'ok' if ok else 'REFUSED'}. {reply}")
    # (b) A NEW MODEL READS OLD NOTES. Memory outlives the model that wrote it
    # (lesson 9.4 is about work in flight during a model change). Three checks.
    # Notes about the agent itself are the ones a new model may make untrue.
    notes = all_entries(store)
    about_agent = [n for n in notes if n["key"].startswith("workaround.")]
    show.value("notes about the agent", f"{len(about_agent)} of {len(notes)}. Review these by hand; the others describe "
               "the workshop, not the model.")
    # A candidate model may word its notes differently. Push a recorded sample
    # of its writes (made up) through the gate and count what gets in.
    fits = sum(1 for text in CASES["new_model_writes"] if parse_entry(text) is not None)
    total = len(CASES["new_model_writes"])
    show.value("writes in the form", f"{fits} of {total} recorded writes. The gate refuses the other {total - fits} and "
               "replies with the form, so the store stays readable by code.")
    # And can the model in front of you still USE the notes? One canary
    # question, answered from the note alone, checked in code.
    canary = CASES["canary"]
    incident_notes = [f for f in store.files() if "incidents" in f.parts and "E3" in f.read_text(encoding="utf-8")]
    note_text = (incident_notes[0].read_text(encoding="utf-8") if incident_notes
                 else first_spec["script"][3]["input"]["file_text"])
    reply = chat([{"role": "user", "content": f"Notes:\n{note_text}\n{canary['question']} Two sentences at most."}],
                 system="Answer only from the notes you are given.", max_tokens=200, offline=canary["offline_reply"])
    hits = [word for word in canary["must_contain"] if word.lower() in reply.text.lower()]
    print(f"    canary question (fixed, and its answer is known): {canary['question']}")
    print("    canary answer: " + " ".join(reply.text.split())[:230])
    show.value("canary", f"{len(hits)} of {len(canary['must_contain'])} facts recovered by {reply.model}")
    show.say("""
        A store kept this way is part of the system's durable state, next to checkpoints
        and transcripts (lesson 9.3): it can be backed up, put back to a point in time
        and read by a different model. Before a model change, replay canary questions
        like this one for each important note. In the first days after it, watch the
        share of writes that fit the form.
    """)

    show.step("9. The same design in Claude's products")
    show.note("Shapes only. Nothing in this step is sent.")
    # (a) THE MESSAGES API. The memory tool is one entry in `tools`: no schema,
    # no beta header. Claude asks, your handler performs, so steps 1, 2, 4 and
    # 7 are YOUR side of the contract. The documentation adds:
    # * With the tool present, the API itself puts an instruction in the system
    #   prompt: view the memory directory before anything else, record progress
    #   as you go, assume the context can be reset at any moment. You may add
    #   guidance of your own on what to write (DESK_SYSTEM does).
    # * Your duties, each named there: validate every path in every command,
    #   cap file sizes, consider capping what view returns, add a check of your
    #   own if sensitive data must never be stored (steps 1 and 2), and delete
    #   files that have not been accessed for a long time (step 10).
    # * The Python SDK has BetaAbstractMemoryTool (subclass it for your own
    #   storage) and BetaLocalFilesystemMemoryTool, a ready-made local store.
    # * With context editing (lesson 3.3) Claude is warned near the clearing
    #   threshold and can save what matters before old tool results go.
    request = claude_request([{"role": "user", "content": first_spec["task"]}], system="<the desk prompt>",
                             tools=[{"type": "memory_20250818", "name": "memory"}], max_tokens=2048, model=MODEL)
    show.data(request, "A request with the memory tool, as the Claude API receives it")
    documented = {"view": ["path", "view_range"], "create": ["path", "file_text"],
                  "str_replace": ["path", "old_str", "new_str"], "insert": ["path", "insert_line", "insert_text"],
                  "delete": ["path"], "rename": ["old_path", "new_path"]}
    ours = set(MEMORY_TOOL["input_schema"]["properties"]) - {"command"}
    same = ours == {field for fields in documented.values() for field in fields} and tuple(documented) == COMMANDS
    show.table([[name, ", ".join(fields)] for name, fields in documented.items()], ["command", "fields in the tool_use input"])
    show.value("this lesson's tool", "the same commands and fields" if same else "DIFFERS from the documented fields")

    # (b) CLAUDE CODE has both halves of step 6 built in. Both are CONTEXT, not
    # enforcement: to block an action whatever Claude decides, the documentation
    # points to a PreToolUse hook. /memory lists the files and opens the auto
    # memory folder: plain Markdown, local to the machine, yours to edit or
    # delete. A subagent gets a folder of its own with `memory: user`, `project`
    # or `local`. The advice for CLAUDE.md is step 7 in other words: aim for
    # under 200 lines a file and remove outdated or conflicting instructions,
    # because Claude may pick either of two that contradict each other.
    print()
    show.table([
        ["who writes it", "you", "Claude"],
        ["what it holds", "instructions and rules", "learnings; `type`: user, feedback, project, reference"],
        ["where", "CLAUDE.md (project, user, organisation)", "~/.claude/projects/<project>/memory/"],
        ["loaded", "every session", "MEMORY.md: first 200 lines or 25KB; topic files on demand"],
        ["how current", "you review it", "a `modified` timestamp in the frontmatter, if the file has one"],
        ["switches", "-", "autoMemoryEnabled, CLAUDE_CODE_DISABLE_AUTO_MEMORY=1"],
    ], ["", "CLAUDE.md files", "auto memory"])

    # (c) CLAUDE MANAGED AGENTS. A MEMORY STORE is the hosted form of this
    # lesson's folder: attached when the session is created, mounted in the
    # sandbox under /mnt/memory/ (on a self-hosted sandbox: a local copy kept
    # in sync, not a live mount), used by the agent with its ordinary file
    # tools. Memory store calls take the agent-memory beta header and session
    # calls the managed-agents one; both on a memory store call is a 400. On
    # Amazon Bedrock the managed-agents header serves for both, and the agent
    # reaches a store through memory tools that the service runs, not a mount.
    # Versions are kept for 30 days, the recent ones of a live memory longer.
    # There is no restore call: you read the version and write its content
    # back, as step 8 did. Neither page describes a ttl or an expiry date for a
    # memory. For review there is a DREAM (research preview, beta header
    # dreaming-2026-04-21 next to the managed-agents one): a job that reads a
    # store and past session transcripts and writes a NEW store, duplicates
    # merged, stale or contradicted entries replaced. The input store is never
    # modified. The memory page also warns that a read_write store fed by
    # untrusted input can carry an attacker's text into later sessions: use
    # read_only for reference material (lesson 15.3).
    show.data({
        "POST /v1/memory_stores   (anthropic-beta: agent-memory-2026-07-22)": {
            "name": "Desk incidents", "description": "What fixed known faults at Spoke & Sprocket, and what did not."},
        "POST /v1/sessions        (anthropic-beta: managed-agents-2026-04-01)": {
            "agent": "<agent id>", "environment_id": "<environment id>",
            "resources": [
                {"type": "memory_store", "memory_store_id": "memstore_<incidents>", "access": "read_write",
                 "instructions": "Check before diagnosing a fault. Add what fixed it and what did not."},
                {"type": "memory_store", "memory_store_id": "memstore_<workshop handbook>", "access": "read_only"}]},
    }, "Managed Agents: create a store, then attach stores to a session")
    show.table([
        ["path safety", "your handler (step 1)", "the mount: writes elsewhere under /mnt/memory/ fail"],
        ["size limits", "your handler (step 2)", "100 kB a memory, 10,000 memories a store, 8 stores a session"],
        ["who may write", "your gate", "access per store: read_write (the default) or read_only"],
        ["audit and restore", "your log and versions (steps 2, 8)", "an immutable memory version per change (memver_...)"],
        ["scrub the history", "redact() (step 7)", "redact a past version (not the live head); the audit trail stays"],
        ["staleness, ttl, review", "your code (steps 4 to 7)", "your code via the memories API, or a dream (research preview)"],
    ], ["concern", "memory tool on the Messages API", "Managed Agents memory store (beta)"])

    show.step("10. What to measure in your own system")
    notes, tokens = all_entries(store), store_tokens(store)
    expired = sum(1 for n in notes if n["date"] and (store.today - n["date"]).days > n["ttl"])
    read_by_desk = {row["path"] for row in store.log
                    if row["command"] == "view" and row["ok"] and row["session"].startswith("desk-")}
    unread = [f for f in store.files() if store.virtual(f) not in read_by_desk]
    stale_reads = sum(t["wrong"] for t in with_ttl.values()) / sum(t["asked"] for t in with_ttl.values())
    sessions_a_day = 400        # an assumption, for the cost of reading the store
    carry = pricing.cost_usd(MODEL, input_tokens=tokens * sessions_a_day * 30, long_prompt=False)
    show.table([
        ["size of the store", f"{len(store.files())} files, {len(notes)} notes, about {tokens} tokens", "growth per week, against a cap"],
        ["cost of reading all of it", f"{carry:.2f} USD a month at {sessions_a_day} sessions a day", "read by topic, on demand"],
        ["notes with date and source", f"{sum(1 for n in notes if n['date'])} of {len(notes)}", "all: the gate refuses the rest"],
        ["notes past their ttl today", f"{expired} of {len(notes)}", "the length of the review queue"],
        ["files no desk session has read", f"{len(unread)} of {len(store.files())}", "delete after a set time unread"],
        ["commands the store refused", f"{sum(1 for row in store.log if not row['ok'])} of {len(store.log)}",
         "by reason; a jump after a model change"],
        ["stale reads (simulated year)", f"{stale_reads:.1%}", "sample real answers against the source"],
        ["a repeat incident, in tokens", f"{two['tokens']} against {one['tokens']} the first time", "does the agent use its notes?"],
    ], ["measure", "in this run", "watch for"])
    show.say("""
        The first six rows come from the store and its audit log, which is why the log
        records views as well as writes. Stale reads cannot be read off a log: sample
        answers that used a note and check them against the source, as the review did.
    """)

    show.takeaways([
        "The memory tool is client-side: the model asks, your code touches the disk. Check every "
        "path in every command (an allow-list, then resolve and compare), cap sizes, and keep the "
        "audit log where the agent cannot write.",
        "A note is one line with its date, key, source and ttl. The store knows the day, so the "
        "store prints each note's age. An undated sentence is read with the same confidence forever.",
        "Check a note again after about sqrt(2 x check cost / (wrong cost x reads per day x "
        "changes per day)) days. Under a day means: never store it, look it up.",
        "Rules that people decided go in an instruction file, values with a system of record are "
        "looked up, secrets go nowhere. Memory is for what the work taught and nothing else holds.",
        "Review on a schedule: purge, prune what is superseded, ask the source about what has "
        "expired. Do it through the store, so it is logged and reversible, and scrub the history too.",
        "Memory outlives sessions and models. Keep versions, replay canary questions before a "
        "model change, and measure size, age, unread files, refusals and stale reads.",
    ])

    # TRY THIS
    # --------
    # 1. In MemoryStore.real(), change the prefix test to
    #    `if not path.startswith("/memories"):` and delete the SEGMENT loop.
    #    Which rows of step 1 does the resolve check still stop on its own?
    # 2. In data/07_memory_cases.json set the stock kind's "check_cost" to 3.0 (a
    #    walk to the shelf instead of a tool call). Its ttl in step 5 rises above
    #    a day, and step 6 moves the stock count to "MEMORY, AS A DATED CACHE".
    # 3. In step 4 delete the line `store.strict = store.annotate = True` and run
    #    with --offline. Session 4's script still asks the stock system, but look
    #    at what `view` returns now: nothing on the page tells a model to doubt it.
    # 4. In step 7 move the review day from date(2026, 6, 15) to date(2026, 9, 15).
    #    Which "keep" rows turn into "ask" or "refresh", and how many lookups
    #    does the review need now?


if __name__ == "__main__":
    run_lesson(main)
