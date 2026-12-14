"""
Lesson 16.1: Fan out safely - lanes, worktrees and merge order

WHAT YOU WILL LEARN
-------------------
* How to turn a change plan into parallel lanes: compare the files each task
  touches, and put tasks that share a file into one lane, one after the other.
* What a git worktree isolates for an agent session (files and a branch) and
  what it does not (databases, ports, caches), with both failures produced.
* The two kinds of conflict: textual, where git stops the merge, and semantic,
  where git merges cleanly and only a test notices that the result is wrong.
* Why the merge order has a price, and how to find the cheap order.
* How to work out the number of sessions one reviewer can carry, instead of
  starting as many as the machine allows.

WHY IT MATTERS
--------------
Starting five coding agents takes a minute. Getting five pieces of work back
into one working program is the real job, and it can cost more than the agents
saved: lost edits, merges that stop, a program that breaks although every
branch was green, and finished work that nobody has read. This lesson produces
each of them on a small repository, counts the damage, and removes it with
rules that code can check before the first session starts.

HOW TO RUN
----------
    python run.py 16.1                    your local model proposes the split, code checks it
    python run.py 16.1 --offline          scripted proposal, the same output every run
    python run.py 16.1 --provider claude  1 or 2 small Claude calls in step 3

WORDS USED
----------
session            one running coding agent with its own conversation.
lane               a list of tasks that one session does one after the other.
hot file           a file that almost every task touches, such as a changelog.
worktree           a second working folder of one git repository, with its own
                   files and its own branch.
textual conflict   two branches changed the same lines; git stops and asks.
semantic conflict  two branches merge cleanly and the combined program is wrong.
merge gate         the rule "main only moves when the tests pass on the merged code".
"""

import builtins
import fnmatch
import heapq
import itertools
import json
import math
import random
import shutil
import sqlite3
import sys
import types
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, Script, chat, run_lesson, show  # noqa: E402

# SOURCES (the product facts in steps 1, 4, 10 and 11 come from these pages)
#   https://code.claude.com/docs/en/worktrees           (--worktree, .worktreeinclude, what is shared)
#   https://code.claude.com/docs/en/agents              (the ways to run agents in parallel)
#   https://code.claude.com/docs/en/agent-view          (background sessions, claude --bg)
#   https://code.claude.com/docs/en/sub-agents          (isolation: worktree, the concurrency limit)
#   https://code.claude.com/docs/en/agent-teams         (file ownership, team size)
#   https://code.claude.com/docs/en/settings-reference  (worktree.baseRef and its neighbours)
#   https://code.claude.com/docs/en/commands            (/batch)
#   https://code.claude.com/docs/en/tools-reference     (how the Edit tool matches text)
#   https://git-scm.com/docs/git-worktree  and, beside it, git-merge and git-diff

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_16_1"     # files this lesson writes at run time
PLAN = json.loads((DATA / "01_plan.json").read_text(encoding="utf-8"))
SCRIPTED = json.loads((DATA / "01_model_replies.json").read_text(encoding="utf-8"))["replies"]
TASKS = {task["id"]: task for task in PLAN["tasks"]}
TEAM = PLAN["team"]
HOT = PLAN["hot_file"]

# THE REPOSITORY IS A DICT. A "tree" in this lesson is {path: text}: one version
# of every tracked file. The lesson does not call the git program, so it runs
# anywhere and prints the same thing every time. The merge below follows git's
# documented rule; the folders, the database and the test runs are real.


def load_repo() -> dict:
    """Read data/01_repo.txt, where each file starts with a line '=== <path>'."""
    parts = (DATA / "01_repo.txt").read_text(encoding="utf-8").split("=== ")[1:]
    return {path: body for path, _, body in (part.partition("\n") for part in parts)}


BASE = load_repo()


# --- Scripted agents: what each task changes ---

def edits_of(task: dict, with_hot_file: bool = False) -> list[dict]:
    """The edits of one task; with_hot_file=True adds the line that the team writes
    at the top of the changelog for every change."""
    edits = list(task["edits"])
    if with_hot_file:
        edits.append({"path": HOT, "old": ["# Changelog"],
                      "new": ["# Changelog", f"- {task['id']}: {task['title']}."]})
    return edits


def apply_edits(tree: dict, edits: list[dict]) -> dict:
    """Return a new tree with the edits applied. An edit replaces exact lines; an
    edit with no old lines adds text at the end of a file, or creates it."""
    tree = dict(tree)
    for edit in edits:
        old, new = "\n".join(edit["old"]) + "\n", "\n".join(edit["new"]) + "\n"
        text = tree.get(edit["path"], "")
        if not edit["old"]:
            tree[edit["path"]] = text + new
        elif old in text:
            tree[edit["path"]] = text.replace(old, new, 1)
        else:
            raise ValueError(f"the text to replace is not in {edit['path']}")
    return tree


def build(task_ids, tree: dict, with_hot_file: bool = False) -> dict:
    """The work of one session: its tasks, one after the other, on one tree."""
    for task_id in task_ids:
        tree = apply_edits(tree, edits_of(TASKS[task_id], with_hot_file))
    return tree


# --- Running the repository's own tests on a tree ---

def run_tests(tree: dict) -> list[str]:
    """Run every test function under tests/ and return one line per failure.

    The small repository is executed in memory, so any mixture of branches can be
    tested. The importer answers `from shop import rates` from THIS tree."""
    modules: dict = {}

    def importer(name, globals_=None, locals_=None, fromlist=(), level=0):
        return types.SimpleNamespace(**{item: load(item) for item in fromlist})

    def execute(path: str, module: types.ModuleType) -> None:
        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": importer}
        exec(compile(tree[path], path, "exec"), module.__dict__)    # our own data file

    def load(name: str) -> types.ModuleType:
        if name not in modules:
            modules[name] = types.ModuleType(f"shop.{name}")
            execute(f"shop/{name}.py", modules[name])
        return modules[name]

    failures = []
    for path in sorted(p for p in tree if p.startswith("tests/")):
        module = types.ModuleType(path)
        execute(path, module)
        for name, test in [item for item in vars(module).items() if item[0].startswith("test_")]:
            try:
                test()
            except Exception as error:      # noqa: BLE001 - broken code is a result here
                failures.append(f"{name}: {type(error).__name__}: {error}")
    return failures


# --- A three-way merge, small enough to read ---

def changes(base: list[str], side: list[str]) -> list[tuple]:
    """What one side did to the base: (first line, line after the last, new lines)."""
    return [(i1, i2, side[j1:j2])
            for tag, i1, i2, j1, j2 in SequenceMatcher(None, base, side, autojunk=False).get_opcodes()
            if tag != "equal"]


def merge_file(base: str, ours: str, theirs: str) -> str | None:
    """Merge two versions of one file, or None when they conflict.

    The rule git documents: what only one side changed is taken from that side;
    when both changed the same area, git does not choose for you. Changes that
    touch, with no unchanged line in between, count as the same area here. Only
    LINES are compared, never meaning. That is why step 7 can happen."""
    lines = base.splitlines()
    left, right = changes(lines, ours.splitlines()), changes(lines, theirs.splitlines())
    for a in left:
        for b in right:
            if a != b and a[0] <= b[1] and b[0] <= a[1]:
                return None
    merged = list(lines)
    unique = left + [change for change in right if change not in left]
    for start, end, new in sorted(unique, key=lambda c: c[0], reverse=True):
        merged[start:end] = new
    return "\n".join(merged) + "\n"


def merge_trees(base: dict, ours: dict, theirs: dict) -> tuple[dict, list[str]]:
    """Merge two versions of the whole repository: (merged tree, files in conflict)."""
    merged, conflicts = dict(ours), []
    for path in sorted(set(ours) | set(theirs)):
        versions = [tree.get(path, "") for tree in (base, ours, theirs)]
        text = merge_file(*versions)
        if text is None:
            conflicts.append(path)
        else:
            merged[path] = text
    return merged, conflicts


def changed_files(tree: dict, base: dict = BASE) -> list[str]:
    """What `git diff --name-only <base>` would list."""
    return sorted(path for path in set(tree) | set(base) if tree.get(path) != base.get(path))


# --- Lanes ---

def files_of(task: dict, with_hot_file: bool) -> set[str]:
    return set(task["files"]) | ({HOT} if with_hot_file else set())


def overlaps(with_hot_file: bool = False) -> dict:
    """{(task, task): files both of them touch}, for every pair that shares one."""
    return {(a, b): shared for a, b in itertools.combinations(TASKS, 2)
            if (shared := files_of(TASKS[a], with_hot_file) & files_of(TASKS[b], with_hot_file))}


def compute_lanes(with_hot_file: bool = False) -> list[list[str]]:
    """Group tasks so that no two lanes touch the same file.

    Sharing is followed through: T1 shares a file with T2 and another with T3, so
    all three belong together although T2 and T3 share nothing. (In graph words:
    the lanes are the connected components of the overlap graph.)"""
    group = {task_id: {task_id} for task_id in TASKS}
    for a, b in overlaps(with_hot_file):
        joined = group[a] | group[b]
        for member in joined:
            group[member] = joined
    order = list(TASKS)
    lanes = {tuple(sorted(members, key=order.index)) for members in group.values()}
    return [list(lane) for lane in sorted(lanes, key=lambda lane: order.index(lane[0]))]


def check_lanes(lanes: list[list[str]]) -> list[str]:
    """Compare a PROPOSED split with the plan. Empty list: the split is safe by files."""
    problems = []
    where: dict = {}
    for number, lane in enumerate(lanes):
        for task_id in lane:
            if task_id not in TASKS:
                problems.append(f"{task_id} is not in the plan")
            elif task_id in where:
                problems.append(f"{task_id} is in two lanes")
            else:
                where[task_id] = number
    problems += [f"{task_id} is in no lane" for task_id in TASKS if task_id not in where]
    for (a, b), shared in overlaps().items():
        if a in where and b in where and where[a] != where[b]:
            problems.append(f"{a} and {b} are in different lanes but both touch {', '.join(sorted(shared))}")
    return problems


def minutes(lane: list[str], kind: str) -> int:
    return sum(TASKS[task_id][f"{kind}_minutes"] for task_id in lane)


def lane_name(lane: list[str]) -> str:
    return TASKS[lane[0]]["slug"]


# --- Step 1: several sessions in one folder ---

def one_folder(sessions: int, whole_files: bool) -> dict:
    """Simulate sessions that all work in the SAME checkout.

    Tasks go in plan order to whichever session is free. whole_files=True: a
    session reads its files at the start and writes the complete files back at
    the end. False: it changes exact lines in the current files, one edit after
    another, spread over its working time."""
    free = [(0, number) for number in range(sessions)]
    events = []
    for position, task in enumerate(TASKS.values()):
        start, number = heapq.heappop(free)
        end = start + task["agent_minutes"]
        heapq.heappush(free, (end, number))
        edits = edits_of(task, with_hot_file=True)
        if whole_files:
            events.append((start, 2, position, "read", task, None))
        else:
            events += [(start + task["agent_minutes"] * (i + 1) / len(edits), 0, position, "edit", task, edit)
                       for i, edit in enumerate(edits)]
        events.append((end, 1, position, "finish", task, None))
    folder, held, red = dict(BASE), {}, 0
    for _, _, _, kind, task, edit in sorted(events, key=lambda e: e[:3]):
        if kind == "read":
            held[task["id"]] = dict(folder)
        elif kind == "edit":
            folder = apply_edits(folder, [edit])
        else:
            if whole_files:
                result = apply_edits(held[task["id"]], edits_of(task, with_hot_file=True))
                folder.update({path: result[path] for path in files_of(task, True) if path in result})
            # RED: the suite fails in the folder at the moment this session ends,
            # although its own change, applied alone to the base, passes.
            red += bool(run_tests(folder)) and not run_tests(build([task["id"]], BASE))
    # INTACT: every line that the task wrote is still there at the end.
    intact = [task_id for task_id, task in TASKS.items()
              if all(line in folder.get(edit["path"], "").splitlines()
                     for edit in task["edits"] for line in edit["new"])]
    in_log = sum(f"- {task_id}:" in folder[HOT] for task_id in TASKS)
    return {"intact": intact, "log": in_log, "red": red, "failures": run_tests(folder)}


# --- Step 3: a model proposes the split ---

SPLIT_SYSTEM = (
    "You plan parallel work for a small software team. You get a list of tasks with the files each "
    "task touches. Group the tasks into lanes. One coding session works through one lane, and the "
    "lanes run at the same time. Two tasks that touch the same file must be in the same lane. Every "
    "task belongs to exactly one lane. Prefer many small lanes when the files allow it. In `watch`, "
    "list pairs of tasks in DIFFERENT lanes where one changes something the other relies on, although "
    "they share no file: `first` is the task that should be merged first.")
TEXT = {"type": "string"}
SPLIT_SCHEMA = {
    "type": "object", "required": ["lanes", "watch"], "additionalProperties": False,
    "properties": {
        "lanes": {"type": "array", "items": {
            "type": "object", "required": ["name", "tasks"], "additionalProperties": False,
            "properties": {"name": TEXT, "tasks": {"type": "array", "items": TEXT}}}},
        "watch": {"type": "array", "items": {
            "type": "object", "required": ["first", "then", "reason"], "additionalProperties": False,
            "properties": {"first": TEXT, "then": TEXT, "reason": TEXT}}}}}


def parse_split(text: str) -> tuple[list[list[str]], list[dict]]:
    """Read lanes and the watch list from a reply. Whatever does not have the agreed
    shape is skipped, never an exception: the checker will name the gap."""
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
        lanes = [[str(task_id) for task_id in lane["tasks"]] for lane in data["lanes"] if lane["tasks"]]
    except (ValueError, TypeError, KeyError):
        return [], []
    pairs = data.get("watch") if isinstance(data.get("watch"), list) else []
    return lanes, [pair for pair in pairs if isinstance(pair, dict)
                   and str(pair.get("first")) in TASKS and str(pair.get("then")) in TASKS]


def propose_split(rounds: int = 2) -> tuple[list[list[str]] | None, list[dict]]:
    """Ask, check, send the problems back, ask again. Returns the split when the
    checker accepts one (else None), and the last watch list."""
    plan_text = "\n".join(f"{task_id}: {task['title']}\n    files: {', '.join(task['files'])}"
                          for task_id, task in TASKS.items())
    messages = [{"role": "user", "content": f"The plan:\n{plan_text}\n\nPropose the lanes."}]
    script, watch = Script([json.dumps(reply) for reply in SCRIPTED]), []
    for number in range(1, rounds + 1):
        reply = chat(messages, system=SPLIT_SYSTEM, output_schema=SPLIT_SCHEMA, max_tokens=1500,
                     effort="low", offline=script)
        lanes, watch = parse_split(reply.text)
        problems = check_lanes(lanes) if lanes else ["the reply could not be read as lanes"]
        show.value(f"round {number}", f"{reply.provider} ({reply.model}) proposes {len(lanes)} lanes: "
                   + " | ".join(" ".join(lane) for lane in lanes[:9]))
        for problem in problems[:8]:
            show.note(f"checker: {problem}")
        if not problems:
            show.note("checker: every task is placed once, and no file belongs to two lanes.")
            return lanes, watch
        if not lanes:
            break                       # nothing to correct: the caller has the computed lanes
        # Name each problem. "Try again" leaves the model to guess what was wrong.
        messages += [reply.as_message(), {"role": "user", "content": "A program checked your lanes and found:\n- "
                     + "\n- ".join(problems) + "\nReturn the complete corrected answer."}]
    return None, watch


# --- Steps 4 and 5: folders, ignored files, shared resources ---

def write_tree(folder: Path, tree: dict) -> None:
    for path, text in tree.items():
        target = folder / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")


def read_env(folder: Path) -> dict | None:
    """The settings the workshop tools start with, or None when there is no .env."""
    if not (folder / ".env").exists():
        return None
    lines = (folder / ".env").read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line)


def lane_env(name: str, number: int) -> dict:
    """Settings that are different for every lane BY CONSTRUCTION: derived from the
    lane's name and number, so nobody has to remember to change them."""
    return {"DATABASE": f"~/spoke/workshop_dev_{name}.db", "PORT": str(8100 + number),
            "CACHE_DIR": f"~/spoke/cache/{name}"}


NEW_DATABASE = ["DROP TABLE IF EXISTS jobs",
                "CREATE TABLE jobs (id INTEGER, minutes INTEGER, rate_pence INTEGER)",
                "INSERT INTO jobs VALUES (1, 60, 4800), (2, 30, 4800)"]


def use_database(env: dict, *statements: str) -> str:
    """Run statements on the database that these settings point at. Returns the
    first value of the last one, or the error as text. '~/spoke' is a folder in
    this lesson's output folder."""
    path = OUTPUT / "home" / env["DATABASE"].split("/")[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        for statement in statements:
            row = db.execute(statement).fetchone()
        db.commit()
        return str(row[0]) if row else "done"
    except sqlite3.Error as error:
        return f"{type(error).__name__}: {error}"
    finally:
        db.close()


# --- Steps 7 and 8: what a set of merged lanes breaks, and what an order costs ---

def merge_lanes(names, trees: dict) -> dict:
    """Merge these lanes into the base, one after the other."""
    main_tree = dict(BASE)
    for name in names:
        main_tree, _ = merge_trees(BASE, main_tree, trees[name])
    return main_tree


def cost_of_order(order: tuple, lanes: dict, broken: dict) -> tuple[float, list[str]]:
    """Walk one merge order. When the tests fail after lane X is merged into what is
    already on main, X is the one that is sent back: main was fine without it. The
    price is the reviewer reading X again. Returns (minutes, lanes sent back)."""
    minutes_spent, sent_back = 0.0, []
    for position, name in enumerate(order):
        if broken[frozenset(order[:position + 1])] > broken[frozenset(order[:position])]:
            sent_back.append(name)
            minutes_spent += TEAM["reread_share"] * minutes(lanes[name], "review")
    return minutes_spent, sent_back


# --- Step 9: sessions against one reviewer ---

def finish_plan(lanes: list[list[str]], sessions: int) -> float:
    """Minutes until the whole plan is merged. The longest lane starts first; one
    reviewer reads the lanes in the order in which they are finished."""
    free = [0.0] * sessions
    finished = []
    for lane in sorted(lanes, key=lambda lane: -minutes(lane, "agent")):
        done = heapq.heappop(free) + TEAM["worktree_setup_minutes"] + minutes(lane, "agent")
        heapq.heappush(free, done)
        finished.append((done, minutes(lane, "review") + TEAM["merge_check_minutes"]))
    clock = 0.0
    for done, review in sorted(finished):
        clock = max(clock, done) + review
    return clock


def steady_state(sessions: int, changes_wanted: int = 20_000, seed: int = 16) -> dict:
    """Simulate a queue that never empties: a session works on a change, waits for
    the reviewer, fixes it if it is returned, and starts the next change only
    when this one is merged. All times vary by plus or minus half."""
    rng, team = random.Random(seed), TEAM["steady"]

    def around(mean: float) -> float:
        return mean * rng.uniform(0.5, 1.5)

    ready = [(around(team["agent_minutes"]), number) for number in range(sessions)]
    heapq.heapify(ready)
    clock = busy = waited = merged = 0.0
    while merged < changes_wanted:
        done, number = heapq.heappop(ready)          # the change that has waited longest
        start = max(clock, done)
        waited += start - done
        work = around(team["review_minutes"])
        if rng.random() < team["returned_share"]:
            next_work = around(team["fix_minutes"])
        else:
            merged += 1
            work += TEAM["merge_check_minutes"]
            next_work = around(team["agent_minutes"])
        clock = start + work
        busy += work
        heapq.heappush(ready, (clock + next_work, number))
    return {"merged": merged / clock * 60 * team["block_hours"], "busy": busy / clock,
            "wait": waited / merged, "idle": waited / (clock * sessions)}


def carry_limit() -> tuple[float, float, float]:
    """The same question on paper. Returns (reviewer minutes per merged change,
    session minutes per merged change, sessions that keep one reviewer busy)."""
    team = TEAM["steady"]
    reads = 1 / (1 - team["returned_share"])         # 25% returned: 1.33 reads per change
    reviewer = team["review_minutes"] * reads + TEAM["merge_check_minutes"]
    session = team["agent_minutes"] + team["fix_minutes"] * (reads - 1)
    return reviewer, session, (session + reviewer) / reviewer


def sessions_to_start(lanes: int, agent_total: float, longest_lane: float, limit: float) -> tuple[int, str]:
    """The smallest of three ceilings, and the name of the one that binds."""
    ceilings = [(lanes, "lanes: there is no more independent work"),
                (math.ceil(agent_total / longest_lane), "longest lane: the rest is done before it"),
                (max(1, math.floor(limit)), "reviewer: finished work would pile up")]
    return min(ceilings)


def main() -> None:
    show.title("Lesson 16.1: Fan out safely")
    shutil.rmtree(OUTPUT, ignore_errors=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ 1 --
    show.step("1. Nine tasks, five sessions, one folder")
    # Spoke & Sprocket's small software team has nine changes to make to the
    # workshop tools: a new price model, a Saturday surcharge, a day sheet and so
    # on. Somebody suggests five coding agents at once, all in the project
    # folder. We simulate exactly that, with two ways of writing files.
    show.table([[task_id, task["title"], task["agent_minutes"], task["review_minutes"]]
                for task_id, task in TASKS.items()], headers=["task", "change", "agent min", "review min"])
    show.note("Made-up plan and minutes. The code changes are scripted, and the tests really run on them.")
    print()
    whole, exact = one_folder(5, whole_files=True), one_folder(5, whole_files=False)
    one_by_one = run_tests(build(TASKS, BASE, with_hot_file=True))
    show.table([[label, f"{len(r['intact'])} of 9", f"{r['log']} of 9", f"{r['red']} of 9", len(r["failures"])]
                for label, r in [("whole files written back", whole), ("exact lines replaced", exact)]],
               headers=["5 sessions, one folder", "tasks intact", "changelog lines", "ended on red tests",
                        "red tests at the end"])
    show.value("one session in a row", f"9 of 9 intact, {len(one_by_one)} red tests at the end")
    # "Ended on red tests" is the less obvious damage: a session whose change is
    # correct runs the tests, as it was told, and sees a failure that its change
    # alone does not cause. It needs ANOTHER session's change in the same folder,
    # finished or not. A real agent may now start to "fix" code that is not its own.
    #
    # Which row is your tool? Claude Code's Edit tool matches the old text against
    # the file's CURRENT content, so it behaves like the second row. Its Write tool,
    # generators and formatters put a complete file in place, so they can behave
    # like the first. One session may use both.
    show.say(f"""
        Writing whole files back left {len(whole['intact'])} of 9 changes intact: the last
        session to save a file wins, without any message. Exact replacement
        loses nothing. But {exact['red']} of 9 tasks ended on failing tests although the
        task's own change is fine alone, and the folder now holds nine changes
        that nobody can review or undo separately.
    """)
    show.note(f"One session in a row also ends with {len(one_by_one)} red tests: scripted agents do not react to "
              "what they see. Step 7 shows what those two are.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Which tasks collide? The overlap matrix, and lanes")
    # The input is cheap: for each task, the files it will touch. A person can
    # estimate that, or a read-only planning session can. Two tasks that share a
    # file go into ONE lane, so that the second starts from the first one's
    # result. Everything else may run at the same time.
    #
    # Sharing a file does not always mean a conflict: two edits far apart merge
    # without trouble. The rule is cautious, and it can be checked before any work
    # exists. First with the team's habit: every change adds a changelog line.
    ids = list(TASKS)
    with_hot, pairs = overlaps(with_hot_file=True), overlaps()
    show.value("with the changelog", f"{len(with_hot)} of {math.comb(len(ids), 2)} pairs share a file -> "
               f"{len(compute_lanes(with_hot_file=True))} lane, so nothing can run in parallel")
    show.value("without it", f"{len(pairs)} of {math.comb(len(ids), 2)} pairs share a file -> "
               f"{len(compute_lanes())} lanes")
    print()
    show.table([[a] + ["-" if a == b else str(len(pairs.get((a, b)) or pairs.get((b, a)) or "") or ".")
                       for b in ids] for a in ids], headers=["files shared"] + ids)
    # A HOT FILE joins everything to everything: changelogs, lock files, route
    # tables, generated code. Take it out of every task and give it one owner: the
    # person or script that merges writes the changelog line at merge time.
    lanes = {lane_name(lane): lane for lane in compute_lanes()}
    print()
    show.table([[name, " ".join(lane), minutes(lane, "agent"), minutes(lane, "review"),
                 len(set().union(*(TASKS[t]["files"] for t in lane)))] for name, lane in lanes.items()],
               headers=["lane", "tasks, in order", "agent min", "review min", "files"])
    agent_total = minutes(ids, "agent")
    longest_name = max(lanes, key=lambda name: minutes(lanes[name], "agent"))
    longest = minutes(lanes[longest_name], "agent")
    show.say(f"""
        {len(lanes)} lanes, but not {len(lanes)} equal ones. The lane {longest_name} holds
        {longest} of the {agent_total} agent minutes, so no number of sessions finishes the
        plan in less than {longest} minutes. T2 and T3 share no file with each other; each
        of them shares one with T1, and that is enough to put all three in a row.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Let a model propose the split, and let code check it")
    # In real work the plan arrives as prose, so a model is a good first planner. It
    # can also notice what the matrix cannot: two tasks that depend on each other
    # although they share no file. But whether a split is safe by files is a fact,
    # and code settles facts. So the model proposes, the checker names each
    # problem, and the model gets one chance to repair it.
    accepted, watch = propose_split()
    if accepted is None:
        show.note("No proposal passed the checker. The lanes computed in step 2 are used.")
    else:
        slowest = max(minutes(lane, "agent") for lane in accepted)
        show.value("accepted split", f"{len(accepted)} lanes, longest {slowest} agent minutes "
                   f"(computed: {len(lanes)} lanes, longest {longest})")
    # Inside one lane the order is fixed already, so such a pair says nothing.
    lane_of = {task_id: number for number, lane in enumerate(accepted or lanes.values()) for task_id in lane}
    proposed, watch = watch, [pair for pair in watch if lane_of[pair["first"]] != lane_of[pair["then"]]]
    if len(watch) < len(proposed):
        show.note(f"watch pairs inside one lane, ignored: {len(proposed) - len(watch)}")
    for pair in watch:
        show.note(f"on the model's watch list: merge {pair['first']} before {pair['then']}. {pair.get('reason', '')}")
    if not watch:
        show.note("the model's watch list has no pair of tasks in different lanes")
    show.say("""
        The checker cannot confirm the watch list, so it is only a hint for the
        merge order and for what to test. Step 7 compares it with what really
        breaks. The rest of the lesson uses the computed lanes.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. One worktree and one branch per lane")
    # A WORKTREE is a second folder for the same repository: its own files, its own
    # branch, one shared history. With git alone the command would be
    #     git worktree add .claude/worktrees/price-model -b worktree-price-model
    # and `claude --worktree price-model` uses the same folder and branch. Here
    # the lesson writes the folders itself. A worktree is a FRESH CHECKOUT, so it
    # has tracked files only, and the first thing you miss is usually .env.
    main_folder = OUTPUT / "repo"
    write_tree(main_folder, BASE)
    shared = {"DATABASE": "~/spoke/workshop_dev.db", "PORT": "8000", "CACHE_DIR": "~/spoke/cache"}
    write_tree(main_folder, {".env": "".join(f"{key}={value}\n" for key, value in shared.items())})
    folders = {name: main_folder / ".claude" / "worktrees" / name for name in lanes}
    trees = {}
    for name, lane in lanes.items():
        trees[name] = build(lane, BASE)              # the lane's finished work, on its own branch
        write_tree(folders[name], trees[name])
    without = sum(read_env(folder) is None for folder in folders.values())
    show.value("worktrees written", f"{len(folders)}, under {main_folder.relative_to(ROOT).as_posix()}/.claude/worktrees/")
    show.value("tools that cannot start", f"{without} of {len(folders)}: no .env in a fresh checkout")
    # THE FIX in Claude Code is a file named .worktreeinclude, in .gitignore syntax.
    # A file is copied only if it matches a pattern there AND is ignored by git.
    ignored, include = (BASE[name].splitlines() for name in (".gitignore", ".worktreeinclude"))
    copied, rows = [], []
    for path in (".env", "README.md", "workshop_dev.db"):
        listed, by_git = (any(fnmatch.fnmatch(path, p) for p in patterns) for patterns in (include, ignored))
        copied += [path] if listed and by_git else []
        rows.append([path, "yes" if listed else "no", "yes" if by_git else "no", "yes" if path in copied else "no"])
    print()
    show.table(rows, headers=["file", "in .worktreeinclude", "ignored by git", "copied into new worktrees"])
    for folder in folders.values():
        for path in copied:
            shutil.copyfile(main_folder / path, folder / path)
    without = sum(read_env(folder) is None for folder in folders.values())
    print()
    show.value("tools that cannot start", f"{without} of {len(folders)}")
    show.note("The folders are real. Open two of them side by side and compare shop/booking.py.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. What a worktree does not isolate")
    # The copied .env makes the tools start, and it points every lane at the SAME
    # database, port and cache. Files are isolated; what a setting points at is
    # not. Below, the price-model session tries a database migration. Then the
    # day-sheet session repeats a query that worked a minute ago. Real SQLite.
    income = "SELECT SUM(minutes * rate_pence) / 60 FROM jobs"
    migration = "ALTER TABLE jobs RENAME COLUMN rate_pence TO rate_standard_pence"
    changer, user = folders["price-model"], folders["day-sheet"]
    use_database(shared, *NEW_DATABASE)
    show.value("day-sheet reads", f"{use_database(read_env(user), income)} pence")
    show.value("price-model runs", migration)
    use_database(read_env(changer), migration)
    show.value("day-sheet reads", use_database(read_env(user), income))
    untouched = all((user / path).read_text(encoding="utf-8") == code for path, code in trees["day-sheet"].items())
    show.value("day-sheet's own files", "unchanged" if untouched else "changed")
    # The fix: derive these values from the lane, in the script that prepares the
    # worktree. Copy what every lane only reads. Whatever a session WRITES to
    # needs a value of its own.
    for number, (name, folder) in enumerate(folders.items(), 1):
        own = lane_env(name, number)
        write_tree(folder, {".env": "".join(f"{key}={value}\n" for key, value in own.items())})
        use_database(own, *NEW_DATABASE)
    use_database(read_env(changer), migration)
    show.value("one database per lane", "the same migration runs, and day-sheet still reads "
               f"{use_database(read_env(user), income)} pence")
    print()
    rows = []
    for key, trouble in [("DATABASE", "one lane's migration breaks the others"),
                         ("PORT", "a second dev server cannot start"),
                         ("CACHE_DIR", "a build reuses another branch's file")]:
        own_values = {read_env(folder)[key] for folder in folders.values()}
        rows.append([key, "1", len(own_values), trouble])
    show.table(rows, headers=["setting", "values if copied", "values if derived", "what sharing it does"])
    show.say("""
        The same holds for everything outside the folder: a cloud sandbox, a
        message queue, a test account at the payment provider. Before you start,
        ask "if two sessions do this at the same moment, who notices?"
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Textual conflicts: git stops, and lanes prevent them")
    # Worktrees do not remove collisions. They move them from "now, silently" to
    # "at the merge, with a message", which is a much better place. How many
    # there are depends on the split. Three plans, merged one branch at a time.
    def merge_all(branches: dict, with_hot_file: bool) -> list[tuple[str, list[str]]]:
        main_tree, stopped, done = dict(BASE), [], []
        for name, lane in branches.items():
            merged, conflicts = merge_trees(BASE, main_tree, build(lane, BASE, with_hot_file))
            done += lane
            if conflicts:
                stopped.append((name, conflicts))
                merged = build(done, BASE, with_hot_file)    # a person resolves it
            main_tree = merged
        return stopped

    per_task = {task_id: [task_id] for task_id in TASKS}
    results = [("one branch per task", 9, merge_all(per_task, True)),
               ("the same, changelog at merge", 9, merge_all(per_task, False)),
               ("one branch per lane", len(lanes), merge_all(lanes, False))]
    show.table([[label, count, len(stopped),
                 ", ".join(sorted({path for _, files in stopped for path in files})) or "-"]
                for label, count, stopped in results],
               headers=["split", "merges", "stopped", "files in conflict"])
    # A lane is a promise about files, and an agent can break it with the best
    # intentions. The reminder-text session also "tidied" the estimate: a minimum
    # of half an hour, in a file of another lane. So compare the files that really
    # changed with the declared ones, BEFORE the merge: commit the lane, then run
    # `git diff --name-only origin/main...HEAD` in its worktree. (Without the range
    # the command lists only changes not staged yet: nothing at all, after a commit.)
    stray = PLAN["stray_edit"]
    stray_lane = next(name for name, lane in lanes.items() if stray["task"] in lane)
    strayed = apply_edits(trees[stray_lane], [stray["edit"]])
    declared = set().union(*(TASKS[t]["files"] for t in lanes[stray_lane]))
    outside = [path for path in changed_files(strayed) if path not in declared]
    _, conflicts = merge_trees(BASE, trees["price-model"], strayed)
    print()
    show.value("the session's report", f"{stray_lane}: \"{stray['said']}\"")
    show.value("its own tests", f"{len(run_tests(strayed))} failures")
    show.value("outside its lane", ", ".join(outside))
    show.value("merged after price-model", f"conflict in {', '.join(conflicts)}")
    restored = {**strayed, **{path: BASE[path] for path in outside}}
    still_outside = [path for path in changed_files(restored) if path not in declared]
    _, conflicts = merge_trees(BASE, trees["price-model"], restored)
    show.value("that file restored", f"{len(still_outside)} files outside its lane, {len(conflicts)} conflicts")
    show.say("""
        The conflict is the lucky case. Git stopped only because both lanes
        changed the same few lines. In a longer function, or in a file that no
        other lane changes, the same edit would have merged without a word, and
        customers would have paid for half an hour that nobody agreed on. So the
        rule is: a change outside the declared files goes back to the session,
        however good it looks, and the file is restored from the base.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Semantic conflicts: git is happy, the program is wrong")
    # Six branches. Each passes its own tests. No two touch the same file, so no
    # merge can stop. We merge in an order that looks sensible, the smallest
    # review first, and run the tests on the merged code after every merge.
    small_first = sorted(lanes, key=lambda name: minutes(lanes[name], "review"))
    main_tree, already, rows, broken_by = dict(BASE), set(), [], []
    for name in small_first:
        alone = run_tests(trees[name])
        main_tree, conflicts = merge_trees(BASE, main_tree, trees[name])
        new = [failure for failure in run_tests(main_tree) if failure not in already]
        already.update(new)
        broken_by += [name] if new else []
        rows.append([name, "pass" if not alone else f"{len(alone)} red", "conflict" if conflicts else "clean",
                     f"{len(new)} new red test" if new else "nothing new" if already else "pass"])
    show.table(rows, headers=["merged in this order", "branch alone", "git merge", "tests on the merged code"])
    for failure in sorted(already):
        show.note(failure)
    # Read the two failures as two species:
    #   a name is GONE      the day sheet uses the hourly rate that the price model
    #                       replaced. It crashes, and a crash is easy to find.
    #   a MEANING changed   catalogue.price() now includes VAT, and the new quote
    #                       adds VAT again. Nothing crashes. The customer pays VAT
    #                       twice: 2592 pence where 2160 is right.
    # The second one was found only because the quote lane brought a test with a
    # real amount in it. Without that test, no check here notices the double VAT.
    #
    # WHICH LANES belong to each failure? Merge every pair of lanes alone and run the
    # tests: 15 short runs. Then compare with the model's watch list from step 3.
    # A pair is broken when it has more red tests together than its lanes have alone.
    red_alone = {name: len(run_tests(trees[name])) for name in lanes}
    pairs_broken = [pair for pair in itertools.combinations(lanes, 2)
                    if len(run_tests(merge_lanes(pair, trees))) > sum(red_alone[name] for name in pair)]
    home = {task_id: name for name, lane in lanes.items() for task_id in lane}
    guessed = {frozenset((home[pair["first"]], home[pair["then"]])) for pair in watch}
    print()
    show.table([[" + ".join(pair), run_tests(merge_lanes(pair, trees))[0].split(":")[0],
                 "yes" if frozenset(pair) in guessed else "no"] for pair in pairs_broken],
               headers=["pair that breaks", "by this test", "on the model's watch list"])
    show.say(f"""
        Run the tests after EACH merge: here they pointed at the merge of
        {' and then '.join(broken_by)}. One run after all {len(lanes)} merges reports the
        same failures with every lane as a suspect.
    """)
    # WHERE TO RUN THEM. Not on main after the fact: bring main into the branch,
    # run the tests there, and let main move only if they pass. That is the
    # MERGE GATE. In the worktree: `git fetch`, then `git merge origin/main` or
    # `git rebase origin/main`; either way you test the combined code. The session
    # that wrote the branch is the right one to repair it: it has the context.

    # ------------------------------------------------------------------ 8 --
    show.step("8. Merge order decides who pays")
    # In step 7 the big lanes arrived last and were sent back. Every order gives the
    # same end result, but the reviewer must read the lane that was sent back
    # again (planning figure: half of its review time). Six lanes have 720 orders,
    # and 64 test runs price them all: one per set of lanes that can be on main.
    broken = {frozenset(subset): len(run_tests(merge_lanes(subset, trees)))
              for size in range(len(lanes) + 1) for subset in itertools.combinations(lanes, size)}
    priced = {order: cost_of_order(order, lanes, broken) for order in itertools.permutations(lanes)}
    groups = Counter((cost, tuple(sorted(sent_back))) for cost, sent_back in priced.values())
    show.table([[f"{cost:.1f}", " and ".join(names) or "nothing", count]
                for (cost, names), count in sorted(groups.items())],
               headers=["extra review min", "lanes sent back", "number of orders"])
    # WHO GOES FIRST? In both broken pairs one lane CHANGED something (the hourly
    # rate, the meaning of a price) and the other one only RELIES on it. A red test
    # names the pair, not the roles: a person, or the planner, must say who changed
    # what. In the data file each repair lists the changer first. The changer is
    # merged first, because adapting the lane that relies on it is a small edit.
    # Here that is also the cheapest order, as both changers are the larger review.
    changers, relies = ({home[repair["tasks"][role]] for repair in PLAN["repairs"]} for role in (0, 1))
    contract_first = sorted(lanes, key=lambda name: (name not in changers, name in relies,
                                                     minutes(lanes[name], "review")))
    print()
    for label, order in [("smallest review first", small_first), ("changers first", contract_first)]:
        show.value(label, f"{priced[tuple(order)][0]:.1f} extra minutes")
        print(f"      {' > '.join(order)}")
    # The order repairs nothing by itself: both lanes that rely on a change still need
    # a small edit. Apply the two repairs and prove that they are enough.
    final = merge_lanes(contract_first, trees)
    red_before = len(run_tests(final))
    final = apply_edits(final, [edit for repair in PLAN["repairs"] for edit in repair["edits"]])
    show.value("red tests on main", f"{red_before} before the two repairs, {len(run_tests(final))} after them, "
               "with all nine tasks merged")
    show.say("""
        The rule: merge the lane that changes what others rely on FIRST, then
        the lanes that rely on it. Independent lanes may go in whenever they are
        ready. If you know such a pair before you start, you can do better
        still: start the second lane only after the first is merged, so that it
        is written against the new version. You pay with waiting instead.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. How many sessions can one reviewer carry?")
    # First this plan: six lanes, one reviewer, and a few minutes to prepare each
    # worktree and to run the merge gate.
    rows, previous = [], None
    for sessions in range(1, len(lanes) + 1):
        total = finish_plan(list(lanes.values()), sessions)
        rows.append([sessions, f"{total:.0f}", "-" if previous is None else f"{previous - total:.0f}"])
        previous = total
    show.table(rows, headers=["sessions", "all nine merged after (min)", "saved by the last session (min)"])
    show.note(f"The floor is the longest lane: {longest} minutes of work, its review, the set-up and the merge gate.")
    # Then the general case: a backlog that never empties, and sessions that wait
    # for the review before they start the next change. Two numbers decide:
    #   D = reviewer minutes per merged change (reads, second reads, merge gate)
    #   W = session minutes per merged change (work, and fixes after a return)
    # While one session works for W minutes, the reviewer can serve W / D others, so
    # one reviewer is fully busy at (W + D) / D sessions. Past that point another
    # session adds a place in the queue and no merged change.
    reviewer, session, limit = carry_limit()
    print()
    show.value("reviewer minutes (D)", f"{reviewer:.1f} per merged change")
    show.value("session minutes (W)", f"{session:.1f} per merged change")
    show.value("limit (W + D) / D", f"{limit:.1f} sessions")
    print()
    hours = TEAM["steady"]["block_hours"]
    rows = []
    for sessions in range(1, 9):
        r = steady_state(sessions)
        rows.append([sessions, f"{r['merged']:.1f}", f"{100 * r['busy']:.0f}%", f"{r['wait']:.0f}",
                     f"{100 * r['idle']:.0f}%"])
    show.table(rows, headers=["sessions", f"merged in {hours} hours", "reviewer busy", "queue min per change",
                              "session time in queue"])
    show.note(f"Simulated with made-up times. The ceiling on paper is {60 * hours / reviewer:.1f} merged changes "
              f"in {hours} hours, however many sessions run. "
              "Because the times vary, the reviewer is full a little later than on paper.")
    near, far = steady_state(math.ceil(limit)), steady_state(8)
    show.say(f"""
        From {math.ceil(limit)} to 8 sessions the output grows from {near['merged']:.1f} to
        {far['merged']:.1f} changes, and the queue from {near['wait']:.0f} to {far['wait']:.0f} minutes per change.
        Waiting branches are not free: main moves on without them, so they meet
        more conflicts. And a reviewer with eight branches waiting may start to
        skim, which no number in this table shows.
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same ideas in Claude Code")
    # Product facts from the pages under SOURCES. First the commands and files for
    # the lanes of this lesson, then who isolates what.
    print("  One interactive session per lane, each in its own terminal:")
    for name in contract_first[:3]:
        print(f"      claude --worktree {name}")
    print("  A background session, and the screen that lists all of them (a research preview):")
    print("      claude --bg \"Add the parts quote. Change only shop/quote.py and its test.\"")
    print("      claude agents")
    print("  A subagent that asks for its own worktree (.claude/agents/lane-worker.md):")
    for line in ("---", "name: lane-worker", "description: Implements one lane of an agreed plan",
                 "isolation: worktree", "---",
                 "Change only the files named in your task. If you need another file, stop and say so.",
                 "Run the tests before you report. List every file you changed."):
        print(f"      {line}")
    show.data({"worktree": {"baseRef": "head", "symlinkDirectories": ["node_modules"]}},
              "settings.json, only if the defaults do not fit")
    show.note("baseRef: 'fresh' (the default) starts from the default branch of the REMOTE, 'head' from your "
              "local HEAD. A second wave on 'fresh' needs the first merge on the remote, and a git fetch: "
              "Claude Code itself fetches only when the last fetch is more than 24 hours old.")
    print()
    show.table([
        ["claude --worktree <name>", "yes, on branch worktree-<name>", "you"],
        ["claude --bg, in a git repository", "yes, before it edits files", "you"],
        ["subagent", "only with isolation: worktree", "the session that started it"],
        ["/batch <instruction>", "yes, one for each of 5 to 30 units", "Claude, after you approve"],
        ["agent team (experimental)", "NO: give each teammate its own files", "the team lead"],
    ], headers=["way to run in parallel", "a worktree of its own?", "who coordinates"])
    show.say("""
        Easy to miss, 1: a plain subagent works in the folder of the session that
        started it, so two of them edit the same files. With agent teams switched
        on, a subagent that Claude gives a name starts as a TEAMMATE, in the main
        session's folder, even if its file says isolation: worktree. And a
        session that you send to the background later stays in its old folder.

        Easy to miss, 2: worktrees share the repository's .git directory, and
        mostly also a saved "don't ask again" for a Bash command (not on Windows).
        Claude Code blocks an isolated session's Edit and Write calls in the main
        checkout, but a shell command that copies a file there can get through.
        Worktrees prevent accidents. They are not a sandbox.

        Easy to miss, 3: files that git ignores do not count as work when a
        worktree is cleaned up, so copy out what you need. After claude -p nothing
        is removed for you: use git worktree remove (and git worktree unlock first
        if git says that the worktree is locked).
    """)

    # ----------------------------------------------------------------- 11 --
    show.step("11. Decide: fan out or not, and how wide")
    # Three ceilings, and the lowest one wins: the independent lanes that exist, the
    # total agent minutes / those of the longest lane, and the limit of step 9.
    # The first plan below is this lesson's. In the last one a check does most of
    # the reading: 20 minutes of work and 4 of review, so (20 + 4) / 4 = 6.
    plans = [("the nine workshop tasks", len(lanes), agent_total, longest, limit),
             ("rename one function in 40 files", 1, 60, 60, limit),
             ("24 equal, independent migrations", 24, 480, 20, (20 + 10) / 10),
             ("the same, checks do most of the review", 24, 480, 20, (20 + 4) / 4)]
    rows = []
    for label, count, total, slowest, ceiling in plans:
        number, reason = sessions_to_start(count, total, slowest, ceiling)
        rows.append([label, count, f"{total / slowest:.1f}", f"{ceiling:.1f}", number, reason])
    show.table(rows, headers=["plan", "lanes", "total / longest", "reviewer", "start", "what sets the limit"])
    suggested = sessions_to_start(len(lanes), agent_total, longest, limit)[0]
    now, five = (finish_plan(list(lanes.values()), count) for count in (suggested, 5))
    two, three = (finish_plan(list(lanes.values()), count) for count in (2, 3))
    show.say(f"""
        "Start" is the smallest of three whole numbers. Round total / longest
        UP: at {agent_total / longest:.1f} a third session still saves time (step 9: {three:.0f} minutes
        instead of {two:.0f}). Round the reviewer's limit DOWN: that leaves the one
        reviewer some slack when a change takes longer than planned.
    """)
    show.say(f"""
        The product's own numbers are not your limit: a session allows at least
        20 subagents at once by default, and the agent teams page advises a start
        with 3 to 5 teammates. For the nine tasks the answer is {suggested} sessions, which need {now:.0f} minutes.
        Five sessions would need {five:.0f}. The last two rows show the best investment when the reviewer is
        the limit. It is not another agent. It is whatever makes each review
        shorter: tests, a type checker, smaller changes (lesson 16.3 goes on
        from there). Every extra session also costs tokens, because each one
        reads the code for itself.

        What to measure in your own repository, per week: merges stopped by a
        conflict; merges where the tests failed although git was happy; files
        changed outside the declared lane; hours from "finished" to "merged";
        and the share of changes sent back. The first three say whether the
        split is good, the last two whether there are too many sessions. Lesson
        16.2 reads such numbers from a fleet.
    """)

    show.takeaways([
        "Plan by files: tasks that share a file go into one lane, in order. Take hot files such as the "
        "changelog out of every task first, or they join all the work into a single lane.",
        "A worktree isolates files and a branch. It does not isolate databases, ports or caches: derive those "
        "settings from the lane's name.",
        "Let a model propose the split and let code check it. Before every merge, compare the files that really "
        "changed with the files the lane declared.",
        "Git compares lines, not meaning. Merge one lane at a time and test the combined code before main "
        "moves; only a test finds the conflict that merges cleanly.",
        "Merge the lane that changes what others rely on first. The lane that arrives second is the one that is "
        "sent back and read again.",
        "Start with the smallest of three whole numbers: independent lanes, total work / longest lane (rounded "
        "up), and (W + D) / D sessions for one reviewer (rounded down).",
    ])


# TRY THIS
#   1. In step 4, let the day-sheet lane start from the price model's result:
#      trees[name] = build(lane, trees["price-model"] if name == "day-sheet" else BASE)
#      In step 7 its failure moves to the column "branch alone". The session that
#      wrote the day sheet now sees the problem itself, before any merge.
#   2. Remove the edit of tests/test_quote.py from T8 in data/01_plan.json. Step 7
#      now shows one failure instead of two. Is the program better?
#   3. In data/01_plan.json set "review_minutes" under "steady" to 6, then to 24.
#      Predict the limit with (W + D) / D before you run step 9.
#   4. Set "returned_share" to 0.5. The limit moves less than you may expect,
#      because returned work costs the session time as well. Look at the merged
#      changes instead.


if __name__ == "__main__":
    run_lesson(main)
