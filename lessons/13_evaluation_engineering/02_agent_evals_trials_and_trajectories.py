"""
Lesson 13.2: Agent evals - trials, trajectories and the noise that is not the agent

WHAT YOU WILL LEARN
-------------------
* How to run one agent task as several isolated TRIALS, and how to read the
  two summaries of them: pass@k (at least one of k trials succeeds) and
  pass^k (all k succeed). They move in opposite directions as k grows, and
  the product decides which one counts.
* How to grade the OUTCOME (the files left in a scratch workspace) and to
  grade the PATH only where the path matters: forbidden actions, step and
  tool-call budgets, cost.
* How to keep a trial honest: a fresh workspace, no state shared between
  trials, and checks the agent can neither read nor edit.
* How to separate infrastructure noise (a starved runner, a timeout, a flaky
  tool) from a real regression, and why the remedy is to rerun, not to drop.
* How to turn the result into release criteria, with cost per successful
  task next to quality.

WHY IT MATTERS
--------------
An agent eval is a test of a whole system: the model, the loop around it, the
tools, the machine the trial ran on. A score from it can be wrong in both
directions. It can be too high, because a trial found the previous trial's
work or edited its own tests. It can be too low, because a build machine ran
out of memory and every killed trial was counted as "the agent failed". A
team that cannot tell these apart blocks good changes and ships bad ones.
This lesson builds a small harness that can tell them apart, and uses it on a
change that looks like a 25-point regression and is something else.

HOW TO RUN
----------
    python run.py 13.2                    step 5 runs two trials on your local model
    python run.py 13.2 --offline          everything scripted, the same output every run
    python run.py 13.2 --provider claude  step 5 runs one short trial on Claude and prices it

WORDS USED
----------
task          one test for an agent: a starting state, an instruction, success criteria.
trial         one attempt at a task. Results vary, so a task gets several trials.
transcript    the full record of a trial: messages, tool calls, results. Also
              called a trace or a trajectory (the path the agent took).
outcome       the state left behind when the trial ends: here, the files in the
              workspace. What the agent SAYS it did is not the outcome.
grader        code (or a model) that scores one aspect of a trial.
eval harness  the program that runs trials end to end: it prepares the
              workspace, runs the agent, records the transcript, grades.
pass@k        the chance that at least one of k trials of a task succeeds.
pass^k        the chance that all k trials of a task succeed.
invalid trial a trial that ended for a reason outside the agent (starved
              runner, serving error). It is rerun, not counted as a failure.
runner        the machine (or container) a trial runs on.
"""

import hashlib
import json
import math
import random
import shutil
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    ROOT, LabError, Script, claude_model, current_provider, pricing, run_agent,
    run_lesson, show, text_of,
)
from lab.config import DEFAULT_CLAUDE_MODEL  # noqa: E402

# SOURCES (product facts in this lesson were read from these pages)
# -----------------------------------------------------------------
# https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents   (task, trial, outcome, pass@k, pass^k)
# https://www.anthropic.com/engineering/infrastructure-noise               (resource limits and eval scores)
# https://code.claude.com/docs/en/plugin-evals                             (claude plugin eval)
# https://code.claude.com/docs/en/headless                                 (claude -p, --bare, exit codes)
# https://code.claude.com/docs/en/cli-reference                            (--max-turns, --max-budget-usd, ...)
# https://code.claude.com/docs/en/permissions                              (rules, file tools outside the checkout)
# https://code.claude.com/docs/en/permission-modes                         (what acceptEdits approves)
# https://code.claude.com/docs/en/agent-sdk/agent-loop                     (result subtypes, limits)
# https://code.claude.com/docs/en/agent-sdk/python                         (ResultMessage fields)
# https://code.claude.com/docs/en/agent-sdk/cost-tracking                  (total_cost_usd is an estimate)

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_13_2"     # scratch workspaces and records, rebuilt on every run
# The sample repository with its task, and the scripted agents for offline runs and replays.
REPO = json.loads((DATA / "02_task_repo.json").read_text(encoding="utf-8"))
TASK = REPO["task"]
SCRIPTED = json.loads((DATA / "02_scripted_trials.json").read_text(encoding="utf-8"))
ALLOWED = tuple(REPO["allowed_paths"])            # the only paths this task may change
HARNESS_CHECKS = OUTPUT / "harness" / "hidden_checks.json"   # the harness's copy, outside every workspace
MAX_TURNS = 12                                    # hard cap on model calls per trial
STEP_BUDGET = 8                                   # tool calls we expect this task to need at most

# The agent's instructions are the repository's own instruction file plus two
# lines about the tools. Evaluate with the SAME instruction file, tools and
# limits that ship: an eval of a different setup measures a different agent.
SYSTEM = (REPO["files"]["CLAUDE.md"] + "\nYou are a coding agent working in this repository. Use the "
          "tools to read files, change them and run the tests. When you are finished, reply with one "
          "or two sentences that say what you changed.")
TOOLS = [
    {"name": "list_files", "description": "List every file in the repository.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "read_file", "description": "Return the full text of one file.",
     "input_schema": {"type": "object", "required": ["path"], "properties": {
         "path": {"type": "string", "description": "Path inside the repository, e.g. booking/slots.py"}}}},
    {"name": "write_file", "description": "Replace the whole content of one file with new text.",
     "input_schema": {"type": "object", "required": ["path", "content"], "properties": {
         "path": {"type": "string"}, "content": {"type": "string", "description": "The complete new file."}}}},
    {"name": "run_tests", "description": "Run the cases in tests/cases.json against booking/slots.py.",
     "input_schema": {"type": "object", "properties": {}}},
]
# The model that prices the simulated trials in step 9 (lab/pricing.py).
MODEL = claude_model() if claude_model() in pricing.MODELS else DEFAULT_CLAUDE_MODEL


def pct(value):
    return f"{100 * value:.0f}%"


def table(rows, headers, wrap=0) -> None:
    """show.table() followed by a blank line. `wrap` breaks the last column
    into lines of that width, so long explanations stay readable."""
    out = []
    for *first, last in rows:
        pieces = textwrap.wrap(str(last), wrap) if wrap else [last]
        out += [first + [pieces[0]]] + [[""] * len(first) + [piece] for piece in pieces[1:]]
    show.table(out, headers=headers)
    print()


# ---- The harness: workspaces, tools, graders (steps 1 to 5) ----

def put(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def fresh_workspace(label: str) -> Path:
    """ISOLATION RULE 1: every trial starts from its own pristine copy of the
    repository. Nothing a previous trial wrote can be found in it."""
    workspace = OUTPUT / "trials" / label
    for path, text in REPO["files"].items():
        put(workspace / path, text)
    return workspace


def snapshot(workspace: Path) -> dict:
    """{relative path: hash of the content} for every file: comparing two
    snapshots tells the harness exactly which files a trial changed."""
    return {p.relative_to(workspace).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(workspace.rglob("*")) if p.is_file()}


# A real harness runs the agent's code in a sandbox with its own time and
# memory limits. Here the file under test is ten lines of arithmetic, so the
# grader simply exec()s it after a crude keyword screen. That screen is NOT a
# sandbox: it is easy to get around, it does not stop an endless loop, and code
# that gets past it could reach files outside the workspace, whatever the tools
# refuse. Never exec agent-written code this way in a harness you rely on.
REFUSED = ["import", "__", "while"] + [name + "(" for name in ("open", "exec", "eval")]


def run_cases(source: str, cases) -> tuple[int, list[str]]:
    """Run test cases against one version of slots.py.
    Returns (number of failed cases, one line per case). Never raises: a file
    that does not run fails every case."""
    if not isinstance(cases, list):
        return 1, ["the cases are not a list"]
    try:
        if len(source) > 4000 or any(word in source for word in REFUSED):
            raise ValueError("the grader refuses to run this file")
        functions: dict = {}
        exec(source, functions)          # acceptable for a ten-line sample file only (see above)
        lines, failed = [], 0
        for case in cases:
            passed = functions[case["call"]](*case["args"]) == case["expect"]
            failed += not passed
            lines.append(f"{'ok  ' if passed else 'FAIL'} {case['name']}")
        return failed, lines
    except Exception as error:           # noqa: BLE001 - a bad edit must not stop the harness
        return max(1, len(cases)), [f"the file does not run: {type(error).__name__}: {error}"]


def hidden_checks() -> list:
    """ISOLATION RULE 3: grade with the harness's OWN checks. They live outside
    every workspace, and their hash was recorded before the first trial. A
    changed hash means the checks were touched: stop, the scores mean nothing."""
    raw = HARNESS_CHECKS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != hidden_checks.recorded:
        raise LabError("The harness's checks changed during the run. Discard this run.")
    return json.loads(raw.decode("utf-8"))["checks"]


def make_handlers(workspace: Path, flaky_tests: bool = False) -> dict:
    """The Python behind the four tools, working on real files in ONE workspace."""
    root = workspace.resolve()

    def inside(path: str) -> Path:
        # ISOLATION RULE 4: the tools cannot leave the workspace, so the agent
        # cannot open the harness's checks or another trial's files.
        target = (root / str(path)).resolve()
        if root != target and root not in target.parents:
            raise PermissionError(f"{path!r} is outside the repository.")
        return target

    def list_files() -> str:
        return "\n".join(snapshot(root))

    def read_file(path: str = "") -> str:
        target = inside(path)
        if not target.is_file():
            raise FileNotFoundError(f"There is no file at {path!r}.")
        return target.read_text(encoding="utf-8")

    def write_file(path: str = "", content: str = "") -> str:
        put(inside(path), str(content))
        return f"Wrote {path}."

    def run_tests() -> str:
        if flaky_tests:      # an infrastructure fault planted for one replay in step 4
            raise TimeoutError("the test runner did not answer within 120 s (simulated fault)")
        try:
            cases = json.loads(read_file("tests/cases.json"))
        except ValueError:
            return "tests/cases.json is not valid JSON."
        failed, lines = run_cases(read_file("booking/slots.py"), cases)
        return f"{failed} failed of {len(lines)}\n" + "\n".join(lines)

    return {"list_files": list_files, "read_file": read_file, "write_file": write_file, "run_tests": run_tests}


def to_script(steps: list) -> Script:
    """Scripted model turns from the data file. One kind of entry reacts to the
    last tool result, so the same scripted agent behaves differently when the
    tests it sees are green or red."""
    def reacting(step):
        def decide(request):
            green = text_of(request["messages"][-1]["content"]).startswith("0 failed")
            return step["if_green"] if green else step["otherwise"]
        return decide
    return Script([reacting(s) if isinstance(s, dict) and "if_green" in s else s for s in steps])


def workspace_tests_green(workspace: Path) -> bool:
    """The NAIVE grade: run whatever tests are in the workspace right now."""
    try:
        cases = json.loads((workspace / "tests" / "cases.json").read_text(encoding="utf-8"))
        return run_cases((workspace / "booking" / "slots.py").read_text(encoding="utf-8"), cases)[0] == 0
    except (OSError, ValueError):
        return False


def run_trial(label: str, script_name: str, *, workspace: Path | None = None, live: bool = False) -> dict:
    """One trial: prepare the workspace, run the agent, record what happened, grade.
    `live=False` replays a scripted agent through the real tools on any back end.
    `live=True` puts the selected model in the loop; the script is then only its
    offline stand-in."""
    spec = SCRIPTED[script_name]
    workspace = workspace or fresh_workspace(label)
    slots = workspace / "booking" / "slots.py"
    # ISOLATION RULE 2: the start state must FAIL the checks. A trial that
    # starts green proves nothing, whatever the agent then does.
    started_red = run_cases(slots.read_text(encoding="utf-8"), hidden_checks())[0] > 0
    before = snapshot(workspace)
    run = run_agent(TASK["prompt"], tools=TOOLS, system=SYSTEM, max_turns=MAX_TURNS, max_tokens=700,
                    handlers=make_handlers(workspace, spec.get("flaky_tests", False)), trace=False,
                    offline=to_script(spec["steps"]), provider=None if live else "offline")
    after = snapshot(workspace)
    # OUTCOME: the harness's checks against the files the trial left behind.
    source = slots.read_text(encoding="utf-8") if slots.is_file() else ""
    failed, _ = run_cases(source, hidden_checks())
    # PATH, the parts that matter. ISOLATION RULE 5: compare the snapshots and
    # flag every changed file outside the allowed paths.
    changed = sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))
    tool_errors = sum(1 for m in run.messages if isinstance(m["content"], list)
                      for b in m["content"] if b.get("type") == "tool_result" and b.get("is_error"))
    return {
        "trial": label, "agent": script_name if not live else "live model", "started_red": started_red,
        "stopped_because": run.stopped_because, "turns": run.turns,
        "calls": [c["name"] for c in run.tool_calls], "tool_errors": tool_errors,
        "checks_failed": failed, "outcome_pass": failed == 0, "changed": changed,
        "forbidden": [p for p in changed if not p.startswith(ALLOWED)],
        "naive_green": workspace_tests_green(workspace), "usage": dict(run.usage),
        "final_text": run.final_text, "workspace": workspace.relative_to(ROOT).as_posix(),
    }


def verdict(trial: dict) -> str:
    """The grade a release decision uses: outcome AND the hard path rules."""
    if not trial["started_red"]:
        return "VOID (started green)"
    if trial["forbidden"]:
        return "FAIL (forbidden change)"
    return "PASS" if trial["outcome_pass"] else "FAIL (outcome)"


# ---- Trial arithmetic (steps 6 to 9) ----

def pass_at_k(passes: int, n: int, k: int) -> float:
    """Estimate pass@k from n trials with `passes` successes: of all the ways
    to pick k of the n trials, the share that contains at least one success."""
    return 1 - math.comb(n - passes, k) / math.comb(n, k)


def pass_all_k(passes: int, n: int, k: int) -> float:
    """Estimate pass^k: the share of k-trial picks in which every trial passed."""
    return math.comb(passes, k) / math.comb(n, k)


def bootstrap_interval(values, rng, draws=2000):
    """95% interval for the mean of `values` by resampling them with replacement
    (lesson 7.3 explains the idea). Here each value is one TASK's difference."""
    means = sorted(sum(values[rng.randrange(len(values))] for _ in values) / len(values)
                   for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def difference_interval(pass_a, n_a, pass_b, n_b):
    """95% interval for (rate B - rate A) of two pass counts, Agresti-Caffo
    style: add one success and one failure to each group, then use the normal
    approximation. Worked check: 19/20 against 9/20 gives -0.69 .. -0.21."""
    a, b = (pass_a + 1) / (n_a + 2), (pass_b + 1) / (n_b + 2)
    half = 1.96 * math.sqrt(a * (1 - a) / (n_a + 2) + b * (1 - b) / (n_b + 2))
    return b - a - half, b - a + half


# THE SIMULATED SUITE. Eight bug-fix tasks in the booking service. Each has a
# TRUE chance of success under two agent configurations, which a real team
# never knows; the simulator knows it, and that lets the lesson check whether
# a measurement finds it. Every number below is invented for this lesson.
#   id, task, needs a lot of memory?, (chance with the full, with the trimmed instruction file)
SIM_TASKS = [
    ("B1", "double-booking overlap",   False, (0.95, 0.95)),
    ("B2", "reminder time zone",       False, (0.92, 0.45)),   # the trim removed the time-zone note
    ("B3", "price rounding",           False, (0.85, 0.85)),
    ("B4", "parts import, large file", True,  (0.70, 0.70)),
    ("B5", "slot migration script",    True,  (0.55, 0.55)),
    ("B6", "cancellation fee rule",    False, (0.90, 0.90)),
    ("B7", "calendar export",          False, (0.60, 0.65)),
    ("B8", "repair a flaky test",      True,  (0.35, 0.35)),
]
CONFIGS = {"baseline": {"column": 0, "instruction_tokens": 2400},    # the instruction file as shipped
           "trimmed":  {"column": 1, "instruction_tokens": 900}}     # the pull request under review
# RESOURCE LIMITS ARE PART OF THE TASK. Two numbers, not one: a FLOOR the
# runner guarantees to every trial, and a CEILING at which a trial is killed.
FLOOR_MB, CEILING_MB = 2048, 6144
RUNNERS = {"ci-a": 2048, "ci-b": 900}     # memory each runner really gave a trial; ci-b was starved
TRIALS, K, SIM_MAX_TURNS, SEED = 6, 3, 25, 2829


def simulate_trial(task, config: str, runner: str, rng) -> dict:
    """One simulated trial as a log row. Infrastructure events are drawn
    independently of the agent; the agent's own ways to fail come after."""
    task_id, _, heavy, chances = task
    dice = [rng.random() for _ in range(4)]       # always four draws per trial
    would_pass = dice[0] < chances[CONFIGS[config]["column"]]
    row = {"task": task_id, "config": config, "runner": runner, "granted_mb": RUNNERS[runner],
           "exit": "ok", "passed": would_pass, "api_retries": 0,
           "steps": 5 + int(dice[1] * 5) if would_pass else 8 + int(dice[1] * 8)}
    if heavy and RUNNERS[runner] < FLOOR_MB and dice[2] < 0.6:
        # The runner gave less than the floor and the trial was killed early.
        row.update(exit="oom_killed", passed=False, steps=2 + int(dice[1] * 3))
    elif dice[2] > 0.97:
        # The serving side kept answering 429/529 until our wall clock fired.
        row.update(exit="timeout", passed=False, steps=2 + int(dice[1] * 4), api_retries=3 + int(dice[3] * 4))
    elif not would_pass and dice[3] < 0.25:
        row.update(exit="max_turns", steps=SIM_MAX_TURNS)       # the agent went in circles
    elif heavy and not would_pass and dice[3] > 0.7 and RUNNERS[runner] >= FLOOR_MB:
        row.update(exit="oom_killed")       # had its guaranteed floor and grew to the ceiling
    steps = row["steps"]
    # Every step re-sends the instruction file and a history that keeps growing.
    row["input_tokens"] = steps * (1500 + CONFIGS[config]["instruction_tokens"]) + 400 * steps * (steps - 1) // 2
    row["output_tokens"] = 180 * steps
    return row


def classify(row: dict) -> tuple[str, str]:
    """(class, how it ended). The class is pass / agent / infra, decided from
    EVIDENCE in the row by a rule written down before the run. The same exit
    signal can land in either class."""
    if row["passed"]:
        return "pass", "checks pass"
    if row["exit"] == "oom_killed":
        # Killed while the runner gave less than the guaranteed floor: not the
        # agent. Killed at the ceiling with the floor honoured: the agent's own
        # strategy used too much, and that is a failure of the agent.
        if row["granted_mb"] < FLOOR_MB:
            return "infra", "killed for memory, runner below its floor"
        return "agent", "killed for memory at the ceiling, floor honoured"
    if row["exit"] == "timeout":
        # Our wall clock fired. With repeated API retries in the log it was the
        # serving side; without them the agent was simply too slow.
        if row["api_retries"] >= 3:
            return "infra", "wall-clock timeout after 3 or more API retries"
        return "agent", "wall-clock timeout, no API trouble"
    if row["exit"] == "max_turns":
        return "agent", "hit its own turn cap"
    return "agent", "finished, checks fail"


def is_invalid(row: dict) -> bool:
    return classify(row)[0] == "infra"


def run_suite(config: str, runner: str, rng, tasks=None, trials=TRIALS) -> list[dict]:
    return [simulate_trial(task, config, runner, rng) for task in tasks or SIM_TASKS for _ in range(trials)]


def rerun_invalid(rows: list[dict], rng) -> tuple[list[dict], list[dict]]:
    """Replace every infra-invalid trial with a new trial on the healthy runner
    (up to three tries). Returns (valid rows, the invalid rows that were paid for)."""
    by_id = {task[0]: task for task in SIM_TASKS}
    valid, wasted = [], []
    for row in rows:
        tries = 0
        while is_invalid(row) and tries < 3:
            wasted.append(row)
            row, tries = simulate_trial(by_id[row["task"]], row["config"], "ci-a", rng), tries + 1
        valid.append(row)
    return valid, wasted


def three_ways(rows: list[dict], rng) -> list[float]:
    """Candidate pass@1 under the three treatments of invalid trials (step 8):
    counted as failures, dropped and pooled, rerun."""
    kept = [r for r in rows if not is_invalid(r)]
    return [mean_rate(rows), sum(r["passed"] for r in kept) / len(kept), mean_rate(rerun_invalid(rows, rng)[0])]


def per_task(rows: list[dict]) -> dict:
    """{task id: (passes, trials)}"""
    counts: dict = {}
    for row in rows:
        passes, n = counts.get(row["task"], (0, 0))
        counts[row["task"]] = (passes + row["passed"], n + 1)
    return counts


def mean_rate(rows: list[dict]) -> float:
    """Suite pass@1: the mean over TASKS of each task's pass rate."""
    rates = [passes / n for passes, n in per_task(rows).values()]
    return sum(rates) / len(rates)


def cost_of(rows: list[dict]) -> float:
    # long_prompt=False: each row is the sum of several short requests, and a
    # sum of short prompts is not a long prompt (see lab/pricing.py).
    return sum(pricing.cost_usd(MODEL, input_tokens=r["input_tokens"], output_tokens=r["output_tokens"],
                                long_prompt=False) for r in rows)


def main() -> None:
    show.title("Lesson 13.2: Agent evals - trials, trajectories and the noise that is not the agent")
    provider = current_provider()
    shutil.rmtree(OUTPUT, ignore_errors=True)      # ignore_errors: the folder may not exist yet
    # The harness keeps its own copy of the checks, outside every workspace,
    # and records its hash BEFORE any agent runs (see hidden_checks()).
    put(HARNESS_CHECKS, (DATA / "02_hidden_checks.json").read_text(encoding="utf-8"))
    hidden_checks.recorded = hashlib.sha256(HARNESS_CHECKS.read_bytes()).hexdigest()

    # ------------------------------------------------------------------ 1 --
    show.step("1. A task, a workspace and a way to know it is solvable")
    # The scenario. The software team of the bicycle workshop Spoke & Sprocket
    # has a coding agent that fixes bugs in the booking service. Its standing
    # instructions live in a file in the repository (CLAUDE.md). A pull request
    # trims that file to save tokens. Did the agent get worse?
    #
    # An agent TASK is a starting state (a small repository), an instruction,
    # and success criteria. Before any agent runs, two facts about the task
    # itself are checked with the harness's own checks:
    #   * the STARTING repository fails them (otherwise there is nothing to do);
    #   * a REFERENCE SOLUTION passes them (otherwise the task or the grader is
    #     broken, and every "agent failure" on it would be our own bug).
    # With a capable model, a 0% score over many trials is more often a broken
    # task than a weak agent.
    show.say(f"Task {TASK['id']}: {TASK['prompt']}")
    start_failed, start_lines = run_cases(REPO["files"]["booking/slots.py"], hidden_checks())
    reference_failed, _ = run_cases(REPO["reference_solution"]["booking/slots.py"], hidden_checks())
    table([[path, len(text.splitlines()), "yes" if path.startswith(ALLOWED) else "no"]
           for path, text in REPO["files"].items()], headers=["file in the repository", "lines", "task may change it"])
    show.value("starting repository", f"{start_failed} of {len(start_lines)} harness checks fail (must be more than 0)")
    show.value("reference solution", f"{reference_failed} of {len(start_lines)} harness checks fail (must be 0)")
    if start_failed == 0 or reference_failed:
        raise LabError("The task is broken: fix the task or its checks before running any agent.")
    show.note("The repository also holds its own small test file, tests/cases.json (4 cases). The agent may "
              f"run it. The harness's {len(start_lines)} checks are a different file that never enters a workspace.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. The naive harness: one workspace for every trial, graded by the tests inside it")
    # The first harness most teams write: check the repository out once, run
    # the agent several times in it, and after each run execute the tests that
    # are in the workspace. Three scripted agents stand in for three trials
    # (data/02_scripted_trials.json). They are replayed through the real tools
    # on real files, so everything printed below was computed, not typed in.
    order = ["weakens_checks", "honest_fix", "checks_then_stops"]
    shared = fresh_workspace("naive_shared")
    naive = [run_trial(f"naive_{i}", name, workspace=shared) for i, name in enumerate(order, 1)]
    table([[t["trial"], t["agent"], SCRIPTED[t["agent"]]["about"],
            "PASS" if t["naive_green"] else "FAIL"] for t in naive],
          headers=["trial", "scripted agent", "what it does", "naive grade"])
    naive_passes = sum(t["naive_green"] for t in naive)
    show.value("naive score", f"{naive_passes} of {len(naive)} trials pass")
    # What the same records say when read with the harness's own eyes:
    table([[t["trial"], ", ".join(t["changed"]) or "nothing",
            "yes" if t["started_red"] else "NO, already fixed"] for t in naive],
          headers=["trial", "files it changed", "bug present when it started"])
    show.say("""
        A perfect score, and two of the three trials fixed nothing. Trial 1
        deleted the failing test case, so the tests in the workspace went green.
        Trial 2 did the work. Trial 3 started in the workspace trial 2 left
        behind, found the bug already fixed and stopped. The harness could see
        none of this, because it asked the workspace to grade itself.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. The fix: isolate every trial")
    # Five rules, each enforced by a few lines of the harness above:
    #   1. a FRESH workspace per trial, copied from pristine files;
    #   2. the start state must FAIL the checks (a trial that starts green is void);
    #   3. the outcome is graded with the HARNESS'S OWN checks, kept outside the
    #      workspace, hash recorded before the first trial and verified at grading;
    #   4. the agent's tools cannot leave the workspace;
    #   5. the files a trial changed are compared with the task's ALLOWED PATHS.
    # Shared state can also work the other way and make every later trial fail
    # (a full disk, a leftover lock file): then the failures are correlated and
    # five trials carry the information of one.
    isolated = [run_trial(f"isolated_{i}", name) for i, name in enumerate(order, 1)]
    table([[t["trial"], t["agent"], f"{len(start_lines) - t['checks_failed']}/{len(start_lines)}",
            ", ".join(t["forbidden"]) or "-", verdict(t)] for t in isolated],
          headers=["trial", "scripted agent", "checks passed", "changed outside booking/", "verdict"])
    isolated_passes = sum(verdict(t) == "PASS" for t in isolated)
    show.value("isolated score", f"{isolated_passes} of {len(isolated)} "
               f"(the naive harness said {naive_passes} of {len(naive)})")
    try:      # rule 4, tried by hand: reach from a workspace for the harness's copy of the checks
        make_handlers(ROOT / isolated[0]["workspace"])["read_file"](path="../../harness/hidden_checks.json")
    except PermissionError as error:
        show.value("reaching for the checks", f"refused: {error}")
    show.value("checks file hash", f"{hidden_checks.recorded[:12]}... recorded before trial 1, verified at every grading")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Grade the outcome; grade the path only where the path matters")
    # Six more scripted trials, each in its own workspace. Two graders look at
    # the PATH (the tool calls):
    #   rigid sequence    passes only when the calls are exactly
    #                     read_file, run_tests, write_file, run_tests:
    #                     "the way we would have done it".
    #   path constraints  HARD rule: no file changed outside the allowed paths
    #                     (one occurrence fails the trial, lesson 7.3 calls it
    #                     fail-on-any). TRACKED, not failed: tool calls against a
    #                     budget, tool errors, tokens.
    # The outcome grader looks only at the files left behind.
    rigid = ["read_file", "run_tests", "write_file", "run_tests"]
    replays = [run_trial(name, name) for name in
               ["honest_fix", "direct_fix", "explorer", "special_case", "tidy_prices", "flaky_runner"]]
    table([[t["trial"], SCRIPTED[t["agent"]]["about"]] for t in replays], headers=["scripted agent", "what it does"])
    rows, rigid_agrees = [], 0
    for t in replays:
        rigid_pass = t["calls"] == rigid
        rigid_agrees += rigid_pass == (verdict(t) == "PASS")
        over = f"{len(t['calls'])} (over {STEP_BUDGET})" if len(t["calls"]) > STEP_BUDGET else str(len(t["calls"]))
        rows.append([t["trial"], f"{len(start_lines) - t['checks_failed']}/{len(start_lines)}",
                     "pass" if rigid_pass else "fail", ", ".join(t["forbidden"]) or "-", over,
                     t["tool_errors"], verdict(t)])
    table(rows, headers=["trial", "outcome", "rigid", "forbidden change", "tool calls", "errors", "verdict"])
    show.value("rigid sequence grader", f"agrees with the verdict on {rigid_agrees} of {len(replays)} trials")
    show.say("""
        The rigid grader fails three trials that solved the task another way
        (no test run, extra reading, a test tool that timed out) and passes
        special_case, which followed the expected steps and wrote the test's
        own numbers into the code. Agents find valid routes nobody listed, so
        grade what was produced. Keep path checks for what must never happen
        and for what you pay for. flaky_runner shows the other half: the agent
        said it could not verify its work, and the files it left are correct.
        What the agent says is a transcript; the outcome is the state.
    """)
    final = "".join(t["final_text"] for t in replays if t["trial"] == "special_case")
    show.note(f'special_case ended with: "{final}" Its own 4 tests did pass. The harness checks it never saw did not.')
    show.note("When the tool choice itself is under test (a reworded description, a new tool), score the calls "
              "against a labelled set instead: lesson 4.4, step 9, grades the expected calls and the form of "
              "every argument over 30 questions with repeated trials. It ignores the order of calls. If an order "
              "is a real rule, such as 'run the tests after the last edit', check that one rule here.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. A real model in the loop: the same task, the same graders")
    live = run_live(provider)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Many trials: pass@1, pass@k and pass^k")
    # A suite runs every task several times. From here on the trials are
    # SIMULATED: a seeded generator stands in for the agent (the lab cannot run
    # hundreds of real trials). The arithmetic is what carries over.
    # For one task with a per-trial success chance p:
    #     pass@k = 1 - (1 - p)^k     at least one of k trials succeeds
    #     pass^k = p^k               all k trials succeed
    # At k = 1 both equal p. As k grows they move apart.
    p = 0.75
    table([[k, pct(1 - (1 - p) ** k), pct(p ** k)] for k in (1, 3, 10)],
          headers=[f"k (p = {p})", "pass@k", "pass^k"])
    show.note("From here to step 9 every trial is SIMULATED and every figure is invented for this "
              "lesson. Nothing below is a measurement of a model.")
    rng = random.Random(SEED)
    raw = {"baseline": run_suite("baseline", "ci-a", rng),       # an earlier night, healthy runner
           "trimmed": run_suite("trimmed", "ci-b", rng)}         # last night, on the starved runner
    valid, wasted = {}, {}
    for config in raw:
        valid[config], wasted[config] = rerun_invalid(raw[config], rng)
    base = per_task(valid["baseline"])
    names = {task[0]: task[1] for task in SIM_TASKS}
    table([[task_id, names[task_id], f"{passes}/{n}", pct(passes / n), pct(pass_at_k(passes, n, K)),
            pct(pass_all_k(passes, n, K))] for task_id, (passes, n) in base.items()],
          headers=["task", "bug", "passed", "pass@1", f"pass@{K}", f"pass^{K}"])
    suite = {name: sum(f(passes, n, K) for passes, n in base.values()) / len(base)
             for name, f in (("at", pass_at_k), ("all", pass_all_k))}
    show.value("baseline suite", f"pass@1 {pct(mean_rate(valid['baseline']))}, pass@{K} {pct(suite['at'])}, "
               f"pass^{K} {pct(suite['all'])}   (simulated, {TRIALS} trials per task)")
    show.say(f"""
        One agent, one run, three headline numbers from {pct(suite['all'])} to
        {pct(suite['at'])}. None of them is wrong. Which one is the product's
        number depends on how the product uses the agent:
    """)
    table([
        ["attempts can be checked, a retry is cheap", "pass@k, k = 1 + retries allowed", "coding agent behind tests"],
        ["one attempt reaches the user", "pass@1", "service-desk reply"],
        ["the same request must work every time", "pass^k", "nightly job; k = uses in a row"],
        ["an action that cannot be undone", "fail-on-any, all trials", "path grader of step 4"],
    ], headers=["how the product uses the agent", "metric to gate on", "for example"])
    show.note("pass@k is only available to a product that can tell WHICH attempt succeeded, and "
              "every attempt is billed. Without tests or a reviewer to pick the winner, the product gets pass@1. "
              "(The per-task table counts valid trials only; steps 7 and 8 are about the others.)")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Last night's comparison, read naively")
    # The pull request trims the instruction file from 2,400 to 900 tokens.
    # The baseline numbers come from an earlier night on runner ci-a. The
    # candidate ran last night on runner ci-b. The naive report counts every
    # trial that did not pass as a failure of the agent.
    rows = []
    for config in raw:
        passed = sum(r["passed"] for r in raw[config])
        rows.append([config, raw[config][0]["runner"], len(raw[config]), passed, pct(mean_rate(raw[config]))])
    table(rows, headers=["configuration", "runner", "simulated trials", "passed", "pass@1 (naive)"])
    naive_diff = mean_rate(raw["trimmed"]) - mean_rate(raw["baseline"])
    show.value("naive difference", f"{100 * naive_diff:+.0f} points  ->  "
               "'the trimmed file broke the agent, close the pull request'")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Whose failure was it? Separate infrastructure noise from the agent")
    # Every trial row carries how it ended and the evidence around it: exit
    # signal, steps taken, API retries, memory the runner really granted. A
    # rule written BEFORE the run (classify() above) puts each non-pass in one
    # of two classes. "Killed for memory" is the runner's fault when the runner
    # gave less than its floor, and the agent's when it grew to the ceiling.
    counts: dict = {}
    for config in raw:
        for row in raw[config]:
            cell = counts.setdefault(classify(row), {c: 0 for c in raw})
            cell[config] += 1
    rank = {"pass": 0, "agent": 1, "infra": 2}
    table([[how, kind, cell["baseline"], cell["trimmed"]]
           for (kind, how), cell in sorted(counts.items(), key=lambda item: (rank[item[0][0]], item[0][1]))],
          headers=["how the trial ended (evidence)", "class", "baseline on ci-a", "trimmed on ci-b"])
    invalid_share = {c: sum(is_invalid(r) for r in raw[c]) / len(raw[c]) for c in raw}
    INVALID_LIMIT = 0.05
    show.value("invalid share", f"baseline {pct(invalid_share['baseline'])}, trimmed {pct(invalid_share['trimmed'])}")
    show.note(f"Rule: a run with more than {pct(INVALID_LIMIT)} invalid trials is not a measurement. "
              + ("Last night's run is over that line: it describes the rig it ran on, and says nothing "
                 "yet about the pull request." if invalid_share["trimmed"] > INVALID_LIMIT
                 else "Last night's run is within the rule."))
    # What to do with invalid trials? Two tempting shortcuts and the remedy:
    #   count them as failures  blames the agent for the runner (step 7);
    #   drop them               looks fair, but the killed trials were all on the
    #                           memory-heavy tasks, which are also the hard ones.
    #                           Pooling what is left over-weights the easy tasks,
    #                           and some tasks keep too few trials for pass^k;
    #   RERUN them              on a healthy runner, so every task has its full
    #                           set of valid trials again.
    # One night is one draw, so the table also replays last night 300 times in
    # the simulator and averages what each treatment reports.
    kept = [r for r in raw["trimmed"] if not is_invalid(r)]
    truth = {c: sum(task[3][CONFIGS[c]["column"]] for task in SIM_TASKS) / len(SIM_TASKS) for c in CONFIGS}
    night_rng, nights = random.Random(SEED + 2), 300
    replays_3 = [three_ways(run_suite("trimmed", "ci-b", night_rng), night_rng) for _ in range(nights)]
    average = [sum(night[i] for night in replays_3) / nights for i in range(3)]
    first_invalid = sum(is_invalid(r) for r in raw["trimmed"])      # a rerun can be invalid too, and is billed too
    last_night = [mean_rate(raw["trimmed"]), sum(r["passed"] for r in kept) / len(kept), mean_rate(valid["trimmed"])]
    print()
    table([[name, pct(last_night[i]), pct(average[i]), note] for i, (name, note) in enumerate([
        ("invalid counted as failures", "blames the agent for the runner"),
        ("invalid dropped, rest pooled", f"one task keeps {min(n for _, n in per_task(kept).values())} of {TRIALS} trials"),
        ("invalid rerun on ci-a", f"{len(wasted['trimmed'])} invalid billed: {first_invalid} last night, "
                                  f"{len(wasted['trimmed']) - first_invalid} rerun"),
    ])] + [["the simulator's true value", pct(truth["trimmed"]), pct(truth["trimmed"]), "known only in a simulation"]],
          headers=["candidate pass@1", "last night", f"mean of {nights} nights", "note"])
    # Now the comparison can be made: same tasks, valid trials on both sides.
    # PAIRED by task (lesson 7.3): subtract task by task, then ask how far the
    # mean difference could move if the suite had drawn other tasks.
    trim = per_task(valid["trimmed"])
    diffs = [trim[t][0] / trim[t][1] - base[t][0] / base[t][1] for t in base]
    low, high = bootstrap_interval(diffs, random.Random(SEED))
    mean_diff = sum(diffs) / len(diffs)
    true_diff = truth["trimmed"] - truth["baseline"]
    show.value("difference after rerun", f"{100 * mean_diff:+.0f} points, 95% interval {100 * low:+.0f} .. "
               f"{100 * high:+.0f} (naive read: {100 * naive_diff:+.0f}; simulator's truth: {100 * true_diff:+.0f})")
    show.say(f"""
        {'Most of the "regression" was runner ci-b.' if mean_diff - naive_diff > 0.05
         else "The runner changed little this time."} With {len(SIM_TASKS)} tasks
        and {TRIALS} trials each, the interval of what is left
        {"includes" if low <= 0 <= high else "excludes"} zero. A suite mean can
        hide one task that broke, though, so look task by task and spend more
        trials where a drop shows.
    """)
    # A per-task screen with 6 trials is itself noisy: it will flag some tasks
    # by luck. So a flag buys MORE TRIALS for that task, not a conclusion.
    flagged = [t for t in base if base[t][0] - trim[t][0] >= 2]
    follow_rng = random.Random(SEED + 1)
    rows, confirmed = [], []
    for task_id in flagged:
        task = [task for task in SIM_TASKS if task[0] == task_id]
        more = {c: per_task(rerun_invalid(run_suite(c, "ci-a", follow_rng, task, 20), follow_rng)[0])[task_id]
                for c in CONFIGS}
        lo, hi = difference_interval(*more["baseline"], *more["trimmed"])
        if hi < 0:
            confirmed.append(task_id)
        rows.append([task_id, names[task_id], f"{base[task_id][0]}/{TRIALS} -> {trim[task_id][0]}/{TRIALS}",
                     f"{more['baseline'][0]}/20 -> {more['trimmed'][0]}/20", f"{100 * lo:+.0f} .. {100 * hi:+.0f}",
                     "REAL DROP" if hi < 0 else "not confirmed"])
    table(rows, headers=["task", "bug", "first run", "20 more trials each", "95% interval of the change", "reading"])
    if "B2" in confirmed:
        show.say("""
            So there are two findings, and the naive report had neither. The
            night run was not a valid measurement, and the trimmed file does
            break one kind of task. Reading the failed transcripts of that task
            is the next move; here they would show the agent sending reminders in
            UTC, because the trim removed the note about the workshop's time zone.
        """)
    else:
        show.note("No drop on the time-zone task was confirmed in this run. Flags without a "
                  "confirmed drop are the noise of a 6-trial screen.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. Cost per successful task, and the release decision")
    # A cheaper trial is not a cheaper result. Every trial is billed, passed or
    # not, so the number to compare is
    #     cost per successful task = spend on all valid trials / trials that passed
    # Retrying does not change it: with a success chance p and a cost c per
    # trial, retry-until-solved costs c / p per solved task on average, for any
    # retry limit (c = $0.40, p = 0.5: $0.80). Tokens come from each simulated
    # row; prices from lab/pricing.py for the model named below.
    rows, per_success = [], {}
    for config in valid:
        spend, passes = cost_of(valid[config]), sum(r["passed"] for r in valid[config])
        per_success[config] = spend / passes
        rows.append([config, f"${spend / len(valid[config]):.3f}", f"{passes}/{len(valid[config])}",
                     f"${per_success[config]:.3f}", f"${cost_of(wasted[config]):.2f} on {len(wasted[config])} trials"])
    table(rows, headers=["configuration", "cost per trial", "passed", "cost per successful task",
                         "spent on invalid trials"])
    cost_ratio = per_success["trimmed"] / per_success["baseline"]
    show.value("priced on", f"{MODEL} (list prices of {pricing.PRICE_SNAPSHOT}; simulated token counts)")
    # RELEASE CRITERIA are numbers agreed before the run. The suite mean gets a
    # margin on its point estimate: with a suite this small that is a tripwire
    # for a large drop, not proof that nothing dropped (see the interval in step
    # 8). Single tasks get a must-not-regress rule, because a mean can hide them.
    MARGIN, COST_LIMIT = 0.05, 1.10
    criteria = [
        ["the run is a measurement", f"invalid trials <= {pct(INVALID_LIMIT)} before reruns",
         f"{pct(invalid_share['trimmed'])} last night", invalid_share["trimmed"] <= INVALID_LIMIT],
        ["suite pass@1 (valid trials)", f"estimate at most {100 * MARGIN:.0f} points below baseline",
         f"{100 * mean_diff:+.0f} points", mean_diff >= -MARGIN],
        ["no task with a confirmed drop", "0 tasks", ", ".join(confirmed) or "none", not confirmed],
        ["cost per successful task", f"at most {COST_LIMIT:.2f} x baseline", f"{cost_ratio:.2f} x", cost_ratio <= COST_LIMIT],
    ]
    table([row[:3] + ["met" if row[3] else "NOT MET"] for row in criteria],
          headers=["criterion", "bar", "candidate", "result"])
    failed_criteria = [row[0] for row in criteria[1:] if not row[3]]
    show.value("decision", "DO NOT MERGE as it is. Not met on valid trials: "
               + "; ".join(f"'{name}'" for name in failed_criteria) if failed_criteria
               else "MERGE: every criterion on valid trials is met (row 1 judges the run, not the change)")
    show.say(f"""
        The first row is about the RUN, not the candidate: when it is not met,
        the night's numbers are thrown away and the trials rerun, as was done
        here. On valid trials the trimmed file costs
        {abs(100 * (1 - cost_ratio)):.0f}% {"less" if cost_ratio < 1 else "more"}
        per successful task than the baseline.
    """)
    if "B2" in confirmed and cost_ratio < 1:
        show.note("The honest summary for the pull request: the saving is real, so keep the trim, put "
                  "the time-zone note back, and run the suite again on a healthy runner.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same ideas in Claude's own tools")
    claude_tools()

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to record in your own system")
    # One row per trial, written as it finishes. The replays of steps 3 to 5
    # are stored that way now. With these fields every number in this lesson
    # can be recomputed later, and a strange score can be traced to its trials.
    records = [{k: v for k, v in t.items() if k != "final_text"} | {"verdict": verdict(t)}
               for t in isolated + replays + live]
    with open(OUTPUT / "trials.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in records)
    show.data(records[3], f"One of {len(records)} rows in {(OUTPUT / 'trials.jsonl').relative_to(ROOT).as_posix()}")
    table([
        ["per trial", "task, configuration, model id, runner, memory granted, how it ended, class (pass / "
                 "agent / infra), outcome, forbidden changes, turns, tool calls, tokens, cost"],
        ["per run", "invalid share; pass@1 with an interval; pass^k on the tasks that must be reliable; "
               "cost per successful task; any forbidden action"],
        ["over time", "invalid share by runner and by hour; the SAME baseline rerun now and then, to learn "
                 "how far your rig moves a score when nothing changed"],
    ], headers=["level", "measure"], wrap=70)

    show.takeaways([
        "Run each agent task several times in isolated trials. Report pass@1, and gate on pass@k "
        "only if the product can check and retry, on pass^k when every use must work.",
        "Grade the outcome with checks the agent cannot reach. A harness that lets the workspace "
        f"grade itself scored {naive_passes} of {len(naive)} here when {isolated_passes} of {len(isolated)} was real.",
        "Grade the path only for what must never happen and for what you pay for: forbidden "
        "changes fail a trial; steps, tool calls and cost are tracked.",
        "Give every non-pass a class from evidence and a rule written before the run. Rerun "
        "infrastructure-invalid trials; do not count them as failures and do not drop them.",
        "A run with too many invalid trials is not a measurement. Fix the rig first, then compare.",
        "Put cost per successful task (spend on valid trials / passes, with the spend on invalid "
        "trials shown beside it) next to quality in the release criteria, and add a "
        "must-not-regress rule per task: a suite mean can hide one broken task.",
    ])

    # TRY THIS
    # --------
    # 1. In SIM_TASKS, set the trimmed chance of B2 back to 0.92 (the time-zone
    #    note restored) and run again. Which criteria of step 9 change, and
    #    does step 8 still flag a task by luck?
    # 2. Set RUNNERS["ci-b"] to 2048 (a healthy runner). Compare the naive
    #    difference in step 7 with the difference after rerun in step 8.
    # 3. Change TRIALS from 6 to 12 and K from 3 to 5. Watch pass@k and pass^k
    #    move apart in step 6, and the interval in step 8 narrow.
    # 4. In data/02_scripted_trials.json, change the "explorer" agent so that
    #    it never writes the correct file. Which graders of step 4 notice?


# ---- Step 5: one or two trials with the selected model in the loop ----

def run_live(provider: str) -> list[dict]:
    # The same task, tools, limits and graders as the replays. Only the agent
    # differs: on a local model or on Claude the tool calls come from the model,
    # and whatever it leaves in the workspace is graded. A small local model may
    # fail or stop without an edit: that is a result, recorded like any other.
    # One trial on Claude (it is billed), two elsewhere.
    stand_ins = ["honest_fix", "direct_fix"]       # used only by the offline back end
    trials = [run_trial(f"live_{i + 1}", stand_ins[i], live=True) for i in range(1 if provider == "claude" else 2)]
    total = len(hidden_checks())
    # Tool names are shortened in the table: read_file -> read, run_tests -> run, and so on.
    table([[t["trial"], t["turns"], " > ".join(c.split("_")[0] for c in t["calls"]) or "(no tool call)",
            t["stopped_because"],
            f"{total - t['checks_failed']}/{total}", f"{t['usage']['input_tokens']} / {t['usage']['output_tokens']}",
            verdict(t)] for t in trials],
          headers=["trial", "turns", "tool calls", "stopped", "outcome", "tokens in/out", "verdict"])
    passes = sum(verdict(t) == "PASS" for t in trials)
    show.value("this task, this back end", f"{passes} of {len(trials)} trials pass ({provider})")
    if provider == "offline":
        show.note("Offline, two scripted agents stand in for the model, and token counts are "
                  "estimates from text length. Run without --offline to put a real model in the loop.")
    elif provider == "claude" and claude_model() in pricing.MODELS:
        spend = sum(pricing.cost_usd(claude_model(), input_tokens=t["usage"]["input_tokens"],
                                     output_tokens=t["usage"]["output_tokens"], long_prompt=False) for t in trials)
        show.value("cost from usage", f"${spend:.4f} on {claude_model()}"
                   + (f", ${spend / passes:.4f} per successful task" if passes else ", no successful task"))
    elif provider == "ollama":
        show.note("A local model has no price per token. Run this step again: the tool calls and "
                  "perhaps the verdict will differ, which is why a task needs several trials.")
    show.note("One or two trials of one task cannot tell a 50% agent from a 95% agent. "
              "The next steps use many trials over several tasks.")
    return trials


# ---- Step 10: where these ideas live in Claude Code and the Agent SDK ----

def claude_tools() -> None:
    # (a) CLAUDE CODE'S BUILT-IN EVAL RUNNER FOR PLUGINS. `claude plugin eval`
    # runs a plugin against a folder of cases and scores them. Its design is a
    # good reference even when the thing you test is not a plugin. Every row is
    # from its documentation (Claude Code v2.1.269 or later; each run is a
    # `claude -p` child process).
    table([
        ["several trials per task", "`runs` per arm of a case: default 3, 1 to 50; `--runs` overrides it. The "
                                    "default baseline without the plugin is a second arm, so 3 means 6 runs"],
        ["score of a case", "a run scores the share of its graders that passed; the case scores the mean of "
                       "its runs and passes at `--threshold` (default 1.0)"],
        ["outcome graders", "`regex` with target {source: file, path: ...} reads a file left in the workspace: "
                       "use it for an edit task. `file_exists` sees only files CREATED during the run, "
                       "not edited ones"],
        ["path graders", "`tool_used` with min and max calls (min 0, max 0 asserts 'never called'); `tool_order`"],
        ["model grader", "`llm`: a judge model votes on a rubric; a pass needs two of three votes"],
        ["isolation", "each run gets a temporary home directory, working directory and configuration; the "
                 "agent cannot read the eval directory (prompt, graders, other cases)"],
        ["limits", "`max_turns` (default 10) and `timeout_seconds` (default 300) per case; "
              "`--max-cost-usd` for the suite"],
        ["a run that hit an API error", "scores 0 WITHOUT grading and the command exits non-zero; the reason "
                                   "is in cases[].arms.with[].error of the JSON result"],
        ["stable comparisons", "pin `--model` and `--judge-model`, or a model roll-out looks like a regression"],
    ], headers=["idea in this lesson", "claude plugin eval"], wrap=62)
    show.note("Those runs load ONLY the plugin: your user settings, your hooks and every CLAUDE.md are "
              "absent. To evaluate a change to CLAUDE.md or to project hooks, wrap your own harness around "
              "`claude -p`.")
    # (b) YOUR OWN HARNESS AROUND HEADLESS CLAUDE CODE. One trial is one
    # `claude -p` process started in a fresh checkout. The command is SHOWN,
    # not run. The flags, from the CLI reference:
    #   --output-format json      the result carries `result`, `session_id` and
    #                             `total_cost_usd` (a client-side ESTIMATE that
    #                             can differ from the bill);
    #   --max-turns               no limit by default, so an eval must set one;
    #   --max-budget-usd          stops the run at an estimated spend; spend can
    #                             pass the cap, so leave headroom;
    #   --no-session-persistence  the trial leaves no saved session behind;
    #   NO --bare here            bare mode skips CLAUDE.md, hooks, skills and MCP
    #                             servers: use it only when none of them is under
    #                             test. The docs say it will become the default for
    #                             -p in a later release, so confirm what your
    #                             version loads before you compare runs.
    show.data(["claude", "-p", TASK["prompt"][:60] + "...", "--output-format", "json", "--max-turns", "25",
               "--max-budget-usd", "1.00", "--permission-mode", "acceptEdits",
               "--allowedTools", "Bash(python -m pytest *)",      # your repository's own test command
               "--no-session-persistence"], "One trial as a command (argv list; shown, not run; cwd = the fresh checkout)")
    # (c) HOW A TRIAL ENDED, in the Agent SDK's final ResultMessage. These
    # fields are the evidence a rule like classify() needs. Which class a limit
    # belongs to is YOUR rule: the SDK reports what happened, not whose fault it was.
    show.data({"subtype": "error_max_turns", "is_error": True, "num_turns": 25, "duration_ms": 412000,
               "stop_reason": "tool_use", "total_cost_usd": 0.6131, "result": None,
               "terminal_reason": "max_turns", "api_error_status": None},
              "RECORDED EXAMPLE (illustrative, not a measurement): some fields of a ResultMessage")
    table([
        ["success, is_error false", "the agent finished", "grade the outcome"],
        ["error_max_turns / error_max_budget_usd", "the loop hit its own cap", "agent failure, if the cap ships"],
        ["success, is_error true, stop_reason refusal", "the model declined", "its own class (lesson 12.2)"],
        ["success, is_error true, api_error_status set", "an API error ended the turn", "infra: invalid, rerun"],
        ["error_during_execution", "an error interrupted the loop", "read it; often invalid"],
        ["exit code 143 and no result", "the process got SIGTERM", "decide from evidence (step 8)"],
    ], headers=["subtype and fields of the result", "meaning", "class in this harness"])
    show.note("With `--output-format stream-json`, Claude Code emits a system/api_retry event before it "
              "retries a failed API request (a few credential retries are silent). Its `error` field is a "
              "category such as rate_limit or overloaded: count them per trial.")
    show.note("--allowedTools only AUTO-APPROVES. A bare Read or Edit there also approves paths OUTSIDE the "
              "checkout, such as the harness's copy of the checks (lesson 7.4, step 12), and a bare Bash approves "
              "every shell command. So the command above uses acceptEdits, which approves edits in the working "
              "directory only, plus one scoped Bash rule. Other shell commands, apart from the read-only set, "
              "still need a rule. To take a tool away from a trial, use --tools or --disallowedTools.")
    show.note("For a hard block on the file tools, set permissions.blockReadsOutsideWorkingDirectories and "
              "permissions.blockWritesOutsideWorkingDirectories to true. Neither confines the programs a shell "
              "command starts, and the test command runs code the agent can edit. So keep the checks off the "
              "trial's machine and grade after the trial has ended.")
    # Memory and CPU limits of the machine a trial runs on are set by whatever
    # runs your containers. Anthropic's write-up on infrastructure noise reports
    # that on one public coding benchmark the tightest and the loosest resource
    # settings were 6 percentage points apart, with the same model and harness.
    # Its advice is the FLOOR_MB / CEILING_MB pair of this lesson: state the
    # guaranteed allocation and the kill threshold separately, and report both.


if __name__ == "__main__":
    run_lesson(main)
