"""
Lesson 9.5: Should it stay a workflow? - moving a running system with production data

WHAT YOU WILL LEARN
-------------------
* How to read a production task log per route: cost per COMPLETED task, success
  rate, turns and tool calls, p50 and p95 latency, and how wide the spread is.
* Why a route average hides the decision, and how cohorts, failure classes and
  tool paths show which part of a route sits on the wrong rung of the ladder.
* A break-even you can compute before any candidate exists, and guardrail
  metrics that a cheaper or better design is still not allowed to break.
* The mechanics of the move: a shadow run, a router for a hybrid, a canary with
  rollback criteria written before the start, and a comparison per cohort.
* How to score the choice of one harness for a whole team, and what one shared
  harness buys the people who operate it.
* What a grader loop and a vote cost against one plain call, and the two facts
  that say which of them fits.

WHY IT MATTERS
--------------
Lesson 5.1 chose a design before anything was built. A year later the system
runs, and someone proposes to "make the returns desk an agent" or to "turn the
booking agent back into a script". Both proposals are usually argued from one
average and one anecdote. The log already holds the answer, cut the right way:
which tickets fail, what a failure costs, and where the model's freedom is
used. A move decided from that evidence, tried in the shadow first and rolled
out behind written stop rules, can be undone in an hour. A move decided from
the average is found out by customers.

HOW TO RUN
----------
    python run.py 9.5                    steps 1-5 and 7-11 are a simulation; step 6 asks your local model
    python run.py 9.5 --offline          everything scripted, the same output every run
    python run.py 9.5 --provider claude  step 6 makes one small Claude call

WORDS USED
----------
route            one kind of work with its own entry point: here "returns" and "booking".
ladder           single call, workflow, agent, hybrid: the designs of lesson 5.1, simplest first.
cohort           a group of tasks that share a property (here: the kind of ticket).
completed task   a task the system resolved correctly without a person stepping in.
loaded cost      model cost plus what a failed task costs in staff time or money.
p50 / p95        the value that half / 95% of the tasks stay at or under.
guardrail metric a number that must not get worse, whatever else improves.
break-even       the point where the candidate's extra cost equals what it saves.
shadow run       the candidate handles copies of live tasks; its actions are recorded, never carried out.
canary           a small, fixed share of live tasks goes to the candidate first.
rollback         returning all traffic to the old design; its triggers are written in advance.
router           the step that decides which design handles a task.
harness          the code that runs the loop around the model: tools, limits, records.
grader loop      draft, check, revise, with a cap; also called evaluator-optimizer.
vote             several independent samples of one call; the majority answer wins.
slip / misread   a wrong answer that changes when you sample again / that comes back the same.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv          # noqa: E402
import hashlib      # noqa: E402
import json         # noqa: E402
import math         # noqa: E402
import random       # noqa: E402
import statistics   # noqa: E402
from collections import Counter  # noqa: E402

from lab import ROOT, LabError, chat, claude_request, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (product facts in steps 9 and 11 and in the comments of step 8 come from these pages)
#   https://www.anthropic.com/engineering/building-effective-agents
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-runner
#   https://platform.claude.com/docs/en/build-with-claude/batch-processing
#   https://platform.claude.com/docs/en/managed-agents/overview
#   https://platform.claude.com/docs/en/managed-agents/agent-setup
#   https://platform.claude.com/docs/en/managed-agents/sessions
#   https://platform.claude.com/docs/en/managed-agents/session-observability
#   https://platform.claude.com/docs/en/managed-agents/budgets
#   https://platform.claude.com/docs/en/managed-agents/define-outcomes
#   https://platform.claude.com/docs/en/managed-agents/reference
#   https://platform.claude.com/docs/en/api/beta/sessions/create
#   https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api
#   https://code.claude.com/docs/en/agent-sdk/overview
#   https://code.claude.com/docs/en/agent-sdk/agent-loop
#   https://code.claude.com/docs/en/agent-sdk/cost-tracking
#   https://code.claude.com/docs/en/agent-sdk/python

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_9_5"      # the task log is written here on every run
CFG = json.loads((DATA / "05_routes.json").read_text(encoding="utf-8"))

# Both routes run on the SAME model, so every difference below comes from the
# design, not the tier (a cheaper tier for easy work is another lever: lesson 14.2).
MODEL = CFG["model"] if CFG["model"] in pricing.MODELS else "claude-sonnet-5-5"
HUMAN = CFG["human_cost_usd"]       # what one failed task costs, by failure class
RULES = CFG["decision"]             # thresholds written down before any candidate ran


# --------------------------------------------------------------------------- #
# The simulator: one task on one design
# --------------------------------------------------------------------------- #

def run_design(route: str, task: dict, design: str, *, gate: bool = False, effect: dict | None = None) -> dict:
    """Handle one task with one design and return its log row.

    This stands in for production: every value is SIMULATED from the made-up
    parameters in data/05_routes.json. The rest of the lesson works from the
    rows, as you would. The random stream is seeded from the task id and the
    design, so a task on a design always gives the same row, whatever ran
    before it. Only random() is used; Python keeps its sequence stable."""
    draw = random.Random(f"{CFG['seed']}|{task['task_id']}|{design}").random
    shapes, clock = CFG["designs"], CFG["designs"]["seconds"]
    how = dict(CFG["behaviour"][route][task["cohort"]][design], **(effect or {}))
    size = 0.85 + 0.3 * draw()          # this task is a little shorter or longer than typical
    outcome = None
    if design == "agent":
        # AN AGENT'S SHAPE IS NOT FIXED. Most tasks of an easy cohort follow one
        # usual tool path. The others run on: after each turn there is a chance
        # of one more, up to the cap. That geometric tail is where an agent's
        # p95 and its cost spread come from.
        agent = shapes["agent"]
        if draw() < how["main_share"]:
            path = list(how["main_path"])
            turns = len(path) + 1                     # one turn per tool call, then the answer
        else:
            turns = how["base_turns"]
            while turns < agent["max_turns"] and draw() < how["more"]:
                turns += 1
            tools = CFG["agent_tools"][route]
            path = [tools[int(draw() * len(tools))] for _ in range(turns - 1)]
            if turns >= agent["max_turns"]:
                outcome = "max_turns"                 # the cap fired: handed to a person
        # Usage in the four counts the Messages API reports (lesson 1.6). The
        # system prompt and tool definitions are written to the cache on the
        # first turn and read from it on the later ones (lesson 1.7); the
        # growing history is ordinary input, sent again on every turn.
        usage = {"input_tokens": round(agent["user_tokens"] * turns
                                       + agent["history_growth"] * size * turns * (turns - 1) / 2),
                 "cache_creation_input_tokens": agent["prefix_tokens"],
                 "cache_read_input_tokens": agent["prefix_tokens"] * (turns - 1),
                 "output_tokens": round(agent["output_per_turn"] * size * turns)}
    else:
        # A FIXED DESIGN HAS A FIXED SHAPE: the code decides how many model calls
        # there are and which lookups run. Only the text length varies.
        shape = shapes[design]
        turns = how.get("calls", shape["calls"])
        path = list(how.get("path", CFG["routes"][route]["fixed_path"]))
        usage = {"input_tokens": round(shape["input_per_call"] * size * turns),
                 "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                 "output_tokens": round(shape["output_per_call"] * size * turns)}
    if outcome is None:
        if draw() < how["p_ok"]:
            outcome = "resolved"
        else:
            outcome = "wrong_answer" if draw() < how["wrong"] else "escalated"
    if draw() < how["breach"]:
        # An action outside policy (a refund the rules do not allow, a slot booked
        # twice). With a GATE, code checks the action first, refuses it and hands
        # the task to a person. Without one, the action is carried out.
        outcome = "escalated" if gate else "policy_breach"
    seconds = (turns * clock["per_call"] + usage["output_tokens"] / clock["output_tokens_per_second"]
               + len(path) * clock["per_tool_call"]) * (0.8 + 0.5 * draw())
    if draw() < clock["slow_task_share"]:
        seconds *= clock["slow_task_factor"]          # a slow day at a tool or at the API
    # long_prompt=False: the usage of a task is the SUM of several short requests,
    # and a sum of short prompts must not be priced on a long-prompt rate card.
    return {**task, "design": design, "outcome": outcome, "turns": turns, "tool_calls": len(path),
            "tool_path": ">".join(path), **usage, "seconds": round(seconds, 1),
            "model_usd": pricing.cost_of_usage(MODEL, usage, long_prompt=False)}


def make_tasks(route: str, count: int, prefix: str) -> list[dict]:
    """`count` incoming tasks: an id, the TRUE cohort and the router's label.
    The true cohort is not free in real life: it comes from the person who
    closed the ticket or from an audit of a sample. The label can be wrong."""
    draw = random.Random(f"{CFG['seed']}|{route}|{prefix}").random
    shares = CFG["routes"][route]["cohorts"]
    tasks = []
    for number in range(1, count + 1):
        left, cohort = draw(), ""
        for cohort, share in shares.items():
            left -= share
            if left < 0:
                break
        how = CFG["behaviour"][route][cohort]
        label = cohort if draw() < how["router_ok"] else how["router_else"]
        tasks.append({"task_id": f"{prefix}-{number:05d}", "route": route, "cohort": cohort, "router_label": label})
    return tasks


def run_plan(route: str, log: list[dict], plan, *, gate: bool = True) -> list[dict]:
    """The route's logged tasks under another plan. `plan` is one design for
    every task, or a table {router label: design}. A task whose design does not
    change keeps its production row; the others are run on the new design."""
    today = CFG["routes"][route]["design_today"]
    rows = []
    for row in log:
        design = plan if isinstance(plan, str) else plan[row["router_label"]]
        rows.append(row if design == today else run_design(route, row, design, gate=gate))
    return rows


# --------------------------------------------------------------------------- #
# Reading a log
# --------------------------------------------------------------------------- #

def pct(value, digits: int = 1) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def percentile(values, q: float) -> float:
    """Nearest-rank percentile: the smallest value that has at least a share q
    of the data at or below it. Check: for 1..20, q=0.95 gives the 19th value."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def loaded(row: dict) -> float:
    """What the task really cost: the model bill plus the cost of its failure."""
    return row["model_usd"] + HUMAN.get(row["outcome"], 0.0)


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    done = sum(1 for row in rows if row["outcome"] == "resolved")
    model = sum(row["model_usd"] for row in rows)
    full = sum(loaded(row) for row in rows)
    costs = [row["model_usd"] for row in rows]
    seconds = [row["seconds"] for row in rows]
    return {"n": n, "done": done, "success": done / n, "model_usd": model / n, "loaded_usd": full / n,
            "failure_usd": (full - model) / n,                    # failure cost per task
            "model_per_done": model / done if done else None,     # model bill / completed tasks
            "loaded_per_done": full / done if done else None,     # everything / completed tasks
            "turns": statistics.mean(row["turns"] for row in rows),
            "max_turns": max(row["turns"] for row in rows),
            "tools": statistics.mean(row["tool_calls"] for row in rows),
            "cost_p50": percentile(costs, 0.5), "cost_p95": percentile(costs, 0.95),
            # Coefficient of variation: standard deviation / mean. 0.1 means "every
            # task costs about the same"; 0.8 means the mean describes few tasks.
            "cost_cv": statistics.pstdev(costs) / (model / n),
            "p50": percentile(seconds, 0.5), "p95": percentile(seconds, 0.95),
            "breaches": sum(1 for row in rows if row["outcome"] == "policy_breach")}


def group(rows: list[dict], key: str) -> dict:
    groups: dict = {}
    for row in rows:
        groups.setdefault(row[key], []).append(row)
    return groups


def top_path(rows: list[dict]) -> tuple[float, str]:
    """The commonest tool path and the share of tasks that followed it exactly."""
    counts = {path: len(members) for path, members in group(rows, "tool_path").items()}
    path = max(counts, key=counts.get)
    return counts[path] / len(rows), path


def upper_bound(events: int, n: int, confidence: float = 0.95) -> float:
    """The exact one-sided upper bound for a rate (Clopper-Pearson): the largest
    true rate that would still show `events` or fewer in n tasks with a chance
    of 5%. For zero events it is 1 - 0.05**(1/n), close to 3/n (the "rule of
    three"): 0 breaches in 300 tasks proves only "below 1.0%", not "never"."""
    if events >= n:
        return 1.0

    def chance_of_so_few(rate: float) -> float:
        return sum(math.comb(n, k) * rate ** k * (1 - rate) ** (n - k) for k in range(events + 1))

    low, high = events / n, 1.0
    for _ in range(40):                       # bisection: halve the range 40 times
        middle = (low + high) / 2
        low, high = (middle, high) if chance_of_so_few(middle) > 1 - confidence else (low, middle)
    return high


def mean_interval(values: list[float], seed: str, draws: int = 500) -> tuple[float, float]:
    """A 95% interval for the mean by resampling the tasks with replacement
    (the bootstrap of lesson 7.3). Used on PAIRED differences: the same task on
    the old design and on the new one, subtracted task by task."""
    draw = random.Random(seed).random
    count = len(values)
    means = sorted(sum(values[int(draw() * count)] for _ in range(count)) / count for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


# --------------------------------------------------------------------------- #
# The decision rule (step 4) and the verdict after a shadow run (step 5)
# --------------------------------------------------------------------------- #

def decide(card: dict, human: float = 1.0, price: float = 1.0) -> tuple[str, str]:
    """Should this cohort leave its rung? Decided from the log alone. (`human`
    and `price` scale failure costs and model prices, for step 10.)

    UP (a workflow today). A candidate pays for itself only if
        its model cost + its failure cost  <  today's model cost + today's failure cost
    so it must REMOVE more failure cost per task than it ADDS model cost. The
    added cost is priced at a bad day (the p95 agent task in our own log) and
    the bar is stated as a share of today's failure cost. No candidate removes
    every failure, and each brings failure kinds of its own, so the team only
    tries one where that share is small.

    DOWN (an agent today). Lesson 5.1 asks "can the steps be written down in
    advance?". The log answers it: the share of tasks that took the same tool
    path. High enough, and the model's freedom is not used."""
    if card["today"] == "workflow":
        extra = (card["agent_usd"] - card["model_usd"]) * price
        share = extra / (card["failure_usd"] * human) if card["failure_usd"] else 9.99
        if share > RULES["max_share_of_failure_cost_to_remove"]:
            return "stay", f"an agent would have to remove {pct(share, 0)} of today's failure cost"
        return "shadow an agent", f"it pays if it removes over {pct(share, 0)} of today's failure cost"
    if card["top_share"] < RULES["path_share_for_fixed_steps"]:
        return "stay", f"paths vary: the commonest covers {pct(card['top_share'], 0)} of tasks"
    simpler = "single call" if card["top_tools"] <= 1 else "workflow"
    return f"shadow a {simpler}", f"{pct(card['top_share'], 0)} of tasks take the same {card['top_tools']}-tool path"


def after_shadow(low: float, high: float, candidate_is_simpler: bool) -> str:
    """The verdict on one cohort from the interval of its saving per task.
    When the numbers cannot tell two designs apart, the SIMPLER one wins: that
    is the ladder's rule (add complexity only when it demonstrably pays)."""
    if low > 0:
        return "MOVE: cheaper per task"
    if high < 0:
        return "STAY: dearer per task"
    return "MOVE: a tie goes to the simpler design" if candidate_is_simpler else "STAY: a tie goes to the simpler design"


def shadow_pairs(route: str, log: list[dict], plan: dict, gate: bool) -> list[tuple[dict, dict]]:
    """(production row, candidate row) for every logged task that `plan` would
    hand to a different design than today's."""
    moved = run_plan(route, log, plan, gate=gate)
    return [(old, new) for old, new in zip(log, moved) if new is not old]


# --------------------------------------------------------------------------- #
# The router check (step 6) and the canary (step 7)
# --------------------------------------------------------------------------- #

def parse_labels(text: str, allowed: list[str], ids: list[str]) -> dict:
    """{ticket id: cohort or None}. A model may answer in another shape, add
    prose or skip a ticket. None means "no usable label", and the caller sends
    that ticket down the default route instead of guessing."""
    labels = {ticket: None for ticket in ids}
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return labels
    items = data.get("labels") if isinstance(data, dict) else None
    for item in items if isinstance(items, list) else []:
        ticket, cohort = (item.get("id"), item.get("cohort")) if isinstance(item, dict) else (None, None)
        if isinstance(ticket, str) and ticket in labels and cohort in allowed:
            labels[ticket] = cohort
    return labels


def bucket(task_id: str) -> int:
    """A STICKY BUCKET from 0 to 99, computed from the id alone. A task (in real
    life: a customer) with bucket below the canary share goes to the candidate.
    No table of assignments is needed, the same id always lands in the same arm,
    and raising the share only ADDS ids to the candidate's side."""
    return int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:8], 16) % 100


def canary_stage(tag: str, stage: dict, effects: list[dict], shadow_success: dict, designs: dict) -> dict:
    """Run one stage of the returns canary and judge it against the written plan.
    `designs` is the hybrid's table {router label: design}."""
    route, plan = CFG["routes"]["returns"], CFG["canary"]
    incoming = make_tasks("returns", round(route["tasks_per_month"] / 30 * stage["days"]), tag)
    arms: dict = {"candidate": [], "control": []}
    for task in incoming:
        if designs[task["router_label"]] != "agent":
            continue                                  # the router keeps it on the workflow in both arms
        if bucket(task["task_id"]) < stage["share"]:
            effect = next(({"p_ok": e["p_ok"], "more": e["more"]} for e in effects
                           if stage["share"] >= e["from_share"] and e["cohort"] == task["cohort"]), None)
            arms["candidate"].append(run_design("returns", task, "agent", gate=True, effect=effect))
        else:
            arms["control"].append(run_design("returns", task, "workflow"))
    if not arms["candidate"] or not arms["control"]:
        return {"new": None, "old": None, "decision": "HOLD", "why": "one arm has no tasks yet", "judged": []}
    new, old = summarise(arms["candidate"]), summarise(arms["control"])
    stop = rollback_reason(arms, new, plan, shadow_success)
    judged = [cohort for cohort, rows in group(arms["candidate"], "cohort").items()
              if len(rows) >= plan["min_n_per_cohort"] and cohort in shadow_success]
    decision = "ROLLBACK" if stop else "ADVANCE"
    if not stop and plan["hold_if"]["loaded_cost_above_control"] and new["loaded_usd"] > old["loaded_usd"]:
        decision, stop = "HOLD", "the candidate's loaded cost per task is above the control's"
    return {"new": new, "old": old, "decision": decision, "why": stop, "judged": judged}


def rollback_reason(arms: dict, new: dict, plan: dict, shadow_success: dict) -> str:
    """The first written rollback criterion that fires, or '' when none does."""
    rule = plan["rollback_if"]
    if rule["any_policy_breach"] and new["breaches"]:
        return f"{new['breaches']} action(s) outside policy got past the gate"
    if new["p95"] > rule["p95_seconds_over"]:
        return f"p95 latency {new['p95']:.0f} s is over the {rule['p95_seconds_over']} s ceiling"
    control = group(arms["control"], "cohort")
    for cohort, rows in group(arms["candidate"], "cohort").items():
        if len(rows) < plan["min_n_per_cohort"] or cohort not in shadow_success:
            continue                                  # too few tasks to judge this cohort yet
        live = summarise(rows)["success"]
        if cohort in control and live < summarise(control[cohort])["success"] - rule["success_points_below_control"] / 100:
            return f"{cohort}: {pct(live, 0)} resolved, below the control arm"
        if live < shadow_success[cohort] - rule["success_points_below_shadow"] / 100:
            return (f"{cohort}: {pct(live, 0)} resolved live against {pct(shadow_success[cohort], 0)} in the "
                    f"shadow run, more than {rule['success_points_below_shadow']} points short")
    return ""


# --------------------------------------------------------------------------- #
# Patterns around one fixed step (step 11)
# --------------------------------------------------------------------------- #

def samples(row: dict, count: int = 3) -> list[str]:
    """`count` independent decisions on one logged task. The first IS the logged
    one, so every pattern is compared with production on the same draft.

    A wrong decision is one of two kinds. A MISREAD comes back on every sample:
    the prompt or the data leads the model there. A SLIP is chance: the next
    sample is usually right, and when it slips too, it slips differently. The
    slip rate follows from the workflow's failure rate, so samples 2 and 3 fail
    about as often as the log does."""
    draw = random.Random(f"{CFG['seed']}|{row['task_id']}|samples").random
    failing = 1 - CFG["behaviour"][row["route"]][row["cohort"]]["workflow"]["p_ok"]
    misread = failing * CFG["patterns"]["cohorts"][row["cohort"]]["repeats"]
    slip = (failing - misread) / (1 - misread)
    if row["outcome"] == "resolved":
        first = "right"
    else:
        first = "misread" if draw() < misread / failing else "slip 1"
    rest = ["misread" if first == "misread" else f"slip {n}" if draw() < slip else "right" for n in range(2, count + 1)]
    return [first] + rest


def call_cost(output_tokens: int, draw) -> tuple[float, float]:
    """(dollars, seconds) of one extra model call around the decision step."""
    clock = CFG["designs"]["seconds"]
    return (pricing.cost_usd(MODEL, input_tokens=CFG["patterns"]["input_tokens"], output_tokens=output_tokens),
            (clock["per_call"] + output_tokens / clock["output_tokens_per_second"]) * (0.8 + 0.5 * draw()))


def with_vote(row: dict) -> dict:
    """VOTING: three samples side by side, the majority wins. Two extra calls are
    billed; the wait grows only by how much the slowest sample trails the first.
    No majority means the samples disagree, and a person decides."""
    draw = random.Random(f"{CFG['seed']}|{row['task_id']}|vote").random
    answer, votes = Counter(samples(row)).most_common(1)[0]
    outcome = "escalated" if votes < 2 else "resolved" if answer == "right" else row["outcome"]
    calls = [call_cost(CFG["patterns"]["draft_output_tokens"], draw) for _ in range(3)]
    return dict(row, outcome=outcome, model_usd=row["model_usd"] + sum(usd for usd, _ in calls[1:]),
                seconds=row["seconds"] + max(s for _, s in calls) - calls[0][1])


def with_grader(row: dict) -> dict:
    """The GRADER LOOP (evaluator-optimizer): a grader passes the draft or names
    one defect, the drafting call revises, the grader looks again. The grader is
    a check in code (no model cost) or a second model call that sees the draft
    and a rubric, not the drafting call's reasoning. The cap matters: without it
    a draft that cannot be repaired would be revised for ever."""
    spec = CFG["patterns"]
    how, draw = spec["cohorts"][row["cohort"]], random.Random(f"{CFG['seed']}|{row['task_id']}|grader").random
    answer, usd, seconds, outcome = samples(row)[0], 0.0, 0.0, None
    for revision in range(spec["max_revisions"] + 1):
        if how["grader"] == "model":
            cost, wait = call_cost(spec["grade_output_tokens"], draw)
            usd, seconds = usd + cost, seconds + wait
        if draw() >= (how["false_alarm"] if answer == "right" else how["catches"]):
            break                                     # passed, rightly or not
        if revision == spec["max_revisions"]:
            outcome = "escalated"                     # still failing at the cap: a person decides
            break
        cost, wait = call_cost(spec["draft_output_tokens"], draw)
        usd, seconds = usd + cost, seconds + wait
        if answer == "right":
            answer = "slip" if draw() < spec["spoils"] else "right"
        elif draw() < how["repairs"][answer.split()[0]]:
            answer = "right"
    if outcome is None:
        # A wrong decision that got through fails the way it failed in the log; one
        # that a revision spoiled looked fine to the grader and reaches the customer.
        outcome = "resolved" if answer == "right" else ("wrong_answer" if row["outcome"] == "resolved" else row["outcome"])
    return dict(row, outcome=outcome, model_usd=row["model_usd"] + usd, seconds=row["seconds"] + seconds)


def pattern_for(card: dict) -> tuple[str, str]:
    """Which pattern to TRY on a step, from two facts. (Whether it pays is the
    break-even of step 4 again: failure cost removed against model cost added.)"""
    if card["check_in_code"]:
        return "grader loop", "code can check the result: only a failed draft costs another call"
    if card["repeats"] < CFG["patterns"]["repeats_line"]:
        return "vote", "no cheap check, and errors change from sample to sample"
    return "grader loop", "no cheap check, and errors repeat: a vote would confirm them"


def main() -> None:
    show.title("Lesson 9.5: Should it stay a workflow?")

    # ------------------------------------------------------------------ 1 --
    show.step("1. Two routes and one log of production tasks")
    # Spoke & Sprocket runs two routes designed a year ago (lesson 5.1 is about
    # that first choice). The returns desk is a fixed WORKFLOW: four model calls
    # and two lookups in an order the code decides. The booking desk is an AGENT:
    # the model picks the next tool until the customer has a slot. Every finished
    # task left one row, and every later step is arithmetic over its columns.
    logs = {}
    for route, spec in CFG["routes"].items():
        tasks = make_tasks(route, spec["tasks_in_log"], route[0].upper())
        logs[route] = [run_design(route, task, spec["design_today"]) for task in tasks]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "production_log.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(logs["returns"][0]))
        writer.writeheader()
        for rows in logs.values():
            writer.writerows(rows)
    show.table([[route, spec["design_today"], spec["what"], len(logs[route]), f"{spec['tasks_per_month']:,}"]
                for route, spec in CFG["routes"].items()],
               ["route", "design today", "what it does", "tasks in log", "tasks per month"])
    sample = logs["booking"][0]
    show.data(dict(sample, model_usd=round(sample["model_usd"], 5)), "One row (all rows: "
              + (OUTPUT / "production_log.csv").relative_to(ROOT).as_posix() + ")")
    show.note("The log is SIMULATED from made-up parameters; no figure below is a measurement of "
              f"Claude. Token counts are priced with the list prices of {MODEL} in lab/pricing.py "
              f"({pricing.PRICE_SNAPSHOT}).")

    # ------------------------------------------------------------------ 2 --
    show.step("2. The route averages, and why they point the wrong way")
    # THE NAIVE READ. A dashboard shows two numbers per route: how many tasks
    # were resolved and what a task costs in tokens.
    totals = {route: summarise(rows) for route, rows in logs.items()}
    show.table([[route, CFG["routes"][route]["design_today"], pct(s["success"]), f"${s['model_usd']:.4f}"]
                for route, s in totals.items()], ["route", "design", "resolved", "model cost per task"])
    ratio = totals["booking"]["model_usd"] / totals["returns"]["model_usd"]
    show.say(f"""
        Read like this, the agent is the problem: {ratio:.1f} times the token cost per
        task. And the workflow looks fine, or it looks like a route that "an agent
        would fix". Both readings divide by the wrong thing and stop at the bill.
    """)
    # COST PER COMPLETED TASK. A failed task is still billed, and then a person
    # does the work anyway. So divide the spend by the tasks that were COMPLETED
    # and add what each failure costs: a clean hand-over is cheap, a wrong answer
    # costs rework, an action outside policy costs most (human_cost_usd in the data).
    show.table([[route, f"${s['model_per_done']:.4f}", f"${s['failure_usd']:.3f}", f"${s['loaded_per_done']:.3f}"]
                for route, s in totals.items()],
               ["route", "model cost per completed", "failure cost per task", "loaded cost per completed"])
    # THE SPREAD. A mean describes a fixed design well and an agent badly. Look
    # at the turns, the p95 next to the p50, and the coefficient of variation.
    print()
    show.table([[route, f"{s['turns']:.1f} (max {s['max_turns']})", f"{s['tools']:.1f}",
                 f"${s['cost_p50']:.3f} / ${s['cost_p95']:.3f}", f"{s['cost_cv']:.2f}",
                 f"{s['p50']:.0f} / {s['p95']:.0f} s"] for route, s in totals.items()],
               ["route", "model calls", "tool calls", "cost p50 / p95", "cost CV", "latency p50 / p95"])
    dearer = max(totals, key=lambda route: totals[route]["loaded_per_done"])
    show.say(f"""
        Counted per completed task with the failures priced in, the dearer route is
        {dearer}: the tokens are a small part of what a task costs once a person has
        to finish it. The agent's own weakness is the spread, not the mean: its p95
        task costs {totals['booking']['cost_p95'] / totals['booking']['cost_p50']:.1f} times its median one, and
        nothing in a route average says which tasks those are. The next cut does.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Cohorts, failure classes and tool paths")
    # A COHORT is a group of tasks with something in common: here the kind of
    # ticket, elsewhere the customer tier, language or channel. Read per cohort:
    #   how often it fails and HOW (the four classes cost different amounts),
    #   what that costs per task and per month,
    #   how regular the tool path is (the share of tasks on the commonest path).
    classes = ("escalated", "wrong_answer", "max_turns", "policy_breach")
    cards, table = [], []
    for route, rows in logs.items():
        spec = CFG["routes"][route]
        per_month = spec["tasks_per_month"] / len(rows)
        for cohort, members in ((c, [r for r in rows if r["cohort"] == c]) for c in spec["cohorts"]):
            s = summarise(members)
            share, path = top_path(members)
            cards.append({"route": route, "cohort": cohort, "today": spec["design_today"], "n": s["n"],
                          "model_usd": s["model_usd"], "failure_usd": s["failure_usd"],
                          "failure_month": s["failure_usd"] * s["n"] * per_month,
                          "top_share": share, "top_tools": len(path.split(">"))})
            table.append([route, cohort, s["n"], pct(s["success"]),
                          " / ".join(str(sum(1 for r in members if r["outcome"] == c)) for c in classes),
                          f"${s['failure_usd']:.2f}", f"${cards[-1]['failure_month']:,.0f}", pct(share, 0)])
    show.table(table, ["route", "cohort", "tasks", "resolved", "esc / wrong / cap / breach",
                       "fail $ / task", "fail $ / month", "top path"])
    returns_cards = [card for card in cards if card["route"] == "returns"]
    worst = sorted(returns_cards, key=lambda card: card["failure_usd"], reverse=True)[:3]
    regular = [card["cohort"] for card in cards if card["route"] == "booking"
               and card["top_share"] >= RULES["path_share_for_fixed_steps"]]
    show.say(f"""
        Returns: {', '.join(card['cohort'] for card in worst)} are
        {pct(sum(card['n'] for card in worst) / len(logs['returns']), 0)} of the tickets and carry
        {pct(sum(c['failure_month'] for c in worst) / max(0.01, sum(c['failure_month'] for c in returns_cards)), 0)} of the
        route's failure cost. The workflow has no branch for them, so it hands most
        of them to a person ("esc"). Booking: on {', '.join(regular) or 'no cohort'} at least nine
        tasks in ten take the same tool path. There the model is paid to choose the
        next step and has nothing to choose. "cap" is the agent's turn limit firing.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. The rule: a break-even and two guardrails, before any candidate runs")
    # Write the bar BEFORE building or testing a candidate. A bar chosen after
    # the result is in tends to sit just below the result. decide() above holds
    # the rule. Its two inputs come from our own log: the p95 cost of an agent
    # task (its price on a bad day) and the cohort's failure cost per task.
    agent_bad_day = percentile([r["model_usd"] for rows in logs.values() for r in rows if r["design"] == "agent"], 0.95)
    table = []
    for card in cards:
        card["agent_usd"] = agent_bad_day
        card["verdict"], why = decide(card)
        table.append([card["route"], card["cohort"], card["today"], card["verdict"], why])
    show.table(table, ["route", "cohort", "today", "verdict from the log", "the bar"])
    worked = next(card for card in cards if card["cohort"] == "custom_build")
    extra = agent_bad_day - worked["model_usd"]
    show.say(f"""
        The break-even, worked for custom_build: an agent task on a bad day costs
        ${agent_bad_day:.3f}, the workflow ${worked['model_usd']:.3f}, so the agent adds
        ${extra:.3f} per task. Today each of these tasks loses ${worked['failure_usd']:.2f} to
        failures. The agent pays for itself once it removes ${extra:.3f} of that, which is
        {pct(extra / max(0.0001, worked['failure_usd']), 0)}. On the standard cohort the same ${extra:.3f} is most of
        what there is to win, so no candidate is tried there. The team's limit for
        "worth a try" is {pct(RULES['max_share_of_failure_cost_to_remove'], 0)}.
    """)
    # GUARDRAIL METRICS. The break-even is about money. A guardrail is a number
    # that must not get worse even when the money improves. Two are fixed here:
    ceiling = RULES["breach_rate_ceiling"]
    show.table([["actions outside policy", f"upper bound of the rate at most {pct(ceiling, 0)}", "per candidate arm"],
                ["p95 latency", ", ".join(f"{r} {s} s" for r, s in RULES["p95_seconds_ceiling"].items()), "per route"]],
               ["guardrail", "limit", "judged"])

    # ------------------------------------------------------------------ 5 --
    show.step("5. The shadow run: candidates on the same tasks, nothing carried out")
    # A SHADOW RUN gives each candidate a copy of real tasks. The customer still
    # gets the production answer. The candidate's tools that change anything
    # (refund, booking) are stand-ins that only record the request, and a check
    # in code compares each recorded action with the policy table. "Resolved"
    # means: the proposal matches how the ticket was finally closed. Tickets the
    # workflow escalated were closed by a person, so the hardest cohort arrives
    # with labels attached. What a shadow run cannot show: real tools under live
    # load, and customers who answer back. The canary of step 7 is for that.
    #
    # THE TRIAL PLAN is the table of step 4 turned into routing: each router
    # label goes to the design its verdict named, the rest stay where they are.
    candidate_for = {"shadow an agent": "agent", "shadow a workflow": "workflow", "shadow a single call": "single_call"}
    trial = {route: {card["cohort"]: candidate_for.get(card["verdict"], card["today"])
                     for card in cards if card["route"] == route} for route in CFG["routes"]}
    # First the guardrail, on the returns candidate:
    for gate in (False, True):
        moved = [new for _, new in shadow_pairs("returns", logs["returns"], trial["returns"], gate)]
        hits = [row for row in moved if row["outcome"] == "policy_breach"]
        bound = upper_bound(len(hits), len(moved)) if moved else 1.0
        where = ", ".join(f"{len(rows)} in {cohort}" for cohort, rows in group(hits, "cohort").items())
        show.value("with a gate in code" if gate else "agent, no gate",
                   f"{len(hits)} refunds outside policy in {len(moved)} tasks" + (f" ({where})" if where else ""))
        show.value("  rate, upper bound", f"{pct(bound, 2)} -> " + ("within" if bound <= ceiling else "NOT within")
                   + f" the {pct(ceiling, 0)} ceiling")
    show.say("""
        The agent refunds some tickets that the policy does not allow, most of them
        without a receipt. The cure is not a sterner prompt. It is the hybrid of
        lesson 5.1: the model explores, and a check in code stands before the refund
        tool and hands the ticket to a person when the policy says no. With the gate,
        zero breaches in this many tasks is proof of "below the bound", not of "none".
    """)
    # Then the money, cohort by cohort, PAIRED: the same task on both designs,
    # subtracted task by task, with an interval on the mean saving. A cohort
    # MOVES only if its interval says so; a tie is settled by after_shadow().
    hybrid = {route: dict(plan) for route, plan in trial.items()}
    shadow_success: dict = {}
    show.say("""
        In the two tables below, "loaded saving" is the loaded cost today minus the
        loaded cost on the candidate, task by task (loaded = model cost plus failure
        cost). Plus means the candidate is cheaper, even where its model cost is higher.
    """)
    for route, spec in CFG["routes"].items():
        today, table, by_cohort = spec["design_today"], [], {}
        for old, new in shadow_pairs(route, logs[route], trial[route], True):
            by_cohort.setdefault(old["cohort"], []).append((old, new))
        for cohort in (c for c in spec["cohorts"] if c in by_cohort):
            members = by_cohort[cohort]
            old, new = summarise([o for o, _ in members]), summarise([n for _, n in members])
            saving = [loaded(o) - loaded(n) for o, n in members]
            low, high = mean_interval(saving, f"{route}|{cohort}")
            if trial[route][cohort] == today:
                verdict = "(misrouted here)"
            else:
                verdict = after_shadow(low, high, candidate_is_simpler=today == "agent")
                if verdict.startswith("STAY"):
                    hybrid[route][cohort] = today
                elif route == "returns":
                    shadow_success[cohort] = new["success"]       # the canary's yardstick in step 7
            table.append([cohort, len(members), f"{pct(old['success'], 0)} -> {pct(new['success'], 0)}",
                          f"${old['model_usd']:.3f} -> ${new['model_usd']:.3f}", f"{old['p95']:.0f} -> {new['p95']:.0f} s",
                          f"${statistics.mean(saving):+.2f} [{low:+.2f} .. {high:+.2f}]", verdict])
        print(f"\n  {route}: {today} today -> the design its router label was given in the trial plan")
        show.table(table, ["true cohort", "tasks", "resolved", "model $ / task", "p95", "loaded saving / task [95%]",
                           "verdict"])
    # Last, the whole route under each plan, scaled to a month. "Agent for all"
    # and "workflow for all" are the two proposals people actually make.
    agent_all = run_plan("returns", logs["returns"], "agent")
    table, best, lean, money = [], {}, {}, {}
    for route, spec in CFG["routes"].items():
        other = "agent" if spec["design_today"] == "workflow" else "workflow"
        for name, plan in ((f"today: {spec['design_today']} for all", spec["design_today"]),
                           (f"{other} for all", other), ("hybrid: the router picks", hybrid[route])):
            rows = agent_all if (route, plan) == ("returns", "agent") else run_plan(route, logs[route], plan)
            s, scale = summarise(rows), spec["tasks_per_month"] / len(rows)
            tokens, month = s["model_usd"] * s["n"] * scale, s["loaded_usd"] * s["n"] * scale
            best[route] = min(best.get(route, (month, name)), (month, name))
            lean[route] = min(lean.get(route, (tokens, name)), (tokens, name))
            money[route, name.split(":")[0]] = f"${tokens:,.0f} model and ${month:,.0f} loaded"
            within = "ok" if s["p95"] <= RULES["p95_seconds_ceiling"][route] else "OVER"
            table.append([route, name, pct(s["success"]), f"${tokens:,.0f}", f"${month:,.0f}",
                          f"{s['p50']:.0f} / {s['p95']:.0f} s ({within})", f"{s['breaches'] * scale:.0f}"])
    print()
    show.table(table, ["route", "plan", "resolved", "model $ / month", "loaded $ / month", "p50 / p95 (ceiling)",
                       "breaches / month"])
    one_for_all = "; ".join(f"{route}, {name}: {figures}, against {money[route, 'hybrid']} for the hybrid"
                            for (route, name), figures in money.items() if name.endswith("for all"))
    show.say(f"""
        Lowest loaded cost: {'; '.join(f'{route}: {name}' for route, (_, name) in best.items())}.
        Lowest model cost: {'; '.join(f'{route}: {name}' for route, (_, name) in lean.items())}.
        Where the two differ, the token bill is the wrong number to steer by. One
        design for the whole route, per month: {one_for_all}. An agent for all pays for an
        open loop on tickets whose steps are fixed; a workflow for all loses the tasks
        that need a model to plan (the "resolved" column). Where a move was called on
        a tie, the saving is inside the noise and the simpler design is taken for its
        speed and its fixed shape. The breaches left on booking are today's ungated
        agent: the same gate belongs there.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. The router: the hybrid's new part, checked with a model in the loop")
    # A HYBRID needs something to decide which design gets a task. On returns
    # that is the workflow's first step, which has always labelled the ticket.
    # Now the label decides the design, so the router gets two error prices:
    #   a hard ticket left on the workflow  -> yesterday's loss; the move's gain is missed
    #   an easy ticket sent to the agent    -> more tokens, a longer wait
    # A reply with no usable label takes the DEFAULT route. The safe default is
    # the design that fails by handing over (the workflow), not the one that acts.
    check, plan = CFG["router_check"], hybrid["returns"]
    names = list(CFG["routes"]["returns"]["cohorts"])
    system = ("You sort return requests for Spoke & Sprocket, a bicycle workshop. Give each ticket exactly one "
              "cohort: standard (one item, inside the return window, order known); multi_item (part of an "
              "order goes back); custom_build (made to the customer's specification); warranty_overlap (it is "
              "unclear whether this is a return or a warranty repair); no_receipt (no order number or proof "
              "of purchase).")
    messages = [{"role": "user", "content": "\n".join(f"{t['id']}: {t['text']}" for t in check["tickets"])
                 + '\nAnswer with JSON only: {"labels": [{"id": "R-1", "cohort": "..."}, ...]}'}]
    schema = {"type": "object", "required": ["labels"], "additionalProperties": False, "properties": {
        "labels": {"type": "array", "items": {
            "type": "object", "required": ["id", "cohort"], "additionalProperties": False,
            "properties": {"id": {"type": "string"}, "cohort": {"type": "string", "enum": names}}}}}}
    scripted = json.dumps({"labels": [{"id": key, "cohort": value} for key, value in check["offline_labels"].items()]})
    reply = chat(messages, system=system, output_schema=schema, max_tokens=600, effort="low", offline=scripted)
    labels = parse_labels(reply.text, names, [t["id"] for t in check["tickets"]])
    if current_provider() == "offline":
        show.note("Offline: the scripted reply mislabels one ticket and leaves one out, on purpose.")
    # Price each ticket's route with the MEASURED loaded cost of its true cohort
    # on each design (production rows for the workflow, shadow rows for the agent).
    cost = {design: {c: statistics.mean(loaded(r) for r in rows if r["cohort"] == c) for c in names}
            for design, rows in (("workflow", logs["returns"]), ("agent", agent_all))}
    table = []
    for ticket in check["tickets"]:
        label = labels[ticket["id"]]
        chosen, wanted = (plan[label] if label else "workflow"), plan[ticket["cohort"]]
        delta = cost[chosen][ticket["cohort"]] - cost[wanted][ticket["cohort"]]
        effect = "as planned" if chosen == wanted else (
            f"easy ticket on the agent: ${delta:+.2f}" if chosen == "agent" else f"hard ticket left behind: ${delta:+.2f}")
        table.append([ticket["id"], ticket["cohort"], label or "(no usable label)", chosen, effect])
    show.table(table, ["ticket", "true cohort", "label from the model", "goes to", "expected effect per such task"])
    # Eight tickets show the mechanics. The router's real quality is read from
    # the log, where every label sits next to the true cohort.
    log, scale = logs["returns"], CFG["routes"]["returns"]["tasks_per_month"] / len(logs["returns"])
    hard_rows = [r for r in log if plan[r["cohort"]] == "agent"]
    easy_rows = [r for r in log if plan[r["cohort"]] != "agent"]
    missed = sum(loaded(o) - loaded(a) for o, a in zip(log, agent_all)
                 if plan[o["cohort"]] == "agent" and plan[o["router_label"]] != "agent") * scale
    wasted = sum(loaded(a) - loaded(o) for o, a in zip(log, agent_all)
                 if plan[o["cohort"]] != "agent" and plan[o["router_label"]] == "agent") * scale
    caught = sum(1 for r in hard_rows if plan[r["router_label"]] == "agent") / max(1, len(hard_rows))
    sent_up = sum(1 for r in easy_rows if plan[r["router_label"]] == "agent") / max(1, len(easy_rows))
    show.value("hard tickets caught", f"{pct(caught)} of {len(hard_rows)}; the missed ones cost ${missed:,.0f} a month")
    show.value("easy tickets sent up", f"{pct(sent_up)} of {len(easy_rows)}; they cost ${wasted:,.0f} a month")
    show.say("""
        The two errors are not worth the same, so the router is not tuned for plain
        accuracy. Compare the two monthly figures: the dearer error is the one to
        push down, even at the price of more of the other.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. The canary: stop rules first, then customers")
    # A CANARY sends a small, fixed share of LIVE tasks to the candidate. The
    # plan below was written before the start: the stages, how many tasks a
    # cohort needs before it is judged, and what ends the trial. "Better than the
    # old design" is not enough. The yardstick is the shadow run: a cohort that
    # does much worse live has met something the shadow could not show.
    canary = CFG["canary"]
    show.data({"stages": [f"{stage['share']}% for {stage['days']} days" for stage in canary["stages"]],
               **{key: canary[key] for key in ("then", "min_n_per_cohort", "rollback_if", "hold_if")}},
              "The plan (data/05_routes.json), written before the first customer is exposed")
    if not shadow_success:
        show.note("No returns cohort moved in step 5, so there is nothing to roll out. Restore the data file.")
        shadow_success = {"custom_build": 0.85}
    # HOW LONG A STAGE MUST BE is arithmetic, not taste. A cohort is judged from
    # min_n candidate tasks; the smallest cohort sets the pace.
    shares = CFG["routes"]["returns"]["cohorts"]
    small = min(shadow_success, key=lambda cohort: shares[cohort])
    per_day = CFG["routes"]["returns"]["tasks_per_month"] / 30 * shares[small]
    show.table([[f"{stage['share']}%", f"{per_day * stage['share'] / 100:.1f}",
                 f"{canary['min_n_per_cohort'] / (per_day * stage['share'] / 100):.0f}", stage["days"]]
                for stage in canary["stages"]],
               ["share", f"{small} tasks per day on the candidate", "days to reach min_n", "days planned"])
    margin = canary["rollback_if"]["success_points_below_shadow"]
    control_margin = canary["rollback_if"]["success_points_below_control"]
    noise = math.sqrt(shadow_success[small] * (1 - shadow_success[small]) / canary["min_n_per_cohort"])
    # How far apart the two arms are expected to be: the shadow result of each
    # moved cohort against the workflow's rate on that cohort in the log.
    gap = min(rate - summarise([r for r in logs["returns"] if r["cohort"] == cohort])["success"]
              for cohort, rate in shadow_success.items())
    show.say(f"""
        The first stage cannot judge a cohort and does not pretend to: it is a smoke
        test for the stops that need one event (a breach, a latency blow-up). The
        margin has to clear the noise as well: with {canary['min_n_per_cohort']} tasks, a cohort's
        success rate moves by about {100 * noise:.0f} points (one standard deviation) by luck
        alone, so a {margin}-point rule fires on a real change and rarely on chance.

        Hold the rule against the control arm to the same test: its margin is {control_margin}
        points. A margin under the noise is safe only where the arms are far apart,
        as they are here: the shadow run put the candidate at least {100 * gap:.0f} points above
        the workflow on every cohort that moves. Where two arms are close, a margin
        of 0 fires on luck about half the time: give that rule a margin above the
        noise too, or more tasks per cohort.
    """)
    for attempt, (title, effects) in enumerate((("First attempt", canary["live_effects"]),
                                                ("Second attempt, after the fix", [])), 1):
        table, exposed, result = [], 0, {"why": ""}
        for number, stage in enumerate(canary["stages"], 1):
            result = canary_stage(f"C{attempt}{number}", stage, effects, shadow_success, plan)
            new, old = result["new"], result["old"]
            exposed += new["n"] if new else 0
            table.append([f"{stage['share']}%", stage["days"], new["n"] if new else 0, old["n"] if old else 0,
                          pct(new["success"], 0) if new else "n/a", pct(old["success"], 0) if old else "n/a",
                          f"{len(result['judged'])} of {len(shadow_success)}", result["decision"]])
            if result["decision"] != "ADVANCE":
                break
        print(f"\n  {title}")
        show.table(table, ["share", "days", "candidate tasks", "control tasks", "candidate resolved",
                           "control resolved", "cohorts judged", "decision"])
        if result["why"]:
            show.note(f"{result['decision']}: {result['why']}. {exposed} customers had met the candidate by then.")
            if effects and result["decision"] == "ROLLBACK":
                show.note("Cause (planted in the data file): " + effects[0]["why"])
        else:
            show.note(f"All stages passed. Next: {canary['then']}")
    show.say("""
        In a stage that rolls back on a cohort, compare the two "resolved" columns:
        the candidate arm as a whole can still be far ahead of the control arm. Only
        the per-cohort line against the shadow result shows the problem. Rolling back
        is one setting, the canary share back to 0: the old route was never removed.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. One harness for the team: a scored comparison")
    # Two routes, two hand-written harnesses, and now a third design on the way.
    # Lesson 5.6 picks a runtime for ONE feature. Standardising asks which one a
    # TEAM should run everything on. Constraints first (a "no" ends the matter),
    # then weighted scores. Two constraints here rest on the documentation, and
    # the team turns the first, a recommendation, into a hard rule:
    # * the tool runner page says to use the manual loop when you need
    #   human-in-the-loop approval, custom logging or conditional execution
    #   (advice on that page, not a stated limit of the runner);
    # * Managed Agents keeps session history on Anthropic's servers and is listed
    #   as not eligible for Zero Data Retention (the docs name one exception, for
    #   the self-hosted service).
    # The 1-to-5 scores are this team's opinions, written for the lesson.
    spec = CFG["harness"]
    weights = {c["key"]: c["weight"] for c in spec["criteria"]}

    def ranking(w: dict) -> list[tuple[int, str]]:
        return sorted(((sum(w[key] * score for key, score in option["scores"].items()), name)
                       for name, option in spec["options"].items()
                       if not (option["ruled_out_when"] and spec["needs"][option["ruled_out_when"]])), reverse=True)

    ranked = ranking(weights)
    if not ranked:
        raise LabError("harness.needs in data/05_routes.json rules out every option. Relax one need.")
    totals_by_name = {name: total for total, name in ranked}
    show.table([[c["text"], c["weight"]] + [o["scores"][c["key"]] for o in spec["options"].values()]
                for c in spec["criteria"]]
               + [["WEIGHTED TOTAL", ""] + [totals_by_name.get(name, "ruled out") for name in spec["options"]]],
               ["criterion", "weight"] + list(spec["options"]))
    winner = ranked[0][1]
    # SENSITIVITY: raise one weight by 2 and rank again. The winner CHANGES only
    # if another option ends strictly ahead. Equal totals are a tie and are
    # reported as one: sorted() would settle them by the option's name.
    flips, ties = [], []
    for c in spec["criteria"]:
        top = ranking(dict(weights, **{c["key"]: c["weight"] + 2}))
        if len(top) > 1 and top[0][0] == top[1][0]:
            ties.append(c["text"])
        elif top[0][1] != winner:
            flips.append(c["text"])
    lead = ""
    if len(ranked) > 1:
        ahead = ranked[0][0] - ranked[1][0]
        lead = f", ahead of {ranked[1][1]} by {ahead}" if ahead else f", level with {ranked[1][1]}"
    show.value("highest total", f"{winner} ({ranked[0][0]}){lead}")
    show.value("winner changes if", ("this weight rises by 2: " + "; ".join(flips)) if flips else "no single weight (+2)")
    show.value("tie for first if", ("this weight rises by 2: " + "; ".join(ties)) if ties else "no single weight (+2)")
    before = sum(len(parts) for parts in spec["ops_surface_today"].values())
    show.value("things to operate", f"{before} today (two of everything), {before // len(spec['ops_surface_today'])} "
               "on one harness")
    show.say("Patterns written once: " + "; ".join(spec["shared_patterns"]) + ".")
    show.say("""
        A lead that one weight can overturn or cancel says the options are close, so
        do not defend the decimals. What standardising buys is in the two lines above: one
        record format to read at 3 a.m., one place where limits live, one gate and
        one shadow replay that every route reuses. Any surviving option gives that.
        Running two of them side by side gives it up.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. The same in Claude's products: where each number comes from")
    show.note("Shapes only: nothing in this step is sent.")
    # THE LOG ROW, PER HARNESS. Whichever harness runs the loop, the columns of
    # step 1 have a documented source. total_cost_usd is a client-side estimate
    # (the Agent SDK docs say not to bill from it); list_cost is a whole number
    # of cents in a string; active_seconds is running time, not the customer's wait.
    show.table([
        ["outcome", "last stop_reason + your grading", "ResultMessage.subtype", "stop_reason on session.status_idle"],
        ["turns", "requests you sent", "num_turns", "span.model_request_end events"],
        ["tokens", "usage on each response", "usage, model_usage", "session usage (cumulative)"],
        ["cost", "usage x your price table", "total_cost_usd (estimate)", "usage.list_cost (cents)"],
        ["time", "your own clock", "duration_ms, duration_api_ms", "usage.active_seconds"],
        ["limits", "your loop; max_iterations (tool runner)", "max_turns, max_budget_usd", "session budget"],
    ], ["log column", "Messages API loop / tool runner", "Agent SDK", "Managed Agents"])
    # A limit that fires must land in the log as its own failure class (step 3):
    # on the Agent SDK the subtypes are error_max_turns and error_max_budget_usd.
    # THE CANARY HANDLE. A managed agent is versioned: version starts at 1 and
    # goes up with every update that changes it. A session created with the bare
    # agent id gets the LATEST version, so every update is a 100% rollout. Pin
    # the version per session and the bucket of step 7 chooses the arm; session
    # metadata (up to 16 pairs) carries the route and the arm into the record.
    # In the canary of step 7 only the candidate arm opens a session: its control
    # arm is the workflow. Once returns runs on the agent, the next change is a
    # canary between two pinned versions, and then both arms are sessions.
    task_id = "C12-00416"
    if bucket(task_id) < 25:
        show.data({"agent": {"type": "agent", "id": "<agent id>", "version": 7},
                   "environment_id": "<environment id>",
                   "metadata": {"route": "returns", "arm": "candidate", "task_id": task_id}},
                  f"sessions.create(...) for task {task_id} (bucket {bucket(task_id)}, canary share 25%)")
    else:
        show.note(f"Task {task_id} (bucket {bucket(task_id)}) is in the control arm: it stays on the workflow "
                  "and no session is created.")
    # THE SHADOW REPLAY of a single call or a fixed step needs no answer now, so
    # it can go through the Message Batches API: half the price, most batches
    # done within an hour. A request not processed within 24 hours comes back as
    # "expired" and is not billed, so plan to resubmit those. Results arrive in
    # any order, so custom_id (here the task id) is the join key. A batch entry
    # is one request; an agent's loop, where each request waits for a tool
    # result, is not.
    show.data({"custom_id": "B-00017", "params": claude_request(
        [{"role": "user", "content": "Job record: <looked up in code>\n\nCustomer: Is my bike ready? Job 8841."}],
        system="Answer the customer's question about their job from the job record only.",
        max_tokens=300, model=MODEL)}, "One entry of messages.batches.create(requests=[...])")
    # THE BILL, PER ROUTE. Your log prices tasks from usage; the invoice is checked
    # against the Usage and Cost Analytics API (beta). Give each route its own
    # workspace and the cost comes back split that way. Its data usually
    # refreshes within 4 hours: it reconciles, it does not alert.
    show.data({"GET": "/v1/organizations/analytics/cost",
               "headers": {"anthropic-version": "2026-10-21", "anthropic-beta": "analytics-usage-cost-2026-08-24",
                           "x-api-key": "<an Admin API key>"},
               "query": {"starting_at": "2026-11-01T00:00:00Z", "ending_at": "2026-12-01T00:00:00Z",
                         "group_by[]": ["workspace_id", "model"]}},
              "Cost for one month, one row per workspace and model")
    # The cost object has four fields. `requests` is null when the query groups
    # by cost_type or token_type; this query does not, so it is a count.
    recorded = {"currency": "USD", "amount": "28100.000000", "list_amount": "28100.000000", "requests": 41051}
    show.data(recorded, "RECORDED EXAMPLE (illustrative, not a measurement) of one row's cost object")
    show.value("read as", f"${float(recorded['list_amount']) / 100:,.2f} at list price (the strings are cents)")
    show.note("Set list_amount against the log's model cost for that route: the log is priced at list "
              "prices too. amount is the cost after discounts and before any credits; the two are equal "
              "here because this example has no discount.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. What to measure in your own system, and when to decide again")
    # The verdicts of step 4 rest on inputs that move: what a failure costs,
    # what the model costs, and the mix of cohorts. Re-run the rule with the
    # inputs changed and see which verdicts are firm.
    scenarios = [("as measured", 1.0, 1.0), ("failure x 0.5", 0.5, 1.0), ("failure x 2", 2.0, 1.0),
                 ("prices x 0.5", 1.0, 0.5), ("prices x 3", 1.0, 3.0)]
    table = []
    for card in cards:
        verdicts = [decide(card, human, price)[0].replace("shadow an ", "try ").replace("shadow a ", "try ")
                    for _, human, price in scenarios]
        table.append([card["route"], card["cohort"]] + verdicts + ["firm" if len(set(verdicts)) == 1 else "DEPENDS"])
    show.table(table, ["route", "cohort"] + [name for name, _, _ in scenarios] + ["verdict is"])
    show.say("Columns of the log: " + ", ".join(logs["returns"][0]) + ".")
    show.say("""
        Keep one row per task with those columns, whatever runs the loop, and add the
        true cohort for at least a sample. Report per cohort: resolved, failure class,
        loaded cost per completed task, p50 and p95, the commonest tool path and its
        share. Decide again when a cohort's share of traffic shifts, when a price or
        a model changes, when a top path crosses the fixed-steps line, or when a
        verdict marked DEPENDS meets the input it depends on.
    """)

    # ----------------------------------------------------------------- 11 --
    show.step("11. Patterns the team standardises: one call, a grader loop, a vote")
    # Between "leave the workflow alone" and "make it an agent" there is a smaller
    # move: keep the fixed steps and put a PATTERN around the one model call that
    # decides. Both patterns buy quality with extra calls, so they go through the
    # same test as any candidate. Three cohorts of the returns log, each logged
    # task replayed on each pattern. All tasks of a cohort are used, not a pick of
    # the failed ones: try a set of known failures again with ANY design and some
    # come out right by luck alone. "agent" is the row of step 5, for comparison.
    #
    # FACT ONE, "do the errors repeat?", is measured: sample every failed task
    # twice more and count how often both samples give the same wrong answer.
    # FACT TWO, "is there a cheap check?", is a question for the team.
    plans, table, picks, against_agent = CFG["patterns"]["cohorts"], [], [], {}
    for cohort, how in plans.items():
        pairs = [(row, agent) for row, agent in zip(log, agent_all) if row["cohort"] == cohort]
        base = [row for row, _ in pairs]
        runs = {"one call (today)": base, "grader loop": [with_grader(row) for row in base],
                "vote of 3": [with_vote(row) for row in base], "agent (step 5)": [agent for _, agent in pairs]}
        against_agent[cohort] = mean_interval([loaded(a) - loaded(g) for a, g in zip(
            runs["agent (step 5)"], runs["grader loop"])], f"loop or agent|{cohort}")
        cheapest = min(runs, key=lambda name: summarise(runs[name])["loaded_per_done"])
        for name, rows in runs.items():
            s, extra = summarise(rows), [new["seconds"] - old["seconds"] for old, new in zip(base, rows)]
            low, high = mean_interval([loaded(o) - loaded(n) for o, n in zip(base, rows)], f"{name}|{cohort}")
            table.append([cohort, name, pct(s["success"], 0), f"${s['model_per_done']:.3f}",
                          f"${s['loaded_per_done']:.2f}" + (" *" if name == cheapest else ""),
                          f"{statistics.mean(extra):+.1f} / {percentile(extra, 0.95):+.1f} s",
                          "-" if rows is base else f"[{low:+.2f} .. {high:+.2f}]"])
        failed = [samples(row) for row in base if row["outcome"] != "resolved"]
        card = {"check_in_code": how["grader"] == "code",
                "repeats": sum(len(set(answers)) == 1 for answers in failed) / max(1, len(failed))}
        pattern, why = pattern_for(card)
        picks.append([cohort, "yes" if card["check_in_code"] else "no", pct(card["repeats"], 0), pattern, why])
    show.table(table, ["cohort", "pattern", "resolved", "model $ / completed", "loaded $ / completed",
                       "extra wait mean / p95", "loaded saving / task [95%]"])
    show.note("Simulated (data/05_routes.json, \"patterns\"). * = lowest loaded cost per completed task in the cohort. "
              "The share of errors that repeat and the grader's hit rate are made up: measure yours.")
    show.table(picks, ["cohort", "check in code?", "errors that repeat", "pattern to try", "why"])
    show.say("""
        The vote does its best work where a wrong answer is chance, and adds almost no
        waiting, because the samples run side by side. Where most errors repeat, three
        samples agree on the same wrong answer, and only something that was told the
        rule can object. The grader loop pays for its calls one after another, so it
        costs waiting time, but a check in code makes the grading itself free.
    """)
    low, high = against_agent["warranty_overlap"]
    show.value("loop against agent", f"warranty_overlap, loaded $ / task saved by the loop: [{low:+.2f} .. {high:+.2f}] -> "
               + ("a tie" if low <= 0 <= high else "the loop is cheaper" if low > 0 else "the agent is cheaper"))
    show.say("""
        So a pattern is one more candidate for the shadow run of step 5, below the
        agent on the ladder: on a tie the fixed steps plus a loop are the simpler
        design. A loop cannot add a lookup the workflow never makes; where that is the
        gap, the agent or a new branch is the answer. Check a model grader against
        people's verdicts before you trust it (lessons 7.2 and 13.4). Lesson 16.3 counts votes
        on a code review log.
    """)
    # THE PRODUCT FORM OF THE GRADER LOOP. On Managed Agents you send an outcome
    # instead of a user message. The service provides the grader, gives it a
    # context window of its own, and hands its explanation back to the agent. The
    # rubric is required; max_iterations is optional (default 3, maximum 20).
    show.data({"type": "user.define_outcome",
               "description": "Decide return R-8: refund, warranty repair, or hand to a person. Write decision.md.",
               "rubric": {"type": "text", "content": "# Decision rubric\n- Names the warranty term that applies\n- ..."},
               "max_iterations": 3}, "Managed Agents: one event to a session (shown, not sent)")
    show.note("Each evaluation ends with a result on span.outcome_evaluation_end: satisfied, needs_revision, "
              "max_iterations_reached, failed or interrupted. Log it next to the outcome column; lesson 16.4 uses "
              "one for an unattended run.")

    show.takeaways([
        "Divide by completed tasks and price the failures. The route with the cheapest "
        "tokens can be the dearest per completed task, and a mean hides an agent's p95.",
        "Cut the log by cohort before arguing about a design. A route rarely moves as a "
        "whole: a few cohorts sit on the wrong rung, and a hybrid moves only those.",
        "Write the break-even and the guardrails before a candidate runs. Up: it must remove "
        "more failure cost than it adds model cost. Down: the tool path is already fixed.",
        "Shadow first, paired on the same tasks; zero events in n tasks proves only a rate "
        "below about 3/n. Then a canary whose yardstick is the shadow result, per cohort.",
        "A hybrid adds a router. Price its two errors separately, push down the dearer one, "
        "and send unusable labels to the design that fails by handing over.",
        "A tie goes to the simpler design. Standardise on one harness and on a few patterns: a "
        "vote where errors are chance, a grader loop where code can check or errors repeat.",
    ])

    # TRY THIS
    # --------
    # 1. In data/05_routes.json set human_cost_usd "escalated" and "max_turns" to
    #    0.4 (a cheap hand-over) and run with --offline. Which verdicts change in
    #    steps 4 and 5, and how much of the hybrid's monthly gain is left?
    # 2. In "canary", set "success_points_below_shadow" to 45. The first attempt
    #    now passes every stage with one cohort far under its shadow result. A
    #    margin is a decision about how much regression nobody will look at.
    # 3. In "harness" -> "needs", set "a_person_approves_some_tool_calls" to false,
    #    then "zero_data_retention_required" to true. Watch options enter and
    #    leave the comparison before any score is added up.
    # 4. In "router_check" -> "offline_labels", give R-4 the label "standard" and
    #    run --offline. Step 6 prices a hard ticket left on the workflow.


if __name__ == "__main__":
    run_lesson(main)
