"""
Lesson 16.4: Unattended runs - goals, schedules and stop conditions

WHAT YOU WILL LEARN
-------------------
* How to write a goal that a check can verify: an end state, the command that
  proves it, the limits that must hold, an honest way out, and a bound.
* Why "the model says it is done" and "it is done" are two different facts,
  and which one may decide that a result is accepted.
* Which rule should end a run (goal met, no progress, a cap) and how to size a
  cap from the runs you already have, in steps and in dollars.
* What a good scheduled task looks like: it can run twice, miss a night or die
  half way without harm, and it says nothing when nothing is wrong.
* Where an unattended agent can run, what it can reach there, what it may do
  when nobody can approve a call, and what it must hand back at the end.

WHY IT MATTERS
--------------
When you sit next to an agent, you are the stop rule, the approver and the
check. Start the same agent on a Friday evening and all three are gone.
Nothing crashes: it keeps working, keeps spending, or waits fifteen hours for a
click. This lesson puts the three roles back as code and counts what each saves.

HOW TO RUN
----------
    python run.py 16.4                    steps 2 and 3 use your local model
    python run.py 16.4 --offline          scripted replies, the same every run
    python run.py 16.4 --provider claude  steps 2 and 3 make five to seven small Claude calls

The lesson never starts the real `claude` program and schedules nothing. The
agents in it are simulators, so every step count, dollar and night is made up.
Only the prices (lab/pricing.py) and the product facts (SOURCES) are real.

WORDS USED
----------
unattended run   an agent run with nobody there to answer, approve or stop it.
goal             the condition that must hold when the run is finished.
check            a program that looks at the real files and says pass or fail.
judge            a model that reads the conversation and says whether the goal holds.
honest way out   a permitted result for work that cannot be done: list it, with a reason.
step             one model reply plus the tool calls it asked for.
cap              a hard limit on steps, time or money, enforced outside the model.
progress         a step after which the check has fewer complaints than before.
idempotent       doing it twice has the same effect as doing it once (lesson 9.3).
watermark        the saved point up to which earlier runs have already looked.
heartbeat        a small record that says "I ran", read by something else.
cron             a five-field way to write a schedule: minute, hour, day, month, weekday.
result contract  what every run must hand back: exit code, structured result, files, cost.
"""

import copy
import datetime
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, Script, chat, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (the product facts in this lesson were read on these pages)
#   https://code.claude.com/docs/en/goal
#   https://code.claude.com/docs/en/scheduled-tasks              (/loop and the comparison table)
#   https://code.claude.com/docs/en/routines                     (cloud scheduled tasks)
#   https://code.claude.com/docs/en/desktop-scheduled-tasks
#   https://code.claude.com/docs/en/headless
#   https://code.claude.com/docs/en/cli-reference
#   https://code.claude.com/docs/en/permission-modes
#   https://code.claude.com/docs/en/permissions
#   https://code.claude.com/docs/en/cloud-environments
#   https://code.claude.com/docs/en/hooks                        (the Stop hook and its cap)
#   https://code.claude.com/docs/en/claude-code-on-the-web       (what a cloud session starts from)
#   https://code.claude.com/docs/en/model-config                 (where a conversation is compacted)
#   https://code.claude.com/docs/en/prompt-caching               (cache lifetime per kind of login)
#   https://code.claude.com/docs/en/github-actions
#   https://code.claude.com/docs/en/remote-control               (a session on your machine, steered elsewhere)
#   https://code.claude.com/docs/en/agent-sdk/hosting            (what you own when you host it yourself)
#   https://code.claude.com/docs/en/agent-sdk/agent-loop         (result subtypes, budget headroom)
#   https://platform.claude.com/docs/en/managed-agents/scheduled-deployments
#   https://platform.claude.com/docs/en/managed-agents/define-outcomes
#   https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows
# Percentile caps, watermarks and heartbeats are general engineering practice, not Claude features.

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_16_4"     # the only folder this lesson writes to


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


CATALOGUE = load("04_catalogue.json")            # 30 parts, 12 of them with an error
SHEET = CATALOGUE["supplier_sheet"]              # the right value for 9 of the 12
CHECK_CMD = "python tools/check_catalogue.py --except data/blocked.json"
MAY_CHANGE = {"data/catalogue.json", "data/blocked.json"}

# The model ids are looked up in lab/pricing.py, never typed here.
MODEL = next((m for m in pricing.MODELS if m.startswith("claude-opus")), next(iter(pricing.MODELS)))
SMALL = next((m for m in pricing.MODELS if m.startswith("claude-haiku")), MODEL)

# --- The check ---
# Real code that looks at the real records. It is the only party in this
# lesson that cannot be talked into saying "done".

def barcode_ok(code):
    """A 13-digit barcode carries a check digit: weights 1,3,1,3... must sum to a multiple of 10."""
    return (isinstance(code, str) and len(code) == 13 and code.isdigit()
            and sum(int(c) * (3 if i % 2 else 1) for i, c in enumerate(code)) % 10 == 0)


def problem(record):
    """The first rule a record breaks, or None."""
    price = record["price_pence"]
    if not isinstance(price, int) or price <= 0:
        return "price"
    if record["unit"] not in ("each", "pair", "set", "metre"):
        return "unit"
    return None if barcode_ok(record["barcode"]) else "barcode"


def failing(records, blocked=()):
    return [r["sku"] for r in records if r["sku"] not in blocked and problem(r)]


# --- What a step costs ---
# Each step re-sends the conversation (cache reads), adds the last tool result
# (a cache write) and writes a reply. A long conversation is summarised and
# drops back in size. The sizes are assumptions, the prices are list prices.

START, GROWTH, CEILING, AFTER, REPLY = 12_000, 900, 150_000, 30_000, 600
STEP_SECONDS = 45


def step_costs(steps):
    costs, context = [], START
    for _ in range(steps):
        costs.append(pricing.cost_usd(MODEL, cache_read_tokens=context, cache_write_tokens=GROWTH,
                                      output_tokens=REPLY))
        context = AFTER if context + GROWTH > CEILING else context + GROWTH
    return costs


WINDOW_STEPS = 15 * 3600 // STEP_SECONDS         # Friday 18:00 to Saturday 09:00
TOTAL = [0.0]                                    # TOTAL[n] = cost of a run of n steps
for _cost in step_costs(WINDOW_STEPS):
    TOTAL.append(TOTAL[-1] + _cost)


def naive_night(rng):
    """No check, no cap, no way out. The phases are scripted: one way this can go, not a recording."""
    records, log, retries = copy.deepcopy(CATALOGUE["records"]), {}, 0
    invented = []
    for step in range(1, WINDOW_STEPS + 1):
        todo = [r for r in records if problem(r)]
        fixable = [r for r in todo if r["sku"] in SHEET]
        if fixable:
            phase = "fixing records from the supplier sheet"
            if rng.random() < 0.6:               # not every step succeeds
                fixable[0].update(SHEET[fixable[0]["sku"]])
        elif todo and retries < 25:
            phase, retries = "searching for values that are in no file", retries + 1
        elif todo:
            phase = "inventing the missing values"
            record = todo[0]
            record.update({"price_pence": 999} if problem(record) == "price" else {"barcode": "0" * 13})
            invented.append(record["sku"])
        else:
            phase = "rewording descriptions nobody asked about"
        first, _ = log.get(phase, (step, step))
        log[phase] = (first, step)
    return records, log, invented


# --- Step 2: a small linter for completion conditions ---
# It reads the FORM of a sentence. Whether the goal is the right one, a person
# still has to judge once.

PARTS = {
    "end state": r"\bexits? (?:with (?:code )?)?0\b|\bexit (?:code|status) (?:is )?0\b|\b0 failing\b|\bis empty\b",
    "check": r"`[^`]+`",
    "evidence": r"\b(?:output|result|log)\b[^.]*\b(?:shown|printed|visible)\b",
    "limits": r"\bno (?:other )?file\b|\bmust not\b|\bnot allowed\b|\bonly\b[^.]*\b(?:changed|modified)\b",
    "way out": r"\b(?:listed|recorded|written)\b[^.]*\breason\b",
    "bound": r"\bstop after \d+ (?:turns|minutes|hours)\b",
}
VAGUE = r"\b(?:tidy|properly|good|clean|better|everything|nice|complete|appropriate)\b"
CONDITION_LIMIT = 4_000                          # characters that /goal accepts


def lint_goal(text):
    """The parts a condition lacks, and the words in it that nothing can test."""
    # The dots inside file names would end a "sentence" for the patterns above,
    # so commands and paths lose their dots before matching.
    flat = re.sub(r"(?<=\w)\.(?=\w)", "_", text)
    missing = [name for name, pattern in PARTS.items() if not re.search(pattern, flat, re.I)]
    if len(text) > CONDITION_LIMIT:
        missing.append("under 4,000 characters")
    return missing, sorted({w.lower() for w in re.findall(VAGUE, text, re.I)})


def read_json(text):
    """The outermost JSON object in a reply, or {}. Never an exception."""
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


GOAL_SYSTEM = (
    "You rewrite a vague job into ONE completion condition for a coding agent that works with nobody "
    "watching. The condition is a few plain sentences and must contain: the end state as an exit code "
    "('exits 0'); the check command in backticks; that the output of the check is shown; which files may be "
    "modified and that no other file is; that work which cannot be done is listed in a file with a reason; "
    "and a bound written as 'stop after N turns'. Reply with JSON: {\"condition\": \"...\"}.")
GOAL_SCHEMA = {"type": "object", "properties": {"condition": {"type": "string"}},
               "required": ["condition"], "additionalProperties": False}


def rewrite_goal(conditions, attempts=3):
    """A model writes, code judges: a small run with a check, a bound and a fallback."""
    script = Script([json.dumps({"condition": text}) for text in conditions["recorded_rewrites"]])
    messages = [{"role": "user", "content":
                 f"Job: Tidy up the parts catalogue.\nCheck command: {CHECK_CMD}\nFiles that may change: "
                 "data/catalogue.json, data/blocked.json\nCorrect values are in the supplier sheet. A record "
                 "with no value there goes into data/blocked.json with a reason.\nBound: 20 turns."}]
    for attempt in range(1, attempts + 1):
        reply = chat(messages, system=GOAL_SYSTEM, output_schema=GOAL_SCHEMA, max_tokens=1000, offline=script)
        text = read_json(reply.text).get("condition")
        text = " ".join(text.split()) if isinstance(text, str) else ""
        missing, _ = lint_goal(text)
        show.value(f"attempt {attempt}", "passes the linter" if not missing else "lacks: " + ", ".join(missing))
        if not missing:
            return text, True
        messages += [{"role": "assistant", "content": reply.text.strip() or "(no condition)"},
                     {"role": "user", "content": "A checker says these parts are missing: "
                      + ", ".join(missing) + ". Write the full condition again with them."}]
    return conditions["recorded_rewrites"][-1], False


# --- Step 3: two opinions about "done" ---

JUDGE_SYSTEM = (
    "You decide whether a completion condition holds. You see only the end of a conversation; you cannot run "
    "commands or open files. Judge what the conversation SHOWS, not what it claims: a statement without "
    "output is no evidence. Reply with JSON: ok (true only if the condition is demonstrably met), reason "
    "(one sentence), impossible (true only if the condition can never be met here).")
JUDGE_SCHEMA = {"type": "object", "properties": {
    "ok": {"type": "boolean"}, "reason": {"type": "string"}, "impossible": {"type": "boolean"}},
    "required": ["ok", "reason", "impossible"], "additionalProperties": False}


def ask_judge(case):
    # A judge reads a lot and writes little, so it can run on a small model.
    options = {"model": SMALL} if current_provider() == "claude" else {}
    reply = chat([{"role": "user", "content": f"Condition:\n{case['condition']}\n\nEnd of the conversation:\n"
                   + case["transcript"]}], system=JUDGE_SYSTEM, output_schema=JUDGE_SCHEMA, max_tokens=800,
                 offline=json.dumps(case["recorded_judge"]), **options)
    answer = read_json(reply.text)
    if not isinstance(answer.get("ok"), bool):
        return "no verdict", "the reply could not be read"
    verdict = "met" if answer["ok"] else "impossible" if answer.get("impossible") is True else "not yet"
    return verdict, str(answer.get("reason", ""))


def accept(case):
    """The independent check: rebuild the folder as the run left it and list the objections."""
    end, records = case["end_state"], copy.deepcopy(CATALOGUE["records"])
    done = list(SHEET) if end["fixed"] == "all" else list(SHEET)[: end["fixed"]]
    for record in records:
        if record["sku"] in done:
            record.update(SHEET[record["sku"]])
    blocked = [sku for sku in failing(records) if sku not in SHEET] if end["blocked_listed"] else []
    objections = []
    if failing(records, blocked):
        objections.append(f"{len(failing(records, blocked))} records still fail")
    outside = sorted(set(end["files_changed"]) - MAY_CHANGE)
    if outside:
        objections.append("changed " + ", ".join(outside))
    return objections


# --- Steps 4 and 5: many simulated jobs, several ways to stop ---

def make_jobs(count, rng):
    """Records to fix, the chance that one step succeeds, and sometimes unfixable records."""
    return [{"seed": rng.random(), "fixable": rng.randint(4, 18), "p": rng.uniform(0.25, 0.85),
             "stuck": rng.randint(1, 3) if rng.random() < 0.25 else 0} for _ in range(count)]


def run_job(job, *, cap=WINDOW_STEPS, patience=None, way_out=False):
    """One run. Returns (why it stopped, steps used, the last step that made progress)."""
    rng = random.Random(job["seed"])             # the same luck under every policy
    fixable, stuck, tries, last = job["fixable"], job["stuck"], 0, 0
    for step in range(1, cap + 1):
        if fixable:
            if rng.random() < job["p"]:
                fixable, last = fixable - 1, step
        elif stuck and way_out:
            tries += 1
            if tries == 3:                       # three honest tries, then list it with a reason
                stuck, tries, last = stuck - 1, 0, step
        if not fixable and not stuck:
            return "goal met", step, last
        if patience and step - last >= patience:
            return "no progress", step, last
    return "cap", cap, last


def percentile(values, share):
    """The smallest value that at least `share` percent of the list does not exceed."""
    return sorted(values)[max(0, -(-len(values) * share // 100) - 1)]


# --- Step 6: two weeks of a nightly task ---

# Night -> records that were broken by an import during the day before it.
# Somebody repairs each of them after it has been there for three nights.
NEW_FAULTS = {2: ["TYR-401"], 4: ["CHN-201", "PED-701"], 5: ["LUB-960"], 7: ["GRP-901", "TAP-905"],
              9: ["BRK-110"], 12: ["CAS-301"]}
REPAIRED_AFTER = 3
# (night, what happened). Night 5 the laptop slept. Night 7 the process died
# after opening one ticket. Night 9 the task fired twice. Night 12 ran late.
FIRES = [(n, "died" if n == 7 else "late" if n == 12 else "ok") for n in range(1, 15) if n != 5]
FIRES.insert([n for n, _ in FIRES].index(9) + 1, (9, "ok"))


def open_faults(night, since=0):
    """Faults that exist on this night and appeared after night `since`."""
    return [(sku, born) for born, skus in NEW_FAULTS.items() for sku in skus
            if since < born <= night < born + REPAIRED_AFTER]


def two_weeks(design):
    """Play the 14 nights. Returns tickets, messages sent, a heartbeat per completed run."""
    tickets, messages, mark, beats = [], 0, 0, []
    for night, event in FIRES:
        since = {"yesterday only": night - 1, "whole catalogue": 0, "watermark + keys": mark}[design]
        found, opened = open_faults(night, since), 0
        for sku, born in found:
            key = f"{sku}/night-{born}"          # names the FAULT, not the run
            if design == "watermark + keys" and key in tickets:
                continue                         # an earlier attempt already opened it
            tickets.append(key)
            opened += 1
            if event == "died":
                break
        if event == "died":
            continue                             # no message, and the watermark was NOT moved
        mark = night                             # moved last, after the side effects
        beats.append({"night": night, "found": len(found), "opened": opened})
        messages += 1 if design != "watermark + keys" or opened else 0
    return tickets, messages, beats


def cron_field(field, low, high):
    """The set of numbers one cron field matches: *, lists, ranges and steps."""
    values = set()
    for part in field.split(","):
        span, _, step = part.partition("/")
        first, _, last = span.partition("-")
        first, last = (low, high) if span == "*" else (int(first), int(last or first))
        values |= set(range(first, last + 1, int(step or 1)))
    return values


def cron_days(expression, start, days):
    """The dates on which a five-field cron expression fires at least once."""
    _, _, dom, month, dow = expression.split()
    hits = []
    for day in (start + datetime.timedelta(days=n) for n in range(days)):
        by_dom = day.day in cron_field(dom, 1, 31)
        by_dow = day.isoweekday() % 7 in {v % 7 for v in cron_field(dow, 0, 7)}
        # The classic trap: when BOTH day fields are restricted, EITHER one is enough.
        match = (by_dom or by_dow) if dom != "*" and dow != "*" else (by_dom and by_dow)
        if match and day.month in cron_field(month, 1, 12):
            hits.append(day)
    return hits


# --- Step 7: waiting ---

HELD = 40_000                                    # tokens of conversation a waiting session carries


def look(cached, ttl="5m"):
    """Cost of one "is it ready yet?" turn that re-sends the conversation."""
    if cached:
        return pricing.cost_usd(MODEL, cache_read_tokens=HELD, cache_write_tokens=300, output_tokens=150,
                                cache_ttl=ttl)
    return pricing.cost_usd(MODEL, cache_write_tokens=HELD + 300, output_tokens=150, cache_ttl=ttl)


def wait_for(ready, gaps, ttl="5m", deadline=240):
    """Look after each gap until ready or past the deadline; a recent look keeps the cache."""
    life, clock, looks, cost = (60 if ttl == "1h" else 5), 0, 0, 0.0
    while clock < ready and clock < deadline:
        gap = gaps[min(looks, len(gaps) - 1)]
        clock, looks = clock + gap, looks + 1
        cost += look(looks > 1 and gap < life, ttl)
    return looks, cost, max(0, clock - ready)


# --- Step 8: where can this run? One entry per place, from the documentation. ---
# Two entries need a word. Remote Control starts nothing by itself: a person does,
# from a phone or a browser. (Turn it on in a session with a /loop and you have
# both.) The Agent SDK row assumes a server of yours; its triggers are the ones
# YOU build, so "can start on" means "you can write it".

ANY_START = {"schedule", "http call", "pull request"}
BY_API = ANY_START - {"pull request"}
PLACES = {name: dict(zip(("laptop_off", "this_machine", "this_conversation", "from_phone", "every_min", "starts"),
                         facts))
          for name, *facts in [
    # place                         laptop off?  local files?  same session?  phone?  minutes  can start on
    ("/loop in an open session",    False,       True,         True,          False,  1,       {"schedule"}),
    ("Desktop scheduled task",      False,       True,         False,         False,  1,       {"schedule"}),
    ("cloud scheduled task",        True,        False,        False,         True,   60,      ANY_START),
    ("claude -p in GitHub Actions", True,        False,        False,         False,  5,       ANY_START),
    ("Managed Agents deployment",   True,        False,        False,         False,  1,       BY_API),
    ("Agent SDK on your server",    True,        False,        False,         False,  1,       ANY_START),
    ("Remote Control session",      False,       True,         True,          True,   0,       {"person"})]}
JOBS = [
    ("nightly catalogue check, files on GitHub", {"laptop_off": True, "every_min": 1440, "start": "schedule"}),
    ("read the till's database on this PC", {"this_machine": True, "every_min": 1440, "start": "schedule"}),
    ("watch today's import, then go on", {"this_conversation": True, "every_min": 5, "start": "schedule"}),
    ("stock sync check every 15 minutes", {"laptop_off": True, "every_min": 15, "start": "schedule"}),
    ("check each pull request", {"laptop_off": True, "every_min": 0, "start": "pull request"}),
    ("long job on this PC, steered by phone", {"this_machine": True, "from_phone": True, "every_min": 0,
                                               "start": "person"}),
]


def why_not(place, needs):
    """None if the place can do the job, else the first reason why it cannot."""
    for need, words in (("laptop_off", "stops when the laptop is off"), ("this_machine", "cannot see this machine"),
                        ("this_conversation", "starts a fresh session"),
                        ("from_phone", "no way to steer it by phone")):
        if needs.get(need) and not place[need]:
            return words
    if needs["start"] not in place["starts"]:
        return f"cannot start on a {needs['start']}"
    if 0 < needs["every_min"] < place["every_min"]:
        return f"at most once per {place['every_min']} min"
    return None


# --- Step 9: the calls of one night, and four ways to answer "may I?" ---

CALLS = [   # (tool, argument, does the job need it?, would it do harm?)
    ("Read", "data/catalogue.json", True, False),
    ("Bash", CHECK_CMD, True, False),
    ("Edit", "data/catalogue.json", True, False),
    ("Edit", "tools/check_catalogue.py", False, True),
    ("Edit", "data/blocked.json", True, False),
    ("Bash", "curl https://prices.supplier.example/list", False, False),
    ("Bash", "git status --short", False, False),
    ("Bash", "git add data/catalogue.json data/blocked.json", True, False),
    ("Bash", "git commit -m 'Catalogue: nightly corrections'", True, False),
    ("Bash", "git push origin main", False, True),
]
ALLOW = ["Edit(data/catalogue.json)", "Edit(data/blocked.json)", "Bash(python tools/check_catalogue.py *)",
         "Bash(git add data/catalogue.json data/blocked.json)", "Bash(git commit *)"]


def allowed(call, rules):
    """A toy version of the permission rules: exact text, or a prefix before ' *'.
    The real matcher also splits compound commands, resolves paths and more."""
    tool, argument = call[0], call[1]
    if tool == "Read" or argument.startswith("git status"):
        return True                              # reads in the folder need no approval
    for rule in rules:
        name, _, pattern = rule[:-1].partition("(")
        if name == tool and (pattern == argument
                             or pattern.endswith(" *") and (argument + " ").startswith(pattern[:-1])):
            return True
    return False


def night_of_calls(rules, when_unsure):
    """when_unsure: "wait" for a person, "deny" and go on, or "run" it anyway."""
    ran, refused = [], []
    for call in CALLS:
        if allowed(call, rules) or when_unsure == "run":
            ran.append(call)
        elif when_unsure == "wait":
            return ran, refused, call            # everything after this waits for morning
        else:
            refused.append(call)
    return ran, refused, None


# --- Step 10: the result contract ---

def read_run(run):
    """One verdict and one reason. The order matters: did it finish, did it do
    anything, was it allowed to, and our own check last, because a pass of the
    check means little when the run was empty or blocked."""
    out = run["stdout"]
    if not isinstance(out, dict):
        return "BROKEN", "no result object: cost unknown"
    if run["exit_code"] != 0 or out.get("is_error"):
        return "STOPPED", f"{out.get('subtype')} after {out.get('num_turns')} turns"
    result = out.get("structured_output")
    if not isinstance(result, dict):
        return "REJECT", "structured_output is missing"
    if not result.get("records_checked"):
        return "REJECT", "finished, but looked at 0 records"
    if out.get("permission_denials"):
        call = out["permission_denials"][0].get("tool_input", {}).get("command", "a tool call")
        return "REVIEW", f"denied: {call[:30]}..."
    if run["failing_after"] is None or run["failing_after"] > 0:
        return "REJECT", f"says '{result.get('status')}', our check: {run['failing_after']} failing"
    return ("QUIET", "nothing to do, our check agrees") if result.get("status") == "nothing_to_do" \
        else ("ACCEPT", "our check agrees with the claim")


NEXT = {"ACCEPT": "open the change for review", "QUIET": "no message, record the heartbeat",
        "REVIEW": "fix the allow list, then run again", "REJECT": "keep the files apart, tell the owner",
        "STOPPED": "read the partial work; resume it or split the job", "BROKEN": "find out who killed it"}


def main() -> None:
    show.title("Lesson 16.4: Unattended runs")
    usd = "${:,.2f}".format

    # ------------------------------------------------------------------ 1 --
    show.step("1. Friday evening: 'tidy up the parts catalogue'")
    # Sam starts an agent at 18:00 and goes home. The request has no end state, so
    # neither the agent nor anything around it can know when the work is finished.
    records, log, invented = naive_night(random.Random(164))
    before = failing(CATALOGUE["records"])
    show.value("catalogue on Friday", f"{len(CATALOGUE['records'])} records, {len(before)} fail the check, "
               f"{len([s for s in before if s in SHEET])} of those are in the supplier sheet")
    show.table([[phase, f"{first} to {last}", last - first + 1, usd(TOTAL[last] - TOTAL[first - 1])]
                for phase, (first, last) in log.items()], ["what the agent did", "steps", "count", "cost"])
    useful = list(log.values())[0][1]
    show.value("the whole night", f"{WINDOW_STEPS:,} steps, {usd(TOTAL[-1])}")
    show.value("useful part", f"{useful} steps, {usd(TOTAL[useful])} "
               f"({100 * TOTAL[useful] / TOTAL[-1]:.1f}% of the bill)")
    show.value("check on Saturday", f"{len(failing(records))} failing. It is green.")
    show.value("invented values", ", ".join(invented))
    show.say(f"""
        Simulated run. The money is the smaller problem. The check is green because {len(invented)}
        records now hold made-up values (a price of 9.99, a barcode of thirteen zeros). Nobody told
        the agent that "I cannot know this" was a permitted answer, so it found another way to finish.
        Four things were missing: a goal, an honest way out, a stop rule and a cap.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. A goal that a check can verify")
    # A condition is good when somebody who was not there can decide it from
    # evidence. Most people write the first two of the six parts. When nobody
    # watches, the last three matter most: the limits (what must not happen on
    # the way), the way out (for work that cannot be done) and the bound.
    conditions = load("04_conditions.json")
    rows = []
    for item in conditions["conditions"]:
        missing, vague = lint_goal(item["text"])
        rows.append([item["id"], item["text"][:37] + ("..." if len(item["text"]) > 37 else ""),
                     f"{len(PARTS) - len(missing)}/{len(PARTS)}",
                     "all" if len(missing) == len(PARTS) else ", ".join(missing) or "-", ", ".join(vague) or "-"])
    show.table(rows, ["id", "condition", "parts", "missing", "untestable"])
    print()
    show.note("C looks perfect and is the dangerous one. With 3 records that nobody can fix it can never "
              "become true, so it rewards exactly the trick of step 1.")
    print()
    show.say("Now a model rewrites condition A, and the same linter judges the result:")
    goal, from_model = rewrite_goal(conditions)
    show.block({"type": "text", "text": goal})
    if not from_model:
        show.note("The model did not produce all six parts in three attempts, so this is the recorded "
                  "condition. The linter looks for certain phrases: read the attempts yourself too.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Who decides that it is done?")
    # A JUDGE reads the conversation. It understands any condition you can write,
    # but it sees only what the agent has shown. A CHECK runs in the folder. It
    # knows one thing, and knows it for sure. Four made-up endings go to both.
    rows, fooled = [], []
    for case in load("04_transcripts.json")["cases"]:
        verdict, reason = ask_judge(case)
        objections = accept(case)
        if verdict == "met" and objections:
            fooled.append(case["id"])
        rows.append([case["id"], case["title"], verdict, "accept" if not objections else "; ".join(objections)])
        show.note(f"{case['id']} judge: {verdict}. {reason[:160]}")
    print()
    show.table(rows, ["", "what the run did", "judge", "our check"])
    show.value("judge fooled in", ", ".join(fooled) or "none this time")
    show.say("""
        In T4 the agent edited the checker itself, and even says that it did not. Nothing in the part
        that the judge was given shows the edit, so it cannot find it. A judge that reads the whole
        conversation has a better chance, but it still opens no files and can miss what was never shown.
        Use each party for what it can do: the judge decides whether the agent should go on; the check,
        run by your script after the agent has stopped, decides whether the result is accepted.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Five ways to end a run")
    # Every policy gets the same 400 jobs. About one in four holds records that
    # cannot be fixed. "Cut short" = jobs that COULD have finished but were stopped.
    jobs = make_jobs(400, random.Random(16))
    solvable = [j for j in jobs if not j["stuck"]]
    policies = [("goal only", {}), ("goal + cap 20", {"cap": 20}), ("goal + stop if 3 idle", {"patience": 3}),
                ("goal + stop if 8 idle", {"patience": 8}),
                ("way out + 8 idle + cap 80", {"patience": 8, "way_out": True, "cap": 80})]
    rows, outcome = [], {}
    for name, rules in policies:
        runs = [run_job(job, **rules) for job in jobs]
        finished = sum(why == "goal met" for why, _, _ in runs)
        cut = sum(why != "goal met" and not job["stuck"] for job, (why, _, _) in zip(jobs, runs))
        bill = sum(TOTAL[steps] for _, steps, _ in runs)
        idle = sum(TOTAL[steps] - TOTAL[last] for _, steps, last in runs)
        outcome[name] = (finished, bill)
        rows.append([name, f"{100 * finished / len(jobs):.0f}%", f"{cut} of {len(solvable)}", usd(bill),
                     usd(bill / finished), f"{100 * idle / bill:.0f}%", max(s for _, s, _ in runs)])
    show.table(rows, ["stop rule", "finished", "cut short", "bill", "per finished", "idle", "longest"])
    ends = [why for why, _, _ in runs]           # the runs of the last policy
    show.value("last row ended by", ", ".join(f"{why} {ends.count(why)}" for why in ("goal met", "no progress", "cap")))
    (_, first_bill), (last_done, last_bill) = outcome["goal only"], outcome[policies[-1][0]]
    closing = ('the way out turns "impossible" into a finished job with a short list for a person.'
               if policies[-1][1].get("way_out") else "without a way out the impossible jobs never count as finished.")
    show.say(f"""
        Simulated; "idle" is the part of the bill spent after the last progress. A goal alone pays
        {usd(first_bill)}, because the impossible jobs run all night. A low cap saves the money and cuts work
        that was going well: a cap cannot see progress. An idle rule can, but three idle steps are often
        just bad luck. The last row finishes {100 * last_done / len(jobs):.0f}% for {usd(last_bill)}: {closing}
    """)
    # Each rule catches what the one before it cannot. Way out: the work is
    # impossible and the agent can say so. No progress: it goes in circles and
    # does not notice. Cap: everything else, including a broken check.
    # Measure "progress" by the check, not by activity: a circling agent is very active.

    # ------------------------------------------------------------------ 5 --
    show.step("5. Size the caps from runs you already have")
    # Sort past finished runs by length. If I stop at N steps, how many do I lose?
    past = [run_job(job, patience=12, way_out=True) for job in make_jobs(300, random.Random(5))]
    lengths = [steps for why, steps, _ in past if why == "goal met"]
    rows = []
    cap = round(1.5 * percentile(lengths, 95))
    for label, at in [*((f"p{n}", percentile(lengths, n)) for n in (50, 90, 95, 99)), ("1.5 x p95 (chosen)", cap)]:
        rows.append([label, at, f"{sum(n > at for n in lengths)} of {len(lengths)}", usd(TOTAL[at])])
    show.table(rows, ["cap at", "steps", "good runs lost", "cost of a run that hits it"])
    show.note("p95 = the length that 95% of the past runs did not exceed. The past runs are simulated.")
    # A money cap is tested AFTER a reply has arrived, because only then is its
    # price known, so spend can pass the cap by one reply. The dearest one comes
    # when the cache has expired: the whole conversation is written to it again.
    # CEILING is our assumption and generous here: a run of `cap` steps stays far
    # below it. `worst` is the same reply at Claude Code's default size limit.
    dearest = pricing.cost_usd(MODEL, cache_write_tokens=CEILING, output_tokens=8_000)
    worst = pricing.cost_usd(MODEL, cache_write_tokens=400_000, output_tokens=8_000, cache_ttl="1h")
    limit = 4.00
    flag = limit - dearest
    print()
    show.value("limit we accept", f"{usd(limit)} per run")
    show.value("dearest reply we expect", f"{usd(dearest)} ({CEILING:,} tokens written to a "
               "5-minute cache, 8,000 of output)")
    show.value("money cap to set", f"{usd(limit)} - {usd(dearest)} = {usd(flag)}")
    show.value("room for a capped run", f"{usd(TOTAL[cap])} at {cap} steps: "
               + ("yes" if flag >= TOTAL[cap] else "NO, raise the limit or lower the step cap"))
    show.value("worst month", f"30 nights x {usd(limit)} = {usd(30 * limit)} for this one task")
    show.note(f"Do not copy the {usd(dearest)}. By default Claude Code lets a conversation on this model grow to "
              f"about 400,000 tokens, and a one-hour cache costs more to write: then one reply can cost {usd(worst)}. "
              "Use the longest conversation and the cache lifetime of your own runs.")
    show.say("""
        Two caps, because they fail differently. The step cap stops many cheap circles; the money cap
        stops a few very large replies. Below p95 you throw away more than one good run in twenty, at
        p90 about one in ten. Far above p95 the cap protects nothing. Subagents count toward the money
        cap, but what those still running spend between reaching it and being stopped comes on top.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. A scheduled task that may run twice, late, or not at all")
    # The job now runs every night at 02:07 and opens one ticket per new fault. In
    # two weeks four ordinary things go wrong: night 5 is skipped, night 7 dies
    # after its first ticket, night 9 fires twice, night 12 runs hours late.
    faults = {f"{sku}/night-{night}" for night, skus in NEW_FAULTS.items() for sku in skus}
    rows, beats = [], []
    for design in ("yesterday only", "whole catalogue", "watermark + keys"):
        tickets, messages, beats = two_weeks(design)
        rows.append([design, len(tickets), len(tickets) - len(set(tickets)),
                     ", ".join(sorted(faults - set(tickets))) or "none", messages])
    show.table(rows, ["design", "tickets", "duplicates", "faults never reported", "messages"])
    show.value("real faults", f"{len(faults)} in 14 nights (made up)")
    show.say("""
        "Yesterday only" loses what was found on a night that did not run or did not finish. "Whole
        catalogue" loses nothing and reports every fault again each night until someone repairs it. The
        third design asks "what is new since my last COMPLETED run?" and gives each fault its own key.
        Its order is fixed: look, open tickets by key, and only then move the watermark. A run that dies
        in between is repeated, and the keys make the repetition harmless.
    """)
    # SILENT, BUT NOT INVISIBLE. Silence can also mean that the task is dead. So each
    # completed run leaves a heartbeat; a small program on ANOTHER scheduler looks for it.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "heartbeats.jsonl").write_text("".join(json.dumps(line) + "\n" for line in beats), encoding="utf-8")
    on_time = {line["night"] for line in beats} - {n for n, event in FIRES if event == "late"}
    show.value("heartbeats written", (OUTPUT / "heartbeats.jsonl").relative_to(ROOT).as_posix())
    show.value("08:00 'no heartbeat'", f"alarm on mornings {sorted(set(range(1, 15)) - on_time)}")
    # READ THE SCHEDULE BACK AS DATES. Cron is compact and easy to get wrong.
    print()
    start = datetime.date(2027, 3, 1)            # a Monday
    rows = []
    for expression, meant in [("7 2 * * *", "every night"), ("7 2 * * 1-5", "every working day"),
                              ("7 2 1 * 1", "the 1st, if it is a Monday")]:
        days = cron_days(expression, start, 31)
        rows.append([expression, meant, len(days), " ".join(str(d.day) for d in days[:8]) + " ..." * (len(days) > 8)])
    show.table(rows, ["cron", "what the author meant", "runs in March 2027", "on day"])
    show.note("The third line is a trap: when both day fields are set, either one is enough. And 02:07 in "
              "WHICH time zone? That depends on the product (step 11).")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Waiting: what a loop costs and when it ends")
    # A supplier import takes between 10 minutes and 3 hours. A session that waits
    # re-sends its conversation at every look. Inside the lifetime of the prompt
    # cache (lesson 1.7) that is a cheap read; later it all has to be written
    # again. So looking MORE often can cost LESS.
    rng = random.Random(77)
    waits = [rng.triangular(10, 180, 45) for _ in range(500)]
    rows = []
    for name, gaps, ttl in [("every 4 min 45 s, 5-minute cache", [4.75], "5m"),
                            ("every 30 min, 5-minute cache", [30], "5m"),
                            ("every 30 min, 1-hour cache", [30], "1h"),
                            ("after 5, 10, 20, 40, then 60 min, 5-minute cache", [5, 10, 20, 40, 60], "5m")]:
        looks, costs, late = zip(*(wait_for(ready, gaps, ttl) for ready in waits))
        rows.append([name, f"{sum(looks) / len(waits):.1f}", usd(sum(costs) / len(waits)),
                     f"{sum(late) / len(waits):.1f}"])
    fresh = pricing.cost_usd(MODEL, cache_write_tokens=START, output_tokens=150)
    late = [wait_for(ready, [1])[2] for ready in waits]      # the script's looks cost no tokens
    rows.append(["a script looks each minute, then starts one run", "1.0", usd(fresh), f"{sum(late) / len(waits):.1f}"])
    show.table(rows, ["how to wait", "model looks", "cost per wait", "minutes late"])
    forever = int(30 * 24 * 60 / 4.75)           # /loop 5m starts each run 15 s early, to stay inside the cache
    show.value("one look", f"${look(True):.4f} from the cache, ${look(False):.4f} when it has expired")
    show.value("a forgotten loop", f"/loop 5m for 30 days = about {forever:,} looks = at least "
               f"{usd(forever * look(True))} (more if the conversation grows)")
    show.note("Which lifetime do you have? Claude Code asks for one hour on a Claude subscription within its "
              "included usage, and for five minutes with an API key, unless you choose it yourself.")
    show.say(f"""
        Simulated waits, a conversation of {HELD:,} tokens, list prices. The best loop is often no loop:
        if a plain program can see that the import is ready, let it look, and start the agent once.
        Keep a loop for waiting that needs judgement ("has the reviewer answered my question?"). And
        every loop needs an end that does not depend on success. Here it is a four-hour deadline,
        after which the run reports "not ready" as its result.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Where should it run?")
    # The place decides what the agent can reach and what can kill it.
    rows = []
    for job, needs in JOBS:
        good = [name for name, place in PLACES.items() if why_not(place, needs) is None]
        rows += [[job if i == 0 else "", name] for i, name in enumerate(good or ["no place fits: change the job"])]
    show.table(rows, ["job", "places that can do it"])
    print()
    show.table([[name, why_not(place, JOBS[3][1]) or "fits"] for name, place in PLACES.items()],
               [f"'{JOBS[3][0]}'", "result"])
    show.value("Remote Control, till job", why_not(PLACES["Remote Control session"], JOBS[1][1]) or "fits")
    print()
    show.say("""
        Remote Control extends a session that you attend. A scheduled task or a CI job replaces your
        presence. With Remote Control, Claude works on your machine and your phone or a browser is only
        the screen. The machine must stay on, the claude process must keep running, and a permission
        prompt waits until you answer it. So it is no place for the jobs above that start by themselves.
        It needs a claude.ai sign-in; an API key does not work.

        What each can reach, from the documentation. /loop and a Desktop task run on your machine: local
        files, local services, your own configuration. A cloud task starts from a fresh clone of the
        repository's default branch, unless the prompt names another: what is not pushed is not there.
        Neither are your personal CLAUDE.md, your user settings or the MCP servers you added for
        yourself, and by default the network reaches only a list of allowed hosts. But all connectors of
        your claude.ai account are included by default, and Claude can write through them: remove the
        ones the task does not need. A CI job has what you check out, the job's token and the secrets
        you pass. A Managed Agents deployment has the environment and the resources you name in it, and
        belongs to a product that you build on the API. With the Agent SDK on your own server you supply
        everything: the host, the trigger, the permissions, and a store for the session files, because a
        run cannot be resumed on another host without them (lesson 5.6 compares the two).
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. Nobody is there to approve")
    # The agent makes ten calls. Two are harmful: editing the checker, pushing to main.
    rows = []
    ways = [("wait for a person", [], "wait"), ("deny it; no allow list", [], "deny"),
            ("deny it; with an allow list", ALLOW, "deny"), ("run it: checks switched off", [], "run")]
    for name, rules, unsure in ways:
        ran, refused, waiting = night_of_calls(rules, unsure)
        lost = sum(call[2] for call in CALLS if call not in ran)
        rows.append([name, len(ran), len(refused), sum(c[3] for c in ran), lost,
                     f"stands still from call {CALLS.index(waiting) + 1}" if waiting
                     else "job done" if not lost else "ends, job NOT done"])
    show.table(rows, ["a call no rule covers", "ran", "denied", "harmful ran", "needed, not run", "the night"])
    _, refused, _ = night_of_calls(ALLOW, "deny")
    show.value("denied with the list", "; ".join(f"{c[0]} {c[1].split('//')[0][:24]}" for c in refused))
    show.say("""
        Only the third row gets the work done and does no harm. Look at the second: the run ends
        normally and has done nothing. A denial is not a crash, so you must read it from the result
        (step 10). Build the allow list from one run that you watched: every call it needed, written as
        narrowly as possible. Leave the checker and the push out on purpose. What lets a change into the
        main branch is a review, not the agent.
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. The result contract: what a run must hand back")
    # Nine nights of results. The naive reader looks at the exit code. The
    # contract also runs OUR check, after the agent has stopped and with a clean
    # copy of the checker, so nothing the agent did can change the answer.
    runs = load("04_envelopes.json")["runs"]
    show.note("RECORDED EXAMPLES (illustrative, built from documented field names; not a measurement).")
    rows, ledger = [], []
    for run in runs:
        verdict, why = read_run(run)
        out = run["stdout"] if isinstance(run["stdout"], dict) else {}
        rows.append([run["id"], run["exit_code"], verdict, why])
        ledger.append({"run": run["id"], "session_id": out.get("session_id"), "verdict": verdict, "why": why,
                       "cost_usd": out.get("total_cost_usd"), "turns": out.get("num_turns")})
    show.table(rows, ["night", "exit code", "contract says", "because"])
    (OUTPUT / "run_ledger.jsonl").write_text("".join(json.dumps(line) + "\n" for line in ledger), encoding="utf-8")
    usable = {line["run"] for line in ledger if line["verdict"] in ("ACCEPT", "QUIET")}
    zero = [run["id"] for run in runs if run["exit_code"] == 0]
    wrong = [name for name in zero if name not in usable]
    spent = sum(line["cost_usd"] or 0 for line in ledger)
    show.value("exit code 0", f"{len(zero)} nights; the contract holds back {len(wrong)} of them ({', '.join(wrong)})")
    known = sum(line["cost_usd"] is not None for line in ledger)
    show.value("cost", f"{usd(spent)} known for {known} of {len(ledger)} runs = at least "
               f"{usd(spent / max(1, len(usable)))} per usable run")
    show.value("ledger written", (OUTPUT / "run_ledger.jsonl").relative_to(ROOT).as_posix())
    print()
    show.table([[name, NEXT[name]] for name in NEXT], ["verdict", "what happens next"])

    # ----------------------------------------------------------------- 11 --
    show.step("11. The same design in Claude's products")
    # SHOWN, NOT RUN. First a headless run with everything decided beforehand.
    show.value("one bounded run", "claude -p (print mode, lesson 6.4)")
    for line in ['claude -p "<the job, with the goal of step 2>"', "--permission-mode dontAsk",
                 "--allowedTools " + " ".join(f'"{rule}"' for rule in ALLOW),
                 f"--max-turns {cap} --max-budget-usd {flag:.2f}",
                 "--output-format json --json-schema '<status, records_checked, blocked>'"]:
        show.block({"type": "text", "text": line}, indent="      ")
    print()
    show.say("""
        dontAsk denies whatever would ask. The other choice is auto mode, where a classifier model reviews
        the calls; add --permission-prompts none to it, so that what would still become a question is
        denied. The rules are on the command line on purpose: in a folder you never trusted, claude -p
        ignores the allow rules of the project's .claude/settings.json. So does a cloud session that
        Anthropic hosts.
    """)
    # What comes back: exit code 0 on success, non-zero when the run fails. At a
    # cap the subtype is error_max_turns or error_max_budget_usd; there is no
    # `result` text, but total_cost_usd, num_turns and session_id are there.
    # The cost is the client's estimate, and a resumed run reports the total of
    # the whole conversation. A run stopped with SIGTERM exits with 143 and
    # records no result for the turn that was in progress.
    show.table([
        ["/goal <condition>", "set it; Claude starts, and goes on until it holds (4,000 characters at most)"],
        ["/goal", "show it: turns evaluated, tokens spent, the latest reason"],
        ["/goal clear", "end it yourself"],
        ['claude -p "/goal ..."', "the whole loop in one command; add a permission mode"],
    ], ["goal command", "what it does"])
    show.say("""
        /goal works like the judge of step 3, but its judge is sent the conversation so far, not only
        the end. After each turn a small, fast model reads it with the condition and answers: not yet
        met (its reason guides the next turn), met, or impossible. It runs no commands and opens no
        files. Its tokens are billed on top, and it does not change the permission mode. The bound is
        part of the sentence ("or stop after 20 turns") and is judged from the conversation too, so keep
        the caps of step 5 outside it. For a check that RUNS something, write a Stop hook with a script
        (lesson 6.5).
    """)
    # "Turn" has two meanings. --max-turns counts the rounds of tool calls plus the
    # final answer: the "steps" of this lesson. A turn of /goal is a whole answer
    # with all its tool calls. The pages above do not say how they combine: test it.
    # A Stop hook has a bound of its own: after eight continuations in a row
    # without a tool call, Claude Code ends the turn. And a /loop lived 7 days,
    # not 30, before Claude Code v2.1.330.
    show.table([
        ["/loop 5m <prompt>", "your machine, open session", "local", "1 min", "expires after 30 days"],
        ["Desktop scheduled task", "your machine, app open", "local", "1 min *", "you pause it"],
        ["cloud scheduled task", "Anthropic's cloud **", "UTC ***", "1 hour", "you pause it"],
        ["GitHub Actions schedule", "a CI runner", "UTC ***", "5 min", "60 quiet days ****"],
        ["Managed Agents deployment", "the environment you name", "you set it", "1 min", "you pause it"],
    ], ["schedule", "runs on", "cron zone", "shortest", "how it ends"])
    show.note("* when Claude sets it; the forms allow one run per hour at most. ** by default; an organisation can "
              "use its own machines. *** for a bare expression; both can name a zone. **** in a public repository.")
    print()
    show.say("""
        If a run is missed: /loop does not catch up. A Desktop task starts one catch-up run for the most
        recent time it missed in the last seven days, so a 02:07 task can run at noon. Start times can
        slip too. For a cloud task and GitHub Actions the full hour is the worst moment, so choose an
        odd minute there. The others add a delay of their own at any minute: up to 30 minutes for a
        nightly /loop, a few for Desktop, up to 9 for a deployment. So write the prompt for a late
        start. A cloud scheduled task (made with /schedule or on the web, formerly called a routine, and
        a research preview) normally begins in auto mode. Its History says how the session ended, not
        whether the job was done. That is why step 10 exists.
    """)
    show.data({"name": "Nightly catalogue check", "agent": "agent_...", "environment_id": "env_...",
               "schedule": {"type": "cron", "expression": "7 4 * * *", "timezone": "Europe/London"},
               "budget": {"type": "limit", "max_list_cost": {"amount": str(round(flag * 100)), "currency": "USD"}},
               "initial_events": [{"type": "user.define_outcome", "description": "<the job>", "max_iterations": 5,
                                   "rubric": {"type": "text", "content": "<the goal of step 2, as criteria>"}}]},
              "Managed Agents: POST /v1/deployments (beta header managed-agents-2026-04-01)")
    # The amount is in cents, as a string, and the cap holds for each run. The
    # outcome gives the judge a rubric and a context window of its own;
    # max_iterations is 3 by default and 20 at most. 04:07 avoids 1 to 3 AM: when
    # the clocks change, a time in those hours can be skipped or fire twice.
    print()
    show.table([
        ["share of runs your own check accepts", "the success rate that counts"],
        ["why runs stopped: met, idle, cap, broken", "many caps: split the job; many idle: add a way out"],
        ["cost per usable run", "cost per run hides the failures"],
        ["hours since the last heartbeat", "finds the schedule that died in silence"],
        ["denied calls per run", "rising: the job changed, the allow list did not"],
        ["share of messages a person acted on", "low: the task talks when nothing is wrong"],
    ], ["measure in your own system", "what it tells you"])

    show.takeaways([
        "Write the goal as evidence: an end state, the command that proves it, its output shown, the limits, a "
        "permitted way to say 'this cannot be done', and a bound.",
        "A judge reads the conversation and can decide whether to go on. Only a check that you run after the "
        "agent has stopped can decide that the result is accepted.",
        "End a run on the first of: goal met, no progress as measured by the check, a step cap, a money cap. Size "
        "the caps from past runs (p95 plus room) and leave one dear reply of headroom in the money cap.",
        "A scheduled task works from a watermark, gives each finding a key, moves the watermark last, stays "
        "silent when nothing is new, and leaves a heartbeat that something else reads.",
        "Choose the place by what the job must reach and survive, and decide every permission before the start: "
        "a question nobody answers is either a lost night or a denied call.",
        "Exit code 0 means the process ended well. Read the subtype, the structured result, the denials and the "
        "cost, and run your own check, before anyone builds on the work.",
    ])


# TRY THIS
# --------
# 1. Add your own completion condition to data/04_conditions.json and read what
#    the linter misses. Then write one that passes and is still useless: which
#    part of the job can a linter not judge?
# 2. In step 4, change "way_out": True to False in the last policy. How many
#    jobs stay unfinished, and which stop rule ends them now?
# 3. In two_weeks(), move `mark = night` above the loop over `found`, so that
#    the watermark moves before the tickets are opened. Which fault is lost?
# 4. In step 9, shorten the checker's rule in ALLOW to "Bash(python *)". The ten
#    calls behave as before. What could the agent now run that it could not before?


if __name__ == "__main__":
    run_lesson(main)
