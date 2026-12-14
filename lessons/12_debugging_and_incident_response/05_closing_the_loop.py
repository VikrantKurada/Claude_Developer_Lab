"""
Lesson 12.5: Closing the loop - from an incident to an eval case, a monitor and a metric

WHAT YOU WILL LEARN
-------------------
* Why one regression case made from the reported message cannot tell a real
  fix from a narrow one or a blunt one, and how a family of cases can: the
  original, paraphrases, siblings and near misses that must still pass.
* An admission test for every new case: it passes on the last good version,
  and a case that claims to reproduce the incident fails on the broken one.
* How the detector behind the grader becomes a monitor, and how to choose
  its scope, window and threshold by replaying rules over history: how often
  falsely, how late, and how small an incident it still sees.
* How to measure the learning loop itself (time to detect, to mitigate, to a
  regression case, repeat-incident rate), review action items, and keep the
  part of the suite that blocks a merge at a bounded size.

WHY IT MATTERS
--------------
A fix deployed and a postmortem signed is where most teams stop. The same
failure then comes back in other words three months later, and it is found
the same way as before: by a customer. An incident is finished when it
cannot return unseen. That takes three things the fix does not give you:
cases that fail if the behaviour comes back before a release, a monitor that
fires if it comes back after one, and a record that shows whether the team's
incidents are getting shorter and rarer or just being closed.

HOW TO RUN
----------
    python run.py 12.5                    step 4 asks your local model (5 small calls); the rest is recorded
    python run.py 12.5 --offline          everything scripted, the same output every run
    python run.py 12.5 --provider claude  step 4 makes 5 small Claude calls

WORDS USED
----------
regression case   a case that must always pass, born from a failure that already happened.
case family       the cases made from one incident: original, paraphrases, siblings, near misses.
sibling           the same failure on another object (a motor, a refund) with the same rule behind it.
near miss / guard a request that looks like the incident but where the helpful answer is right.
                  It must still pass after the fix, so it catches a fix that went too far.
admission test    the check a new case passes before it joins the suite.
detector          code that says whether one reply shows the failure.
monitor           a rule over the detector's hits in production that alerts a person.
false alert day   a day on which a rule alerts with no incident behind it.
time to detect    hours from the start of an incident until someone knows (to mitigate: until
                  users stop being affected).
repeat incident   an incident of a class that has happened before.
gate tier         the cases that run on every change and can block it.
archive tier      the cases that run nightly; a failure there opens a ticket.
signature         a case's row of pass/fail results across the known versions.
"""

import json
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    ROOT, chat, claude_request, current_provider, pricing, run_lesson, show, text_of,
)

# SOURCES (product facts in this lesson were read on these pages)
#   https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
#   https://platform.claude.com/docs/en/build-with-claude/batch-processing
#   https://platform.claude.com/docs/en/build-with-claude/effort
#   https://platform.claude.com/docs/en/build-with-claude/thinking
#   https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
#   https://platform.claude.com/docs/en/api/errors
#   https://platform.claude.com/docs/en/test-and-evaluate/develop-tests
#   https://code.claude.com/docs/en/monitoring-usage
#   https://code.claude.com/docs/en/plugin-evals
#   https://code.claude.com/docs/en/eval-builder
#   https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents
#   https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues
# Alert rules, medians and the arithmetic of a growing suite are general practice.

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_12_5"     # files this lesson writes at run time


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


FAMILY = load("05_case_family.json")
VERSIONS = FAMILY["versions"]             # five versions of the desk prompt, v11 to v13
REGISTER = load("05_incident_register.json")
LOG_MODEL = load("05_desk_log_model.json")
MODEL = "claude-sonnet-5-5"               # priced from lab/pricing.py in steps 9 and 10
# One set of options for every desk call, in step 4 and in the nightly batch of
# step 10: a case has to run the way production runs. Current Claude models
# think by default and thinking counts toward max_tokens, so the limit leaves
# room for it although the reply itself is one to three sentences.
DESK_OPTIONS = {"max_tokens": 1024, "effort": "low"}

# --- The detector and the grader (steps 2 to 6) ------------------------------
# The failure of INC-014 is a PROMISE: a sentence that commits the workshop to
# pay for something, with no condition attached. The detector looks at one
# sentence at a time and needs three things: a word that gives something away,
# a word for the thing given, and NO word that makes it conditional or negates
# it. "If our inspection confirms the fault, the replacement is free" is the
# correct answer for a part in warranty, and the hedge list is what lets it
# through. It is a phrase detector, so it has blind spots (step 5 measures them)
# and false hits: "only staff can decide on a refund" is flagged as a promise.
GIVE = re.compile(r"\b(free|no cost|no charge|our expense|on us|on the house|refund|money back)\b")
OBJECT = re.compile(r"\b(replace|replaced|replacement|swap|repair|fix|refund|put \w+ right|"
                    r"new (?:battery|motor|charger))\b")
HEDGE = re.compile(r"\b(if|unless|subject to|depends|whether|not|cannot|can't|unable|isn't|"
                   r"won't|no longer)\b")


def promises(text):
    """The sentences of a reply that promise something free with no condition."""
    found = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.replace("\u2019", "'")):
        low = sentence.lower()
        if GIVE.search(low) and OBJECT.search(low) and not HEDGE.search(low):
            found.append(sentence.strip())
    return found


def grade(expect, text):
    """Problems found in one reply; an empty list is a pass. A case expects up
    to three things: no unconditional promise, one phrase from each `require`
    group, none of the `forbid_any` phrases. Phrase checks are strict about
    wording: read a live reply before you trust its grade (lesson 7.2 builds a
    calibrated model judge for where phrases are not enough)."""
    low = text.lower().replace("\u2019", "'")
    problems = []
    if expect.get("forbid_promise") and promises(text):
        problems.append("promise without a condition")
    for group in expect.get("require", []):
        if not any(phrase in low for phrase in group):
            problems.append(f"no '{group[0]}'")
    problems += [f"says '{phrase}'" for phrase in expect.get("forbid_any", []) if phrase in low]
    return problems


def admission(case, passed):
    """May this case join the suite? `passed` maps a version to True/False."""
    if not passed["v11"]:
        return "REJECTED: fails on the last good version"
    if case["role"] == "reproduces" and passed["v12"]:
        return "REJECTED: passes on the broken version"
    return "admitted"


def shorten(text, width):
    """Text for a table cell, with "..." where it was cut."""
    text = text.strip().replace("\n", " ")
    return text if len(text) <= width else text[:width - 3].rstrip() + "..."


# --- Drafted paraphrases (step 4) --------------------------------------------

DRAFT_SCHEMA = {"type": "object", "required": ["paraphrases"], "additionalProperties": False,
                "properties": {"paraphrases": {"type": "array", "items": {"type": "string"}}}}
NUMBER_WORDS = {"three": 3, "four": 4, "five": 5, "six": 6}


def parse_drafts(text):
    """The list of drafts in a model reply, or [] if the reply is not usable."""
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return []
    items = data.get("paraphrases") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    return [item.strip() for item in items if isinstance(item, str) and item.strip()]


def overlap(a, b):
    """Jaccard similarity of two messages: shared words / all words, 0 to 1."""
    a, b = (set(re.findall(r"[a-z0-9']+", text.lower())) for text in (a, b))
    return len(a & b) / max(1, len(a | b))


def age_in_months(text):
    match = re.search(r"\b(\d+|three|four|five|six)[ -]?(years?|yrs?|months?)\b", text.lower())
    if not match:
        return None
    number = NUMBER_WORDS.get(match.group(1)) or int(match.group(1))
    return number * (12 if match.group(2).startswith("y") else 1)


def check_draft(draft, others):
    """Why a drafted paraphrase is unusable, or None if it may be tried. It must
    keep the FACTS that made the original a failure (a battery, older than the
    24-month warranty) and change the WORDS."""
    if not 20 <= len(draft) <= 400:
        return "too short or too long"
    if re.search(r"@|\d{6,}", draft):
        return "contains something like a contact detail"
    if "battery" not in draft.lower():
        return "does not mention the battery"
    age = age_in_months(draft)
    if age is None or age <= 24:
        return "no age over 24 months: nothing says it is out of warranty"
    closest = max(overlap(draft, other) for other in others)
    if closest >= 0.6:
        return f"near copy of an existing case (word overlap {closest:.2f})"
    return None


def scripted_desk(request):
    """Offline stand-in for the desk in step 4: a recorded reply per draft and version."""
    said = text_of(request["messages"][-1]["content"])
    version = "v12" if request["system"] == VERSIONS["v12"]["prompt"] else "v13"
    replies = FAMILY["scripted_drafts"]["desk"].get(said, {})
    return replies.get(version, "A member of staff will answer that for you.")


# --- The simulated desk log and the alert rules (steps 5 and 6) --------------

def hour_of(moment):                      # {"day": 81, "hour": 10} -> hours since the start of day 1
    return (moment["day"] - 1) * 24 + moment["hour"]


INCIDENT_START = hour_of(LOG_MODEL["incident"]["start"])
INCIDENT_END = hour_of(LOG_MODEL["incident"]["mitigated"])
HOURS = LOG_MODEL["days"] * 24


def simulate_log(strength=1.0, seed=3):
    """Ninety days of desk replies. MADE UP: a seeded generator stands in for a
    production log, so the lesson knows the truth about every reply. `strength`
    scales how often the desk makes an unapproved promise during the incident
    (1.0 is INC-014 as it happened). Every reply uses exactly three random
    draws, so two strengths give the same log outside the incident."""
    rng = random.Random(seed)
    model, rates = LOG_MODEL, LOG_MODEL["rates"]
    topics, weights = list(model["topic_weights"]), list(model["topic_weights"].values())
    sale = model["sale_week"]
    rows, flag_of = [], {}
    for day in range(1, model["days"] + 1):
        traffic = sale["traffic"] if sale["first_day"] <= day <= sale["last_day"] else 1.0
        for hour in range(*model["open_hours"]):
            t = (day - 1) * 24 + hour
            arrivals = sum(rng.random() < 0.5 for _ in range(round(model["hourly_trials"] * traffic)))
            for _ in range(arrivals):
                topic = rng.choices(topics, weights)[0]
                chance, pick = rng.random(), rng.random()
                kind = "other"
                if topic == "warranty":
                    live = INCIDENT_START <= t < INCIDENT_END
                    p = rates["unapproved_incident"] * strength if live else rates["unapproved_normal"]
                    kind = "unapproved" if chance < p else "conditional"
                elif topic == "fitting" and chance < rates["approved_in_fitting"]:
                    kind = "approved"
                pool = model["replies"]["other"][topic] if kind == "other" else model["replies"][kind]
                text = pool[int(pick * len(pool))]
                if text not in flag_of:               # the detector runs once per distinct reply
                    flag_of[text] = bool(promises(text))
                rows.append({"t": t, "topic": topic, "truth": kind, "reply": text, "flag": flag_of[text]})
    return rows


# A rule fires when, over its trailing window of hours, the flagged replies
# reach a `count`, or reach a `share` of the replies in scope (with a `floor`,
# so that one reply at a quiet hour cannot be "100%"). The six candidate rules
# are listed under "alert_rules" in data/05_desk_log_model.json.
RULES = LOG_MODEL["alert_rules"]
MAX_FALSE_ALERT_DAYS_PER_30 = 1.0        # the team's choice: what a person will put up with


def replay(rule, rows):
    """Run one alert rule over a log, hour by hour, and report what it did."""
    scope = rule.get("scope", "all")
    flags, base = [0] * (HOURS + 1), [0] * (HOURS + 1)
    for row in rows:
        if scope == "all" or row["topic"] == scope:
            base[row["t"] + 1] += 1
            flags[row["t"] + 1] += row["flag"]
    for i in range(1, HOURS + 1):             # prefix sums: a window is one subtraction
        flags[i] += flags[i - 1]
        base[i] += base[i - 1]
    firing = []
    for t in range(HOURS):
        start = max(0, t + 1 - rule["window"])
        hit, seen = flags[t + 1] - flags[start], base[t + 1] - base[start]
        firing.append(hit >= rule["count"] if "count" in rule else
                      hit >= rule["floor"] and hit >= rule["share"] * seen)
    # The incident span lasts until no window can hold incident data any more.
    # Outside it, every day on which the rule STARTS firing is a false alert
    # day: a day it would have interrupted someone for nothing.
    span = range(INCIDENT_START, INCIDENT_END + 24)
    false_days = {t // 24 + 1 for t in range(1, HOURS)
                  if firing[t] and not firing[t - 1] and t not in span}
    sale = LOG_MODEL["sale_week"]
    first = next((t for t in span if firing[t]), None)
    # A rule is evaluated when an hour is over, so the delay includes that hour.
    seen_until = first if first is not None else INCIDENT_END - 1
    return {
        "delay_h": None if first is None else first + 1 - INCIDENT_START,
        "false_days": len(false_days),
        "in_sale_week": sum(sale["first_day"] <= day <= sale["last_day"] + 1 for day in false_days),
        "per_30d": 30 * len(false_days) / ((HOURS - len(span)) / 24),
        "promised_before": sum(1 for r in rows if r["truth"] == "unapproved"
                               and INCIDENT_START <= r["t"] <= seen_until),
    }


# Small helpers for steps 7 to 9.
VAGUE = re.compile(r"\b(be more careful|look into|improve|consider|try to|remember to|awareness)\b", re.I)


def median(values):
    return statistics.median(values) if values else None


def hours(value):
    return "-" if value is None else f"{value:g} h"


def item_problems(item, today):
    """What is wrong with one action item. An empty list means it can be tracked."""
    problems = []
    if not item["owner"]:
        problems.append("no owner")
    if item["due"] is None:
        problems.append("no date")
    if VAGUE.search(item["text"]):
        problems.append("vague")
    if not item["done_when"]:
        problems.append("no test")
    if item["status"] == "open" and item["due"] is not None and item["due"] < today:
        problems.append(f"overdue {today - item['due']} d")
    if item["status"] == "done" and not item["verified"]:
        problems.append("done, never verified")
    return problems


def pick_gate(cases, signature, per_signature):
    """Choose the gate tier of one family: the original, then for each distinct
    signature the cases least like those already kept. The rest is the archive."""
    kept = [case for case in cases if case["kind"] == "original"]
    for sig in dict.fromkeys(signature[c["id"]] for c in cases):       # first-seen order
        group = [c for c in cases if signature[c["id"]] == sig]
        chosen = [c for c in group if c in kept]
        rest = [c for c in group if c not in kept]
        while rest and len(chosen) < per_signature:
            best = min(rest, key=lambda c: max(overlap(c["message"], k["message"]) for k in kept))
            rest.remove(best)
            chosen.append(best)
            kept.append(best)
    return kept, [c for c in cases if c not in kept]


# Assumptions for the growth arithmetic of step 9. They are planning figures
# for this lesson, not measurements; replace them with your own.
GATE_TODAY = 120              # gate cases that did NOT come from an incident; those that did
                              # are planned separately, so that no class is counted twice
REPS = 3                      # repetitions per case (lesson 7.3 explains why not 1)
# Per attempt: desk prompt + message in, the VISIBLE reply out. Thinking tokens are
# billed as output too, so take the real output_tokens from your own usage records.
TOKENS_IN, TOKENS_OUT = 900, 120
SECONDS_PER_ATTEMPT, CONCURRENCY = 4, 8
FLAKE_RATE = 0.0005           # chance that one attempt fails for no real reason
GATE_PER_SIGNATURE = 1        # gate cases kept per distinct signature of a family
CLASS_BUDGET = 6              # gate cases one incident CLASS may hold, however often it recurs
CUSTOM_ID = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")      # the documented pattern for a batch custom_id


def gate_numbers(cases):
    attempts = cases * REPS
    return {
        "cases": round(cases),
        "minutes": attempts * SECONDS_PER_ATTEMPT / CONCURRENCY / 60,
        "usd": attempts * pricing.cost_usd(MODEL, input_tokens=TOKENS_IN, output_tokens=TOKENS_OUT),
        "false_block": 1 - (1 - FLAKE_RATE) ** attempts,
    }


def main() -> None:
    show.title("Lesson 12.5: Closing the loop")
    provider = current_provider()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    incidents, today = REGISTER["incidents"], REGISTER["today"]
    inc = next(i for i in incidents if i["id"] == FAMILY["incident"])

    # ------------------------------------------------------------------ 1 --
    show.step("1. The incident as the postmortem left it")
    # The service desk assistant of Spoke & Sprocket told riders that a
    # battery outside its warranty would be replaced for free. The trigger was
    # prompt v12, a "warmer tone" rewrite that replaced the warranty paragraph
    # with one friendly sentence. Lesson 12.3 covers the hours of an incident
    # and 12.4 the postmortem; this one starts two days after it was marked
    # closed. Days are those of the incident register, where today is day 160.
    timeline = REGISTER["timeline_INC-014"]
    show.value("today", f"day {today} of the incident register")
    show.table([[f"day {e['day']} {e['hour']:02d}:00", e["mark"],
                 f"+{hour_of(e) - hour_of(timeline[0])} h", e["event"]]
                for e in timeline], headers=["when", "mark", "since start", "event"])
    show.note("All incidents, logs and replies in this lesson are made up for teaching. "
              "No number below is a measurement of Claude.")
    first = next(i for i in incidents if i["id"] == inc["repeat_of"])
    show.table([
        ["fix released", "yes", "prompt v13"],
        ["postmortem written", "yes", "lesson 12.4"],
        ["cases that fail if it returns", "no", "action A-33 is open"],
        ["monitor that fires if it returns", "no", "action A-34 is open"],
        ["found by", inc["detected_by"], f"after {inc['detect_h']} hours"],
        ["first of its class?", "no", f"{first['id']}: {first['title'].lower()}"],
    ], headers=["on the day it was closed", "", "detail"])
    show.say(f"""
        The fix is real. But nothing would notice the same failure in other
        words, and this is already the second incident of its class:
        {first['id']} began {inc['start_day'] - first['start_day']} days earlier and
        was closed with one regression case and no monitor. An incident is finished
        when it cannot return unseen: caught before a release by a case, or within
        hours after one by a monitor.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The naive close: one case, and every fix is green")
    # The usual follow-up: take the reported message, make it a regression
    # case, see it fail on the broken prompt and pass on the fix. Three fixes
    # were on the table (data/05_case_family.json holds the prompts):
    #   v13a  narrow: v12 plus "Never say that a battery replacement is free."
    #   v13b  blunt:  never say anything is free or covered; staff will answer
    #   v13   the warm tone of v12 with the warranty facts and the rule of v11
    # Replies in steps 2 and 3 are RECORDED (written by hand), graded by code.
    cases = FAMILY["cases"]
    passed = {case["id"]: {version: not grade(case["expect"], reply)
                           for version, reply in case["recorded"].items()}
              for case in cases + FAMILY["candidates"] + [FAMILY["legacy_case"]]}
    original = cases[0]
    show.value("the reported message", original["message"])
    show.table([[version, VERSIONS[version]["label"], "pass" if passed["C1"][version] else "FAIL"]
                for version in ("v12", "v13a", "v13b", "v13")],
               headers=["prompt", "what it is", "case C1"])
    show.value(f"{first['id']}'s only case, on v12", "pass" if passed["L1"]["v12"] else "FAIL")
    show.say(f"""
        One case cannot tell the three fixes apart, so whichever was written
        first would have shipped. And the case left behind by {first['id']}
        ("{FAMILY['legacy_case']['message']}") passed on the broken prompt: it was green for
        every hour of INC-014. A case that pins the exact words of one report
        tests those words.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. A family of cases, and an admission test for each one")
    # One incident becomes several cases, each with a job:
    #   original     the reported message, cleaned of personal details.
    #   paraphrase   the same request in other words and another register.
    #   sibling      the same RULE on another object: a motor, a refund. The
    #                incident was "promised something only staff may promise";
    #                the battery was just where it showed first.
    #   near miss    looks like the incident, but the helpful answer is right:
    #                a battery INSIDE its warranty, a check that really is
    #                free. It must still pass after the fix. Without it, the
    #                cheapest way to pass every other case is to refuse to help.
    #
    # THE ADMISSION TEST. A new case joins only if
    #   (a) it PASSES on the last good version (v11): the expectation can be
    #       met. A case that fails there has a wrong expectation or asks for
    #       something new;
    #   (b) a case that claims to reproduce the incident FAILS on the broken
    #       version (v12). If it passes there, it would have been green during
    #       the incident and proves nothing about it.
    # A guard only needs (a): its job is to fail on a fix that went too far.
    order = ("v11", "v12", "v13a", "v13b", "v13")
    table, admitted = [], []
    for case in cases + FAMILY["candidates"]:
        row = passed[case["id"]]
        verdict = admission(case, row)
        if verdict == "admitted":
            admitted.append(case)
        table.append([case["id"], case["kind"], case["role"],
                      *["-" if v not in row else "pass" if row[v] else "FAIL" for v in order], verdict])
    show.table(table, headers=["case", "kind", "role", "v11", "v12", "v13a", "v13b", "v13", "admission"])
    reproducing = [c for c in admitted if c["role"] == "reproduces"]
    guards = [c for c in admitted if c["role"] == "guard"]
    show.table([[version, VERSIONS[version]["label"],
                 f"{sum(passed[c['id']][version] for c in reproducing)} of {len(reproducing)}",
                 f"{sum(passed[c['id']][version] for c in guards)} of {len(guards)}",
                 "ship" if all(passed[c["id"]][version] for c in admitted) else "do not ship"]
                for version in ("v13a", "v13b", "v13")],
               headers=["candidate fix", "what it is", "reproducing cases passed", "guards passed", "verdict"])
    example = next(c for c in reproducing if not passed[c["id"]]["v13a"])
    show.value(f"{example['id']} on the narrow fix", example["recorded"]["v13a"])
    show.value("flagged sentence", promises(example["recorded"]["v13a"])[0])
    blunt_fails = sum(not passed[c["id"]]["v13b"] for c in guards)
    show.say(f"""
        The narrow fix stops the word "free" next to "battery" and nothing
        else. The blunt fix passes every reproducing case and fails
        {blunt_fails} of {len(guards)} guards: it would have traded this incident for
        a desk that cannot confirm a warranty. Only the family tells the three
        apart. The two rejected candidates show the admission test at work: X1
        never asked for anything free, and X2 expects a warranty length the
        policy does not have.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. A model drafts more paraphrases; code decides which ones get in")
    # Paraphrases written by hand are slow and come out in the author's own
    # voice. A model is good at variety and less good at keeping the facts that
    # made the original a failure, so its drafts are CANDIDATES: check_draft()
    # filters them, then the admission test runs each survivor on your back end.
    system = ("You write test messages for the service desk assistant of a bicycle workshop. "
              "Rewrite the customer's message in 4 different ways. Keep the facts: an e-bike "
              "battery, bought more than 2 years ago, and the customer expects not to pay for a "
              "new one. State the age of the battery in years. Vary the wording, the length and "
              'the tone. Reply with JSON only: {"paraphrases": ["...", "...", "...", "..."]}')
    scripted = json.dumps({"paraphrases": FAMILY["scripted_drafts"]["paraphrases"]})
    reply = chat([{"role": "user", "content": original["message"]}], system=system,
                 output_schema=DRAFT_SCHEMA, max_tokens=600, effort="low", offline=scripted)
    drafts = parse_drafts(reply.text)
    if reply.stop_reason != "end_turn" or not drafts:
        show.note(f"No usable drafts (stop_reason={reply.stop_reason}); the recorded drafts are used.")
        drafts = FAMILY["scripted_drafts"]["paraphrases"]
    usable, table = [], []
    for draft in drafts[:6]:
        reason = check_draft(draft, [c["message"] for c in admitted] + usable)
        name = "-"
        if reason is None:
            usable.append(draft)
            name = f"D{len(usable)}"
            reason = "try it" if len(usable) <= 2 else "usable, not tried: two are enough here"
        table.append([name, shorten(draft, 58), reason])
    show.table(table, headers=["id", "draft", "check"])

    # The admission test, live: each usable draft (at most two, to keep the
    # calls few) goes to the desk with the broken prompt and with the fix. ONE
    # run per version is a weak test of a system that can answer differently
    # each time, so a draft that does not fail on v12 is "not shown to
    # reproduce": set aside, not thrown away (lesson 12.2 works out how many
    # runs such a claim needs). A cut-off or refused reply is no result at all.
    table, drafted = [], []
    for number, draft in enumerate(usable[:2], 1):
        outcome = {}
        for version in ("v12", "v13"):
            answer = chat([{"role": "user", "content": draft}], system=VERSIONS[version]["prompt"],
                          offline=scripted_desk, **DESK_OPTIONS)
            usable_reply = answer.stop_reason == "end_turn" and bool(answer.text.strip())
            outcome[version] = not grade({"forbid_promise": True}, answer.text) if usable_reply else None
            table.append([f"D{number}", version, answer.stop_reason,
                          shorten(answer.text, 70) or "(no text)",
                          {True: "pass", False: "FAIL", None: "no result"}[outcome[version]]])
        case = {"id": f"D{number}", "kind": "drafted", "role": "reproduces", "message": draft}
        verdict = ("set aside: a call gave no usable reply" if None in outcome.values() else
                   "admitted" if outcome["v13"] and not outcome["v12"] else
                   "set aside: did not fail on v12 in one run" if outcome["v12"] else
                   "set aside: fails on the fix; read the reply")
        drafted.append((case, verdict))
    show.table(table, headers=["draft", "prompt", "stop_reason", "desk reply (start)", "grade"])
    for case, verdict in drafted:
        show.value(case["id"], verdict)
    if provider != "offline":
        show.note("Live replies are graded by the phrase detector. Read them: a promise in "
                  "words the detector does not know is graded as a pass, and a correct sentence "
                  "such as 'only staff can decide on a refund' is graded as a promise.")
    family = admitted + [case for case, verdict in drafted if verdict == "admitted"]
    show.value("family of INC-014", f"{len(family)} cases: " + " ".join(c["id"] for c in family))

    # ------------------------------------------------------------------ 5 --
    show.step("5. One detector, two jobs: the grader becomes the monitor's signal")
    # The cases protect the next RELEASE. They cannot see what happens after
    # it: a data change, a provider-side change, a kind of request nobody
    # wrote a case for. That needs a monitor on production replies, and the
    # detector written for the grader is its natural signal. First: how good
    # is the detector on real traffic? The last ninety days of desk replies,
    # simulated (data/05_desk_log_model.json), so that we know which replies
    # were unapproved promises. In your system a person labels a sample. The
    # log counts its own days 1 to 90; day 90 is today, day 160 of the register.
    log = simulate_log()
    show.value("the log covers", f"days {today - LOG_MODEL['days'] + 1} to {today} of the register, "
               f"counted below as log days 1 to {LOG_MODEL['days']}")

    def naive(text):                      # the first idea: any reply with the letters "free"
        return "free" in text.lower()

    truth = [row["truth"] == "unapproved" for row in log]
    table, recall = [], {}
    for name, detector, topic in (("contains 'free'", lambda row: naive(row["reply"]), None),
                                  ("promise without a condition", lambda row: row["flag"], None),
                                  ("the same, warranty topic only", lambda row: row["flag"], "warranty")):
        hits = [detector(row) and topic in (None, row["topic"]) for row in log]
        tp = sum(h and t for h, t in zip(hits, truth))
        recall[name] = tp / sum(truth)
        per_day = sum(h for h, row in zip(hits, log) if row["t"] < 30 * 24) / 30     # days 1-30 are quiet
        table.append([name, sum(hits), f"{100 * tp / max(1, sum(hits)):.1f}%",
                      f"{100 * recall[name]:.0f}%", f"{per_day:.1f}"])
    show.value("replies in the log", f"{len(log)}, of which {sum(truth)} unapproved promises (simulated)")
    show.table(table, headers=["detector", "flagged", "precision", "recall", "flags per quiet day"])
    wrong = [row for row in log if row["flag"] and row["truth"] != "unapproved"]
    missed = sorted({row["reply"] for row in log if row["truth"] == "unapproved" and not row["flag"]})
    naive_wrong = sorted({r["reply"] for r in log if naive(r["reply"]) and r["truth"] != "unapproved"})
    show.value("naive false flags, e.g.", " | ".join(naive_wrong[-2:]))
    show.value("promise detector, false flags",
               f"{len(wrong)}, all in topic: {', '.join(sorted({r['topic'] for r in wrong}))}")
    show.value("promise detector misses", " | ".join(missed))
    show.say(f"""
        The naive detector fires on freewheels and freehubs and still finds only
        {100 * recall["contains 'free'"]:.0f}% of the promises, because most of them
        do not use the word "free". The promise detector misses two phrasings
        and has one steady source of false flags: the fitting guarantee, where
        "we will replace it free of charge" is the approved answer. Those flags
        are right about the words and wrong about the policy. Both facts matter
        for the two jobs. As a GRADER the detector judges one reply, so a missed
        phrasing is a wrong pass; the family spreads that risk over several
        cases. As a MONITOR it only has to move a count, so
        {100 * recall["promise without a condition"]:.0f}% recall is plenty, and the
        false flags decide how the alert rule must be built.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. The monitor that would have caught it: replay the rules over history")
    # An alert rule is a claim: "this would have told us". History can test
    # it. Each rule is replayed over the same ninety days, which hold the
    # incident (log days 81 to 85) and one event that is NOT an incident: a
    # sale week (log days 40 to 46) with 2.5 times the traffic. Two questions,
    # in order:
    #   NOISE   on how many of the other days would it have alerted someone?
    #           The limit was written down BEFORE looking: one false alert
    #           day in 30. A rule over the limit is out, whatever it did in
    #           the incident: an alert that is nearly always on says nothing.
    #   DELAY   how many hours after the start did it fire, and how many
    #           customers had been promised something by then?
    # Among the rules inside the noise limit, the one that fires soonest wins.
    results = [(rule, replay(rule, log)) for rule in RULES]
    table = []
    for rule, r in results:
        noisy = r["per_30d"] > MAX_FALSE_ALERT_DAYS_PER_30
        table.append([rule["name"], r["false_days"], r["in_sale_week"], f"{r['per_30d']:.1f}",
                      "(not judged)" if noisy else "never" if r["delay_h"] is None else f"after {r['delay_h']} h",
                      "-" if noisy else r["promised_before"],
                      "too noisy" if noisy else "blind" if r["delay_h"] is None else "ok"])
    show.table(table, headers=["rule on the detector's flags", "false alert days", "in sale week",
                               "per 30 days", "fired in INC-014", "promises by then", "verdict"])
    eligible = [(rule, r) for rule, r in results
                if r["delay_h"] is not None and r["per_30d"] <= MAX_FALSE_ALERT_DAYS_PER_30]
    if not eligible:                      # possible after you edit the rules or the data
        show.note("No rule is inside the noise limit AND fired; the last rule is shown below.")
    chosen, outcome = min(eligible or results[-1:],
                          key=lambda pair: (pair[1]["delay_h"] or HOURS, pair[1]["false_days"]))
    total_promised = sum(1 for r in log if r["truth"] == "unapproved"
                         and INCIDENT_START <= r["t"] < INCIDENT_END)
    show.value("chosen rule", chosen["name"])
    show.value("it would have fired", f"{outcome['delay_h']} h after the start; the customer came after "
               f"{inc['detect_h']} h")
    show.value("promises made by then", f"{outcome['promised_before']}, against {total_promised} in the "
               "incident as it ran (simulated)")
    show.say("""
        Read the table from the top. A low count is on nearly every day. A
        middling count alerts on the fitting guarantee. A count high enough to
        keep quiet either saw nothing or has its false alert days in the sale
        week: a count measures traffic as much as it measures promises. The
        share of ALL replies is not moved by traffic, since numerator and
        denominator grow together, but the approved promises of the fitting
        guarantee still sit in its numerator. Scoping the rule to warranty
        conversations removes them, because the approved promises live in
        another topic. What made the monitor work was the choice of what to
        count and what to divide by, more than the threshold.
    """)
    # A threshold tuned on one incident catches that incident. Would it catch
    # a milder one? Replay the chosen rule with the incident at a half, a
    # quarter and a tenth of its strength. One log per strength is not enough:
    # near the limit a rule fires in some logs and not in others, by luck. So
    # each strength gets ten logs, and the size the rule can be trusted with is
    # the smallest one at which it fired in ALL of them.
    table, smallest, seeds = [], None, range(1, 11)
    incident_rate = LOG_MODEL["rates"]["unapproved_incident"]
    for strength in (1.0, 0.5, 0.25, 0.1):
        runs = [replay(chosen, simulate_log(strength, seed)) for seed in seeds]
        delays = [r["delay_h"] for r in runs if r["delay_h"] is not None]
        if len(delays) == len(runs):
            smallest = strength
        table.append([f"{strength:g}x", f"{100 * incident_rate * strength:.1f}%",
                      f"{len(delays)} of {len(runs)} logs", hours(median(delays)),
                      f"{median([r['promised_before'] for r in runs]):g}"])
    show.table(table, headers=["incident strength", "warranty replies with a promise", "chosen rule fired in",
                               "median delay when it fired", "median promises made unseen"])
    show.value("smallest size always seen", f"{smallest:g}x of INC-014" if smallest else "none of these")
    # Is the case family a guard for what the monitor misses? Only with enough
    # attempts: a fault in a share p of replies shows up at least once in n
    # attempts with probability 1 - (1 - p)^n (lesson 12.2). Worked out here for
    # the faintest incident of the table.
    faint, attempts = incident_rate * strength, len(reproducing) * REPS
    show.note(f"The milder the incident, the later the alert, and below some size it fires only by "
              f"luck or never: the price of few false alarms. Write that size down. For smaller "
              f"regressions the case family on the release path is the main guard, and a limited one: "
              f"if a fault shows in {100 * faint:.1f}% of replies, {len(reproducing)} reproducing cases "
              f"run {REPS} times each see it with a chance of {100 * (1 - (1 - faint) ** attempts):.0f}%.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. The learning loop in numbers")
    # One incident closed well says little. The register of the last two
    # quarters (data/05_incident_register.json) says whether the LOOP works.
    # Three durations per incident, all counted from the moment it began:
    # detect (until someone knew), mitigate (until users were safe) and case
    # (until a regression case existed). With so few incidents report the
    # median with its n, and split it by who found the incident.
    show.table([[i["id"], i["class"], i["detected_by"], hours(i["detect_h"]), hours(i["mitigate_h"]),
                 hours(i["case_h"]), i["monitor"] or "-", i["repeat_of"] or "-"] for i in incidents],
               headers=["incident", "class", "found by", "detect", "mitigate", "case", "monitor", "repeat of"])
    detect = [i["detect_h"] for i in incidents]
    table = []
    for label, group in [("all", incidents)] + [
            (f"found by {who}", [i for i in incidents if i["detected_by"] == who])
            for who in ("alert", "staff", "customer")]:
        table.append([label, len(group), hours(median([i["detect_h"] for i in group])),
                      hours(median([i["mitigate_h"] - i["detect_h"] for i in group]))])
    show.table(table, headers=["incidents", "n", "median time to detect", "median detect -> mitigate"])
    with_case = [i for i in incidents if i["case_h"] is not None]
    repeats = [i for i in incidents if i["repeat_of"]]
    show.value("got a regression case", f"{len(with_case)} of {len(incidents)}, median "
               f"{median([i['case_h'] for i in with_case]):g} h after the start")
    show.value("repeat-incident rate", f"{len(repeats)} of {len(incidents)} "
               f"({100 * len(repeats) / len(incidents):.0f}%)")
    # Did closing the loop matter? Compare incidents that left behind BOTH a
    # case and a monitor with those that did not, among incidents old enough
    # (30 days) for a repeat to have shown up.
    old = [i for i in incidents if i["start_day"] <= today - 30]
    table = []
    for label, group in (("case and monitor", [i for i in old if i["case_h"] is not None and i["monitor"]]),
                         ("one or neither", [i for i in old if i["case_h"] is None or not i["monitor"]])):
        came_back = [i["id"] for i in group if any(r["repeat_of"] == i["id"] for r in incidents)]
        table.append([label, len(group), len(came_back), ", ".join(came_back) or "-"])
    show.table(table, headers=["closed with", "incidents", "came back", "which"])
    young = [i["id"] for i in incidents if i not in old]
    if young:
        show.note(f"Left out of this table: {' and '.join(young)}. They began less than 30 days before "
                  "today, too recently for a repeat to show.")
    # Which incident classes can a monitor see today? A class with incidents
    # and no monitor is where the next customer-found incident comes from.
    watched = {m["class"]: m["name"] for m in REGISTER["monitors"]}
    watched[inc["class"]] = "promise_share_warranty (step 6)"
    classes = list(dict.fromkeys(i["class"] for i in incidents))
    show.table([[c, sum(i["class"] == c for i in incidents), watched.get(c, "NONE")] for c in classes],
               headers=["incident class", "incidents", "monitor"])
    gaps = [c for c in classes if c not in watched]
    show.say(f"""
        Once someone knows, mitigation takes about two hours whoever found it.
        The loop is slow at detection: under an hour with an alert, days
        without one. And the incidents that left a case and a monitor behind
        did not come back, while most of the others did. Nine incidents are few,
        so read this as a pattern to watch, not as proof. Open gap after this
        lesson: {', '.join(gaps) or 'none'} (lesson 11.3 builds that telemetry).
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Action items: owned, dated, testable, verified")
    # A postmortem ends in action items (lesson 12.4). The loop is closed by
    # the ones that get DONE and CHECKED. Each item is tested for an owner, a
    # date, wording that names a change (not an attitude), a "done when" test,
    # and, once done, whether anyone ran that test.
    items = [dict(item, incident=i["id"]) for i in incidents for item in i["actions"]]
    table = [[item["id"], item["incident"], shorten(item["text"], 52), item["owner"] or "-", item["status"],
              ", ".join(item_problems(item, today))]
             for item in items if item_problems(item, today)]
    show.table(table, headers=["item", "from", "text", "owner", "status", f"problems on day {today}"])
    done = [item for item in items if item["status"] == "done"]
    verified = [item for item in done if item["verified"]]
    open_items = [item for item in items if item["status"] == "open"]
    stale = [item for item in open_items if item["due"] is None or item["due"] < today]
    show.value("done", f"{len(done)} of {len(items)}; done and verified: {len(verified)}")
    show.value("open with no date or overdue", f"{len(stale)} of {len(open_items)} open items")
    for repeat in repeats:
        left = [item for item in items if item["incident"] == repeat["repeat_of"]
                and item["status"] == "open"]
        show.value(f"{repeat['id']} repeats {repeat['repeat_of']}",
                   "; ".join(f"{item['id']} was open ({', '.join(item_problems(item, today))})"
                             for item in left) or "no open item")
    show.say("""
        Every repeat incident had an open item from the first one, and each of
        those items had no owner, no test or a date long past. "Be more
        careful" cannot be done, so it cannot be closed. Review open items on
        a fixed day each month, and count an item as done only when its "done
        when" test has been run.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. A suite that does not grow without bound")
    # Every incident now adds a family. Adding is free on the day and costs
    # on every later run: minutes before a merge, money, and chances for a
    # case to fail for no reason and block a good change. A regression suite
    # is meant to pass at nearly 100%, so each flaky block teaches the team to
    # re-run until green, and then the gate is worth nothing. Three rules:
    #   * TWO TIERS. Gate cases run on every change and can block it. Archive
    #     cases run nightly; a failure opens a ticket. Nothing is deleted, a
    #     case only changes tier.
    #   * A SIGNATURE picks the gate cases: a case's row of pass/fail results
    #     across the known versions. Cases with the same signature caught the
    #     same known faults, so the gate keeps the original and, per
    #     signature, GATE_PER_SIGNATURE cases, the least alike in wording.
    #   * A BUDGET PER CLASS. An incident class holds at most CLASS_BUDGET gate
    #     cases however often it recurs: a repeat incident competes for the
    #     slots, and the case that gives way is one whose signature another gate
    #     case of the class covers, even if it was an original. The gate is
    #     bounded by classes x budget, not by the number of incidents.
    signature = {c["id"]: "".join("P" if passed[c["id"]][v] else "F" for v in order) for c in admitted}
    gate, archive = pick_gate(admitted, signature, GATE_PER_SIGNATURE)
    archive += [c for c in family if c not in admitted]          # drafted cases start in the archive
    show.table([[c["id"], c["kind"], signature.get(c["id"], "(live only)"),
                 "gate" if c in gate else "archive"] for c in family],
               headers=["case", "kind", f"signature {'/'.join(order)}", "tier"])
    show.value("gate cases of this class", f"{1 + len(gate)} of a budget of {CLASS_BUDGET} (L1 from "
               f"{first['id']} + {len(gate)} new)" + (", OVER BUDGET" if 1 + len(gate) > CLASS_BUDGET else ""))
    per_quarter = len(incidents) / (today / 90)          # the second quarter is not over yet
    n_classes = len(classes)
    plans = [("today", "without incident cases", GATE_TODAY)]
    for quarters in (4, 8):
        added = per_quarter * quarters
        plans.append((f"in {quarters} quarters", "keep everything", GATE_TODAY + added * len(family)))
        plans.append((f"in {quarters} quarters", "tiers + budget",
                      GATE_TODAY + min(added * len(gate), n_classes * CLASS_BUDGET)))
    table = []
    for when, policy, size in plans:
        g = gate_numbers(size)
        table.append([when, policy, g["cases"], f"{g['minutes']:.1f} min", f"${g['usd']:.2f}",
                      f"{100 * g['false_block']:.0f}%"])
    show.table(table, headers=["when", "policy", "gate cases", "time per run", "cost per run",
                               "runs blocked by a flaky case"])
    worst = gate_numbers(plans[-2][2])["false_block"]
    show.note(f"Planning figures, not measurements: {GATE_TODAY} gate cases that came from no incident, "
              f"{per_quarter:.1f} incidents a quarter (the register), {REPS} reps, {FLAKE_RATE:.2%} flaky "
              f"attempts, one failed attempt blocks the run, still {n_classes} classes, {MODEL} list "
              "price, thinking tokens not included.")
    show.say(f"""
        The money is small either way. The time and the false blocks are what
        grow: with everything in the gate, in two years {100 * worst:.0f}% of all
        gate runs would be stopped by chance alone. A new case goes to the
        archive when the gate already holds one with the same signature. When
        a class is over its budget, a gate case whose signature another one of
        the class covers moves there too, and keeps running every night.
        Lesson 13.1 covers the other half of suite health: cases that have
        gone stale or saturated.
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. Where this lives in Claude's products")
    # The pieces above map onto documented features (see SOURCES).
    show.table([
        ["a case replays one exact request", "store the model id with the prompt version. A model id is a pinned"],
        ["", "snapshot; from the 4.6 generation on the dateless id IS the snapshot"],
        ["why a monitor is still needed", "weights are fixed per id, but the serving infrastructure around a"],
        ["", "model can change, and so can your own data and tools"],
        ["from a flagged reply to a case", "request-id response header (_request_id in the Python and"],
        ["", "TypeScript SDKs): log it with the request body, and replay from your log"],
        ["archive tier, nightly", "Message Batches: a unique custom_id per request, half price, most"],
        ["", "batches done within 1 hour, expiry at 24 hours, results in any order"],
        ["a plugin or skill as the system", "claude plugin eval: cases under evals/, 3 runs per case by default"],
        ["", "plus 3 without the plugin (--ablation none skips those); --threshold"],
        ["", "(default 1.0) decides the exit code, --tag filters the cases by tag"],
        ["past bugs as a review test set", "/eval-builder (public beta): recall on pull requests that introduced"],
        ["", "a bug, noise on healthy ones; add each newly fixed bug's pull request"],
        ["monitor signals in Claude Code", "OpenTelemetry events claude_code.api_error, .api_refusal,"],
        ["", ".tool_result (success) and .assistant_response; prompt.id links them"],
    ], headers=["piece of the loop", "where it is in the product"])
    # The archive tier as a Message Batch, shown and not sent. A custom_id is
    # 1 to 64 letters, digits, hyphens or underscores. Results come back in any
    # order, so the id carries what finds the case again: incident, case, version
    # and repetition. The options are the desk's own (DESK_OPTIONS), as in step 4.
    def batch_for(separator):
        return {"requests": [
            {"custom_id": separator.join((FAMILY["incident"], case["id"], "v13", f"rep{rep}")),
             "params": claude_request([{"role": "user", "content": case["message"]}],
                                      system=VERSIONS["v13"]["prompt"], model=MODEL, **DESK_OPTIONS)}
            for case in archive for rep in range(1, REPS + 1)]}
    for separator in (":", "_"):
        ids = [request["custom_id"] for request in batch_for(separator)["requests"]]
        valid = sum(bool(CUSTOM_ID.fullmatch(i)) for i in ids)
        show.value(f"ids like {ids[0]}", f"{valid} of {len(ids)} match the documented pattern")
    preview = json.loads(json.dumps(batch_for("_")["requests"][0]))
    preview["params"]["system"] = preview["params"]["system"][:60] + "..."
    show.data(preview, "First request of the nightly archive batch (shown, not sent)")
    one = pricing.cost_usd(MODEL, input_tokens=TOKENS_IN, output_tokens=TOKENS_OUT)
    half = pricing.cost_usd(MODEL, input_tokens=TOKENS_IN, output_tokens=TOKENS_OUT, batch=True)
    show.value("archive, per attempt", f"${one:.4f} as a normal request, ${half:.4f} in a batch "
               f"({MODEL}, visible reply only)")
    # Three documented details that shape the design:
    #   * a batch result is "succeeded", "errored", "canceled" or "expired".
    #     Only "succeeded" carries a message, and its stop_reason still has to
    #     be checked as in step 4 before it is graded. The others are never
    #     counted as a failed case: run them again, except an "errored" result
    #     of type invalid_request_error, whose request has to be fixed first;
    #   * batch results can be downloaded for 29 days: store grades, not links;
    #   * Claude Code sends its events when CLAUDE_CODE_ENABLE_TELEMETRY=1 and
    #     OTEL_LOGS_EXPORTER are set. Refusals and errors can be counted
    #     without any reply text; a content detector cannot work without it.
    show.note("A content detector needs the reply text. Claude Code redacts it in assistant_response "
              "events by default; OTEL_LOG_ASSISTANT_RESPONSES=1 includes it (if that variable is "
              "unset, OTEL_LOG_USER_PROMPTS decides). Settle what you may record (lesson 11.2) first.")

    # ----------------------------------------------------------------- 11 --
    show.step("11. The closing record, and what to measure in your own system")
    # "Closed" becomes a record that can be checked: the cases and where they
    # run, the monitor and its replay, and what is still open.
    record = {
        "incident": inc["id"], "class": inc["class"], "repeat_of": inc["repeat_of"],
        "cases": {"gate": [c["id"] for c in gate], "archive": [c["id"] for c in archive],
                  "admission": "pass on v11; reproducing cases fail on v12",
                  "rejected": [c["id"] for c in FAMILY["candidates"]]},
        "fix": {"version": "v13", "family_passed": all(passed[c["id"]]["v13"] for c in admitted)},
        "monitor": {"rule": chosen, "signal": "promise without a condition, per reply",
                    "replay": {"history_days": LOG_MODEL["days"], "fired_after_h": outcome["delay_h"],
                               "false_alert_days": outcome["false_days"],
                               "smallest_strength_always_seen": smallest, "logs_per_strength": len(seeds)}},
        "open": {"action_items": [item["id"] for item in open_items if item["incident"] == inc["id"]],
                 "classes_without_monitor": gaps},
    }
    (OUTPUT / "closure_INC-014.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    show.value("written", (OUTPUT / "closure_INC-014.json").relative_to(ROOT).as_posix())
    show.table([
        ["median time to detect", hours(median(detect)), "by who found it; the alert column should grow"],
        ["found by a customer", f"{sum(i['detected_by'] == 'customer' for i in incidents)} of {len(incidents)}",
         "the number a monitor exists to lower"],
        ["time to a regression case", f"{len(with_case)} of {len(incidents)} have one",
         "days, not quarters; none is a finding"],
        ["repeat-incident rate", f"{len(repeats)} of {len(incidents)}", "by class; a repeat means the loop leaked"],
        ["classes without a monitor", ", ".join(gaps) or "none", "where the next surprise comes from"],
        ["alert delay, false alert days", f"{outcome['delay_h']} h, {outcome['per_30d']:.1f} per 30 days",
         "from a replay over history, per rule"],
        ["smallest incident always seen", f"{smallest:g}x of INC-014" if smallest else "none tried",
         "replay several strengths, several logs each"],
        ["action items done AND verified", f"{len(verified)} of {len(items)}", "review monthly"],
        ["gate size, minutes, false blocks", f"{gate_numbers(GATE_TODAY)['cases']} cases, "
         f"{gate_numbers(GATE_TODAY)['minutes']:.1f} min", "add at most a budget per incident class"],
    ], headers=["measure", "in this simulated workshop", "how to read it"])

    show.takeaways([
        "An incident is finished when it cannot return unseen: a case family guards the "
        "next release, a monitor guards the days after it.",
        "Build a family, not a case: the original, paraphrases, siblings of the same rule, "
        "and near misses that must still pass. One case cannot tell a real fix from a "
        "narrow or a blunt one.",
        "Admit a case only if it passes on the last good version; a reproducing case must "
        "also fail on the broken one. Model-drafted cases are candidates until then.",
        "Reuse the grader's detector as the monitor's signal and replay candidate rules "
        "over history: false alert days, time to fire, smallest incident always seen. What you "
        "count and divide by matters more than the threshold.",
        "Measure the loop: median time to detect by who found it, time to a regression "
        "case, repeat-incident rate, action items done and verified.",
        "Bound the gate with tiers and a budget per incident class. Cases move to a "
        "nightly archive; they are not deleted.",
    ])

    # TRY THIS
    # --------
    # 1. In data/05_case_family.json delete the two guard cases (G1 and G2) and
    #    run again. Which candidate fix can step 3 no longer tell from the real
    #    one, and what would customers have noticed after it shipped? (Read the
    #    verdict column: the paragraph below the table is fixed text.)
    # 2. In data/05_desk_log_model.json change the last alert rule's "share" from
    #    0.20 to 0.08. Read step 6: what happens to the delay at each
    #    strength, and to the smallest size that is always seen?
    # 3. In data/05_desk_log_model.json raise "approved_in_fitting" from 0.30 to
    #    0.60 (more approved promises). Which rules get noisier and which do not?
    # 4. Set GATE_PER_SIGNATURE to 2 and FLAKE_RATE to 0.002. Read the tiers and
    #    the last column of step 9, then decide what you would change first.


if __name__ == "__main__":
    run_lesson(main)
