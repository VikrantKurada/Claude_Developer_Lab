"""
Lesson 12.4: The postmortem - a timeline, causes at several levels, and the cause that is not in your code

WHAT YOU WILL LEARN
-------------------
* How to build ONE timeline from five records that were never meant to be
  read together (deploy log, changes outside the repository, alerts, tickets,
  the incident log), and how to find the change points in a request log.
* How to tell a trigger from a root cause from a contributing factor with a
  replay in which each change is switched off in turn, and why "we tested each
  change by itself" can clear every real cause.
* The five kinds of cause that no code diff shows: a model alias that moved,
  a default that changed, a platform-side change, an edit to a data source and
  a quota change. For each one: the evidence that proves or clears it.
* Why detection took as long as it did, measured in hours and in wrong
  quotes, signal by signal.
* Blameless wording, and action items that are specific, owned and testable.
  Both are checked by code here, and a model drafts the rewording.
* How to read a published postmortem critically: nine questions.

WHY IT MATTERS
--------------
After an incident a team wants one cause, one person and one fix. A system
built on a model has more moving parts than its repository shows: the runtime
updates itself, a short model name starts to mean a newer model, a default
level shifts with it, someone edits a spreadsheet the agent reads, an admin
lowers a limit. None of these appears in `git log`. A review that only reads
the deploy log blames the last deploy, reverts it, and the fault stays. The
written review is also the one document other teams will read: if it names a
person and says "be more careful", the same incident returns under another
name.

HOW TO RUN
----------
    python run.py 12.4                    simulators and checks; your local model rewords step 7
    python run.py 12.4 --offline          everything scripted, the same output every run
    python run.py 12.4 --provider claude  step 7 makes one small Claude call

The request log is SIMULATED (a seeded generator stands in for sixteen days of
production) and every record in data/04_* was written for this lesson. No
figure here is a measurement of any model. The lesson writes the simulated
log and the finished review to .lab_output/lesson_12_4/.

WORDS USED
----------
postmortem           the written review of an incident: what happened, why, what changes.
timeline             every relevant event from every record, in one list ordered by time.
change point         the first day a measured value leaves the range it had before.
trigger              the event after which harm began. It says WHEN, not WHY.
root cause           a condition without which most of the harm would not have happened.
contributing factor  something that made the harm bigger or longer, but not most of it.
latent condition     a root cause that is already in place and waits for a trigger.
counterfactual       "what if this one change had not happened?", answered by a replay.
replay               running recorded requests again under a chosen configuration.
alias                a short model name that can start to mean a newer model.
default              the value a setting takes when you do not send one.
blameless            written about what the system allowed, not about who did it.
change register      one list of every change to production, whoever made it.
action item          one follow-up with an owner, a date and a test that shows it is done.
"""

import json
import random
import re
import statistics
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, claude_request, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (read on 2026-12-14; product facts change, so read them again)
#   https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
#       (pinned IDs, aliases of earlier models, "model weights versus serving infrastructure")
#   https://platform.claude.com/docs/en/about-claude/model-deprecations   (retirement, notice)
#   https://platform.claude.com/docs/en/build-with-claude/effort   (default level per model)
#   https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-opus-5-5
#       (starting effort level, room for thinking in max_tokens)
#   https://platform.claude.com/docs/en/api/versioning   (what may change inside one API version)
#   https://platform.claude.com/docs/en/api/rate-limits   (rate and spend limits, response headers)
#   https://platform.claude.com/docs/en/api/errors  and  .../api/overview   (error types, request-id)
#   https://code.claude.com/docs/en/model-config   (aliases, version history, effort resolution)
#   https://code.claude.com/docs/en/setup   (auto-updates, release channel, fixed version)
#   https://code.claude.com/docs/en/settings-reference   (model, effortLevel, minimumVersion)
#   https://code.claude.com/docs/en/headless  and  .../agent-sdk/typescript   (result and init messages)
#   https://code.claude.com/docs/en/monitoring-usage   (api_request and api_error events)
#   https://code.claude.com/docs/en/errors   (status.claude.com)  and  .../changelog
#   https://www.anthropic.com/engineering/april-23-postmortem
#   https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_12_4"     # files this lesson writes at run time


def load_jsonl(name):
    lines = (DATA / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


MATERIAL = json.loads((DATA / "04_review_material.json").read_text(encoding="utf-8"))
STAFF = MATERIAL["staff_names"]

# --------------------------------------------------------------------------- #
# The simulated quote worker
# --------------------------------------------------------------------------- #
# THE SYSTEM. A customer fills in the repair form; a quote worker (one headless
# Claude Code run per request, lesson 6.4) reads the parts catalogue and writes
# a quote. For each part it may call a second tool, lookup_fitment, to
# cross-check that the part fits the bike. When a run ends in a rate-limit
# error, the queue falls back to a "quick quote": one request, no tools.
#
# WHAT IS MADE UP. Every number below. The simulator encodes ONE assumption
# about behaviour: at the lower effort level this agent makes the optional
# cross-check less often. Anthropic's documentation describes that direction
# in general terms (at a higher level Claude verified more of its work in
# Anthropic's tests); it gives no such numbers, and it also reports that on
# Anthropic's own evaluations Opus 5.5 at medium matched or exceeded Opus 5 at high.
# Neither statement tells you what YOUR prompt does. That is what a replay on
# your own recorded requests is for. The model NAME has no effect of its own
# in this simulator; only the effort level does.
SEED = 1287
FIRST_DAY, DAYS, PER_DAY = datetime(2026, 11, 2), 16, 150
OPENS, CLOSES = 8 * 60, 20 * 60                 # quotes are requested 08:00-20:00 UTC
PEAK = (11 * 60, 14 * 60 + 30)                  # the busy hours, where a lowered limit bites
AFFECTED_SHARE = 0.25     # share of parts whose compatibility the bad import blanked
QUOTA_HIT = 0.50          # peak-hour runs that end in a rate-limit error under the low limit
BASE_ERROR = 0.02         # wrong part for reasons unrelated to this incident
WRONG_IF_UNCHECKED = 0.70                       # blank field, no cross-check -> wrong part
LOOKUP = {"high": {"blank": 0.95, "filled": 0.60},      # chance of the cross-check,
          "medium": {"blank": 0.45, "filled": 0.15}}    # by effort and catalogue field
TOKENS = {"high": 1700, "medium": 1050}         # typical output tokens of an agent run
INITIAL = {"configured_model": "opus", "served_model": "claude-opus-5", "effort": "high",
           "cli": "2.1.274", "r212": False, "catalogue_blank": False, "quota_cut": False}
# claude-opus-5 is a documented model ID; lab/pricing.py lists current models
# only, so this lesson never prices it. The newer ID must be in the table.
assert "claude-opus-5-5" in pricing.MODELS, "model ids no longer match lab/pricing.py"

# The convention this lesson uses to sort causes (step 4). The cut-offs are a
# team decision, like an alert threshold: write them down before the replay.
ROOT_SHARE = 0.50           # switching it off removes at least half of the harm
CONTRIBUTING_SHARE = 0.05   # ... at least 5%: contributing factor; less: cleared


def when(text):
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")


def stamp(ts):
    return ts.strftime("%m-%d %H:%M")


def span(delta):
    """timedelta -> '4 d 0 h 50 min'."""
    minutes = int(delta.total_seconds() // 60)
    return f"{minutes // 1440} d {minutes % 1440 // 60} h {minutes % 60} min"


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def clip(text, width):
    return text if len(text) <= width else text[:width - 3] + "..."


def points_text(change):
    """A change of a rate in percentage points: 0.069 -> '+6.9', and no '-0.0'."""
    return "0.0" if abs(change) < 0.0005 else f"{100 * change:+.1f}"


def recorded_requests():
    """Sixteen days of quote requests. Each one carries its own random draws
    (`u`), so that running it again under another configuration changes ONLY
    what the configuration changes. That is what makes a replay a fair test."""
    rng = random.Random(SEED)
    requests = []
    for day in range(DAYS):
        for minute in sorted(rng.randrange(OPENS, CLOSES) for _ in range(PER_DAY)):
            requests.append({"id": f"q-{len(requests) + 1:04d}",
                             "ts": FIRST_DAY + timedelta(days=day, minutes=minute),
                             "affected_part": rng.random() < AFFECTED_SHARE,
                             "peak": PEAK[0] <= minute < PEAK[1],
                             "u": [rng.random() for _ in range(5)]})
    return requests


def run_quote(request, cfg):
    """One quote under one configuration. A pure function: same input, same output."""
    u = request["u"]
    blank = cfg["catalogue_blank"] and request["affected_part"]
    limited = cfg["quota_cut"] and request["peak"] and u[0] < QUOTA_HIT
    if limited:                                   # quick-quote path: no tools at all
        lookup, tokens = False, 250 + int(200 * u[4])
    else:
        lookup = u[1] < LOOKUP[cfg["effort"]]["blank" if blank else "filled"]
        tokens = TOKENS[cfg["effort"]] + int(600 * u[4]) + (300 if lookup else 0)
    wrong = u[2] < BASE_ERROR or (blank and not lookup and u[3] < WRONG_IF_UNCHECKED)
    # cfg["r212"] (the e-mail template release) is read nowhere: it changes how
    # a quote looks, not which part is in it. The replay has to FIND that out.
    return {"path": "quick" if limited else "agent", "rate_limited": limited, "lookup": lookup,
            "blank": blank, "output_tokens": tokens, "wrong": wrong}


def production_log(requests, changes):
    """Run every request under the configuration that was live at its time.
    `changes` are the records that carry a `sets` field. A real record has no
    such field; it is how this simulator knows what each change did."""
    rows, state, nxt = [], dict(INITIAL), 0
    for request in requests:
        while nxt < len(changes) and changes[nxt]["ts"] <= request["ts"]:
            state.update(changes[nxt]["sets"])
            nxt += 1
        rows.append({"id": request["id"], "ts": request["ts"], **run_quote(request, state),
                     **{key: state[key] for key in ("configured_model", "served_model", "effort", "cli")}})
    return rows


def share(rows, key):
    return sum(1 for row in rows if row[key]) / len(rows) if rows else 0.0


def between(rows, start, end):
    return [row for row in rows if start <= row["ts"] < end]


def replay(requests, cfg):
    """Wrong-part rate when ALL recorded requests run under one configuration."""
    return sum(run_quote(request, cfg)["wrong"] for request in requests) / len(requests)


# --------------------------------------------------------------------------- #
# Checks on wording, action items and configuration (steps 7 to 10)
# --------------------------------------------------------------------------- #

JUDGEMENTS = ["should have", "failed to", "forgot", "careless", "neglect", "did not bother",
              "human error", "at fault", "sloppy", "lazy"]
VAGUE = ["more careful", "double-check", "improve", "remember to", "pay attention", "be aware",
         "in future", "try to"]
NOBODY = {"", "everyone", "all", "the team", "team", "staff", "tbd"}
# A blameless sentence still has to say something. It must name a part of the
# system that allowed the event: a tool, a check, a process, a record.
SYSTEM_WORDS = ["importer", "check", "test", "alert", "alias", "setting", "process", "register",
                "group", "column", "log", "format", "review", "pipeline", "release"]
# The model aliases Claude Code accepts, from its model configuration page.
ALIASES = {"default", "best", "fable", "sonnet", "opus", "haiku", "sonnet[1m]", "opus[1m]", "opusplan"}


def blame_findings(text):
    """What makes a sentence blameful: a person's name, or a judgement of a person."""
    found = [f"name '{name}'" for name in STAFF if re.search(rf"\b{re.escape(name)}\b", text)]
    return found + [f"judgement '{phrase}'" for phrase in JUDGEMENTS if phrase in text.lower()]


def item_problems(item, causes):
    """Why an action item cannot be closed. An empty list means: specific, owned, testable."""
    problems = ["vague" for phrase in VAGUE if phrase in item["text"].lower()][:1]
    if item.get("owner", "").strip().lower() in NOBODY:
        problems.append("no owner")
    try:
        datetime.strptime(item.get("due", ""), "%Y-%m-%d")
    except ValueError:
        problems.append("no date")
    if not item.get("test", "").strip():
        problems.append("no test")
    if item.get("addresses") not in causes:
        problems.append("no cause")
    return problems


def config_findings(cfg):
    """Names in a worker's configuration that can change what runs without a commit."""
    found, settings, test = [], cfg["settings"], cfg["eval"]
    model = settings.get("model")
    if model is None or model in ALIASES:
        found.append(f"model is {'unset' if model is None else repr(model)}: an alias can move to a newer model")
    if "effortLevel" not in settings:
        found.append("no effortLevel: the default of whichever model is served applies")
    if not re.fullmatch(r"\d+\.\d+\.\d+", cfg["image"]["claude_code_install"]):
        found.append(f"image installs '{cfg['image']['claude_code_install']}': every rebuild can change the runtime")
    env = settings.get("env", {})
    if "1" not in (env.get("DISABLE_AUTOUPDATER"), env.get("DISABLE_UPDATES")):
        found.append("updates are not disabled: a native install can update itself between rebuilds")
    if (test["model"], test["effort"]) != (model, settings.get("effortLevel")):
        found.append("the eval does not run the production model and effort")
    if test["catalogue"] == "fixture":
        found.append("the eval reads a fixture catalogue; production reads the live one")
    if "modelUsage" not in cfg["fields_charted_per_run"]:
        found.append("the served model sits in each run's saved JSON, but nothing reads it")
    return found


READING_QUESTIONS = [
    "impact as a count with its denominator", "a timeline with times", "trigger named apart from causes",
    "contributing factors listed", "detection delay given as a duration", "what was ruled out, and how",
    "what is still unknown", "every action owned, dated, testable", "blameless wording",
]


def read_critically(text, items, causes):
    """Nine yes/no answers about a postmortem. Code can only see whether a thing
    is PRESENT; whether it is true and well argued still takes a reader."""
    low = text.lower()
    return [
        bool(re.search(r"\b\d[\d,]* of \d[\d,]*\b", text)),
        len(re.findall(r"\b\d\d-\d\d \d\d:\d\d\b", text)) >= 5,
        "trigger" in low and "root cause" in low,
        "contributing" in low,
        bool(re.search(r"declared[^\n]*\b\d+ (d|h)\b", low)),
        "ruled out" in low,
        "do not know" in low or "not measured" in low,
        bool(items) and all(not item_problems(item, causes) for item in items),
        not blame_findings(text),
    ]


def parse_rewrites(text, wanted):
    """{sentence number: rewritten text} from the model's reply; {} if unusable."""
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return {}
    rows = data.get("rewrites") if isinstance(data, dict) else None
    out = {}
    for row in rows if isinstance(rows, list) else []:
        number = row.get("n") if isinstance(row, dict) else None
        if isinstance(number, str) and number.isdigit():      # "2" is close enough to 2
            number = int(number)
        if number in wanted and isinstance(row.get("text"), str) and row["text"].strip():
            out[number] = " ".join(row["text"].split())
    return out


def main() -> None:
    show.title("Lesson 12.4: The postmortem")
    deploys, outside = load_jsonl("04_deploys.jsonl"), load_jsonl("04_outside_changes.jsonl")
    alerts, tickets, incident = (load_jsonl(f"04_{name}.jsonl") for name in ("alerts", "tickets", "incident_log"))
    for record in deploys + outside + alerts + tickets + incident:
        record["ts"] = when(record["ts"])
    changes = sorted((r for r in deploys + outside + incident if "sets" in r), key=lambda r: r["ts"])
    requests = recorded_requests()
    log = production_log(requests, changes)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "request_log.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, default=str) + "\n" for row in log)
    action = {row["action"]: row["ts"] for row in incident}
    declared, reverted = action["declared"], action["mitigation 1"]

    # ------------------------------------------------------------------ 1 --
    show.step("1. The first draft blames the last deploy. The log disagrees")
    # The repair-quote worker of Spoke & Sprocket has been naming parts that do
    # not fit the customer's bike. The incident is over (running one is lesson
    # 12.3). This is the first written review, drafted the same evening by a tired
    # team. It has the three habits of a naive postmortem: ONE cause (the last
    # deploy), ONE person, and actions nobody can close.
    draft = (DATA / "04_first_draft.md").read_text(encoding="utf-8")
    for line in draft.splitlines():
        if line.startswith(("Cause:", "Priya", "Detection:", "- ")):
            show.note(line)
    # A claim about a cause is a prediction: undo the cause and the harm stops.
    # The team DID undo it (the revert of r212), so the prediction can be
    # checked against the log. `wrong` comes from a fitment audit run after the
    # incident: every sent quote re-checked against the fitment table by code.
    before = between(log, reverted - timedelta(hours=24), reverted)
    after = between(log, reverted, reverted + timedelta(hours=24))
    show.table([
        ["24 h before the revert", len(before), sum(r["wrong"] for r in before), pct(share(before, "wrong"))],
        ["24 h after the revert", len(after), sum(r["wrong"] for r in after), pct(share(after, "wrong"))],
    ], headers=["window", "quotes", "wrong part", "rate"])
    in_window = [d for d in deploys if FIRST_DAY <= d["ts"] < declared]
    show.say(f"""
        The revert did not bring the rate down (simulated log; the two windows
        differ by no more than chance). The draft named r212 because the deploy
        log was the only record anyone opened. It holds {len(in_window)} releases between
        {stamp(FIRST_DAY)} and the declaration, and only r212 touched quotes (r211
        changed the booking page). The rest of this lesson rebuilds the review
        from evidence.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. One timeline from five records")
    # Each record has its own owner, its own clock and its own idea of what an
    # "event" is. Three rules make them mergeable:
    #   1. ONE CLOCK. Convert everything to UTC before sorting. A build log in
    #      local time moves a change to the wrong side of a symptom.
    #   2. KEEP THE SOURCE on every row. "Who says so?" is the first question a
    #      reviewer asks, and some sources are records while others are memories.
    #   3. EFFECT TIME, NOT EDIT TIME. The catalogue was edited at 09:15 and
    #      imported at 09:30. Customers were affected from the import.
    rows = ([(d["ts"], "deploy log", f"{d['release']}: {d['what']}") for d in deploys]
            + [(o["ts"], o["source"], o["what"]) for o in outside]
            + [(a["ts"], a["source"], a["what"]) for a in alerts]
            + [(t["ts"], "service desk", f"{t['id']}: {t['what']}") for t in tickets]
            + [(i["ts"], "incident log", f"{i['action']}: {i['what']}") for i in incident])
    rows.sort(key=lambda row: row[0])
    show.table([[stamp(ts), source, clip(what, 60)] for ts, source, what in rows if ts >= FIRST_DAY],
               headers=["UTC", "record", "event"])
    candidates = [c for c in changes if c.get("candidate") and c["ts"] < declared]
    in_deploy_log = [c for c in candidates if "release" in c]
    show.say(f"""
        {len(candidates)} changes that could affect quotes reached production before the
        incident was declared. The deploy log holds {len(in_deploy_log)} of them (the booking
        release r211 is not counted: it has no path to a quote). The other
        {len(candidates) - len(in_deploy_log)} were made by a build job, by purchasing and by
        an account admin, and each sits in a record the software team does not
        read. That ratio, {len(in_deploy_log)} of {len(candidates)}, is the first
        number of this review.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. What the request log says: one row per day, then the change points")
    # A timeline says what CHANGED. The request log says what the system DID.
    # Laying one over the other is the whole method. The worker kept the
    # stream-json messages of every run and exported Claude Code's telemetry
    # events, so these values could be extracted afterwards. Nobody had charted them:
    #   served model            which model answered (`modelUsage` in the result message)
    #   effort                  the level applied (`effort` of the api_request telemetry
    #                           event; the messages a run prints do not carry it)
    #   lookups                 share of quotes with a fitment cross-check (a tool call)
    #   blank                   share of quotes whose part had no compatibility data
    #   limited                 share that hit a rate-limit error and took the quick path
    days = []
    for day in range(DAYS):
        start = FIRST_DAY + timedelta(days=day)
        todays = between(log, start, start + timedelta(days=1))
        models = list(dict.fromkeys(r["served_model"].removeprefix("claude-") for r in todays))
        efforts = list(dict.fromkeys(r["effort"] for r in todays))
        days.append({"start": start, "rows": todays, "model": " > ".join(models), "effort": " > ".join(efforts),
                     **{key: share(todays, key) for key in ("wrong", "lookup", "blank", "rate_limited")},
                     "tokens": statistics.median(r["output_tokens"] for r in todays)})
    show.table([[d["start"].strftime("%m-%d"), len(d["rows"]), pct(d["wrong"]), d["model"], d["effort"],
                 pct(d["lookup"], 0), pct(d["blank"], 0), pct(d["rate_limited"], 0), f"{d['tokens']:.0f}"]
                for d in days],
               headers=["day", "quotes", "wrong", "served model", "effort", "lookups", "blank",
                        "limited", "out tok"])
    # CHANGE POINT: the first day a value leaves the band it kept on the first
    # three days. For a rate the band is 3 standard deviations of a share
    # measured on one day's quotes (sqrt(p(1-p)/n)), with a floor of 2 points so
    # that a single odd quote on a quiet metric is not a "change".
    calm = [r for d in days[:3] for r in d["rows"]]

    def change_point(key):
        base = share(calm, key)
        band = max(3 * (base * (1 - base) / PER_DAY) ** 0.5, 0.02)
        return next((d for d in days[3:] if abs(d[key] - base) > band), None), base

    def changes_on(day):
        hits = [c for c in changes if day and day["start"] <= c["ts"] < day["start"] + timedelta(days=1)]
        return "; ".join(c.get("label", c.get("release", c.get("action", "?"))) for c in hits) or "NONE"

    points, table = {}, []
    for name, key in [("wrong-part rate", "wrong"), ("fitment lookups", "lookup"),
                      ("blank compatibility", "blank"), ("rate-limited runs", "rate_limited")]:
        day, base = change_point(key)
        points[key] = day
        table.append([name, pct(base), day["start"].strftime("%m-%d") if day else "never",
                      pct(day[key]) if day else "", changes_on(day)])
    moved = next((d for d in days if d["model"] != days[0]["model"]), None)
    points["model"] = moved
    table.append(["served model", days[0]["model"], moved["start"].strftime("%m-%d") if moved else "never",
                  moved["model"] if moved else "", changes_on(moved)])
    show.table(table, headers=["signal", "first 3 days", "leaves band", "that day", "change landing that day"])
    quiet = [c["label"] for c in changes if c.get("candidate")
             and not any(d and d["start"] <= c["ts"] < d["start"] + timedelta(days=1) for d in points.values())]
    if moved and points["wrong"]:
        gap = abs((points["wrong"]["start"] - moved["start"]).days)
        lesson = ("A change can sit in production for days with no visible harm, so \"what changed just "
                  "before the symptom?\" finds the trigger at best, and never a cause that was already "
                  "waiting." if gap else
                  "Here the two moved together, so the change that landed just before the symptom is a "
                  "fair first suspect. The replay in step 4 still has to confirm it, and to find any "
                  "cause that was already waiting.")
        show.say(f"""
            Read the last column against the draft. Changes with no signal moving
            on their day: {', '.join(quiet) or 'none'}. The served model moved on
            {moved['start']:%m-%d} and the wrong-part rate on {points['wrong']['start']:%m-%d},
            {gap} days apart. {lesson}
        """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Trigger, root causes, contributing factors: switch each change off in turn")
    # The timeline gives SUSPECTS. A replay gives the verdict. Take the recorded
    # requests and run them under configurations that never existed:
    #   ALONE    the calm configuration plus this one change. This is the test
    #            people run first ("apply the change in staging and look").
    #   REMOVED  everything that happened, minus this one change. This answers
    #            the counterfactual "would the harm have happened without it?".
    # In a real system the replay runs the recorded requests against a test
    # deployment with recorded tool results (lesson 12.2). Here run_quote()
    # stands in for it, and the figures are simulated.
    def cfg_with(chosen):
        cfg = dict(INITIAL)
        for change in chosen:
            cfg.update(change["sets"])
        return cfg

    calm_rate = replay(requests, INITIAL)
    full_rate = replay(requests, cfg_with(candidates))
    harm = full_rate - calm_rate
    verdicts, table = {}, []
    for change in candidates:
        alone = replay(requests, cfg_with([change])) - calm_rate
        removed = full_rate - replay(requests, cfg_with([c for c in candidates if c is not change]))
        part = removed / harm if harm else 0.0
        verdict = ("root cause" if part >= ROOT_SHARE else
                   "contributing factor" if part >= CONTRIBUTING_SHARE else "cleared")
        verdicts[change["candidate"]] = {"verdict": verdict, "share": part, "alone": alone, "change": change}
        table.append([change["label"], stamp(change["ts"]), points_text(alone), points_text(-removed),
                      pct(part, 0), verdict])
    show.value("calm configuration", f"{pct(calm_rate)} wrong part over {len(requests)} recorded requests")
    show.value("all changes together", f"{pct(full_rate)}  (harm: {100 * harm:+.1f} points)")
    show.table(table, headers=["change", "landed", "alone", "removed", "share", "verdict"])
    show.note("alone / removed: change in the wrong-part rate, in percentage points. share: the part "
              "of the harm that disappears when this change is removed (simulated replay).")
    alone_sum = sum(v["alone"] for v in verdicts.values())
    share_sum = sum(v["share"] for v in verdicts.values())
    roots = sorted((v for v in verdicts.values() if v["verdict"] == "root cause"), key=lambda v: v["change"]["ts"])
    trigger = roots[-1]["change"] if roots else None
    show.say(f"""
        Two results that surprise people. First: tested ALONE, the {len(candidates)} changes
        add {100 * alone_sum:.1f} points between them, against {100 * harm:.1f} points of real
        harm. One-at-a-time testing would have cleared nearly all of it,
        because the causes need each other: a blank field does little harm while
        the agent cross-checks, and fewer cross-checks do no harm while no field
        is blank. Second: the shares add up to {pct(share_sum, 0)}, not 100%. When
        causes interact, "how much is due to each" has no single answer, so a
        review reports the counterfactual for each cause and not a pie chart.
    """)
    if trigger and len(roots) > 1:
        show.say(f"""
            TRIGGER: {trigger['label']}, {stamp(trigger['ts'])}. It is simply the last
            root cause to land. LATENT CONDITION: {roots[0]['change']['label']},
            in place for {span(trigger['ts'] - roots[0]['change']['ts'])} before anything went wrong.
            The trigger says when the harm began. It is not more of a cause than
            the condition that was waiting for it, and fixing only the trigger
            leaves the trap set for the next trigger.
        """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. The cause that is not in your code: five kinds, and the evidence for each")
    # None of the three changes that caused the harm was made in the repository.
    # (Controls that let them through, such as the importer, are in it; level 2
    # of the ladders below names them.) That is normal for a system built on a
    # hosted model and on other people's data. Each kind of
    # outside cause leaves a different trace, so each needs its own check. The
    # checks below read only the request log and the outside records.
    first = log[0]

    def first_row(test):
        return next((row for row in log if test(row)), None)

    def same_name(row):               # the settings still carry the name they had on day one
        return row["configured_model"] == first["configured_model"]

    alias_row = first_row(lambda r: same_name(r) and r["served_model"] != first["served_model"])
    effort_row = first_row(lambda r: same_name(r) and r["effort"] != first["effort"])
    blank_row, limit_row = first_row(lambda r: r["blank"]), first_row(lambda r: r["rate_limited"])
    # A platform-side change is what is LEFT when behaviour moved and nothing on
    # your side did. So the check is: is there a change point with no change of
    # ours on that day? A provider notice counts only if it overlaps one.
    unexplained = [key for key, day in points.items() if day and changes_on(day) == "NONE"]
    notices = [o for o in outside if o["kind"] == "platform notice"]
    overlapping = [n for n in notices for day in points.values()
                   if day and day["start"] <= n["ts"] < day["start"] + timedelta(days=1)]

    def seen(row, text):
        return f"{stamp(row['ts'])} {text}" if row else "not found"

    show.table([
        ["alias moved", seen(alias_row, f"settings say '{first['configured_model']}', served "
                                        f"{alias_row['served_model'] if alias_row else ''}"), "image build log"],
        ["default changed", seen(effort_row, f"no effort level set, applied: "
                                             f"{effort_row['effort'] if effort_row else ''}"), "the product's docs"],
        ["data source edit", seen(blank_row, "first part with blank compatibility"), "catalogue audit trail"],
        ["quota change", seen(limit_row, "first run ended by a rate-limit error"), "Console settings"],
        ["platform-side change", f"cleared: {len(unexplained)} unexplained change points, "
                                 f"{len(overlapping)} of {len(notices)} notices fit", "status page"],
    ], headers=["outside cause", "first evidence in our own log", "change recorded in"])
    show.say("""
        "Cleared" is a finding too, and it belongs in the review with its
        evidence. Somebody will say "the model got worse". Here the served model
        ID itself changed, on our side, through a name we chose. Had the ID,
        the runtime version and every setting stayed the same while behaviour
        moved, the provider's side would be the next place to look: its status
        page, and a support request carrying request ids and exact times.
    """)
    # CAUSES AT SEVERAL LEVELS. For each cause ask "why" until the answer is a
    # missing control, then once more until it is a decision somebody could
    # change. Stop there. Level 1 can only be repaired; levels 2 and 3 are where
    # prevention lives. A person never appears: "X edited the file" is level 1
    # with a name attached, and it explains nothing about the next edit.
    for ladder in MATERIAL["cause_ladders"]:
        show.note(f"{ladder['cause'].upper()} ({verdicts.get(ladder['cause'], {}).get('verdict', '?')}) "
                  f"1 WHAT HAPPENED: {ladder['what_happened']} 2 WHY IT GOT THROUGH: "
                  f"{ladder['why_it_got_through']} 3 WHY NO CONTROL: {ladder['why_the_control_was_missing']}")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Why detection took as long as it did")
    # "We should have noticed sooner" is not an analysis. List every signal that
    # existed, when it first existed, and why it reached nobody. Then count the
    # wrong quotes sent after that signal (allowing one hour to act on it) and
    # before the incident was declared. A signal that came before the trigger
    # counts from the trigger. The count is an UPPER LIMIT on what acting on the
    # signal could have saved: it includes the everyday errors and the harm of
    # the other causes. For the real saving, replay with only that cause undone.
    harm_start = trigger["ts"] if trigger else declared
    fixed, pinned = action["fix"], action["mitigation 2"]
    base = share(calm, "wrong")

    def excess(start, end):
        window = between(log, start, end)
        return sum(r["wrong"] for r in window) - base * len(window)

    hour = timedelta(hours=1)          # allow an hour to act on a signal
    model_seen = points["model"]["rows"][0]["ts"] if points["model"] else declared
    signals = [
        ("served model is not the expected one", model_seen, "saved, never compared"),
        ("blank compatibility in served parts", blank_row["ts"] if blank_row else declared, "never counted"),
        ("first wrong-part ticket", tickets[0]["ts"], "answered as a one-off"),
        ("rate-limit alert", next((a["ts"] for a in alerts if a.get("status") == "fired"), declared),
         "channel nobody watches"),
        ("third wrong-part ticket", tickets[2]["ts"] if len(tickets) > 2 else declared, "tickets are not grouped"),
    ]
    show.table([[name, stamp(ts), f"{(declared - ts).total_seconds() / 3600:.0f} h",
                 sum(r["wrong"] for r in between(log, max(ts + hour, harm_start), declared)), why]
                for name, ts, why in signals],
               headers=["signal", "first seen", "lead", "wrong after", "why it reached nobody"])
    show.note(f"lead: hours before the incident was declared. wrong after: wrong quotes sent from "
              f"one hour after the signal (or from the trigger, if that is later) until the declaration. It "
              f"is the most that acting on the signal could have saved, because it includes the everyday errors "
              f"({pct(base)} of quotes on a calm day) and the harm of the other causes (simulated).")
    sent = between(log, harm_start, fixed)
    greens = [a for a in alerts if a.get("status") == "green" and harm_start <= a["ts"] < declared]
    show.value("harm began (trigger)", stamp(harm_start))
    show.value("time to detect", f"{span(declared - harm_start)}  (declared {stamp(declared)})")
    show.value("lost on a wrong suspect", f"{span(action['finding'] - reverted)}  (revert of r212 to the finding)")
    show.value("time to mitigate", f"{span(pinned - declared)}  (declared to the pin of model and effort)")
    show.value("time to repair", f"{span(fixed - declared)}  (declared to the importer fix)")
    show.value("wrong quotes sent", f"{sum(r['wrong'] for r in sent)} of {len(sent)} from trigger to repair, about "
               f"{excess(harm_start, fixed):.0f} above the baseline rate")
    show.say(f"""
        The nightly eval ran {len(greens)} times while customers received wrong parts and
        was green every time. It pins its own model and reads a fixture
        catalogue, so it tested a system that was no longer the one in
        production. A green check is evidence only about the configuration it
        ran. The cheapest signal of all was one saved field, the served model,
        compared with an expected value. It was there
        {(declared - model_seen).total_seconds() / 3600:.0f} hours before the incident was declared.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Blameless wording: the model rewrites, code checks")
    # BLAMELESS does not mean vague or kind. It is a rule about WHERE the
    # explanation stops. "She renamed a column" stops at a person, and the only
    # action that follows is "she will be careful". "The importer accepted an
    # unknown column" stops at a control that can be built. People also report
    # near misses only when a review cannot be used against them.
    # Rewording is a good job for a model, and a bad one to accept unchecked:
    # the rewrite must keep the facts, drop the names and judgements, and name
    # the system condition. Names, judgements and a system word are tested by
    # code after the call; the facts are checked by a person.
    body = draft.split("Actions:")[0]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(body.split())) if blame_findings(s)]
    for number, sentence in enumerate(sentences, 1):
        show.note(f"sentence {number}: {sentence}  [{', '.join(blame_findings(sentence))}]")
    system = ("You edit incident reviews for the software team of a bicycle workshop. Rewrite each "
              "numbered sentence so that it is blameless: no person's name, no judgement of a person. "
              "Say what the system allowed and which check or process was missing, using only the "
              "facts given. One sentence each. Reply with JSON only: "
              '{"rewrites": [{"n": 1, "text": "..."}]}')
    schema = {"type": "object", "additionalProperties": False, "required": ["rewrites"], "properties": {
        "rewrites": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["n", "text"],
            "properties": {"n": {"type": "integer"}, "text": {"type": "string"}}}}}}
    prompt = ("Sentences:\n" + "\n".join(f"{n}. {s}" for n, s in enumerate(sentences, 1))
              + "\n\nFacts:\n" + "\n".join("- " + fact for fact in MATERIAL["facts_for_the_rewrite"]))
    recorded = {row["n"]: row["text"] for row in MATERIAL["recorded_rewrite"]["rewrites"]}
    reply = chat([{"role": "user", "content": prompt}], system=system, output_schema=schema,
                 max_tokens=700, effort="low", offline=json.dumps(MATERIAL["recorded_rewrite"]))
    wanted = set(range(1, len(sentences) + 1))      # a cut-off or refused reply is not parsed at all
    rewrites = parse_rewrites(reply.text, wanted) if reply.stop_reason == "end_turn" else {}
    kept, corrected = 0, []          # `corrected` goes into the finished review (step 10)
    for number in range(1, len(sentences) + 1):
        text = rewrites.get(number, "")
        problems = blame_findings(text) if text else ["no usable rewrite in the reply"]
        if text and not any(word in text.lower() for word in SYSTEM_WORDS):
            problems.append("names no part of the system")
        if problems:
            # Fall back to the rewrite a person wrote earlier, if THAT passes.
            text = recorded.get(number, "")
            if not text or blame_findings(text):
                text = "(no acceptable rewrite; a person has to write this sentence)"
            show.note(f"rewrite {number} rejected ({'; '.join(problems)}); falling back to the recorded one.")
        else:
            kept += 1
        show.note(f"blameless {number}: {text}")
        corrected.append(text)
    show.value("this call", f"{current_provider()} back end, stop_reason={reply.stop_reason}, "
               f"{kept} of {len(sentences)} rewrites passed the checks")
    show.note("The check sees names and judgement words. Whether a rewrite is TRUE is checked by a "
              "person against the timeline: a blameless sentence can still be wrong.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Action items: specific, owned, testable")
    # An action item is a small contract. It needs four things or it will still
    # be open at the next incident:
    #   SPECIFIC  it names the thing that changes, not an attitude ("be careful")
    #   OWNED     one role answers for it ("everyone" is nobody)
    #   DATED     a day on which somebody will ask
    #   TESTABLE  a check with a pass/fail result that an outsider could run.
    #             The best tests replay THIS incident: "fires on 9 November".
    # And every item points at a cause from step 4, or it is decoration.
    causes = set(verdicts) | {"detection"}
    lists = MATERIAL["action_items"]
    for name in ("first_draft", "revised"):
        show.table([[item["id"], clip(item["text"], 44 if name == "first_draft" else 56), item.get("owner") or "-",
                     ", ".join(item_problems(item, causes)) or "ok"] for item in lists[name]],
                   headers=["id", name.replace("_", " "), "owner", "problems"])
        closable = sum(1 for item in lists[name] if not item_problems(item, causes))
        show.value("can be closed", f"{closable} of {len(lists[name])}")
    # COVERAGE. A root cause needs an item that PREVENTS it and an item that
    # DETECTS it when prevention fails. A contributing factor needs at least one
    # item of any kind. A cleared suspect needs none: r212 gets no action.
    table = []
    for cause in sorted(causes):
        verdict = verdicts[cause]["verdict"] if cause in verdicts else "detection gap"
        mine = [item for item in lists["revised"] if item["addresses"] == cause and not item_problems(item, causes)]
        kinds = {kind: " ".join(i["id"] for i in mine if i["kind"] == kind) or "-"
                 for kind in ("prevent", "detect", "mitigate")}
        needed = ["prevent", "detect"] if verdict == "root cause" else [] if verdict == "cleared" else ["any"]
        missing = [k for k in needed if (k == "any" and not mine) or (k != "any" and kinds[k] == "-")]
        table.append([cause, verdict, kinds["prevent"], kinds["detect"], kinds["mitigate"],
                      "none needed" if not needed else "covered" if not missing else "MISSING " + ", ".join(missing)])
    show.table(table, headers=["cause", "verdict", "prevent", "detect", "mitigate", "coverage"])
    show.note("Turning A2, A4 and A8 into running monitors and regression cases, and checking them "
              "against history, is lesson 12.5.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. The same causes in Claude's own products: what moves, what to pin, what to store")
    # Each row is from the documentation listed under SOURCES. The left column is
    # a thing that can change with no commit of yours; the right column is the
    # documented behaviour and the way to hold it still or to see it move.
    show.table([
        ["API model ID", "From the 4.6 generation on, an ID such as claude-opus-5-5 is one fixed"],
        ["", "snapshot, not an alias. The 4.5 models also have aliases that follow snapshots."],
        ["serving side", "Weights are fixed per ID; request router, safety classifiers and sampling"],
        ["", "logic can change and may shift behaviour slightly. No field of yours pins that."],
        ["Claude Code alias", "opus, sonnet, haiku, fable and best update over time. `opus` means"],
        ["", "Opus 5.5 from v2.1.280 on the Anthropic API (Opus 5 before). Pin the full name"],
        ["", "in `model`, or set ANTHROPIC_DEFAULT_OPUS_MODEL."],
        ["default effort", "API: omitted output_config.effort = the model's default (medium on Opus 5.5"],
        ["", "and Haiku 5.5, high on other models). Claude Code: medium on Fable 5.2 and the"],
        ["", "5.5 models, xhigh on Opus 4.7, high on the rest. Set effortLevel in project"],
        ["", "settings, or --effort, or CLAUDE_CODE_EFFORT_LEVEL."],
        ["runtime version", "Native installs update themselves. To hold a version, give the installer a"],
        ["", "version number and set DISABLE_AUTOUPDATER=1 (no background updates) or"],
        ["", "DISABLE_UPDATES=1 (no updates at all). autoUpdatesChannel only picks latest or"],
        ["", "stable; minimumVersion is only a floor against downgrades. Which version moved"],
        ["", "which alias: the model configuration page."],
        ["API version", "Inside one anthropic-version, existing inputs and outputs are preserved. New"],
        ["", "optional inputs, output values and enum variants may be added, and the"],
        ["", "conditions for specific error types may change."],
        ["quota", "Workspace RATE limits are set in the Console or with the Rate Limits API;"],
        ["", "unset, they match the organization's. Over one: HTTP 429 rate_limit_error."],
        ["", "Responses carry anthropic-ratelimit-* headers; not every 429 has retry-after."],
        ["", "A workspace SPEND limit you set is different: HTTP 400 invalid_request_error"],
        ["", "(the Claude Code workspace can return a 429 instead)."],
        ["retirement", "A retired model ID fails with 404 not_found_error. It is announced on the"],
        ["", "deprecations page, with an e-mail to API customers who use the model, at"],
        ["", "least 60 days ahead for publicly released models."],
    ], headers=["what can move", "documented behaviour and the control"])
    for name in ("before", "after"):
        found = config_findings(MATERIAL["worker_config"][name])
        show.value(f"worker config {name}", f"{len(found)} unpinned or unobserved names")
        for line in found:
            show.note(line)
    show.data(MATERIAL["worker_config"]["after"]["settings"], ".claude/settings.json of the worker, after")
    show.data(claude_request([{"role": "user", "content": "Quote a brake service for a 2019 city bike."}],
                             model="claude-opus-5-5", effort="medium", max_tokens=8000),
              "A full model ID and an explicit effort in a Messages API request (built, not sent)")
    show.note("The request names the newer model and a level on purpose: the move is now a planned change, "
              "not something a rebuild does. The documentation advises starting at medium on Opus 5.5 and "
              "testing several levels on your own evals, not carrying over the level used on Opus 5. Here "
              "that test must include the fitment cross-check (A5). max_tokens leaves room for thinking, "
              "which counts toward it.")
    # WHAT TO STORE, so that the next review can read it. In a headless run the
    # result message has `modelUsage`, a map with one entry per model used in the
    # run (main loop, subagents and internal calls). Its key can be an alias or a
    # provider's own ID; `canonicalModel` inside the entry, when present, is the
    # canonical model ID. So compare the SET of models with the set you expect.
    # The system/init message of a stream-json run has `model` and
    # `claude_code_version`. Neither message tells you the effort level. That
    # comes from telemetry: every request is a claude_code.api_request event with
    # `model`, `effort` and `request_id`, and a failed one is
    # claude_code.api_error with `status_code`. On the API the response body has
    # `model` and the response has a `request-id` header.
    show.note("RECORDED EXAMPLE (illustrative, not a measurement; fields shortened): two messages of "
              "a worker run that would have shown the alias move on its first morning")
    show.data([{"type": "system", "subtype": "init", "model": "claude-opus-5-5", "claude_code_version": "2.1.280"},
               {"type": "result", "subtype": "success", "session_id": "sess-illustrative-0001",
                "modelUsage": {"claude-opus-5-5": {"inputTokens": 5210, "outputTokens": 1180}}}])

    # ----------------------------------------------------------------- 10 --
    show.step("10. The finished review, and how to read anybody's postmortem")
    # The review is assembled from the values computed above (and the rewrites
    # accepted in step 7), so every number in it can be traced to a step. Then the same nine questions are put to the
    # first draft and to the finished text.
    final = build_review(rows, verdicts, trigger, lists["revised"], {
        "sent": len(sent), "wrong": sum(r["wrong"] for r in sent), "base": base,
        "excess": excess(harm_start, fixed), "harm_start": harm_start, "declared": declared,
        "fixed": fixed, "reverted": reverted, "model_seen": model_seen, "notices": len(notices),
        "share_known": f"{len(in_deploy_log)} of the {len(candidates)} changes that could affect quotes",
        "corrected": corrected})
    (OUTPUT / "postmortem.md").write_text(final, encoding="utf-8")
    first_answers = read_critically(draft, lists["first_draft"], causes)
    final_answers = read_critically(final, lists["revised"], causes)
    show.table([[question, "yes" if a else "NO", "yes" if b else "NO"]
                for question, a, b in zip(READING_QUESTIONS, first_answers, final_answers)],
               headers=["a reader asks for", "first draft", "finished review"])
    show.value("score", f"first draft {sum(first_answers)} of 9, finished review {sum(final_answers)} of 9")
    show.value("written to", (OUTPUT / "postmortem.md").relative_to(ROOT).as_posix())
    # PUBLISHED POSTMORTEMS deserve the same nine questions, plus three that only
    # an outside reader has. Anthropic has published two that are close to this
    # lesson (both under SOURCES); the paragraph below is a summary in our words.
    show.say("""
        Two published examples to practise on. April 2026, Claude Code quality
        reports: three separate changes in the product layer (a lower default
        reasoning effort, a change that after a bug cleared earlier reasoning on
        every turn, a system prompt line that limited length). It says the API
        was not affected, dates each change and each fix, and says that internal
        use and evals did not reproduce the reports at first. September 2025,
        three infrastructure bugs: a routing error, an output corruption and a
        compiler bug that affected token selection. It gives shares of affected
        requests, a section on why detection was hard, and a list of what
        changes. Both show a neighbour of the pattern in step 4: several separate
        causes, each with its own schedule and its own slice of traffic, look
        like one vague decline. (In step 4 the causes also needed each other.)
    """)
    show.table([
        ["Was I in scope?", "surface, model IDs and dates named; compare with your served-model log"],
        ["Do the dates fit MY change points?", "lay the published timeline over step 3; a gap means a second cause"],
        ["Measured or believed?", "separate figures from beliefs; note what could not be reproduced"],
    ], headers=["as an outside reader", "how to answer it"])
    show.say(f"""
        WHAT TO MEASURE in your own system after an incident like this one: the
        share of production changes able to affect it that were in a record the
        on-call reads (here {len(in_deploy_log)} of {len(candidates)}); the hours from the first available signal to the
        declaration; the hours spent on a suspect that a replay would have
        cleared; the count of unpinned names in production configuration; the
        share of action items that can be closed; and whether the eval ran on
        the configuration customers were using.
    """)

    show.takeaways([
        "Build one timeline from every record, in one clock, with the source on each row. Count "
        "how many changes the deploy log did not hold: that share is a finding in itself.",
        "Sort causes with a counterfactual replay: switch each change off in turn. Testing "
        "changes one at a time clears causes that only harm together, and shares need not add to 100%.",
        "The trigger is the last root cause to land. A latent condition, such as an alias that "
        "moved and took a default with it, is just as much a cause and usually easier to pin.",
        "Outside causes leave traces: the served model, the applied effort, the runtime version, "
        "blank data, rate-limit errors. Store them per run and compare them with what you expect.",
        "Detection delay is analysed signal by signal: when it existed, why it reached nobody, "
        "and how many wrong quotes were still to come when it appeared.",
        "Write about what the system allowed, not who did it; give every action an owner, a date "
        "and a test, and tie it to a cause. Read published postmortems with the same questions.",
    ])

    # TRY THIS
    # --------
    # 1. In data/04_outside_changes.jsonl move the image rebuild to
    #    "2026-11-10T02:10:00Z", the night after the catalogue import. Run again:
    #    which change is the trigger now, and which one is the latent condition?
    # 2. Set LOOKUP["medium"]["blank"] to 0.90 (the newer default cross-checks
    #    almost as often). Which two verdicts change in step 4, which change is
    #    now named as the trigger, and what does the coverage table of step 8
    #    now ask for?
    # 3. Set ROOT_SHARE to 0.80. The runtime update becomes a contributing
    #    factor. Does the coverage table still ask for a detector for it? Should it?
    # 4. In "recorded_rewrite" in data/04_review_material.json put a person's
    #    name back into rewrite 2 and run with --offline: the check rejects it.


def build_review(rows, verdicts, trigger, items, f):
    """The finished review as Markdown, assembled from computed values."""
    ladders = {ladder["cause"]: ladder for ladder in MATERIAL["cause_ladders"]}
    keep = ("deploy log", "image build log", "catalogue audit trail", "Console workspace settings", "incident log")
    lines = ["# Review: wrong parts in repair quotes (all times UTC, figures from a simulated log)", "",
             "## Impact",
             f"{f['wrong']} of {f['sent']} quotes sent between {stamp(f['harm_start'])} and {stamp(f['fixed'])} "
             f"named a part that does not fit. The usual rate is {pct(f['base'])}, so about "
             f"{f['excess']:.0f} wrong quotes were sent because of this incident.", "",
             "## Timeline"]
    lines += [f"- {stamp(ts)}  {what}  [{source}]" for ts, source, what in rows
              if source in keep and f["harm_start"] - timedelta(days=5) <= ts <= f["fixed"] + timedelta(hours=1)]
    lines += ["", "## Trigger",
              f"{trigger['label'].capitalize() if trigger else 'Not identified'}: the last root cause to land.", "",
              "## Root causes"]
    for cause, v in verdicts.items():
        if v["verdict"] == "root cause":
            lines.append(f"- {ladders[cause]['why_it_got_through']} {ladders[cause]['why_the_control_was_missing']} "
                         f"(Replay: without this change {pct(v['share'], 0)} of the harm disappears.)")
    lines += ["", "## Contributing factors"]
    for cause, v in verdicts.items():
        if v["verdict"] == "contributing factor":
            lines.append(f"- {ladders[cause]['what_happened']} {ladders[cause]['why_it_got_through']} "
                         f"(Replay: {pct(v['share'], 0)} of the harm.)")
    lines += ["", "## Ruled out"]
    for cause, v in verdicts.items():
        if v["verdict"] == "cleared":
            lines.append(f"- The {v['change']['label']}: reverted at {stamp(f['reverted'])} and the rate did not "
                         f"fall; in the replay it accounts for {pct(v['share'], 0)} of the harm.")
    lines += [f"- A platform-side change: the served model ID changed on our side, through the image "
              f"rebuild (first served in the log at {stamp(f['model_seen'])}); no provider notice "
              f"in the period ({f['notices']} checked) overlaps a change point.", "",
              "## Detection",
              f"Harm began at {stamp(f['harm_start'])} and the incident was declared at {stamp(f['declared'])}, "
              f"{(f['declared'] - f['harm_start']).total_seconds() / 3600:.0f} h later. The served model was "
              f"different in the log from {stamp(f['model_seen'])} on and was saved with every run, but "
              f"nothing compared it with an expected value. The deploy log held {f['share_known']}. The nightly eval "
              "stayed green because it ran a pinned model on a fixture catalogue.", "",
              "## What we do not know",
              "- How many customers ordered a part from a wrong quote: not measured. The audit covers quotes.",
              "- Whether the newer model at high effort cross-checks as often as the old one did: not measured. "
              "A5 measures it before any move.", "",
              "## Action items"]
    lines[-1:-1] = ["## Corrections to the first draft", *("- " + text for text in f["corrected"]), ""]
    lines += [f"- {i['id']} {i['text']} Owner: {i['owner']}. Due: {i['due']}. Test: {i['test']}" for i in items]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run_lesson(main)
