"""
Lesson 11.4: SLIs, SLOs and burn-rate alerts - deciding what "working" means for a Claude feature

WHAT YOU WILL LEARN
-------------------
* How to sort every request of a model-backed feature into a good event, a
  bad event or an event that does not count, and where refusals, max_tokens
  stops, retried rate limits, slow replies and invalid formats belong.
* How to compute five SLIs from one request log (availability, task success,
  time to first token, total latency percentiles, cost per completed task)
  and how far the headline moves when only the definition changes.
* How a target becomes an error budget, a budget becomes a burn rate, and a
  burn rate becomes alerts over two windows: a page for a fast burn, a
  ticket for a slow one.
* How to keep alerts actionable (owner, runbook, dashboard), how to find the
  alert that fires too often, and how to lay out a dashboard that answers
  "is it us, the model, a tool or the traffic?".

WHY IT MATTERS
--------------
A feature built on a model can be broken while every server reports success.
A refusal, a reply cut off by max_tokens and a reply in the wrong format all
arrive as HTTP 200. If "working" is not defined, the team finds out from
customers, and the alerts either stay silent during a slow failure or wake
someone at night for one unlucky request. A written definition of good and
bad events, a target, and alerts tied to the error budget replace opinion
with arithmetic: how much failure is allowed, how fast it is being used up,
and whether that needs a person now or on Monday.

HOW TO RUN
----------
    python run.py 11.4                    steps 1-8 use a simulated log; step 9 asks your local model
    python run.py 11.4 --offline          everything scripted, the same output every run
    python run.py 11.4 --provider claude  step 9 makes one small Claude call

WORDS USED
----------
SLI             service level indicator: good events / valid events, a number from 0 to 1.
valid event     an event that counts at all (a monitoring probe does not).
SLO             service level objective: a target for an SLI over a window, e.g. 97% over 30 days.
error budget    the bad events the target allows: (1 - target) x valid events.
burn rate       bad share in a window / (1 - target). At 1 the budget lasts exactly the SLO window.
page / ticket   a page interrupts a person now; a ticket waits for working hours.
percentile      p95 = the value that 95% of requests are at or below.
TTFT            time to first token: from the user's request to the first piece of the reply.
runbook         the written steps for the person who receives an alert.
symptom/cause   a symptom is what users feel (no usable reply); a cause is one reason for it (a 429).
429 / 529       HTTP statuses of the model API: 429 = rate limited, 529 = overloaded. Both are retried.
window          a stretch of time counted as one: the 30 days of an SLO, the last hour of an alert.
"""

import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (the product facts in this lesson were read on these pages)
#   https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
#   https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
#   https://platform.claude.com/docs/en/build-with-claude/structured-outputs
#   https://platform.claude.com/docs/en/build-with-claude/streaming
#   https://platform.claude.com/docs/en/api/errors
#   https://platform.claude.com/docs/en/api/rate-limits
#   https://code.claude.com/docs/en/monitoring-usage
#   https://code.claude.com/docs/en/errors
# Burn-rate alerts over several windows are general reliability practice, not a Claude feature.

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_11_4"     # files this lesson writes at run time
POLICY = json.loads((DATA / "04_slo_policy.json").read_text(encoding="utf-8"))
DASHBOARD = json.loads((DATA / "04_dashboard.json").read_text(encoding="utf-8"))

# --------------------------------------------------------------------------- #
# The simulated month. Everything below is MADE UP: a seeded generator stands
# in for a production log, so the lesson knows the truth and can check whether
# an alert found it. No number here is a measurement of Claude.
# --------------------------------------------------------------------------- #

BUCKET_MIN = 5                         # the log is grouped into 5-minute buckets
PER_HOUR = 60 // BUCKET_MIN
PER_DAY = 24 * PER_HOUR
DAYS = POLICY["window_days"]
N = DAYS * PER_DAY                     # 8,640 buckets in 30 days
# The model id is looked up in lab/pricing.py, never typed here: the Sonnet tier, or the first entry.
MODEL = next((m for m in pricing.MODELS if m.startswith("claude-sonnet")), next(iter(pricing.MODELS)))
MAX_TOKENS = 300                       # the feature's own max_tokens
MAX_ATTEMPTS = 3                       # first try + 2 retries (the SDK's default)
CLIENT_TIMEOUT_S = 20.0                # the web page gives up after this long
CAPACITY = 60                          # requests per 5 minutes our rate limit lets through


def at(day, hour, minute=0):
    """Bucket number of a moment in the month. Day 1 is a Monday."""
    return (day - 1) * PER_DAY + hour * PER_HOUR + minute // BUCKET_MIN


def clock(bucket):
    day, rest = divmod(bucket, PER_DAY)
    return f"day {day + 1:02d} {rest // PER_HOUR:02d}:{rest % PER_HOUR * BUCKET_MIN:02d}"


def elapsed(buckets):
    minutes = buckets * BUCKET_MIN
    return f"{minutes} min" if minutes < 180 else f"{minutes / 60:.1f} h"


# Four incidents, one per suspect. The simulator applies `set` while one lasts.
INCIDENTS = [
    {"id": "A", "cause": "model", "what": "model API overloaded (529), 70 min",
     "start": at(9, 14), "end": at(9, 15, 10), "set": {"p5xx": 0.85}},
    {"id": "B", "cause": "us", "what": "prompt v8: longer replies, 3 days",
     "start": at(17, 10), "end": at(20, 10), "set": {"out_mean": 232, "prompt": "v8"}},
    {"id": "C", "cause": "tool", "what": "calendar lookup slow, 3 hours",
     "start": at(24, 10), "end": at(24, 13), "set": {"tool_median": 9.0, "tool_err": 0.12}},
    {"id": "D", "cause": "traffic", "what": "spring sale: 6x traffic, 2 hours",
     "start": at(27, 9), "end": at(27, 11), "set": {"traffic": 6.0}},
]
NORMAL = {"traffic": 1.0, "p5xx": 0.004, "out_mean": 180, "tool_median": 0.4,
          "tool_err": 0.003, "prompt": "v7"}


def usual_traffic(bucket):
    """Mean requests per 5 minutes: busy 08-20, quiet evenings and nights, half on Sundays."""
    hour = bucket % PER_DAY // PER_HOUR
    mean = 20.0 if 8 <= hour < 20 else 8.0 if hour >= 20 else 1.5
    return mean * (0.5 if bucket // PER_DAY % 7 == 6 else 1.0)


def poisson(rng, mean):
    """How many requests arrive in a bucket (Knuth's method)."""
    limit, count, product = math.exp(-mean), 0, rng.random()
    while product > limit:
        count += 1
        product *= rng.random()
    return count


def one_request(rng, bucket, now, load):
    """One USER REQUEST from start to finish: a calendar lookup (our tool), up to
    three attempts on the model API, and the reply. The user feels this unit."""
    row = {"t": bucket, "probe": False, "prompt": now["prompt"], "statuses": [], "error": None,
           "endpoint_status": 200, "stop_reason": None, "format_ok": None, "tool_ok": None,
           "wait_s": 0.0, "tool_s": 0.0, "model_ttft_s": None, "ttft_s": None, "total_s": None,
           "usage": {}, "headroom": max(0.0, 1.0 - load / CAPACITY)}
    if rng.random() < 0.0005:
        # Our own bug: a malformed request. The API answers 400, which is not
        # retried, and this is the one case where our handler crashes (500).
        row.update(statuses=[400], error="invalid_request_error", endpoint_status=500)
        return row
    row["tool_s"] = now["tool_median"] * math.exp(rng.gauss(0.0, 0.3 if now["tool_median"] > 1 else 0.5))
    row["tool_ok"] = rng.random() >= now["tool_err"]
    # Above the rate limit, the share of traffic that does not fit gets a 429.
    p429 = 0.006 + max(0.0, 1.0 - CAPACITY / load)
    for attempt in range(MAX_ATTEMPTS):
        draw = rng.random()
        if draw < p429:
            row["statuses"].append(429)
            row["wait_s"] += 1.0 + 3.0 * rng.random()                    # obeying retry-after
        elif draw < p429 + now["p5xx"]:
            row["statuses"].append(529)
            row["wait_s"] += 0.5 * 2 ** attempt * (1.0 + rng.random())   # backoff
        else:
            row["statuses"].append(200)
            break
    if row["statuses"][-1] != 200:
        # Retries exhausted. Our handler catches the error and shows "Sorry,
        # please try again" with HTTP 200, so the web server sees a success.
        row["error"] = "rate_limit_error" if row["statuses"][-1] == 429 else "overloaded_error"
        return row
    refused = rng.random() < 0.003
    output_tokens = 0 if refused else int(min(MAX_TOKENS, max(40, rng.gauss(now["out_mean"], 45))))
    row["model_ttft_s"] = 0.7 * math.exp(rng.gauss(0.0, 0.35)) * (4.0 if rng.random() < 0.02 else 1.0)
    row["ttft_s"] = row["wait_s"] + row["tool_s"] + row["model_ttft_s"]   # as the user saw it
    row["total_s"] = row["ttft_s"] + output_tokens / 65.0                 # 65 tokens/s, made up
    if row["total_s"] > CLIENT_TIMEOUT_S:
        row["error"] = "client_timeout"          # the user left before the reply ended
        return row
    row["stop_reason"] = ("refusal" if refused else
                          "max_tokens" if output_tokens >= MAX_TOKENS else "end_turn")
    if row["stop_reason"] == "end_turn":
        row["format_ok"] = rng.random() >= 0.005     # our own validator of the JSON
    row["usage"] = {"input_tokens": 300 + rng.randrange(120), "cache_read_input_tokens": 2100,
                    "cache_creation_input_tokens": 0, "output_tokens": output_tokens}
    return row


def simulate(seed=114):
    rng = random.Random(seed)
    by_bucket = []
    for bucket in range(N):
        now = dict(NORMAL)
        for incident in INCIDENTS:
            now.update(incident["set"] if incident["start"] <= bucket < incident["end"] else {})
        load = usual_traffic(bucket) * now["traffic"]
        rows = [one_request(rng, bucket, now, load) for _ in range(poisson(rng, load))]
        probe = one_request(rng, bucket, now, load)      # our monitoring pings the feature
        probe["probe"] = True
        rows.append(probe)
        for row in rows:
            row["class"] = classify(row)
        by_bucket.append(rows)
    return by_bucket


# --------------------------------------------------------------------------- #
# Good, bad or not counted (steps 1 and 3)
# --------------------------------------------------------------------------- #

def classify(row):
    """Give every finished request ONE outcome class before anything is counted.

    Order matters. A request with no reply cannot be judged on its content, so
    errors come first, then the stop_reason, then our own checks of the reply."""
    if row["probe"]:
        return "probe"
    if row["error"]:
        return "failed"
    if row["stop_reason"] == "refusal":
        return "refused"
    if row["stop_reason"] in ("max_tokens", "model_context_window_exceeded"):
        return "truncated"
    if row["stop_reason"] != "end_turn":
        return "failed"              # tool_use / pause_turn left unfinished, or a value we do not know
    if not row["tool_ok"]:
        return "tool_failed"
    if not row["format_ok"]:
        return "invalid_format"
    return "ok_retried" if len(row["statuses"]) > 1 else "ok"


# THE EVENT TABLE. One line per class, one column per kind of SLI. This table
# IS the definition of "working"; write it down before any dashboard exists.
#   good / bad = the request counts, on that side      - = not a valid event
#   timed      = it counts, and is good if it met the SLO's time limit
EVENT_TABLE = {
    #                  availability  task success  latency SLIs
    # A slow usable reply is good twice and bad for latency. Past the client's
    # timeout the customer has left, and the request is "failed".
    "ok":             ("good",       "good",       "timed"),
    # A 429 or 529 that a retry recovered: the user got the answer. Its price
    # is the wait, and the wait is inside the timing.
    "ok_retried":     ("good",       "good",       "timed"),
    # A refusal is a complete HTTP 200 reply: the API was available. For a
    # bicycle workshop almost every refusal is a false alarm, so the task failed.
    "refused":        ("good",       "bad",        "-"),
    "truncated":      ("good",       "bad",        "-"),   # arrived, cut off, unusable
    "invalid_format": ("good",       "bad",        "-"),
    "tool_failed":    ("good",       "bad",        "-"),
    # No reply at all: retries exhausted, a timeout, or our own bad request.
    # An SLI describes what the user got, not whose fault it was.
    "failed":         ("bad",        "bad",        "-"),
    "probe":          ("-",          "-",          "-"),
}
# Why unusable replies are "-" for latency: they are already counted as bad,
# and a fast failure must never make the latency numbers look better.
KIND_COLUMN = {"availability": 0, "task_success": 1, "timed": 2}


def judge(slo, row):
    """True = good event, False = bad event, None = not counted for this SLO."""
    verdict = EVENT_TABLE[row["class"]][KIND_COLUMN[slo["kind"]]]
    if verdict == "timed":
        return row[slo["field"]] <= slo["threshold_s"]
    return None if verdict == "-" else verdict == "good"


def cost_of(row):
    """List-price cost of one request from its usage block. A refusal before any
    output is billed only for some categories (step 10); not the simulated ones."""
    if not row["usage"] or row["class"] == "refused":
        return 0.0
    return pricing.cost_of_usage(MODEL, row["usage"])


def pct(value, digits=2):
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def share(top, bottom):
    return None if bottom == 0 else top / bottom


def percentile(values, q):
    """Nearest-rank percentile: the smallest value with q of the data at or below it."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


# --------------------------------------------------------------------------- #
# Windows and alerts (steps 5 to 8)
# --------------------------------------------------------------------------- #

def window(sums, end, width):
    """Sum of the `width` buckets that end at bucket `end`, from running totals."""
    return sums[end + 1] - sums[max(0, end + 1 - width)]


def slo_series(by_bucket, slo):
    """Bad events and valid events of one SLO as running totals per bucket, so
    the sum over any window is one subtraction."""
    bad, valid = [0], [0]
    for rows in by_bucket:
        verdicts = [v for v in (judge(slo, row) for row in rows) if v is not None]
        bad.append(bad[-1] + verdicts.count(False))
        valid.append(valid[-1] + len(verdicts))
    return bad, valid


def burn_threshold(rule):
    """The burn rate that spends `budget_share` of the budget in the long window:
    share x (SLO window / long window). 2% in 1 hour of 30 days is 0.02 x 720 = 14.4."""
    return rule["budget_share"] * DAYS * 24 * 60 / rule["long_window_min"]


def burn_firing(series, target, rule, min_bad):
    """True for every bucket where BOTH windows burn faster than the threshold.

    The long window proves the burn is large enough to matter. The short one
    proves it is still happening, so the alert clears soon after the problem
    does. `min_bad` is a floor on the number of bad events (see step 7)."""
    bad, valid = series
    limit = burn_threshold(rule) * (1 - target)            # the bad share at that burn rate
    long_w, short_w = rule["long_window_min"] // BUCKET_MIN, rule["short_window_min"] // BUCKET_MIN
    firing = []
    for i in range(N):
        bad_long, bad_short = window(bad, i, long_w), window(bad, i, short_w)
        firing.append(bad_long >= max(1, min_bad)
                      and bad_long >= limit * window(valid, i, long_w)
                      and bad_short > 0 and bad_short >= limit * window(valid, i, short_w))
    return firing


def notifications(firing, quiet):
    """A new notification is sent only after more than `quiet` clear buckets."""
    sent, last = [], None
    for bucket, on in enumerate(firing):
        if on:
            if last is None or bucket - last > quiet:
                sent.append(bucket)
            last = bucket
    return sent


def incident_at(bucket, grace=PER_HOUR):
    """The simulated incident a notification belongs to, or None for noise."""
    for incident in INCIDENTS:
        if incident["start"] <= bucket < incident["end"] + grace:
            return incident
    return None


# --------------------------------------------------------------------------- #
# Dashboard panels, triage and the page text (steps 9 and 10)
# --------------------------------------------------------------------------- #

def panels(by_bucket, start, end):
    """The panel values of step 9 for one stretch of time, from the raw rows."""
    rows = [r for bucket in range(start, end) for r in by_bucket[bucket] if not r["probe"]]
    attempts = [status for r in rows for status in r["statuses"]]
    replies = [r for r in rows if r["stop_reason"]]
    return {
        "requests": len(rows),
        "share_429": share(attempts.count(429), len(attempts)) or 0.0,
        "share_5xx": share(sum(1 for s in attempts if s >= 500), len(attempts)) or 0.0,
        "lowest_headroom": min((r["headroom"] for r in rows), default=1.0),
        "max_tokens_share": share(sum(r["stop_reason"] == "max_tokens" for r in replies), len(replies)) or 0.0,
        "model_ttft_p95": percentile([r["model_ttft_s"] for r in replies], 0.95) if replies else 0.0,
        "tool_error_share": share(sum(r["tool_ok"] is False for r in rows), len(rows)) or 0.0,
        "tool_p95": percentile([r["tool_s"] for r in rows], 0.95) if rows else 0.0,
        "prompts": sorted({r["prompt"] for r in rows}),
    }


def triage(now, before):
    """A fixed rule, checked in this order, that names the first suspect. Traffic
    comes first because load can produce every other symptom, then the
    dependencies. "Us" needs a change marker AND a shift in how replies end."""
    if now["requests"] >= 2 * before["requests"] and now["share_429"] >= 0.05:
        return "traffic"
    if now["tool_error_share"] >= 0.05 or now["tool_p95"] >= 3 * before["tool_p95"]:
        return "tool"
    if now["share_5xx"] >= 0.05 or now["model_ttft_p95"] >= 3 * before["model_ttft_p95"]:
        return "model"
    if now["prompts"] != before["prompts"] and \
            now["max_tokens_share"] >= 3 * max(before["max_tokens_share"], 0.002):
        return "us"
    return "unclear"


PAGE_SCHEMA = {
    "type": "object",
    "properties": {"suspect": {"type": "string", "enum": ["traffic", "tool", "model", "us"]},
                   "summary": {"type": "string"}, "first_check": {"type": "string"}},
    "required": ["suspect", "summary", "first_check"],
    "additionalProperties": False,
}
PERCENT = re.compile(r"\d+(?:\.\d+)?%")


def parse_page(text):
    """The model's page text as a dict, or None when it is not usable. Never
    crash on what a model wrote. The suspect is compared in lower case: the
    documentation says structured outputs do not guarantee an enum's capitals."""
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return None
    if not isinstance(data, dict) or not all(isinstance(data.get(k), str) for k in PAGE_SCHEMA["required"]):
        return None
    data["suspect"] = data["suspect"].strip().lower()
    return data if data["suspect"] in PAGE_SCHEMA["properties"]["suspect"]["enum"] else None


def main() -> None:
    show.title("Lesson 11.4: SLIs, SLOs and burn-rate alerts")
    slos = {slo["name"]: slo for slo in POLICY["slos"]}
    by_bucket = simulate()
    rows = [row for bucket_rows in by_bucket for row in bucket_rows]
    users = [row for row in rows if not row["probe"]]            # customers, not probes
    count = {name: sum(1 for r in rows if r["class"] == name) for name in EVENT_TABLE}
    # Everything below is counted through judge(), so the event table is the
    # single place where "good" is defined.
    series = {name: slo_series(by_bucket, slo) for name, slo in slos.items()}
    bad = {name: series[name][0][-1] for name in slos}
    valid = {name: series[name][1][-1] for name in slos}
    sli = {name: 1 - bad[name] / valid[name] for name in slos}
    budget = {name: (1 - slos[name]["target"]) * valid[name] for name in slos}
    usable = valid["task_success"] - bad["task_success"]

    # ------------------------------------------------------------------ 1 --
    show.step("1. One request log, eight ways a request can end")
    # The feature: the booking assistant on the Spoke & Sprocket service desk.
    # A customer writes "my rear brake squeals, can I come Thursday?", our code
    # looks up free slots in the workshop calendar (a tool), and the model
    # returns a booking proposal as JSON. The log has ONE ROW PER USER REQUEST,
    # written when our handler finishes. It keeps every attempt on the model
    # API: the SDK retries a 429 or a 529 by itself, and final outcomes alone
    # would hide that.
    show.say(f"""
        A simulated month of the booking assistant: {len(users):,} customer
        requests and {count['probe']:,} monitoring probes, with four incidents
        hidden in it. A seeded generator made the numbers up; they are not
        measurements of Claude. "API attempts" lists the HTTP status of every
        try on the model API: 200 is a reply, 429 means rate limited, 529 means
        the API is overloaded. The SDK retries both by default.
    """)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sample, table = [], []
    for name in EVENT_TABLE:
        found = [r for r in rows if r["class"] == name][:200]
        if not found:
            continue
        row = max(found, key=lambda r: len(r["statuses"])) if name == "failed" else found[0]
        sample.append(row)
        table.append([name, "/".join(str(s) for s in row["statuses"]), row["error"] or "-",
                      row["stop_reason"] or "-", {True: "yes", False: "NO", None: "-"}[row["format_ok"]],
                      "-" if row["stop_reason"] is None else f"{row['total_s']:.1f} s", f"{count[name]:,}"])
    show.table(table, headers=["class", "API attempts", "error", "stop_reason", "format ok",
                               "total time", "rows in the month"])
    with open(OUTPUT / "request_log_sample.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in sample)
    show.value("one row of each class", (OUTPUT / "request_log_sample.jsonl").relative_to(ROOT).as_posix())

    # ------------------------------------------------------------------ 2 --
    show.step("2. The naive number: the endpoint returned HTTP 200")
    # The first dashboard most teams have is the web server's: the share of
    # OUR endpoint's responses with status 200. Our handler catches API errors
    # and shows "Sorry, please try again", and it passes a refusal or a
    # cut-off reply to the page as it is. All of those are HTTP 200.
    endpoint_ok = share(sum(r["endpoint_status"] == 200 for r in rows), len(rows))
    show.value("endpoint HTTP 200", f"{pct(endpoint_ok)} of {len(rows):,} responses")
    show.value("no usable proposal", f"{bad['task_success']:,} of {len(users):,} customers")
    # The worst hour of the month, measured both ways.
    bad_s, valid_s = series["task_success"]
    worst_bad, worst = max((window(bad_s, h + PER_HOUR - 1, PER_HOUR) / window(valid_s, h + PER_HOUR - 1, PER_HOUR), h)
                           for h in range(0, N, PER_HOUR) if window(valid_s, h + PER_HOUR - 1, PER_HOUR) >= 50)
    hour = [r for b in range(worst, worst + PER_HOUR) for r in by_bucket[b] if not r["probe"]]
    show.value("worst hour", f"{clock(worst)}: endpoint 200 = "
               f"{pct(share(sum(r['endpoint_status'] == 200 for r in hour), len(hour)))}, "
               f"usable replies = {pct(1 - worst_bad)}")
    show.say("""
        The web server calls the month nearly perfect, even the hour in which
        most customers got an apology. A status code says that a response was
        sent. It does not say what was in it.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Good, bad or not counted: the event table and five headlines")
    # An SLI is good events / valid events. Before computing one, every class
    # gets a place in EVENT_TABLE (above, with the reason for each line). Three
    # decisions deserve a second look:
    #   * a retried 429 that succeeded is GOOD; counting each 429 as an error
    #     measures the API's rate limiter, not what customers got;
    #   * a refusal is good for availability and bad for task success;
    #   * probes are not valid events: they are our traffic, not the customers'.
    show.table([[name, *EVENT_TABLE[name],
                 pct(share(count[name], len(users))) if name != "probe" else "excluded"]
                for name in EVENT_TABLE],
               headers=["class", "availability", "task success", "latency SLIs", "share of customers"])
    attempts = [status for r in rows for status in r["statuses"]]
    limit_s = slos["latency"]["threshold_s"]
    in_time = sum(1 for r in users if judge(slos["latency"], r))
    show.table([
        ["endpoint returned HTTP 200 (web server view)", pct(endpoint_ok), f"{len(rows):,} responses (with probes)"],
        ["API attempts that returned 200 (any other status is an error)",
         pct(share(attempts.count(200), len(attempts))), f"{len(attempts):,} attempts (with probes)"],
        ["requests with a complete reply, after retries", pct(sli["availability"]),
         f"{len(users):,} customer requests"],
        ["requests with a usable proposal", pct(sli["task_success"]), "same"],
        [f"usable AND finished within {limit_s:.0f} s", pct(share(in_time, len(users))), "same"],
    ], headers=["what is called 'working'", "headline", "out of"])
    show.say("""
        One log, five correct calculations, and "how reliable is it?" moves by
        several points. Lines 3 and 4 describe what a customer got, so they
        become the objectives. Whichever number you report, say its numerator
        and denominator in the same sentence.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Five SLIs from the same log")
    # LATENCY is measured on usable replies only, as the user saw it: from the
    # click to the first token (TTFT) and to the last one (total), retry waits
    # and the calendar lookup included. Report percentiles, not the mean: a few
    # huge values pull a mean around, and it describes nobody.
    # COST PER COMPLETED TASK = the bill for every request / usable replies. A
    # truncated or invalid reply is billed and completes nothing, so this
    # number rises when quality falls, while cost per request does not.
    timed = [r for r in users if judge(slos["latency"], r) is not None]
    ttft, total = [r["ttft_s"] for r in timed], [r["total_s"] for r in timed]
    bill = sum(cost_of(r) for r in users)
    cost_per_task = bill / usable
    def spread(values):
        return ", ".join(f"p{round(100 * q)} {percentile(values, q):.1f} s" for q in (0.5, 0.95, 0.99))
    show.table([
        ["availability", pct(sli["availability"]),
         f"{valid['availability'] - bad['availability']:,} / {valid['availability']:,} requests"],
        ["task success", pct(sli["task_success"]), f"{usable:,} / {valid['task_success']:,} requests"],
        [f"first token within {slos['first_token']['threshold_s']:.0f} s", pct(sli["first_token"]), spread(ttft)],
        [f"finished within {limit_s:.0f} s", pct(sli["latency"]),
         f"{spread(total)} (mean {sum(total) / len(total):.1f} s)"],
        ["cost per completed task", f"${cost_per_task:.5f}",
         f"${bill:,.2f} / {usable:,} usable replies (per request: ${bill / len(users):.5f})"],
    ], headers=["SLI", "value", "numerator / denominator, or percentiles"])
    show.value("TTFT p99, two clocks", f"{percentile(ttft, 0.99):.1f} s as the user saw it; "
               f"{percentile([r['model_ttft_s'] for r in timed], 0.99):.1f} s for the final API attempt alone")
    show.note("The second clock leaves out the retry waits and the tool. It belongs on the "
              "'is it the model?' panel of step 9, and it is the wrong number for an objective.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Targets, error budget and burn rate")
    # An SLO is a target for an SLI over a window. The gap to 100% is the ERROR
    # BUDGET: with a 97% target, 3 requests in 100 may fail. The budget makes
    # the target usable: while it lasts, ship changes; when it is gone, fix first.
    show.table([[name, pct(slo["target"], 1), f"{valid[name]:,}", f"{budget[name]:,.0f}", f"{bad[name]:,}",
                 pct(bad[name] / budget[name], 0), "met" if bad[name] <= budget[name] else "MISSED"]
                for name, slo in slos.items()],
               headers=["SLO", "target", "valid events", "bad allowed", "bad seen", "budget used", "month"])
    # Where the budget went. The simulator knows when each incident ran, so the
    # bad events can be split: inside an incident, or the everyday floor.
    def spent(name, start, end):
        return (series[name][0][end] - series[name][0][start]) / budget[name]
    table = [[i["id"], i["what"], clock(i["start"]), *(pct(spent(n, i["start"], i["end"]), 0) for n in slos)]
             for i in INCIDENTS]
    table.append(["-", "every other hour of the month", "", *(pct(
        bad[n] / budget[n] - sum(spent(n, i["start"], i["end"]) for i in INCIDENTS), 0) for n in slos)])
    show.table(table, headers=["", "what happened (simulated)", "began", *slos])
    show.note(f"Missed: {', '.join(n for n in slos if bad[n] > budget[n]) or 'none'}. The table shows which "
              "incident to learn from first; rate limits and queues are lessons 10.2 and 10.3.")
    # BURN RATE = bad share in a window / (1 - target). At burn rate 1 the
    # budget lasts exactly the 30 days. The alert thresholds are not magic
    # numbers; each follows from "how much of the budget may go in how long".
    show.table([[rule["name"], pct(rule["budget_share"], 0), f"{rule['long_window_min'] // 60} h",
                 f"{rule['short_window_min']} min", f"{burn_threshold(rule):.1f}",
                 f"{DAYS * 24 / burn_threshold(rule):,.0f} h", rule["severity"]] for rule in POLICY["burn_alerts"]],
               headers=["alert", "budget share", "in (long window)", "short window",
                        "burn rate", "budget gone in", "severity"])
    # HOW TO PICK THE TARGET. Measure a quiet week first. A target is workable
    # when the quiet-week floor (refusals, truncations and format slips with
    # no incident at all) leaves most of the budget for incidents. Check the
    # arithmetic limit too: a burn rate cannot exceed 1/(1 - target), so under
    # a loose target the fast-burn threshold is out of reach.
    week = at(8, 0) - 1                                   # the last bucket of day 7
    floor = window(bad_s, week, 7 * PER_DAY) / window(valid_s, week, 7 * PER_DAY)
    fast = POLICY["burn_alerts"][0]
    show.value("task success", f"{pct(floor)} of requests fail in a quiet week (days 1-7). Which target fits?")
    table = []
    for target in (0.90, 0.95, 0.97, 0.98, 0.99, 0.999):
        quiet_burn, needs = floor / (1 - target), burn_threshold(fast) * (1 - target)
        verdict = ("out of reach: quiet weeks overspend" if quiet_burn >= 1 else
                   "too tight: little left for incidents" if quiet_burn >= 0.7 else
                   "too loose: the fast page cannot fire" if needs > 1 else "workable")
        table.append([pct(target, 1), f"{1000 * (1 - target):.0f} per 1,000", f"{quiet_burn:.2f}",
                      pct(needs, 0) if needs <= 1 else "over 100%", verdict])
    show.table(table, headers=["target", "budget", "quiet-week burn", "bad share that pages", "verdict"])

    # ------------------------------------------------------------------ 6 --
    show.step("6. The naive alert: more than 10% errors in 5 minutes")
    # The first alert a team writes: page when more than 10% of the requests of
    # the last 5 minutes got no usable reply. It has two faults. A ratio over a
    # handful of requests is noise: at night ONE failed request is 50% or 100%.
    # And a failure that stays under the line gives no page of its own.
    naive = notifications([window(bad_s, i, 1) > 0.10 * window(valid_s, i, 1) for i in range(N)],
                          quiet=6)                         # re-page only after 30 clear minutes
    naive_real = [b for b in naive if incident_at(b, grace=0)]
    in_b = sum(1 for b in naive if INCIDENTS[1]["start"] <= b < INCIDENTS[1]["end"])
    show.value("pages in 30 days", f"{len(naive)} (about {len(naive) / DAYS:.0f} a day)")
    show.value("inside an incident", f"{len(naive_real)} of {len(naive)} "
               f"({pct(share(len(naive_real), len(naive)), 0)})")
    show.value("at night (00-08)", f"{sum(1 for b in naive if b % PER_DAY < 8 * PER_HOUR)} pages")
    show.value("pages per day", f"{sum(1 for b in naive if b <= week) / 7:.1f} in the quiet first week, "
               f"{in_b / 3:.1f} during incident B")
    show.say("""
        Incident B spent more of the task-success budget than any other incident
        (step 5). Under this alert it only raised the daily number of pages, and
        each looked like the ones nobody acts on. People on call learn that the
        page means nothing, which is the worst property an alert can have.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Burn-rate alerts over two windows: page or ticket")
    # Each SLO gets the three alerts of step 5. An alert fires only while BOTH
    # of its windows burn above the threshold (see burn_firing). Page or ticket
    # is a question of urgency: at 14.4 the month's budget is gone in two days,
    # so a person must look now; at 1 a ticket for working hours is enough.
    floor_events = POLICY["min_bad_events"]
    sent = []
    for name, slo in slos.items():
        for rule in POLICY["burn_alerts"]:
            firing = burn_firing(series[name], slo["target"], rule, floor_events)
            for bucket in notifications(firing, PER_HOUR if rule["severity"] == "page" else PER_DAY):
                incident = incident_at(bucket)
                sent.append({"t": bucket, "alert": f"{name} {rule['name'].split('_')[0]}", "slo": name, "rule": rule,
                             "severity": rule["severity"], "incident": incident["id"] if incident else None,
                             "spent": incident and spent(name, incident["start"], bucket + 1)})
    sent.sort(key=lambda n: n["t"])
    table, delays = [], []
    for incident in INCIDENTS:
        mine = [n for n in sent if n["incident"] == incident["id"]]
        cells = []
        for severity in ("page", "ticket"):
            first = next((n for n in mine if n["severity"] == severity), None)
            # An alert is evaluated when a bucket closes, hence the + 1.
            cells += ["-", "-", "-"] if first is None else [
                first["alert"], elapsed(first["t"] - incident["start"] + 1), pct(first["spent"], 1)]
            if first and severity == "page":
                delays.append((first["t"] - incident["start"] + 1) * BUCKET_MIN)
        table.append([incident["id"], incident["cause"], *cells[:5], len(mine)])
    show.table(table, headers=["inc.", "truth", "first page", "after", "budget spent",
                               "first ticket", "after", "sent"])
    # READ THE TICKET COLUMN WITH CARE. A slow-burn ticket carries three days
    # with it. If its long window was over the line before the incident began,
    # the ticket is older damage still inside the window, not fast detection.
    for incident in INCIDENTS:
        first = next((n for n in sent if n["incident"] == incident["id"] and n["severity"] == "ticket"), None)
        if first is None:
            continue
        (bad_n, valid_n), long_w = series[first["slo"]], first["rule"]["long_window_min"] // BUCKET_MIN
        was = share(window(bad_n, incident["start"] - 1, long_w), window(valid_n, incident["start"] - 1, long_w))
        line = burn_threshold(first["rule"]) * (1 - slos[first["slo"]]["target"])
        if was is not None and was >= line:
            older = "".join(f" Incident {i['id']}, {(incident['start'] - i['start']) / PER_HOUR:.0f} h earlier, "
                            "is still inside that window." for i in INCIDENTS
                            if incident["start"] - long_w < i["end"] <= incident["start"])
            show.note(f"{incident['id']}'s ticket after {elapsed(first['t'] - incident['start'] + 1)} is not fast "
                      f"detection. Just before {incident['id']} began, {pct(was, 1)} of the {first['slo']} events "
                      f"of the last {long_w // PER_HOUR} h were already bad (the slow-burn line is {pct(line, 1)})."
                      f"{older} {incident['id']} only tipped the short window. A slow-burn ticket says 'the "
                      "budget is still burning'; the detection times are in the page columns.")
    pages = [n for n in sent if n["severity"] == "page"]
    noise = [n for n in sent if n["incident"] is None]
    real_pages = share(sum(1 for n in pages if n["incident"]), len(pages))
    paged = sorted({n["incident"] for n in pages if n["incident"]})
    ticket_only = sorted({n["incident"] for n in sent if n["incident"]} - set(paged))
    show.table([
        ["threshold on 5 minutes", len(naive), pct(share(len(naive_real), len(naive)), 0),
         "incidents are lost among the noise"],
        ["burn rate, two windows", len(pages), pct(real_pages, 0),
         f"paged: {', '.join(paged)}; ticket only: {', '.join(ticket_only) or 'none'}"],
    ], headers=["design", "pages in 30 days", "inside an incident", "result"])
    # An outage breaks several SLOs at once, and a fast burn trips the slow
    # alert too. Group before a person is notified: one page per incident.
    show.value("notifications", f"{len(sent)} sent, {len(noise)} outside any incident; grouped by "
               f"incident and severity: {len({(n['incident'], n['severity']) for n in sent})}")
    # WHY TWO WINDOWS. The fast-burn page of incident A, with and without its
    # short window: how long does it keep firing after the API has recovered?
    target, end = slos["availability"]["target"], INCIDENTS[0]["end"]
    for label, rule in (("5 min short window", fast), ("long window alone", dict(fast, short_window_min=60))):
        firing = burn_firing(series["availability"], target, rule, floor_events)
        show.value(label, f"the page clears {elapsed(next(i for i in range(end, N) if not firing[i]) - end)} "
                   "after incident A ends")
    # WHY A FLOOR OF BAD EVENTS. ONE failed request as a burn rate of the
    # availability SLO: (1 / requests in the hour) / (1 - target).
    quietest = max(1, min(window(valid_s, b, PER_HOUR) for b in range(PER_HOUR, N)))
    hours = (("a busy hour", 240), ("a night hour", 18), ("the quietest hour", quietest))
    rates = ", ".join(f"{(1 / n) / (1 - target):.1f} in {label} ({n} requests)" for label, n in hours)
    alone = int(1 / (burn_threshold(fast) * (1 - target)))     # 1 bad of n is at or over the line up to this n
    over = " and ".join(label for label, n in hours if n <= alone) or "none of these three"
    show.note(f"One failed request is a burn rate of {rates}. The fast page needs {burn_threshold(fast):.1f}, "
              f"which one failure reaches alone in an hour of {alone} requests or fewer: here {over}. The "
              f"floor of {floor_events} bad events in the long window prevents that page.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Alerts someone can act on, and the one that fires too often")
    # Every alert in data/04_slo_policy.json is checked against four rules:
    #   * it has an OWNER, a RUNBOOK and a DASHBOARD link, or it may not page;
    #   * a page is about a SYMPTOM (customers lack usable replies). A cause,
    #     such as "a 429 happened", belongs on the dashboard;
    #   * it is tied to an SLO, so its threshold has a reason;
    #   * its record is reviewed: how often did it fire, and was it real?
    signal = {"attempts_429": [sum(r["statuses"].count(429) for r in b) for b in by_bucket],
              "refusals": [sum(r["class"] == "refused" for r in b) for b in by_bucket]}
    record = {"error_rate_5m": naive, "slo_burn_page": [n["t"] for n in pages],
              "slo_burn_ticket": [n["t"] for n in sent if n["severity"] == "ticket"]}
    table, review = [], {}
    for rule in POLICY["alert_rules"]:
        if rule["signal"] in signal:
            record[rule["name"]] = notifications([v >= rule["threshold"] for v in signal[rule["signal"]]], quiet=6)
        fired = record.get(rule["name"])
        real = share(sum(1 for b in fired if incident_at(b)), len(fired)) if fired else None
        missing = [field for field in ("owner", "runbook", "dashboard") if not rule[field]]
        problems = ["no " + "/".join(missing)] if missing else []
        problems += ["cause"] if rule["kind"] == "cause" and rule["severity"] == "page" else []
        problems += [] if rule["slo"] else ["no SLO"]
        noisy = bool(fired) and len(fired) > 2 * DAYS / 7 and real < 0.5      # over 2 a week, mostly not real
        problems += ["noisy"] if noisy else []
        review[rule["name"]] = ("keep" if not problems else
                                "panel, no page" if noisy or "cause" in problems else "fix first")
        table.append([rule["name"], rule["severity"], "-" if fired is None else len(fired),
                      "-" if real is None else pct(real, 0), "; ".join(problems) or "none", review[rule["name"]]])
    show.table(table, headers=["alert", "severity", "sent", "real", "problems", "verdict"])
    noisiest = max(record, key=lambda name: len(record[name]))
    met_429 = [r for r in users if 429 in r["statuses"]]
    show.say(f"""
        {noisiest} is the alert that fires too often: {len(record[noisiest])} pages
        in a month, while {pct(share(sum(r["error"] is None for r in met_429), len(met_429)), 0)}
        of the requests that met a 429 still got their reply through a retry.
        When retries are not enough, the burn alert of step 7 pages. An alert
        earns its page by its record: review it every month and demote what
        people have learned to ignore.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. A dashboard that answers: us, the model, a tool or the traffic?")
    # A page says THAT customers are affected. The dashboard must say WHERE to
    # look, so its rows are questions in on-call order (data/04_dashboard.json).
    table = []
    for row in DASHBOARD["rows"]:
        table.append([row["question"].upper(), ""])
        table += [["  " + panel["title"], panel["aggregation"]] for panel in row["panels"]]
    show.table(table, headers=["row / panel", "aggregation"])
    # The panels for each incident and for the same hours a week earlier, read by triage().
    table, snapshots = [], {}
    for incident in INCIDENTS:
        now = panels(by_bucket, incident["start"], incident["end"])
        before = panels(by_bucket, incident["start"] - 7 * PER_DAY, incident["end"] - 7 * PER_DAY)
        snapshots[incident["id"]] = (now, before, triage(now, before))
        table.append([incident["id"], f"{now['requests'] / before['requests']:.1f}x",
                      pct(now["share_429"], 1), pct(now["lowest_headroom"], 0), pct(now["share_5xx"], 1),
                      pct(now["max_tokens_share"], 1), pct(now["tool_error_share"], 1),
                      f"{now['tool_p95']:.1f} s", "/".join(now["prompts"]), snapshots[incident["id"]][2],
                      "yes" if snapshots[incident["id"]][2] == incident["cause"] else "NO"])
    show.table(table, headers=["inc.", "traffic", "429", "headroom", "5xx/529", "max_tokens",
                               "tool err", "tool p95", "prompt", "rule says", "right?"])
    show.note("Simulated panels. In a real incident two rows can light up at once; the order "
              "of the rule is a starting point for the person, not a verdict.")

    # A MODEL IN THE LOOP, in the one place it helps: wording. Detection and
    # triage stay in code, so they behave at 3 a.m. as they did in the test.
    # The model words the page for incident A, and code checks it twice: the
    # suspect must match the rule, and every percentage must be in its input.
    # Neither check reads the reasoning of the sentence (see the note below).
    now, before, verdict = snapshots["A"]
    snapshot = {label: f"{pct(now[key], 1)} (same hours last week: {pct(before[key], 1)})" for key, label in (
        ("share_429", "api_attempts_rate_limited_429"), ("share_5xx", "api_attempts_server_error_5xx_or_529"),
        ("max_tokens_share", "replies_cut_off_at_max_tokens"), ("tool_error_share", "calendar_tool_errors"))}
    snapshot["requests"] = f"{now['requests']} (same hours last week: {before['requests']})"
    snapshot["prompt_version"] = f"{'/'.join(now['prompts'])} (last week: {'/'.join(before['prompts'])})"
    show.data(snapshot, label="panel values sent to the model")
    system = ("You write the first lines of an on-call page for the software team of a bicycle "
              "workshop, from dashboard panel values for the alert window and for the same hours "
              "one week earlier. Name the most likely suspect: traffic (our own load or rate "
              "limit), tool (the calendar lookup), model (the model API) or us (our own change). "
              "Explain it with that suspect's numbers and do not suggest a second cause. "
              "Use only numbers from the input. Reply with JSON only: "
              '{"suspect": "...", "summary": "one sentence", "first_check": "one sentence"}')
    scripted = json.dumps({
        "suspect": "model",
        "summary": f"{pct(now['share_5xx'], 1)} of API attempts ended in a server error, against "
                   f"{pct(before['share_5xx'], 1)} one week earlier, at normal traffic.",
        "first_check": "Open the model row of the dashboard and the provider's status page.",
    })
    reply = chat([{"role": "user", "content": json.dumps(snapshot, indent=1)}], system=system,
                 output_schema=PAGE_SCHEMA, max_tokens=400, effort="low", offline=scripted)
    page = parse_page(reply.text)
    show.value("this call", f"stop_reason={reply.stop_reason} ({current_provider()} back end)")
    invented = [p for p in PERCENT.findall(page["summary"]) if p not in json.dumps(snapshot)] if page else []
    if page is None:
        show.note("The reply was not usable JSON. The page falls back to a fixed template.")
    elif page["suspect"] != verdict or invented:
        show.note(f"Model text rejected: suspect '{page['suspect']}' against the rule's '{verdict}', "
                  f"percentages not in the input: {invented or 'none'}. The template is used.")
        page = None
    page = page or {"summary": f"Server errors on {pct(now['share_5xx'], 1)} of API attempts.",
                    "first_check": "Open the dashboard row for this suspect."}
    alert = next((n["alert"] for n in pages if n["incident"] == "A"), "availability fast")
    show.say(f"""
        PAGE: {alert} burn, {POLICY['feature']}. Suspect: {verdict}.
        {page['summary']} First check: {page['first_check']}
    """)
    show.note("The two checks cover the suspect and the percentages, not the reasoning of the sentence. A "
              "model can still add a cause the panels do not show, such as rate limits beside a 429 share of "
              f"{pct(now['share_429'], 1)}. Read the panels before acting on the sentence.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. Where each field comes from in Claude's API and tools")
    # The documented places to read each fact the event table needs (see SOURCES).
    show.table([
        ["reply or no reply", "HTTP status + error.type: 429 rate_limit_error, 500 api_error,"],
        ["", "504 timeout_error, 529 overloaded_error"],
        ["", "in a stream: an `error` event can arrive AFTER the HTTP 200"],
        ["every attempt", "the SDK retries up to two times by default (max_retries) and follows"],
        ["", "x-should-retry and retry-after; it does not retry an error in a stream"],
        ["why the reply ended", "stop_reason: end_turn, max_tokens, stop_sequence, tool_use,"],
        ["", "pause_turn, refusal, model_context_window_exceeded"],
        ["a refusal", "HTTP 200, stop_reason refusal, stop_details.category / .explanation"],
        ["format", "output_config.format (json_schema); not guaranteed on a refusal or"],
        ["", "a max_tokens stop, so validate the reply all the same"],
        ["time to first token", "your own clock on the stream: from sending the request to the first"],
        ["", "content_block_delta of type text_delta (thinking_delta can come first)"],
        ["cost", "the usage block of the reply (lesson 11.3)"],
        ["which request", "request-id response header; request_id in an error body"],
        ["rate-limit headroom", "anthropic-ratelimit-{requests,tokens,input-tokens,output-tokens}"],
        ["", "-{limit,remaining,reset} response headers"],
        ["provider incidents", "status.claude.com"],
    ], headers=["what the log needs", "where to read it"])
    # Four final outcomes of an API call (HTTP status, error type, stop_reason)
    # put through the same classify() as the simulated month.
    table = []
    for label, status, error, stop_reason, note in (
            ("declined by a safety classifier", 200, None, "refusal", "stop_details says why"),
            ("overloaded, retries exhausted", 529, "overloaded_error", None, ""),
            ("stream began with 200, then an error event", 200, "overloaded_error", None, "a 200 with no reply"),
            ("first model refused, a fallback model answered", 200, None, "end_turn", "count the refusal too")):
        outcome = classify({"probe": False, "statuses": [status], "error": error,
                            "stop_reason": stop_reason, "tool_ok": True, "format_ok": True})
        table.append([label, status, stop_reason or error, outcome, note])
    show.note("RECORDED EXAMPLES (illustrative, not a measurement)")
    show.table(table, headers=["outcome", "HTTP", "stop_reason or error", "class", "note"])
    # The last row: a refused request can be retried on another model, by you
    # or inside one API call with the `fallbacks` request field (a beta, header
    # server-side-fallback-2026-07-01). The customer then gets an answer. The
    # refusal shows as a `fallback` content block (its `trigger` carries the
    # refusal category), and usage.iterations lists every attempt: a `message`
    # entry for the model that declined, then a `fallback_message` entry for
    # the model that answered, which the top-level `model` field also names.
    # Count refusals for the refusal panel from the `fallback` blocks. Sticky
    # routing can send a later turn straight to the fallback model, and that
    # turn has a `fallback_message` entry although no model declined.
    # Billing: a refusal before any output is billed for the categories bio,
    # frontier_llm and reasoning_extraction, not for the others or a null one
    # (the documentation says this list may change).
    # CLAUDE CODE exports the same facts through OpenTelemetry (set
    # CLAUDE_CODE_ENABLE_TELEMETRY=1 and OTEL_LOGS_EXPORTER; lesson 11.1). Its
    # `ttft_ms` is the time to the first event of the response stream, which
    # arrives before the first token.
    show.say("""
        Claude Code reports these outcomes as OpenTelemetry events:
        claude_code.api_request (duration_ms, ttft_ms, cost_usd),
        claude_code.api_error (status_code, attempt), claude_code.api_refusal
        and claude_code.api_retries_exhausted. An api_error event is sent once,
        after Claude Code gives up on a request; the retries before it are not
        logged. Its `attempt` count starts again from 1 when Claude Code
        re-issues a request after a streaming failure. To tell a session that
        recovered from one that stalled, group the events by session.id and
        look for a later api_request event after the error.
    """)

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure in your own system")
    # The sheet is the whole agreement in one file: what is counted, the
    # targets, the thresholds that follow from them and the alert review.
    ceiling = POLICY["cost_ceiling_usd_per_task"]
    sheet = {
        "feature": POLICY["feature"], "window_days": DAYS, "event_table": EVENT_TABLE,
        "slos": [dict(slo, measured=round(sli[name], 5), budget_used=round(bad[name] / budget[name], 3))
                 for name, slo in slos.items()],
        "cost_per_completed_task_usd": {"measured": round(cost_per_task, 6), "ceiling": ceiling},
        "burn_alerts": [dict(rule, burn_rate=round(burn_threshold(rule), 1)) for rule in POLICY["burn_alerts"]],
        "min_bad_events": floor_events, "alert_review": review,
    }
    (OUTPUT / "slo_sheet.json").write_text(json.dumps(sheet, indent=2), encoding="utf-8")
    show.table([
        ["bad share in a quiet week", pct(floor), "the target must leave room above it"],
        ["requests in the quietest hour", quietest, "the floor of bad events for ratio alerts"],
        ["pages that were real", f"{pct(real_pages, 0)} (naive alert: "
         f"{pct(share(len(naive_real), len(naive)), 0)})", "review monthly, demote the noise"],
        ["time from first bad event to page",
         f"{min(delays)} to {max(delays)} min" if delays else "no page was sent", "the price of the long window"],
        ["cost per completed task", f"${cost_per_task:.5f} (ceiling ${ceiling})",
         "over the ceiling: open a ticket" if cost_per_task > ceiling else "a ticket when it crosses"],
        *([f"budget left: {name}", pct(1 - bad[name] / budget[name], 0),
           "budget remains: changes may ship" if bad[name] <= budget[name] else "overspent: reliability work first"]
          for name in slos),
    ], headers=["measure", "in this simulated month", "what it decides"])
    show.value("written", (OUTPUT / "slo_sheet.json").relative_to(ROOT).as_posix())

    show.takeaways([
        "Write the event table first: every way a request can end is good, bad or not "
        "counted for each SLI. A refusal, a max_tokens stop and an invalid format are HTTP "
        "200 and unsuccessful; a retried 429 that succeeded is good and costs latency.",
        "State an SLI with its numerator and denominator, latency as percentiles on usable "
        "replies, and cost per completed task next to cost per request.",
        "Burn rate = bad share / (1 - target). Thresholds follow from the budget share you "
        "accept per window: 2% in 1 hour of a 30-day window is 14.4.",
        "Page on a fast burn of an SLO, open a ticket on a slow one, require two windows and "
        "a floor of bad events, and give every alert an owner, a runbook and a dashboard.",
        "Lay the dashboard out as questions (traffic, model, tool, us). Keep detection in "
        "code and let a model only word the result, with its numbers checked.",
    ])

    # TRY THIS
    # --------
    # 1. In data/04_slo_policy.json set the task_success target to 0.98. Read
    #    step 5 (budget used) and step 7 (which alerts fire now).
    # 2. Change "refused" to ("good", "good", "-") in EVENT_TABLE, as a team would
    #    that treats every refusal as correct. Which lines of steps 3 and 5 move?
    # 3. Raise CAPACITY from 60 to 120 (a higher rate limit). Which incident is no
    #    longer paged in step 7, and why does the rule of step 9 now call it "unclear"?
    # 4. Change incident B's "out_mean" from 232 to 205 (a smaller regression).
    #    Does the slow-burn ticket still open? Lesson 11.5 covers what stays under it.


if __name__ == "__main__":
    run_lesson(main)
