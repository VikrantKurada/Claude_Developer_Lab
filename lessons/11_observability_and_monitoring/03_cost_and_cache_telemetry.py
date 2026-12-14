"""
Lesson 11.3: Where the money goes - cost and cache telemetry, budget burn and runaway runs

WHAT YOU WILL LEARN
-------------------
* How to turn the `usage` block of every reply into cost metrics per route,
  tenant and model, and which facts must never become a metric label.
* Why cost per completed task, tracked per day, shows a regression that cost
  per request hides.
* How to watch the cache read ratio by hour, find the hour a deploy silently
  broke the cache, and name the cause from meters, a deploy log and hashes.
* How to project month-end spend against a budget, and why a burn-rate alert
  fires a day or two before the projection does.
* How to catch a runaway agent run and a leaked key: two different detectors,
  fed by two different sources of usage data.

WHY IT MATTERS
--------------
A bill is one number that arrives too late. Spoke & Sprocket's software team
had a budget of 5,000 dollars for the month and, on day 21, a projection well
above it. Four different things had gone wrong, each in a different place, and
the total could not tell them apart: a tool change that made bookings take more
turns, a prompt change that switched the cache off, an agent run that looped
150 times, and a key that someone else was using. The evidence was there all
along, in the `usage` block of every reply and in the provider's usage report.
This lesson builds the metrics that name each problem within hours.

HOW TO RUN
----------
    python run.py 11.3                    steps 1-10 are a simulator; step 11 asks your local model
    python run.py 11.3 --offline          everything scripted, the same output every run
    python run.py 11.3 --provider claude  step 11 makes one small Claude call

All traffic, token counts and dollar figures come from a seeded simulator and
made-up data files. They are not measurements of Claude. Prices come from
lab/pricing.py. Lesson 1.6 reads one usage log for cost drivers, lesson 1.7
places cache breakpoints, lesson 14.1 forecasts cost and lesson 14.3 enforces
budgets per tenant; this lesson is the monitoring in between.

WORDS USED
----------
meter           one token count in `usage` (input, cache write, cache read, output).
route           one kind of traffic: a feature or a job, here five of them.
tenant          a customer of a shared system; here the four branches of the workshop.
label           a name=value pair on a metric, such as route="booking".
series          one stream of numbers: a metric name plus one combination of label values.
cardinality     how many series a metric has. Every new label value adds some.
counter         a metric that only goes up (tokens, dollars, requests); you read its rate.
histogram       a metric that counts values into fixed buckets (cost per run).
cache read ratio  cache-read tokens divided by all prompt tokens of the same requests.
burn rate       actual spend in a window divided by the budgeted spend for that window.
runaway run     one agent run that keeps taking turns and spending without finishing.
sigma           the standard deviation: the usual spread of values around their mean.
robust score    distance from the median in units of the MAD (the median distance
                from the median), here on the log of cost. Above 3.5 is the usual cut.
p99             the 99th percentile: 99 of 100 values are at or below it.
reconciliation  comparing your own telemetry total with the provider's report.
"""

import hashlib
import json
import math
import random
import statistics
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import chat, estimate_tokens, pricing, run_lesson, show  # noqa: E402

# SOURCES (product facts in this lesson come from these pages, read in December 2026)
# -------
# https://platform.claude.com/docs/en/api/messages/create            (the `usage` object)
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching
# https://platform.claude.com/docs/en/build-with-claude/cache-diagnostics
# https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api
# https://platform.claude.com/docs/en/manage-claude/usage-cost-api    (the legacy report endpoints)
# https://platform.claude.com/docs/en/api/rate-limits                 (spend limits and their errors)
# https://platform.claude.com/docs/en/manage-claude/workspaces  and  /spend-limits-api
# https://platform.claude.com/docs/en/managed-agents/budgets
# https://code.claude.com/docs/en/costs  and  /monitoring-usage  and  /commands  and  /cli-reference
# https://code.claude.com/docs/en/agent-sdk/cost-tracking
# Prices and model ids come from lab/pricing.py, never from this file.

DATA = Path(__file__).resolve().parent / "data"

BUDGET = json.loads((DATA / "03_budget.json").read_text(encoding="utf-8"))
DEPLOYS = json.loads((DATA / "03_deploy_log.json").read_text(encoding="utf-8"))["deploys"]
UNTRACKED = json.loads((DATA / "03_untracked_usage.json").read_text(encoding="utf-8"))["data"]

MONTH_DAYS = BUDGET["month_days"]
LAST_DAY = 21                 # the telemetry covers days 1 to 21 of the month, every hour
CACHE_TTL = "5m"              # lifetime of a cache entry; "1h" costs more to write (lesson 1.7)
TENANTS = ("harbour", "station", "north", "online")

# How a day's traffic spreads over the 24 hours (busy by day, quiet at night), for every route.
SHAPE = [0.2, 0.1, 0.1, 0.1, 0.1, 0.2, 0.5, 1.5, 3, 5, 6, 6.5, 6, 6.5, 7, 6.5, 6, 5, 4, 3, 2, 1.2, 0.7, 0.4]
SHAPE = [weight / sum(SHAPE) for weight in SHAPE]

# Model ids come from the price table, one per tier, and are never typed here.
OPUS, SONNET, HAIKU = (next(m for m in pricing.MODELS if tier in m) for tier in ("opus", "sonnet", "haiku"))

# The five routes. Tokens per request: `prefix` (the cached start of the prompt),
# `fresh` (the uncached rest), `out` (the reply). `per_day` counts requests (tasks
# for booking, runs for parts_agent); `share` splits them over the four tenants.
ROUTES = {
    "desk_triage": dict(model=HAIKU, key="apikey_example_desk", service="desk-service",
                        prefix=0, fresh=600, out=12, per_day=14000, share=(0.40, 0.30, 0.20, 0.10)),
    "desk_chat": dict(model=SONNET, key="apikey_example_desk", service="desk-service",
                      prefix=6200, fresh=350, out=280, per_day=14000, share=(0.40, 0.30, 0.20, 0.10)),
    "booking": dict(model=SONNET, key="apikey_example_booking", service="booking-service",
                    prefix=0, fresh=900, out=120, per_day=3000, share=(0.35, 0.35, 0.25, 0.05)),
    "parts_agent": dict(model=OPUS, key="apikey_example_parts", service="parts-agent",
                        prefix=9000, fresh=150, out=380, per_day=420, share=(0.20, 0.15, 0.10, 0.55)),
    "invoice_batch": dict(model=SONNET, key="apikey_example_backoffice", service="backoffice-jobs",
                          prefix=0, fresh=3000, out=500, per_day=600, share=(0.30, 0.30, 0.25, 0.15), batch=True),
}
METERS = ("requests", "input", "cache_read", "cache_write", "output", "started", "done", "cost")


def usd(value, digits=2):
    return f"${value:,.{digits}f}"


def pct(value):
    return f"{100 * value:.1f}%"


def short(model):
    return model.removeprefix("claude-")


# ---- The simulator: 21 days of hourly telemetry with planted problems ----

def make_cell(day, hour, route, tenant, **meters):
    """One hour of one route for one tenant: the summed meters and their cost.
    This is what a metrics store holds after it has added up the counter
    increments of step 2. The cost uses the price of the cell's OWN model."""
    spec = ROUTES[route]
    cell = {"day": day, "hour": hour, "route": route, "tenant": tenant, "model": spec["model"],
            "key": spec["key"], "tier": "batch" if spec.get("batch") else "standard"}
    cell.update({meter: meters.get(meter, 0) for meter in METERS[:-1]})
    # long_prompt=False: these are sums of many short prompts, not one long one.
    cell["cost"] = pricing.cost_usd(
        spec["model"], input_tokens=cell["input"], output_tokens=cell["output"],
        cache_write_tokens=cell["cache_write"], cache_read_tokens=cell["cache_read"],
        cache_ttl=CACHE_TTL, batch=bool(spec.get("batch")), long_prompt=False)
    return cell


def plain(route, n):
    """The meters every request of a route has: n requests, their fresh input and output."""
    return dict(requests=n, input=n * ROUTES[route]["fresh"], output=n * ROUTES[route]["out"])


def agent_run(turns, result_tokens):
    """Meters of one parts-agent run. Every turn re-reads the cached prefix and
    the whole history, and writes the newest tool result to the cache, so the
    prompt of turn k holds k-1 earlier results: cost grows with turns SQUARED."""
    return dict(plain("parts_agent", turns), cache_write=result_tokens * turns,
                cache_read=ROUTES["parts_agent"]["prefix"] * turns + result_tokens * turns * (turns - 1) // 2)


def simulate():
    """Returns (cells, runs). Planted, for the detectors of this lesson to find:
    day 15 10:00  booking tasks need more turns and fail more often;
    day 18 14:10  the desk_chat prefix changes on every request;
    day 20        two parts-agent runs loop (150 and 38 turns).
    The fourth problem, a key used by someone else, is NOT in here: the
    workshop's own services never sent those requests (step 9)."""
    rng = random.Random(1103)
    cells, runs = [], []

    def spread(when, route, **meters):
        for tenant, share in zip(TENANTS, ROUTES[route]["share"]):
            cells.append(make_cell(*when, route, tenant, **{name: value * share for name, value in meters.items()}))

    for when in ((day, hour) for day in range(1, LAST_DAY + 1) for hour in range(24)):
        volume = {route: spec["per_day"] * SHAPE[when[1]] * rng.uniform(0.94, 1.06) for route, spec in ROUTES.items()}
        spread(when, "desk_triage", **plain("desk_triage", volume["desk_triage"]))

        # desk_chat reads its 6,200-token prefix from the cache when a request
        # with the same prefix started within the entry's lifetime. With n
        # requests an hour arriving at random, that chance is 1 - e^(-n * minutes / 60).
        n = volume["desk_chat"]
        hit = 1 - math.exp(-n * (60 if CACHE_TTL == "1h" else 5) / 60)
        broken = 0.0 if when < (18, 14) else 5 / 6 if when == (18, 14) else 1.0
        reads = n * (1 - broken) * hit
        spread(when, "desk_chat", **plain("desk_chat", n), cache_read=reads * ROUTES["desk_chat"]["prefix"],
               cache_write=(n - reads) * ROUTES["desk_chat"]["prefix"])

        # booking: one task (a customer trying to book) takes several requests.
        tasks, bad = volume["booking"], when >= (15, 10)
        spread(when, "booking", **plain("booking", tasks * (4.2 if bad else 3.0)), started=tasks,
               done=tasks * ((0.71 if bad else 0.92) + rng.uniform(-0.02, 0.02)))

        # parts_agent: one cell per run, so runs can be studied one by one.
        planted = {(20, 11): 150, (20, 15): 38}.get(when)
        for index in range(round(volume["parts_agent"]) + (1 if planted else 0)):
            loops = bool(planted) and index == 0
            turns = planted if loops else rng.choices(range(3, 15), weights=[4, 8, 12, 14, 14, 12, 10, 8, 6, 5, 4, 3])[0]
            tenant = "online" if loops else rng.choices(TENANTS, weights=ROUTES["parts_agent"]["share"])[0]
            done = 0 if loops else int(rng.random() < 0.95)
            cell = make_cell(*when, "parts_agent", tenant, started=1, done=done,
                             **agent_run(turns, 6000 if loops else 1200))
            cells.append(cell)
            runs.append({"run_id": f"run-{when[0]:02d}-{len(runs):05d}", "trace_id": f"{rng.getrandbits(64):016x}",
                         "day": when[0], "turns": turns, "cost": cell["cost"],
                         "repeats": turns - 3 if loops else rng.choice((0, 0, 0, 1))})

        if when[1] == 2:        # the nightly invoice summaries go through the Batches API
            spread(when, "invoice_batch", **plain("invoice_batch", ROUTES["invoice_batch"]["per_day"] * rng.uniform(0.94, 1.06)))
    return cells, runs


def roll(cells, *by):
    """Sum the meters of `cells`, grouped by the fields in `by`. A dashboard
    query does the same: sum(cost_usd_total) by (route, day)."""
    groups = {}
    for cell in cells:
        slot = groups.setdefault(tuple(cell[field] for field in by), dict.fromkeys(METERS, 0))
        for meter in METERS:
            slot[meter] += cell[meter]
    return groups


def read_ratio(m):
    """Cache read ratio by tokens: of all prompt tokens, the share read from
    the cache. The prompt is the SUM of the three input meters."""
    prompt = m["input"] + m["cache_read"] + m["cache_write"]
    return m["cache_read"] / prompt if prompt else 0.0


# ---- Step 2: from one reply to metric points ----

LABELS = ("route", "tenant", "model")      # bounded: a known, short list of values each


def metric_points(event):
    """The counter increments one finished request causes, as (counter, extra
    label, value). Every point also carries the LABELS of the event; nothing
    else in the event becomes a label."""
    usage = event["usage"]
    split = usage.get("cache_creation") or {}
    points = [
        ("requests_total", "", 1),
        ("tokens_total", "type=input", usage.get("input_tokens", 0)),
        ("tokens_total", "type=cache_read", usage.get("cache_read_input_tokens", 0)),
        ("tokens_total", "type=cache_write_5m", split.get("ephemeral_5m_input_tokens", 0)),
        ("tokens_total", "type=cache_write_1h", split.get("ephemeral_1h_input_tokens", 0)),
        ("tokens_total", "type=output", usage.get("output_tokens", 0)),
        # Thinking is already INSIDE output_tokens and billed there. It gets a
        # counter of its own so its share can be watched; never add it to cost.
        ("thinking_tokens_total", "", (usage.get("output_tokens_details") or {}).get("thinking_tokens", 0)),
        ("cost_usd_total", "", round(pricing.cost_of_usage(event["model"], usage), 6)),
    ]
    return [point for point in points if point[2]]


# ---- Steps 5 and 6: cache state per hour, and prefix fingerprints ----

def cache_state(m, baseline):
    """Name what the three input meters of one hour say about the cache."""
    if read_ratio(m) >= baseline - 0.10:
        return "as usual"
    if m["requests"] < 60:                       # under 5 requests per 5 minutes
        return "lull: entries expire"
    # Writes far above reads: the prefix is new on (nearly) every request.
    return "WRITE STORM" if m["cache_write"] > 4 * m["cache_read"] else "reads down"


DESK_TOOLS = [{"name": name, "description": does, "input_schema": {"type": "object", "properties": {
    field: {"type": "string"} for field in fields}}} for name, does, fields in (
    ("find_slot", "Free repair slots at a branch on a day.", ("branch", "day")),
    ("catalogue_lookup", "Price and stock of one part.", ("part",)))]


def desk_request(template, now, question):
    """The desk_chat request for one question, built the way the service does."""
    blocks = [block.strip() for block in template.split("\n\n") if block.strip()]
    system = [{"type": "text", "text": block.replace("{now}", now)} for block in blocks]
    system[-1]["cache_control"] = {"type": "ephemeral"}       # the cache breakpoint (lesson 1.7)
    return {"model": ROUTES["desk_chat"]["model"], "tools": DESK_TOOLS, "system": system,
            "messages": [{"role": "user", "content": question}]}


def fingerprint(request):
    """Hash the prefix segment by segment, in the order the cache sees it: tools,
    then system. The model comes first because a cache entry belongs to one
    model. Hashes and sizes can be logged where the text may not be (lesson 11.2)."""
    parts = [("model", request["model"])]
    parts += [(f"tools[{i}]", json.dumps(tool, sort_keys=True)) for i, tool in enumerate(request["tools"])]
    parts += [(f"system[{i}]", block["text"]) for i, block in enumerate(request["system"])]
    return [(name, hashlib.sha256(text.encode("utf-8")).hexdigest()[:10], estimate_tokens(text))
            for name, text in parts]


def first_difference(a, b):
    """The first segment whose hash differs, and the tokens from there to the
    breakpoint. With a single breakpoint the WHOLE prefix then misses, tools
    included: a cache entry exists only where a breakpoint wrote one, and its
    hash covers everything before it. The count says where the change sits."""
    for index, ((name, hash_a, _), (_, hash_b, _)) in enumerate(zip(a, b)):
        if hash_a != hash_b:
            return name, sum(tokens for _, _, tokens in b[index:])
    return None, 0


def suspect_deploy(route, day, hour):
    """The last deploy of the route's service in the 24 hours before a change."""
    found = None
    for deploy in DEPLOYS:
        at = (deploy["day"] - 1) * 24 + int(deploy["time"][:2])
        if deploy["service"] == ROUTES[route]["service"] and 0 <= (day - 1) * 24 + hour - at < 24:
            found = deploy
    return found


# ---- Steps 8 and 9: outliers among runs, and the provider's view per key ----

def robust_scores(values, cut=3.5):
    """Modified z-score on log10(value): 0.6745 * (x - median) / MAD, where MAD
    is the median distance from the median. Both barely move when one value is
    huge, so an outlier cannot hide itself or its neighbour. The log is there
    because cost per run is skewed. Also returns the value where a score = `cut`."""
    logs = [math.log10(value) for value in values]
    middle = statistics.median(logs)
    mad = statistics.median(abs(x - middle) for x in logs)
    return [0.6745 * (x - middle) / mad for x in logs], 10 ** (middle + cut * mad / 0.6745)


def usage_row(day, key, model, tier, m):
    """Simulator meters in the row shape of the usage report (group abbreviated)."""
    writes = {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 0}
    writes[f"ephemeral_{CACHE_TTL}_input_tokens"] = round(m["cache_write"])
    return {"starting_at": f"2026-11-{day:02d}T00:00:00Z", "ending_at": f"2026-11-{day + 1:02d}T00:00:00Z",
            "group": {"api_key_id": key, "model": model, "service_tier": tier},
            "usage": {"uncached_input_tokens": round(m["input"]), "cache_creation": writes,
                      "cache_read_input_tokens": round(m["cache_read"]), "output_tokens": round(m["output"]),
                      "requests": round(m["requests"])}}


def row_cost(row):
    """List-price cost of one usage row, from the lab's price table."""
    usage, group = row["usage"], row["group"]
    return pricing.cost_usd(
        group["model"], input_tokens=usage["uncached_input_tokens"], output_tokens=usage["output_tokens"],
        cache_write_tokens=usage["cache_creation"]["ephemeral_5m_input_tokens"],
        cache_write_1h_tokens=usage["cache_creation"]["ephemeral_1h_input_tokens"],
        cache_read_tokens=usage["cache_read_input_tokens"],
        batch=group.get("service_tier") == "batch", long_prompt=False)


def key_days(rows):
    """{key: {day: {"cost", "models", "read", "prompt"}}} from usage rows."""
    table = {}
    for row in rows:
        usage = row["usage"]
        slot = table.setdefault(row["group"]["api_key_id"], {}).setdefault(
            int(row["starting_at"][8:10]), {"cost": 0.0, "models": set(), "read": 0, "prompt": 0})
        slot["cost"] += row_cost(row)
        slot["models"].add(row["group"]["model"])
        slot["read"] += usage["cache_read_input_tokens"]
        slot["prompt"] += (usage["uncached_input_tokens"] + usage["cache_read_input_tokens"]
                           + sum(usage["cache_creation"].values()))
    return table


def key_verdict(days, today, baseline_days):
    """Compare one key's day with its own recent past, then read the SHAPE of
    the change. The size says something is off; the shape says what."""
    empty = {"cost": 0.0, "models": set(), "read": 0, "prompt": 0}
    now = days.get(today, empty)
    past = [days.get(day, empty) for day in baseline_days]
    highest = max(p["cost"] for p in past)
    new_models = now["models"] - set().union(*(p["models"] for p in past))
    share_now = now["read"] / now["prompt"] if now["prompt"] else 0.0
    past_prompt = sum(p["prompt"] for p in past)
    share_past = sum(p["read"] for p in past) / past_prompt if past_prompt else 0.0
    # A floor of $1 under the median avoids dividing by zero for an idle key.
    times_median = now["cost"] / max(statistics.median(p["cost"] for p in past), 1.0)
    if times_median < 3:
        verdict = "normal"
    elif new_models:
        verdict = "UNKNOWN CALLER (new model)"
    elif share_past - share_now > 0.3:
        verdict = "cache break (step 5)"
    elif now["cost"] <= 1.2 * highest:
        verdict = "periodic job (seen before)"
    else:
        verdict = "volume or loop: see runs"
    return {"cost": now["cost"], "times_median": times_median, "times_max": now["cost"] / max(highest, 1.0),
            "new_models": sorted(new_models), "share": f"{share_past:.2f} -> {share_now:.2f}", "verdict": verdict}


# ---- Step 11: the triage note ----

CAUSES = ("cache_break", "task_regression", "runaway_run", "leaked_key", "traffic_growth")
RUNBOOK = {
    "cache_break": "Roll back the prompt change; move the changing value behind the last cache breakpoint.",
    "task_regression": "Compare task traces before and after the deploy; roll back if tool errors rose.",
    "runaway_run": "Stop the run; add a per-run turn and cost cap; file the trace as a regression case.",
    "leaked_key": "Disable the key now, create a new one (lesson 8.7), "
                  "and keep it behind the server-side proxy (lesson 8.6).",
    "traffic_growth": "Confirm with product; update the forecast (lesson 14.1).",
}
TRIAGE_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["alerts"],
    "properties": {"alerts": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["id", "cause", "first_action"],
        "properties": {"id": {"type": "string"}, "cause": {"type": "string", "enum": list(CAUSES)},
                       "first_action": {"type": "string"}}}}},
}


def parse_triage(text, ids):
    """{alert id: (cause, action)} for every well-formed item; nothing else.
    A reply that is not JSON, or an item with an unknown id or cause, is
    dropped: the caller then falls back to the detector's own label."""
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return {}
    items = data.get("alerts") if isinstance(data, dict) else None
    result = {}
    for item in items if isinstance(items, list) else []:
        item = item if isinstance(item, dict) else {}
        ident, cause, action = item.get("id"), item.get("cause"), item.get("first_action")
        if isinstance(ident, str) and ident in ids and cause in CAUSES and isinstance(action, str) and action.strip():
            result[ident] = (cause, " ".join(action.split())[:160])
    return result


def main() -> None:
    show.title("Lesson 11.3: Where the money goes")
    cells, runs = simulate()
    budget = BUDGET["monthly_budget_usd"]

    show.step("1. The invoice view: one number, and the questions it cannot answer")
    # The naive design: nobody looks at cost until the bill. All you have then is a total.
    by_day = roll(cells, "day")
    spent = sum(m["cost"] for m in by_day.values())
    requests = sum(m["requests"] for m in by_day.values())
    linear = spent / LAST_DAY * MONTH_DAYS
    side = "over" if linear > budget else "under"
    show.table([
        ["month to date (day 21 of 30)", usd(spent)],
        ["budget for the month", usd(budget)],
        ["budget used / month elapsed", f"{pct(spent / budget)} / {pct(LAST_DAY / MONTH_DAYS)}"],
        ["straight-line projection for day 30", f"{usd(linear)}  ({usd(abs(linear - budget))} {side})"],
        ["requests / blended cost per request", f"{requests:,.0f} / {usd(spent / requests, 5)}"],
    ], headers=["what the total can tell you", "value"])
    show.note("Simulated telemetry: every figure in this lesson is made up, priced with lab/pricing.py.")
    show.say(f"""
        The projection is {side} budget, and the total cannot say why. Is it more
        customers, or the same customers costing more? Which feature? Since
        when? Will it stop on its own? The blended cost per request mixes a
        12-token triage label with an agent turn that re-reads thousands of
        tokens of history, so it answers none of these. The rest of the lesson
        rebuilds the month from metrics that can.
    """)

    show.step("2. From one reply to metric points - and what must not be a label")
    # Every reply carries a `usage` block. `input_tokens` is only the UNCACHED
    # part of the prompt; the prompt is the sum of the three input meters, and
    # `cache_creation` splits the write meter by lifetime (two prices). When a
    # reply arrives, the service (a) adds its usage to a few COUNTERS and (b)
    # writes one LOG event with the ids. The counters answer "how much, where,
    # since when"; the log event answers "which one".
    event = {
        "route": "desk_chat", "tenant": "harbour", "model": ROUTES["desk_chat"]["model"], "request_id": "req_example_0001",
        "trace_id": "7f3a9c0d2b1e4a55", "conversation_id": "conv-88213", "customer_id": "cust-40417",
        "usage": {"input_tokens": 350, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 6200,
                  "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                  "output_tokens": 280, "output_tokens_details": {"thinking_tokens": 96},
                  "service_tier": "standard"},
    }
    show.data(event["usage"], "usage of one desk_chat reply (illustrative)")
    show.value("labels on every point", " ".join(f"{name}={event[name]}" for name in LABELS))
    show.value("in the log event only", " ".join(
        f"{name}={value}" for name, value in event.items() if name.endswith("_id")))
    show.table([[name, extra or "-", f"+{value}"] for name, extra, value in metric_points(event)],
               headers=["counter", "extra label", "increment"])
    # CARDINALITY. A metrics store keeps one series per combination of label
    # values. A label is safe when its values are a short list you could write
    # down today. An id is not: each new one opens series that never get a 2nd point.
    day10 = roll([c for c in cells if c["day"] == 10], "route", "tenant", "model")
    bounded = len(day10) * 5                                   # x five token types
    per_day = sum(m["requests"] for m in day10.values())
    show.table([
        ["route, tenant, model, token type", f"{bounded}", f"{bounded}", "yes: short and known"],
        ["+ customer_id (about 6,100 a day, made up)", f"{6100 * 5:,}", "grows every day", "no: log field"],
        ["+ request_id (one per request)", f"{per_day * 5:,.0f}", f"{per_day * 5 * MONTH_DAYS:,.0f}", "no: log and trace"],
    ], headers=["labels on tokens_total", "series after 1 day", "after 30 days", "use as label?"])
    show.say("""
        So ids go in the log event and the trace (lesson 11.1), joined to the
        metric by time, route and tenant. Four branches fit in a label. Four
        thousand tenants would not: label the largest few, put the rest under
        "other", and keep per-tenant totals in a billing ledger (lesson 14.3).
    """)

    show.step("3. Where the money goes: by route, by tenant, by model")
    # The same counters, summed three ways. The last columns compare the average
    # day of the first two weeks with the average day since: where did cost move?
    rows = []
    for (route,), m in sorted(roll(cells, "route").items(), key=lambda item: -item[1]["cost"]):
        early = sum(c["cost"] for c in cells if c["route"] == route and c["day"] <= 14) / 14
        late = sum(c["cost"] for c in cells if c["route"] == route and c["day"] > 14) / (LAST_DAY - 14)
        rows.append([route, short(ROUTES[route]["model"]), pct(m["requests"] / requests), usd(m["cost"]),
                     pct(m["cost"] / spent), usd(early), usd(late), f"{100 * (late / early - 1):+.0f}%"])
    show.table(rows, headers=["route", "model", "requests", "cost", "of cost", "$/day d1-14", "d15-21", "change"])
    show.table([[tenant, pct(m["requests"] / requests), usd(m["cost"]), pct(m["cost"] / spent)]
                for (tenant,), m in sorted(roll(cells, "tenant").items(), key=lambda item: -item[1]["cost"])],
               headers=["tenant", "requests", "cost", "of cost"])
    show.value("cost by model", ", ".join(
        f"{short(model)} {pct(m['cost'] / spent)}"
        for (model,), m in sorted(roll(cells, "model").items(), key=lambda item: -item[1]["cost"])))
    show.say("""
        Three things the total hid. desk_triage is a third of the requests and
        almost none of the cost. The online shop sends one request in eight
        and pays nearly a quarter of the bill, because it uses the agent. And
        two routes changed in the third week: desk_chat and booking.
        parts_agent looks calm at this zoom; step 8 looks closer.
    """)

    show.step("4. Cost per completed task, day by day")
    # A request is not what the workshop sells; a BOOKING is. The application
    # counts tasks started and completed (a confirmed slot), and the metric is
    # all spend of the route / completed tasks. Failed tasks stay in: they were paid.
    booking = roll([c for c in cells if c["route"] == "booking"], "day")
    rows = []
    for day in range(12, LAST_DAY + 1):
        m = booking[(day,)]
        rows.append([day, f"{m['requests']:,.0f}", usd(m["cost"]), usd(1000 * m["cost"] / m["requests"]),
                     pct(m["done"] / m["started"]), usd(1000 * m["cost"] / m["done"])])
    show.table(rows, headers=["day", "requests", "cost", "$/1,000 requests", "tasks completed", "$/1,000 completed tasks"])
    before, after = booking[(14,)], booking[(16,)]
    rise = (after["cost"] / after["done"]) / (before["cost"] / before["done"]) - 1
    deploy = suspect_deploy("booking", 15, 10)
    show.say(f"""
        Cost per request did not move at all, so a dashboard built on it stays
        green. Cost per completed booking rose {100 * rise:.0f}% between day 14 and
        day 16: each task takes more requests and fewer of them end in a
        booking. The deploy log has one entry for this service just before:
        day {deploy['day']} {deploy['time']}, "{deploy['change']}". Finding the fault
        is the work of lesson 12.1; the point here is which metric showed it.
    """)

    show.step("5. Cache read ratio by hour: find the hour it broke")
    # desk_chat sends the same 6,200-token prefix on every request, so about
    # 95% of its prompt tokens should be cache reads. At night requests are
    # minutes apart and entries expire, so the alert compares each hour with a
    # BASELINE (the same hour of the last seven days) and skips quiet hours.
    desk = roll([c for c in cells if c["route"] == "desk_chat"], "day", "hour")
    baseline = {hour: statistics.mean(read_ratio(desk[(day, hour)]) for day in range(11, 18)) for hour in range(24)}
    rows, broke_at = [], None
    for hour in range(24):
        m = desk[(18, hour)]
        alert = m["requests"] >= 60 and read_ratio(m) < baseline[hour] - 0.25
        if alert and broke_at is None:
            broke_at = hour
        rows.append([f"{hour:02d}", f"{m['requests']:,.0f}", f"{read_ratio(m):.2f}", f"{baseline[hour]:.2f}",
                     f"{m['cache_write'] / m['requests']:,.0f}", usd(1000 * m["cost"] / m["requests"]),
                     cache_state(m, baseline[hour]) + ("  <-- ALERT" if hour == broke_at else "")])
    show.table(rows, headers=["hour", "requests", "read ratio", "baseline", "write tok/req", "$/1,000 req", "day 18"])
    show.say(f"""
        Hour {broke_at:02d} is the first with enough traffic and a ratio more than
        0.25 under its own baseline. Nothing failed: every request returned a
        good answer with HTTP 200. Only the meters moved: within the hour
        reads fell to zero and every request began to WRITE the whole prefix
        again, at the write price. (Hour {broke_at:02d} itself is mixed: the change
        came during that hour.) The night hours dip too, but they match their
        baseline.
    """)

    show.step("6. From the hour to the cause: deploy log, then prefix hashes")
    # Reads at zero with a write on EVERY request means the prefix is new each
    # time. (A few misses and then normal again would be a cold start: a new
    # model, since an entry belongs to one model, or a quiet spell.) Two cheap
    # checks name the change: the deploy log, and where two requests first differ.
    deploy = suspect_deploy("desk_chat", 18, broke_at)
    show.value("deploy before the break", f"day {deploy['day']} {deploy['time']} {deploy['service']}: {deploy['change']}")
    old = (DATA / "03_desk_prompt_v41.txt").read_text(encoding="utf-8")
    new = (DATA / deploy["prompt_file"]).read_text(encoding="utf-8")
    question = "Can I book a brake bleed at Harbour on Friday?"
    pairs = {
        "v41, two requests 7 s apart": (desk_request(old, "13:58:03", question), desk_request(old, "13:58:10", question)),
        "v42, two requests 7 s apart": (desk_request(new, "14:12:03", question), desk_request(new, "14:12:10", question)),
        # The fix: the old wording, with the time in the user turn, AFTER the breakpoint.
        "fix: time in the user message": (desk_request(old, "", "[14:12:03] " + question),
                                          desk_request(old, "", "[14:12:10] " + question)),
    }
    rows = []
    for label, (first, second) in pairs.items():
        segment, lost = first_difference(fingerprint(first), fingerprint(second))
        rows.append([label, segment or "none: prefixes identical", f"{lost:,}" if segment else "0"])
    show.table(rows, headers=["logged request pair", "first differing segment", "tokens from it to the breakpoint"])
    show.note("Token counts are estimates of the shortened prompt files; the simulator prices 6,200 tokens. "
              "The last column locates the change. It is not the loss: see below.")
    changed = first_difference(*(fingerprint(request) for request in pairs["v42, two requests 7 s apart"]))[0]
    normal_rate = (sum(desk[(d, h)]["cost"] for d in range(1, 15) for h in range(24))
                   / sum(desk[(d, h)]["requests"] for d in range(1, 15) for h in range(24)))
    leak = {when: m["cost"] - m["requests"] * normal_rate for when, m in desk.items() if when >= (18, broke_at)}
    leak_per_day = sum(leak[(19, h)] for h in range(24))
    show.say(f"""
        In v42 the segment {changed} holds the time to the second, so no two
        requests share a prefix. The only breakpoint is at the end of the
        system prompt, and a cache entry is written only there, for the whole
        prefix up to it. So every request misses and WRITES all of it again,
        the unchanged tools included, not just the tokens from the change on.
        From day 18 {broke_at:02d}:00 to the end of day 21 the
        break cost {usd(sum(leak.values()))} more than the same requests at the
        normal rate, about {usd(leak_per_day)} a day.
    """)

    show.step("7. Month-end projection, burn rate, and when each alert would have fired")
    # BURN RATE = spend in a window / budgeted spend for the same window: 1.0
    # means the budget lasts exactly to day 30, 2.0 that it is gone on day 15.
    # Spend has a daily cycle, so an hour's budget is the daily budget times that
    # hour's normal share of a day (from days 1-14); else every afternoon "burns".
    by_hour = roll(cells, "day", "hour")
    hourly = [by_hour[(d, h)]["cost"] for d in range(1, LAST_DAY + 1) for h in range(24)]
    share = [sum(hourly[d * 24 + h] for d in range(14)) / sum(hourly[:14 * 24]) for h in range(24)]
    planned = [budget / MONTH_DAYS * share[t % 24] for t in range(len(hourly))]

    def burn(t, window):
        return sum(hourly[t - window + 1: t + 1]) / sum(planned[t - window + 1: t + 1])

    show.table([[day, usd(sum(hourly[(day - 1) * 24: day * 24])), f"{burn(day * 24 - 1, 24):.2f}",
                 usd(sum(hourly[: day * 24]) / day * MONTH_DAYS)] for day in range(14, LAST_DAY + 1)],
               headers=["day", "spend", "burn rate (24 h)", "straight-line projection"])
    # Three rules, checked every hour from day 8 on. A TWO-WINDOW rule needs a
    # long window (the overspend matters) AND a short one (it is still going on),
    # so a spike that has ended pages nobody. Lesson 11.4 reuses it for error budgets.
    rules = {
        "projection over budget": lambda t: sum(hourly[: t + 1]) / (t + 1) * MONTH_DAYS * 24 > budget,
        "ticket: burn >= 1.2 over 72 h and 6 h": lambda t: burn(t, 72) >= 1.2 and burn(t, 6) >= 1.2,
        "page: burn >= 1.5 over 6 h and 1 h": lambda t: burn(t, 6) >= 1.5 and burn(t, 1) >= 1.5,
    }
    start = 17 * 24 + broke_at
    fired = {name: next((t for t in range(7 * 24, len(hourly)) if rule(t)), None) for name, rule in rules.items()}
    fired["cache read ratio alert (step 5)"] = start
    fired["someone opens the bill (day 21)"] = len(hourly) - 1
    rows = []
    for name, t in sorted(fired.items(), key=lambda item: (item[1] is None, item[1])):
        leaked = sum(value for (d, h), value in leak.items() if t is not None and (d - 1) * 24 + h <= t)
        rows.append([name, "never", "-", "-"] if t is None else
                    [name, f"day {t // 24 + 1} {t % 24 + 1:02d}:00", f"{t - start + 1} h", usd(leaked)])
    show.table(rows, headers=["rule", "fires at", "after the break", "extra desk_chat spend by then"])
    page_at = fired["page: burn >= 1.5 over 6 h and 1 h"]
    page_wait = "does not fire at all" if page_at is None else f"fires {page_at - start + 1} h after the break"
    rate_now = sum(hourly[-24:])
    limit = BUDGET["org_spend_limit_usd"]
    show.table([
        ["straight line (month to date / 21 x 30)", usd(linear)],
        ["month to date + 9 days at the last 24 hours' rate", usd(spent + 9 * rate_now)],
        ["budget runs out at the current rate", f"day {LAST_DAY + (budget - spent) / rate_now:.1f}"],
        [f"own spend limit of {usd(limit, 0)} reached", f"day {LAST_DAY + (limit - spent) / rate_now:.1f}"],
    ], headers=["at the end of day 21", "value"])
    show.say(f"""
        The straight line averages the bad days with the good ones, so it is
        late and too low. The burn-rate page knows nothing about caches, which
        makes it the catch-all for causes nobody predicted; here it
        {page_wait}. The cause-specific metric of step 5 is faster still. And note what
        burn rate did NOT see: the booking regression of step 4 never pushed
        spend over budget. Budget alerts find overspend, not waste.
    """)

    show.step("8. A runaway run: one outlier hides another")
    # Day 20, parts_agent, one row per run. The obvious detector flags a run
    # above mean + 3 standard deviations. Two faults: a huge value inflates the
    # very mean and deviation it is judged by, and cost per run is skewed.
    today = [run for run in runs if run["day"] == 20]
    costs = sorted(run["cost"] for run in today)
    naive_limit = statistics.mean(costs) + 3 * statistics.pstdev(costs)
    scores, robust_limit = robust_scores([run["cost"] for run in today])
    flagged = sorted((run for run, score in zip(today, scores) if score > 3.5), key=lambda run: -run["cost"])
    edges = (0.1, 0.25, 1, 5, 25)                # histogram buckets, in dollars: fixed, so cardinality is too
    show.table([
        ["runs / total cost", f"{len(today)} / {usd(sum(costs))}"],
        ["median / p99 / max cost per run", " / ".join(usd(costs[int(q * (len(costs) - 1))]) for q in (0.5, 0.99, 1))],
        ["runs per bucket: <=$0.10, $0.10-0.25, $0.25-1, $1-5, $5-25", " / ".join(
            str(sum(low < c <= high for c in costs)) for low, high in zip((0,) + edges, edges))],
        ["mean + 3 sigma flags runs above", f"{usd(naive_limit)}  -> {sum(c > naive_limit for c in costs)} run(s)"],
        ["robust score > 3.5 flags runs above", f"{usd(robust_limit)}  -> {len(flagged)} run(s)"],
    ], headers=["day 20, parts_agent", "value"])
    # A CAP IN THE HARNESS: twice the longest healthy run, checked every turn.
    cap_turns = 2 * max(run["turns"] for run in today if run not in flagged)
    cap_cost = make_cell(20, 0, "parts_agent", "online", **agent_run(cap_turns, 6000))["cost"]
    show.table([[run["run_id"], run["trace_id"], run["turns"], run["repeats"], usd(run["cost"]),
                 "flagged" if run["cost"] > naive_limit else "MISSED", usd(max(0.0, run["cost"] - cap_cost))]
                for run in flagged], headers=["run", "trace id", "turns", "same call again", "cost",
                                              "mean + 3 sigma", f"saved by a {cap_turns}-turn cap"])
    show.say(f"""
        Sigma is the standard deviation. The 150-turn run pulled the mean + 3
        sigma line up to {usd(naive_limit)}, and the 38-turn loop slipped under it.
        The robust score counts a run's distance from the median in units of
        the MAD (the median distance from the median), on the log of cost
        because cost per run is skewed. One huge run moves neither the median
        nor the MAD, so the score catches both loops and no healthy run; 3.5
        is the customary cut. The histogram can say THAT one run cost more than $5; only
        the log event, with its run id and trace id, says WHICH. And detection
        after the fact is a report, not a control: a {cap_turns}-turn cap would have
        stopped both loops early (lesson 5.2 builds such caps).
    """)

    show.step("9. A leaked key: spend your own telemetry never saw")
    # Everything so far came from the services' own telemetry. A stolen key is
    # used by someone else's code, so it appears ONLY in the provider's report.
    # Below, that report per API key for day 20: the simulator's traffic plus the
    # rows of data/03_untracked_usage.json, each key against its own last 12 days.
    provider = [usage_row(day, key, model, tier, m)
                for (day, key, model, tier), m in roll(cells, "day", "key", "model", "tier").items()] + UNTRACKED
    per_key = key_days(provider)
    verdicts = {key: key_verdict(per_key[key], 20, range(8, 20)) for key in sorted(per_key)}
    rows = []
    for key, v in verdicts.items():
        rows.append([key.removeprefix("apikey_example_"), usd(v["cost"]), f"{v['times_median']:.1f}x",
                     f"{v['times_max']:.1f}x", ", ".join(short(m) for m in v["new_models"]) or "-",
                     v["share"], v["verdict"]])
    show.table(rows, headers=["key", "day 20", "x median", "x highest", "new model", "cache share", "verdict"])
    show.note("Provider rows: RECORDED EXAMPLE (illustrative, not a measurement), list prices from lab/pricing.py.")
    billed = {day: sum(days[day]["cost"] for days in per_key.values() if day in days) for (day,) in by_day}
    gaps = {day: round(billed[day] - by_day[(day,)]["cost"], 2) + 0.0 for day in billed}
    show.table([[day, usd(by_day[(day,)]["cost"]), usd(billed[day]), usd(gaps[day]), pct(gaps[day] / billed[day])]
                for day in (18, 19, 20, 21)], headers=["day", "own telemetry", "provider report", "gap", "gap share"])
    leak_v = verdicts["apikey_example_booking"]
    leak_shape = ("is being used with a model the booking service has never called" if leak_v["new_models"]
                  else f'gets "{leak_v["verdict"]}", because on the service\'s own model no shape gives the caller away')
    show.say(f"""
        Size alone (x median) flags three keys. Shape separates them: the desk
        key is the cache break already found, the build server's key is its
        weekly evaluation run, and the booking key {leak_shape}.
        The parts key, runaway included, looks normal at this zoom. The last table is the daily reconciliation:
        the two totals should agree within a few percent, and on days 20 and
        21 they do not. Over the month {usd(sum(gaps.values()))} is missing from the
        workshop's own telemetry: three evaluation runs nobody had labelled,
        and the leak. Lesson 8.7 covers rotating the key.
    """)

    show.step("10. The same signals in Claude's own products")
    # WHERE USAGE DATA COMES FROM. Each source has a grain and a delay, and
    # the delay decides what it can alert on. Names are from the documentation.
    show.table([
        ["`usage` on each Messages reply", "one request, at once", "calls your code did not make"],
        ["Usage and Cost Analytics API (beta)", "org; 1m/1h/1d; within 4 h, up to 24 h", "your routes and tenants"],
        ["Usage and Cost API (legacy)", "org; usage about 30 min, cost daily", "same; Console orgs only"],
        ["Console Usage and Cost pages", "similar data, read by a person", "it pages nobody"],
        ["Claude Code /usage (/cost, /stats)", "one session, live, local estimate", "other machines; not a bill"],
        ["Claude Code OpenTelemetry export", "per request, at your export interval", "an estimate, not a bill"],
        ["Agent SDK result: total_cost_usd", "one query() call, at its end", "a client-side estimate"],
    ], headers=["source", "grain and freshness", "blind spot"])
    # The provider's report has no "route" or "tenant". It groups by what it
    # knows: workspace, API key, model, service tier and more (up to five in one
    # query). So give each route its own key or workspace: step 9, per route.
    show.data({
        "method": "GET", "url": "https://api.anthropic.com/v1/organizations/analytics/cost",
        "headers": {"anthropic-version": "2026-10-21", "anthropic-beta": "analytics-usage-cost-2026-08-24",
                    "x-api-key": "<an Admin API key, from a secrets manager>"},
        "params": {"starting_at": "2026-11-20T00:00:00Z", "ending_at": "2026-11-21T00:00:00Z",
                   "time_bucket_width": "1d", "group_by[]": ["api_key_id", "model"], "limit": 100},
    }, "Daily cost per key and model (shown, not sent)")
    day20_booking = [row for row in provider if row["group"]["api_key_id"] == "apikey_example_booking"
                     and row["starting_at"].startswith("2026-11-20")]
    leak_rows = [row for row in day20_booking if row in UNTRACKED]
    leak_cost = sum(row_cost(row) for row in leak_rows)
    leak_model = leak_rows[0]["group"]["model"] if leak_rows else ROUTES["booking"]["model"]
    # Each row of the reply has `starting_at`, `ending_at`, a `group` and a
    # `cost` with four fields. Amounts are decimal STRINGS in cents: parse them
    # as decimals. `requests` is a count here; it is null when you group by
    # cost_type or token_type. The row is everything the key sent to that model.
    same_group = [row for row in day20_booking if row["group"]["model"] == leak_model]
    cents = f"{100 * sum(row_cost(row) for row in same_group):.6f}"
    cost = {"currency": "USD", "amount": cents, "list_amount": cents,
            "requests": sum(row["usage"]["requests"] for row in same_group)}
    show.data(cost, f"`cost` of the row for the booking key and {short(leak_model)} - "
                    "RECORDED EXAMPLE (illustrative, not a measurement)")
    show.value("amount in dollars", f"${Decimal(cost['amount']) / 100:,.2f}  (`amount` is after discounts, "
               "`list_amount` at list prices)")
    # CACHE DIAGNOSTICS does step 6 on the server: send `diagnostics` with the id of
    # the previous reply (null on the first turn); the reply says where the two differ.
    show.data({"request adds": {"diagnostics": {"previous_message_id": "msg_example_previous"}},
               "reply carries": {"diagnostics": {"cache_miss_reason": {"type": "system_changed",
                                                                         "cache_missed_input_tokens": 6150}}}},
              "Cache diagnostics - RECORDED EXAMPLE (illustrative, not a measurement)")
    show.note("Other types: model_changed, tools_changed, messages_changed, previous_message_not_found, "
              "unavailable. The token figure is documented as a magnitude, not a billing number.")
    # SPEND LIMITS are the last line of defence, and a blunt one: once reached,
    # every request fails until someone acts. Alert on burn rate long before (step 7).
    show.table([
        ["a limit you set (organization or workspace)", "400 invalid_request_error",
         'message starts "You have reached your specified"'],
        ["the usage tier's monthly spend cap", "429 rate_limit_error",
         "error.details.error_code = enforced_spend_limit_reached"],
    ], headers=["which limit was reached", "the reply", "how to recognise it"])
    show.say("""
        Neither goes away by retrying, and the second carries no retry-after
        header. The tier's cap comes with your usage tier: you do not set it,
        and it is raised by asking (Request tier increase on the Rate limits
        page of the Claude Console). Your own limits are set on the Spend
        limits page, which also shows the tier's cap: one for the
        organization, at most the tier's cap, and one per workspace if you
        want it, which can keep that workspace below the organization's
        limits but cannot raise them. Only your own limits can be raised or
        removed there. (The Spend Limits API is a different thing: limits per
        member of a Claude Enterprise organization.) One agent run can carry
        its own cap: `max_budget_usd` in the Agent SDK, like the print-mode
        flag in the table below, stops on the client's own cost estimate, and
        spend can pass the cap, so leave headroom. A Managed Agents session
        (beta) takes a `budget` with `max_list_cost` at creation and pauses
        when its list cost reaches it.
    """)
    show.table([
        ["switch it on", "CLAUDE_CODE_ENABLE_TELEMETRY=1, OTEL_METRICS_EXPORTER, OTEL_LOGS_EXPORTER"],
        ["cost counter", "claude_code.cost.usage (USD, an approximation)"],
        ["token counter", "claude_code.token.usage; type = input, output, cacheRead, cacheCreation"],
        ["per-request event", "claude_code.api_request: cost_usd, cache_read_tokens, request_id, ..."],
        ["cardinality switches", "OTEL_METRICS_INCLUDE_SESSION_ID, ..._ACCOUNT_UUID, ..._VERSION"],
        ["kept out of metrics", "prompt.id: on events only, or cardinality would be unbounded"],
        ["cap for one run", "--max-budget-usd (print mode only; a client-side estimate)"],
    ], headers=["Claude Code", "documented name"])

    show.step("11. Triage: code picks the tier, a model writes the note, code checks it")
    # WHO GETS WOKEN UP. Page when the money lost before anyone would look anyway
    # is more than the cost of interrupting someone (both in data/03_budget.json).
    look, page_cost = BUDGET["hours_between_routine_looks"], BUDGET["page_cost_usd"]
    booking_extra = (sum(booking[(d,)]["cost"] for d in range(16, 22)) / 6
                     - sum(booking[(d,)]["cost"] for d in range(1, 15)) / 14) / 24
    worst, broken_hour = flagged[0], desk[(18, broke_at)]
    leak_what = "a model the booking service never calls" if leak_v["new_models"] else "the service's usual model"
    alerts = [
        {"id": "A1", "cause": "task_regression", "per_hour": booking_extra, "security": False,
         "facts": f"booking: requests per day up {100 * (after['requests'] / before['requests'] - 1):.0f}% from day 15; "
                  f"cost per request unchanged; tasks completed fell from {pct(before['done'] / before['started'])} to "
                  f"{pct(after['done'] / after['started'])}; cost per completed task up {100 * rise:.0f}%."},
        {"id": "A2", "cause": "cache_break", "per_hour": leak_per_day / 24, "security": False,
         "facts": f"desk_chat: cache read ratio fell from {baseline[broke_at]:.2f} to {read_ratio(broken_hour):.2f} at "
                  f"day 18 {broke_at:02d}:00; cache write tokens per request rose to "
                  f"{broken_hour['cache_write'] / broken_hour['requests']:,.0f}; request volume unchanged."},
        {"id": "A3", "cause": "runaway_run", "per_hour": 0.0, "security": False,
         "facts": f"parts_agent: run {worst['run_id']} took {worst['turns']} turns and cost {usd(worst['cost'])}; the "
                  f"median run costs {usd(statistics.median(costs))}; the same tool call came {worst['repeats']} times; "
                  "the run did not complete."},
        {"id": "A4", "cause": "leaked_key", "per_hour": leak_cost / 24, "security": True,
         "facts": f"key apikey_example_booking: {usd(leak_cost)} on day 20 on {leak_model}, {leak_what}; "
                  "no cache reads; these requests are absent from the service's own telemetry."},
    ]
    for alert in alerts:
        alert["tier"] = "page" if alert["security"] or alert["per_hour"] * look >= page_cost else "ticket"
    show.value("break-even", f"{usd(page_cost)} / {look} h = {usd(page_cost / look)} per hour of extra spend")

    # THE MODEL'S JOB is wording, not detection. The detectors above are plain
    # arithmetic: the same input gives the same alert. The model reads the four
    # alerts and proposes a cause and a first action; code checks each cause
    # against the detector's label and keeps the runbook line where they differ.
    prompt = ("Four cost alerts fired this month at a bicycle workshop's software team. For each, pick the cause "
              f"from this list: {', '.join(CAUSES)}. Then give one short first action.\n\n"
              + "\n".join(f"{a['id']}: {a['facts']}" for a in alerts))
    scripted = json.dumps({"alerts": [
        # Planted for the offline run: more requests read as growth. Completed tasks FELL, so it is not.
        {"id": "A1", "cause": "traffic_growth", "first_action": "Tell product that demand grew; raise the forecast."},
        {"id": "A2", "cause": "cache_break", "first_action": "Roll back the prompt deploy; keep the clock out of the system prompt."},
        {"id": "A3", "cause": "runaway_run", "first_action": "Stop the run and cap turns and cost per run in the harness."},
        {"id": "A4", "cause": "leaked_key", "first_action": "Disable the booking key and issue a new one behind the proxy."},
    ]})
    reply = chat([{"role": "user", "content": prompt}], max_tokens=500, effort="low",
                 system="You are an on-call assistant. Answer only with the JSON the schema asks for.",
                 output_schema=TRIAGE_SCHEMA, offline=scripted)
    proposed = parse_triage(reply.text, {a["id"] for a in alerts})
    rows, notes = [], []
    for alert in alerts:
        cause, action = proposed.get(alert["id"], (None, None))
        agrees = cause == alert["cause"]
        rows.append([alert["id"], alert["tier"], usd(alert["per_hour"]), alert["cause"], cause or "no usable answer",
                     "model" if agrees else "runbook"])
        notes.append((alert["id"], action if agrees else RUNBOOK[alert["cause"]]))
    show.table(rows, headers=["alert", "tier", "extra $/h", "detector says", "model says", "note from"])
    for ident, action in notes:
        show.value(f"{ident} first action", action)
    if reply.provider == "offline":
        show.note("Offline, the scripted reply plants one wrong label (A1) so the check has something to catch.")
    show.say(f"""
        The model agreed with the detectors on {sum(row[5] == "model" for row in rows)} of {len(alerts)} alerts
        (stop_reason {reply.stop_reason}). Where it did not, the note carries the
        runbook line, and the disagreement is worth a look: it can mean the
        facts given to the model were too thin. The leaked key pages whatever
        its dollar rate, because it is a security event. The runaway run is a
        ticket: it has ended, and the cap is the fix.
    """)
    # WHAT TO MEASURE IN YOUR OWN SYSTEM, as one table to copy.
    show.table([
        ["cost by route, tenant, model", "cost counter, bounded labels", "the same hours last week"],
        ["cost per completed task", "route spend / tasks completed, daily", "its own last two weeks"],
        ["cache read ratio per route", "read / (read + write + input), hourly", "the same hour, last 7 days"],
        ["budget burn rate", "spend / planned spend, two windows", "1.0; a ticket and a page line"],
        ["cost and turns per run", "histogram + log event with run id", "robust score; a hard cap"],
        ["spend per API key", "provider report, daily or hourly", "the key's own history and models"],
        ["telemetry vs provider total", "daily reconciliation", "a gap above a few percent"],
    ], headers=["measure", "how", "compare with"])

    show.takeaways([
        "Record the usage block of every reply as counters with a few bounded labels "
        "(route, tenant, model, token type); ids belong in logs and traces, never in labels.",
        "Track cost per completed task, not only per request: failed and repeated work "
        "is paid for and only the task metric shows it.",
        "Watch the cache read ratio per route by hour against the same hour last week; a "
        "silent break shows as reads at zero and a write on every request, with no error.",
        "Alert on budget burn rate over two windows, shaped by the normal day; a "
        "straight-line projection fires a day or two later, and a spend limit is an outage, not an alert.",
        "A runaway run needs per-run data, a robust outlier score and a hard cap; a leaked "
        "key appears only in the provider's report, so reconcile it with your own total.",
        "Keep detection in code and use a model for the wording; check its label against "
        "the detector before anyone reads the note.",
    ])

    # TRY THIS
    # --------
    # The tables follow your edits. Some sentences under them were written for
    # the data as shipped; where the two disagree, believe the table.
    # 1. Set CACHE_TTL = "1h" near the top. In step 5 the night-time dip of the
    #    read ratio goes away (entries outlive the quiet minutes), and after
    #    the break every wasted write is billed at the 1-hour price (step 6).
    # 2. In data/03_budget.json set "monthly_budget_usd" to 8000. Which rules
    #    of step 7 still fire, and how late? A generous budget hides waste
    #    from every budget alert; the cache ratio alert does not care.
    # 3. In data/03_desk_prompt_v42.txt move the "Current time" paragraph to
    #    the END of the file. Step 6 now names the last system block. Would
    #    the cache hit again? (The breakpoint sits on that block: lesson 1.7.)
    # 4. In data/03_untracked_usage.json give the two apikey_example_booking
    #    rows the model the booking service really uses, "claude-sonnet-5-5".
    #    Which verdict does step 9 give now, and which signal would catch it?


if __name__ == "__main__":
    run_lesson(main)
