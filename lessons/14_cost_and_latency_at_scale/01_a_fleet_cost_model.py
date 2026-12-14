"""
Lesson 14.1: A fleet cost model - forecast, scenarios and the batch split

WHAT YOU WILL LEARN
-------------------
* How to build a cost model from one row per route (tasks, turns per task,
  prompt prefix, fresh input, history growth, output, cache hit rate, model)
  and the price table, and why turns per task is not a simple multiplier.
* How to check the model against recorded months: beliefs against the record
  first, then a back-test that fits one month and predicts the next.
* How to answer "what if" with scenarios (traffic doubles, a longer prompt, a
  model change, the cache hit rate falls) and how a sensitivity table ranks
  the inputs by how far each one moves the bill.
* Two break-even rules: how many reuses pay for a cache write (and the hit
  rate below which a cache loses money), and what a batch saves once late
  items fall back to real time.
* How to hand over a forecast as a range with its assumptions beside it.

WHY IT MATTERS
--------------
The owner of Spoke & Sprocket asks one question in December: "What will
Claude cost us next quarter?" The quick answer is last month's bill times
three. It is wrong by thousands of dollars, because the seven routes that
make up the bill do not grow together: the most expensive one per task is
also the one that grows fastest. A model with one row per route gets close,
and it can also answer the questions that follow ("and if we move the agent
to a bigger model?", "and if the cache breaks again?"), which no single
number can. Lesson 1.6 reads a usage log that already exists and lesson
11.3 watches spend as it happens. This lesson looks forward.

HOW TO RUN
----------
    python run.py 14.1                    steps 1-9 and 11 are arithmetic; step 10 asks your local model
    python run.py 14.1 --offline          everything scripted, the same output every run
    python run.py 14.1 --provider claude  step 10 makes one small Claude call

All traffic, token counts, batch durations and dollar totals come from made-up data
files and seeded simulators, not from measurements of Claude. Prices: lab/pricing.py.

WORDS USED
----------
route           one kind of traffic with its own prompt and model (desk chat, booking, ...).
task            one piece of work a user would count: a conversation, a booking, an invoice.
turn            one request to the model. A task takes one turn or several.
prefix          the stable start of a prompt (system prompt, tools), marked for caching.
fresh input     the tokens of a request that are never cached (the new question, the invoice).
history growth  the tokens each turn adds to the conversation; later turns send them again.
meter           one token count that has its own price: input, cache write, cache read, output
                (thinking is billed as output).
cache hit rate  the share of requests that read the prefix from the cache instead of writing it.
back-test       fit the model on an older period, predict a newer one, compare with the record.
scenario        the model run again with one deliberate change.
sensitivity     how far the result moves when one input moves by a fixed step.
break-even      the value of an input at which two options cost the same.
deadline        how long after submission an answer is still useful.
P10 / P50 / P90 values that 10%, 50% and 90% of the simulated outcomes fall below.
"""

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, pricing, run_lesson, show  # noqa: E402

# SOURCES (product facts in this lesson come from these pages, read in December 2026)
# -------
# https://platform.claude.com/docs/en/about-claude/pricing            (meters, multipliers, what stacks)
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching (lifetimes, refresh, minimum length)
# https://platform.claude.com/docs/en/build-with-claude/cache-diagnostics (the cache is per model)
# https://platform.claude.com/docs/en/build-with-claude/batch-processing (limits, result types, billing)
# https://platform.claude.com/docs/en/api/rate-limits                  (batches have their own limits)
# https://platform.claude.com/docs/en/api/messages/batches/retrieve    (request_counts, expires_at)
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback (refusals inside a batch)
# https://platform.claude.com/docs/en/build-with-claude/token-counting
# https://platform.claude.com/docs/en/build-with-claude/thinking       (thinking is billed as output)
# https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api
# https://platform.claude.com/docs/en/api/messages/create              (the `usage` object, service_tier)
# Prices and model ids come from lab/pricing.py, never from this file.

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_14_1"     # the forecast file this lesson writes

ROUTES = json.loads((DATA / "01_routes.json").read_text(encoding="utf-8"))["routes"]
RECORD = json.loads((DATA / "01_recorded_months.json").read_text(encoding="utf-8"))
PLAN = json.loads((DATA / "01_plan.json").read_text(encoding="utf-8"))

METERS = ("input", "cache_write", "cache_read", "output")
ACCEPT = 0.05            # a back-test error above 5% on a route must be explained before forecasting
SIM_DAYS = 220           # simulated working days behind each cache hit rate in step 8
DRAWS = 2000             # simulated quarters behind the range in step 10
# The largest and the smallest model of the price table, by input price. Step 6
# uses them for the "model change" scenario without typing an id or a price.
LARGEST = max(pricing.MODELS, key=lambda m: pricing.MODELS[m].input)
SMALLEST = min(pricing.MODELS, key=lambda m: pricing.MODELS[m].input)


def usd(value, digits=0):
    sign = "-" if round(value, digits) < 0 else ""
    return f"{sign}${abs(value):,.{digits}f}"


def pct(value, digits=1):
    return f"{100 * value:+.{digits}f}%"


def short(model):
    return model.removeprefix("claude-")


# --------------------------------------------------------------------------- #
# The model: tokens of one task, then dollars (steps 2 to 7)
# --------------------------------------------------------------------------- #

def task_tokens(route):
    """The tokens of ONE task on a route, meter by meter.

    A task of T turns sends the prefix T times and the fresh input T times.
    Each turn also adds `growth` tokens to the conversation (the reply, a tool
    result), and every LATER turn sends them again. Over a task that history
    adds up to growth x T x (T - 1) / 2 tokens: it grows with the SQUARE of
    the turn count, which is why turns per task is the input to watch on an
    agent route.

    On a cached route the prefix is read (a hit) or written (a miss), and the
    history rides on a rolling breakpoint (lesson 1.7): each turn writes the
    newest piece once and reads the older pieces. On an uncached route every
    prompt token is plain input."""
    turns, prefix, growth = route["turns"], route["prefix"], route["growth"]
    history = growth * turns * (turns - 1) / 2
    if not route["cached"]:
        return {"requests": turns, "input": turns * (prefix + route["fresh"]) + history,
                "cache_write": 0.0, "cache_read": 0.0, "output": turns * route["output"]}
    hit = route["hit_rate"]
    return {"requests": turns, "input": turns * route["fresh"],
            "cache_write": (1 - hit) * turns * prefix + growth * (turns - 1),
            "cache_read": hit * turns * prefix + growth * (turns - 1) * max(0.0, turns - 2) / 2,
            "output": turns * route["output"]}


def price(model, meters, ttl="5m", batch=False):
    """Dollars for a set of meters, at the list prices in lab/pricing.py.

    long_prompt=False because the meters here are SUMS over many requests.
    One model in the table has a dearer rate card for a single prompt above a
    size limit; a sum of short prompts is not a long prompt (see cost_usd)."""
    return pricing.cost_usd(model, input_tokens=meters["input"], output_tokens=meters["output"],
                            cache_write_tokens=meters["cache_write"], cache_read_tokens=meters["cache_read"],
                            cache_ttl=ttl, batch=batch, long_prompt=False)


def task_cost(route):
    """Dollars for one task. `batch_share` of the tasks go through a batch."""
    tokens, share = task_tokens(route), route.get("batch_share", 0.0)
    return ((1 - share) * price(route["model"], tokens, route["ttl"])
            + share * price(route["model"], tokens, route["ttl"], batch=True))


def meters_of(row):
    """One row of the provider's usage report -> the four meters and the request count."""
    usage = row["usage"]
    written = usage["cache_creation"]
    return {"requests": usage["requests"], "input": usage["uncached_input_tokens"],
            "cache_write": written["ephemeral_5m_input_tokens"] + written["ephemeral_1h_input_tokens"],
            "cache_read": usage["cache_read_input_tokens"], "output": usage["output_tokens"]}


def fit(route, meters, tasks):
    """Replace the beliefs of a planning row with values fitted to one recorded month.

    The provider's report gives requests and four meters. Tasks come from our
    own telemetry. `prefix` is known closely (count the deployed prompt, or read
    cache_creation_input_tokens of a request that writes only the prefix). That
    leaves five unknowns, and five equations to solve them with:
        turns  = requests / tasks              output = output tokens / requests
        fresh  = uncached input / requests
        growth = from the cached tokens that the prefix does not explain
        hit    = from the cache reads that the history does not explain"""
    turns = meters["requests"] / tasks
    fitted = dict(route, turns=turns, output=meters["output"] / meters["requests"])
    if not route["cached"]:
        fitted["fresh"] = meters["input"] / meters["requests"] - route["prefix"]
        return fitted
    fitted["fresh"] = meters["input"] / meters["requests"]
    cached_per_task = (meters["cache_write"] + meters["cache_read"]) / tasks
    growth = 0.0
    if turns > 1.05:
        growth = max(0.0, (cached_per_task - turns * route["prefix"]) / (turns * (turns - 1) / 2))
    history_reads = growth * (turns - 1) * max(0.0, turns - 2) / 2
    hit = (meters["cache_read"] / tasks - history_reads) / (turns * route["prefix"])
    return dict(fitted, growth=growth, hit_rate=min(1.0, max(0.0, hit)))


def month_offsets():
    """How many months after the base month each month of the quarter lies."""
    def index(month):
        year, number = month.split("-")
        return 12 * int(year) + int(number)
    return [index(month) - index(PLAN["base_month"]) for month in PLAN["quarter"]]


def quarter_cost(fleet, tasks, growth):
    """{route: [dollars in each month of the quarter]}. Traffic compounds monthly."""
    return {name: [tasks[name] * (1 + growth[name]) ** k * task_cost(route) for k in month_offsets()]
            for name, route in fleet.items()}


def total(costs):
    return sum(sum(months) for months in costs.values())


def changed(fleet, name, **fields):
    """A copy of the fleet with some fields of one route replaced (a scenario)."""
    return {n: dict(route, **fields) if n == name else route for n, route in fleet.items()}


def percentile(ordered, share):
    """Nearest-rank percentile of an already sorted list."""
    return ordered[min(len(ordered) - 1, max(0, math.ceil(share * len(ordered)) - 1))]


# --------------------------------------------------------------------------- #
# Two small simulators: cache lifetime (step 8) and a batch with a deadline (step 9)
# --------------------------------------------------------------------------- #

def simulated_hit_rate(mean_gap, lifetime, rng, day_minutes):
    """Share of requests that find a live cache entry, on a simulated clock in minutes.

    Requests arrive at random, `mean_gap` minutes apart on average, during a
    working day. An entry is alive while less than `lifetime` minutes have
    passed since its last use: a read refreshes it at no extra cost, a miss
    writes a new one, and nothing survives the night."""
    hits = requests = 0
    for _ in range(SIM_DAYS):
        now, last_use = rng.expovariate(1 / mean_gap), None
        while now < day_minutes:
            requests += 1
            hits += last_use is not None and now - last_use < lifetime
            last_use = now
            now += rng.expovariate(1 / mean_gap)
    return hits / requests if requests else 0.0


def batch_with_fallback(deadline, rng, spec, nights=2000):
    """What happens to a pile of requests that must be answered within `deadline` hours.

    The policy: submit a batch. When it ends, resubmit what failed in a new
    batch if there is still room. At the cutoff (the deadline minus a guard
    time) cancel whatever is running, keep its partial results, and send the
    rest in real time at full price. Costs are in units of one real-time
    request, so they assume the same cache hit rate on both paths. Durations
    and failure shares are INVENTED (data/01_plan.json).
    Returns (share answered by a batch, cost against all-real-time, batches used)."""
    unusable = spec["simulated_outcomes"]["unusable_share"]     # answered, billed, but no good
    errored = spec["simulated_outcomes"]["errored_share"]       # no answer, not billed
    cutoff = deadline - spec["guard_hours"]
    by_batch = cost = batches = 0.0
    for _ in range(nights):
        clock, pending = 0.0, 1.0
        while pending > 0.001 and cutoff - clock >= spec["smallest_round_hours"]:
            batches += 1
            draw, kind = rng.random(), spec["simulated_durations"][-1]
            for candidate in spec["simulated_durations"]:
                draw -= candidate["share"]
                if draw < 0:
                    kind = candidate
                    break
            length = rng.uniform(kind["from_hours"], kind["to_hours"])
            processed = kind["processed"]                # below 1.0: the batch expired with work left
            if clock + length > cutoff:                  # too slow for us: cancel at the cutoff
                processed *= (cutoff - clock) / length   # assumes steady progress (an invention)
                length = cutoff - clock
            ran = pending * processed
            cost += pricing.BATCH_DISCOUNT * ran * (1 - errored)
            by_batch += ran * (1 - errored - unusable)
            pending -= ran * (1 - errored - unusable)
            clock += length
        cost += pending / (1 - unusable)                 # real time; its unusable answers are paid too
    baseline = 1 / (1 - unusable)
    return by_batch / nights, cost / nights / baseline, batches / nights


# --------------------------------------------------------------------------- #
# Step 10: the forecast note a model writes and code checks
# --------------------------------------------------------------------------- #

NOTE_SCHEMA = {
    "type": "object",
    "properties": {"headline_usd": {"type": "number"}, "low_usd": {"type": "number"},
                   "high_usd": {"type": "number"}, "biggest_driver": {"type": "string"},
                   "note": {"type": "string"}},
    "required": ["headline_usd", "low_usd", "high_usd", "biggest_driver", "note"],
    "additionalProperties": False,
}


def parse_note(text):
    """The reply as a dict, or None. A local model may wrap the JSON in prose,
    leave a field out or write a number as text: none of that may crash."""
    try:
        note = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return None
    if not isinstance(note, dict):
        return None
    for key in ("headline_usd", "low_usd", "high_usd"):
        if isinstance(note.get(key), bool) or not isinstance(note.get(key), (int, float)):
            return None
    if not all(isinstance(note.get(key), str) and note[key].strip() for key in ("biggest_driver", "note")):
        return None
    return note


def main() -> None:
    show.title("Lesson 14.1: A fleet cost model")
    before, base = sorted(RECORD["billed_usd"])                 # "2026-10", "2026-11"
    tasks = RECORD["tasks_completed"]
    expected_growth = {name: g["expected"] for name, g in PLAN["monthly_growth"].items()}
    offsets = month_offsets()
    # One workspace per route, so the provider's report can be read per route.
    route_of = {route["workspace_id"]: name for name, route in ROUTES.items()}
    record = {(row["starting_at"][:7], route_of[row["group"]["workspace_id"]]): meters_of(row)
              for row in RECORD["data"]}

    # ------------------------------------------------------------------ 1 --
    show.step("1. One bill and three shortcuts")
    # The naive design is a forecast made from the bill alone. Three versions
    # are in common use. All three treat the fleet as one thing.
    spend = {(month, name): price(ROUTES[name]["model"], record[(month, name)])
             for month in (before, base) for name in ROUTES}
    bill = {month: sum(spend[(month, name)] for name in ROUTES) for month in (before, base)}
    requests = {name: record[(base, name)]["requests"] for name in ROUTES}
    show.table([[name, short(ROUTES[name]["model"]), f"{requests[name]:,}",
                 f"{100 * requests[name] / sum(requests.values()):.1f}%", usd(spend[(base, name)]),
                 f"{100 * spend[(base, name)] / bill[base]:.1f}%",
                 usd(1000 * spend[(base, name)] / requests[name], 2)] for name in ROUTES],
               headers=["route", "model", "requests", "of requests", "November", "of bill", "per 1,000 requests"])
    show.note("Made-up usage for a made-up workshop (data/01_recorded_months.json), priced with lab/pricing.py.")
    # FLAT: next quarter = three times last month.
    # BLENDED: one average cost per request, times the requests we plan for.
    # TREND: the bill grew by x% last month, so let it keep growing by x%.
    flat = 3 * bill[base]
    planned_requests = sum(requests[name] * (1 + expected_growth[name]) ** k for name in ROUTES for k in offsets)
    blended = bill[base] / sum(requests.values()) * planned_requests
    bill_growth = bill[base] / bill[before] - 1
    trend = sum(bill[base] * (1 + bill_growth) ** k for k in offsets)
    shortcuts = {"flat: 3 x November": flat, "blended cost per request": blended,
                 f"trend: {pct(bill_growth)} a month": trend}
    show.value("the two recorded bills", f"October {usd(bill[before])}, November {usd(bill[base])}")
    for name, value in shortcuts.items():
        show.value(name, f"{usd(value)} for {PLAN['quarter'][0]} to {PLAN['quarter'][-1]}")
    cheap, dear = (pick(ROUTES, key=lambda n: spend[(base, n)] / requests[n]) for pick in (min, max))
    show.say(f"""
        The three answers are {usd(max(shortcuts.values()) - min(shortcuts.values()))} apart, and
        nothing in them says which is right. The table shows why one number per
        fleet cannot work: {cheap} is {100 * requests[cheap] / sum(requests.values()):.0f}% of the requests and
        {100 * spend[(base, cheap)] / bill[base]:.1f}% of the bill, and a request on {dear} costs
        {spend[(base, dear)] / requests[dear] / (spend[(base, cheap)] / requests[cheap]):,.0f} times as much.
        An average over routes that different describes none of them.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The model: one row per route")
    # The fix is a model with one row per route. Each row holds the few numbers
    # that decide the route's cost, and `task_tokens()` above turns a row into
    # the four meters of one task. This is the team's planning sheet: the
    # numbers people believed when each route went live.
    show.table([[name, short(r["model"]), r["turns"], f"{r['prefix']:,}", r["fresh"], r["growth"], r["output"],
                 f"{r['hit_rate']:.2f}" if r["cached"] else "no cache", usd(task_cost(r), 4)]
                for name, r in ROUTES.items()],
               headers=["route", "model", "turns", "prefix", "fresh", "growth", "output", "hit rate", "$ per task"])
    # One task of the parts agent, meter by meter. The prompt of turn k is the
    # prefix, the fresh input and k - 1 pieces of history.
    agent = ROUTES["parts_agent"]
    tokens = task_tokens(agent)
    one = {m: price(agent["model"], dict.fromkeys(METERS, 0.0) | {m: tokens[m]}) for m in METERS}
    show.table([[m, f"{tokens[m]:,.0f}", usd(one[m], 4), f"{100 * one[m] / sum(one.values()):.0f}%"] for m in METERS],
               headers=["meter (one parts_agent task)", "tokens", "dollars", "of the task"])
    sizes = [agent["prefix"] + agent["fresh"] + (k - 1) * agent["growth"] for k in (1, agent["turns"])]
    twice, plain = dict(agent, turns=2 * agent["turns"]), dict(agent, cached=False)
    show.value("prompt size", f"turn 1: {sizes[0]:,} tokens; turn {agent['turns']}: {sizes[1]:,} tokens")
    show.value("twice the turns", f"history tokens x{(2 * agent['turns'] - 1) * 2 / (agent['turns'] - 1):.1f}; the task "
               f"costs x{task_cost(twice) / task_cost(agent):.1f} with the cache working, "
               f"x{task_cost(dict(twice, cached=False)) / task_cost(plain):.1f} without a cache")
    show.say("""
        Turns per task is not a plain multiplier. Every turn sends the whole
        conversation again, so the history TOKENS grow with the square of the
        turn count. What that does to the DOLLARS depends on the cache: while
        old history is read from the cache the cost stays close to the turn
        count. Without a cache every old token is paid again at the full input
        price, and the cost grows clearly faster than the turn count (not as
        fast as the history, because prefix, fresh input and output only grow
        in step with the turns). An agent route is where a wrong turn count
        and a broken cache hurt most.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. The planning sheet against a recorded month")
    # A model nobody has checked against a bill is an opinion. Two checks, in
    # this order, because they find different mistakes:
    #   a) PRICES: the recorded meters times the price table must give the
    #      amount billed. If not, a price, a discount or a meter is wrong.
    #   b) DRIVERS: the sheet times the recorded task counts must give the
    #      recorded spend, route by route. If not, a belief is wrong.
    billed = RECORD["billed_usd"][before]
    show.value("October, from the meters", f"{usd(bill[before], 2)}  (billed: {usd(billed, 2)}; "
               f"{'they agree' if abs(bill[before] - billed) < 0.01 else 'THEY DIFFER: check the price table'})")
    sheet_says = {name: tasks[before][name] * task_cost(route) for name, route in ROUTES.items()}
    show.table([[name, f"{tasks[before][name]:,}", usd(sheet_says[name]), usd(spend[(before, name)]),
                 pct(sheet_says[name] / spend[(before, name)] - 1)] for name in ROUTES]
               + [["fleet", "", usd(sum(sheet_says.values())), usd(bill[before]),
                   pct(sum(sheet_says.values()) / bill[before] - 1)]],
               headers=["route", "tasks in October", "the sheet says", "the record says", "error"])
    # Where the sheet is off, fit() shows which belief was wrong.
    october = {name: fit(route, record[(before, name)], tasks[before][name]) for name, route in ROUTES.items()}
    rows = []
    for name, route in ROUTES.items():
        if abs(sheet_says[name] / spend[(before, name)] - 1) > ACCEPT:
            for key, form in (("turns", "{:.1f}"), ("hit_rate", "{:.2f}"), ("growth", "{:,.0f}")):
                if route[key] and abs(october[name][key] / route[key] - 1) > 0.10:
                    rows.append([name, key, form.format(route[key]), form.format(october[name][key])])
    show.table(rows, headers=["route", "belief", "the sheet", "fitted to October"])
    show.say("""
        Every wrong belief errs the same way: more turns, fewer cache hits and
        more history than planned. Sheets are written on launch day from a few
        tidy test conversations, and real use is messier. Note what each side
        knows. The provider's report counts requests and tokens per workspace
        and model; it has never heard of a "task". Tasks per month must come
        from your own telemetry, or turns per task cannot be fitted at all.
    """)
    show.note("The fitted growth is an EFFECTIVE value. It is larger than the tokens a typical turn adds, "
              "because long conversations cost more than their share and the fit works from averages.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Back-test: fit on October, predict November")
    # Fitting a month and then admiring how well the model matches that same
    # month proves nothing: five numbers were chosen to match five totals. The
    # honest test uses a month the fit has not seen. Take the per-task numbers
    # from October, multiply by November's task counts, compare with the bill.
    rows, failed = [], []
    for name in ROUTES:
        predicted = tasks[base][name] * task_cost(october[name])
        error = predicted / spend[(base, name)] - 1
        if abs(error) > ACCEPT:
            failed.append(name)
        rows.append([name, usd(predicted), usd(spend[(base, name)]), pct(error),
                     "ok" if abs(error) <= ACCEPT else "EXPLAIN BEFORE USE"])
    show.table(rows, headers=["route", "predicted November", "recorded November", "error", f"bar: {100 * ACCEPT:.0f}%"])
    # A failed back-test is a finding, not a nuisance. Either the model is
    # missing something or the system changed. The change log tells which.
    november = {name: fit(route, record[(base, name)], tasks[base][name]) for name, route in ROUTES.items()}
    fleet = dict(november)
    for name in failed:
        for entry in (c for c in RECORD["change_log"] if c["route"] == name):
            show.note(f"{name}: change log, {entry['date']}: {entry['change']}.")
        show.value(f"{name} turns per task", f"October {october[name]['turns']:.2f}, November "
                   f"{november[name]['turns']:.2f}")
    for name, change in PLAN["known_changes"].items():
        fleet[name] = dict(fleet[name], turns=change["turns"])
        show.value(f"{name}, used from here", f"{change['turns']} turns ({change['source']})")
    show.say(f"""
        {len(ROUTES) - len(failed)} of {len(ROUTES)} routes pass: their cost per task held from one month to the
        next, which is the one thing a forecast assumes. A route that fails
        has not exposed a bad model. It has exposed a change in the system,
        here in the middle of November, and the monthly record blurs it. The
        forecast therefore starts from the November fit, with the turn count
        measured since the change in place of the blurred one.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. The quarter, route by route, against the shortcuts")
    base_costs = quarter_cost(fleet, tasks[base], expected_growth)
    quarter = total(base_costs)
    show.table([[name, f"{100 * expected_growth[name]:.0f}%", usd(tasks[base][name] * task_cost(fleet[name]))]
                + [usd(m) for m in base_costs[name]]
                + [usd(sum(base_costs[name])), f"{100 * sum(base_costs[name]) / quarter:.0f}%"] for name in fleet]
               + [["fleet", "", ""] + [usd(sum(base_costs[n][i] for n in fleet)) for i in range(len(offsets))]
                  + [usd(quarter), "100%"]],
               headers=["route", "growth / month", "at November volume"] + PLAN["quarter"] + ["quarter", "share"])
    show.table([[name, usd(value), usd(value - quarter), pct(value / quarter - 1)]
                for name, value in shortcuts.items()],
               headers=["shortcut", "its answer", "against the model", "difference"])
    growing = max(fleet, key=lambda n: expected_growth[n])
    # Why the other two miss: which route do the extra requests come from, and
    # which route did October's to November's increase come from?
    extra = {n: sum(requests[n] * ((1 + expected_growth[n]) ** k - 1) for k in offsets) for n in fleet}
    risen = (spend[(base, growing)] - spend[(before, growing)]) / (bill[base] - bill[before])
    show.say(f"""
        The flat answer is {usd(quarter - flat)} short. The reason is in the growth column:
        {growing} is planned to grow {100 * expected_growth[growing]:.0f}% a month, and one of its tasks costs
        {usd(task_cost(fleet[growing]), 2)} against {usd(bill[base] / sum(tasks[base].values()), 3)} for the average task of the fleet, so its
        share of the bill rises every month. The blended shortcut counts the
        extra requests but prices them all at the fleet average, {usd(1000 * bill[base] / sum(requests.values()), 2)} per
        1,000, while {100 * extra[growing] / sum(extra.values()):.0f}% of them are {growing} requests at {usd(1000 * spend[(base, growing)] / requests[growing], 2)}.
        If the trend line lands closer, that is partly luck: it takes one
        month's increase, {100 * risen:.0f}% of it from {growing} and some of it from a
        one-off tool change in booking, and makes it a monthly rate for the
        whole fleet. Change the mix and it misses. And no shortcut can answer
        the next question.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Scenarios: four changes someone will ask about")
    # A scenario is the model run again with ONE deliberate change. Keep the
    # change small and named, so the difference has a single cause.
    chat_route = fleet["desk_chat"]

    def run(scenario_fleet):
        return total(quarter_cost(scenario_fleet, tasks[base], expected_growth))

    scenarios = [
        ("traffic doubles on every route",
         total(quarter_cost(fleet, {n: 2 * t for n, t in tasks[base].items()}, expected_growth))),
        ("desk_chat prompt +2,000 tokens, in the cached prefix",
         run(changed(fleet, "desk_chat", prefix=chat_route["prefix"] + 2000))),
        ("the same 2,000 tokens, placed after the breakpoint",
         run(changed(fleet, "desk_chat", fresh=chat_route["fresh"] + 2000))),
        (f"parts_agent moves to {short(LARGEST)}", run(changed(fleet, "parts_agent", model=LARGEST))),
        (f"desk_chat moves to {short(SMALLEST)}", run(changed(fleet, "desk_chat", model=SMALLEST))),
        ("desk_chat cache hit rate falls to 0.40", run(changed(fleet, "desk_chat", hit_rate=0.40))),
        ("desk_chat prefix changes on every request (hit rate 0)", run(changed(fleet, "desk_chat", hit_rate=0.0))),
        ("desk_chat with caching switched off", run(changed(fleet, "desk_chat", cached=False))),
    ]
    show.table([["as planned", usd(quarter), "", ""]]
               + [[name, usd(value), usd(value - quarter), pct(value / quarter - 1)] for name, value in scenarios],
               headers=["scenario", "quarter", "change", "in %"])
    # TRAFFIC: the model is linear in volume, so double traffic is double cost.
    #   The exception is a sparse route, where more traffic also means more
    #   cache hits (step 8).
    # A LONGER PROMPT costs little inside a cached prefix and a lot after the
    #   breakpoint: same tokens, a different meter.
    # A MODEL CHANGE moves every price at once. Three things the row leaves
    #   out: token counts are assumed equal (count the prompt for the new model,
    #   and measure its output on a sample of real tasks: thinking is billed as
    #   output, and models differ in how much they think and write), the cache is
    #   kept per model, so the first requests after the switch write the prefix
    #   again, and quality must be measured, not assumed (lessons 1.4, 1.5, 14.2).
    # THE CACHE rows are the ones people do not expect. A miss does not cost
    #   "a bit more": the prefix moves from the cheapest meter to the dearest
    #   input meter. (These rows are low estimates: the model keeps reading
    #   the history from the cache, but a changed prefix also invalidates
    #   everything that follows it in the prompt.)
    chat_price = pricing.MODELS[chat_route["model"]]
    miss_to_hit = pricing.CACHE_WRITE_5M * chat_price.input / chat_price.cache_read
    show.say(f"""
        On {short(chat_route["model"])} a prefix token that misses the cache costs {miss_to_hit:.0f} times what a
        hit costs. A prefix that changes on every request is worse than no
        caching at all, because each request pays the write price for an entry
        nobody will read. Compare the last two rows.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Sensitivity: which input moves the bill most")
    # Scenarios answer questions people ask. Sensitivity answers one they
    # forget to ask: where does an error in MY numbers hurt most? Move one
    # input of one route by a fixed step, keep everything else, note the change.
    moves = []
    for name, route in fleet.items():
        for key in ("turns", "prefix", "fresh", "growth", "output"):
            if route[key] and not (key == "turns" and route["turns"] == 1):
                moves.append((name, key, "+10%", run(changed(fleet, name, **{key: 1.1 * route[key]}))))
        moves.append((name, "tasks in the base month", "+10%",
                      total(quarter_cost(fleet, dict(tasks[base], **{name: 1.1 * tasks[base][name]}), expected_growth))))
        moves.append((name, "growth per month", "+5 points",
                      total(quarter_cost(fleet, tasks[base], dict(expected_growth, **{name: expected_growth[name] + 0.05})))))
        if route["cached"]:
            moves.append((name, "hit_rate", "-10 points",
                          run(changed(fleet, name, hit_rate=max(0.0, route["hit_rate"] - 0.10)))))
    moves.sort(key=lambda move: -abs(move[3] - quarter))
    show.table([[name, key, step, usd(value - quarter), pct(value / quarter - 1),
                 f"{(value / quarter - 1) / 0.10:.2f}" if step == "+10%" else ""]
                for name, key, step, value in moves[:9]],
               headers=["route", "input", "moved by", "quarter moves by", "in %", "elasticity"])
    by_meter = dict.fromkeys(METERS, 0.0)
    for name, route in fleet.items():
        volume = sum(tasks[base][name] * (1 + expected_growth[name]) ** k for k in offsets)
        for m in METERS:
            by_meter[m] += volume * price(route["model"], dict.fromkeys(METERS, 0.0) | {m: task_tokens(route)[m]},
                                          route["ttl"])
    show.value("the quarter by meter", ", ".join(f"{m} {100 * by_meter[m] / quarter:.0f}%" for m in METERS))
    top = moves[0]
    show.say(f"""
        Elasticity is the change in the bill divided by the change in the
        input: 0.50 means a 10% error in that input is a 5% error in the
        forecast. The top row is {top[0]}, {top[1]}. The steps differ in kind
        (10 points of hit rate, 5 points of growth, 10% of a count), and only
        the +10% rows share a scale. So read the table together with a second
        question: how wrong could MY number be? Measure first what is high in
        the table and poorly known. {len(moves) - 9} of the {len(moves)} moves tried are not shown:
        at these steps none moves the quarter by more than {usd(abs(moves[9][3] - quarter))}. The meter line says
        which PRICE matters: cache writes (prefix misses, and the newest piece
        of history on every turn) and output carry most of this bill.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Cache: the break-even number of reuses, and the lifetime to pay for")
    # A cache write costs MORE than plain input and a read costs far LESS, so a
    # cached prefix is a bet that it will be read again before it expires. In
    # units of the model's input price, with w = the write multiplier and
    # r = the read price divided by the input price:
    #     one write and n reads cost  w + n x r     without a cache:  1 + n
    #     the cache wins when         n > (w - 1) / (1 - r)
    # The same rule as a hit rate (the share h of requests that read):
    #     the cache wins when         h > (w - 1) / (w - r)
    rows = []
    for model, p in pricing.MODELS.items():
        r = p.cache_read / p.input
        for label, w in (("5 minutes", pricing.CACHE_WRITE_5M), ("1 hour", pricing.CACHE_WRITE_1H)):
            reads = (w - 1) / (1 - r)
            rows.append([short(model), label, f"{w:.2f}", f"{r:.3f}", f"{reads:.2f}", math.floor(reads) + 1,
                         f"{100 * (w - 1) / (w - r):.0f}%"])
    show.table(rows, headers=["model", "lifetime", "write w", "read r", "(w-1)/(1-r)", "reads to win", "hit rate to win"])
    # WHICH LIFETIME? The hit rate depends on the gaps between requests, so
    # take it from the route's own arrival pattern. Below, a seeded simulator
    # draws arrivals for four patterns and counts hits under each lifetime.
    # The cost column is the prefix cost per request, in units of plain input.
    # (The lifetime runs from the START of the request that used the entry, so
    # a slow reply eats into it. The simulator ignores that. The 0.5 minutes of
    # desk_chat is generous: its recorded traffic is denser still.)
    rng = random.Random(1408)
    rows, chosen = [], {}
    for name, pattern in PLAN["arrival_patterns"].items():
        model = ROUTES[name]["model"] if name in ROUTES else ROUTES["quote_drafts"]["model"]
        r = pricing.MODELS[model].cache_read / pricing.MODELS[model].input
        options = {"no cache": (None, 1.0)}
        for label, minutes, w in (("5m", 5, pricing.CACHE_WRITE_5M), ("1h", 60, pricing.CACHE_WRITE_1H)):
            hit = simulated_hit_rate(pattern["mean_gap_minutes"], minutes, rng, PLAN["working_day_minutes"])
            options[label] = (hit, hit * r + (1 - hit) * w)
        best = min(options, key=lambda o: options[o][1])
        chosen[name] = (best, options)
        rows.append([name, f"{pattern['mean_gap_minutes']:g} min", f"{options['5m'][0]:.2f}", f"{options['5m'][1]:.2f}",
                     f"{options['1h'][0]:.2f}", f"{options['1h'][1]:.2f}", "1.00", best])
    show.table(rows, headers=["prefix of", "mean gap", "hit 5m", "cost 5m", "hit 1h", "cost 1h", "no cache", "cheapest"])
    quotes = fleet["quote_drafts"]
    lifetime, options = chosen["quote_drafts"]
    ttl_saving = 0.0
    show.value("quote_drafts today", f"5-minute entries; hit rate fitted from November {quotes['hit_rate']:.2f}, "
               f"simulated {options['5m'][0]:.2f}")
    if lifetime in ("5m", "1h") and lifetime != quotes["ttl"]:
        better = changed(fleet, "quote_drafts", ttl=lifetime, hit_rate=options[lifetime][0])
        ttl_saving = quarter - run(better)
        show.value("quote_drafts, changed", f"lifetime {lifetime}, hit rate {options[lifetime][0]:.2f}: "
                   f"{usd(ttl_saving)} less over the quarter")
    show.say(f"""
        A busy prefix keeps itself alive: every read restarts the lifetime at
        no charge, so the 5-minute entry is the cheapest. A prefix used every
        quarter of an hour misses most of the time on 5 minutes and almost
        never on 1 hour, and the dearer write pays for itself. A prefix used
        every hour and a half is cheapest with no cache at all. The invoice
        prefix shows how close the call can be: on 5 minutes about {100 * (1 - chosen["invoice_coding"][1]["5m"][0]):.0f}% of the
        requests miss, and that is enough to let the 1-hour entry win by a little.
        The arrival patterns are invented: take your gaps from timestamps.
    """)
    show.note(f"The November fit gives desk_chat a hit rate of {fleet['desk_chat']['hit_rate']:.2f} and invoice_coding "
              f"{fleet['invoice_coding']['hit_rate']:.2f}, below what such gaps allow. Misses that the gaps do not explain "
              "have another cause; look first for a prefix that changes. A longer lifetime does not fix those.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. Batch against real time: the deadline decides, then the split")
    # The Message Batches API answers within 24 hours at half price on every
    # meter. Two routes have nobody waiting, and today both run in real time.
    # What a batch saves depends on three things the price list does not show:
    #   * ITEMS THAT FAIL. Errored, expired and canceled entries are not
    #     billed, so sending them again costs time, not money. An entry that
    #     "succeeded" but is no use (cut off at max_tokens, an answer in the
    #     wrong shape) IS billed, in a batch and in real time alike.
    #   * THE DEADLINE. Results arrive when the whole batch has ended. A batch
    #     can take up to 24 hours and can expire with work left.
    #   * THE FALLBACK. What is not answered when time runs out goes to real
    #     time at full price. That is where the discount is lost.
    spec = PLAN["batch"]
    rng = random.Random(1409)
    table = {hours: batch_with_fallback(hours, rng, spec) for hours in (1, 2, 4, 8, 14, 26, 50, 120)}
    show.table([[f"{hours} h", f"{100 * share:.1f}%", f"{100 * (1 - share):.1f}%", f"{batches:.2f}",
                 f"{cost:.3f}", f"{100 * (1 - cost):.0f}%"] for hours, (share, cost, batches) in table.items()],
               headers=["deadline", "answered by a batch", "sent in real time", "batches used",
                        "cost (real time = 1)", "saving"])
    show.note("SIMULATED: batch durations and failure shares are invented (data/01_plan.json). "
              "Record the turnaround of your own batches and put those numbers in.")
    show.say(f"""
        With this policy, and with the same cache hit rate on both paths, a
        batch does not cost more than real time. The saving is {100 * (1 - pricing.BATCH_DISCOUNT):.0f}% of the
        share a batch answers in time, so the deadline decides it: {100 * (1 - table[1][1]):.0f}% at 1
        hour, {100 * (1 - table[4][1]):.0f}% at 4 hours, {100 * (1 - table[26][1]):.0f}% at 26. Resubmitted failures hardly
        change it. Ask also who is hurt when an answer comes at the last
        minute. Batch what can wait a day or more; for shorter deadlines
        measure your own turnaround first.
    """)
    # THE SPLIT. One route can hold work with different deadlines. Give each
    # part its own path and add up what the batch part saves.
    rows, batch_saving = [], 0.0
    for name in fleet:
        route_quarter = sum(base_costs[name])
        if name not in spec["deadline_classes"]:
            rows.append([name, usd(route_quarter), "real time", "a person is waiting", usd(0)])
            continue
        for part in spec["deadline_classes"][name]:
            share, cost, _ = batch_with_fallback(part["needed_within_hours"], rng, spec)
            saving = route_quarter * part["share"] * (1 - cost)
            batch_saving += saving
            rows.append([name, usd(route_quarter * part["share"]),
                         f"{100 * share:.0f}% by batch" if share > 0.005 else "real time",
                         f"{part['needed_within_hours']:g} h: {part['why']}", usd(saving)])
    show.table(rows, headers=["route", "quarter spend", "path", "deadline", "saving"])
    show.value("the batch split saves", f"{usd(batch_saving)} of {usd(quarter)} "
               f"({100 * batch_saving / quarter:.1f}% of the quarter)")
    show.note("The invoice saving assumes that the batch reads the cache as often as real time does today. "
              "The next table prices the range.")
    # The split is small here because most of this fleet talks to a person.
    # That is worth knowing BEFORE building a second path. (An agent loop with
    # client-side tools is a poor fit as well: each batch entry is one
    # request, so every turn would wait for a batch of its own.)
    #
    # BATCH PLUS CACHE. The two discounts stack, but batch requests run side by
    # side and in any order, so a hit is not guaranteed. The documentation
    # speaks of hit rates from 30% to 98% and suggests the 1-hour lifetime.
    # Price the range before counting on the top of it.
    invoices = fleet["invoice_coding"]
    options = [("real time, as today", invoices),
               ("batch, 1-hour entries, hit rate 0.98", dict(invoices, batch_share=1.0, ttl="1h", hit_rate=0.98)),
               ("batch, 1-hour entries, hit rate 0.30", dict(invoices, batch_share=1.0, ttl="1h", hit_rate=0.30)),
               ("batch, no cache", dict(invoices, batch_share=1.0, cached=False))]
    show.table([[label, usd(1000 * task_cost(r), 2), pct(task_cost(r) / task_cost(invoices) - 1)] for label, r in options],
               headers=["invoice_coding", "per 1,000 invoices", "against today"])
    show.note("At the low end of the range, 1-hour writes cost more than they save: the 'no cache' batch is cheaper. "
              "Read the hit rate from the usage of your first batch before choosing.")
    # The longer the prefix, the more a lost hit costs. On the 30,000-token
    # prefix of quote_drafts it is more than the batch discount gives back.
    live = dict(quotes, ttl="1h", hit_rate=chosen["quote_drafts"][1]["1h"][0])
    show.value("a long prefix, quote_drafts", f"real time, 1-hour entries, hit rate {live['hit_rate']:.2f}: "
               f"{usd(task_cost(live), 3)} per task; in a batch at 0.30: "
               f"{usd(task_cost(dict(live, batch_share=1.0, hit_rate=0.30)), 3)}")

    # ----------------------------------------------------------------- 10 --
    show.step("10. A range, the assumptions beside it, and a note a model writes")
    # One number invites the reply "but you said 24,000". A forecast is a
    # RANGE plus the assumptions that produced it. Each uncertain input gets a
    # low, an expected and a high value (data/01_plan.json), every simulated
    # quarter draws each input from a triangle over those three, and the range
    # is read from the sorted results.
    uncertain = PLAN["uncertain_inputs"]

    def one_quarter(pick):
        """The quarter's cost when `pick(low, expected, high, higher_is_dearer)` chooses each input."""
        growth = {n: pick(g["low"], g["expected"], g["high"], True) for n, g in PLAN["monthly_growth"].items()}
        drawn = fleet
        for item in uncertain:
            current = fleet[item["route"]][item["input"]]
            if item["kind"] == "factor":
                value = current * pick(item["low"], item["expected"], item["high"], True)
            else:                                # a value, here a hit rate: higher is CHEAPER
                value = pick(item["low"], min(max(current, item["low"]), item["high"]), item["high"], False)
            drawn = changed(drawn, item["route"], **{item["input"]: value})
        return total(quarter_cost(drawn, tasks[base], growth))

    rng = random.Random(1410)
    outcomes = sorted(one_quarter(lambda low, mode, high, _: rng.triangular(low, high, mode)) for _ in range(DRAWS))
    p10, p50, p90 = (percentile(outcomes, share) for share in (0.10, 0.50, 0.90))
    best_case = one_quarter(lambda low, mode, high, dearer: low if dearer else high)
    worst_case = one_quarter(lambda low, mode, high, dearer: high if dearer else low)
    show.table([["every input at its expected value", usd(quarter)],
                [f"P10 / P50 / P90 of {DRAWS:,} simulated quarters", f"{usd(p10)} / {usd(p50)} / {usd(p90)}"],
                ["every input at its cheap end / its dear end", f"{usd(best_case)} / {usd(worst_case)}"]],
               headers=["forecast for the quarter", "dollars"])
    rows = [[f"{n}: growth per month", f"{100 * g['low']:.0f}%", f"{100 * g['expected']:.0f}%",
             f"{100 * g['high']:.0f}%", g["source"]] for n, g in PLAN["monthly_growth"].items()]
    for item in uncertain:
        cells = [item[k] if item[k] is not None else fleet[item["route"]][item["input"]] for k in ("low", "expected", "high")]
        rows.append([f"{item['route']}: {item['input']}"]
                    + [f"x{c:.2f}" if item["kind"] == "factor" else f"{c:.2f}" for c in cells] + [item["source"]])
    show.table(rows, headers=["assumption", "low", "expected", "high", "where it comes from"])
    chat_hit = next(item for item in uncertain if item["input"] == "hit_rate")
    show.say(f"""
        Quote the P10 to P90 range. The two corner cases are {usd(worst_case - best_case)} apart and
        describe quarters in which every input goes wrong (or right) together,
        which is far less likely than any one of them going wrong. The middle
        of the range sits {usd(abs(p50 - quarter))} {'above' if p50 > quarter else 'below'} the "expected" answer, because
        several ranges have more room on the dear side. The desk_chat hit rate
        is a clear case: it can fall by {100 * (chat_route["hit_rate"] - chat_hit["low"]):.0f} points but rise by only {100 * (chat_hit["high"] - chat_route["hit_rate"]):.0f}. Inputs
        that are not in the table are held at their November values. That is an
        assumption too.
    """)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    forecast = {"quarter": PLAN["quarter"], "base_month": base, "expected_usd": round(quarter),
                "p10_usd": round(p10), "p50_usd": round(p50), "p90_usd": round(p90),
                "decisions_not_yet_included": {"quote_drafts_cache_lifetime_usd": -round(ttl_saving),
                                               "batch_split_usd": -round(batch_saving)},
                "assumptions": {"monthly_growth": PLAN["monthly_growth"], "uncertain_inputs": uncertain,
                                "known_changes": PLAN["known_changes"], "prices": pricing.PRICE_SNAPSHOT},
                "refit_when": f"a route's month differs from its forecast by more than {100 * ACCEPT:.0f}%"}
    (OUTPUT / "forecast.json").write_text(json.dumps(forecast, indent=2) + "\n", encoding="utf-8")
    show.value("written", (OUTPUT / "forecast.json").relative_to(ROOT).as_posix())

    # A MODEL IN THE LOOP. The owner wants three sentences, not three tables.
    # Wording is a good job for a model; arithmetic is not. So the model gets
    # the computed facts, and code checks every number in its reply against
    # them before anyone reads the note.
    driver = f"{top[0]} ({top[1]})"
    facts = (f"Forecast of Claude API spend for {PLAN['quarter'][0]} to {PLAN['quarter'][-1]}, in US dollars.\n"
             f"Middle of the range (P50): {round(p50)}. Low (P10): {round(p10)}. High (P90): {round(p90)}.\n"
             f"If every input goes wrong at once: {round(worst_case)}. If every input goes right: {round(best_case)}.\n"
             f"The input that moves the forecast most: {driver}.\n"
             f"Last month's bill: {round(bill[base])}. Decisions not yet included: a longer cache lifetime on "
             f"quote_drafts (-{round(ttl_saving)}) and batching the two back-office routes (-{round(batch_saving)}).")
    # Offline, the scripted reply plants the classic mistake: it reports the
    # worst corner as the high end of the range.
    scripted = json.dumps({"headline_usd": round(p50), "low_usd": round(p10), "high_usd": round(worst_case),
                           "biggest_driver": driver,
                           "note": f"Plan for about {usd(p50)} next quarter. It could be as low as {usd(p10)} or as "
                                   f"high as {usd(worst_case)}. The number to watch is {driver}."})
    reply = chat([{"role": "user", "content": facts + "\n\nWrite the forecast note for the owner of the workshop: "
                   "three short sentences. headline_usd is the middle of the range, low_usd and high_usd are P10 and "
                   "P90, biggest_driver names the input that moves the forecast most."}],
                 system="You write short finance notes. Use only the numbers you are given. Answer with the JSON "
                        "the schema asks for.",
                 max_tokens=800, effort="low", output_schema=NOTE_SCHEMA, offline=scripted)
    note = parse_note(reply.text)
    problems = []
    if note is None:
        problems.append("no usable JSON in the reply")
    else:
        for key, truth in (("headline_usd", p50), ("low_usd", p10), ("high_usd", p90)):
            if abs(note[key] - truth) > 0.01 * truth:
                problems.append(f"{key} is {usd(note[key])}, the forecast says {usd(truth)}")
        if top[0].replace("_", " ") not in note["biggest_driver"].replace("_", " ").lower():
            problems.append(f"biggest_driver does not name {top[0]}")
    show.value("model reply", f"stop_reason {reply.stop_reason}; "
               f"{'accepted' if not problems else 'REJECTED: ' + '; '.join(problems)}")
    if problems:
        show.value("note, written by code", f"Plan for {usd(p50)} next quarter; the likely range is {usd(p10)} to "
                   f"{usd(p90)}. The number to watch is {driver}.")
    else:
        show.value("note, written by the model", note["note"])
    if reply.provider == "offline":
        show.note("Offline, the scripted reply quotes the worst corner as the high end: something for the check to catch.")

    # ----------------------------------------------------------------- 11 --
    show.step("11. The same arithmetic in Claude's products, and what to measure")
    # Every input of the model has a documented source. Names are from the
    # pages listed under SOURCES at the top of this file.
    show.table([
        ["the four meters, per reply", "usage.input_tokens, cache_creation_input_tokens, cache_read_input_tokens, output_tokens"],
        ["writes by lifetime", "usage.cache_creation.ephemeral_5m_input_tokens / ephemeral_1h_input_tokens"],
        ["how a reply was served", 'usage.service_tier: "standard", "priority" or "batch"'],
        ["a recorded month", "GET /v1/organizations/analytics/usage and /cost (beta; at most 31 days per request)"],
        ["prompt size before a change", "POST /v1/messages/count_tokens: free, an estimate, counted for the `model` you pass"],
        ["the lifetime of an entry", '"cache_control": {"type": "ephemeral", "ttl": "1h"}; without ttl, 5 minutes'],
        ["too short to cache", "under 512 tokens on the four models of the price table: no error, both cache meters 0"],
        ["a batch", "POST /v1/messages/batches; each entry is a custom_id and ordinary Messages `params`"],
        ["size of a batch", "100,000 requests or 256 MB; expires 24 h after creation; results kept 29 days"],
        ["fate of an entry", "result.type: succeeded, errored, canceled, expired (the last three are not billed)"],
        ["not accepted in a batch", "stream: true, speed (fast mode), fallbacks, max_tokens: 0, async tools"],
    ], headers=["what the model needs", "where it comes from"])
    # The recorded months of this lesson have the shape of this report. A
    # request can group by up to five dimensions; one workspace per route is
    # what makes the report readable per route.
    show.data({
        "method": "GET", "url": "https://api.anthropic.com/v1/organizations/analytics/usage",
        "headers": {"anthropic-version": "2026-10-21", "anthropic-beta": "analytics-usage-cost-2026-08-24",
                    "x-api-key": "<an Admin API key, from a secrets manager>"},
        "params": {"starting_at": "2026-11-01T00:00:00Z", "ending_at": "2026-12-01T00:00:00Z",
                   "group_by[]": ["workspace_id", "model", "service_tier"], "limit": 1000},
    }, "One month of usage per route (shown, not sent)")
    # One entry of the invoice batch. The shared prefix carries a 1-hour
    # breakpoint; the invoice itself comes after it.
    show.data({"custom_id": "invoice-2027-01-0001", "params": {
        "model": fleet["invoice_coding"]["model"], "max_tokens": 1024,
        "system": [{"type": "text", "text": "<chart of accounts and coding rules, about 3,500 tokens>",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
        "messages": [{"role": "user", "content": "<the text of one supplier invoice>"}]}},
        "requests[0] of POST /v1/messages/batches (shown, not sent)")
    show.data({"processing_status": "ended",
               "request_counts": {"processing": 0, "succeeded": 388, "errored": 4, "canceled": 0, "expired": 8}},
              "A finished batch, retrieved - RECORDED EXAMPLE (illustrative, not a measurement)")
    show.say("""
        Read those counts as step 9 does. The 12 entries that errored or
        expired cost nothing and go into the next batch, unless the error is
        an invalid request, which must be fixed first. Among the 388 that
        succeeded, check each stop_reason: a reply cut off at max_tokens was
        billed and still needs another attempt, and a refusal also arrives
        as "succeeded" (stop_reason "refusal"): whether it was billed depends
        on its category and on whether any output came first. Batch traffic has its own rate limits and does not
        use up the limits of the Messages API, so moving back-office work to
        a batch also frees room for the desk.
    """)
    # PRICE MODIFIERS THIS MODEL LEAVES OUT. Add a column for each one you use.
    show.table([
        ['inference_geo: "us"', "a multiplier on every meter (1.1x in the pages read for this lesson)"],
        ['speed: "fast" (fast mode)', "its own, higher price list on the models that offer it"],
        ["a single prompt above the long-prompt limit", "a dearer rate card on one model (see lab/pricing.py)"],
        ["server tools", "extra charges per use, for example per web search"],
    ], headers=["if you use", "the bill also has"])
    # WHAT TO MEASURE IN YOUR OWN SYSTEM, as one table to copy.
    show.table([
        ["tasks per route per month", "your own telemetry", "the plan's growth line"],
        ["requests and four meters per route", "the usage report, one workspace per route", "the model's prediction"],
        ["back-test error per route", "fit last month, predict this one", f"the {100 * ACCEPT:.0f}% bar; then the change log"],
        ["gaps between uses of each prefix", "request timestamps", "5 minutes and 1 hour"],
        ["batch turnaround and failure shares", "created_at, ended_at, request_counts", "each deadline class"],
        ["forecast against month to date", "lesson 11.3's burn rate", "the P10 to P90 range"],
    ], headers=["measure", "from", "compare with"])

    show.takeaways([
        "Model cost per route, not per fleet: tasks x turns x tokens per meter x the price "
        "table. An average over routes that differ a thousandfold describes none of them.",
        "Turns per task is the input to watch on an agent route: every turn sends the history "
        "again, so history tokens grow with the square of the turns, and only a working cache "
        "keeps most of that off the bill.",
        "Check the model twice: prices against the bill, then a back-test on a month the "
        "fit has not seen. A failed back-test points at a change in the system.",
        "A cache pays when the hit rate is above (w - 1) / (w - r); choose the lifetime from "
        "the gaps between requests, and price a broken cache before it happens.",
        "A batch with a real-time fallback saves about half of whatever it answers in time, so "
        "the deadline decides the saving. Failed items cost time, not money. Lost cache hits cost "
        "money: with a long prefix a batch can cost more than real time.",
        "Hand over a range with its assumptions and a rule for when to refit; let a model "
        "word the note and let code check its numbers.",
    ])

    # TRY THIS
    # --------
    # 1. In data/01_plan.json set the expected growth of parts_agent to 0.10.
    #    Which shortcut of step 5 is now closest, and does the top row of the
    #    sensitivity table change?
    # 2. In data/01_routes.json set "turns" of parts_agent to 9.5. How much of
    #    the sheet's error in step 3 goes away, and what is still wrong?
    # 3. In data/01_plan.json change "mean_gap_minutes" of quote_drafts to 4.
    #    The 1-hour entry still wins step 8. At 0.5 the 5-minute entry wins and
    #    the "quote_drafts, changed" line disappears. Find the gap where the
    #    choice flips. Why is the difference in cost so small there?
    # 4. In data/01_plan.json raise "unusable_share" to 0.20. The saving
    #    column of step 9 hardly moves: real time pays for unusable answers
    #    too. Then set "guard_hours" to 3 and read the 4 h row again.


if __name__ == "__main__":
    run_lesson(main)
