"""
Lesson 10.3: Queues, backpressure and tenant quotas - staying up when demand exceeds the limit

WHAT YOU WILL LEARN
-------------------
* Why an unbounded queue turns a ten-minute rush into a much longer outage, and
  how to count the damage: throughput against goodput (answers that still
  arrive in time).
* How a bounded priority queue with deadlines sheds the right work, and how to
  tell callers "not now, come back in N seconds" (backpressure) so that they
  stop making the overload worse.
* How to divide one shared limit between tenants: fair share, weighted share,
  a token ledger per tenant, and what each isolation choice (a key, a
  workspace, a queue per tenant) does and does not give you.
* How to move work that can wait into a batch pipeline: the split by deadline,
  sizing batches, polling, partial failure, and when caching inside a batch
  pays for itself.

WHY IT MATTERS
--------------
Every Claude application runs under a limit: so many requests and tokens per
minute. On a busy evening demand goes over it. What happens next was decided
months earlier, usually without anyone noticing. If "requests wait in a list",
the list grows, every caller times out, and the service keeps paying for
answers nobody is waiting for, long after the rush has ended. If one customer's
script can fill that list, every other customer goes down with it. A system
that stays up decides in advance who waits, who is turned away, what the caller
is told, and which work never belonged on the live path at all.

HOW TO RUN
----------
    python run.py 10.3                    steps 1-6 and 8-11 are simulators; step 7 asks your local model
    python run.py 10.3 --offline          everything scripted, the same output every run
    python run.py 10.3 --provider claude  step 7 makes one small Claude call

WORDS USED
----------
limit           the most requests or tokens per minute the platform accepts from you.
queue           requests that have arrived and are waiting for their turn.
deadline        how long an answer is still useful to the caller.
throughput      requests answered per second, useful or not.
goodput         requests answered while the caller could still use the answer.
load shedding   refusing some work on purpose so that the rest is served in time.
backpressure    a signal that travels back to the caller: slow down, or come back later.
tenant          one customer of a shared service (here: one partner bike shop).
fair share      a split where nobody gets more until everyone who wants less is satisfied.
ledger          a running count per tenant of tokens reserved and tokens really used.
batch           many independent requests handed over together and answered later.
"""

import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, claude_request, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (the product facts in steps 5, 6, 8, 9 and 10 come from these pages)
#   https://platform.claude.com/docs/en/api/rate-limits
#   https://platform.claude.com/docs/en/api/errors
#   https://platform.claude.com/docs/en/build-with-claude/batch-processing
#   https://platform.claude.com/docs/en/api/messages/batches/retrieve
#   https://platform.claude.com/docs/en/api/messages/batches/results
#   https://platform.claude.com/docs/en/build-with-claude/prompt-caching
#   https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
#   https://platform.claude.com/docs/en/manage-claude/workspaces
#   https://platform.claude.com/docs/en/manage-claude/rate-limits-api
#   https://platform.claude.com/docs/en/manage-claude/api-keys
#   https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api
#   https://platform.claude.com/docs/en/api/service-tiers

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_10_3"     # files this lesson writes at run time

# Documented platform limits (batch-processing and workspaces pages).
BATCH_MAX_REQUESTS = 100_000        # requests in one Message Batch
BATCH_MAX_BYTES = 256_000_000       # "256 MB" for one batch, whichever limit comes first
BATCH_EXPIRY_HOURS = 24             # a batch that has not finished by then expires
WORKSPACE_DEFAULT_MAX = 1_000       # workspaces per organisation by default

# Our own planning numbers (design decisions of this lesson, not platform facts).
SIZE_MARGIN = 0.9                   # plan to 90% of the byte limit
MARGIN_HOURS = 1                    # slack kept before any deadline
MIN_BATCH_WINDOW_HOURS = 2          # a batch that would get less time than this is not tried
MAX_ATTEMPTS = 5                    # how often one caller comes back after "not now"
QUEUE_BOUND = 20                    # waiting requests one tenant may have (step 5)
QUANTUM = 500                       # tokens of credit per weight point and visit (step 5)
# The catalogue job is short rewrites in bulk: it runs on the cheapest model of lab/pricing.py.
BATCH_MODEL = min(pricing.MODELS, key=lambda name: pricing.MODELS[name].input)


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def pct(top, bottom):
    """A share as text; 'n/a' when there is nothing to divide by."""
    return "n/a" if not bottom else f"{100 * top / bottom:.0f}%"


# ---- The queue simulator (steps 2, 3 and 4) ----

def poisson(rng, mean):
    """Arrivals in one second when the average is `mean`. Real traffic is bursty."""
    limit, count, product = math.exp(-mean), 0, rng.random()
    while product > limit:
        count += 1
        product *= rng.random()
    return count


def simulate(load, policy, *, seconds, rush=None, pause=None, retry=None, seed=11):
    """Replay `seconds` of traffic through one of two designs and log every request.

    policy "fifo"     one list, first come first served, never refuses anything.
    policy "bounded"  a queue per class, served in priority order. A request is
                      admitted only if it can still be answered inside its
                      deadline; otherwise it is turned away AT THE DOOR, at once.
    pause             (start, length): the upstream said "retry-after: length".
    retry             what a turned-away caller does: None (gives up), "at_once"
                      (again every second) or "honour" (waits for its Retry-After)."""
    rng, jitter = random.Random(seed), random.Random(seed + 1)
    classes, mu, service = load["classes"], load["capacity_per_second"], load["service_seconds"]
    order = sorted(classes, key=lambda name: classes[name]["priority"])
    # The longest a request may WAIT and still be useful: its deadline minus the
    # time the model needs to answer.
    room = {c: classes[c]["deadline_seconds"] - service for c in order}
    queues, fifo, later = {c: deque() for c in order}, deque(), defaultdict(list)
    rate = {c: float(classes[c]["normal_per_second"]) for c in order}    # smoothed arrivals per second
    log, series, door, promises = [], [], [], []
    for now in range(seconds):
        key = "rush_per_second" if rush and rush[0] <= now < rush[1] else "normal_per_second"
        pause_left = max(0, pause[0] + pause[1] - now) if pause and now >= pause[0] else 0
        fresh = {c: poisson(rng, classes[c][key]) for c in order}
        arrivals = [(c, 1) for c in order for _ in range(fresh[c])] + later.pop(now, [])
        for c in order:
            rate[c] += 0.05 * (fresh[c] - rate[c])
        for cls, attempt in arrivals:
            if policy == "fifo":
                fifo.append((now, cls, attempt))
                continue
            # ADMISSION CONTROL. A request waits behind everything queued at its
            # own priority or above, and the classes above it keep arriving while
            # it waits. So its queue drains at the capacity MINUS the recent
            # arrival rate of the higher classes. An upstream pause is added on
            # top: nothing drains until it is over.
            rank = classes[cls]["priority"]
            ahead = sum(len(queues[c]) for c in order if classes[c]["priority"] <= rank)
            drain = max(0.1, mu - sum(rate[c] for c in order if classes[c]["priority"] < rank))
            wait = pause_left + ahead / drain
            if wait <= room[cls]:
                queues[cls].append((now, cls, attempt))
            elif cls == "bulk":
                log.append((now, cls, "deferred", 0, attempt))      # sent to the batch lane (step 8)
            else:
                # RETRY-AFTER FROM THE QUEUE. The callers already told to come back
                # will be ahead of this one, so they are counted too. Without them
                # every caller is given the same moment and they return as a herd.
                told = sum(1 for due in promises if due > now)
                retry_after = min(60, max(1, math.ceil(wait + told / drain - room[cls])))
                promises.append(now + retry_after)
                door.append({"second": now, "class": cls, "status": 503, "retry_after": retry_after,
                             "reason": f"upstream paused, {pause_left} s left" if pause_left
                             else "the queue ahead is longer than your deadline"})
                again = bool(retry) and attempt < MAX_ATTEMPTS
                if again:
                    delay = 1 if retry == "at_once" else retry_after + jitter.randrange(0, 4)
                    later[now + delay].append((cls, attempt + 1))
                log.append((now, cls, "bounced" if again else "rejected", 0, attempt))
        budget = 0 if pause_left else mu
        while budget:
            queue = fifo if policy == "fifo" else next((queues[c] for c in order if queues[c]), None)
            if not queue:
                break
            arrived, cls, attempt = queue.popleft()
            waited = now - arrived
            if policy == "bounded" and waited > room[cls]:
                # Checked again at the moment of sending: an answer that will be
                # too late is not worth a model call.
                log.append((arrived, cls, "expired", waited, attempt))
                continue
            budget -= 1
            log.append((arrived, cls, "in_time" if waited <= room[cls] else "late", waited, attempt))
        heads = [q[0][0] for q in (fifo, queues["chat"]) if q]
        series.append((len(fifo) + sum(len(q) for q in queues.values()), now - min(heads) if heads else 0))
    for arrived, cls, attempt in list(fifo) + [item for q in queues.values() for item in q]:
        log.append((arrived, cls, "queued", seconds - arrived, attempt))
    return {"log": log, "series": series, "door": door, "room": room}


def phase_rows(run, phases):
    """One table row per phase: what happened to the requests that ARRIVED in it."""
    rows = []
    for name, start, end in phases:
        part = [r for r in run["log"] if start <= r[0] < end]
        count = Counter(r[2] for r in part)
        ok = {cls: pct(sum(1 for r in part if r[1] == cls and r[2] == "in_time"),
                       sum(1 for r in part if r[1] == cls)) for cls in ("chat", "booking")}
        rows.append([name, len(part), count["in_time"], count["late"],
                     count["rejected"] + count["deferred"] + count["expired"],
                     ok["chat"], ok["booking"], f"{max((r[3] for r in part), default=0)} s"])
    return rows


def rows_by_class(run, classes):
    """[class, arrived, in time, turned away, share turned away] for one run."""
    rows = []
    for name in classes:
        mine = [r for r in run["log"] if r[1] == name]
        away = sum(1 for r in mine if r[2] in ("rejected", "deferred", "expired"))
        rows.append([name, len(mine), sum(1 for r in mine if r[2] == "in_time"), away, pct(away, len(mine))])
    return rows


def door_summary(run):
    """Step 4: callers, knocks on the door and losses, for chat and booking."""
    rows = [r for r in run["log"] if r[1] != "bulk"]
    return {"callers": sum(1 for r in rows if r[4] == 1), "knocks": len(rows),
            "in_time": sum(1 for r in rows if r[2] == "in_time"),
            "lost": sum(1 for r in rows if r[2] in ("rejected", "expired", "late")),
            "peak": max(Counter(r[0] for r in rows).values())}


# ---- Tenants: fair shares, a fair scheduler and a ledger (steps 5 and 6) ----

def fair_shares(limit, demand, weight):
    """Max-min fairness by "water-filling".

    Offer every tenant a slice of what is left, in proportion to its weight.
    Whoever wants less than its slice takes only what it wants and leaves; the
    rest is offered again to those still asking. When nobody is satisfied by the
    offer, they split it. Nobody can then get more without taking from a tenant
    that already has less per weight point."""
    share, asking, left = {t: 0.0 for t in demand}, set(demand), float(limit)
    while asking and left > 1e-6:
        total = sum(weight[t] for t in asking)
        offer = {t: left * weight[t] / total for t in asking}
        satisfied = [t for t in asking if demand[t] <= offer[t]]
        if not satisfied:
            share.update(offer)
            break
        for t in satisfied:
            share[t] = float(demand[t])
            left -= demand[t]
            asking.discard(t)
    return share


def tenant_run(book, policy, *, seconds=600, seed=5):
    """Ten minutes of tenant traffic under one shared token limit.

    policy "fifo"  one shared queue for everybody.
    policy "drr"   a queue per tenant, served by deficit round robin: the
                   scheduler visits the waiting tenants in a ring; at each visit
                   a tenant earns QUANTUM x weight tokens of credit and sends
                   while its credit covers a request. A tenant with nothing
                   waiting earns nothing, so unused share flows to the others."""
    rng = random.Random(seed)
    size, per_second = book["request_tokens"], book["shared_limit_tokens_per_minute"] / 60
    ids = [t["id"] for t in book["tenants"]]
    weight = {t["id"]: t["weight"] for t in book["tenants"]}
    queues, shared, ring = {i: deque() for i in ids}, deque(), deque(ids)
    credit = dict.fromkeys(ids, 0.0)
    out = {i: {"asked": 0, "served": 0, "shed": 0, "waits": []} for i in ids}
    budget, new_visit = 0.0, True

    def send(queue, now):
        arrived, owner = queue.popleft()
        out[owner]["served"] += 1
        out[owner]["waits"].append(now - arrived)

    for now in range(seconds):
        arrivals = [t["id"] for t in book["tenants"]
                    for _ in range(poisson(rng, t["demand_tokens_per_minute"] / 60 / size))]
        rng.shuffle(arrivals)                    # within one second nobody is always first
        for i in arrivals:
            out[i]["asked"] += 1
            queue, bound = (shared, QUEUE_BOUND * len(ids)) if policy == "fifo" else (queues[i], QUEUE_BOUND)
            if len(queue) >= bound:
                out[i]["shed"] += 1              # this caller gets "429, Retry-After"
            else:
                queue.append((now, i))
        budget = min(budget + per_second, 2 * per_second)
        while policy == "fifo" and shared and budget >= size:
            budget -= size
            send(shared, now)
        while policy == "drr" and budget >= size and any(queues.values()):
            i = ring[0]
            if queues[i] and new_visit:
                credit[i] += QUANTUM * weight[i]
            while queues[i] and credit[i] >= size and budget >= size:
                budget, credit[i] = budget - size, credit[i] - size
                send(queues[i], now)
            if queues[i] and credit[i] >= size:
                new_visit = False                # stopped by the budget: resume with this tenant
                break
            if not queues[i]:
                credit[i] = 0.0                  # credit cannot be saved up while idle
            ring.rotate(-1)
            new_visit = True
    return out


class TokenLedger:
    """One tenant's allowance for the current minute. RESERVE an estimate before
    the call (so that requests in flight cannot overshoot together), then SETTLE
    to the real `usage` and hand the difference back. Count what the LIMIT
    counts: for an input-token limit that is input_tokens plus
    cache_creation_input_tokens; cache reads do not count (rate-limits page)."""

    def __init__(self, allowance, settles=True):
        self.allowance, self.settles, self.reserved, self.used = allowance, settles, 0, 0

    def reserve(self, estimate):
        if self.reserved + self.used + estimate > self.allowance:
            return False
        self.reserved += estimate
        return True

    def settle(self, estimate, usage):
        self.reserved -= estimate
        self.used += (usage["input_tokens"] + usage.get("cache_creation_input_tokens", 0)
                      if self.settles else estimate)


def step_tenants(book):
    # The same service now serves partner shops (tenants) under ONE limit, this
    # time counted in tokens per minute. Four shops behave as usual. The fifth
    # runs a script that re-sends its whole order history through the chat
    # endpoint: fourteen times its usual traffic. Nobody is attacking anybody.
    tenants, limit, size = book["tenants"], book["shared_limit_tokens_per_minute"], book["request_tokens"]
    noisy = next(t["id"] for t in tenants if "usual_tokens_per_minute" in t)
    fifo, drr = tenant_run(book, "fifo"), tenant_run(book, "drr")

    def per_minute(requests):
        return requests * size / 10              # the run lasts ten minutes

    def k(tokens):
        return f"{tokens / 1000:.0f}k"

    # NAIVE: one shared queue. It has no idea who sent what, so it serves
    # tenants in proportion to how much they SEND: flooding is rewarded.
    asked = {i: per_minute(fifo[i]["asked"]) for i in fifo}
    show.value("shared limit", f"{k(limit)} tokens a minute; the tenants together ask for {k(sum(asked.values()))}")
    show.table([[t["id"], f"{t['plan']} x{t['weight']}", k(asked[t["id"]]), k(per_minute(fifo[t["id"]]["served"])),
                 pct(fifo[t["id"]]["served"], fifo[t["id"]]["asked"]),
                 f"{statistics.median(fifo[t['id']]['waits']):.0f} s"] for t in tenants],
               headers=["tenant", "plan, weight", "asks /min", "served /min", "of its demand", "median wait"])
    show.say(f"""
        One shared queue: every tenant gets roughly the same fraction of what it
        asked for, so {noisy} takes {pct(fifo[noisy]["served"], sum(o["served"] for o in fifo.values()))}
        of the whole limit, and the {len(tenants) - 1} well-behaved shops lose
        requests and wait as long as the flooding one. That is the noisy
        neighbour.
    """)

    # THE FIX has two parts. A TARGET: the fair share of each tenant, computed by
    # fair_shares(). Equal weights treat all shops alike; weights let a plan buy
    # a larger slice. And a MECHANISM that reaches the target without knowing
    # the demand in advance: a queue per tenant and a fair scheduler.
    equal = fair_shares(limit, asked, dict.fromkeys(asked, 1))
    weighted = fair_shares(limit, asked, {t["id"]: t["weight"] for t in tenants})
    show.table([[i, k(asked[i]), k(equal[i]), k(weighted[i]), k(per_minute(drr[i]["served"])),
                 f"{statistics.median(drr[i]['waits']):.0f} s", pct(drr[i]["shed"], drr[i]["asked"])] for i in asked],
               headers=["tenant", "asks /min", "equal share", "weighted share", "scheduler served",
                        "median wait", "turned away"])
    cut = [i for i in asked if i != noisy and equal[i] < asked[i] - 500]
    # Who is turned away is read from the run, so the text stays true under TRY THIS 3.
    away = [i for i in asked if pct(drr[i]["shed"], drr[i]["asked"]) != "0%"]
    gap = max(abs(per_minute(drr[i]["served"]) - weighted[i]) / max(1, weighted[i]) for i in asked)
    show.say(f"""
        With equal weights {", ".join(cut) or "no other shop"} would be cut as well. With
        weights every shop that stays inside its slice is served in full.
        Turned away in this run, each with a 429 and a Retry-After of its own:
        {", ".join(away) or "nobody"}. A tenant that asks for more than its weighted share
        gets what the others leave, and the rest never notice. The "scheduler
        served" column is measured from the simulated run, not copied from the
        target: the two differ by at most {100 * gap:.0f}%.
    """)

    # THE LEDGER. A quota is enforced per tenant per minute, in tokens. Two
    # mistakes make a ledger far too strict, and one made-up request shape shows
    # both: a support conversation with a 26,000-token cached knowledge prefix
    # and 2,000 fresh tokens. Before the call nobody knows whether the cache
    # will hit, so the estimate is the full 28,000.
    allowance = limit - sum(t["demand_tokens_per_minute"] for t in tenants if t["id"] != noisy)
    estimate, usage = 28_000, {"input_tokens": 2_000, "cache_read_input_tokens": 26_000,
                               "cache_creation_input_tokens": 0}
    rows = []
    for label, settles in (("reserve, then settle to usage", True), ("charge the estimate, never settle", False)):
        ledger, sent = TokenLedger(allowance, settles), 0
        while sent < 1000 and ledger.reserve(estimate):
            ledger.settle(estimate, usage)
            sent += 1
        rows.append([label, sent, f"{ledger.used:,}", f"{allowance - ledger.used:,}"])
    show.table(rows, headers=[f"ledger for {noisy} ({allowance:,} a minute)", "requests let through",
                              "tokens counted", "left unused"])
    show.note("Output tokens have their own limit and need their own ledger. All token counts are made up.")
    return pct(min(per_minute(drr[i]["served"]) / weighted[i] for i in asked if i != noisy), 1)


def step_isolation(book):
    # Where can the wall between tenants stand? What the Claude platform itself
    # offers (workspaces and rate-limits pages): rate limits belong to the
    # organisation; a workspace can be given LOWER limits of its own (requests,
    # input tokens, output tokens per minute) and a spend limit; batches, files
    # and, on the Claude API, prompt caches are scoped to a workspace. The pages
    # in SOURCES describe no rate limit per API key, so a key per tenant buys
    # attribution (usage reports can be grouped by key) and a way to switch one
    # tenant off, not a share of the limit.
    show.table([
        ["an API key per tenant", "usage reports, revocation", "throughput", "-"],
        ["a workspace per tenant or plan", "rate and spend caps, data scope", "a guaranteed floor", "about an hour"],
        ["a quota ledger in your gateway", "tokens per tenant per minute", "waiting time", "seconds"],
        ["a queue per tenant", "waiting time, fair order", "the limit itself", "seconds"],
    ], headers=["wall", "separates", "does not give", "a change takes"])
    # A CAP IS NOT A RESERVATION. Organisation limits always apply, even when the
    # workspace limits add up to more. So a workspace limit says "never more
    # than", not "always at least". What a group can count on is what is left
    # when every OTHER group is at its cap: its floor.
    limit, tenants, usual = book["shared_limit_tokens_per_minute"], book["tenants"], Counter()
    for tenant in tenants:
        usual[f"{tenant['plan']} shops"] += tenant.get("usual_tokens_per_minute", tenant["demand_tokens_per_minute"])
    rows = []
    for label, caps in (("generous caps", {"gold shops": 300_000, "standard shops": 200_000}),
                        ("caps from floors", {"gold shops": 260_000, "standard shops": 180_000})):
        for name, cap in caps.items():
            floor = max(0, limit - sum(other for group, other in caps.items() if group != name))
            rows.append([label, name, f"{cap:,}", f"{floor:,}", f"{usual[name]:,}",
                         "yes" if floor >= usual[name] else "NO"])
    show.table(rows, headers=["proposal", "workspace", "cap /min", "floor /min", "usual demand", "floor covers it"])
    noisy = next(t for t in tenants if "usual_tokens_per_minute" in t)
    safe_cap = limit - sum(t["demand_tokens_per_minute"] for t in tenants if t is not noisy)
    show.value("largest safe cap", f"{safe_cap:,} a minute for {noisy['id']}: the limit minus the others' usual need")
    show.say("""
        Both proposals add up to more than the limit, which is allowed. The
        first leaves each group a floor below its usual demand: one flooded
        workspace can starve the other. The rule for the second: a group's cap
        is at most the limit minus the usual demand of everybody else. Inside
        one workspace the tenants still share one bucket, so the scheduler and
        the ledger of step 5 stay.
    """)
    show.value("workspaces", f"{WORKSPACE_DEFAULT_MAX:,} per organisation by default: one per shop works for dozens "
               "of shops, not for thousands")
    return safe_cap


# ---- The batch lane (steps 7, 8 and 9) ----

def parse_jobs(text, ids):
    """{ticket id: facts} for every well-formed entry of the reply. A local model
    may add prose, skip a ticket or write a number as text: such entries are left out."""
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return {}
    jobs = data.get("jobs") if isinstance(data, dict) else None
    found = {}
    for entry in jobs if isinstance(jobs, list) else []:
        if not isinstance(entry, dict) or entry.get("id") not in ids:
            continue
        waiting, hours, items = entry.get("someone_waiting"), entry.get("deadline_hours"), entry.get("items")
        numbers_ok = all(isinstance(n, (int, float)) and not isinstance(n, bool) for n in (hours, items))
        if isinstance(waiting, bool) and numbers_ok and hours >= 0 and items >= 1:
            found[entry["id"]] = {"someone_waiting": waiting, "deadline_hours": float(hours), "items": int(items)}
    return found


def route(facts, spare_per_hour, queue_limit):
    """The lane for one job, decided by code from three facts. Returns (lane, why).

    The break-even is the WORST case of a batch, not its usual speed: up to 24
    hours, then expiry. A batch-only plan needs one such window per wave plus one
    more to resubmit what failed. With less time, a batch is still worth a try if
    the live lane could finish the whole job after a fixed cut-over moment."""
    if facts["someone_waiting"]:
        return "live, first in line", "a person is waiting"
    live_hours = facts["items"] / spare_per_hour            # the whole job on the live lane
    if facts["deadline_hours"] - live_hours - MARGIN_HOURS < MIN_BATCH_WINDOW_HOURS:
        return "live queue, behind chat", "too little slack to try a batch"
    worst = (math.ceil(facts["items"] / queue_limit) + 1) * BATCH_EXPIRY_HOURS
    if facts["deadline_hours"] >= worst:
        return "batch + second batch", f"worst case {worst} h fits in {facts['deadline_hours']:g} h"
    return "batch, then cut over", f"cut over {live_hours + MARGIN_HOURS:.1f} h before the deadline"


def step_intake(provider, spare_per_hour, queue_limit):
    # WHO DECIDES THE PRIORITY? Not the caller: every caller says "urgent". The
    # lane follows from facts: is a person waiting, when is the result needed,
    # how many requests is it. Work requests arrive as free text, so a model
    # extracts those three facts (its system prompt and JSON schema are in
    # data/03_job_tickets.json). The DECISION is made by route(): plain code
    # that can be tested and that no wording can talk round.
    book = load_json("03_job_tickets.json")
    tickets, recorded = book["tickets"], {entry["id"]: entry for entry in book["recorded_extraction"]["jobs"]}
    ids = [t["id"] for t in tickets]
    messages = [{"role": "user", "content": "Work requests:\n" + "\n".join(
        f"{t['id']}: {t['text']}" for t in tickets) + "\nReturn one entry per request."}]
    reply = chat(messages, system=book["system"], output_schema=book["schema"], max_tokens=600, effort="low",
                 offline=json.dumps(book["recorded_extraction"]))
    show.reply(reply, "extraction")
    found = parse_jobs(reply.text, ids) if reply.stop_reason == "end_turn" else {}
    missing = [i for i in ids if i not in found]
    if missing:
        show.note(f"No usable facts for {', '.join(missing)} in this reply ({provider}): the recorded "
                  "extraction is used for them, so the rest of the lesson can go on.")
    facts = {i: found.get(i) or {key: recorded[i][key] for key in ("someone_waiting", "deadline_hours", "items")}
             for i in ids}
    rows, loud_in_batch = [], 0
    for ticket in tickets:
        fact = facts[ticket["id"]]
        loud = bool(re.search(r"urgent|asap|top priority", ticket["text"], re.I))
        lane, why = route(fact, spare_per_hour, queue_limit)
        loud_in_batch += loud and lane.startswith("batch")
        rows.append([ticket["id"], "yes" if loud else "-", "yes" if fact["someone_waiting"] else "no",
                     f"{fact['deadline_hours']:g} h", f"{fact['items']:,}", lane, why])
    show.table(rows, headers=["job", "loud", "waits", "deadline", "items", "lane", "why"])
    show.say(f"""
        {loud_in_batch} of the jobs that shout end up in a batch lane, because
        nobody is waiting and the deadline is hours or days away. The lane comes
        from the facts, not from the tone. "Spare capacity" in route() is the
        night-time headroom of the live lane: {spare_per_hour:,} requests an hour
        in this lesson's made-up traffic.
    """)
    return facts


def plan_batches(sizes, max_requests, max_bytes):
    """Pack entries into batches in order; close a batch when EITHER limit is reached."""
    batches, count, total = [], 0, 0
    for size in sizes:
        if count and (count == max_requests or total + size > max_bytes):
            batches.append((count, total))
            count = total = 0
        count, total = count + 1, total + size
    return batches + [(count, total)] if count else batches


def step_batch_sizing(job, facts, spare_per_hour):
    # The catalogue job: one request per product description. What the platform
    # documents for one Message Batch:
    #   * at most 100,000 requests or 256 MB, whichever comes first (a create
    #     request that is too large is refused with 413 request_too_large);
    #   * each entry is a `custom_id` (1 to 64 letters, digits, hyphens or
    #     underscores, unique in the batch) plus `params`, an ordinary Messages
    #     request. EVERY entry carries its full system prompt: a cached prefix
    #     saves money on tokens, it does not make the entry smaller;
    #   * `params` are validated while the batch runs, so a mistake shows up only
    #     when the whole batch has ended, in the result of every entry that carries
    #     it. Send ONE such request to the Messages API first;
    #   * a separate limit caps how many batch requests may wait in the processing
    #     queue at once. It depends on your usage tier: put yours in the data file.
    # The pages do not say how the bytes are counted, so the plan stops at 90%.
    rng, rows, plans = random.Random(23), [], {}
    for label, prefix_tokens in (("item text only", 0), ("item + style guide", job["style_guide_tokens"])):
        prefix = prefix_tokens * job["bytes_per_token"]
        sizes = [job["envelope_bytes"] + prefix + rng.randrange(*job["item_bytes"]) for _ in range(job["items"])]
        plans[label] = plan_batches(sizes, BATCH_MAX_REQUESTS, int(SIZE_MARGIN * BATCH_MAX_BYTES))
        count, total = plans[label][0]
        rows.append([label, f"{sum(sizes) / len(sizes):,.0f}", len(plans[label]), f"{count:,} requests",
                     f"{total / 1e6:.0f} MB", "request count" if count == BATCH_MAX_REQUESTS else "bytes"])
    show.table(rows, headers=["each entry holds", "bytes each", "batches", "first batch", "its size", "closed by"])
    waves = math.ceil(job["items"] / job["your_batch_queue_limit"])
    show.value("processing queue", f"{job['your_batch_queue_limit']:,} batch requests at once on this account, "
               f"so {job['items']:,} items go in {waves} waves")

    # AGAINST THE DEADLINE. The documentation says most batches finish within an
    # hour. That is the usual case, not a promise: the contract is "ended within
    # 24 hours, and whatever was not reached is marked expired". Plan with 24.
    deadline, live_hours = facts["deadline_hours"], facts["items"] / spare_per_hour
    worst = (waves + 1) * BATCH_EXPIRY_HOURS
    plans_table = [
        ["all on the live lane at night", f"{live_hours:.1f} h", live_hours + MARGIN_HOURS,
         "full price; uses the live limit"],
        ["batch + second batch", f"{worst} h", worst + MARGIN_HOURS, "leftovers go into one more batch"],
        ["batch, then cut over", "the deadline", live_hours + MARGIN_HOURS + MIN_BATCH_WINDOW_HOURS,
         f"cancel, go live {live_hours + MARGIN_HOURS:.1f} h before"],
    ]
    show.table([[name, worst_case, f"{start:.1f} h before", "yes" if deadline >= start else "NO", note]
                for name, worst_case, start, note in plans_table],
               headers=["plan", "worst case", "latest start", f"fits in {deadline:g} h", "note"])
    lane, why = route(facts, spare_per_hour, job["your_batch_queue_limit"])
    show.value("route() picks", f"{lane} ({why})")
    return len(plans["item + style guide"])


def poll_times(ended_after, first, factor, cap):
    """The seconds at which a poller looks, until the first look after the batch ended."""
    times, gap, now = [], first, 0
    while now < ended_after:
        now += gap
        times.append(now)
        gap = min(cap, gap * factor)
    return times


def triage(result):
    """What to do with ONE line of a batch results file. Decide from the typed
    fields (result.type, stop_reason, error.type), never from message text."""
    kind = result.get("type")
    if kind == "succeeded":
        stop = (result.get("message") or {}).get("stop_reason")
        return {"end_turn": "store", "max_tokens": "resubmit with a larger max_tokens",
                "refusal": "review: another model or a person"}.get(stop, "review")
    if kind == "errored":
        error_type = ((result.get("error") or {}).get("error") or {}).get("type")
        if error_type in ("api_error", "overloaded_error", "timeout_error", "rate_limit_error"):
            return "resubmit unchanged"          # transient: the same request may pass next time
        return "fix the request first" if error_type == "invalid_request_error" else "review"
    return {"expired": "resubmit unchanged", "canceled": "resubmit if still wanted"}.get(kind, "review")


def break_even_hit_rate(model, write_multiplier):
    """The cache hit rate above which caching a shared prefix is cheaper than not.

    Per prefix token, in units of the normal input price: a hit costs r (cache
    read price / input price), a miss costs w (the cache-write multiplier), no
    caching costs 1. Break-even: h*r + (1-h)*w = 1, so h = (w - 1) / (w - r).
    Check with w=2, r=0.05: h = 1/1.95 = 0.513, and 0.513*0.05 + 0.487*2 = 1.00."""
    price = pricing.MODELS[model]
    return (write_multiplier - 1) / (write_multiplier - price.cache_read / price.input)


def step_batch_results(job, batch_count):
    trial = job["trial_batch"]
    # POLLING. A batch starts with processing_status "in_progress" and becomes
    # "ended" when every request has a result ("canceling" in between if you
    # cancel it). You find out by asking. Every look counts against the Batches
    # API's own requests-per-minute limit, and a job with hours of slack gains
    # nothing from knowing ten seconds sooner.
    ended, rows = trial["ended_after_seconds"], []
    for label, (first, factor, cap) in (("every 5 s", (5, 1, 5)), ("30 s, doubling, at most 10 min", (30, 2, 600))):
        times = poll_times(ended, first, factor, cap)
        rows.append([label, len(times), batch_count * 60 // first, f"{times[-1] - ended} s"])
    show.table(rows, headers=["poll schedule", "looks per batch", f"calls /min at the start, {batch_count} batches",
                              "noticed late by"])
    show.note(f"Simulated: a trial batch that ended after {ended // 60} minutes. The Batches API limit in the "
              f"data file is {job['your_batch_requests_per_minute']:,} requests a minute.")

    # PARTIAL FAILURE IS THE NORMAL CASE. An ended batch is not a finished job.
    # Its results file has one line per request, in ANY order, matched by
    # custom_id, with one of four result types:
    #   succeeded  a normal message. Still check stop_reason: a reply cut off at
    #              max_tokens and a refusal both arrive as "succeeded".
    #   errored    no message, with an error object. A transient error (api_error,
    #              overloaded_error, timeout_error, rate_limit_error) may pass on a
    #              resubmit; an invalid, unauthorised or unbillable request fails
    #              again until it is fixed.
    #   expired    the 24 hours ran out before the request was reached. A batch
    #              that ended sooner, like the trial here, has none.
    #   canceled   you cancelled the batch before the request was reached.
    # The last three are not billed. Results can be fetched for 29 days after
    # the batch was CREATED.
    lines, unreadable = [], 0
    for raw in (DATA / "03_batch_results.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            lines.append(json.loads(raw))
        except ValueError:
            unreadable += 1
    by_id = {line["custom_id"]: line.get("result") or {} for line in lines
             if isinstance(line, dict) and "custom_id" in line}
    counts = trial["recorded_batch_object"]["request_counts"]
    show.value("results read", f"{len(by_id)} lines ({unreadable} unreadable); the batch object counts "
               f"{sum(value for name, value in counts.items() if name != 'processing')} results")
    # RECONCILE first: the ids you submitted against the ids you got back. A line
    # missing from an ended batch is a broken download: read the file again.
    actions = {cid: triage(by_id[cid]) if cid in by_id else "read the results file again"
               for cid in trial["submitted_custom_ids"]}
    show.table([[action, count, ", ".join([cid for cid, a in actions.items() if a == action][:3])
                 + (" ..." if count > 3 else "")] for action, count in Counter(actions.values()).most_common()],
               headers=["action", "requests", "custom_ids (first three)"])
    # IDEMPOTENT STORE. Results are written under their custom_id, so applying
    # the same file twice changes nothing, and the next batch holds only new work.
    store = {}
    for _ in range(2):
        store.update({cid: by_id[cid]["message"]["content"] for cid, action in actions.items() if action == "store"})
    resubmit = [cid for cid, action in actions.items() if action == "resubmit unchanged"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "stored_results.json").write_text(json.dumps(store, indent=2), encoding="utf-8")
    (OUTPUT / "next_batch_ids.json").write_text(json.dumps(resubmit, indent=2), encoding="utf-8")
    show.value("after two passes", f"{len(store)} stored, {len(resubmit)} ids in the next batch, "
               f"{len(actions) - len(store) - len(resubmit)} need a decision first")
    show.value("written to", OUTPUT.relative_to(ROOT).as_posix())

    # BATCH PLUS CACHE. Both discounts apply together, and the documentation
    # suggests the 1-hour cache lifetime because a batch can run longer than 5
    # minutes. But requests in a batch run side by side, so cache hits are "best
    # effort": the docs quote typical hit rates from 30% to 98%. A miss pays the
    # cache WRITE price, which is higher than normal input. Below a break-even
    # hit rate, caching makes the batch dearer.
    show.table([[model, f"{price.cache_read / price.input:.3f}",
                 f"{100 * break_even_hit_rate(model, pricing.CACHE_WRITE_5M):.1f}%",
                 f"{100 * break_even_hit_rate(model, pricing.CACHE_WRITE_1H):.1f}%"]
                for model, price in pricing.MODELS.items()],
               headers=["model", "cache read / input price", "break-even, 5-min cache", "break-even, 1-hour cache"])
    usages = [result["message"].get("usage", {}) for result in by_id.values() if result.get("type") == "succeeded"]
    reads = sum(u.get("cache_read_input_tokens", 0) for u in usages)
    writes = sum(u.get("cache_creation_input_tokens", 0) for u in usages)
    hit = reads / (reads + writes) if reads + writes else 0.0
    price = pricing.MODELS[BATCH_MODEL]

    def prefix_cost(hit_rate):       # cost of the shared prefix, as a multiple of sending it uncached
        return hit_rate * price.cache_read / price.input + (1 - hit_rate) * pricing.CACHE_WRITE_1H

    show.value("trial batch hit rate", f"{100 * hit:.0f}%: the prefix costs {prefix_cost(hit):.2f}x its uncached "
               f"price ({BATCH_MODEL}, 1-hour cache)")
    show.value("at a 30% hit rate", f"{prefix_cost(0.30):.2f}x: dearer than no cache at all")
    show.say(f"""
        The hit rate is read from the usage of the result lines:
        cache_read_input_tokens against cache_creation_input_tokens. Run a small
        batch first and measure before the big one. Price ratios come from
        lab/pricing.py ({pricing.PRICE_SNAPSHOT}); the trial results are illustrative
        data, not a measurement.
    """)
    return {"not_stored": f"{len(actions) - len(store)} of {len(actions)}", "hit_rate": f"{100 * hit:.0f}%"}


def step_product(job, safe_cap):
    show.note("Shapes only, from the pages listed in SOURCES. Nothing in this step is sent anywhere.")
    show.table([
        ["upstream backpressure", "429 rate_limit_error + retry-after header; 529 overloaded_error"],
        ["distance to the limit", "anthropic-ratelimit-*-remaining and -reset response headers"],
        ["a cap per group of tenants", "workspace rate limits (Console or Rate Limits API)"],
        ["which workspace was charged", "anthropic-workspace-id response header"],
        ["a lane for work that can wait", "Message Batches API, with rate limits of its own"],
        ["bought priority", "service tiers: marked legacy in the documentation"],
    ], headers=["idea in this lesson", "what the platform gives you"])
    # (a) BACKPRESSURE FROM THE UPSTREAM. A 429 says which limit was exceeded.
    # When it carries a retry-after header, that is the pause of step 4. A 429
    # for the monthly spend cap never carries one, and retries keep failing until
    # the next calendar month or a higher limit: tell it apart by
    # error.details.error_code, not by the message text (lessons 2.5 and 10.1).
    # A 529 means the API itself is overloaded.
    #
    # (b) THE BATCH LANE. The Batches API has its own limits (requests per minute
    # on its endpoints, and batch requests waiting in the queue). The docs state
    # that using it does not affect the rate limits of the Messages API, and
    # that it is not subject to the ramp limits that follow a sharp rise in live
    # traffic. Moving bulk work here gives the live lane its limit back. Not
    # accepted in a batch entry: stream, speed, fallbacks, max_tokens 0, async tools.
    system = [{"type": "text", "text": "(the style guide: the same text, byte for byte, in every entry)",
               "cache_control": {"type": "ephemeral", "ttl": "1h"}}]
    params = claude_request([{"role": "user", "content": "Rewrite this product description: (item text)"}],
                            system=system, max_tokens=job["max_tokens"], model=BATCH_MODEL)
    show.data({"requests": [{"custom_id": job["trial_batch"]["submitted_custom_ids"][0], "params": params},
                            "... one entry per item ..."]}, "POST /v1/messages/batches")
    show.data(job["trial_batch"]["recorded_batch_object"],
              "RECORDED EXAMPLE (illustrative, not a measurement): GET /v1/messages/batches/{id} after the end")
    # The results then come from GET /v1/messages/batches/{id}/results as the
    # .jsonl lines that step 9 triaged.
    #
    # (c) A CAP FOR A WORKSPACE, from code, with Admin API credentials. The
    # platform enforces the LOWER of this value and the organisation's limit,
    # and a change takes effect within about an hour: a workspace cap is a
    # fence you put up in advance, not a control you turn during an incident.
    # The rate_limit_id comes from the list endpoint. Per the docs, setting
    # workspace rate limits is not available on Claude Platform on AWS.
    # Two input limiter types can be set, input_tokens_per_minute and
    # input_tokens_per_minute_cache_aware, and the pages read do not define the
    # difference: use the one the list endpoint shows for your model group, and
    # check what it counts before you copy a cap from a ledger without cache reads.
    show.data({"method": "POST",
               "path": "/v1/organizations/workspaces/{workspace_id}/rate_limits/{rate_limit_id}",
               "body": {"limits": [{"type": "input_tokens_per_minute", "value": safe_cap}]}},
              "Set a workspace limit (the cap computed in step 6)")
    # (d) SERVICE TIERS. The request field service_tier ("auto" or
    # "standard_only") and the usage.service_tier field of a reply exist, but
    # the page is marked legacy and Priority Tier commitments are no longer
    # sold. Do not design a new system around buying a way past the queue.


def main() -> None:
    show.title("Lesson 10.3: Queues, backpressure and tenant quotas")
    provider = current_provider()
    load, book, job = load_json("03_workload.json"), load_json("03_tenants.json"), load_json("03_batch_job.json")
    classes, mu = load["classes"], load["capacity_per_second"]
    rush, run_seconds = (load["rush"]["starts_second"], load["rush"]["ends_second"]), load["run_seconds"]
    phases = [("before the rush", 0, rush[0]), ("the rush", *rush), ("after the rush", rush[1], run_seconds)]

    show.step("1. One limit, three kinds of work, one Friday evening")
    # Spoke & Sprocket runs one assistant service for its own shops and for
    # partner shops. Everything it does ends in a call to the model, and the
    # platform accepts only so many calls. Here that limit is simply "10
    # requests a second"; lesson 10.2 shows how to find the number that binds
    # for you (requests, input tokens or output tokens per minute).
    # Three classes of work share the limit. What separates them is not how
    # important somebody says they are, but the DEADLINE: how long the answer
    # is still worth having.
    show.table([[name, c["what"], f"{c['deadline_seconds']} s", c["normal_per_second"], c["rush_per_second"]]
                for name, c in classes.items()],
               headers=["class", "who is behind it", "deadline", "normal /s", "rush /s"])
    normal = sum(c["normal_per_second"] for c in classes.values())
    peak = sum(c["rush_per_second"] for c in classes.values())
    grow, length = peak - mu, rush[1] - rush[0]
    show.value("limit", f"{mu} requests a second (made up for this lesson)")
    service, chat_deadline = load["service_seconds"], classes["chat"]["deadline_seconds"]
    show.value("model time", f"{service} s per answer (made up), so chat can WAIT at most "
               f"{chat_deadline - service} s of its {chat_deadline} s deadline")
    show.value("normal demand", f"{normal} a second = {pct(normal, mu)} of the limit")
    show.value("rush demand", f"{peak} a second = {pct(peak, mu)} of the limit, for {length // 60} minutes")
    show.note("All traffic in this lesson is simulated with a fixed seed. The numbers show the "
              "arithmetic of queues; they are not measurements of any service.")

    show.step("2. The naive design: an unbounded queue, first come first served")
    # The first design everybody builds: put each request in a list, send them in
    # order as fast as the limit allows, never say no. It looks robust because
    # nothing is ever refused.
    # THE ARITHMETIC OF OVERLOAD. While demand is above the limit, the queue
    # grows by (demand - limit) every second, without end. When the rush is over
    # it shrinks only by (limit - demand), the small spare capacity of a normal
    # evening. So the backlog outlives the rush by a wide margin.
    naive = simulate(load, "fifo", seconds=run_seconds, rush=rush)
    headers = ["requests arriving", "arrived", "in time", "late", "turned away", "chat ok", "booking ok",
               "longest wait"]
    show.table(phase_rows(naive, phases), headers=headers)
    drained = next((t for t in range(rush[1], run_seconds) if naive["series"][t][0] == 0), run_seconds)
    chat_late = [r[0] for r in naive["log"] if r[1] == "chat" and r[2] == "late"]
    show.value("backlog at rush end", f"{naive['series'][rush[1] - 1][0]:,} requests  (formula: ({peak} - {mu}) x "
               f"{length} s = {grow * length:,})")
    show.value("backlog gone after", f"{drained - rush[1]} s  (formula: {grow * length:,} / ({mu} - {normal}) = "
               f"{grow * length / (mu - normal):,.0f} s)")
    show.value("chat useless", f"from second {chat_late[0]} to second {chat_late[-1]}: "
               f"{(chat_late[-1] - chat_late[0]) / 60:.0f} minutes for a {length // 60}-minute rush")
    show.value("answers nobody read", f"{sum(1 for r in naive['log'] if r[2] == 'late'):,} paid model calls")
    show.say(f"""
        Throughput was never the problem: from the start of the rush until the
        backlog was gone, the service sent {mu} requests a second, its full limit.
        Goodput, the answers that arrived while somebody could still use
        them, collapsed soon after the rush began and stayed down long after
        demand was back to normal. First come first served gives the model to
        the request that has waited longest, which is exactly the request whose
        caller has already gone.
    """)

    show.step("3. The fix: a bounded priority queue with deadlines and load shedding")
    # Four rules, all visible in simulate():
    #   BOUND     a class may only queue what can still be answered inside its
    #             deadline. The bound is not a guess: it is the deadline times
    #             the speed at which that class's queue drains.
    #   PRIORITY  the class with the shortest deadline is served first.
    #   SHED      what cannot make its deadline is turned away at the door, in
    #             milliseconds, and the lowest class is the first to go.
    #   RE-CHECK  the deadline is checked again just before the model call.
    # Shedding sounds like failure. But the naive design failed those callers
    # too, only later, after making them wait and after paying for the answer.
    bounded = simulate(load, "bounded", seconds=run_seconds, rush=rush)
    show.table(phase_rows(bounded, phases), headers=headers)
    by_class, naive_in_time = rows_by_class(bounded, classes), {r[0]: r[2] for r in rows_by_class(naive, classes)}
    show.table([row + [naive_in_time[row[0]]] for row in by_class],
               headers=["class", "arrived", "in time", "turned away", "share", "in time, naive design"])
    good = {name: sum(1 for r in run["log"] if r[2] == "in_time")
            for name, run in (("naive", naive), ("bounded", bounded))}
    show.value("goodput, whole run", f"naive {good['naive']:,}, bounded {good['bounded']:,} answers in time "
               "(same traffic, same limit)")
    (chat_ok, booking_ok), (chat_naive, booking_naive) = (phase_rows(run, phases)[1][5:7] for run in (bounded, naive))
    show.say(f"""
        In the rush the same limit now answers {chat_ok} of chat and {booking_ok} of
        booking in time (naive design: {chat_naive} and {booking_naive}). What is turned
        away could not have been answered in time anyway. Bulk work is deferred to
        the batch lane of step 8, where it always belonged; the long waits in
        the table are bulk requests, which can afford them. Strict priority has
        a known weakness: if the top class alone exceeds the limit, the classes
        below it get nothing ("starvation"). The usual cure is a small
        guaranteed share per class; TRY THIS 1 shows the problem.
    """)

    show.step("4. Backpressure: tell the caller what to do next")
    # Turning a request away is half of the job. The other half is the SIGNAL.
    # A caller that hears nothing useful retries at once, and a thousand callers
    # doing that are a second rush made by the first. A good "no" says who is
    # over (this caller or the whole system) and when to come back, in a form a
    # program can read. The status codes are this service's own choice (plain
    # HTTP: 429 = you sent too much, 503 = I cannot take it now).
    show.table([
        ["this tenant is over its share", "429", "Retry-After: N", "slow this tenant only"],
        ["the whole service is shedding", "503", "Retry-After: N", "back off; show 'busy'"],
        ["bulk work at the live door", "202", "a job id", "it is in the batch lane; ask later"],
        ["a person waits in a stream", "200", "a status event", "show the place in the queue"],
    ], headers=["situation", "status", "travels back", "what the caller should do"])
    # THE CHAIN IN MOTION. In the middle of a normal evening the upstream answers
    # 429 with "retry-after: 45". The dispatcher stops sending for 45 seconds.
    # Admission control adds the rest of the pause to every wait estimate, so
    # chat (15 s deadline) is turned away while too much of the pause remains,
    # and each "no" says how many seconds until a new attempt can succeed.
    runs = {mode: simulate(load, "bounded", seconds=300, pause=(100, 45), retry=mode)
            for mode in (None, "at_once", "honour")}
    for reply in [d for d in runs[None]["door"] if d["class"] == "chat"][:1]:
        show.value("first chat 'no'", f"second {reply['second']}: {reply['status']}, Retry-After: "
                   f"{reply['retry_after']}, reason: {reply['reason']}")
    labels = {None: "gives up", "at_once": "retries every second", "honour": "waits for Retry-After"}
    door = {mode: door_summary(run) for mode, run in runs.items()}
    show.table([[labels[mode], s["callers"], s["knocks"], f"{s['knocks'] / s['callers']:.2f}", s["peak"],
                 s["in_time"], s["lost"]] for mode, s in door.items()],
               headers=["a turned-away caller", "callers", "knocks", "per caller", "peak /s", "in time", "lost"])
    show.say(f"""
        Retrying at once adds {door["at_once"]["knocks"] - door[None]["knocks"]} knocks at the door
        and still loses {door["at_once"]["lost"]} callers, almost as many as giving up
        ({door[None]["lost"]}): {MAX_ATTEMPTS} attempts one second apart all fall inside the
        same outage. Callers that wait for the Retry-After come back when there
        is room: {door["honour"]["lost"]} lost. A few random seconds added to each wait
        (jitter) keep them from returning in the same second. Lesson 10.1
        covers retry budgets; the point here is that the server must SAY when to
        come back, and that the number must come from its queue, not from a
        constant.
    """)

    show.step("5. Many tenants, one limit: the noisy neighbour and fair shares")
    tenant_note = step_tenants(book)

    show.step("6. Isolation choices: a key, a workspace, a queue per tenant")
    safe_cap = step_isolation(book)

    show.step("7. Which work can wait? A model reads the request, code picks the lane")
    spare_per_hour = (mu - load["night_demand_per_second"]) * 3600
    facts = step_intake(provider, spare_per_hour, job["your_batch_queue_limit"])

    show.step("8. Sizing the batch job against its deadline")
    batch_count = step_batch_sizing(job, facts["J2"], spare_per_hour)

    show.step("9. Polling, partial failure and caching inside a batch")
    batch_numbers = step_batch_results(job, batch_count)

    show.step("10. The same ideas in Claude's own platform")
    step_product(job, safe_cap)

    show.step("11. What to measure in your own system")
    # QUEUE AGE, NOT QUEUE LENGTH. "1,000 requests waiting" means nothing until
    # you know how fast they drain. "The oldest chat request has waited half of
    # what it can afford" means the same at any traffic level. Both alarms are
    # replayed here over the naive run of step 2.
    room = naive["room"]["chat"]
    age_alarm = next((t for t, (_, age) in enumerate(naive["series"]) if age > room / 2), 0)
    length_alarm = next((t for t, (size, _) in enumerate(naive["series"]) if size > 1000), 0)
    show.value("age alarm fires", f"{age_alarm - rush[0]} s into the rush: the oldest wait is over half "
               f"of the {room} s chat can wait")
    show.value("length alarm fires", f"{length_alarm - rush[0]} s into the rush: more than 1,000 waiting, "
               "a threshold somebody guessed")
    sent = {name: sum(1 for r in run["log"] if r[2] in ("in_time", "late"))
            for name, run in (("naive", naive), ("bounded", bounded))}
    show.table([
        ["goodput / throughput", pct(good["naive"], sent["naive"]), pct(good["bounded"], sent["bounded"]),
         "in time / sent"],
        ["oldest chat wait / its room", f"{max(a for _, a in naive['series']) / room:.1f}x",
         f"{max(a for _, a in bounded['series']) / room:.1f}x", "queue age per class"],
        ["turned away, by class", "none", ", ".join(f"{r[0]} {r[4]}" for r in by_class),
         "the door; alert on chat"],
        ["served / fair share, worst tenant", "-", tenant_note, "the scheduler of step 5"],
        ["batch: not stored after pass 1", "-", batch_numbers["not_stored"], "result types (step 9)"],
        ["batch: cache hit rate", "-", batch_numbers["hit_rate"], "usage in the results"],
    ], headers=["signal", "naive design", "this lesson's design", "where it comes from"])
    show.say("""
        Add two numbers no simulator can give you: the share of the refusals
        your users saw that started as an upstream 429, and how long your
        batches really take from creation to "ended". The second one decides
        how early a cut-over has to be.
    """)

    show.takeaways([
        "An unbounded queue hides overload until every caller has timed out. Count goodput "
        "(answers in time), not throughput, and bound each queue by its deadline.",
        "Serve the shortest deadline first, shed the lowest class first, and turn work away "
        "at the door: a fast no with a Retry-After beats a slow answer nobody reads.",
        "Backpressure is a chain: the upstream's retry-after pauses your dispatcher, your "
        "queue estimate becomes your callers' Retry-After, and callers must honour it.",
        "One shared queue lets one tenant take everybody down. Give each tenant a queue, a "
        "weighted fair share and a token ledger that counts what the limit counts.",
        "A cap is not a reservation: a group's floor is the limit minus every other cap. "
        "Workspaces give caps and data scope; fairness within a minute is your gateway's job.",
        "Work with no one waiting belongs in a batch, planned for the worst case (24 hours, "
        "then expiry), with a triage per result and a measured cache hit rate.",
    ])

    # TRY THIS
    # --------
    # 1. In data/03_workload.json set chat's rush_per_second to 12 and run offline.
    #    Chat alone now exceeds the limit: read what happens to booking in step 3.
    # 2. In step 4 change pause=(100, 45) to pause=(100, 10). Chat can wait 12 s (step 1):
    #    why is nobody turned away now? Then try 20 and compare the "lost" column.
    # 3. In data/03_tenants.json give pedal-post a weight of 3. Which column of
    #    step 5 changes, and who pays for it?
    # 4. In data/03_batch_job.json set style_guide_tokens to 0 and reread step 8:
    #    which limit closes a batch now, and how many batches are left?


if __name__ == "__main__":
    run_lesson(main)
