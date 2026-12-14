"""
Lesson 10.2: Rate limits and the binding constraint - requests, input tokens or output tokens

WHAT YOU WILL LEARN
-------------------
* Why a limit quoted "per minute" can reject you far below that figure: the
  API refills a token bucket continuously, so a burst is judged by what is in
  the bucket NOW, not by the minute's total.
* The three limits on a model (requests, input tokens and output tokens per
  minute), how to find which one binds for a given request shape, and how
  cached input moves the answer.
* How to turn a limit into capacity: how many desk users or agent sessions it
  supports, with headroom, and why reserving max_tokens per request wastes
  most of it.
* How to read the rate-limit response headers and pace calls from them, how
  to ramp a new workload, and which lever to pull for which binding limit.

WHY IT MATTERS
--------------
"We are on the 4,000 requests per minute tier" is the start of a capacity
plan. It is not the plan. A team that reads only that figure is surprised
three times: by 429 errors at half the limit, by an input-token limit that is
reached at a tenth of the request limit, and by a nightly job that makes the
customer chat fail while every dashboard says "under the limit". Each surprise
has a number behind it that you can compute before launch. This lesson
computes them for one service desk, then shows where the same numbers come
from in a real system.

HOW TO RUN
----------
    python run.py 10.2                    simulators and arithmetic; step 5 asks your local model
    python run.py 10.2 --offline          everything scripted, the same output every run
    python run.py 10.2 --provider claude  step 5 makes one small Claude call and reads its usage

WORDS USED
----------
rate limit          the most an organisation may use of one model per minute.
RPM / ITPM / OTPM   requests, input tokens, output tokens per minute: the three limits.
token bucket        a counter that is drained by use and refilled at a steady rate up to a cap.
burst               many requests in a moment; it is paid for from what the bucket holds.
binding constraint  the one limit that is reached first; only it decides your throughput.
request shape       the sizes of one kind of request: prefix, variable input, output.
uncached input      input that was not read from the prompt cache (new input + cache writes).
headroom            the share of a limit you plan to leave unused, for bursts and growth.
pacing              delaying your own sends so that they fit what the bucket holds.
ramp limit          a cap on how fast usage of a model may GROW from one minute to the next.
usage tier          the level (Evaluation, Start, Build, Scale, Custom) that sets an organisation's
                    limits. A new organisation may start in Evaluation, with limits below Start.
"""

import json
import math
import random
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    chat, claude_request, current_provider, pricing, run_lesson, show,
)

# SOURCES (product facts in this lesson come from these pages, read in December 2026)
# -------
# https://platform.claude.com/docs/en/api/rate-limits          (limits, token bucket, cache-aware
#     ITPM, OTPM and max_tokens, ramp limits, spend cap, workspace limits, response headers)
# https://platform.claude.com/docs/en/api/errors                (429 causes, error codes, SDK retries)
# https://platform.claude.com/docs/en/manage-claude/rate-limits-api   (reading limits as data)
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching (minimum cacheable length,
#     usage fields, concurrent requests and a cold cache)
# https://platform.claude.com/docs/en/build-with-claude/batch-processing (own limits, 24 hours)
# https://platform.claude.com/docs/en/build-with-claude/token-counting   (free, own limit)
# https://platform.claude.com/docs/en/api/service-tiers         (Priority Tier is legacy)
# https://platform.claude.com/docs/en/build-with-claude/fast-mode       (own rate limits)
# Prices and model ids come from lab/pricing.py, never from this file.

DATA = Path(__file__).resolve().parent / "data"


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


LIMITS_FILE = load_json("02_rate_limits_recorded.json")
BOOK = load_json("02_traffic_shapes.json")           # made-up request shapes and sessions
RECORDED = load_json("02_recorded_responses.json")   # illustrative headers and 429 bodies
# The desk's model is the first id of lab/pricing.py that the recorded listing
# has limits for. The id is read from the price table, never typed here.
LISTED = {m for entry in LIMITS_FILE["current"]["listing"]["data"] for m in entry.get("models") or []}
MODEL = next(m for m in pricing.MODELS if m in LISTED)
SHAPES = BOOK["shapes"]

DIMENSIONS = ("rpm", "itpm", "otpm")
NAME = {"rpm": "requests", "itpm": "input tokens", "otpm": "output tokens"}
LIMITER_TYPE = {"requests_per_minute": "rpm", "input_tokens_per_minute": "itpm",
                "output_tokens_per_minute": "otpm"}

# The prompt-caching page gives a minimum cacheable prompt length per model:
# 512 tokens for the models in lab/pricing.py. A shorter prefix is processed
# without caching and without an error, so it gets no relief from the cache.
MIN_CACHEABLE = 512
HEADROOM = 0.70          # plan to use 70% of a limit; a product decision, not a law

DESK_SYSTEM = (
    "You are the service desk of Spoke & Sprocket, a bicycle workshop. Answer in at most "
    "three short sentences. Rework within 30 days of a repair is free when the same fault "
    "returns. The workshop is open Monday to Saturday, 9:00 to 18:00."
)


def limits_for(model, listing):
    """The three limits of the rate-limit group that `model` belongs to.

    The listing has the shape of the Rate Limits API response: one entry per
    GROUP, each with the model ids it covers and a list of {type, value}. A
    gateway should read its limits this way at start-up, not hard-code them."""
    for entry in listing["data"]:
        if model in (entry.get("models") or []):
            return {LIMITER_TYPE[item["type"]]: item["value"]
                    for item in entry["limits"] if item["type"] in LIMITER_TYPE}
    raise KeyError(f"no rate-limit group lists {model}")


def fmt(number):
    return f"{number:,.0f}"


def pct(share):
    return f"{100 * share:.0f}%"


# --------------------------------------------------------------------------- #
# Two pictures of a limit (step 2)
# --------------------------------------------------------------------------- #

class FixedWindow:
    """The WRONG picture: a counter that starts again at zero every minute."""

    def __init__(self, per_minute):
        self.per_minute, self.window, self.used = per_minute, -1, 0

    def tick(self, second):
        if second // 60 != self.window:
            self.window, self.used = second // 60, 0

    def take(self, amount=1):
        if self.used + amount > self.per_minute:
            return False
        self.used += amount
        return True


class Bucket:
    """A token bucket: `level` goes down with use and climbs back at `rate`.

    capacity = rate x burst_seconds is the most the bucket can hold, so it is
    the largest burst that can pass at once. The documentation says capacity is
    replenished continuously up to the maximum limit, and also that a per-minute
    limit may be enforced over shorter intervals (60 a minute as 1 a second).
    It does not publish a burst size, so here it is a parameter you can vary."""

    def __init__(self, per_minute, burst_seconds=60.0):
        self.limit = per_minute
        self.rate = per_minute / 60.0
        self.capacity = self.rate * burst_seconds
        self.level = self.capacity
        self.clock = 0.0

    def tick(self, now):
        self.level = min(self.capacity, self.level + self.rate * (now - self.clock))
        self.clock = now

    def take(self, amount=1):
        if amount > self.level + 1e-9:
            return False
        self.level -= amount
        return True

    def wait_for(self, amount):
        """Seconds until the bucket holds `amount` (0 when it already does)."""
        return max(0.0, (amount - self.level) / self.rate)


def replay(arrivals, limiter):
    """Send `arrivals[second]` requests in each second; count the rejected ones."""
    rejected = 0
    for second, count in enumerate(arrivals):
        limiter.tick(second)
        rejected += sum(1 for _ in range(count) if not limiter.take(1))
    return rejected


# --------------------------------------------------------------------------- #
# Request shapes and what they draw from each limit (steps 3, 4, 6 and 9)
# --------------------------------------------------------------------------- #

def per_request(shape, hit_rate=0.0, output_scale=1.0, prefix_scale=1.0):
    """What ONE request of this shape draws from each of the three limits.

    The input limit counts uncached input only: usage.input_tokens plus
    usage.cache_creation_input_tokens. Tokens READ from the cache do not count.
    So with a cache hit rate h on the stable prefix, the counted input is
    variable + (1 - h) x prefix: on a miss the prefix is written again, and a
    cache write counts in full."""
    prefix = shape["prefix_tokens"] * prefix_scale
    cached = hit_rate * prefix if prefix >= MIN_CACHEABLE else 0.0
    return {"rpm": 1.0,
            "itpm": shape["variable_tokens"] + prefix - cached,
            "otpm": shape["output_tokens"] * output_scale}


def ceilings(limits, need):
    """Requests per minute each limit allows for one shape, and the lowest of them."""
    allowed = {d: limits[d] / need[d] for d in DIMENSIONS}
    return allowed, min(allowed, key=allowed.get)


def mix_load(mix, hit_rate=0.0, skip=(), output_scale=1.0, prefix_scale=1.0):
    """Per-minute demand of a mix of sessions on the three limits of ONE model."""
    total = dict.fromkeys(DIMENSIONS, 0.0)
    for session, count in mix.items():
        for shape_name, rate in BOOK["sessions"][session]["per_minute"].items():
            if shape_name in skip:
                continue
            need = per_request(SHAPES[shape_name], hit_rate, output_scale, prefix_scale)
            for d in DIMENSIONS:
                total[d] += count * rate * need[d]
    return total


def utilisation(load, limits):
    """Share of each limit in use, and the limit with the highest share."""
    used = {d: load[d] / limits[d] for d in DIMENSIONS}
    return used, max(used, key=used.get)


# --------------------------------------------------------------------------- #
# A simulated API limiter that answers with the documented headers (step 7)
# --------------------------------------------------------------------------- #

SIM_START = datetime(2026, 12, 1, 2, 0, 0, tzinfo=timezone.utc)    # a made-up night
HEADER = {"rpm": "requests", "itpm": "input-tokens", "otpm": "output-tokens"}


def stamp(seconds):
    """A simulated clock reading in RFC 3339 form, as the reset headers use."""
    return (SIM_START + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


class SimulatedApi:
    """Three buckets and the response headers that describe them.

    Simplifications, so that you do not read this as the real service: a
    request is charged in full when it is admitted (the real API estimates
    input at the start and counts output as it is produced), a rejected request
    is charged nothing, replies are instant, and each bucket holds one minute
    of refill."""

    def __init__(self, limits):
        self.buckets = {d: Bucket(limits[d]) for d in DIMENSIONS}
        self.rejections = 0

    def request(self, now, input_tokens, output_tokens):
        need = {"rpm": 1, "itpm": input_tokens, "otpm": output_tokens}
        for bucket in self.buckets.values():
            bucket.tick(now)
        wait = max(self.buckets[d].wait_for(need[d]) for d in DIMENSIONS)
        if wait > 0:
            self.rejections += 1
            return 429, {"retry-after": str(max(1, math.ceil(wait)))}
        headers = {}
        for d, bucket in self.buckets.items():
            bucket.take(need[d])
            # Token counts in the "remaining" headers are rounded to the nearest
            # thousand, so a pacer must not trust the last few hundred tokens.
            remaining = int(bucket.level) if d == "rpm" else int(round(bucket.level, -3))
            refill = math.ceil((bucket.capacity - bucket.level) / bucket.rate)
            prefix = f"anthropic-ratelimit-{HEADER[d]}"
            headers.update({f"{prefix}-limit": str(bucket.limit), f"{prefix}-remaining": str(remaining),
                            f"{prefix}-reset": stamp(now + refill)})
        return 200, headers


class Pacer:
    """Decide from the last response headers how long to wait before a send.

    It keeps, per limit, what was left when the last reply arrived, and adds
    the steady refill (limit / 60 a second) for the time that has passed since.
    A real pacer with requests in flight must also subtract what it has sent
    and not yet heard back about."""

    MARGIN = {"rpm": 0, "itpm": 500, "otpm": 500}     # half of the rounding step

    def __init__(self):
        self.seen = {}            # limit -> (limit value, remaining, clock reading)
        self.blocked_until = 0.0

    def read(self, headers, now):
        for d in DIMENSIONS:
            prefix = f"anthropic-ratelimit-{HEADER[d]}"
            try:
                self.seen[d] = (int(headers[f"{prefix}-limit"]),
                                int(headers[f"{prefix}-remaining"]), now)
            except (KeyError, ValueError):
                pass              # a missing or odd header: keep the older reading

    def wait(self, now, need):
        """Seconds to wait before a request with these needs, and the limit that sets it."""
        worst, which = max(0.0, self.blocked_until - now), "retry-after"
        for d, (limit, remaining, seen_at) in self.seen.items():
            rate = limit / 60.0
            available = min(limit, remaining + rate * (now - seen_at)) - self.MARGIN[d]
            delay = max(0.0, (need[d] - available) / rate)
            if delay > worst:
                worst, which = delay, d
        return worst, which


def run_naive(job, api, per_second=20, attempts=3):
    """Start 20 requests a second and lean on default retries.

    The SDKs retry a failed request twice by default (three attempts in all)
    and wait as long as retry-after says. That is a sound default for one
    caller. For a pool of workers that all wait the same time and then all
    come back together, most of the third attempts fail as well."""
    due, waiting, done, failed, second = {}, list(range(len(job))), 0, 0, 0
    while waiting or due:
        batch = due.pop(second, []) + [(waiting.pop(0), 1) for _ in range(min(per_second, len(waiting)))]
        for index, attempt in batch:
            status, headers = api.request(second, *job[index])
            if status == 200:
                done += 1
            elif attempt >= attempts:
                failed += 1
            else:
                due.setdefault(second + int(headers["retry-after"]), []).append((index, attempt + 1))
        second += 1
    return {"done": done, "failed": failed, "seconds": second, "rejections": api.rejections}


def run_paced(job, api, estimate):
    """One sender that asks the Pacer before every request."""
    pacer, done, second, index = Pacer(), 0, 0, 0
    while index < len(job):
        delay, _ = pacer.wait(second, estimate)
        if delay > 0:
            second += max(1, math.ceil(delay))      # simulated time: nothing sleeps
            continue
        status, headers = api.request(second, *job[index])
        if status == 200:
            pacer.read(headers, second)
            done, index = done + 1, index + 1
        else:
            pacer.blocked_until = second + int(headers["retry-after"])
    return {"done": done, "failed": 0, "seconds": second + 1, "rejections": api.rejections}


def classify_429(headers, body):
    """Name the kind of 429 from documented fields only, never from the message text."""
    details = (body.get("error") or {}).get("details") or {}
    code = details.get("error_code")
    if code == "enforced_spend_limit_reached":
        return "spend cap", "stop and alert; waiting is no use"
    after = "wait" if headers.get("retry-after") else "back off"
    if code == "ramp_limit_exceeded":
        return "ramp limit", f"{after}, hold, add a step a minute"
    # No code, or one this program does not know: handle it by type and status.
    return "rate limit", f"{after}, then pace from headers"


def main() -> None:
    show.title("Lesson 10.2: Rate limits and the binding constraint")
    provider = current_provider()
    rng = random.Random(1002)

    # ------------------------------------------------------------------ 1 --
    show.step("1. Three limits per model, read as data")
    # The Messages API limits an organisation per MODEL ROW in three ways at
    # once: requests per minute (RPM), input tokens per minute (ITPM) and
    # output tokens per minute (OTPM). A request must fit in all three. The
    # values depend on the organisation's usage tier and they change, so a
    # program reads them (Console, or the Rate Limits API) and never types
    # them in. The file below is a recorded example in that API's shape.
    limits = limits_for(MODEL, LIMITS_FILE["current"]["listing"])
    show.note(f"{LIMITS_FILE['_about']}")
    show.table([[NAME[d], fmt(limits[d]), f"{limits[d] / 60:,.1f}"] for d in DIMENSIONS],
               headers=[f"{MODEL}, {LIMITS_FILE['current']['tier']} tier", "per minute", "refill per second"])
    # The PIVOT SHAPE of a row: divide the token limits by the request limit.
    # A request smaller than the pivot on both sides is limited by RPM. Any
    # request with a real prompt is far above it, so RPM is rarely what binds.
    pivot_in, pivot_out = limits["itpm"] / limits["rpm"], limits["otpm"] / limits["rpm"]
    show.value("pivot shape", f"{pivot_in:,.0f} input and {pivot_out:,.0f} output tokens per request")
    show.say(f"""
        Read the pivot like this: only a request with under {pivot_in:,.0f} counted input
        tokens AND under {pivot_out:,.0f} output tokens can ever reach the request limit
        first. Everything larger runs out of tokens long before it runs out of requests.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The naive picture fails: a burst is paid from the bucket")
    # The naive picture is a counter that resets every minute: "4,000 a
    # minute, we send 2,100, so we are safe". The API uses a token bucket: the
    # capacity refills CONTINUOUSLY. What matters is what the bucket holds at
    # the moment a burst arrives.
    #
    # Three request traces for the desk, one entry per second:
    #   A  15 requests a second, plus a reminder run that fires 1,200 requests
    #      in ONE second. The minute's total is 2,100.
    #   B  two runs either side of a minute boundary (3,000, then 2,900 ten
    #      seconds later). Each calendar minute stays under 4,000.
    #   C  the volume of A, spread evenly: 35 a second.
    steady = 15
    trace_a = [steady + (1200 if s == 20 else 0) for s in range(60)]
    trace_b = [steady + (3000 if s == 55 else 2900 if s == 65 else 0) for s in range(120)]
    trace_c = [sum(trace_a) // 60] * 60
    show.value("requests per minute", f"A: {fmt(sum(trace_a))}   B: {fmt(sum(trace_b[:60]))} then "
               f"{fmt(sum(trace_b[60:]))}   C: {fmt(sum(trace_c))}   (limit {fmt(limits['rpm'])})")
    models = [("counter reset each minute (wrong)", lambda: FixedWindow(limits["rpm"])),
              ("bucket holding 60 s of refill", lambda: Bucket(limits["rpm"], 60)),
              ("bucket holding 10 s of refill", lambda: Bucket(limits["rpm"], 10)),
              ("bucket holding 1 s of refill", lambda: Bucket(limits["rpm"], 1))]
    show.table([[label] + [fmt(replay(trace, make())) for trace in (trace_a, trace_b, trace_c)]
                for label, make in models],
               headers=["limiter model", "429s in A", "429s in B", "429s in C"])
    show.note("Simulated. The burst size of the real limiter is not published; the three bucket "
              "rows bracket it.")
    # THE RULE. Peak requests in any one second <= limit / 60. A sender that
    # keeps to that passes every model above, because it never needs anything
    # the bucket has not just refilled. Trace C does exactly this.
    show.say(f"""
        The counter sees no problem in any trace. Every bucket rejects something in A
        or B, while each minute's total is under the limit. Trace C carries the same
        volume as A and passes everywhere: its peak second is {trace_c[0]} requests,
        under the refill of {limits['rpm'] / 60:.1f} a second. Design to the per-second
        refill, and treat whatever burst the bucket allows as a bonus you do not rely on.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Which limit binds depends on the shape of the request")
    # For one shape, each limit allows limit / (what one request draws from
    # it) requests a minute. The lowest of the three is the BINDING CONSTRAINT:
    # it alone sets the throughput. The other two are slack, and raising them
    # changes nothing.
    rows, small = [], []
    for name, shape in SHAPES.items():
        need = per_request(shape)
        allowed, binding = ceilings(limits, need)
        rows.append([name, f"{need['itpm']:,.0f} / {need['otpm']:,.0f}"]
                    + [fmt(allowed[d]) for d in DIMENSIONS] + [NAME[binding]])
        if binding == "rpm":
            small.append(name)
    show.table(rows, headers=["shape", "input / output", "by RPM", "by ITPM", "by OTPM", "binds"])
    show.note("Shapes are made up for this lesson (data/02_traffic_shapes.json). No caching yet.")
    show.say(f"""
        Four shapes, three different answers. A request under the pivot of step 1 on
        both sides reaches the request limit first, whatever its ratio (here:
        {', '.join(small) or 'none'}). For a request above the pivot on either side the
        quick test is the ratio: this row gives {limits['itpm'] / limits['otpm']:.0f} input
        tokens for every output token. A counted input of more than
        {limits['itpm'] / limits['otpm']:.0f} times the output reaches the input limit
        first. Less than that, and the output limit comes first.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Cached input does not count, so caching moves the binding limit")
    # CACHE-AWARE ITPM. On the Claude API the input limit counts only uncached
    # input: usage.input_tokens (what comes after the last cache breakpoint)
    # plus usage.cache_creation_input_tokens (what is being written). Tokens
    # read from the cache (usage.cache_read_input_tokens) do not count. So the
    # desk reply, whose first 5,400 tokens are the same rules and catalogue
    # extract on every call, draws less from ITPM the more often it hits.
    desk = SHAPES["desk_reply"]
    rows = []
    for hit in (0.0, 0.5, 0.8, 0.9, 0.95, 1.0):
        need = per_request(desk, hit)
        allowed, binding = ceilings(limits, need)
        rows.append([pct(hit), fmt(need["itpm"]), fmt(allowed["itpm"]), fmt(allowed["otpm"]),
                     fmt(allowed[binding]), NAME[binding]])
    show.table(rows, headers=["cache hit rate", "counted input", "by ITPM", "by OTPM",
                              "requests/min", "binds"])
    # BREAK-EVEN. The two token limits allow the same rate when the counted
    # input equals ITPM x output / OTPM. Solve for the hit rate.
    balance = limits["itpm"] * desk["output_tokens"] / limits["otpm"]
    break_even = 1 - (balance - desk["variable_tokens"]) / desk["prefix_tokens"]
    show.value("break-even hit rate", f"{pct(break_even)} (counted input {fmt(balance)} tokens)")
    # A check against the documentation's own example: a 2,000,000 ITPM limit
    # and an 80% cache hit rate let 10,000,000 input tokens through a minute.
    show.value("docs example, recomputed", f"{fmt(2_000_000 / (1 - 0.8))} total input tokens a minute")
    # A COLD CACHE AND A BURST. A cache entry becomes available only after the
    # first response has started. Fifty parallel requests on a cold cache all
    # miss, and each one writes the prefix: every write counts toward ITPM.
    cold = 50 * per_request(desk, 0.0)["itpm"]
    warm = per_request(desk, 0.0)["itpm"] + 49 * per_request(desk, 1.0)["itpm"]
    show.value("50 parallel, cold cache", f"{fmt(cold)} counted input tokens")
    show.value("1 first, then 49", f"{fmt(warm)} counted input tokens")
    miss = pricing.cost_usd(MODEL, input_tokens=desk["variable_tokens"],
                            cache_write_tokens=desk["prefix_tokens"], output_tokens=desk["output_tokens"])
    hit = pricing.cost_usd(MODEL, input_tokens=desk["variable_tokens"],
                           cache_read_tokens=desk["prefix_tokens"], output_tokens=desk["output_tokens"])
    show.value("list price per reply", f"${miss:.4f} on a miss, ${hit:.4f} on a hit "
               f"(lab/pricing.py, {pricing.PRICE_SNAPSHOT})")
    show.say(f"""
        Up to a hit rate of about {pct(break_even)} every extra hit buys throughput.
        Past it the OUTPUT limit binds and a better cache buys money but no more
        requests. Lesson 1.7 covers where to put the breakpoints; this is the
        throughput reason to care.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. max_tokens is a ceiling, not an estimate of output")
    # The API counts OUTPUT tokens against OTPM as they are produced, and only
    # the tokens actually generated. max_tokens does not enter the calculation,
    # so a generous max_tokens costs no rate limit. The mistake is made on OUR
    # side: a planner or a client-side throttle that reserves max_tokens for
    # every request believes the limit is far tighter than it is.
    #
    # 2,000 simulated desk replies (a skewed spread: most short, a few long),
    # then four ways to turn them into "tokens per request" for the plan.
    cap = desk["max_tokens"]

    def draw():
        """One simulated reply length: median 230 tokens, never above max_tokens."""
        return min(cap, int(rng.lognormvariate(math.log(230), 0.5)))

    sample = [draw() for _ in range(2000)]
    mean, spread = statistics.mean(sample), statistics.pstdev(sample)
    p95 = sorted(sample)[int(0.95 * len(sample))]
    # A minute's total of n replies has mean n x m and standard deviation
    # s x sqrt(n). Requiring n x m + 2 x s x sqrt(n) <= OTPM gives the last row.
    n_mean = limits["otpm"] / mean
    root = (-2 * spread + math.sqrt(4 * spread ** 2 + 4 * mean * limits["otpm"])) / (2 * mean)
    plans = [("max_tokens", limits["otpm"] / cap), ("95th percentile reply", limits["otpm"] / p95),
             ("mean reply", n_mean), ("mean + 2 standard deviations", root ** 2)]
    rows = []
    for label, per_minute in plans:
        n = int(per_minute)
        over = sum(1 for _ in range(200) if sum(draw() for _ in range(n)) > limits["otpm"])
        rows.append([label, fmt(limits["otpm"] / per_minute), fmt(n), pct(n / n_mean), pct(over / 200)])
    show.table(rows, headers=["output per request planned as", "tokens", "requests/min",
                              "of capacity", "minutes over"])
    show.note("Simulated: 200 one-minute trials per row from a made-up spread of reply lengths.")
    # Two cautions about the last row before anyone plans with it. A 2-sigma
    # margin is passed in about 2% of minutes (one tail of a normal
    # distribution) even when the mean and the spread are known exactly. And
    # the mean is itself an estimate: taken from 2,000 replies, it is uncertain
    # by spread / sqrt(2,000), one STANDARD ERROR. With other seeds this same
    # simulation puts the last row over in anything from 0% to more than 30%
    # of minutes.
    margin = 1 - int(root ** 2) / n_mean
    mean_error = spread / math.sqrt(len(sample)) / mean
    show.say(f"""
        Reserving max_tokens plans for {rows[0][3]} of what the limit carries.
        Planning at the exact mean went over the limit in {rows[2][4]} of the simulated
        minutes: a plan with no margin fails often. The mean plus two standard
        deviations still uses {rows[3][3]} of the capacity, because the sum of
        {fmt(n_mean)} replies is far steadier than any one reply. It went over in
        {rows[3][4]} of these 200 minutes, but do not plan on that figure. A 2-sigma
        margin is passed in about 2% of minutes even when the mean is exact. And
        this mean comes from {fmt(len(sample))} replies: if it is {2 * mean_error:.1%} too low
        (two standard errors), that has to come out of a margin of {margin:.1%}.
        Measure the mean from far more replies, and keep the headroom of step 6 on
        top of it.
    """)
    # The INPUT side needs no such statistics: ITPM is estimated at the start
    # of each request and adjusted to the real count while it runs, and you can
    # size a prompt before sending it with the token-counting endpoint.
    # NOW A REAL REQUEST. The plan needs the mean of usage.output_tokens from
    # your own traffic (thinking tokens are output tokens too, lesson 1.3).
    # Here is the measurement for one request on whichever back end is selected.
    question = BOOK["live_question"]
    live_max = 300
    reply = chat([{"role": "user", "content": question}], system=DESK_SYSTEM, max_tokens=live_max,
                 offline="Yes, bring it back. Rework on the same fault within 30 days of a repair "
                         "is free, so truing the wheel again will cost you nothing. We are open "
                         "Monday to Saturday from 9:00 to 18:00.")
    show.reply(reply)
    used_in = (int(reply.usage.get("input_tokens") or 0)
               + int(reply.usage.get("cache_creation_input_tokens") or 0))
    used_out = int(reply.usage.get("output_tokens") or 0)
    fell_back = used_in <= 0 or used_out <= 0
    if fell_back:
        # A back end that reports no usage: fall back, and say so.
        recorded = BOOK["recorded_live_usage"]
        used_in, used_out = recorded["input_tokens"], recorded["output_tokens"]
        show.note("This back end reported no usage; the next lines use a recorded example.")
    allowed, binding = ceilings(limits, {"rpm": 1, "itpm": used_in, "otpm": used_out})
    show.value("this request drew", f"{fmt(used_in)} counted input and {fmt(used_out)} output tokens")
    show.value("share of max_tokens", f"{pct(used_out / live_max)} of {live_max}; reserving the "
               f"ceiling plans {live_max / used_out:.1f}x the real draw")
    show.value("at this shape", f"{fmt(allowed[binding])} requests/min, bound by {NAME[binding]}")
    if binding == "rpm":
        show.note("A request this small is under the pivot of step 1, so requests bind. "
                  "Add a real prompt and the tokens take over.")
    if reply.stop_reason == "max_tokens":
        show.note("The reply was cut off at max_tokens, so the output figure is a floor.")
    if provider != "claude" and not fell_back:
        origin = ("the lab's estimate of about 4 characters per token" if provider == "offline"
                  else "the local model's own tokenizer")
        show.note(f"Counts from this back end are not Claude's ({origin}). "
                  "Against a Claude limit, plan with the usage block of real Claude replies.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Capacity: how many users and agent sessions a limit supports")
    # A SESSION is a steady source of requests: a customer in the chat, an
    # agent in its tool loop. Its demand per minute on each limit is
    # (requests per minute) x (what one request draws). Capacity is then
    #     limit x headroom / demand per session,   taken at the binding limit.
    # HEADROOM (set near the top of this file) is the share of the limit the
    # plan uses. The rest is room for bursts, long replies and next month.
    rows = []
    for session in ("desk_user", "booking_agent"):
        for hit in (0.0, 0.9):
            load = mix_load({session: 1}, hit)
            fits = {d: limits[d] * HEADROOM / load[d] for d in DIMENSIONS}
            binding = min(fits, key=fits.get)
            rows.append([session, pct(hit), f"{load['rpm']:.1f} / {fmt(load['itpm'])} / {fmt(load['otpm'])}",
                         fmt(math.floor(fits[binding])), NAME[binding]])
    show.table(rows, headers=["session type", "cache hits", "per minute: req / in / out",
                              f"sessions at {pct(HEADROOM)}", "binds"])
    one_agent = mix_load({"booking_agent": 1}, 0.0)
    show.say(f"""
        Without caching one booking agent draws {fmt(one_agent['itpm'])} input tokens a
        minute, because every turn sends the whole conversation again. A limit of
        {fmt(limits['itpm'])} sounds vast and carries {rows[2][3]} such agents at {pct(HEADROOM)}.
        Note the intent tagger inside each desk message: its 300-token prompt is under
        the minimum cacheable length, so the cache does nothing for it.
    """)
    # The planned launch mix, all on one model.
    mix = BOOK["planned_mix"]
    show.value("planned mix", ", ".join(f"{count} x {name}" for name, count in mix.items()))
    rows = []
    for label, hit in (("no caching", 0.0), ("90% cache hits", 0.9)):
        used, binding = utilisation(mix_load(mix, hit), limits)
        rows.append([label] + [pct(used[d]) for d in DIMENSIONS]
                    + [NAME[binding], f"x{1 / used[binding]:.2f}"])
    show.table(rows, headers=["plan", "RPM used", "ITPM used", "OTPM used", "binds", "growth room"])
    show.note("Growth room = 1 / highest share: how far traffic can grow before that limit is full.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Read the headers, then pace from them")
    # Every response says how much is left. For each of requests, input-tokens
    # and output-tokens there are three headers: -limit, -remaining and -reset
    # (the time, in RFC 3339 form, when that bucket is full again).
    ok = RECORDED["success"]
    show.data({k: v for k, v in ok["headers"].items() if "output-tokens" in k or k == "request-id"},
              "RECORDED EXAMPLE (illustrative, not a measurement): some headers of one 200 response")
    received = parse_time(ok["received_at"])
    pacer = Pacer()
    pacer.read(ok["headers"], 0.0)
    wave = 40                                  # the next thing to send: 40 estimate write-ups
    writeup = per_request(SHAPES["estimate_writeup"], 1.0)
    need = {d: wave * writeup[d] for d in DIMENSIONS}
    rows = []
    for d in DIMENSIONS:
        limit, remaining, _ = pacer.seen[d]
        reset = parse_time(ok["headers"][f"anthropic-ratelimit-{HEADER[d]}-reset"])
        until_full = (reset - received).total_seconds()
        rows.append([NAME[d], fmt(remaining), f"{(limit - remaining) / until_full:,.0f}",
                     f"{limit / 60:,.0f}", fmt(need[d]), "yes" if need[d] <= remaining else "NO"])
    show.table(rows, headers=["limit", "remaining", "refill/s (reset)", "limit / 60",
                              f"{wave} write-ups need", "fits"])
    # With these made-up header values, (limit - remaining) / seconds to reset
    # equals limit / 60, which is what a continuously refilled bucket would
    # show. The values were chosen to do so. The documentation describes -reset
    # only as the time when the limit is fully replenished, and it publishes no
    # refill rate.
    show.note("The header values are made up, so the two refill columns agree by construction. "
              "Compute the same column from your own responses before you rely on limit / 60.")
    delay, which = pacer.wait(0.0, need)
    show.value("pacer says", f"wait {delay:.1f} s, set by {NAME.get(which, which)}")
    #
    # The same pacer in a loop. The job: 3,000 repair estimates, each about
    # 2,400 input tokens (1,800 of them read from the cache) and 1,900 output.
    job = [(writeup["itpm"], min(4096, int(rng.lognormvariate(math.log(1800), 0.25)))) for _ in range(3000)]
    mean_out = statistics.mean(out for _, out in job)
    estimate = {"rpm": 1, "itpm": writeup["itpm"], "otpm": mean_out}
    naive = run_naive(job, SimulatedApi(limits))
    paced = run_paced(job, SimulatedApi(limits), estimate)
    show.table([[label, fmt(r["done"]), fmt(r["failed"]), fmt(r["rejections"]),
                 f"{r['seconds'] / 60:.1f} min"]
                for label, r in (("20 a second, default retries", naive),
                                 ("paced from headers", paced))],
               headers=["sender", "completed", "failed for good", "429 responses", "ran for"])
    show.note("Simulated limiter (see SimulatedApi for its simplifications).")
    total_out = sum(out for _, out in job)
    refill_minutes = total_out / limits["otpm"]
    show.say(f"""
        The limit, not the sender, sets the pace: {fmt(total_out)} output tokens are
        about {refill_minutes:.0f} minutes of refill at {fmt(limits['otpm'])} a minute. The
        simulated bucket starts full, which is worth one of those minutes, so no
        sender finishes here in under about {refill_minutes - 1:.0f}. The impatient
        sender does not get there sooner. It stops early with
        {pct(naive['failed'] / len(job))} of the job failed and must run that part again.
        The paced sender met {paced['rejections']} rejections, where a run of long replies
        beat its estimate of the mean; it waited retry-after and lost nothing. Queues in
        front of a paced sender are lesson 10.3; retry policy is lesson 10.1.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Ramping: the 429 that arrives while you are under every limit")
    # A RAMP LIMIT caps how fast usage of a model may GROW. As documented: it
    # is the organisation's highest per-minute usage of the model in the recent
    # past plus a step; it rises by a step each minute as usage succeeds, stops
    # at the rate limit, and never drops below a starting amount. Input and
    # output are counted separately, and cache reads do not count. The step
    # and the starting amount vary by model and can change; the 429 message
    # usually states them. After a period of lower usage the ramp limit comes
    # back down (the docs do not say how long that period is), so a nightly
    # job can meet it again on later nights: watch for ramp_limit_exceeded in
    # its first minutes. The two constants below are INVENTED for the
    # simulator. Read yours from the error message.
    ramp_step, ramp_floor = 200_000, 300_000
    desk_load, job_target = 400_000, 1_500_000      # counted input tokens a minute
    show.value("wanted from 02:00", f"desk {fmt(desk_load)} + job {fmt(job_target)} = "
               f"{fmt(desk_load + job_target)} ITPM (limit {fmt(limits['itpm'])})")
    show.say("A = the job starts all at once. B = the job steps up under the ceiling.")
    rows, peak_naive, peak_ramped, lost, minute = [], desk_load, desk_load, 0.0, 0
    while True:
        minute += 1
        ceiling = min(limits["itpm"], max(ramp_floor, peak_naive + ramp_step))
        wanted = desk_load + job_target
        share = min(1.0, ceiling / wanted)          # rejections fall on every caller alike
        peak_naive = max(peak_naive, wanted * share)
        lost += desk_load * (1 - share)
        ceiling_r = min(limits["itpm"], max(ramp_floor, peak_ramped + ramp_step))
        job_sends = min(job_target, ceiling_r - desk_load)
        peak_ramped = max(peak_ramped, desk_load + job_sends)
        rows.append([minute, fmt(ceiling), pct(1 - share), fmt(job_target * share),
                     fmt(job_sends), "0%"])
        if share >= 1.0 and job_sends >= job_target:
            break
    show.table(rows, headers=["minute", "ramp ceiling", "A: desk 429s", "A: job gets through",
                              "B: job sends", "B: desk 429s"])
    show.note("Simulated with an invented step and starting amount. Under the ceiling, the model "
              "assumes rejections hit desk and job requests in proportion.")
    show.value("minutes to full rate", f"{minute} = ceil(({fmt(desk_load + job_target)} wanted - "
               f"{fmt(desk_load)} recent peak) / {fmt(ramp_step)} step)")
    show.say(f"""
        Both starts reach full rate in minute {minute}: the ramp sets that, not the
        sender. The difference is who pays. In A the job pushes the whole
        organisation into the ceiling and the desk loses the equivalent of
        {lost / desk_load:.1f} minutes of customer traffic. In B the job sends only
        what the ceiling leaves after the desk, and the desk never sees a 429. A job
        that can wait avoids the question: the Message Batches API (lesson 2.3) is
        not subject to ramp limits.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. Levers: pull the one that moves the binding limit")
    # Each lever acts on one or two of the three limits. A lever that does not
    # touch the binding one buys nothing, however good it sounds. First each
    # lever ALONE on the uncached plan of step 6, then the same levers in a
    # sensible order, recomputing what binds after every one.
    next_limits = limits_for(MODEL, LIMITS_FILE["next_tier"]["listing"])
    levers = [
        ("cache the stable prefixes (90% hits)", {"hit_rate": 0.9}, limits),
        ("trim every prefix by 20%", {"prefix_scale": 0.8}, limits),
        ("ask for replies 30% shorter", {"output_scale": 0.7}, limits),
        ("estimate job -> Message Batches", {"skip": ("estimate_writeup",)}, limits),
        ("intent tagger -> another model row", {"skip": ("intent_tag",)}, limits),
        (f"move up a tier ({LIMITS_FILE['next_tier']['tier']})", {}, next_limits),
    ]

    def row(label, options, limit_set):
        used, binding = utilisation(mix_load(mix, **options), limit_set)
        return [label] + [pct(used[d]) for d in DIMENSIONS] + [NAME[binding], f"x{1 / used[binding]:.2f}"]

    headers = ["lever", "RPM", "ITPM", "OTPM", "binds", "growth room"]
    base = row("(nothing: the uncached plan)", {}, limits)
    single = [row(label, options, limit_set) for label, options, limit_set in levers]
    show.table([base] + single, headers=headers)
    alone = [label for label, options, limit_set in levers
             if max(utilisation(mix_load(mix, **options), limit_set)[0].values()) < 1]
    show.value("under 100% on its own", "; ".join(alone) or "none")
    # The sentences below are built from the two tables, so they stay true when
    # you change the shapes. A lever "buys nothing" when the growth room after
    # it equals the growth room before it.
    idle = [r[0] for r in single if r[5] == base[5]]
    show.say(f"""
        The uncached plan is bound by {base[4]}, with growth room {base[5]}. A lever
        that does not act on the binding limit leaves that figure where it is. In
        this table that is: {'; '.join(idle) or 'no lever'}. A lever that acts on a
        small part of the binding limit moves the figure a little. Caching alone
        gives {single[0][5]} and needs nobody's permission. The higher tier gives
        {single[-1][5]}, and it is the one lever that is not yours to pull: tiers follow
        usage history or a request to Anthropic.
    """)
    stacked, rows = {}, []
    for index in (0, 3, 2, 4):                   # cache, batch the job, shorter replies, tagger
        label, options, _ = levers[index]
        stacked.update(options if "skip" not in options
                       else {"skip": tuple(stacked.get("skip", ())) + options["skip"]})
        rows.append(row("+ " + label, dict(stacked), limits))
    show.table(rows, headers=headers)
    show.table([
        ["input tokens", "cache the prefix; trim prompts and tool lists; clear old tool results"],
        ["output tokens", "shorter replies; move long writing to batch; split it across model rows"],
        ["requests", "merge small calls into one request; move a small task to another row"],
        ["any of them", "spread load to the per-second refill; batch what can wait; a higher tier"],
    ], headers=["when this binds", "levers that act on it"])
    path = [base[4]] + [r[4] for r in rows]
    path = [p for i, p in enumerate(path) if i == 0 or p != path[i - 1]]
    idle = [r[0][2:] for before, r in zip([base] + rows, rows) if r[5] == before[5]]
    show.note(f"In sequence the binding limit went: {' -> '.join(path)}. "
              + (f"Growth room did not move with: {'; '.join(idle)}. A lever does nothing when "
                 "the limit it acts on is not the binding one at that point. " if idle
                 else "Every lever in this order moved the growth room. ")
              + "Recompute after each change.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same ideas in the Claude API")
    # What counts toward ITPM is visible in the request and in the usage block.
    # The cache breakpoint sits at the end of the stable prefix; everything
    # after it is usage.input_tokens.
    request = claude_request(
        [{"role": "user", "content": BOOK["live_question"]}], model=MODEL, max_tokens=desk["max_tokens"],
        system=[{"type": "text", "text": "(5,400 tokens of desk rules and catalogue extract)",
                 "cache_control": {"type": "ephemeral"}}])
    show.data(request, "The desk request (not sent)")
    usage = ok["usage"]
    counted = usage["input_tokens"] + usage["cache_creation_input_tokens"]
    total = counted + usage["cache_read_input_tokens"]
    show.data(usage, "RECORDED EXAMPLE (illustrative, not a measurement): its usage block")
    show.value("counts toward ITPM", f"{fmt(counted)} of {fmt(total)} input tokens: "
               "input_tokens + cache writes")
    # Three different events arrive as HTTP 429 with type rate_limit_error.
    # Only documented fields tell them apart: the retry-after header and, on
    # the Messages API, error.details.error_code.
    show.table([[item["headers"].get("retry-after", "(none)"),
                 (item["body"]["error"].get("details") or {}).get("error_code", "(none)"),
                 *classify_429(item["headers"], item["body"])] for item in RECORDED["errors"]],
               headers=["retry-after", "error_code", "classified as", "what the sender does"])
    show.note("RECORDED EXAMPLES (illustrative). A spend limit you set yourself is different "
              "again: HTTP 400, type invalid_request_error.")
    show.table([
        ["read the limits", "Console Rate limits page; GET /v1/organizations/rate_limits"],
        ["state after a call", "anthropic-ratelimit-requests-*, -input-tokens-*, -output-tokens-*"],
        ["when to come back", "retry-after (seconds); a spend-cap 429 never carries it"],
        ["size before sending", "messages.count_tokens: free, with a request limit of its own"],
        ["protect one workload", "workspace rate limits (the lower of workspace and org applies)"],
        ["work that can wait", "Message Batches API: own limits, no ramp limit, up to 24 hours"],
        ["another model", "each model row has its own RPM, ITPM and OTPM; some rows are shared"],
        ["fast mode", 'speed: "fast" has separate limits and anthropic-fast-* headers'],
        ["bought priority", "Priority Tier is legacy and no longer sold; contact sales"],
    ], headers=["need", "where it lives"])
    # The Rate Limits API is part of the Admin API and needs an organization-
    # level credential: an Admin API key, an OAuth token with the org:admin
    # scope, or a personal or service-account key scoped to the organization.
    # Keys scoped to a single workspace do not work. That credential belongs in
    # a provisioning job or a gateway, never in the app that serves customers
    # (lesson 8.7). The spend-cap row is why a retry loop must have an end:
    # that 429 keeps failing until access resumes.
    show.say("""
        Two details save an afternoon. Token counts in the -remaining headers are
        rounded to the nearest thousand. And the combined
        anthropic-ratelimit-tokens-* headers describe the most restrictive limit in
        effect, which may be a workspace limit and not the organisation's.
    """)

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure in your own system")
    # One hour of the desk's own log, one row per minute, built from the usage
    # block of every reply and the app's own request clock. Four numbers come
    # out of it: the peak of each limit, the binding one, the growth room, and
    # the peak second against the per-second refill.
    lines = (DATA / "02_usage_minutes.jsonl").read_text(encoding="utf-8").splitlines()
    log = [row for row in (json.loads(line) for line in lines if line.strip()) if "minute" in row]
    peaks = {"rpm": max(log, key=lambda r: r["requests"]),
             "itpm": max(log, key=lambda r: r["input_tokens"] + r["cache_creation_input_tokens"]),
             "otpm": max(log, key=lambda r: r["output_tokens"])}
    peak_value = {"rpm": peaks["rpm"]["requests"],
                  "itpm": peaks["itpm"]["input_tokens"] + peaks["itpm"]["cache_creation_input_tokens"],
                  "otpm": peaks["otpm"]["output_tokens"]}
    used, binding = utilisation(peak_value, limits)
    show.table([[NAME[d], peaks[d]["minute"], fmt(peak_value[d]), fmt(limits[d]), pct(used[d])]
                for d in DIMENSIONS], headers=["limit", "peak minute", "peak", "limit", "share"])
    burst = max(log, key=lambda r: r["peak_second_requests"])
    read = sum(r["cache_read_input_tokens"] for r in log)
    all_input = read + sum(r["input_tokens"] + r["cache_creation_input_tokens"] for r in log)
    show.value("binding limit", f"{NAME[binding]}, growth room x{1 / used[binding]:.2f}")
    show.value("cache read share", pct(read / all_input))
    show.value("worst second", f"{burst['peak_second_requests']} requests at {burst['minute']}, "
               f"against a refill of {limits['rpm'] / 60:.0f} a second")
    show.value("that minute", f"{pct(burst['requests'] / limits['rpm'])} of RPM used, and "
               f"{burst['http_429']} responses were 429")
    show.note("Simulated log, written for this lesson. Lesson 11.3 builds token telemetry; "
              "lesson 11.4 puts rate-limit headroom on a dashboard and alerts on what customers feel.")
    show.say("""
        Keep these per model row: the per-minute peak of requests, of uncached input
        and of output; the lowest -remaining share seen in the headers; the cache
        read share; 429s split by error_code; the peak second; and the mean and
        spread of output tokens next to max_tokens. The Console's Usage page charts
        the hourly maximum of uncached input and of output tokens per minute against
        your limit, with the cache rate. Your own log gives the same per minute and
        per workload, which is what a capacity decision needs.
    """)

    show.takeaways([
        "A per-minute limit is a bucket that refills every second. Keep your peak second "
        "under limit / 60 and you do not depend on a burst size that nobody publishes.",
        "Three limits, one binds. Divide each limit by what one request draws from it; the "
        "lowest result is your throughput, and only levers on that limit raise it.",
        "The input limit counts uncached input: input_tokens plus cache writes. Cache reads "
        "are free of it, so caching often moves the bottleneck to output.",
        "Output is counted as produced. max_tokens costs no rate limit, and a plan that "
        "reserves it wastes most of the limit; plan from the mean of real replies plus a margin.",
        "Pace from the -remaining and retry-after headers, start new workloads in steps, and "
        "tell a rate limit, a ramp limit and a spend cap apart by error_code, not by message.",
        "Recompute the binding limit after every change, and measure it per minute from "
        "your own usage log.",
    ])

    # TRY THIS
    # --------
    # 1. In step 2, change the reminder run from 1,200 requests in one second
    #    to 120 a second for ten seconds. Which bucket models still reject?
    # 2. In data/02_traffic_shapes.json, raise desk_reply output_tokens from
    #    260 to 600. Reread steps 3, 4 and 9: where is the break-even hit rate
    #    now, and does "replies 30% shorter" start to matter?
    # 3. Set HEADROOM to 0.9 and compare the session counts of step 6. Then in
    #    step 5 compare "minutes over" for the "mean reply" row (100% of
    #    capacity) with the row below it (97%): what do the last few percent
    #    of a limit cost you?
    # 4. In step 8, halve ramp_step. How many minutes does the job now need to
    #    reach full rate, and how much desk traffic does the all-at-once start
    #    destroy?


if __name__ == "__main__":
    run_lesson(main)
