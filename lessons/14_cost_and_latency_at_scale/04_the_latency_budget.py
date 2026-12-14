"""
Lesson 14.4: The latency budget - time to first token, total time and where the seconds go

WHAT YOU WILL LEARN
-------------------
* The three clocks of one request (first sign of life, first answer text,
  whole answer) and which of them a person feels in a chat, in a form and in
  a job nobody watches.
* Why a latency target is a percentile per route, why an average hides the
  slow requests, and how many requests a percentile needs before you quote it.
* A model of where the seconds go: queue + for every call (wait before the
  first token + output tokens / tokens per second) + tool time. You fit it
  from your own traces and use it to REPLAY them under a change.
* Which lever moves which part (streaming, a shorter answer, effort and
  thinking, a smaller model, a cached prefix, fewer round trips, tools side by
  side, work done ahead of time, fast mode), ranked per route with its price.
* How one deadline is shared by retries and fallbacks, and how to tell a real
  improvement from the noise of a percentile.

WHY IT MATTERS
--------------
"It feels slow" is the most common complaint about a model feature and the
one teams answer worst: they look at an average, switch to a smaller model,
and lose quality without fixing the wait. The seconds usually sit somewhere
specific: in thinking nobody reads, in a tool that runs after another tool it
does not depend on, in a queue, in a cold cache. Each has its own lever, and
most of the levers that help cost nothing in quality. A budget per route and
a trace per request tell you which one to pull.

HOW TO RUN
----------
    python run.py 14.4                    steps 1-4 and 6-10 use simulated traces; step 5 asks your local model
    python run.py 14.4 --offline          everything scripted, the same output every run
    python run.py 14.4 --provider claude  step 5 makes 2 small Claude calls

WORDS USED
----------
TTFT            time to first token: from sending a request to the first piece of the reply.
total time      until the whole reply has arrived (also called time to last token).
OTPS            output tokens per second: how fast the reply is written once it has started.
first feedback  the first thing that changes on the user's screen after they press send.
percentile      p95 = the value that 95% of requests are at or below.
round trip      one more request to the model, for example after a tool result.
cold / warm     a prompt prefix read from scratch / read from the prompt cache (lesson 1.7).
pre-warm        writing the cache before the first user arrives, so nobody pays the cold read.
deadline        the moment after which an answer is no longer worth waiting for.
replay          recomputing recorded requests under a change, to forecast it before building it.
"""

import json
import math
import random
import statistics
import sys
import time
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    chat, claude_request, current_provider, estimate_tokens, pricing, run_lesson, show,
)

DATA = Path(__file__).resolve().parent / "data"

# SOURCES (the product facts in this lesson were read from these pages)
# ---------------------------------------------------------------------
# https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-latency   TTFT, the three basic levers
# https://platform.claude.com/cookbook/latency-optimization-latency-optimization   TTFT / total / OTPS, the equation, the levers
# https://platform.claude.com/docs/en/build-with-claude/streaming        event order, large max_tokens needs streaming
# https://platform.claude.com/docs/en/build-with-claude/effort           output_config.effort, levels, defaults per model
# https://platform.claude.com/docs/en/build-with-claude/thinking         display, "disabled", "between_tools", per model
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching   cache_control, pre-warming with max_tokens 0
# https://platform.claude.com/docs/en/build-with-claude/fast-mode        speed, usage.speed, models, limits, cache
# https://platform.claude.com/docs/en/api/messages/create                usage fields, output_tokens_details.thinking_tokens
# https://platform.claude.com/docs/en/api/errors                         retries, back-off, timeout_error, request-id
# https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python     timeout and max_retries defaults
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use   on by default, how to turn it off
# https://platform.claude.com/docs/en/models/overview                    model ids, comparative latency, default effort
# https://platform.claude.com/docs/en/managed-agents/agent-setup         speed and effort on an agent's model object
# https://code.claude.com/docs/en/fast-mode      https://code.claude.com/docs/en/model-config   /fast, /effort, settings

SMALL_MODEL = "claude-haiku-5-5"       # the "smaller model" lever moves a route here

# Models that accept speed: "fast" on the Claude API, per the fast mode page.
# (Claude Opus 5 is listed there as a research preview that also needs a beta
# header; it is left out of this short list.)
FAST_MODELS = ("claude-fable-5-2", "claude-mythos-5-2", "claude-opus-5-5")
# The lowest thinking setting of the two CURRENT models that accept one, per the
# thinking page. The other current models in lab/pricing.py (Claude Opus 5.5 and
# Claude Fable 5.2) reject both values with a 400 error. Older models differ:
# Claude Opus 5 and Claude Sonnet 5, for example, accept "disabled". For those,
# read the page or the `capabilities.thinking` block of the Models API.
LEAST_THINKING = {"claude-haiku-5-5": "disabled", "claude-sonnet-5-5": "between_tools"}

LONG_SYSTEM = ("You are the booking assistant of Spoke & Sprocket, a bicycle workshop. Greet the "
               "customer by name, restate the request, list every free slot, say how long the job "
               "takes, explain the cancellation rule and close politely.")
SHORT_SYSTEM = ("You are the booking assistant of Spoke & Sprocket, a bicycle workshop. Answer in at "
                "most three short sentences: offer the two earliest free slots and ask which one to "
                "book. No greeting and no policy text.")


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def load_jsonl(name):
    lines = (DATA / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def percentile(values, q):
    """Nearest-rank percentile: the smallest value that has at least the share
    q of the data at or below it. The p95 of 200 values is the 190th smallest.
    It is always a value that really occurred, which keeps it easy to explain."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def sec(value):
    return f"{value:.2f} s"


# --------------------------------------------------------------------------- #
# The recorded clocks of a request (steps 1 to 3)
# --------------------------------------------------------------------------- #

def clocks(row):
    """Seconds after the request arrived at which three things happened.

    A trace row holds: `queue_s` (waiting in our own gateway before anything is
    sent), a list of `calls` to the model, and the `tools` that ran after the
    first call. Each call has `wait_s` (sent -> first content event: the TTFT of
    that call), `gen_s` (first event -> end of the reply) and the API's `usage`.
    The last call also has `first_text_s`: sent -> first token of answer text.
    In this simulator the first event comes BEFORE any thinking is written;
    step 9 says why you must measure that on your own route."""
    t = row["queue_s"]
    first_event = t + row["calls"][0]["wait_s"]
    first_text = None
    for index, call in enumerate(row["calls"]):
        if index == len(row["calls"]) - 1:
            first_text = t + call["first_text_s"]
        t += call["wait_s"] + call["gen_s"]
        if index == 0:
            t += sum(seconds for _, seconds in row["tools"])
    return {"first_event": first_event, "first_text": first_text, "total": t}


# --------------------------------------------------------------------------- #
# The latency model: fit it, then replay requests under levers (steps 4, 6, 7)
# --------------------------------------------------------------------------- #

def uncached_k(call):
    """Thousands of input tokens the model must read from scratch in this call:
    the plain input plus anything being WRITTEN to the cache. Tokens READ from
    the cache are left out: skipping that work is what a cache read is."""
    usage = call["usage"]
    return (usage["input_tokens"] + usage["cache_creation_input_tokens"]) / 1000


def fit(rows):
    """Estimate, per model: base wait (s), wait per 1,000 uncached input tokens
    (s) and output tokens per second. Three numbers explain most of a request.

        wait before the first token = base + rate x uncached thousands of tokens
        writing time                = output tokens (thinking included) / OTPS
    """
    by_model = {}
    for row in rows:
        by_model.setdefault(row["model"], []).extend(row["calls"])
    # The per-token rate can only be seen where prompt sizes DIFFER a lot. So
    # it is fitted on the model whose calls have the widest spread of uncached
    # input (here the route whose big prefix is sometimes cold, sometimes warm)
    # and borrowed for the other model, with that caveat printed in step 4.
    spread = {m: max(map(uncached_k, calls)) - min(map(uncached_k, calls)) for m, calls in by_model.items()}
    widest = max(spread, key=spread.get)
    rate, _ = statistics.linear_regression([uncached_k(c) for c in by_model[widest]],
                                           [c["wait_s"] for c in by_model[widest]])
    coef = {}
    for model, calls in by_model.items():
        tokens = [c["usage"]["output_tokens"] for c in calls]
        seconds = [c["gen_s"] for c in calls]
        # A line through the origin (no tokens, no writing time): least squares
        # gives seconds per token = sum(x*y) / sum(x*x). OTPS is its inverse.
        per_token = sum(x * y for x, y in zip(tokens, seconds)) / sum(x * x for x in tokens)
        coef[model] = {"base": statistics.median(c["wait_s"] - rate * uncached_k(c) for c in calls),
                       "rate": rate, "otps": 1 / per_token, "rate_from": widest, "spread_k": spread[model]}
    # Keep each call's own noise: how far it was from the model, as a ratio.
    # A replay multiplies by the same ratio, so a slow request stays slow and
    # only the part a lever touches changes.
    for row in rows:
        c = coef[row["model"]]
        for call in row["calls"]:
            call["rw"] = call["wait_s"] / (c["base"] + c["rate"] * uncached_k(call))
            call["rg"] = call["gen_s"] / (call["usage"]["output_tokens"] / c["otps"])
    return coef


def replay(row, on, coef, plan, short_ratio=1.0):
    """One recorded request, recomputed under the levers named in `on`.

    With no lever it returns the recorded total exactly. Every lever edits one
    INPUT of the model (tokens, a rate, a tool span, the queue) and the model
    turns that into seconds. A replay is a forecast, never a measurement."""
    route = plan["routes"][row["route"]]
    assume = plan["assumptions"]
    model = SMALL_MODEL if "smaller_model" in on else row["model"]
    c = coef[model]
    fast = "fast_mode" in on
    otps = c["otps"] * (assume["fast_speedup"] if fast else 1.0)
    t = min(row["queue_s"], assume["lane_queue_s"]) if "priority_lane" in on else row["queue_s"]
    tools = [seconds for name, seconds in row["tools"]
             if not ("prefetch" in on and name == route.get("prefetchable"))]
    out = {"cost": 0.0}
    for index, call in enumerate(row["calls"]):
        usage = call["usage"]
        last = index == len(row["calls"]) - 1
        fresh, write, read = (usage["input_tokens"], usage["cache_creation_input_tokens"],
                              usage["cache_read_input_tokens"])
        thinking = usage["output_tokens_details"]["thinking_tokens"]
        other = usage["output_tokens"] - thinking           # tool calls and answer text
        if "cache_prefix" in on and not (read or write):    # the stable prefix becomes a cache read
            fresh, read = fresh - route["prefix_tokens"], route["prefix_tokens"]
        if "prewarm" in on:                                 # nobody meets a cold prefix any more
            read, write = read + write, 0
        if "lower_effort" in on:
            thinking *= assume["effort_thinking_factor"]
        if "thinking_off" in on:
            thinking = 0
        if last and "short_answer" in on:
            other *= short_ratio
        if last and "fewer_fields" in on:
            other *= assume["fewer_fields_factor"]
        if "smaller_model" in on:                           # a smaller model may write MORE tokens
            thinking, other = (x * assume["small_model_output_factor"] for x in (thinking, other))
        wait = (c["base"] + c["rate"] * (fresh + write) / 1000) * call["rw"]
        writing = (thinking + other) / otps * call["rg"]
        if index == 0:
            out["first_event"] = t + wait
        if last:
            # Thinking is written before the answer, so the first answer text
            # appears after the thinking share of the writing time.
            out["first_text"] = t + wait + writing * thinking / max(1.0, thinking + other)
        t += wait + writing
        if index == 0 and tools:
            t += max(tools) if "parallel_tools" in on else sum(tools)
        dollars = pricing.cost_usd(model, input_tokens=round(fresh), cache_write_tokens=round(write),
                                   cache_read_tokens=round(read), output_tokens=round(thinking + other))
        out["cost"] += dollars * (assume["fast_cost_factor"] if fast else 1.0)
    out["total"] = t
    # FIRST FEEDBACK depends on the screen. A form that needs the complete JSON
    # shows nothing early, whatever is streamed. A chat with no streaming shows
    # nothing early either. With streaming it shows the answer text as it comes;
    # with a status line ("Checking the calendar...") it reacts to the very
    # first event of the first call.
    if route["interface"] != "chat" or not {"stream", "status_line"} & set(on):
        out["feedback"] = t
    else:
        out["feedback"] = out["first_event"] if "status_line" in on else out["first_text"]
    return out


def score(rows, on, coef, plan, short_ratio=1.0):
    """p95 of both clocks and the mean cost per request for a set of levers."""
    runs = [replay(row, on, coef, plan, short_ratio) for row in rows]
    return {"feedback": percentile([r["feedback"] for r in runs], 0.95),
            "total": percentile([r["total"] for r in runs], 0.95),
            "cost": statistics.mean(r["cost"] for r in runs), "runs": runs}


# --------------------------------------------------------------------------- #
# Step 5: one real request, timed
# --------------------------------------------------------------------------- #

def timed_chat(system, question, scripted):
    """Ask the model once. Returns (reply, seconds to the first text, seconds to
    the end). `on_text` receives text as it is generated (lesson 2.3), so the
    first time it fires is this request's time to first answer text."""
    arrivals = []
    started = time.perf_counter()
    reply = chat([{"role": "user", "content": question}], system=system, max_tokens=500, effort="low",
                 on_text=lambda piece: arrivals.append(time.perf_counter() - started), offline=scripted)
    return reply, (arrivals[0] if arrivals else reply.seconds), reply.seconds


# --------------------------------------------------------------------------- #
# Step 8: retries and fallbacks under a deadline (a seeded simulation)
# --------------------------------------------------------------------------- #

INCIDENT = {"stall": 0.06, "error": 0.15}      # share of primary attempts that hang / fail fast
FALLBACK_POOL = {"stall": 0.01, "error": 0.03}   # the fallback runs on separate capacity
POLICIES = {
    "per-attempt timeouts": {"shared": False, "attempt_timeout": 20.0, "attempts": 3, "watchdog": None},
    "one shared deadline": {"shared": True, "watchdog": None},
    "shared + first-event watchdog": {"shared": True, "watchdog": 2.0},
}


def attempt(rng, pool, health):
    """One attempt: ("stall", ...) nothing ever arrives, ("error", ...) a fast
    overloaded error, or ("ok", first event, total) drawn from replayed requests."""
    draw = rng.random()
    if draw < health["stall"]:
        return "stall", None, None
    if draw < health["stall"] + health["error"]:
        return "error", 0.3, 0.3
    run = pool[rng.randrange(len(pool))]
    return "ok", run["first_event"], run["total"]


def serve(policy, rng, primary, fallback, deadline, reserve, typical):
    """One user request. Returns (seconds until the user has a final answer or
    message, outcome). Time is a counter: nothing sleeps."""
    clock, tries = 0.0, 0
    while True:
        if policy["shared"]:
            # THE RULE: an attempt may use what is left of the deadline minus
            # the time reserved for the fallback, and it is only started if that
            # is at least a typical attempt. Otherwise it would only burn budget.
            allowed = deadline - reserve - clock
            if allowed < typical:
                break
        else:
            if tries == policy["attempts"]:
                break
            allowed = policy["attempt_timeout"]
        tries += 1
        kind, first, total = attempt(rng, primary, INCIDENT)
        watchdog = policy["watchdog"]
        if kind == "ok" and total <= allowed and not (watchdog and first > watchdog):
            return clock + total, "full answer"
        if kind == "error":
            clock += 0.3 + min(0.5 * 2 ** (tries - 1), 8.0)       # exponential back-off before a retry
        elif watchdog and (kind == "stall" or first > watchdog):
            clock += watchdog                                     # no first event in time: give up early
        else:
            clock += allowed                                      # waited the whole attempt timeout
    allowed = deadline - clock if policy["shared"] else policy["attempt_timeout"]
    kind, first, total = attempt(rng, fallback, FALLBACK_POOL)
    if kind == "ok" and total <= allowed:
        return clock + total, "short answer (fallback)"
    if policy["shared"]:
        return deadline, "prepared message"       # "Still checking - the desk will confirm by text."
    return clock + (0.3 if kind == "error" else allowed), "error shown"


# --------------------------------------------------------------------------- #
# Step 9: what the documentation says a request may combine
# --------------------------------------------------------------------------- #

def check_request(request):
    """Problems the documentation predicts for this request. It knows only the
    handful of rules this lesson uses, and only for the current models in
    lab/pricing.py; it is not a full validator."""
    problems = []
    model = request["model"]
    if model not in pricing.MODELS:
        return ["this model is not covered by these rules: read its documentation page"]
    effort = request.get("output_config", {}).get("effort")
    thinking = request.get("thinking", {})
    kind = thinking.get("type")
    if request.get("speed") == "fast" and model not in FAST_MODELS:
        problems.append("speed 'fast' is not offered on this model: the request returns an error")
    if kind in ("disabled", "between_tools"):
        if LEAST_THINKING.get(model) != kind:
            problems.append(f"thinking '{kind}' returns a 400 on this model")
        elif effort in ("xhigh", "max"):
            problems.append(f"thinking '{kind}' is accepted only at effort high or below")
        if "display" in thinking:
            problems.append(f"'display' cannot be combined with thinking '{kind}'")
    if request.get("max_tokens") == 0:
        blocks = request.get("system") if isinstance(request.get("system"), list) else []
        if not any("cache_control" in block for block in blocks + request.get("tools", [])):
            problems.append("a pre-warm needs an explicit cache_control breakpoint on the shared "
                            "prefix: automatic caching would key the entry to the placeholder message")
    return problems


def main() -> None:
    show.title("Lesson 14.4: The latency budget")
    provider = current_provider()
    plan = load_json("04_budget.json")
    traces = load_jsonl("04_traces.jsonl")
    routes, assume = plan["routes"], plan["assumptions"]
    booking = [row for row in traces if row["route"] == "booking_chat"]
    parts = [row for row in traces if row["route"] == "parts_lookup"]
    recorded = {name: [clocks(row) for row in rows] for name, rows in (("booking_chat", booking),
                                                                      ("parts_lookup", parts))}

    # ------------------------------------------------------------------ 1 --
    show.step("1. The complaint, three clocks and a target for each route")
    # Staff at the front desk of Spoke & Sprocket say the booking chat "feels
    # slow". Before touching anything, say WHICH wait is meant. One request has
    # three clocks, all started when the person presses send:
    #
    #   first feedback     anything changes on the screen (a status line, a word)
    #   first answer text  the first token the person can read (TTFT, as felt)
    #   total              the whole answer is there (time to last token)
    #
    # Which clock matters depends on the screen, not on the model. In a chat a
    # person starts reading at the first words, so early feedback buys patience
    # for the rest. A form field that needs complete, valid JSON can show
    # nothing early: only the total counts. A job nobody watches has no clock
    # per request at all, only a finish time, and belongs in a batch.
    show.table([[name, r["screen"], r["feels"],
                 " / ".join(f"{clock} {seconds} s" for clock, seconds in r["targets"].items())
                 or "a finish time only (batch, lesson 2.3)"]
                for name, r in routes.items()],
               headers=["route", "screen", "clock the user feels", "target at p95"])
    everything = [c["total"] for clock_list in recorded.values() for c in clock_list]
    show.value("the team's dashboard", f"average {sec(statistics.mean(everything))} per request, "
               f"{len(everything)} requests, all routes in one number")
    show.say("""
        That one average cannot be judged against anything: it mixes a chat
        that may take eight seconds with a form field that may take one and a
        half. The first repair costs nothing: one target per route, on the
        clock its user feels, stated as a percentile.
    """)
    show.note("Every time in steps 1 to 4 comes from data/04_traces.jsonl, written by a seeded "
              "simulator. These are not measurements of Claude.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Averages mislead: percentiles per route, held against the target")
    # A mean answers "how long does the server work per request". A person
    # does not feel a mean. They feel THEIR request, and they remember the slow
    # one. p95 = "19 requests in 20 are at least this fast". Today neither
    # SCREEN streams. The backend reads the API's stream (that is how the trace
    # knows when the first event arrived) but shows the reply only when it is
    # complete, so first feedback and total are the same clock.
    rows = []
    for name, clock_list in recorded.items():
        totals = [c["total"] for c in clock_list]
        target = routes[name]["targets"]["total"]
        over = sum(1 for t in totals if t > target)
        rows.append([name, len(totals), f"{statistics.mean(totals):.2f}", f"{percentile(totals, 0.5):.2f}",
                     f"{percentile(totals, 0.95):.2f}", f"{percentile(totals, 0.99):.2f}",
                     f"{max(totals):.2f}", f"{target:.1f}", f"{over} ({100 * over / len(totals):.0f}%)"])
    show.table(rows, headers=["route (total, seconds)", "n", "mean", "p50", "p95", "p99", "max",
                              "target", "over target"])
    totals = [c["total"] for c in recorded["booking_chat"]]
    target = routes["booking_chat"]["targets"]["total"]
    turns = routes["booking_chat"]["turns_per_conversation"]
    show.say(f"""
        Both means are INSIDE their targets, and both routes miss them. On the
        booking chat the mean is {sec(statistics.mean(totals))} against a target of
        {target:.1f} s, yet {sum(1 for t in totals if t > target)} of {len(totals)} requests
        took longer. A booking takes about {turns} turns: if turns were independent,
        {100 * (1 - 0.95 ** turns):.0f}% of conversations would contain at least one turn
        slower than the p95 (1 - 0.95^{turns}). The tail is what people meet.
    """)
    # HOW MANY REQUESTS A PERCENTILE NEEDS. With nearest rank, the p95 of n
    # values rests on the n x 0.05 slowest ones. A rule of thumb (not a law):
    # want at least ten observations above the percentile you quote.
    n = len(totals)
    show.table([[label, f"{n * (1 - q):.0f} requests", f"{10 / (1 - q):.0f}"]
                for label, q in (("p95", 0.95), ("p99", 0.99))],
               headers=[f"with n = {n}", "values above it", "n needed for ten above"])
    show.note(f"The p99 printed above rests on {n * 0.01:.0f} requests. Do not put it in a report yet.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. One slow request, span by span")
    # Take the request AT the p95 and lay it out on a time line. This is the
    # whole model of this lesson in one picture:
    #
    #   total = queue + for each call (wait + output tokens / OTPS) + tool time
    #
    # The booking agent needs two calls: the first reply asks for two tools,
    # the harness runs them, and the second reply writes the answer. Each call
    # pays its own wait before the first token. Thinking tokens are output
    # tokens: they are written (and billed) before the text they prepare.
    p95_total = percentile(totals, 0.95)
    slow = next(row for row, c in zip(booking, recorded["booking_chat"]) if c["total"] == p95_total)
    spans, t = [["queue in our gateway", 0.0, slow["queue_s"], "nothing"]], slow["queue_s"]
    for index, call in enumerate(slow["calls"], 1):
        thinking = call["usage"]["output_tokens_details"]["thinking_tokens"]
        other = call["usage"]["output_tokens"] - thinking
        spans.append([f"call {index}: wait for the first token", t, call["wait_s"], "nothing"])
        t += call["wait_s"]
        split = call.get("first_text_s", call["wait_s"] + call["gen_s"]) - call["wait_s"]
        if index == 1:
            spans.append([f"call 1: {thinking} thinking + {other} tool-call tokens", t, call["gen_s"], "nothing"])
            t += call["gen_s"]
            for name, seconds in slow["tools"]:
                spans.append([f"tool {name}", t, seconds, "nothing"])
                t += seconds
        else:
            spans.append([f"call 2: {thinking} thinking tokens", t, split, "nothing"])
            spans.append([f"call 2: {other} tokens of answer text", t + split, call["gen_s"] - split,
                          "nothing (not passed on)"])
            t += call["gen_s"]
    show.table([[label, f"{start:.2f}", f"{length:.2f}", seen] for label, start, length, seen in spans],
               headers=[f"request {slow['id']}", "starts at", "lasts (s)", "the user sees"])
    c = clocks(slow)
    show.value("first event / first text", f"{sec(c['first_event'])} / {sec(c['first_text'])}")
    show.value("whole answer", f"{sec(c['total'])}, and the screen was blank until then")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Fit the model from the traces, then ask where the seconds go")
    # One request is an anecdote. fit() turns all of them into three numbers per
    # model, using only what a client that reads the stream can log: two
    # timestamps per call (first event, end) and the `usage` block of each reply
    # (`output_tokens` includes thinking; usage.output_tokens_details.thinking_tokens
    # says how much of it was thinking). Without streaming only the end is visible.
    coef = fit(traces)
    show.table([[model, f"{c['base']:.2f} s", f"{1000 * c['rate']:.1f} ms", f"{c['otps']:.0f}",
                 f"{c['spread_k']:.0f}k tokens"] for model, c in coef.items()],
               headers=["model (simulated)", "base wait", "per 1k uncached input", "OTPS",
                        "spread of uncached input"])
    big = max(coef, key=lambda m: coef[m]["spread_k"])
    show.say(f"""
        Read the last column before you trust the middle one. A rate per
        input token can only be seen where prompt sizes differ. The booking
        prompts all sit within a few thousand tokens of each other, so the
        rate comes from the parts route ({big}), whose
        {routes['parts_lookup']['prefix_tokens']:,}-token catalogue is sometimes read
        cold and sometimes from the cache, and is borrowed for the other model.
    """)
    # CHECK THE MODEL BEFORE USING IT: predict each total from the three numbers
    # alone (no per-request noise) and compare with what was recorded.
    for name, rows_, clock_list in (("booking_chat", booking, recorded["booking_chat"]),
                                    ("parts_lookup", parts, recorded["parts_lookup"])):
        predicted = []
        for row in rows_:
            m = coef[row["model"]]
            predicted.append(row["queue_s"] + sum(s for _, s in row["tools"]) + sum(
                m["base"] + m["rate"] * uncached_k(call) + call["usage"]["output_tokens"] / m["otps"]
                for call in row["calls"]))
        actual = [c["total"] for c in clock_list]
        miss = statistics.median(abs(a - p) for a, p in zip(actual, predicted))
        show.value(f"model vs {name}", f"correlation {statistics.correlation(actual, predicted):.2f}, "
                   f"median miss {sec(miss)}")
    # WHERE THE SECONDS GO, for all booking requests and for the slowest 5%.
    # The tail is not a bigger copy of the typical request: other parts grow.
    def parts_of(row):
        think = sum(call["gen_s"] * call["usage"]["output_tokens_details"]["thinking_tokens"]
                    / call["usage"]["output_tokens"] for call in row["calls"])
        writing = sum(call["gen_s"] for call in row["calls"])
        return {"queue": row["queue_s"], "waits before first tokens": sum(call["wait_s"] for call in row["calls"]),
                "thinking tokens": think, "tool calls and answer text": writing - think,
                "tools": sum(s for _, s in row["tools"])}
    ranked = sorted(booking, key=lambda row: clocks(row)["total"])
    tail = ranked[-max(1, len(ranked) // 20):]
    usual = {k: statistics.mean(parts_of(r)[k] for r in booking) for k in parts_of(booking[0])}
    worst = {k: statistics.mean(parts_of(r)[k] for r in tail) for k in usual}
    show.table([[k, f"{usual[k]:.2f}", f"{100 * usual[k] / sum(usual.values()):.0f}%", f"{worst[k]:.2f}",
                 f"{worst[k] - usual[k]:+.2f}"] for k in usual],
               headers=["booking chat, mean seconds", "all", "share", "slowest 5%", "extra in the tail"])
    top = max(usual, key=usual.get)
    grows = max(usual, key=lambda k: worst[k] - usual[k])
    cold = [row for row in parts if row["calls"][0]["usage"]["cache_read_input_tokens"] == 0]
    warm_wait = statistics.median(r["calls"][0]["wait_s"] for r in parts if r not in cold)
    show.say(f"""
        Typical booking request: the largest part is "{top}". In the
        tail the part that grows most is "{grows}". Writing tokens
        (thinking, tool calls, text) is {100 * (usual['thinking tokens'] + usual['tool calls and answer text']) / sum(usual.values()):.0f}%
        of the time; the two waits before a first token are {100 * usual['waits before first tokens'] / sum(usual.values()):.0f}%.
        On the parts route the story is different: {len(cold)} of {len(parts)} requests met a
        cold catalogue (cache_read_input_tokens = 0) and waited a median
        {sec(statistics.median(r['calls'][0]['wait_s'] for r in cold))} for the first token against {sec(warm_wait)} warm.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. A real reply: how much shorter can the answer be?")
    # The answer text is the part of the budget a prompt can change most directly,
    # so measure it before modelling it. A shorter answer can also make the model
    # think less, so let your eval confirm that quality holds (this lesson assumes
    # no loss). The same booking question is asked twice: once with today's "greet,
    # restate, list everything" instructions, once with "at most three short sentences".
    # Ask for a number of SENTENCES: models count tokens, not words, so a word
    # limit is followed less well. max_tokens is no substitute: it cuts the
    # reply off mid-sentence, and the model cannot see it.
    question = plan["live_question"]
    long_reply, long_first, long_all = timed_chat(LONG_SYSTEM, question, plan["scripted_replies"]["long"])
    short_reply, short_first, short_all = timed_chat(SHORT_SYSTEM, question, plan["scripted_replies"]["short"])
    long_tokens, short_tokens = estimate_tokens(long_reply.text), estimate_tokens(short_reply.text)
    shown = " ".join(short_reply.text.split())
    show.note("Short answer: " + (shown[:400] + ("..." if len(shown) > 400 else "") or "(no text came back)"))
    # Never plan on a reply you did not check: a cut-off or empty reply, or a
    # "short" answer that is not shorter, falls back to a recorded ratio.
    usable = ("max_tokens" not in (long_reply.stop_reason, short_reply.stop_reason)
              and long_tokens >= 20 and 0 < short_tokens < long_tokens)
    if usable:
        short_ratio = max(0.2, short_tokens / long_tokens)      # never plan on more than an 80% cut
    else:
        short_ratio = assume["recorded_short_ratio"]
        show.note(f"These two replies cannot be compared ({long_tokens} and {short_tokens} tokens of text, "
                  f"stop reasons {long_reply.stop_reason} / {short_reply.stop_reason}). Using the recorded "
                  f"ratio {short_ratio} instead.")
    rate = coef[routes["booking_chat"]["model"]]["otps"]
    show.table([["today's instructions", long_tokens, sec(long_tokens / rate)],
                ["three short sentences", short_tokens, sec(short_tokens / rate)]],
               headers=["system prompt", "answer tokens (estimated)", f"writing time at {rate:.0f} tokens/s"])
    show.value("ratio used from here on", f"{short_ratio:.2f} of today's answer length")
    if provider == "offline":
        show.note("Offline nothing was timed: the replies are scripted. Run on a model to see real clocks.")
    else:
        show.note(f"Measured on this back end ({long_reply.model}): long answer first text after "
                  f"{long_first:.1f} s, complete after {long_all:.1f} s; short answer {short_first:.1f} s "
                  f"and {short_all:.1f} s. Two requests are an anecdote, not a percentile.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. One lever at a time, ranked for each route")
    # replay() applies one lever to every recorded request and the p95 is taken
    # again. Each lever edits ONE input of the model:
    #
    #   stream / status line   nothing in the model: only WHEN the screen changes
    #   priority lane          the queue (interactive traffic first, lesson 10.3)
    #   cached prefix, pre-warm  uncached input tokens -> the wait before each call
    #   effort, thinking off   thinking tokens (output the user never reads)
    #   shorter answer, fewer fields   answer tokens
    #   tools side by side, prefetch   tool time on the user's path (lesson 14.5)
    #   smaller model          base wait and OTPS (and how many tokens it writes)
    #   fast mode              OTPS only, at a premium price
    #
    # Quality loss and the factors (how much thinking a lower effort removes,
    # how much faster fast mode writes) are ASSUMPTIONS from the data file.
    # In your system an eval and a small probe run supply them.
    show.note("Quality loss = points lost on the team's eval. These values are assumptions, not results.")
    loss_of = {lever["key"]: lever["quality_loss"] for lever in plan["levers"]}
    label_of = {lever["key"]: lever["label"] for lever in plan["levers"]}
    for name, rows_ in (("booking_chat", booking), ("parts_lookup", parts)):
        base = score(rows_, (), coef, plan, short_ratio)
        table = []
        for lever in plan["levers"]:
            if name not in lever["routes"]:
                continue
            on = ("stream", "status_line") if lever["key"] == "status_line" else (lever["key"],)
            s = score(rows_, on, coef, plan, short_ratio)
            table.append((base["total"] - s["total"], base["feedback"] - s["feedback"],
                          [lever["label"], f"{s['feedback']:.2f}", f"{s['total']:.2f}",
                           f"{base['total'] - s['total']:.2f}", f"${1000 * s['cost']:.2f}",
                           f"{lever['quality_loss']:.0f}"]))
        table.sort(key=lambda item: (-item[0], -item[1]))
        show.say(f"{name}: today p95 first feedback {sec(base['feedback'])}, p95 total {sec(base['total'])}, "
                 f"${1000 * base['cost']:.2f} per 1,000 requests. Targets: "
                 + ", ".join(f"{k} {v} s" for k, v in routes[name]["targets"].items()) + ".")
        show.table([item[2] for item in table],
                   headers=["lever (forecast by replay)", "feedback p95", "total p95", "total saved",
                            "$ / 1,000", "quality loss"])
    show.say("""
        Read the two tables side by side. Streaming the text alone hardly helps
        the chat, because the text is the LAST thing written: the status line
        is what shows life early, and its p95 is then set by the queue.
        Caching the booking prefix cuts the price and barely moves the clock,
        because a few thousand tokens take little time to read. On the parts
        route the same idea (never meet the big prefix cold) is the best lever
        there is, and streaming does nothing because a form cannot show half
        a JSON object. Running the two tools side by side and fetching the
        customer record ahead of time save the same seconds: remember that
        for step 7.
    """)
    # WHAT THE PRICE COLUMN LEAVES OUT. replay() turns cold writes into reads and
    # looks only at user requests, so somebody else's bill must be added by hand.
    big_prefix, big_model = routes["parts_lookup"]["prefix_tokens"], routes["parts_lookup"]["model"]
    ping_warm = pricing.cost_usd(big_model, cache_read_tokens=big_prefix)
    ping_cold = pricing.cost_usd(big_model, cache_write_tokens=big_prefix)
    show.note(f"Two costs are missing from the price column: the cache writes behind 'cache the stable "
              f"prefix', and the pre-warm requests themselves. A pre-warm of the {big_prefix:,}-token "
              f"catalogue is billed as a cache write when it is cold (${ping_cold:.4f}) and as a cache read "
              f"when it is warm (${ping_warm:.4f}). One every 4 minutes is about ${15 * ping_warm:.2f} an "
              "hour, in quiet hours too.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. The smallest change that meets the targets")
    # ORDER OF WORK. (1) Take every lever that costs neither quality nor money.
    # (2) Check the forecast against the target WITH A MARGIN, because a p95
    # from 200 requests is itself uncertain (step 10). (3) Only if that fails,
    # buy seconds: with quality (lower effort, smaller model) or with money
    # (fast mode). Never start at (3).
    targets, margin = routes["booking_chat"]["targets"], plan["margin"]
    free = tuple(lever["key"] for lever in plan["levers"] if "booking_chat" in lever["routes"]
                 and lever["quality_loss"] == 0 and lever["key"] != "fast_mode")
    paid = [lever["key"] for lever in plan["levers"] if "booking_chat" in lever["routes"]
            and lever["key"] not in free]
    today = score(booking, (), coef, plan, short_ratio)
    free_score = score(booking, free, coef, plan, short_ratio)

    def verdict(s, loss=0.0):
        if loss > routes["booking_chat"]["max_quality_loss"]:
            return "fails the quality bar"
        if any(s[clock] > limit for clock, limit in targets.items()):
            return "misses a target"
        if any(s[clock] > margin * limit for clock, limit in targets.items()):
            return "passes, without the margin"
        return "passes with margin"

    show.note(f"The quality bar is {routes['booking_chat']['max_quality_loss']:.0f} points lost at most. 'With "
              f"margin' means a forecast at or under {margin:.0%} of each target: "
              f"{margin * targets['feedback']:.2f} s feedback, {margin * targets['total']:.1f} s total.")
    table = [["today", today, 0.0], [f"all {len(free)} free levers", free_score, 0.0]]
    for key in paid:
        table.append([f"free + {label_of[key]}", score(booking, free + (key,), coef, plan, short_ratio), loss_of[key]])
    show.table([[label, f"{s['feedback']:.2f}", f"{s['total']:.2f}", f"${1000 * s['cost']:.2f}", f"{loss:.0f}",
                 verdict(s, loss)] for label, s, loss in table],
               headers=["booking chat", "feedback p95", "total p95", "$ / 1,000", "quality loss", "verdict"])
    passing = [(s["cost"], label, s) for label, s, loss in table[2:] if verdict(s, loss) == "passes with margin"]
    chosen_label = min(passing)[1] if passing else table[1][0]
    chosen = free + tuple(key for key in paid if chosen_label.endswith(label_of[key]))
    show.value("chosen", f"{chosen_label}  (the cheapest per request that passes with margin)")
    # SAVINGS DO NOT ADD, in either direction. Two levers on the same seconds save
    # them once (the two tool levers below). But the p95 moves to a different
    # request under every change, so a whole set can also save MORE than its sum.
    alone = sum(today["total"] - score(booking, (key,), coef, plan, short_ratio)["total"] for key in free)
    both = today["total"] - score(booking, ("parallel_tools", "prefetch"), coef, plan, short_ratio)["total"]
    one = today["total"] - score(booking, ("parallel_tools",), coef, plan, short_ratio)["total"]
    show.value("free levers, summed", f"{sec(alone)} saved if you add up step 6; {sec(today['total'] - free_score['total'])} "
               "when replayed together")
    show.value("tools: both levers", f"{sec(both)} saved, against {sec(one)} for one of them alone")
    show.say("""
        The sum of step 6 is not a forecast, in either direction. The two tool
        levers act on the same seconds, so adding them counts those seconds
        twice. A whole set moves the p95 to a different request, so its joint
        saving can be larger or smaller than the sum. Replay the combination.
    """)
    # Every combination of the levers that are not pure screen changes, to see
    # how much room there is (fast mode is not offered on the smallest model).
    options = [key for key in free + tuple(paid) if key not in ("stream", "status_line")]
    tried = meets = keeps = 0
    for size in range(len(options) + 1):
        for combo in combinations(options, size):
            if {"smaller_model", "fast_mode"} <= set(combo):
                continue
            s = score(booking, ("stream", "status_line") + combo, coef, plan, short_ratio)
            tried += 1
            if all(s[clock] <= limit for clock, limit in targets.items()):
                meets += 1
                keeps += sum(loss_of[key] for key in combo) <= routes["booking_chat"]["max_quality_loss"]
    show.value("all combinations", f"{tried} tried, {meets} meet both targets, {keeps} of those stay "
               "inside the quality bar")
    # THE GENERAL RULE: find the clock that misses, find the part that fills it
    # (step 4), and start with the lever in the same row.
    show.table([
        ["first feedback", "nothing shown until the end", "stream; status line", "nothing"],
        ["first feedback", "queue or cold prefix", "priority lane; cache, pre-warm", "engineering; cache writes"],
        ["first answer text", "thinking before the text", "lower effort; less thinking", "quality: run the eval"],
        ["total", "round trips and tool time", "prefetch; tools together", "engineering time"],
        ["total", "tokens written", "shorter answer; lower effort", "quality: run the eval"],
        ["total", "tokens written, bar already tight", "fast mode; smaller model", "money; quality"],
    ], headers=["clock that misses", "where the seconds are", "first levers to try", "what you pay"])

    # ------------------------------------------------------------------ 8 --
    show.step("8. One deadline for retries and fallbacks")
    # A latency target describes the good days. On a bad day some attempts
    # fail fast (an overloaded error) and some simply hang. The usual code gives
    # EACH attempt its own timeout and retries a few times, then tries a
    # fallback (lessons 2.5 and 10.1). Each piece looks sensible; together they
    # can keep a person waiting several times longer than any timeout in the
    # code. The fix is one deadline per USER request, passed down: every attempt
    # gets what is left, and a retry starts only if a typical attempt still fits
    # before the time reserved for the fallback. Streaming adds a second, much
    # tighter check: no first event within a couple of seconds means "stalled",
    # long before a whole-reply timeout could tell. (Set that limit above the
    # slowest healthy first event you have measured; `ping` events do not count.)
    primary = score(booking, chosen, coef, plan, short_ratio)["runs"]
    fallback = score(booking, tuple(k for k in chosen if k != "fast_mode") + ("smaller_model",),
                     coef, plan, short_ratio)["runs"]
    typical = percentile([r["total"] for r in primary], 0.5)
    reserve = percentile([r["total"] for r in fallback], 0.95)
    deadline = routes["booking_chat"]["hard_deadline_s"]
    naive = POLICIES["per-attempt timeouts"]
    # The worst case is every attempt hanging. (An attempt that fails fast and
    # backs off costs far less than its timeout, so it cannot make this longer.)
    worst_case = (naive["attempts"] + 1) * naive["attempt_timeout"]
    show.value("simulated incident", f"{100 * INCIDENT['stall']:.0f}% of attempts hang, "
               f"{100 * INCIDENT['error']:.0f}% fail fast; deadline {deadline:.0f} s; reserve for the "
               f"fallback {sec(reserve)}; a typical attempt {sec(typical)}")
    show.value("naive worst case", f"{worst_case:.1f} s on paper ({naive['attempts']} attempts x "
               f"{naive['attempt_timeout']:.0f} s that all hang, then a {naive['attempt_timeout']:.0f} s fallback)")
    rows = []
    for name, policy in POLICIES.items():
        rng = random.Random(144)                 # the same incident for every policy
        served = [serve(policy, rng, primary, fallback, deadline, reserve, typical) for _ in range(3000)]
        waits = [seconds for seconds, _ in served]
        count = {kind: sum(1 for _, k in served if k == kind)
                 for kind in ("full answer", "short answer (fallback)", "prepared message", "error shown")}
        rows.append([name, f"{percentile(waits, 0.5):.1f}", f"{percentile(waits, 0.95):.1f}",
                     f"{percentile(waits, 0.99):.1f}", f"{max(waits):.1f}",
                     f"{100 * sum(1 for w in waits if w <= deadline) / len(waits):.1f}%",
                     f"{count['full answer']} / {count['short answer (fallback)']} / "
                     f"{count['prepared message'] + count['error shown']}"])
    show.table(rows, headers=["policy (3,000 simulated requests)", "p50", "p95", "p99", "max",
                              f"within {deadline:.0f} s", "full / short / none"])
    show.say("""
        The median is the same in every row: a deadline changes nothing on a
        good request. Per-attempt timeouts produce the most full answers and
        the longest waits, because a person is still "being served" long after
        they have walked away. One shared deadline bounds every wait but
        spends a whole attempt on each hang. The first-event watchdog gives
        that time back, so a retry still fits and most hangs end in a full
        answer. Whatever happens, the person gets something by the deadline:
        a short answer from the fallback, or a prepared message.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. The same levers in Claude's products")
    # What the documentation says about each lever (see SOURCES at the top):
    #
    # STREAMING. Events arrive in the order message_start, then for each block
    # content_block_start / content_block_delta / content_block_stop, then
    # message_delta and message_stop, with `ping` events anywhere in between.
    # The documentation gives the ORDER, not the timing: while thinking is not
    # shown, measure when message_start and the first content_block_start reach
    # you before you build a status line or a watchdog on them. (Your own code
    # can also show a status line the moment it sends the request.)
    # Streaming changes when you SEE tokens, not when the
    # last one is written. The SDKs also require it for large max_tokens values,
    # to avoid HTTP timeouts (non-streaming requests time out after 10 minutes
    # by default).
    # THINKING. On current models thinking `display` defaults to "omitted": no
    # thinking text is streamed, so the answer text starts sooner. It is billed
    # in full either way. "summarized" returns a summary you can show as progress.
    # EFFORT is a behavioural signal, not a strict token budget, and it scales
    # every output token, tool calls included. The default is "high", except on
    # Claude Opus 5.5 and Claude Haiku 5.5, where it is "medium". max_tokens is a
    # hard cap that covers thinking too: leave room, and treat a "max_tokens"
    # stop_reason as a failure to handle, not as a way to get short answers.
    # FAST MODE gives up to 2.5 times the output tokens per second at a premium
    # price, on a short list of models. It speeds up writing, not the wait for
    # the first token. It has its own rate limit (a 429 with retry-after), is
    # not available with the Batch API, and a request at another speed does not
    # share the cached prefix: falling back from fast to standard reads it cold.
    # RETRIES. The SDKs retry twice by default (three attempts) with a back-off
    # of 0.5 to 8 seconds unless a retry-after header says otherwise. Those
    # defaults know nothing about your deadline. A request that times out is
    # retried too, so `timeout` alone does not bound the wait: set max_retries
    # to 0 and retry in your own loop, as serve() does. On a stream, `timeout`
    # limits the silence between events, not the total time, so your own timer
    # must close the stream at the deadline. The SDK does not retry an error
    # that arrives inside a stream.
    # CLAUDE CODE saves the level you pick with /effort per model. A top-level
    # "effortLevel" key works in project, local or managed settings; in USER
    # settings it is ignored for Claude Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable 5.2
    # and newer models.
    show.table([
        ["stream, status line", '"stream": true, then react to the first event (measure when it comes)'],
        ["progress while thinking", 'thinking.display "summarized" (default: "omitted")'],
        ["effort", "output_config.effort: low, medium, high, xhigh, max"],
        ["less thinking", 'thinking.type "disabled" or "between_tools", by model'],
        ["cached prefix, pre-warm", "cache_control on the prefix; pre-warm: max_tokens 0"],
        ["fast mode", 'speed: "fast"; the reply reports usage.speed'],
        ["tools side by side", "on by default; off: tool_choice.disable_parallel_tool_use"],
        ["deadline", "your timer closes the stream; max_retries 0, timeout = time left"],
        ["Claude Code", '/fast or "fastMode": true; /effort (saved under "modelSettings")'],
        ["Managed Agents", 'model: {"id": "...", "speed": "fast", "effort": "low"}'],
    ], headers=["lever", "request field or setting"])
    # Not every lever exists on every model. check_request() holds the few rules
    # this lesson relies on; the candidates are in data/04_budget.json.
    for item in plan["request_checks"]:
        problems = check_request(item["request"])
        show.note(f"{item['name']} ({item['request']['model']}): "
                  + ("; ".join(problems) if problems else "nothing against it in these rules"))
    # PRE-WARMING is an ordinary request with max_tokens 0: the API reads the
    # prompt, writes the cache at the breakpoint and returns without generating.
    # The breakpoint must sit on the last block the real requests share, and
    # the thinking and effort settings must match theirs, or the entry is one
    # your traffic never reads. A cache entry lives 5 minutes unless you ask
    # for {"type": "ephemeral", "ttl": "1h"}, so pre-warm on a timer shorter
    # than the lifetime. For a burst of parallel requests, send one and wait
    # for its response to start: the entry is not readable before that.
    # max_tokens 0 is rejected together with "stream": true, thinking type
    # "enabled", structured outputs (output_config.format) or a forced
    # tool_choice, and inside a batch. Changing output_config.format also
    # invalidates the cached prefix, so a route that uses structured outputs may
    # never read an entry written without the format. The parts route here asks
    # for its JSON in the prompt. Either way, check cache_read_input_tokens on the
    # first real request after a pre-warm.
    parts_route = routes["parts_lookup"]
    prewarm = claude_request(
        [{"role": "user", "content": "warmup"}], model=parts_route["model"], max_tokens=0,
        effort=parts_route["effort"],
        system=[{"type": "text", "text": f"<the parts catalogue, about {parts_route['prefix_tokens']:,} tokens>",
                 "cache_control": {"type": "ephemeral"}}])
    show.data(prewarm, "A pre-warm request for the parts route (shown here, not sent)")
    show.note("check_request: " + ("; ".join(check_request(prewarm)) or "nothing against it in these rules"))
    show.data({"content": [], "stop_reason": "max_tokens",
               "usage": {"input_tokens": 3, "cache_creation_input_tokens": parts_route["prefix_tokens"],
                         "cache_read_input_tokens": 0, "output_tokens": 0}},
              "RECORDED EXAMPLE (illustrative, not a measurement)")

    # ----------------------------------------------------------------- 10 --
    show.step("10. Measure before and after, with the noise in view")
    # Step 7 was a forecast. After shipping, the same percentiles are computed
    # from NEW traces, and they will differ from the forecast and from each
    # other week to week. How much? A bootstrap answers with the data you have:
    # draw 200 requests from the 200 with replacement, take the p95, repeat
    # 1,000 times. The middle 95% of those values is the interval.
    rng = random.Random(14)
    series = {f"{name}, p{100 * q:.0f}": (values, q) for name, values, q in (
        ("today", totals, 0.95),
        ("free levers only", [r["total"] for r in free_score["runs"]], 0.95),
        ("chosen change", [r["total"] for r in primary], 0.95),
        ("today", totals, 0.99))}
    draws = {name: [] for name in series}
    for _ in range(1000):
        pick = [rng.randrange(len(booking)) for _ in booking]      # the same requests for every series
        for name, (values, q) in series.items():
            draws[name].append(percentile([values[i] for i in pick], q))
    limit = targets["total"]
    over = {name: f"{100 * sum(1 for d in draws[name] if d > limit) / 1000:.0f}%" for name in series}
    show.table([[name, sec(percentile(values, q)),
                 f"{sorted(draws[name])[25]:.2f} .. {sorted(draws[name])[974]:.2f}", over[name]]
                for name, (values, q) in series.items()],
               headers=["booking chat, total", "value", "95% interval", f"resamples over {limit:.1f} s"])
    # The sentence is built from the numbers: with another answer ratio (step 5)
    # the free levers can also miss the target on paper.
    _, free_name, chosen_name, _ = series
    paper = "meets" if percentile(*series[free_name]) <= limit else "misses"
    show.say(f"""
        On paper "{free_name}" {paper} the target, and it is over the target in
        {over[free_name]} of the resamples. A forecast close to the limit can fall on
        either side of it: that is why step 7 asked for a margin. "{chosen_name}" is
        over in {over[chosen_name]}. The p99 interval ends at the slowest request ever
        recorded ({sec(max(totals))}): a sample cannot say anything about what is slower
        than its own maximum.
    """)
    # WHAT TO RECORD so that this lesson can be run on your own traffic.
    show.table([
        ["route, model, effort, usage.speed", "a percentile per route and configuration"],
        ["arrived, sent, first event, first text, end", "the three clocks, for every call"],
        ["usage of every call, thinking_tokens", "fit the model; split thinking from text"],
        ["tool name and seconds, in order", "tool time, and what could run together"],
        ["attempt number, outcome, stop_reason", "retries and fallbacks, kept out of p95"],
        ["the request-id response header", "the id support asks for about a slow call"],
    ], headers=["log for each request", "what it lets you compute"])
    show.say("""
        Ship one change at a time, rerun the quality eval with it (lesson 7.4),
        and compare percentiles per route before and after on the same days of
        the week. Then put the p95 of each route's clock behind an alert
        (lesson 11.4), so the budget is checked every day and not only when
        somebody complains.
    """)

    show.takeaways([
        "Name the clock before you tune anything: first feedback, first answer text or "
        "total. The screen decides which one counts, and a job nobody watches has none.",
        "A target is a percentile per route. A mean can sit inside the target while one "
        "request in five misses it, and a p99 needs far more requests than a p95.",
        "total = queue + for each call (wait + output tokens / OTPS) + tool time. Fit it "
        "from timestamps and usage, check it against the traces, then replay changes.",
        "Take the levers that cost nothing first (streaming and a status line, a shorter "
        "answer, tools side by side, work done ahead, a warm cache). Buy the rest with "
        "quality (effort, model) or money (fast mode) only if a margin is still missing.",
        "Savings do not add up (two levers can share the same seconds, and the p95 moves to "
        "another request), so score the combination. Streaming moves what is seen, not the total.",
        "One deadline per user request, shared by retries and the fallback, with a short "
        "first-event check on a stream. Measure after shipping, with an interval.",
    ])

    # TRY THIS
    # --------
    # 1. In data/04_budget.json set "effort_thinking_factor" to 0.8 (a lower
    #    effort that removes little thinking). Which row of step 7 is chosen now,
    #    and what does it cost per 1,000 requests?
    # 2. Change the booking target "total" to 6.0. How many combinations still
    #    pass in step 7, and does any of them keep quality loss at zero?
    # 3. In POLICIES set the watchdog to 0.6 s, below the slowest healthy first
    #    event. Step 8 now cuts off good requests: watch the full-answer count.
    # 4. In step 10 replace 0.95 by 0.5 in the first three series. Compare the
    #    width of the intervals: why is a median so much steadier than a p95?


if __name__ == "__main__":
    run_lesson(main)
