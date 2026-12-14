"""
Lesson 1.6: Reading usage data - find the cost driver, match the fix, estimate the saving

WHAT YOU WILL LEARN
-------------------
* How to price a logged request meter by meter: uncached input, cache writes,
  cache reads and output (thinking is billed inside output).
* Why you profile each route separately and never optimise one blended bill.
* The signatures of five common cost drivers, the fix that answers each one, and
  when that fix does not apply.
* How to state a saving as a CEILING with its arithmetic before changing anything,
  and why two ceilings that count the same tokens must not be added up.
* What batch processing buys (half price, results matched by custom_id) and how
  three different "token budgets" behave: max_tokens, output shape, task budget,
  plus an input budget gate in front of the call.
* Once caching is on, how to read the cache meters per route and give every
  cache miss a cause (and a dollar figure) from the log alone.

WHY IT MATTERS
--------------
"The bill is too high" is not something you can fix. "The support chat re-sends
6,000 identical tokens at full price on every call" is. Every reply already
carries the evidence (its `usage` object), so the diagnosis costs nothing. A team
that skips it usually pulls the wrong lever: a cheaper model where caching was
the answer, or a tight max_tokens that makes the product worse and saves nothing.

HOW TO RUN
----------
    python run.py 1.6                    steps 5-6 call your local model, step 7 profiles them
    python run.py 1.6 --offline          scripted replies, same output every run
    python run.py 1.6 --provider claude  steps 5-6 call Claude (asks before a real batch)

Steps 1-4 read a synthetic usage log (data/06_usage_log.jsonl, rebuilt by
data/06_make_usage_log.py) and need no model at all. Step 8 reads a second
synthetic log from the same generator (data/06_cached_usage_log.jsonl).

WORDS USED
----------
meter           one of the token counts in `usage`; each has its own price
route           one kind of traffic (a feature, a job); also called a traffic class
driver          the one thing that explains most of a route's spend
signature       the pattern in a route's numbers that points to one driver
lever           a change you could make to lower the spend
free win        a lever that leaves what the model can do unchanged (caching, batch)
trade-off       a lever that can cost quality (lower effort, a smaller model)
ceiling         the most a lever could save, worked out before you apply it
MTok            one million tokens; prices are quoted in dollars per MTok
hit rate        the share of requests that read their prefix from the cache
miss cause      why a request did not read its prefix from the cache
workspace       a part of an organisation's API account; on the Claude API each
                workspace has its own cache
replay          run the logged requests through a small cache model again with one
                rule changed, to see what that change would have done
"""

import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (SetupError, chat, claude_client, claude_model, claude_request,  # noqa: E402
                 current_provider, estimate_tokens, pricing, run_lesson, show, text_of)

LOG_FILE = Path(__file__).resolve().parent / "data" / "06_usage_log.jsonl"
CACHED_LOG_FILE = Path(__file__).resolve().parent / "data" / "06_cached_usage_log.jsonl"

# SOURCES for the facts added in step 8 (read 2026-12-14):
#   https://platform.claude.com/docs/en/build-with-claude/prompt-caching
#     (minimum cacheable length, both meters zero = not cached, workspace
#     isolation, an entry is usable only after the first response starts)
#   https://platform.claude.com/docs/en/build-with-claude/cache-diagnostics
#     (the `diagnostics` request field and its cache_miss_reason types)

# PROMPT CACHING IN TWO NUMBERS (lesson 1.7 is the full story). A cache entry lives
# 5 minutes by default and every read renews it. Writing an entry costs 1.25x the
# input price, so the PREMIUM over plain input is 0.25. (A 1-hour entry costs 2x.)
CACHE_TTL_SECONDS = 300
WRITE_PREMIUM = pricing.CACHE_WRITE_5M - 1

# WHAT A USAGE LOG CANNOT TELL YOU. Token counts say how much was sent, not which
# part repeats or whether a person is waiting. You learn that by reading the code
# that builds the request and by asking the team. Here it is written down per route.
ROUTE_FACTS = {
    "support_chat":    {"user_waiting": True,  "shared_prefix_tokens": 6000},
    "nightly_tagging": {"user_waiting": False, "shared_prefix_tokens": 300},
    "report_writer":   {"user_waiting": True,  "shared_prefix_tokens": 400},
    "triage_agent":    {"user_waiting": True,  "shared_prefix_tokens": 2000},
}

# RECORDED EXAMPLE, illustrative and not a measurement: the usage object of the
# first support request as it could look once its 6,000-token prefix is served
# from the cache. `cache_creation` splits the writes by lifetime (5 minutes, 1 hour).
CACHED_EXAMPLE = {
    "input_tokens": 184,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 6000,
    "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
    "output_tokens": 140,
    "output_tokens_details": {"thinking_tokens": 36},
    "service_tier": "standard",
}


def usd(amount: float, places: int = 2) -> str:
    """Format dollars for printing, e.g. $1,234.50."""
    return f"${amount:,.{places}f}"


def tokens(usage: dict, meter: str) -> int:
    """One count from a usage object. A missing or null meter counts as zero
    (a local model reports no cache meters and no thinking detail)."""
    return usage.get(meter) or 0


def rates_for(model: str):
    """List prices for a model. A local or scripted model has no price, so it is
    priced AS IF it were the configured Claude model (a notional figure)."""
    fallback = pricing.MODELS.get(claude_model(), pricing.MODELS["claude-opus-5-5"])
    return pricing.MODELS.get(model, fallback)


def price(record: dict) -> dict:
    """Dollars for one logged request, one entry per METER.

    The usage object does not hold one number, it holds four, each billed at its
    own rate (the rates come from lab/pricing.py; check them before quoting):
      input_tokens                 prompt tokens NOT touched by caching (the remainder)
      cache_creation_input_tokens  prompt tokens stored in the cache: 1.25x input
                                   (2x for the 1-hour lifetime; this log has none)
      cache_read_input_tokens      prompt tokens served from the cache: 2.5% to 10%
                                   of the input price, depending on the model
      output_tokens                everything the model wrote, THINKING INCLUDED
    The whole prompt is the SUM of the first three. A request that went through
    the Message Batches API (service_tier "batch") pays half on every meter."""
    rate = rates_for(record["model"])
    usage = record["usage"]
    discount = pricing.BATCH_DISCOUNT if usage.get("service_tier") == "batch" else 1.0
    scale = discount / 1_000_000              # prices are per million tokens
    return {
        "input": tokens(usage, "input_tokens") * rate.input * scale,
        "cache_write": tokens(usage, "cache_creation_input_tokens")
                       * rate.input * pricing.CACHE_WRITE_5M * scale,
        "cache_read": tokens(usage, "cache_read_input_tokens") * rate.cache_read * scale,
        "output": tokens(usage, "output_tokens") * rate.output * scale,
    }


def prompt_tokens(record: dict) -> int:
    """The size of the whole prompt: the three input-side meters added together."""
    usage = record["usage"]
    return (tokens(usage, "input_tokens") + tokens(usage, "cache_creation_input_tokens")
            + tokens(usage, "cache_read_input_tokens"))


def parts(record: dict) -> dict:
    """The same dollars cut into three pieces that do not overlap: prompt, thinking
    and visible answer. Thinking is not a fifth meter. It is a slice of output,
    reported (where the response carries it) in usage.output_tokens_details."""
    cost = price(record)
    usage = record["usage"]
    thinking_tokens = tokens(usage.get("output_tokens_details") or {}, "thinking_tokens")
    thinking_share = thinking_tokens / max(1, tokens(usage, "output_tokens"))
    return {
        "prompt": cost["input"] + cost["cache_write"] + cost["cache_read"],
        "thinking": cost["output"] * thinking_share,
        "visible": cost["output"] * (1 - thinking_share),
    }


def profile(records: list[dict]) -> dict:
    """Roll one route's requests up into the numbers a diagnosis needs."""
    meters = {"input": 0.0, "cache_write": 0.0, "cache_read": 0.0, "output": 0.0}
    thinking = 0.0
    truncated = 0               # replies cut off by max_tokens ...
    truncated_usd = 0.0         # ... and what was paid for them
    batched = 0                 # requests that already went through a batch
    tasks: dict[str, list[dict]] = {}       # task id -> its requests, oldest first
    for record in records:
        cost = price(record)
        for meter in meters:
            meters[meter] += cost[meter]
        thinking += parts(record)["thinking"]
        if record["stop_reason"] == "max_tokens":
            truncated += 1
            truncated_usd += sum(cost.values())
        if record["usage"].get("service_tier") == "batch":
            batched += 1
        tasks.setdefault(record["task_id"], []).append(record)
    total = sum(meters.values())

    # COST PER COMPLETED TASK is the number to optimise, not cost per request or
    # per token. A task counts as completed when one of its requests ended
    # normally ("end_turn"). Failed attempts are in the dollars but not in the
    # count, so waste shows up as a higher figure.
    completed = 0
    for rows in tasks.values():
        if any(row["stop_reason"] == "end_turn" for row in rows):
            completed += 1

    # For tasks made of three or more requests (an agent loop), compare the
    # average prompt of their first request with that of their last one. A loop
    # that re-sends its whole history shows a last prompt many times the first.
    loops = [rows for rows in tasks.values() if len(rows) >= 3]
    first_prompt = sum(prompt_tokens(rows[0]) for rows in loops) // max(1, len(loops))
    last_prompt = sum(prompt_tokens(rows[-1]) for rows in loops) // max(1, len(loops))

    return {
        "requests": len(records), "meters": meters, "total": total, "thinking": thinking,
        "truncated": truncated, "truncated_usd": truncated_usd, "batched": batched,
        "prompt_tokens": sum(prompt_tokens(record) for record in records),
        "per_task": total / max(1, completed),
        "first_prompt": first_prompt, "last_prompt": last_prompt,
    }


def diagnose(p: dict, facts: dict) -> list[dict]:
    """Match a route profile against five driver SIGNATURES. Each finding names
    the signature it matched, the driver in words, the fix that answers it, and
    when that fix does not apply. The thresholds are rules of thumb for this
    lesson, not official numbers."""
    found = []
    output_usd = p["meters"]["output"]

    # 1. The same large prefix is billed again on every call. prefix_share is the
    #    part of ALL prompt tokens on the route that is that repeated prefix
    #    (prefix size x number of calls, divided by the total prompt tokens).
    prefix_share = facts["shared_prefix_tokens"] * p["requests"] / max(1, p["prompt_tokens"])
    if p["meters"]["cache_read"] == 0 and prefix_share >= 0.5:
        found.append({
            "signature": "shared_prefix",
            "driver": f"the same {facts['shared_prefix_tokens']:,}-token prefix is billed at the full input "
                      f"rate on every call ({prefix_share:.0%} of all prompt tokens); cache reads are zero",
            "fix": "prompt caching, one breakpoint at the end of the static prefix (lesson 1.7)",
            "not_when": "calls come further apart than the cache lifetime, or something in the prefix "
                        "changes per request, or it is below the model's minimum cacheable length"})

    # 2. History and tool results pile up across a loop.
    if p["first_prompt"] and p["last_prompt"] >= 3 * p["first_prompt"]:
        found.append({
            "signature": "growing_loop",
            "driver": f"inside one task the prompt grows from about {p['first_prompt']:,} to "
                      f"{p['last_prompt']:,} tokens: every turn re-sends the whole history",
            "fix": "cache the growing history (lesson 1.7); keep tool results lean; move bulky "
                   "steps into a subagent or compact the history (lessons 3.2 and 3.3)",
            "not_when": "loops are short. Rewriting old history also breaks the cache from that point"})

    # 3. Attempts that were cut off, paid for and thrown away.
    if p["truncated"] >= 0.05 * p["requests"]:
        found.append({
            "signature": "cut_off",
            "driver": f"{p['truncated']} of {p['requests']} requests hit max_tokens, were paid for "
                      f"({usd(p['truncated_usd'])}) and thrown away",
            "fix": "treat max_tokens as a backstop set well above a normal answer, ask for the output "
                   "shape you want in the prompt, and never retry at the same cap",
            "not_when": "the job truly needs more than the model can write in one reply: then split "
                        "the job, a higher cap will not help"})

    # 4. Output (visible text plus thinking) dominates.
    if p["total"] > 0 and output_usd >= 0.6 * p["total"]:
        found.append({
            "signature": "output_heavy",
            "driver": f"output is {output_usd / p['total']:.0%} of the spend and thinking is "
                      f"{p['thinking'] / output_usd:.0%} of that output",
            "fix": "specify the output shape for the visible part; lower effort for the thinking "
                   "(lesson 1.3)",
            "not_when": "you have no evaluation: lower effort is a trade-off, it can cost quality"})

    # 5. Work nobody waits for, paid at the standard rate.
    if not facts["user_waiting"] and p["batched"] == 0:
        found.append({
            "signature": "nobody_waiting",
            "driver": f"nobody waits for these answers, yet all {p['requests']} requests paid the "
                      "standard rate",
            "fix": "send the job through the Message Batches API (50% off every token)",
            "not_when": "a person is waiting, or a step needs your code to run a tool and continue "
                        "(each batch request is one single-shot call)"})
    return found


# ---- ceilings: what each lever could save AT MOST, with the arithmetic ----------
# One estimator per signature. Each takes a route's requests and its route facts
# and returns a lever with its CLAIMS: which dollars it would remove, keyed by
# (request number, part), where part is "prompt", "thinking" or "visible".
# Keeping the claims, not only their total, lets step 4 see when two levers count
# the same dollars.

def lever_cache_prefix(records: list[dict], facts: dict) -> dict:
    """Caching a shared prefix. The log has no cache meters to read yet, so the
    hit rate is ESTIMATED from timestamps: walk the requests in time order (the
    log is written in that order) and count a HIT when the previous request came
    within the cache lifetime (each read renews the entry). The lifetime runs
    from the START of a request, so the gaps are start-to-start, as logged here.
    Every other request is a miss and pays the write premium. This beats
    comparing the average gap with the lifetime, which hides bursts and quiet
    spells."""
    prefix = facts["shared_prefix_tokens"]
    rate = rates_for(records[0]["model"])
    saved_per_hit = prefix * (rate.input - rate.cache_read) / 1_000_000
    extra_per_miss = prefix * rate.input * WRITE_PREMIUM / 1_000_000
    claims = {}
    hits = 0
    previous = None
    for record in records:
        when = datetime.fromisoformat(record["ts"])
        if previous is not None and (when - previous).total_seconds() <= CACHE_TTL_SECONDS:
            hits += 1
            claims[(record["n"], "prompt")] = saved_per_hit
        else:
            claims[(record["n"], "prompt")] = -extra_per_miss      # a write costs MORE than no cache
        previous = when
    misses = len(records) - hits
    return {"lever": "cache the shared prefix", "kind": "free win", "claims": claims, "arithmetic":
            f"{hits} of {len(records)} calls arrive within {CACHE_TTL_SECONDS // 60} minutes of the "
            f"previous one (estimated hit rate {hits / len(records):.0%}). Each hit saves {prefix:,} "
            f"tokens x ({usd(rate.input)} - {usd(rate.cache_read)}) per MTok = {usd(saved_per_hit, 4)}; "
            f"each miss ({misses} in all) pays {WRITE_PREMIUM:.0%} extra to write = "
            f"{usd(extra_per_miss, 4)}."}


def lever_cache_loop(records: list[dict], facts: dict) -> dict:
    """Caching a growing history: the first turn of a task WRITES its whole
    prompt; every later turn READS what the previous turn sent and WRITES only
    the new tail. The turns of a task in this log come seconds apart, well
    inside the cache lifetime, so every later turn is counted as a hit."""
    rate = rates_for(records[0]["model"])
    claims = {}
    last_prompt = {}                        # task id -> prompt size of its previous turn
    for record in records:                  # time order, so turns of a task come in sequence
        now = prompt_tokens(record)
        before = last_prompt.get(record["task_id"], 0)
        saved_on_reads = before * (rate.input - rate.cache_read) / 1_000_000
        extra_on_writes = (now - before) * rate.input * WRITE_PREMIUM / 1_000_000
        claims[(record["n"], "prompt")] = saved_on_reads - extra_on_writes
        last_prompt[record["task_id"]] = now
    return {"lever": "cache the growing history", "kind": "free win", "claims": claims, "arithmetic":
            f"each turn re-reads the previous turn's prompt at {usd(rate.cache_read)} instead of "
            f"{usd(rate.input)} per MTok and pays {WRITE_PREMIUM:.0%} extra once, on the new tokens only."}


def lever_batch(records: list[dict], facts: dict) -> dict:
    """Batch: half of every dollar on the route (prompt, thinking and visible)."""
    claims = {}
    for record in records:
        for part, dollars in parts(record).items():
            claims[(record["n"], part)] = dollars * (1 - pricing.BATCH_DISCOUNT)
    return {"lever": "batch the job", "kind": "free win", "claims": claims, "arithmetic":
            "half of everything this route spends, because no request here has a person waiting."}


def lever_truncation(records: list[dict], facts: dict) -> dict:
    """Cut-off attempts: every dollar of a request that ended with max_tokens."""
    claims = {}
    cut_off = 0
    for record in records:
        if record["stop_reason"] == "max_tokens":
            cut_off += 1
            for part, dollars in parts(record).items():
                claims[(record["n"], part)] = dollars
    return {"lever": "no more cut-off attempts", "kind": "free win", "claims": claims, "arithmetic":
            f"the full cost of the {cut_off} requests that ended with stop_reason max_tokens."}


def lever_effort(records: list[dict], facts: dict) -> dict:
    """Effort: the thinking dollars of every request on the route."""
    claims = {}
    for record in records:
        claims[(record["n"], "thinking")] = parts(record)["thinking"]
    return {"lever": "lower effort (less thinking)", "kind": "trade-off", "claims": claims, "arithmetic":
            "ALL thinking spend on the route. That is the money effort acts on, an upper bound and "
            "not a promise: only an effort sweep against an evaluation says how much can go."}


# Which estimator sizes the fix for which signature.
ESTIMATORS = {
    "shared_prefix": lever_cache_prefix,
    "growing_loop": lever_cache_loop,
    "cut_off": lever_truncation,
    "output_heavy": lever_effort,
    "nobody_waiting": lever_batch,
}


# ---- after caching: give every miss a cause ------------------------------------
# A cache entry is readable only once the first response has started (prompt
# caching page), so a request sent a moment after a write misses as well. 3 seconds
# is a rule of thumb for this synthetic log: measure your own time to first token.
FIRST_RESPONSE_SECONDS = 3

# For each cause: what the API's cache diagnostics should report, worked out from
# its documentation, when the request names the previous one; and the fix.
MISS_CAUSES = {
    "first write of a prefix": ("null (first turn)", "nothing to fix, it is the price of caching"),
    "gap longer than lifetime": ("null, reads zero", "the 1-hour lifetime, only if the extra reads "
                                 "pay for the 2x write (lesson 1.7); otherwise accept it"),
    "prefix text changed": ("system_changed", "move per-request text (here the customer's name) out "
                            "of the system prompt into the user message"),
    "concurrent cold start": ("null, reads zero", "send one request, wait for its response to "
                              "start, then send the rest of the burst"),
    "model changed": ("model_changed", "keep one model per cached prefix; a fallback model "
                      "starts with a cold cache (lesson 14.2)"),
    "other workspace": ("previous_message_not_found", "serve the route from one workspace, unless "
                        "the split is required"),
    "below minimum": ("null, both meters zero", "grow the prefix past the model minimum only if "
                      "the reads would pay for it"),
}


def cache_key(record: dict) -> tuple:
    """What has to match for a hit: the API keeps a separate cache per workspace
    and per model, and the prefix must be identical (the application logs a hash
    of its cacheable prefix for this)."""
    return record["workspace"], record["model"], record["prefix_hash"]


def miss_causes(records: list[dict]) -> list[tuple[dict, str | None]]:
    """Pair each request with the cause of its miss (None for a hit), using only
    what the log holds. Requests must be in time order. The question behind each
    miss: what would have had to be different for this request to be a hit?"""
    last = {}            # cache key -> (time of its latest request, that request wrote)
    hashes: dict[str, list[str]] = {}       # route -> the prefix hash of each request
    for record in records:
        hashes.setdefault(record["route"], []).append(record["prefix_hash"])
    paired = []
    for record in records:
        usage, when, key = record["usage"], datetime.fromisoformat(record["ts"]), cache_key(record)
        wrote = tokens(usage, "cache_creation_input_tokens") > 0
        # Every cache that has seen this prefix -> seconds since it last did.
        ages = {other: (when - then).total_seconds() for other, (then, _) in last.items()
                if other[2] == key[2]}
        warm = [other for other in ages if ages[other] <= CACHE_TTL_SECONDS]
        sent_once = hashes[record["route"]].count(key[2]) == 1 and len(hashes[record["route"]]) > 1
        if tokens(usage, "cache_read_input_tokens"):
            cause = None                                     # a hit
        elif not wrote:
            cause = "below minimum"     # both meters zero: the prompt was not cached at all
        elif key in warm:               # this cache saw the prefix recently, and still missed
            burst = last[key][1] and ages[key] < FIRST_RESPONSE_SECONDS
            cause = "concurrent cold start" if burst else "unexplained"
        elif any(other[1] == key[1] for other in warm):
            cause = "other workspace"   # a live entry for this model, in another workspace
        elif warm:
            cause = "model changed"     # a live entry, but only for another model
        elif ages:
            cause = "gap longer than lifetime"      # seen before, but too long ago everywhere
        elif sent_once:
            cause = "prefix text changed"           # a prefix the route sends only once
        else:
            cause = "first write of a prefix"
        last[key] = (when, wrote)
        paired.append((record, cause))
    return paired


def replay(records: list[dict], fix: str | None = None) -> tuple[int, float]:
    """Run one route's requests through a small cache model, with one miss cause
    fixed (None = as it ran). Returns the hits and the dollars paid for the prefix,
    priced at the logged model (at the route's main model when the fix is to keep
    one model). Counting a cause's misses as
    future hits is only a guess: some would miss for another reason, and the added
    traffic keeps the shared entry alive for others. The replay counts both."""
    an_hour = fix == "gap longer than lifetime"
    lifetime, write_rate = (3600, pricing.CACHE_WRITE_1H) if an_hour else (CACHE_TTL_SECONDS,
                                                                           pricing.CACHE_WRITE_5M)
    wait = 0 if fix == "concurrent cold start" else FIRST_RESPONSE_SECONDS
    ignored = {"other workspace": 0, "model changed": 1, "prefix text changed": 2}.get(fix)
    models = [record["model"] for record in records]
    main_model = max(sorted(set(models)), key=models.count)
    entries = {}                            # cache key -> [readable from, latest use]
    hits, dollars = 0, 0.0
    for record in records:
        usage = record["usage"]
        rate = rates_for(main_model if fix == "model changed" else record["model"])
        prefix = tokens(usage, "cache_creation_input_tokens") + tokens(usage, "cache_read_input_tokens")
        key = tuple(part for spot, part in enumerate(cache_key(record)) if spot != ignored)
        now = datetime.fromisoformat(record["ts"]).timestamp()
        entry = entries.get(key)
        if entry and entry[0] <= now <= entry[1] + lifetime:
            hits += 1
            dollars += prefix * rate.cache_read / 1_000_000
            entry[1] = now
        else:
            ready = entry[0] if entry and entry[0] > now else now + wait
            entries[key] = [ready, now]
            dollars += prefix * rate.input * write_rate / 1_000_000
    return hits, dollars


# ---- batch processing: a simulator with the real shapes ------------------------
ERRORED_ID = "tag-0003"       # the simulator fails this request ...
EXPIRED_ID = "tag-0005"       # ... and lets this one run out of time


def simulated_results(requests: list[dict], answer) -> list[dict]:
    """Play the part of the Message Batches API for a finished batch. Entries have
    the documented shape {"custom_id", "result": {"type": ...}}. Two requests fail
    on purpose, and the list is shuffled because real results come in ANY order."""
    results = []
    for request in requests:
        if request["custom_id"] == ERRORED_ID:
            # "errored": no message was created. The error object has the same
            # shape as any API error.
            result = {"type": "errored", "error": {"type": "error", "error": {
                "type": "invalid_request_error", "message": "simulated: this request was not valid"}}}
        elif request["custom_id"] == EXPIRED_ID:
            # "expired": the batch reached its 24-hour limit before this one ran.
            result = {"type": "expired"}
        else:
            result = {"type": "succeeded", "message": answer(request)}
        results.append({"custom_id": request["custom_id"], "result": result})
    random.Random(6).shuffle(results)        # a fixed seed: the same shuffle on every run
    return results


def real_batch_results(requests: list[dict]):
    """The three calls of a real batch: create, poll, read results. Claude only."""
    client = claude_client()
    batch = client.messages.batches.create(requests=requests)
    show.value("batch id", batch.id)
    # processing_status starts as "in_progress" and becomes "ended" when every
    # request has a result. Most batches end within an hour; this lesson gives up
    # waiting after 90 seconds (the batch itself carries on).
    deadline = time.monotonic() + 90
    while batch.processing_status != "ended" and time.monotonic() < deadline:
        show.value("processing_status", batch.processing_status)
        time.sleep(5)
        batch = client.messages.batches.retrieve(batch.id)
    show.value("processing_status", batch.processing_status)
    if batch.processing_status != "ended":
        show.note(f"Still running. Collect it later with client.messages.batches.results('{batch.id}').")
        return None
    return [entry.to_dict() for entry in client.messages.batches.results(batch.id)]


def main() -> None:
    show.title("Lesson 1.6: Reading usage data - driver, fix, ceiling")
    records = []
    for line in LOG_FILE.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    routes: dict[str, list[dict]] = {}
    for number, record in enumerate(records):
        record["n"] = number                 # a stable id, used for the claims in step 4
        routes.setdefault(record["route"], []).append(record)

    # ------------------------------------------------------------------ 1 --
    show.step("1. One logged request, priced meter by meter")
    # INSTRUMENT EVERY CALL. An application should write one line like this per
    # request from its first day: when, which route, which model, which task, the
    # `usage` object exactly as returned, and the stop reason. Without the route
    # and the task id you can only see a total, never where it comes from.
    sample = routes["support_chat"][0]
    show.data({key: value for key, value in sample.items() if key != "n"}, "one line of the log")
    # Price it twice: as logged (nothing cached), and with the recorded example
    # in which the same prompt is mostly a cache read. Same request, same answer,
    # a different split across the meters, and so a different price.
    cached = {"model": sample["model"], "usage": CACHED_EXAMPLE}
    rate = rates_for(sample["model"])
    cost, cached_cost = price(sample), price(cached)
    rows = []
    for label, meter, field, per_mtok in [
            ("input (uncached)", "input", "input_tokens", rate.input),
            ("cache write", "cache_write", "cache_creation_input_tokens",
             rate.input * pricing.CACHE_WRITE_5M),
            ("cache read", "cache_read", "cache_read_input_tokens", rate.cache_read),
            ("output (incl. thinking)", "output", "output_tokens", rate.output)]:
        rows.append([label, usd(per_mtok), sample["usage"][field], usd(cost[meter], 4),
                     CACHED_EXAMPLE[field], usd(cached_cost[meter], 4)])
    rows.append(["whole request", "", prompt_tokens(sample) + sample["usage"]["output_tokens"],
                 usd(sum(cost.values()), 4),
                 prompt_tokens(cached) + CACHED_EXAMPLE["output_tokens"], usd(sum(cached_cost.values()), 4)])
    show.table(rows, ["meter", "$ per MTok", "tokens", "dollars", "if cached", "dollars"])
    show.note(f"Prices: lab/pricing.py, a snapshot from {pricing.PRICE_SNAPSHOT}. The 'if cached' "
              "columns are a recorded example, illustrative and not a measurement.")
    show.note("Output costs five times input per token, yet this request is nearly all input. "
              f"On this model a token on the cache-read meter costs {rate.cache_read / rate.input:.0%} "
              "of the input price.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Profile per route, not blended")
    # A BLENDED bill averages unlike things. An interactive chat and a nightly job
    # are different workloads with different fixes, even on one API key. Group
    # first, then look. (For a whole organisation the Usage and Cost Analytics API
    # reports the same split of meters, and grouping it by service tier shows what
    # already goes through a batch. It is a beta API that needs an organisation-
    # level credential, for example an Admin API key on a Console organisation;
    # check the current docs for yours. This lesson stays with the application's
    # own log.)
    # Two lenses this lesson leaves to others: lesson 10.2 asks which RATE LIMIT
    # (requests, input or output tokens per minute) a route will hit first, and
    # lesson 11.3 turns these per-route dollars into a metric watched every day.
    blended = profile(records)
    show.say(f"Blended: {len(records)} requests, {usd(blended['total'])}, "
             f"{blended['meters']['input'] / blended['total']:.0%} input and "
             f"{blended['meters']['output'] / blended['total']:.0%} output. Nothing stands out. "
             "Now by route:")
    profiles = {name: profile(rows) for name, rows in routes.items()}
    biggest_first = sorted(profiles, key=lambda name: -profiles[name]["total"])   # route names by spend
    table = []
    for name in biggest_first:
        p = profiles[name]
        table.append([name, p["requests"], usd(p["total"]), f"{p['total'] / blended['total']:.0%}",
                      f"{p['meters']['input'] / p['total']:.0%}", f"{p['meters']['output'] / p['total']:.0%}",
                      f"{p['thinking'] / p['total']:.0%}", p["truncated"], usd(p["per_task"], 4)])
    show.table(table, ["route", "calls", "spend", "of bill", "input", "output",
                       "thinking", "cut off", "$ / task"])
    show.note("'thinking' is part of 'output'. 'cut off' counts replies that ended with stop_reason "
              "max_tokens. '$ / task' is dollars per COMPLETED task.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Name the driver, then the fix that matches it")
    # Each fix answers exactly ONE driver. Caching does nothing for a route whose
    # money goes to output; batching is wrong for a route with a person waiting.
    # So the driver is named first, from the profile plus the route facts.
    findings = {}
    for name in biggest_first:
        findings[name] = diagnose(profiles[name], ROUTE_FACTS[name])
        print(f"\n  {name}")
        if not findings[name]:
            # "Nothing here is worth changing" is a valid result of a diagnosis.
            show.note("No strong signature: nothing worth changing on this route.")
        for finding in findings[name]:
            show.note(f"DRIVER: {finding['driver']}.")
            show.note(f"FIX: {finding['fix']}.")
            show.note(f"DOES NOT APPLY WHEN: {finding['not_when']}.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Estimate a ceiling per lever, then rank")
    # A CEILING is the most a lever could save, computed from the log before any
    # code changes. It is a planning number, an estimate and never a measurement:
    # after the change you measure again and that number replaces it. With only
    # your own logs to go on, the share of the bill is the claim to quote; the
    # dollars here are one synthetic day.
    # One lever per finding of step 3, sized by the estimator for its signature.
    levers = []
    for name in biggest_first:
        for finding in findings[name]:
            estimate = ESTIMATORS[finding["signature"]]
            lever = estimate(routes[name], ROUTE_FACTS[name])
            lever["route"] = name
            lever["ceiling"] = sum(lever["claims"].values())
            levers.append(lever)
    levers.sort(key=lambda lever: -lever["ceiling"])         # largest ceiling first
    # OVERLAP. Two levers can claim the same dollars: the thinking inside a cut-off
    # attempt is counted by "no more cut-off attempts" AND by "lower effort". If
    # you add the two ceilings you promise that money twice. So walk the list from
    # the largest ceiling down and let each lever KEEP only the (request, part)
    # cells no lever above it has claimed. The "kept" column can then never add up
    # to more than the bill.
    claimed = set()
    table = []
    for lever in levers:
        kept = 0.0
        for cell, dollars in lever["claims"].items():
            if cell not in claimed:
                kept += dollars
        claimed.update(lever["claims"])
        lever["kept"] = kept
        table.append([lever["lever"], lever["route"], lever["kind"], usd(lever["ceiling"]), usd(kept),
                      f"{kept / blended['total']:.0%}"])
    show.table(table, ["lever", "route", "kind", "ceiling", "kept", "of bill"])
    for lever in levers:
        show.note(f"{lever['lever']}: {lever['arithmetic']}")
        if lever["ceiling"] - lever["kept"] > 0.005:
            show.note(f"OVERLAP: '{lever['lever']}' keeps only {usd(lever['kept'])} of its "
                      f"{usd(lever['ceiling'])}; the rest is already counted by a lever higher "
                      "in the table.")
    show.value("sum of raw ceilings", usd(sum(lever["ceiling"] for lever in levers)))
    show.value("sum of kept", f"{usd(sum(lever['kept'] for lever in levers))} "
                              f"(the bill is {usd(blended['total'])})")
    print()
    show.say("""
        The table is ranked by size, which is NOT the order to apply things. Apply the
        free wins first (caching, trimming wasted input and output, batch): they do
        not change what the model can do. One at a time, measuring after each. Apply a
        trade-off (a budget, lower effort, a smaller model) only against an evaluation.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Batch processing: half price for work that can wait")
    # The MESSAGE BATCHES API takes many ordinary requests at once and answers
    # them later: 50% off input and output, and the discount stacks with caching.
    # Most batches end within an hour; a batch that is not done after 24 hours
    # EXPIRES, so 24 hours is a limit, not a promise. Keep anything a person waits
    # for on the normal API. Limits: 100,000 requests or 256 MB per batch, results
    # kept for 29 days. Each request is single-shot: your code cannot run a tool
    # and continue it in the middle (a loop has to be flattened into one request
    # first). A request may not set stream, speed, fallbacks or max_tokens: 0.
    # Lesson 2.3 walks through the mechanics; here the point is the bill.
    # Lesson 14.1 does the full batch arithmetic: resubmitting failed entries,
    # the deadline a route can wait, and caching stacked on top.
    notes = ["Rear brake lever pulls to the bar; pads look glazed.",
             "Chain skips under load in the two smallest cogs.",
             "Front wheel wobbles after hitting a pothole.",
             "Customer wants a bell and a new saddle fitted.",
             "Front disc squeals when stopping in the rain.",
             "Gears will not shift onto the big chainring."]
    scripted_tags = ["brakes", "drivetrain", "wheels", "other", "brakes", "drivetrain"]
    tag_system = ("You tag bicycle service notes. Reply with exactly one word: "
                  "brakes, drivetrain, wheels or other.")
    # One entry per request: `params` is a normal Messages API request body and
    # `custom_id` is YOUR name for it (1-64 letters, digits, hyphens, underscores).
    # Same model and prompt as the nightly route: only the way of sending changes.
    # The API checks each `params` only while the batch runs, so a mistake shows
    # up as an "errored" result at the end: try the shape with one normal call first.
    requests = []
    offline_tag = {}                    # custom_id -> scripted answer for the offline back end
    for number, note in enumerate(notes, 1):
        custom_id = f"tag-{number:04d}"
        params = claude_request([{"role": "user", "content": note}], system=tag_system,
                                model="claude-sonnet-5-5", max_tokens=1024, effort="low")
        requests.append({"custom_id": custom_id, "params": params})
        offline_tag[custom_id] = scripted_tags[number - 1]
    show.data(requests[0], "requests[0] of client.messages.batches.create(requests=[...])")

    def answer(request: dict) -> dict:
        """The simulator's worker: answer one queued request with the current back
        end, as an ordinary synchronous call. On Claude it sends the queued model;
        a local model does not know that name, so there the configured one answers."""
        params = request["params"]
        reply = chat(params["messages"], system=params["system"], max_tokens=params["max_tokens"],
                     effort=params["output_config"]["effort"],
                     model=params["model"] if current_provider() == "claude" else None,
                     offline=offline_tag[request["custom_id"]])
        return {"model": reply.model, "content": reply.content,
                "stop_reason": reply.stop_reason, "usage": reply.usage}

    results = None
    if current_provider() == "claude" and show.confirm(
            "Submit these 6 requests as a REAL batch (a few cents at most; this lesson waits up to 90 seconds)?"):
        try:
            results = real_batch_results(requests)
        except SetupError:
            raise
        except Exception as error:      # noqa: BLE001 - explain any API failure, never a traceback
            show.note(f"The batch call did not work here ({type(error).__name__}: {str(error)[:120]}).")
    if results is None:
        show.note("SIMULATED batch: no batch endpoint is called. The entries have the documented "
                  "shape; the answers come from the current back end, one request at a time.")
        results = simulated_results(requests, answer)

    # MATCH BY custom_id, NEVER BY POSITION. Results arrive in any order.
    by_id = {entry["custom_id"]: entry["result"] for entry in results}
    live_log: list[dict] = []          # every model call this lesson makes, for step 7
    resubmit = []
    table = []
    for request, note in zip(requests, notes):
        result = by_id.get(request["custom_id"], {"type": "missing"})
        if result["type"] == "succeeded":
            message = result["message"]
            words = " ".join(text_of(message["content"]).replace("*", "").split())    # tidy model text
            outcome = "tag: " + (words or "(no text)")[:22]
            # Only succeeded requests are billed, so only they go into the usage log.
            live_log.append({"task_id": request["custom_id"], "model": message["model"],
                             "usage": message["usage"], "stop_reason": message["stop_reason"]})
        elif result["type"] == "errored" and result["error"]["error"]["type"] == "invalid_request_error":
            outcome = "fix the request, then resend"
        else:                           # expired, canceled, server error, missing: send again
            outcome = "send again in a new batch"
            resubmit.append(request["custom_id"])
        table.append([request["custom_id"], note[:24], result["type"], outcome])
    show.table(table, ["custom_id", "note", "result type", "what to do"])
    show.value("results arrived as", ", ".join(entry["custom_id"] for entry in results))
    show.value("resubmit only", ", ".join(resubmit) or "nothing")
    if results[0]["custom_id"] != requests[0]["custom_id"]:
        show.note(f"Matched by position, note 1 would have received the result meant for "
                  f"{results[0]['custom_id']}.")
    show.note("Errored, expired and canceled requests are not billed. Resubmit only what failed.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Three token budgets that are not the same thing")
    question = [{"role": "user", "content": "How do I bed in new disc brake pads?"}]
    role = "You are the service desk assistant of a bicycle workshop."
    # A. max_tokens is a HARD CAP the model cannot see. It does not make the answer
    #    shorter; it cuts the answer off. You pay for the fragment and cannot use it.
    #    On Claude the cap covers thinking PLUS visible text, so a tight cap can
    #    end the reply before any visible text at all.
    capped = chat(question, system=role, max_tokens=40, offline=(
        "Bedding in new disc brake pads transfers an even layer of pad material onto the rotor, "
        "which is what gives the brake its full power. Start by finding a quiet, flat stretch of "
        "road where you can safely ride at a moderate speed and then brake firmly without stopping."))
    live_log.append({"task_id": "budget-A", "model": capped.model,
                     "usage": capped.usage, "stop_reason": capped.stop_reason})
    # B. OUTPUT SHAPE: the model reads the prompt, so the prompt is where length is
    #    controlled. max_tokens stays high, as a backstop only. Thinking is output
    #    too; its control is effort (lesson 1.3), not the cap. (For early exits, a
    #    stop sequence such as "<CANNOT_ANSWER>" ends the reply the moment the model
    #    writes it, instead of paying for a paragraph of apology.)
    shaped = chat(question, max_tokens=1000,
                  system=role + " Answer in exactly three numbered steps of at most ten words "
                                "each. No introduction and no closing remark.",
                  offline="1. Ride at moderate speed on a quiet road.\n"
                          "2. Brake firmly to walking pace, twenty times.\n"
                          "3. Let the brakes cool before riding hard.")
    live_log.append({"task_id": "budget-B", "model": shaped.model,
                     "usage": shaped.usage, "stop_reason": shaped.stop_reason})
    show.table([
        ["A. max_tokens=40", capped.stop_reason, capped.usage.get("output_tokens", 0),
         "no: cut off" if capped.stop_reason == "max_tokens" else "yes: it fitted this time"],
        ["B. shape in prompt, cap 1000", shaped.stop_reason, shaped.usage.get("output_tokens", 0),
         "yes" if shaped.stop_reason == "end_turn" else "check the stop reason"],
    ], ["control", "stop_reason", "output_tokens", "usable?"])
    show.reply(capped, "reply A")
    show.reply(shaped, "reply B")

    # C. A TASK BUDGET is the third kind: an ADVISORY ceiling for a whole agent
    #    loop (thinking, tool calls, tool results, output) that the model SEES as a
    #    countdown and paces itself against. It steers; it does not stop anything,
    #    so max_tokens remains the hard limit per request. Beta: it needs the beta
    #    flag below, a total of at least 20,000 (less is rejected) and a model that
    #    supports it (Claude Sonnet 5 does not). A sensible first value is the
    #    spend that 99 of 100 tasks stay under today (the 99th percentile); one
    #    that is far too small can make the model decline, scale the task down or
    #    stop early. Choose the value once, at the start of the task, and do not
    #    change it mid-task: it is a request-level setting that is part of the
    #    rendered prompt, so a changed value misses the prompt cache. (An optional
    #    `remaining` field carries a budget across history that your own code has
    #    compacted.) Local models have no equivalent.
    lookup_tool = {"name": "lookup_service_note", "description": "Fetch one service note by its number.",
                   "input_schema": {"type": "object", "properties": {"number": {"type": "integer"}},
                                    "required": ["number"], "additionalProperties": False}}
    task = [{"role": "user", "content": "Read service notes 1 to 3 and say which bike to repair first."}]
    budget = {"claude": {"betas": ["task-budgets-2026-03-13"],
                         "output_config": {"effort": "medium",
                                           "task_budget": {"type": "tokens", "total": 20000}}}}
    show.data(claude_request(task, tools=[lookup_tool], max_tokens=4000, extra=budget),
              "C. a request with a task budget (the lab sends `betas` through client.beta.messages)")
    # A cost gate: this one call may write up to 4,000 tokens (thinking included)
    # on the configured model, the dearest request in this lesson. So it asks
    # first; unattended runs answer "no" and the lesson simply goes on without it.
    send_c = False
    if current_provider() == "claude":
        model = claude_model()
        worst = "an unknown amount"
        if model in pricing.MODELS:
            dollars = pricing.cost_usd(model, output_tokens=4000,
                                       input_tokens=estimate_tokens(json.dumps([task, lookup_tool])))
            worst = f"up to about ${dollars:.2f}"
        send_c = show.confirm(f"Send request C to {model} (1 request, max_tokens 4000, "
                              f"{worst} at list price) - send it?")
        if not send_c:
            show.note("Request C not sent. The request above is what it would have been.")
    if send_c:
        try:
            first_turn = chat(task, tools=[lookup_tool], max_tokens=4000, extra=budget,
                              offline="unused: this branch only runs on the claude back end")
            live_log.append({"task_id": "budget-C", "model": first_turn.model,
                             "usage": first_turn.usage, "stop_reason": first_turn.stop_reason})
            show.reply(first_turn, "first turn of the budgeted loop")
        except SetupError:
            raise
        except Exception as error:      # noqa: BLE001 - e.g. a model without task budgets
            show.note(f"The API did not accept the task budget here ({type(error).__name__}).")
    show.note("The response never reports the budget that is left. To see what a task used, add up "
              "`usage` over every request of the loop, which is what step 7 does for this lesson.")

    # D. AN INPUT BUDGET GATE: one more budget, on the other side of the request.
    #    A, B and C shape what the model WRITES. Nothing in the API limits what you
    #    SEND except the context window, and every input token is billed on every
    #    call that carries it. So a route that accepts input of unbounded size (a
    #    pasted log, an uploaded document, a tool that can return thousands of
    #    rows) gets a gate in front of the call: count the request first and, when
    #    it is over the route's input budget, truncate it, summarise it or handle
    #    the payload another way, instead of paying for all of it. On Claude the
    #    count_tokens endpoint gives the count without running the model (lesson
    #    1.1, step 7). Lesson 1.1, step 6 builds the same gate against the context
    #    window; here the limit is a COST budget you choose per route, usually far
    #    below the window. The rough estimate (about 4 characters per token)
    #    stands in for the exact count.
    input_budget = 1_500                 # tokens this route may send per request
    pasted_log = "E-bike controller log: ERROR torque sensor timeout, retrying\n" * 200
    size = estimate_tokens(role) + estimate_tokens(pasted_log)
    show.value("D. input budget", f"{input_budget:,} tokens; a pasted log makes this request "
                                  f"about {size:,}")
    if size > input_budget:
        newest = "\n".join(pasted_log.splitlines()[-20:])      # keep the newest 20 lines only
        trimmed = estimate_tokens(role) + estimate_tokens(newest)
        show.note(f"Over budget, so the gate trims it before sending: newest 20 lines only, "
                  f"about {trimmed:,} tokens. Nothing was sent or billed for the full log.")
    else:
        show.note("Within budget: the gate lets the request through unchanged.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. This lesson's own calls, profiled the same way")
    # The same price() and profile() work on live traffic. A local model reports
    # input and output counts only: no cache meters, no thinking detail, no batch
    # tier, so those read zero. Off the claude back end the dollars are NOTIONAL:
    # tokens from a model without a list price are priced as if the configured
    # Claude model had produced them, to show the method.
    show.data(live_log[-1]["usage"], "usage of the last call, as this back end reported it")
    own = profile(live_log)
    table = []
    for record in live_log:
        table.append([record["task_id"], record["model"], prompt_tokens(record),
                      tokens(record["usage"], "output_tokens"), record["stop_reason"],
                      usd(sum(price(record).values()), 5)])
    show.table(table, ["call", "model", "prompt tokens", "output tokens", "stop_reason", "list price $"])
    if current_provider() != "claude":
        show.note(f"Notional dollars: these tokens are priced as if {claude_model()} had produced them.")
    show.value("total", f"{usd(own['total'], 5)} over {own['requests']} calls, "
                        f"{own['truncated']} cut off ({usd(own['truncated_usd'], 5)} thrown away)")

    # ------------------------------------------------------------------ 8 --
    show.step("8. After caching: read the cache meters and give every miss a cause")
    # Step 4 ESTIMATED a hit rate from timestamps. Once caching is on, the log
    # carries the answer: cache_read_input_tokens above zero is a hit, anything else
    # is a miss. A low hit rate is a symptom, not a diagnosis, so each miss gets a
    # cause and a price: what it paid to write minus what a read would have cost.
    # The log is a later morning of the same product (synthetic, made by the
    # generator), with three fields the application logs itself: workspace,
    # channel and a hash of the cacheable prefix.
    cached_log = [json.loads(line) for line in
                  CACHED_LOG_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    table = []
    for route in sorted({record["route"] for record in cached_log}):
        rows = [record for record in cached_log if record["route"] == route]
        reads = sum(tokens(record["usage"], "cache_read_input_tokens") for record in rows)
        writes = sum(tokens(record["usage"], "cache_creation_input_tokens") for record in rows)
        hits = sum(1 for record in rows if tokens(record["usage"], "cache_read_input_tokens"))
        dollars = sum(sum(price(record).values()) for record in rows)
        table.append([route, len(rows), f"{hits / len(rows):.0%}",
                      f"{reads / writes:.1f} : 1" if writes else "no writes", usd(dollars / len(rows), 4)])
    show.table(table, ["route", "calls", "hit rate", "read : write tokens", "$ / request"])
    # IS THE RATIO GOOD? Against no caching, each written token costs 0.25 of the
    # input price extra and each read token saves the rest of its price. Caching
    # pays as soon as the reads outweigh the writes by premium / saving.
    support = [record for record in cached_log if record["route"] == "support_chat"]
    rate = rates_for("claude-opus-5-5")
    uncached = sum((tokens(record["usage"], "cache_creation_input_tokens")
                    + tokens(record["usage"], "cache_read_input_tokens"))
                   * rates_for(record["model"]).input / 1_000_000 for record in support)
    hits_now, paid_now = replay(support)
    show.note(f"On Opus 5.5 caching pays from {WRITE_PREMIUM / (1 - rate.cache_read / rate.input):.2f} "
              f"read tokens per written token. support_chat is past that: its prefix cost "
              f"{usd(paid_now)} instead of {usd(uncached)} without a cache. Every miss still leaves "
              "money behind.")
    # Dollars lost per miss, against a hit on the same tokens.
    lost: dict[str, list] = {}
    for record, cause in miss_causes(cached_log):
        if cause is None:
            continue
        rate = rates_for(record["model"])
        written = tokens(record["usage"], "cache_creation_input_tokens")
        entry = lost.setdefault(cause, [0, 0.0])
        entry[0] += 1
        entry[1] += written * (rate.input * pricing.CACHE_WRITE_5M - rate.cache_read) / 1_000_000
    ranked = sorted(lost, key=lambda cause: -lost[cause][1])
    unknown = ("-", "the log cannot say: turn on cache diagnostics")
    show.table([[cause, lost[cause][0], usd(lost[cause][1], 3) if lost[cause][1] else "-",
                 MISS_CAUSES.get(cause, unknown)[0]] for cause in ranked],
               ["miss cause", "misses", "$ lost vs a hit", "API diagnostics would say"])
    show.note("The last column is worked out from the documentation, for a request that names the "
              "previous request of its route. Nothing was sent.")
    for cause in ranked:
        show.note(f"{cause}. FIX: {MISS_CAUSES.get(cause, unknown)[1]}.")
    # WHAT WOULD EACH FIX BRING? Replay the log with one cause removed at a time.
    # First check the replay against the log: with nothing changed it has to
    # find the hits the log recorded, or its other rows mean nothing.
    logged = sum(1 for record in support if tokens(record["usage"], "cache_read_input_tokens"))
    show.value("replay check", f"{hits_now} hits in the replay, {logged} in the log")
    table = [["(as it ran)", f"{hits_now / len(support):.0%}", usd(paid_now), "-"]]
    for cause in ranked:
        if cause in MISS_CAUSES and cause not in ("first write of a prefix", "below minimum"):
            hits, paid = replay(support, cause)
            table.append([cause, f"{hits / len(support):.0%}", usd(paid),
                          ("-" if paid > paid_now else "") + usd(abs(paid_now - paid))])
    show.table(table, ["support_chat, cause fixed", "hit rate", "prefix $", "saved"])
    show.note("Simulated on this log, one fix at a time, so do not add the savings up. A fix can "
              "bring fewer hits than its miss count: a request can still miss for another reason. "
              "The row for the gap uses the 1-hour lifetime and its 2x write price; a minus sign "
              "means the fix costs more than it saves.")
    # ON CLAUDE: send `"diagnostics": {"previous_message_id": <id of the previous
    # response>}` on EVERY request (null on the first turn) and the response's
    # `diagnostics` names the FIRST divergence: model_changed, system_changed,
    # tools_changed or messages_changed. previous_message_not_found and unavailable
    # mean that no comparison was made. It compares the two requests, not the cache,
    # so an expiry, a burst or a short prefix shows as null with zero reads: those
    # causes still come from timestamps and meters, as above. The documentation's
    # Python examples send it through client.beta.messages. The token count is an
    # estimate of what came after the change. Tools come before the system prompt,
    # so here it is less than the whole 6,000-token prefix.
    show.data({"diagnostics": {"previous_message_id": "msg_01_previous"}}, "request field (shown, not sent)")
    show.data({"cache_miss_reason": {"type": "system_changed", "cache_missed_input_tokens": 4500}},
              "response `diagnostics` for a mobile request (RECORDED EXAMPLE, illustrative)")
    show.note("Watching the hit rate hour by hour, and catching a silent cache break after a "
              "deploy, is lesson 11.3. Which edits keep a cached prefix alive is lesson 9.6.")

    show.takeaways([
        "The usage object already says where the money goes: price each meter (uncached input, "
        "cache write, cache read, output with thinking inside) and group by route.",
        "Name the driver before choosing the fix. Each fix answers one driver and has a case "
        "where it does not apply.",
        "State a saving as a ceiling with its arithmetic, remove the overlap between levers, "
        "then measure after the change. An estimate is not a measurement.",
        "Batch is half price for work nobody waits for: single-shot requests, results in any "
        "order, matched by custom_id, up to a day.",
        "max_tokens cuts off, a task budget advises, the prompt and effort decide how much is "
        "written. Free wins first; trade-offs only against an evaluation.",
        "With caching on, a low hit rate is a symptom: give each miss a cause (lifetime, changed "
        "prefix, burst, model, workspace, minimum length) and fix the most expensive one first.",
    ])

    # TRY THIS
    # --------
    # 1. In data/06_make_usage_log.py set SUPPORT_MEAN_GAP_SECONDS = 900, rebuild
    #    the log and run again: with calls 15 minutes apart the estimated hit rate
    #    collapses and the caching ceiling for support_chat shrinks to almost
    #    nothing (most calls now pay the write premium and are never read).
    #    Then price the 1-hour lifetime: set CACHE_TTL_SECONDS = 3600 and
    #    WRITE_PREMIUM = pricing.CACHE_WRITE_1H - 1 at the top of this file.
    #    (Afterwards run the generator once more with 240 to restore the log.)
    # 2. Set ROUTE_FACTS["nightly_tagging"]["user_waiting"] = True. The batch
    #    finding disappears from step 3: the same numbers, a different diagnosis.
    # 3. In step 6 raise the cap of call A from 40 to 400 and compare its
    #    output_tokens with call B: only the prompt made the answer shorter.
    # 4. Change EXPIRED_ID to "tag-0001" and check that the right custom_id, not
    #    the first result, ends up in "resubmit only".
    # 5. In data/06_make_usage_log.py set MOBILE_SHARE = 0.0, rebuild and run
    #    again: "prefix text changed" leaves the step 8 tables and the hit rate
    #    rises to what the replay promised. The 1-hour lifetime, which lost money
    #    before, now saves some: the order of the fixes matters. Then set
    #    FIRST_RESPONSE_SECONDS = 0 in this file: the bursts are now "unexplained",
    #    and the replay check no longer matches the log.


if __name__ == "__main__":
    run_lesson(main)
