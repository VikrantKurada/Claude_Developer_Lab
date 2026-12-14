"""
Lesson 13.6: A/B tests for prompts and models - sticky assignment, guardrail metrics and when to stop

WHAT YOU WILL LEARN
-------------------
* How to split live traffic between two versions fairly: which unit to
  assign (request, conversation, customer), how a salted hash keeps the
  assignment sticky, and how to check that you got the split you asked for.
* How many conversations a test needs for the smallest effect worth having,
  and what to do when the answer is "more than you can run".
* Why looking every day and stopping when the result looks good is wrong,
  shown by simulation, and the two honest alternatives: a fixed stopping
  rule, or a sequential test with stricter early boundaries.
* How one primary metric and a few guardrail metrics (cost, latency,
  refusals, hand-overs) become a decision, with a result that wins overall
  and loses in one segment, an effect that fades, and a traffic-mix "win".

WHY IT MATTERS
--------------
An offline suite (lessons 7.3 and 7.4) says whether a new prompt or model
answers your test cases better. It cannot say whether customers get more
done with it: that depends on real questions, real patience and real
follow-up messages. An experiment on live traffic can, if it is built with
care. Three shortcuts each give a confident, wrong answer: a coin flip per
request mixes both versions into one conversation, stopping on the first
good-looking day "finds" a difference that is not there one time in four, and
reading only the overall number ships a change that hurts one customer group.

HOW TO RUN
----------
    python run.py 13.6                    steps 1-8, 10, 11 use simulated traffic; step 9 asks your local model
    python run.py 13.6 --offline          everything scripted, the same output every run
    python run.py 13.6 --provider claude  step 9 makes one small Claude call

WORDS USED
----------
arm                one of the versions being compared. A = control (today's), B = candidate.
unit               the thing that is assigned to an arm: a request, a conversation or a customer.
sticky             the same unit always gets the same arm, on every server, after every restart.
salt               a string mixed into the hash so that each experiment splits traffic differently.
primary metric     the ONE number that decides the test. Here: share of conversations resolved.
guardrail metric   a number that must not get worse by more than an agreed margin (cost, latency).
smallest effect    the smallest improvement worth shipping; the test is sized to detect it.
alpha / power      the accepted rate of false wins (5%) / the chance to find a real effect (80%).
peeking            testing again and again while data arrives and stopping on the first "win".
fixed horizon      decide the length before the start and test the primary metric once, at the end.
sequential test    a plan with several looks, each with its own (stricter) boundary.
SRM                sample ratio mismatch: the arms did not get the shares that were planned.
A/A test           both arms get the SAME version; any "difference" is noise or a broken pipeline.
novelty effect     an effect that is large while the change is new and then fades.
mix effect         a difference caused by WHO was in each arm, not by the version.
segment            a part of the traffic declared before the test, e.g. warranty questions.
holdback           a small share kept on the old version after launch, to measure the long run.
"""

import hashlib
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, claude_request, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (product facts in this lesson were read on these pages)
#   https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
#   https://platform.claude.com/docs/en/api/messages/create            (metadata.user_id, usage, stop_reason)
#   https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
#   https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
#   https://platform.claude.com/docs/en/build-with-claude/prompt-caching
#   https://platform.claude.com/docs/en/build-with-claude/cache-diagnostics
#   https://platform.claude.com/docs/en/api/rate-limits
#   https://platform.claude.com/docs/en/api/errors                     (request-id header)
#   https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api
# The statistics (two-proportion test, sample size, sample ratio check,
# O'Brien-Fleming boundaries, Bonferroni correction) are general practice.

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_13_6"     # files this lesson writes at run time
PLAN = json.loads((DATA / "06_experiment_plan.json").read_text(encoding="utf-8"))
WORLD = json.loads((DATA / "06_simulated_world.json").read_text(encoding="utf-8"))
ARMS = PLAN["arms"]
assert all(arm["model"] in pricing.MODELS for arm in ARMS.values()), "the plan names a model without a price"
DAYS = PLAN["stopping_rule"]["run_days"]
SEED = 155
NORMAL = statistics.NormalDist()
Z95 = NORMAL.inv_cdf(0.975)                       # 1.96: the two-sided 95% point


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def rates(*values):
    """Shares that are read side by side. Below 1% they get a second decimal:
    one decimal would hide the size of a rare event."""
    return " -> ".join(pct(value, 2 if max(values) < 0.01 else 1) for value in values)


def points(value, digits=1):
    """A difference of two shares, in percentage points: 0.031 -> '+3.1'.
    Adding 0.0 turns a rounded "-0.0" into "+0.0"."""
    return f"{round(100 * value, digits) + 0.0:+.{digits}f}"


# ---- Assignment (step 2) ----------------------------------------------------
BUCKETS = 10_000


def bucket(unit_id, salt):
    """A number from 0 to 9,999 that depends only on the unit and the salt.

    sha256 is used because it gives the same answer on every machine and in
    every process. Python's own hash() of a string is randomised per process
    (unless PYTHONHASHSEED is fixed), so a restart would reshuffle the arms."""
    digest = hashlib.sha256(f"{salt}:{unit_id}".encode("utf-8")).hexdigest()
    return int(digest[:15], 16) % BUCKETS


def assign(unit_id, salt=PLAN["salt"], share_in_b=PLAN["share_in_B"]):
    return "B" if bucket(unit_id, salt) < share_in_b * BUCKETS else "A"


# ---- The statistics, each small enough to check by hand (steps 3 to 8) ------
def sample_size(p_a, p_b, alpha=PLAN["alpha"], power=PLAN["power"]):
    """Units PER ARM so that a two-sided test at `alpha` detects p_a -> p_b with
    probability `power`. Worked number: 61% -> 64% at 5% and 80% needs 4,087."""
    z_alpha, z_power = NORMAL.inv_cdf(1 - alpha / 2), NORMAL.inv_cdf(power)
    middle = (p_a + p_b) / 2
    top = (z_alpha * math.sqrt(2 * middle * (1 - middle))
           + z_power * math.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b)))
    return math.ceil(top ** 2 / (p_b - p_a) ** 2)


def size_to_clear(spread_squared, margin, alpha=PLAN["alpha"], power=PLAN["power"]):
    """Units per arm so that a guardrail's interval fits under `margin` (with
    probability `power`) when the candidate truly changes nothing.
    spread_squared is p(1-p) for a share, or (stdev/mean) squared for a mean."""
    z = NORMAL.inv_cdf(1 - alpha / 2) + NORMAL.inv_cdf(power)
    return math.ceil(z ** 2 * 2 * spread_squared / margin ** 2)


def two_shares(x_a, n_a, x_b, n_b, z=Z95):
    """B minus A for two shares: the difference, its z statistic and p-value
    (two-sided, under "no difference"), and an interval around the difference."""
    p_a, p_b = x_a / n_a, x_b / n_b
    pooled = (x_a + x_b) / (n_a + n_b)
    se_test = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    se = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    stat = (p_b - p_a) / se_test if se_test else 0.0
    return {"a": p_a, "b": p_b, "diff": p_b - p_a, "z": stat,
            "p": math.erfc(abs(stat) / math.sqrt(2)),
            "low": p_b - p_a - z * se, "high": p_b - p_a + z * se}


def compare(rows, key, z=Z95):
    a = [r[key] for r in rows if r["arm"] == "A"]
    b = [r[key] for r in rows if r["arm"] == "B"]
    return two_shares(sum(a), len(a), sum(b), len(b), z)


def split_check(n_a, n_b, share_in_b=PLAN["share_in_B"]):
    """Sample ratio check: p-value of a chi-square test (1 degree of freedom)
    that the counts match the planned split. Below 0.001: something is broken."""
    total = n_a + n_b
    want_a, want_b = total * (1 - share_in_b), total * share_in_b
    chi2 = (n_a - want_a) ** 2 / want_a + (n_b - want_b) ** 2 / want_b
    return math.erfc(math.sqrt(chi2 / 2))


def unit(rule):
    return " points" if rule["kind"] == "share" else "%"


def guardrail(rule, rows):
    """Change in one guardrail metric (higher is always worse here), its 95%
    interval, and a three-way verdict against the margin agreed in the plan:
    cleared (the whole interval is under the margin), breached (the whole
    interval is over it) or unclear (the margin is inside the interval)."""
    digits = 1
    if rule["kind"] == "share":
        r = compare(rows, rule["key"])
        digits = 2 if max(r["a"], r["b"]) < 0.01 else 1     # as in rates()
        change, low, high = r["diff"], r["low"], r["high"]
        shown = rates(r["a"], r["b"])
    else:
        # A mean, compared as a relative change. The interval divides the
        # standard error of the difference by the control mean; the small
        # uncertainty of that mean itself is ignored.
        a = [r[rule["key"]] for r in rows if r["arm"] == "A"]
        b = [r[rule["key"]] for r in rows if r["arm"] == "B"]
        mean_a, mean_b = statistics.mean(a), statistics.mean(b)
        se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b)) / mean_a
        change = mean_b / mean_a - 1
        low, high = change - Z95 * se, change + Z95 * se
        shown = f"${mean_a:.4f} -> ${mean_b:.4f}"
    verdict = "cleared" if high < rule["margin"] else "breached" if low > rule["margin"] else "unclear"
    return {"name": rule["name"], "shown": shown, "verdict": verdict, "if_unclear": rule["if_unclear"],
            "change": points(change, digits) + unit(rule),
            "interval": f"{points(low, digits)} to {points(high, digits)}",
            "limit": points(rule["margin"], digits) + unit(rule)}


def decide(primary, guardrails, segments):
    """The decision rules of the plan, first match wins. Returns the position
    of the matching rule in PLAN["decision_rules"]."""
    if any(g["verdict"] == "breached" for g in guardrails):
        return 0
    if primary["low"] <= 0:
        return 1
    if any(g["verdict"] == "unclear" and g["if_unclear"] == "hold" for g in guardrails):
        return 2
    return 3 if any(s["verdict"] == "worse" for s in segments) else 4


# ---- The simulator (step 1 onwards) -----------------------------------------
# Everything it produces is MADE UP (data/06_simulated_world.json). Each
# conversation carries its own random draws, so the lesson can ask "what would
# THIS conversation have done under the other prompt?". Real traffic never
# answers that; a simulator can, and that is how we know the truth an analysis
# is supposed to find.
def build_world(rng):
    names = list(WORLD["segments"])
    weights = [WORLD["segments"][name]["share"] for name in names]
    conversations = []
    for day in range(1, DAYS + 1):
        for _ in range(WORLD["conversations_per_day"]):
            segment = rng.choices(names, weights)[0]
            extra_turns = rng.expovariate(1 / (WORLD["segments"][segment]["mean_turns"] - 1))
            conversations.append({
                "id": f"conv-{len(conversations) + 1:05d}", "day": day, "segment": segment,
                "customer": f"cust-{rng.randrange(WORLD['customers']):04d}",
                "turns": 1 + min(7, int(extra_turns)),
                "u_resolved": rng.random(), "u_escalated": rng.random(), "u_refusal": rng.random(),
                "z_tokens": rng.gauss(0, 1), "z_latency": rng.gauss(0, 1)})
    return conversations


def p_resolved(conv, share_b, novelty=True):
    """Chance that this conversation is resolved when a share of its replies
    comes from prompt v8 (0 = all v7, 1 = all v8, in between = a mixture)."""
    rates = WORLD["segments"][conv["segment"]]["resolved"]
    p_b = rates["B"]
    fresh = WORLD["novelty"]
    if novelty and conv["segment"] == fresh["segment"]:
        p_b += fresh["extra_in_B_on_day_1"] * math.exp(-(conv["day"] - 1) / fresh["fades_over_days"])
    mixed = WORLD["mixed_conversation_penalty"] if 0 < share_b < 1 else 0.0
    return rates["A"] + share_b * (p_b - rates["A"]) - mixed


def observe(conv, arm, novelty=True):
    """The log row of one conversation that was served entirely by `arm`."""
    refusal = conv["u_refusal"] < WORLD["refusal_rate"][arm]
    resolved = conv["u_resolved"] < p_resolved(conv, 1.0 if arm == "B" else 0.0, novelty) and not refusal
    escalated = not resolved and conv["u_escalated"] < WORLD["escalated_if_unresolved"]
    tokens, speed, turns = WORLD["tokens"], WORLD["latency"], conv["turns"]
    per_turn = tokens["output_per_turn"][arm]
    output = round(turns * per_turn * math.exp(tokens["output_sigma"] * conv["z_tokens"]))
    fresh_input = sum(tokens["new_input_per_turn"] + tokens["history_per_earlier_turn"] * i
                      for i in range(turns))
    # Cost from token counts and the price table of the arm's own model. The
    # counts of a whole conversation are summed, so long_prompt is set by hand.
    cost = pricing.cost_usd(ARMS[arm]["model"], input_tokens=fresh_input, output_tokens=output,
                            cache_read_tokens=tokens["cached_prefix"] * turns, long_prompt=False)
    slowest = ((speed["overhead_s"] + speed["seconds_per_output_token"] * per_turn)
               * math.exp(speed["sigma"] * conv["z_latency"]))
    return {"id": conv["id"], "day": conv["day"], "segment": conv["segment"], "arm": arm,
            "turns": turns, "resolved": resolved, "escalated": escalated, "refusal": refusal, "cost": cost,
            "slowest_reply_s": round(slowest, 2), "slow": slowest > speed["slow_threshold_s"]}


# ---- Many small experiments, to study stopping rules (step 4) ---------------
# O'Brien-Fleming boundary constants for a two-sided 5% test with K equally
# spaced looks: look k of K may stop when |z| > C[K] * sqrt(K / k). Early
# looks need a very large z; the last look is close to the usual 1.96.
OBF = {1: 1.960, 2: 1.977, 3: 2.004, 4: 2.024, 5: 2.040}


def binomial(rng, n, p):
    """Successes in n tries: a normal approximation, rounded. It is close while
    n*p*(1-p) is well above 10 (here about 50) and far faster than n draws."""
    return min(n, max(0, round(rng.gauss(n * p, math.sqrt(n * p * (1 - p))))))


def one_path(rng, p_a, p_b, per_day):
    """(z, estimate of B - A) after each day of one simulated experiment."""
    x_a = x_b = 0
    path = []
    for day in range(1, DAYS + 1):
        x_a += binomial(rng, per_day, p_a)
        x_b += binomial(rng, per_day, p_b)
        result = two_shares(x_a, per_day * day, x_b, per_day * day)
        path.append((result["z"], result["diff"]))
    return path


def stopping_rule(paths, looks, limits):
    """Apply one rule to every path: stop at the first look (a day number)
    where |z| is above that look's limit. Returns the share of paths that saw
    a difference, the share where B 'won', the mean day and B's mean estimate."""
    stopped = wins = days = 0
    estimates = []
    for path in paths:
        day_of_decision = looks[-1]
        for day, limit in zip(looks, limits):
            z, estimate = path[day - 1]
            if abs(z) > limit:
                stopped += 1
                if z > 0:
                    wins += 1
                    estimates.append(estimate)
                day_of_decision = day
                break
        days += day_of_decision
    return {"any": stopped / len(paths), "wins": wins / len(paths), "days": days / len(paths),
            "estimate": statistics.mean(estimates) if estimates else 0.0}


# ---- The model's part: wording the decision note (step 9) -------------------
NOTE_KEYS = ("decision", "summary", "risk", "next_step")
NOTE_SCHEMA = {
    "type": "object",
    "properties": {"decision": {"type": "string", "enum": sorted({r["then"] for r in PLAN["decision_rules"]})},
                   "summary": {"type": "string"}, "risk": {"type": "string"}, "next_step": {"type": "string"}},
    "required": list(NOTE_KEYS), "additionalProperties": False,
}
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def parse_note(text):
    """The note as a dict, or None when the reply is not usable. A local model
    may wrap the JSON in prose or leave a field out: never crash on it."""
    try:
        note = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return None
    if not isinstance(note, dict):
        return None
    usable = all(isinstance(note.get(key), str) and note[key].strip() for key in NOTE_KEYS)
    return note if usable else None


# ---- Prompt cache and exposure (step 10) ------------------------------------
CACHE_MINUTES = 5.0        # default lifetime of a cache entry, restarted by every use


def cache_read_share(share, days=40):
    """Share of an arm's requests that find the shared prompt prefix in the
    cache when the arm gets `share` of the traffic. A simple model of the
    documented rule (an entry lives 5 minutes from the start of the last
    request that wrote or read it); customers answer after 1.5 minutes on
    average. Illustrative arithmetic, not a measurement."""
    rng = random.Random(SEED)              # the same arrivals for every share
    per_minute = WORLD["conversations_per_day"] / WORLD["open_minutes_per_day"]
    reads = total = 0
    for _ in range(days):
        starts, now = [], 0.0
        while True:
            now += rng.expovariate(per_minute)
            if now > WORLD["open_minutes_per_day"]:
                break
            turns, mine, when = 1 + min(7, int(rng.expovariate(1 / 2.4))), rng.random() < share, now
            for _ in range(turns):
                if mine:
                    starts.append(when)
                when += rng.expovariate(1 / 1.5)
        starts.sort()
        for previous, start in zip([None] + starts, starts):
            total += 1
            reads += previous is not None and start - previous < CACHE_MINUTES
    return reads / total


def log_row(unit_id, arm, response):
    """One line of the experiment log, built from a Messages API response.
    The arm label is OURS: the API does not know about the experiment.

    With the `fallbacks` beta, a refused request can come back as an ordinary
    answer from another model. So `refused` does not rely on stop_reason alone,
    and `attempts` keeps the per-attempt usage: the top-level token counts
    cover only the attempt that produced the returned message. Price each
    attempt at its own model's rates (one that declined before any output is
    billed only in some refusal categories)."""
    usage = response.get("usage") or {}
    attempts = usage.get("iterations") or []
    fallback_ran = any(step.get("type") == "fallback_message" for step in attempts)
    reasons = [response.get("stop_details") or {}]
    reasons += [block.get("trigger") or {} for block in response.get("content") or []
                if block.get("type") == "fallback"]
    prompt = sum(usage.get(key, 0) for key in ("input_tokens", "cache_creation_input_tokens",
                                               "cache_read_input_tokens"))
    return {"experiment": PLAN["experiment"], "unit_id": unit_id, "arm": arm, "message_id": response.get("id"),
            "model_asked": ARMS[arm]["model"], "model_answered": response.get("model"),
            "fallback_ran": fallback_ran, "stop_reason": response.get("stop_reason"),
            "refused": response.get("stop_reason") == "refusal" or fallback_ran,
            "refusal_category": next((r["category"] for r in reasons if r.get("category")), None),
            "prompt_tokens": prompt, "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0), "attempts": attempts}


def main() -> None:
    show.title("Lesson 13.6: A/B tests for prompts and models")
    world = build_world(random.Random(SEED))
    per_day = WORLD["conversations_per_day"]
    base, effect = PLAN["baseline_rate"], PLAN["smallest_effect_worth_having"]
    # The simulator's truth, to check the analyses against: the effect if EVERY
    # conversation got v8 instead of v7, in these three weeks and in the long run.
    truth = statistics.mean(observe(c, "B")["resolved"] - observe(c, "A")["resolved"] for c in world)
    long_run = statistics.mean(observe(c, "B", novelty=False)["resolved"] - observe(c, "A")["resolved"]
                               for c in world)

    # ------------------------------------------------------------------ 1 --
    show.step("1. The naive test: a coin flip for every request")
    # THE SCENARIO. The booking assistant of Spoke & Sprocket answers customers
    # in a chat window. Prompt v7 is live. Prompt v8 adds one instruction:
    # offer the next free slot at once and confirm the booking in one message.
    # The offline suite likes v8. Does it resolve more REAL conversations?
    # The obvious first attempt: for every request flip a coin and use v7 or
    # v8. But a conversation is several requests, so most conversations get
    # replies from BOTH prompts, and the dashboard credits the outcome to the
    # prompt that wrote the last reply.
    rng = random.Random(SEED + 1)
    credit = {"A": [0, 0], "B": [0, 0]}                 # arm -> [resolved, conversations]
    several = mixed = 0
    for conv in world:
        flips = [rng.random() < 0.5 for _ in range(conv["turns"])]
        share_b = sum(flips) / len(flips)
        several += conv["turns"] > 1
        mixed += 0 < share_b < 1
        arm = "B" if flips[-1] else "A"
        credit[arm][0] += conv["u_resolved"] < p_resolved(conv, share_b)
        credit[arm][1] += 1
    naive = two_shares(*credit["A"], *credit["B"])
    show.table([
        ["conversations in three weeks", f"{len(world):,}"],
        ["with more than one request", f"{several:,}"],
        ["of those, answered by both prompts", f"{mixed:,} ({pct(mixed / several)})"],
        ["effect the dashboard shows", f"{points(naive['diff'])} points (95% interval "
                                       f"{points(naive['low'])} to {points(naive['high'])})"],
        ["effect when a conversation keeps one prompt", f"{points(truth)} points"],
    ], headers=["per-request assignment", "simulated"])
    show.note("Simulated traffic. The last line is known only because a simulator can replay "
              "the same conversations under both prompts.")
    # WHY THE EFFECT SHRINKS. In a four-request conversation credited to B, the
    # last reply is v8 and the other three are a coin flip each: 62.5% v8 on
    # average. One credited to A is 37.5% v8. The dashboard compares "62.5% v8"
    # with "37.5% v8" and can see a quarter of the real difference at best.
    show.say("""
        Both arms are a blend of both prompts, so much of the difference is
        gone before anyone measures it, and what is left can be lost in the
        noise. The unit that is assigned must be the unit that is judged.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Sticky assignment: hash the unit, salt the experiment")
    # Three decisions make an assignment fair and repeatable.
    #   UNIT    what gets an arm. It must be at least as large as the thing
    #           the metric judges. "Resolved" is a property of a conversation,
    #           so the unit is the conversation (or the customer).
    #   STICKY  the arm is a pure function of the unit id: no table to keep in
    #           step across servers, and a returning unit lands where it was.
    #   SALT    the experiment's own string goes into the hash. Without it,
    #           last month's B group is this month's, and its effect leaks in.
    arms = {conv["id"]: assign(conv["id"]) for conv in world}
    show.table([[conv["id"], bucket(conv["id"], PLAN["salt"]), arms[conv["id"]], assign(conv["id"])]
                for conv in world[:4]],
               headers=["conversation", "bucket (0-9999)", "arm", "asked again"])
    in_b = [conv["id"] for conv in world if arms[conv["id"]] == "B"]
    also = sum(1 for unit in in_b if assign(unit, salt="2026-10-greeting-test") == "B")
    show.value("split", f"A {len(world) - len(in_b):,}  B {len(in_b):,}  (planned {pct(PLAN['share_in_B'], 0)} in B)")
    show.value("B again under another salt", f"{pct(also / len(in_b))} (it would be 100% with a reused salt)")
    # Which unit? Count how many units meet BOTH prompts under each choice.
    visits = {}
    for conv in world:
        visits.setdefault(conv["customer"], []).append(arms[conv["id"]])
    returning = [seen for seen in visits.values() if len(seen) > 1]
    both = sum(1 for seen in returning if len(set(seen)) > 1)
    show.table([
        ["request", "two prompts inside one conversation", f"{pct(mixed / several)} of multi-request conversations"],
        ["conversation", "two prompts on two separate visits", f"{pct(both / len(returning))} of returning customers"],
        ["customer", "one prompt, always", "0%, but it needs a stable customer id"],
    ], headers=["unit", "what one person can meet", "units that meet both"])
    # This test assigns by conversation: many visitors are anonymous, and the
    # metric is judged per conversation. A signed-in product would hash the
    # customer id. Either way, COUNT THE UNIT YOU ASSIGNED: the requests of one
    # conversation are not independent, and counting them fakes precision.
    per_conv = statistics.mean(conv["turns"] for conv in world)
    half = Z95 * math.sqrt(2 * base * (1 - base) / (len(world) / 2))
    show.value("95% interval", f"+/- {100 * half:.1f} points per conversation; "
               f"+/- {100 * half / math.sqrt(per_conv):.1f} if requests are counted (wrong)")

    # ------------------------------------------------------------------ 3 --
    show.step("3. How many conversations? Size the test before it starts")
    # Two product decisions come first, and neither is a statistic: the
    # SMALLEST EFFECT WORTH HAVING (here +3 points of resolved conversations;
    # below that, v8 is not worth a roll-out) and how often you accept being
    # wrong: alpha 5% (a false win), power 80% (a real +3 is found four times
    # in five). The size then follows from last month's baseline of 61%.
    # Halving the effect you want to see costs four times the traffic.
    table = []
    for delta in (0.01, 0.02, 0.03, 0.05):
        n = sample_size(base, base + delta)
        days = math.ceil(2 * n / per_day)          # up: 19 days would be too few for 19.5
        table.append([f"+{100 * delta:.0f}", f"{n:,}", days, math.ceil(days / 7),
                      "<- the plan" if delta == effect else ""])
    show.table(table, headers=["effect to detect (points)", "per arm", f"days at {per_day}/day",
                               "whole weeks", ""])
    needed = sample_size(base, base + effect)
    show.value("rule of thumb", f"16 x p(1-p) / effect^2 = {16 * base * (1 - base) / effect ** 2:,.0f} "
               f"per arm (the formula gives {needed:,})")
    # WHOLE WEEKS: Saturday traffic differs from Tuesday traffic, so the run is
    # rounded up to 21 days and every weekday counts three times.
    # WHEN THE ANSWER IS "TOO LONG" (the +1 row): do not run a short test and
    # hope. Give the candidate more traffic, choose a more sensitive metric,
    # accept a larger smallest effect, or decide on the offline suite alone
    # and say that the live effect was not measurable.
    # A CHEAPER MODEL instead of a better prompt turns the test around: cost
    # is the expected win and quality becomes a guardrail. The question is
    # then "not worse by more than a margin", and it has its own size:
    show.value("not worse by 2 points", f"{size_to_clear(base * (1 - base), 0.02):,} per arm to show it "
               "when quality is truly equal")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Peeking: stop on the first good day and luck becomes a win")
    # A p-value below 0.05 happens by luck 5% of the time IF YOU LOOK ONCE.
    # Look every day and stop at the first one, and luck gets 21 chances. To
    # measure the damage, run 4,000 simulated experiments in a world where the
    # arms are identical (A/A: a "difference" in either direction is a false
    # alarm) and 4,000 where B is truly +3 points better. Apply three rules.
    #   fixed horizon      one test on day 21. Nothing is decided before.
    #   daily peek         test every evening, stop at the first p < 0.05.
    #   sequential         three planned looks (days 7, 14, 21). O'Brien-Fleming
    #                      boundaries ask for a very large z early and about 2.0
    #                      at the end, so all looks together make 5% false alarms.
    sims, per_arm_day = 4000, per_day // 2
    rng = random.Random(SEED + 2)
    same = [one_path(rng, base, base, per_arm_day) for _ in range(sims)]
    better = [one_path(rng, base, base + effect, per_arm_day) for _ in range(sims)]
    weekly = list(range(7, DAYS + 1, 7))
    limits = [OBF[len(weekly)] * math.sqrt(len(weekly) / k) for k in range(1, len(weekly) + 1)]
    table = []
    for name, looks, limit in (("fixed horizon, day 21", [DAYS], [Z95]),
                               ("daily peek, p < 0.05", list(range(1, DAYS + 1)), [Z95] * DAYS),
                               ("sequential, weekly looks", weekly, limits)):
        null, real = stopping_rule(same, looks, limit), stopping_rule(better, looks, limit)
        table.append([name, pct(null["any"]), pct(real["wins"]), f"{real['days']:.1f}",
                      f"{points(real['estimate'])} points"])
    show.table(table, headers=["stopping rule", "false alarms in A/A", f"finds a real +{100 * effect:.0f}",
                               "mean days", "estimate when B wins"])
    show.value("weekly boundaries", "stop when |z| > " + ", ".join(f"{limit:.2f}" for limit in limits))
    show.note(f"Simulated: {sims:,} experiments per world, so a 5% share carries about "
              "+/- 0.7 points of simulation noise.")
    # Read the last column too. Every rule that stops on a "win" reports more
    # than the true +3.0, because the runs that cross a boundary are the lucky
    # ones. The earlier a rule lets you stop, the more it flatters.
    show.say("""
        The daily peek finds more "wins" because it finds more of everything,
        including wins that do not exist. Choose the stopping rule before the
        start and write it down. Guardrails are different: they may be
        watched every day, for harm only, because stopping early for HARM
        cannot produce a false win. Daily looks still raise false alarms, and
        one of those can end the test of a good candidate. So give the daily
        check a stricter limit (for example z = 3 instead of 1.96) and read
        the ordinary 95% interval once, on the last day.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. The run: check the split first, then test the primary metric once")
    log = [observe(conv, arms[conv["id"]]) for conv in world]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "experiment_log.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in log)
    # BEFORE ANY METRIC: did each arm get its share? In the first version of
    # the pipeline, a conversation handed to a person in arm B was closed by a
    # newer hand-over service that wrote no outcome row. Rows that go missing
    # BECAUSE OF THE OUTCOME bias the metric, and the only visible sign is
    # that the arms no longer have the planned sizes.
    first_log = [row for row in log if not (row["arm"] == "B" and row["escalated"])]
    table = []
    for name, rows in (("first log (B hand-overs missing)", first_log), ("repaired log", log)):
        n_a = sum(1 for row in rows if row["arm"] == "A")
        p_split = split_check(n_a, len(rows) - n_a)
        table.append([name, f"{n_a:,}", f"{len(rows) - n_a:,}", f"{p_split:.2g}",
                      "BROKEN" if p_split < 0.001 else "ok",
                      f"{points(compare(rows, 'resolved')['diff'])} points"])
    show.table(table, headers=["log", "A", "B", "split p-value", "split", "resolved, B - A"])
    show.value("log written to", (OUTPUT / "experiment_log.jsonl").relative_to(ROOT).as_posix())
    # A broken split means there is no result yet. Fix the pipeline, then read the primary ONCE.
    primary = compare(log, "resolved")
    show.value("resolved on day 21", f"A (v7) {pct(primary['a'])}   B (v8) {pct(primary['b'])}")
    show.value("B - A", f"{points(primary['diff'])} points, 95% interval {points(primary['low'])} to "
               f"{points(primary['high'])}, p = {primary['p']:.2g}")
    for day in range(1, DAYS + 1):
        early = compare([row for row in log if row["day"] <= day], "resolved")
        if early["p"] < 0.05:
            break
    show.value("a daily peek", f"would have stopped on day {day} and reported {points(early['diff'])} points"
               if early["p"] < 0.05 else "would not have stopped before the horizon")
    show.note("Simulated traffic: a made-up effect, not a measurement of any prompt or model.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Guardrails: what the win is allowed to cost")
    # ONE primary metric decides. With five independent "primary" metrics and
    # no real effect, at least one crosses 5% by luck in 23% of tests (1 - 0.95^5).
    # Everything else that matters is a GUARDRAIL: it cannot make the candidate
    # win, it can only stop it. Each has a margin agreed in the plan (the
    # largest harm the team accepts) and is read with its interval:
    #   cleared   the whole interval is below the margin
    #   breached  the whole interval is above the margin
    #   unclear   the margin lies inside the interval; the plan says for each
    #             guardrail what unclear means (hold, or watch in roll-out).
    # LATENCY is tested as a share ("a reply over 6 s"), not as a percentile:
    # a share has the same simple interval as the primary metric. REFUSALS
    # count in the arm the conversation was assigned to, whatever answered.
    checks = [guardrail(rule, log) for rule in PLAN["guardrails"]]
    show.table([[g["name"], g["shown"], g["change"], g["interval"], g["limit"], g["verdict"]]
                for g in checks],
               headers=["guardrail (higher is worse)", "A -> B", "change", "95% interval", "margin", "verdict"])
    per_resolved, p95 = {}, {}
    for arm in ARMS:
        rows = [row for row in log if row["arm"] == arm]
        per_resolved[arm] = sum(row["cost"] for row in rows) / sum(row["resolved"] for row in rows)
        p95[arm] = sorted(row["slowest_reply_s"] for row in rows)[int(0.95 * len(rows))]
    show.value("cost per RESOLVED conversation", f"${per_resolved['A']:.4f} -> ${per_resolved['B']:.4f} "
               f"({100 * (per_resolved['B'] / per_resolved['A'] - 1):+.1f}%)")
    show.value("p95 of the slowest reply", f"{p95['A']:.1f} s -> {p95['B']:.1f} s")
    for g in checks:
        if g["verdict"] == "unclear":
            show.note(f"'{g['name']}' is unclear: the margin ({g['limit']}) lies inside the "
                      f"interval ({g['interval']}). The plan says: {g['if_unclear']}.")
    show.say("""
        A guardrail is read on its interval, not on its middle: "cleared"
        means that even the bad end stays under the margin. v8 writes longer
        replies but finishes more conversations, so cost per RESOLVED
        conversation is the fairer business number. An unclear guardrail is
        not a pass: the plan said in advance what happens then, and step 11
        shows how to know before the run which guardrails cannot be cleared.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Two effects that are not the prompt: novelty and a changed mix")
    # NOVELTY. People react to anything new, and the reaction fades. Split the
    # run by week and compare the first week with the last.
    by_week = [compare([row for row in log if week * 7 < row["day"] <= week * 7 + 7], "resolved")
               for week in range(DAYS // 7)]
    show.table([[f"week {i + 1}", pct(r["a"]), pct(r["b"]), points(r["diff"]),
                 f"{points(r['low'])} to {points(r['high'])}"] for i, r in enumerate(by_week)],
               headers=["", "A", "B", "B - A (points)", "95% interval"])
    show.value("simulator truth", f"{points(truth)} points over the three weeks, "
               f"{points(long_run)} in the long run")
    # One week of data is too little to PROVE the fading (the weekly intervals
    # overlap), but the trend warns that the three-week number overstates what
    # the shop will keep. Hence the HOLDBACK: a small share stays on v7 after launch.
    # MIX. A fixed 50/50 split gives both arms the same traffic. Change the
    # split during the run and that stops being true. Below, an A/A comparison
    # (both arms on v7) whose share in B was raised from 10% to 50% between a
    # hard week and an easy week.
    pooled = {"A": [0.0, 0.0], "B": [0.0, 0.0]}
    table = []
    for week in WORLD["ramp_example"]["weeks"]:
        n_b = week["conversations"] * week["share_in_B"]
        for arm, n in (("A", week["conversations"] - n_b), ("B", n_b)):
            pooled[arm][0] += n * week["resolved_rate"]
            pooled[arm][1] += n
        table.append([week["week"], f"{week['conversations'] - n_b:,.0f}", f"{n_b:,.0f}",
                      pct(week["resolved_rate"]), pct(week["resolved_rate"]), "+0.0"])
    rate = {arm: pooled[arm][0] / pooled[arm][1] for arm in pooled}
    table.append(["both weeks pooled", f"{pooled['A'][1]:,.0f}", f"{pooled['B'][1]:,.0f}",
                  pct(rate["A"]), pct(rate["B"]), points(rate["B"] - rate["A"])])
    show.table(table, headers=["A/A with a ramp (illustrative)", "n in A", "n in B", "A", "B", "B - A"])
    show.say(f"""
        Identical arms, and the pooled numbers show {points(rate['B'] - rate['A'])}
        points: B simply got most of its traffic in the easy week. Keep the
        split constant for the whole run. If it has to change, compare inside
        each period and combine the differences; never pool the raw counts.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Wins overall, loses in a segment: the decision")
    # The overall number is an average over different kinds of customer. The
    # plan declared four segments BEFORE the run. Four tests instead of one
    # means four chances for luck, so each segment gets a stricter interval
    # (Bonferroni: 5% / 4 per segment, z = 2.50 instead of 1.96).
    z_segment = NORMAL.inv_cdf(1 - PLAN["alpha"] / (2 * len(PLAN["segments"])))
    segments = []
    for key, name in PLAN["segments"].items():
        rows = [row for row in log if row["segment"] == key]
        r = compare(rows, "resolved", z_segment)
        real = statistics.mean(observe(c, "B")["resolved"] - observe(c, "A")["resolved"]
                               for c in world if c["segment"] == key)
        segments.append({"name": name, "share": len(rows) / len(log), "a": r["a"], "b": r["b"],
                         "change": points(r["diff"]), "interval": f"{points(r['low'])} to {points(r['high'])}",
                         "verdict": "better" if r["low"] > 0 else "worse" if r["high"] < 0 else "cannot tell",
                         "truth": points(real)})
    show.table([[s["name"], pct(s["share"], 0), pct(s["a"]), pct(s["b"]), s["change"], s["interval"],
                 s["verdict"], s["truth"]] for s in segments],
               headers=["segment", "traffic", "A", "B", "B - A", f"interval (z = {z_segment:.2f})",
                        "verdict", "truth"])
    # The last column exists only in a simulator. A segment holds a fraction
    # of the traffic, so its estimate is far noisier than the overall number.
    # Why "declared before"? Slice an A/A comparison finely enough and
    # something always looks significant. Here everyone gets v7, the split is
    # a fresh hash, and the traffic is cut into 4 segments x 7 weekdays.
    slices = {}
    for conv in world:
        cell = slices.setdefault((conv["segment"], conv["day"] % 7), {"A": [0, 0], "B": [0, 0]})
        side = cell[assign(conv["id"], salt="aa-check")]
        side[0] += observe(conv, "A")["resolved"]
        side[1] += 1
    lucky = sum(1 for cell in slices.values() if abs(two_shares(*cell["A"], *cell["B"])["z"]) > Z95)
    show.value("A/A cut into 28 slices", f"{lucky} 'significant' at p < 0.05 "
               f"({len(slices) * 0.05:.1f} expected by luck alone)")
    # THE DECISION is not made now. It was made when the plan was written;
    # the numbers only select the row.
    chosen = decide(primary, checks, segments)
    decision = PLAN["decision_rules"][chosen]
    show.table([[("-> " if i == chosen else "   ") + rule["if"], f"{rule['then']}: {rule['meaning']}"]
                for i, rule in enumerate(PLAN["decision_rules"])],
               headers=["   if (first match wins)", "decision"])
    everyone = {arm: sum(s["share"] * s[arm.lower()] for s in segments) for arm in ARMS}
    routed = sum(s["share"] * (s["a"] if s["verdict"] == "worse" else s["b"]) for s in segments)
    show.table([
        ["v7 for everyone", pct(everyone["A"]), "-"],
        ["v8 for everyone", pct(everyone["B"]), f"{1000 * (everyone['B'] - everyone['A']):+.0f}"],
        ["v8, but v7 for every losing segment", pct(routed), f"{1000 * (routed - everyone['A']):+.0f}"],
    ], headers=["what ships", "resolved", "per 1,000 conversations"])
    show.note("These totals weight each segment's rates by its share of ALL conversations. The arms did "
              f"not get exactly the same mix, so step 5 ({points(primary['diff'])} points, raw counts) "
              "differs a little.")
    # FROM THE DECISION TO THE ROLL-OUT. An experiment answers "is it better?".
    # It does not make the launch safe: that is the staged roll-out of lesson
    # 10.5, with health checks and automatic rollback. Routing by segment needs
    # the segment BEFORE the first reply, from the classifier used in this test.
    show.table([[step, text] for step, text in PLAN["after_the_decision"].items()],
               headers=["after the decision", "from the plan"])

    # ------------------------------------------------------------------ 9 --
    show.step("9. A model writes the decision note; code checks it")
    # A MODEL IN THE LOOP, where it helps: wording. Statistics and decision
    # stay in code. The model gets the finished tables as JSON and writes the
    # note for the people who were not in the room. Code checks two things
    # before the note is used: the decision must be the one the rules
    # selected, and every number in the text must exist in the input.
    losing = [s for s in segments if s["verdict"] == "worse"]
    facts = {
        "experiment": PLAN["experiment"],
        "compared": "A = prompt v7 (live), B = prompt v8 (candidate)",
        "run": f"{DAYS} days, fixed horizon, 95% intervals",
        "primary": {"metric": "resolved conversations", "A": pct(primary["a"]), "B": pct(primary["b"]),
                    "change_points": points(primary["diff"]),
                    "interval_points": f"{points(primary['low'])} to {points(primary['high'])}"},
        "guardrails": [{k: g[k] for k in ("name", "change", "interval", "limit", "verdict")} for g in checks],
        "segments": [{k: s[k] for k in ("name", "change", "interval", "verdict")} for s in segments],
        "change_by_week_points": [points(r["diff"]) for r in by_week],
        "decision": decision["then"], "decision_means": decision["meaning"],
        "after_the_decision": PLAN["after_the_decision"],
    }
    system = ("You write a short decision note for the owners of a bicycle workshop about an A/B "
              "test of their booking assistant. The decision is already made by fixed rules and is "
              "given to you: repeat it, do not change it. Use only numbers that appear in the input. "
              'Reply with JSON only: {"decision": "...", "summary": "one or two sentences on the '
              'primary metric", "risk": "what could still be wrong", "next_step": "one sentence"}')
    risk = (f"'{losing[0]['name']}' got worse ({losing[0]['change']} points)" if losing
            else "No declared segment got clearly worse")
    scripted = json.dumps({
        "decision": decision["then"],
        "summary": f"Prompt v8 resolved {facts['primary']['B']} of conversations against "
                   f"{facts['primary']['A']} for v7, a change of {facts['primary']['change_points']} "
                   f"points (95% interval {facts['primary']['interval_points']}).",
        "risk": f"{risk}, and the weekly change went from {facts['change_by_week_points'][0]} to "
                f"{facts['change_by_week_points'][-1]} points, so the lasting gain may be smaller.",
        "next_step": f"Ship as decided ({decision['meaning']}); {PLAN['after_the_decision']['holdback']}.",
    })
    reply = chat([{"role": "user", "content": json.dumps(facts, indent=1)}], system=system,
                 output_schema=NOTE_SCHEMA, max_tokens=500, effort="low", offline=scripted)
    show.value("this call", f"stop_reason={reply.stop_reason} on the {current_provider()} back end")
    note = parse_note(reply.text) if reply.stop_reason not in ("refusal", "max_tokens") else None
    allowed = set(NUMBER.findall(json.dumps(facts)))
    invented = sorted({n for key in NOTE_KEYS[1:] for n in NUMBER.findall(note[key])} - allowed) if note else []
    if note is None:
        show.note("The reply was not a usable note; the fixed template is used.")
    elif note["decision"] != decision["then"] or invented:
        show.note(f"Model text rejected (decision '{note['decision']}' against the rule's "
                  f"'{decision['then']}'; numbers not in the input: {invented or 'none'}). "
                  "The fixed template is used.")
        note = None
    note = note or {"summary": f"Resolved conversations changed by {facts['primary']['change_points']} "
                               f"points ({facts['primary']['interval_points']}).",
                    "risk": risk + ".", "next_step": f"As decided: {decision['meaning']}."}
    show.say(f"""
        DECISION NOTE  {PLAN['experiment']}  ->  {decision['then']}

        {note['summary']} Risk: {note['risk']} Next: {note['next_step']}
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same test on Claude: what an arm is, what to log, what the cache does")
    # The experiment is yours; the API only sees requests. Each part of it has
    # a documented place (see SOURCES).
    show.table([
        ["an arm that cannot drift", "`model`: a model ID is a pinned snapshot; from the 4.6 generation on"],
        ["", "the dateless ID is the snapshot, and a new version gets a new ID"],
        ["which model answered", "`model` in the response. With the `fallbacks` beta, another model can"],
        ["", "answer a refused request; `usage.iterations` then has a `fallback_message`"],
        ["refusal guardrail", "HTTP 200, `stop_reason: \"refusal\"`; `stop_details.category` (can be null)"],
        ["", "With `fallbacks`, also count a conversation with a `fallback_message`: the"],
        ["", "`stop_reason` is then that of the model that answered"],
        ["cut-off replies", "`stop_reason: \"max_tokens\"`: a longer-winded candidate hits it more often"],
        ["cost guardrail", "`usage`: the prompt is input_tokens + cache_creation_input_tokens +"],
        ["", "cache_read_input_tokens; the reply is output_tokens. With `fallbacks` that is"],
        ["", "only the last attempt: `usage.iterations` lists every attempt and its model"],
        ["joining logs", "`id` in the response body, `request-id` response header"],
        ["who the request is for", "`metadata.user_id`: an opaque id, at most 512 characters, no personal"],
        ["", "data. `metadata` documents no other field: the ARM LABEL lives in your log"],
        ["prompt cache", "exact prefix match, per model; an entry lives 5 minutes from its last use"],
        ["", "(\"ttl\": \"1h\" costs more to write)"],
        ["rate limits", "requests, input and output tokens per minute, set per model class: an arm"],
        ["", "on another model draws on that model's limits (a few models share one)"],
        ["the bill per arm", "Usage and Cost Analytics API (beta), /v1/organizations/analytics/cost:"],
        ["", "group_by[]=model for a model test; two prompts on one model need your own log,"],
        ["", "or one API key per arm and group_by[]=api_key_id (Console organizations)"],
    ], headers=["the experiment needs", "where it is in the Claude API"])
    customer = hashlib.sha256(b"cust-0042").hexdigest()[:32]
    request = claude_request(
        [{"role": "user", "content": "My e-bike will not switch on. Can you help?"}],
        system=[{"type": "text", "text": ARMS["B"]["system"][:58] + " [...]",
                 "cache_control": {"type": "ephemeral"}}],
        model=ARMS["B"]["model"], max_tokens=ARMS["B"]["max_tokens"],
        extra={"claude": {"metadata": {"user_id": customer}}})
    show.data(request, "Arm B's request, not sent (system text shortened; arm A differs only there)")
    recorded = {"id": "msg_EXAMPLE_NOT_REAL", "type": "message", "role": "assistant",
                "model": ARMS["B"]["model"], "stop_reason": "end_turn", "stop_details": None,
                "usage": {"input_tokens": 412, "cache_creation_input_tokens": 0,
                          "cache_read_input_tokens": 3200, "output_tokens": 171}}
    show.note("RECORDED EXAMPLE (illustrative, not a measurement): a response, turned into a log row")
    show.data(log_row("conv-00042", "B", recorded))
    # TWO PROMPTS ARE TWO CACHES. The shared prefix (system prompt, shop notes,
    # tool definitions; 3,200 tokens in this simulator) is cached per arm,
    # because the arms differ inside it. A small arm sends requests less often,
    # so its entry expires between them and it pays to write the prefix again.
    # (A prefix under the model's minimum cacheable length, 512 tokens on
    # Sonnet 5.5, is processed without caching and without an error.)
    tokens, model = WORLD["tokens"], ARMS["B"]["model"]
    fresh = tokens["new_input_per_turn"] + tokens["history_per_earlier_turn"]
    out = tokens["output_per_turn"]["B"]
    read = pricing.cost_usd(model, input_tokens=fresh, cache_read_tokens=tokens["cached_prefix"], output_tokens=out)
    write = pricing.cost_usd(model, input_tokens=fresh, cache_write_tokens=tokens["cached_prefix"], output_tokens=out)
    exposure = [(share, cache_read_share(share)) for share in (0.01, 0.05, 0.10, 0.50, 1.00)]
    full = exposure[-1][1] * read + (1 - exposure[-1][1]) * write
    show.table([[pct(share, 0), pct(hit), f"${hit * read + (1 - hit) * write:.5f}",
                 f"{100 * ((hit * read + (1 - hit) * write) / full - 1):+.0f}%"] for share, hit in exposure],
               headers=["traffic in the arm", "requests that read the cache", "cost per request",
                        "against 100%"])
    show.note(f"A simple arrival model priced from lab/pricing.py ({pricing.PRICE_SNAPSHOT}), not a "
              "measurement. Read the real share from usage.cache_read_input_tokens per arm.")
    show.say("""
        The same prompt looks dearer the less traffic it gets, so a cost
        guardrail read at 5% exposure can fail a candidate that costs the same
        at full traffic. Compare cost at equal exposure (a 50/50 split does
        that), or re-price each arm's tokens at the cache share you expect
        after launch. The cache is also per model: a conversation that changes
        model midway pays for its history again. Assign whole conversations.
    """)

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure in your own system before the first test")
    # Every size in this lesson came from two things you can read from your
    # own log today: the baseline of each metric and how much it varies. Do the
    # same arithmetic BEFORE the run. (The control arm stands in for that log.)
    control = [row for row in log if row["arm"] == "A"]
    table = [["resolved (primary)", pct(base), f"detect +{100 * effect:.0f} points", needed]]
    for rule in PLAN["guardrails"]:
        values = [row[rule["key"]] for row in control]
        mean = statistics.mean(values)
        if rule["kind"] == "share":
            spread, shown = mean * (1 - mean), rates(mean)
        else:
            spread, shown = (statistics.stdev(values) / mean) ** 2, f"${mean:.4f}"
        table.append([rule["name"], shown, f"clear +{100 * rule['margin']:.1f}{unit(rule)}",
                      size_to_clear(spread, rule["margin"])])
    show.table([[name, shown, goal, f"{n:,}", math.ceil(2 * n / per_day),
                 "yes" if 2 * n / per_day <= DAYS else "NO"] for name, shown, goal, n in table],
               headers=["metric", "baseline", "the test must", "per arm", "days", f"fits in {DAYS} days?"])
    show.note("A metric that does not fit cannot be settled by this test: give it a wider margin "
              "or a longer run, or make it a stop condition of the roll-out (lesson 10.5).")
    refusal = WORLD["refusal_rate"]
    show.note("The 'clear' sizes assume that the candidate changes nothing. The nearer its true change is "
              "to the margin, the more it takes; at the margin no size is enough. The simulator's true "
              f"refusal rates are {pct(refusal['A'])} and {pct(refusal['B'])}: a longer run would not clear v8.")
    show.table([
        ["the pipeline", "sample ratio p-value every day; one A/A run before the first A/B"],
        ["contamination", "units that met both arms (must be 0 for the assigned unit)"],
        ["the arms", "model answered = model asked; cache-read share per arm"],
        ["the long run", "the holdback's effect four weeks after launch, against the test's"],
        ["offline against live", "did the offline suite predict the winner and the losing segment?"],
    ], headers=["also measure", "how"])

    show.takeaways([
        "Assign the unit you judge: a conversation metric needs a conversation (or customer) "
        "split, made sticky by a hash of the unit id with a salt per experiment.",
        "Decide the smallest effect worth having, then compute the run length before the start. "
        "If it does not fit, change the design; do not run a short test and hope.",
        "Fix the stopping rule in writing. Peeking daily and stopping on p < 0.05 turns one "
        "false alarm in twenty into roughly one in four; planned looks need stricter boundaries.",
        "Check the split before any metric: a sample ratio mismatch means rows are missing, "
        "and missing rows are rarely missing at random.",
        "One primary metric decides; guardrails with agreed margins can only veto. Read "
        "declared segments with a stricter interval, and expect early effects to fade.",
        "The experiment says which version is better; the staged roll-out makes the launch "
        "safe, and a holdback measures what is left of the effect a month later.",
    ])

    # TRY THIS
    # --------
    # 1. In data/06_experiment_plan.json set "smallest_effect_worth_having" to
    #    0.02. Read steps 3 and 11 again: how many weeks does the test need
    #    now, and how often does a 21-day run find the smaller effect (step 4)?
    # 2. In step 4, replace the weekly looks by five, about evenly spaced:
    #    weekly = [4, 8, 12, 17, 21] (OBF[5] is in the table). Compare false
    #    alarms, mean days and the estimate when B wins with the three-look plan.
    # 3. In data/06_simulated_world.json set "output_per_turn" of B to 175; then,
    #    separately, "resolved" of "ebike_and_warranty" in B to 0.52. Which row
    #    of the decision table does step 8 choose each time, and why?
    # 4. Change "salt" in the plan. Every conversation gets a new arm and every
    #    measured number moves a little: that spread is the noise the intervals
    #    describe. Does the decision survive three different salts?


if __name__ == "__main__":
    run_lesson(main)
