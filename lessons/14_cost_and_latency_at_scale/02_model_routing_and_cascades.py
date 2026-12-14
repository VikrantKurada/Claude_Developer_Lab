"""
Lesson 14.2: Model routing and cascades - send each request to the smallest model that can do it

WHAT YOU WILL LEARN
-------------------
* The two ways to use more than one model: a ROUTER picks the model before the answer, a
  CASCADE tries the small model first and escalates when a signal says it failed.
* How to score both on a labelled set with four numbers side by side: cost, quality, latency and
  the share escalated.
* What a wrong route costs in each direction, and the break-even that tells you when the smaller
  model is the right pick for a task type.
* Why a cascade can cost more than the large model alone, and what a switch does to the cache.
* How to split roles in an agent, guard a router with an eval and watch its escalation rate once
  it is live.

WHY IT MATTERS
--------------
The service desk of Spoke & Sprocket answers about 180,000 requests a month. "Are you open on
Sunday?" and "Is this frame crack covered by the warranty?" arrive on the same channel, and the
team sends both to its largest model to be safe. Most of that money buys nothing: the smallest
model answers the first question just as well. Sending everything to the smallest model is
worse, because it gets warranty claims wrong and each wrong answer has a price. The work is to
find, for every kind of request, the smallest model that can do it, and to notice when that
stops being true.

HOW TO RUN
----------
    python run.py 14.2                    steps 4 and 8 ask your local model; the rest is a simulator
    python run.py 14.2 --offline          everything scripted, the same output every run
    python run.py 14.2 --provider claude  steps 4 and 8 make up to 3 small Claude calls

Every pass rate, latency and token count in this lesson comes from a seeded simulator fed by
data/02_desk_traffic.json. They are made up to show the method and are not measurements of
Claude. Prices come from lab/pricing.py. Lesson 1.4 chooses one model for one task; this lesson
uses several at once.

WORDS USED
----------
tier            a model at one capability and price level; here small, mid and large.
router          code that picks the model BEFORE the request is answered.
cascade         answer on the small model first, then escalate if a signal fires.
escalation      the second, larger call of a cascade; its share is the escalation rate.
signal          what triggers an escalation: a validator, a confidence score, a
                self-check or a rule.
validator       code that checks an answer against facts (a price list, a calendar).
under-routed    sent to a tier that failed it while a larger tier would have passed.
over-routed     answered by a larger tier than the smallest one that passes.
all-in cost     model cost plus the price of the wrong answers.
break-even      the escalation rate at which a cascade costs what the large model costs alone.
warm / cold     a prompt prefix that is, or is not, still in the model's prompt cache.
executor, advisor   a smaller model that does the work and a larger one it consults.
"""

import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import chat, claude_request, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (product facts in this lesson come from these pages, read in December 2026)
# -------
# https://platform.claude.com/docs/en/models/overview                 (tiers, ids, default effort)
# https://platform.claude.com/docs/en/about-claude/models/choosing-a-model
# https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence
# https://platform.claude.com/docs/en/build-with-claude/effort
# https://platform.claude.com/docs/en/build-with-claude/thinking    (effort, max_tokens and the cache)
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching
# https://platform.claude.com/docs/en/build-with-claude/preserved-thinking   (switching models)
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/advisor-tool
# https://platform.claude.com/docs/en/managed-agents/multiagent-orchestration
# https://code.claude.com/docs/en/prompt-caching    (each model has its own cache)
# https://code.claude.com/docs/en/sub-agents  and  /model-config  and  /advisor
# https://code.claude.com/docs/en/agent-sdk/subagents

DATA = Path(__file__).resolve().parent / "data"
DESK = json.loads((DATA / "02_desk_traffic.json").read_text(encoding="utf-8"))
EVAL_CASES = [json.loads(line) for line in
              (DATA / "02_router_eval.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

# THE LADDER. Three tiers, smallest first. The ids and every price come from lab/pricing.py, so a
# price change is made in one place. Step 10 prints them.
TIERS = {"small": "claude-haiku-5-5", "mid": "claude-sonnet-5-5", "large": "claude-opus-5-5"}
ORDER = list(TIERS)
TYPES = {kind["name"]: kind for kind in DESK["task_types"]}
PREFIX = DESK["prefix_tokens"]     # system prompt + tools + policies, the same on every request
SIGNALS = DESK["signals"]
BAR = DESK["bar"]                  # what "good enough to ship" means; written down first
CACHE_LIFETIME_S = {"5m": 300, "1h": 3600}

# Two first-guess routing rules used in step 2.
LENGTH_LIMIT = 700                 # request tokens
GUT_TABLE = {"opening_hours_faq": "small", "order_status": "small", "booking_change": "small",
             "repair_quote": "large", "parts_compatibility": "large", "warranty_claim": "large"}


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def per_1k(dollars_per_request):
    """Cost of 1,000 requests. One request costs fractions of a cent; 1,000 reads better."""
    return f"${1000 * dollars_per_request:,.2f}"


def percentile(values, q):
    """Nearest-rank percentile: the value that a share q of the list is at or below."""
    ranked = sorted(values)
    return ranked[max(0, math.ceil(q * len(ranked)) - 1)]


# --------------------------------------------------------------------------- #
# The simulator: labelled traffic, and what each tier does with each request
# --------------------------------------------------------------------------- #

def make_traffic(n, seed, only=None, change=None):
    """n simulated requests that already carry the answer to every question a policy can ask:
    would this tier get it right, would the validator accept its answer, how sure would it claim
    to be, how long would it take.

    That is what a LABELLED SET with recorded runs gives you in real life: you run every case
    once on every tier, grade the answers, and can then replay any routing policy on paper
    without paying again.

    One simplification is built in: each request has one hidden difficulty, and a tier passes
    when its pass rate for that task type is above it. So what the small model gets right, the
    larger ones get right too. Real models overlap less neatly, which is one more reason to
    measure your own set."""
    rng = random.Random(seed)
    names = [only] if only else list(TYPES)
    weights = [TYPES[name]["share"] for name in names]
    confidence, self_check = SIGNALS["confidence"], SIGNALS["self_check"]
    requests = []
    for _ in range(n):
        kind = dict(TYPES[rng.choices(names, weights)[0]], **(change or {}))
        difficulty = rng.random()
        request = {"type": kind["name"],
                   "input": round(kind["request_tokens"] * rng.uniform(0.6, 1.4)),
                   "output": round(kind["output_tokens"] * rng.uniform(0.7, 1.3)),
                   "ok": {}, "valid": {}, "confidence": {}, "self_check": {}, "seconds": {}}
        for tier in ORDER:
            ok = difficulty < kind["pass"][tier]
            request["ok"][tier] = ok
            # The validator rejects a wrong answer with probability "recall" and, rarely, rejects a
            # right one (a false alarm).
            false_alarm = kind.get("validator_false_alarm", SIGNALS["validator_false_alarm"])
            request["valid"][tier] = rng.random() >= (false_alarm if ok else kind["validator_recall"])
            # Self-reported confidence: higher on right answers, but the two groups overlap, as they
            # do in practice.
            mean, spread = ((confidence["right_mean"], confidence["right_sd"]) if ok
                            else (confidence["wrong_mean"], confidence["wrong_sd"]))
            request["confidence"][tier] = min(0.99, max(0.30, rng.gauss(mean, spread)))
            request["self_check"][tier] = rng.random() >= (self_check["false_alarm"] if ok
                                                           else self_check["catches_wrong"])
            speed = DESK["tiers"][tier]
            request["seconds"][tier] = ((speed["first_token_s"] + request["output"] / speed["tokens_per_s"])
                                        * rng.lognormvariate(0, 0.25))
        # What a router can know up front. The web form names the task type, but some requests
        # arrive as free text. A classifier guesses, and is sometimes wrong.
        request["form_type"] = None if rng.random() < DESK["free_text_share"] else request["type"]
        wrong_guess = rng.random() < DESK["classifier"]["error_rate"]
        request["guess"] = (rng.choice([name for name in TYPES if name != request["type"]])
                            if wrong_guess else request["type"])
        requests.append(request)
    return requests


def call_cost(request, tier):
    """One call on one tier at list price. The shared prefix is billed as a cache read, which
    assumes the cache is warm; step 6 tests that assumption."""
    return pricing.cost_usd(TIERS[tier], input_tokens=request["input"],
                            cache_read_tokens=PREFIX, output_tokens=request["output"])


def direct(request, tier, extra_cost=0.0, extra_seconds=0.0):
    """A ROUTER's outcome: one call on the chosen tier. The extras carry what the routing
    decision itself cost (a classifier call), if anything."""
    return {"request": request, "ok": request["ok"][tier], "final": tier, "calls": [tier],
            "escalated": False, "cost": call_cost(request, tier) + extra_cost,
            "seconds": request["seconds"][tier] + extra_seconds}


def cascade(request, first, last, should_escalate, check_cost=0.0, check_seconds=0.0):
    """A CASCADE's outcome: answer on `first`; if the signal fires, answer again on `last` and
    use that. An escalated request pays for BOTH calls and waits for both, one after the other."""
    outcome = direct(request, first, check_cost, check_seconds)
    if should_escalate(request, first):
        outcome.update(ok=request["ok"][last], final=last, calls=[first, last], escalated=True,
                       cost=outcome["cost"] + call_cost(request, last),
                       seconds=outcome["seconds"] + request["seconds"][last])
    return outcome


def failed_validation(request, tier):
    return not request["valid"][tier]


def run_plan(request, plan):
    """A plan is a tuple of tiers. One tier: send it there. Two tiers: a cascade that escalates
    from the first to the second on failed validation."""
    if len(plan) == 1:
        return direct(request, plan[0])
    return cascade(request, plan[0], plan[1], failed_validation)


def needed_tier(request):
    """The smallest tier that answers this request correctly (None: no tier does)."""
    return next((tier for tier in ORDER if request["ok"][tier]), None)


def score(name, outcomes):
    """The numbers every policy is judged on, from the per-request outcomes."""
    n = len(outcomes)
    cost = sum(o["cost"] for o in outcomes) / n
    wrong = [o for o in outcomes if not o["ok"]]
    wrong_cost = sum(TYPES[o["request"]["type"]]["wrong_cost_usd"] for o in wrong) / n
    seconds = [o["seconds"] for o in outcomes]
    row = {
        "name": name, "correct": 1 - len(wrong) / n, "cost": cost, "all_in": cost + wrong_cost,
        "p50": percentile(seconds, 0.50), "p95": percentile(seconds, 0.95),
        "escalated": sum(o["escalated"] for o in outcomes) / n,
        "share": {tier: sum(o["final"] == tier for o in outcomes) / n for tier in ORDER},
        # The two kinds of routing mistake. Under: wrong, though a larger tier had the answer. Over:
        # right, but a smaller tier had it too.
        "under": sum(1 for o in wrong if needed_tier(o["request"])) / n,
        "over": sum(1 for o in outcomes if o["ok"] and o["final"] != needed_tier(o["request"])) / n,
    }
    misses = [label for label, missed in (("quality", row["correct"] < BAR["min_correct"]),
                                          ("p95", row["p95"] > BAR["p95_seconds_max"])) if missed]
    row["bar"] = "ok" if not misses else "fails " + " + ".join(misses)
    return row


def show_policies(rows):
    # Two decimals on "correct": 96.45% misses a bar of 96.50%, and "96.5%" would hide that.
    show.table([[r["name"], pct(r["correct"], 2), per_1k(r["cost"]), per_1k(r["all_in"]),
                 f"{r['p50']:.1f} / {r['p95']:.1f}", pct(r["escalated"]),
                 "/".join(f"{100 * r['share'][tier]:.0f}" for tier in ORDER),
                 f"{pct(r['under'])} / {pct(r['over'], 0)}", r["bar"]] for r in rows],
               headers=["policy", "correct", "model/1k", "all-in/1k", "p50 / p95 s", "escal.",
                        "S/M/L %", "under / over", "bar"])


def by_type(traffic):
    """{task type: {tier: cost, pass rate and all-in cost per request}} from the labelled
    traffic."""
    table = {}
    for name, kind in TYPES.items():
        rows = [r for r in traffic if r["type"] == name]
        table[name] = {}
        for tier in ORDER:
            cost = sum(call_cost(r, tier) for r in rows) / len(rows)
            passed = sum(r["ok"][tier] for r in rows) / len(rows)
            table[name][tier] = {"cost": cost, "pass": passed,
                                 "all_in": cost + (1 - passed) * kind["wrong_cost_usd"]}
    return table


# ---- Prompt cache arithmetic (step 6) --------------------------------------

def warm_share(calls_per_hour, lifetime="5m"):
    """The chance that a call finds the shared prefix still cached on its tier.

    A cache entry lives for its lifetime after its last use. If calls arrive at random at a
    steady rate, the chance that the previous call was within the lifetime is 1 - e^(-rate x
    lifetime). Worked number: 5 calls an hour and a 5-minute lifetime give 1 - e^(-5 x 300 /
    3600) = 1 - e^(-0.417) = 34%."""
    return 1 - math.exp(-calls_per_hour * CACHE_LIFETIME_S[lifetime] / 3600)


def cost_at_volume(outcomes, requests_per_hour, large_lifetime="5m"):
    """Cost per request when the prefix is NOT always warm: every cold call writes the prefix to
    the cache (dearer than plain input) instead of reading it."""
    n = len(outcomes)
    total = sum(o["cost"] for o in outcomes)          # priced with the prefix read from cache
    warm = {}
    for tier in ORDER:
        calls = sum(o["calls"].count(tier) for o in outcomes)
        if not calls:
            continue
        lifetime = large_lifetime if tier == "large" else "5m"
        warm[tier] = warm_share(requests_per_hour * calls / n, lifetime)
        read = pricing.cost_usd(TIERS[tier], cache_read_tokens=PREFIX)
        write = pricing.cost_usd(TIERS[tier], cache_write_tokens=PREFIX, cache_ttl=lifetime)
        total += calls * (1 - warm[tier]) * (write - read)
    return total / n, warm


def run_conversation(pick):
    """Price one multi-turn conversation under a per-turn model choice.

    Each model keeps its OWN cache. On a turn, the chosen model reads whatever part of the
    history it cached on its last visit (if that was within the 5-minute lifetime) and writes the
    rest. A model that was never used, or not recently, reads nothing and writes the whole
    history."""
    conversation = DESK["conversation"]
    cached, history, clock, total = {}, PREFIX, 0, 0.0
    written = {tier: 0 for tier in ORDER}
    for number, turn in enumerate(conversation["turns"], 1):
        tier = pick(number, turn)
        history += turn["new_tokens"]
        size, last_used = cached.get(tier, (0, None))
        read = size if last_used is not None and clock - last_used <= CACHE_LIFETIME_S["5m"] else 0
        total += pricing.cost_usd(TIERS[tier], cache_read_tokens=read,
                                  cache_write_tokens=history - read, output_tokens=turn["output_tokens"])
        written[tier] += history - read
        cached[tier] = (history, clock)
        history += turn["output_tokens"]              # the reply joins the history
        clock += conversation["seconds_between_turns"]
    return total, written


def job_cost(planner, worker):
    """The weekly invoice job of step 7 with the planner and the workers on chosen tiers."""
    job = DESK["agent_job"]

    def part(tier, name):
        return pricing.cost_usd(TIERS[tier], input_tokens=job[name]["input_tokens"],
                                output_tokens=job[name]["output_tokens"])

    workers = job["invoices"] * part(worker, "worker")
    total = part(planner, "planner") + part(planner, "closer") + workers
    right = job["invoices"] * job["plan_ok"][planner] * job["worker_ok"][worker]
    return {"cost": total, "right": right, "workers_share": workers / total}


# ---- Step 4: one real request through a cascade ----------------------------

PRICE_LIST = {"brake_bleed": 35.00, "brake_pads_pair": 18.50, "gear_cable": 9.00, "gear_tune": 22.00,
              "chain": 24.00, "chain_fit": 12.00, "wheel_true": 20.00}
QUOTE_SYSTEM = (
    "You write repair quotes for Spoke & Sprocket, a bicycle workshop. Use only items from this "
    "price list (item code: price in dollars): "
    + ", ".join(f"{item}: {price:.2f}" for item, price in PRICE_LIST.items())
    + '. Reply with JSON only, in this shape: {"lines": [{"item": "<item code>", "price": <number>}], '
      '"total": <number>}. One line per item. The total is the sum of the lines.')
QUOTE_REQUEST = ("The rear brake feels spongy and the gears skip. Please quote for: bleeding the rear "
                 "brake, a pair of new brake pads, a new gear cable and a gear tune.")
QUOTE_SCHEMA = {
    "type": "object",
    "properties": {"total": {"type": "number"}, "lines": {"type": "array", "items": {
        "type": "object",
        "properties": {"item": {"type": "string"}, "price": {"type": "number"}},
        "required": ["item", "price"], "additionalProperties": False}}},
    "required": ["lines", "total"], "additionalProperties": False,
}
# Scripted replies for the offline back end: the first attempt adds up wrongly (the lines come to
# 84.50), the escalated attempt is right.
QUOTE_LINES = [{"item": item, "price": PRICE_LIST[item]}
               for item in ("brake_bleed", "brake_pads_pair", "gear_cable", "gear_tune")]
OFFLINE_FIRST = json.dumps({"lines": QUOTE_LINES, "total": 82.50})
OFFLINE_SECOND = json.dumps({"lines": QUOTE_LINES, "total": 84.50})


def parse_json(text):
    """The JSON object inside a reply, or None. Never an exception: a local model may wrap the
    JSON in a sentence or answer in another shape altogether."""
    try:
        return json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return None


def validate_quote(text):
    """THE ESCALATION SIGNAL: a list of problems; an empty list means "accept".

    It checks what code can check: the shape, every line against the price list, and the
    arithmetic. It cannot check that the RIGHT items were chosen (a quote that leaves out the
    gear cable still adds up). So it catches most wrong quotes, not all of them; the simulator's
    "validator recall" is that share."""
    quote = parse_json(text)
    if not isinstance(quote, dict) or not isinstance(quote.get("lines"), list) or not quote["lines"]:
        return ["the reply is not a quote in the agreed JSON shape"]
    problems, total = [], 0.0
    for line in quote["lines"]:
        item = line.get("item") if isinstance(line, dict) else None
        price = line.get("price") if isinstance(line, dict) else None
        if not isinstance(item, str) or item not in PRICE_LIST:
            problems.append(f"{item!r} is not on the price list")
        elif not isinstance(price, (int, float)) or abs(price - PRICE_LIST[item]) > 0.005:
            problems.append(f"{item} is priced {price}, the list says {PRICE_LIST[item]:.2f}")
        else:
            total += price
    stated = quote.get("total")
    if not problems and (not isinstance(stated, (int, float)) or abs(stated - total) > 0.005):
        problems.append(f"the lines add up to {total:.2f}, the reply says {stated}")
    return problems


def live_cascade(provider):
    """Answer one quote on the small model, validate it, escalate only if needed."""
    messages = [{"role": "user", "content": QUOTE_REQUEST}]
    # Thinking counts toward max_tokens, so the limit leaves room for more than the JSON. A reply
    # cut off while the model thinks would fail the validator and escalate for a reason that has
    # nothing to do with the quality of the answer.
    options = dict(system=QUOTE_SYSTEM, output_schema=QUOTE_SCHEMA, max_tokens=4000)
    # On the claude back end the first attempt really goes to the small tier and the escalation to
    # your configured model. A local model plays both parts, so there the second call shows the
    # control flow, not a stronger model.
    first_model = {"model": TIERS["small"]} if provider == "claude" else {}
    replies = []
    # The escalated call gets the ORIGINAL request, not the failed answer. Showing the larger model
    # the failed attempt is a design choice to test on your own cases; it can help, and it can also
    # anchor it on the mistake.
    for label, scripted, choice in [("first attempt", OFFLINE_FIRST, first_model),
                                    ("escalated attempt", OFFLINE_SECOND, {})]:
        replies.append(chat(messages, offline=scripted, **options, **choice))
        show.reply(replies[-1], label)
        if replies[-1].stop_reason == "max_tokens":
            show.note("The reply was cut off by max_tokens. That is a limit to raise, not a sign that "
                      "the model failed.")
        problems = validate_quote(replies[-1].text)
        show.value("validator", "; ".join(problems) or "accepted")
        if not problems:
            break
    # The last rung of a cascade is never "send the bad answer anyway".
    show.value("outcome", "hand the request to a person: no attempt passed" if problems
               else f"quote sent after {len(replies)} model call(s)")
    if all(reply.model in pricing.MODELS for reply in replies):
        spent = f"${sum(pricing.cost_of_usage(reply.model, reply.usage) for reply in replies):.5f}"
    else:
        spent = f"{sum(r.usage.get('input_tokens', 0) + r.usage.get('output_tokens', 0) for r in replies)} tokens"
    show.value("paid for", f"{len(replies)} answer(s), {spent} in total")


# ---- Step 8: an eval for the router itself ---------------------------------

# A keyword router: free, instant and blunt. The first pattern that matches wins, so the high-stakes
# types are tested first.
KEYWORDS = [
    ("warranty_claim", r"warranty|covered|faulty|no charge|refund"),
    ("parts_compatibility", r"\bfit\b|compatible|work with|run \d+"),
    ("repair_quote", r"quote|how much|cost"),
    ("booking_change", r"booking|booked|appointment|reschedule|slot|cancel"),
    ("order_status", r"order|parcel|tracking|shipped|arrived"),
    ("opening_hours_faq", r"open|close|holiday|access|where can"),
]
CLASSIFIER_SYSTEM = (
    "You sort messages sent to the service desk of a bicycle workshop. Give each message exactly "
    "one type: " + ", ".join(TYPES) + ". Use 'unknown' if none fits. Reply with JSON only: "
    '{"labels": [{"id": "<message id>", "type": "<type>"}]}')
LABEL_SCHEMA = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "type": {"type": "string", "enum": list(TYPES) + ["unknown"]}},
        "required": ["id", "type"], "additionalProperties": False}}},
    "required": ["labels"], "additionalProperties": False,
}
# The scripted classifier makes two mistakes, one in each direction: it reads a warranty claim that
# opens with "Quick one" as a simple question, and an order-status question that mentions a faulty
# part as a warranty claim.
OFFLINE_FLIPS = {"r22": "opening_hours_faq", "r08": "warranty_claim"}
RECORDED_LABELS = json.dumps({"labels": [{"id": case["id"], "type": OFFLINE_FLIPS.get(case["id"], case["type"])}
                                         for case in EVAL_CASES]})


def keyword_route(text):
    return next((name for name, pattern in KEYWORDS if re.search(pattern, text.lower())), "unknown")


def parse_labels(text):
    """{case id: type}. A case the reply does not label, or labels with a type that does not
    exist, becomes "unknown", which the router sends to the large tier. No answer must never turn
    into the cheap route."""
    labels = {case["id"]: "unknown" for case in EVAL_CASES}
    reply = parse_json(text)
    items = reply.get("labels") if isinstance(reply, dict) else None
    for item in items if isinstance(items, list) else []:
        case_id, label = (item.get("id"), item.get("type")) if isinstance(item, dict) else (None, None)
        if isinstance(case_id, str) and isinstance(label, str) and case_id in labels and label in TYPES:
            labels[case_id] = label
    return labels


def route_errors(labels, plan):
    """Score a router on the labelled cases. What matters is not the label but the PLAN it leads
    to: does the request keep its access to the large tier? Comparing first tiers is not enough.
    A repair quote labelled as a FAQ starts on the same small tier, but loses its validator and
    its escalation."""
    def reach(kind):
        steps = plan.get(kind, ("large",))                     # unknown -> large
        return 2 if steps[0] == "large" else 1 if steps[-1] == "large" else 0

    result = {"right": 0, "under": [], "over": []}
    for case in EVAL_CASES:
        guess = labels[case["id"]]
        result["right"] += guess == case["type"]
        if reach(guess) < reach(case["type"]):
            result["under"].append(case["id"])
        elif reach(guess) > reach(case["type"]):
            result["over"].append(case["id"])
    result["accuracy"] = result["right"] / len(EVAL_CASES)
    return result


def main() -> None:
    show.title("Lesson 14.2: Model routing and cascades")
    provider = current_provider()
    traffic = make_traffic(4000, seed=14)
    stats = by_type(traffic)

    # ------------------------------------------------------------------ 1 --
    show.step("1. One desk, six kinds of request, and two naive answers")
    # The labelled set: 4,000 simulated requests, each already "run" on all three tiers and graded.
    # The bar was written before any policy was scored. ALL-IN COST is the number to minimise among
    # the policies that clear the bar: model cost plus what the wrong answers cost the workshop (a
    # callback, a part sent back, a repair done for free), a business estimate per task type.
    show.table([[name, pct(kind["share"], 0), f"{kind['request_tokens']} / {kind['output_tokens']}",
                 " / ".join(pct(stats[name][tier]["pass"], 0) for tier in ORDER),
                 f"${kind['wrong_cost_usd']:.2f}"] for name, kind in TYPES.items()],
               headers=["task type", "share", "tokens in / out", "pass small / mid / large", "a wrong answer costs"])
    show.value("the bar", f"correct >= {pct(BAR['min_correct'], 2)}, p95 latency <= {BAR['p95_seconds_max']:.0f} s")
    one_tier = {tier: score(f"everything on {tier}", [direct(r, tier) for r in traffic]) for tier in ORDER}
    show_policies(one_tier.values())
    monthly = DESK["requests_per_month"]
    show.note("Simulated. S/M/L % is where the final answers came from. 'under / over' are the two "
              "routing mistakes from WORDS USED.")
    show.say(f"""
        Everything on the large model clears the bar and costs
        ${monthly * one_tier['large']['cost']:,.0f} a month in tokens, yet
        {pct(one_tier['large']['over'], 0)} of its answers could have come from a smaller tier.
        Everything on the small model costs ${monthly * one_tier['small']['cost']:,.0f} a month and
        fails the bar: its wrong answers make it the dearest design of the three all-in.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. A router decides before the answer: three signals")
    # A router can only use what is known BEFORE the model runs. Three common signals, cheapest
    # first:
    #   input feature   something countable in the request, here its length;
    #   task type       known for free when the interface asks (a form field, the API route, the
    #                   feature that sent it); free text has none, and "unknown" must go to the
    #                   large tier;
    #   classifier      a small-model call that names the task type. It adds its own cost and
    #                   latency to EVERY request, and it is wrong sometimes (here 6% of the time, a
    #                   made-up rate that step 8 shows how to measure).
    # All three use the team's first routing table, written from intuition: "simple" types to the
    # small tier, the rest to the large one.
    classifier = DESK["classifier"]
    classify_cost = pricing.cost_usd(TIERS["small"], input_tokens=classifier["input_tokens"],
                                     output_tokens=classifier["output_tokens"])
    small_speed = DESK["tiers"]["small"]
    classify_seconds = small_speed["first_token_s"] + classifier["output_tokens"] / small_speed["tokens_per_s"]
    routers = [
        score("by length", [direct(r, "small" if r["input"] <= LENGTH_LIMIT else "large") for r in traffic]),
        score("by form field", [direct(r, GUT_TABLE.get(r["form_type"], "large")) for r in traffic]),
        score("by classifier", [direct(r, GUT_TABLE[r["guess"]], classify_cost, classify_seconds)
                                for r in traffic]),
    ]
    show_policies([one_tier["large"]] + routers)
    show.say(f"""
        All three routers cut the token bill. Look at the two columns that say what it cost them:
        'under' and all-in. The classifier router is the cheapest in tokens and the WORST all-in, dearer
        than no router at all, because {pct(routers[2]['under'])} of requests land on a tier that fails
        them. A router is a classifier, and its mistakes are part of its price.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. The price of a wrong route, in each direction")
    # The two mistakes do not cost the same.
    #   SENT TOO HIGH (over-routed): the answer is fine, you paid the price gap between the tiers.
    #       Bounded, visible on the bill.
    #   SENT TOO LOW (under-routed): you saved the gap and bought a higher chance of a wrong answer.
    #       Unbounded, and NOT on the bill.
    # THE RULE for one task type: pick the tier with the lowest all-in cost. Its break-even form:
    # the smaller tier wins while its pass rate is lower by less than
    #       (cost on large - cost on small) / price of a wrong answer.
    # Worked number for a warranty claim, rounded: the tiers are about $0.015 apart and a wrong
    # answer costs $1.50, so the small tier may be at most 0.015 / 1.50 = 1 point worse. It is about
    # 39 points worse.
    rows, cost_table = [], {}
    for name, kind in TYPES.items():
        small, large = stats[name]["small"], stats[name]["large"]
        cost_table[name] = min(ORDER, key=lambda tier: stats[name][tier]["all_in"])
        gap = large["cost"] - small["cost"]
        rows.append([name, " / ".join(per_1k(stats[name][tier]["all_in"]) for tier in ORDER),
                     cost_table[name], per_1k(gap),
                     per_1k((large["pass"] - small["pass"]) * kind["wrong_cost_usd"] - gap),
                     f"{100 * (large['pass'] - small['pass']):.1f} / {100 * gap / kind['wrong_cost_usd']:.1f}"])
    show.table(rows, headers=["task type", "all-in per 1k: small / mid / large", "pick",
                              "too high costs", "too low costs", "gap / break-even (points)"])
    show.note("'too high' and 'too low' compare small with large, per 1,000 requests of that type. A "
              "negative 'too low' means the small tier is the right route, not a mistake.")
    routers = [
        score("form field, cost table", [direct(r, cost_table.get(r["form_type"], "large")) for r in traffic]),
        score("classifier, cost table", [direct(r, cost_table[r["guess"]], classify_cost, classify_seconds)
                                         for r in traffic]),
    ]
    show_policies(routers)
    show.say("""
        The computed table moves booking changes off the small tier and spends more tokens than the
        gut table of step 2 (by form field) to save more than that in wrong answers. The classifier's mistakes still cost more
        than its routing saves. A cheap way to shrink them is a second chance after the answer: a
        cascade.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. A cascade decides after the answer: one real request, then four signals")
    # A cascade needs no guess about the request. It needs a SIGNAL about the answer. First, one
    # request for real: a repair quote on the small model, checked by code against the price list.
    live_cascade(provider)

    # Now at scale, small tier first, large tier on escalation, with four signals:
    #   validation   code checks the answer against facts; free and instant;
    #   confidence   the model reports how sure it is; escalate below a threshold;
    #   self-check   a second small-model call judges the first answer; one more call to pay and
    #                wait for on every request;
    #   rule         "always escalate warranty claims". But a rule that reads only the REQUEST is a
    #                router: apply it before the first call, or you pay the small model for an
    #                answer you already know you will throw away. It is therefore not in the table.
    # A signal has two error rates of its own. CATCHES: of the wrong first answers, the share it
    # escalates. NEEDED: of the escalations, the share where the first answer really was wrong.
    self_check = SIGNALS["self_check"]
    check_cost = pricing.cost_usd(TIERS["small"], input_tokens=self_check["input_tokens"],
                                  cache_read_tokens=PREFIX, output_tokens=self_check["output_tokens"])
    check_seconds = small_speed["first_token_s"] + self_check["output_tokens"] / small_speed["tokens_per_s"]
    signals = [
        ("validation fails", failed_validation, 0.0, 0.0),
        ("confidence < 0.75", lambda r, tier: r["confidence"][tier] < 0.75, 0.0, 0.0),
        ("confidence < 0.85", lambda r, tier: r["confidence"][tier] < 0.85, 0.0, 0.0),
        ("self-check says no", lambda r, tier: not r["self_check"][tier], check_cost, check_seconds),
    ]
    print()
    rows = []
    for name, fires, extra_cost, extra_seconds in signals:
        outcomes = [cascade(r, "small", "large", fires, extra_cost, extra_seconds) for r in traffic]
        s = score(name, outcomes)
        first_wrong = [o for o in outcomes if not o["request"]["ok"]["small"]]
        escalated = [o for o in outcomes if o["escalated"]]
        rows.append([name, pct(s["escalated"]), pct(sum(o["escalated"] for o in first_wrong) / len(first_wrong), 0),
                     pct(sum(not o["request"]["ok"]["small"] for o in escalated) / len(escalated), 0),
                     pct(s["correct"], 2), per_1k(s["cost"]), per_1k(s["all_in"]), f"{s['p95']:.1f}", s["bar"]])
    show.table(rows, headers=["signal (small -> large)", "escal.", "catches", "needed", "correct",
                              "model/1k", "all-in/1k", "p95 s", "bar"])
    show.say("""
        No single signal clears the bar on all traffic. Validation is precise but blind where there
        is nothing to validate. Confidence either misses half the wrong answers or escalates almost
        half of everything. The fix is to decide per task type: a router where the type is known and
        no signal exists, a cascade where a validator does.
    """)
    # HOW TO DECIDE IN GENERAL: for each task type, replay every candidate plan on the labelled set
    # and keep the one with the lowest all-in cost.
    candidates = [("small",), ("mid",), ("large",), ("small", "large"), ("mid", "large")]
    plan, rows = {}, []
    for name, kind in TYPES.items():
        of_type = [r for r in traffic if r["type"] == name]
        scored = {p: score("", [run_plan(r, p) for r in of_type]) for p in candidates}
        plan[name] = min(candidates, key=lambda p: scored[p]["all_in"])
        best_direct = min(candidates[:3], key=lambda p: scored[p]["all_in"])
        rows.append([name, pct(kind["validator_recall"], 0),
                     f"{best_direct[0]} {per_1k(scored[best_direct]['all_in'])}",
                     f"{per_1k(scored[('small', 'large')]['all_in'])} ({pct(scored[('small', 'large')]['escalated'])})",
                     " -> ".join(plan[name])])
    show.table(rows, headers=["task type", "validator catches", "best single tier, all-in/1k",
                              "small -> large, all-in/1k (escal.)", "plan"])
    hybrid = score("router + cascades", [run_plan(r, plan.get(r["form_type"], ("large",))) for r in traffic])
    # The plan was picked on the same requests it is scored on, which flatters it. A fresh sample of
    # traffic is the honest check.
    fresh = score("same plan, fresh traffic",
                  [run_plan(r, plan.get(r["form_type"], ("large",))) for r in make_traffic(4000, seed=15)])
    show_policies([one_tier["large"], hybrid, fresh])
    show.say(f"""
        The combined design clears the bar, costs
        {pct(1 - hybrid['cost'] / one_tier['large']['cost'], 0)} less in tokens than everything-on-large
        and is cheaper all-in. Its median request is fast, because most answers come from the small
        tier. Its p95 is no better: the slow tail is the large tier and the escalations that wait twice.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. When a cascade costs more than the large model alone")
    # Per request, with e the share escalated:
    #       cascade cost = first call + check + e x last call
    # Setting that equal to the last call on its own gives the BREAK-EVEN escalation rate:
    #       e* = 1 - (first call + check) / last call
    # Above e*, the cascade is the dearer design, and slower on every escalated request. The table
    # prices one parts-compatibility request on each pair.
    sample = [r for r in traffic if r["type"] == "parts_compatibility"]

    def mean_cost(model, extra_input=0, output=None):
        return sum(pricing.cost_usd(model, input_tokens=r["input"] + extra_input, cache_read_tokens=PREFIX,
                                    output_tokens=r["output"] if output is None else output)
                   for r in sample) / len(sample)

    # A "judge" check: a model call that reads the request and the answer and writes a short
    # verdict. On the large tier it costs most of a large call.
    judge = {tier: mean_cost(TIERS[tier], extra_input=420, output=40) for tier in ("small", "large")}
    pairs = [("small -> large", TIERS["small"], TIERS["large"], 0.0, "validator in code"),
             ("mid -> large", TIERS["mid"], TIERS["large"], 0.0, "validator in code"),
             ("mid -> large", TIERS["mid"], TIERS["large"], judge["small"], "judge on small"),
             ("mid -> large", TIERS["mid"], TIERS["large"], judge["large"], "judge on large"),
             ("large -> fable", TIERS["large"], "claude-fable-5-2", 0.0, "validator in code")]
    show.table([[name, check, per_1k(mean_cost(first)), per_1k(extra), per_1k(mean_cost(last)),
                 pct(1 - (mean_cost(first) + extra) / mean_cost(last), 0)]
                for name, first, last, extra, check in pairs],
               headers=["cascade", "check", "first call/1k", "check/1k", "last call/1k", "break-even e*"])
    # The team's first cascade for compatibility questions: mid tier first, escalate when confidence
    # is below a threshold, "0.90 to be safe".
    alone = score("", [direct(r, "large") for r in sample])
    rows = []
    for threshold in (0.70, 0.80, 0.85, 0.90, 0.95):
        s = score("", [cascade(r, "mid", "large", lambda r, tier: r["confidence"][tier] < threshold)
                       for r in sample])
        rows.append([f"{threshold:.2f}", pct(s["escalated"]), f"{s['cost'] / alone['cost']:.2f}x",
                     pct(s["correct"]), f"{s['p95']:.1f}",
                     "dearer AND slower than large alone" if s["cost"] > alone["cost"] else ""])
    show.table(rows, headers=["escalate below", "escalated", "cost vs large alone", "correct", "p95 s", ""])
    show.note(f"Large alone on these requests: {pct(alone['correct'])} correct, p95 {alone['p95']:.1f} s. "
              "When the first tier costs half the last one, the break-even is half the traffic.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. What a change of model does to the prompt cache")
    # Steps 1 to 5 billed the 4,000-token prefix as a cache read on every call. That holds only
    # while each tier's cache is WARM. The prompt cache is kept per model: a prefix cached on one
    # model is not a hit on another. An entry lives 5 minutes by default, refreshed each time it is
    # read (a 1-hour lifetime costs a 2x write). So a tier that takes only the escalations goes
    # cold sooner, and a cold call pays the cache WRITE price for the prefix, not the read price.
    request = sample[0]
    warm_call = call_cost(request, "large")
    cold_call = pricing.cost_usd(TIERS["large"], input_tokens=request["input"], cache_write_tokens=PREFIX,
                                 output_tokens=request["output"])
    show.value("one large call, warm", f"${warm_call:.4f}")
    show.value("the same call, cold", f"${cold_call:.4f}  ({cold_call / warm_call:.1f}x)")
    design = [run_plan(r, plan.get(r["form_type"], ("large",))) for r in traffic]
    everything_large = [direct(r, "large") for r in traffic]
    rows = []
    for per_hour in (1000, 250, 60, 20, 6):
        large_cost, large_warm = cost_at_volume(everything_large, per_hour)
        design_cost, design_warm = cost_at_volume(design, per_hour)
        large_1h, _ = cost_at_volume(everything_large, per_hour, large_lifetime="1h")
        design_1h, _ = cost_at_volume(design, per_hour, large_lifetime="1h")
        rows.append([per_hour, f"{pct(large_warm['large'], 0)} / {pct(design_warm['large'], 0)}",
                     f"{per_1k(large_cost)} / {per_1k(design_cost)}", pct(1 - design_cost / large_cost, 0),
                     f"{per_1k(large_1h)} / {per_1k(design_1h)}", pct(1 - design_1h / large_1h, 0)])
    show.note("Each pair is: everything on large / the design of step 4. Costs are per 1,000 requests.")
    show.table(rows, headers=["requests / hour", "large tier warm", "cost, 5-minute cache", "saved",
                              "cost, 1-hour cache on large", "saved"])
    show.say(f"""
        At desk volume nothing changes. On a quieter route the escalation tier goes cold first, and a
        cold call like the one above costs {cold_call / warm_call:.1f} times a warm one. At 60 and 20
        requests an hour the routed design already pays for that while all-large is still mostly warm,
        so the saving shrinks. At 6 an hour both designs are mostly cold: the saving is back, but every
        request is far dearer. A 1-hour cache on the large tier wins back most of the cold-call cost in
        BOTH designs, so compare them with the same lifetime, at the volume of your own route.
    """)
    # The same effect inside ONE conversation. The history grows turn by turn and each model caches
    # only what it has seen. Turns are 90 seconds apart; turns 3 and 8 are hard.
    turns = DESK["conversation"]["turns"]
    first_hard = next(number for number, turn in enumerate(turns, 1) if turn["hard"])
    policies = [("small throughout", lambda number, turn: "small"),
                ("large throughout", lambda number, turn: "large"),
                ("router on every turn", lambda number, turn: "large" if turn["hard"] else "small"),
                ("escalate once, then stay", lambda number, turn: "large" if number >= first_hard else "small")]
    rows = []
    for name, pick in policies:
        total, written = run_conversation(pick)
        rows.append([name, sum(pick(number, turn) == "large" for number, turn in enumerate(turns, 1)),
                     f"{written['small']:,}", f"{written['large']:,}", f"${total:.4f}"])
    show.table(rows, headers=["policy for an 8-turn conversation", "turns on large",
                              "cache writes, small", "cache writes, large", "cost"])
    show.say("""
        The per-turn router uses the large model for two turns and pays MORE than running all eight
        turns on it. Its second visit comes after the 5-minute lifetime, so the large model writes
        the whole history a second time. Route at the start of a conversation where you can; when
        you must escalate mid-way, count one cold turn into the price, and prefer staying on the
        larger model over bouncing.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Roles in an agent: the planner on a larger model, workers on a smaller one")
    # An agent job has roles with very different needs. The weekly invoice check: one planning call
    # decides what to compare and how, twelve workers each read one invoice with its delivery notes,
    # one closing call writes the report. Workers read a lot and decide little. A bad plan spoils
    # all twelve. (Lesson 5.3 builds this pattern; here we only price it. Made-up token counts and
    # pass rates, no caching.)
    rows = []
    for planner, worker in [("large", "large"), ("small", "small"), ("large", "small"),
                            ("large", "mid"), ("small", "large")]:
        job = job_cost(planner, worker)
        rows.append([planner, worker, f"${job['cost']:.3f}", f"{job['right']:.1f} of {DESK['agent_job']['invoices']}",
                     pct(job["workers_share"], 0), f"${job['cost'] / job['right']:.4f}"])
    show.table(rows, headers=["planner + closer", "workers", "cost per job", "invoices right",
                              "workers' share of cost", "cost per right invoice"])
    show.say("""
        With one tier for everything, the workers are nine tenths of the bill. The planner decides
        most of the quality. So the large planner with small workers keeps nearly all of the quality
        for about a ninth of the cost, and the opposite split (last row) pays almost full price for
        the worst result but one.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Guard the router with an eval of its own")
    # The simulator ASSUMED a classifier that is wrong 6% of the time. A real router gets a real
    # test: labelled requests and a gate that looks at ROUTES. A wrong label that leads to the same
    # plan costs little; one that loses the large tier, or the escalation to it, does not. The gate:
    # at least 90% of labels right, and no request sent too low.
    listing = "\n".join(f"{case['id']}: {case['text']}" for case in EVAL_CASES)
    # In production each request is classified on its own. Here one call labels all 24, so the eval
    # costs one small request. Its max_tokens, again, leaves room for thinking.
    reply = chat([{"role": "user", "content": "Messages:\n" + listing + "\nLabel every message."}],
                 system=CLASSIFIER_SYSTEM, output_schema=LABEL_SCHEMA, max_tokens=4000, effort="low",
                 offline=RECORDED_LABELS, **({"model": TIERS["small"]} if provider == "claude" else {}))
    labels = parse_labels(reply.text)
    if sum(label == "unknown" for label in labels.values()) > len(labels) / 2:
        show.note("Most labels could not be read from the reply (cut off, or in another shape, as a local "
                  "model may do). Using the recorded reply so the step can continue.")
        labels = parse_labels(RECORDED_LABELS)
    keyword_labels = {case["id"]: keyword_route(case["text"]) for case in EVAL_CASES}
    # THE GUARD: a second, independent signal that can only push a request UP. If the keyword router
    # sees a high-stakes type, the request goes large whatever the classifier said.
    high_stakes = {name for name in TYPES if plan[name][0] == "large"}
    guarded = {case_id: keyword_labels[case_id] if keyword_labels[case_id] in high_stakes else label
               for case_id, label in labels.items()}
    rows = []
    for name, router_labels in [("keywords only", keyword_labels), ("classifier", labels),
                                ("classifier + keyword guard", guarded)]:
        result = route_errors(router_labels, plan)
        passed = result["accuracy"] >= 0.90 and not result["under"]
        rows.append([name, f"{result['right']}/{len(EVAL_CASES)}", ", ".join(result["under"]) or "none",
                     ", ".join(result["over"]) or "none", "pass" if passed else "FAIL"])
    show.table(rows, headers=["router", "labels right", "sent too low", "sent too high", "gate"])
    missed = route_errors(labels, plan)["under"]
    for case in (case for case in EVAL_CASES if case["id"] in missed):
        # What the wrong plan loses: replay both plans on this type's requests.
        of_type = [r for r in traffic if r["type"] == case["type"]]
        own, sent = (score("", [run_plan(r, plan[kind]) for r in of_type])["correct"]
                     for kind in (case["type"], labels[case["id"]]))
        show.note(f"{case['id']} ({case['type']}, labelled {labels[case['id']]}): \"{case['text']}\" 1,000 such "
                  f"requests on that plan cost about {per_1k((own - sent) * TYPES[case['type']]['wrong_cost_usd'])} "
                  "more in expected wrong answers.")
    # The reply is a real one on a live back end, so the reading depends on it.
    after_guard = route_errors(guarded, plan)
    if not missed:
        show.say(f"""
            This reply sent nothing too low. The guard changes no miss here and sends
            {len(after_guard['over'])} request(s) too high, the direction step 3 showed is cheap. It is
            there for the day the classifier does miss one.
        """)
    else:
        tail = ("The guard did not catch every one of them: its keywords are a second signal, not a guarantee."
                if after_guard["under"] else "The guard buys that back for the price of a few sent too "
                "high, which step 3 showed is the cheap direction.")
        show.say(f"""
            Read the gate column with the two before it. A router can have the most labels right and
            still fail: a single request sent too low is enough. {tail}
        """)
    show.note("Every miss found in production becomes a new case in this file, and the gate runs before any "
              "change to the router's prompt, model or table ships (lesson 7.4).")

    # ------------------------------------------------------------------ 9 --
    show.step("9. Watch the escalation rate")
    # The escalation rate is the one number a cascade reports for free on every request, and it
    # moves when anything behind it moves: the traffic mix, the small model, the prompt, the
    # validator. Take a baseline, put a band around it (3 standard errors of a share: 3 x
    # sqrt(p(1-p)/n)), and alarm in BOTH directions. The repair-quote route over 14 simulated days:
    monitoring = DESK["monitoring"]
    per_day, baseline_days = monitoring["requests_per_day"], monitoring["baseline_days"]
    days = []
    for day in range(1, 15):
        change = {}
        if day >= 9:        # a new price list: the small model's quotes fail more often
            change["pass"] = dict(TYPES["repair_quote"]["pass"], small=monitoring["day_9_small_pass"])
        if day >= 12:       # a deploy breaks the validator: it now accepts everything
            change.update(validator_recall=0.0, validator_false_alarm=0.0)
        day_traffic = make_traffic(per_day, seed=900 + day, only="repair_quote", change=change)
        days.append(score("", [run_plan(r, ("small", "large")) for r in day_traffic]))
    baseline = sum(d["escalated"] for d in days[:baseline_days]) / baseline_days
    margin = 3 * math.sqrt(baseline * (1 - baseline) / per_day)
    show.value("baseline, days 1-7", f"{pct(baseline)} escalated, band {pct(baseline - margin)} to {pct(baseline + margin)}")
    rows = []
    for day, d in enumerate(days[baseline_days:], baseline_days + 1):
        alarm = "HIGH" if d["escalated"] > baseline + margin else "LOW" if d["escalated"] < baseline - margin else ""
        rows.append([day, pct(d["escalated"]), alarm, per_1k(d["cost"]), pct(d["correct"])])
    show.table(rows, headers=["day", "escalated", "alarm", "model/1k", "correct (simulator only)"])
    show.say("""
        HIGH from day 9: the cascade still works, it just costs 1.7 to 2 times as much as on day 8,
        and someone should ask why the small model started failing. LOW from day 12 is the dangerous
        one. Cost falls, latency improves, every dashboard looks better, and the share of correct
        answers has collapsed because the signal died. The last column exists only in a simulator;
        in production you get it by grading a sample of live answers (lesson 13.5).
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same ideas in Claude's products")
    # THE LADDER. Four current tiers; the route is the `model` field of a request.
    show.table([[p.model, f"${p.input:.2f} / ${p.output:.2f}", f"${p.cache_read:.2f}",
                 f"{p.output / pricing.MODELS[TIERS['small']].output:.0f}x"]
                for p in sorted(pricing.MODELS.values(), key=lambda p: p.output)],
               headers=["model", "input / output per MTok", "cache read", "output price vs smallest"])
    haiku = pricing.MODELS[TIERS["small"]]
    show.note(f"Snapshot of {pricing.PRICE_SNAPSHOT} from lab/pricing.py. {haiku.model} has a second rate "
              f"card above {haiku.long_prompt_over:,} prompt tokens (${haiku.long_input:.2f} / "
              f"${haiku.long_output:.2f}), so a router that sends long prompts down must price that.")
    # A ROUTE IS A MODEL PLUS ITS SETTINGS. The API default for effort differs by model (medium on
    # Opus 5.5 and Haiku 5.5, high on Sonnet 5.5 and Fable 5.2), so a request that only swaps
    # `model` can change effort without saying so: Haiku 5.5 to Sonnet 5.5 goes from medium to high.
    # Set output_config.effort on every route. Effort is also the alternative to switching: the docs
    # advise sweeping effort on one model before adding a second, and describe a cascade on effort
    # alone (run at low, re-run the failures at high) for outputs that can be checked. For the
    # cache, price it like a model switch: the docs say to treat a change of top-level effort as
    # invalidating the whole cache. Inside a conversation, per-message effort (beta; a message with
    # role "system", on models that support it) keeps the cached prefix.
    #
    # Caching is opt-in on the Messages API: without cache_control nothing is cached, and every
    # prefix in this lesson would be billed as plain input. The escalation asks for the 1-hour
    # lifetime that step 6 priced.
    question = [{"role": "user", "content": QUOTE_REQUEST}]

    def prefix(**lifetime):
        return [{"type": "text", "text": "<the shared prefix>",
                 "cache_control": {"type": "ephemeral", **lifetime}}]

    show.data({"first attempt": claude_request(question, system=prefix(), model=TIERS["small"],
                                               effort="low", max_tokens=4000),
               "escalation": claude_request(question, system=prefix(ttl="1h"), model=TIERS["large"],
                                            effort="medium", max_tokens=4000)},
              "a cascade as two requests (not sent)")
    # THE CACHE. Per model, as step 6 priced it; the four models above share a 512-token minimum
    # cacheable prefix. When a conversation moves to another model, keep sending the whole history
    # unchanged: thinking blocks the new model cannot read are dropped by the API for that request,
    # with no error.
    #
    # ROLES. In Claude Code a subagent file sets its own tier and effort in its frontmatter: `model`
    # takes sonnet, opus, haiku, fable, a full model id or inherit (the default is the parent
    # conversation's model), and `effort` takes low to max. The environment variable
    # CLAUDE_CODE_SUBAGENT_MODEL applies when neither the call nor the definition names a model. The
    # `opusplan` model setting plans on Opus and executes on Sonnet, and each toggle is a model
    # switch with a fresh cache. The Agent SDK's AgentDefinition has the same `model` field; in
    # Managed Agents each agent of a multiagent setup has its own model.
    for line in ["---", "name: invoice-reader", "description: Checks one supplier invoice against its delivery notes.",
                 "tools: Read, Grep", "model: haiku", "effort: low", "---",
                 "You check one invoice. Report every line that does not match."]:
        print("    " + line)
    print()
    show.note("Above: .claude/agents/invoice-reader.md, the small worker of step 7 as a Claude Code subagent.")
    # THE ADVISOR TOOL (beta) is a cascade the model runs itself. The EXECUTOR, a smaller model,
    # does the work and decides when to consult the ADVISOR, a model at least as capable, inside one
    # request. Advisor tokens are billed at the advisor's rates and are NOT in the top-level usage
    # numbers: price the request from usage.iterations. In Claude Code the same pairing is /advisor,
    # the advisorModel setting or the --advisor flag; in Managed Agents it is "advisor" in the
    # agent's multiagent block. It suits long agent tasks with a few hard decisions; the docs call
    # it a weaker fit for single-turn questions, which is most of this desk's traffic.
    show.data({"model": TIERS["mid"], "max_tokens": 4000, "betas": ["advisor-tool-2026-03-01"],
               "tools": [{"type": "advisor_20260301", "name": "advisor", "model": TIERS["large"], "max_uses": 2}],
               "messages": [{"role": "user", "content": "<check these 12 invoices and write the report>"}]},
              "client.beta.messages.create(...) with an advisor (not sent)")
    recorded = [{"type": "message", "input_tokens": 1500, "cache_read_input_tokens": 4000, "output_tokens": 90},
                {"type": "advisor_message", "model": TIERS["large"], "input_tokens": 5700, "output_tokens": 1600},
                {"type": "message", "input_tokens": 2300, "cache_read_input_tokens": 4000, "output_tokens": 550}]
    costs = [pricing.cost_of_usage(step.get("model", TIERS["mid"]), step) for step in recorded]
    show.note(f"RECORDED EXAMPLE of usage.iterations (illustrative, not a measurement): message "
              f"${costs[0]:.4f}, advisor_message ${costs[1]:.4f}, message ${costs[2]:.4f}. One consultation "
              f"is {pct(costs[1] / sum(costs), 0)} of the cost, so measure how often the executor consults. "
              "The docs say an advisor can help only when it is consulted, and report executors that "
              "rarely or never did. They also tell you to price the stronger model alone at low effort first.")

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure in your own system")
    show.table([
        ["share of requests per tier", "the `model` of every reply", "the routing mix; drifts with traffic"],
        ["escalation rate per route", "second calls / first calls", "band and alarm, high AND low (step 9)"],
        ["signal quality", "graded sample: catches, needed", "a signal that stopped catching is silent"],
        ["cost per request and all-in", "usage x price, plus wrong answers", "the number the plan was chosen on"],
        ["p50 and p95 latency per route", "request timing", "escalations live in the tail (lesson 14.4)"],
        ["cache read share per model", "usage cache fields", "a cold escalation tier (step 6, lesson 11.3)"],
        ["router eval result", "labelled cases, routes not labels", "gate for every router change (step 8)"],
        ["pass rate per tier and task type", "rerun the labelled set", "after any model release or price change"],
    ], headers=["measure", "from", "why"])

    show.takeaways([
        "A router decides before the answer and its mistakes are silent; a cascade decides after "
        "and pays twice on every escalation. Use a router where the task type is known, a cascade "
        "where code can check the answer.",
        "Sent too high costs the price gap. Sent too low costs wrong answers. Pick the tier with the "
        "lowest all-in cost per task type, not the lowest token price.",
        "A cascade breaks even at e* = 1 - (first call + check) / last call. A cautious threshold or "
        "a judge on the large model can push it past that.",
        "The prompt cache is per model. A tier that sees little traffic, or a model switch inside a "
        "conversation, pays the write price: route per conversation and price escalations cold.",
        "In an agent, the planner sets the quality and the workers set the bill. Put the tiers there.",
        "Test the router like any classifier, gate on routes sent too low, and alarm on the "
        "escalation rate in both directions.",
    ])

    # TRY THIS
    # --------
    # 1. In data/02_desk_traffic.json, set "wrong_cost_usd" of warranty_claim to 0.05. Step 3 now
    #    picks a smaller tier for it: the route follows the price of a mistake, not the difficulty
    #    of the task.
    # 2. Raise "validator_recall" of parts_compatibility from 0.35 to 0.95 (a real fit table
    #    checked in code). Watch its plan in step 4 change from the large tier to a cascade, and
    #    the token saving grow.
    # 3. In step 5, add this row to `pairs`. How much of the cascade's saving does a large-model
    #    judge on every request take back?
    #    ("small -> large", TIERS["small"], TIERS["large"], judge["large"], "judge on large")
    # 4. Set "seconds_between_turns" in the conversation to 40. The large model's cache now
    #    survives between its two visits: compare the per-turn router with step 6 as printed, and
    #    note which assumption decided the ranking.


if __name__ == "__main__":
    run_lesson(main)
