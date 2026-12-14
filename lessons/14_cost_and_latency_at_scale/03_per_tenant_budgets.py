"""
Lesson 14.3: Per-tenant budgets - attribute every dollar, enforce a limit, degrade gracefully

WHAT YOU WILL LEARN
-------------------
* How to turn one provider invoice into a cost per tenant, per feature and per
  user from usage records, with cache writes, cache reads and batch work at
  their own prices, and how to check the result against the provider's report.
* Who pays for a shared cost such as a cached prefix that every tenant reads,
  and what one workspace per tenant does to that cache.
* How a budget ledger works: estimate before the request, reserve, settle with
  the real usage afterwards, and why a check without a reservation overshoots.
* How to replace a cliff with a ladder (warn, smaller model, shorter output,
  queue to batch, block), what the user sees at each step, and why a monthly
  budget also needs a speed limit against a runaway script.

WHY IT MATTERS
--------------
Spoke & Sprocket sells its service-desk assistant to five partner bike shops
for a flat monthly price. All five share one Claude account, so the provider
sends one invoice. In June one shop's own integration got stuck in a retry
loop for an hour after midnight and spent more than two months of that shop's
model budget. Nobody noticed until the invoice. A second shop simply grew, and
by the last week it was costing more than planned without anyone having
decided that. A third, the smallest, was quietly paying for a cache that all
five use. None of this is visible in a total. This lesson replays that month
through several gateway designs so you can see, in dollars, what each one
would have allowed.

HOW TO RUN
----------
    python run.py 14.3                    steps 1-6 and 8-11 are arithmetic on a recorded log; step 7 asks your local model
    python run.py 14.3 --offline          scripted reply in step 7, the same output every run
    python run.py 14.3 --provider claude  step 7 makes one small Claude call

The usage log, the tenants, the budgets and the provider report are made up for
this lesson. They are not measurements of Claude. Prices come from
lab/pricing.py. Lesson 1.6 reads one usage log for cost drivers, lesson 10.3
shares a RATE limit between tenants, lesson 11.3 monitors spend, lesson 14.1
forecasts it. This lesson is about attributing and limiting MONEY per tenant.

WORDS USED
----------
tenant          one customer of a shared system; here a partner bike shop.
attribution     deciding which tenant, feature and user caused each dollar.
meter           one token count of a reply's `usage` (input, cache write, cache read, output).
shared cost     spend that serves several tenants at once, such as a cached prefix.
ledger          your own running record of what each tenant has spent and has in flight.
estimate        what a request is expected to cost, worked out before it is sent.
reservation     an estimate held against the budget while the request is in flight.
settle          replace the reservation with the real cost once the usage is known.
soft limit      a threshold that changes the service (a warning, a cheaper mode).
hard limit      the threshold past which no new spend is allowed.
ladder          the ordered list of soft limits that ends in the hard limit.
runaway         a script or agent that keeps sending requests without a person deciding to.
fail open       when the ledger cannot be reached, let requests through unchecked.
fail closed     when the ledger cannot be reached, refuse requests.
workspace       a division of a Claude Console organization with its own keys and limits.
"""

import csv
import json
import re
import statistics
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (product facts in this lesson come from these pages, read in December 2026)
# -------
# https://platform.claude.com/docs/en/manage-claude/workspaces
# https://platform.claude.com/docs/en/manage-claude/api-keys           (key scope, workspace header)
# https://platform.claude.com/docs/en/api/rate-limits                  (spend limits and their errors)
# https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api
# https://platform.claude.com/docs/en/manage-claude/spend-limits-api   (Claude Enterprise members only)
# https://platform.claude.com/docs/en/manage-claude/rate-limits-api    (workspace rate limits from code)
# https://platform.claude.com/docs/en/manage-claude/user-profiles/attribute-requests  and  /how-user-profiles-work
# https://platform.claude.com/docs/en/api/messages/create              (`metadata.user_id`, `usage`)
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching (lifetimes, workspace isolation)
# https://platform.claude.com/docs/en/build-with-claude/batch-processing
# https://platform.claude.com/docs/en/build-with-claude/task-budgets
# https://platform.claude.com/docs/en/build-with-claude/thinking       (thinking counts toward max_tokens)
# https://platform.claude.com/docs/en/build-with-claude/token-counting (the count is an estimate)
# https://platform.claude.com/docs/en/api/overview                     (required request headers)
# https://platform.claude.com/docs/en/managed-agents/budgets
# https://code.claude.com/docs/en/agent-sdk/agent-loop  and  /cli-reference  (max_budget_usd)
# https://code.claude.com/docs/en/prompt-caching                       (each model has its own cache)
# Prices come from lab/pricing.py, never from this file. The model ids in the
# recorded data files must be keys of pricing.MODELS; the check below says so.

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_14_3"       # files this lesson writes at run time

CONFIG = json.loads((DATA / "03_tenants.json").read_text(encoding="utf-8"))
REPORT = json.loads((DATA / "03_cost_report.json").read_text(encoding="utf-8"))
TENANTS, FEATURES, LADDER = CONFIG["tenants"], CONFIG["features"], CONFIG["ladder"]
BUDGET = {tenant: facts["budget_usd"] for tenant, facts in TENANTS.items()}
SMALLER, ECONOMY_CAP = CONFIG["smaller_model"], CONFIG["economy_output_cap"]
GUARDS, OUTAGE = CONFIG["guards"], CONFIG["outage"]
PREFIX = FEATURES["desk_chat"]["shared_prefix_tokens"]
assert {f["model"] for f in FEATURES.values()} | set(SMALLER) | set(SMALLER.values()) <= set(pricing.MODELS)
assert LADDER == sorted(LADDER, key=lambda rung: rung["from_share"]), "the rungs of the ladder must ascend"

# SIMULATED TIME. The log counts minutes from the start of the month. Three
# durations are assumptions of this replay, not facts about any service:
CACHE_TTL_MIN = 60        # the shared prefix is cached with the 1-hour lifetime
SETTLE_MIN = 2            # a real-time request is "in flight" this long before its usage is known
BATCH_SETTLE_MIN = 60     # a request queued to batch reports its usage this much later


def usd(amount, places=2):
    return f"${amount:,.{places}f}"


def pct(share):
    return f"{100 * share:.0f}%"


def clock(minute):
    """Minute of the month -> 'day 17 00:42'."""
    day, rest = divmod(minute, 1440)
    return f"day {day + 1} {rest // 60:02d}:{rest % 60:02d}"


def load_log():
    """One row per request, as the gateway logged it from each reply's `usage`."""
    with open(DATA / "03_usage_log.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for field in ("minute", "input", "cache_write_1h", "cache_read", "output", "batch"):
            row[field] = int(row[field])
    return rows


# --------------------------------------------------------------------------- #
# Pricing one usage record (steps 1 to 3)
# --------------------------------------------------------------------------- #

def price(r):
    """List-price cost of one record, meter by meter.

    Four meters, four prices: uncached input, cache write (here the 1-hour
    kind, twice the input price), cache read (a small fraction of it) and
    output. A batch request pays half on every meter."""
    return pricing.cost_usd(r["model"], input_tokens=r["input"], cache_write_1h_tokens=r["cache_write_1h"],
                            cache_read_tokens=r["cache_read"], output_tokens=r["output"], batch=bool(r["batch"]))


def shortcut_price(r):
    """The tempting shortcut: every prompt token at the plain input price, no batch discount."""
    return pricing.cost_usd(r["model"], input_tokens=r["input"] + r["cache_write_1h"] + r["cache_read"],
                            output_tokens=r["output"])


def prefix_cost(chats, group):
    """Replay the cache rule for the shared prefix and price it per tenant.

    `group(record)` names the cache a request can read. One group for everybody
    is a shared workspace; one group per tenant is a workspace per tenant. The
    rule of this replay: a request within CACHE_TTL_MIN of the last use of its
    cache reads the prefix, and the read restarts the lifetime; otherwise it
    writes the prefix. (Measure your own read ratio; lesson 11.3 shows how.)"""
    last_use, cost, writes = {}, Counter(), Counter()
    for r in chats:
        key = group(r)
        hit = key in last_use and r["minute"] - last_use[key] <= CACHE_TTL_MIN
        last_use[key] = r["minute"]
        meters = {"cache_read_tokens": PREFIX} if hit else {"cache_write_1h_tokens": PREFIX}
        cost[r["tenant"]] += pricing.cost_usd(r["model"], **meters)
        writes[r["tenant"]] += 0 if hit else 1
    return cost, writes


# --------------------------------------------------------------------------- #
# The gateway: estimate, decide, reserve, settle (steps 4 to 8)
# --------------------------------------------------------------------------- #

def estimate(r, mode, p95):
    """What a request may cost, BEFORE it is sent.

    The gateway knows the model, the prompt size and whether the request goes
    to batch. It does not know the output length, nor whether the shared prefix
    will be a cache read or a write. Two ways to fill those gaps:
      worst    output = max_tokens, prefix = a cache write. Never too low here.
      typical  output = the 95th percentile seen on this feature, prefix = a read.
    "Here" matters: this replay knows the exact input count. A real gateway
    counts the input tokens beforehand, and that count is itself an estimate,
    so add a small margin, and any per-use tool charges (web searches)."""
    prefix = r["cache_write_1h"] + r["cache_read"]
    ceiling = r.get("max_tokens", FEATURES[r["feature"]]["max_tokens"])
    if mode == "worst":
        return pricing.cost_usd(r["model"], input_tokens=r["input"], cache_write_1h_tokens=prefix,
                                output_tokens=ceiling, batch=bool(r["batch"]))
    return pricing.cost_usd(r["model"], input_tokens=r["input"], cache_read_tokens=prefix,
                            output_tokens=min(ceiling, p95[r["feature"]]), batch=bool(r["batch"]))


def tier_at(share):
    """The highest rung of the ladder whose threshold this share of the budget has reached."""
    return [rung["tier"] for rung in LADDER if share >= rung["from_share"]][-1]


def shape(r, tier):
    """The request as the gateway would send it on this rung of the ladder.

    A simulation of three levers. Smaller model: the same token counts at the
    next tier's prices. Real counts differ; each model has its own prompt
    cache, so the first request moved down writes the prefix again, which this
    replay ignores; and the answer may be worse, which is a question for an
    eval (lessons 7.4 and 14.2). Shorter output: the prompt asks for a short
    answer and max_tokens drops to a low ceiling; max_tokens alone would only
    cut the reply off. Queue to batch: half price, and the answer arrives
    later instead of now.

    ECONOMY_CAP is NOT a max_tokens value to copy. It stands for the whole
    billed output of this simulation. On these models thinking is on by
    default and its tokens count toward max_tokens, so a ceiling this low can
    be used up before the visible answer is finished. On a real system lower
    the effort first, and leave room for thinking in the ceiling."""
    if tier in ("normal", "warn"):
        return r
    shaped = dict(r, model=SMALLER[r["model"]])
    if tier != "smaller_model":
        shaped["max_tokens"] = ECONOMY_CAP
        shaped["output"] = min(r["output"], ECONOMY_CAP)
        if FEATURES[r["feature"]]["deferrable"]:
            shaped["batch"] = 1
    return shaped


def replay(log, p95, *, gate, estimator="typical", ladder=False, guards=False):
    """Replay the recorded month through one gateway design.

    gate      "nightly"   no check per request; a job at 06:00 disables tenants over budget
              "postpaid"  admit while the BOOKED spend is under the budget
              "reserve"   admit only if booked + reserved + this estimate fits
    ladder    apply the soft limits of data/03_tenants.json on the way to the hard limit
    guards    also apply the hourly speed limit of step 8

    Returns {tenant: state}. state["trail"] has one (record, tier, cost) per
    request, with cost None when the request was refused."""
    state = {t: {"spent": 0.0, "reserved": 0.0, "pending": [], "disabled": False, "trail": [], "first": {},
                 "late": 0, "early": 0, "peak_hold": 0.0, "window": [], "suspended": {}} for t in TENANTS}

    def settle(s, now):
        # SETTLE: the reply is back and `usage` is known. Release the
        # reservation and book the real cost. A reservation that is never
        # settled (a crash, a dropped connection) blocks budget for ever, so a
        # real ledger gives each one an expiry.
        for item in [p for p in s["pending"] if p[0] <= now]:
            s["pending"].remove(item)
            s["reserved"] -= item[1]
            s["spent"] += item[2]

    next_job = 6 * 60
    for r in log:
        now = r["minute"]
        while gate == "nightly" and now >= next_job:
            for t, s in state.items():
                settle(s, next_job)
                s["disabled"] = s["spent"] >= BUDGET[t]
            next_job += 1440
        s, budget = state[r["tenant"]], BUDGET[r["tenant"]]
        settle(s, now)
        in_flight = sum(p[2] for p in s["pending"])            # the truth the gateway cannot see yet
        held = s["spent"] + s["reserved"]
        tier = tier_at(held / budget) if ladder else "normal"
        s["first"].setdefault(tier, (now, s["spent"]))         # what is BOOKED when the rung is reached
        shaped = shape(r, tier)
        est = estimate(shaped, estimator, p95) if gate == "reserve" else 0.0
        cost = price(shaped)
        if gate == "nightly":
            admit = not s["disabled"]
        elif gate == "postpaid":
            admit = s["spent"] < budget
        else:
            admit = tier != "blocked" and held + est <= budget
        if admit and guards:
            # SPEED LIMIT: dollars admitted for this tenant in the last hour. Over
            # the cap, the user who spent most of that hour is suspended until a
            # person clears it; everybody else in the shop carries on.
            s["window"] = [w for w in s["window"] if w[0] > now - 60]
            if r["user"] in s["suspended"]:
                admit = False
            elif sum(w[1] for w in s["window"]) + est > GUARDS["hourly_share_of_budget"] * budget:
                by_user = Counter({r["user"]: est})
                for _, amount, user in s["window"]:
                    by_user[user] += amount
                culprit = by_user.most_common(1)[0][0]
                s["suspended"][culprit] = now
                s["window"] = [w for w in s["window"] if w[2] != culprit]
                admit = culprit != r["user"]
            if admit:
                s["window"].append((now, est, r["user"]))
        if not admit:
            s["early"] += s["spent"] + in_flight + cost <= budget       # refused, yet it would have fitted
            s["trail"].append((r, tier, None))
            continue
        s["late"] += s["spent"] + in_flight >= budget                   # admitted, yet the budget was gone
        s["pending"].append((now + (BATCH_SETTLE_MIN if shaped["batch"] else SETTLE_MIN), est, cost))
        s["reserved"] += est
        s["peak_hold"] = max(s["peak_hold"], s["reserved"])
        s["trail"].append((r, tier, cost))
    for s in state.values():
        settle(s, float("inf"))
    return state


def served(s, tiers=None):
    return [x for x in s["trail"] if x[2] is not None and (tiers is None or x[1] in tiers)]


def refused(s):
    return [x for x in s["trail"] if x[2] is None]


# --------------------------------------------------------------------------- #
# Step 7: a model drafts the notices, code checks every figure
# --------------------------------------------------------------------------- #

NOTICE_SCHEMA = {
    "type": "object",
    "properties": {"notices": {"type": "array", "items": {
        "type": "object",
        "properties": {"tier": {"type": "string"}, "text": {"type": "string"}},
        "required": ["tier", "text"], "additionalProperties": False}}},
    "required": ["notices"],
    "additionalProperties": False,
}
NOTICE_SYSTEM = (
    "You write short notices for the admin of a bike shop that uses the Spoke & Sprocket "
    "service-desk assistant. Use only the figures you are given and copy them exactly. Calm, "
    "plain words, no blame. Answer only with the JSON the schema asks for."
)


def parse_notices(text):
    """{tier: text} from the model's reply; {} when it is not usable JSON.

    A local model may wrap the JSON in prose or return another shape. Nothing
    here may raise: a missing notice falls back to the template."""
    try:
        found = json.loads(text[text.index("{"):text.rindex("}") + 1])
        return {str(n["tier"]): str(n["text"]) for n in found["notices"] if isinstance(n, dict)}
    except (ValueError, KeyError, TypeError):
        return {}


MONEY = r"\$\s?(\d[\d,]*(?:\.\d+)?)"        # one dollar amount; it replaces USD in the patterns below
ROLES = (
    ("spent_usd", r"\b(?:used|spent)\s+(?:so far:?\s+)?USD"),
    ("spent_usd", r"USD\s+(?:used|spent)\b"),
    ("budget_usd", r"\bof\s+(?:its|your|the|their|a)\s+(?:monthly\s+)?USD"),
    ("left_usd", r"USD\s+(?:is\s+)?(?:left|remaining|remains)\b"),
)


def check_notice(text, fact, resets):
    """Problems with one notice; an empty list means it may be sent.

    A notice about money that states a wrong amount is worse than no notice.
    So every dollar amount in the text must be one of the ledger's own
    figures, the spend, the budget and the reset date must be stated, and an
    amount that is CALLED spent, budget or left must be that figure: "used
    $12.25 of its $8.58" contains only ledger figures and is still wrong. So is
    "budget exceeded" while money is left. The patterns cover common wordings,
    not every one, so read a sample too."""
    problems = []
    allowed = (fact["spent_usd"], fact["budget_usd"], fact["left_usd"])
    plain = re.sub(r"[*_]", "", text)                      # a model may put figures in bold

    def figures(pattern):
        found = re.findall(pattern.replace("USD", MONEY), plain, re.IGNORECASE)
        return [float(a.replace(",", "")) for a in found]

    amounts = figures("USD")
    for amount in amounts:
        if not any(abs(amount - ok) < 0.005 for ok in allowed):
            problems.append(f"it states {usd(amount)}, which is not a ledger figure")
    for name, key in (("spend", "spent_usd"), ("budget", "budget_usd")):
        if not any(abs(amount - fact[key]) < 0.005 for amount in amounts):
            problems.append(f"it does not state the {name}")
    if not problems:
        for key, pattern in ROLES:
            if any(abs(amount - fact[key]) >= 0.005 for amount in figures(pattern)):
                problems.append(f"it gives the wrong amount as {key}")
    if fact["left_usd"] > 0 and re.search(r"exceeded|over budget|" + MONEY + r"\s+over\b", plain, re.IGNORECASE):
        problems.append("it says the budget is exceeded, and it is not")
    if resets.split(",")[0].lower() not in text.lower():
        problems.append("it does not say when the budget resets")
    if len(text) > 420:
        problems.append("it is too long for a banner")
    return problems


def template_notice(fact, resets):
    return (f"{fact['shop']} has used {usd(fact['spent_usd'])} of its {usd(fact['budget_usd'])} assistant "
            f"budget for the month. Now: {fact['what_changes']}. The budget resets on {resets}. "
            "An admin can raise it under Settings > Billing.")


def draft_notices(facts, resets):
    """One chat() call writes all notices; returns ({tier: text}, {tier: who wrote it})."""
    prompt = ("Write one notice per entry in `tiers`. Each notice: at most 60 words; state spent_usd and "
              "budget_usd as dollar amounts exactly as given; say what changes for staff; say that the "
              f"budget resets on {resets}; say an admin can raise it under Settings > Billing.\n\n"
              + json.dumps({"tiers": facts}, indent=1))

    def scripted(_request):
        # OFFLINE: the scripted reply is correct except for ONE planted mistake
        # (the economy notice states a budget the ledger never had), so the
        # check below has something to catch.
        notices = []
        for fact in facts:
            budget = 15.0 if fact["tier"] == "economy" else fact["budget_usd"]
            notices.append({"tier": fact["tier"], "text": (
                f"{fact['shop']} has now used {usd(fact['spent_usd'])} of its {usd(budget)} monthly "
                f"assistant budget. From here on: {fact['what_changes']}. The budget resets on {resets}; "
                "an admin can raise it sooner under Settings > Billing.")})
        return json.dumps({"notices": notices})

    reply = chat([{"role": "user", "content": prompt}], system=NOTICE_SYSTEM, max_tokens=900, effort="low",
                 output_schema=NOTICE_SCHEMA, offline=scripted)
    drafted = parse_notices(reply.text)
    texts, sources = {}, {}
    for fact in facts:
        text = drafted.get(fact["tier"], "")
        problems = check_notice(text, fact, resets) if text else ["no usable notice in the reply"]
        texts[fact["tier"]] = template_notice(fact, resets) if problems else text
        sources[fact["tier"]] = "the template, because " + "; ".join(problems) if problems else "the model"
    return texts, sources


def main() -> None:
    show.title("Lesson 14.3: Per-tenant budgets")
    log = load_log()
    spend, requests = Counter(), Counter()
    for r in log:
        r["cost"] = price(r)
        spend[r["tenant"]] += r["cost"]
        requests[r["tenant"]] += 1
    month, resets = CONFIG["month"]["name"], CONFIG["month"]["resets"]

    # ------------------------------------------------------------------ 1 --
    show.step("1. One invoice, five shops: the splits that need no data")
    # The provider's cost report (a recorded example, data/03_cost_report.json)
    # gives a total. Amounts in that report are decimal STRINGS in cents, so
    # they are parsed as decimals and divided by 100.
    reported = {row["group"]["api_key_id"]: row["cost"] for row in REPORT["data"]}
    invoice = sum(float(Decimal(cost["amount"]) / 100) for cost in reported.values())
    show.value("invoice for " + month, f"{usd(invoice)}  (made-up data, list prices from lab/pricing.py)")
    # Two splits need nothing but the total and a request counter. Both are
    # wrong in a way that matters: they decide which shop looks unprofitable.
    rows = []
    for t, facts in TENANTS.items():
        rows.append([facts["name"], requests[t], usd(invoice / len(TENANTS)),
                     usd(invoice * requests[t] / len(log)), usd(spend[t])])
    show.table(rows, headers=["shop", "requests", "equal split", "by request count", "from usage records"])
    worst = max(TENANTS, key=lambda t: (invoice / len(TENANTS)) / spend[t])
    dearest, cheapest = max(r["cost"] for r in log), min(r["cost"] for r in log)
    show.say(f"""
        The last column is what steps 2 and 3 build. Against it, the equal split
        charges {TENANTS[worst]['name']} {(invoice / len(TENANTS)) / spend[worst]:.1f} times
        what it caused. The request count is no better, because requests are not
        alike: the dearest one in this log cost {usd(dearest, 3)} (a long quote on the
        large model) and the cheapest {usd(cheapest, 5)} (a part number on the small
        one), a factor of {dearest / cheapest:,.0f}.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Attribute from usage records: tenant, feature, user - then reconcile")
    # TAG AT THE GATEWAY. The reply's `usage` says how many tokens of each kind;
    # it does not say whose they were. The gateway knows the tenant, the feature
    # and the user when it sends the request, so it writes those next to the
    # usage. Whether a request went through batch is on the record too (a
    # reply's `usage.service_tier` reads standard, priority or batch).
    #
    # RECONCILE. Your ledger is a calculation; the provider's report is the
    # reference. Compare them per key with a stated tolerance. Here each shop
    # has its own API key, so the report can group by key. Two traps:
    #   which amount   `amount` is after discounts and before credits;
    #                  `list_amount` is at list prices. This ledger uses list
    #                  prices, so it is compared with `list_amount`. With a
    #                  negotiated discount, `amount` would flag every shop.
    #   when           wait at least a day after the period ends, then run the
    #                  comparison again later: values can change, and the
    #                  documentation gives no date after which they are final.
    owner = {facts["api_key_id"]: t for t, facts in TENANTS.items()}
    shortcut = Counter()
    for r in log:
        shortcut[r["tenant"]] += shortcut_price(r)
    tolerance, rows, unowned = CONFIG["reconcile_tolerance"], [], 0.0
    drifted = {}
    for key, cost in reported.items():
        t, amount = owner.get(key), float(Decimal(cost["list_amount"]) / 100)
        if t is None:
            unowned += float(Decimal(cost["amount"]) / 100)
            rows.append([key, "no shop", usd(amount), "-", "-", "-", f"{cost['requests']} / -", "give it a bucket"])
            continue
        diff, rough = spend[t] / amount - 1, shortcut[t] / amount - 1
        if abs(diff) > tolerance:
            drifted[t] = (diff, cost["requests"])
        # "+ 0.0" turns a rounded minus zero into plain zero.
        rows.append([key, t, usd(amount), usd(spend[t]), f"{round(100 * diff, 2) + 0.0:+.2f}%",
                     f"{100 * rough:+.0f}%", f"{cost['requests']} / {requests[t]}",
                     "INVESTIGATE" if t in drifted else "ok"])
    show.table(rows, headers=["api key in the report", "shop", "report", "ledger", "diff", "shortcut",
                              "requests: report / ledger", "verdict"])
    show.say(f"""
        "Shortcut" is a ledger that prices every prompt token as plain input and
        forgets the batch discount. It overstates every shop, each by a different
        amount, so it would throttle shops that are inside their budget. The
        meter-by-meter ledger is within the {100 * tolerance:.1f}% tolerance for
        {len(TENANTS) - len(drifted)} of {len(TENANTS)} shops.
    """)
    for t, (diff, billed) in drifted.items():
        show.note(f"{TENANTS[t]['name']}: the ledger is {100 * abs(diff):.1f}% {'short' if diff < 0 else 'over'}, and "
                  f"the request counts say where to look. The provider billed {billed} requests on this key, the "
                  f"gateway logged {requests[t]}. (Planted in the recorded report.) A key used past the gateway is "
                  "traffic that no budget in this lesson can stop, so find it before you trust the ledger.")
    show.note(f"{usd(unowned)} of the invoice belongs to no shop: the team's own eval runs. \"Every dollar\" includes "
              "those. Give them a bucket of their own and do not spread them over customers.")
    print()
    by_feature, by_user = Counter(), Counter()
    for r in log:
        by_feature[r["feature"]] += r["cost"]
        by_user[(r["tenant"], r["user"])] += r["cost"]
    show.table([[name, FEATURES[name]["model"], sum(1 for r in log if r["feature"] == name), usd(amount),
                 pct(amount / sum(spend.values()))] for name, amount in by_feature.most_common()],
               headers=["feature", "model", "requests", "cost", "share"])
    show.table([[t, user, usd(amount), pct(amount / spend[t])] for (t, user), amount in by_user.most_common(4)],
               headers=["shop", "user", "cost", "share of the shop's spend"])
    show.note("One user of one shop caused more spend than any OTHER whole shop. Step 4 finds out when.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. A shared cost: who pays for the cached prefix?")
    # Every desk_chat request starts with the same 6,000-token prefix (system
    # prompt and tool definitions), cached with the 1-hour lifetime. A request
    # that finds the cache warm reads it at a fraction of the input price. A
    # request that finds it cold WRITES it at twice the input price. Which
    # request finds it cold is an accident of timing, yet the bill for the
    # write lands on that request's tenant.
    chats = [r for r in log if r["feature"] == "desk_chat"]
    shared_cost, shared_writes = prefix_cost(chats, lambda r: "one cache for all")
    logged_writes = Counter(r["tenant"] for r in chats if r["cache_write_1h"])
    assert shared_writes == logged_writes, "the cache rule must reproduce the recorded log"
    alone_cost, alone_writes = prefix_cost(chats, lambda r: r["tenant"])
    n_chats = Counter(r["tenant"] for r in chats)
    pool = sum(shared_cost.values())
    rows = []
    for t, facts in TENANTS.items():
        by_use = pool * n_chats[t] / len(chats)
        rows.append([facts["name"], n_chats[t], shared_writes[t], usd(shared_cost[t]), usd(by_use),
                     f"{shared_cost[t] / by_use:.1f}x", alone_writes[t], usd(alone_cost[t]),
                     usd(alone_cost[t] / n_chats[t], 4)])
    show.table(rows, headers=["shop", "chats", "writes paid", "as billed", "pooled by use", "ratio",
                              "writes alone", "cost alone", "alone, per chat"])
    early = max(TENANTS, key=lambda t: shared_cost[t] / (pool * n_chats[t] / len(chats)))
    extra = sum(alone_cost.values()) - pool
    first_of_day = {}
    for r in chats:
        first_of_day.setdefault(r["minute"] // 1440, r["tenant"])
    opened = sum(1 for t in first_of_day.values() if t == early)
    show.say(f"""
        "As billed" follows the accident: {TENANTS[early]['name']} opens an hour before
        the others and sends the first chat on {opened} of the {len(first_of_day)} days with
        chats. That chat finds the cache cold and pays the write. The shop makes
        {pct(n_chats[early] / len(chats))} of the chats and pays
        {pct(shared_cost[early] / pool)} of the prefix. "Pooled by use" adds up the whole
        prefix cost ({usd(pool)}) and shares it by number of chats: same total, no
        accident. Enforce in real time on the cost as billed (it is the only
        figure you have at that moment) and apply the pooling rule on the
        monthly statement.
    """)
    # THE PRICE OF ISOLATION. With one workspace per tenant, each workspace
    # builds its own cache on the Claude API (step 10), so the prefix is no
    # longer shared. The last three columns replay the same chats that way.
    show.value("prefix cost, one cache", f"{usd(pool)} with {sum(shared_writes.values())} writes")
    show.value("prefix cost, five caches", f"{usd(sum(alone_cost.values()))} with {sum(alone_writes.values())} writes")
    show.note(f"Isolation costs {usd(extra)} a month here, {pct(extra / invoice)} of the invoice. It buys a "
              "spend limit per shop that the platform enforces (a report per shop you already have, by "
              "API key). Per chat, the shops with the fewest chats pay the most for it: their own traffic "
              "is too thin to keep a cache of their own warm.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Enforcement that arrives too late")
    # First, the hour the money went. Group the log by tenant and hour and
    # look at the largest cell next to that tenant's ordinary hours.
    hours = Counter()
    for r in log:
        hours[(r["tenant"], r["minute"] // 60)] += r["cost"]
    (bad, bad_hour), bad_usd = hours.most_common(1)[0]
    ordinary = statistics.median(amount for (t, _), amount in hours.items() if t == bad)
    in_hour = Counter(r["user"] for r in log if r["tenant"] == bad and r["minute"] // 60 == bad_hour)
    script = in_hour.most_common(1)[0][0]
    burst = [r for r in log if r["tenant"] == bad and r["user"] == script and r["minute"] // 1440 == bad_hour // 24]
    start, end = burst[0]["minute"], burst[-1]["minute"]
    burst_usd = sum(r["cost"] for r in burst)
    show.value("largest tenant-hour", f"{TENANTS[bad]['name']}, {clock(bad_hour * 60)}: {usd(bad_usd)} "
               f"(its median hour: {usd(ordinary)})")
    show.value("who and what", f"user {script}: {len(burst)} quote_draft requests from {clock(start)} to "
               f"{clock(end)}")
    show.value("cost of the loop", f"{usd(burst_usd)} against a monthly budget of {usd(BUDGET[bad])}")
    # Now replay the month through two designs that both sound reasonable.
    #   nightly job   no check per request; at 06:00 a job reads the spend so
    #                 far and disables any tenant over budget.
    #   postpaid      before each request: "is the spend booked so far under
    #                 the budget?" Spend is booked when the reply arrives.
    # p95 is the 95th percentile of output tokens per feature in the first ten
    # days: the history the estimator of step 5 is allowed to know.
    p95 = {}
    for name in FEATURES:
        outputs = sorted(r["output"] for r in log if r["feature"] == name and r["minute"] < 10 * 1440)
        p95[name] = outputs[int(0.95 * (len(outputs) - 1))]
    runs = {
        "nightly": replay(log, p95, gate="nightly"),
        "postpaid": replay(log, p95, gate="postpaid"),
        "worst": replay(log, p95, gate="reserve", estimator="worst"),
        "cliff": replay(log, p95, gate="reserve"),
        "ladder": replay(log, p95, gate="reserve", ladder=True),
        "guarded": replay(log, p95, gate="reserve", ladder=True, guards=True),
    }

    def gate_row(label, name):
        s = runs[name][bad]
        over = max(0.0, s["spent"] - BUDGET[bad])
        return [label, s["late"], usd(s["spent"]), usd(over, 3), f"{100 * over / BUDGET[bad]:.1f}%"]

    headers = ["design", "admitted with the budget gone", "month's spend", "past the budget", "as a share"]
    show.table([gate_row("nightly job", "nightly"), gate_row("postpaid check", "postpaid")], headers=headers)
    per_minute = len(burst) / (end - start + 1)
    show.say(f"""
        The nightly job did exactly what it was built to do, hours after the loop
        had ended. The postpaid check looks safe and still overshoots: while a
        reply is in flight its cost is not booked yet, so every request that
        arrives in that gap passes. The overshoot is about the number of requests
        in flight times the cost of one. Here that is {per_minute:.0f} requests a minute
        for {SETTLE_MIN} minutes; an integration with 50 workers would multiply it.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. The ledger: estimate, reserve, settle")
    # The fix is the one a card payment uses. BEFORE sending, estimate the cost
    # and RESERVE it; admit the request only if booked + reserved + estimate
    # fits the budget. AFTER the reply, SETTLE: drop the reservation and book
    # the real cost from `usage`. Requests in flight now count against the
    # budget, so the gap of step 4 is closed.
    show.table([gate_row("reserve, worst-case estimate", "worst"),
                gate_row("reserve, typical estimate", "cliff")], headers=headers)
    # What is left to choose is the estimate. Too high and the ledger holds
    # money that will never be spent, and refuses requests that would have
    # fitted. Too low and a reply that runs long lands past the limit.
    rows, ratios, holds = [], [], []
    for label, mode, name in (("worst-case", "worst", "worst"), ("typical (p95 output)", "typical", "cliff")):
        ratio = sum(estimate(r, mode, p95) for r in log) / sum(r["cost"] for r in log)
        too_low = sum(1 for r in log if estimate(r, mode, p95) < r["cost"])
        spent_out = [t for t in TENANTS if refused(runs[name][t])]               # shops that met the limit
        ratios.append(ratio)
        holds.append(max(s["peak_hold"] / BUDGET[t] for t, s in runs[name].items()))
        rows.append([label, f"{ratio:.1f}x", pct(too_low / len(log)), pct(holds[-1]),
                     sum(len(refused(runs[name][t])) for t in spent_out),
                     sum(runs[name][t]["early"] for t in spent_out),
                     usd(sum(BUDGET[t] - runs[name][t]["spent"] for t in spent_out), 3)])
    show.table(rows, headers=["estimate (all shops)", "estimate / real cost", "too low", "peak hold, of a budget",
                              "refused", "would have fitted", "left unspent"])
    show.say(f"""
        The worst-case estimate assumes every reply runs to max_tokens and every
        prefix is a cache write. It is never too low in this replay, and it holds
        {ratios[0]:.1f} times the real cost. Here that locks {pct(holds[0])} of a budget at the
        peak, against {pct(holds[1])} for the typical estimate; the gap grows with the
        number of requests in flight. "Would have fitted" tests each refusal on
        its own against the money left at that moment, and near the end of a
        budget the estimate is larger than what remains. It is not service lost:
        under both designs the {len(spent_out)} shops that ran out left about a cent or
        less each.

        The typical estimate holds less and is sometimes too low. That is bounded
        as long as max_tokens caps each single request: the overshoot is at most
        the shortfall of the requests in flight. Rule: estimate with a high
        percentile of what the feature really produces, keep max_tokens as the
        hard ceiling per request, and track estimate / real cost per feature.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Soft and hard limits: a ladder in place of a cliff")
    # A hard limit alone is a cliff: full service at 99%, nothing at 100%. For
    # a shop that simply had a busy month, that is the worst possible product.
    # A ladder spends the last part of the budget more slowly instead.
    show.table([[rung["tier"], pct(rung["from_share"]), rung["change"]] for rung in LADDER],
               headers=["rung", "from", "what the gateway changes"])
    # WHERE THE BUDGET COMES FROM: a share of what the tenant pays. It is a
    # business decision, and it fixes the margin left at the hard limit.
    share = CONFIG["budget_rule"]["target_cost_share_of_plan"]
    show.note(f"Each budget is {pct(share)} of the shop's plan price, so a shop at its hard limit still leaves "
              f"{pct(1 - share)} of that price.")
    rows = []
    for t, facts in TENANTS.items():
        cliff, ladder = runs["cliff"][t], runs["ladder"][t]
        rows.append([facts["name"], usd(BUDGET[t]), usd(spend[t]),
                     f"{len(served(cliff))} / {len(refused(cliff))}", usd(cliff["spent"]),
                     f"{len(served(ladder))} / {len(refused(ladder))}",
                     len(served(ladder, ("smaller_model", "economy"))), usd(ladder["spent"])])
    show.table(rows, headers=["shop", "budget", "demand", "cliff: served / refused", "spend",
                              "ladder: served / refused", "of which cheaper", "spend"])
    grower = next(t for t in TENANTS if t != bad and spend[t] > BUDGET[t])
    cliff, ladder = runs["cliff"][grower], runs["ladder"][grower]
    crossings = [(rung, ladder["first"][rung["tier"]]) for rung in LADDER[1:] if rung["tier"] in ladder["first"]]
    show.value(TENANTS[grower]["name"], "  ".join(f"{rung['tier']} {clock(when)}" for rung, (when, _) in crossings))
    show.value("cliff: first refusal", clock(refused(cliff)[0][0]["minute"]))
    show.say(f"""
        {TENANTS[grower]['name']} grew all month and wanted {usd(spend[grower])} of service on a
        {usd(BUDGET[grower])} budget. The cliff refused {len(refused(cliff))} requests. The ladder
        refused {len(refused(ladder))} on the same budget, by serving
        {len(served(ladder, ('smaller_model', 'economy')))} requests more cheaply. The shop's admin
        also had {(crossings[-1][1][0] - crossings[0][1][0]) / 1440:.0f} days between the first
        warning and the last rung reached to raise the budget. What the cheaper
        answers cost in quality is not in this table. Measure it before you ship
        a rung.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. What the shop sees: a model drafts the notices, code checks every figure")
    # Each rung is something a person experiences. Decide it on purpose.
    for rung in LADDER[1:]:
        show.note(f"{rung['tier']}: staff see {rung['staff_sees']}; the admin sees {rung['admin_sees']}.")
    # The figures come from the ledger. The wording can come from a model, as
    # long as code checks the amounts and what each amount is called. The rung
    # is decided on booked + reserved; the notice states only what is BOOKED,
    # because a reservation is an estimate and not money the shop has used.
    facts = [{"tier": rung["tier"], "shop": TENANTS[grower]["name"], "spent_usd": round(booked, 2),
              "budget_usd": BUDGET[grower], "left_usd": round(max(0.0, BUDGET[grower] - booked), 2),
              "what_changes": rung["change"]} for rung, (_, booked) in crossings]
    texts, sources = draft_notices(facts, resets)
    print()
    for fact in facts:
        show.value(fact["tier"], f"written by {sources[fact['tier']]}")
        show.say(texts[fact["tier"]])
    if current_provider() == "offline":
        show.note("Offline, the scripted reply carries one planted wrong amount so that the check has "
                  "something to catch. On a real model, read which notices fell back and why.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Runaway and abuse: a monthly budget is not a speed limit")
    # Back to the shop of step 4. Its hard limit held. But a month's budget,
    # spent by a loop in an hour, leaves the shop's staff with nothing for the
    # remaining days. A budget limits HOW MUCH. A runaway needs a limit on
    # HOW FAST.
    hourly_cap = GUARDS["hourly_share_of_budget"] * BUDGET[bad]
    calm = max(amount for (t, hour), amount in hours.items() if t == bad and hour not in (bad_hour, bad_hour + 1))
    show.value("speed limit", f"{usd(hourly_cap)} an hour ({pct(GUARDS['hourly_share_of_budget'])} of the monthly "
               f"budget); busiest ordinary hour: {usd(calm)}")
    rows = []
    for label, name in (("hard limit only", "cliff"), ("ladder", "ladder"), ("ladder + speed limit", "guarded")):
        s = runs[name][bad]
        on_script = sum(cost for r, _, cost in served(s) if r["user"] == script and start <= r["minute"] <= end)
        staff = [x for x in s["trail"] if x[0]["minute"] > end and not x[0]["user"].startswith("svc-")]
        stopped = min((x[0]["minute"] for x in refused(s) if x[0]["user"] == script and x[0]["minute"] >= start),
                      default=None)
        rows.append([label, usd(on_script), clock(stopped) if stopped is not None else "never",
                     f"{sum(1 for x in staff if x[2] is None)} of {len(staff)}", usd(s["spent"])])
    show.table(rows, headers=["protection", "the loop spent", "loop first refused",
                              "staff requests refused afterwards", "month's spend"])
    show.value("users suspended, by shop", {t: len(runs["guarded"][t]["suspended"]) for t in TENANTS})
    tripped = sum(1 for t in TENANTS if t != bad and runs["guarded"][t]["suspended"])
    show.say(f"""
        Without a speed limit the loop takes whatever the budget has left, and
        the ladder even stretches it: cheaper requests, so more of them. With
        the speed limit the loop is cut off within minutes, and only the user
        that caused it ({script}) is suspended until a person clears it. The
        staff never notice. Other shops that tripped the limit this month: {tripped}.
        Set it as a multiple of each tenant's busiest ordinary hour, and review every trip.
    """)
    biggest = max(estimate(r, "worst", p95) for r in log)
    show.table([
        ["ceiling per request", f"max_tokens and a prompt-size cap (here {usd(GUARDS['max_request_usd'])}; "
                                f"largest worst case in the log {usd(biggest)})", "one enormous request"],
        ["speed limit per tenant", "dollars per hour; then suspend the top user", "a loop, a leaked key"],
        ["cap per user", "a share of the tenant's budget for one user", "one seat using up the shop"],
        ["ladder to the hard limit", "share of the monthly budget", "honest growth"],
        ["platform limit above yours", "workspace or organization spend limit", "a bug in your own ledger"],
    ], headers=["limit", "measured in", "what it catches"])
    # Two of these limits are not part of the replay. The log still says what
    # they would have met.
    cap = GUARDS["user_share_of_budget"]
    over = sum(1 for r in log if estimate(r, "worst", p95) > GUARDS["max_request_usd"])
    capped = [f"{user} ({pct(amount / BUDGET[t])})" for (t, user), amount in by_user.most_common()
              if amount > cap * BUDGET[t]]
    show.note(f"Not simulated above: the ceiling per request and the cap per user. Checked against the log, {over} of "
              f"{len(log):,} requests pass the ceiling, and a cap of {pct(cap)} of the shop's budget per user would "
              f"stop {' and '.join(capped)}. An svc- name is a script; a u- name is a person doing ordinary work, "
              "so scale a user cap to the number of seats.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. When the ledger is down: fail open, fail closed, or a small allowance")
    # The ledger is a service, and one day the gateway cannot reach it. Decide
    # now what happens then. Two half-hour outages, taken from the same log:
    # the first half of the ordinary hour with the most requests (all shops
    # together), and the half hour in the middle of the loop.
    span, instances, allowance = OUTAGE["minutes"], OUTAGE["gateway_instances"], OUTAGE["local_allowance_usd"]
    counts = Counter(r["minute"] // 60 for r in log if r["minute"] // 60 not in (bad_hour, bad_hour + 1))
    rows = []
    for label, begin in (("ordinary", counts.most_common(1)[0][0] * 60), ("in the loop", start + 15)):
        window = [r for r in log if begin <= r["minute"] < begin + span]
        granted, local, turned_away = 0.0, Counter(), 0
        for r in window:
            # ALLOWANCE: each gateway instance may grant a small amount per
            # tenant from memory while the ledger is away, and books it later.
            if local[r["tenant"]] + r["cost"] <= allowance * instances:
                local[r["tenant"]] += r["cost"]
                granted += r["cost"]
            else:
                turned_away += 1
        rows.append([f"{label}, {clock(begin)}", len(window), f"{len(window)} refused",
                     f"{usd(sum(r['cost'] for r in window))} unchecked",
                     f"{usd(granted)} unchecked, {turned_away} refused"])
    show.table(rows, headers=["30 minutes without ledger", "requests", "fail closed", "fail open",
                              f"allowance of {usd(allowance)} x {instances} instances"])
    halves = Counter()
    for r in log:
        if r["minute"] // 60 not in (bad_hour, bad_hour + 1):
            halves[(r["tenant"], r["minute"] // 30)] += r["cost"]
    show.say(f"""
        Fail closed turns your own outage into every shop's outage. Fail open is
        nearly free on an ordinary day and unbounded on the one night it matters.
        The allowance bounds the exposure by arithmetic: at most allowance x
        gateway instances per tenant per outage, here {usd(allowance * instances)}. Size it
        from a tenant's busiest ordinary half hour (in this log {usd(max(halves.values()))}
        for any one shop), so that ordinary traffic never notices the outage.
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same ideas in Claude's own products")
    # WHO IS THE TENANT, ON THE WIRE. The platform offers three places to put a
    # tenant: a workspace, an API key, or a user profile (one opaque uprof_ id
    # per end customer, created once and sent on every request for it).
    show.data({
        "A. one workspace per tenant": {
            "the request names it by": "a key scoped to that workspace, or an organization-scoped key "
                                       "plus the request header anthropic-workspace-id",
            "the platform enforces": "per workspace: a monthly spend limit (set in the Claude Console) and rate "
                                     "limits (Console or Rate Limits API)",
            "the cost report groups by": "workspace_id",
            "the price": "prompt caches are isolated per workspace on the Claude API (step 3); "
                         "1,000 workspaces per organization by default",
        },
        "B. one key per tenant, one shared workspace": {
            "the request names it by": "the tenant's own API key, held by your gateway",
            "the platform enforces": "no spend limit per key in the pages read for this lesson: "
                                     "the limit is your ledger's job",
            "the cost report groups by": "api_key_id (the design of this lesson's log)",
            "the price": "one shared cache, and one shared spend limit and rate limit",
        },
        "C. one user profile per tenant, one shared workspace": {
            "the request names it by": "the request header anthropic-user-profile-id: "
                                       + TENANTS[bad]["user_profile_id"],
            "the platform enforces": "no spend limit per profile in the pages read for this lesson; a safety "
                                     "restriction or ban can apply to one profile instead of the whole organization",
            "the cost report groups by": "user_profile_id",
            "the price": "cache, spend limit and rate limits are the workspace's, as in B; a batch can carry only one "
                         "tenant's requests; Managed Agents sessions ignore the header",
        },
    }, "Three ways to tell the platform who the tenant is")
    # All three keep the keys in YOUR gateway (lesson 8.6), and a profile can be
    # added to A or B as well: it enforces no budget, it lets a safety action
    # hit one shop and not all five. A profile stands for the shop. The user
    # inside a tenant travels in `metadata.user_id`: an opaque id (a hash, at most 512
    # characters, no name or email) that Anthropic may use to detect abuse. The
    # cost report's documented dimensions do not include it, so spend per user
    # comes from your own log, as in step 2.
    show.data({
        "headers": {"x-api-key": "<the gateway's key, from a secrets manager>",
                    "anthropic-version": "2026-10-21", "content-type": "application/json",
                    "anthropic-workspace-id": TENANTS[bad]["workspace_if_isolated"],
                    "anthropic-beta": "task-budgets-2026-03-13"},
        "body": {"model": FEATURES["quote_draft"]["model"], "max_tokens": FEATURES["quote_draft"]["max_tokens"],
                 "metadata": {"user_id": "<opaque hash of tenant and user>"},
                 "output_config": {"task_budget": {"type": "tokens", "total": 40000}},
                 "messages": ["..."]},
    }, "A quote agent's request in design A, with a task budget (shown, not sent)")
    show.say("""
        A task budget (beta) tells the model how many tokens it has for one
        agentic loop: thinking, tool calls, tool results and output. The model
        sees a countdown and paces itself. It is counted in tokens, not dollars;
        the smallest accepted total is 20,000; the reply's usage does not report
        what is left. And it is advisory: the documentation calls it a soft
        hint. The hard ceiling per request is still max_tokens, and the hard
        limit per tenant is still your ledger.
    """)
    left = BUDGET[bad] - runs["guarded"][bad]["spent"]
    # Whole cents, rounded DOWN, by way of Decimal: int(100 * 0.57) is 56.
    cents = str(int(Decimal(str(min(2.00, left))) * 100))
    show.data({"agent": "<agent id>", "environment_id": "<environment id>",
               "budget": {"type": "limit", "max_list_cost": {"amount": cents, "currency": "USD"}}},
              f"Managed Agents (beta): a session capped at the smaller of $2.00 and what {bad} has left")
    for limit, kind, seen in (
        ("a workspace spend limit you set (Console)", "hard, monthly",
         "HTTP 400 invalid_request_error; the message starts 'You have reached your specified workspace "
         "API usage limits'"),
        ("the usage tier's monthly spend cap", "hard, monthly",
         "HTTP 429 rate_limit_error with error.details.error_code enforced_spend_limit_reached and no "
         "retry-after header"),
        ("task_budget on a request (beta)", "advisory, in tokens",
         "the model paces itself and wraps up, and may still exceed it; the API does not stop it. A budget too "
         "small for the task can make the model decline the task or cut it short"),
        ("a Managed Agents session budget (beta)", "hard, at list prices",
         "the session goes idle with stop_reason budget_reached; the request in flight still completes"),
        ("max_budget_usd in the Agent SDK", "a client-side estimate",
         "a result of subtype error_max_budget_usd; spend can pass the cap by up to one response, plus whatever "
         "subagents still running spend before they stop"),
    ):
        show.note(f"{limit} [{kind}]: {seen}.")
    show.say("""
        The platform's own spend limits are cliffs: monthly and hard. The only
        step before one is an email alert at an amount you choose (Console,
        where Anthropic bills you directly); nothing about the service changes
        until requests stop. Neither error goes away by retrying, so the gateway
        must turn both into the "blocked" notice of step 7 and not retry. Use a
        workspace limit as the backstop, a little ABOVE your own hard limit: if
        it ever fires, your ledger has drifted. Two gaps to know: batches may go
        slightly over a workspace limit, and a limit on the DEFAULT workspace
        may not count or stop Managed Agents sessions, so create a workspace of
        your own for this.

        Amounts in a session budget are whole cents written as a string ("125"
        is $1.25). The cost report
        (Usage and Cost Analytics API, beta; lesson 11.3 shows the request)
        typically refreshes within 4 hours and can take up to 24, so it can
        reconcile the ledger and never replace it. The Spend Limits API, despite
        its name, sets limits per member of a Claude Enterprise organization
        and is not available to Console organizations.
    """)

    # ----------------------------------------------------------------- 11 --
    show.step("11. The monthly statement, and what to measure")
    # One row per tenant, with revenue next to cost: a budget exists to protect
    # a margin. "Recorded" is the month as it happened, with no gateway;
    # "guarded" is the same demand through the ladder and the speed limit.
    # (Enforcement used the cost as billed; a statement for the shop would
    # also apply the pooling rule of step 3.)
    statement = []
    for t, facts in TENANTS.items():
        s = runs["guarded"][t]
        statement.append({"tenant": t, "plan_usd": facts["plan_usd"], "budget_usd": BUDGET[t],
                          "recorded_usd": round(spend[t], 2), "guarded_usd": round(s["spent"], 2),
                          "highest_rung": [rung["tier"] for rung in LADDER if rung["tier"] in s["first"]][-1],
                          "served": len(served(s)), "refused": len(refused(s)),
                          "cheaper": len(served(s, ("smaller_model", "economy")))})
    show.table([[TENANTS[row["tenant"]]["name"], usd(row["plan_usd"], 0), usd(row["recorded_usd"]),
                 pct(1 - row["recorded_usd"] / row["plan_usd"]), usd(row["guarded_usd"]),
                 pct(1 - row["guarded_usd"] / row["plan_usd"]), row["highest_rung"],
                 f"{row['cheaper']} / {row['refused']}"] for row in statement],
               headers=["shop", "plan", "recorded cost", "margin", "guarded cost", "margin", "highest rung",
                        "cheaper / refused"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "statement.json").write_text(json.dumps(statement, indent=2) + "\n", encoding="utf-8")
    show.value("written", (OUTPUT / "statement.json").relative_to(ROOT).as_posix())
    show.table([
        ["ledger minus provider report, per tenant, per finished day (run it again later)",
         "drift: a missed discount, traffic past the gateway"],
        ["invoice minus the sum of all tenants", "dollars nobody owns"],
        ["estimate / real cost, per feature", "reservations too fat or too thin"],
        ["reserved and never settled: amount and age", "leaked reservations that block a tenant"],
        ["spend past the hard limit, per tenant and month", "whether the limit is a limit"],
        ["requests per rung and refusals, per tenant", "what customers actually received"],
        ["days from the first warning to the block", "whether an admin had time to act"],
        ["speed-limit trips, and how many were false", "whether the guard is set right"],
    ], headers=["measure in your own system", "it tells you"])

    show.takeaways([
        "Attribute from usage records tagged at the gateway with tenant, feature and user, priced "
        "meter by meter, and reconcile against the provider's report with a stated tolerance. "
        "Keep a bucket for dollars no tenant caused.",
        "A shared cost needs a rule. Billed as it falls, a cached prefix charges whoever arrived "
        "first; pooled by use, it charges whoever used it. A workspace per tenant buys isolation "
        "and gives up the shared cache.",
        "Check the budget BEFORE the request with an estimate, hold a reservation while it is in "
        "flight, settle with the real usage. A check on booked spend alone overshoots by the "
        "requests in flight.",
        "Put soft limits before the hard one, each with a decided effect on the user: warn, "
        "smaller model, shorter output, queue to batch, block. Let code own every figure a "
        "notice states.",
        "A monthly budget limits how much, not how fast. Add a ceiling per request and a speed "
        "limit per tenant, suspend the user that tripped it, and decide in advance what the "
        "gateway does when the ledger is down.",
        "Platform limits (a workspace spend limit, a session budget, max_tokens) are backstops the "
        "platform enforces, the first two with a possible small overshoot; a task budget is advice "
        "to the model. The ladder lives in your own ledger.",
    ])

    # TRY THIS
    # --------
    # 1. In data/03_tenants.json set "hourly_share_of_budget" to 0.02 and run
    #    with --offline. Step 8 now shows suspensions in other shops: a speed
    #    limit set below an ordinary busy hour punishes ordinary work.
    # 2. Set SETTLE_MIN = 10 (a slow agent turn). In step 4 the postpaid check
    #    overshoots much further, and in step 5 the worst-case estimate holds
    #    more at once. Which design's overshoot did not move?
    # 3. In data/03_tenants.json move the "smaller_model" rung from 0.85 to 0.75
    #    (it must stay above "warn" at 0.7). Step 6: how many of the growing
    #    shop's requests are now served more cheaply, what does the shop spend,
    #    and how many days does its admin have between the first warning and
    #    the last rung?
    # 4. In shortcut_price(), add batch=bool(r["batch"]). Step 2: how much of
    #    the shortcut's error was the batch discount, and how much the cache?


if __name__ == "__main__":
    run_lesson(main)
