"""
Lesson 11.6: Ten thousand traces - sampling, aggregation and failure cohorts

WHAT YOU WILL LEARN
-------------------
* How to split what you record into a cheap RUN INDEX (one row for every
  run) and costly TRACES (every step, kept for a sample), and four ways to
  choose that sample: head, keep-what-broke, error-biased and stratified.
* How a stored sampling weight turns kept traces back into counts for the
  whole day, and how to check those counts against the index.
* How to describe ten thousand runs with percentiles and mixes, find runaway
  runs, slice failures into cohorts and rank them by size and by lift.
* How a model can look guilty only because of the traffic it is sent
  (Simpson's paradox), and the comparison that clears it.
* How to size a problem (count, rate with an interval, comparison group,
  exposure, cost), pick the three traces worth reading, let a model label a
  sample of failures and check its labels, and leave behind a regression
  case, a dashboard panel and a measured fix.

WHY IT MATTERS
--------------
Lessons 5.7, 7.5 and 12.1 read ONE trace. A product in use writes thousands
a day, and "the agent sometimes loops" is a complaint about the population,
not about one run. Nobody reads ten thousand traces, and few teams can keep
them all in full. What you keep decides what you can still find out next
week, and how you count decides whether you chase the real problem or a
coincidence. This lesson works one simulated day from the complaint to a
confirmed fix, and every number on the way is computed in front of you.

HOW TO RUN
----------
    python run.py 11.6                    steps 1-8, 10, 11 are a seeded simulation; step 9 asks your local model
    python run.py 11.6 --offline          everything scripted, the same output every run
    python run.py 11.6 --provider claude  step 9 makes one small Claude call

WORDS USED
----------
run / trace       one agent task from request to final answer, and its step-by-step record.
run index         one small row per run, for ALL runs: attributes and outcome, no steps.
head / tail       sampling decided at the START of a run / at the END, when the outcome is known.
error-biased      tail sampling that keeps failed runs with a higher probability.
stratified        sampling a fixed quota from each group (stratum) of runs.
sampling weight   1 / (probability the trace was kept): how many runs it stands for.
cohort            the runs that share an attribute value, such as prompt_version=v8.
lift              a cohort's failure rate divided by the overall failure rate.
excess failures   failures in a cohort beyond what the overall rate would predict.
Simpson's paradox a comparison that reverses when the groups are split by a third attribute.
interval          a range that probably holds the true value (here 95%).
medoid            the real member of a group that lies closest to its middle.
kappa             agreement between two labellers, corrected for agreement by chance.
"""

import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, claude_request, current_provider, estimate_tokens, pricing, run_lesson, show  # noqa: E402

# SOURCES (the product facts in step 11 and in the comments come from these pages)
#   https://platform.claude.com/docs/en/manage-claude/opentelemetry
#   https://platform.claude.com/docs/en/manage-claude/opentelemetry/sdk
#   https://platform.claude.com/docs/en/manage-claude/opentelemetry/api
#   https://platform.claude.com/docs/en/api/opentelemetry/spans
#   https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api
#   https://platform.claude.com/docs/en/build-with-claude/batch-processing
#   https://platform.claude.com/docs/en/api/messages/create          (the stop_reason values)
#   https://code.claude.com/docs/en/agent-sdk/observability
#   https://code.claude.com/docs/en/monitoring-usage                 (tracing is off by default)
#   https://www.w3.org/TR/trace-context-2/                           (the trace-flags field)

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_11_6"      # files this lesson writes at run time
PROFILE = json.loads((DATA / "06_traffic_profile.json").read_text(encoding="utf-8"))
EXCERPTS = json.loads((DATA / "06_failure_excerpts.json").read_text(encoding="utf-8"))

# The two models the desk routes between (ids and prices: lab/pricing.py). Every
# rate in this lesson is planted by the simulator and says nothing about them.
SMALL, MID = "claude-haiku-5-5", "claude-sonnet-5-5"

BUDGET = 0.05        # the trace store can keep the steps of 5 runs in 100
P_FAILED = 0.5       # error-biased policy: keep a failed run with this probability
P_OK = 0.021         # ... and a healthy run with this one (about 5% of the day in total)
MIN_FAILURES = 20    # a cohort needs this many failures before its rank is believed
LOCAL = {"ollama": {"options": {"num_ctx": 8192}}}   # keep the local request whole (lesson 3.1)


def pct(value, digits=1):
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def unit(trace_id: str, salt: str = "keep") -> float:
    """A number in [0, 1) that depends only on the trace id. Sampling by a HASH,
    not by a random draw, means every service that sees the trace makes the
    same decision (no trace with missing halves), and the same sample every run."""
    return int(hashlib.sha256((salt + trace_id).encode("utf-8")).hexdigest()[:12], 16) / 16 ** 12


# ---- The simulated day ----

def pick(rng, weights: dict):
    """One key of `weights`, chosen with probability proportional to its value."""
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def outcome_of(run: dict) -> str:
    """A run's class, from SIGNALS a production system really has, in a fixed
    order (lesson 7.3). The harness knows it hit its turn cap; the API reports
    the stop_reason ("max_tokens" and "refusal" are two documented values);
    `completed` is the product's own success check (lesson 11.4)."""
    if run["harness_stop"] == "max_turns":
        return "max_turns"
    if run["stop_reason"] == "max_tokens":
        return "truncated"
    if run["stop_reason"] == "refusal":
        return "refusal"
    return "ok" if run["completed"] else "tool_failure"


def simulate_day(day: int, fixed: bool = False) -> list[dict]:
    """One day of service-desk runs.

    A seeded generator stands in for production: the lesson prints the same
    numbers every time and the truth is known, so every estimate can be
    checked. Three faults are planted ("faults" in the profile): a loop,
    cut-off answers on long inputs, and one tenant whose requests are often
    refused. `fixed=True` ships the repaired prompt. Everything in a run
    except "body" is its INDEX ROW; "body" stands for the steps of the trace,
    facts that exist only if the trace was kept."""
    rng = random.Random(PROFILE["seed"] + day)
    faults, rollout = PROFILE["faults"], PROFILE["rollout"]
    new_version = rollout["fixed"] if fixed else rollout["new"]
    prefix, per_step = PROFILE["prefix_tokens"], PROFILE["tokens_per_tool_step"]
    runs = []
    for number in range(PROFILE["runs"]):
        # A W3C trace id is 32 hex digits. Hashing gives a stable, made-up one.
        trace_id = hashlib.sha256(f"day{day}-run{number}".encode("utf-8")).hexdigest()[:32]
        hour = int(pick(rng, PROFILE["hour_weights"]))
        route = pick(rng, {name: spec["share"] for name, spec in PROFILE["routes"].items()})
        spec = PROFILE["routes"][route]
        tenant = pick(rng, PROFILE["tenants"])
        size = pick(rng, dict(zip(("short", "medium", "long"), spec["sizes"])))
        low, high = PROFILE["size_buckets"][size]
        first_input = int(low + (high - low) * rng.random() ** 2)
        # THE ROUTER sends short inputs mostly to the small model and long ones
        # mostly to the mid-tier model. Remember this in step 6.
        tier = "small" if rng.random() < PROFILE["small_model_share"][size] else "mid"
        # A STAGED ROLLOUT (lesson 10.5): from 14:00 half of the runs get the new prompt.
        staged = hour >= rollout["from_hour"] and rng.random() < rollout["share"]
        version = new_version if staged else rollout["old"]
        tools = list(spec["tools"])
        if "check_stock" not in tools and rng.random() < spec["check_stock"]:
            tools.insert(0, "check_stock")
        empty = "check_stock" in tools and rng.random() < faults["empty_stock_share"]
        extra_lookup = rng.random() < 0.15
        chance = rng.random()
        if empty and chance < faults["loop_on_empty_stock"][version]:
            cause = "loop"
        elif size == "long" and chance < faults["cut_off_on_long"][tier]:
            cause = "cut_off"
        elif tenant == faults["refusing_tenant"]["tenant"] and chance < faults["refusing_tenant"]["p"]:
            cause = "refused"
        elif chance < faults["background_tool_failure"][tier]:
            cause = "tool_down"
        else:
            cause = "none"
        recovered = cause == "none" and rng.random() < faults["recovered_tool_error"]
        turns = {"loop": PROFILE["max_turns"], "refused": 1}.get(
            cause, len(tools) + 1 + extra_lookup + recovered + (cause == "tool_down"))
        # USAGE, summed over the run's model calls. Every call re-sends the
        # history, so input grows with each turn; the prefix (system prompt and
        # tool definitions) is written to the cache once and read after that.
        final_output = {"cut_off": PROFILE["max_tokens"], "refused": 40, "loop": 90}.get(
            cause, int(180 + 140 * rng.random()))
        usage = {"input_tokens": sum(first_input + turn * per_step for turn in range(turns)),
                 "output_tokens": 90 * (turns - 1) + final_output,
                 "cache_creation_input_tokens": prefix,
                 "cache_read_input_tokens": prefix * (turns - 1)}
        base, jitter = (0.7, 0.4) if tier == "small" else (1.3, 0.7)
        latency = sum(base + rng.expovariate(1 / jitter) for _ in range(turns)) + 0.25 * (turns - 1)
        errored = recovered or cause == "tool_down"           # a tool timed out for 8 seconds
        latency += 8.0 * errored + final_output / (320 if tier == "small" else 180)
        model = SMALL if tier == "small" else MID
        run = {"trace_id": trace_id, "hour": hour, "route": route, "tenant": tenant, "model": model,
               "prompt_version": version, "size": size, "first_input_tokens": first_input,
               "tools": tools, "turns": turns,
               "stop_reason": {"loop": "tool_use", "cut_off": "max_tokens",
                               "refused": "refusal"}.get(cause, "end_turn"),
               "harness_stop": "max_turns" if cause == "loop" else "none",
               "tool_errors": int(recovered) + 2 * (cause == "tool_down"),
               "completed": cause == "none", "usage": usage, "latency_s": round(latency, 2),
               # A sum of short prompts is not a long prompt (see lab/pricing.py).
               "cost_usd": pricing.cost_of_usage(model, usage, long_prompt=False),
               "body": {"empty_result": "check_stock" if empty else "none",
                        "error_tool": tools[int(unit(trace_id, "e") * len(tools))] if errored else "none"}}
        run["outcome"] = outcome_of(run)
        run["failed"] = run["outcome"] != "ok"
        runs.append(run)
    return runs


def index_row(run: dict) -> dict:
    """What the run index stores: the attributes of the run, without its steps."""
    return {key: value for key, value in run.items() if key != "body"}


# ---- Sampling policies. Each returns [(run, weight)]: weight = 1 / keep probability. ----

def head(runs, rate):
    """Decide before the run starts. The outcome is not known yet, so every run
    has the same chance, and the steps of an unsampled run are never recorded."""
    return [(run, 1 / rate) for run in runs if unit(run["trace_id"]) < rate]


def error_biased(runs):
    """Decide after the run, with a probability that depends on what happened.
    The probability is STORED with the trace (as its weight); without it the
    sample cannot be turned back into counts. Slow or expensive healthy runs
    can get a probability of their own in the same way."""
    kept = []
    for run in runs:
        p = P_FAILED if run["failed"] else P_OK
        if unit(run["trace_id"]) < p:
            kept.append((run, 1 / p))
    return kept


def stratified(runs, quota_failed=60, quota_ok=65):
    """A fixed quota from each stratum (route x failed or not), so a small
    route is not crowded out by a big one. The runs with the lowest hash are
    kept: a uniform draw without replacement. The sampler sees every run, so
    it knows each stratum's size N; a kept run stands for N / (number kept)."""
    strata: dict = {}
    for run in runs:
        strata.setdefault((run["route"], run["failed"]), []).append(run)
    kept = []
    for (_, failed), members in sorted(strata.items()):
        members = sorted(members, key=lambda run: unit(run["trace_id"]))
        chosen = members[: quota_failed if failed else quota_ok]
        kept += [(run, len(members) / len(chosen)) for run in chosen]
    return kept


def est(sample, where=lambda run: True) -> float:
    """Estimated number of runs in the whole day that match `where`: the sum of
    the weights of the kept runs that match. (Worked number: 28 kept failures
    at a 5% head rate stand for 28 x 20 = 560 failures.)"""
    return sum(weight for run, weight in sample if where(run))


def plus_minus(sample, where=lambda run: True) -> float:
    """95% half-width of est(), for policies that keep each run independently:
    each kept run adds weight x (weight - 1) to the variance.
    (28 kept at weight 20: 1.96 x sqrt(28 x 20 x 19) = +/- 202.)"""
    return 1.96 * math.sqrt(sum(weight * (weight - 1) for run, weight in sample if where(run)))


# ---- Rates, intervals and cohorts (all computed from the index) ----

def wilson(successes: float, n: float) -> tuple[float, float]:
    """95% interval for a rate from counts. (50 of 100 gives 40.4%..59.6%;
    2 of 2 gives 34%..100%, which is why tiny cohorts prove nothing.)"""
    if n == 0:
        return 0.0, 1.0
    p, z = successes / n, 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def span(successes: float, n: float) -> str:
    low, high = wilson(successes, n)
    return f"{pct(low, 0)}..{pct(high, 0)}"


def split(runs, where=lambda run: True) -> tuple[int, int]:
    """(runs, failed runs) among the index rows that match `where`."""
    members = [run for run in runs if where(run)]
    return len(members), sum(run["failed"] for run in members)


FACETS = ("route", "tenant", "model", "prompt_version", "size", "hour")


def facets(run: dict) -> list[tuple]:
    """Every (attribute, value) pair of a run's index row. One run sits in many cohorts."""
    return [(name, run[name]) for name in FACETS] + [("tool", tool) for tool in run["tools"]]


def has(run: dict, facet: tuple) -> bool:
    name, value = facet
    return value in run["tools"] if name == "tool" else run[name] == value


def tally(runs, keys_of) -> dict:
    """{key: [failed, healthy]} for every key each run belongs to."""
    counts: dict = {}
    for run in runs:
        for key in keys_of(run):
            counts.setdefault(key, [0, 0])[0 if run["failed"] else 1] += 1
    return counts


def name_of(key) -> str:
    pairs = key if isinstance(key[0], tuple) else (key,)
    return " & ".join(f"{name}={value}" for name, value in pairs)


def outline(run: dict) -> list[str]:
    """The steps of a kept trace, one line each, with repeats folded. Only the
    SIZE of a tool result is shown (rows returned), never its content.
    A run stopped at turn 16 made 16 requests and got 15 results: the last
    request is never answered."""
    steps = []
    for tool in run["tools"]:
        empty = tool == run["body"]["empty_result"]
        steps.append(f"{tool} -> {'0 rows' if empty else 'rows'}")
        if empty and run["outcome"] == "max_turns":
            steps.append(f"{tool} -> 0 rows   (the same call, {run['turns'] - len(steps) - 2} more times)")
            steps.append(f"{tool} requested again; the harness stops the run at turn {run['turns']}")
            return steps
    if run["tool_errors"]:
        steps.append(f"{run['tool_errors']} error(s) from {run['body']['error_tool']} on the way")
    steps.append(f"final answer, stop_reason {run['stop_reason']}")
    return steps


def medoid(members: list[dict]) -> dict:
    """The member closest to the group's middle on turns, tokens and latency.
    A medoid is a real trace, so it can be opened; an average cannot."""
    def features(run):
        return run["turns"], sum(run["usage"].values()), run["latency_s"]
    middle = [statistics.median(features(run)[i] for run in members) for i in range(3)]
    return min(members, key=lambda run: (sum(abs(value - mid) / (mid or 1)
                                             for value, mid in zip(features(run), middle)), run["trace_id"]))


# ---- Step 9: a model labels failures, and its labels are checked ----

GUIDE = EXCERPTS["label_guide"]
LABEL_SYSTEM = ("You label failed runs of a bicycle workshop's service-desk agent. Each item is the "
                "end of one run. Give each item exactly one label:\n"
                + "\n".join(f"- {label}: {meaning}" for label, meaning in GUIDE.items()))
LABEL = {"type": "string", "enum": list(GUIDE)}
ONE_LABEL = {"type": "object", "properties": {"label": LABEL}, "required": ["label"], "additionalProperties": False}
LABEL_SCHEMA = {"type": "object", "required": ["labels"], "additionalProperties": False,
                "properties": {"labels": {"type": "array", "items": {
                    "type": "object", "properties": {"id": {"type": "string"}, "label": LABEL},
                    "required": ["id", "label"], "additionalProperties": False}}}}


def parse_labels(text: str, ids: list[str]) -> dict:
    """{excerpt id: label}; anything missing or outside the guide is "unlabelled".
    A model may wrap the JSON in prose or invent a label: neither may crash us."""
    answers = {i: "unlabelled" for i in ids}
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return answers
    items = data.get("labels") if isinstance(data, dict) else None
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("id") in answers and item.get("label") in GUIDE:
            answers[item["id"]] = item["label"]
    return answers


def kappa(first: list[str], second: list[str]) -> tuple[float, float]:
    """(raw agreement, Cohen's kappa). kappa = (observed - chance) / (1 - chance):
    chance is what two labellers with these label shares would agree on by luck.
    (14 of 16 agree = 0.875; chance = 66/256 = 0.258; kappa = 0.617 / 0.742 = 0.83.)"""
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    chance = sum(first.count(label) * second.count(label) for label in set(first) | set(second)) / (n * n)
    return observed, (observed - chance) / (1 - chance) if chance < 1 else 1.0


def main() -> None:
    show.title("Lesson 11.6: Ten thousand traces")
    provider = current_provider()

    show.step("1. One day, two records, and a complaint nobody can place")
    # The complaint is about a whole day of traffic, not about one run. Two
    # things are recorded about a run:
    #   * its INDEX ROW: one structured log event (lesson 11.1) with the run's
    #     attributes and outcome. Small, so it is kept for EVERY run.
    #   * its TRACE: every model call and tool call. Large, so only 5% are kept.
    # Rule: count from the index, read from the traces, weight what only traces know.
    runs = simulate_day(1)
    total, failed = split(runs)
    base = failed / total                     # the overall failure rate, exact
    show.note(PROFILE["about"])
    show.say(f"""
        Support at Spoke & Sprocket says the service-desk agent "sometimes
        loops". The desk serves {len(PROFILE["tenants"])} partner workshops (its tenants) and
        handled {total:,} runs yesterday. Every run leaves one small row in the
        run index. Its trace, the full record of every step, is kept for only
        some runs.
    """)
    show.data(dict(index_row(runs[0]), cost_usd=round(runs[0]["cost_usd"], 5)), "One index row")
    outcomes = Counter(run["outcome"] for run in runs)
    show.table([[name, n, pct(n / total)] for name, n in outcomes.most_common()],
               headers=["outcome (from the index)", "runs", "share"])
    index_mb = sum(len(json.dumps(index_row(run))) for run in runs) / 1e6
    trace_mb = sum(4 * sum(run["usage"].values()) for run in runs) / 1e6
    show.value("failed runs, exact", f"{failed} of {total} = {pct(base, 2)}")
    show.value("the index", f"about {index_mb:.0f} MB for the day")
    show.value("all traces in full", f"about {trace_mb:.0f} MB (4 bytes per token sent or received)")
    show.value("reading them all", f"{total * 2 / 60:.0f} hours at two minutes a trace")
    show.value("trace budget", f"{pct(BUDGET, 0)} = {int(BUDGET * total)} traces")
    show.say(f"""
        The index already says that {pct(base)} of runs failed and that
        {outcomes['max_turns']} hit the turn cap, so support is right. It cannot say
        what happened inside those runs: which call was repeated, what the tool
        returned. That is in the traces, and only 500 can be kept. Which 500?
    """)

    show.step("2. The naive policy: head sampling at 5%")
    # HEAD SAMPLING decides when the run starts. It is the cheapest policy: the
    # steps of a dropped run are never recorded, and one bit of the trace
    # context carries the decision to every service (step 11). It is UNBIASED:
    # every run has the same chance. It cannot know which runs will matter.
    head_sample = head(runs, BUDGET)
    head_failed = sum(1 for run, _ in head_sample if run["failed"])

    def t09_refusal(run):
        return run["outcome"] == "refusal" and run["tenant"] == "t09"
    rows = []
    for label, where in [("all failed runs", lambda run: run["failed"]),
                         ("runs that hit the turn cap", lambda run: run["outcome"] == "max_turns"),
                         ("refusals for tenant t09", t09_refusal),
                         ("failed warranty runs", lambda run: run["failed"] and run["route"] == "warranty")]:
        rows.append([label, sum(1 for run in runs if where(run)), sum(1 for run, _ in head_sample if where(run)),
                     f"{est(head_sample, where):.0f} +/- {plus_minus(head_sample, where):.0f}"])
    show.table(rows, headers=["what we want to study", "in the day", "traces kept", "estimate from the sample"])
    rare = rows[2][1]
    show.say(f"""
        {len(head_sample)} traces kept, {head_failed} of them failures. Each kept trace
        stands for {1 / BUDGET:.0f} runs, so the estimates are fair but wide, and the smaller
        problems are down to a trace or two. To hold 30 examples of a problem
        that occurs {rare} times in 10,000 runs, a head sampler would have to keep
        {pct(30 / rare, 0)} of everything. As it is, {pct(1 - head_failed / len(head_sample), 0)} of
        the budget goes to healthy runs that nobody will open.
    """)

    show.step("3. Decide after the run: three more policies, and the weight that keeps them honest")
    # TAIL SAMPLING waits until the run has ended. That costs something (every
    # run is recorded and held until it finishes) and buys the one thing head
    # sampling lacks: the outcome. Three ways to use it, on the same budget:
    samples = {"head 5%": head_sample,
               "keep what broke": [(run, 1.0) for run in runs if run["failed"]],   # failed -> keep, else drop
               "error-biased": error_biased(runs), "stratified": stratified(runs)}
    rows = []
    for name, sample in samples.items():
        kept_bad = sum(1 for run, _ in sample if run["failed"])
        estimate = est(sample, lambda run: run["failed"])
        if name == "keep what broke":       # no healthy trace, so nothing to divide by
            rate, count = "n/a", f"{kept_bad} (all of them)"
        elif name == "stratified":          # failed-or-not is a stratum, and strata are counted
            rate, count = pct(estimate / est(sample), 2), f"{estimate:.0f} (exact)"
        else:
            rate = pct(estimate / est(sample), 2)
            count = f"{estimate:.0f} +/- {plus_minus(sample, lambda run: run['failed']):.0f}"
        rows.append([name, len(sample), kept_bad, sum(1 for run, _ in sample if t09_refusal(run)),
                     pct(kept_bad / len(sample)), rate, count])
    show.table(rows, headers=["policy", "kept", "failures kept", "t09 refusals", "raw share failed",
                              "reweighted rate", "failed runs, estimated"])
    show.value("truth (index)", f"{pct(base, 2)} failed, {failed} runs")
    #  * "keep what broke" goes over budget on a bad day and holds NO healthy
    #    trace: nothing to compare a failure with (step 7 needs exactly that).
    #  * The raw share of the error-biased sample (about 60%) is not a failure
    #    rate. It is the sampling design. Sum weights and the truth returns.
    #  * Stratifying makes the counts of whatever you stratified on exact.
    # The rest of the lesson uses the error-biased sample: it holds the most
    # failures within the budget, and failures are what we are about to open.
    kept = samples["error-biased"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "kept_traces.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(dict(run, sample_weight=round(weight, 2))) + "\n" for run, weight in kept)
    show.value("written", f"{len(kept)} traces with their sample_weight -> "
               f"{(OUTPUT / 'kept_traces.jsonl').relative_to(ROOT).as_posix()}")
    # RECONCILE. The weights of the sample must add up to what the index
    # counted. If they do not (beyond the +/-), the sampler or the weights are
    # broken, and every number built on the sample leans the same wrong way.
    show.value("reconcile: all runs", f"weights add up to {est(kept):.0f} +/- {plus_minus(kept):.0f}; "
               f"the index has {total}")
    show.table([
        ["head", "before the run", "cheapest; plain shares are right", "few failures; rare problems vanish"],
        ["keep what broke", "after", "every failure is there to read", "no healthy runs to compare; no fixed budget"],
        ["error-biased", "after", "many failures, some healthy runs", "useless without the stored weight"],
        ["stratified", "after", "small groups guaranteed; exact strata", "you must know the strata in advance"],
    ], headers=["policy", "decides", "strength", "weakness"])

    show.step("4. Distributions, not averages - and the runaway runs")
    # One run is a story; ten thousand are a distribution. Report percentiles:
    # p50 is the typical run, p95 and p99 are the runs customers complain about.
    # All of this comes from the index, so it is exact.
    rows = []
    for field, digits in [("turns", 0), ("tokens", 0), ("latency_s", 1), ("cost_usd", 4)]:
        values = sorted(sum(run["usage"].values()) if field == "tokens" else run[field] for run in runs)
        rows.append([field] + [f"{values[int(q * total) - 1]:.{digits}f}" for q in (0.50, 0.95, 0.99)]
                    + [f"{values[-1]:.{digits}f}", f"{sum(values) / total:.{digits}f}"])
    show.table(rows, headers=["per run", "p50", "p95", "p99", "max", "mean"])
    reasons = Counter(run["stop_reason"] for run in runs)
    show.value("final stop_reason", ", ".join(f"{name} {pct(n / total)}" for name, n in reasons.most_common()))
    with_error = [run for run in runs if run["tool_errors"]]
    show.value("tool errors", f"{len(with_error)} runs had one ({pct(len(with_error) / total)}); "
               f"{sum(run['failed'] for run in with_error)} of them never recovered")
    # RUNAWAY RUNS. A robust rule: more than 5 "robust sigmas" above the median,
    # where a robust sigma is 1.4826 x the median distance from the median (the
    # MAD). A mean and a standard deviation are dragged upwards by the very
    # runs we are trying to catch; a median and a MAD are not.
    median_turns = statistics.median(run["turns"] for run in runs)
    mad = max(1, statistics.median(abs(run["turns"] - median_turns) for run in runs))
    limit = median_turns + 5 * 1.4826 * mad
    runaway = [run for run in runs if run["turns"] > limit]
    spend = sum(run["cost_usd"] for run in runs)
    show.value("runaway rule", f"turns > {median_turns:.0f} + 5 x 1.4826 x {mad:.0f} = {limit:.1f}")
    show.value("runaway runs", f"{len(runaway)} ({pct(len(runaway) / total)} of runs), "
               f"{pct(sum(run['cost_usd'] for run in runaway) / spend)} of the day's ${spend:.2f} (list prices)")
    cost_row = rows[3]
    show.say(f"""
        The mean cost of a run (${cost_row[5]}) is about {float(cost_row[5]) / float(cost_row[1]):.0f}
        times the median (${cost_row[1]}): the mean describes no actual run, because
        the dearer model and the long runs pull it up. The p99 of turns is the
        turn cap itself: more than one run in a hundred ends by hitting the
        wall. That is the "sometimes loops" of the complaint, with a size. Where?
    """)

    show.step("5. Failure cohorts: rank by size and by lift")
    # A COHORT is every run with one attribute value. Two numbers rank it:
    #   lift   = cohort failure rate / overall failure rate   (how concentrated)
    #   excess = failures - overall rate x cohort size        (how many failures
    #            the cohort has BEYOND its fair share: size and lift in one)
    # Lift alone rewards tiny cohorts; size alone rewards "all traffic".
    def describe(key, counts):
        bad, n = counts[0], counts[0] + counts[1]
        return [name_of(key), n, bad, pct(bad / n), span(bad, n), f"{bad / n / base:.1f}", f"{bad - base * n:+.0f}"]

    def lift(item):                 # sort keys: largest first, names break ties
        return -item[1][0] / sum(item[1]), name_of(item[0])

    def excess(item):
        return -(item[1][0] - base * sum(item[1])), name_of(item[0])
    headers = ["cohort", "runs", "failed", "rate", "95% interval", "lift", "excess"]
    singles = tally(runs, facets)
    show.table([describe(*item) for item in sorted(singles.items(), key=excess)[:8]], headers=headers)
    show.note("Single attributes, ranked by EXCESS failures. Three different things surface (the new "
              "prompt, long inputs, one tenant), and the largest fails only about twice as often as "
              "average. A fault that needs two conditions is diluted in each, so cross the attributes.")
    pairs = tally(runs, lambda run: combinations(facets(run), 2))
    show.table([describe(*item) for item in sorted(pairs.items(), key=lift)[:3]], headers=headers)
    show.note(f"Pairs ranked by LIFT alone: a handful of runs each, with very wide intervals. Lift "
              f"without size finds the smallest version of a problem. Rule used below: at least "
              f"{MIN_FAILURES} failures, then rank by excess.")
    solid = [item for item in pairs.items() if item[1][0] >= MIN_FAILURES]
    top_pairs = sorted(solid, key=excess)[:4]
    show.table([describe(*item) for item in top_pairs], headers=headers)
    top_key, top_counts = top_pairs[0]
    first, second = top_key

    def in_top(run):
        return has(run, first) and has(run, second)
    # THE CHECK THAT MAKES IT A CONJUNCTION: each condition WITHOUT the other.
    only_first = split(runs, lambda run: has(run, first) and not has(run, second))
    only_second = split(runs, lambda run: has(run, second) and not has(run, first))
    top_n, top_bad = sum(top_counts), top_counts[0]
    show.table([[label, n, pct(bad / n), span(bad, n)] for label, (n, bad) in [
        (name_of(top_key), (top_n, top_bad)),
        (f"{name_of(first)} without {name_of(second)}", only_first),
        (f"{name_of(second)} without {name_of(first)}", only_second),
    ]], headers=["runs with", "runs", "failure rate", "95% interval"])
    show.say(f"""
        Either condition alone is ordinary; together they fail {top_bad / top_n / base:.0f} times
        as often as average. The top cohort is "{name_of(top_key)}". But most
        of its runs still succeed, and the index has no attribute left that
        tells the two kinds apart. Step 7 opens the traces. First, a warning
        about the single-attribute table.
    """)

    show.step("6. A trap in the same table: the model that only looks guilty")
    # In the single-attribute table the mid-tier model fails more often than
    # average. "Move everything to the small model" would be the wrong
    # conclusion. Split the same runs by the attribute the ROUTER uses to pick
    # the model: input size.
    def rate(model, size=None):
        n, bad = split(runs, lambda run: run["model"] == model and size in (None, run["size"]))
        return n, bad, bad / n

    def worse(small_rate, mid_rate):
        return "small" if small_rate > mid_rate else "mid"
    rows, standard = [], {SMALL: 0.0, MID: 0.0}
    for size in ("short", "medium", "long"):
        share = split(runs, lambda run: run["size"] == size)[0] / total
        cells = [size, pct(share, 0)]
        for model in (SMALL, MID):
            n, bad, r = rate(model, size)
            cells += [n, f"{pct(r)} ({span(bad, n)})"]
            standard[model] += share * r        # this model's rate, weighted by the SHARED mix
        rows.append(cells + [worse(rate(SMALL, size)[2], rate(MID, size)[2])])
    rows.append(["ALL (crude)", "100%", rate(SMALL)[0], pct(rate(SMALL)[2]), rate(MID)[0], pct(rate(MID)[2]),
                 worse(rate(SMALL)[2], rate(MID)[2])])
    rows.append(["same mix for both", "100%", "", pct(standard[SMALL]), "", pct(standard[MID]),
                 worse(standard[SMALL], standard[MID])])
    show.table(rows, headers=["input size", "share", "small: runs", "small: failed", "mid: runs", "mid: failed",
                              "fails more"])
    show.note(f"small = {SMALL}, mid = {MID}. Simulated rates, planted to show the arithmetic. "
              "They say nothing about the real models.")
    # SIMPSON'S PARADOX. The mid-tier model fails LESS in every size bucket and
    # MORE overall, because the router hands it most of the long inputs, and
    # long inputs fail more for everyone. The last row applies each model's
    # per-bucket rates to the SAME traffic mix ("direct standardisation").
    # THE SAME TRAP, BY HOUR. The rollout rule decides who gets the new prompt,
    # and it starts at a fixed hour, so the hour looks guilty too.
    from_hour, old = PROFILE["rollout"]["from_hour"], PROFILE["rollout"]["old"]
    hour_rows = []
    for label, where in [(f"before {from_hour}:00", lambda run: run["hour"] < from_hour),
                         (f"from {from_hour}:00", lambda run: run["hour"] >= from_hour),
                         (f"from {from_hour}:00, old prompt {old} only",
                          lambda run: run["hour"] >= from_hour and run["prompt_version"] == old)]:
        n, bad = split(runs, where)
        hour_rows.append([label, n, f"{pct(bad / max(1, n))} ({span(bad, n)})"])
    show.table(hour_rows, headers=["hours", "runs", "failed"])
    show.say(f"""
        The crude row and the split rows disagree, and the split rows are the
        ones to believe. Rule: before blaming an attribute, find what decides
        who gets it (a router, a rollout rule, a tenant's plan) and compare
        inside its groups. The small table shows the same trap: the hours from
        {from_hour}:00 look bad only because the new prompt went out at {from_hour}:00.
        The old prompt in those hours fails about as often as before.
    """)

    show.step("7. Inside the top cohort: what only the kept traces can say")
    # The index narrowed 10,000 runs to one cohort. Now compare the kept traces
    # of its FAILED runs with the kept traces of its HEALTHY runs, on facts that
    # exist only in the steps. Within one class every trace has the same
    # weight, so plain shares with plain intervals are right here.
    kept_bad = [run for run, _ in kept if in_top(run) and run["failed"]]
    kept_good = [run for run, _ in kept if in_top(run) and not run["failed"]]
    rows = []
    for label, test in [("a tool returned zero rows", lambda run: run["body"]["empty_result"] != "none"),
                        ("a tool returned an error", lambda run: run["body"]["error_tool"] != "none")]:
        counts = [(sum(map(test, group)), len(group)) for group in (kept_bad, kept_good)]
        rows.append([label] + [f"{k} of {n} = {pct(k / max(1, n), 0)} ({span(k, n)})" for k, n in counts])
    show.table(rows, headers=["step-level fact", "failed traces of the cohort", "healthy traces of the cohort"])
    shares = [sum(run["body"]["empty_result"] != "none" for run in group) / max(1, len(group))
              for group in (kept_bad, kept_good)]

    # HOW MANY RUNS is that? This is the first number only the traces know, so
    # it needs the weights: each kept failure stands for 1 / P_FAILED runs.
    def empty_and_failed(run):
        return in_top(run) and run["failed"] and run["body"]["empty_result"] != "none"
    show.value("failed after an empty result", f"about {est(kept, empty_and_failed):.0f} +/- "
               f"{plus_minus(kept, empty_and_failed):.0f} runs today (kept traces x weight {1 / P_FAILED:.0f}); "
               f"the simulator's truth is {sum(map(empty_and_failed, runs))}")
    # WHICH TRACES TO READ. Three are worth opening first:
    #   the MEDOID       the most ordinary failure, so what you read is typical;
    #   the EXTREME      the dearest one, which shows how bad it gets;
    #   a HEALTHY TWIN   same route, same empty result, but it succeeded. What differs
    #                    between twin and medoid points at the cause: keep healthy runs.
    typical = medoid(kept_bad)
    extreme = max(kept_bad, key=lambda run: (run["cost_usd"], run["trace_id"]))
    twins = [run for run, _ in kept if not run["failed"] and run["route"] == typical["route"]
             and run["body"]["empty_result"] == typical["body"]["empty_result"]]
    twin = min(twins, key=lambda run: (run["model"] != typical["model"], run["trace_id"])) if twins else None
    for label, run in [("medoid", typical), ("extreme", extreme), ("healthy twin", twin)]:
        if run is None:
            show.note("No healthy twin in this sample: raise P_OK or stratify so that one is kept.")
            continue
        show.value(label, f"trace {run['trace_id'][:12]}...  {run['route']}, {run['tenant']}, {run['model']}, prompt "
                   f"{run['prompt_version']}, {run['turns']} turns, {run['latency_s']:.0f} s, ${run['cost_usd']:.4f}")
        for number, line in enumerate(outline(run), 1):
            print(f"      {number}. {line}")
    if twin is not None:
        show.value("twin differs in", ", ".join(name for name in ("route", "model", "prompt_version", "size")
                                                if twin[name] != typical[name]) or "nothing in the index")
    show.say(f"""
        {pct(shares[0], 0)} of the cohort's failed traces follow an empty stock list,
        against {pct(shares[1], 0)} of its healthy ones. The twin shows what should
        happen: the old prompt reads the empty list and carries on. The new
        prompt asks again, and again, until the harness stops it. Cohorts say
        where to look and how much it matters. Only reading says what happened.
    """)

    show.step("8. Size it: how many, how sure, how exposed, how much")
    # A finding needs four things before anyone should act on it: a COUNT, a
    # RATE with its interval against a comparison group, the EXPOSURE (how much
    # traffic could hit it), and the COST. The comparison group comes free with
    # the staged rollout: the old prompt, same tool, same hours.
    control = split(runs, lambda run: has(run, second) and run["prompt_version"] == "v7" and run["hour"] >= from_hour)
    exposed = split(runs, lambda run: has(run, second))[0]          # every run that uses the tool
    top_failed = [run for run in runs if in_top(run) and run["failed"]]
    wasted = sum(run["cost_usd"] for run in top_failed)
    healthy_cost = statistics.median(run["cost_usd"] for run in runs if has(run, second) and not run["failed"])
    low, high = wilson(top_bad, top_n)
    at_full = exposed * top_bad / top_n                 # failures a day if every such run gets the new prompt
    anyway = exposed * control[1] / control[0]          # ... of which the old prompt fails too
    show.table([
        ["failed runs in the cohort today", top_bad, "exact (index)"],
        ["failure rate in the cohort", pct(top_bad / top_n), span(top_bad, top_n)],
        ["comparison: old prompt, same tool, same hours", pct(control[1] / control[0]), span(control[1], control[0])],
        ["runs per day that use the tool", exposed, "exact (index)"],
        ["failed runs per day if the new prompt serves them all", f"{at_full:.0f}",
         f"{exposed * low:.0f}..{exposed * high:.0f}"],
        ["... of which fail with the old prompt too", f"{anyway:.0f}",
         f"the comparison rate x {exposed}; about {at_full - anyway:.0f} are extra"],
        ["tenants with at least one of these failures",
         f"{len({run['tenant'] for run in top_failed})} of {len(PROFILE['tenants'])}", "exact (index)"],
        ["spend on these failed runs today", f"${wasted:.2f}",
         f"${wasted / len(top_failed):.4f} a run; a healthy one costs ${healthy_cost:.4f} (median)"],
    ], headers=["measure", "value", "95% interval or note"])
    control_high = wilson(control[1], control[0])[1]
    new_share = split(runs, lambda run: has(run, first))[0] / total
    show.say(f"""
        Is it real? The low end of the cohort's interval ({pct(low, 0)}) against the
        high end of the comparison group's ({pct(control_high, 0)}):
        {"yes, the intervals are far apart" if low > control_high else "not shown yet, the intervals overlap"}.
        Is it big? Today it is {pct(top_bad / failed, 0)} of all failures, while only
        {pct(new_share, 0)} of runs have {name_of(first)}. The exposure lines set the
        priority: finish the rollout unchanged and about {at_full:.0f} of the {exposed}
        runs a day with {name_of(second)} would fail. About {anyway:.0f} of them fail
        with the old prompt too, so the new prompt would add about
        {at_full - anyway:.0f} failed runs a day.
        Today's total from every cause is {failed}, and that already includes
        this cohort's {top_bad}. Both rates were measured only on the hours from
        {from_hour}:00, so the full-day figures are estimates.
    """)

    show.step("9. Let a model label a sample of failures - and check its labels")
    # The signals of step 1 sort failures into four classes; they cannot tell
    # "the tool was down" from "the agent claimed success after an error". A
    # model can read the end of each failed trace and label it. That is worth
    # something only if its labels are CHECKED against labels a person gave
    # without seeing the model's (lesson 7.2). Here: 16 excerpts, one model call.
    items = EXCERPTS["excerpts"]
    ids = [item["id"] for item in items]
    human = [item["human"] for item in items]
    prompt = "\n\n".join(f"[{item['id']}] route: {item['route']}\n{item['tail']}" for item in items)
    messages = [{"role": "user", "content": prompt + "\n\nReturn one label for each of the 16 ids."}]
    recorded = json.dumps({"labels": [{"id": i, "label": label}
                                      for i, label in EXCERPTS["recorded_labels"].items()]})
    reply = chat(messages, system=LABEL_SYSTEM, output_schema=LABEL_SCHEMA, max_tokens=900,
                 effort="low", extra=LOCAL, offline=recorded)
    labels = parse_labels(reply.text, ids)
    show.value("labeller", f"{reply.provider} ({reply.model}), stop_reason {reply.stop_reason}, "
               f"{reply.usage.get('input_tokens', 0)} tokens in, {reply.usage.get('output_tokens', 0)} out")
    if sum(label == "unlabelled" for label in labels.values()) > len(ids) // 4:
        show.note("More than a quarter of the labels could not be read from this reply. The check "
                  "continues with the recorded reply so that the arithmetic can be shown.")
        labels = parse_labels(recorded, ids)
    elif provider == "offline":
        show.note("Offline: a scripted reply with two planted mistakes.")
    model_labels = [labels[i] for i in ids]
    agreement, k = kappa(human, model_labels)
    kept_failures = sum(1 for run, _ in kept if run["failed"])
    rows = []
    for label in list(GUIDE) + (["unlabelled"] if "unlabelled" in model_labels else []):
        share_low, share_high = wilson(model_labels.count(label), len(ids))
        rows.append([label, human.count(label), model_labels.count(label),
                     sum(1 for h, m in zip(human, model_labels) if h == m == label),
                     f"{pct(share_low, 0)}..{pct(share_high, 0)}, or {share_low * failed:.0f}.."
                     f"{share_high * failed:.0f} runs"])
    # The last column is built from the MODEL's counts: it is the number you
    # would report after labelling every failure this way.
    show.table(rows, headers=["label", "human", "model", "both",
                              "share of failures by the model's labels, if the 16 are random (95%)"])
    show.value("agreement", f"{pct(agreement)} ({sum(h == m for h, m in zip(human, model_labels))} of {len(ids)})")
    show.value("Cohen's kappa", f"{k:.2f}")
    for item, label in zip(items, model_labels):
        if label != item["human"]:
            show.note(f"{item['id']}: human said {item['human']}, model said {label}. Read it, then fix "
                      "the label guide or the label.")
    usable = agreement >= 0.85 and k >= 0.7
    show.say(f"""
        {"Good enough to use" if usable else "Not good enough to use yet"}, by the
        bar set here (agreement at least 85%, kappa at least 0.7). Read every
        disagreement: together they show which definition in the guide is
        loose. And 16 labels cannot size anything: the last column is as wide as
        it is honest. Label all {kept_failures} kept failures (step 11 prices that),
        and recheck the agreement whenever the guide, the model or the product
        changes.
    """)

    show.step("10. From the cohort to a regression case, a panel and a measured fix")
    # (a) A REGRESSION CASE in the format of lesson 7.4, built from the medoid:
    # the same kind of input, the tool stubbed to return the empty list, and
    # checks on BEHAVIOUR (turn count, repeated calls), not on exact wording.
    case = {"id": "empty-stock-loop-01", "tags": ["stock", "regression", "loop"],
            "input": {"message": "Do you have a 10-speed rear derailleur, RD-5700-GS, in stock?",
                      "tool_stubs": {"check_stock": []}},
            "expected": {"max_turns": 4, "max_identical_tool_calls": 1,
                         "final_answer_says": "the part is not in stock or not in the catalogue"},
            "source": f"trace {typical['trace_id']}, the medoid of {name_of(top_key)}"}
    # (b) A PANEL. Step 7 needed kept traces and weights because the index did
    # not record empty tool results. One new index attribute with two values
    # fixes that: from now on the exact rate is one query away, with an alert.
    panel = {"title": "Runs that hit the turn cap after an empty tool result, by prompt version",
             "new_index_attribute": {"name": "empty_result", "values": ["none", "check_stock"]},
             "numerator": "runs where empty_result = 'check_stock' and outcome = 'max_turns'",
             "denominator": "runs where empty_result = 'check_stock'",
             "group_by": ["prompt_version"],
             "alert": {"when": "rate above 10% for 30 minutes with at least 20 runs", "severity": "ticket",
                       "owner": "desk agent team", "first_step": "open the medoid and a healthy twin (step 7)"}}
    (OUTPUT / "regression_cases.jsonl").write_text(json.dumps(case) + "\n", encoding="utf-8")
    (OUTPUT / "dashboard_panel.json").write_text(json.dumps(panel, indent=2), encoding="utf-8")
    show.data(case, "regression_cases.jsonl")
    show.value("panel written", (OUTPUT / "dashboard_panel.json").relative_to(ROOT).as_posix())
    show.value("panel title", panel["title"])
    # (c) CONFIRM THE FIX ON THE COHORT, WITH A CONTROL. Day 2 ships prompt v8.1.
    # "The failure rate went down" proves little: traffic changes daily. The
    # claim to test: the cohort's rate fell AND an untouched group stayed put.
    day2 = simulate_day(2, fixed=True)

    def old_prompt(run):
        return has(run, second) and run["prompt_version"] == "v7"

    def line(label, where1, where2):
        (n1, bad1), (n2, bad2) = split(runs, where1), split(day2, where2)
        return [label, f"{pct(bad1 / n1)} ({span(bad1, n1)})", f"{pct(bad2 / n2)} ({span(bad2, n2)})",
                f"{100 * (bad2 / n2 - bad1 / n1):+.1f} points"]
    show.table([
        line("new prompt & " + name_of(second), in_top,
             lambda run: has(run, second) and run["prompt_version"] == "v8.1"),
        line("control: old prompt & " + name_of(second), old_prompt, old_prompt),
        line("whole desk", lambda run: True, lambda run: True),
    ], headers=["group", "day 1 failure rate", "day 2 failure rate", "change"])

    def panel_count(day_runs, version):
        """(denominator, numerator) of the panel for one prompt version."""
        group = [run for run in day_runs
                 if run["body"]["empty_result"] == "check_stock" and run["prompt_version"] == version]
        return len(group), sum(run["outcome"] == "max_turns" for run in group)
    before, after = panel_count(runs, "v8"), panel_count(day2, "v8.1")
    show.value("the new panel, day 2", f"new prompt after an empty result: {after[1]} of {after[0]} hit the turn cap "
               f"= {pct(after[1] / max(1, after[0]))} ({span(after[1], after[0])}); on day 1 it was {before[1]} of "
               f"{before[0]} (the simulator's truth)")
    show.say("""
        The cohort's rate fell to the level of its control, and the control did
        not move: the change belongs to the fix, not to the day. The two other
        findings of step 5 (long inputs, tenant t09) are still there, and each
        needs a comparison group of its own before anyone calls it fixed.
    """)

    show.step("11. The same ideas in Claude's own tooling, and what to measure")
    # The Claude API and the Anthropic SDK can emit OpenTelemetry spans for
    # Messages requests and tool uses (a beta when these pages were read, so the
    # schema can change). The names below are quoted from the pages under SOURCES.
    for idea, where in [
        ("head sampling", "the last field of the W3C traceparent header, trace-flags, carries the sampled "
                          "bit (its right-most bit): 01 when sampled and 00 when not, in the simplest case. "
                          "Test the bit, not the whole value, because other flags can be set too. With the "
                          "flag off, the API emits no span for that request. With the SDK, the flag follows "
                          "your own sampler."),
        ("tail sampling", "these pages describe no setting that keeps spans by outcome. Decide after the run "
                          "in your own pipeline, on the spans that reach your OTLP destination."),
        ("counts from spans", "delivery to a destination is at least once and best effort: remove duplicates "
                              "by trace id and span id, and expect that a lost span is not sent again."),
        ("an exact total", "the Usage and Cost Analytics API (beta), GET /v1/organizations/analytics/usage "
                           "with group_by[] (up to five dimensions, such as model). It also counts requests "
                           "that left no span, so reconcile your span-based numbers against it. Its data "
                           "typically arrives within 4 hours and can take up to 24, so reconcile a day only "
                           "once its data has arrived."),
        ("cohort keys", "gen_ai.request.model, gen_ai.response.model, anthropic.message.stop_reason, "
                        "error.type, gen_ai.tool.name, and user.id (an opaque id you send as W3C baggage)."),
        ("your own keys", "prompt version, route, tenant, result size: set them on YOUR span around the SDK "
                          "call. The SDK span and the API span nest under it."),
        ("token sums", "gen_ai.usage.input_tokens already includes cache reads and writes. Sum one source "
                       "per request: the SDK span has kind CLIENT, the API span has kind SERVER."),
        ("text to label", "spans carry prompts and replies only in content mode (SDK option "
                          "traces.content_mode = 'content'); the default is metadata_only. Lesson 11.2 "
                          "decides what you may record."),
        ("agent runtimes", "the Agent SDK and Claude Code can export claude_code.interaction, "
                           "claude_code.llm_request and claude_code.tool spans. Tracing there is a beta and "
                           "is off by default: set CLAUDE_CODE_ENABLE_TELEMETRY=1, "
                           "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA=1 and OTEL_TRACES_EXPORTER (lesson 16.2)."),
    ]:
        show.note(f"{idea.upper()}: {where}")
    span_id = hashlib.sha256(typical["trace_id"].encode("utf-8")).hexdigest()[:16]
    show.data({"kept": f"traceparent: 00-{typical['trace_id']}-{span_id}-01",
               "dropped": f"traceparent: 00-{typical['trace_id']}-{span_id}-00"},
              "Head sampling on the wire (version - trace id - parent span id - trace-flags)")
    # LABELLING AT SCALE (step 9, for every kept failure). Nobody waits for
    # these labels, so they fit the Message Batches API: each entry has a
    # custom_id (1 to 64 letters, digits, hyphens or underscores, so a trace id
    # fits) and the usual Messages parameters, at half the price. SHOWN, not sent.
    # The entry shown is excerpt f01 of step 9, so its custom_id is that
    # excerpt's id. In production it is the trace id, which joins each label
    # back to its run.
    one = claude_request([{"role": "user", "content": f"route: {items[0]['route']}\n{items[0]['tail']}"}],
                         system=LABEL_SYSTEM, output_schema=ONE_LABEL, max_tokens=100, model=SMALL)
    show.data({"requests": [{"custom_id": items[0]["id"], "params": one}]},
              "POST /v1/messages/batches, one entry of many (shown, not sent; the custom_id is the "
              "excerpt's id here, the trace id in production)")
    tokens_in = estimate_tokens(LABEL_SYSTEM + json.dumps(ONE_LABEL)) + estimate_tokens(prompt) // len(items)
    batch_cost = kept_failures * pricing.cost_usd(SMALL, input_tokens=tokens_in, output_tokens=20, batch=True)
    show.value("labelling estimate", f"{kept_failures} failures x about {tokens_in} tokens in and 20 out on "
               f"{SMALL}, as a batch: about ${batch_cost:.3f} at the list prices in lab/pricing.py")
    show.note("An estimate from text length, not a bill. A large batch emits many spans of its own; the "
              "span reference shows how to switch them off with the sampled flag.")
    # WHAT TO MEASURE IN YOUR OWN SYSTEM.
    show.table([
        ["traces kept per day, and failures among them", "the budget is spent where the questions are"],
        ["sum of weights against the index", "the sampler and the weights are still right"],
        ["p50 / p95 / p99 of turns, latency and cost per route", "tails and runaway runs, not averages"],
        ["top cohorts by excess failures, week over week", "what to fix next, and whether last week's fix held"],
        ["model labels against a human-labelled set", "whether the automatic labelling can still be trusted"],
    ], headers=["measure", "what it tells you"])

    show.takeaways([
        "Keep a small index row for every run and count from it. Keep full traces for a sample "
        "and read from them. Anything only the traces know is an estimate and needs a weight.",
        "Head sampling is cheap and unbiased and keeps almost no failures. Decide after the run, "
        "keep failures with a higher probability and some healthy runs to compare with, and store "
        "the keep probability with every trace: a raw share of a biased sample describes the "
        "sampler, not the product. Sum weights, show the +/-, reconcile with an exact count.",
        "Describe runs with percentiles and mixes, never a mean alone. Rank cohorts by excess "
        "failures, demand a minimum number of failures, cross attributes, and test each "
        "condition without the other.",
        "Before blaming an attribute, hold equal whatever decides who gets it. A crude "
        "comparison can point the wrong way (Simpson's paradox).",
        "Close the loop: size the problem with an interval, a comparison group and its exposure, "
        "read the medoid and a healthy twin, check model labels against a person's, then leave "
        "a regression case, an exact panel and a before/after measurement with a control.",
    ])

    # TRY THIS
    # --------
    # 1. Set P_FAILED = 0.25 and P_OK = 0.036 (still about 5%). Step 3 keeps half
    #    as many failures; step 7 gets more healthy traces and a firmer right-hand
    #    column. Which side matters more for your question?
    # 2. In data/06_traffic_profile.json change "seed" to 1106. Step 6 now has
    #    one size bucket where the two models tie or swap, by noise alone. Look
    #    at the intervals in that row before believing either order.
    # 3. In data/06_traffic_profile.json set "from_hour" to 9 (the new prompt from
    #    the morning). The top cohort doubles in size and its LIFT falls. Why?
    #    (Look at what lift is divided by.)
    # 4. In data/06_failure_excerpts.json, change the "recorded_labels" of f06
    #    and f07 to "other" and run offline: kappa falls below the bar. Is the
    #    guide at fault, or the labeller?


if __name__ == "__main__":
    run_lesson(main)
