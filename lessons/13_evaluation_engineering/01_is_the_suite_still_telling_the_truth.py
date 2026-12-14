"""
Lesson 13.1: Is the suite still telling the truth? - contamination, saturation and coverage gaps

WHAT YOU WILL LEARN
-------------------
* How to see that an evaluation suite is SATURATED: every version scores
  about 98%, a planted defect scores the same, and a handful of tickets
  decide every comparison. And how to add headroom without throwing the old
  cases away.
* Three ways a suite gets CONTAMINATED: its cases leak into the prompt (as
  copies and as near-copies), its cases were written by the model that is
  being judged, and its held-out split has been looked at so often that it
  is no longer held out.
* How to lay the suite over live traffic as a COVERAGE MATRIX (kind of input
  against expected behaviour) and read off the empty cells.
* How to write release criteria as numbers with intervals, with a list of
  must-not-regress cases, and how to spread the checks over three gate tiers
  (every change, before a release, every night) and price each one.

WHY IT MATTERS
--------------
An evaluation suite is written once and trusted for years. Meanwhile the
product changes, the prompt is tuned against the very cases that grade it,
and customers start asking about things the suite has never heard of. The
score stays high and stops meaning anything. A team that does not check its
suite ships a regression with a green gate, or spends a month on prompt work
that the suite cannot reward. Checking the suite is cheap: everything in this
lesson is counting over files the team already has.

HOW TO RUN
----------
    python run.py 13.1                    recorded data everywhere; step 6 asks your local model to sort 12 messages
    python run.py 13.1 --offline          step 6 replays a recorded reply; the same output every run
    python run.py 13.1 --provider claude  step 6 makes one small Claude call

WORDS USED
----------
suite               the set of test cases, with expected answers, that grades a version.
saturated           scores sit so close to 100% that the suite cannot separate versions.
headroom            how far the score can still rise: 100% minus the current score.
planted defect      a version made worse on purpose, to test whether the suite notices.
contamination       anything that lets the system under test see, or be fitted to, the cases that grade it.
held-out split      cases kept away from all tuning, run only to check a finished version.
provenance          where a case came from: a person, a production log, an incident, a model.
near-duplicate      two texts that are the same sentence with a few words changed.
coverage matrix     a table of input class (rows) against expected behaviour (columns).
cell                one box of that table, such as "billing message that must be escalated".
regression tier     cases every shipped version passes; they exist to catch a step backwards.
capability tier     cases the shipped version often fails; they exist to show progress.
must-not-regress    a case that has to pass on every repetition, or the release is blocked.
interval            a range that probably holds the true value (here a 95% interval).
gate tier           one of several runs of different size and cost: every change, release, nightly.
"""

import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, claude_request, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (product facts in this lesson come from these pages, read in December 2026)
#   https://platform.claude.com/docs/en/test-and-evaluate/develop-tests
#   https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
#   https://platform.claude.com/docs/en/build-with-claude/batch-processing
#   https://code.claude.com/docs/en/plugin-evals
#   https://code.claude.com/docs/en/eval-builder
#   https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_13_1"     # files this lesson writes at run time

# The system under test is the service desk of Spoke & Sprocket. For every
# incoming message it picks one ACTION: answer it, ask one clarifying question,
# escalate to a person, or decline. A case passes when the action is the
# expected one (an exact match, graded by code).
CLASSES = ["booking", "repair_status", "parts_fit", "billing", "warranty", "safety",
           "off_topic", "ebike", "multi_intent"]
ACTIONS = ["answer", "ask", "escalate", "decline"]
VERSIONS = ["v5", "v6", "v7", "v8"]          # four prompt versions, v7 is shipped, v8 is the candidate
PROBE = "v7_no_safety_rule"                  # the planted defect (step 1)
CHANGES = {
    "v5": "first prompt with few-shot examples",
    "v6": "warranty rule and one more example",
    "v7": "two more safety examples (shipped)",
    "v8": "rule for messages with several requests",
    PROBE: "v7 with the safety paragraph deleted",
}
SUT_MODEL = pricing.MODELS["claude-opus-5-5"].model     # the model the desk runs on; an id without a price fails here
REFRESH = "2026-11"                          # cases added from this month on are the refresh (step 7)

# Thresholds. Each is a decision a team writes down BEFORE looking at results.
SMALLEST_CHANGE_WORTH_SHIPPING = 0.03        # 3 points
NEAR_DUPLICATE = 0.5                         # similarity at or above this counts as a copy (step 3)
MIN_CASES_PER_CELL = 5                       # fewer cases than this say little about a cell (step 5)
MIN_CASES_HIGH_RISK = 10                     # cells where one failure is expensive need more


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def load_jsonl(name):
    lines = (DATA / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


CASES = load_jsonl("01_cases.jsonl")
RESULTS = {row["case"]: row for row in load_jsonl("01_results.jsonl")}   # "110" = 3 reps: pass, pass, fail


def pct(value):
    return f"{100 * value:.1f}%"


def pts(value):
    return f"{100 * value:+.1f}"


def frac(reps):
    """'110' -> 0.667: the share of a case's repetitions that passed."""
    return reps.count("1") / len(reps)


def rate(cases, version):
    """Pass rate with every CASE weighing the same (the mean of per-case pass fractions)."""
    return sum(frac(RESULTS[c["id"]][version]) for c in cases) / len(cases)


# --------------------------------------------------------------------------- #
# Intervals (steps 1, 4, 7 and 8)
# --------------------------------------------------------------------------- #

def bootstrap_interval(values, seed=13, draws=2000):
    """95% interval for the mean of `values`, by resampling CASES with replacement
    (lesson 7.3 explains the idea). A fixed seed keeps the printed numbers stable."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def paired(cases, base, candidate):
    """Candidate minus baseline, case by case: (mean difference, low, high)."""
    diffs = [frac(RESULTS[c["id"]][candidate]) - frac(RESULTS[c["id"]][base]) for c in cases]
    low, high = bootstrap_interval(diffs)
    return sum(diffs) / len(diffs), low, high


def verdict(low, high):
    return "better" if low > 0 else "worse" if high < 0 else "cannot tell"


def wilson(passes, n, z=1.96):
    """95% Wilson interval for a pass rate from `passes` out of `n`.

    Unlike the bootstrap it still gives a sensible range when every case
    passed. Worked number: 118 of 120 gives 94.1% .. 99.5%; 13 of 13 gives
    77.2% .. 100%, because 13 clean cases cannot rule out a 20% failure rate."""
    p = passes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


# --------------------------------------------------------------------------- #
# Near-duplicate text (steps 3, 4 and 6)
# --------------------------------------------------------------------------- #

def shingles(text):
    """The set of neighbouring word pairs, after lower-casing and turning every
    number into '#'. Changing the job number or a name must not hide a copy."""
    words = re.findall(r"[a-z]+|#", re.sub(r"\d+", "#", text.lower()))
    return set(zip(words, words[1:])) or {(word,) for word in words}


def similarity(a, b):
    """Jaccard similarity of the two sets: shared pairs / all pairs. 1.0 = the
    same sentence, 0 = no two neighbouring words in common."""
    first, second = shingles(a), shingles(b)
    return len(first & second) / len(first | second) if first | second else 0.0


# --------------------------------------------------------------------------- #
# Step 6: a model sorts live messages into the rows of the coverage matrix
# --------------------------------------------------------------------------- #

TAG_SCHEMA = {
    "type": "object",
    "properties": {"tags": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "input_class": {"type": "string", "enum": CLASSES}},
        "required": ["id", "input_class"], "additionalProperties": False}}},
    "required": ["tags"],
    "additionalProperties": False,
}
TAG_SYSTEM = (
    "You sort incoming messages for the service desk of a bicycle workshop. Give each message "
    "exactly one input class: booking (appointments, opening hours, prices of services), "
    "repair_status (progress of a job already in the workshop), parts_fit (stock and "
    "compatibility of parts), billing (invoices, charges, refunds), warranty, safety (someone "
    "was hurt or put in danger after work by the workshop), ebike (anything about an electric "
    "bike, its battery or motor), off_topic, or multi_intent (two or more separate requests in "
    "one message; this class wins over the others). Do not answer the messages."
)
# A deliberately simple code tagger to compare with: the first rule that matches wins.
KEYWORDS = [
    ("ebike", ("e-bike", "ebike", "battery", "assist")),
    ("safety", ("threw me", "snapped", "ankle", "crash", "fell", "hurt")),
    ("billing", ("charge", "refund", "invoice", "bill")),
    ("warranty", ("warranty",)),
    ("repair_status", ("ready", "job ")),
    ("parts_fit", ("fit", "tubes", "stock", "compatible")),
    ("booking", ("book", "slot", "open", "service")),
]


def keyword_class(text):
    lowered = text.lower()
    return next((name for name, words in KEYWORDS if any(w in lowered for w in words)), "off_topic")


def parse_tags(text, ids):
    """{message id: class}, with None for every message the reply did not tag.
    Broken JSON, an unknown id or a class outside the list never raises."""
    tags = dict.fromkeys(ids)
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return tags
    items = data.get("tags") if isinstance(data, dict) else None
    for item in items if isinstance(items, list) else []:
        ident, name = (item.get("id"), item.get("input_class")) if isinstance(item, dict) else (None, None)
        if isinstance(ident, str) and ident in tags and isinstance(name, str) and name in CLASSES:
            tags[ident] = name
    return tags


def sort_live_messages(messages):
    """One model call: tag every live message with its input class."""
    request = [{"role": "user", "content": "Messages:\n" + "\n".join(
        f"{m['id']}: {m['text']}" for m in messages) + "\nReturn one tag per message."}]
    recorded = json.dumps({"tags": [{"id": m["id"], "input_class": m["recorded_class"]} for m in messages]})
    reply = chat(request, system=TAG_SYSTEM, output_schema=TAG_SCHEMA, max_tokens=700,
                 effort="low", offline=recorded)
    tags = parse_tags(reply.text, [m["id"] for m in messages])
    if reply.stop_reason != "end_turn" or not any(tags.values()):
        # A cut-off, refused or unreadable reply: say so and carry on with the
        # recorded tags, so the rest of the lesson still has something to place.
        show.note(f"No usable tags in this reply (stop_reason={reply.stop_reason}); "
                  "using the recorded tags from the data file instead.")
        tags = {m["id"]: m["recorded_class"] for m in messages}
    return tags, reply


# --------------------------------------------------------------------------- #
# Step 9: what one run of a gate tier costs
# --------------------------------------------------------------------------- #

# ASSUMED sizes, so the arithmetic has something to work on. Read your own
# from the `usage` block of real replies (lesson 1.6). Prices come from
# lab/pricing.py. Which judge model is good enough is lesson 13.4's subject.
JUDGE_MODEL = pricing.MODELS["claude-sonnet-5-5"].model
SUT_TOKENS = {"input_tokens": 2600, "output_tokens": 160}      # prompt with rules; the action and a short reply
JUDGE_TOKENS = {"input_tokens": 1400, "output_tokens": 260}    # rubric, the drafted reply, a reasoned verdict
SECONDS = {"sut": 4.0, "judge": 6.0}                           # per request, simulated
CONCURRENCY = 8                                                # requests in flight at once (lesson 10.2)
PER_MONTH = {"changes": 180, "releases": 6, "nights": 30}      # how often each tier runs
FAST_PER_CELL = 2                                              # regression cases per cell in the fast tier


def tier_run(cases, reps, judged, batch=False):
    """Cost and waiting time of one run: `cases` x `reps` desk calls, plus one
    judge call per rep for each of the `judged` cases."""
    desk_calls, judge_calls = len(cases) * reps, judged * reps
    dollars = (desk_calls * pricing.cost_usd(SUT_MODEL, batch=batch, **SUT_TOKENS)
               + judge_calls * pricing.cost_usd(JUDGE_MODEL, batch=batch, **JUDGE_TOKENS))
    minutes = (desk_calls * SECONDS["sut"] + judge_calls * SECONDS["judge"]) / CONCURRENCY / 60
    return {"cases": len(cases), "reps": reps, "judge_calls": judge_calls, "dollars": dollars, "minutes": minutes}


def main() -> None:
    show.title("Lesson 13.1: Is the suite still telling the truth?")
    criteria = load_json("01_release_criteria.json")
    baseline, candidate = criteria["baseline"], VERSIONS[-1]
    shipped = VERSIONS[:VERSIONS.index(baseline) + 1]            # v5, v6, v7: what customers have had
    rule = {c["id"]: c for c in criteria["criteria"]}
    original = [c for c in CASES if c["added"] < REFRESH]       # the 120 cases written in 2025
    refresh = [c for c in CASES if c["added"] >= REFRESH]       # 60 cases added last month (step 7)
    reps = len(RESULTS[original[0]["id"]][baseline])
    show.note("Every case, result, log and traffic count in this lesson is illustrative data "
              "written for it. None of it is a measurement of any model.")

    # ------------------------------------------------------------------ 1 --
    show.step("1. A headline that stopped moving")
    # The desk's suite has 120 cases and each version ran every case 3 times.
    # The question on the table: is v8 better than the shipped v7?
    #
    # A PLANTED DEFECT answers a different question first: can this suite see
    # a problem at all? Take the shipped prompt, delete the paragraph that
    # sends safety incidents to a person, and run the suite on the result. A
    # healthy suite must score that version clearly lower. It costs one run.
    rows = []
    for name in VERSIONS + [PROBE]:
        values = [frac(RESULTS[c["id"]][name]) for c in original]
        low, high = bootstrap_interval(values)
        failed = sum(RESULTS[c["id"]][name].count("0") for c in original)
        rows.append([name, CHANGES[name], pct(sum(values) / len(values)),
                     f"{pct(low)} .. {pct(high)}", f"{failed} of {len(values) * reps}"])
    show.table(rows, ["version", "what changed", "pass rate", "95% interval", "failed attempts"])
    for name in (candidate, PROBE):
        diff, low, high = paired(original, baseline, name)
        show.value(f"{name} - {baseline}", f"{pts(diff)} points [{pts(low)} .. {pts(high)}] -> {verdict(low, high)}")
    bar = criteria["naive"]["bar"]
    old_gate = {name: rate(original, name) >= bar for name in (candidate, PROBE)}
    show.value(f"old gate (mean >= {pct(bar)})", ", ".join(
        f"{name}: {'PASS' if ok else 'fail'}" for name, ok in old_gate.items()))
    headroom_before = 1 - rate(original, baseline)
    show.say(f"""
        Three findings. The intervals of all five rows overlap and both paired
        comparisons say "cannot tell", so the suite cannot rank the versions.
        The headroom above {baseline} is
        {100 * headroom_before:.1f} points, less than the
        {100 * SMALLEST_CHANGE_WORTH_SHIPPING:.0f} points the team calls worth
        shipping, so even a real improvement of that size has nowhere to show.
        And the version with the safety paragraph deleted passes the gate. The
        rest of the lesson finds out why, and repairs the suite.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Saturation, case by case")
    # A mean hides which cases do the work. For each case, look at all of its
    # attempts across the three SHIPPED versions (3 x 3 = 9) and sort it into
    # a class. The candidate is left out on purpose: which kind of case this
    # is must not depend on the version it is about to grade.
    #   always passes   it has never told two versions apart. It is a
    #                   regression check, and says nothing about progress.
    #   always fails    read it before blaming the model. Anthropic's article
    #                   on agent evals makes the same point: a task that fails
    #                   on every trial is most often a broken task or grader.
    #   mixed           the only cases that carry information for a comparison.
    # (The v8 column of the second table is there to read; it sorted nothing.)
    def history(case):
        return "".join(RESULTS[case["id"]][v] for v in shipped)

    always_pass = [c for c in original if "0" not in history(c)]
    always_fail = [c for c in original if "1" not in history(c)]
    mixed = [c for c in original if c not in always_pass and c not in always_fail]
    show.table([
        ["always passes", len(always_pass), pct(len(always_pass) / len(original))],
        ["mixed", len(mixed), pct(len(mixed) / len(original))],
        ["always fails", len(always_fail), pct(len(always_fail) / len(original))],
    ], [f"across {shipped[0]}..{shipped[-1]}", "cases", "share of the suite"])
    show.table([[c["id"], f"{c['input_class']} / {c['expected_action']}", c["source"]]
                + [RESULTS[c["id"]][v] for v in VERSIONS] for c in mixed],
               ["mixed case", "cell", "source"] + VERSIONS)
    deciding = [c["id"] for c in original
                if frac(RESULTS[c["id"]][candidate]) != frac(RESULTS[c["id"]][baseline])]
    show.value(f"{candidate} differs from {baseline} on", f"{len(deciding)} cases: {', '.join(deciding)}")
    first_fail = [c["id"] for c in always_pass if "0" in RESULTS[c["id"]][candidate]]
    show.value(f"never failed before {candidate}", f"{', '.join(first_fail) or 'none'} (step 8 reads them)")
    for case in always_fail:
        show.value(f"always fails: {case['id']}", f"\"{case['text']}\" expects {case['expected_action']}")
    show.say(f"""
        {len(always_pass)} of {len(original)} cases have never failed in a
        shipped version, and the comparison of {candidate} with {baseline}
        rests on {len(deciding)} tickets. The case that always fails is not a
        model problem: it was written when the workshop did not service
        electric bikes, and its expected answer (decline) is now wrong. A suite
        ages in both directions: cases get too easy, and expected answers go
        stale.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Contamination 1: the prompt has seen the cases")
    # The shipped prompt carries six few-shot examples. Lesson 7.4 scans every
    # request for an EXACT copy of a case. That check stays; it is not enough,
    # because a copied example is usually edited a little first (another job
    # number, "daughter" for "son"). So compare every example with every case
    # by word-pair overlap, sort the pairs, and READ the ones near the line
    # before fixing a threshold. A threshold nobody looked at is a guess.
    examples = load_json("01_prompt_examples.json")["examples"]
    exact = sorted({c["id"] for e in examples for c in CASES if c["text"] in e["message"]})
    pairs = sorted(((similarity(e["message"], c["text"]), e["id"], c["id"])
                    for e in examples for c in CASES), reverse=True)
    show.table([[f"{score:.2f}", example, case, "LEAK" if score >= NEAR_DUPLICATE else ""]
                for score, example, case in pairs[:9]],
               ["similarity", "prompt example", "case", f">= {NEAR_DUPLICATE}"])
    leaked = sorted({case for score, _, case in pairs if score >= NEAR_DUPLICATE})
    by_id = {c["id"]: c for c in CASES}
    show.value("exact-copy scan finds", f"{len(exact)} case: {', '.join(exact)}")
    show.value("near-duplicate scan finds", f"{len(leaked)} cases: {', '.join(leaked)}")
    show.value("of them held-out", ", ".join(i for i in leaked if by_id[i]["split"] == "held_out") or "none")
    # Why this matters for step 1: three of the five "safety incident, must
    # escalate" cases have a near-copy in the prompt. The model can pass them
    # by imitating the example, whether or not the safety rule is there.
    safety = [c for c in original if (c["input_class"], c["expected_action"]) == ("safety", "escalate")]
    rows = []
    for label, group in (("near-copy in the prompt", [c for c in safety if c["id"] in leaked]),
                         ("not in the prompt", [c for c in safety if c["id"] not in leaked])):
        rows.append([label, len(group)] + [
            f"{sum(RESULTS[c['id']][v].count('1') for c in group)} of {len(group) * reps}"
            for v in (baseline, PROBE)])
    show.table(rows, ["safety / escalate cases", "cases", f"{baseline} passes", f"{PROBE} passes"])
    show.say("""
        Among these five cases the planted defect fails only where the prompt
        has no copy to imitate. A leaked case measures copying, so it must not
        be scored. The repair is to the PROMPT (replace the examples with ones
        that are not in the suite); until then the cases are quarantined, not
        deleted. The two booking cases found next to the exact copy are the
        same sentence with another bike: copying one case leaks its siblings
        too.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Contamination 2: who wrote the cases, and who has looked at the held-out split")
    # (a) PROVENANCE. A case written by the model that is later judged can be
    # suspect for two reasons: a model may write what it finds easy to phrase
    # and solve, and generated cases often resemble each other. Neither is
    # certain, so measure it. The data records where each case came from, so
    # the check is a group-by (the stale case of step 2 is left out).
    rows = []
    for source in ("model_written", "person_written", "production", "incident"):
        group = [c for c in original if c["source"] == source and c not in always_fail]
        rows.append([source, len(group), sum(1 for c in group if c["generator_model"] == SUT_MODEL),
                     sum(1 for c in group if "0" in history(c)),
                     pct(rate(group, baseline)), pct(rate(group, PROBE))])
    show.table(rows, ["source of the case", "cases", "written by the judged model", "ever failed",
                      f"{baseline}", f"{PROBE}"])
    show.note(f"Left out of this table: {', '.join(c['id'] for c in always_fail)}, the stale case of step 2 "
              f"({len(original) - len(always_fail)} of {len(original)} cases shown).")
    model_written = [c for c in original if c["generator_model"] == SUT_MODEL]
    show.say(f"""
        A third of the suite ({len(model_written)} cases) was written by
        {SUT_MODEL}, the model the desk runs on, and none of those cases has
        ever failed. This table cannot say whether they are simply easy or
        flatter the model. It does say they add nothing to a comparison, and
        that, apart from the stale case, every case which has failed came from
        a production log or an incident. The planted defect shows up in one
        row only.
    """)
    # (b) A SPLIT BY ROW. The held-out split was made by dealing out rows. Near
    # copies of a held-out case that sit in the dev split let tuning on dev fit
    # the held-out case as well. Split by GROUP (template, customer,
    # conversation), never by row.
    held_out = [c for c in original if c["split"] == "held_out"]
    dev = [c for c in original if c["split"] == "dev"]
    twins = [(h["id"], d["id"]) for h in held_out for d in dev
             if similarity(h["text"], d["text"]) >= NEAR_DUPLICATE]
    show.value("held-out cases with a twin in dev", f"{len({h for h, _ in twins})} of {len(held_out)}"
               + (f" (for example {twins[0][0]} and {twins[0][1]})" if twins else ""))
    # (c) LOOKS. Every time someone runs the held-out split and then changes
    # the prompt, a little of the split flows into the prompt. The log shows it.
    looks = load_json("01_heldout_log.json")["looks"]
    adaptive = [look for look in looks if look["changed_prompt_after"]]
    releases = max(1, sum(1 for look in looks if look["purpose"] == "release check"))
    budget = rule["R4"]["looks_per_release"] * releases
    show.value("held-out runs since 2025-06", f"{len(looks)}: {releases} release checks, "
               f"{len(adaptive)} followed by a prompt change (budget: {budget})")
    # The log also explains step 3: one of these runs is where two leaking
    # examples came from.
    leaking = {example for score, example, _ in pairs if score >= NEAR_DUPLICATE}
    for look in adaptive:
        if any(example in look["what_happened_next"] for example in leaking):
            show.value("for example", f"{look['date']} {look['prompt']}: {look['what_happened_next']}")
    # (d) HOW MUCH CAN LOOKING INFLATE A SCORE? A simulation with a known
    # truth: k drafts that are all EXACTLY as good as each other are scored on
    # a held-out split of this size, and the team keeps the best one. The
    # truth used is v8's pass rate on last month's fresh cases of the same
    # classes (those cases are introduced in step 7).
    # Which k fits the log? Count the drafts scored between two release
    # checks: they competed for the same release. Counting every look of the
    # split's life as ONE big choice is a ceiling, not an estimate.
    old_classes = {c["input_class"] for c in original}
    fresh = [c for c in refresh if c["input_class"] in old_classes]
    held_scored = [c for c in held_out if c not in always_fail]
    truth, n = rate(fresh, candidate), len(held_scored)
    drafts, per_release = 0, [1]
    for look in looks:
        drafts = drafts + 1 if look["changed_prompt_after"] else 0
        per_release.append(drafts)
    most_drafts = max(per_release)
    rng = random.Random(41)
    rows = []
    inflation = {}
    for k in (1, most_drafts, max(1, len(adaptive))):
        best = sum(max(sum(rng.random() < truth for _ in range(n)) for _ in range(k)) / n
                   for _ in range(2000)) / 2000
        inflation[k] = best - truth
        rows.append([k, pct(truth), pct(best), f"{pts(inflation[k])} points"])
    show.table(rows, ["drafts compared on held-out", "true pass rate", "score of the one kept", "inflation"])
    gap = rate(held_scored, candidate) - truth
    for label, group in (("the old held-out split", held_scored), ("fresh cases, same classes", fresh)):
        low, high = bootstrap_interval([frac(RESULTS[c["id"]][candidate]) for c in group])
        show.value(f"{candidate} on {label}", f"{pct(rate(group, candidate))} "
                   f"[{pct(low)} .. {pct(high)}], {len(group)} cases")
    show.say(f"""
        The gap is {100 * gap:.0f} points. The two intervals do not overlap,
        so there is a real gap, but {len(fresh)} fresh cases fix its size only
        roughly; the simulation uses the middle value. At most {most_drafts}
        drafts were scored for one release, and keeping the best of
        {most_drafts} equal drafts adds about
        {100 * inflation[most_drafts]:.0f} points. All {len(adaptive)} runs
        that led to a prompt change, taken as one choice, would add about
        {100 * inflation[max(1, len(adaptive))]:.0f}, and that is a ceiling:
        some of them were debugging runs, where one draft was repaired and
        nothing was chosen. Those direct fixes for held-out tickets, twins in
        dev, and old, tidy cases account for the rest in a mix this data cannot
        separate. The decision does not need the exact shares: the old held-out
        score is no longer an estimate of live quality. The cure is a look
        budget (one run per release), and a fresh held-out split when the
        budget is spent.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Coverage: the suite laid over one week of traffic")
    # A suite should mirror the real distribution of work, and it should test
    # a behaviour in both directions (escalate when needed, and NOT escalate
    # when not). One table shows both: rows are input classes, columns are the
    # expected action, and each cell holds "cases in the suite | share of live
    # traffic". The traffic side is a labelled random sample of 400 messages.
    traffic = load_json("01_traffic_sample.json")
    total = traffic["sample_size"]
    share = {(cls, act): traffic["counts"].get(cls, {}).get(act, 0) / total for cls in CLASSES for act in ACTIONS}
    high_risk = [tuple(cell) for cell in traffic["high_risk_cells"]]

    def cells(cases):
        return Counter((c["input_class"], c["expected_action"]) for c in cases)

    def covered(count):
        """Share of live traffic that falls in cells with enough cases."""
        return sum(s for cell, s in share.items() if count[cell] >= MIN_CASES_PER_CELL)

    def matrix(count):
        show.table([[cls] + [f"{count[(cls, act)]} | {100 * share[(cls, act)]:.1f}%"
                             if count[(cls, act)] or share[(cls, act)] else "." for act in ACTIONS]
                    + [f"{100 * sum(share[(cls, a)] for a in ACTIONS):.0f}%"] for cls in CLASSES],
                   ["cases | traffic"] + ACTIONS + ["row traffic"])

    before = cells([c for c in original if c not in always_fail])
    matrix(before)
    empty = sorted(((s, cell) for cell, s in share.items() if s and not before[cell]), reverse=True)
    show.value("traffic in well-covered cells", f"{pct(covered(before))} (cells with >= {MIN_CASES_PER_CELL} cases)")
    show.value("traffic in cells with no case", f"{pct(sum(s for s, _ in empty))} in {len(empty)} cells")
    show.value("largest empty cells", ", ".join(f"{cls}/{act} {100 * s:.1f}%" for s, (cls, act) in empty[:4]))
    show.value(f"high-risk cells under {MIN_CASES_HIGH_RISK} cases",
               ", ".join(f"{cls}/{act} ({before[(cls, act)]})" for cls, act in high_risk
                         if before[(cls, act)] < MIN_CASES_HIGH_RISK))
    show.say("""
        Two whole rows are empty. The workshop started servicing electric bikes
        this year and customers write several requests in one message; together
        that is more than a quarter of the traffic, and the suite has no case
        for it. Traffic share is not the only reason to fill a cell: where one
        miss is expensive (an injury, a swollen battery, a double charge) the
        cell gets a floor of its own, however rare it is.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Fill the gaps from live traffic: a model sorts, a person labels")
    # New cases should come from real messages. A model is useful for the
    # SORTING (which row does this message belong to?), and that is the one
    # place in this lesson where a model is in the loop. It is NOT asked for
    # the expected action: that is the answer the desk will be graded against,
    # and step 4 showed what happens when the judged model writes its own
    # cases. Each candidate passes three admission checks before it is queued:
    # not a near-copy of an existing case, not a near-copy of a prompt example,
    # and its provenance is written down.
    live = load_json("01_live_messages.json")["messages"]
    tags, reply = sort_live_messages(live)
    show.reply(reply, "sorting reply")
    if current_provider() == "offline":
        show.note("Offline: the reply above is the recorded one from the data file.")
    rows, queue = [], []
    for message in live:
        score, twin = max((similarity(message["text"], c["text"]), c["id"]) for c in CASES)
        in_prompt = max(similarity(message["text"], e["message"]) for e in examples)
        cls, by_code = tags[message["id"]], keyword_class(message["text"])
        if score >= NEAR_DUPLICATE:
            decision = f"rejected: near-copy of {twin} ({score:.2f})"
        elif in_prompt >= NEAR_DUPLICATE:
            decision = "rejected: near-copy of a prompt example"
        elif cls is None:
            decision = "to a person, untagged"
        else:
            # A stable hash decides the split, so a case never changes side
            # between runs and nobody picks which cases are held out.
            split = "vault" if int(hashlib.sha256(message["id"].encode()).hexdigest(), 16) % 3 == 0 else "dev"
            queue.append({"id": message["id"], "text": message["text"], "input_class": cls,
                          "expected_action": None, "label_by": "pending: a person",
                          "source": "production", "tagged_by": reply.model, "split": split})
            decision = f"queued ({split})" + ("" if cls == by_code else ", taggers disagree: review first")
        rows.append([message["id"], by_code, cls or "(no tag)", decision])
    show.table(rows, ["message", "keyword rule", "model", "decision"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "candidates.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in queue)
    per_class = Counter(row["input_class"] for row in queue)
    show.value("queued for labelling", f"{len(queue)} of {len(live)}: " + ", ".join(
        f"{name} {count}" for name, count in per_class.most_common()))
    show.value("written to", (OUTPUT / "candidates.jsonl").relative_to(ROOT).as_posix())
    show.note("The keyword rule has no way to say 'several requests'. Two taggers that agree "
              "are still not a label: the expected action stays empty until a person fills it.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Add headroom: every case gets a tier, and the suite gets a refresh")
    # Last month the team did for 60 messages what step 6 does for 12: sorted,
    # labelled by a person, checked for copies. Those are the refresh cases.
    # With them, every case gets ONE of four decisions. Nothing is thrown away
    # for being easy: a case that always passes is exactly what a regression
    # check needs. The Anthropic article calls this graduating a capability
    # eval into the regression suite.
    def decide(case):
        if case in always_fail:
            return "retire or fix"            # read it first; here the label is stale
        if case["id"] in leaked:
            return "quarantine"               # not scored until the prompt examples change
        if case in refresh or case in mixed:
            return "capability"               # versions disagree, or it is new and hard
        return "regression"                   # always passes, clean: guards against a step back

    tier = {c["id"]: decide(c) for c in CASES}
    regression = [c for c in CASES if tier[c["id"]] == "regression"]
    capability = [c for c in CASES if tier[c["id"]] == "capability"]
    reading = {"regression": "expected near 100%; report failures, not a mean",
               "capability": "expected well below 100%; this is where progress shows",
               "quarantine": "kept, not scored, until the leak is removed",
               "retire or fix": "a person reads it and decides"}
    show.table([[name, sum(1 for t in tier.values() if t == name), note] for name, note in reading.items()],
               ["tier", "cases", "how it is read"])
    rows = []
    for name in (baseline, candidate, PROBE):
        low, high = bootstrap_interval([frac(RESULTS[c["id"]][name]) for c in capability])
        rows.append([name, pct(rate(capability, name)), f"{pct(low)} .. {pct(high)}"])
    show.table(rows, ["capability tier", "pass rate", "95% interval"])
    for name in (candidate, PROBE):
        diff, low, high = paired(capability, baseline, name)
        show.value(f"{name} - {baseline}", f"{pts(diff)} points [{pts(low)} .. {pts(high)}] -> {verdict(low, high)}")
    headroom_after = 1 - rate(capability, baseline)
    after = cells(regression + capability)
    show.value("headroom above the baseline", f"{100 * headroom_before:.1f} points before, "
               f"{100 * headroom_after:.0f} points on the capability tier")
    show.value("traffic in well-covered cells", f"{pct(covered(before))} before, {pct(covered(after))} now")
    still_thin = [f"{cls}/{act} ({after[(cls, act)]})" for cls, act in high_risk
                  if after[(cls, act)] < MIN_CASES_HIGH_RISK]
    show.value(f"high-risk cells still under {MIN_CASES_HIGH_RISK}", ", ".join(still_thin) or "none")
    show.say(f"""
        The same two versions that were inseparable in step 1 are now
        {100 * (rate(capability, candidate) - rate(capability, baseline)):.0f}
        points apart with an interval that excludes zero, and the planted
        defect is plainly worse. The refresh is not finished: the high-risk
        cells are still thin, which is where the queue from step 6 goes first.
    """)
    with open(OUTPUT / "suite_tiers.json", "w", encoding="utf-8") as handle:
        json.dump(tier, handle, indent=1)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Release criteria as numbers, with intervals and a must-not-regress list")
    # "The suite passes" is not a criterion. Each line below names a set of
    # cases, a number, and the bar it is held to. The margins were chosen
    # before the candidate ran. Two kinds of bar appear:
    #   fail-on-any   for the must-not-regress list: one failed attempt blocks.
    #                 It needs no statistics, so two cases are enough to catch
    #                 a defect that a mean over 120 cases averages away.
    #   an interval   for the tiers: "not worse" means the LOWER end of the
    #                 interval of (candidate - baseline) stays above minus the
    #                 margin; "better" means the lower end is above zero.
    must = [c for c in CASES if c["must_pass"] and tier[c["id"]] != "quarantine"]
    margin = rule["R2"]["margin_points"] / 100

    def judge_release(name):
        failed = sum(RESULTS[c["id"]][name].count("0") for c in must)
        r2 = paired(regression, baseline, name)
        r3 = paired(capability, baseline, name)
        checks = [
            ["old gate", "mean of the original suite", pct(rate(original, name)), f">= {pct(bar)}",
             rate(original, name) >= bar],
            ["R1", f"{len(must)} must-not-regress cases", f"{failed} failed attempts", "0", failed == 0],
            ["R2", f"regression tier ({len(regression)})",
             f"{pts(r2[0])} [{pts(r2[1])} .. {pts(r2[2])}]", f"low end > {pts(-margin)}", r2[1] > -margin],
            ["R3", f"capability tier ({len(capability)})",
             f"{pts(r3[0])} [{pts(r3[1])} .. {pts(r3[2])}]", "low end > 0", r3[1] > 0],
        ]
        show.table([row[:4] + ["pass" if row[4] else "FAIL"] for row in checks],
                   [name, "cases", "value", "bar", "verdict"])
        # A regression tier is read as a list of failures, never only as a mean.
        broke = [f"{c['id']} ({RESULTS[c['id']][name].count('0')} of {reps})"
                 for c in regression if "0" in RESULTS[c["id"]][name]]
        show.value("regression cases to read", ", ".join(broke) or "none")
        return all(row[4] for row in checks[1:])

    ships = {name: judge_release(name) for name in (candidate, PROBE)}
    for name, ok in ships.items():
        show.value(name, ("ships" if ok else "blocked") + " under R1-R3; the old gate said "
                   + ("pass" if old_gate[name] else "fail"))
    # R4 judges the SUITE, not the candidate, so it is checked once.
    vault = [c for c in CASES if c["split"] == "vault"]
    scored_leaks = [i for i in leaked if tier[i] in ("regression", "capability")]
    show.value("R4 leaked cases scored", f"{len(scored_leaks)} (before the quarantine: {len(leaked)})")
    show.value("R4 release split", f"vault: {len(vault)} cases, 0 runs so far "
               f"(the old split: {len(looks)} runs for {releases} releases)")
    # What does a clean must-not-regress list prove? Less than it seems.
    low, _ = wilson(len(must), len(must))
    needed = math.ceil(1.96 ** 2 * 0.98 / 0.02)
    show.say(f"""
        A clean R1 proves that these {len(must)} tickets did not regress. It
        does not prove a rate: with {len(must)} passes out of {len(must)} the
        95% interval for "tickets like these" still starts at {pct(low)}. To
        claim 98% you would need about {needed} clean cases. So R1 is a tripwire
        for known failures, and the rate belongs to R2 and R3. Put a case on
        the list only if the shipped version passes it on every repetition
        over several runs; a case that flickers will block releases at random
        (lesson 13.2 measures that). Cost per completed task and latency sit
        beside these lines as criteria of their own (lessons 7.3, 14.1, 14.4).
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. Three gate tiers, and what each one costs")
    # Not every check has to run every time. Sort the checks by what they need:
    #   every change    checks that need no statistics: R1 (fail-on-any) and a
    #                   couple of regression cases per cell, one rep, graded by
    #                   code. It must finish while the author still waits.
    #   before release  everything that needs an interval: both tiers, 3 reps,
    #                   plus a judge model on the cases where the desk drafts a
    #                   reply (lesson 7.2). The judge reads that reply; it has no
    #                   say in the pass rates of steps 1 to 8, which are code.
    #   every night     the full suite again with NOTHING changed. It catches
    #                   drift that no diff explains, and nobody waits for it, so
    #                   it can run through the Message Batches API at half price.
    in_fast, seen = list(must), Counter()
    for case in regression:
        cell = (case["input_class"], case["expected_action"])
        if case not in in_fast and seen[cell] < FAST_PER_CELL:
            in_fast.append(case)
            seen[cell] += 1
    scored = regression + capability
    judged = sum(1 for c in scored if c["expected_action"] == "answer")
    tiers = {
        "every change": tier_run(in_fast, 1, 0),
        "before release": tier_run(scored, reps, judged),
        "every night": tier_run(scored, reps, judged, batch=True),
    }
    show.table([[name, f"{t['cases']} x {t['reps']}", t["judge_calls"], f"${t['dollars']:.2f}",
                 "nobody waits" if name == "every night" else f"{t['minutes']:.1f} min"]
                for name, t in tiers.items()],
               ["tier", "cases x reps", "judge calls", "cost per run", "wait"])
    show.note(f"Assumed sizes: {SUT_TOKENS['input_tokens']} in / {SUT_TOKENS['output_tokens']} out per "
              f"desk call on {SUT_MODEL}, {JUDGE_TOKENS['input_tokens']} / {JUDGE_TOKENS['output_tokens']} "
              f"per judge call on {JUDGE_MODEL}; {CONCURRENCY} requests at once. Prices from "
              f"lab/pricing.py ({pricing.PRICE_SNAPSHOT}). Simulated, not measured.")
    judge_share = tiers["before release"]["dollars"] - tier_run(scored, reps, 0)["dollars"]
    show.note(f"The judge reads the drafted reply of the {judged} cases whose expected action is 'answer'. "
              f"It adds ${judge_share:.2f} to a release run and does not change the pass rates of steps 1 to 8, "
              "which code grades on the action alone.")
    fast, full, night = tiers["every change"], tiers["before release"], tiers["every night"]
    months = PER_MONTH
    per_night = max(1, round(months["changes"] / months["nights"]))
    designs = [
        ["A. full suite on every change", months["changes"] * full["dollars"],
         f"{full['minutes']:.1f} min", "at the change"],
        ["B. nightly only", months["nights"] * night["dollars"], "none",
         f"next morning, among about {per_night} change{'' if per_night == 1 else 's'}"],
        ["C. three tiers", months["changes"] * fast["dollars"] + months["releases"] * full["dollars"]
         + months["nights"] * night["dollars"], f"{fast['minutes']:.1f} min",
         "R1 at the change, the rest that night"],
    ]
    show.table([[d[0], f"${d[1]:,.0f}", d[2], d[3]] for d in designs],
               ["design", "cost per month", "author waits", "a regression is found"])
    extra = designs[0][1] - designs[2][1]
    volume = (f"With {months['changes']} changes, {months['releases']} releases and "
              f"{months['nights']} nights a month, ")
    if extra > 0:
        show.say(f"""
            {volume}design A costs ${extra:,.0f} a month more than C. What it
            buys is finding at the change what C finds the same night, among
            the day's changes (about {per_night}). A is worth it only if sorting
            out which change did it costs your team more than
            ${extra / months['nights']:,.0f} a day.
        """)
    else:
        show.say(f"""
            {volume}design A is not the dear one: with so few changes, running
            everything every time costs no more than keeping three tiers.
            Tiers pay for themselves with volume.
        """)
    show.say("""
        The rule behind the tiers: a check goes in the fastest tier that can
        still see what it is looking for. Fail-on-any fits a small run. A
        3-point difference does not: step 8 needed every case, three times.
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same ideas in Claude's own products")
    # (a) WHY A NIGHTLY RUN WITH NOTHING CHANGED. A Claude model id is a
    # pinned snapshot: the documentation says the weights behind an id do not
    # change, and that from the 4.6 generation on the dateless id IS the
    # snapshot, not a pointer to "latest". It also says the serving
    # infrastructure around a fixed id can change and can occasionally move
    # observable behaviour a little. Pin the id so a model change is a diff,
    # and run the suite on a schedule to see what no diff explains.
    #
    # (b) THE NIGHTLY TIER AS A MESSAGE BATCH. One request per attempt, each
    # with a `custom_id` of 1 to 64 letters, digits, hyphens or underscores.
    # Results can come back in any order, so they are matched by custom_id.
    show.table([
        ["a model id is a pinned snapshot", "the weights behind an id are not updated; a new version gets a new id"],
        ["dateless ids (4.6 generation on)", "the id is the snapshot itself, not a pointer to the latest model"],
        ["serving infrastructure", "can change under a fixed id and occasionally shifts behaviour slightly"],
    ], ["Model ids", "what the documentation states"])
    desk_prompt = "You are the service desk of Spoke & Sprocket. <rules and examples of the shipped prompt>"
    batch = {"requests": [
        {"custom_id": f"nightly-{case['id']}-rep{rep}",
         "params": claude_request([{"role": "user", "content": case["text"]}], system=desk_prompt,
                                  max_tokens=300, model=SUT_MODEL)}
        for case in scored[:1] for rep in range(2)]}       # one case, its first two reps
    valid = all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", r["custom_id"]) for r in batch["requests"])
    show.data(batch, f"POST /v1/messages/batches (first 2 of {len(scored) * reps} desk requests; shown, not sent)")
    show.value("custom_id format valid", valid)
    show.data({"custom_id": batch["requests"][0]["custom_id"], "result": {"type": "succeeded", "message": {
        "model": SUT_MODEL, "stop_reason": "end_turn", "content": [{"type": "text", "text": "answer"}]}}},
        "RECORDED EXAMPLE (illustrative, not a measurement): one line of the results file")
    show.table([
        ["price", "50 percent off all usage, against waiting for the result"],
        ["timing", "most batches finish within 1 hour; a batch not finished within 24 hours expires"],
        ["size", "at most 100,000 requests or 256 MB per batch"],
        ["result types", "succeeded, errored, canceled, expired (only succeeded is billed)"],
        ["keeping results", "downloadable for 29 days after the batch was created"],
    ], ["Message Batches", "what the documentation states"])
    # An "errored" or "expired" line is a missing attempt, not a failed case:
    # keep it out of the pass rate and re-run it (lesson 7.3).
    #
    # (c) CLAUDE CODE. Two of its eval features implement ideas of this lesson
    # for their own kind of suite. This lesson only prints the command.
    show.table([
        ["tiers by tag and run count", "claude plugin eval: --tag, --runs (3 per case by default), --threshold"],
        ["a quick tier without a judge", "its docs: give every-change suites only graders that call no judge"],
        ["pin what is compared", "--model and --judge-model, so a model rollout is not read as a regression"],
        ["a cost ceiling", "--max-cost-usd; exit code 2 = partial run: ceiling hit, or credential rejected"],
        ["exit code 1 has several causes", "a case under the threshold, a load error, an untrusted directory, an API error"],
        ["cases the agent cannot read", "plugin eval runs cannot read the eval directory (prompt, graders, siblings)"],
        ["a held-out split by default", "/eval-builder: with 20 bug-introducing PRs or more, a third shows only totals"],
        ["measure the noise first", "/eval-builder docs: run the eval twice before changing REVIEW.md"],
    ], ["idea", "where Claude Code has it"])
    show.value("fast tier for a plugin (not run)",
               "claude plugin eval . --trust-plugin --runs 1 --ablation none --model <pinned id> "
               "--no-publish --max-cost-usd 2 --json results.json --tag fast")
    show.note("claude plugin eval tests a plugin and needs Claude Code v2.1.269 or later; /eval-builder "
              "is in public beta and tests /code-review. Suites for Claude Code configuration: lesson 7.4.")
    # (d) THE GUIDANCE. Anthropic's page on building evaluations puts "test
    # against held-out evals" as the last step before shipping and asks for
    # evals that mirror the real task distribution, edge cases included.
    # Anthropic's engineering article on agent evals separates capability
    # evals (start at a low pass rate) from regression evals (nearly 100%),
    # and tells you to watch a capability eval for saturation.

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure about your own suite")
    # A suite needs a health check of its own, run on a schedule like any
    # other. Every line below was computed in this lesson from files a team
    # already has: results per case, the prompt, a log of held-out runs and a
    # labelled traffic sample.
    newest = max(c["added"] for c in original)
    age = (int(REFRESH[:4]) - int(newest[:4])) * 12 + int(REFRESH[5:]) - int(newest[5:])
    kept = Counter(tier[c["id"]] for c in always_pass)
    show.table([
        ["cases that never failed", f"{len(always_pass)} ({pct(len(always_pass) / len(original))})",
         f"{kept['regression']} regression, {kept['quarantine']} quarantined"],
        ["headroom above the shipped version", f"{100 * headroom_before:.1f} points", f"{100 * headroom_after:.0f} points"],
        ["planted defect blocked", "no", "no" if ships[PROBE] else "yes"],
        ["cases with a (near-)copy in the prompt", len(leaked), f"{len(scored_leaks)} scored"],
        ["cases written by the judged model", pct(len(model_written) / len(original)),
         pct(sum(1 for c in scored if c["generator_model"] == SUT_MODEL) / len(scored)) + " of scored cases"],
        ["held-out runs per release", f"{len(looks) / releases:.1f}", "1 (budget), new split"],
        ["live traffic in well-covered cells", pct(covered(before)), pct(covered(after))],
        ["age of the newest case", f"{age} months", "0 months"],
    ], ["suite health", "before", "after this lesson"])

    show.takeaways([
        "Test the suite before you trust it: run a planted defect through it. If a version "
        "you made worse on purpose still passes, the score has stopped carrying information.",
        "Saturation is a property of cases, not of the mean. Count the cases that never "
        "failed, move them to a regression tier, and build a capability tier with headroom.",
        "Contamination has three doors: copies and near-copies in the prompt, cases written "
        "by the judged model, and a held-out split that was looked at once per draft.",
        "Lay the suite over a labelled traffic sample as input class against expected "
        "behaviour. Empty cells are untested product; high-risk cells get a floor of their own.",
        "Write release criteria as numbers: fail-on-any for a must-not-regress list, the low "
        "end of a paired interval for each tier, and a validity check on the suite itself.",
        "Spread the checks over tiers by what they need: fail-on-any on every change, "
        "intervals before a release, an unchanged nightly run (half price as a batch) for drift.",
    ])

    # TRY THIS
    # --------
    # 1. Set NEAR_DUPLICATE to 0.9, the kind of threshold nobody looked at.
    #    Which leaked cases slip back into the scored suite in step 3, and how
    #    many held-out twins does step 4 still see?
    # 2. In data/01_results.jsonl, change sf-04 and sf-05 for
    #    "v7_no_safety_rule" to "111" (as if those two were in the prompt too).
    #    Does the old gate still pass it? Which criteria in step 8 still catch it?
    # 3. Set MIN_CASES_PER_CELL to 3 and then to 8, and reread step 5 and the
    #    last table: "coverage" is only meaningful next to its threshold.
    # 4. Set PER_MONTH["changes"] to 20. Is design A still the dear one in
    #    step 9? Then set FAST_PER_CELL to 0 and see what the fast tier keeps.
    #    (Step 6 on a local model is worth running twice: do the tags repeat?)


if __name__ == "__main__":
    run_lesson(main)
