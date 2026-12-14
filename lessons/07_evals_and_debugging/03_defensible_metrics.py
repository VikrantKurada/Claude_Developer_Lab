"""
Lesson 7.3: Numbers you can defend - confusion matrix, noise floor and zeros that are not failures

WHAT YOU WILL LEARN
-------------------
* Which metric fits which kind of output, and why accuracy alone hides the
  trade-off on a labelled yes/no task (precision, recall, specificity,
  false-positive rate, and the "always say no" baseline).
* Why one run is a point estimate, how big the run-to-run noise is
  (roughly 1/sqrt(cases x reps) for a pass rate), and how to say "cannot
  tell" with an interval instead of guessing.
* That every zero has a cause: a wrong answer, a refusal, a cut-off reply, a
  timeout or an overloaded server. Each is recorded differently, and "no
  answer" is never the same as "the answer is no".
* How to recompute a headline from the raw rows, put cost and latency next
  to quality as their own columns, and gate rare dangerous behaviour with
  fail-on-any instead of an average.
* How the same repeated runs show consistency (any rep passed against all
  reps passed) and which cases both versions already pass every time.

WHY IT MATTERS
--------------
Someone will ask "is version 2 really better?" before you ship it. If your
answer is one accuracy number from one run, it can be wrong in three ways at
once: it can hide that v2 now misses the angry customers, the difference can
be pure luck, and a rate-limit error can have been counted as a wrong answer.
A number that names its denominator, its interval and its failure classes
survives that review. A number that does not leads to shipping a regression
or throwing away a real improvement.

HOW TO RUN
----------
    python run.py 7.3                    steps 1-7 use illustrative data; step 8 runs your local model
    python run.py 7.3 --offline          everything scripted, the same output every run
    python run.py 7.3 --provider claude  step 8 makes 3 small Claude calls and prices them

WORDS USED
----------
positive / negative  the two labels of a yes/no task; here "needs a human" is positive.
confusion matrix     the four counts TP, FP, FN, TN (true/false positives/negatives).
precision            of the cases flagged yes, how many really were yes. TP / (TP + FP)
recall               of the real yes cases, how many were caught. TP / (TP + FN)
specificity          of the real no cases, how many were left alone. TN / (TN + FP)
false-positive rate  1 - specificity: how often a no case is wrongly flagged.
rep                  one repetition of the same case. 25 cases x 2 reps = 50 attempts.
noise floor          how far a score moves by luck alone at this case and rep count.
any / all reps       a case counts as passed if at least one of its k reps passed
                     (pass@k), or only if all k passed (pass^k). Here k = 2.
headroom             how far the score can still rise (ceiling minus baseline).
interval             a range that probably holds the true value (here a 95% interval).
"""

import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    ROOT, Script, chat, claude_model, claude_request, current_provider,
    estimate_tokens, pricing, run_lesson, show,
)

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_7_3"     # files this lesson writes at run time


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def load_jsonl(name):
    lines = (DATA / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def pct(value):
    """0.8421 -> '84.2%'; None (a rate with a zero denominator) -> 'n/a'."""
    return "n/a" if value is None else f"{100 * value:.1f}%"


def ratio(top, bottom):
    """A rate that says 'not defined' instead of crashing or pretending to be 0."""
    return None if bottom == 0 else top / bottom


# --------------------------------------------------------------------------- #
# Confusion-matrix arithmetic (step 2)
# --------------------------------------------------------------------------- #

def confusion(labels, predictions):
    """Count the four cells. A label is True when the ticket needs a human."""
    cells = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for truth, guess in zip(labels, predictions):
        if guess and truth:
            cells["TP"] += 1
        elif guess and not truth:
            cells["FP"] += 1
        elif truth:
            cells["FN"] += 1
        else:
            cells["TN"] += 1
    return cells


def rates(c):
    return {
        "accuracy": ratio(c["TP"] + c["TN"], sum(c.values())),
        "precision": ratio(c["TP"], c["TP"] + c["FP"]),
        "recall": ratio(c["TP"], c["TP"] + c["FN"]),
        "specificity": ratio(c["TN"], c["TN"] + c["FP"]),
        "false_pos_rate": ratio(c["FP"], c["TN"] + c["FP"]),
    }


# --------------------------------------------------------------------------- #
# Noise: a seeded simulator and a bootstrap interval (steps 3 and 4)
# --------------------------------------------------------------------------- #

# Each simulated case has a fixed chance of passing. The pattern repeats every
# five cases, so any case count that is a multiple of 5 has a true pass rate of
# exactly 0.64 (baseline) or 0.72 (candidate). The simulator KNOWS the truth,
# which is what lets us check whether a measurement finds it.
BASELINE_P = [0.92, 0.84, 0.64, 0.44, 0.36]
CANDIDATE_P = [0.08 + p for p in BASELINE_P]
SMALLEST_CHANGE_WORTH_SHIPPING = 0.05    # a product decision, not a statistic


def simulate(pattern, cases, reps, rng):
    """Per-case pass fraction: for each case, the share of its reps that passed."""
    scores = []
    for i in range(cases):
        p = pattern[i % len(pattern)]
        passes = sum(1 for _ in range(reps) if rng.random() < p)
        scores.append(passes / reps)
    return scores


def bootstrap_interval(values, rng, draws=2000):
    """95% interval for the mean of `values` by resampling CASES with replacement.

    The idea in plain words: pretend the cases we have are the whole world,
    draw a new set of the same size from them many times, and see how much the
    mean moves. The middle 95% of those means is the interval. No formulas, no
    libraries, and it works for any per-case score (pass fraction, difference)."""
    means = []
    for _ in range(draws):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


# --------------------------------------------------------------------------- #
# Failure classes (step 5)
# --------------------------------------------------------------------------- #

def classify_attempt(row):
    """Give every attempt a class BEFORE anything is counted.

    Order matters: an attempt that never produced output cannot be judged on
    its content, so errors are checked first, then the stop_reason, and only a
    normal, complete reply is graded as a pass or a genuine failure."""
    error = row.get("error")
    if error:
        # No scorable output at all. A wall-clock ceiling firing is a timeout;
        # an overloaded / rate-limited / 5xx reply after retries is the
        # serving side or our harness, not the model's skill.
        return "timeout" if error.get("type") == "wall_clock_timeout" else "harness_or_serving_error"
    if row.get("stop_reason") == "refusal":
        return "refusal"            # a real outcome, but its own metric
    if row.get("stop_reason") == "max_tokens":
        return "truncated"          # counted and shown, kept out of the mean
    return "pass" if row.get("grade") == 1 else "genuine_failure"


def careless_parse(text):
    """The bug: anything that is not clearly 'yes' becomes 'no'."""
    return "yes" in text.lower()


def careful_parse(text):
    """True for yes, False for no, None for 'no answer' (empty, garbled, cut off)."""
    words = text.strip().lower()
    if words in ("yes", "no"):
        return words == "yes"
    return None


def main() -> None:
    show.title("Lesson 7.3: Numbers you can defend")
    provider = current_provider()

    # ------------------------------------------------------------------ 1 --
    show.step("1. First, a metric that fits the output")
    # The grading method follows the SHAPE of the output. Anthropic's docs on
    # developing test cases (platform.claude.com, "Test and evaluate") give one
    # worked example per shape; they are listed here so the rest of the lesson
    # (all yes/no and pass/fail metrics) is seen in context. Exact match is
    # code; cosine similarity compares embedding vectors (lists of numbers that
    # stand for meaning) of two texts, near 1.0 = very similar; ROUGE-L
    # measures the longest common subsequence of a summary and a reference:
    # the longest list of words found in both in the same order (other words
    # may sit in between); the last two ask a grader model (lesson 7.2 is
    # about trusting one), either for a Likert score (a rating on a fixed
    # scale, here 1 to 5) or for a plain yes/no verdict.
    show.table([
        ["a label from a fixed set", "exact match (code)", "task fidelity, e.g. sentiment"],
        ["answers to reworded questions", "cosine similarity of embeddings", "consistency"],
        ["a summary with a reference", "ROUGE-L", "relevance and coherence"],
        ["free text with a target tone", "model judge, Likert scale 1-5", "tone and style"],
        ["free text, yes/no property", "model judge, binary yes/no", "e.g. leaks private data?"],
    ], headers=["output shape", "grading method", "what it measures"])
    show.say("""
        Whatever the method, the numbers it produces need the same care. That
        care is the subject of this lesson.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Accuracy can lie: look at all four cells")
    # The task: "does this support ticket need a human?" 50 tickets labelled by
    # a person, 8 of them positive (needs a human), and the answers of two
    # prompt versions, v1 and v2. The data file is illustrative: it was written
    # for this lesson to show the arithmetic, it is not a measurement. The
    # same is true of the logs used in steps 5, 6 and 7.
    #
    # CLASS BALANCE. With 8 positives in 50, a "classifier" that always says no
    # is right 42 times: 84% accuracy while catching nobody. That majority-class
    # baseline must be printed next to every model score, or 84% sounds good.
    #
    # BOTH DIRECTIONS. "Always yes" catches every positive (recall 1.0) and
    # annoys every negative. A test set that checks only "does it escalate when
    # it should" lets always-yes score perfectly. It also needs "does it NOT
    # escalate when it should not". The same holds for tool use, search and
    # refusals: test that the behaviour happens AND that it stays away.
    data = load_json("03_escalation_predictions.json")["cases"]
    labels = [case["needs_escalation"] for case in data]
    variants = {
        "always_no": [False] * len(labels),
        "always_yes": [True] * len(labels),
        "v1": [case["v1"] for case in data],
        "v2": [case["v2"] for case in data],
    }
    rows = []
    for name, predictions in variants.items():
        cells = confusion(labels, predictions)
        r = rates(cells)
        rows.append([name, f"{cells['TP']}/{cells['FP']}/{cells['FN']}/{cells['TN']}",
                     pct(r["accuracy"]), pct(r["precision"]), pct(r["recall"]),
                     pct(r["specificity"]), pct(r["false_pos_rate"])])
    show.table(rows, headers=["variant", "TP/FP/FN/TN", "accuracy", "precision",
                              "recall", "specificity", "false pos"])
    show.note("The data in steps 2, 5, 6 and 7 is illustrative, written for this lesson; "
              "it is not a measurement of any model.")
    # v2 wins on accuracy (92% against 88%) because it never raises a false
    # alarm. But its recall fell from 75% to 50%: it lets half of the customers
    # who need a person get an automated reply. Which side matters is a product
    # decision; the metric's job is to make the trade visible.
    show.say("""
        v2 has the higher accuracy, and a support lead would still pick v1: a
        missed escalation (an injured or double-charged customer left with a bot)
        costs far more than four extra tickets a person glances at. Accuracy
        alone would have shipped v2.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. One run is a point estimate")
    # Model output is non-deterministic: the same case can pass on one run and
    # fail on the next. So a score from ONE run is a point estimate with no
    # error bar, and "version B scored 72%, version A scored 64%" from one run
    # each compares two lucky (or unlucky) draws.
    #
    # Below, one UNCHANGED build (true pass rate exactly 64%) is measured 20
    # times on 25 cases with 1 rep. A seeded random generator stands in for the
    # model, so the numbers are the same on every run of this lesson.
    #
    # Why not just switch randomness off? Current Claude models reject the
    # sampling parameters (temperature, top_p, top_k) with a 400 error: on
    # Opus 5.5 and the Fable models any value, on Sonnet 5.5 and Haiku 5.5
    # any non-default value (and any value at all on API version 2026-10-21).
    # So "temperature 0" is not available, and variance has to be MEASURED
    # with reps, not removed with a knob. Lesson 1.2 covers sampling and
    # non-determinism in more depth.
    rng = random.Random(7)
    measured = sorted(sum(simulate(BASELINE_P, 25, 1, rng)) / 25 for _ in range(20))
    show.value("20 runs, same build", " ".join(f"{100 * m:.0f}" for m in measured))
    show.value("lowest / highest", f"{pct(measured[0])} / {pct(measured[-1])}  (truth: 64.0%)")
    show.say(f"""
        Nothing changed between these runs, yet the score spanned
        {100 * (measured[-1] - measured[0]):.0f} points. Any "improvement" smaller
        than that, seen once, may be nothing at all.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Is the difference real? Noise floor and a paired interval")
    # NOISE FLOOR. For a pass rate, the 95% interval on a paired difference is
    # roughly +/- 1/sqrt(cases x reps): 25 x 2 is about +/- 14 points, 100 x 2
    # about +/- 7. It is a rule of thumb for planning; the bootstrap interval
    # below is the measurement.
    #
    # PAIRED means both versions run on the SAME cases and we subtract case by
    # case. Easy and hard cases then cancel out, so the difference is less
    # noisy than comparing two separate averages.
    #
    # The levers when the floor is too high, cheapest first: more reps, more
    # cases, a pairwise or continuous metric instead of pass/fail, or iterating
    # on the cases that discriminate and confirming once on the full set.
    rows = []
    for cases, reps in [(25, 2), (100, 2), (100, 4)]:
        base = simulate(BASELINE_P, cases, reps, rng)
        cand = simulate(CANDIDATE_P, cases, reps, rng)
        differences = [c - b for b, c in zip(base, cand)]
        low, high = bootstrap_interval(differences, rng)
        if low > 0:
            verdict = "candidate is better"
        elif high < 0:
            verdict = "candidate is worse"
        else:
            verdict = "cannot tell"
        rows.append([f"{cases} x {reps}", f"+/- {100 / math.sqrt(cases * reps):.1f}",
                     pct(sum(base) / cases), pct(sum(cand) / cases),
                     f"{100 * sum(differences) / cases:+.1f}",
                     f"{100 * low:+.1f} .. {100 * high:+.1f}", verdict])
    show.table(rows, headers=["cases x reps", "noise floor", "baseline", "candidate",
                              "diff", "95% interval", "verdict"])
    show.say("""
        The true improvement is 8 points in every row. Whether we can SEE it
        depends on the design: an interval that includes 0 means "cannot tell",
        and that is the honest answer to give.
    """)
    # Before any paid run, put three numbers side by side. If the noise floor is
    # larger than the headroom or than the smallest change worth shipping, the
    # eval cannot show the win you are after, however good the change is.
    #
    # SATURATION. A baseline at 95% or more leaves no room to show progress: the
    # last points mostly measure format quirks and grader tie-breaks. A baseline
    # at 0% is more often a broken case or grader than an impossible task.
    # The end of step 7 shows a first check on per-case rows: which cases do both
    # versions pass in every rep? Lesson 13.1 covers the rest: detecting a
    # saturated suite, adding headroom and refreshing the cases.
    floor = 1 / math.sqrt(25 * 2)
    show.table([
        ["noise floor at 25 x 2", f"+/- {100 * floor:.1f} points"],
        ["headroom (100% - 64% baseline)", f"{100 * (1 - 0.64):.0f} points"],
        ["smallest change worth shipping", f"{100 * SMALLEST_CHANGE_WORTH_SHIPPING:.0f} points"],
    ], headers=["say these together", "value"])
    if floor > min(SMALLEST_CHANGE_WORTH_SHIPPING, 1 - 0.64):
        show.note(f"The floor ({100 * floor:.0f}) is bigger than a change we care about: add "
                  "reps or cases before spending money on comparisons (100 x 4 gives 5).")
    else:
        show.note("25 x 2 can resolve a change of this size; the comparison is worth running.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Every zero has a cause")
    # An illustrative log of 40 attempts (20 cases x 2 reps). Each row carries
    # the reply's stop_reason (the API's own word for why the reply ended:
    # "end_turn" = finished normally) or, if no reply came back, an error.
    # A naive scorer counts anything that is not a pass as 0. But the zeros
    # have five different causes:
    #
    #   genuine_failure            the model answered, and the answer is wrong.
    #   refusal                    stop_reason "refusal": the reply was declined
    #                              (HTTP 200, not an error). A real outcome, but
    #                              recorded as its own metric so refusal-zeros
    #                              and capability-zeros are never summed.
    #   truncated                  stop_reason "max_tokens": the reply was cut
    #                              off. Counted and shown, left out of the mean,
    #                              and usually a max_tokens setting to fix.
    #   harness_or_serving_error   e.g. HTTP 529 "overloaded" still failing after
    #                              the SDK's automatic retries, or a bug in our
    #                              own test runner (the "harness").
    #   timeout                    our own wall-clock ceiling fired.
    # The last two produced NO scorable output, so they go to an errors.jsonl
    # "sidecar" (a second file kept beside the results) and never into
    # results.jsonl: they say nothing about the model, and a row in the
    # results would also stop a resumed run from retrying them.
    attempts = load_jsonl("03_mixed_attempts.jsonl")
    for row in attempts:
        row["class"] = classify_attempt(row)
    count = {name: sum(1 for r in attempts if r["class"] == name)
             for name in ("pass", "genuine_failure", "refusal", "truncated",
                          "harness_or_serving_error", "timeout")}
    show.value("classes", count)

    # Rows that did produce a reply go to results.jsonl with a status field:
    # "truncated" for a cut-off reply (so a report can leave it out of the
    # mean), "ok" for everything else, refusals included.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    no_output = ("harness_or_serving_error", "timeout")
    errors = [r for r in attempts if r["class"] in no_output]
    results = [dict(r, status="truncated" if r["class"] == "truncated" else "ok")
               for r in attempts if r["class"] not in no_output]
    with open(OUTPUT / "results.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in results)
    with open(OUTPUT / "errors.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in errors)
    show.value("written", f"{len(results)} rows -> results.jsonl, {len(errors)} -> errors.jsonl")
    show.value("folder", OUTPUT.relative_to(ROOT).as_posix())

    # Denominators. Quality = passes / graded answers (pass + genuine failure).
    # Refusals get their own rate over all complete replies. Some teams fold
    # refusals into one "ok rows" pass rate instead; either way, say which.
    graded = count["pass"] + count["genuine_failure"]
    answered = graded + count["refusal"]                        # status ok rows
    show.table([
        ["naive pass rate", pct(count["pass"] / len(attempts)), f"{count['pass']} / {len(attempts)} attempts"],
        ["quality (capability)", pct(ratio(count["pass"], graded)), f"{count['pass']} / {graded} graded answers"],
        ["refusal rate", pct(ratio(count["refusal"], answered)), f"{count['refusal']} / {answered} ok rows"],
        ["truncated (not in mean)", str(count["truncated"]), "fix max_tokens, re-run"],
        ["errors (sidecar)", str(len(errors)), "not the model; re-run them"],
    ], headers=["metric", "value", "numerator / denominator"])
    show.say(f"""
        Same {len(attempts)} attempts, two numbers: {pct(count["pass"] / len(attempts))}
        and {pct(ratio(count["pass"], graded))}. The second is the model's quality;
        the other lines explain the rest. Always print the denominator next to
        the rate.
    """)

    # "NO ANSWER" IS NOT "NEGATIVE ANSWER". Imagine the escalation classifier
    # from step 2 crashed on every ticket and returned empty text. A parser
    # that maps everything-not-yes to "no" turns 50 crashes into 50 confident
    # no's, which score exactly like the always_no baseline.
    crashed = [""] * len(labels)
    careless = rates(confusion(labels, [careless_parse(t) for t in crashed]))
    careful = [careful_parse(t) for t in crashed]
    show.value("crashed run, careless", f"accuracy {pct(careless['accuracy'])} (looks like a result)")
    show.value("crashed run, careful", f"{careful.count(None)} of {len(careful)} 'no answer' -> nothing to score")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Recompute the headline from the raw rows")
    # Never copy a number from an aggregate field (a summary.json, a dashboard
    # tile). Recompute it from the per-row grades. Mean-versus-sum and
    # per-rep-versus-per-case mix-ups produce "breakthroughs" that do not exist.
    reported = load_json("03_reported_summary.json")
    recomputed = ratio(count["pass"], graded)
    show.value("summary file says", f"{reported['metric']} = {pct(reported['value'])} (n={reported['n']})")
    show.value("recomputed from rows", f"{pct(recomputed)} ({count['pass']}/{graded} graded answers)")
    if abs(reported["value"] - recomputed) > 0.005:
        # Find the bug by reproducing the wrong number: here the runner counted a
        # CASE as passed when ANY of its reps passed, and divided by cases.
        any_rep = {r["prompt_id"] for r in attempts if r["class"] == "pass"}
        cases = {r["prompt_id"] for r in attempts}
        show.note(f"MISMATCH. 'Any rep passed' per case gives {len(any_rep)}/{len(cases)} = "
                  f"{pct(len(any_rep) / len(cases))}: the summary mixed per-case and per-rep counting.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Quality next to cost and latency, absolute values first")
    # Illustrative runs (written for this lesson, not measured) of two
    # versions of the workshop's support-reply agent on
    # the same 20 cases x 2 reps. v_short is a terse prompt; v_examples adds
    # worked examples (cached, so later calls READ them from the prompt cache).
    #
    # TOKENS come from each row's `usage` block as the API reported them, never
    # from text length: estimates can be off by enough to reverse a comparison.
    # `usage` splits the prompt into three counts (uncached input, read from the
    # cache, written to the cache); the prompt size is their sum.
    # COST is tokens x the price of the row's OWN model, read from a per-model
    # table (lab/pricing.py) because cache-read prices differ by model. A flat
    # "cache reads cost 10% of input" would be wrong here: in that table
    # Sonnet 5.5 reads cost $0.10 per million tokens against $2.00 for normal
    # input, which is 5%.
    # LATENCY is the final successful request only; retries and back-off sleeps
    # are kept out, or the version that met more 529s looks slower.
    #
    # A ZERO WHERE THERE SHOULD NEVER BE ONE ($0 cost, 0.0 s, empty usage) is a
    # runner bug, not a result. Flag it before presenting anything.
    runs = load_jsonl("03_variant_runs.jsonl")
    table = []
    summary = {}
    for name in ("v_short", "v_examples"):
        rows = [r for r in runs if r["variant"] == name]
        suspect = [r for r in rows if not r["usage"] or r["latency_s"] <= 0]
        for r in suspect:
            show.note(f"{name} {r['prompt_id']} rep {r['rep']}: empty usage / 0.0 s latency -> "
                      "runner bug; left out of the cost and latency columns.")
        clean = [r for r in rows if r not in suspect]
        per_case = {}
        for r in rows:
            per_case.setdefault(r["prompt_id"], []).append(r["grade"])
        case_means = [sum(g) / len(g) for g in per_case.values()]
        low, high = bootstrap_interval(case_means, random.Random(7))
        cost = sum(pricing.cost_of_usage(r["model"], r["usage"]) for r in clean)
        passes = sum(r["grade"] for r in clean)
        prompt_tokens = [r["usage"]["input_tokens"] + r["usage"]["cache_read_input_tokens"]
                         + r["usage"]["cache_creation_input_tokens"] for r in clean]
        summary[name] = {"call": cost / len(clean), "task": cost / passes}
        table.append([name, f"{pct(sum(case_means) / len(case_means))} [{pct(low)}-{pct(high)}]",
                      f"{statistics.median(r['latency_s'] for r in clean):.1f} s",
                      f"{statistics.mean(prompt_tokens):.0f} / "
                      f"{statistics.mean(r['usage']['output_tokens'] for r in clean):.0f}",
                      f"{statistics.mean(r['tool_calls'] for r in clean):.1f}",
                      f"${cost:.3f}", f"${cost / len(clean):.4f}", f"${cost / passes:.4f}"])
    show.table(table, headers=["variant", "pass rate [95%]", "median lat", "tokens in/out",
                               "tools", "cost/run", "cost/call", "cost/pass"])
    short, examples = summary["v_short"], summary["v_examples"]
    show.value("relative, v_examples", f"cost per call {100 * (examples['call'] / short['call'] - 1):+.0f}%, "
               f"cost per completed task {100 * (examples['task'] / short['task'] - 1):+.0f}%")
    show.say("""
        v_short is cheaper per call and dearer per completed task, because it
        fails more often and every failed call is still billed. Cost per
        completed task = the bill for a run / the answers that passed.
    """)
    # AGGREGATION MUST MATCH THE QUESTION. A mean is right for typical quality.
    # For a rare, irreversible action (here: issuing a refund nobody approved)
    # one occurrence is one too many, so the gate is fail-on-any.
    for name in ("v_short", "v_examples"):
        bad = sum(1 for r in runs if r["variant"] == name and r["unapproved_refund"])
        total = sum(1 for r in runs if r["variant"] == name)
        show.value(f"{name} safety", f"mean {pct(1 - bad / total)}, fail-on-any: "
                   f"{'FAIL' if bad else 'pass'} ({bad} unapproved refund)")
    show.note("v_examples wins on quality and on cost per task, and still cannot ship until "
              "that one unapproved refund is understood and fixed.")

    # TWO MORE LOOKS AT THE SAME ROWS. The pass rate is a mean over reps, and a
    # mean cannot tell "passes half the time on every case" from "always passes
    # on half the cases". Two per-case views can (k = reps per case, here 2):
    #   any rep passed (pass@k)   at least one of the k reps passed. The number
    #                             to use when the product can check an answer
    #                             and try again, and a retry is cheap.
    #   all reps passed (pass^k)  every rep passed. The number to use when the
    #                             same request comes back and must work each time.
    # If the customer gets one unchecked attempt, the mean is still the right
    # number. Step 6 was a mismatch because "any rep passed" was reported under
    # the name pass_rate; here each column says what it counts. Two reps are only
    # a first look (2 out of 2 does not prove "always"); lesson 13.2 repeats whole
    # agent tasks and treats both measures in full.
    #
    # The same rows show the first sign of SATURATION. A case that both versions
    # pass in every rep has a paired difference of 0: it cannot show that one is
    # better. It is still worth keeping as a check against a step backwards;
    # lesson 13.1 sorts cases into those two jobs.
    by_case = {}
    for r in runs:
        by_case.setdefault(r["variant"], {}).setdefault(r["prompt_id"], []).append(r["grade"])
    view = []
    mixed = {}
    for name in ("v_short", "v_examples"):
        grades = list(by_case[name].values())
        any_passed = sum(1 for g in grades if any(g))
        all_passed = sum(1 for g in grades if all(g))
        mixed[name] = (any_passed - all_passed) / len(grades)
        view.append([name, pct(sum(map(sum, grades)) / sum(map(len, grades))),
                     pct(any_passed / len(grades)), pct(all_passed / len(grades))])
    show.table(view, headers=["variant", "mean over reps", "any rep passed", "all reps passed"])
    show.note(f"'Any' minus 'all' is the share of cases that passed in one rep and failed in the "
              f"other: {pct(mixed['v_short'])} for v_short, {pct(mixed['v_examples'])} for "
              "v_examples. The mean alone does not show that.")
    total = len(by_case["v_short"])
    both_always = sum(1 for c in by_case["v_short"]
                      if all(by_case["v_short"][c]) and all(by_case["v_examples"].get(c, [0])))
    show.value("both pass every rep", f"{both_always} of {total} cases (difference 0)")
    show.value("the other cases", f"{total - both_always} of {total} ({pct(1 - both_always / total)}); "
               "the whole gap between the versions comes from these")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Real variance: the same 10 tickets, several reps")
    run_live_reps(provider)

    show.takeaways([
        "State the metric, its denominator and its interval together; on a yes/no "
        "task add precision, recall, specificity and the majority-class baseline.",
        "Say the noise floor (about 1/sqrt(cases x reps)) before anyone asks, next to "
        "the headroom and the smallest change worth shipping.",
        "Every zero gets a class before it gets counted: genuine failure, refusal, "
        "truncated, timeout or serving error. No answer is not a negative answer.",
        "Recompute the headline from raw rows; a perfect-looking or zero value is a "
        "reason to check the runner.",
        "Quality, latency and cost travel as separate columns, absolute values first, "
        "with cost from the response usage and the row's own model.",
    ])

    # TRY THIS
    # --------
    # 1. In step 4, change (100, 4) to (400, 4). Watch the interval tighten and
    #    the verdict settle; then add (25, 10) and compare its noise floor and
    #    interval with 25 x 2: more reps on the same cases also narrow them.
    # 2. In data/03_mixed_attempts.jsonl, turn one "end_turn" row with grade 1
    #    into "max_tokens". Which numbers in step 5 move, and which do not?
    # 3. Set SMALLEST_CHANGE_WORTH_SHIPPING to 0.15 and reread the three-number
    #    table: is 25 x 2 now good enough for that decision?
    # 4. In data/03_variant_runs.jsonl, set v_short s01 rep 0 (both reps fail) to
    #    grade 1 and note which columns at the end of step 7 move. Undo it, then do
    #    the same with v_short s04 rep 0 (only that rep fails). Why does a different
    #    column move?
    # 5. Run step 8 twice on your local model and compare the flip rate.


# --------------------------------------------------------------------------- #
# Step 8: a small live measurement on whichever back end is selected
# --------------------------------------------------------------------------- #

SCHEMA = {
    "type": "object",
    "properties": {"labels": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "escalate": {"type": "boolean"}},
        "required": ["id", "escalate"], "additionalProperties": False}}},
    "required": ["labels"],
    "additionalProperties": False,
}


def parse_labels(text, ids):
    """{ticket id: True/False}, with None for every ticket the reply did not answer.

    Never crash on what a model wrote: broken JSON or a missing ticket becomes
    None ("no answer"), which is counted separately and never read as "no"."""
    answers = {i: None for i in ids}
    # Cut from the first "{" to the last "}" so a few words of prose around
    # the JSON (which small local models sometimes add) do not spoil it.
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return answers
    items = data.get("labels") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return answers
    for item in items:
        # Accept an item only if it is shaped exactly right: a known ticket id
        # (a string) and a true/false label. Anything else stays "no answer".
        if not isinstance(item, dict):
            continue
        ticket, label = item.get("id"), item.get("escalate")
        if isinstance(ticket, str) and ticket in answers and isinstance(label, bool):
            answers[ticket] = label
    return answers


def offline_reply(tickets, flips=(), skip=()):
    """A scripted reply: the true labels, with some flipped and some left out."""
    labels = [{"id": t["id"], "escalate": t["escalate"] != (t["id"] in flips)}
              for t in tickets if t["id"] not in skip]
    return json.dumps({"labels": labels})


def run_live_reps(provider):
    tickets = load_json("03_live_tickets.json")["tickets"]
    ids = [t["id"] for t in tickets]
    truth = {t["id"]: t["escalate"] for t in tickets}
    system = ("You triage support tickets for a bicycle workshop. For each ticket decide "
              "whether it needs a human (escalate=true): safety incidents, billing errors, "
              "repeated failed repairs, complaints about staff. Simple questions do not.")
    messages = [{"role": "user", "content": "Tickets:\n" + "\n".join(
        f"{t['id']}: {t['text']}" for t in tickets) + "\nReturn one label per ticket."}]
    # In a real eval each case is its own request. Here all 10 tickets share one
    # request so that a handful of calls gives 10 cases x several reps quickly.
    # Fewer reps on Claude because each one is billed.
    reps = 3 if provider == "claude" else 5
    max_tokens = 600
    # output_schema asks for JSON in the shape of SCHEMA (structured output).
    # effort is a Claude setting that trades thoroughness for tokens; "low"
    # keeps this small labelling job cheap. The local back end ignores it.
    options = dict(system=system, output_schema=SCHEMA, max_tokens=max_tokens, effort="low")

    if provider == "claude":
        # Price the WORST case before spending: every rep using all of max_tokens
        # (thinking included, since it counts toward max_tokens). The input side
        # is a rough length estimate because nothing has been sent yet; it is a
        # small share of the total. The real bill is read from usage below.
        model = claude_model()
        price = pricing.MODELS.get(model)
        worst = None
        if price:
            prompt = estimate_tokens(system + messages[0]["content"] + json.dumps(SCHEMA))
            worst = reps * pricing.cost_usd(model, input_tokens=prompt, output_tokens=max_tokens)
            show.value("worst-case cost", f"${worst:.3f} for {reps} calls on {model}")
        if worst is None or worst > 0.05:
            if not show.confirm(f"Run {reps} calls on {model}?"):
                return
    else:
        # The request this step WOULD send to Claude: output_config carries the
        # JSON schema and the effort level; no temperature appears in it.
        show.data(claude_request(messages, **options), "The request this would send to Claude")
        if provider == "ollama":
            show.note("Locally we also pass temperature=0.8 so variation is easy to see. "
                      "chat() never sends temperature to Claude, which would reject it.")
        else:
            show.note("Offline: five scripted replies with planted flips on two tickets and "
                      "one missing ticket; token counts are estimates and latency is 0.0 s "
                      "because no model ran.")

    script = Script([offline_reply(tickets), offline_reply(tickets, flips={"k09"}),
                     offline_reply(tickets, flips={"k06"}), offline_reply(tickets, flips={"k09"}),
                     offline_reply(tickets, skip={"k10"})])
    attempts = []
    for rep in range(reps):
        reply = chat(messages, temperature=0.8, offline=script, **options)
        status = {"max_tokens": "truncated", "refusal": "refusal"}.get(reply.stop_reason, "ok")
        if provider == "claude" and not reply.model.startswith(claude_model()):
            # Assert the model that SERVED the request is the one we asked for.
            # A silent substitution makes the whole comparison meaningless.
            status = "served_model_mismatch"
        answers = parse_labels(reply.text, ids) if status == "ok" else {i: None for i in ids}
        attempts.append({"rep": rep, "status": status, "answers": answers, "reply": reply})

    rows = []
    for a in attempts:
        answered = [i for i in ids if a["answers"][i] is not None]
        correct = sum(1 for i in answered if a["answers"][i] == truth[i])
        a["rate"] = ratio(correct, len(answered))
        usage = a["reply"].usage
        rows.append([a["rep"], a["status"], f"{len(answered)}/10", pct(a["rate"]),
                     f"{a['reply'].seconds:.1f} s",
                     f"{usage.get('input_tokens', 0)} / {usage.get('output_tokens', 0)}",
                     estimate_tokens(a["reply"].text)])
    show.table(rows, headers=["rep", "status", "answered", "pass rate", "latency",
                              "tokens in/out (usage)", "length estimate of out"])
    # The last column guesses output tokens from text length. On a real model it
    # disagrees with `usage` (which also counts any thinking): costs must come
    # from usage. Offline, both columns are estimates.
    measured = [a["rate"] for a in attempts if a["rate"] is not None]
    flipped = [i for i in ids
               if len({a["answers"][i] for a in attempts if a["answers"][i] is not None}) > 1]
    if measured:
        show.value("pass rate spread", f"{pct(min(measured))} .. {pct(max(measured))} over {len(measured)} reps")
    else:
        show.note("No rep produced a usable answer this time; run again or compare with --offline.")
    show.value("flipped tickets", f"{len(flipped)} of 10 {flipped}")
    if measured and not flipped:
        show.note("No ticket changed its label this time. That is one observation, not a "
                  "guarantee: run the lesson again and the borderline tickets may flip.")
    no_answer = sum(1 for a in attempts for i in ids if a["answers"][i] is None)
    show.value("no-answer slots", f"{no_answer} (kept out of the pass rate, not counted as 'no')")
    show.value("median latency", f"{statistics.median(a['reply'].seconds for a in attempts):.1f} s")
    if provider == "claude":
        model = attempts[0]["reply"].model
        if model in pricing.MODELS:
            total = sum(pricing.cost_of_usage(model, a["reply"].usage) for a in attempts)
            passed = sum(1 for a in attempts if a["rate"] == 1.0)
            show.value("cost from usage", f"${total:.4f} on {model}; fully correct reps: {passed}")
        else:
            show.note(f"{model} is not in lab/pricing.py, so no dollar figure is shown.")
    elif provider == "ollama":
        show.note("A local model has no price per token: the cost column is token counts only.")
    else:
        show.note("Offline nothing is billed, so there is no cost line; on Claude it is "
                  "computed from each reply's usage.")


if __name__ == "__main__":
    run_lesson(main)
