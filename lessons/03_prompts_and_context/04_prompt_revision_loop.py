"""
Lesson 3.4: Revise a failing prompt against a regression suite, one change at a time

WHAT YOU WILL LEARN
-------------------
* How to read a regression suite case by case and NAME each failure before
  you touch the prompt. The kind of failure tells you which technique is missing.
* The three revisions that fix most prompt failures, and when each one fits:
      an OUTPUT CONSTRAINT      (a fixed set of answers, nothing else)
      a CLEARER INSTRUCTION     (what you want, why, what to do when data is missing)
      EXAMPLES                  (zero-shot, one-shot, multi-shot)
* Why one example can break a case that used to pass, and what good examples
  look like (relevant, varied, wrapped in tags).
* How to measure run-to-run noise before you believe a small difference.
* How to keep a closed gap closed: a new golden case, a versioned prompt and a gate.
* When to stop rewording and let the API enforce the shape instead.

WHY IT MATTERS
--------------
A prompt is product behaviour. Somebody edits it to fix one complaint, the
complaint goes away, and two other customers start getting wrong answers that
nobody notices for a month. The defence is the one software teams already use
for code: a fixed set of test cases, run in full after every change, read case
by case. Without it a team rewrites prompts by feel, the prompt grows with
every incident, and nobody can say whether last week's edit helped.

HOW TO RUN
----------
    python run.py 3.4                    labels come from your local Ollama model
    python run.py 3.4 --offline          recorded replies, same result every run
    python run.py 3.4 --provider claude  asks before sending the whole suite to Claude

The task: the Spoke & Sprocket bike workshop sorts every customer message into
one of five queues. The prompts, cases and recorded replies are plain files in
lessons/03_prompts_and_context/data/04_*. Open them next to this file.

WORDS USED
----------
golden set        test inputs with the answer you expect for each one.
grader            code that decides whether a reply passes. No opinion involved.
regression        a case that used to pass and now fails.
regression suite  the golden set plus the grader, run in full after every change.
zero-shot         a prompt with instructions and no examples.
one-shot          the same with one example of an input and its ideal output.
multi-shot        the same with several examples (also called few-shot).
noise             how much the score moves when nothing at all was changed.
flaky case        a case that passes on some runs and fails on others, with
                  nothing changed.
gate              a check that blocks a release when a rule is broken.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import datetime  # noqa: E402
import difflib   # noqa: E402
import hashlib   # noqa: E402
import json      # noqa: E402
import re        # noqa: E402
import textwrap  # noqa: E402

from lab import (ROOT, chat, claude_model, claude_request, current_provider,  # noqa: E402
                 estimate_tokens, pricing, run_lesson, show)

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_3_4"     # files this lesson writes when it runs

# The five queues. Downstream code does `queues[label]`, so a reply is only
# useful when it is EXACTLY one of these strings. "Repair status" with a space
# is as broken as an essay: neither is a key in `queues`, so the lookup fails
# (Python raises KeyError) and the message reaches no team.
LABELS = ["warranty", "return", "repair_status", "billing", "other"]

RUNS = 3    # how many times a case is repeated when one run is not enough evidence

# --------------------------------------------------------------------------- #
# The prompt versions. Each one is the previous version plus ONE change.
# --------------------------------------------------------------------------- #
# The text of each version is a file (data/04_prompt_v1.txt ...) because a
# prompt is an artefact you ship: it belongs in version control next to the
# code, where a change shows up in a diff and can be reviewed and rolled back.
#
# `adds` names the single technique a version introduces:
#
# v1  ZERO-SHOT, vague. One sentence that names the task. Zero-shot means the
#     prompt has instructions only and no worked example.
#
# v2  + OUTPUT CONSTRAINT. The allowed answers as a fixed list, "nothing
#     else", and what to reply when nothing fits. Note the wording: it says
#     what TO do ("reply with exactly one of these labels"), not a list of
#     things not to do ("do not explain, do not add punctuation ..."). Saying
#     what you want is the recommended form, and it is shorter.
#
# v3  + CLEARER INSTRUCTION. What each label means, the rule for a message
#     with two issues, the rule for an empty message, and the REASON for each
#     ("each queue takes exactly one label"; "so that a person looks at it").
#     A reason lets the model handle cases the rule did not list. The test for
#     clarity: could a new colleague with no background follow this prompt?
#     What v3 does NOT do is shout. Capital letters and words like CRITICAL or
#     NEVER were useful on older models; current Claude models follow the
#     system prompt closely and over-apply them. The opposite fault is the
#     hedge: "try to" and "if possible" are read literally as permission to
#     skip the rule. State the rule once, at normal volume, with its reason.
#
# v4  + ONE EXAMPLE (one-shot). An example shows the exact shape of a good
#     reply, which a description cannot fully pin down. It is wrapped in
#     <example> tags so the model can tell it apart from the instructions.
#     The risk: an example is the strongest signal in a prompt. The model
#     tends to match its length, tone and structure, and with only one it can
#     copy more than you meant; in the recorded run it copies the label.
#
# v5  MULTI-SHOT: three examples inside <examples> tags, chosen to be VARIED
#     (different labels, lengths and tone; one look-alike with a different
#     label; one with an instruction buried in it). Variety is what stops the
#     model learning an accidental pattern, which is why its `adds` is
#     "variant": the new examples cover inputs that the single example
#     mis-taught or never reached. Current guidance is 3 to 5
#     examples that are relevant, diverse and tagged. The examples are NOT
#     copied from the golden set: if they were, the suite would only measure
#     whether the model can copy an answer it was shown.
#
# v6  + A RULE THAT COVERS A VARIANT, added in step 6 after a failure escapes
#     to production. It is written as a general principle ("label by what the
#     customer needs next, not by the words used"), not as a patch for the one
#     reported message. One narrow sentence per incident turns a prompt into a
#     maze of special cases, and the model fails unpredictably between them.
REVISIONS = [
    {"version": "v1", "adds": None, "shots": "zero-shot",
     "change": "first draft: one vague sentence"},
    {"version": "v2", "adds": "constraint", "shots": "zero-shot",
     "change": "output constraint"},
    {"version": "v3", "adds": "instruction", "shots": "zero-shot",
     "change": "clearer instruction with reasons"},
    {"version": "v4", "adds": "examples", "shots": "one-shot",
     "change": "one example"},
    {"version": "v5", "adds": "variant", "shots": "multi-shot",
     "change": "three varied examples"},
    {"version": "v6", "adds": "variant", "shots": "multi-shot",
     "change": "general rule for a new variant"},
]
PROMPTS = {r["version"]: (DATA / f"04_prompt_{r['version']}.txt").read_text(encoding="utf-8")
           for r in REVISIONS}

# Replies for the offline back end, keyed by prompt version and case id. They
# were written for this lesson to tell a clear story. They are not a
# measurement of any model.
RECORDED = json.loads((DATA / "04_recorded_outputs.json").read_text(encoding="utf-8"))

# --------------------------------------------------------------------------- #
# Diagnosis: the failure type names the missing technique
# --------------------------------------------------------------------------- #
# The habit this lesson is built to break: a reply is wrong, so you add another
# sentence of description, and another. A prompt that grows on every pass is a
# sign that the diagnosis step is being skipped. Describing the labels at
# greater length does nothing for a reply that has the wrong SHAPE.
#
# Instead: sort the failures into types. Each type has a short LADDER of
# techniques. Take the first rung the prompt does not have yet. If the lower
# rungs are already in the prompt, saying the same thing louder will not help:
# move up a rung.
TECHNIQUES = {
    # Shape is wrong: fix the shape. Name the allowed answers, ask for the
    # answer and nothing else, and say what to reply when nothing fits.
    "constraint": "OUTPUT CONSTRAINT: fixed label set, nothing else, a fallback",
    # Shape is right, decision is wrong: the task itself is unclear. Say what
    # each answer means and what to do in the hard cases, with the reason.
    "instruction": "CLEARER INSTRUCTION: label meanings, rules, reasons",
    # The task is understood but the form is still invented: stop describing
    # and show a realistic message with the exact reply.
    "examples": "EXAMPLES: show the exact reply instead of describing it",
    # Fine on the inputs that were checked, wrong on a new kind of input: add
    # a general rule, or varied examples, that cover the new kind.
    "variant": "COVER THE VARIANT: a general rule or varied examples",
    # Wording has been tried and a shape failure is still there: let the API
    # enforce the shape (step 8).
    "schema": "STRUCTURED OUTPUTS: let the API enforce the shape (step 8)",
    # No text came back. That is about the request, not the wording.
    "request": "NOT WORDING: check stop_reason and max_tokens first",
}
DIAGNOSIS = {
    # the right label is in there, wrapped in a sentence, markdown or a prefix
    "wrong_shape": ["constraint", "examples", "schema"],
    # no allowed label anywhere: an invented name, a translation, a question back
    "not_in_set": ["constraint", "examples", "schema"],
    # several labels joined together: the prompt never said which issue wins
    "two_labels": ["instruction", "examples", "schema"],
    # a clean, valid label, but the wrong one: the task itself is unclear,
    # or the input is a variant the prompt was never checked on
    "wrong_label": ["instruction", "examples", "variant"],
    # no text at all: cut off by max_tokens, or declined. Every reply carries a
    # `stop_reason` field that says why the model stopped writing ("end_turn"
    # when it finished, "max_tokens" when it hit the cap, "refusal" when it
    # declined), so read that before touching the wording.
    "empty": ["request"],
}


def applied_in(version: str) -> list[str]:
    """The techniques a prompt version already contains (everything added so far)."""
    applied = []
    for revision in REVISIONS:
        if revision["adds"]:
            applied.append(revision["adds"])
        if revision["version"] == version:
            break
    return applied


def missing_technique(failure: str, applied: list[str]) -> str:
    """The first rung of the failure's ladder that the prompt does not have yet."""
    ladder = DIAGNOSIS[failure]
    for technique in ladder:
        if technique not in applied:
            return technique
    return ladder[-1]


# --------------------------------------------------------------------------- #
# One model call, one grade
# --------------------------------------------------------------------------- #

def ask(version: str, case: dict, run: int = 0, replay: bool = False):
    """Label one customer message with one prompt version."""
    recorded = RECORDED.get(version, {}).get(case["id"], "(no recorded reply for this case)")
    if isinstance(recorded, list):                   # one recorded reply per repeated run
        recorded = recorded[min(run, len(recorded) - 1)]
    return chat(
        # ONE CHANGE AT A TIME starts here. Between versions only the system
        # prompt differs. The user turn, the model, max_tokens and effort are
        # the same for every version, so a score that moves can only have been
        # moved by the prompt. Change the prompt and the model in the same
        # step and you will never know which one did it.
        #
        # The customer's text is wrapped in <message> tags so it cannot be
        # mistaken for instructions (lesson 3.5 goes deeper). The tags also
        # keep the user turn non-empty when the customer wrote nothing (case
        # c10). The Messages API reference gives a text block a minimum length
        # of one character, so an empty turn would be a fault in our request
        # code, not a test of the prompt.
        [{"role": "user", "content": "<message>\n" + case["input"] + "\n</message>"}],
        system=PROMPTS[version],
        # A label is about five tokens. Locally, 60 leaves room to SEE a
        # rambling reply (a failure we want to catch) without paying for an
        # essay. On Claude models that think before answering, the thinking
        # counts toward max_tokens too, so a cap sized for the label alone
        # could cut the reply off before the label is written.
        max_tokens=1024 if current_provider() == "claude" else 60,
        # `effort` is how reasoning depth is set on Claude: a request setting
        # (output_config.effort), not a sentence in the prompt. Sorting a
        # message into a queue is mechanical, so "low". The lab does not send
        # it to a local model. The old prompt trick "think step by step" is
        # dated on current Claude models (they think on their own), and asking
        # a model to reproduce its reasoning in the reply can even be declined
        # (stop_reason "refusal", stop_details.category "reasoning_extraction").
        # Lesson 1.3 covers thinking and effort.
        effort="low",
        # No `temperature` here, on purpose. Current Claude models reject
        # non-default sampling settings, so "set temperature to 0" cannot be
        # how production gets stable answers. A suite that leans on it tests
        # something production will not have. Variation is MEASURED instead
        # (step 3). Lesson 1.2 covers sampling.
        offline=recorded,
        provider="offline" if replay else None,      # replay = use the recorded reply
    )


def grade(text: str, expected: str) -> dict:
    """Pass or fail, decided by code, plus a failure TYPE for the diagnosis.

    The pass rule is deliberately strict: after trimming spaces and lower-casing,
    the reply must equal the expected label. Code graders are cheap, instant and
    give the same verdict every time, which is what a regression suite needs
    (module 7 covers graders for outputs that code cannot judge)."""
    got = text.strip().lower()
    if got == expected:
        return {"passed": True, "got": text.strip(), "failure": None}
    # Which allowed labels appear as whole words? In a regular expression \b
    # means "word boundary", so "return" is not found inside "returned".
    named = [label for label in LABELS if re.search(r"\b" + label + r"\b", got)]
    # What is left after removing label names and the usual separators?
    leftover = re.sub(r"\b(" + "|".join(LABELS) + r"|and|or)\b|[\s,;/&+|]", "", got)
    if not got:
        failure = "empty"
    elif got in LABELS:
        failure = "wrong_label"
    elif len(named) >= 2 and not leftover:
        failure = "two_labels"
    elif named:
        failure = "wrong_shape"
    else:
        failure = "not_in_set"
    return {"passed": False, "got": text.strip(), "failure": failure}


def run_suite(version: str, cases: list[dict], run: int = 0, replay: bool = False) -> dict:
    """Run EVERY case with one prompt version. Returns {case id: graded outcome}.

    Every case, every time: a change made to fix one case is exactly the kind of
    change that quietly breaks another."""
    results = {}
    for case in cases:
        reply = ask(version, case, run, replay)
        outcome = grade(reply.text, case["expected"])
        outcome["stop_reason"] = reply.stop_reason
        outcome["model"] = reply.model
        results[case["id"]] = outcome
    return results


def passed_count(results: dict) -> int:
    return sum(1 for outcome in results.values() if outcome["passed"])


def repeat_case(version: str, case: dict, first: dict, replay: bool) -> int:
    """Run one case RUNS times in total (the run we already have counts as the
    first) and return how many passed. A claim about a single case, good or bad,
    needs this: one run cannot tell a real change from a lucky or unlucky draw."""
    passes = 1 if first["passed"] else 0
    for run in range(1, RUNS):
        reply = ask(version, case, run, replay)
        if grade(reply.text, case["expected"])["passed"]:
            passes += 1
    return passes


def one_line(text: str, limit: int = 40) -> str:
    """A reply squeezed onto one short line for a table."""
    text = " ".join(text.split()) or "(empty)"
    return text if len(text) <= limit else text[:limit - 3] + "..."


def diagnose(results: dict, applied: list[str]) -> str | None:
    """Print each failure with its type and the technique that type calls for.
    Returns the technique most failures point to: fix the biggest pile first,
    with one change, then run everything again."""
    rows, votes = [], {}
    for case_id, outcome in results.items():
        if outcome["passed"]:
            continue
        technique = missing_technique(outcome["failure"], applied)
        votes[technique] = votes.get(technique, 0) + 1
        got = one_line(outcome["got"])
        if outcome["failure"] == "empty":        # why is there no text? stop_reason says
            got = f"(empty; stop_reason {outcome['stop_reason']})"
        rows.append([case_id, got, outcome["failure"], technique])
    if not rows:
        show.note("No failures, so there is nothing to diagnose. In a real project you would "
                  "stop here; the lesson goes on so that you see what each technique does.")
        return None
    show.table(rows, ["case", "the model replied", "failure type", "missing technique"])
    winner = max(votes, key=votes.get)
    show.value("diagnosis", TECHNIQUES[winner])
    return winner


def print_prompt_diff(old: str, new: str) -> None:
    """Show what a revision changed, the way a code review would: "+" marks a
    line that was added, "-" a line that was removed. difflib is the standard
    library's text comparison tool."""
    for line in difflib.ndiff(old.splitlines(), new.splitlines()):
        if line[:2] in ("+ ", "- ") and line[2:].strip():
            print(textwrap.fill(line[2:], show.WIDTH, initial_indent="    " + line[:2],
                                subsequent_indent="      "))


def gate(old: str, new: str, results: dict, cases_by_id: dict, noise: int, replay: bool) -> bool:
    """Compare two versions CASE BY CASE and decide whether the new one may ship.

    The average hides things. "9 of 12 became 10 of 12" sounds like progress and
    can mean "fixed two customers, broke one who was fine". So the rule is not
    about the average: the new version is blocked when a case that passed before
    now fails on repeated runs (a real regression), or when the score falls by
    more than the noise. A case that flips on its own under both versions is
    reported as flaky and does not block; a stricter team could choose to block
    on that too.

    In a build pipeline this function's answer becomes the exit code of the job
    (sys.exit(0 if accepted else 1)), and a non-zero exit stops the release. The
    lesson only prints the verdict, so that it always runs to the end.

    Note what the gate does NOT say: that the prompt is good enough. It protects
    what already works. The score you need before shipping is a separate target
    (lesson 7.1); lesson 7.4 builds a fuller gate."""
    before, after = results[old], results[new]
    shared = [case_id for case_id in after if case_id in before]
    fixed = [c for c in shared if not before[c]["passed"] and after[c]["passed"]]
    regressed = [c for c in shared if before[c]["passed"] and not after[c]["passed"]]
    was = sum(1 for c in shared if before[c]["passed"])
    now = sum(1 for c in shared if after[c]["passed"])
    show.value(f"score {old} -> {new}", f"{was}/{len(shared)} -> {now}/{len(shared)}  ({now - was:+d})")
    show.value("fixed", ", ".join(fixed) or "none")
    show.value("regressed", ", ".join(regressed) or "none")
    if not fixed and not regressed:
        # Test removals as well as additions. Text that changes no result has
        # not shown that it is needed, and it is paid for on every call.
        show.note("No case moved. On this suite the change has not earned its extra tokens; "
                  "in your own project you would take it out again.")

    # NOISE. The unchanged prompt moved by `noise` cases between runs in step
    # 3, so a difference that small is not evidence in either direction. A
    # one-case difference is the smallest thing a suite can show at all; it is
    # treated as noise whatever step 3 measured, because a few runs of one
    # prompt cannot prove that a model is steady.
    small = abs(now - was) <= max(noise, 1)
    if small and (fixed or regressed):
        show.note(f"The total moved by {now - was:+d}, which is no more than the noise, so the "
                  "total alone proves nothing. The cases that moved are repeated instead.")

    # A claim about ONE case needs more than one run. Every regressed case
    # (and, when the gain is small, every fixed case) is repeated under both
    # versions. "Mostly fails before, mostly passes now" is a fix. The reverse
    # is a regression. "Mostly" means more than half of the RUNS runs (that is
    # what the `* 2` comparisons below test). Anything else is a flaky case: it
    # flips on its own, so it tells you about the case, not about this change.
    reasons, flaky = [], []
    for case_id in regressed + (fixed if small else []):
        case = cases_by_id[case_id]
        old_passes = repeat_case(old, case, before[case_id], replay)
        new_passes = repeat_case(new, case, after[case_id], replay)
        if old_passes * 2 > RUNS and new_passes * 2 < RUNS:
            verdict = "A real regression."
            reasons.append(f"{case_id} passed with {old} and fails with {new}")
        elif old_passes * 2 < RUNS and new_passes * 2 > RUNS:
            verdict = "The fix holds."
        else:
            verdict = "Flaky: it flips on its own. Note it and look at it separately."
            flaky.append(case_id)
        show.note(f"{case_id} repeated: {old} passed {old_passes} of {RUNS}, {new} passed "
                  f"{new_passes} of {RUNS}. {verdict}")
    # A fall inside the noise is not evidence on its own (see above): the
    # repeated runs of the cases that moved decide instead.
    if now < was and not small:
        reasons.append(f"the score fell from {was} to {now}")
    if reasons:
        show.value("gate", "BLOCKED: " + "; ".join(reasons))
    elif flaky:
        show.value("gate", "passed: no confirmed regression (flaky: " + ", ".join(flaky) + ")")
    else:
        show.value("gate", "passed: no case that used to pass is broken")
    return not reasons


def registry_entry(version: str, results: dict, decision: str) -> dict:
    """One line of the prompt registry: WHICH text, on WHICH model, scored WHAT.

    The hash identifies the exact prompt text. SHA-256 turns any text into a
    fixed-length fingerprint; change one character and the fingerprint changes
    (the first 12 hex digits are kept, enough to tell versions apart here).
    A name like "v5" can be reused
    by mistake; a hash of the content cannot. The model id is recorded next to
    it because the prompt and the model ship as a PAIR: the same prompt on a
    different model is a different product, and its score has to be measured
    again, not assumed. That makes a model upgrade a release like any other:
    re-run the suite and decide the roll-back rule in advance (lesson 1.5)."""
    model = ", ".join(sorted({outcome["model"] for outcome in results.values()}))
    return {
        "version": version,
        "prompt_sha256": hashlib.sha256(PROMPTS[version].encode("utf-8")).hexdigest()[:12],
        "model": model,
        # Request settings are part of what ships. Effort is a Claude request
        # setting; the lab does not send it to a local model.
        "effort": "low" if model.startswith("claude") else "-",
        "passed": passed_count(results),
        "cases": len(results),
        "decision": decision,
        "date": datetime.date.today().isoformat(),
    }


def main() -> None:
    show.title("Lesson 3.4: Revise a failing prompt against a regression suite")
    provider = current_provider()

    # ------------------------------------------------------------------ 1 --
    show.step("1. The golden set: inputs, expected answers and tags")
    # A GOLDEN SET is a list of inputs with the answer you expect for each.
    # Ours is a JSON Lines file: one case per line, so adding a case is a
    # one-line diff that a reviewer can read.
    #
    # The TAGS say why a case is in the set. A good set is not twelve easy
    # messages. It holds the happy path AND the inputs that break prompts in
    # production: two issues in one message, a three-word message, another
    # language, an empty message, a message that contains an instruction.
    # When a tag fails as a group, you have learned what the prompt cannot do.
    lines = (DATA / "04_golden_cases.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    cases_by_id = {case["id"]: case for case in cases}
    show.table([[c["id"], ", ".join(c["tags"]), c["expected"], one_line(c["input"], 44)]
                for c in cases], ["case", "tags", "expected", "customer message"])

    # On the claude back end the whole lesson is about 120 short requests. That
    # is more than a few cents, so it asks first. If the answer is no (or nobody
    # is at the keyboard) the loop below REPLAYS the recorded replies instead,
    # and step 7 offers one small live pass so you can still see Claude answer.
    replay = False
    if provider == "claude":
        calls = RUNS * len(cases) + 4 * len(cases) + 2 * (len(cases) + 1) + 10
        # v6 is the longest prompt, so this over-counts the system prompts; the
        # customer messages add a little on top. A rough estimate, not a bill.
        input_tokens = calls * estimate_tokens(PROMPTS["v6"])
        price = pricing.MODELS.get(claude_model())
        cost = (f"roughly ${input_tokens * price.input / 1_000_000:.2f} of system-prompt input at "
                f"list price ({pricing.PRICE_SNAPSHOT} snapshot)" if price
                else "check the price of your model")
        show.note(f"A full run is about {calls} requests to {claude_model()}: {cost}, "
                  "plus the customer messages and output tokens (the label and any thinking).")
        replay = not show.confirm(f"Send all {calls} requests to Claude?")
        if replay:
            show.note("Replaying the recorded replies for steps 3 to 6 "
                      "(illustrative, not a measurement).")

    # ------------------------------------------------------------------ 2 --
    show.step("2. The grader is code")
    # Every reply is judged by grade(), never by reading it and nodding. Here
    # is the grader on six typical replies, all for a case that expects
    # "repair_status". Only the first two pass. The other four show the four
    # failure types that the diagnosis table sorts into techniques.
    samples = ["repair_status", "  Repair_Status\n", "This is a repair_status question.",
               "repair_status, billing", "Reparaturstatus", "billing"]
    rows = []
    for sample in samples:
        outcome = grade(sample, "repair_status")
        rows.append([repr(sample), "pass" if outcome["passed"] else "FAIL", outcome["failure"] or "-"])
    show.table(rows, ["reply", "verdict", "failure type"])

    # ------------------------------------------------------------------ 3 --
    show.step("3. Baseline first: the unchanged prompt, several times (noise)")
    # Before changing anything, run what you have, more than once. A model
    # does not give the same reply to the same request every time, so the
    # score of an UNCHANGED prompt moves a little from run to run. That
    # movement is the noise. Any later difference smaller than the noise is
    # not a result, however much you want it to be one.
    #
    # Strictly, each new baseline deserves its own repeat runs. To keep the
    # lesson short we measure v1 once and use that spread as the yardstick.
    print("  The prompt in production today (v1):")
    print(textwrap.fill(PROMPTS["v1"].strip(), show.WIDTH,
                        initial_indent="    ", subsequent_indent="    "))
    print()
    if provider == "offline":
        show.note("Offline, every reply comes from data/04_recorded_outputs.json, written for "
                  "this lesson: illustrative, not a measurement of any model.")
    baseline_runs = [run_suite("v1", cases, run, replay) for run in range(RUNS)]
    scores = [passed_count(run_results) for run_results in baseline_runs]
    noise = max(scores) - min(scores)
    flaky = [c["id"] for c in cases
             if len({run_results[c["id"]]["passed"] for run_results in baseline_runs}) > 1]
    show.value(f"v1 scores, {RUNS} runs", ", ".join(f"{score}/{len(cases)}" for score in scores))
    show.value("noise (spread)", f"{noise} case(s)")
    show.value("cases that flipped", ", ".join(flaky) or "none")
    if noise == 0:
        show.note(f"No spread in {RUNS} runs. That does not prove the prompt is steady: a score "
                  "stuck at zero or at the maximum has nothing left to flip. A one-case "
                  "difference is still treated as noise below.")
    results = {"v1": baseline_runs[0]}       # the first run is the v1 column from here on
    registry = [registry_entry("v1", results["v1"], "baseline (in production)")]

    # ------------------------------------------------------------------ 4 --
    show.step("4. The loop: diagnose, make ONE change, run everything, read per case")
    # Four passes of the same routine, v1 -> v2 -> v3 -> v4 -> v5:
    #   (a) diagnose the failures of the version just measured
    #   (b) apply the one technique the diagnosis names
    #   (c) run the whole suite again
    #   (d) compare case by case with the last ACCEPTED version (the gate)
    # The prepared revisions follow the recorded (offline) failures. A live
    # model may fail differently; the lesson says so when that happens.
    accepted = "v1"
    for position in range(1, 5):
        revision, previous = REVISIONS[position], REVISIONS[position - 1]["version"]
        version = revision["version"]
        print(f"\n  [{previous} -> {version}]  failures of {previous}:")
        wanted = diagnose(results[previous], applied_in(previous))
        show.value("one change", f"{revision['change']} ({revision['shots']}). The diff:")
        print_prompt_diff(PROMPTS[previous], PROMPTS[version])
        if wanted and wanted != revision["adds"]:
            show.note("Your model's failures point to a different technique than the prepared "
                      "revision. In your own project, follow the diagnosis, not a script.")
        results[version] = run_suite(version, cases, 0, replay)
        if gate(accepted, version, results, cases_by_id, noise, replay):
            accepted = version
            registry.append(registry_entry(version, results[version], "accepted"))
        else:
            registry.append(registry_entry(version, results[version], "blocked by the gate"))

    # The whole history in one picture: one row per case, one column per
    # version. REGRESSED marks a case that passed in the column to its left
    # and fails in this one. Read the rows, not just the bottom line: the
    # bottom line of a version with a regression can still go up.
    print("\n  Case by version:")
    versions = [r["version"] for r in REVISIONS[:5]]
    rows = []
    for case in cases:
        row = [case["id"], case["tags"][0]]
        for index, version in enumerate(versions):
            ok = results[version][case["id"]]["passed"]
            was_ok = index > 0 and results[versions[index - 1]][case["id"]]["passed"]
            row.append("pass" if ok else "REGRESSED" if was_ok else "FAIL")
        rows.append(row)
    rows.append(["score", ""] + [f"{passed_count(results[v])}/{len(cases)}" for v in versions])
    show.table(rows, ["case", "tag"] + versions)
    show.say("""
        In the recorded run (--offline) v4 scores higher than v3 and is still blocked:
        its single example is about a broken part and is labelled warranty, and the
        model copied that label onto a look-alike message. v5 keeps the idea (examples)
        and fixes the cause (one example became three varied ones). A live model
        may fail differently: read your own table above, row by row.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. What each technique costs on every call")
    # Examples are not training. Nothing is learned or stored: the examples
    # are plain text in the system prompt, sent and paid for again on EVERY
    # request (prompt caching makes the repeats cheaper, not free). So a
    # revision has a running cost as well as a score. The count
    # below is the lab's rough estimate (about 4 characters per token); on
    # Claude the exact number comes from the token counting endpoint (lesson 1.1).
    price = pricing.MODELS.get(claude_model())
    base = estimate_tokens(PROMPTS["v1"])
    rows = []
    for revision in REVISIONS:
        tokens = estimate_tokens(PROMPTS[revision["version"]])
        # price.input is dollars per million input tokens.
        dollars = f"${tokens * price.input * 100_000 / 1_000_000:.2f}" if price else "-"
        rows.append([revision["version"], revision["change"], revision["shots"], tokens,
                     f"{tokens / base:.1f}x", dollars])
    show.table(rows, ["version", "what it added", "examples", "prompt tokens (est.)", "vs v1",
                      "per 100,000 messages"])
    show.note(f"Last column: the system prompt alone, as input to {claude_model()} at list price "
              f"({pricing.PRICE_SNAPSHOT} snapshot). An estimate for comparing versions, not a bill.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Keep it closed: a failure from production becomes case 13")
    # Every golden set is incomplete. Sooner or later a customer sends
    # something nobody tested and the product gets it wrong. The tempting fix
    # is to patch the prompt until that one message works, and move on. Then
    # the next edit, months later, breaks it again and nobody knows.
    #
    # The discipline: FIRST add the escaped failure to the golden set, with
    # its expected answer, and watch it fail. Only then fix the prompt. From
    # now on every future change is checked against it, for ever.
    escaped = json.loads((DATA / "04_escaped_case.json").read_text(encoding="utf-8"))
    all_cases = cases + [escaped]
    cases_by_id[escaped["id"]] = escaped
    OUTPUT.mkdir(parents=True, exist_ok=True)
    golden_path = OUTPUT / "golden_cases.jsonl"     # the lesson never edits its own data files
    golden_path.write_text("".join(json.dumps(case) + "\n" for case in all_cases), encoding="utf-8")
    print("  The message a customer complained about:")
    print(textwrap.fill(escaped["input"], show.WIDTH, initial_indent="    ", subsequent_indent="    "))
    show.value("expected label", f"{escaped['expected']} (the customer is waiting for money)")
    show.value("golden set", f"{len(all_cases)} cases, written to "
               f"{golden_path.relative_to(ROOT).as_posix()}")
    if accepted != "v5":
        show.note(f"In your run the gate did not accept v5, so v6 is compared with {accepted}. That "
                  "is more than one change at once; a real project would settle v5 first.")

    results[accepted] = run_suite(accepted, all_cases, 0, replay)
    print(f"\n  [{accepted} -> v6]  failures of {accepted} on {len(all_cases)} cases:")
    diagnose(results[accepted], applied_in(accepted))
    show.value("one change", f"{REVISIONS[5]['change']}. The diff:")
    print_prompt_diff(PROMPTS["v5"], PROMPTS["v6"])
    results["v6"] = run_suite("v6", all_cases, 0, replay)
    # One fixed case moves the total by one, which is inside the noise. The
    # gate therefore repeats the case under both versions: the evidence for a
    # single-case fix is the case itself, several times, before and after.
    if gate(accepted, "v6", results, cases_by_id, noise, replay):
        accepted = "v6"
        registry.append(registry_entry("v6", results["v6"], "accepted"))
    else:
        registry.append(registry_entry("v6", results["v6"], "blocked by the gate"))

    # ------------------------------------------------------------------ 7 --
    show.step("7. Version the prompt with its model, and gate the release")
    # Three things now live in the repository, and together they keep the gap
    # closed:
    #   1. the CASE          golden_cases.jsonl has the escaped failure in it
    #                        (the lesson writes its copy under .lab_output/)
    #   2. the PROMPT        a file per version, identified by a content hash
    #   3. the GATE          the per-case rule in gate(), run on every change
    # The registry below is the record a reviewer or an auditor reads: which
    # prompt text, on which model, with which settings, scored what, and was
    # it allowed out. Treat a prompt edit like a code change: it gets a
    # version, a test run and a decision.
    registry_path = OUTPUT / "prompt_registry.json"
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    show.table([[e["version"], e["prompt_sha256"], e["model"], e["effort"],
                 f"{e['passed']}/{e['cases']}", e["decision"]] for e in registry],
               ["version", "prompt sha256", "model", "effort", "score", "decision"])
    show.value("written to", registry_path.relative_to(ROOT).as_posix())
    show.value("now in production", accepted)
    if provider == "offline" or replay:
        show.note('The model column says "offline-script" because these scores came from recorded '
                  "replies. Run on a real model and the registry records that model's id.")
    # The promised small live pass: the accepted prompt, every case, once. It is
    # still one request per case at up to 1,024 output tokens each, so it asks
    # too: an unattended run (where the question above already said no) must
    # not send it either. A "no" leaves the recorded scores as they are.
    send_pass = False
    if replay:
        ceiling = "check the price of your model"
        if claude_model() in pricing.MODELS:
            # About 500 input tokens (the longest prompt plus a message) and a
            # full 1,024-token reply per request: a ceiling, not a bill.
            dollars = len(all_cases) * pricing.cost_usd(claude_model(), input_tokens=500,
                                                        output_tokens=1024)
            ceiling = f"at most about ${dollars:.2f}"
        send_pass = show.confirm(f"One small live pass instead: {len(all_cases)} requests to "
                                 f"{claude_model()} ({ceiling} at list price) - send it?")
        if not send_pass:
            show.note("Live pass not sent. The registry above holds the recorded scores only.")
    if send_pass:
        live = run_suite(accepted, all_cases)
        failed = [case_id for case_id, outcome in live.items() if not outcome["passed"]]
        show.value(f"live pass of {accepted}",
                   f"{passed_count(live)}/{len(live)} on {live[escaped['id']]['model']}")
        if failed:
            show.value("failed", ", ".join(failed))
        show.note("This is the number that belongs in the registry for this model. The recorded "
                  "scores above say nothing about it.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. When wording is not enough: let the API enforce the shape")
    # Everything so far ASKED the model for a shape. A prompt instruction is a
    # request; the model usually complies, and "usually" is what the suite
    # measures. When a shape failure survives a constraint and examples, stop
    # rewording and move the constraint out of the prompt into the API:
    # STRUCTURED OUTPUTS. You send a JSON Schema, and the reply is constrained
    # to match it. With an `enum` of the five labels, an invented label or two
    # labels joined together cannot be produced at all.
    #
    # On Claude the schema travels in output_config.format (the lab's
    # `output_schema` argument builds it). The schema must set
    # additionalProperties to false. Lesson 3.6 covers schemas, their limits
    # and the checks you still need (a reply cut off by max_tokens, or a
    # refusal, may not match the schema at all).
    label_schema = {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": LABELS}},
        "required": ["label"],
        "additionalProperties": False,
    }
    case = cases_by_id["c06"]                 # two issues in one message
    messages = [{"role": "user", "content": "<message>\n" + case["input"] + "\n</message>"}]
    options = {"system": PROMPTS["v1"], "effort": "low", "output_schema": label_schema}
    # claude_request() builds the exact arguments for client.messages.create()
    # and sends nothing, so the Claude request can be read on any back end.
    request = claude_request(messages, max_tokens=1024, **options)
    show.data({key: request[key] for key in ("model", "max_tokens", "output_config")},
              "The Claude request (system and messages left out): the vague v1 prompt plus a schema")
    reply = chat(messages, max_tokens=1024 if provider == "claude" else 60,
                 offline=RECORDED["schema"]["c06"], **options)
    try:
        label = json.loads(reply.text).get("label")
    except (ValueError, AttributeError):       # not JSON, or JSON that is not an object
        label = None
    if provider == "offline":
        show.note("Recorded reply (illustrative, not a measurement). On Claude the JSON arrives "
                  "as the text of a text block, as here.")
    show.value("reply text", one_line(reply.text, 60))
    show.value("stop_reason", reply.stop_reason)
    if label is None:
        show.note("The reply did not parse as a JSON object. Look at stop_reason first; "
                  "lesson 3.6 builds the defensive parser for this.")
    else:
        outcome = grade(str(label), case["expected"])
        show.value("graded", "pass" if outcome["passed"] else f"FAIL ({outcome['failure']}), "
                   f"expected {case['expected']}")
        if outcome["passed"]:
            show.note("This time the model happened to pick the first issue. Nothing in the "
                      "schema or in the v1 prompt asked it to.")
    show.say("""
        The schema guarantees a label from the list, even with the vague v1 prompt. It
        cannot know that this workshop wants the FIRST issue when a message has two:
        that is a rule, and rules live in the instructions. A schema fixes shape, not
        judgement, so the suite stays.
    """)

    show.takeaways([
        "Name the failure before you edit. Wrong shape calls for an output constraint, a wrong "
        "decision for a clearer instruction with its reason, an invented form for examples.",
        "One change, the full suite, then a per-case diff. The average can rise while a case "
        "that used to pass breaks.",
        "Examples are the strongest signal in a prompt. Use several, make them varied, wrap them "
        "in tags, keep them out of the golden set, and remember each one is paid for on every call.",
        "Measure noise by running the unchanged prompt a few times. A difference inside the noise "
        "is not a result; repeat the single case you are making a claim about.",
        "A gap stays closed only when the failing case, the prompt version and the gate are all "
        "in the repository.",
        "The prompt and the model ship as a pair. Treat every prompt edit and every model change "
        "as a release: re-run the suite.",
        "When wording cannot hold a shape, use structured outputs: an instruction is a request, "
        "a schema is a guarantee of shape.",
    ])

    # TRY THIS
    # --------
    # 1. Run `python run.py 3.4` twice on the local model and compare the
    #    "noise" and "cases that flipped" lines. Then set RUNS = 5 at the top.
    # 2. Test a REMOVAL, not only additions: delete the "What each label
    #    means" block from data/04_prompt_v6.txt and run on a model. Which
    #    cases needed it? Lines nobody can show a need for are dead weight.
    # 3. In data/04_prompt_v4.txt, swap the single example for one about a
    #    double charge (label billing) and run on a model. Which look-alike
    #    message picks up "billing" now?
    # 4. Add a case of your own to data/04_golden_cases.jsonl (a voice-mail
    #    transcript, a message in capitals) and run on a model. Offline it
    #    fails by design: there is no recorded reply for a case you invented.


if __name__ == "__main__":
    run_lesson(main)
