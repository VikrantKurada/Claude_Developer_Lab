"""
Lesson 7.1: Define "done" as a score - a golden set and graders that fit the output

WHAT YOU WILL LEARN
-------------------
* How to turn a quality goal ("it classifies tickets well") into success
  criteria you can measure, with a bar written down before you look at output.
* What an eval is: input examples, a way to run the app on each, a way to grade
  each output - and what a good case in a golden set looks like.
* How to pick the cheapest grader that fits the output's shape, and why a grader
  that only checks the SHAPE of an answer misses wrong VALUES.
* How to test the grader itself (oracle and null runs) before trusting a score.
* How to record every case (results.jsonl plus one trace file per case) so a
  score can be explained later.
* How to check the set's coverage with a matrix of expected outcome against
  where each case came from, and list the gaps.

WHY IT MATTERS
--------------
Without an eval, "is the new prompt better?" is answered by reading a dozen
replies and getting a feeling. Feelings miss the case that broke, and they
cannot be re-run next month. An eval makes "done" a number the whole team
agrees on before anyone argues about output. It also catches a quieter
problem: the grader can be wrong. A too-strict grader fails correct answers
and sends the team to fix a prompt that was fine; a too-lenient one passes
wrong answers into production.

HOW TO RUN
----------
    python run.py 7.1                    the 20 cases answered by your local model
    python run.py 7.1 --offline          scripted replies with planted failures
    python run.py 7.1 --provider claude  answered by Claude (asks before spending)

WORDS USED
----------
golden set   a fixed list of inputs, each with the answer you expect.
grader       code (or a model) that turns one output into pass/fail or a score.
oracle run   feeding the expected answers in as if they were outputs: a correct
             grader must score them about 100%.
null run     feeding an empty or constant answer: a correct grader must score it
             about 0% (or the share of the most common label, for a classifier).
coverage     which kinds of input the golden set contains. A coverage gap is a
             kind you decided the set must have, with no case for it.
trace        the full exchange for one case, saved so you can read it later.
"""

# --- Standard opening of every lesson ---------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import datetime  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import statistics  # noqa: E402
from collections import Counter  # noqa: E402

from lab import (ROOT, chat, claude_model, claude_request, current_provider,  # noqa: E402
                 estimate_tokens, pricing, run_lesson, show)

DATA = Path(__file__).resolve().parent / "data"
# Run output goes under .lab_output, never into the lesson folder. The shape
# (<flow>/baseline/results.jsonl + traces/) is the one the Claude API eval
# guides use; their default parent folder is .claude/hillclimb/, ours is
# .lab_output/evals/. A later variant of the app would be written next to
# baseline/ as v1/ (the guides' report tools only read folders named
# baseline or v<N>).
OUT_DIR = ROOT / ".lab_output" / "evals" / "ticket_desk" / "baseline"

LABELS = ["billing", "shipping", "account", "technical", "other"]
EXTRACT_KEYS = ["order_id", "requested_date"]


# =========================================================================== #
# THE APP UNDER TEST: "ticket desk", a support-ticket helper
# =========================================================================== #
# This is the product code, not eval code. It has one entry point,
# run_ticket_desk(), which the product calls and which the eval runner calls
# too. That is a rule, not a convenience: if the eval rebuilt the model call
# itself (copying the prompt into the eval script), the two would drift apart
# and the eval would measure a setup that does not ship.

SYSTEM_PROMPTS = {
    "label": (
        "You sort customer support tickets for an online bike-parts shop. Reply with "
        "exactly one label from this list and nothing else: billing, shipping, account, "
        "technical, other.\n"
        "billing = charges, refunds, invoices, payment methods. shipping = delivery, "
        "tracking, late or lost parcels, delivery address. account = login, password, "
        "account details, closing an account. technical = the website or app is broken "
        "or shows errors. other = anything else (product questions, praise, offers)."
    ),
    "extract": (
        "Extract two fields from the customer message. Reply with a JSON object only: "
        '{"order_id": "...", "requested_date": "YYYY-MM-DD"}. order_id is the order '
        "number in capitals, like A-10442. requested_date is the date the customer asks for."
    ),
}

# Structured outputs (Claude): a JSON Schema the reply must match. Shown in
# step 8; the app does not use it by default. Claude requires
# additionalProperties: false on every object in such a schema, and "date" is
# one of the string formats it supports. Other JSON Schema features are not
# supported (for example minLength or minimum): check the current list in the
# structured outputs documentation before relying on one.
EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "order_id": {"type": "string"},
        "requested_date": {"type": "string", "format": "date"},
    },
    "required": EXTRACT_KEYS,
    "additionalProperties": False,
}


def ticket_desk_request(task: str, message: str, structured: bool = False,
                        provider: str | None = None) -> dict:
    """Build the request in ONE place, so the app, the eval and the printed
    Claude request in step 8 can never disagree about what is sent."""
    on_claude = (provider or current_provider()) == "claude"
    return {
        "system": SYSTEM_PROMPTS[task],
        "messages": [{"role": "user", "content": message}],
        # On current Claude models thinking is on by default and counts toward
        # max_tokens, so a cap sized tightly around a one-word answer can cut
        # the reply off. Locally a small cap keeps a rambling model short.
        "max_tokens": 1024 if on_claude else 120,
        "output_schema": EXTRACT_SCHEMA if structured else None,
    }


def run_ticket_desk(task: str, message: str, *, offline=None, provider=None, structured=False):
    """THE ENTRY POINT. task is "label" or "extract". Returns the model Reply.

    `offline` is the lab's scripted reply for the offline back end; `provider`
    lets the lesson replay that script on purpose (see step 5)."""
    request = ticket_desk_request(task, message, structured, provider)
    return chat(**request, offline=offline, provider=provider)


# =========================================================================== #
# THE GRADERS
# =========================================================================== #

def naive_grade(case: dict, output: str) -> bool:
    """The grader people write first: compare with ==. Too rigid (see step 3)."""
    if case["tags"][0] == "label":
        return output == case["expected"]
    try:
        return json.loads(output) == case["expected"]
    except ValueError:
        return False


def normalise_label(text: str) -> str:
    """Remove differences that do not change the meaning: surrounding spaces and
    newlines, capitals, quotes, and trailing punctuation. "Shipping." -> "shipping".
    It does NOT search inside a sentence: see the comment in grade()."""
    return text.strip().strip("\"'`").strip().rstrip(".!").strip().lower()


def unwrap_fence(text: str) -> str:
    """Many models wrap JSON in a markdown code fence (```json ... ```).
    The JSON inside is still the answer, so take it out before parsing."""
    match = re.fullmatch(r"\s*```[a-zA-Z]*\s*(.*?)\s*```\s*", text, re.DOTALL)
    return match.group(1) if match else text.strip()


def shape_check(output: str):
    """Is the extraction WELL-FORMED? Parses as a JSON object, has exactly the
    two keys, the order id looks like an order id, the date is a real ISO date.
    Returns (ok, parsed_or_None, reason). Says nothing about whether it is RIGHT."""
    try:
        data = json.loads(unwrap_fence(output))
    except ValueError:
        return False, None, "not valid JSON"
    if not isinstance(data, dict) or sorted(data) != sorted(EXTRACT_KEYS):
        return False, None, "not an object with exactly order_id and requested_date"
    if not re.fullmatch(r"[A-Za-z]-\d{5}", str(data["order_id"]).strip()):
        return False, None, "order_id does not look like A-12345"
    date_text = str(data["requested_date"])
    try:
        # The pattern insists on YYYY-MM-DD; fromisoformat then rejects
        # impossible dates such as 2026-02-30.
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_text):
            raise ValueError
        datetime.date.fromisoformat(date_text)
    except ValueError:
        return False, None, "requested_date is not a YYYY-MM-DD date"
    return True, data, "well-formed"


def value_check(parsed: dict, expected: dict) -> bool:
    """Is the extraction RIGHT? Each field equals the expected value. Order ids
    are compared ignoring capitals, because the order system downstream treats
    a-10531 and A-10531 as the same order: normalise what the consumer tolerates."""
    return (str(parsed["order_id"]).strip().upper() == expected["order_id"]
            and str(parsed["requested_date"]) == expected["requested_date"])


def grade(case: dict, output: str) -> dict:
    """The grader the eval uses. Picks the check that fits the output's shape and
    returns two atomic results (well_formed, correct) plus a reason and, for a
    failure, the part of the app the failure points at."""
    if case["tags"][0] == "label":
        label = normalise_label(output)
        # We deliberately do NOT accept "a label somewhere in the reply". The
        # product code after the model looks the label up in a routing table
        # (think routes[label] -> which team gets the ticket); a sentence is
        # not a key in that table, so it breaks the router. And a
        # substring test is too lenient: "not billing, it is account" contains
        # "billing". Normalise only what the consuming code would tolerate.
        # (General eval checklists, including the Claude API's, list "a
        # sentence wrapped around the answer" as something a grader should
        # usually forgive. That advice fits when a person reads the answer;
        # here code reads it, and the prompt asks for the bare label.)
        if label not in LABELS:
            return {"well_formed": 0, "correct": 0, "why": "not a bare label from the set",
                    "points_at": "format -> the output instructions in the prompt"}
        if label != case["expected"]:
            return {"well_formed": 1, "correct": 0, "why": f"label {label!r}, expected {case['expected']!r}",
                    "points_at": "classification -> the label definitions and examples"}
        return {"well_formed": 1, "correct": 1, "why": "label matches", "points_at": None}

    ok, parsed, reason = shape_check(output)
    if not ok:
        return {"well_formed": 0, "correct": 0, "why": reason,
                "points_at": "format -> the output instructions (or structured outputs)"}
    if not value_check(parsed, case["expected"]):
        return {"well_formed": 1, "correct": 0, "why": f"well-formed but wrong: {json.dumps(parsed)}",
                "points_at": "value -> how the prompt defines each field"}
    return {"well_formed": 1, "correct": 1, "why": "both fields match", "points_at": None}


def oracle_output(case: dict) -> str:
    """The expected answer, written the way a perfect app would reply."""
    expected = case["expected"]
    return expected if isinstance(expected, str) else json.dumps(expected)


def brief(case: dict, text: str, width: int = 24) -> str:
    """Display helper: an extraction as "order_id date" when it parses, so a
    wrong date is easy to spot in a table; anything else clipped as is."""
    if case["tags"][0] == "extract":
        ok, parsed, _ = shape_check(text)
        if ok:
            return f"{parsed['order_id']} {parsed['requested_date']}"
    return clip(text, width)


def clip(text: str, width: int = 38) -> str:
    """One display line: newlines shown as \\n, long text cut short."""
    flat = repr(text)[1:-1]
    return flat if len(flat) <= width else flat[:width - 3] + "..."


# =========================================================================== #
# THE LESSON
# =========================================================================== #

def main() -> None:
    show.title('Lesson 7.1: Define "done" as a score')
    provider = current_provider()

    # ------------------------------------------------------------------ 1 --
    show.step("1. Define done first: success criteria with a bar")
    # A quality goal like "classifies tickets well" cannot pass or fail. A
    # SUCCESS CRITERION can. Good criteria are:
    #   Specific    say exactly what is measured ("label equals the expert label")
    #   Measurable  a number, computed by code, not a feeling
    #   Achievable  a bar based on what a baseline or similar systems reach
    #   Relevant    tied to what the product needs (here: the router needs a bare
    #               label; the delivery team needs the right date)
    # Other common dimensions: consistency, tone, privacy, use of context, price.
    # Write the criteria and the cases BEFORE building the feature: once output
    # exists it is tempting to define "good" as whatever it already does.
    criteria = json.loads((DATA / "01_success_criteria.json").read_text(encoding="utf-8"))
    show.table([[c["criterion"], c["measured_by"], c["bar"]] for c in criteria],
               ["criterion", "how it is measured", "bar"])

    # ------------------------------------------------------------------ 2 --
    show.step("2. LOAD: the golden set")
    # An EVAL is three things: input examples, a way to run the app on each,
    # and a way to grade each output. It MEASURES. It improves nothing by itself.
    #
    # Anatomy of one case (one JSON object per line in data/01_golden.jsonl):
    #   id               stable name, so results can be compared run to run
    #   tags             tags[0] is the grouping key (here: which task, so which
    #                    grader); further tags say where the case came from and
    #                    whether it is an irregular input
    #   input            exactly what the entry point receives
    #   expected         what the grader compares with. Its form follows the
    #                    grader: a literal label here, a JSON object for extraction
    #                    (for a model judge it could be rubric text; lesson 7.2)
    #   expected_source  who wrote the expected answer: human-written,
    #                    human-verified, or a model's output. Gold copied from a
    #                    model rewards imitating that model, not being right.
    #
    # Where cases come from, best first: production logs (prod-log), bug reports
    # and complaints, cases the owner writes by hand (a seed: skewed to what
    # they remember), synthetic cases grown from a few real ones (lowest fidelity).
    # Size: 15 to 100 for a first eval. Below 15 one flaky case swings the
    # score; far above 100 nobody reviews them. Irregular inputs (shouting,
    # typos, another language, two dates in one message) matter more than polish.
    #
    # The expected answers live in this file, which the runner reads and the
    # model never sees. If they were pasted into the prompt as examples, the
    # eval would measure copying.
    lines = (DATA / "01_golden.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    show.table([[c["id"], ",".join(c["tags"]), brief(c, oracle_output(c)), clip(c["input"], 36)]
                for c in cases], ["id", "tags", "expected", "input"])

    # A first check over the whole set costs nothing: counts, balance,
    # duplicates, provenance. Run it every time the set changes.
    print()
    show.value("cases", f"{len(cases)}  {dict(Counter(c['tags'][0] for c in cases))}")
    show.value("label balance", dict(Counter(c["expected"] for c in cases if c["tags"][0] == "label")))
    show.value("duplicate inputs", len(cases) - len({c["input"].lower() for c in cases}))
    show.value("expected_source", dict(Counter(c["expected_source"].split(" (")[0] for c in cases)))
    for case in cases:
        if case["expected_source"].startswith("model"):
            show.note(f"{case['id']}: the expected answer is a model's draft, not yet checked by a "
                      "person. Verify it before trusting the score on this case.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. GRADERS: match the grader to the output's shape")
    # Choose the fastest, most reliable grader that truly measures the property:
    #   1. code (exact match, parse-and-compare) - free, deterministic, scalable
    #   2. a person - flexible but slow and expensive; avoid where code works
    #   3. a model judge - for open-ended quality only; test it first (lesson 7.2)
    # Our two outputs are both CLOSED: a label from a fixed set, and a small JSON
    # object. Code grades both. A judge here would add cost and noise.
    #
    # Normalising: '==' fails right answers that differ only in form. Remove
    # exactly the differences that do not change meaning, nothing more.
    samples = [("ship-07", "Shipping."), ("bill-04", "billing\n"), ("acct-03", "account, I think"),
               ("extract-14", '```json\n{"order_id": "A-10715", "requested_date": "2026-05-22"}\n```')]
    by_id = {c["id"]: c for c in cases}
    show.table([[case_id, clip(text, 34), "pass" if naive_grade(by_id[case_id], text) else "FAIL",
                 "pass" if grade(by_id[case_id], text)["correct"] else "FAIL"]
                for case_id, text in samples], ["case", "output", "== grader", "normalising grader"])

    # SHAPE IS NOT VALUE. extract-11 says "ordered on 3 March, deliver by 9 March".
    # An answer with the ORDER date is perfectly well-formed: valid JSON, both
    # keys, a real ISO date. Only a check against the expected value catches it.
    wrong = '{"order_id": "A-10377", "requested_date": "2026-03-03"}'
    ok, parsed, _ = shape_check(wrong)
    print()
    show.value("message", by_id["extract-11"]["input"])
    show.value("output", wrong)
    show.value("shape_check", "PASS" if ok else "FAIL")
    show.value("value_check", "PASS" if ok and value_check(parsed, by_id["extract-11"]["expected"]) else "FAIL")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Test the grader before you trust it: oracle and null runs")
    # A grader is code, and code has bugs. Two runs that need no model:
    #   ORACLE  feed the expected answers as outputs  -> must score about 100%.
    #           If not, the grader or the harness is broken (or a label is wrong).
    #   NULL    feed an empty or constant answer      -> must score about 0%,
    #           or the share of the most common label for a classifier. If it
    #           scores higher, the grader is too lenient.
    label_cases = [c for c in cases if c["tags"][0] == "label"]
    extract_cases = [c for c in cases if c["tags"][0] == "extract"]
    majority = Counter(c["expected"] for c in label_cases).most_common(1)[0][0]
    constant_json = '{"order_id": "A-00000", "requested_date": "2026-01-01"}'
    probes = [
        ("oracle: expected answers", cases, oracle_output),
        ("null: empty string", cases, lambda c: ""),
        (f"null: always {majority!r} (label cases)", label_cases, lambda c: majority),
        ("null: one fixed, well-formed JSON (extract)", extract_cases, lambda c: constant_json),
    ]
    probe_rows = []
    for name, subset, make_output in probes:
        grades = [grade(c, make_output(c)) for c in subset]
        probe_rows.append([name, f"{sum(g['correct'] for g in grades)}/{len(subset)}",
                           f"{sum(g['well_formed'] for g in grades)}/{len(subset)}"])
    show.table(probe_rows, ["probe", "correct", "well_formed"])
    show.say("""
        The last row is the lesson of step 3 again: a constant answer is
        well-formed every time and right never. An eval that only checked shape
        would have scored it 100%.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. RUN: every case through the app's real entry point")
    # The runner calls run_ticket_desk() - the same function the product calls.
    # Each case is graded and written to disk the moment it finishes, so a crash
    # at case 15 keeps cases 1 to 14. A production runner also repeats each
    # case several times, because a model's answer varies; each repeat is a
    # "rep", numbered from 0. After a crash it resumes from the first
    # (case, rep) pair not yet on disk. This lesson runs one rep (rep 0);
    # lesson 7.3 covers how many reps you need.
    scripted = json.loads((DATA / "01_scripted_replies.json").read_text(encoding="utf-8"))
    no_script = "(no scripted reply for this case: run it on a model)"   # for cases you add
    replay = None
    if provider == "claude":
        # 20 short requests. The input estimate uses the rough
        # four-characters-per-token rule. Output (thinking included) cannot be
        # known in advance, so we print a CEILING: every reply using its whole
        # max_tokens. The real cost is in each row's usage after the run.
        input_tokens = sum(estimate_tokens(SYSTEM_PROMPTS[c["tags"][0]] + c["input"]) for c in cases)
        output_ceiling = sum(ticket_desk_request(c["tags"][0], c["input"])["max_tokens"] for c in cases)
        price = pricing.MODELS.get(claude_model())
        cost = (f"input about ${input_tokens * price.input / 1_000_000:.3f}, output at most "
                f"${output_ceiling * price.output / 1_000_000:.2f} at list price "
                f"({pricing.PRICE_SNAPSHOT} snapshot)" if price else "check your model's price")
        show.note(f"{len(cases)} requests to {claude_model()}: {cost}.")
        if not show.confirm(f"Send all {len(cases)} cases to Claude?"):
            replay = "offline"
            show.note("Replaying the scripted replies instead (model = offline-script in every row). "
                      "Step 8 still sends one small live request.")

    (OUT_DIR / "traces").mkdir(parents=True, exist_ok=True)
    for old in (OUT_DIR / "traces").glob("*_rep0.json"):    # files an earlier run of this lesson wrote
        old.unlink()
    results_path = OUT_DIR / "results.jsonl"
    rows, outputs = [], {}
    with results_path.open("w", encoding="utf-8") as results_file:
        for case in cases:
            task = case["tags"][0]
            reply = run_ticket_desk(task, case["input"], offline=scripted.get(case["id"], no_script),
                                    provider=replay)
            output = reply.text
            outputs[case["id"]] = output
            # A reply cut off by max_tokens is not a wrong answer: it is marked
            # "truncated" and left out of the score, so plumbing is not blamed
            # on the model (and the model is not blamed for the plumbing). The
            # progress line shows such a case as "cut".
            status = "truncated" if reply.stop_reason == "max_tokens" else "ok"
            result = grade(case, output)
            row = {
                "prompt_id": case["id"], "rep": 0, "prompt": case["input"], "tags": case["tags"],
                "stop_reason": reply.stop_reason, "status": status,
                # Atomic metrics, one key each. "correct" is the headline we
                # report; "well_formed" is a separate signal. (The guides'
                # report tools take the headline from the metric order
                # declared in a _state.json file, which this lesson does not
                # write.)
                "grade": {"correct": result["correct"], "well_formed": result["well_formed"]},
                "explanation": {"correct": result["why"]},
                "output": output,
                # model comes from the RESPONSE, not from our config: if a
                # different model answered, the row shows it.
                "model": reply.model,
                # Seconds from request to reply, as measured by the lab.
                "latency_s": round(reply.seconds, 2),
                "tool_calls": len(reply.tool_uses),
                "usage": {key: reply.usage.get(key) or 0 for key in
                          ("input_tokens", "output_tokens", "cache_read_input_tokens",
                           "cache_creation_input_tokens")},
                "meta": {"expected": case["expected"], "expected_source": case["expected_source"]},
            }
            results_file.write(json.dumps(row) + "\n")
            results_file.flush()
            # The TRACE: the whole exchange, so a surprising grade can be read
            # later without running anything again.
            answer = {"role": "assistant", "content": output}
            # Reasoning text, when the reply carried some. On current Claude
            # models the model thinks but the thinking text comes back empty
            # unless the request asks for display "summarized"; this app does
            # not ask, so this field is usually absent.
            if reply.thinking:
                answer["thinking"] = reply.thinking
            trace = [{"role": "system", "content": SYSTEM_PROMPTS[task]},
                     {"role": "user", "content": case["input"]}, answer]
            (OUT_DIR / "traces" / f"{case['id']}_rep0.json").write_text(
                json.dumps(trace, indent=2), encoding="utf-8")
            rows.append((case, row, result))
            verdict = "cut" if status == "truncated" else "pass" if result["correct"] else "FAIL"
            print(f"  {case['id']:<11} {reply.stop_reason:<10} {reply.seconds:4.1f}s "
                  f"{verdict:<4}  {clip(output, 50)}")
    if provider == "ollama":
        show.note("A real model answered, so the score can differ from run to run and from "
                  "the scripted 17/20 you get with --offline.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. GRADE: the same outputs under the naive == grader")
    # Same outputs, no new model calls, a different grader. Any case that flips
    # from FAIL to pass was a GRADER bug: the model's answer was right all along.
    # Had we "fixed" the prompt for those cases, we would have chased nothing.
    scored = [(case, row, result) for case, row, result in rows if row["status"] == "ok"]
    naive_passes = sum(naive_grade(case, outputs[case["id"]]) for case, _, _ in scored)
    passes = sum(result["correct"] for _, _, result in scored)
    show.value("== grader", f"{naive_passes}/{len(scored)}")
    show.value("normalising grader", f"{passes}/{len(scored)}")
    flipped = [case["id"] for case, _, result in scored
               if result["correct"] and not naive_grade(case, outputs[case["id"]])]
    show.note(f"Flipped from FAIL to pass ({len(flipped)}): {', '.join(flipped) or 'none this run'}")

    # Shape vs value on every extraction case, side by side.
    print()
    side = []
    for case, row, result in scored:
        if case["tags"][0] == "extract":
            ok, parsed, _ = shape_check(outputs[case["id"]])
            side.append([case["id"], "PASS" if ok else "FAIL",
                         "PASS" if ok and value_check(parsed, case["expected"]) else "FAIL",
                         brief(case, oracle_output(case)), brief(case, outputs[case["id"]], 30)])
    show.table(side, ["case", "shape_check", "value_check", "expected", "got"])

    # ------------------------------------------------------------------ 7 --
    show.step("7. REPORT: per case, per tag, then the headline")
    # Read the per-case rows and per-tag rates, not only the average. A steady
    # average can hide one case fixed and another broken; a tag that fails as a
    # group (say "irregular") tells you what the app cannot do yet.
    show.table([[c["id"], ",".join(c["tags"]), brief(c, row["output"]), brief(c, oracle_output(c)),
                 row["status"], "-" if row["status"] == "truncated" else "pass" if r["correct"] else "FAIL"]
                for c, row, r in rows], ["id", "tags", "got", "expected", "status", "result"])
    print()
    tag_rows = []
    for tag in sorted({tag for case, _, _ in scored for tag in case["tags"]}):
        group = [r for case, _, r in scored if tag in case["tags"]]
        tag_rows.append([tag, f"{sum(r['correct'] for r in group)}/{len(group)}"])
    show.table(tag_rows, ["tag", "correct"])
    print()
    truncated = len(rows) - len(scored)
    show.value("HEADLINE", f"{passes}/{len(scored)} correct"
               + (f" ({truncated} truncated, not scored)" if truncated else ""))

    # Each failure points at a part of the app: a format failure at the output
    # instructions, a wrong label at the label definitions, a well-formed wrong
    # value at how the prompt defines the field. (A wrong fact taken from
    # retrieved text would point at retrieval; failing only on long inputs, at
    # context handling.) The eval finds the failure; a prompt, tool or model
    # change is what fixes it - and change ONE thing per run, or you will not
    # know which change moved the score.
    failures = [[case["id"], r["why"], r["points_at"]] for case, _, r in scored if not r["correct"]]
    if failures:
        show.table(failures, ["failed case", "what the grader saw", "look at"])

    # Finally, the criteria from step 1, checked against the rows. Each
    # criterion in data/01_success_criteria.json names the cases it covers
    # ("group": "label", "extract" or "all"), the number it reads ("metric")
    # and its bar: a minimum rate, or for latency a maximum median.
    print()
    verdicts = []
    for criterion in criteria:
        group = [(row, r) for case, row, r in scored
                 if criterion["group"] in ("all", case["tags"][0])]
        if not group:
            verdicts.append([criterion["criterion"], "-", "no scored cases"])
        elif criterion["metric"] == "latency_s":
            median = statistics.median(row["latency_s"] for row, _ in group)
            verdicts.append([criterion["criterion"], f"median {median:.2f}s",
                             "met" if median < criterion["max_median"] else "NOT met"])
        else:
            rate = sum(r[criterion["metric"]] for _, r in group) / len(group)
            verdicts.append([criterion["criterion"], f"{rate:.0%}",
                             "met" if rate >= criterion["min_rate"] else "NOT met"])
    show.table(verdicts, ["criterion", "measured", "verdict"])
    print()
    if any(verdict[2] == "NOT met" for verdict in verdicts):
        show.say("""
            A criterion that is not met is a finding, not a failure of the eval.
            The first score is often low; what matters is whether it rises after
            a change, case by case.
        """)
    else:
        show.say("""
            Every criterion is met on this run. One run is one sample, though:
            lesson 7.3 shows how many cases and repeats it takes before a
            difference between two runs is real.
        """)
    if provider == "offline" or replay:
        show.note("Offline latency is near zero because nothing is computed: the latency "
                  "criterion is only meaningful with a real model.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. The record on disk, and the structured-output option on Claude")
    # results.jsonl holds one row per case with fixed field names (prompt_id,
    # rep, tags, stop_reason, status, grade, model, latency_s, usage ...), and
    # traces/<id>_rep0.json holds each exchange. These are what make a score
    # explainable next week. The rows are also what a report or a regression
    # gate reads (lesson 7.4).
    show.value("results", results_path.relative_to(ROOT))
    show.value("traces", (OUT_DIR / "traces").relative_to(ROOT))
    show.data(rows[0][1], "first row")

    # On Claude, structured outputs (output_config.format with a JSON schema)
    # guarantee the reply text is valid JSON that matches the schema, with two
    # documented exceptions: a refusal (stop_reason "refusal") and a reply cut
    # off at max_tokens may not match it. So the schema removes the fence and
    # parse failures - but NOT the wrong-date failure: a schema fixes shape,
    # never value. The value check stays, and so do the checks this schema
    # does not express (the A-12345 order id pattern).
    # The app does not switch this on by default: turning it on is a change to
    # the app, and you would measure it as its own run against this baseline.
    # (A new schema also adds a one-time compilation delay to its first
    # request; the documentation says it is then cached for 24 hours.)
    message = by_id["extract-11"]["input"]
    show.data(claude_request(**ticket_desk_request("extract", message, structured=True,
                                                   provider="claude")),
              "The extraction request with structured outputs, as sent to Claude")
    if provider == "claude":
        reply = run_ticket_desk("extract", message, structured=True,
                                offline=scripted["extract-11"])
        result = grade(by_id["extract-11"], reply.text)
        show.reply(reply, "structured reply")
        show.value("well_formed / correct", f"{result['well_formed']} / {result['correct']}  ({result['why']})")
        show.note("The schema decides the shape of the JSON; the same grader still runs its "
                  "own checks and the value check on what came back.")
    else:
        show.note("Run with --provider claude to send this request. Illustrative outcome, not a "
                  "measurement: unless Claude refuses or hits max_tokens, the reply parses as "
                  "JSON with both keys; whether requested_date is 2026-03-09 or the order date "
                  "still depends on the model.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. Coverage: which kinds of input does the set leave out?")
    # Step 2 counted cases per label. A count does not say whether the cases
    # are the right MIX. A COVERAGE MATRIX puts one dimension of the cases
    # (what the answer should be) against another (where the case came from,
    # and, in the last column, whether the input is irregular). A case tagged
    # "complaint,irregular" is counted in both of those columns, so a row can
    # add up to more than its number of cases.
    #
    # An empty cell is not a problem by itself: no row needs a case from every
    # source. Decide which columns every row MUST have, and call only those
    # empty cells GAPS. Here there are two: prod-log (the best source in step 2)
    # and irregular (the inputs that break a tidy prompt).
    # All this needs only the file, so run it whenever the set changes.
    outcomes = LABELS + ["(extract)"]       # extractions have no label: one row for all
    columns = ["prod-log", "complaint", "bug-report", "owner", "synthetic", "irregular"]
    must_have = {"prod-log": "no case from the production logs",
                 "irregular": "no irregular input (shouting, typos, another language)"}
    min_cases = 3
    grid, per_outcome = Counter(), Counter()
    for case in cases:
        outcome = case["expected"] if case["tags"][0] == "label" else "(extract)"
        per_outcome[outcome] += 1
        for tag in case["tags"][1:]:
            grid[(outcome, tag)] += 1
    show.table([[outcome, per_outcome[outcome]] + [grid[(outcome, column)] or "." for column in columns]
                for outcome in outcomes], ["expected", "cases"] + columns)
    gaps = [f"{outcome}: {missing}" for outcome in outcomes
            for column, missing in must_have.items() if not grid[(outcome, column)]]
    # A thin row is a second warning. With 2 cases, one wrong answer takes that
    # label from 100% to 50%, so its own pass rate says very little.
    thin = [f"{outcome} ({per_outcome[outcome]})" for outcome in outcomes
            if per_outcome[outcome] < min_cases]
    print()
    show.value("coverage gaps", len(gaps))
    for gap in gaps:
        print(f"    - {gap}")
    show.value(f"under {min_cases} cases", ", ".join(thin) or "none")
    show.note("Fill the gaps before you rely on the score: take the missing prod-log cases from "
              "the logs, and collect or write the irregular ones. This matrix only knows the "
              "rows and columns you gave it. Comparing the set with live traffic, to find kinds "
              "of input you never thought of, is lesson 13.1.")

    # A case can also be too EASY. To compare two versions of the app you need
    # cases that DISCRIMINATE: one version passes them and another fails them.
    # One run cannot show which cases those are. Lesson 7.4 finds the cases
    # that pass under every prompt it tried (candidates to make harder), and
    # lesson 13.1 checks a whole suite for this (it calls it saturation).
    failed_now = sum(1 for _, _, result in scored if not result["correct"])
    print()
    show.value("failed in this run", f"{failed_now} of {len(scored)}")
    show.note("One run cannot say which cases tell two versions of the app apart. Run a second "
              "version and look for the cases whose result changes (lesson 7.4).")

    show.takeaways([
        "Write the success criterion and the cases before the feature, with a bar a number can meet.",
        "Pick the cheapest grader that truly measures the property: code for closed labels and "
        "structured data, a model judge only for open-ended quality.",
        "A well-formed answer can still be wrong: check values against the expected answer, not "
        "just the shape.",
        "A grader is code and needs its own test: the oracle scores about 100%, the null about 0%.",
        "Count kinds of input, not just cases: decide which kinds every outcome must have, and "
        "treat each one with no case as a gap to fill.",
        "Per-case rows and traces make a score explainable later. The eval detects and guards; a "
        "prompt, tool or model change is what fixes.",
    ])

    # TRY THIS
    # --------
    # 1. Add a case of your own to data/01_golden.jsonl (for example the
    #    one-word ticket "refund?" with the tags ["label", "owner", "irregular"])
    #    and run on your local model. Decide the expected label before you run,
    #    and pick a case two people would label the same way. Watch the counts
    #    in step 2 and the tag table. (Offline, a new case has no scripted reply
    #    and fails.)
    # 2. Change ONE line of SYSTEM_PROMPTS["extract"], for example add "If the
    #    message has several dates, use the delivery date, not the order date."
    #    Run twice on your local model and compare the per-case results.
    # 3. Make normalise_label() lenient: return "account" whenever "account"
    #    appears in the text. Run with --offline: acct-03 now passes. Then ask
    #    whether the reply "not account" would pass too. It would: that is a
    #    grader too lenient, and the router would still break on the sentence.
    # 4. Open .lab_output/evals/ticket_desk/baseline/results.jsonl and read the
    #    row and trace of a failed case.
    # 5. Add a case tagged ["label", "owner", "irregular"] with expected
    #    "technical" to the golden file. In step 9 the gap list goes from 4 to 3
    #    and "technical" is no longer under 3 cases. (Offline, the new case has
    #    no scripted reply and fails.)


if __name__ == "__main__":
    run_lesson(main)
