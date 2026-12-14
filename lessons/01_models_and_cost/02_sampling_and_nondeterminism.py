"""
Lesson 1.2: Sampling and non-determinism - test properties, not strings

WHAT YOU WILL LEARN
-------------------
* Why the same request can give a different reply every time: a model writes
  its reply one token at a time and SAMPLES each token from a probability
  distribution.
* What temperature, top_k, top_p and a seed do to that sampling, first on a
  toy example you can compute by hand, then on a real local model.
* Which Claude API requests are rejected for setting sampling parameters, and
  what you steer with instead: instructions, examples, structured output, effort.
* Why fluent text and invented detail come from the same mechanism.
* How to write a test that survives variation: check the properties that must
  hold, and repeat the run before you believe a result.
* How many repeats you need before a rare failure is likely to show itself,
  and what a row of clean runs does, and does not, prove about a fix.

WHY IT MATTERS
--------------
A support assistant words the same answer differently for two customers. A
test that passed yesterday fails today although nobody changed the code. A
move to a newer model starts returning HTTP 400 because of one leftover
`temperature=0`. A customer email contains a confident shipping date that
appears in no document. All four have the same cause, and none is fixed by
hunting for a "make it deterministic" switch. You design for variation instead.

HOW TO RUN
----------
    python run.py 1.2                    steps 3, 4 and 7 use your local model
    python run.py 1.2 --offline          scripted replies, same output every run
    python run.py 1.2 --provider claude  steps 4, 6 and 7 use the Claude API

WORDS USED
----------
token         a piece of text the model reads or writes (lesson 1.1). The toy
              example below pretends one word is one token.
distribution  one probability for every possible next token; they add up to 1.
sampling      choosing the next token at random, weighted by those probabilities.
temperature   a number that sharpens (low) or flattens (high) the distribution.
top_k, top_p  two ways to cut the unlikely tail off before sampling.
seed          a number that fixes the sequence of "random" choices.
API version   a date sent with every Claude request (the anthropic-version
              header). It picks which set of API rules the request is held to.
flaky test    a test that sometimes passes and sometimes fails with no change.
property      something that must be true of every acceptable reply.
failure rate  the share of runs that go wrong, for example 1 in 40 (2.5%).
"""

import inspect
import json
import math
import random
import re
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    Script, chat, claude_client, claude_model, claude_request, current_provider,
    run_lesson, show,
)

DATA = Path(__file__).resolve().parent / "data"

# A TOY next-token table. Imagine the text so far is "The delivery will arrive".
# A real model gives every token in its vocabulary a raw score (a "logit");
# here are six candidate words with invented scores. Higher = more fitting.
DELIVERY_SCORES = {"tomorrow": 2.8, "on": 2.2, "soon": 1.9, "today": 1.4, "late": 0.6, "eventually": -0.5}

# A second toy table for step 5. The text so far is "The order was shipped on
# the". Nothing favours one date, so the scores are nearly level.
SHIP_DATE_SCORES = {"3rd": 1.0, "27th": 0.9, "14th": 0.9, "1st": 0.8, "22nd": 0.8, "9th": 0.7}

# The JSON Schema used in step 7. Every key is listed as required, and extra
# keys are forbidden with `additionalProperties: False`. Claude's structured
# outputs insist on that second part: every object in a schema must set it.
# Note what a schema can NOT say: "total equals the figure on the invoice", or
# even a numeric range (Claude's structured outputs do not support minimum and
# maximum). Checks on VALUES stay in your own code: see check_properties().
INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "due_date": {"type": "string", "description": "The payment due date as YYYY-MM-DD."},
        "total": {"type": "number"},
        "currency": {"type": "string", "enum": ["EUR", "GBP", "USD"]},
    },
    "required": ["invoice_number", "due_date", "total", "currency"],
    "additionalProperties": False,
}


def load_json(name: str) -> dict:
    with open(DATA / name, encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------- #
# The sampler, in plain Python
# --------------------------------------------------------------------------- #

def softmax(scores: dict, temperature: float) -> dict:
    """Turn raw scores into probabilities that add up to 1. ("Softmax" is the
    standard name for this conversion; real models use the same formula.)

    Each score is DIVIDED by the temperature first. A temperature below 1
    stretches the gaps between scores, so the favourite takes almost all of the
    probability. Above 1 the gaps shrink and the unlikely words gain ground.
    Temperature never changes the ORDER of the candidates, only how far apart
    they are."""
    if temperature == 0:
        # Dividing by zero is impossible, so temperature 0 is read as "always
        # take the highest score" (no dice at all).
        best = max(scores, key=scores.get)
        return {word: (1.0 if word == best else 0.0) for word in scores}
    scaled = {word: score / temperature for word, score in scores.items()}
    # exp() turns each score into a positive weight; a higher score gets a much
    # bigger weight. exp() grows very fast, so the highest score is subtracted
    # first: that keeps the numbers small and does not change the result.
    highest = max(scaled.values())
    weights = {word: math.exp(value - highest) for word, value in scaled.items()}
    total = sum(weights.values())
    return {word: weight / total for word, weight in weights.items()}


def keep_top_k(probabilities: dict, k: int) -> dict:
    """top_k: keep only the k most likely tokens, then rescale to add up to 1."""
    # Sort the (word, probability) pairs from most to least likely, keep k.
    kept = dict(sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:k])
    total = sum(kept.values())
    return {word: p / total for word, p in kept.items()}


def keep_top_p(probabilities: dict, p_limit: float) -> dict:
    """top_p: walk down from the most likely token and stop as soon as the
    tokens kept so far cover `p_limit` of the probability. Unlike top_k the
    number kept is not fixed: a confident distribution keeps few tokens, an
    unsure one keeps many."""
    kept, covered = {}, 0.0
    for word, p in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
        kept[word] = p
        covered += p
        if covered >= p_limit:
            break
    return {word: p / covered for word, p in kept.items()}


def sample(probabilities: dict, count: int, seed: int) -> list:
    """Draw `count` tokens at random, weighted by probability.

    `random.Random(seed)` is a dice roller that produces the SAME rolls for
    the same seed. That is all a seed is: it does not make the model more
    correct, it makes the luck repeatable."""
    dice = random.Random(seed)
    return dice.choices(list(probabilities), weights=list(probabilities.values()), k=count)


def percent(p: float) -> str:
    return f"{p * 100:5.1f}%"


# --------------------------------------------------------------------------- #
# Checks used by the tests in steps 4, 5 and 7
# --------------------------------------------------------------------------- #

def find_json(text: str):
    """Pull one JSON object out of a reply, or return None.

    Models often wrap JSON in a sentence or a code fence. Taking everything from
    the first "{" to the last "}" survives both. (Lesson 3.6 builds a sturdier
    parser; this is the smallest one that works here.)"""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        found = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def check_properties(text: str, reference: dict, allowed_currencies: list) -> list:
    """The property test. Returns a list of problems; an empty list is a pass.

    It never looks at wording, spacing or key order. It asks only what the code
    that USES the reply needs to be true."""
    data = find_json(text)
    if data is None:
        return ["no JSON object could be parsed from the reply"]
    missing = [key for key in reference if key not in data]
    if missing:
        return ["missing field: " + ", ".join(missing)]
    problems = []
    if str(data["invoice_number"]).strip() != reference["invoice_number"]:
        problems.append(f"invoice_number is {data['invoice_number']!r}")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(data["due_date"])):
        problems.append(f"due_date {data['due_date']!r} is not YYYY-MM-DD")
    elif data["due_date"] != reference["due_date"]:
        problems.append(f"due_date is {data['due_date']}, the invoice says {reference['due_date']}")
    try:
        # 243.6, 243.60 and "243.60" are all accepted: the VALUE must match the
        # reference to the cent, the way it is written may vary.
        if not abs(float(data["total"]) - reference["total"]) <= 0.005:
            problems.append(f"total is {data['total']}, the invoice says {reference['total']}")
    except (TypeError, ValueError):
        problems.append(f"total {data['total']!r} is not a number")
    if str(data["currency"]).upper() not in allowed_currencies:
        problems.append(f"currency {data['currency']!r} is not one of {allowed_currencies}")
    return problems


def first_difference(expected: str, actual: str) -> tuple:
    """Where two replies part ways: (character number, excerpt of each reply).

    Used only to explain a failure of the exact test. The caller prints the
    excerpts with repr(), so an invisible difference such as a line break
    shows up as the two characters backslash-n."""
    position = 0
    while position < min(len(expected), len(actual)) and expected[position] == actual[position]:
        position += 1
    start = max(0, position - 10)
    return position + 1, expected[start:position + 20], actual[start:position + 20]


def figures(text: str) -> set:
    """Every chunk of text that contains a digit: amounts, dates, ids."""
    chunks = re.findall(r"[A-Za-z0-9][A-Za-z0-9.-]*", text)
    return {chunk.strip(".-") for chunk in chunks if any(c.isdigit() for c in chunk)}


def predict(model_row: dict, api_version: str, sent: dict) -> tuple:
    """Predict what the Claude API answers when a request carries the sampling
    fields in `sent`. Returns (verdict, reason). The rules come from
    data/02_sampling_rules.json, which says where each one was read."""
    if not sent:
        return "accepted", "no sampling fields in the request"
    if api_version == "2026-10-21":
        return "HTTP 400", "this API version rejects the sampling fields on every model"
    if model_row["rule"] == "removed":
        return "HTTP 400", "this model removed the sampling fields; any value is rejected"
    if "temperature" in sent and "top_p" in sent:
        return "HTTP 400", "temperature and top_p together are an error; keep at most one"
    if model_row["rule"] == "default_only":
        for field, value in sent.items():
            if model_row["defaults"].get(field) != value:
                return "HTTP 400", f"only the default value is accepted; {field}={value} is not the recorded default"
        return "accepted", "the value equals the default, so sending it changes nothing"
    if not 0 <= sent.get("temperature", 0) <= 1:
        return "HTTP 400", "temperature must be between 0.0 and 1.0"
    return "accepted", "an older model on the earlier API version still takes it"


def one_line(text: str, limit: int = 110) -> str:
    """A reply squeezed onto one line for display. The real text is unchanged."""
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[:limit] + " ..."


def main() -> None:
    show.title("Lesson 1.2: Sampling and non-determinism")
    provider = current_provider()
    runs_data = load_json("02_invoice_runs.json")
    reference = runs_data["reference"]
    allowed = runs_data["allowed_currencies"]

    # ------------------------------------------------------------------ 1 --
    show.step("1. One step of generation: a probability for every next token")
    # A language model does not look up an answer. Given the text so far, it
    # computes a probability for every token that could come next, picks ONE,
    # appends it, and repeats until the reply is finished. The table shows one
    # such step at three temperatures. Read down a column: it adds up to 100%.
    show.say('Text so far: "The delivery will arrive". Six candidate next words (a toy table):')
    temperatures = (0.2, 1.0, 1.5)
    tables = {t: softmax(DELIVERY_SCORES, t) for t in temperatures}
    show.table(
        [[word, score] + [percent(tables[t][word]) for t in temperatures]
         for word, score in DELIVERY_SCORES.items()],
        ["next word", "raw score"] + [f"temp {t}" for t in temperatures],
    )
    show.say("""
        Low temperature: "tomorrow" takes almost everything. High temperature: the
        same ranking, but "late" and "eventually" now have a real chance.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Sampling: roll the dice 30 times at each temperature")
    # The model does not simply take the most likely token. It SAMPLES: a
    # token with 23% probability is chosen about 23 times in 100. This is why
    # two runs of one request can part ways at the first token and then drift
    # further apart, since every later token depends on the ones before it.
    for t in temperatures:
        draws = sample(tables[t], count=30, seed=7)
        print(f"  temperature {t}")
        for word in DELIVERY_SCORES:
            print(f"    {word:<11} {'#' * draws.count(word):<30} {draws.count(word)}")
    show.say("""
        Thirty draws only roughly follow the table: at 1.0 "soon" should come up about
        5 times in 30. Small samples are noisy. Keep that in mind for step 4.
    """)
    # top_k and top_p do a different job from temperature: they REMOVE the tail
    # instead of reshaping the whole distribution. Below, both are applied to the
    # temperature 1.0 column. A removed word can never be sampled.
    base = tables[1.0]
    cut_k, cut_p = keep_top_k(base, 3), keep_top_p(base, 0.9)
    show.table(
        [[word, percent(base[word]),
          percent(cut_k[word]) if word in cut_k else "removed",
          percent(cut_p[word]) if word in cut_p else "removed"] for word in base],
        ["next word", "temp 1.0", "top_k=3", "top_p=0.9"],
    )

    # ------------------------------------------------------------------ 3 --
    show.step("3. A real model: the same request, several times")
    # A local model served by Ollama still exposes these knobs, so here you can
    # turn them and watch a real model respond. `chat()` forwards
    # `temperature` (and `seed`) to Ollama and deliberately does NOT send them
    # to Claude, for the reason shown in step 6.
    ask = [{"role": "user", "content":
            "Write one short sentence that thanks a customer for their patience "
            "while their bike is being repaired."}]
    if provider == "claude":
        request = claude_request(ask, max_tokens=60, temperature=0.0, seed=7)
        show.data(request, "claude_request(ask, max_tokens=60, temperature=0.0, seed=7) would send")
        show.note("No temperature and no seed in it: the lab drops them for Claude. This "
                  "step is skipped here; run it without --provider claude to see it live.")
    else:
        if provider == "offline":
            show.note("Offline there is no sampler: the replies below are scripted to "
                      "show the usual pattern (illustrative, not a measurement).")
        scripted = {
            0.0: Script(["Thank you for your patience while we finish repairing your bike."]),
            1.0: Script([
                "Thanks so much for bearing with us while your bike is in the workshop.",
                "We really appreciate your patience while we get your bike back on the road.",
                "Thank you for waiting while our mechanics work on your bike.",
            ]),
        }
        distinct = {}                     # temperature -> how many different replies
        for temperature in (0.0, 1.0):
            replies = []
            for _ in range(3):
                reply = chat(ask, max_tokens=60, temperature=temperature, offline=scripted[temperature])
                # A small model can return nothing at all; say so instead of
                # printing a blank line.
                replies.append(one_line(reply.text, 300) or "(empty reply)")
            print(f"  temperature {temperature}")
            for number, text in enumerate(replies, 1):
                print(textwrap.fill(text, show.WIDTH, initial_indent=f"    run {number}: ",
                                    subsequent_indent=" " * 11))
            distinct[temperature] = len(set(replies))
            show.value("different replies", f"{distinct[temperature]} of {len(replies)}")
        # What to expect, and what NOT to conclude. At 0 the model takes the top
        # token at every step, so on one machine the runs usually match. That is
        # an observation, not a contract. A common explanation (general
        # background, not an Anthropic statement): a hosted model runs on many
        # machines, and a tiny difference in arithmetic between them can tip a
        # near-tie between two tokens. What Anthropic's migration guidance does
        # say plainly: temperature 0 never guaranteed identical output on the
        # Claude models that accepted it.
        if distinct[0.0] > 1:
            show.note("Temperature 0 gave different replies this time. That is the point "
                      "of this step: 'usually the same' is not 'always the same'.")
        if distinct[1.0] == 1:
            show.note("The temperature 1.0 runs happened to match this time. Short replies "
                      "leave little room to differ; run the lesson again.")
        show.say("""
            Temperature 0 usually repeats itself on one machine; that is not a
            guarantee. At 1.0 the wording usually changes from run to run. Different
            wording is not an error. What matters is whether each reply is ACCEPTABLE,
            and comparing strings cannot tell you that. Step 4 shows what can.
        """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Several answers to one extraction request, and two ways to test them")
    # The task: read a supplier invoice and return four fields as JSON. The
    # request is sent several times with NOTHING changed between runs, exactly
    # as a test suite would send it on several different days.
    invoice = runs_data["invoice_text"]
    extract = [{"role": "user", "content":
                "Extract the invoice number, the payment due date, the total due and the "
                "currency from this invoice. Answer as JSON with the keys invoice_number, "
                "due_date (YYYY-MM-DD), total (a number) and currency (three-letter code).\n\n"
                f"<invoice>\n{invoice}\n</invoice>"}]
    print(invoice)
    print()
    # max_tokens is a cap on the whole reply. On Claude the model's thinking
    # counts towards it too (lesson 1.3), so the cap needs more room there.
    reply_cap = 1024 if provider == "claude" else 200
    run_count = 3 if provider == "claude" else 5      # fewer paid calls on Claude
    script = Script(runs_data["correct_replies"])     # offline: five recorded replies
    replies = []
    for _ in range(run_count):
        reply = chat(extract, max_tokens=reply_cap, offline=script)
        if reply.stop_reason != "end_turn":
            # This request has no tools and no stop sequences, so anything but
            # "end_turn" means the reply is not a normal, finished answer: for
            # example cut off by the cap ("max_tokens") or declined ("refusal").
            # The tests below still run on it and report what is missing.
            show.note(f"One reply stopped with stop_reason={reply.stop_reason!r}; "
                      "it may be incomplete or empty.")
        replies.append(reply.text)

    # TEST A, the flaky one. A developer ran the request once, pasted the reply
    # into the test as the expected string, and saw the test pass.
    expected = replies[0]
    # TEST B, the property test: see check_properties() above.
    rows, reasons, exact_passes, property_passes = [], [], 0, 0
    for number, text in enumerate(replies, 1):
        exact_ok = text == expected
        problems = check_properties(text, reference, allowed)
        if exact_ok:
            exact_passes += 1
        if not problems:
            property_passes += 1
        rows.append([number, "pass" if exact_ok else "FAIL", "pass" if not problems else "FAIL",
                     one_line(text, 48)])
        reasons += [f"run {number}, test B: {problem}" for problem in problems]
    show.table(rows, ["run", "A exact text", "B properties", "reply (shortened)"])
    for reason in reasons:
        show.note(reason)
    # WHY did test A fail? Show the first place where a failing reply leaves the
    # expected string. It is usually something no user would ever notice: a line
    # break, a space, a trailing zero, a polite opening sentence.
    for number, text in enumerate(replies, 1):
        if text != expected:
            position, wanted, got = first_difference(expected, text)
            show.note(f"Why test A failed on run {number}: the text leaves run 1 at character {position}.")
            print(f"      run 1: {wanted!r}")
            print(f"      run {number}: {got!r}")
            break
    show.value("A pass rate", f"{exact_passes} of {run_count}")
    show.value("B pass rate", f"{property_passes} of {run_count}")
    # Run 1 always passes test A because test A was written FROM run 1. Had the
    # developer stopped there, the report would have said "works". One run is
    # luck. A pass rate over several runs is the smallest honest measurement.
    # The same holds when you compare two prompts or two models: a difference
    # of one case between two single runs is inside the noise, so never keep or
    # undo a change because of it. Lesson 7.3 measures that noise properly.
    # Five runs will also usually miss a failure that is rare; step 8 puts
    # numbers on that, and lesson 12.2 hunts such a failure in a whole system.
    if provider != "offline" and exact_passes == run_count:
        show.note("This time the model repeated itself exactly, so test A passed. That "
                  "is luck, not a guarantee: run again, or compare with --offline.")
    if provider != "offline" and property_passes < run_count:
        show.note("Test B failed on a live reply, and it says WHAT is wrong. Test A "
                  "can only ever say 'different'.")

    # A property test must also FAIL when the answer is wrong. This recorded
    # reply is tidy JSON, but it reports the subtotal (before tax) as the total.
    wrong = runs_data["wrong_reply"]
    show.say("A recorded wrong reply (illustrative), put through both tests:")
    show.block({"type": "text", "text": wrong})
    # Test A does fail it, but look at what that verdict is worth: in the table
    # above it gave the same "FAIL" to replies that were perfectly good. A test
    # that fails for good and bad replies alike tells you nothing. Test B fails
    # here for the one reason that matters, and names it.
    if wrong == expected:
        verdict_a = "pass"
    elif exact_passes < run_count:
        verdict_a = "FAIL (the same verdict it gave to other replies above)"
    else:
        verdict_a = "FAIL"
    show.value("A exact text", verdict_a)
    wrong_problems = check_properties(wrong, reference, allowed)
    show.value("B properties", "FAIL: " + "; ".join(wrong_problems) if wrong_problems else "pass")
    # Properties cover what code can check: it parses, a field exists, a value
    # is in range or equals a reference. When MEANING must be judged ("is this
    # summary faithful?"), use an evaluation graded by a model: lessons 7.1, 7.2.

    # ------------------------------------------------------------------ 5 --
    show.step("5. Fluent is not the same as true")
    # The sampler always returns a token. When one continuation is clearly
    # best (step 1) that is a strength. When the model has nothing to go on,
    # the distribution is nearly level, and the sampler STILL returns a token
    # that reads just as smoothly. The reader sees only the chosen word, never
    # how level the table was. Fluency and fabrication are one mechanism.
    level = softmax(SHIP_DATE_SCORES, 1.0)
    show.say('Text so far: "The order was shipped on the". A toy table with no clear favourite:')
    show.value("most likely word", f"{max(level, key=level.get)} at {percent(max(level.values())).strip()}")
    show.value("five samples", ", ".join(sample(level, count=5, seed=3)))
    show.say("""
        Each sample would read as a confident fact ("shipped on the 27th"). None of
        them rests on anything, and nothing in the text says so.
    """)
    # Invented detail gathers where text is most specific: names, dates,
    # figures, citations, links, quotations. Those are the places where many
    # continuations look equally plausible. So the more precise a claim, the
    # more it needs a check or a source. A crude automatic check: every figure
    # in the answer must appear in the document the answer is supposed to rest on.
    answer = runs_data["unsupported_answer"]
    show.say(f"A recorded answer (illustrative) to: {runs_data['unsupported_question']}")
    show.block({"type": "text", "text": answer})
    show.value("figures not in the invoice", ", ".join(sorted(figures(answer) - figures(invoice))))
    # Limits of this check: it cannot see an invented NAME, it cannot tell that
    # a real figure was used in the wrong place (the subtotal in step 4), and a
    # correct date rewritten as 2026-04-02 would trip it. Lesson 3.7 does this
    # properly, with answers that cite the passages they rest on.

    # ------------------------------------------------------------------ 6 --
    show.step("6. Which requests does the Claude API reject?")
    # On Claude the sampling knobs have been withdrawn in stages. The newest
    # models reject them (some still accept the default value on the older API
    # version, which changes nothing), and the current API version rejects them
    # on every model.
    # The linter below predicts the answer for seven requests from a small table.
    # "HTTP 400" is the status code for "your request is invalid".
    rules = load_json("02_sampling_rules.json")
    model_rows = {row["model"]: row for row in rules["models"]}
    # The answer depends on two things: the model, and the API version (the
    # date in the anthropic-version header). Pinning the version lets old code
    # keep working while new rules ship under a newer date.
    for version, meaning in rules["api_versions"].items():
        show.note(f"API version {version}: {meaning}")
    show.table([[row["model"], row["generation"], row["rule"]] for row in rules["models"]],
               ["model", "generation", "sampling fields on API version 2023-06-01"])
    for name, meaning in rules["rules"].items():
        show.note(f"{name}: {meaning}")
    for row in rules["models"]:
        if "note" in row:
            show.note(f"{row['model']}: {row['note']}")
    print()
    cases = [
        ("claude-opus-5-5", "2023-06-01", {"temperature": 0}),
        ("claude-sonnet-4-6", "2023-06-01", {"temperature": 0.7}),
        ("claude-sonnet-4-6", "2023-06-01", {"temperature": 0.7, "top_p": 0.9}),
        ("claude-sonnet-4-6", "2026-10-21", {"temperature": 0.7}),
        ("claude-haiku-5-5", "2023-06-01", {"temperature": 0}),
        ("claude-haiku-5-5", "2023-06-01", {"temperature": 1}),
        ("claude-opus-5-5", "2026-10-21", {}),
    ]
    for number, (model, api_version, sent) in enumerate(cases, 1):
        verdict, reason = predict(model_rows[model], api_version, sent)
        fields = ", ".join(f"{k}={v}" for k, v in sent.items()) or "no sampling fields"
        print(f"  {number}. {model}, API version {api_version}, sends {fields}")
        print(f"       -> {verdict}: {reason}")
    print()
    # The official Python SDK went one step further. From version 1.0 on,
    # `messages.create()` has no temperature, top_p or top_k argument at all, so
    # passing one fails in Python (TypeError) before anything is sent. From
    # version 2.0 on the SDK also sends API version 2026-10-21 by default, so
    # the rule in case 4 above applies to every model. A 400 from the API is what you get when the field still reaches
    # it: raw HTTP, an older SDK, a library in between, or `extra_body`.
    try:
        import anthropic
        arguments = inspect.signature(anthropic.resources.messages.Messages.create).parameters
        present = [name for name in rules["sampling_fields"] if name in arguments]
        show.value("installed anthropic SDK", anthropic.__version__)
        show.value("sampling arguments", ", ".join(present) or "none (create() does not have them)")
    except ImportError:
        show.note("The anthropic package is not installed in this Python, so the SDK "
                  "check is skipped (pip install anthropic to see it).")

    probe = [{"role": "user", "content": "Reply with the single word: ok"}]
    if provider == "claude":
        # Live proof, on the Claude back end only. The first call is stopped by
        # the SDK. The second puts the field into the request body by the side
        # door (`extra_body`), and the API answers 400 instead of a reply.
        import anthropic
        client = claude_client()
        for label, options in (("temperature=0.2", {"temperature": 0.2}),
                               ("extra_body={'temperature': 0.2}", {"extra_body": {"temperature": 0.2}})):
            try:
                client.messages.create(model=claude_model(), max_tokens=50, messages=probe, **options)
                outcome = "accepted (not expected: check the model and SDK version)"
            except TypeError as error:
                outcome = f"stopped by the SDK, nothing sent. TypeError: {error}"
            except anthropic.BadRequestError as error:
                outcome = f"rejected by the API with HTTP {error.status_code}: {one_line(str(error.message), 160)}"
            except anthropic.APIError as error:
                outcome = f"could not be tested ({type(error).__name__})"
            print(f"  messages.create(..., {label})")
            show.note(outcome)
    else:
        # Not on the Claude back end: show the shape instead of sending it. An
        # API error is a small JSON object. `error.type` is the machine-readable
        # part (some errors also carry `error.details.error_code`); `message` is
        # for a person and its wording can change, so code must branch on the
        # status, the type or the code, never on the message text.
        show.data({"model": "claude-opus-5-5", "max_tokens": 50, "temperature": 0.2, "messages": probe},
                  "A request body the API rejects (a sampling field on claude-opus-5-5, as in case 1)")
        show.data({"type": "error",
                   "error": {"type": "invalid_request_error",
                             "message": "(a sentence for a person; wording not quoted here)"},
                   "request_id": "req_..."},
                  "Shape of the answer, HTTP status 400 (illustrative, not a recorded reply)")
        show.note("In Python the SDK raises anthropic.BadRequestError for a 400. With "
                  "--provider claude this step sends such a request and prints the real answer.")
    show.say("The fix is always the same: delete the field. Do not replace it with anything.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Steering without sampling knobs")
    # What replaces temperature=0? Nothing makes output identical. Instead you
    # narrow what a reply is ALLOWED to be, with four tools:
    #   instructions       say exactly what you want and what to leave out;
    #   examples           one worked example pins the format better than prose;
    #   structured output  a JSON Schema the reply must match. The format stops
    #                      varying; the VALUES can still be wrong, so keep the
    #                      property test. Claude: output_config.format. Ollama:
    #                      the `format` field. chat(output_schema=...) does both;
    #   effort             how much work Claude puts in (lesson 1.3). It trades
    #                      thoroughness for cost; it is not a randomness dial.
    # One old trick is gone as well: "prefill", ending the messages with a
    # half-written assistant turn such as "{" for the model to continue. Current
    # Claude models answer that with a 400. Structured output replaces it.
    system = (
        "You extract data from supplier invoices for a bicycle workshop. Reply with "
        "one JSON object and nothing else. Use the total that includes tax.\n"
        "Example of a reply:\n"
        '{"invoice_number": "INV-0001", "due_date": "2026-01-31", "total": 99.5, "currency": "GBP"}'
    )
    show.say("The system prompt: an instruction, a rule about the total, and one example.")
    show.block({"type": "text", "text": system})
    options = {"system": system, "output_schema": INVOICE_SCHEMA, "effort": "low"}
    request = claude_request(extract, max_tokens=1024, **options)
    # Three long values are swapped for a label so the SHAPE is easy to read.
    request["system"] = "[the system prompt above]"
    request["messages"] = "[the invoice message from step 4]"
    request["output_config"]["format"]["schema"] = "[INVOICE_SCHEMA, defined at the top of this file]"
    show.data(request, "The Claude request (no temperature, top_p or top_k anywhere)")
    steered = chat(extract, max_tokens=reply_cap, offline=runs_data["correct_replies"][0], **options)
    show.reply(steered, label="steered reply")
    problems = check_properties(steered.text, reference, allowed)
    show.value("B properties", "FAIL" if problems else "pass")
    for problem in problems:
        show.note(problem)
    if problems and provider != "offline":
        show.note("A schema fixes the format, not the facts. That is why the property "
                  "test stays even when structured output is on.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. A rare failure: how many runs to see it, how many to trust a fix")
    # Step 4 used five runs. That will usually show a failure that happens in one
    # run of three, and will usually miss one that happens in one run of forty.
    # If each run fails independently with probability p, the chance that n runs
    # ALL come out clean is (1 - p) ** n. To have a 95% chance of seeing the
    # failure at least once, that all-clean chance must fall to 5%:
    #     n = ln(0.05) / ln(1 - p)        (rounded up)
    # By hand for p = 1/40: ln(0.05) = -2.996, ln(0.975) = -0.02532, and the
    # one divided by the other is 118.3, so 119 runs.
    # "Independently" means: the same request, a fresh attempt each time, and
    # nothing carried over from one run to the next.
    def runs_needed(rate: float, chance: float = 0.95) -> int:
        return math.ceil(math.log(1 - chance) / math.log(1 - rate))

    rare = 1 / 40
    show.say("""
        If a failure hits each run with the same chance, how many runs give you a 95%
        chance of seeing it at least once? And how often would five runs miss it?
    """)
    show.table(
        [[f"1 in {round(1 / r)}", runs_needed(r), f"{(1 - r) ** 5 * 100:.0f}%"]
         for r in (1 / 3, 1 / 10, rare, 1 / 400)],
        ["failure rate", "runs to see it (95%)", "chance 5 runs all look clean"],
    )
    # Check the formula with the sampler from step 2: a "reply" that is bad with
    # probability 1/40. For each batch size, 300 batches are drawn, and a batch
    # "sees" the failure if it holds at least one bad reply. The share of batches
    # that see it should land near 1 - (1 - p) ** n, give or take a few points.
    reply_odds = {"ok": 1 - rare, "bad": rare}
    batches = 300
    rows = []
    for size in (5, 40, runs_needed(rare)):
        seen = sum("bad" in sample(reply_odds, count=size, seed=1000 + b) for b in range(batches))
        rows.append([size, f"{(1 - (1 - rare) ** size) * 100:.0f}%",
                     f"{seen} of {batches} ({seen / batches * 100:.0f}%)"])
    show.say("A check with simulated draws (toy dice, not a measurement of any model), "
             "for a failure of 1 in 40:")
    show.table(rows, ["runs in a batch", "formula", "batches that saw the failure"])
    # Forty runs for a 1-in-40 failure feels like enough, and misses it about one
    # time in three.
    #
    # The same n answers the opposite question. Suppose all n runs after a fix
    # are clean. If the failure rate were still p or higher, a clean row that
    # long would turn up at most 5% of the time. That is what "below p, with 95%
    # confidence" means. It never proves that the rate is zero.
    show.say(f"""
        After a fix, read the table the other way. {runs_needed(rare)} clean runs in a row let you
        say "below 1 in 40" with 95% confidence; "below 1 in 400" takes {runs_needed(1 / 400)}. No
        number of clean runs proves "never". Ten clean runs prove very little: with no fix
        at all, a failure of 1 in 40 stays hidden for ten runs {(1 - rare) ** 10 * 100:.0f}% of the time.
    """)
    show.note("When that many runs cost too much, add a guard: a check in code, like the "
              "property test in step 4, that stops the bad reply when it happens. Lesson "
              "12.2 reproduces such a failure and decides when to stop chasing it.")

    show.takeaways([
        "A model samples each token from a probability distribution. Variation between "
        "runs is how generation works, not a defect to configure away.",
        "Temperature reshapes the distribution; top_k and top_p cut its tail; a seed "
        "repeats the dice. Even temperature 0 never guaranteed identical output.",
        "Current Claude models reject temperature, top_p and top_k (at most the default "
        "value gets through on the older API version), and the current API version rejects "
        "them on every model with a 400. Delete them and steer with instructions, examples, "
        "structured output and effort.",
        "Fluent text and invented detail come from the same sampler. Check the specifics: "
        "names, dates, figures, citations.",
        "Test the properties that must hold, never the exact text, and repeat the run "
        "before you believe a pass or a fail. A failure of 1 in 40 takes 119 runs for a "
        "95% chance of seeing it, and 119 clean runs before you may say it is rarer than that.",
    ])

    # TRY THIS
    # --------
    # 1. In step 2 change seed=7 to another number: the bars move, the
    #    probabilities do not. Then add 0 to `temperatures` and see one bar of 30.
    # 2. On the local model, add seed=7 to the chat() call in step 3. The three
    #    replies at temperature 1.0 should now match each other: same dice, same
    #    text. (The Claude Messages API has no seed parameter, so chat() sends none.)
    # 3. Edit "total" in data/02_invoice_runs.json -> "reference" to 203.00 and
    #    run with --offline: the five correct replies now fail test B and the
    #    "wrong" reply passes. A property test is only as good as its reference.
    # 4. Add a property of your own to check_properties(), for example "the
    #    invoice number starts with INV-", and decide whether a reply that
    #    breaks it should block a release.


if __name__ == "__main__":
    run_lesson(main)
