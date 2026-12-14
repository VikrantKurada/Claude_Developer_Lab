"""
Lesson 7.6: Field guide I - hallucination, format drift and inconsistency

WHAT YOU WILL LEARN
-------------------
* How to name three failures of the reply itself from evidence: hallucination
  (claims the supplied text does not support), format drift (the reply has the
  wrong shape) and inconsistency (the same input gets different answers).
* How to tell each one apart from its look-alike outside the model: context
  that never reached the request, a reply cut off by the token limit, a parser
  that is too strict.
* The fix that removes each cause, and why "add more words to the prompt" is
  rarely it.
* How to measure inconsistency: repeats, agreement rate and flips per case.

WHY IT MATTERS
--------------
"The model got it wrong" is not a diagnosis. A support bot that invents a
warranty period, an extraction job that stores half its tickets as errors, and
a router that sends the same ticket to two different teams on two different
days are three different problems with three different fixes. Teams that skip
the naming step reword the prompt, ship, and see the failure come back in a new
form. Naming the failure first tells you which piece is missing: a source, a
shape constraint, or a rule that removes ambiguity.

HOW TO RUN
----------
    python run.py 7.6                    answered by your local Ollama model
    python run.py 7.6 --offline          scripted and recorded replies, same every run
    python run.py 7.6 --provider claude  answered by Claude (optional setup)

WORDS USED
----------
trace            the record of one model call: the exact request sent, the
                 reply, its stop_reason. Lesson 7.5 builds traces and uses them
                 to locate a failure in the integration layer or the output.
stop_reason      the field on every reply that says why generation stopped:
                 end_turn (finished), max_tokens (hit the max_tokens length
                 limit set in the request), refusal (declined), and others.
grounding        resting every claim on the supplied documents.
hallucination    a fluent claim the supplied documents do not support.
format drift     replies that leave the agreed shape: a fence round the JSON,
                 a sentence in front, an extra key, a label in the wrong case.
inconsistency    different answers to the same input across runs, or two
                 different values for the same thing inside one reply.
agreement rate   share of repeats that gave the most common answer.
look-alike       a failure with the same symptom but a different cause.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402

from lab import (Script, chat, claude_model, claude_request, current_provider,  # noqa: E402
                 pricing, run_lesson, show, text_of)

DATA = Path(__file__).resolve().parent / "data"


def load(name: str) -> dict:
    with open(DATA / name, encoding="utf-8") as handle:
        return json.load(handle)


# ============================================================================
# The checks. Each is a few lines of plain Python, so the evidence behind a
# diagnosis can be read, not just believed.
# ============================================================================

def squash(text: str) -> str:
    """Lower case, single spaces: so a comparison ignores line breaks."""
    return " ".join(text.split()).lower()


def request_text(request: dict) -> str:
    """Everything the model could read: system prompt plus all message text."""
    return (request.get("system") or "") + "\n" + "\n".join(
        text_of(message.get("content")) for message in request["messages"])


def context_reached_model(request: dict, context: str) -> bool:
    # The integration check from lesson 7.5, in one line: is the document we
    # meant to send actually inside the request we did send? If not, the model
    # answered from memory, and no prompt wording can fix that.
    return squash(context) in squash(request_text(request))


# A "specific" is a number (with an optional unit) or a quoted passage. These
# are what hallucinations are made of: precise-looking details that make a
# claim sound checked. NUMBER (a regular expression, a text pattern) matches
# "18-month", "4.4" or "$84"; the unit is captured only for display. QUOTED
# matches 12 or more characters between straight or curly double quotes.
NUMBER = re.compile(r"\$?(\d+(?:\.\d+)*)[- ]?(months?|years?|days?|weeks?|%)?")
QUOTED = re.compile("[\"\u201c]([^\"\u201c\u201d]{12,})[\"\u201d]")


def unsupported_specifics(answer: str, context: str) -> list[str]:
    """Specifics in the answer that cannot be found in the supplied context.

    A cheap grounding check: every number and every quotation in the answer
    must be traceable to the documents. It catches invented numbers, dates,
    section references and misquotes. It does NOT catch an unsupported claim
    with no specifics in it ("refurbished bikes are covered"), nor a real number
    attached to the wrong thing ("refurbished bikes get 24 months": 24 is in
    the policy, but for new bikes). For those you need citations (lesson 3.7)
    or a calibrated judge (lesson 7.2)."""
    found = []
    for match in NUMBER.finditer(answer):
        # Look for the bare number in the context. (?<![\d.]) means "not
        # right after a digit or a dot" and (?!\d) "not right before a digit",
        # so "3" does not count as found inside "4.3" or "30".
        pattern = r"(?<![\d.])" + re.escape(match.group(1)) + r"(?!\d)"
        if not re.search(pattern, context):
            found.append(match.group(0).strip())
    for match in QUOTED.finditer(answer):
        if squash(match.group(1)) not in squash(context):
            found.append('quote "' + match.group(1)[:50] + '..."')
    return found


# The output contract for the extraction task in steps 4-7.
KEYS = ["order_id", "issue", "urgent"]
ISSUES = ["brakes", "gears", "wheel", "other"]


# json.loads() insists that the WHOLE text is one JSON value, so a code fence
# or a sentence around a correct object makes it fail. The standard library
# also has raw_decode(text, index): it reads ONE JSON value starting at
# `index` and returns (value, index where the value ended), leaving whatever
# follows alone. Started at the first "{", it finds an object inside a fence
# or after a sentence with no hand-written brace matching.
DECODER = json.JSONDecoder()


def split_reply(text: str) -> dict:
    """Split a reply into: text before the object, the object, text after it.

    Nothing is repaired here; the pieces are just reported. "value" is None
    when there is no "{" at all or when what starts there is not valid JSON
    ("error" then says why, in json's own words)."""
    stripped = text.strip()
    start = stripped.find("{")
    if start < 0:
        return {"before": stripped, "value": None, "after": "", "error": "no JSON object in the reply"}
    try:
        value, end = DECODER.raw_decode(stripped, start)
    except ValueError as error:
        # str(error) looks like "Expecting ',' delimiter: line 1 column 9 (char 8)";
        # the part before the first colon is the readable reason.
        return {"before": stripped[:start], "value": None, "after": "", "error": str(error).split(":")[0]}
    return {"before": stripped[:start], "value": value, "after": stripped[end:].strip(), "error": None}


def contract_problem(value: dict) -> str | None:
    """What is wrong with a decoded object under the contract, or None."""
    extra = sorted(set(value) - set(KEYS))
    if extra:
        return "extra key " + ", ".join(extra)
    if set(value) != set(KEYS):
        return "missing keys"
    issue = value["issue"]
    if issue not in ISSUES:
        if str(issue).lower() in ISSUES:
            return "inconsistent casing: " + str(issue)
        return "label outside the set: " + str(issue)
    if not isinstance(value["order_id"], str) or not isinstance(value["urgent"], bool):
        return "wrong value type"
    return None


def wrappers(parts: dict) -> list[str]:
    """Name the text around a decoded object. A closing fence alone after
    the object is part of the fence, not extra text."""
    found = []
    if parts["before"].startswith("```"):
        found.append("JSON inside a code fence")
    elif parts["before"]:
        found.append("text before the JSON")
    if parts["after"] not in ("", "```"):
        found.append("text after the JSON")
    return found


def drift_signature(text: str) -> str:
    """Name the way a reply left the agreed shape, or "clean".

    Each name is a signature from the field guide. Naming the shape, rather
    than just "parse failed", tells you what the prompt is missing. A reply
    can drift in two ways at once (a fence AND an extra key), so the names
    are joined with " + "."""
    parts = split_reply(text)
    if parts["value"] is None:
        if "{" not in text:
            return "a sentence, no JSON"
        if parts["before"]:
            return "text before broken JSON"
        # {'order_id': ...} is how Python prints a dict, not JSON.
        return "single quotes (not JSON)" if re.match(r"\{\s*'", text.strip()) else "broken JSON"
    names = wrappers(parts)
    problem = contract_problem(parts["value"])
    if problem:
        names.append(problem)
    return " + ".join(names) or "clean"


# How each wrapper name reads once the parser below has stepped over it.
REPAIRS = {"JSON inside a code fence": "removed code fence",
           "text before the JSON": "skipped text before the object",
           "text after the JSON": "ignored text after the object"}


def parse_defensively(text: str, stop_reason: str) -> dict:
    """Parse an extraction reply without ever guessing.

    Returns {"ok": True, "value": ..., "repairs": [...]} or
            {"ok": False, "error": <kind>, "detail": <why>}.
    The order matters: stop_reason first, JSON second, contract last. A typed
    error ("truncated", "no_json", "not_json", "off_contract") is something
    the caller can act on; a silently repaired guess is a wrong record in your
    database. Lesson 3.6 builds the full pipeline with repair requests."""
    if stop_reason == "max_tokens":
        return {"ok": False, "error": "truncated", "detail": "cut off by max_tokens"}
    if stop_reason == "refusal":
        return {"ok": False, "error": "refused", "detail": "the request was declined"}
    parts = split_reply(text)
    if parts["value"] is None:
        # Single quotes, True instead of true... We could "fix" these with
        # string replacement, but that is guessing, and a guess that also
        # rewrites an apostrophe inside a value corrupts data silently.
        kind = "no_json" if "{" not in text else "not_json"
        return {"ok": False, "error": kind, "detail": parts["error"]}
    problem = contract_problem(parts["value"])
    if problem:
        return {"ok": False, "error": "off_contract", "detail": problem}
    # The only "repairs" are skipping text around a valid object. They are
    # listed, not hidden, so a rising count shows up in your logs.
    repairs = [REPAIRS[name] for name in wrappers(parts)]
    return {"ok": True, "value": parts["value"], "repairs": repairs}


LABELS = ["billing", "account", "technical"]


def normalise_label(text: str) -> str:
    """Accept "Billing." as billing, but not a sentence that mentions billing."""
    cleaned = text.strip().strip("*`'\".").strip().lower()
    return cleaned if cleaned in LABELS else "(not a bare label)"


def verdict(name: str, layer: str, evidence: list[str], fix: str) -> dict:
    return {"name": name, "layer": layer, "evidence": evidence, "fix": fix}


def diagnose(runs: list[dict], context: str | None = None, contract: bool = False,
             labels: list[str] | None = None) -> dict:
    """Name the failure in one or more runs of a request, from evidence only.

    runs     each {"request", "text", "stop_reason"} and, for labels, "answer"
    context  the documents the answer must rest on, if any
    contract True when the reply must follow the extraction JSON contract
    labels   the allowed answers, when the reply must be one bare label

    The ORDER of the checks is the lesson. Cheap, certain, outside-the-model
    causes are ruled out before anyone blames the wording of the reply."""
    # 1. Why did it stop? A cut-off reply looks like broken JSON or a missing
    #    conclusion. It is not drift; it is a budget (token_limit() below
    #    explains why a tight limit can cause it on Claude).
    for number, run in enumerate(runs, 1):
        if run["stop_reason"] == "max_tokens":
            return verdict("truncation (not format drift)", "request settings",
                           [f"run {number}: stop_reason=max_tokens"],
                           "Raise max_tokens and run again. Do not reword the prompt.")
        if run["stop_reason"] == "refusal":
            return verdict("refusal", "model output (safety)",
                           [f"run {number}: stop_reason=refusal"], "See lesson 7.7.")
    # 2. Did the documents reach the model? Same symptom as a hallucination,
    #    opposite cause: the integration layer dropped the context.
    if context is not None:
        for number, run in enumerate(runs, 1):
            if not context_reached_model(run["request"], context):
                return verdict("context never reached the model", "integration layer",
                               [f"run {number}: the policy text is not in the request"],
                               "Fix the code that builds the request (retrieval, "
                               "template). The prompt wording is not the problem.")
    # 3. Repeats. Only runs of an IDENTICAL request can be compared: different
    #    answers to different inputs are expected. Different answers to the
    #    same input is inconsistency, by definition. (Runs over different
    #    inputs are a batch; only the shape and grounding checks apply.)
    first = json.dumps(runs[0]["request"], sort_keys=True)
    identical = all(json.dumps(run["request"], sort_keys=True) == first for run in runs)
    if len(runs) > 1 and identical:
        answers = Counter(run.get("answer", squash(run["text"])) for run in runs)
        if len(answers) > 1:
            return verdict("inconsistency", "model output (prompt leaves room)",
                           [f"{len(runs)} identical requests gave {dict(answers)}"],
                           "Closed label set, a tie-break rule, an example of the "
                           "ambiguous kind; then measure again with repeats.")
    # 4. Shape. Only after 1-3, because a truncated reply also fails to parse.
    if contract:
        shapes = [drift_signature(run["text"]) for run in runs]
        bad = [shape for shape in shapes if shape != "clean"]
        if bad:
            return verdict("format drift", "model output",
                           [f"{len(bad)} of {len(runs)} off-contract: {sorted(set(bad))}"],
                           "An output constraint plus one or two examples; structured "
                           "outputs on Claude; a defensive parser behind both.")
    if labels is not None:
        off = [run["text"].strip()[:40] for run in runs if run.get("answer") not in labels]
        if off:
            return verdict("format drift", "model output",
                           [f"{len(off)} of {len(runs)} replies are not a bare label, e.g. {off[0]!r}"],
                           "A closed label set, 'reply with only the label', one example.")
    # 5. Grounding. Every specific must be traceable to the documents.
    if context is not None:
        missing = [item for run in runs for item in unsupported_specifics(run["text"], context)]
        if missing:
            return verdict("hallucination", "model output",
                           [f"not in the supplied text: {missing}"],
                           "Permit 'the documents do not say', answer only from them, "
                           "quote first; compare several runs.")
    return verdict("no failure found by these checks", "-",
                   ["passing these checks is not proof the answer is right"],
                   "Keep the case in your eval set (lessons 7.1 and 7.4).")


def print_verdict(result: dict) -> None:
    show.value("NAME", result["name"])
    show.value("LAYER", result["layer"])
    for line in result["evidence"]:
        show.value("EVIDENCE", line)
    show.value("FIX", result["fix"])


def order_id(ticket: str) -> str:
    """The work order id in a ticket, for table labels."""
    found = re.search(r"WO-\d+", ticket)
    return found.group(0) if found else "?"


def token_limit(answer_tokens: int) -> int:
    """max_tokens for a reply of about `answer_tokens`, on the current back end.

    On current Claude models thinking is on by default (always on for Opus
    5.5, the lab's default), and max_tokens caps thinking PLUS the reply. A
    limit sized only for a one-word label could be used up by thinking and
    end in stop_reason=max_tokens: the truncation look-alike from step 4,
    caused by our own settings. So on Claude we leave room for thinking. A
    local model without thinking needs only the answer's room, and a small
    limit keeps a rambling reply short. max_tokens is a ceiling, not a charge:
    you pay for the tokens actually produced."""
    if current_provider() == "claude":
        return answer_tokens + 1024
    return answer_tokens


def one_run(request: dict, offline, max_tokens: int, **options) -> dict:
    """Send a request dict through chat() and keep it with its reply (a trace).
    Extra keyword options (temperature=, output_schema=) go straight to chat()."""
    reply = chat(request["messages"], system=request["system"], max_tokens=max_tokens,
                 offline=offline, **options)
    return {"request": request, "text": reply.text, "stop_reason": reply.stop_reason}


def main() -> None:
    show.title("Lesson 7.6: Field guide I - hallucination, format drift, inconsistency")
    warranty = load("06_warranty_case.json")
    drift = load("06_format_drift_runs.json")
    repeats = load("06_inconsistency_runs.json")

    # ------------------------------------------------------------------ 1 --
    show.step("1. Name the failure before you touch the prompt")
    # Every reproduction below is read in the same order:
    #   SYMPTOM -> TRACE EVIDENCE -> NAME -> LAYER -> FIX -> RE-RUN.
    # `diagnose()` above does the middle part in code. Its check order is the
    # habit to learn: stop_reason, then "did the inputs arrive", then
    # comparisons across runs, then shape, then grounding.
    # Why name it before rewording: the name points at the missing piece.
    #   hallucination  -> a source, and permission to say "not covered"
    #   format drift   -> an output constraint and an example
    #   inconsistency  -> a rule that removes the ambiguity
    # "Add more words" supplies none of these, which is why it rarely works.
    show.value("back end", current_provider())
    show.table([("1", "stop_reason", "truncation, refusal"),
                ("2", "context in the request?", "integration look-alike"),
                ("3", "identical repeats agree?", "inconsistency"),
                ("4", "reply matches the contract?", "format drift"),
                ("5", "specifics traceable to sources?", "hallucination")],
               ["order", "check", "names it finds"])

    # Steps 3, 5, 7 and 8 send live requests: 15 on Claude, each with room for
    # thinking, so the ceiling is about $0.33 on the default model. Ask first.
    # A "no" (or an unattended run) replays the scripted replies instead, so
    # the lesson still runs to the end. Input is a few hundred tokens a call
    # and left out of the estimate; output (thinking included) dominates.
    replay = None
    if current_provider() == "claude":
        calls = 5 + len(repeats["scripted_before"]) + len(repeats["scripted_after"])
        ceiling = (2 * token_limit(200) + 2 * token_limit(150) + 1024
                   + (calls - 5) * token_limit(20))
        price = pricing.MODELS.get(claude_model())
        cost = (f"output at most about ${ceiling * price.output / 1_000_000:.2f} at list price"
                if price else "check your model's price")
        if not show.confirm(f"{calls} short requests to {claude_model()} (steps 3, 5, 7, 8), "
                            f"{cost} - send them?"):
            replay = "offline"
            show.note("Replaying the scripted replies instead; step 7 shows its request "
                      "without sending it.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Hallucination: a recorded trace, then its look-alike")
    # The policy is invented on purpose. For a real, well-known subject a model
    # can answer from memory, so a test could pass without the documents doing
    # any work. A made-up shop policy can only be answered from the text sent.
    policy = warranty["policy"]
    show.value("question", warranty["question"])
    trace = warranty["invented_trace"]
    show.value("SYMPTOM", trace["reply"]["text"])
    show.note("Recorded example, illustrative. The policy covers NEW bikes only.")
    # Hallucination signatures to look for: a plausible claim the context does
    # not support, invented specifics (numbers, dates, section references), a
    # confident tone where the source is silent, and, in agents, a claimed
    # action that never happened ("I have emailed the customer").
    print_verdict(diagnose([{"request": trace["request"], **trace["reply"]}], context=policy))

    # The look-alike: the same kind of answer, but this time the template
    # placeholder {policy_text} was never filled in, so the model saw no policy
    # at all. Calling this a hallucination and adding "only use the documents"
    # to the prompt would change nothing: there were no documents.
    memory = warranty["from_memory_trace"]
    show.value("SYMPTOM", memory["reply"]["text"])
    print_verdict(diagnose([{"request": memory["request"], **memory["reply"]}], context=policy))
    # Here one fixed policy is sent, so one text serves both checks. With a
    # retriever in front they need different texts. Check 2 needs the passage
    # that HOLDS the answer: call context_reached_model() with it first. (The
    # chunks that were sent are in the request by definition, so they always
    # pass.) Check 5 needs ALL the text that was sent: give diagnose() that as
    # the context, or a number from a second passage looks invented.
    show.note("If a retriever (code that searches the documents and sends only the best "
              "matches) picks the text, check first that the passage holding the answer was "
              "sent. If it was not, or no such passage exists, lesson 10.7 finds the stage "
              "that failed. Lesson 13.3 scores retriever and answers over a whole set.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Hallucination, live: the fix is permission and sources")
    # The fixes from the official guide on reducing hallucinations, three of
    # which go into the prompt below:
    #   * allow the model to say the documents do not cover it;
    #   * restrict it to the supplied documents, not general knowledge;
    #   * quote first, then answer (the guide gives it for long documents,
    #     over about 20k tokens; it is used here on a short one so the reply
    #     shows which sentence it rests on);
    #   * verify with citations: find a supporting quote for each claim and
    #     retract any claim without one (lesson 3.7 uses Claude's citations);
    #   * best-of-N: run the same prompt several times; answers that disagree
    #     mark the weak spots. A second answer is a signal, not an authority.
    # The guide is explicit that these reduce hallucinations; they do not
    # eliminate them. So the check stays in place after the fix.
    user = {"role": "user", "content": f"<policy>\n{policy}\n</policy>\n\nQuestion: {warranty['question']}"}
    base = trace["request"]["system"]
    grounded = base + (
        "\nRules:\n1. Answer only from the policy text. Do not use general knowledge.\n"
        "2. First write Quote: followed by the exact sentence you rely on, in double "
        "quotes, or Quote: none.\n3. If the policy does not answer the question, say "
        "so and suggest asking the service desk. Never guess a number.")
    for label, system, scripted in (("before", base, trace["reply"]["text"]),
                                    ("after", grounded, warranty["grounded_reply"])):
        run = one_run({"system": system, "messages": [user]}, scripted, max_tokens=token_limit(200),
                      provider=replay)
        show.value(f"reply ({label})", run["text"].strip().replace("\n", " ")[:300])
        result = diagnose([run], context=policy)
        show.value(f"diagnosis ({label})", f"{result['name']}  {result['evidence'][0]}")
    if current_provider() != "offline" and replay is None:
        # A live "before" reply often invents a rule with no number in it ("we
        # do not offer a warranty on refurbished bikes"), or reuses a real
        # number for the wrong thing. unsupported_specifics() cannot see either.
        show.note("A live model may or may not invent a period on a given run. The "
                  "check sees only numbers and quotes that are missing from the "
                  "policy, so 'no failure found' is not a pass: read the 'before' "
                  "reply for claims the policy does not make. Compare with --offline.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Format drift: twelve recorded replies, one plain parser")
    # The extraction task: read a ticket, return {"order_id", "issue", "urgent"}.
    # The recorded replies below came from this loosely worded prompt. Note
    # what it does not say: which keys exactly, which values, and that the
    # reply must be the object and nothing else. json.loads is the plain
    # parser most code starts with.
    vague = ("You help the service desk. Extract the order id, the issue and "
             "whether it is urgent from the ticket, as JSON.")

    def trace_of(run: dict) -> dict:
        request = {"system": vague, "messages": [{"role": "user", "content": run["ticket"]}]}
        return {"request": request, "text": run["reply"], "stop_reason": run["stop_reason"]}

    rows, loads_ok, contract_ok = [], 0, 0
    for run in drift["runs"]:
        shape = drift_signature(run["reply"])
        try:
            json.loads(run["reply"])
            accepted = "yes"
            loads_ok += 1
        except ValueError:
            accepted = "no"
        contract_ok += shape == "clean"
        rows.append((order_id(run["ticket"]), accepted, shape))
    show.table(rows, ["ticket", "json.loads", "drift signature"])
    show.value("json.loads accepted", f"{loads_ok} of {len(rows)}")
    show.value("matches the contract", f"{contract_ok} of {len(rows)}")
    show.note("Recorded examples, illustrative. Note that json.loads accepted "
              "replies that are still wrong: extra key, casing, two labels joined.")
    # diagnose() over all twelve traces (a batch: twelve different tickets)
    # names the pattern and lists the signatures it saw.
    print_verdict(diagnose([trace_of(run) for run in drift["runs"]], contract=True))

    # The thirteenth reply looks like drift (broken JSON) but stop_reason says
    # max_tokens. Rewording the prompt would not help; a bigger limit would.
    cut = drift["truncated_run"]
    show.value("SYMPTOM", cut["reply"])
    print_verdict(diagnose([trace_of(cut)], contract=True))

    # ------------------------------------------------------------------ 5 --
    show.step("5. Format drift, live: an output constraint and two examples")
    # The usual reflex is to add paragraphs of description ("please make sure
    # the JSON is valid and well formed..."). More description rarely helps,
    # because it still does not show the exact shape, and a reply that fails
    # in a new way often follows. What removes drift is a CONSTRAINT (the
    # exact keys and allowed values, "only the object") plus one or two
    # EXAMPLES of the exact output. The official consistency guide says
    # examples are more effective than abstract instructions.
    constrained = (
        "Extract three fields from the ticket.\n"
        "Return ONLY one JSON object: no code fence, no text before or after it.\n"
        "Keys, exactly these and no others:\n"
        '  "order_id": the work order id as written, e.g. "WO-1042"\n'
        '  "issue": one of "brakes", "gears", "wheel", "other" (lower case, one value)\n'
        '  "urgent": true if the customer needs the bike within 2 days, else false\n\n'
        "Ticket: WO-2001: rear brake squeals, no rush.\n"
        '{"order_id": "WO-2001", "issue": "brakes", "urgent": false}\n\n'
        "Ticket: Need my bike tomorrow for a race, chain skips on every gear. Order WO-2002.\n"
        '{"order_id": "WO-2002", "issue": "gears", "urgent": true}')
    sample = drift["runs"][1]
    for label, system, scripted in (("vague", vague, sample["reply"]),
                                    ("constrained", constrained, json.dumps(sample["expected"]))):
        run = one_run({"system": system, "messages": [{"role": "user", "content": sample["ticket"]}]},
                      scripted, max_tokens=token_limit(150), provider=replay)
        show.value(f"reply ({label})", run["text"].strip().replace("\n", " ")[:160])
        show.value("  drift signature", drift_signature(run["text"]))
        show.value("  stop_reason", run["stop_reason"])
    show.note("One ticket proves little. On a real model, re-run all twelve with "
              "each prompt and compare the 'matches the contract' counts.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Defence in depth: a parser that fails loudly")
    # Behind the prompt fix sits a defensive parser for whatever still slips
    # through. Two look-alikes meet here. A parser that is TOO STRICT rejects
    # a correct answer wrapped in a fence: that is an integration bug, not the
    # model's. A parser that is TOO LOOSE (a regular expression that grabs
    # anything between braces) silently accepts garbage. The middle path:
    # unwrap only what is unambiguous, never invent values, return a typed error.
    rows = []
    for run in drift["runs"] + [drift["truncated_run"]]:
        outcome = parse_defensively(run["reply"], run["stop_reason"])
        if outcome["ok"]:
            rows.append((order_id(run["ticket"]), "accepted", ", ".join(outcome["repairs"]) or "-"))
        else:
            rows.append((order_id(run["ticket"]), "REJECTED " + outcome["error"], outcome["detail"]))
    show.table(rows, ["ticket", "result", "repairs or reason"])
    show.note("The rows accepted after a repair were rejected by plain json.loads in "
              "step 4, yet their content was right: blaming the model for those is "
              "the 'parser too strict' look-alike.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Guaranteed structure: a Claude API feature")
    # On Claude, "structured outputs" make the shape a guarantee instead of a
    # hope: the reply is constrained to a JSON schema while it is generated
    # (the documentation calls this constrained decoding).
    # Two forms:
    #   * JSON outputs: output_config={"format": {"type": "json_schema", ...}}
    #     shapes the reply text (chat(output_schema=...) builds this).
    #   * strict tool use: "strict": True on a tool definition guarantees the
    #     tool_use input matches its input_schema.
    # The schema must set "additionalProperties": False on every object; an
    # "enum" gives a closed label set.
    # Even with a guarantee, check stop_reason FIRST: with "refusal" the output
    # may not match the schema, and with "max_tokens" it may be incomplete.
    # Structured outputs cannot be combined with citations (400). So an answer
    # that needs Claude's citations cannot also have a schema; with a schema,
    # ground it with quote-first prompting instead.
    # What NOT to use as the fix on current Claude models: assistant prefill
    # (not supported on Claude 4.6 and later) and forced tool_choice
    # ("any" / "tool"), which Claude Opus 5.5, Sonnet 5.5, Fable 5.1/5.2 and
    # Mythos 5.1/5.2 reject with a 400; use {"type": "auto"} with a strict tool
    # (and say in the prompt which tool to use) instead. "auto" does not
    # guarantee a call, so check that a tool_use block came back and retry if
    # it did not.
    # A local model through Ollama also accepts a JSON schema (its `format`
    # field, which the lab fills from output_schema), but it has no refusal
    # stop reason, so keep the parser from step 6 on every back end.
    schema = {"type": "object",
              "properties": {"order_id": {"type": "string"},
                             "issue": {"type": "string", "enum": ISSUES},
                             "urgent": {"type": "boolean"}},
              "required": KEYS, "additionalProperties": False}
    messages = [{"role": "user", "content": "Extract the fields from this ticket: " + sample["ticket"]}]
    # max_tokens=1024 leaves room for thinking as well as the small object (see
    # token_limit above). For the same reason a real response can begin with a
    # `thinking` block before the text block: find the text block by its type
    # (reply.text does), never by position. The recorded example below shows
    # only the text block.
    if current_provider() == "claude" and replay is None:
        reply = chat(messages, output_schema=schema, max_tokens=1024, offline=json.dumps(sample["expected"]))
        show.value("stop_reason", reply.stop_reason)
        if reply.stop_reason in ("refusal", "max_tokens"):
            show.note("Not parsed: the stop reason says the JSON may be absent or incomplete.")
        else:
            try:
                show.data(json.loads(reply.text), "parsed reply")
            except ValueError:
                show.note("The reply text was not JSON; see the parser in step 6.")
    else:
        show.data(claude_request(messages, output_schema=schema, max_tokens=1024),
                  "The request this would send to Claude")
        show.data({"content": [{"type": "text", "text": json.dumps(sample["expected"])}],
                   "stop_reason": "end_turn"},
                  "Recorded example of the response (illustrative, not a measurement)")
    # The strict-tool form, and the request that returns summarized reasoning
    # to review when an answer looks wrong (thinking text is omitted by default
    # on current models; display "summarized" asks for a readable summary).
    # Shown as request shapes only: nothing is sent.
    tool = {"name": "record_ticket", "description": "Store the fields of one repair ticket.",
            "input_schema": schema, "strict": True}
    strict_request = claude_request(messages, tools=[tool],
                                    extra={"claude": {"tool_choice": {"type": "auto"}}})
    show.data({"tools[0].strict": strict_request["tools"][0]["strict"],
               "tool_choice": strict_request["tool_choice"],
               "thinking (review mode)": claude_request(messages, thinking=True)["thinking"]},
              "Request fields (shapes only, nothing sent)")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Inconsistency: send one identical request several times")
    # One run tells you nothing about consistency. Send the identical request
    # N times and count. The ticket is ambiguous on purpose: money moved, and
    # an account action came first.
    #
    # Sampling controls differ by back end. A local model accepts a
    # `temperature` option (we set 1.0 here so the experiment is stated in
    # code). Claude Opus 5.5 (the lab's default), Opus 5 and the Fable models
    # reject temperature, top_p and top_k with a 400, and on API version
    # 2026-10-21 every model does, so the lab never sends them to Claude. The
    # check below proves it: on Claude, consistency is designed and measured,
    # not dialled down. (Lesson 1.2 covers sampling itself.)
    show.value("temperature in a Claude request",
               "temperature" in claude_request(messages, temperature=0.0))
    vague_labels = "Classify the support ticket as billing, account or technical. Reply with the label."
    fixed_labels = (
        "Classify the support ticket. Reply with exactly one word from this list and "
        "nothing else: billing, account, technical.\n"
        "billing: money was charged, refunded or is owed.\n"
        "account: sign-in, password, profile or email, when no money moved.\n"
        "technical: the booking site or the app does not work.\n"
        "Tie-break: if money moved, the label is billing, even if an account action came first.\n\n"
        "Ticket: My card was charged again after I changed my email address.\nbilling")
    for label, system, scripted in (("vague prompt", vague_labels, repeats["scripted_before"]),
                                    ("fixed prompt", fixed_labels, repeats["scripted_after"])):
        script = Script(scripted)          # offline: one scripted answer per repeat
        request = {"system": system, "messages": [{"role": "user", "content": repeats["ticket"]}]}
        runs = []
        for _ in range(len(scripted)):
            run = one_run(request, script, max_tokens=token_limit(20), temperature=1.0,
                          provider=replay)
            run["answer"] = normalise_label(run["text"])
            runs.append(run)
        # Agreement rate = how many repeats gave the most common answer,
        # divided by the number of repeats.
        counts = Counter(run["answer"] for run in runs)
        top, top_count = counts.most_common(1)[0]
        show.value(label, f"{dict(counts)}  agreement {top_count / len(runs):.2f}")
        # Agreement on something that is not a label is worthless: five
        # identical sentences agree perfectly. diagnose() checks the shape too,
        # and calls that format drift.
        result = diagnose(runs, labels=LABELS)
        show.value("  diagnosis", f"{result['name']}  {result['evidence'][0]}")
        if (label == "vague prompt" and len(counts) == 1 and top in LABELS
                and current_provider() != "offline" and replay is None):
            show.note("The model agreed with itself on this run. Five repeats can miss "
                      "a boundary case; the recorded grid in step 9 shows what "
                      "disagreement looks like.")
    # The fix removed ambiguity rather than randomness: a closed label set, a
    # rule for the borderline case, and one example of exactly that case. Other
    # levers from the official consistency guide: specify the output format
    # precisely, ground answers in a fixed information set (retrieval), and
    # chain smaller prompts instead of one big one. Also write the exact model
    # id in configuration and re-measure whenever it changes.

    # ------------------------------------------------------------------ 9 --
    show.step("9. Measure across a label set: agreement and flips per case")
    # The recorded grid: 20 tickets, 5 repeats each. A case "flips" when its
    # repeats do not all agree. The overall agreement looks high; the per-case
    # view shows WHERE the instability lives, which is where the prompt needs a
    # rule. With 5 repeats each step is 0.2, so small differences are noise
    # (lesson 7.3 covers the noise floor).
    unstable, agreeing = [], 0
    for case in repeats["grid"]:
        top_count = Counter(case["runs"]).most_common(1)[0][1]
        agreeing += top_count
        if top_count < len(case["runs"]):
            unstable.append((case["id"], case["ticket"], dict(Counter(case["runs"]))))
    total = sum(len(case["runs"]) for case in repeats["grid"])
    show.value("overall agreement", f"{agreeing / total:.2f}  ({agreeing} of {total} runs)")
    show.value("cases that flip", f"{len(unstable)} of {len(repeats['grid'])}")
    show.table(unstable, ["case", "ticket", "answers over 5 repeats"])
    show.note("Recorded example, illustrative. All disagreement sits in these few "
              "boundary cases: billing vs account, account vs technical.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. Inconsistency inside one reply")
    # A long output can contradict itself. A separate plain-code pass finds
    # every figure attached to the same noun and flags disagreement. Better
    # still: compute totals in code and let the model only describe them.
    summary = repeats["long_summary"]
    totals = sorted(set(re.findall(r"total[^$]{0,30}\$(\d+(?:\.\d\d)?)", summary)))
    show.value("figures for 'total'", totals)
    show.value("verdict", "CONFLICT: two different totals" if len(totals) > 1 else "consistent")
    show.note("Recorded example, illustrative.")

    # ----------------------------------------------------------------- 11 --
    show.step("11. The field guide")
    show.table([
        ("number/section/quote not in sources", "hallucination", "output", "sources + 'not covered' + quote first"),
        ("same, but docs missing from request", "context not sent", "integration", "fix retrieval/template"),
        ("fence, preface, extra key, casing", "format drift", "output", "constraint + 2 examples; schema"),
        ("cut-off JSON, stop_reason=max_tokens", "truncation", "settings", "raise max_tokens"),
        ("correct reply rejected by parser", "parser too strict", "integration", "fix parser, fail closed"),
        ("identical requests, different answers", "inconsistency", "output", "closed set, tie-break, example"),
        ("two values for one thing in a reply", "self-contradiction", "output", "consistency pass; compute in code"),
    ], ["signal", "name", "layer", "first fix"])

    show.takeaways([
        "Name the failure from evidence, then choose the fix that matches the name.",
        "Grounding failures are fixed by sources and permission to say 'not found'; "
        "first check that the sources were actually sent.",
        "Shape failures are fixed by constraints, examples and enforced schemas, "
        "with a defensive parser behind them.",
        "Inconsistency is measured with repeats and reduced by removing ambiguity; "
        "on the newest Claude models there is no temperature to turn down.",
        "Always look at stop_reason before looking at the text.",
    ])

    # TRY THIS
    # --------
    # 1. In step 3, delete rule 3 from the grounded prompt (the permission to
    #    say the policy does not answer) and run on your local model a few
    #    times. Does an invented period come back?
    # 2. In step 8, change temperature=1.0 to 0.0 for the vague prompt only.
    #    Agreement may rise, but the answer can be consistently wrong, and on
    #    Claude that knob does not exist. Compare with the fixed prompt.
    # 3. Move the `schema = {...}` lines from step 7 up into step 5, add
    #    output_schema=schema to the one_run(...) call there, and see how the
    #    drift signature of the vague prompt changes on the local model.
    # 4. Add a ticket to 06_inconsistency_runs.json whose runs disagree and
    #    watch it appear in the step 9 table.


if __name__ == "__main__":
    run_lesson(main)
