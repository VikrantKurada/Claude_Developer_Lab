"""
Lesson 1.5: Planning for a new model release with a regression gate

WHAT YOU WILL LEARN
-------------------
* What "pinning" means: a model ID, a prompt version, request settings and a
  reply handler form ONE setup, kept in configuration and changed together.
* The life cycle of a model (active, legacy, deprecated, retired) and why a
  retirement date is a deadline for your product.
* The three kinds of change a new model brings: requests that now fail,
  defaults that change without any error, and behaviour that shifts.
* How to build the test a release must pass: a frozen golden set, a grader that
  was itself tested, and a bar set from several runs of today's setup.
* How to read a gate: pass count, hard cases, stop reasons, reply time and cost
  per completed task, all together.
* How to switch in stages and keep a tested way back.
* How to check that a rollback really happened (from the replies, not the
  config file) and what a rollback cannot undo.

WHY IT MATTERS
--------------
A model you call today will be retired one day, and its successor is not the
same model with a new name. Some requests that worked are rejected. Others
still work but behave differently: the reply has a new first block, a length
limit that was generous is now too small, a request is declined with no error
at all. "We tried it and it answered" finds none of this. A team that treats
a model change like any other release (pinned, tested against a written bar,
moved in stages, reversible) changes models on a quiet afternoon. A team that
does not finds out from its customers.

HOW TO RUN
----------
    python run.py 1.5                    rehearsal + eight live calls to your local model
    python run.py 1.5 --offline          everything scripted, the same output every time
    python run.py 1.5 --provider claude  the live calls go to the candidate Claude model

The rehearsal (steps 3 to 6) is REPLAYED from data/05_scripted_runs.json by a
small simulator in this file. That script is ILLUSTRATIVE: its pass counts,
token counts and reply times were invented to make the method visible. They
are not measurements of any model. The rules in steps 1 and 2 are real and
come from data/05_model_facts.json, a dated snapshot that names its sources.

WORDS USED
----------
setup        model ID + prompt version + request settings + reply handler
golden set   a frozen list of real inputs, each with the answer you expect
grader       code that decides whether one reply is right
baseline     today's setup, measured on the golden set
bar          the numbers a new setup must reach, taken from the baseline
gate         the check that compares a run with the bar and says PASS or FAIL
stop_reason  the field of a reply that says why the model stopped writing
effort       a Claude setting for how much work goes into a reply (low ... max)
prefill      a last "assistant" message that the reply continues; it fixes how the reply starts
rollback     putting the whole previous setup back after a stage goes wrong
"""

import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import LabError, chat, claude_request, current_provider, run_lesson, show  # noqa: E402

# SOURCES (product facts; the facts file names its own pages as well)
#   https://platform.claude.com/docs/en/about-claude/model-deprecations
#   https://platform.claude.com/docs/en/about-claude/models/migration-guide
#   https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
#   https://platform.claude.com/docs/en/build-with-claude/preserved-thinking   (step 9)
#   https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks   (step 9)
#   https://platform.claude.com/docs/en/build-with-claude/prompt-caching   (step 9)
#   https://platform.claude.com/docs/en/build-with-claude/cache-diagnostics   (the cache is per model: steps 8 and 9)

DATA = Path(__file__).resolve().parent / "data"
GOLDEN_FILE = DATA / "05_golden_set.jsonl"
CONFIG = json.loads((DATA / "05_release_config.json").read_text(encoding="utf-8"))
FACTS = json.loads((DATA / "05_model_facts.json").read_text(encoding="utf-8"))
SCRIPT = json.loads((DATA / "05_scripted_runs.json").read_text(encoding="utf-8"))
CASES = [json.loads(line) for line in GOLDEN_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
CURRENT, CANDIDATE = CONFIG["current"], CONFIG["candidate"]
QUEUES = CONFIG["queues"]

# THE FIXES the candidate turns out to need, in the order step 5 switches them
# on. Each one is explained where the code uses it. Remove one from this list
# and run again: the gate at the end of step 5 fails and says why.
FIXES = ["read_by_type", "raise_max_tokens", "check_stop_reason"]
RAISED_MAX_TOKENS = 1024           # the candidate's max_tokens once "raise_max_tokens" is on
SWEEP = ["low", "medium", "high"]  # the effort levels step 6 tries
RUNS = 3                           # how many times each setup answers the whole golden set
ROLLBACK_MINUTE = 90               # step 9: the simulated minute at which the rollback is ordered
LATE_SERVER_MINUTES = 6            # step 9: one of four servers reloads its config this late (try 0)


# --- Model IDs ---------------------------------------------------------------

def without_date(model_id: str) -> str:
    """'claude-haiku-4-5-20251001' -> 'claude-haiku-4-5'. Some model IDs end in a
    release date (eight digits); the same model also answers to the ID without it."""
    return re.sub(r"-\d{8}$", "", model_id)


def same_model(answered: str, target: str) -> bool:
    """Is `answered` (the `model` field of a reply) the model we pinned as `target`?

    Compare WHOLE IDs, never prefixes. "claude-opus-5" is the start of
    "claude-opus-5-5", so a startswith() test would accept the wrong model. The
    same trap makes a find-and-replace on a model ID dangerous: it also rewrites
    every longer ID that begins with it."""
    return without_date(answered) == without_date(target)


def facts_for(model_id: str) -> dict:
    """The snapshot's entry for a model: what it rejects and what its defaults are."""
    entry = FACTS["models"].get(without_date(model_id))
    if entry is None:
        raise LabError(f"data/05_model_facts.json has no entry for {model_id!r}. Add one from the "
                       "migration guide, or use a model that is listed there.")
    return entry


def defaults_of(model_id: str) -> dict:
    """What an unchanged request means on this model (the rows of step 2's table)."""
    entry = facts_for(model_id)
    return dict(entry["defaults"], effort_when_omitted=entry["default_effort"] or "no such setting")


def lifecycle_text(model_id: str, today: date) -> str:
    """One line on where a model is in its life cycle, from the snapshot."""
    row = next((row for row in FACTS["lifecycle"] if same_model(row["model"], model_id)), None)
    if row is None:
        return "not in the snapshot: look it up on the deprecations page"
    if row["state"] == "retired":
        return f"RETIRED on {row['retires']}: every request to it fails. Replacement: {row['replacement']}"
    if row["state"] == "deprecated":
        days = (date.fromisoformat(row["retires"]) - today).days
        when = f"in {days} days" if days >= 0 else "that date has passed: this snapshot is out of date"
        return f"DEPRECATED, retires on {row['retires']} ({when}). Replacement: {row['replacement']}"
    if row["not_sooner_than"] < today.isoformat():
        return (f"active, but its 'not sooner than' date ({row['not_sooner_than']}) has passed: "
                "a retirement date can be announced at any time")
    return f"active; retirement not sooner than {row['not_sooner_than']}"


# --- Preflight: read the documentation with code, before spending anything ---

def preflight(setup: dict, target_model: str) -> list:
    """Which parts of this setup's request would `target_model` REJECT?
    Returns one line of text per rejected part: what it is and what to do instead."""
    request = setup["request"]
    thinking = request.get("thinking") or {}
    uses = {                                   # rule name -> does this request use it?
        "sampling_parameters": any(name in request for name in ("temperature", "top_p", "top_k")),
        "thinking_budget": "budget_tokens" in thinking,
        "thinking_disabled": thinking.get("type") == "disabled",
        "assistant_prefill": bool(setup.get("prefill")),
        "forced_tool_choice": (request.get("tool_choice") or {}).get("type") in ("any", "tool"),
        "effort_parameter": "effort" in (request.get("output_config") or {}),
    }
    target = facts_for(target_model)
    lines = []
    for key, used in uses.items():
        if used and key in target["rejects"]:
            rule = FACTS["request_rules"][key]
            note = target.get("notes", {}).get(key)
            what = rule["what"] + (f" ({note})" if note else "")
            lines.append(f"REJECTED: {what}. Instead: {rule['instead']}.")
    return lines


# --- The simulator: replays the script as replies in Messages API shape ------

def scripted_reply(setup: dict, case: dict, run: int, max_tokens: int, effort: str | None) -> dict:
    """What the script says this setup replies to one case on one run.

    The SHAPE is the documented one: `content` is a list of blocks, a thinking
    block comes before the text, thinking tokens count toward max_tokens, and a
    request declined before any output has stop_reason "refusal" and no content.
    WHICH cases think, fail or are declined is invented (see the script file)."""
    script = SCRIPT[setup["name"]]
    # An effort the request does not set resolves to the MODEL'S default. This
    # one line is how a default can change under you: same request, new model.
    level = effort or facts_for(setup["model"])["default_effort"] or "none"
    if level not in script["thinking_tokens"]:
        raise LabError(f"The script has no runs for the {setup['name']} setup at effort {level!r}.")
    usage = {"input_tokens": script["input_tokens"], "output_tokens": 0}
    reply = {"model": setup["model"], "content": [], "stop_reason": "end_turn",
             "stop_details": None, "usage": usage}
    if case["id"] in script["declined"]:
        reply["stop_reason"] = "refusal"
        reply["stop_details"] = dict(SCRIPT["declined_details"])
    else:
        thinking = script["thinking_tokens"][level].get(case["id"], 0)
        if thinking:
            # Thinking text is omitted by default on the candidate: the block is
            # there, its text is empty, and an opaque signature comes with it.
            reply["content"].append({"type": "thinking", "thinking": "", "signature": "(opaque)"})
        if thinking + SCRIPT["answer_tokens"] > max_tokens:
            usage["output_tokens"] = max_tokens       # the cap ran out before the answer began
            reply["stop_reason"] = "max_tokens"
        else:
            answer = script["wrong_answers"][level][run].get(case["id"], case["expected"])
            reply["content"].append({"type": "text", "text": answer})
            usage["output_tokens"] = thinking + SCRIPT["answer_tokens"]
    reply["seconds"] = script["seconds_base"] + script["seconds_per_output_token"] * usage["output_tokens"]
    return reply


# --- The reply handler (production code) and the grader (test code) ----------

def handle(reply: dict, fixes: list) -> tuple:
    """THE REPLY HANDLER: the production code that turns a reply into an answer.
    Returns (answer text, "") or (None, why the message goes to a person).
    With no fixes it is today's handler, correct for today's model."""
    if "check_stop_reason" in fixes:
        # FIX: look at WHY the model stopped before touching the content.
        # A declined or cut-off reply raises no error. It arrives as an ordinary
        # HTTP 200, and only stop_reason says the content is missing or partial.
        # Branch on stop_reason itself: stop_details is extra information and
        # may be null even when the request was declined. (With the SDK's reply
        # object: response.stop_reason, then response.stop_details.category
        # only after checking that response.stop_details is not None.)
        if reply["stop_reason"] == "refusal":
            category = (reply.get("stop_details") or {}).get("category")
            return None, f"declined (category {category}): sent to a person"
        if reply["stop_reason"] != "end_turn":
            return None, f"stopped with {reply['stop_reason']}: sent to a person"
    if "read_by_type" in fixes:
        # FIX: pick the text blocks by their type, wherever they sit in the list.
        return "".join(block["text"] for block in reply["content"] if block["type"] == "text"), ""
    # Today's code: "the answer is the first block". True on a model that does
    # not think unless asked. False as soon as a thinking block comes first.
    return reply["content"][0]["text"], ""


def clean(text: str) -> str:
    """Normalise an answer before comparing: no outer spaces, no final full stop, lower case."""
    return text.strip().strip(".").lower()


def grade(answer: str, case: dict) -> bool:
    """THE GRADER: one right answer per case, so plain code can decide."""
    return clean(answer) == case["expected"]


def judge(reply: dict, case: dict, fixes: list) -> dict:
    """Run the handler on one reply and grade the result. Never raises: whatever
    a model sends back becomes one of three outcomes.
        answered   the handler produced a queue name (graded right or wrong)
        fallback   the handler knowingly sent the message to a person
        unusable   the handler crashed, or produced something that is no queue"""
    # Today's handler fails in two ways on the candidate's replies: a thinking
    # block has no "text" key (KeyError), and a declined reply has no blocks at
    # all (IndexError). In production that is a crash; here it is counted.
    try:
        answer, why = handle(reply, fixes)
    except (KeyError, IndexError):
        first = reply["content"][0]["type"] if reply["content"] else "missing"
        return {"outcome": "unusable", "passed": False, "note": f"handler crashed: first block is {first}"}
    if answer is None:
        return {"outcome": "fallback", "passed": False, "note": why}
    if clean(answer) not in QUEUES:
        return {"outcome": "unusable", "passed": False, "note": "reply is not a queue name"}
    passed = grade(answer, case)
    return {"outcome": "answered", "passed": passed, "note": "pass" if passed else f"said {clean(answer)}"}


# --- One run, the bar and the gate -------------------------------------------

def run_once(setup: dict, fixes: list, run: int, effort: str | None = None) -> dict:
    """Replay ONE pass over the whole golden set and reduce it to the numbers the gate reads."""
    # FIX "raise_max_tokens": a cap with room for the thinking as well as the answer.
    max_tokens = RAISED_MAX_TOKENS if "raise_max_tokens" in fixes else setup["request"]["max_tokens"]
    replies = {case["id"]: scripted_reply(setup, case, run, max_tokens, effort) for case in CASES}
    judged = {case["id"]: judge(replies[case["id"]], case, fixes) for case in CASES}
    passed = [case for case in CASES if judged[case["id"]]["passed"]]
    # Counter counts how many replies ended with each stop_reason, e.g. {"end_turn": 19, "refusal": 1}.
    stops = Counter(reply["stop_reason"] for reply in replies.values())
    seconds = sorted(reply["seconds"] for reply in replies.values())
    price = setup["usd_per_million_tokens"]
    spend = sum(reply["usage"]["input_tokens"] * price["input"] + reply["usage"]["output_tokens"] * price["output"]
                for reply in replies.values()) / 1_000_000
    return {
        "passed": len(passed),
        "hard_passed": len([case for case in passed if case["hard"]]),
        "unusable": len([result for result in judged.values() if result["outcome"] == "unusable"]),
        "stops": dict(stops),
        "other_stops": len(replies) - stops["end_turn"],     # every reply that did not end normally
        # p95: sort the reply times and take the one 95% of the way up. About one
        # reply in twenty is slower. An average would hide the slow ones.
        "p95": seconds[math.ceil(0.95 * len(seconds)) - 1],
        # COST PER COMPLETED TASK: the whole bill divided by the RIGHT answers
        # only (here per 1,000). A wrong answer is billed like a right one.
        # With no right answers at all the cost per task is endless (math.inf).
        "per_1k_done": spend / len(passed) * 1000 if passed else math.inf,
        "judged": judged, "replies": replies,
    }


def set_bar(baseline: list) -> dict:
    """THE BAR, from several runs of TODAY's setup.

    Pass counts: the highest count that EVERY baseline run reaches. Set it
    higher and today's own setup would fail by chance; lower and the new setup
    may be worse than today on every run and still pass. One run cannot give
    you this number: a model's output varies, so one run is one roll of a die.
    Reply time and "other stops" come from the product (the config file), cost
    from today's dearest run. Ask for more than today only where a wrong answer
    does real harm."""
    return {
        "passed": min(run["passed"] for run in baseline),
        "hard_passed": min(run["hard_passed"] for run in baseline),
        "p95": CONFIG["gate"]["p95_seconds_limit"],
        "other_stops": CONFIG["gate"]["max_other_stops_per_run"],
        "per_1k_done": max(run["per_1k_done"] for run in baseline),
    }


def gate(runs: list, bar: dict) -> list:
    """THE GATE: every run must clear every line of the bar. Returns the reasons
    to block the release; an empty list means PASS. It reads six numbers
    because each one catches a failure the others miss."""
    lowest = {key: min(run[key] for run in runs) for key in ("passed", "hard_passed")}
    highest = {key: max(run[key] for run in runs) for key in ("unusable", "other_stops", "p95", "per_1k_done")}
    reasons = []
    if lowest["passed"] < bar["passed"]:
        reasons.append(f"pass count {lowest['passed']} (bar: at least {bar['passed']})")
    if lowest["hard_passed"] < bar["hard_passed"]:
        reasons.append(f"hard cases passed {lowest['hard_passed']} (bar: at least {bar['hard_passed']})")
    if highest["unusable"] > 0:
        reasons.append(f"replies the handler could not use {highest['unusable']} (bar: 0)")
    if highest["other_stops"] > bar["other_stops"]:
        reasons.append(f"replies that did not end normally {highest['other_stops']} "
                       f"(bar: at most {bar['other_stops']})")
    if highest["p95"] > bar["p95"]:
        reasons.append(f"p95 reply time {highest['p95']:.2f} s (bar: at most {bar['p95']:.2f} s)")
    if highest["per_1k_done"] > bar["per_1k_done"]:
        reasons.append(f"cost per 1,000 completed ${highest['per_1k_done']:.3f} "
                       f"(bar: at most ${bar['per_1k_done']:.3f})")
    return reasons


def show_rounds(rounds: list, bar: dict, explain_from: int = 0) -> None:
    """One table row per setup: its runs side by side, then the verdict. Below
    the table, why each failing setup failed (from row `explain_from` on)."""
    def per_run(runs: list, key: str) -> str:
        return " ".join(str(run[key]) for run in runs)
    show.table([[label, per_run(runs, "passed"), per_run(runs, "hard_passed"), per_run(runs, "unusable"),
                 per_run(runs, "other_stops"), f"{max(run['p95'] for run in runs):.2f}",
                 f"${max(run['per_1k_done'] for run in runs):.3f}", "FAIL" if gate(runs, bar) else "PASS"]
                for label, runs in rounds],
               ["setup", "pass", "hard", "unusable", "other stops", "p95 s", "$/1k done", "gate"])
    for label, runs in rounds[explain_from:]:
        reasons = gate(runs, bar)
        for reason in reasons:
            show.note(f"{label}: {reason}")
        if reasons and min(run["passed"] for run in runs) >= bar["passed"]:
            show.note(f"{label}: the pass count clears the bar and the gate still says FAIL. "
                      "Reading the pass count alone would have shipped this.")


def uses_candidate(conversation_id: str, percent: int) -> bool:
    """STAGED SWITCH: does this conversation get the candidate at this stage?

    The decision depends only on the conversation ID, so every message of one
    conversation lands on the same setup. A hash spreads the IDs evenly over
    100 buckets; sha256 is used because Python's own hash() of a string changes
    from one process to the next."""
    bucket = int(hashlib.sha256(conversation_id.encode("utf-8")).hexdigest(), 16) % 100
    return bucket < percent


def main() -> None:
    show.title("Lesson 1.5: Planning for a new model release with a regression gate")
    provider = current_provider()
    today = date.today()
    by_id = {case["id"]: case for case in CASES}

    # ------------------------------------------------------------------ 1 --
    show.step("1. What is pinned today, and how long it will last")
    # PINNING. A setup is pinned when every part of it is named exactly, in a
    # file under version control, so that nothing changes unless somebody
    # changes that file. Four parts move together:
    #   * the MODEL ID. Older models have a dated full ID
    #     (claude-haiku-4-5-20251001) and the same ID without the date, an alias.
    #     Recent models have one fixed ID with no date (claude-haiku-5-5). Pin
    #     the most specific ID the model has, and copy it from the model list:
    #     an ID you made up (say, by adding a date) is a 404 error;
    #   * the PROMPT VERSION, because a prompt is tuned for one model;
    #   * the REQUEST SETTINGS (max_tokens, effort, ...);
    #   * the REPLY HANDLER, the code that reads the reply.
    # UNPINNED means some part can change without a change in your repository:
    # "latest", a default inside a wrapper, a variable nobody owns. Then an
    # upstream update reaches customers as a change nobody reviewed, with no
    # earlier version to return to. (Lesson 2.7 builds the configuration pipeline.)
    show.data({key: CURRENT[key] for key in ("model", "prompt_version", "request", "prefill")},
              "Setup 'current', as pinned in data/05_release_config.json")
    show.value("its reply handler", "reads the first content block as the answer")
    # THE LIFE CYCLE. The vendor publishes a state for every model:
    #   active      supported and recommended
    #   legacy      still served, no more updates, may be deprecated later
    #   deprecated  still works but is no longer recommended; it has a
    #               retirement DATE and a named replacement
    #   retired     gone: every request fails (on the Claude API, a 404)
    # A retirement date is therefore a deadline for the product. The snapshot
    # holds our two models and one example each of "deprecated" and "retired".
    show.say(f"Life cycle, from the snapshot of {FACTS['as_of']}, compared with today ({today.isoformat()}):")
    for row in FACTS["lifecycle"]:
        show.note(f"{row['model']}: {lifecycle_text(row['model'], today)}")
    show.note(FACTS["lifecycle_note"])

    # ------------------------------------------------------------------ 2 --
    show.step("2. Preflight: what the candidate rejects, and what it changes silently")
    # A new model changes three kinds of things. The first two can be found by
    # READING (the migration guide of the new model), before any test is run:
    #   KIND 1  requests that now FAIL. The API answers HTTP 400 and nothing is
    #           generated. Loud, and therefore the easy kind.
    #   KIND 2  defaults that change SILENTLY. The same request is accepted and
    #           means something else. No error anywhere.
    #   KIND 3  BEHAVIOUR that shifts: the same prompt is followed differently.
    #           Only an evaluation shows it (steps 3 to 7).
    rejected = preflight(CURRENT, CANDIDATE["model"])
    show.say(f"Kind 1. Today's request, sent unchanged to {CANDIDATE['model']}: {len(rejected)} parts rejected.")
    for line in rejected:
        show.note(line)
    # Kind 2, as a table: what an UNCHANGED request means on each model. Under
    # the table, what each row obliges you to check.
    print()
    old, new = defaults_of(CURRENT["model"]), defaults_of(CANDIDATE["model"])
    show.table([[FACTS["default_names"][key], old[key], new[key]] for key in FACTS["default_names"]],
               ["kind 2: silent change", without_date(CURRENT["model"]), CANDIDATE["model"]])
    for key in FACTS["default_names"]:
        show.note("check: " + FACTS["default_checks"][key])
    # THE CANDIDATE SETUP in the config file is today's setup with the rejected
    # parts replaced: temperature removed, and the prefill replaced by a new
    # line in the prompt ("Reply with the queue name only"). That prompt edit is
    # why the prompt has a new version, router-v4. Removing a rejected field is
    # never the whole job: whatever the field DID must be done some other way.
    # (Structured outputs are the stronger replacement for a prefill; lesson 3.6.)
    print()
    show.note(f"Setup 'candidate': {CANDIDATE['model']}, prompt {CANDIDATE['prompt_version']}, request "
              f"{CANDIDATE['request']}: {len(preflight(CANDIDATE, CANDIDATE['model']))} parts rejected.")
    # A snapshot file goes stale. On Claude, a deployment check can ask the
    # Models API what a model supports (lesson 1.4 makes this call live). In
    # the installed SDK (anthropic 2.x) `capabilities` is a typed object, so it
    # is read with dots; .to_dict() turns the answer into plain nested dicts.
    # The same answer also carries `lifecycle` (active, deprecated, retired)
    # and `retires_at`, the live version of step 1's snapshot.
    show.note("On Claude, the same question can be put to the live Models API:")
    print(f'      client.models.retrieve("{CANDIDATE["model"]}").capabilities.effort.supported')

    # ------------------------------------------------------------------ 3 --
    show.step("3. The regression evaluation: frozen cases, a tested grader, a bar")
    # A REGRESSION EVALUATION answers one question: does the new setup still do
    # everything the old one did? It has three parts. (Lesson 7.4 builds such a
    # gate for changes to your own code; here the change comes from outside.)
    # PART 1, THE GOLDEN SET: real inputs with the expected answer, FROZEN. Both
    # setups answer exactly the same cases, so a difference in score comes from
    # the setup and not from the questions. Some cases are flagged HARD: each
    # fits two queues and the tie-break rule in the prompt decides (C12 moves a
    # booking AND asks about parts). A model's mistakes gather there, so the
    # gate counts them on their own line. The fingerprint below changes if
    # anyone edits the file: a different fingerprint is a different test, and
    # scores taken before and after must not be compared.
    hard = [case for case in CASES if case["hard"]]
    fingerprint = hashlib.sha256(GOLDEN_FILE.read_bytes()).hexdigest()[:12]
    show.value("golden set", f"{len(CASES)} cases, {len(hard)} flagged hard, fingerprint {fingerprint}")
    show.note(f"hard case {hard[1]['id']}: {hard[1]['message']}  =>  {hard[1]['expected']}")
    # PART 2, A TESTED GRADER. A grader is code, and code has bugs. An exact
    # match can fail a right answer ("Repair." is not "repair"); a loose match
    # can pass a wrong one ("repair or parts" contains "repair"). So before any
    # model is graded, the grader is run on answers whose verdict is known.
    # (Lesson 7.1 covers graders for answers that are not a single word.)
    known = [("repair", True), (" Repair.\n", True), ("parts", False), ("repair or parts", False), ("", False)]
    agreed = [grade(answer, {"expected": "repair"}) == verdict for answer, verdict in known]
    show.value("grader self-test", f"{sum(agreed)} of {len(known)} known answers graded as expected")
    if not all(agreed):
        show.note("The grader is wrong. Fix it first: every number below would be meaningless.")
    # PART 3, THE BAR. Today's setup answers the golden set RUNS times, BEFORE
    # any candidate result exists. A bar written after seeing the candidate
    # drifts toward whatever the candidate scored. See set_bar() for the rule.
    baseline = [run_once(CURRENT, [], run) for run in range(RUNS)]
    show.table([[f"run {number}", run["passed"], f"{run['hard_passed']} of {len(hard)}", run["stops"],
                 f"{run['p95']:.2f}", f"${run['per_1k_done']:.3f}"] for number, run in enumerate(baseline, 1)],
               ["today's setup", "pass", "hard", "stop reasons", "p95 s", "$/1k done"])
    bar = set_bar(baseline)
    show.note("Replayed from the script: illustrative numbers, not a measurement.")
    show.value("the bar: quality", f"pass >= {bar['passed']}, hard >= {bar['hard_passed']}, unusable replies = 0")
    show.value("the bar: limits", f"other stops <= {bar['other_stops']}, p95 <= {bar['p95']:.2f} s, "
               f"$/1k done <= {bar['per_1k_done']:.3f}")

    # ------------------------------------------------------------------ 4 --
    show.step("4. The candidate's first run: accepted by the API, blocked by the gate")
    # The candidate request passed preflight, so every call succeeds. A spot
    # check ("it answered") would stop here and ship. The gate does not.
    first = [run_once(CANDIDATE, [], run) for run in range(RUNS)]
    show_rounds([("candidate as written", first)], bar)
    print()
    # Read the failures one by one before trusting a count. "today" says in how
    # many of the baseline runs the case passed: 3 of 3 marks a real
    # regression, fewer marks a case that today's setup also gets wrong sometimes.
    replies, judged = first[0]["replies"], first[0]["judged"]
    failed = [case for case in CASES if not judged[case["id"]]["passed"]]
    show.table([[case["id"], "hard" if case["hard"] else "easy",
                 f"{sum(run['judged'][case['id']]['passed'] for run in baseline)} of {RUNS}",
                 replies[case["id"]]["stop_reason"], judged[case["id"]]["note"]] for case in failed],
               ["case", "kind", "today", "stop_reason", "candidate, run 1"])
    show.value("stop reasons, run 1", first[0]["stops"])
    # Two of those replies, in full. Neither is an API error: both are HTTP 200.
    for stop_reason, label in (("end_turn", "a correct answer that today's handler cannot find"),
                               ("refusal", "a declined request")):
        case = next((case for case in failed if replies[case["id"]]["stop_reason"] == stop_reason), None)
        if case:
            reply = replies[case["id"]]
            show.data({key: reply[key] for key in ("content", "stop_reason", "stop_details")},
                      f"{case['id']}: {label} (scripted, documented shape)")
    show.say(f"""
        Adaptive thinking decides per request how much to think and can skip it
        on simple ones, so hard cases are where a change in thinking bites first.
        In run 1 the candidate passes {first[0]['hard_passed']} of {len(hard)} hard cases (today: at least
        {bar['hard_passed']}) while its overall count still reads {first[0]['passed']} of {len(CASES)}.
        An overall count hides that. This is why hard cases get their own line.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. One fix at a time, each one sent back through the gate")
    # Change ONE thing, run the whole gate again, read what moved. Two changes at
    # once and you cannot say which one helped (lesson 3.4 does the same for
    # prompt edits). The fixes, in the order of the FIXES list:
    #   read_by_type       take the text blocks by type, not by position
    #   raise_max_tokens   50 -> 1024: the cap must hold the thinking AND the
    #                      answer. max_tokens is a ceiling, not a target: a
    #                      one-word reply costs the same under a larger cap
    #   check_stop_reason  branch on stop_reason before reading any content
    rounds, applied = [("candidate as written", first)], []
    for fix in FIXES:
        applied = applied + [fix]
        rounds.append(("+ " + fix, [run_once(CANDIDATE, applied, run) for run in range(RUNS)]))
    show_rounds(rounds, bar, explain_from=1)
    print()
    show.value("stop reasons, run 1", rounds[-1][1][0]["stops"])
    if gate(rounds[-1][1], bar):
        show.note("The last row still fails: this candidate is not ready. The reasons are listed above.")
    show.say("""
        A declined or cut-off reply does not go away when the handler learns to
        recognise it. It becomes a KNOWN outcome with a planned response (here, a
        person reads the message), and the gate still counts it against a limit.
        What the product does with a declined request is a product decision; the
        script declines one message so that the decision cannot be skipped.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Effort: sweep from the new model's default, then pin the result")
    # EFFORT (output_config.effort) sets how much work, thinking included, goes
    # into a reply (lesson 1.3). Three rules when the model changes:
    #   * do not carry a level over. The default differs by model, and the same
    #     level name can mean a different amount of work on a different model.
    #     Here there is nothing to carry: today's model has no effort setting;
    #   * SWEEP: run the gate at the new model's default and at the levels
    #     around it, and take the cheapest level that clears the WHOLE bar on
    #     every run;
    #   * then write the level into the request, even when it equals the
    #     default. A level you set stays put when the next model's default moves.
    sweep = [(f"effort {level}", [run_once(CANDIDATE, FIXES, run, level) for run in range(RUNS)]) for level in SWEEP]
    show_rounds(sweep, bar)
    chosen, chosen_cost = None, math.inf
    for level, (label, runs) in zip(SWEEP, sweep):
        cost = max(run["per_1k_done"] for run in runs)
        if not gate(runs, bar) and cost < chosen_cost:
            chosen, chosen_cost = level, cost
    print()
    show.value("default effort", f"{facts_for(CANDIDATE['model'])['default_effort']} on {CANDIDATE['model']}")
    show.value("pinned effort", chosen or "none: no level clears the bar, so the candidate is not ready")
    show.say("""
        A sweep can fail at both ends: too little effort loses hard cases, too much
        costs reply time and money for answers that were already right. The bar is
        the constraint; cost is what you minimise among the levels that clear it.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. The same harness on a live model: the prompt is part of the setup")
    # Everything so far was replayed. Here the handler and the grader meet real
    # replies: four cases, asked twice. Once with the OLD prompt (router-v3,
    # whose format used to be forced by the prefill the candidate rejects), once
    # with the candidate's prompt (router-v4). This is kind 3, behaviour: the
    # request is valid both times and only the wording differs. Re-read the
    # WHOLE prompt when the model changes: wording tuned for an older model can
    # make a newer one do more work than the task needs.
    # Which model answers depends on the back end: the script (offline), your
    # local model, or the pinned candidate on Claude. Eight short calls; at the
    # snapshot prices of the shipped candidate they stay under half a cent even
    # if every reply used its whole max_tokens (arithmetic, not a measured bill).
    final_tokens = RAISED_MAX_TOKENS if "raise_max_tokens" in FIXES else CANDIDATE["request"]["max_tokens"]
    live_model = CANDIDATE["model"] if provider == "claude" else None       # None = the back end's own model
    request = claude_request([{"role": "user", "content": by_id[CONFIG["live_sample"][0]]["message"]}],
                             system=CONFIG["prompts"][CANDIDATE["prompt_version"]], max_tokens=final_tokens,
                             effort=chosen, model=CANDIDATE["model"])
    show.data(dict(request, system=f"(prompt {CANDIDATE['prompt_version']})"),
              "The candidate request after the fixes, as sent to Claude (model and effort written out)")
    rows, answered_by = [], set()
    passes = {CURRENT["prompt_version"]: 0, CANDIDATE["prompt_version"]: 0}
    for version in passes:
        for case_id in CONFIG["live_sample"]:
            case = by_id[case_id]
            reply = chat([{"role": "user", "content": case["message"]}],
                         system=CONFIG["prompts"][version], max_tokens=final_tokens,
                         effort=chosen, model=live_model,     # effort is a Claude setting; other back ends ignore it
                         offline=SCRIPT["live_sample_offline"][version][case_id])
            answered_by.add(reply.model)
            # The live reply goes through the SAME handler (with all three fixes)
            # and grader as the rehearsal, passed as the plain dict they read.
            result = judge({"content": reply.content, "stop_reason": reply.stop_reason,
                            "stop_details": reply.stop_details}, case, FIXES)
            passes[version] += result["passed"]
            # One line, plain ASCII: a model may answer with line breaks or curly quotes.
            text = " ".join(reply.text.split()).encode("ascii", "replace").decode("ascii")
            rows.append([version, case_id, reply.stop_reason, text[:28] + ("..." if len(text) > 28 else ""),
                         result["note"]])
    show.table(rows, ["prompt", "case", "stop_reason", "reply (start)", "judged"])
    show.value("usable and right", ", ".join(f"{version}: {count} of {len(CONFIG['live_sample'])}"
                                             for version, count in passes.items()))
    show.note("Four cases prove the plumbing, not the quality. A reply that reads sensibly but is not "
              "a queue name is a failure: the router has nothing to route on.")
    if provider == "ollama":
        show.note("Real replies from your local model: they can differ from run to run. Compare with --offline.")
    # AFTER A SWITCH, CHECK WHO ANSWERED. Every reply names the model that wrote
    # it in its `model` field. One assertion in the deployment check catches a
    # config file that was not picked up. Compare whole IDs (same_model above).
    # The three pairs in the table are made-up examples of such a comparison:
    print()
    show.table([[target, answered, answered.startswith(target), same_model(answered, target)]
                for target, answered in (("claude-haiku-5-5", "claude-haiku-5-5"),
                                         ("claude-haiku-4-5", "claude-haiku-4-5-20251001"),
                                         ("claude-opus-5", "claude-opus-5-5"))],
               ["pinned target", "reply.model", "startswith()", "same_model()"])
    right = all(same_model(model, CANDIDATE["model"]) for model in answered_by)
    show.value("this run, answered by", f"{', '.join(sorted(answered_by))}: same_model() says {right}")
    if provider != "claude":
        show.note("False is expected here: only the claude back end calls the pinned candidate.")
    elif not right:
        show.note("The pinned model did not answer. In a real switch: stop and find out why.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. The staged switch and the way back")
    # An evaluation of 20 cases cannot contain every kind of message customers
    # send. So the candidate does not replace the current setup in one move.
    # It takes over in STAGES, and each stage must show agreed numbers before
    # the next one starts. Shadow comes first: the candidate answers copies of
    # real messages, nobody sees its answers, and the copies are billed.
    conversations = [f"conv-{number:04d}" for number in range(1000)]
    show.table([[stage["stage"], f"{stage['percent']}%",
                 len([c for c in conversations if uses_candidate(c, stage["percent"])]), stage["must_show"]]
                for stage in CONFIG["rollout"]["stages"]],
               ["stage", "share", "of 1,000", "before moving on, the stage must show"])
    # WHOLE CONVERSATIONS, never single requests: uses_candidate() looks only at
    # the conversation ID. A conversation that is on the candidate at 5% is
    # still on it at 50% (its bucket number does not change), so follow-up
    # messages never change model. This matters for cost as well as for
    # consistency: the prompt cache is kept per model, so a model switch in the
    # middle of a conversation starts the cache from nothing (lesson 1.7).
    # Rate limits are set per model as well (a few models share one pool with
    # a sibling): the old model's headroom says nothing about the new one, so
    # check the candidate's own limits before the larger stages.
    print()
    show.table([[row["if_the_stage_shows"], row["then"]] for row in CONFIG["rollout"]["responses"]],
               ["if a stage shows", "the response agreed in advance"])
    # THE WAY BACK. A rollback restores the WHOLE previous setup, tested before
    # the first stage. Two checks make that concrete. First, lint the candidate
    # request against the OLD model: a rollback that changes only the model ID
    # would send the new request to a model that rejects part of it. Second,
    # look up the rollback target's life cycle: a model that retires stops
    # being a way back on its retirement date.
    final_request = dict(CANDIDATE["request"], max_tokens=final_tokens)
    if chosen:
        final_request["output_config"] = {"effort": chosen}
    print()
    for label, text in CONFIG["rollout"]["rollback"].items():
        show.value("rollback " + label, text)
    for line in preflight({"request": final_request, "prefill": None}, CURRENT["model"]):
        show.note(f"The model ID alone is not a rollback. Sent to {without_date(CURRENT['model'])}, "
                  f"the candidate request is {line}")
    show.note(f"Rollback target {CURRENT['model']}: {lifecycle_text(CURRENT['model'], today)}.")
    # EVERY FAILURE BECOMES A CASE. A wrong answer found in a stage is written
    # into the golden set with the answer a person confirmed. The set grows,
    # its fingerprint changes, and the bar is measured again from the baseline.
    # That is how this release makes the next one safer. Move the test scripts
    # and the evaluation to the new setup as well: a test that still calls the
    # old model no longer tests what production runs.
    # NEIGHBOURS. This step shows the ladder for one model change. Lesson 10.5
    # drives a ladder of stages from live health numbers, with a rollback that
    # fires on its own, and pins tool versions in the same release bundle; lesson
    # 11.5 compares old and new in the first hour and the first day on a model;
    # lesson 16.3 climbs the same shadow-first ladder for an AI code reviewer.

    # ------------------------------------------------------------------ 9 --
    show.step("9. Rehearse the way back: prove the rollback, list what it cannot undo")
    # Ordering a rollback quickly is right. Believing that it worked, without a
    # check, is not. Here is a log of two simulated hours of traffic: the 5%
    # stage is on from minute 0, something goes wrong, and the service desk lead
    # orders the rollback at ROLLBACK_MINUTE. The log is simulated (fixed seed),
    # not a measurement. Two questions follow.
    # QUESTION 1: did the rollback happen? The config file says so the moment it
    # is saved. The replies say so only when every server has reloaded it. So
    # the check reads the `model` field of every reply after the rollback
    # (same_model() from step 7), server by server. Here one server of four
    # reloads LATE_SERVER_MINUTES late and keeps calling the candidate.
    # Count the right replies: 95% of the conversations were on the old model
    # all along, so their replies prove nothing. Only the conversations of the 5%
    # share can show whether a server has changed back.
    rng = random.Random(15)
    log = []                                            # one row per reply
    for conv in conversations:
        start, messages, server = rng.randrange(120), rng.randint(1, 4), rng.randrange(1, 5)
        for turn in range(messages):
            minute = start + 4 * turn                   # a follow-up every four minutes
            switched_off = minute >= ROLLBACK_MINUTE + (LATE_SERVER_MINUTES if server == 4 else 0)
            in_share = uses_candidate(conv, 5)
            on_candidate = in_share and not switched_off
            log.append({"conv": conv, "minute": minute, "server": server, "in_share": in_share,
                        "model": CANDIDATE["model"] if on_candidate else CURRENT["model"]})
    after = [row for row in log if row["minute"] >= ROLLBACK_MINUTE]
    stray = [row for row in after if same_model(row["model"], CANDIDATE["model"])]
    show.table([[f"server {server}"] + [len([row for row in rows if row["server"] == server])
                                        for rows in (after, [row for row in after if row["in_share"]], stray)]
                for server in range(1, 5)],
               ["after the rollback", "replies", "of these, in the 5% share", "still from the candidate"])
    clean_from = ROLLBACK_MINUTE
    if stray:
        clean_from = max(row["minute"] for row in stray) + 1
        show.note(f"Not rolled back at minute {ROLLBACK_MINUTE}, whatever the config file said: {len(stray)} later "
                  f"replies came from the candidate, the last at minute {clean_from - 1}.")
    # So count again from the minute after the last stray reply. The rollback is
    # proven when EVERY server has answered conversations of the 5% share since
    # then, all from the old model. "0 from the candidate" out of 0 is no proof.
    proof = [row for row in after if row["in_share"] and row["minute"] >= clean_from]
    servers_seen = len({row["server"] for row in proof})
    show.note(f"From minute {clean_from} on: {len(proof)} replies in the 5% share, from {servers_seen} of 4 servers, "
              f"none from the candidate. Rollback {'proven' if servers_seen == 4 else 'NOT proven yet'}.")
    # QUESTION 2: what does the rollback NOT undo? It changes what happens
    # NEXT. Everything the candidate already did stays done:
    #   * replies already sent. Here each one routed a message to a queue, so a
    #     person re-checks those messages (a router that called tools would also
    #     have refunds issued or bookings moved that stay done);
    #   * conversations that started on the candidate and go on after the
    #     rollback now change model half-way. Keep sending their WHOLE history.
    #     The documentation says a thinking block the new model cannot use is
    #     dropped by the API for that request, with no error and no charge. The
    #     same page lists Claude Haiku 4.5 among the earlier models that read
    #     only each other's blocks, so it does not read Claude Haiku 5.5's: the
    #     old model answers without that reasoning. Do not strip the blocks
    #     yourself. The candidate can read them again if the conversation returns
    #     to it with the same system prompt and the same earlier messages;
    #   * a candidate that comes back with a CORRECTED prompt is another matter.
    #     Claude Haiku 5.5 checks that nothing before a thinking block changed,
    #     the system prompt included, and a request that fails this check can get
    #     a 400 error. So give a corrected candidate new conversations only;
    #   * where prompt caching is on, those conversations start the cache again,
    #     because it is kept per model (step 8). This router has no cache to
    #     lose: its requests set no cache_control, and on the Claude API
    #     Claude Haiku 4.5 caches no prompt shorter than 4,096 tokens.
    sent = [row for row in log if same_model(row["model"], CANDIDATE["model"])]
    candidate_convs = {row["conv"] for row in sent}
    moved = {row["conv"] for row in after if row["conv"] in candidate_convs
             and same_model(row["model"], CURRENT["model"])}
    print()
    show.table([["replies sent by the candidate", len(sent), "a person re-checks where each message was routed"],
                ["conversations that change model half-way", len(moved),
                 "send the whole history; expect answers without the earlier reasoning"]],
               ["what the rollback cannot undo", "count", "what to do instead"])
    show.note("Simulated log: the counts show the method, not a real incident. Lesson 12.3 plays a "
              "whole incident, with a rollback as one of the remedies; lesson 9.4 replays stored "
              "session starts through a check before a model change.")

    show.takeaways([
        "A model change is a release: pin the whole setup, test it, stage it, and keep the way back.",
        "Expect three kinds of change: requests that fail, defaults that move silently, and "
        "behaviour that shifts. Reading finds the first two; only an evaluation finds the third.",
        "The regression evaluation is the gate. Its bar comes from today's setup, measured "
        "more than once, before the candidate is run.",
        "Read the gate as a whole: pass count, hard cases, stop reasons, reply time and cost per "
        "completed task. Set effort and max_tokens for the new model by measurement.",
        "Every failure found on the way becomes a permanent case.",
        "A rollback is done when the replies say so, not the config file, and it cannot recall what "
        "the candidate already sent.",
    ])

    # TRY THIS
    # --------
    # 1. Delete "raise_max_tokens" from FIXES at the top and run with --offline.
    #    Step 5 ends in FAIL: the cut-off replies are handled now, but the gate
    #    still counts them, and it names each reason.
    # 2. In data/05_model_facts.json set "default_effort" of claude-haiku-5-5 to
    #    "high". No request changed, yet step 5 now ends in FAIL on reply time:
    #    a silent default change, seen from inside. Step 6 shows the cure.
    # 3. In data/05_release_config.json raise "p95_seconds_limit" to 4.0. Effort
    #    "high" clears the bar too. Which level does step 6 pin, and why?
    # 4. In the same file add "tool_choice": {"type": "any"} to the current
    #    request and set the candidate model to "claude-opus-5-5": step 2 lists
    #    one more rejected part.


if __name__ == "__main__":
    run_lesson(main)
