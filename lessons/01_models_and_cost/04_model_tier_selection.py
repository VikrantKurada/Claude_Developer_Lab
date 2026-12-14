"""
Lesson 1.4: Choosing a model tier you can defend

WHAT YOU WILL LEARN
-------------------
* What the Claude tiers trade against each other: capability, speed and price.
* The order of a sound choice: hard constraints eliminate, a small evaluation
  ranks, cost per completed task decides.
* Why the hardest cases get their own line, and why a wrong answer has a price.
* Two moves to try before "use a smaller model": a lower effort level, and
  routing the easy requests to a small model.
* How to compare two routing signals: count and price each router's mistakes
  in both directions, against the cheapest single model and effort level that
  clears the bar.
* How to write the choice down as a decision record.

WHY IT MATTERS
--------------
"Which model do we use?" comes up in every project, and the two quick answers
are both expensive. "The biggest one" overpays on every request. "The cheapest
one" pays later, in wrong answers that people must catch and fix. A choice
backed by a written bar, a small set of test cases and a cost figure survives a
budget review, a quality complaint and the next model release. A model name on
its own is a guess.

HOW TO RUN
----------
    python run.py 1.4                    six tickets answered live by your local model
    python run.py 1.4 --offline          scripted replies, the same output every time
    python run.py 1.4 --provider claude  a small live sample on the Claude tiers

The comparison of Claude tiers is replayed from data/04_triage_recorded_runs.json.
That recording is ILLUSTRATIVE: it was written by hand to make the method
visible. It is not a measurement of any model.

WORDS USED
----------
tier             a family of models at one capability and price level
configuration    one model plus its settings (here: the model and its effort level)
hard constraint  a pass-or-fail limit: a model that fails one is out, however good
golden set       a frozen list of real inputs, each with the answer you expect
hard tail        the small share of inputs that are much harder than the typical one
p95 latency      the time that 95 requests out of 100 finish within
effort           a Claude setting for how much work goes into a reply (low ... max)
router           code that picks the model for a request before it is answered
misroute         a router mistake: a hard request sent to the small model (under-
                 routing) or an easy one sent to the large model (over-routing)
"""

import json
import math
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, claude_client, claude_request, current_provider, run_lesson, show  # noqa: E402

# SOURCES (the order "tune effort first, add a second model later" in steps 5 and 8;
# read December 2026)
#   https://platform.claude.com/docs/en/about-claude/models/optimizing-for-cost-and-intelligence
#   https://platform.claude.com/docs/en/about-claude/models/choosing-a-model

DATA = Path(__file__).resolve().parent / "data"
CARDS = json.loads((DATA / "04_model_cards.json").read_text(encoding="utf-8"))
RECORDED = json.loads((DATA / "04_triage_recorded_runs.json").read_text(encoding="utf-8"))
PROMPT = (DATA / "04_triage_prompt.txt").read_text(encoding="utf-8")
CASES = [json.loads(line) for line in
         (DATA / "04_triage_golden.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
CARD_BY_ID = {card["id"]: card for card in CARDS["models"]}

# WHAT THE PRODUCT NEEDS. Fill this in BEFORE trying any model. If the bar is
# written after the results are in, it drifts toward whatever the favourite
# model happened to score, and the "evaluation" only confirms a choice already made.
NEEDS = {
    # Hard constraints you can check by reading documentation (step 2).
    "zero_data_retention": True,       # our contract: prompts and replies are not stored
    "largest_prompt_tokens": 240_000,  # the biggest ticket ever seen had a long log pasted in
    "needs_forced_tool_choice": False,  # True if the code must force one named tool call
    "needs_batch": True,               # a nightly re-triage runs through the batch API
    "platform": "claude_api",          # where the product calls Claude from
    # Hard constraints you can only check by measuring (steps 4 and 7).
    "p95_seconds_max": 3.0,            # the desk tool shows the result when it is complete
    "tickets_per_month": 150_000,
    "monthly_budget_usd": 1_000,       # the price cap
    # The quality bar. The hard tail has its OWN bar: see step 4 for why.
    "min_pass_rate": 0.95,
    "min_hard_pass_rate": 0.90,
    # What one wrong triage costs outside the model: here, about a minute of a
    # person's time to notice the ticket is in the wrong queue and move it.
    "wrong_answer_cost_usd": 0.40,
}

# The reply must be JSON of exactly this shape ("structured output", lesson 3.6).
# On Claude the schema travels as output_config.format and the reply is held to
# it, unless the reply is cut off or refused (grade() checks stop_reason for
# that). A local model gets the same schema through Ollama's `format` field.
SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string",
                     "enum": ["booking", "repair_status", "billing", "warranty", "parts"]},
        "urgency": {"type": "string", "enum": ["low", "normal", "high"]},
        "reason": {"type": "string"},
    },
    "required": ["category", "urgency", "reason"],
    "additionalProperties": False,
}

# A cap on reply length, the SAME for every configuration so the comparison is
# fair. It is generous on purpose: on Claude, thinking tokens count toward
# max_tokens, so a tight cap can cut the reply off before the JSON is written.
MAX_TOKENS = 1024

LOCAL_SAMPLE = ["T02", "T06", "T12", "T19", "T21", "T24"]   # three easy, three hard
CLAUDE_SAMPLE = ["T06", "T19"]                              # one easy, one hard
ROUTE_MAX_WORDS = 20      # the router in step 6 calls a ticket "short" up to this length
# The second signal, used in step 8: words that mark a ticket as risky. They follow
# the description of a hard ticket in step 1: a safety part or damage mentioned
# ("brake", "crack", "hot"), or a contrast word that often joins two issues in one
# message ("but", "also", "not"). They were also picked AFTER reading the golden
# tickets, which step 8 comes back to. Exact words, after lower-casing and
# stripping punctuation, so "brakes" must be listed on its own.
ROUTE_RISK_WORDS = {"brake", "brakes", "crack", "cracked", "crash", "crashed", "hot",
                    "fork", "battery", "but", "also", "not"}


def screen(card: dict, needs: dict) -> list[str]:
    """Hard constraints: the reasons this model cannot be used at all.
    An empty list means the model stays in. No score is involved: pass or fail."""
    reasons = []
    if needs["zero_data_retention"] and card["requires_30_day_retention"]:
        reasons.append("requires 30-day data retention; we keep none")
    if needs["largest_prompt_tokens"] + MAX_TOKENS > card["context_window"]:
        reasons.append(f"{card['context_window']:,}-token window cannot hold our largest prompt")
    if MAX_TOKENS > card["max_output"]:
        reasons.append(f"cannot write a {MAX_TOKENS:,}-token reply")
    if needs["needs_forced_tool_choice"] and not card["accepts_forced_tool_choice"]:
        reasons.append("rejects a forced tool_choice")
    return reasons


def ask(case: dict, model: str | None, effort: str | None, script: dict, display: bool = False) -> dict:
    """Send ONE ticket to ONE configuration and keep what the evaluation needs.

    To compare configurations fairly, everything here is identical between them
    (prompt, schema, max_tokens) except the two things under test: the model and
    the effort level. `script` is the recorded reply the offline back end plays."""
    reply = chat(
        [{"role": "user", "content": case["ticket"]}],
        system=PROMPT, max_tokens=MAX_TOKENS, output_schema=SCHEMA,
        model=model, effort=effort,
        offline={"text": json.dumps(script["reply"]),
                 "usage": {"input_tokens": script["input_tokens"],
                           "output_tokens": script["output_tokens"]}},
    )
    if display:
        show.reply(reply, label=f"reply to {case['id']}")
    return {
        "text": reply.text,
        "stop_reason": reply.stop_reason,
        # usage is the billing record: these counts, not your own estimate of the
        # prompt size, are what the invoice is computed from. Output tokens
        # include the model's thinking, whether or not its text is shown to you.
        "input_tokens": reply.usage.get("input_tokens", 0),
        "output_tokens": reply.usage.get("output_tokens", 0),
        # Wall-clock time for the WHOLE reply. That is the right latency measure
        # here because code consumes the answer when it is complete. If a person
        # watched the text stream in, the time until the first visible text
        # would matter more. Measure the latency your product actually shows.
        # On Claude, the first request with a new JSON schema also pays a one-time
        # compilation cost (the compiled schema is then cached for 24 hours from
        # its last use), so leave the very first call out of a latency comparison.
        "seconds": reply.seconds,
    }


def grade(result: dict, case: dict) -> tuple[bool, str]:
    """A code grader: compare the reply with the golden answer, field by field.
    It never raises: anything a model can send back becomes a pass or a fail.
    (The free-text `reason` is not graded. Lesson 7.1 covers graders for text.)"""
    if result["stop_reason"] != "end_turn":           # cut off, refused, ...: not usable
        return False, f"FAIL: stopped with {result['stop_reason']}"
    try:
        answer = json.loads(result["text"])
    except ValueError:
        return False, "FAIL: not valid JSON"
    if not isinstance(answer, dict):
        return False, "FAIL: not a JSON object"
    got = {key: str(answer.get(key, "")).strip().lower() for key in ("category", "urgency")}
    if got == case["expected"]:
        return True, "pass"
    return False, f"FAIL: {got['category']}/{got['urgency']}"


def cost_usd(result: dict, model: str | None) -> float:
    """List-price cost of one reply: tokens times the price per million tokens.
    A local model has no card and no per-token bill, so it costs 0 here.
    (lab/pricing.py does the same sum with caching and batch added, but without
    the Haiku 5.5 long-prompt rule below: lesson 1.6.)"""
    card = CARD_BY_ID.get(model or "")
    if card is None:
        return 0.0
    price_in, price_out = card["input_per_mtok"], card["output_per_mtok"]
    # Haiku 5.5 is priced by prompt length: a request whose prompt is over 100,000
    # tokens pays five times the price for input AND output. Our typical ticket is a
    # few hundred tokens, but the 240,000-token one in NEEDS would pay this rate.
    # The prompt length counts ALL input tokens, cache reads and cache writes
    # included. This lesson sends no cache_control, so input_tokens is the whole
    # prompt; with caching you would add usage's two cache fields first.
    if result["input_tokens"] > card.get("long_prompt_over", math.inf):
        price_in, price_out = card["long_input_per_mtok"], card["long_output_per_mtok"]
    return (result["input_tokens"] * price_in + result["output_tokens"] * price_out) / 1_000_000


def summarise(name: str, results: dict, needs: dict) -> dict:
    """One row of the comparison. `results` maps a case id to its result."""
    cases = [case for case in CASES if case["id"] in results]
    passed = [case for case in cases if grade(results[case["id"]], case)[0]]
    hard = [case for case in cases if case["hard"]]
    hard_passed = [case for case in passed if case["hard"]]
    seconds = sorted(results[case["id"]]["seconds"] for case in cases)
    spend = sum(results[case["id"]]["cost"] for case in cases)
    wrong = len(cases) - len(passed)
    row = {
        "name": name, "n": len(cases), "passed": len(passed),
        "pass_rate": len(passed) / len(cases),
        "hard_n": len(hard), "hard_passed": len(hard_passed),
        "hard_pass_rate": len(hard_passed) / len(hard) if hard else 1.0,
        # p95 by the nearest-rank method: sort the times, take the one 95% of the way up.
        # With 24 tickets that is simply the second-slowest reply. A percentile needs
        # roughly ten requests beyond it to be read at all, so a trustworthy p95 needs
        # on the order of 200 timed requests (production timing logs are the usual
        # source). Here it is indicative only.
        "p95": seconds[math.ceil(0.95 * len(seconds)) - 1],
        "per_request": spend / len(cases),      # what ASKING costs
        "per_completed": math.inf,              # what a RIGHT answer costs (filled in below)
        "all_in": math.inf,                     # the same, with the cost of wrong answers added
    }
    if passed:                                  # nothing passed: both stay infinite
        row["per_completed"] = spend / len(passed)
        row["all_in"] = (spend + wrong * needs["wrong_answer_cost_usd"]) / len(passed)
    return row


def misses(row: dict, needs: dict) -> list[str]:
    """Why a measured configuration does not clear the bar (empty list: it does)."""
    reasons = []
    if row["pass_rate"] < needs["min_pass_rate"]:
        reasons.append(f"pass rate {row['pass_rate']:.0%} < {needs['min_pass_rate']:.0%}")
    if row["hard_pass_rate"] < needs["min_hard_pass_rate"]:
        reasons.append(f"hard tail {row['hard_pass_rate']:.0%} < {needs['min_hard_pass_rate']:.0%}")
    if row["p95"] > needs["p95_seconds_max"]:
        reasons.append(f"p95 {row['p95']:.1f} s > {needs['p95_seconds_max']:.1f} s")
    monthly = row["per_request"] * needs["tickets_per_month"]
    if monthly > needs["monthly_budget_usd"]:
        reasons.append(f"${monthly:,.0f} a month > ${needs['monthly_budget_usd']:,}")
    return reasons


def per_1k(dollars: float) -> str:
    """Dollars for 1,000 tickets: single-request costs are too small to read."""
    return "none passed" if dollars == math.inf else f"${dollars * 1000:,.2f}"


def show_rows(rows: list[dict]) -> None:
    show.table(
        [[row["name"], f"{row['passed']}/{row['n']}", f"{row['hard_passed']}/{row['hard_n']}",
          f"{row['p95']:.1f}", per_1k(row["per_request"]), per_1k(row["per_completed"]),
          per_1k(row["all_in"])] for row in rows],
        ["configuration", "pass", "hard tail", "p95 s", "per 1k asked", "per 1k done", "incl. wrong"],
    )


def main() -> None:
    show.title("Lesson 1.4: Choosing a model tier you can defend")
    provider = current_provider()

    # ------------------------------------------------------------------ 1 --
    show.step("1. Before any model: the task, the test cases and the bar")
    # THE GOLDEN SET. 24 real-looking tickets, each with the answer we expect,
    # frozen in data/04_triage_golden.jsonl. Every configuration answers the SAME
    # 24, so a difference in score comes from the model and not from the luck of
    # the draw. Six are flagged `hard` in advance: several issues in one message,
    # a misleading word, a safety problem mentioned in passing.
    # How many cases? Roughly 20-30 frozen real requests are enough to decide one
    # change at a time. For a production cut-over the published guidance is
    # around fifty cases and at least five runs of each configuration, because a
    # model can answer the same input differently on two runs (lesson 1.2).
    hard_cases = [case for case in CASES if case["hard"]]
    show.value("task", "triage a service-desk ticket: category, urgency, one-line reason")
    show.value("golden set", f"{len(CASES)} frozen tickets, {len(hard_cases)} of them flagged hard")
    for label, case in (("easy", CASES[1]), ("hard", hard_cases[1])):
        show.note(f"{label} case {case['id']}: {case['ticket']}  =>  "
                  f"{case['expected']['category']} / {case['expected']['urgency']}")
    show.data(NEEDS, "What the product needs (NEEDS, at the top of this file)")

    # ------------------------------------------------------------------ 2 --
    show.step("2. The candidates, and the hard constraints that remove some")
    # TIERS. Claude models come in families that trade capability against speed
    # and price: Haiku (fast, cheap, high volume), Sonnet (speed and
    # intelligence balanced), Opus (long-running agentic coding and knowledge
    # work), Fable (demanding reasoning and long-horizon agentic work; the most
    # capable tier open to all customers). Each step up costs twice as much per
    # token, or more. The cards are a dated snapshot; the data file names its
    # sources.
    # Current guidance (December 2026): for most work start with Opus 5.5, then
    # test whether a lower effort level, Sonnet 5.5 or Haiku 5.5 still clears
    # your bar, comparing cost per completed task. Move up to Fable 5.2 for
    # demanding reasoning and long-horizon agentic work, or when your evaluation
    # of Opus 5.5 at higher effort still falls short.
    show.table(
        [[card["id"], f"${card['input_per_mtok']:.2f} / ${card['output_per_mtok']:.2f}",
          f"{card['context_window']:,}", f"{card['max_output']:,}",
          card["default_effort"] or "(no setting)", card["latency_class"] or "(not listed)"]
         for card in CARDS["models"]],
        ["model", "$/MTok in / out", "window", "max out", "default effort", "speed"],
    )
    show.note(f"Read on {CARDS['read_on']}. MTok = one million tokens. Speed is the documentation's "
              "comparative label, not a measurement. Haiku 5.5 costs five times as much on "
              "prompts over 100,000 tokens.")
    for card in CARDS["models"]:
        show.note(f"{card['tier']}: {card['made_for']}")
    print()

    # HARD CONSTRAINTS COME FIRST. They are pass or fail, and no amount of quality
    # buys a model back in. Checking them takes minutes of reading; an evaluation
    # takes hours and money. Do it the other way round and you may crown a winner
    # you are not allowed to use. Three kinds, all real rules of these models:
    #   * data retention: Fable 5.2 requires 30-day retention; an organisation
    #     with zero data retention gets HTTP 400 on every request;
    #   * size: the largest prompt plus the reply must fit the context window,
    #     and the reply must fit the model's maximum output;
    #   * features: Sonnet 5.5, Opus 5.5 and Fable 5.2 reject a forced
    #     tool_choice ("any" or a named tool) with HTTP 400; Haiku 5.5 accepts it.
    # A latency ceiling and a price cap are hard constraints too, but they need a
    # measurement, so they are applied to the results in step 7.
    kept, rejected = [], {}
    for card in CARDS["models"]:
        reasons = screen(card, NEEDS)
        if reasons:
            rejected[card["id"]] = "; ".join(reasons)
        else:
            kept.append(card["id"])
        show.value(card["id"], "OUT: " + "; ".join(reasons) if reasons else "kept")
    # PLATFORM AVAILABILITY is a constraint on where you run, not on the tier: the
    # Message Batches API exists on the Claude API, Claude Platform on AWS and
    # Claude Models on Google Cloud (Anthropic managed), and not on Amazon
    # Bedrock, Google's Vertex AI or Microsoft Foundry (December 2026; check the
    # feature availability tables before you rely on it).
    if NEEDS["needs_batch"]:
        on_platform = CARDS["platform_features"]["message_batches"].get(NEEDS["platform"], False)
        show.value("batch on " + NEEDS["platform"],
                   "available" if on_platform else "NOT AVAILABLE: change platform or drop the batch job")
    if not kept:
        show.note("No model survives the hard constraints. In a project you stop here and "
                  "renegotiate one of them; the steps below have nothing to compare.")

    # CHECK A CARD AGAINST THE LIVE API (Claude only). The Models API reports a
    # model's limits and a tree of capabilities, each ending in a "supported"
    # flag. Use it in a deployment check so a stale card cannot mislead you.
    # The limits are plain attributes; `capabilities` is a nested dict.
    info, origin = None, "live answer"
    if provider == "claude" and kept:
        client = claude_client()
        import anthropic                      # present: the claude back end needs it
        try:
            # to_dict() gives plain nested dicts, whatever SDK version is installed.
            info = client.models.retrieve(kept[0]).to_dict()
        except anthropic.APIError as error:
            show.note(f"The Models API gave no answer here ({type(error).__name__}). It is not "
                      "offered on every platform; fall back to the documentation.")
    else:
        origin = "recorded example, illustrative, not a live answer"
        info = {"id": "claude-opus-5-5", "max_input_tokens": 1000000, "max_tokens": 128000,
                "capabilities": {"structured_outputs": {"supported": True},
                                 "effort": {"supported": True, "low": {"supported": True}}}}
    if info:
        capabilities = info.get("capabilities") or {}
        show.note(f'm = client.models.retrieve("{info.get("id")}")   ({origin})')
        show.table([
            ["m.max_input_tokens", info.get("max_input_tokens"), "the context window"],
            ["m.max_tokens", info.get("max_tokens"), "the longest reply"],
            ['m.capabilities["structured_outputs"]["supported"]',
             capabilities.get("structured_outputs", {}).get("supported"), "can it take SCHEMA?"],
            ['m.capabilities["effort"]["low"]["supported"]',
             capabilities.get("effort", {}).get("low", {}).get("supported"), "can it run at low effort?"],
        ], ["expression", "value", "answers"])

    # ------------------------------------------------------------------ 3 --
    show.step("3. One harness for every configuration: ask, record, grade")
    # A CONFIGURATION is a model plus its settings; here, model and effort level.
    # The harness is three small functions above: ask() sends one ticket and
    # records the reply with its token usage and time, grade() compares it with
    # the golden answer, summarise() turns a set of results into one table row.
    # claude_request() builds the exact arguments ask() would send to Claude,
    # without sending anything, so you can see what differs between configurations.
    recorded = [config for config in RECORDED["configurations"] if config["model"] in kept]
    by_id = {case["id"]: case for case in CASES}
    differences = []
    for config in recorded:
        request = claude_request([{"role": "user", "content": CASES[0]["ticket"]}], system=PROMPT,
                                 max_tokens=MAX_TOKENS, output_schema=SCHEMA,
                                 model=config["model"], effort=config["effort"])
        if not differences:                    # print the first request once, shortened
            shown = dict(request, system="(the triage prompt, the same every time)")
            shown["output_config"] = dict(request["output_config"], format="(the JSON schema, the same every time)")
            show.data(shown, "The request for the first configuration, as Claude would receive it")
        differences.append([config["name"], request["model"], request["output_config"]["effort"]])
    if differences:
        show.table(differences, ["configuration", "model", "output_config.effort"])
        show.note("Those two fields are all that changes from row to row.")
    for model in kept:
        if model not in [config["model"] for config in recorded]:
            show.note(f"{model} passed the constraints but has no recorded runs. In a project "
                      "it would now join the evaluation.")
    print()

    if provider == "claude":
        # A real comparison of Claude tiers spends money, so the default is a
        # two-ticket sample (a few cents) and the full run asks first.
        live_configs, sample = recorded, CLAUDE_SAMPLE
        estimate = sum(cost_usd(run, config["model"]) for config in recorded for run in config["runs"].values())
        if recorded and show.confirm(f"Run all {len(CASES)} cases on {len(recorded)} configurations "
                                     f"(about ${estimate:.2f} going by the recorded token counts)?"):
            sample = [case["id"] for case in CASES]
    else:
        # Local model or offline: one configuration, six tickets. Offline plays
        # back the recorded replies of the smallest tier, so the output is the
        # same every run and the seconds are near zero (nothing is computed).
        name = "local model" if provider == "ollama" else "scripted replies"
        live_configs = [{"name": name, "model": None, "effort": None,
                         "runs": RECORDED["configurations"][0]["runs"]}]
        sample = LOCAL_SAMPLE
        if provider == "offline":
            show.note("Offline: the six replies below are the recording of the first configuration, played back.")
        show.note("To send these tickets to the Claude tiers:  python run.py 1.4 --provider claude")

    live_results, first = {}, True
    for config in live_configs:
        results, detail = {}, []
        for case_id in sample:
            case = by_id[case_id]
            result = ask(case, config["model"], config["effort"], config["runs"][case_id],
                         display=first)                # print the very first reply in full
            first = False
            result["cost"] = cost_usd(result, config["model"])
            results[case_id] = result
            detail.append([case_id + (" hard" if case["hard"] else ""),
                           f"{case['expected']['category']}/{case['expected']['urgency']}",
                           grade(result, case)[1],
                           f"{result['input_tokens']} / {result['output_tokens']}", f"{result['seconds']:.1f}"])
        live_results[config["name"]] = results
        show.value("configuration", config["name"])
        show.table(detail, ["case", "expected", "graded", "tokens in / out", "seconds"])
    if provider == "ollama":
        show.note("Real measurements on this machine. The first call includes loading the model. "
                  "If the model misses hard cases, that is the effect this lesson is about.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. The comparison: quality, latency and cost per completed task")
    # WHICH NUMBERS DECIDE. If the full live run was confirmed, the live results
    # do. Otherwise the recorded runs stand in for a measurement you would make.
    full_live = provider == "claude" and len(sample) == len(CASES)
    if full_live:
        results_by_name, evidence = live_results, "measured live in this run"
    else:
        # The recording stores each reply already parsed. Rebuild it into the
        # same shape ask() returns (reply text, stop_reason, cost), so grade()
        # and summarise() treat recorded and live results exactly alike.
        results_by_name = {}
        for config in recorded:
            results_by_name[config["name"]] = {
                case_id: dict(run, text=json.dumps(run["reply"]), stop_reason="end_turn",
                              cost=cost_usd(run, config["model"]))
                for case_id, run in config["runs"].items()}
        evidence = "ILLUSTRATIVE recording shipped with the lesson, not a measurement"
        if live_results:
            show_rows([summarise(name, results, NEEDS) for name, results in live_results.items()])
            show.note(f"Above: this run's own sample of {len(sample)} tickets. Far too few to decide "
                      "anything: one answer moves the pass rate by many points. Below: the recording.")
            if provider != "claude":
                show.note("The sample has no per-token bill, so its cost columns hold only the "
                          "price of its wrong answers.")
            print()
    rows = [summarise(name, results, NEEDS) for name, results in results_by_name.items()]
    if rows:
        show_rows(rows)
        show.note(f"Evidence: {evidence}.")
        show.note("p95 from 24 replies is the second-slowest one: a hint. Confirm a latency "
                  "limit on a few hundred timed requests.")
    else:
        show.note("No configuration passed step 2, so there is nothing to compare.")
    # HOW TO READ THE TABLE.
    # per 1k asked   what 1,000 requests cost. The smallest tier nearly always wins
    #                this column, which is why it is the wrong column to decide on.
    # per 1k done    COST PER COMPLETED TASK: total spend divided by the number of
    #                CORRECT answers. Every reply is billed, right or wrong, so
    #                failures make each success dearer.
    # incl. wrong    the same, after adding what each wrong answer costs outside
    #                the model (NEEDS["wrong_answer_cost_usd"]). A re-routed ticket,
    #                a retry, a refund: this is usually far larger than the tokens.
    # hard tail      reported on its own line because an average hides it. On
    #                typical cases every tier looks alike and the cheapest looks
    #                best; the tiers differ on the hard cases, and that is where
    #                the wrong-answer money goes. A 96% overall pass rate can
    #                hide a model that misses one hard case in six.
    # p95 s          a hard constraint that needed a measurement: at most 1 request
    #                in 20 is slower than this. From 24 tickets it is only a hint
    #                (see summarise()); confirm the latency limit on a few hundred
    #                timed requests before you rely on it.
    if rows:
        show.value("cheapest to ask", min(rows, key=lambda row: row["per_request"])["name"])
        show.value("cheapest to rely on", min(rows, key=lambda row: row["all_in"])["name"]
                   + "  (lowest 'incl. wrong')")
        show.say("""
            When those two names differ, price per token was pointing at the wrong
            model: the failures it does not show are paid for somewhere else.
        """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Before changing tier, change effort")
    # EFFORT is a request setting (output_config.effort: low, medium, high,
    # xhigh, max) that scales how much thinking (and, in an agent, how much
    # tool-call work) goes into a reply WITHOUT changing the model. Lower effort
    # normally means fewer output tokens and a faster reply. So the comparison
    # has two axes, model and effort, and a stronger model at lower effort can
    # be the cheaper cell: in the recording
    # "opus-5-5 @ low" costs less per 1,000 asked than "sonnet-5-5 @ high".
    # The method for stepping down, one notch at a time, each notch checked
    # against the evaluation (a cheaper setting nobody tested is a hope):
    #   * sweep effort on the current model before stepping down a tier;
    #   * if the lowest level still passes, drop ONE tier and sweep again;
    #   * the API default differs by model (medium on Opus 5.5 and Haiku 5.5, high
    #     on Sonnet 5.5 and Fable 5.2), so after a tier change start again from
    #     the new model's own default instead of carrying a level over.
    # Effort is a Claude setting. A local model ignores it (lesson 1.3).
    # The recording holds one model at two levels: Opus 5.5 at medium and at low.
    model_of = {config["name"]: config["model"] for config in recorded}
    swept = [row for row in rows if model_of.get(row["name"]) == "claude-opus-5-5"]
    if len(swept) < 2:
        show.note("This run has no model measured at two effort levels, so there is no sweep to show.")
    else:
        show_rows(swept)
        show.note("Same model, same prompt, same tickets. Only output_config.effort differs.")
        if not full_live:
            show.say("""
                In the recording, low effort still passes every hard case, costs less and
                is fast enough, while the same model at its default effort misses the
                latency limit. That is a flat effort curve, and it is an assumption of
                this recording. On your workload the lower level may start failing the
                hard tail. Only the sweep on your own cases can tell you.
            """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Routing: a default model plus an override on a cheap signal")
    # A ROUTER sends each request to one of two models. It needs a signal that is
    # almost free to read from the request itself: the task type, the input
    # length, a keyword. Here: tickets of up to ROUTE_MAX_WORDS words go to the
    # small model, everything else to the default (larger) one.
    # Three cautions:
    #   * the router is itself a classifier, and its mistakes count: a hard ticket
    #     that looks easy lands on the model that fails it;
    #   * route between conversations, never inside one. The prompt cache
    #     (lesson 1.7) is kept per model, so switching model mid-conversation
    #     starts it from nothing;
    #   * if the traffic is uniform, pin one model and skip the router.
    # Step 8 scores a second signal on the same tickets. Lesson 14.2 builds the
    # dynamic alternative, a cascade that escalates after seeing the small reply.
    passing = [row for row in rows if not misses(row, NEEDS)]
    small = min(rows, key=lambda row: row["per_request"]) if rows else None
    large = min(passing, key=lambda row: row["all_in"]) if passing else None
    if large is None or large is small:
        show.note("Routing needs a cheap model and a different one that clears the bar. "
                  "Not the case with these numbers, so there is nothing to route.")
    else:
        routed, sent_small, hard_sent_small = {}, 0, []
        for case in CASES:
            is_short = len(case["ticket"].split()) <= ROUTE_MAX_WORDS      # the cheap signal
            sent_small += is_short
            if is_short and case["hard"]:
                hard_sent_small.append(case["id"])
            routed[case["id"]] = results_by_name[small["name"] if is_short else large["name"]][case["id"]]
        rows.append(summarise("routed", routed, NEEDS))
        show.value("override", f"up to {ROUTE_MAX_WORDS} words -> {small['name']} ({sent_small} tickets)")
        show.value("default", f"everything else -> {large['name']} ({len(CASES) - sent_small} tickets)")
        show.value("hard but short", ", ".join(hard_sent_small) or "none")
        show_rows([small, large, rows[-1]])
        show.note("'hard but short' lists the hard tickets the signal sent to the small model: "
                  "the router's own mistakes. Step 7 checks the routed design against the bar too.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. The selection rule and the decision record")
    # THE RULE: among the configurations that clear every bar, take the one with
    # the lowest all-in cost per completed task. Not the most capable model
    # "to be safe" (the commonest and most expensive mistake), and not the
    # lowest price per token.
    passing = []
    for row in rows:
        reasons = "; ".join(misses(row, NEEDS))
        show.value(row["name"], reasons or "clears the bar")
        if reasons:
            rejected[row["name"]] = reasons
        else:
            passing.append(row)
    if not passing:
        show.note("Nothing clears the bar. That is a finding, not a failure of the method: relax a "
                  "limit on purpose, improve the prompt, or test the next tier up.")
    else:
        choice = min(passing, key=lambda row: row["all_in"])
        for row in passing:
            if row is not choice:
                rejected[row["name"]] = (f"clears the bar but costs {per_1k(row['all_in'])} "
                                         "per 1,000 completed (incl. wrong)")

        # A DECISION RECORD is the choice plus what makes it checkable later: the
        # bar, the evidence, each rejected option with its reason, and what would
        # reopen the question. Without the rejected options, the next reviewer
        # re-argues them. (Lesson 1.5 turns the "revisit" line into a routine.)
        record = [
            "DECISION RECORD: model for service-desk ticket triage",
            f"Date:      {date.today().isoformat()}",
            f"Chosen:    {choice['name']}",
            f"Bar:       pass >= {NEEDS['min_pass_rate']:.0%}, hard tail >= {NEEDS['min_hard_pass_rate']:.0%}, "
            f"p95 <= {NEEDS['p95_seconds_max']} s, <= ${NEEDS['monthly_budget_usd']:,} a month",
            f"Evidence:  {choice['passed']}/{choice['n']} pass, hard tail {choice['hard_passed']}/{choice['hard_n']}, "
            f"p95 {choice['p95']:.1f} s, {per_1k(choice['all_in'])} per 1,000 completed (incl. wrong)",
            f"Source:    {evidence}",
            "Rejected:",
        ] + [f"  - {name}: {reason}" for name, reason in rejected.items()] + [
            "Revisit:   when a new model arrives in any tier, when prices change, when the live",
            "           pass rate on sampled tickets drops below the bar, or when NEEDS changes.",
        ]
        for line in record:
            print("  " + line)
        folder = ROOT / ".lab_output"
        folder.mkdir(exist_ok=True)
        (folder / "1_4_decision_record.txt").write_text("\n".join(record) + "\n", encoding="utf-8")
        print()
        show.note("Saved to .lab_output/1_4_decision_record.txt")

    # ------------------------------------------------------------------ 8 --
    show.step("8. A second routing signal, and the price of each misroute")
    # Step 6 tried one signal and stopped. A router is a design choice like a
    # model is, so give it the same treatment: several candidates, scored on the
    # SAME golden set, mistakes priced. Three routers, same two arms:
    #   length     the step 6 router (short -> small model)
    #   keywords   any word of ROUTE_RISK_WORDS -> large model, else small
    #   either     large if the ticket is long OR has a risk word
    # A misroute costs money in two different ways, so count them apart:
    #   under-routing  a hard ticket on the small model. Cost: the wrong answers
    #                  it causes, at NEEDS["wrong_answer_cost_usd"] each. This is
    #                  the dangerous direction.
    #   over-routing   an easy ticket on the large model. Cost: the token price
    #                  difference (and a slower reply). Safe, but it eats the saving.
    # The "right" arm is the small one for a ticket flagged easy and the large one
    # for a ticket flagged hard. Each mistake is priced against what the right arm
    # would have cost on that same ticket, tokens plus any wrong-answer cost: the
    # money the router lost. (An easy ticket the small model fails is the model's
    # mistake, not the router's. It shows up in the pass column instead.)
    # FIXED EFFORT. Each arm keeps the effort level it was measured at: the small
    # arm at its own level, the large arm at the level that cleared the bar most
    # cheaply (step 5). That single configuration is the first row of the second
    # table, above the routers. The documentation gives the order: sweep effort on
    # one model first; a design with two models has to beat that whole curve, not
    # only the default setting. Compare the routers with "opus-5-5 @ medium" and
    # part of the saving you see would come from the lower effort, not from routing.
    if large is None or large is small:
        show.note("No cheap arm and passing arm to route between (see step 6), so nothing to score.")
    else:
        def all_in(name: str, case: dict) -> float:
            """One ticket's cost on one arm: tokens, plus the wrong answer if it failed."""
            result = results_by_name[name][case["id"]]
            return result["cost"] + (0.0 if grade(result, case)[0] else NEEDS["wrong_answer_cost_usd"])

        def risky(case: dict) -> bool:
            words = {word.strip(".,:;!?()\"'").lower() for word in case["ticket"].split()}
            return bool(words & ROUTE_RISK_WORDS)

        def is_long(case: dict) -> bool:
            return len(case["ticket"].split()) > ROUTE_MAX_WORDS

        routers = {"length": is_long, "keywords": risky,
                   "either": lambda case: is_long(case) or risky(case)}
        misroute_rows, router_rows = [], []
        for router_name, to_large in routers.items():
            routed, under, over, under_usd, over_usd = {}, [], [], 0.0, 0.0
            for case in CASES:
                arm = large if to_large(case) else small
                routed[case["id"]] = results_by_name[arm["name"]][case["id"]]
                if case["hard"] and arm is small:
                    under.append(case["id"])
                    under_usd += all_in(small["name"], case) - all_in(large["name"], case)
                elif not case["hard"] and arm is large:
                    over.append(case["id"])
                    over_usd += all_in(large["name"], case) - all_in(small["name"], case)
            router_rows.append(summarise(router_name, routed, NEEDS))
            sent_large = sum(1 for case in CASES if to_large(case))
            # Per 1,000 tickets AT THIS MIX. The golden set is 25% hard on purpose;
            # live traffic usually has fewer hard tickets, so rescale by your mix.
            scale = 1000 / len(CASES)
            misroute_rows.append([router_name, f"{len(CASES) - sent_large} / {sent_large}",
                                  ", ".join(under) or "none", f"{under_usd * scale:,.2f}",
                                  len(over), f"{over_usd * scale:,.2f}"])
        show.table(misroute_rows, ["router", "small / large", "under-routed (hard)",
                                   "under $/1k", "over-routed", "over $/1k"])
        show.note("Both $ columns: dollars lost per 1,000 tickets at this golden set's mix of easy and hard.")
        show.note("Count and cost are different things. An under-routed hard ticket that the small "
                  "model gets wrong costs a wrong answer. One it happens to get right costs nothing "
                  "(it even saves tokens), but do not plan on that luck.")
        show_rows([large] + router_rows)
        for row in router_rows:
            show.value(row["name"], "; ".join(misses(row, NEEDS)) or "clears the bar on these tickets")
        show.say("""
            The first row is the cheapest single configuration that clears the bar, at a
            fixed effort level. A router is worth its complexity only if it clears the
            same bar for less.
        """)
        winners = [row["name"] for row in router_rows
                   if not misses(row, NEEDS) and row["all_in"] < large["all_in"]]
        show.value("routers that do both", ", ".join(winners) or "none")
        if {"keywords", "either"} & set(winners):
            show.say(f"""
                Read why before you trust a router that uses the keywords: ROUTE_RISK_WORDS
                was written by someone who had read these {len(CASES)} tickets, so this score
                flatters it. Freeze the list, then score it on labelled tickets it has never
                seen. Until then the decision record from step 7 stands.
            """)
        show.note("Lesson 14.2 builds the dynamic alternative, a cascade (small model first, "
                  "escalate on a failed check), and guards a router with an eval.")

    show.takeaways([
        "Constraints eliminate, the evaluation ranks, cost per completed task decides.",
        "The cheapest configuration you would ship is the right one, and 'would ship' is "
        "defined by a bar you wrote down first.",
        "Report the hard tail on its own line, and put a price on a wrong answer.",
        "Try a lower effort level before a smaller tier; consider a router only when a cheap "
        "signal separates easy requests from hard ones.",
        "A choice with its evidence and its rejected alternatives is a decision. "
        "A model name alone is a guess.",
        "Score a router like a model: same tickets, misroutes priced in both directions, "
        "against the cheapest single configuration that clears the bar, on tickets the router "
        "was not tuned on.",
    ])

    # TRY THIS
    # --------
    # 1. Set NEEDS["wrong_answer_cost_usd"] to 0, "min_hard_pass_rate" to 0.3 and
    #    "min_pass_rate" to 0.8. The smallest tier now wins: with a low bar and
    #    free mistakes, price per request is all that is left.
    # 2. Tighten a hard constraint. NEEDS["p95_seconds_max"] = 1.5 leaves only the
    #    smallest tier fast enough, and it fails the quality bar.
    #    NEEDS["needs_forced_tool_choice"] = True leaves one model standing after
    #    step 2. Read what the lesson prints at each dead end.
    # 3. Set ROUTE_MAX_WORDS to 10. The short-but-tricky ticket T24 now goes to
    #    the larger model, the routed design passes, and it becomes the choice.
    #    In step 8, remove "but", "also" and "not" from ROUTE_RISK_WORDS and
    #    watch which hard tickets the keyword router now under-routes.
    # 4. Measure two tiers yourself. Run the lesson on your local model, then
    #    again with  python run.py 1.4 --model <another installed Ollama model>
    #    and put the two six-ticket rows of step 4 side by side: pass, hard tail
    #    and seconds are real measurements of a smaller and a larger model.


if __name__ == "__main__":
    run_lesson(main)
