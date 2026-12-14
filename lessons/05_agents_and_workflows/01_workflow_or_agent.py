"""
Lesson 5.1: Workflow or agent - decide before you build

WHAT YOU WILL LEARN
-------------------
* The ladder of designs: one model call, then a workflow, then an agent, and
  why you climb only when the simpler rung cannot cope.
* The questions that decide the rung: can the steps be written down in advance,
  how much do the inputs vary, how costly is one wrong step, what must an
  auditor be able to replay, and must a person decide somewhere.
* Where the evidence lives: a workflow leaves a step log with the same shape
  every run; an agent leaves a transcript whose path differs per input.
* Hybrids: a workflow with one agentic step, and an agent whose irreversible
  action sits behind a check written in code.
* Which steps stay in code however capable the model is.
* How a small pilot on recorded tasks turns the choice into a rate: tasks
  solved, cost per completed task, and what one more completed task costs.

WHY IT MATTERS
--------------
This choice is made once, early, and it is expensive to reverse. Pick an agent
for a job whose steps fit on a whiteboard and you pay for extra model calls,
slower answers and behaviour that is harder to explain to an auditor. Pick a
rigid workflow for open-ended work and you spend the next year adding a branch
for every surprise. The same requirement (expense claims) is built three ways
below so you can see what each design costs and what proof it leaves behind.

HOW TO RUN
----------
    python run.py 5.1                    your local Ollama model
    python run.py 5.1 --offline          scripted replies, same output every run
    python run.py 5.1 --provider claude  Claude (nothing here needs Claude)

One run makes up to 25 small model calls (1 + 10 in the workflow + at most
7 per agent run), which is worth knowing before you point it at a paid API.

WORDS USED
----------
workflow    Model calls and ordinary code arranged in an order that the CODE
            fixes. The model fills in content; it never chooses the next step.
agent       A loop in which the MODEL chooses the next step: it asks for a
            tool, your code runs it and reports back, and it decides again.
tool        A function you describe to the model so that it can ask for it.
harness     Your code around the model in an agent: it runs the tools and
            enforces the limits. (lab/agent.py is a small one.)
transcript  The full list of messages of one agent run, tool traffic included.
audit trail The record that lets someone later answer "what happened to this
            case, in what order, and on what grounds?"
gate        A check in code that an action must pass before it is carried out.
digest      A short fingerprint computed from some data. Equal data gives an
            equal digest, so a log can prove WHAT a step saw without storing it.
pilot       A small trial before the real build: the same few dozen tasks, run
            on a rough version of each design, with every result checked.
completed   A task whose end result was right and that nobody had to finish by
task        hand. A failed run is still billed, so costs are divided by these.
95% interval  The range the true rate plausibly lies in, given how few tasks were
            tried. Fewer tasks, wider range (lesson 7.3).
"""

# --- Standard opening of every lesson (explained in lesson 0.1) --------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hashlib  # noqa: E402
import json     # noqa: E402
import math     # noqa: E402
import statistics  # noqa: E402

from lab import Script, chat, current_provider, pricing, run_agent, run_lesson, show, tool_call  # noqa: E402

# SOURCES for step 9 (its prices come from lab/pricing.py, its runs are made up)
#   https://www.anthropic.com/engineering/building-effective-agents

# --- The shared scenario ------------------------------------------------------
# All three builds handle the same five expense claims against the same policy.
# Keeping the data in files (not in the code) lets you change a claim or a limit
# and run again without touching the lesson.
DATA = Path(__file__).resolve().parent / "data"
_claims_file = json.loads((DATA / "01_expense_claims.json").read_text(encoding="utf-8"))
CLAIMS = _claims_file["claims"]                 # what each employee typed
RECEIPTS = _claims_file["receipts_on_file"]     # what the bookkeeping system holds
POLICY = json.loads((DATA / "01_expense_policy.json").read_text(encoding="utf-8"))
CARDS = json.loads((DATA / "01_scenario_cards.json").read_text(encoding="utf-8"))["cards"]
PILOT = json.loads((DATA / "01_pilot_runs.json").read_text(encoding="utf-8"))   # step 9 (made-up runs)
PILOT_MODEL = "claude-opus-5-5"                 # the list prices step 9 uses (lab/pricing.py)

CATEGORIES = list(POLICY["limits_eur"])               # travel, meals, lodging, other
CURRENCIES = list(POLICY["exchange_rates_to_eur"])    # EUR, USD, JPY
DECISIONS = ["approve", "manager_approval", "needs_review"]
CATEGORY_GUIDE = ("travel = transport such as train, taxi or flight; lodging = hotels; "
                  "meals = food and drink; other = anything else or a mix.")


def reply_cap(local_cap: int) -> int:
    """The max_tokens value for one call: small on a local model, roomier on Claude.

    max_tokens caps the WHOLE reply. On current Claude models (the lab's default
    is claude-opus-5-5) thinking is always on, and the thinking tokens count
    towards max_tokens and are billed as output, even though their text is not
    returned by default. A cap sized only for a one-word answer can be used up
    by thinking before any answer appears (stop_reason "max_tokens"). A local
    model does not think here, so a small cap just keeps a rambling reply short."""
    return 2000 if current_provider() == "claude" else local_cap


# ============================================================================ #
# RUNG 2: THE WORKFLOW
# ============================================================================ #

# The shape the extraction step must return. Sending a JSON Schema with the
# request is called STRUCTURED OUTPUT: the reply is JSON with exactly these
# fields, so the next step (plain code) can read it without guessing. chat()
# sends it as `output_config.format` to Claude and as `format` to Ollama.
# Claude requires "additionalProperties": false on every object; lessons 2.2
# and 3.6 cover the details.
FIELDS_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": CATEGORIES},
        "amount": {"type": "number"},
        "currency": {"type": "string", "enum": CURRENCIES},
        "receipt_attached": {"type": "boolean"},
    },
    "required": ["category", "amount", "currency", "receipt_attached"],
    "additionalProperties": False,
}
EXTRACT_SYSTEM = ("Read one staff expense claim and return its fields as JSON. " + CATEGORY_GUIDE +
                  " amount is the total as a number, currency its three-letter code, and "
                  "receipt_attached is true only if the text says a receipt is attached.")

# Scripted replies for the offline back end, next to the code that uses them.
OFFLINE_FIELDS = {
    "EC-101": {"category": "travel", "amount": 48.0, "currency": "EUR", "receipt_attached": True},
    "EC-102": {"category": "meals", "amount": 36.5, "currency": "EUR", "receipt_attached": True},
    "EC-103": {"category": "lodging", "amount": 310.0, "currency": "EUR", "receipt_attached": True},
    "EC-104": {"category": "travel", "amount": 9800, "currency": "JPY", "receipt_attached": False},
    "EC-105": {"category": "other", "amount": 85.4, "currency": "EUR", "receipt_attached": True},
}

# The note-writing step is told what each decision MEANS in plain words. The
# decision itself is made by code; the model only finds friendly wording for it.
NOTE_SYSTEM = ("You write short notes from the finance team to a colleague about their expense "
               "claim. Use only the facts you are given; add no figures of your own. "
               "Reply with the note only: plain text, at most two sentences, no heading.")
DECISION_MEANING = {
    "approve": "approved; it will be paid in the next payment run",
    "manager_approval": "above the limit for its category, so it has been passed to the "
                        "colleague's manager, who must approve it before it is paid",
    "needs_review": "on hold; a person in finance must look at it before anything is paid",
}
OFFLINE_NOTES = {
    "approve": "Your claim is approved and will be paid in the next payment run.",
    "manager_approval": "Your claim is above the limit for its category, so it has gone to your "
                        "manager for approval. You do not need to do anything for now.",
    "needs_review": "We could not complete your claim: a receipt is required for this amount. "
                    "Please hand in the receipt or contact the finance team.",
}


def parse_fields(reply) -> tuple[dict | None, str]:
    """Return (fields, "") when the extraction reply is usable, else (None, problem).

    A model's output is INPUT to your code, and input gets validated. Structured
    output makes broken JSON rare; it cannot make the VALUES sensible, a reply
    cut off at max_tokens is half a JSON object, and a refusal may not match the
    schema at all. (Claude's structured output also does not support numeric
    limits such as "minimum", so "amount must be positive" is checked here.)
    So: check why the model stopped, parse, then check each value. A failure is
    reported, never raised: the workflow carries on and sends the claim to a
    person."""
    if reply.stop_reason != "end_turn":
        return None, f"the reply stopped with stop_reason={reply.stop_reason}"
    try:
        fields = json.loads(reply.text)
    except ValueError:
        return None, "the reply was not valid JSON"
    if not isinstance(fields, dict):
        return None, "the reply was JSON but not an object"
    amount = fields.get("amount")
    # bool is checked first because in Python True counts as the number 1.
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount <= 0:
        return None, "amount is missing or not a positive number"
    if fields.get("category") not in CATEGORIES or fields.get("currency") not in CURRENCIES:
        return None, "category or currency is not one the policy knows"
    if not isinstance(fields.get("receipt_attached"), bool):
        return None, "receipt_attached is not true or false"
    return fields, ""


def check_policy(fields: dict | None) -> tuple[str, str]:
    """Decide a claim from its fields. Pure Python: no model is involved.

    WHY THIS STEP STAYS IN CODE, on any model, however capable:
    its inputs fully determine its output. Limits, exchange rates and the
    receipt rule are arithmetic and comparisons. Code gets them right every
    time, costs nothing per run, and can name the exact rule that fired, which
    is what an auditor asks for. Handing this to a model would buy nothing and
    add a small chance of a wrong sum.

    Returns (decision, rule_applied)."""
    if fields is None:
        return "needs_review", "R0 unreadable"
    amount_eur = round(fields["amount"] * POLICY["exchange_rates_to_eur"][fields["currency"]], 2)
    if amount_eur > POLICY["receipt_required_above_eur"] and not fields["receipt_attached"]:
        return "needs_review", "R1 no receipt"
    if amount_eur > POLICY["limits_eur"][fields["category"]]:
        # A HUMAN DECISION POINT. The policy says a manager decides this case, so
        # the workflow stops here and hands over. No model gets to wave it through.
        return "manager_approval", "R2 over limit"
    return "approve", "R3 within limit"


def log_step(audit: list, claim_id: str, step: str, step_input, output, rule: str) -> None:
    """Append one record to the audit trail.

    Every step of every claim writes a record with the SAME five fields. That
    sameness is the workflow's gift to an auditor: one query answers "which rule
    decided EC-103?" for any claim, this year or next.
    `input_digest` is a SHA-256 fingerprint of what the step received. Hash the
    original claim again later and compare: equal digests show the step saw
    exactly this input, without the log keeping a second copy of the text.
    (It is cut to 10 characters here to fit the table; a real audit log would
    keep the full 64-character digest.)"""
    as_text = json.dumps(step_input, sort_keys=True, default=str)
    audit.append({
        "claim_id": claim_id,
        "step": step,
        "input_digest": hashlib.sha256(as_text.encode("utf-8")).hexdigest()[:10],
        "output": output,
        "rule_applied": rule,
    })


def run_claim_workflow(claim: dict, audit: list, provider: str | None = None) -> dict:
    """Handle one claim in three steps whose ORDER IS FIXED HERE, IN CODE:

        1. extract        model   free text -> fields            (content varies)
        2. check_policy   code    fields -> decision + rule      (never varies)
        3. draft_note     model   decision -> words for a person (content varies)

    The model is used twice, for the two things it is good at: reading messy
    language and writing clear language. It is never asked what to do next.
    That is the definition of a workflow: deterministic control flow,
    non-deterministic content."""
    claim_id = claim["claim_id"]
    cost = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    # ---- step 1: extract (model) ----
    # temperature=0 asks a local model for its most repeatable answer. chat()
    # does not send it to Claude: current Claude models reject the sampling
    # parameters (lesson 1.2), and there the schema does the steadying.
    # reply_cap() (top of the file) gives Claude room for its thinking.
    reply = chat([{"role": "user", "content": claim["submitted_text"]}],
                 system=EXTRACT_SYSTEM, output_schema=FIELDS_SCHEMA, max_tokens=reply_cap(300), temperature=0,
                 offline=json.dumps(OFFLINE_FIELDS.get(claim_id)), provider=provider)
    add_cost(cost, reply.usage)
    fields, problem = parse_fields(reply)
    log_step(audit, claim_id, "extract", claim["submitted_text"], fields or problem, "model output")

    # ---- step 2: check against the policy (code) ----
    # Note what happens when step 1 failed: step 2 STILL RUNS and returns
    # needs_review. The sequence never changes; only the content does.
    decision, rule = check_policy(fields)
    log_step(audit, claim_id, "check_policy", fields, decision, rule)

    # ---- step 3: draft the note (model) ----
    # The decision is already made. The model only words it, so the prompt hands
    # it the outcome in plain words and tells it not to change it. The internal
    # rule code (R1, R2 ...) is left out on purpose: it belongs in the audit
    # trail, and a model that is shown it may repeat it to the colleague.
    prompt = (f"Colleague: {claim['employee']}. Claim {claim_id}: {claim['submitted_text']} "
              f"Outcome: {DECISION_MEANING[decision]}. Do not change or soften the outcome.")
    # No temperature=0 this time: varied wording does no harm in a note, and it
    # lets you see the content change between runs while the steps stay put.
    reply = chat([{"role": "user", "content": prompt}], system=NOTE_SYSTEM, max_tokens=reply_cap(300),
                 offline=OFFLINE_NOTES[decision], provider=provider)
    add_cost(cost, reply.usage)
    note = reply.text.strip() or "(the model returned no text)"
    log_step(audit, claim_id, "draft_note", prompt, note, "model output")

    return {"decision": decision, "rule": rule, "note": note, **cost}


def add_cost(cost: dict, usage: dict) -> None:
    """Add one model call's token usage to a running total."""
    cost["calls"] += 1
    cost["input_tokens"] += usage.get("input_tokens", 0)
    cost["output_tokens"] += usage.get("output_tokens", 0)


# ============================================================================ #
# RUNG 3: THE AGENT
# ============================================================================ #

# The agent gets a GOAL and TOOLS, not steps. Each tool is described by a name,
# a description (the model reads it to decide when the tool is useful) and an
# input_schema (the arguments it must supply). The list of registered tools is
# also the agent's fence: whatever path it chooses, it can only do these four
# things. Three only read; the fourth adds a line to a queue for a person. There
# is deliberately no "pay" tool: step 7 explains where paying lives.
AGENT_TOOLS = [
    {"name": "get_receipt",
     "description": "Fetch the receipt on file for one expense claim. Says so when there is none.",
     "input_schema": {"type": "object", "properties": {"claim_id": {"type": "string"}},
                      "required": ["claim_id"]}},
    {"name": "lookup_policy",
     "description": "Look up one policy rule: the EUR limit for a category, or the receipt rule.",
     "input_schema": {"type": "object",
                      "properties": {"topic": {"type": "string", "enum": CATEGORIES + ["receipts"]}},
                      "required": ["topic"]}},
    {"name": "convert_currency",
     "description": "Convert an amount to EUR, the company currency, at the company's fixed rate.",
     "input_schema": {"type": "object",
                      "properties": {"amount": {"type": "number"},
                                     "from_currency": {"type": "string", "enum": CURRENCIES}},
                      "required": ["amount", "from_currency"]}},
    {"name": "flag_for_review",
     "description": "Put a claim in the queue for a person, with the reason. Use it when "
                    "something is missing or unclear.",
     "input_schema": {"type": "object",
                      "properties": {"claim_id": {"type": "string"}, "reason": {"type": "string"}},
                      "required": ["claim_id", "reason"]}},
]
AGENT_SYSTEM = (
    "You handle staff expense claims for a small company. The company currency is EUR. "
    "Use the tools to check the facts; never guess a limit, an exchange rate or whether a "
    "receipt exists. " + CATEGORY_GUIDE + " If something is missing or unclear, call "
    "flag_for_review. When you have the facts, end with one line that starts with "
    "'DECISION: approve', 'DECISION: manager_approval' or 'DECISION: needs_review', "
    "followed by one short reason.")

REVIEW_QUEUE: list[dict] = []     # what flag_for_review writes to


# The handlers: the Python that runs when the model asks for a tool. A handler
# may raise; run_agent turns the error into a tool_result the model can read and
# react to, so a wrong argument from a small model never crashes the lesson.
def get_receipt(claim_id: str):
    return RECEIPTS.get(claim_id) or {"found": False, "detail": f"no receipt on file for {claim_id}"}


def lookup_policy(topic: str):
    if topic == "receipts":
        return {"rule": f"a receipt is required above {POLICY['receipt_required_above_eur']} EUR"}
    return {"category": topic, "limit_eur": POLICY["limits_eur"][topic],
            "rule": "above the limit a manager must approve"}


def convert_currency(amount, from_currency: str):
    return {"amount_eur": round(float(amount) * POLICY["exchange_rates_to_eur"][from_currency], 2)}


def flag_for_review(claim_id: str, reason: str):
    REVIEW_QUEUE.append({"claim_id": claim_id, "reason": reason})
    return "queued for a person"


HANDLERS = {"get_receipt": get_receipt, "lookup_policy": lookup_policy,
            "convert_currency": convert_currency, "flag_for_review": flag_for_review}

# Offline, the "model" follows these scripts: one entry per model call. They show
# the behaviour the lesson is about: the easy claim needs two tools, the awkward
# one needs five, in a different order. A real model picks its own path.
OFFLINE_AGENT = {
    "EC-102": [
        tool_call("get_receipt", claim_id="EC-102"),
        tool_call("lookup_policy", topic="meals"),
        "The receipt on file shows 36.50 EUR for a meal and the meals limit is 60 EUR.\n"
        "DECISION: approve - within the meals limit and a receipt is on file.",
    ],
    "EC-104": [
        tool_call("convert_currency", amount=9800, from_currency="JPY"),
        tool_call("lookup_policy", topic="travel"),
        tool_call("get_receipt", claim_id="EC-104"),
        tool_call("lookup_policy", topic="receipts"),
        tool_call("flag_for_review", claim_id="EC-104",
                  reason="58.80 EUR taxi with no receipt; a receipt is required above 25 EUR"),
        "9800 JPY is 58.80 EUR, inside the travel limit, but there is no receipt on file.\n"
        "DECISION: needs_review - receipt missing for an amount above 25 EUR.",
    ],
}


def read_decision(text: str) -> str:
    """Find the decision word after the last 'DECISION:' in the agent's final text.

    The agent answers in prose, so the harness has to dig the decision out and be
    ready for it not to be there. (A workflow never has this problem: its
    decision is a return value.) Returns "unclear" when nothing usable is found."""
    position = text.upper().rfind("DECISION:")
    if position == -1:
        return "unclear"
    tail = text[position + len("DECISION:"):].lower().replace("manager approval", "manager_approval")
    tail = tail.replace("needs review", "needs_review").lstrip(" *_`'\"")
    for word in DECISIONS:
        if tail.startswith(word):
            return word
    return "unclear"


def describe_call(call: dict) -> str:
    """One tool call as short text, e.g. lookup_policy(meals), for the path table."""
    arguments = ", ".join(str(value) for value in call["input"].values())
    text = f"{call['name']}({arguments})"
    return text if len(text) <= 34 else text[:31] + "..."


# ============================================================================ #
# THE HYBRID: A GATE IN CODE
# ============================================================================ #

def payment_gate(claim_id: str, agent_decision: str) -> tuple[str, str]:
    """The check that stands in front of the one action that cannot be undone:
    paying money out. Returns (action, reason).

    Two things make this a real gate and not a suggestion:
      * it runs in CODE, after the agent and whatever the agent said;
      * it reads the RECORD (the receipt on file), never the agent's prose. An
        agent that was confused, or talked into something by text inside a
        document it read, cannot argue its way past a comparison of numbers."""
    receipt = RECEIPTS.get(claim_id)
    if receipt is None:
        return "held for a person", "no receipt on file"
    decision, rule = check_policy({"category": receipt["category"], "amount": receipt["amount"],
                                   "currency": receipt["currency"], "receipt_attached": True})
    if decision != "approve":
        return "held for a person", rule
    if agent_decision != "approve":
        return "held for a person", "the agent did not recommend approval"
    return "paid", rule


# ============================================================================ #
# THE DECISION HELPER
# ============================================================================ #

# The designs in order of how much freedom the model has to choose its own steps.
LADDER = ["single call", "workflow", "workflow with one agentic step", "agent with gated actions", "agent"]


def recommend_pattern(card: dict) -> tuple[str, list[str]]:
    """Turn a requirements card into (recommended design, the reasons that fired).

    It is a handful of if-statements, on purpose. The value is not the code; it
    is being made to answer the questions before anything is built."""
    # Is one prompt enough? Then stop at the first rung. Every higher rung adds
    # latency, tokens and things to debug.
    if card["steps"] == "one":
        return "single call", ["one prompt with the input in it does the whole job"]

    reasons = []
    costly = card["error_cost"] == "high"
    audited = card["audit_replay_required"]
    person = card["human_decision_needed"]

    # QUESTION 1: can the steps be written down in advance?
    if card["steps_enumerable"]:
        reasons.append("the steps can be listed in advance -> code owns the order")
        # QUESTIONS 2-4 then say what the fixed steps must provide.
        if costly:
            reasons.append("one wrong step is costly -> every fixed step gets its own check")
        if audited:
            reasons.append("audit replay -> a step log with the same shape every run")
        if person:
            reasons.append("a person must decide -> a fixed approval step in the sequence")
        # QUESTION 5: how varied are the inputs? If one step meets great variety
        # (documents in any layout), a growing pile of if-branches in that step is
        # the warning sign. Let the model loop with tools INSIDE that one step and
        # keep the steps around it fixed: the first kind of hybrid.
        if card["input_variability"] == "high":
            reasons.append("inputs vary a lot -> let the model loop inside the one step that meets the variety")
            return "workflow with one agentic step", reasons
        reasons.append("inputs are predictable -> the fixed steps will not be surprised")
        return "workflow", reasons

    # The path cannot be listed: what to do next depends on what the last step
    # found. Forcing that through fixed branches means a new branch per surprise.
    reasons.append("the next step depends on what the last one found -> the model picks the path")
    if card["input_variability"] == "high":
        reasons.append("inputs vary a lot -> branches written in code would keep multiplying")
    # An agent is not ruled out by risk or by audit. They decide what must be
    # built AROUND it: the second kind of hybrid.
    if costly:
        # Judge error cost by the WORST action the system can take that cannot be
        # undone (a refund, an email, a deletion), not by the average case.
        reasons.append("one wrong step is costly -> irreversible actions go behind checks in code")
    if audited:
        reasons.append("audit replay -> keep the whole transcript and every gate decision")
    if person:
        reasons.append("a person must decide -> the gate pauses and waits for them")
    if costly or audited or person:
        return "agent with gated actions", reasons
    reasons.append("mistakes are cheap to undo -> free choice among the registered tools is acceptable")
    return "agent", reasons


# ============================================================================ #
# THE PILOT: A RATE PER RUNG (step 9)
# ============================================================================ #

def likely_range(solved: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% interval for a success rate (the Wilson formula, which behaves
    well for small n and for rates near 0 or 1). Check: 8 of 10 gives 49% to 94%."""
    rate, scale = solved / n, 1 + z * z / n
    middle = (rate + z * z / (2 * n)) / scale
    half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / scale
    return max(0.0, middle - half), min(1.0, middle + half)


def range_text(solved: int, n: int) -> str:
    """The interval for a table. An upper end just under 1 prints as ">99%": a
    rounded "100%" would claim more than a run with a failure in it can show."""
    low, high = likely_range(solved, n)
    return f"{low:.0%} to " + (">99%" if 0.995 <= high < 1 else f"{high:.0%}")


def pilot_summary(runs: list[list]) -> dict:
    """One rung on one job: how often it worked, and what that cost."""
    rows = [dict(zip(PILOT["fields"], run)) for run in runs]
    # long_prompt=False: a run's tokens are summed over its calls, and a sum of
    # short prompts is not one long prompt (lab/pricing.py).
    costs = [pricing.cost_usd(PILOT_MODEL, input_tokens=r["input_tokens"],
                              output_tokens=r["output_tokens"], long_prompt=False) for r in rows]
    solved = [bool(r["solved"]) for r in rows]
    return {"solved": solved, "done": sum(solved), "n": len(rows), "bill": sum(costs),
            "calls": [r["model_calls"] for r in rows], "seconds": [r["seconds"] for r in rows]}


def compare_rungs(low: dict, high: dict, failure_usd: float) -> dict:
    """Is the climb from `low` to `high` paid for? Two tests; it must pass both.

    1. IS THE GAIN REAL? Both rungs ran the SAME tasks, so only the tasks where
       they disagree carry information. If the rungs were equally good, each
       disagreement would be a coin flip. `luck` is the chance that a coin would
       favour the higher rung at least this strongly (a SIGN TEST). Above 5% we
       do not call it a gain, and the simpler design keeps the job.
    2. IS IT WORTH ITS PRICE? The extra spend divided by the extra completed
       tasks is the price of ONE MORE completed task. Compare it with what a
       failed task costs you when a person has to finish it."""
    gained = sum(h and not l for l, h in zip(low["solved"], high["solved"]))
    lost = sum(l and not h for l, h in zip(low["solved"], high["solved"]))
    flips = gained + lost
    luck = sum(math.comb(flips, k) for k in range(gained, flips + 1)) / 2 ** flips
    price = (high["bill"] - low["bill"]) / (gained - lost) if gained > lost else None
    if price is None or luck > 0.05:
        verdict = "stay: no proven gain"
    elif price >= failure_usd:
        verdict = "stay: gain too dear"
    else:
        verdict = "climb"
    return {"gained": gained, "lost": lost, "luck": luck, "price": price, "verdict": verdict}


def main() -> None:
    show.title("Lesson 5.1: Workflow or agent - decide before you build")

    # ------------------------------------------------------------------ 1 --
    show.step("1. One requirement, three ways to build it")
    # THE LADDER. Three designs, each giving the model more freedom than the last:
    #
    #   1. one model call   prompt in, answer out
    #   2. workflow         several steps; your CODE fixes their order
    #   3. agent            a loop; the MODEL chooses the next step each time round
    #
    # Rule: start on the lowest rung and climb only when it cannot absorb the
    # variety of the real inputs. Every rung up costs more per task and is harder
    # to test and to explain, so a climb has to be paid for by a real need.
    show.say("""
        The requirement: handle staff expense claims against a written policy. Limits
        per category, a receipt above 25 EUR, amounts in EUR. Here are the claims.
    """)
    for claim in CLAIMS:
        show.note(f"{claim['claim_id']} ({claim['employee']}): {claim['submitted_text']}")
    show.value("back end", current_provider())
    # COST GATE. On Claude the steps below make up to 25 requests, and each may
    # use its whole max_tokens of 2000 (thinking counts as output): about 1.10
    # USD at list price in the worst case. So the lesson asks first. On "no", or
    # when nobody is at the keyboard, the scripted replies stand in for Claude
    # and the lesson still runs to the end.
    provider = None
    if current_provider() == "claude" and not show.confirm(
            "Up to 25 small requests to Claude (1 + 10 for the workflow + up to 14 agent turns), "
            "worst case about 1.10 USD at claude-opus-5-5 list prices - send it?"):
        provider = "offline"
        show.note("Not sent: the scripted replies stand in for Claude in this run.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Rung 1: a single model call")
    # The smallest design: everything the model needs is in one prompt and its
    # reply is the result. No loop, no tools, one thing to test. If a requirement
    # is "put a label on this text", this rung is the whole product.
    first = CLAIMS[0]
    reply = chat([{"role": "user", "content": first["submitted_text"]}],
                 system="Classify the expense claim. " + CATEGORY_GUIDE + " Answer with the one word only.",
                 max_tokens=reply_cap(200), temperature=0, offline="travel", provider=provider)
    label = reply.text.strip().strip(".").lower()
    show.note(f"{first['claim_id']}: {first['submitted_text']}")
    show.value("model's category", label if label in CATEGORIES else f"{label[:40]!r} (not a known category)")
    show.say("""
        One call is enough to LABEL a claim. Deciding it needs more: a limit, a
        currency conversion, a receipt rule. You could paste the policy into the
        prompt and ask for the decision in the same call, and it would often be
        right. But sums and limits are what code gets right every time, and nobody
        could see afterwards which rule was applied. So we climb one rung. Only one.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Rung 2: a workflow - the code fixes the steps")
    # run_claim_workflow() (above) is the whole design. Read it before the output:
    # three steps, two of them model calls, the order written in Python.
    audit: list[dict] = []
    workflow_results = {}
    for claim in CLAIMS:
        outcome = run_claim_workflow(claim, audit, provider)
        workflow_results[claim["claim_id"]] = outcome
        print(f"  {claim['claim_id']}  {outcome['decision']:<17} {outcome['rule']}")
        show.note(outcome["note"][:240])
    show.say("""
        With a real model the notes are worded differently from run to run, an
        extraction can occasionally be wrong, and a note may even add a detail
        that is not true. That is why no decision comes from a model step. The
        order of the steps cannot change: it is not the model's to change.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. The workflow's evidence: a step log")
    # WHERE THE EVIDENCE LIVES, part 1. The audit list now holds one record per
    # step per claim. Print it and check the property an auditor relies on: every
    # claim went through the same steps in the same order.
    rows = []
    for record in audit:
        output = record["output"]
        if isinstance(output, dict):     # the extracted fields, shortened for the table
            output = (f"{output['category']} {output['amount']} {output['currency']} "
                      f"receipt={'yes' if output['receipt_attached'] else 'no'}")
        output = " ".join(str(output).split())      # a note may contain line breaks
        rows.append([record["claim_id"], record["step"], record["input_digest"],
                     output if len(output) <= 32 else output[:29] + "...", record["rule_applied"]])
    show.table(rows, ["claim", "step", "input digest", "output", "rule applied"])
    sequences = {}
    for record in audit:
        sequences.setdefault(record["claim_id"], []).append(record["step"])
    distinct = {tuple(steps) for steps in sequences.values()}
    print()
    show.value("claims handled", len(sequences))
    show.value("different step orders", f"{len(distinct)}  ->  {' > '.join(sorted(distinct)[0])}")
    show.say("""
        One step order for every claim, awkward ones included. "Which rule decided
        EC-103?" is one lookup in this table, and ordinary logging and dashboards
        can watch it. That predictability is what you buy with a workflow.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Rung 3: an agent - the model picks the next step")
    # Same goal, opposite division of labour. We give the model the goal, four
    # tools and a description of what "done" looks like (the DECISION line), and
    # run_agent() loops: model asks for a tool -> code runs it -> result goes back
    # -> model decides again, until it answers without asking for a tool.
    # Lesson 5.2 builds that loop piece by piece; here we only watch its path.
    #
    # max_turns is a hard limit on model calls. Every agent needs one, because
    # nothing else stops a confused model from looping while the bill grows.
    agent_results = {}
    for claim in [CLAIMS[1], CLAIMS[3]]:          # EC-102 (plain) and EC-104 (awkward)
        claim_id = claim["claim_id"]
        result = run_agent(f"Decide expense claim {claim_id}. The employee wrote: {claim['submitted_text']}",
                           tools=AGENT_TOOLS, handlers=HANDLERS, system=AGENT_SYSTEM,
                           max_turns=7, max_tokens=reply_cap(400), trace=False,
                           offline=Script(OFFLINE_AGENT[claim_id]), provider=provider)
        agent_results[claim_id] = result
        show.value(claim_id, f"model calls: {result.turns}, tool calls: {len(result.tool_calls)}, "
                             f"stopped because: {result.stopped_because}")
        show.note((result.final_text.strip() or "(no final text)")[:300])
        # (Tool calls can outnumber model calls: a model may ask for several tools
        # in ONE turn, called parallel tool use. All their results go back together.)
        # A model, above all a small local one, may skip the tools, never finish,
        # or forget the DECISION line. That is not a crash to fix in this file: it
        # is the variance you accept when the model owns the path. Say so and go on.
        if result.stopped_because != "end_turn":
            show.note(f"The run did not end normally ({result.stopped_because}). Run again, or compare with --offline.")
        elif not result.tool_calls:
            show.note("The model answered without calling a tool this time: its 'facts' are guesses.")
        elif read_decision(result.final_text) == "unclear":
            show.note("No usable DECISION line this time. Step 7 treats that as 'not approved'.")

    # WHERE THE EVIDENCE LIVES, part 2. There is no step table to print, because
    # there are no fixed steps. The path is whatever the model chose for this input.
    first_id, second_id = list(agent_results)
    path_a = [describe_call(call) for call in agent_results[first_id].tool_calls]
    path_b = [describe_call(call) for call in agent_results[second_id].tool_calls]
    print()
    show.table([[n + 1, path_a[n] if n < len(path_a) else "", path_b[n] if n < len(path_b) else ""]
                for n in range(max(len(path_a), len(path_b)))],
               ["tool call", f"path for {first_id}", f"path for {second_id}"])
    names_a = [call["name"] for call in agent_results[first_id].tool_calls]
    names_b = [call["name"] for call in agent_results[second_id].tool_calls]
    if not names_a and not names_b:
        show.note("Neither run called a tool this time, so there is no path to compare. "
                  "Run again, or compare with --offline.")
    elif names_a != names_b:
        show.note("The two claims took different paths: nobody wrote either sequence down in advance.")
    else:
        show.note("This time both claims took the same tools in the same order. Nothing guarantees "
                  "that: another input, or another run, may go differently.")
    show.say(f"""
        So there is no fixed set of steps to log. The agent's evidence is its
        TRANSCRIPT, the full message list of the run. Below is the one for
        {first_id}; an auditor would have to read it to learn what was checked. Plan
        for that: store every transcript and have a way to search and review them.
    """)
    show.messages(agent_results[first_id].messages)

    # ------------------------------------------------------------------ 6 --
    show.step("6. What the extra freedom cost")
    # AGENTS COST MORE, and the fair unit is the COMPLETED TASK, not the call.
    # Used the ordinary way (as run_agent does), the Messages API is stateless:
    # every turn of the loop sends the whole conversation so far again, plus the
    # four tool definitions. Input tokens therefore grow with each turn, and each
    # turn is one more round trip of waiting. (Claude has a beta feature, message
    # threads, that keeps the conversation on the server so a later request sends
    # only the new messages. Per Anthropic's reference it does not change pricing
    # or rate limits, so the agent still costs more per task.)
    # The numbers below are from THIS run (offline they are estimates of about
    # four characters per token; a model back end reports its own counts, and on
    # Claude the output count includes the thinking tokens).
    cost_rows = []
    for claim_id, result in agent_results.items():
        flow = workflow_results[claim_id]
        cost_rows.append([claim_id, "workflow", flow["calls"], flow["input_tokens"], flow["output_tokens"]])
        cost_rows.append([claim_id, "agent", result.turns, result.usage["input_tokens"], result.usage["output_tokens"]])
    show.table(cost_rows, ["claim", "build", "model calls", "input tokens", "output tokens"])
    show.say("""
        The workflow costs the same two calls for every claim. The agent's cost
        depends on the claim, and you find out afterwards. There is a third cost no
        table shows: when an agent gets one wrong, you debug a transcript, not a
        step. Pay all three only where the inputs are too varied for fixed steps.
    """)
    show.note("One run of each build is an anecdote, and it says nothing about how often each one "
              "is RIGHT. Step 9 puts a rate on every rung from a pilot.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. The hybrid: the model explores, code guards the door")
    # The choice is not binary. Two hybrids cover most real systems:
    #
    #   * a WORKFLOW WITH ONE AGENTIC STEP: fixed steps, and inside one of them a
    #     small tool loop, where the inputs are too varied for code;
    #   * an AGENT WITH GATED ACTIONS: the model explores freely with tools that
    #     are safe to call, and anything hard to reverse passes a check in code.
    #
    # Here is the second one. Paying a claim cannot be taken back, so it is not a
    # tool the agent may call at will. It sits behind payment_gate() (above).
    # Where does a gate, or a person, go? Ask of each step: what is the worst
    # outcome if this runs unchecked? The usual places are before an action that
    # writes, deletes or sends; after the model has made a plan and before it is
    # carried out; and when a tool returns something unexpected.
    #
    # A design note that makes gates possible: give each risky action its OWN tool
    # with typed arguments (refund(order_id, amount)). Code can inspect that and
    # refuse. The same action hidden inside a general "run this shell command"
    # tool is one opaque string, and there is nothing dependable to check.
    gate_rows = []
    for claim_id, result in agent_results.items():
        # "unclear" means no usable DECISION line was found. The gate treats
        # anything other than a clear "approve" as a no: it fails safe.
        said = read_decision(result.final_text)
        gate_rows.append([claim_id, said, *payment_gate(claim_id, said)])
    # A what-if, in code only (no model call): suppose the agent had been wrong, or
    # had been talked round, and recommended paying the claim with no receipt.
    gate_rows.append(["EC-104", "approve (what if)", *payment_gate("EC-104", "approve")])
    show.table(gate_rows, ["claim", "agent recommended", "gate's action", "gate's reason"])
    for entry in REVIEW_QUEUE:
        show.note(f"In the review queue, put there by the agent: {entry['claim_id']} - {entry['reason'][:160]}")
    if not REVIEW_QUEUE:
        show.note("The review queue is empty: the agent flagged nothing in this run.")
    show.say("""
        An audit requirement does not forbid an agent. Bounded tools, a stored
        transcript and gates like this one can satisfy it, but only if they are
        designed in from the start. Lesson 5.5 turns gates into hooks.
    """)
    # WHAT STAYS IN CODE on any model. Four tests; one "yes" is enough. A
    # PERMISSION BOUNDARY (row 2) is a line between what may happen on its own
    # and what needs a right the model was not given, such as paying money out.
    show.table([
        ["its inputs fully determine its output", "check_policy, convert_currency"],
        ["it serves a limit you can name (context size,", "payment_gate: paying out is"],
        ["  output length, time, a permission boundary)", "  a permission boundary"],
        ["a person must decide before work continues", "manager_approval, review queue"],
        ["the process must be predictable (audited)", "the fixed step order + step log"],
    ], ["keep a step in code when...", "in this lesson"])

    # ------------------------------------------------------------------ 8 --
    show.step("8. A decision helper: five requirements, five answers")
    # recommend_pattern() (above) asks the deciding questions of a requirements
    # card. `built_as` on each card is what a pretend team actually built, so the
    # table also shows the two classic mistakes:
    #
    #   TOO MUCH FREEDOM (C2). An agent chosen because the task sounded
    #   sophisticated, although its steps fit on a whiteboard. (C4 gets the same
    #   verdict for a milder reason: an agent is right there, but it can issue
    #   refunds and was built without gates.)
    #
    #   TOO LITTLE FREEDOM (C3). The opposite mistake, and the newer one. C3 was
    #   built as a classifier that sends each request down one of several fixed
    #   chains of single calls. For OPEN-ENDED work, Anthropic's current guidance
    #   on reviewing agent harnesses treats that as a pattern written for older
    #   models: a current model can order such work itself, and a fixed sequence
    #   takes those decisions away from it. The suggested rewrite is one agent
    #   loop given the goal, the tools, what done looks like and a way to check
    #   it. (A classifier whose job is safety, or one that only routes a request
    #   to a cheaper or stronger model, is a different thing and is fine.)
    card_rows = []
    all_reasons = []
    for card in CARDS:
        pattern, reasons = recommend_pattern(card)
        if card["built_as"] not in LADDER:
            verdict = "built_as is not a known design"
        elif card["built_as"] == pattern:
            verdict = "fits"
        elif LADDER.index(card["built_as"]) > LADDER.index(pattern):
            verdict = "too much freedom"
        else:
            verdict = "too little freedom"
        card_rows.append([card["id"], card["built_as"], pattern, verdict])
        all_reasons.append((card, reasons))
    show.table(card_rows, ["card", "built as", "recommended", "verdict"])
    for card, reasons in all_reasons:
        print(f"\n  {card['id']}  {card['requirement']}")
        for reason in reasons:
            print(f"      - {reason}")
    print()

    # ------------------------------------------------------------------ 9 --
    show.step("9. A pilot: from one run each to a rate per rung")
    # The helper in step 8 reasons from a description, so its answer is a
    # HYPOTHESIS. Anthropic's "Building effective agents" article says to add
    # complexity only when it demonstrably improves outcomes (SOURCES, top of the
    # file). The demonstration is cheap: take a few dozen past tasks whose right
    # answer is known, run ALL of them on a rough version of each rung, and record
    # five numbers per run: solved or not, model calls, input tokens, output
    # tokens and seconds. Use the same tasks on every rung. A rung that happened to get
    # easier tasks would look better than it is.
    #
    # data/01_pilot_runs.json holds such a pilot for two cards: C2 (the steps can
    # be listed) and C3 (they cannot). Both get all three rungs, including the
    # ones the helper advised against: a pilot that tries only the favourite
    # cannot prove it wrong.
    summaries = {job: {rung: pilot_summary(runs) for rung, runs in rungs.items()}
                 for job, rungs in PILOT["runs"].items()}
    rate_rows = []
    for job, rungs in summaries.items():
        for rung, s in rungs.items():
            rate_rows.append([job, rung, f"{s['done']}/{s['n']}", range_text(s["done"], s["n"]),
                              f"{statistics.median(s['calls']):.0f} ({max(s['calls'])})",
                              f"{statistics.median(s['seconds']):.0f} ({max(s['seconds']):.0f})",
                              f"${s['bill'] / s['n']:.4f}",
                              f"${s['bill'] / s['done']:.4f}" if s["done"] else "none solved"])
    show.table(rate_rows, ["job", "rung", "solved", "95% interval", "calls (max)", "sec (max)",
                           "$ / run", "$ / completed"])
    show.note(f"The runs are MADE UP, not a measurement of Claude. Prices: {PILOT_MODEL} list prices "
              f"({pricing.PRICE_SNAPSHOT}), no caching. Calls and seconds: median, then the worst run.")
    cheapest = {job: min((r for r in rungs if rungs[r]["done"]), key=lambda r: rungs[r]["bill"] / rungs[r]["done"],
                         default="none") for job, rungs in summaries.items()}
    show.say(f"""
        Now each rung has a rate. But do not simply pick the lowest "$ / completed":
        that would be the {cheapest['C2']} for C2 and the {cheapest['C3']} for C3. The column
        spreads the model bill over the successes and leaves out what happens after a
        failure: a person has to finish that task. So ask about the CLIMB instead:
        what does one MORE completed task cost, and what does a failed one cost?
    """)
    # Walk up the ladder. Each rung is compared with the rung that holds the job
    # so far, and a tie goes to the simpler design. "a failure costs" is only the
    # staff time to finish the task by hand. Harm that cannot be undone (a wrong
    # payment) is not averaged into it: the gates of step 7 exist for that.
    climb_rows, chosen = [], {}
    for job, rungs in summaries.items():
        failure_usd = PILOT["cost_of_a_failure_usd"][job]
        holder = next(iter(rungs))
        for rung in list(rungs)[1:]:
            c = compare_rungs(rungs[holder], rungs[rung], failure_usd)
            climb_rows.append([job, f"{holder} -> {rung}", f"+{c['gained']} / -{c['lost']}",
                               "<0.1%" if c["luck"] < 0.001 else f"{c['luck']:.1%}",
                               "no gain" if c["price"] is None else f"${c['price']:.3f}",
                               f"${failure_usd:.2f}", c["verdict"]])
            if c["verdict"] == "climb":
                holder = rung
        chosen[job] = holder
    show.table(climb_rows, ["job", "climb", "won / lost", "by luck", "one more costs", "a failure costs", "verdict"])
    show.note("won / lost: tasks that only the higher rung solved / only the lower one solved. by luck: how "
              "often coin flips would favour the higher rung at least this strongly; above 5% we do not call "
              "it a gain. a failure costs: staff time to finish the task by hand (made up, like the runs).")
    print()
    # Back to the helper: does the pilot support its answer? The pilot ran the
    # agent without gates, so "agent with gated actions" is checked against it.
    for card in CARDS:
        if card["id"] in chosen:
            pattern, best = recommend_pattern(card)[0], chosen[card["id"]]
            s = summaries[card["id"]][best]
            tried = {"agent with gated actions": "agent"}.get(pattern, pattern)
            if tried not in summaries[card["id"]]:      # e.g. a hybrid, after you edit a card
                finding = "the pilot did not run the helper's design, so it cannot judge it"
            elif tried == best:
                finding = "the evidence agrees"
            else:
                finding = "they disagree, so check the card and the failed runs"
            show.value(f"{card['id']} helper / pilot", f"{pattern} / {best}: {finding}")
            each = f"${s['bill'] / s['done']:.4f} per completed task" if s["done"] else "none completed"
            show.note(f"Rate to quote: {s['done']} of {s['n']} pilot tasks solved "
                      f"(95% interval {range_text(s['done'], s['n'])}), {each}, "
                      f"slowest run {max(s['seconds']):.0f} s.")
    # WHY ONE RUN EACH IS NOT ENOUGH, counted on these same tasks.
    same = sum(a <= w for w, a in zip(summaries["C3"]["workflow"]["solved"], summaries["C3"]["agent"]["solved"]))
    show.say(f"""
        Had the team tried just one C3 task, the chance was {same} in {summaries['C3']['agent']['n']} of
        drawing one on which the agent did no better than the workflow. Quote a rate
        with its interval: 40 tasks can show a big gap and cannot settle a small one.
        Nor can they show that a rare, costly mistake never happens: gates do that job.
    """)
    show.note("Lesson 9.5 takes over once the system runs: thousands of logged tasks, break-even per group "
              "of tasks, shadow run, rollback. Lesson 13.2 covers repeated trials of the same agent task.")

    show.takeaways([
        "Decide the design before writing the loop. The decision turns on whether the steps "
        "can be listed in advance, how varied the inputs are, the cost of one wrong step, "
        "what an auditor must replay and where a person must decide.",
        "Start on the lowest rung (one call, then a workflow, then an agent) and climb only "
        "when real inputs prove the simpler design cannot cope.",
        "A workflow's evidence is a step log with the same shape every run. An agent's "
        "evidence is a transcript that differs per input. Build the observability that matches.",
        "Anything that must always happen, or must never happen, belongs in code: a fixed "
        "step, a gate, a human approval. Not in the model's discretion.",
        "Do not over-correct. For open-ended work, a rigid chain of single calls is as "
        "much a design error as an agent for a three-step form. Hybrids are normal.",
        "Compare cost per completed task, not per call: an agent's calls and tokens grow "
        "with every turn of its loop.",
        "Test the choice with a pilot: the same few dozen tasks on every rung. Climb when the "
        "gain is more than luck and one more completed task costs less than a failed one.",
    ])

    # TRY THIS
    # --------
    # 1. In data/01_scenario_cards.json set "audit_replay_required": true on card
    #    C3 and run with --offline. The recommendation becomes "agent with gated
    #    actions" and a new reason appears. Then set "steps_enumerable": false on
    #    C2: a costly, audited process whose path cannot be listed is still an
    #    agent, but never a free one. Step 9 then reports that the pilot disagrees
    #    with the helper for C2: the agent solved no more tasks than the workflow.
    # 2. In data/01_expense_policy.json lower the "meals" limit from 60 to 30 and
    #    run with --offline. The workflow's decision for EC-102 changes in step 3
    #    without a single prompt being edited. In step 7 the scripted agent still
    #    says "approve" (its script does not know the new limit) and the gate holds
    #    the payment: the rule lives in code and data, not in anyone's wording.
    # 3. In step 5 change max_turns=7 to max_turns=2 and run with --offline. Both
    #    agent runs stop with "max_turns" and no decision, and the gate in step 7
    #    pays nothing. An agent that runs out of turns must fail safe like this.
    # 4. Run the lesson several times on your local model (python run.py 5.1) and
    #    compare the tool paths in step 5 between runs. Then look at step 4 in the
    #    same runs: the step order there never moves. Add temperature=0 to the
    #    run_agent(...) call to see a local model's path settle down. Current
    #    Claude models reject a non-default temperature (chat() leaves it out),
    #    which is one more reason to gate what matters.
    # 5. In data/01_pilot_runs.json set "cost_of_a_failure_usd" for C3 to 0.30 and
    #    run with --offline. The agent still solves twice as many tasks, but one
    #    more completed task now costs more than a failed one, so step 9 keeps the
    #    workflow and reports that helper and pilot disagree.


if __name__ == "__main__":
    run_lesson(main)
