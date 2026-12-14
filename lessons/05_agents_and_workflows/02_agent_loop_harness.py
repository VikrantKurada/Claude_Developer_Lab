"""
Lesson 5.2: The loop you own - a harness with real exit conditions

WHAT YOU WILL LEARN
-------------------
* The contract of an agent loop: the model only ASKS for a tool, your code runs
  it, and the history must pair every request with its result.
* That `stop_reason` is the loop's control signal, and that each of its values
  needs its own branch. Only one of them means "run tools and go round again".
* How to end a run without the model's cooperation: an iteration cap, a spend
  cap, a wall-clock cap and a repeated-call detector.
* How to label what happened honestly: done, declined, truncated, refused,
  empty reply, capped. A capped run is neither a success nor a failure.
* Where a human checkpoint goes (in code, before the tool runs) and what the
  model must be told when the answer is no, or when nobody is there to ask.
* That the SDK's tool runner is this same loop with the bookkeeping done for
  you, and which decisions stay yours.

WHY IT MATTERS
--------------
An agent that works in a demo and an agent you can leave running differ in one
place: what happens when the model does NOT stop on its own. A loop that waits
for the model to say "finished" will, sooner or later, meet a reply that was
cut off, declined or empty, and re-send the same paid request until someone
notices the bill. The other half is reporting. If a run that hit its limit is
recorded as "done", your success rate is wrong and nobody looks at the runs
that need attention. Both problems are solved in a few dozen lines of ordinary
code, and those lines are this lesson.

HOW TO RUN
----------
    python run.py 5.2                    your local Ollama model drives runs 1 and 5a
    python run.py 5.2 --offline          scripted replies, same result every run
    python run.py 5.2 --provider claude  Claude drives them, and step 9 runs for real

Runs 2, 3, 4 and 5b always use scripted replies, on every back end: they show
behaviour (a cut-off reply, a model that never stops, a paused or declined
turn, a person who approves) that cannot be ordered from a live model on demand.

WORDS USED
----------
harness        the code around the model: it sends requests, runs tools, enforces limits
iteration      one request to the model plus the handling of its reply
stop_reason    the field of a reply that says WHY the model stopped writing
tool_use       a content block in which the model asks for a tool: id, name, input
tool_result    the content block in which your code answers, pointing at that id
exit condition a test in the harness that ends the run
cap            an exit condition that is a hard limit (iterations, money, time)
outcome        the label the harness gives a finished run
checkpoint     a point where the harness stops and asks a person before acting
server tool    a tool the API platform runs itself (web search, code execution)
"""

import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (Script, SetupError, chat, claude_client, claude_model, claude_request,  # noqa: E402
                 current_provider, pricing, run_lesson, show, tool_call)

DATA_FILE = Path(__file__).resolve().parent / "data" / "02_orders.json"

# The shop's records, as three dictionaries keyed by id. reset_store() fills
# them from the data file. Every run starts by calling it, so a cancellation
# made in one run can never change what the next run finds.
STORE = {"orders": {}, "customers": {}, "shipments": {}}


def reset_store() -> None:
    data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    STORE["orders"] = {row["order_id"]: row for row in data["orders"]}
    STORE["customers"] = {row["customer_id"]: row for row in data["customers"]}
    STORE["shipments"] = {row["order_id"]: row for row in data["shipments"]}


SYSTEM = ("You are the order desk assistant of Spoke & Sprocket, a bicycle workshop. Use the tools "
          "for facts about orders, customers and shipments: never guess. Call a tool in the same "
          "reply instead of saying you will check. If a tool result is an error, read it: correct "
          "your input, or tell the customer plainly what could not be done. Do not repeat a call "
          "that has already been answered. When you have what you need, answer in two or three "
          "sentences.")


def text_field(description: str) -> dict:
    return {"type": "string", "description": description}


def tool(name: str, description: str, fields: dict) -> dict:
    """Build one tool definition. Every field of these tools is a required string."""
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": fields,
                             "required": list(fields), "additionalProperties": False}}


# --- THE TOOLS THE MODEL MAY ASK FOR -----------------------------------------
# A definition is a name, a description and a JSON Schema for the input (lesson
# 4.1 is about writing these well). Four tools only read. One changes data.
TOOLS = [
    tool("get_order", "Look up one order by its id. Returns the item, status, total and customer id.",
         {"order_id": text_field("An order id, for example SO-3101.")}),
    tool("get_customer", "Look up one customer by id. Returns the name and preferred contact.",
         {"customer_id": text_field("The customer_id value that get_order returned.")}),
    tool("get_shipping", "Track the shipment of one order. Returns carrier, status and dates.",
         {"order_id": text_field("An order id, for example SO-3101.")}),
    tool("search_orders", "Find orders by part of a customer's name, when no order id is known.",
         {"customer_name": text_field("Part of the customer's name.")}),
    tool("cancel_order", "Cancel one order that is still being processed. This changes the order.",
         {"order_id": text_field("An order id, for example SO-3103."),
          "reason": text_field("Why the order is cancelled, in a few words.")}),
]
TOOL_BY_NAME = {definition["name"]: definition for definition in TOOLS}

# Which tools need a person's approval. This table lives in the HARNESS, not in
# the definitions sent to the model: what counts as dangerous is your policy,
# not something the model decides or can talk its way around.
NEEDS_APPROVAL = {"cancel_order"}


# --- THE CODE BEHIND THE TOOLS -----------------------------------------------
# Ordinary functions. When something is wrong they raise an ordinary exception
# whose message says what failed AND what to do next; execute() below turns it
# into a result the model can read.
def get_order(order_id: str) -> dict:
    order = STORE["orders"].get(order_id.strip().upper())
    if order is None:
        raise LookupError(f"No order with id '{order_id}'. Order ids look like SO-3101. "
                          "If you only know the customer's name, call search_orders.")
    return order


def get_customer(customer_id: str) -> dict:
    customer = STORE["customers"].get(customer_id.strip().upper())
    if customer is None:
        raise LookupError(f"No customer with id '{customer_id}'. Customer ids look like C-204; "
                          "get_order returns the customer id of an order.")
    return customer


def get_shipping(order_id: str) -> dict:
    order = get_order(order_id)
    shipment = STORE["shipments"].get(order["order_id"])
    if shipment is None:
        raise LookupError(f"{order['order_id']} has no shipment yet: its status is "
                          f"'{order['status']}'. There is nothing to track until it ships.")
    return shipment


def search_orders(customer_name: str) -> dict:
    wanted = customer_name.strip().lower()
    customer_ids = [c["customer_id"] for c in STORE["customers"].values() if wanted in c["name"].lower()]
    matches = [o for o in STORE["orders"].values() if o["customer_id"] in customer_ids]
    if not matches:
        # An empty search is not an error, but it must SAY that it is empty. A bare
        # [] can read as "the tool broke" and invites the model to try again.
        return {"matches": [], "note": f"No customer name contains '{customer_name}'. Searching "
                                       "again with the same text will return the same answer."}
    return {"matches": matches}


def cancel_order(order_id: str, reason: str) -> dict:
    order = get_order(order_id)
    if order["status"] != "processing":
        raise ValueError(f"{order['order_id']} is '{order['status']}': only an order that is still "
                         "'processing' can be cancelled.")
    order["status"] = "cancelled"       # changes this process's copy only; no file is written
    return {"order_id": order["order_id"], "status": "cancelled", "reason": reason}


HANDLERS = {"get_order": get_order, "get_customer": get_customer, "get_shipping": get_shipping,
            "search_orders": search_orders, "cancel_order": cancel_order}


def check_call(name: str, tool_input) -> str | None:
    """Look at a tool call BEFORE running it. Returns a problem as text, or None.

    A model can invent a tool name or leave out an argument. Catching that here
    gives the model a precise message instead of a Python TypeError."""
    definition = TOOL_BY_NAME.get(name)
    if definition is None:
        return f"Unknown tool '{name}'. Available tools: {', '.join(HANDLERS)}."
    if not isinstance(tool_input, dict):
        return f"Invalid input for {name}: the input must be a JSON object."
    fields = definition["input_schema"]["properties"]
    for field in fields:
        if not isinstance(tool_input.get(field), str) or not tool_input[field].strip():
            return (f"Invalid input for {name}: '{field}' is required and must be a non-empty "
                    f"string. Call {name} again with it.")
    for field in tool_input:
        if field not in fields:
            return f"Invalid input for {name}: unexpected field '{field}'. Allowed: {', '.join(fields)}."
    return None


def execute(name: str, tool_input: dict) -> tuple[str, bool]:
    """Run one tool call. Returns (text for the model, is_error). NEVER raises.

    TOOL ERRORS ARE DATA. A failed lookup is information the model needs, not a
    reason for the harness to crash. Two ways to get this wrong:
      * let the exception escape: the whole run dies on a typo in an order id;
      * catch it and return something that looks normal ("{}" or "ok"): the
        model cannot tell the call failed, and reports a made-up result.
    The right shape is a tool_result with is_error true and a message that says
    what failed and what to do next."""
    problem = check_call(name, tool_input)
    if problem:
        return problem, True
    try:
        return json.dumps(HANDLERS[name](**tool_input)), False
    except Exception as error:      # noqa: BLE001 - every tool failure becomes a result
        return str(error), True


# --- THE HUMAN CHECKPOINT ----------------------------------------------------
# An approver is a function the harness calls before a tool listed in
# NEEDS_APPROVAL runs. It answers "yes", "no" or "nobody". The third answer
# matters: a scheduled job or a test has no person to ask, and the model must
# not be told to wait for an approval that cannot come.
def ask_a_person(name: str, tool_input: dict) -> str:
    # show.ask() returns None when nobody can answer: a test, a scheduled run,
    # output piped to a file. (In a notebook it asks in the input box.)
    answer = show.ask(f"APPROVAL NEEDED: run {name}({json.dumps(tool_input)})? [y/N]")
    if answer is None:
        print("(no keyboard input available: nobody is here)")
        return "nobody"
    return "yes" if answer.strip().lower() in ("y", "yes") else "no"


def always_yes(name: str, tool_input: dict) -> str:
    """Stands in for a person who approves, so the approved path can be shown unattended."""
    return "yes"


def denial_text(name: str, decision: str) -> str:
    """What the model is told when a gated call does not run.

    Models tend to follow the widest reading of a denial. So the message says
    exactly what was blocked and why, and says that nothing changed. It offers
    approval as a way forward only when someone could actually give it: to a run
    nobody is watching it says plainly that nobody can approve, so the model does
    not stop and wait. And it does not forbid anything beyond this one call."""
    if decision == "nobody":
        return (f"Blocked: {name} was not run. It needs a staff member's approval and nobody is "
                "available to approve in this run. Nothing was changed.")
    return (f"Declined: a staff member reviewed this {name} request and said no. Nothing was "
            "changed. Do not request it again in this conversation.")


# --- LIMITS, AND WHAT A RUN COSTS --------------------------------------------
# Exit conditions the model cannot override. Each one produces its own outcome
# label. Size the numbers from measurements of YOUR task on the model you ship:
# the number of steps a task takes changes between model generations, in either
# direction, so a cap that fitted one model can cut the next one off mid-task
# or bound nothing. The model is not told about these limits here. A model
# cannot plan around a limit it cannot see, so telling it is a change worth
# testing on your own task; the limit is enforced in code either way.
DEFAULT_LIMITS = {
    "max_iterations": 8,       # requests to the model in one run
    "max_cost_usd": 0.05,      # list-price spend in one run
    "max_seconds": 180,        # wall-clock time for one run
    "max_repeats": 3,          # the same tool with the same input this many times; None = off
    "max_continuations": 5,    # how often a paused turn is sent back (see pause_turn below)
}

# max_tokens is a ceiling on ONE reply, not a target, and the model cannot see
# it. On current Claude models the reasoning the model does before answering
# counts toward it, so a ceiling that is generous for a local model can cut a
# Claude turn off half way. That is why the number depends on the back end.
MAX_TOKENS = 4096 if current_provider() == "claude" else 600

# The spend meter needs a price. A local model costs nothing per token, so on
# the other back ends each reply is priced AS IF Claude had produced it, at the
# list prices recorded in lab/pricing.py (a dated snapshot, see that file).
PRICE_MODEL = claude_model() if claude_model() in pricing.MODELS else "claude-opus-5-5"


def finish(run: dict, outcome: str, detail: str, answer: str = "") -> dict:
    run["outcome"], run["detail"], run["answer"] = outcome, detail, answer
    return run


def clip(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[:limit] + " ..."


def counted(names: list[str]) -> str:
    """['a', 'b', 'a'] -> 'a x2, b'. Keeps the outcome table narrow."""
    parts = []
    for name in dict.fromkeys(names):           # each name once, in first-seen order
        times = names.count(name)
        parts.append(name if times == 1 else f"{name} x{times}")
    return ", ".join(parts) or "-"


def run_harness(task: str, *, script, limits: dict | None = None, approve=ask_a_person,
                scripted_only: bool = False, show_results: bool = True) -> dict:
    """Run one agent task to a NAMED outcome. This function is the lesson.

    task           what the user asked for
    script         the scripted replies used when no model answers
    limits         overrides for DEFAULT_LIMITS
    approve        the approver called before a tool in NEEDS_APPROVAL runs
    scripted_only  True = use the script on every back end (for behaviour a
                   live model cannot be asked to show)
    show_results   print one line per tool result under the trace line
    """
    limits = {**DEFAULT_LIMITS, **(limits or {})}
    reset_store()
    messages = [{"role": "user", "content": task}]
    run = {"outcome": "", "detail": "", "answer": "", "iterations": 0, "cost": 0.0,
           "executed": [], "denied": [], "messages": messages}
    started = time.monotonic()
    call_counts: dict[str, int] = {}
    continuations = 0

    while True:
        # ---- EXIT CONDITIONS THAT DO NOT NEED THE MODEL'S CONSENT ----------
        # Checked before every request. The history is complete at this point
        # (it ends with the task, with tool results, or with a paused turn), so
        # stopping here leaves a conversation that could be sent again later.
        # It lives in this process's memory, though: if the process is killed, the
        # history and the counters go with it, and finish() never runs. Lesson 9.3
        # saves both to disk after every reply and every tool result, and shows
        # what it takes to resume without repeating a side effect.
        if run["iterations"] >= limits["max_iterations"]:
            return finish(run, "capped (iterations)",
                          f"{limits['max_iterations']} requests made and the model had not finished")
        # The spend cap is checked after the fact: the request that crosses the
        # line has already been paid for. So set the cap at least one request
        # below the amount a run must never exceed.
        if run["cost"] >= limits["max_cost_usd"]:
            return finish(run, "capped (spend)",
                          f"${run['cost']:.4f} spent, limit ${limits['max_cost_usd']:.4f}")
        # The time cap is checked between requests. It cannot interrupt a
        # request that is already running; that needs a timeout on the call.
        if time.monotonic() - started >= limits["max_seconds"]:
            return finish(run, "capped (time)", f"more than {limits['max_seconds']} seconds")

        # ---- ONE REQUEST ---------------------------------------------------
        # The API is stateless: the whole history goes out every time, which is
        # why input tokens grow from one iteration to the next.
        reply = chat(messages, system=SYSTEM, tools=TOOLS, max_tokens=MAX_TOKENS,
                     temperature=0,      # steadier local runs; not sent to Claude (lesson 1.2)
                     offline=script, provider="offline" if scripted_only else None)
        run["iterations"] += 1
        run["cost"] += pricing.cost_of_usage(PRICE_MODEL, reply.usage)
        calls = reply.tool_uses
        print(f"  iter {run['iterations']} | {len(messages)} msg, last={messages[-1]['role']} | "
              f"{reply.stop_reason} | {', '.join(c['name'] for c in calls) or '-'} | "
              f"in={reply.usage.get('input_tokens', 0)} | ${run['cost']:.4f}")
        stop = reply.stop_reason

        # ---- EVERY stop_reason GETS ITS OWN BRANCH -------------------------
        if stop == "refusal":
            # The API declined to continue. Claude only. It arrives as a normal,
            # successful response, so code that never looks at stop_reason
            # would carry on as if nothing happened. The content may be empty
            # (declined before any output) or partial, and it may still hold a
            # tool_use block cut off mid-input: NEVER run it. stop_details is
            # informational and may be missing, so the branch is chosen on
            # stop_reason and the category is only reported.
            details = reply.stop_details or {}
            return finish(run, "refused", f"category={details.get('category')}; "
                          f"{len(calls)} tool call(s) in that turn were not executed")

        if stop in ("max_tokens", "model_context_window_exceeded"):
            # The reply hit the max_tokens ceiling and was cut off. (Its rarer
            # cousin, model_context_window_exceeded, means the reply ran into the
            # model's context window instead; the documentation says to treat it
            # as truncated too, so it shares this branch.) A tool_use
            # block in such a reply can hold input that stopped half way and
            # still parses as a valid, INCOMPLETE object, so "it parsed" proves
            # nothing: do not run it. Do not loop either: nothing in the history
            # changed, so the next request would be the same request. The remedy
            # is a retry with a HIGHER max_tokens; a product would do that once.
            # Here the run ends and says why.
            limit = f"max_tokens={MAX_TOKENS}" if stop == "max_tokens" else "the context window"
            return finish(run, "truncated", f"reply cut off at {limit}; "
                          f"{len(calls)} tool call(s) in that turn were not executed")

        if stop == "pause_turn":
            # Claude only. It appears with server tools: the platform runs its
            # own tool loop inside one request, and when that loop reaches its
            # limit it hands the unfinished turn back. This is not an error and
            # not the end. Append the assistant content and send the conversation
            # again with NO new user message (no "Continue."): the API sees the
            # unfinished turn at the end and resumes it. Send the same tools as
            # before (and, if the paused reply carried a container, its id).
            # Bounded, like everything else in a loop.
            continuations += 1
            if continuations > limits["max_continuations"]:
                return finish(run, "capped (continuations)",
                              f"a paused turn was sent back {limits['max_continuations']} times")
            messages.append(reply.as_message())
            continue

        if stop == "stop_sequence":
            # The model wrote one of the strings listed in the request's
            # stop_sequences. This harness sends none, so it cannot happen here;
            # a harness that does send them decides what such a stop means.
            messages.append(reply.as_message())
            return finish(run, "done (stop sequence)", "ended at a stop sequence", reply.text)

        if stop == "end_turn":
            # The model chose to stop. That is only an answer if there is one.
            # A reply with no text and no tool call would otherwise make the run
            # read as finished with nothing to show. Keep the empty turn out of
            # the history and record it as what it is: sending the same request
            # again does not help. The documentation names a common cause (text
            # blocks added right after tool results) and, as a last resort, a NEW
            # user message such as "Please continue".
            # (Ending a run by FORCING a call to a "finish" tool is not an option
            # on several current Claude models, the lab's default among them:
            # they reject a forced tool_choice. Lesson 2.2 has the details.)
            if not reply.text.strip():
                return finish(run, "empty reply", "end_turn with no text and no tool call")
            messages.append(reply.as_message())
            if run["denied"]:
                # The model answered, but an action it asked for did not happen.
                # Counting this as "done" would overstate what the run achieved.
                return finish(run, "declined", f"not performed: {', '.join(run['denied'])}", reply.text)
            return finish(run, "done", "the model finished and gave an answer", reply.text)

        if stop != "tool_use" or not calls:
            # The safety net. The list of stop reasons is not closed: it has
            # grown before (model_context_window_exceeded, handled above, is a
            # later addition), and the beta API types one more value
            # ("compaction"). A value this code does not know must END the run
            # under its own name, never fall through to "again".
            # The same net catches a reply that says tool_use but holds no
            # tool_use block (a local model translated badly, for example).
            if stop == "tool_use":
                return finish(run, "stopped (tool_use with no call)", "nothing to run, so nothing to answer")
            return finish(run, f"stopped (unhandled stop_reason: {stop})", "no branch for this value")

        # ---- tool_use: THE ONLY BRANCH THAT RUNS TOOLS AND GOES AGAIN -------
        # (pause_turn above also goes round again, but runs nothing: the
        # platform finishes its own turn.)
        # Repeated-call detector, before anything is appended or run. The same
        # tool with the same input, in a run where nothing else changed, will
        # return the same result: the model is stuck. (A tool that is MEANT to
        # be polled needs its own allowance.)
        for call in calls:
            key = call["name"] + " " + json.dumps(call.get("input", {}), sort_keys=True)
            call_counts[key] = call_counts.get(key, 0) + 1
            if limits["max_repeats"] and call_counts[key] >= limits["max_repeats"]:
                return finish(run, "capped (repeat)", f"{call['name']} requested "
                              f"{call_counts[key]} times with identical input")

        # PAIRING RULE 1: append the WHOLE assistant content list, not just its
        # text. The tool_use blocks (and, on Claude, any thinking blocks) must
        # go back unchanged; without them the tool_result blocks below point at
        # ids that do not exist and the next request is rejected.
        messages.append(reply.as_message())

        # PAIRING RULE 2: one reply may hold SEVERAL tool_use blocks (parallel
        # tool use). Answer every one, and put all the answers in ONE user
        # message, each carrying the id of the call it answers. One result per
        # message, a missing result or a wrong id breaks the history.
        # Several calls in one turn are the model's choice. If your tools must
        # run one at a time, Claude accepts tool_choice {"type": "auto",
        # "disable_parallel_tool_use": true}: at most one call per reply.
        results = []
        for call in calls:
            name, tool_input = call["name"], call.get("input", {})
            decision = "yes"
            if name in NEEDS_APPROVAL and check_call(name, tool_input) is None:
                # THE CHECKPOINT. It is code in the loop, so it applies every
                # time; a sentence in the prompt ("ask before cancelling") only
                # applies when the model follows it. A malformed call is not
                # worth a person's time, so it skips the question and fails below.
                decision = approve(name, tool_input)
            if decision == "yes":
                text, is_error = execute(name, tool_input)
                if not is_error:
                    run["executed"].append(name)
            else:
                # Not run. The model is told so in the same place a result would
                # go, flagged as an error, so that it does not assume success.
                text, is_error = denial_text(name, decision), True
                run["denied"].append(name)
            result = {"type": "tool_result", "tool_use_id": call["id"], "content": text}
            if is_error:
                result["is_error"] = True
            results.append(result)
            if show_results:
                print(f"         {name} -> {'ERROR: ' if is_error else ''}{clip(text)}")
        messages.append({"role": "user", "content": results})


def naive_loop(task: str, script, demo_guard: int = 4) -> None:
    """The loop most first drafts contain. It is WRONG on purpose.

    It treats "not end_turn" as "keep going". That is right for tool_use and
    wrong for everything else: after max_tokens (or a refusal) nothing is
    appended, so the next request is byte-for-byte the same request."""
    messages = [{"role": "user", "content": task}]
    spend, requests, stop_reason = 0.0, 0, None
    while stop_reason != "end_turn":                 # <-- the bug
        if requests == demo_guard:                   # NOT part of the naive loop:
            print(f"  ... stopped by this lesson after {demo_guard} requests; "
                  "the real loop has no such line")
            break                                    # it exists so the lesson ends
        # A fingerprint of the full request body. Equal fingerprints mean the
        # two requests are byte-identical.
        body = json.dumps(claude_request(messages, system=SYSTEM, tools=TOOLS, max_tokens=MAX_TOKENS),
                          sort_keys=True)
        fingerprint = hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]
        reply = chat(messages, system=SYSTEM, tools=TOOLS, max_tokens=MAX_TOKENS,
                     offline=script, provider="offline")
        requests += 1
        spend += pricing.cost_of_usage(PRICE_MODEL, reply.usage)
        stop_reason = reply.stop_reason
        print(f"  request {requests} | fingerprint {fingerprint} | {stop_reason} | ${spend:.4f}")
        if stop_reason == "tool_use":
            messages.append(reply.as_message())
            results = [{"type": "tool_result", "tool_use_id": call["id"],
                        "content": execute(call["name"], call.get("input", {}))[0]}
                       for call in reply.tool_uses]
            messages.append({"role": "user", "content": results})
        # Any other stop reason arrives here with the history untouched, and the
        # `while` condition sends the same request again.


def pairing_problems(messages: list[dict]) -> list[str]:
    """Check the history against the pairing rules: the tool_use ids of each
    assistant message must be answered, all of them, by the very next message."""
    problems = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant" or isinstance(message["content"], str):
            continue
        asked = [block["id"] for block in message["content"] if block.get("type") == "tool_use"]
        if not asked:
            continue
        answered = []
        if index + 1 < len(messages) and isinstance(messages[index + 1]["content"], list):
            answered = [block.get("tool_use_id") for block in messages[index + 1]["content"]
                        if block.get("type") == "tool_result"]
        if sorted(asked) != sorted(answered):
            problems.append(f"message {index + 1} asked for {asked}, the next message answered {answered}")
    return problems


def after_cancel_attempt(request: dict) -> str:
    """A scripted final reply that depends on what the harness sent back: it
    reads the last message of the request (the tool results) like a model would."""
    blocked = any(block.get("is_error") for block in request["messages"][-1]["content"])
    if blocked:
        return ("I could not cancel order SO-3103: the cancellation was not approved in this "
                "conversation, so the order is unchanged and still being processed.")
    return "Order SO-3103 (child seat, rear mount) is now cancelled, as you asked."


# --- THE SAME AGENT ON THE SDK'S TOOL RUNNER ---------------------------------
# The official Python SDK ships a tool runner (a beta feature): you hand it
# typed Python functions, and it does what run_harness() does by hand - sends
# the request, runs the tools the model asks for, appends the results in one
# message, and repeats until the model stops asking. The API reference
# recommends it over a hand-written loop for an agent with your own tools. This
# lab builds the loop by hand FIRST because that makes the mechanics visible.
# It also resumes a paused turn (pause_turn) by itself, and each resume counts
# toward max_iterations. What the runner does not decide for you: which tools
# need a person, how many iterations are too many, and what to call the outcome.
# One default to know: the runner in this SDK release keeps the conversation
# on the server (a "message thread", also beta) and sends only the new messages
# each turn. thread=False below switches that off, so that every request it
# makes carries the full history, exactly like the requests of run_harness().
# Step 9 prints this function; it is CALLED only on the claude back end.
def tool_runner_demo(task: str) -> str:
    try:
        from anthropic import APIError, beta_tool
        from anthropic.lib.tools import ToolError
    except ImportError:
        raise SetupError("The tool runner needs the official SDK:  pip install anthropic") from None

    def run_or_raise(name: str, tool_input: dict) -> str:
        text, is_error = execute(name, tool_input)
        if is_error:
            raise ToolError(text)          # the runner sends this back with is_error true
        return text

    # @beta_tool builds the tool definition from the function: its name, the
    # opening text of its docstring (the description), and its type hints plus
    # the "Args:" section (the input schema).
    @beta_tool
    def get_order(order_id: str) -> str:
        """Look up one order by its id. Returns the item, status, total and customer id.

        Args:
            order_id: An order id, for example SO-3101.
        """
        return run_or_raise("get_order", {"order_id": order_id})

    @beta_tool
    def cancel_order(order_id: str, reason: str) -> str:
        """Cancel one order that is still being processed. This changes the order.

        Args:
            order_id: An order id, for example SO-3103.
            reason: Why the order is cancelled, in a few words.
        """
        # With the runner, the checkpoint moves INSIDE the tool function: ask,
        # and on anything but yes return a "not done" result instead of acting.
        # (The other documented route: look at the tool_use blocks of each
        # message the loop yields and take over the next request with
        # runner.set_messages_params() before the tool runs.)
        decision = ask_a_person("cancel_order", {"order_id": order_id, "reason": reason})
        if decision != "yes":
            raise ToolError(denial_text("cancel_order", decision))
        return run_or_raise("cancel_order", {"order_id": order_id, "reason": reason})

    cap = 6
    runner = claude_client().beta.messages.tool_runner(
        model=claude_model(),
        max_tokens=MAX_TOKENS,
        system=SYSTEM,
        tools=[get_order, cancel_order],
        messages=[{"role": "user", "content": task}],
        max_iterations=cap,   # the runner's iteration cap; without it there is no limit
        thread=False,         # send the full history each turn, like the loop above
    )
    last, count = None, 0
    try:
        for message in runner:     # one assistant message per iteration, BEFORE its tools run
            last, count = message, count + 1
            names = [block.name for block in message.content if block.type == "tool_use"]
            print(f"  iter | {message.stop_reason} | {', '.join(names) or '-'} | "
                  f"in={message.usage.input_tokens}")
    except APIError as error:
        return f"stopped (API error: {type(error).__name__}: {clip(str(error), 120)})"
    # The runner ended the loop. Naming the outcome is still your job.
    if last is None:
        return "stopped (no reply)"
    if last.stop_reason in ("tool_use", "pause_turn") and count >= cap:
        # max_iterations reached with the turn unfinished. Note: the runner
        # still ran that last turn's tool calls after the loop body, so their
        # results exist even though the model never read them.
        return "capped (iterations)"
    if last.stop_reason == "tool_use":
        return "stopped (tool_use with no call)"
    if last.stop_reason == "end_turn":
        has_text = any(block.type == "text" and block.text.strip() for block in last.content)
        return "done" if has_text else "empty reply"
    return {"max_tokens": "truncated", "model_context_window_exceeded": "truncated",
            "refusal": "refused"}.get(last.stop_reason,
                                      f"stopped (unhandled stop_reason: {last.stop_reason})")


def main() -> None:
    show.title("Lesson 5.2: The loop you own - a harness with real exit conditions")
    live = current_provider() != "offline"
    driver = current_provider() if live else "script"
    ledger = []     # one row per run, for the outcome table in step 8

    def report(label: str, run: dict, driven_by: str) -> None:
        """Print how a run ended and remember it for the outcome table."""
        show.value("outcome", run["outcome"])
        show.value("why", run["detail"])
        if run["answer"]:
            print("  answer:")
            show.block({"type": "text", "text": clip(run["answer"].strip(), 500)})
        ledger.append([label, driven_by, run["outcome"], run["iterations"],
                       counted(run["executed"]), f"${run['cost']:.4f}"])

    # ------------------------------------------------------------------ 1 --
    show.step("1. The contract, the tools and the limits")
    # THE HARNESS CONTRACT. The model never runs anything. It writes a tool_use
    # block ("please run get_order with this input") and stops. Your code runs
    # the function and sends back a tool_result block. The model reads it and
    # either asks for more or answers. The loop around that exchange - and
    # every decision about when it ends - belongs to you.
    show.say("""
        The model asks, the harness acts. Five tools are offered; four only read, and
        cancel_order changes data, so the harness (not the model) marks it as needing a
        person's approval.
    """)
    show.table([[t["name"], "needs approval" if t["name"] in NEEDS_APPROVAL else "runs directly",
                 ", ".join(t["input_schema"]["required"])] for t in TOOLS],
               ["tool", "harness policy", "input fields"])
    print()
    show.data(DEFAULT_LIMITS, "Limits enforced by the harness, whatever the model does")
    show.note(f"Spend is priced at the list prices of {PRICE_MODEL} recorded in lab/pricing.py "
              f"({pricing.PRICE_SNAPSHOT}). A local model or a script costs nothing per token; "
              "there the meter prices the tokens as if Claude had produced them, so the cap has "
              "something to count.")
    show.say("""
        Each iteration prints one trace line:
        iter N | messages sent, author of the last one | stop_reason | tool calls |
        input tokens of this request | spend so far.
    """)
    # COST GATE. On Claude, runs 1 and 5 and the tool runner in step 9 are live:
    # up to 22 requests with max_tokens=4096 each (thinking counts as output).
    # Each run's spend cap stops it after about 0.05 USD plus the request that
    # crosses the line, but the worst case for the three together is still
    # about 0.95 USD at list price. So the lesson asks first. On "no", or when
    # nobody is at the keyboard, the scripts stand in for Claude.
    scripted = False
    if current_provider() == "claude" and not show.confirm(
            "Up to 22 requests to Claude (runs 1 and 5, then the tool runner in step 9), worst case "
            "about 0.95 USD at claude-opus-5-5 list prices - send it?"):
        scripted, live, driver = True, False, "script"
        show.note("Not sent: the scripted replies stand in for Claude in this run.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Run 1: the happy path, and the two pairing rules")
    # The script for when no model answers. Reply 1 asks for one tool. Reply 2
    # asks for TWO tools in one turn. Reply 3 is the answer.
    happy = Script([
        tool_call("get_order", order_id="SO-3101"),
        ["The order has shipped. I need the customer record and the tracking details.",
         tool_call("get_customer", customer_id="C-204"),
         tool_call("get_shipping", order_id="SO-3101")],
        "Order SO-3101 (gravel wheelset) belongs to Maya Lindqvist. It is in transit with "
        "NordPost and expected on 2026-12-15.",
    ])
    run = run_harness("Where is order SO-3101, and which customer is it for?", script=happy,
                      scripted_only=scripted)
    report("1 happy path", run, driver)
    print()
    show.messages(run["messages"])
    # Read the printed history against the rules: each assistant message that
    # holds tool_use blocks is followed by exactly one user message holding a
    # tool_result for each id. (Lesson 2.2 breaks these rules one at a time.)
    most = max([len([b for b in m["content"] if b.get("type") == "tool_use"])
                for m in run["messages"] if m["role"] == "assistant"] or [0])
    show.value("most calls in one turn", most)
    show.value("pairing problems", pairing_problems(run["messages"]) or "none")
    if live and not run["executed"]:
        show.note("No tool call succeeded in this run. A live model does that now and then "
                  "(small local models more often): run again, or compare with --offline.")
    elif live and most < 2:
        show.note("This model asked for one tool per turn. Parallel calls are the model's choice; "
                  "--offline shows a turn with two. On Claude, tool_choice {'type': 'auto', "
                  "'disable_parallel_tool_use': True} limits a reply to one call.")
    show.say("""
        Input tokens rise from line to line because every request re-sends the whole
        history, tool results included. That growth is what the spend cap watches.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Tool errors are data (no model involved)")
    # execute() called directly, with the kinds of mistake a model makes. Each
    # comes back as text the model can act on, flagged with is_error. Lesson 4.2
    # goes deeper into what a good error message contains.
    reset_store()
    for name, tool_input in [("get_order", {"order_id": "3101"}),
                             ("get_shipping", {"order_id": "SO-3103"}),
                             ("cancel_order", {"order_id": "SO-3103"}),
                             ("refund_order", {"order_id": "SO-3102"})]:
        text, is_error = execute(name, tool_input)
        print(f"  {name}({json.dumps(tool_input)})")
        show.block({"type": "tool_result", "tool_use_id": "toolu_demo", "content": text,
                    "is_error": is_error})
    show.say("""
        None of these raised. Each message says what failed and what to do next, so the
        model can correct itself on the following turn. The opposite mistake is as bad:
        catching the error and returning "{}" tells the model the call worked.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Run 2: a cut-off reply, in the naive loop and in the harness")
    show.note("Scripted on every back end: a reply cut off inside a tool call cannot be ordered "
              "from a live model.")
    # One scripted reply, repeated for ever: the model started to write a
    # cancel_order call and hit max_tokens before the "reason" field. The input
    # that arrived is a valid object. It is also incomplete.
    cut_off = {"tool": "cancel_order", "input": {"order_id": "SO-3103"}, "stop_reason": "max_tokens"}
    task = "Please cancel order SO-3103, I ordered the wrong size."
    print("  The naive loop, `while stop_reason != \"end_turn\"`:")
    naive_loop(task, Script([cut_off]))
    show.say("""
        Four requests with the same fingerprint: the same bytes sent, a cut-off reply
        back each time (the script repeats it; a live model would most likely be cut
        off again), and every request paid in full. Without the lesson's guard, only a
        lucky end_turn would ever stop this loop.
    """)
    print("  The same reply through run_harness():")
    run = run_harness(task, script=Script([cut_off]), scripted_only=True)
    report("2 cut-off reply", run, "script")
    show.value("order SO-3103 is", STORE["orders"]["SO-3103"]["status"])

    # ------------------------------------------------------------------ 5 --
    show.step("5. Run 3: a model that never stops, and three caps")
    show.note("Scripted on every back end: the 'model' asks for the same search on every turn.")
    # The scripted model never produces end_turn. Something else has to end the
    # run, and WHICH cap fires first is part of the record.
    task = "Find the orders of a customer called Lindqvist-Berg."

    def stuck() -> Script:
        return Script([tool_call("search_orders", customer_name="Lindqvist-Berg")])

    print("  a) all limits at their defaults:")
    run = run_harness(task, script=stuck(), scripted_only=True)
    report("3a never stops", run, "script")
    per_request = run["cost"] / run["iterations"]

    print("\n  b) repeated-call detector switched off:")
    run = run_harness(task, script=stuck(), scripted_only=True, show_results=False,
                      limits={"max_repeats": None})
    report("3b detector off", run, "script")

    tight = round(2.5 * per_request, 4)
    print(f"\n  c) detector off, spend cap lowered to ${tight:.4f} (about 2.5 requests of this size):")
    run = run_harness(task, script=stuck(), scripted_only=True, show_results=False,
                      limits={"max_repeats": None, "max_cost_usd": tight})
    report("3c tight spend cap", run, "script")
    show.say("""
        Three different caps ended the same stuck run, and each left its own label.
        None of the three is "done" and none is "failed": the harness stopped a run
        whose model had not finished. Recorded as "capped", these runs can be counted,
        and a rising count tells you a limit is too small or a tool is confusing.
        Run (c) ended above its limit: the spend cap is checked before each request,
        so the request that crosses the line is already paid for. The fourth cap,
        wall-clock time, works the same way (see the code).
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Run 4: the rarer stop reasons - pause_turn, refusal, an empty end_turn")
    show.note("Scripted on every back end, in the documented shapes. pause_turn and refusal come "
              "only from the Claude API, and neither can be produced on demand. Illustrative.")

    print("  a) pause_turn: an unfinished turn handed back by the platform")
    # What a paused turn looks like: text, then a server_tool_use block (a call
    # to a tool the platform itself runs) with no result yet, and stop_reason
    # pause_turn. The second scripted reply is the continuation.
    paused_turn = [
        {"type": "text", "text": "I will check the carrier's current delay notices."},
        {"type": "server_tool_use", "id": "srvtoolu_demo_01", "name": "web_search",
         "input": {"query": "NordPost delivery delays December 2026"}},
        {"stop_reason": "pause_turn"},
    ]
    run = run_harness("Is NordPost reporting delivery delays this week?", scripted_only=True,
                      script=Script([paused_turn, "NordPost lists no delays on its notice page this week."]))
    report("4a paused turn", run, "script")
    # The first two messages are exactly what iteration 2 sent: the task and
    # the paused assistant turn. (The final answer was appended after that.)
    show.value("roles sent in iteration 2", [m["role"] for m in run["messages"][:2]])
    show.say("""
        Iteration 2 was sent with the assistant's paused turn as the LAST message and
        no user message after it. That is how a paused turn is resumed.
    """)
    # The shape of the request that resumes a paused turn on Claude. The server
    # tool is declared by type and name only: there is no input_schema and no
    # handler, because the platform runs it. To keep the printout short it shows
    # only that tool and no system prompt; a real resume sends the same system
    # prompt and the same tools as the request that paused.
    show.data(claude_request(run["messages"][:2], max_tokens=4096,
                             tools=[{"type": "web_search_20260209", "name": "web_search"}]),
              "The resume request this would send to Claude (nothing is sent)")

    print("\n  b) refusal: the API declined, and the turn still carries a tool call")
    refused_turn = [
        tool_call("cancel_order", order_id="SO-3103", reason="customer request"),
        {"stop_reason": "refusal",
         "stop_details": {"type": "refusal", "category": None,
                          "explanation": "(illustrative text: the API writes this field)"}},
    ]
    run = run_harness("Please cancel order SO-3103.", script=Script([refused_turn]),
                      scripted_only=True, approve=always_yes)
    report("4b refusal", run, "script")
    # The approver says yes to everything in this run, on purpose: the order is
    # still untouched, because the refusal branch returns before any tool runs.
    show.value("order SO-3103 is", STORE["orders"]["SO-3103"]["status"])

    print("\n  c) end_turn with nothing in it")
    run = run_harness("Where is order SO-3101?", script=Script([{"stop_reason": "end_turn"}]),
                      scripted_only=True)
    report("4c empty reply", run, "script")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Run 5: the human checkpoint")
    # The script: look the order up, ask to cancel it, then write a final reply
    # that depends on what came back (see after_cancel_attempt).
    def cancel_script() -> Script:
        return Script([
            tool_call("get_order", order_id="SO-3103"),
            tool_call("cancel_order", order_id="SO-3103", reason="ordered the wrong size"),
            after_cancel_attempt,
        ])

    task = "Please cancel order SO-3103, I ordered the wrong size."
    print("  a) with the real approver (it asks at the keyboard; unattended, it answers 'nobody'):")
    run = run_harness(task, script=cancel_script(), approve=ask_a_person, scripted_only=scripted)
    report("5a checkpoint", run, driver)
    show.value("order SO-3103 is", STORE["orders"]["SO-3103"]["status"])
    if not run["denied"] and "cancel_order" not in run["executed"]:
        show.note("No valid cancel_order call was made in this run, so the checkpoint was never "
                  "reached. Run again, or compare with --offline.")
    for message in run["messages"]:
        if message["role"] == "user" and isinstance(message["content"], list):
            for block in message["content"]:
                if block.get("is_error") and block["content"].startswith(("Blocked", "Declined")):
                    print("  What the model was told, in full:")
                    show.say(block["content"])

    print("  b) the same script with an approver that says yes (scripted on every back end):")
    run = run_harness(task, script=cancel_script(), approve=always_yes, scripted_only=True)
    report("5b approved", run, "script")
    show.value("order SO-3103 is", STORE["orders"]["SO-3103"]["status"])
    show.say("""
        The label follows what actually happened to the order, not how confident the
        final sentence sounds: "declined" when the gated call did not run, "done" when
        it did.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. The outcome table")
    show.table(ledger, ["run", "driven by", "outcome", "iterations", "tools executed", "spend"])
    show.say("""
        This table is what a dashboard should count. "done" is one row in several.
        Spend figures are list-price arithmetic on token counts (estimated when a
        script answers), not a bill.
    """)
    show.note("Two endings cannot appear here. If the process is killed, or a request to the model "
              "fails with an error (run_harness() does not catch those, see lesson 2.5), finish() "
              "never runs and the run leaves no row. So count the runs you started as well as the "
              "outcomes. Lesson 9.3 builds a loop that saves its state, so that a restarted "
              "process can carry on with the run.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. The same loop from the SDK: the tool runner")
    task = "Where is order SO-3101?"
    if current_provider() == "claude" and not scripted:
        show.say("Running tool_runner_demo() from this file (a few small requests):")
        reset_store()
        show.value("outcome", tool_runner_demo(task))
    else:
        if scripted:
            show.note("Not sent (the cost question in step 1 was answered no). "
                      "This is the function that would run:")
        else:
            show.say("""
                The tool runner belongs to the Claude SDK, so it runs only with
                --provider claude. This is the function that would run:
            """)
        for line in inspect.getsource(tool_runner_demo).splitlines():
            print("    " + line)
        print()
        print("  RECORDED EXAMPLE (illustrative, not a measurement) of what it prints:")
        print("  iter | tool_use | get_order | in=612")
        print("  iter | end_turn | - | in=701")
        show.value("outcome", "done")
    show.say("""
        The runner removed the bookkeeping: no history list, no pairing, no branches
        that decide whether to go round again. Three things stayed in your hands and
        are visible in the function:
        the checkpoint (inside cancel_order), the cap (max_iterations) and the outcome
        label (after the loop).
    """)

    show.takeaways([
        "Every stop_reason gets a branch. Only tool_use means 'run tools and go again'; an "
        "unknown value ends the run under its own name.",
        "Termination is the harness's job: caps on iterations, spend, time and repeats, each "
        "producing a named outcome. Capped is not done and not failed.",
        "Pairing is structural: the whole assistant content goes into the history, and all "
        "tool_results go back in one user message, matched by id.",
        "Never run a tool call from a turn that ended in max_tokens or refusal, and never "
        "accept an end_turn with nothing in it as an answer.",
        "A checkpoint is code in the loop, not a sentence in the prompt. A denial says what was "
        "blocked and why, and offers approval only when someone can give it.",
        "The tool runner is the same loop with the bookkeeping removed; the judgement about "
        "exits, gates and outcome labels is still yours.",
    ])

    # TRY THIS
    # --------
    # 1. Break it: delete the whole `if stop in ("max_tokens", ...)` branch in
    #    run_harness() and run with --offline. Run 2 is now caught by the safety
    #    net and labelled "stopped (unhandled stop_reason: max_tokens)". Then
    #    raise demo_guard in naive_loop() to 12 and watch the spend column.
    # 2. Set "max_iterations" in DEFAULT_LIMITS to 2 and run --offline. The happy
    #    path becomes "capped (iterations)": a task that would have finished,
    #    cut short by a cap sized too small.
    # 3. Run `python run.py 5.2 --offline` twice in a terminal (not piped):
    #    answer n at the approval prompt of run 5a the first time and y the
    #    second. Compare the outcome, the order status and what the model is
    #    told with the unattended "nobody" message.
    # 4. On the local model, change the task of run 1 to ask about order
    #    "SO-9999" and watch the is_error result and what the model does next.


if __name__ == "__main__":
    run_lesson(main)
