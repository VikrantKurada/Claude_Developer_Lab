"""
Lesson 2.2: The tool loop, thinking blocks and output you can parse

WHAT YOU WILL LEARN
-------------------
* How a tool is described to a model, and the loop your code runs when the
  model asks for one: call, result, call, result, until it answers.
* The rules that keep the conversation history valid: every tool call gets a
  result with the same id, all results of one reply travel in one message, a
  failed tool is reported (not raised), and reasoning blocks go back untouched.
* Three ways to get a record your code can parse: asking for JSON in the prompt
  (a request), a JSON output format, or a strict tool (both guarantees).
* Why "force the model to call this tool" is rejected by the newest Claude
  models, and what replaces it.

WHY IT MATTERS
--------------
A model that can only talk is a chat window. A model that can look up an order
or file a ticket is a product, and the part that makes it one is not the model:
it is the few dozen lines of YOUR code that run the tools and keep the history
straight. Most integration bugs live there. They do not show up as a bad answer;
they show up as a rejected request ("400") in production, or as a pipeline that
crashes on the one reply in a thousand that was not valid JSON.

HOW TO RUN
----------
    python run.py 2.2                    your local Ollama model runs the loop
    python run.py 2.2 --offline          scripted replies, same result every run
    python run.py 2.2 --provider claude  Claude (optional setup)

WORDS USED
----------
tool            a function in your application that the model may ASK you to run
tool_use        the content block in which the model asks: an id, a name, an input
tool_result     the content block in which you answer, pointing back at that id
tool_choice     the request field saying whether the model may, must or must not call a tool
thinking block  the model's reasoning, returned as a content block with a signature
signature       an opaque string from the API that proves a thinking block is intact
schema          a JSON Schema: a machine-readable description of a JSON shape
constrained decoding   the API only lets the model produce tokens that fit a schema
strict tool     a tool whose arguments are produced under constrained decoding
"""

import copy
import difflib
import hashlib
import hmac
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import Script, chat, claude_request, current_provider, run_lesson, show, tool_call  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
ORDERS = {row["order_id"]: row for row in json.loads((DATA / "02_orders.json").read_text(encoding="utf-8"))}
TRIAGE_SCHEMA = json.loads((DATA / "02_triage_schema.json").read_text(encoding="utf-8"))
CAPABILITIES = json.loads((DATA / "02_model_capabilities.json").read_text(encoding="utf-8"))

SYSTEM = ("You are the order desk assistant of Spoke & Sprocket, a bicycle workshop. Use the tools "
          "for facts: never guess an order's status or a refund amount. Never say you will check "
          "something later: call the tool in the same reply. If a tool reports an error, read it and "
          "try again with corrected input. When you have what you need, answer the customer in two "
          "or three sentences.")

# --- TOOL DEFINITIONS -------------------------------------------------------
# A tool definition has three parts, and the model reads all three:
#   name          how the model refers to the tool
#   description   WHEN to call it and what comes back. This is prompt text: a
#                 vague description is the commonest reason a tool is not used.
#   input_schema  a JSON Schema for the arguments, so the model knows their
#                 names, types and allowed values.
# The model never runs anything. It can only ASK; your code decides and executes.
# (Lesson 4.1 is about writing these well. Here we care about the traffic.)
TOOLS = [
    {
        "name": "lookup_order",
        "description": "Look up one order by its id. Returns the item, status and total. Call this "
                       "before saying anything about an order.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "For example SO-1004."}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "quote_refund",
        "description": "Work out the refund a DELIVERED order qualifies for under shop policy. It only "
                       "quotes an amount; it pays nothing. Call it when the customer asks what they can get back.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "For example SO-1004."},
                "reason": {"type": "string", "enum": ["damaged", "wrong_item", "changed_mind"]},
            },
            "required": ["order_id", "reason"],
            "additionalProperties": False,
        },
    },
]


# --- THE CODE BEHIND THE TOOLS ----------------------------------------------
# Two ordinary Python functions. When something is wrong they raise an ordinary
# exception; run_tool() further down turns that into a result the model can read.
def lookup_order(order_id: str) -> dict:
    key = order_id.strip().upper()
    order = ORDERS.get(key)
    if order is None:
        # An error message the model can ACT on: it says what is wrong and what to
        # try. difflib (standard library) finds the most similar id on file.
        close = difflib.get_close_matches(key, list(ORDERS), n=1, cutoff=0.7)
        hint = f" Closest id on file: {close[0]}." if close else ""
        raise LookupError(f"No order with id {order_id}.{hint}")
    return order


def quote_refund(order_id: str, reason: str) -> dict:
    order = lookup_order(order_id)
    if order["status"] != "delivered":
        raise ValueError(f"{order['order_id']} is '{order['status']}': a refund is quoted only after delivery.")
    # Shop policy: damage or a wrong item is always refunded; a change of mind only within 30 days.
    in_window = reason != "changed_mind" or order["days_since_delivery"] <= 30
    return {"order_id": order["order_id"], "refund": order["total"] if in_window else 0.0,
            "currency": order["currency"], "rule": "full refund" if in_window else "outside the 30-day window"}


HANDLERS = {"lookup_order": lookup_order, "quote_refund": quote_refund}     # tool name -> the function to run
TOOL_BY_NAME = {tool["name"]: tool for tool in TOOLS}                       # tool name -> its definition
PYTHON_TYPES = {"string": str, "integer": int}                              # JSON Schema type -> Python type


def first_problem(schema: dict, value) -> str | None:
    """Check a value against a FLAT object schema in plain code. Returns the first
    problem as text, or None when there is none. It covers only the keywords this
    lesson's schemas use; a real project would use a schema validation library."""
    if not isinstance(value, dict):
        return "it is not a JSON object"
    for key in schema.get("required", []):
        if key not in value:
            return f"required field '{key}' is missing"
    for key, item in value.items():
        rules = schema["properties"].get(key)
        if rules is None:
            return f"unexpected field '{key}'"
        # In Python, True and False count as integers, so they are ruled out by hand.
        if isinstance(item, bool) or not isinstance(item, PYTHON_TYPES[rules["type"]]):
            return f"'{key}' must be of type {rules['type']}"
        if "enum" in rules and item not in rules["enum"]:
            return f"'{key}' must be one of {rules['enum']}"
        if "minimum" in rules and item < rules["minimum"]:
            return f"'{key}' is below the minimum {rules['minimum']}"
        if "maximum" in rules and item > rules["maximum"]:
            return f"'{key}' is above the maximum {rules['maximum']}"
        if "maxLength" in rules and len(item) > rules["maxLength"]:
            return f"'{key}' is longer than {rules['maxLength']} characters"
    return None


def run_tool(name: str, tool_input: dict) -> tuple[str, bool]:
    """Run one tool call. Returns (text for the model, is_error). NEVER raises.

    A tool failure is information for the model, not an exception for the loop.
    If this function raised, the whole conversation would die on a typo in an
    order id. Returned as an error result, the model reads it and can retry
    with a corrected argument, try another tool, or tell the customer."""
    tool = TOOL_BY_NAME.get(name)
    if tool is None:                       # a model can invent a tool name
        return f"Unknown tool '{name}'. Available: {', '.join(HANDLERS)}.", True
    problem = first_problem(tool["input_schema"], tool_input)
    if problem:                            # ... or an argument: validate before running
        return f"Invalid input for {name}: {problem}.", True
    try:
        return json.dumps(HANDLERS[name](**tool_input)), False
    except Exception as error:             # noqa: BLE001 - every failure becomes a result
        return str(error), True


def blocks_of(message: dict | None) -> list:
    """The content blocks of a message. Content written as a plain string has none."""
    if message is None or not isinstance(message["content"], list):
        return []
    return message["content"]


def all_blocks(messages: list, role: str) -> list:
    """Every content block of every message with this role, in order."""
    found = []
    for message in messages:
        if message["role"] == role:
            found.extend(blocks_of(message))
    return found


def without_thinking(messages: list) -> list:
    """A copy of the history with the thinking blocks left out. Text and tool calls stay."""
    cleaned = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = [b for b in content if b["type"] not in ("thinking", "redacted_thinking")]
        cleaned.append({"role": message["role"], "content": content})
    return cleaned


# --- A SIMULATOR for thinking-block signatures ------------------------------
# On Claude a thinking block looks like
#     {"type": "thinking", "thinking": "<summary, may be empty>", "signature": "<opaque>"}
# The signature is made by the API with a key you never see. It records the
# block's content and the model that produced it. On the newest models it also
# records the conversation that led to the block: the system prompt, the set of
# tools and every earlier message ("preserved thinking", step 4). You cannot
# compute or repair a signature. This stand-in imitates the idea with an HMAC (a
# keyed checksum) so the lesson can show the two ways a block stops being valid.
# It is a teaching model, not the real algorithm. One thing it leaves out: real
# blocks are also chained to the previous thinking block, so removing one from
# the MIDDLE of a conversation spoils the later ones.
_SIM_KEY = b"held by the API, never by your code"


def _mac(text: str) -> str:
    return hmac.new(_SIM_KEY, text.encode("utf-8"), hashlib.sha256).hexdigest()[:10]


def sign_thinking(text: str, system: str, tools: list, earlier: list) -> str:
    # Tools are sorted by name: the real check compares them as a set, so sending
    # the same tools in a different order changes nothing. Earlier thinking blocks
    # are not part of the recorded conversation, hence without_thinking().
    prefix = json.dumps([system, sorted(tools, key=lambda t: t["name"]), without_thinking(earlier)], sort_keys=True)
    return f"sim.{_mac(text)}.{_mac(prefix)}"


def check_thinking(system: str, tools: list, messages: list) -> list[str]:
    """SIMULATED: which thinking blocks would no longer be accepted, and why."""
    problems = []
    for index, message in enumerate(messages):
        for block in blocks_of(message):
            if block["type"] != "thinking":
                continue
            good = sign_thinking(block["thinking"], system, tools, messages[:index]).split(".")
            seen = block.get("signature", "").split(".")
            if len(seen) != 3 or seen[1] != good[1]:
                problems.append(f"messages[{index}]: the thinking block itself was modified")
            elif seen[2] != good[2]:
                problems.append(f"messages[{index}]: thinking block is bound to a different conversation "
                                "(something before it changed)")
    return problems


def check_pairing(messages: list) -> list[str]:
    """A local re-statement of the documented tool_use / tool_result rules, for a
    history that is about to be sent. The wording of the problems is this
    lesson's own. The API's real message for rules 1 and 2 reads along the lines of
    "tool_use ids were found without tool_result blocks immediately after"."""
    problems = []
    for index, message in enumerate(messages):
        before = messages[index - 1] if index > 0 else None
        after = messages[index + 1] if index + 1 < len(messages) else None
        if message["role"] == "assistant":
            # Rule 1: every tool_use is answered in the very NEXT message (a user message).
            answered = []
            if after is not None and after["role"] == "user":
                answered = [b["tool_use_id"] for b in blocks_of(after) if b["type"] == "tool_result"]
            for block in blocks_of(message):
                if block["type"] == "tool_use" and block["id"] not in answered:
                    problems.append(f"messages[{index}]: tool_use {block['id']} has no tool_result in the next message")
        else:
            asked = []
            if before is not None and before["role"] == "assistant":
                asked = [b["id"] for b in blocks_of(before) if b["type"] == "tool_use"]
            other_block_seen = False
            order_reported = False
            for block in blocks_of(message):
                if block["type"] != "tool_result":
                    other_block_seen = True
                    continue
                # Rule 2: every tool_result points at a tool_use in the message just BEFORE it.
                if block["tool_use_id"] not in asked:
                    problems.append(f"messages[{index}]: tool_result {block['tool_use_id']} answers no tool_use "
                                    "in the message before it")
                # Rule 3: in a user message the tool_result blocks come first; text goes after them.
                if other_block_seen and not order_reported:
                    problems.append(f"messages[{index}]: another block comes before the tool_result blocks; "
                                    "the results must come first")
                    order_reported = True
    return problems


# Six realistic bugs, each applied to a copy of the correct, scripted history
# in step 3. That history `m` has six messages:
#   m[0] user       the customer's message (a plain string)
#   m[1] assistant  thinking, text, two tool_use blocks
#   m[2] user       the two tool_result blocks that answer them
#   m[3] assistant  thinking, two tool_use blocks
#   m[4] user       two tool_result blocks
#   m[5] assistant  thinking, the final text
# Each function is one line on purpose: that line IS the bug.
def drop_a_result(m):       del m[2]["content"][1]
def regenerate_an_id(m):    m[2]["content"][0]["tool_use_id"] = "toolu_made_by_my_code"
def text_before_results(m): m[2]["content"].insert(0, {"type": "text", "text": "Here are the results:"})
def save_only_the_text(m):  m[1]["content"] = "".join(b.get("text", "") for b in m[1]["content"])
def trim_an_old_result(m):  m[2]["content"][0]["content"] = "(trimmed to save tokens)"
def tidy_a_thinking_block(m): m[5]["content"][0]["thinking"] += " (shortened)"


BREAKS = [
    ("Only one of the two results was sent (the other was lost, or kept for 'the next request')", drop_a_result,
     "Answer EVERY tool_use of a reply in the next user message, a failed call with an error result."),
    ("A result was sent with a new id instead of the one issued", regenerate_an_id,
     "Copy tool_use.id into tool_use_id. Never invent or reuse ids."),
    ("A sentence of text was put in front of the tool results", text_before_results,
     "tool_result blocks go first in the user message. Text, if any, goes after them."),
    ("Only the assistant's text was saved to history", save_only_the_text,
     "Append the whole content list (reply.as_message()), never just reply.text."),
    ("An old tool result was trimmed to save tokens", trim_an_old_result,
     "Keep history append-only; to shrink it use the API's own context editing or compaction (lesson 3.3)."),
    ("A thinking block was edited", tidy_a_thinking_block,
     "Send thinking blocks back byte for byte, including empty ones."),
]


def scripted_turns() -> Script:
    """The offline back end's replies for the loop: three turns. Each entry is a
    function of the request so the (simulated) signature covers the real prefix."""
    def thinking(request, text):
        return {"type": "thinking", "thinking": text,
                "signature": sign_thinking(text, request["system"], request["tools"], request["messages"])}

    return Script([
        lambda r: [thinking(r, "Two orders are mentioned. The lookups do not depend on each other, "
                               "so I can ask for both at once."),
                   "I will check both orders.",
                   tool_call("lookup_order", order_id="SO-1004"), tool_call("lookup_order", order_id="SO-1099")],
        lambda r: [thinking(r, "SO-1099 does not exist; SO-1009 is the closest id. I will look that up "
                               "and quote a refund for damage."),
                   tool_call("lookup_order", order_id="SO-1009"),
                   tool_call("quote_refund", order_id="SO-1009", reason="damaged")],
        lambda r: [thinking(r, "I have both facts. I must say that I assumed SO-1009."),
                   "Your order SO-1004 (gravel tyres) has shipped and is on its way. I could not find SO-1099; "
                   "the closest order on file is SO-1009, your flat pedals. If that is the one, a damaged item "
                   "qualifies for a full refund of 48.00 EUR. Please confirm the order number."],
    ])


def run_tool_loop(task: str, script: Script, provider: str | None = None, trace: bool = True):
    """THE MANUAL TOOL LOOP. Returns (history, why it stopped).

    The official SDK ships a "tool runner" (in beta) that runs this loop for you,
    and the API reference recommends it as the default for a product; it still
    lets you approve, log or change each call. Write the loop by hand only when
    you need control the runner does not give. It is written out here so that
    every rule is visible; lesson 5.2 grows it into a full harness."""
    on_claude = (provider or current_provider()) == "claude"
    messages = [{"role": "user", "content": task}]
    # A hard cap on turns. After an error result a model may simply call the same
    # tool again, so a loop without a limit can spin for as long as you pay for it.
    for turn in range(1, 6):
        reply = chat(
            messages, system=SYSTEM, tools=TOOLS, offline=script, provider=provider,
            # Reasoning is OUTPUT: thinking tokens are billed as output tokens and
            # count against max_tokens. A limit sized for a short answer can be
            # used up by the thinking before any text or tool call appears. So
            # Claude gets room to think; a local model gets a small limit, which
            # keeps a rambling reply short.
            max_tokens=2000 if on_claude else 500,
            # True asks Claude for adaptive thinking with a readable summary of
            # its reasoning (step 4 shows the exact request fields). Only
            # requested on Claude: a local reasoning model would just get slower.
            thinking=on_claude,
        )
        if trace:
            show.reply(reply, label=f"turn {turn}")

        # Append the WHOLE assistant content: thinking, text and tool_use blocks.
        # Saving only reply.text loses the tool calls, and the results you send
        # next would then answer calls that are no longer in the history.
        messages.append(reply.as_message())

        if reply.stop_reason == "pause_turn":
            # Only happens with tools Anthropic runs for you on its servers (such
            # as web search): the server paused a long turn. Send the history back AS IS (no "please continue" message).
            continue
        if reply.stop_reason != "tool_use":
            # end_turn: finished. max_tokens or refusal: also stop, and do NOT run
            # a tool_use block from a cut-off reply (step 6 shows why). If the
            # cut-off reply held a tool_use block, this history now ends in an
            # unanswered call: retry the turn, do not build on it.
            return messages, reply.stop_reason

        # One reply may hold SEVERAL tool_use blocks (parallel tool use). Run them
        # all, then send all the results together in ONE user message, each
        # carrying the id of the call it answers. The API does not prescribe the
        # order in which you RUN the calls; each result is matched by its id.
        results = []
        for call in reply.tool_uses:
            content, is_error = run_tool(call["name"], call["input"])
            result = {"type": "tool_result", "tool_use_id": call["id"], "content": content}
            if is_error:
                result["is_error"] = True      # tells the model "this failed", so it can react
            results.append(result)
            if trace:
                show.block(result)
        messages.append({"role": "user", "content": results})
    return messages, "max_turns"


def safe_parse(reply) -> tuple[dict | None, str | None]:
    """(record, problem) from a reply that should be JSON. stop_reason comes FIRST:
    it tells you whether the text is even supposed to be complete."""
    if reply.stop_reason == "max_tokens":
        return None, "cut off at max_tokens: raise the limit and ask again"
    if reply.stop_reason == "refusal":
        return None, "the request was declined: there is no record to parse"
    try:
        # reply.text joins the TEXT blocks. Do not read content[0] instead: a reply
        # can also hold a thinking block, and that is not where the JSON is.
        return json.loads(reply.text), None
    except ValueError as error:
        return None, f"not valid JSON ({error})"


def split_schema(schema: dict) -> tuple[dict, list[str]]:
    """Separate what the API's grammar can enforce from what your code must check.
    It looks only at the top-level properties: enough for this lesson's flat schema."""
    sendable, for_code = copy.deepcopy(schema), []
    for name, rules in sendable["properties"].items():
        for keyword in ("minimum", "maximum", "multipleOf", "minLength", "maxLength"):
            if keyword in rules:
                for_code.append(f"{name}.{keyword} = {rules.pop(keyword)}")
    return sendable, for_code


def tool_choice_for(model: str, tool_name: str) -> tuple[dict, str]:
    """The tool_choice to send when the model MUST call `tool_name`, and what then
    makes sure the call happens. The model lists are a dated snapshot kept in
    data/02_model_capabilities.json, not something to hard-code in a product."""
    if model in CAPABILITIES["accepts_forced_tool_choice_examples"]:
        return {"type": "tool", "name": tool_name}, "the API forces the call"
    # "auto" is the default and no model rejects it, so it is also the safe
    # choice for a model this file has never heard of.
    choice = {"type": "auto", "disable_parallel_tool_use": True}
    if model in CAPABILITIES["rejects_forced_tool_choice"]:
        return choice, "prompt + strict tool + check (forcing is a 400)"
    return choice, "prompt + strict tool + check (unknown id)"


def main() -> None:
    show.title("Lesson 2.2: The tool loop, thinking blocks and output you can parse")
    provider = current_provider()

    # ------------------------------------------------------------------ 1 --
    show.step("1. A tool is a name, a description and an input schema")
    show.data(TOOLS[1], "One of the two tool definitions sent with every request")

    # ------------------------------------------------------------------ 2 --
    show.step("2. The manual loop: the model asks, your code runs, the model reads")
    task = ("Customer message: 'Hi, two things. Is my order SO-1004 on its way? And the pedals "
            "from order SO-1099 arrived cracked - what refund can I get?'")
    show.value("task", task)
    show.note("SO-1099 does not exist (the pedals are SO-1009). Watch what the failed lookup turns into.")
    # Cost gate: on Claude this loop can take up to 5 turns, each with thinking
    # and room for 2000 output tokens, and every turn resends the growing
    # history. At list prices that is up to about 0.30 USD, so ask first. On "no"
    # (or when nobody is at the keyboard) the scripted turns play instead.
    loop_provider = provider
    if provider == "claude" and not show.confirm(
            "Step 2 sends the tool loop to Claude: up to 5 requests with thinking, up to 2000 output "
            "tokens each, roughly 0.30 USD at list prices at most - send it?"):
        loop_provider = "offline"
        show.note("Not sent: the scripted turns play instead (the same ones --offline uses).")
    history, stopped = run_tool_loop(task, scripted_turns(), provider=loop_provider)
    said = all_blocks(history, "assistant")
    calls = [b for b in said if b["type"] == "tool_use"]
    errors = [b for b in all_blocks(history, "user") if b.get("is_error")]
    live_thinking = [b for b in said if b["type"] == "thinking"]
    show.value("stopped because", stopped)
    show.value("tool calls / errors", f"{len(calls)} / {len(errors)}")
    show.value("thinking blocks", len(live_thinking))
    # The rules of step 3, applied to the history this run really produced.
    show.value("history check", check_pairing(history) or "every tool_use has its tool_result")
    show.say("""
        Read the trace: each [tool_result] line carries the id of the [tool_use] it answers,
        and a failed lookup goes back as an ERROR result instead of stopping the loop.
    """)
    if loop_provider == "offline":
        show.note("Scripted run: turn 1 asks for two tools in ONE reply (parallel tool use) and both "
                  "results go back together. The thinking blocks carry a simulated signature.")
    elif provider == "ollama":
        show.note("Local model: it may call one tool per turn, skip the tools, or stop after promising to "
                  "check something. The loop copes with all of these. Its replies have no signed thinking blocks.")
        if not calls:
            show.note("This time it answered without calling a tool. Run again, or compare with --offline.")
        elif not errors:
            show.note("No tool failed this time (it never asked for SO-1099), so there is no ERROR result "
                      "to see. Run again, or compare with --offline.")
    elif live_thinking:
        show.note("Claude: the thinking blocks above came with a real signature, and reply.as_message() "
                  "sent them back untouched on the next turn.")
    else:
        show.note("Claude did not think aloud on this task (with adaptive thinking that is its decision). "
                  "When thinking blocks do come, reply.as_message() sends them back untouched.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. The history is a contract: six ways to break it")
    # These checks need a known conversation, so they always use the scripted
    # one, whatever back end ran step 2. provider="offline" forces that.
    recorded, _ = run_tool_loop(task, scripted_turns(), provider="offline", trace=False)
    show.say("""
        SIMULATOR: the scripted 6-message conversation, damaged one way at a time, then
        checked by local code that restates the documented rules. The API enforces rules
        like these when the request arrives, before the model sees anything: a broken
        history is an invalid request, not a model mistake, and retrying it unchanged
        fails the same way.
    """)
    show.value("intact history", check_pairing(recorded) + check_thinking(SYSTEM, TOOLS, recorded) or "no problems")
    for number, (what, sabotage, fix) in enumerate(BREAKS, 1):
        broken = copy.deepcopy(recorded)
        sabotage(broken)
        # Structure first; thinking blocks are only worth checking in a well-formed history.
        problems = check_pairing(broken) or check_thinking(SYSTEM, TOOLS, broken)
        print(f"\n  [{number}] {what}")
        for problem in problems:
            show.note(problem)
        show.note(f"FIX: {fix}")
    print()
    show.note("About [5]: the edit was in messages[2]. The thinking block in messages[1] came BEFORE it "
              "and stays valid; every thinking block AFTER it is spoiled, in messages[3] and messages[5]. "
              "Whether the real API then rejects the request depends on the model and account (step 4).")
    # About [1]: the same rule catches the "one result per request" habit. All the
    # results of one assistant reply belong in ONE user message, and no other
    # message may sit between the reply and that message.

    # ------------------------------------------------------------------ 4 --
    show.step("4. Thinking and effort: what you request, what you must send back")
    # thinking={"type": "adaptive"}: Claude decides when and how much to reason.
    # The newest models think by default and reject the older fixed budget
    # ("budget_tokens") with a 400. "display": "summarized" returns a readable
    # summary; without it (on most current models the default is "omitted")
    # the block's text is empty but the signature still carries the reasoning,
    # so an EMPTY thinking block must be sent back too.
    # output_config.effort (low | medium | high | xhigh | max) is the depth dial.
    # Its default differs by model, so set it when it matters (lesson 1.3).
    request = claude_request(history, system=SYSTEM, tools=TOOLS, max_tokens=2000, thinking=True, effort="high")
    show.data({key: request[key] for key in ("model", "max_tokens", "thinking", "output_config")},
              "Claude request fields for thinking and effort (shown, not sent)")
    show.data(recorded[1]["content"][0], "A thinking block as it sits in the history (scripted; the signature is simulated)")
    if loop_provider == "claude" and live_thinking:
        show.value("a live block's fields", sorted(live_thinking[0]))

    # PRESERVED THINKING. On the newest models a thinking block is bound to the
    # conversation that produced it: the system prompt, the tools and all earlier
    # messages. Appending new messages is safe. Changing anything already sent
    # (including the system prompt or a tool definition) is not.
    appended = recorded + [{"role": "user", "content": "Thanks. And order SO-1002?"}]
    dated_system = SYSTEM + " Today is Friday."          # a prompt re-rendered on every request
    reworded = copy.deepcopy(TOOLS)
    reworded[0]["description"] += " Fast."
    changes = [
        ["a new user message appended", check_thinking(SYSTEM, TOOLS, appended)],
        ["the same tools in another order", check_thinking(SYSTEM, list(reversed(TOOLS)), recorded)],
        ["system prompt rebuilt with today's date", check_thinking(dated_system, TOOLS, recorded)],
        ["one tool description reworded", check_thinking(SYSTEM, reworded, recorded)],
    ]
    show.table([[what, f"{len(problems)} of 3"] for what, problems in changes],
               ["change between two requests", "thinking blocks spoiled (simulated)"])
    # A block is also bound to the MODEL that wrote it. Each model reads its own
    # blocks and those of a documented set of other models. If a conversation
    # moves to a model that cannot read a block, the API leaves that block out of
    # that call: the request succeeds, but that turn runs without the reasoning.
    # So do not strip blocks yourself when you switch models; keep sending them.
    #
    # Recovery when the API reports an invalid signature "bound to a different
    # conversation": remove the thinking block the error names and EVERY thinking
    # block after it (text and tool calls stay), and retry ONCE. Store that you
    # did, so later requests send the same stripped history instead of the
    # refused blocks. Here the error would name messages[1], the first block,
    # so all three go. The reasoning is lost: a repair, not a routine.
    stripped = without_thinking(recorded)
    left = check_pairing(stripped) + check_thinking(dated_system, TOOLS, stripped)
    show.value("recovery: strip them", left or "the dated request is valid again; the reasoning is gone")
    # The other documented recovery: retry with the beta below (a "beta" is an
    # opt-in API feature you switch on by name in the request), which asks the
    # API to drop such blocks itself, and keep sending it on every later request
    # of that conversation. It keeps requests succeeding, but Claude may spend
    # extra output tokens re-creating the lost reasoning, and it does not fix the
    # code that edits history.
    drop = claude_request(history, max_tokens=2000, extra={"claude": {
        "thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
        "betas": ["thinking-binding-controls-2026-08-01"]}})
    show.data({key: drop[key] for key in ("thinking", "betas")}, "The drop-instead-of-fail request fields (shown, not sent)")
    show.note("Whether a spoiled block is rejected depends on the model and on the account: see the "
              "current docs. Append-only code is correct everywhere, so write that.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Asking for JSON versus guaranteeing JSON")
    ticket = "The pedals from order SO-1009 arrived cracked. I race on Saturday, please sort this out fast."
    ask = f"Triage this customer message for the order desk.\n<message>{ticket}</message>"
    good = {"category": "refund", "urgency": "high", "order_id": "SO-1009", "items_affected": 1,
            "summary": "Pedals from SO-1009 arrived cracked; customer needs a fix before Saturday."}
    rows = []            # one row per way, for the summary table in step 7

    def judge(way: str, record, problem) -> None:
        """Parsing is half the job: a record that parsed is checked against the FULL schema."""
        problem = problem or first_problem(TRIAGE_SCHEMA, record)
        rows.append([way, "yes" if record is not None else "no", problem or "none"])
        show.note(f"Can code use it? {'NO: ' + problem if problem else 'yes, it parsed and passed every check'}")

    # WAY 1 - prompt only. The instruction is a REQUEST. Models usually comply,
    # and sometimes add a sentence, a markdown fence or an extra key. Fine for a
    # person reading; fatal for json.loads in a pipeline.
    reply = chat([{"role": "user", "content": ask + "\nReply with only a JSON object with the keys "
                   "category, urgency, order_id, items_affected, summary."}],
                 max_tokens=300,
                 offline="Here is the triage record:\n```json\n"
                         + json.dumps({**good, "confidence": "high"}, indent=1) + "\n```")
    show.reply(reply, label="way 1, prompt only")
    record, problem = safe_parse(reply)
    judge("1 prompt only", record, problem)
    if record is None and reply.stop_reason == "end_turn":
        # The usual patch: cut out what lies between the first "{" and the last "}".
        # It removes the wrapper, but nothing made the model keep to your keys and
        # values. (Lesson 3.6 builds a careful parser for replies like this.)
        start, end = reply.text.find("{"), reply.text.rfind("}")
        try:
            inner = json.loads(reply.text[start:end + 1])
            show.note("With the wrapper cut away: " + (first_problem(TRIAGE_SCHEMA, inner)
                      or "it passes this time. Nothing guarantees the next reply does."))
        except ValueError:
            show.note("Cutting from the first { to the last } does not give valid JSON either.")

    # WAY 2 - a JSON output format. The schema travels with the request and the
    # API applies CONSTRAINED DECODING: while generating, the model can only pick
    # tokens that keep the output valid against the schema. On Claude the field is
    # output_config.format; every object in the schema needs additionalProperties
    # false. The grammar cannot express every keyword: numeric limits (minimum,
    # maximum, multipleOf), string lengths (minLength, maxLength) and recursive
    # schemas are not supported. So send the shape, and check the limits in code.
    # (Locally, Ollama's `format` option takes a JSON Schema and enforces it on
    # the reply in the same spirit. Its documentation does not list which
    # keywords it honours, so the code check below matters there too.)
    # An older trick, "prefill", ended the request with an assistant message
    # holding "{" so the model would continue from there. The newest Claude models
    # reject a prefill with a 400; the output format is its replacement.
    sendable, for_code = split_schema(TRIAGE_SCHEMA)
    show.value("left for your code", for_code)
    shape = claude_request([{"role": "user", "content": ask}], output_schema=sendable)["output_config"]
    shape["format"]["schema"] = "(data/02_triage_schema.json without those keywords)"   # shortened for display only
    show.data(shape, "Claude request field for a JSON output format (shown, not sent)")
    reply = chat([{"role": "user", "content": ask}], output_schema=sendable, max_tokens=300, offline=json.dumps(good))
    show.reply(reply, label="way 2, JSON output format")
    record, problem = safe_parse(reply)
    judge("2 JSON output format", record, problem)
    if record is not None and first_problem(TRIAGE_SCHEMA, record):
        show.note("The shape held, but a limit the grammar does not enforce was broken. That is "
                  "exactly the check this lesson leaves to your code.")
    # With the official SDK and a pydantic model, client.messages.parse(...,
    # output_format=Model) sends the schema and returns response.parsed_output
    # already validated; the SDK takes the unsupported keywords out of what it
    # sends and checks them itself. A JSON output format cannot be combined with
    # citations (lesson 3.7): that is a 400. A new schema is slower on its first
    # request while it is compiled; after that it is cached for 24 hours.

    # ------------------------------------------------------------------ 6 --
    show.step("6. Check stop_reason before you parse")
    # Even a guarantee has two exits: a reply cut off at max_tokens, and a refusal.
    # Neither is promised to match the schema.
    show.note("Recorded replies (illustrative), played by the offline back end on every provider.")
    cut = chat([{"role": "user", "content": ask}], provider="offline",
               offline={"text": '{"category": "refund", "urgency": "high", "order_id": "SO-10', "stop_reason": "max_tokens"})
    declined = chat([{"role": "user", "content": ask}], provider="offline", offline={"stop_reason": "refusal"})
    show.value("cut-off reply", safe_parse(cut)[1])
    show.value("declined reply", safe_parse(declined)[1])
    # Worse: a TOOL CALL cut off at max_tokens. Its input can come back as a
    # valid-looking but partial object (the API reference describes this for
    # streamed tool input). Nothing fails to parse, and if the missing field were
    # optional nothing would fail validation either. Only stop_reason says "do
    # not run this". The same goes for a refusal: never run that turn's tools.
    half = chat([{"role": "user", "content": ask}], provider="offline",
                offline={"tool": "quote_refund", "input": {"order_id": "SO-1009"}, "stop_reason": "max_tokens"})
    show.value("cut-off tool call", f"input={half.tool_uses[0]['input']}  stop_reason={half.stop_reason}  -> not run")

    # ------------------------------------------------------------------ 7 --
    show.step("7. When the model must ACT: a strict tool, and why you cannot force it")
    # WAY 3 - a strict tool. "strict": True puts the tool's input under the same
    # constrained decoding as way 2: the arguments always match input_schema.
    # Use a strict tool when the model is choosing an ACTION (which tool, with
    # what); use a JSON output format when the reply itself IS the data. One
    # request may carry both: strict tools and an output format.
    record_tool = {"name": "record_triage", "description": "File the triage record for a customer message. "
                   "Call this exactly once for every message you are asked to triage.",
                   "strict": True, "input_schema": sendable}
    # tool_choice says whether the model may, must or must not call a tool:
    #   {"type": "auto"}  the model decides (the default)     {"type": "none"}  no tools
    #   {"type": "any"} / {"type": "tool", "name": ...}       FORCE a call
    # auto, any and tool may add "disable_parallel_tool_use": True. With auto it
    # means AT MOST one call per reply; with any or tool, exactly one.
    # The newest models REJECT the two forcing values with a 400. It is a
    # restriction of those models, not a fault in your request syntax. The
    # replacement: auto + an instruction in the prompt + strict, then CHECK that a
    # call came back, because auto guarantees nothing. That check is the loop below.
    table = []
    for model in ("claude-opus-5-5", "claude-sonnet-5", "an-id-not-in-the-file"):
        choice, ensured_by = tool_choice_for(model, "record_triage")
        sent = claude_request([{"role": "user", "content": ask}], model=model, tools=[record_tool],
                              extra={"claude": {"tool_choice": choice}})
        table.append([model, json.dumps(sent["tool_choice"]), ensured_by])
    show.table(table, ["model", "tool_choice to send", "what ensures the call"])
    show.note(f"Model lists copied {CAPABILITIES['copied_on']} from the API reference; they change with releases.")

    messages = [{"role": "user", "content": ask + "\nUse the record_triage tool."}]
    script = Script(["This is a refund request with high urgency.",       # offline attempt 1: no call
                     tool_call("record_triage", **good)])                 # offline attempt 2: the call
    # auto with at most one call per reply: also accepted by the models that
    # reject forcing. The lab passes it to Claude only; other back ends ignore it.
    auto_one_call = {"claude": {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}}
    for attempt in (1, 2):
        reply = chat(messages, tools=[record_tool], max_tokens=300, extra=auto_one_call, offline=script)
        show.reply(reply, label=f"way 3, strict tool, attempt {attempt}")
        if reply.tool_uses or attempt == 2:
            break
        show.note("No tool call came back (auto does not guarantee one). Re-prompting once.")
        messages += [reply.as_message(), {"role": "user", "content": "Call the record_triage tool now."}]
    if reply.stop_reason == "tool_use" and reply.tool_uses[0]["name"] == "record_triage":
        judge("3 strict tool", reply.tool_uses[0]["input"], None)
    else:
        judge("3 strict tool", None, f"no usable tool call (stop_reason={reply.stop_reason})")
    show.table(rows, ["way", "parsed", "problem found by code"])
    if provider == "ollama":
        show.note("The lab leaves `strict` out of what it sends to a local model, so nothing guaranteed these "
                  "arguments. The guarantee exists on Claude; the check in code is worth keeping everywhere.")

    forced = {"claude": {"tool_choice": {"type": "tool", "name": "record_triage"}}}
    if provider == "claude":
        import anthropic                    # installed, or the calls above would have stopped
        try:
            reply = chat([{"role": "user", "content": ask}], tools=[record_tool], max_tokens=300, extra=forced,
                         offline=tool_call("record_triage", **good))
            show.note(f"This model accepted the forced call (stop_reason={reply.stop_reason}).")
        except anthropic.BadRequestError as error:
            show.note(f"Forced tool_choice, sent live, was rejected: {error}")
    else:
        show.data(claude_request([{"role": "user", "content": ask}], tools=[record_tool], extra=forced)["tool_choice"],
                  "A forced tool_choice (shown, not sent)")
        show.note('Documented answer from the newest models, HTTP 400 invalid_request_error: tool_choice: type "tool" '
                  'and "any" are not supported for this model.')
    show.note("A 400 means the REQUEST is wrong. Retrying it unchanged can never help (lesson 2.5).")

    show.takeaways([
        "History is a contract: tool calls, their results and thinking blocks go back exactly as "
        "issued. Append; never edit, trim or rebuild what was already sent.",
        "Every tool_use gets a tool_result with the same id, and all results of one reply go in "
        "one user message. A failed tool is an is_error result, not an exception.",
        "A prompt asks for JSON; a schema with constrained decoding guarantees the shape, within "
        "documented limits. Check numeric and length limits in code.",
        "Use a strict tool when the model chooses an action, a JSON output format when the reply "
        "itself is the data. Either way read stop_reason before parsing.",
        "The newest models reject a forced tool_choice: use auto, say so in the prompt, make the "
        "tool strict, and check that the call arrived.",
    ])

    # TRY THIS
    # --------
    # 1. In run_tool(), replace the last `return str(error), True` with `raise`
    #    and run --offline: one unknown order id now ends the whole conversation
    #    with a Python traceback.
    # 2. Add an entry to BREAKS whose function appends " Thanks!" to the first
    #    user message, m[0]["content"]. Predict which thinking blocks fail, then run.
    # 3. In step 5, send TRIAGE_SCHEMA instead of `sendable` on the local model
    #    and see whether the limits are honoured. Then keep the code check anyway.
    # 4. Lower max_tokens in way 2 to 20 and run on the local model (scripted
    #    offline replies ignore the limit). Read what safe_parse() reports.


if __name__ == "__main__":
    run_lesson(main)
