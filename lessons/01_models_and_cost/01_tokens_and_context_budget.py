"""
Lesson 1.1: Tokens and the context window - one budget for everything

WHAT YOU WILL LEARN
-------------------
* What a token is, and why a token count belongs to one model's tokenizer.
* Everything that uses tokens in a request (it is much more than the question).
* Why every turn of a conversation costs more than the one before it.
* The three different ways a request "runs out of room" and how to tell them apart.
* How to put a token-count gate in front of a call and trim history on purpose.

WHY IT MATTERS
--------------
Tokens are the unit of the bill and the unit of capacity. A support assistant can
pass every test and still fail in its second week for one reason: a customer with a
long history makes a tool return ten times more text than the test data did, the
conversation no longer fits, and the request is rejected. By default nothing warns
you and nothing is trimmed for you. If you can say where the tokens go, you can
predict the bill, predict the failure, and decide what to drop yourself.

HOW TO RUN
----------
    python run.py 1.1                    your local Ollama model reports real counts
    python run.py 1.1 --offline          counts are rough estimates; same every run
    python run.py 1.1 --provider claude  Claude's token-counting endpoint is called

WORDS USED
----------
token           A piece of text as the model sees it: a short word, part of a longer
                word, a punctuation mark. Models read and write tokens, not letters.
tokenizer       The fixed rule that cuts text into tokens. It is not the same for
                every model (Claude Haiku 5.5 uses a newer one than Claude Haiku
                4.5), so the same text can have a different count on another model.
context window  The most tokens a model can take into account in ONE request:
                everything you send plus everything it writes back.
max_tokens      Your own cap on the length of one reply. Not the same as the window.
stop_reason     The field of a reply that says why the model stopped writing.
stateless       By default the API keeps nothing between requests. "Memory" is
                your code sending the earlier conversation again.
"""

# --- Standard opening of every lesson (explained in lesson 0.1) ---------------
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (chat, claude_client, claude_model, claude_request, current_provider,  # noqa: E402
                 estimate_tokens, pricing, run_lesson, show)

THREAD_FILE = Path(__file__).resolve().parent / "data" / "01_support_thread.json"

# --- Settings you are meant to change (see TRY THIS at the bottom) ------------
# Most current Claude models, including the default claude-opus-5-5, have a
# context window of 1,000,000 tokens (Claude Haiku 4.5 has 200,000): far too large
# to fill in a lesson. So the lesson replays a real-looking conversation against
# a PRETEND window of 3,000 tokens and applies the same rules the Claude API
# applies. The rules are real; only the size is shrunk. (A local runtime has its
# own limit as well, usually far smaller: Ollama picks a default context length
# from the machine's video memory, starting at about 4,000 tokens. What it does
# at that limit is its own behaviour, not Claude's, so step 5 is simulated.)
SIMULATED_WINDOW = 3_000
REAL_WINDOW = 1_000_000
MAX_TOKENS = 400          # the cap this application puts on every reply
HISTORY_RECORDS = 30      # how many past services the history tool returns
TOKENIZER_FACTOR = 1.0    # 1.3 imitates a tokenizer that counts the same text as ~30% more


# --------------------------------------------------------------------------- #
# Counting
# --------------------------------------------------------------------------- #

def tokens(thing) -> int:
    """A ROUGH token count for a piece of a request (text, or anything JSON).

    Only the model's own tokenizer gives the true number. This estimate (about
    four characters per token) is good enough to see where the tokens go, and it
    is clearly not good enough to bill or to sit close to a limit. Never borrow
    another vendor's tokenizer library for Claude: it counts with different rules
    and comes out too low. Step 7 shows the exact counter.

    TOKENIZER_FACTOR is here because tokenizers change between model generations.
    Claude Haiku 5.5, for example, uses a newer tokenizer than Claude Haiku 4.5:
    the same text comes out as roughly 30% more tokens (the exact figure depends
    on the content). The text did not change and the price list is per token, so
    a budget, a max_tokens value or a cost forecast measured on the old model is
    wrong on the new one. Count again with the new model's id.
    """
    if not thing:
        return 0
    text = thing if isinstance(thing, str) else json.dumps(thing)
    return round(estimate_tokens(text) * TOKENIZER_FACTOR)


def count_parts(system: str, tools: list, messages: list) -> dict:
    """Where the INPUT tokens of one request are, by kind of content.

    Every part below is sent, counted against the window and billed, on every
    request. Two more kinds do not appear in this conversation but count the same
    way: images and documents (lesson 2.4), and the model's thinking (lesson
    1.3). Thinking is output when it is written. On current models that keep
    earlier thinking blocks (Claude Opus 5.5 is one) it is input again when it
    is sent back on later turns; older models such as Claude Haiku 4.5 strip
    it from the history instead.

    A message's content is either plain text or a list of blocks. A `text`
    block is the model's words, a `tool_use` block is the model asking your
    code to run a tool, and a `tool_result` block is your code's answer."""
    parts = {"system prompt": tokens(system), "tool definitions": tokens(tools),
             "customer messages": 0, "assistant text": 0, "tool calls": 0, "tool results": 0}
    for message in messages:
        if isinstance(message["content"], str):          # plain customer text
            parts["customer messages"] += tokens(message["content"])
            continue
        for block in message["content"]:
            if block["type"] == "tool_result":
                parts["tool results"] += tokens(block["content"])
            elif block["type"] == "tool_use":
                parts["tool calls"] += tokens(block["name"]) + tokens(block["input"])
            else:
                parts["assistant text"] += tokens(block["text"])
    return parts


def input_tokens(system: str, tools: list, messages: list) -> int:
    """The estimated size of the whole prompt: all the parts added together."""
    return sum(count_parts(system, tools, messages).values())


def prompt_size(usage: dict) -> int:
    """The size of the prompt as a REAL reply reports it.

    With prompt caching (lesson 1.7) the input is split over three usage fields,
    and `input_tokens` alone is only the part that was not cached. Reading that
    one field and concluding "the prompt is small" is a classic mistake. The
    prompt's true size, and what it occupies in the window, is the sum. Caching
    changes the price of those tokens, never the room they take."""
    return ((usage.get("input_tokens") or 0)
            + (usage.get("cache_creation_input_tokens") or 0)
            + (usage.get("cache_read_input_tokens") or 0))


def claude_count(system: str, tools: list, messages: list):
    """Claude's exact input-token count for a request, or None if the call fails.

    `POST /v1/messages/count_tokens` takes what a real request takes (model,
    system, tools, messages) and returns one number, `input_tokens`. It
    generates nothing, so there is no output to pay for. Pass the id of the
    model you will really run: the count belongs to that model's tokenizer."""
    import anthropic      # only reached on the claude back end, where it is installed
    try:
        counted = claude_client().messages.count_tokens(
            model=claude_model(), system=system, tools=tools, messages=messages)
    except anthropic.APIError as error:
        show.note(f"count_tokens did not answer ({type(error).__name__}); only the estimate is shown.")
        return None
    return counted.input_tokens


def reported_input_tokens(system: str, tools: list, messages: list, estimate: int):
    """Ask the back end how many input tokens this exact request is."""
    if current_provider() == "claude":
        return claude_count(system, tools, messages)
    # A local model has no counting endpoint, but it reports the prompt's token
    # count with every reply. So we ask for a one-token reply and read the
    # count. Offline there is no tokenizer at all: the scripted reply simply
    # hands the estimate back.
    reply = chat(messages, system=system, tools=tools, max_tokens=1,
                 offline={"text": "-", "usage": {"input_tokens": estimate}})
    return prompt_size(reply.usage) or None      # None: the model reported no count


# --------------------------------------------------------------------------- #
# The conversation, and the rules at the edge of the window
# --------------------------------------------------------------------------- #

def build_steps(thread: dict, records: int) -> list:
    """Turn the data file into (label, new user message, model reply) triples,
    one per model request, in Messages API shape.

    A customer message is plain text. A tool result also travels in a "user"
    message, as a `tool_result` block that names the `tool_use` it answers.
    `records` cuts the long service history down, to compare the three rows a
    test file might hold with the thirty rows production returns."""
    steps, last_tool_id = [], None
    for number, item in enumerate(thread["requests"], 1):
        if "user" in item:
            user_message = {"role": "user", "content": item["user"]}
        else:
            result = dict(item["tool_result"])
            if "records" in result:
                result["records"] = result["records"][:records]
            user_message = {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": last_tool_id, "content": json.dumps(result)}]}
        if "reply_tool" in item:
            last_tool_id = f"toolu_demo_{number:02d}"
            block = {"type": "tool_use", "id": last_tool_id, **item["reply_tool"]}
        else:
            block = {"type": "text", "text": item["reply_text"]}
        steps.append((item["label"], user_message, {"role": "assistant", "content": [block]}))
    return steps


def window_outcome(input_size: int, reply_needs: int, max_tokens: int, window: int) -> tuple:
    """What happens to one request, as (outcome, output tokens produced).

    The window is ONE budget shared by input and output. On Claude 4.5 models
    and newer (every current model) the API does not refuse a request because
    input + max_tokens would not fit; it refuses when the INPUT ALONE is too
    big. That gives three different short endings, checked here in the order
    the API meets them:"""
    if input_size > window:
        # 1. Rejected before the model runs. No reply exists.
        return "http_400", 0
    room = window - input_size              # what is left of the window for the reply
    if reply_needs <= min(room, max_tokens):
        return "complete", reply_needs      # the reply fits in the room and under your cap
    if max_tokens <= room:
        # 2. Your own cap was reached first. The window still had room.
        return "max_tokens", max_tokens
    # 3. The reply ran into the end of the window before reaching your cap.
    return "model_context_window_exceeded", room


# For each ending: a short name for the tables, what the calling code receives,
# and what it should do next.
OUTCOMES = {
    "complete": ("ok", "HTTP 200 and a full reply", "use it"),
    "http_400": ("REJECTED", "HTTP 400 invalid_request_error and no reply at all",
                 "shrink the input, then send again"),
    "max_tokens": ("CUT AT CAP", 'HTTP 200, stop_reason "max_tokens", reply cut off',
                   "raise max_tokens, or ask for a shorter answer"),
    "model_context_window_exceeded": (
        "CUT AT WINDOW", 'HTTP 200, stop_reason "model_context_window_exceeded", reply cut off',
        "shrink the history, then ask again"),
    "held_by_gate": ("HELD BY GATE", "nothing was sent: our own gate held the request back "
                     "(its row shows the input it would have sent)",
                     "summarise, cap the tool's output, or start a new conversation"),
}

STUB = "[older tool result removed to save space; call the tool again if it is needed]"


def trim_oldest_tool_results(system: str, tools: list, history: list, budget: int) -> int:
    """Shrink `history` until the prompt fits `budget`. Returns how many results it cut.

    WHAT to drop is a product decision. This gate drops the bulkiest, least
    lasting content first: old tool results, oldest first. The model's own answers
    that were based on them stay, so the conversation keeps its thread. Two rules:

    * The newest message is never touched: it is what the model must read now.
    * The `tool_result` block stays and only its content is replaced. Deleting
      the block would leave a `tool_use` with no answer, and the API rejects a
      conversation in which a tool call has no matching result.

    The sizes here come from the rough `tokens()` estimate so that the lesson
    behaves the same on every back end. A real gate in front of Claude calls
    the exact counter instead (`claude_count()` above) and keeps a safety margin."""
    trimmed = 0
    for message in history[:-1]:
        if input_tokens(system, tools, history) <= budget:
            break
        if isinstance(message["content"], str):
            continue
        for block in message["content"]:
            if block["type"] == "tool_result" and block["content"] != STUB:
                block["content"] = STUB
                trimmed += 1
    return trimmed


def replay(thread: dict, window: int, gate: bool = False, records: int = HISTORY_RECORDS) -> list:
    """Replay the conversation request by request and return one row per request.

    This is a deterministic simulator: the replies come from the data file and
    the sizes from `tokens()`, so the result is the same on every back end."""
    system, tools = thread["system"], thread["tools"]
    budget = window - MAX_TOKENS      # the gate keeps room for the reply (step 6)
    history, rows = [], []
    for number, (label, user_message, assistant_message) in enumerate(build_steps(thread, records), 1):
        history.append(user_message)
        trimmed = trim_oldest_tool_results(system, tools, history, budget) if gate else 0
        sent = input_tokens(system, tools, history)
        reply_needs = input_tokens("", [], [assistant_message])
        if gate and sent > budget:
            outcome, produced = "held_by_gate", 0
        else:
            outcome, produced = window_outcome(sent, reply_needs, MAX_TOKENS, window)
        rows.append({"n": number, "label": label, "new": input_tokens("", [], [user_message]),
                     "input": sent, "output": produced, "outcome": outcome, "trimmed": trimmed,
                     "messages": list(history)})
        block = assistant_message["content"][0]
        if outcome in ("http_400", "held_by_gate"):
            break                     # no reply exists, so the conversation cannot go on
        if outcome != "complete":
            if block["type"] != "text":
                break                 # a cut-off tool call cannot be run
            # Keep only the part of the reply that was written before it was cut
            # off (back from tokens to characters with the same rough rule). The
            # half reply is what goes into the history and is sent next time.
            block["text"] = block["text"][: int(produced * 4 / TOKENIZER_FACTOR)]
        history.append(assistant_message)
    return rows


def print_window_table(rows: list, window: int) -> None:
    """One line per request: how full the window is, and how the request ended."""
    table = []
    for row in rows:
        used = row["input"] + row["output"]
        filled = min(10, round(10 * used / window))
        bar = "[" + "#" * filled + "." * (10 - filled) + f"] {100 * used / window:3.0f}%"
        ending = OUTCOMES[row["outcome"]][0] + (f", gate cut {row['trimmed']}" if row["trimmed"] else "")
        table.append([row["n"], row["label"], row["input"], row["output"], bar, ending])
    show.table(table, ["#", "new in this request", "input", "output", "window used", "ending"])
    for row in rows:
        if row["outcome"] != "complete":
            _, receives, to_do = OUTCOMES[row["outcome"]]
            show.note(f"Request {row['n']}: {receives}. Next: {to_do}.")


def main() -> None:
    show.title("Lesson 1.1: Tokens and the context window")
    thread = json.loads(THREAD_FILE.read_text(encoding="utf-8"))
    system, tools = thread["system"], thread["tools"]

    # ------------------------------------------------------------------ 1 --
    show.step("1. A token is the unit of price and of capacity")
    # Two things are measured in tokens and in nothing else:
    #   PRICE     you pay per input token and per output token;
    #   CAPACITY  the context window and max_tokens are both token limits.
    # Characters, words and pages are only approximations of either one.
    question = thread["requests"][0]["user"]
    characters = len(system) + len(question)
    estimate = tokens(system) + tokens(question)
    reply = chat([{"role": "user", "content": question}], system=system, max_tokens=80,
                 offline={"text": "Let me look up work order WO-1042 for you, Dana.",
                          "usage": {"input_tokens": estimate}})
    show.value("characters sent", characters)
    show.value("rough estimate", f"{estimate} tokens (characters / 4)")
    show.value("the back end reports", f"{prompt_size(reply.usage)} input tokens, "
                                       f"{reply.usage.get('output_tokens', 0)} output tokens")
    # Arithmetic, not a measurement: the newer-tokenizer effect described in tokens().
    show.value("a newer tokenizer", f"about {round(characters / 4 * 1.3)} tokens for the "
                                    f"same {characters} characters (imitated: x 1.3)")
    show.say("""
        One text, several counts. The estimate and the reported number differ unless you
        are offline, where no tokenizer exists and the "report" is the estimate again. A
        count is true for one tokenizer only, so it is out of date after a change of
        model. It also covers the whole request as the model receives it: a local model,
        for example, wraps each message in a few formatting tokens.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Everything in the request counts, not only the question")
    # The conversation in the data file: a customer of a bicycle workshop asks
    # about a repair. It takes 12 model requests: 8 customer messages and 4 tool
    # results. Here it is replayed with no size problem (a 1M window) so we can
    # look at the LAST request and ask where its tokens are.
    full_run = replay(thread, REAL_WINDOW)
    last = full_run[-1]
    parts = count_parts(system, tools, last["messages"])
    show.table([[name, size, f"{100 * size / last['input']:.0f}%"] for name, size in parts.items()],
               ["part of the last request", "tokens (est.)", "share of input"])
    show.say(f"""
        The customer typed {parts['customer messages']} of {last['input']:,} input tokens. The
        system prompt and the tool definitions are sent with every request. Tool results
        are the largest part, and their size is decided by your tools and your data, not
        by the customer and not by the model.
    """)
    show.note("Counted the same way but not in this conversation: images and documents in a "
              "message. Counted on top of the input: the reply, including Claude's thinking.")
    # Prompt caching (lesson 1.7) is where people misread the size of a prompt.
    # A reply to a cached request reports its input in THREE fields; prompt_size()
    # above adds them up. The numbers below are a recorded example of the shape.
    cached_usage = {"input_tokens": 58, "cache_creation_input_tokens": 152,
                    "cache_read_input_tokens": 4100, "output_tokens": 40}
    print()
    show.data(cached_usage, "usage of a reply with prompt caching on (recorded example: "
                            "illustrative, not a measurement)")
    show.note(f"This prompt is {prompt_size(cached_usage):,} tokens, not {cached_usage['input_tokens']}. "
              "A cached prefix is cheaper to send again; it still fills the window.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. The API is stateless: every request sends the past again")
    # Nothing is stored between requests. Request 12 contains requests 1 to 11.
    # So the input you pay for GROWS on every turn even when the customer writes
    # one short line. If each turn adds about the same amount, request n is about
    # n times that amount, and the input of a whole conversation adds up to
    # roughly the SQUARE of its number of turns: twice as long, four times the
    # input bill. (Prompt caching lowers the price of the repeated part; lesson 1.7.)
    #
    # "Stateless" is the default. A beta feature, message threads, can hold a
    # conversation on the server for a few minutes so that each request uploads
    # only the new messages. The documentation says threads do not change
    # pricing, and your code must still keep its own full copy of the
    # conversation. Check the current Message Threads page before relying on it.
    #
    # Three rows also show the back end's own count next to the estimate.
    table, billed = [], 0
    for row in full_run:
        billed += row["input"]
        reported = ""
        if row["n"] in (2, 4, 6):     # small requests, so they fit a small local model too
            reported = reported_input_tokens(system, tools, row["messages"], row["input"]) or "n/a"
        table.append([row["n"], row["label"], row["new"], row["input"], reported, row["output"], billed])
    show.table(table, ["#", "new in this request", "new", "input", "reported", "output", "billed so far"])
    reported_by = {"offline": "the estimate again, because offline has no tokenizer",
                   "ollama": "the local model's own count of the same request",
                   "claude": "the answer of Claude's token-counting endpoint"}[current_provider()]
    show.note(f'"input" is this lesson\'s estimate; "reported" is {reported_by}.')
    unique = last["input"] + last["output"]
    price = pricing.MODELS["claude-opus-5-5"]
    cost = pricing.cost_usd(price.model, input_tokens=billed)
    show.value("unique tokens", f"{unique:,} (every piece of the conversation counted once)")
    show.value("input tokens billed", f"{billed:,} ({billed / unique:.1f} times as many, estimated)")
    show.value("input cost", f"about ${cost:.4f} on {price.model} (${price.input:.2f} per million)")
    show.note("Row 7 is the service-history tool result. Every later request pays for it again. "
              f"The price is the {pricing.PRICE_SNAPSHOT} list price kept in lab/pricing.py.")
    # The square, as plain arithmetic: a conversation in which every turn adds
    # 300 tokens. Turn n sends 300 x n tokens, and the bill is the sum of all turns.
    growth = []
    for turns in (10, 20, 40):
        total = sum(300 * n for n in range(1, turns + 1))
        growth.append([turns, f"{300 * turns:,}", f"{total:,}"])
    print()
    show.table(growth, ["turns", "tokens in the last request", "input tokens billed in total"])
    show.note("Twice the turns: twice the last request, about four times the total.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Three different ways to run out of room")
    # window_outcome() above holds the rules. Four requests against a window of
    # 3,000 tokens; only the sizes differ. Predict each row before you read it.
    window = 3_000
    cases = [(1200, 200, 400), (3400, 200, 400), (1200, 350, 150), (2800, 350, 400)]
    table = []
    for input_size, reply_needs, cap in cases:
        outcome, produced = window_outcome(input_size, reply_needs, cap, window)
        room = max(0, window - input_size)
        table.append([input_size, reply_needs, cap, room, produced, OUTCOMES[outcome][0]])
    show.table(table, ["input", "reply needs", "max_tokens", "room left", "output written", "ending"])
    print()
    # The first four entries of OUTCOMES are the API's own endings (the fifth is our gate).
    show.table([[name, receives] for name, receives, _ in list(OUTCOMES.values())[:4]],
               ["ending", "what the calling code receives"])
    # Row 2 as it arrives over HTTP. The Python SDK raises anthropic.BadRequestError
    # for it. Many different mistakes produce a 400 with this same error type, and
    # the message is written for people and may change: do not parse it to detect
    # an over-long prompt. Count before you send instead (step 6).
    # The envelope is the documented one: type, error {type, message}, request_id.
    error_body = {"type": "error",
                  "error": {"type": "invalid_request_error", "message": "prompt is too long"},
                  "request_id": "req_example_only"}
    show.data(error_body, "Row 2, the response body (illustrative; the real message may say more)")
    # Row 3 is the only ending every back end can produce for real, so here it is.
    # max_tokens is a hard cap the model is NOT told about: it does not write
    # shorter to fit, it is simply cut off. On Claude, thinking is output too and
    # uses up the same cap before any visible text is written.
    # (The system prompt is sent here too. Without one, some local models insert
    # a long default system prompt of their own - the template of ministral-3
    # does - and input_tokens goes UP. Tokens you did not write still count.)
    ride = "List five things to check on a bicycle before a long ride."
    short = chat([{"role": "user", "content": ride}], system=system, max_tokens=12,
                 offline="1. Tyre pressure and tread. 2. Brake pads and levers. 3. Chain wear and "
                         "lubrication. 4. Bolts on the stem and seat post. 5. Lights and spare tube.")
    show.reply(short, label="a real reply with max_tokens=12")
    if short.stop_reason == "max_tokens":
        show.note("Cut off by our own cap. Check stop_reason BEFORE using any reply, or a "
                  "half-finished answer is shown to the customer as if it were complete.")
    else:
        show.note(f"This back end reported stop_reason={short.stop_reason!r} this time, not "
                  "\"max_tokens\". Run with --offline to see the cut-off reply.")

    # ------------------------------------------------------------------ 5 --
    show.step(f"5. The same conversation in a {SIMULATED_WINDOW:,}-token window, with no gate")
    show.say("Simulated: a real window is far larger and a local model does not return "
             "Claude's errors or stop reasons. The rules applied are the Claude API's.")
    print_window_table(replay(thread, SIMULATED_WINDOW), SIMULATED_WINDOW)
    # Read the last two rows together. A reply that stops at the end of the window
    # has FILLED the window, so the next request cannot fit and is rejected. And
    # the conversation is now stuck: sending again only sends the same history.
    #
    # Would a test have caught it? Only with realistic data. The same replay with
    # the 3 history rows of a typical test file, instead of the 30 of a regular
    # customer, stays well inside the window:
    test_rows = replay(thread, SIMULATED_WINDOW, records=3)
    largest = max(row["input"] + row["output"] for row in test_rows)
    cut_short = [row["n"] for row in test_rows if row["outcome"] != "complete"]
    if cut_short:
        result = f"request {cut_short[0]} still does not end normally"
    else:
        result = f"all {len(test_rows)} requests complete, and the largest uses {largest:,} tokens"
    show.note(f"With 3 history records: {result}. Measure budgets against your LARGEST real "
              "tool result, not your tidiest test case.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. A gate: count before you send, and trim on purpose")
    # The gate is two lines in replay(): count the prompt, and if it is larger
    # than (window - MAX_TOKENS), shrink it BEFORE sending. Subtracting MAX_TOKENS
    # reserves room for the reply, because input and output share the window.
    # This is the application's job. Unless you opt in to a server-side feature
    # (lesson 3.3), the API does not drop old messages for you. When trimming is
    # not enough the gate HOLDS the request: a refusal you chose, with a reason
    # you can show, instead of a 400 from the API (TRY THIS 1 makes that happen).
    gated = replay(thread, SIMULATED_WINDOW, gate=True)
    print_window_table(gated, SIMULATED_WINDOW)
    if gated[-1]["outcome"] == "held_by_gate":
        show.say(f"""
            Trimming was not enough for request {gated[-1]['n']}: with every older tool
            result removed, the prompt is still over the budget of
            {SIMULATED_WINDOW - MAX_TOKENS:,} tokens. The gate held it back, so the application
            can say why and choose another remedy (lesson 3.2) instead of receiving a 400.
        """)
    elif any(row["trimmed"] for row in gated):
        show.say(f"""
            The gate kept every prompt at or under {SIMULATED_WINDOW - MAX_TOKENS:,} tokens
            by replacing old tool results with a one-line note, and the conversation
            finished. Trimming is the bluntest remedy; lesson 3.2 compares it with
            summarising, moving work to a subagent and starting fresh.
        """)
    else:
        show.say(f"Every prompt was already under the budget of {SIMULATED_WINDOW - MAX_TOKENS:,} "
                 "tokens, so the gate had nothing to do and the conversation ran unchanged.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. On Claude: the exact calls")
    # The request a real application would send for the last turn. count_tokens
    # takes the same model, system, tools and messages, and no max_tokens,
    # because it generates nothing.
    request = claude_request(last["messages"], system=system, tools=tools, max_tokens=MAX_TOKENS)
    if current_provider() == "claude":
        import anthropic                      # installed, or step 1 would have stopped
        counted = claude_count(system, tools, last["messages"])
        if counted is not None:
            show.value("count_tokens says", f"{counted:,} input tokens for {request['model']}")
        show.value("this lesson estimated", f"{last['input']:,} (characters / 4)")
        try:
            # The Models API reports a model's limits live: max_input_tokens is
            # the context window, max_tokens the most it can write in one reply.
            info = claude_client().models.retrieve(request["model"])
            show.value("context window", f"{info.max_input_tokens:,} tokens (max_input_tokens)")
            show.value("largest reply", f"{info.max_tokens:,} tokens (max_tokens)")
        except anthropic.APIError as error:
            show.note(f"The Models API did not return this model's limits here ({type(error).__name__}).")
    else:
        # Shown with placeholders: the real values are the long ones used above.
        show.data({"model": request["model"], "system": f"<{len(system)} characters>",
                   "tools": f"<{len(tools)} tool definitions>",
                   "messages": f"<{len(last['messages'])} messages>"},
                  "client.messages.count_tokens(...) would be called with")
        show.data({"input_tokens": 4310},
                  "Recorded example of the answer (illustrative, not a measurement)")
        show.say(f"""
            client.models.retrieve("{request['model']}") returns the model's limits:
            max_input_tokens is the context window and max_tokens is the largest reply.
        """)
    limits = thread["model_limits"]
    show.table([[m["model"], f"{m['context_window']:,}", f"{m['max_output']:,}"]
                for m in limits["models"]], ["model", "context window", "largest reply"])
    show.note(f"Limits as documented on {limits['checked_on']}; ask the Models API for today's values.")
    # The order of checks around a real call, for all three endings of step 4:
    #
    #     try:
    #         response = client.messages.create(**request)
    #     except anthropic.BadRequestError:
    #         # HTTP 400: nothing was generated and there is no response to
    #         # read, so stop here. With an exact-count gate and a margin in
    #         # front of the call, an over-long prompt should no longer be
    #         # one of the causes.
    #         raise   # or return a message the user can understand
    #     if response.stop_reason == "model_context_window_exceeded":
    #         ...   # the window is full: trim or summarise, then ask again
    #     elif response.stop_reason == "max_tokens":
    #         ...   # your cap was hit: raise it, or ask for a shorter answer
    #     elif response.stop_reason == "refusal":
    #         ...   # not a room problem: a safety classifier declined (lesson 7.7)
    #     else:
    #         ...   # only now read response.content

    show.takeaways([
        "Budget, price and limit everything in tokens, counted for the model you will run. "
        "Characters, words and another vendor's tokenizer are not counts.",
        "The window is one fixed budget shared by input and output: system prompt, tool "
        "definitions, every message, every tool result, and the reply with its thinking.",
        "The API is stateless by default, so every turn resends the past and the input bill grows "
        "much faster than the conversation.",
        "Three signals mean \"out of room\": a 400 before generation, stop_reason "
        "\"model_context_window_exceeded\", and stop_reason \"max_tokens\". Each needs its own response.",
        "Count before you send and trim or summarise on purpose, sized for your largest "
        "real tool result. Re-count after any change of model.",
    ])

    # TRY THIS
    # --------
    # 1. Set TOKENIZER_FACTOR = 1.3 and run with --offline. Nothing in the
    #    conversation changed, yet step 5 now fails one request earlier and the
    #    gate in step 6 has to hold a request back. That is a model upgrade with
    #    a new tokenizer and no re-count.
    # 2. Set HISTORY_RECORDS = 3 (what a tidy test file holds) and watch steps 5
    #    and 6 pass without any trimming. (The data file holds 30 rows, so a
    #    larger number changes nothing.)
    # 3. Set MAX_TOKENS = 150. In step 5, which ending does request 8 get now,
    #    and why is the request after it no longer rejected?
    # 4. Set SIMULATED_WINDOW = 6_000. Nothing needs trimming any more. A larger
    #    window moves the failure later, it does not remove it: use the growth
    #    table in step 3 to estimate after how many more turns it comes back.


if __name__ == "__main__":
    run_lesson(main)
