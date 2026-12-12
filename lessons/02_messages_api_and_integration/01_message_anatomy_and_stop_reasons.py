"""
Lesson 2.1: Requests, content blocks and how a reply ends

WHAT YOU WILL LEARN
-------------------
* The three fields every request needs (model, max_tokens, messages) and where
  the system prompt goes.
* That content is a LIST of typed blocks, in what you send and in what you get.
* That the API keeps no memory: your application stores the conversation and
  sends all of it again on every call.
* The role rules: who speaks first, and how an application can add an
  instruction in the middle of a conversation.
* How to read token usage, and how to count tokens before sending.
* The seven stop reasons, and the one next step that belongs to each.
* That a stop reason (a successful reply) and an error (no reply at all) are
  two different things and need two different code paths.

WHY IT MATTERS
--------------
Most integration bugs are not the model being wrong. They are code that assumed
"the reply is a finished piece of text". A reply can be cut off, can be a request
to run a tool, can be paused, or can be a refusal with no content at all - and
every one of those arrives as a SUCCESSFUL response. A product that shows the
first block to a customer will sooner or later show half an answer, or crash on
an empty list. One small function that looks at `stop_reason` first removes that
whole class of incident.

HOW TO RUN
----------
    python run.py 2.1                    answered by your local Ollama model
    python run.py 2.1 --offline          answered by the script in this file
    python run.py 2.1 --provider claude  answered by Claude (optional setup)

WORDS USED
----------
token           a piece of a word; models read, write and are billed in tokens
content block   one typed item inside a message, e.g. {"type": "text", ...}
stop reason     the field of a reply that says WHY the model stopped writing
context window  the most tokens a model can hold in one request: everything
                you send plus the reply it is writing
stateless       the server remembers nothing between two requests
HTTP status     the number a web server answers with: 200 = success,
                4xx = the request was wrong, 5xx = the server failed
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (chat, claude_client, claude_model, current_provider,  # noqa: E402
                 estimate_tokens, run_lesson, show)

DATA = Path(__file__).resolve().parent / "data"

SYSTEM = ("You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. "
          "When a customer asks for a booking, confirm it in one short sentence that repeats "
          "the bike, the service and the day. Answer other questions in one or two short "
          "sentences. If a customer refers to something that is not in this conversation, "
          "say that you have no record of it.")


# --------------------------------------------------------------------------- #
# A pre-flight check for requests
# --------------------------------------------------------------------------- #

# The block types THIS application sends. The API knows more types than these.
# An allow-list of your own catches typos before they cost a network round trip.
# If you copy it, add every type your product really sends back: for example
# the server_tool_use block of the "paused" reply in step 6 would fail this list.
KNOWN_BLOCK_TYPES = {"text", "image", "document", "tool_use", "tool_result", "thinking"}


def validate_request(request: dict) -> list[str]:
    """Return the problems found in a Messages request (an empty list = none).

    This is OUR check, written for teaching. The API is the real judge: it
    answers a malformed request with HTTP 400 and an error body. Checking first
    gives a clearer message, and gives it before anything is sent."""
    problems = []

    # RULE 1. Three fields are required. `model` says who answers. `messages` is
    # the conversation. `max_tokens` is a hard ceiling on the length of the
    # reply: it has no default, so leaving it out is an error, not "unlimited".
    for field in ("model", "max_tokens", "messages"):
        if field not in request:
            problems.append(f"required field '{field}' is missing")

    # RULE 2. No sampling parameters. temperature, top_p and top_k used to tune
    # randomness. On the current API version (2026-10-21) a request that carries
    # any of them is answered with 400 on every model, even at the default
    # value. (That is the version the lab's installed Python SDK sends, and that
    # SDK no longer takes these three as arguments at all.) They usually arrive
    # by habit, copied from older code. (Lesson 1.2 covers what to use instead.)
    for field in ("temperature", "top_p", "top_k"):
        if field in request:
            problems.append(f"'{field}' is a sampling parameter: rejected by the API")

    messages = request.get("messages") or []
    if "messages" in request and not messages:
        problems.append("'messages' is empty: there is nothing to answer")

    # RULE 3. The first message must have the role "user". A conversation cannot
    # open with the model speaking, and it cannot open with a "system" message:
    # standing instructions go in the top-level `system` field instead.
    if messages and messages[0]["role"] != "user":
        problems.append(f"the first message has role '{messages[0]['role']}'; it must be 'user'")

    for index, message in enumerate(messages):
        # RULE 4. A message with role "system" is allowed LATER in the list, on
        # models that support it (step 5). It must come right after a user
        # message and must be the last message or be followed by an assistant
        # message. (One more case exists that this check leaves out: it may also
        # follow an assistant message that ends in a server-side tool call.)
        if message["role"] == "system" and index > 0:
            before = messages[index - 1]["role"]
            after = messages[index + 1]["role"] if index + 1 < len(messages) else None
            if before != "user" or after not in (None, "assistant"):
                problems.append(f"message {index + 1}: a system message must follow a user "
                                "message and be last or followed by an assistant message")

        # RULE 5. Content is a list of typed blocks. A plain string is accepted
        # as shorthand for one text block, so we treat it as exactly that.
        content = message.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        for block in blocks or []:
            if block.get("type") not in KNOWN_BLOCK_TYPES:
                problems.append(f"message {index + 1}: unknown block type {block.get('type')!r}")
    return problems


# --------------------------------------------------------------------------- #
# Two ways to read a reply
# --------------------------------------------------------------------------- #

def naive_reader(reply: dict) -> str:
    """The line found in countless first integrations. It assumes there IS a
    first block and that it is a text block. Step 6 shows how often that fails."""
    return reply["content"][0]["text"]


def read_text(reply: dict) -> str:
    """The careful version: look at every block, keep the ones whose type is
    "text", ignore the rest. An empty content list simply gives an empty string."""
    return "".join(block["text"] for block in reply.get("content", []) if block.get("type") == "text")


# What to do next, for every stop reason. This table is the heart of the lesson.
# Each entry is (a short action name for code to branch on, why).
NEXT_STEP = {
    # The model said all it wanted to say. The ONLY value that means the model
    # itself decided it was done.
    "end_turn": ("use_text", "Finished normally. Use the text."),
    # The reply reached OUR max_tokens ceiling. What arrived is valid but
    # incomplete. Raise the limit and ask again, or continue: send the partial
    # text back as an assistant message, then a user message asking the model to
    # carry on from where it stopped. Never resend the identical request with
    # the identical limit: it will be cut again, and you pay for it again.
    "max_tokens": ("retry_larger", "Cut off by our own limit. Retry once with a larger max_tokens."),
    # The model wrote one of the strings we listed in `stop_sequences`. That is a
    # stop WE asked for, so the text is usable. The reply's top-level
    # `stop_sequence` field names which string fired (it is null otherwise).
    "stop_sequence": ("use_text", "Stopped at a stop sequence we asked for. Use the text."),
    # The model wants our code to run a tool. The turn is NOT over: run it, send
    # back a tool_result, call again. Any text beside the tool call is a
    # preamble, not the answer. (Lesson 2.2 builds this loop.)
    "tool_use": ("run_tools", "Run the requested tool(s) and send the results back."),
    # Only with tools that run on Anthropic's servers (web search and others).
    # The server runs its own loop and pauses it after a number of iterations
    # (10 by default). To continue, append this content UNCHANGED as an assistant
    # message and call again with the same tools and no new user message. Put a
    # cap on how many times you continue.
    "pause_turn": ("continue_paused", "Paused server-side. Send the content back unchanged to continue."),
    # A safety classifier or the model itself declined. This is a normal HTTP 200
    # reply. `content` may be empty (declined before any output) or partial
    # (declined mid-way: discard it). Do not resend the same request to the same
    # model. Show a neutral message, or retry on a fallback model (lesson 2.5).
    # One category is different: "reasoning_extraction" means the prompt asked
    # the model to print its internal reasoning; change the prompt instead.
    "refusal": ("handle_refusal", "Declined. Do not use the content."),
    # The input plus the reply filled the model's context window before
    # max_tokens was reached. Truncated, like max_tokens, but a larger limit
    # cannot help: make the INPUT smaller (module 3). Returned by Claude 4.5 and
    # later models; earlier ones needed a beta header to get it.
    "model_context_window_exceeded": ("shrink_input",
                                      "Context window full. Truncated: make the input smaller."),
}


def dispatch(reply: dict) -> dict:
    """Decide what the application does with a reply. Look at stop_reason FIRST.

    This function only ever sees successful responses (HTTP 200). A failed
    request (4xx or 5xx) produces no reply and no stop_reason at all: the SDK
    raises an exception instead, and that is a different code path (lesson 2.5).
    So "no exception" does not mean "good answer". It means "now read stop_reason"."""
    reason = reply.get("stop_reason")
    # An unknown value gets a safe default. The list has grown over time, and
    # code that treats "anything else" as success breaks on the day it grows again.
    unknown = ("stop_and_log", "Unknown stop reason. Do not guess: log it and stop.")
    action, why = NEXT_STEP.get(reason, unknown)
    blocks = reply.get("content", [])
    text = read_text(reply)

    if reason == "stop_sequence":
        why += f" The sequence that fired: {reply.get('stop_sequence')!r}."
    if reason == "refusal":
        # Branch on stop_reason, never on stop_details: stop_details is extra
        # information, it can be null, and its fields can be missing.
        category = (reply.get("stop_details") or {}).get("category")
        why += f" Category reported: {category!r}."
    if reason == "max_tokens" and blocks and blocks[-1].get("type") == "tool_use":
        # A tool call that was cut off is incomplete JSON. It cannot be
        # "continued" in a second request: the only fix is a larger limit.
        why = "Cut off inside a tool call. Retry with a larger max_tokens to get the whole call."
    if reason == "end_turn" and not text:
        # A trap: "finished", yet nothing was said (2 or 3 output tokens). The
        # usual cause is in OUR history: text added right after tool results, or
        # a finished reply sent back with nothing new. Resending it unchanged
        # gives the same empty answer. Fix what we send (tool results on their own).
        action, why = "fix_history", "Finished but empty. Do not resend unchanged: fix what we send."
    return {"stop_reason": reason, "action": action, "why": why, "text": text}


def as_dict(reply) -> dict:
    """The lab's Reply object as the plain dict a raw API response would be,
    so that dispatch() reads live replies and the recorded JSON the same way."""
    return {"content": reply.content, "stop_reason": reply.stop_reason,
            "stop_details": reply.stop_details, "usage": reply.usage}


def prompt_tokens(usage: dict) -> int:
    """The size of the prompt that was sent. With prompt caching (lesson 1.7) the
    input is reported in three parts, and `input_tokens` is only the part that
    was NOT cached. The prompt is the sum of all three."""
    return ((usage.get("input_tokens") or 0)
            + (usage.get("cache_creation_input_tokens") or 0)
            + (usage.get("cache_read_input_tokens") or 0))


def main() -> None:
    show.title("Lesson 2.1: Requests, content blocks and how a reply ends")
    recorded = json.loads((DATA / "01_recorded_replies.json").read_text(encoding="utf-8"))["replies"]
    broken = json.loads((DATA / "01_broken_requests.json").read_text(encoding="utf-8"))["requests"]
    calls = []   # every live reply of this run, kept for the usage total in step 9

    # ------------------------------------------------------------------ 1 --
    show.step("1. A request, built by hand")
    # This dict is the whole request. With the official SDK it would be sent as
    # `client.messages.create(**request)`. Nothing else travels with it: no
    # session, no earlier turns, no hidden state.
    # (The request below names the configured Claude model. On the local back
    # end the lab sends the same fields to your Ollama model and translates the
    # shapes both ways: lab/providers/ollama.py shows how.)
    request = {
        "model": claude_model(),     # which model answers (configuration, not code)
        "max_tokens": 300,           # required: the ceiling on the reply's length
        # The system prompt is a TOP-LEVEL field. It is not a message. It holds
        # the standing instructions written by the team that builds the product.
        "system": SYSTEM,
        # The conversation, oldest first. `content` is written here in its full
        # form: a list of blocks, each with a `type`. The list form is what lets
        # one message carry text AND an image AND a tool result (lessons 2.2, 2.4).
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "Please book a brake service for my blue Trek on Friday morning."},
            ]},
        ],
    }
    show.data(request, "The request")
    show.value("our pre-flight check", "; ".join(validate_request(request)) or "passes")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Send it and read the reply block by block")
    first = chat(
        request["messages"], system=request["system"], max_tokens=request["max_tokens"],
        offline="Done. Your blue Trek is booked for a brake service on Friday morning.",
    )
    calls.append(first)
    show.reply(first)
    # The reply's `content` is a list too. On a model that reasons before it
    # answers, the first block can be a "thinking" block, so position tells you
    # nothing: check each block's `type` and take the kinds you want.
    show.value("block types", [block["type"] for block in first.content])
    show.value("text blocks joined", repr(read_text(as_dict(first))[:60]))

    # ------------------------------------------------------------------ 3 --
    show.step("3. Five requests the API would reject: an error is not a reply")
    rows = []
    for case in broken:
        rows.append([case["name"], "; ".join(validate_request(case["request"])) or "passes"])
    show.table(rows, ["broken request", "what our check found"])
    # One rule the check does NOT enforce: strict user/assistant alternation. The
    # Messages API reference says consecutive turns with the same role are
    # combined into a single turn, while some error guidance still lists "roles
    # must alternate" as a 400. Alternating is valid either way, so this lab
    # alternates; check the current documentation before relying on merging.
    #
    # What the API does with such a request: it answers with an HTTP error status
    # (400 here) and an ERROR BODY. There is no content, no stop_reason and no
    # usage in it. The SDK turns it into a raised exception, so your code needs
    # an `except` path for it (lesson 2.5 sorts the error classes). Branch on
    # the status or on error.type; the message is for people and can change.
    if current_provider() == "claude":
        import anthropic  # the claude back end is already using this package

        try:
            # Send the first broken request (the assistant speaks first) for
            # real, to see the error path happen instead of reading about it.
            claude_client().messages.create(**{**broken[0]["request"], "model": claude_model()})
            show.note("Unexpected: the API accepted a conversation that opens with the assistant.")
        except anthropic.APIStatusError as error:      # the server answered with 4xx or 5xx
            show.value("the API answered", f"HTTP {error.status_code}, raised as {type(error).__name__}")
        except anthropic.APIConnectionError:           # no answer at all: also an error path
            show.note("The API could not be reached for this demonstration.")
    else:
        show.data({"type": "error",
                   "error": {"type": "invalid_request_error",
                             "message": "(one sentence for a person to read; never parse it in code)"},
                   "request_id": "req_recorded_example"},
                  "RECORDED EXAMPLE of an error body, HTTP 400 (illustrative)")
    show.note("Keep this apart from steps 6 to 8. There the request SUCCEEDS (HTTP 200) and "
              "the reply itself says that something went differently.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. The application is the memory")
    # STATELESS means the server keeps nothing between two calls. We ask the
    # same follow-up question twice: once on its own, once with the earlier
    # exchange in front of it. Only the second request contains the booking.
    # (A beta feature, message threads, lets the server hold a conversation for
    # a few minutes so that later requests send only the new messages. A thread
    # can expire, so you keep your own copy even then. This lab uses the plain
    # stateless form.)
    question = {"role": "user", "content": "Which bike did I ask you to book in, and for which day?"}
    alone = chat([question], system=SYSTEM, max_tokens=300,
                 offline="I have no record of a booking in this conversation.")
    calls.append(alone)

    # `first.as_message()` is the reply as an assistant message with ALL of its
    # blocks. Append the whole list, not just the text: tool calls and thinking
    # blocks must go back unchanged. One guard: if the reply had no blocks at
    # all (step 7 shows how that can happen), we put a short placeholder in its
    # place rather than send an assistant message with nothing in it.
    assistant_turn = first.as_message() if first.content else {"role": "assistant", "content": "(no reply)"}
    history = request["messages"] + [assistant_turn, question]
    together = chat(history, system=SYSTEM, max_tokens=300,
                    offline="You asked me to book in your blue Trek, for Friday morning.")
    calls.append(together)

    show.reply(alone, label="asked alone")
    show.reply(together, label="asked with the history")
    show.table(
        [["turn 1: the booking", 1, first.usage.get("input_tokens"), "-"],
         ["the question alone", 1, alone.usage.get("input_tokens"), "friday" in alone.text.lower()],
         ["the question + history", len(history), together.usage.get("input_tokens"),
          "friday" in together.text.lower()]],
        ["call", "messages sent", "input_tokens", "answer names Friday"],
    )
    print()
    show.say("""
        Asked alone, the model cannot know: anything specific it says there is a
        guess. With the history resent it can answer, and input_tokens is larger,
        because every earlier turn was sent, read and billed again. A long chat
        pays for its whole past on every call (module 3 is about keeping that small).
    """)
    if "friday" not in together.text.lower():
        show.note("This time the answer with the history did not name the day. Models vary: "
                  "run again, or compare with --offline.")
    if current_provider() == "offline":
        show.note("Offline, both answers are scripted and the token counts are estimates.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. An instruction from the application, mid-conversation (Claude only)")
    # Sometimes the APPLICATION learns something during a chat: a mode was
    # switched, a rule changed. Editing the top-level `system` would work, but it
    # changes the start of the prompt, which throws away any cached prefix
    # (lesson 1.7). On models that support it, a message with role "system" can
    # be appended instead. It carries the application's authority, not the
    # user's. No beta header is needed. Where it may be placed: RULE 3 and
    # RULE 4 in validate_request() above.
    with_instruction = request["messages"] + [
        assistant_turn,
        {"role": "user", "content": "Can I bring it in on Saturday instead?"},
        {"role": "system", "content": "The workshop is closed this Saturday. Do not offer Saturday slots."},
    ]
    show.messages(with_instruction)
    show.data(with_instruction[-1], "The appended message, exactly as it is sent")
    show.value("our pre-flight check", "; ".join(validate_request({**request, "messages": with_instruction}))
               or "passes")
    if current_provider() == "claude":
        import anthropic  # the claude back end is already using this package

        try:
            instructed = chat(with_instruction, system=SYSTEM, max_tokens=300,
                              offline="We are closed this Saturday; Friday morning still stands.")
            calls.append(instructed)
            show.reply(instructed)
        except anthropic.BadRequestError as error:
            # A model without this feature answers 400 "role 'system' is not
            # supported on this model". An error, not a stop reason: no reply exists.
            show.note(f"HTTP {error.status_code}: the request was rejected. The usual cause here "
                      "is a model without mid-conversation system messages: try another model.")
    else:
        show.note("Shown, not sent: this message shape is part of the Claude API. Check the "
                  "current documentation for which models accept it.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Eight recorded replies and the one-line reader")
    show.note("Recorded examples from data/01_recorded_replies.json: illustrative, not measurements.")
    # A local model cannot produce a refusal with stop_details, a paused
    # server-tool turn or a full context window on demand, so this part uses
    # recorded replies on every back end. There is one per stop reason, plus
    # one trap ("empty turn").
    # Why rows crash: "cut by limit" starts with a thinking block, which has no
    # "text" key (KeyError). On current Claude models the thinking text is left
    # out by default, so the block arrives with an empty "thinking" field, but
    # the block is still there and still first. "refused" and "empty turn" have
    # no blocks at all, so content[0] does not exist (IndexError).
    rows = []
    for item in recorded:
        reply = item["reply"]
        blocks = "+".join(block["type"] for block in reply["content"]) or "(none)"
        try:
            got = naive_reader(reply)
        except (IndexError, KeyError) as error:
            rows.append([item["name"], blocks, type(error).__name__, "CRASH"])
            continue
        # "correct" = the reply really is usable text (step 7 decides that)
        # and the one-liner returned all of it.
        usable = dispatch(reply)["action"] == "use_text" and got == read_text(reply)
        rows.append([item["name"], blocks, repr(got[:22]), "correct" if usable else "WRONG, and no error"])
    show.table(rows, ["reply", "blocks", "content[0].text gives", "result"])
    show.value("read correctly", f"{sum(row[3] == 'correct' for row in rows)} of {len(rows)}")
    print()
    show.say("""
        The crashes are the lucky rows: a crash gets noticed. The dangerous rows
        return text - half a sentence, or the remark before a tool call - and the
        product shows it to the customer as the answer.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. The dispatcher: stop_reason first, then the next step")
    # The same eight replies, now read the right way round: the stop reason
    # chooses the action, and only then does anything look at the content.
    for item in recorded:
        decision = dispatch(item["reply"])
        print(f"  {item['name']:<14} {str(decision['stop_reason']):<30} -> {decision['action']}")
        show.note(decision["why"])

    # ------------------------------------------------------------------ 8 --
    show.step("8. A live truncation, retried exactly once")
    # Now the same dispatcher on a live reply. max_tokens=12 is far too small
    # for this answer, so the reply is cut. On a local model the lab maps
    # Ollama's "stopped at the length limit" signal onto stop_reason
    # "max_tokens"; Claude reports that value itself. On Claude the limit also
    # covers the model's reasoning, so a tiny limit can be used up before any
    # text is written: one more way to get a reply without a text block.
    ask = [{"role": "user", "content": "What do you do to a bike during a brake service?"}]
    answer = ("We check the pads and rotors, replace worn pads, adjust the cables or bleed the "
              "hydraulic lines, and test the bike on the road before handing it back.")
    short = chat(ask, system=SYSTEM, max_tokens=12, offline=answer)
    calls.append(short)
    show.reply(short, label="reply with max_tokens=12")
    decision = dispatch(as_dict(short))
    show.value("dispatcher says", decision["action"])
    show.note(decision["why"])
    if decision["action"] == "retry_larger":
        # ONE retry, with a larger limit. If that is cut off as well we stop and
        # report it. A loop that resends until the reply fits has no upper bound.
        longer = chat(ask, system=SYSTEM, max_tokens=400, offline=answer)
        calls.append(longer)
        show.reply(longer, label="retry with max_tokens=400")
        again = dispatch(as_dict(longer))["action"]
        show.value("dispatcher says", again)
        show.note("A retry is a new request. The model starts again from the first word and "
                  "may phrase the answer differently; it does not pick up the cut-off text.")
        if again == "retry_larger":
            show.note("Still cut off. We stop here and report a truncated answer; we do not loop.")
    else:
        show.note("The reply was not cut off this time, so there is nothing to retry. "
                  "Run again, or use --offline to see the truncation path.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. Usage, and counting before you send")
    # Every reply carries `usage`. What a product is billed for is the SUM over
    # all calls, not the size of one conversation: the retry in step 8 and the
    # resent history in step 4 were each paid for in full.
    show.value("this run", f"{len(calls)} calls, {sum(prompt_tokens(r.usage) for r in calls)} input tokens, "
                           f"{sum(r.usage.get('output_tokens') or 0 for r in calls)} output tokens")

    # The input side has three fields once prompt caching is in play. This
    # recorded reply shows why reading `input_tokens` alone misleads.
    usage = recorded[0]["reply"]["usage"]
    show.data(usage, "usage of the recorded 'finished' reply (illustrative)")
    show.value("input_tokens alone", usage["input_tokens"])
    show.value("real prompt size", f"{prompt_tokens(usage)}  (the three input fields added up)")

    # To know the size BEFORE sending, Claude has a counting endpoint. It takes
    # the same model, system and messages as a real request and returns
    # `input_tokens` without generating anything. Counts are model-specific, so
    # pass the model you will really use. It is the way to stay under the
    # context window: an input that is too long is refused with a 400 error
    # ("prompt is too long"). That is not the 413 error, which is about the
    # size of the request body in bytes.
    if current_provider() == "claude":
        import anthropic  # the claude back end is already using this package

        try:
            count = claude_client().messages.count_tokens(
                model=claude_model(), system=SYSTEM, messages=request["messages"])
            show.value("count_tokens says", f"{count.input_tokens} input tokens for the request of step 1")
        except anthropic.APIError as error:
            show.note(f"The counting endpoint did not answer here ({type(error).__name__}).")
    else:
        show.say("""
            On Claude this would be: client.messages.count_tokens(model=...,
            system=..., messages=...), with the model, system and messages of step 1.
        """)
        show.data({"input_tokens": 112}, "RECORDED EXAMPLE of its answer (illustrative, not a measurement)")
        rough = estimate_tokens(SYSTEM + request["messages"][0]["content"][0]["text"])
        show.value("4-characters estimate", f"{rough} (rough; only the model's own counter is exact)")
        if current_provider() == "ollama":
            # The lab asks no counting endpoint of the local model: it reads the
            # count the model reports in its reply, after the fact. That
            # tokenizer is not Claude's, which is exactly why a count is only
            # valid for the model that made it.
            show.value("local model counted", f"{first.usage.get('input_tokens')} for the same request "
                                              "(from the reply in step 2)")

    show.takeaways([
        "A request is model + max_tokens + messages, with the system prompt as its own "
        "top-level field. Content is a list of typed blocks in both directions.",
        "The API keeps no memory. Your application owns the history and resends it; "
        "every resent turn is input you pay for again.",
        "A reply is a list of blocks plus a stop reason. Read the stop reason first; "
        "only end_turn means the model finished by itself, and every other value has "
        "its own next step.",
        "Refusals and truncations arrive as HTTP 200. Errors (4xx, 5xx) are a separate "
        "path with no reply at all. Handle both; do not mix them up.",
        "The prompt size is input_tokens + cache_creation_input_tokens + "
        "cache_read_input_tokens. Count before sending when size matters.",
    ])

    # TRY THIS
    # --------
    # 1. Add "temperature": 0.2 to the request in step 1 and run with --offline:
    #    the pre-flight check under the request now reports a problem.
    # 2. In step 8 change max_tokens=12 to max_tokens=300. The dispatcher answers
    #    use_text and the retry branch is skipped.
    # 3. In data/01_recorded_replies.json set the refusal's "stop_details" to
    #    null. Step 7 still routes it correctly, because dispatch() branches on
    #    stop_reason and only READS stop_details.
    # 4. Give one recorded reply a stop_reason that does not exist, for example
    #    "future_reason", and see which action the dispatcher chooses.


if __name__ == "__main__":
    run_lesson(main)
