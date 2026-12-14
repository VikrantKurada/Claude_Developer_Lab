"""
Lesson 2.3: Streaming events, terminal events and when to batch instead

WHAT YOU WILL LEARN
-------------------
* What a streamed reply looks like on the wire: a sequence of typed events, each
  tied to one content block by its index.
* How to rebuild the reply safely: buffer by block index, parse a tool call only
  when its block closes, commit the turn only after the `message_stop` event.
* How a stream fails after it has started (it simply ends, or it carries an
  `error` event), and what can and cannot be resumed.
* How the Message Batches API works: `custom_id`, the processing status, the four
  result types, and why results are matched by id and never by position.
* How to choose between a streamed call, a plain call and a batch.
* How to catch a stream that goes quiet with two watchdog limits, and how to
  show a status line the moment a tool call starts to arrive.

WHY IT MATTERS
--------------
Streaming makes a chat product feel fast: the first words appear while the rest
is still being written. The price is that your code now receives a reply in
pieces, and a piece is not a reply. Code that acts on a half-received tool call
can refund the wrong amount, and code that saves a half-written turn makes the
retry fail for a new reason. Batching is the opposite trade: nobody is waiting,
so you accept the answer later and pay half price. Picking the wrong mode costs
either money (bulk work sent one call at a time) or users (a person staring at
a spinner).

HOW TO RUN
----------
    python run.py 2.3                    live text from your local Ollama model
    python run.py 2.3 --offline          scripted replies, same output every run
    python run.py 2.3 --provider claude  Claude: live wire events, optional real batch

WORDS USED
----------
server-sent events (SSE)  A plain-text response format: the server keeps the
                          connection open and writes one small event after another.
delta                     One small addition to a block: a few characters of text,
                          a fragment of a tool call's JSON, a piece of reasoning.
terminal event            The event that ends a message: `message_stop`. Until it
                          arrives the message is not complete, whatever you hold.
batch                     Many independent requests submitted together and
                          processed later, with no connection held open.
custom_id                 The name YOU give each request in a batch. It is the only
                          link between a request and its result.
watchdog                  A timer that cuts a stream when nothing has arrived for
                          too long, so your code can retry instead of waiting.
time to first token       (TTFT) The time from sending a request to the first piece
                          of the reply. When the model thinks first, the first
                          VISIBLE TEXT comes later, and that is what a reader feels.
"""

import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (Script, chat, claude_client, claude_model, claude_request,  # noqa: E402
                 current_provider, pricing, run_lesson, show)

DATA = Path(__file__).parent / "data"

# SOURCES (for citations_delta in assemble(), then for the stream watchdog of step 9)
#   https://platform.claude.com/docs/en/build-with-claude/citations
#   https://platform.claude.com/docs/en/build-with-claude/streaming
#   https://platform.claude.com/docs/en/build-with-claude/thinking
#   https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python   (Timeouts)
#   https://platform.claude.com/docs/en/api/errors                       (SDK error types)

# The tool the recorded stream calls, written as "field name -> Python type" so a
# few lines of code can check an input against it (lesson 2.2 covers real schemas).
REFUND_FIELDS = {"order_id": str, "reason": str, "amount_eur": (int, float)}

# One system prompt shared by every request of the batch in step 5.
CLASSIFY = "You sort bicycle workshop tickets. Reply with exactly one word: billing, booking, repair or parts."


class StreamBroken(Exception):
    """A stream that did not reach `message_stop`. `error_type` says how it broke;
    `partial_text` is whatever text had arrived (the only part worth keeping)."""

    def __init__(self, error_type, detail, partial_text):
        super().__init__(f"{error_type}: {detail}")
        self.error_type = error_type
        self.partial_text = partial_text


def read_sse(path):
    """Yield the events of a recorded stream file, one dict per event.

    The wire format is simple. An event is a few lines followed by a BLANK line:
        event: content_block_delta
        data: {"type": "content_block_delta", "index": 0, "delta": {...}}
    A line starting with ":" is a comment. The JSON after `data:` repeats the
    event name in its own "type" field, so the data alone is enough for us.
    An event is only real once its blank line has arrived: if the connection
    dies half-way through an event, that event never reaches your code."""
    data_lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(":") or line.startswith("event:"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[len("data:"):].strip())
        elif line == "" and data_lines:
            yield json.loads("\n".join(data_lines))
            data_lines = []


def text_so_far(blocks):
    """The text of every text block received so far, in block order."""
    return "".join(blocks[i].get("text", "") for i in sorted(blocks) if blocks[i]["type"] == "text")


def tolerant_parse(fragment):
    """Parse JSON that may have been cut off, by closing whatever is still open.
    SDK streaming helpers use a parser of this kind so they can show a tool input
    while it is still arriving. Handy for a progress display. Dangerous as the
    input of a real action, as step 3 shows."""
    for closer in ("", "}", '"}'):
        try:
            return json.loads(fragment + closer)
        except ValueError:
            continue
    return {}


def assemble(events, trace=False, trust_end_of_stream=False):
    """Fold stream events into one finished message (a dict shaped like a
    non-streaming reply). Raises StreamBroken unless `message_stop` arrived.

    `trust_end_of_stream=True` switches on THE DEFECT studied in step 3: treating
    "no more events" as "the message is complete"."""
    message = {}        # the envelope from message_start, updated by message_delta
    blocks = {}         # block index -> the content block being built
    json_parts = {}     # block index -> fragments of a tool call's input JSON
    closed = set()      # indexes whose content_block_stop has arrived
    complete = False    # True only after message_stop
    kind = "nothing"

    for event in events:
        kind, index, note = event.get("type"), event.get("index"), ""

        if kind == "message_start":
            # Always first. The message exists but is empty: content is [] and
            # stop_reason is null, because nothing has been generated yet.
            message = dict(event["message"])
            message["usage"] = dict(message.get("usage") or {})
            note = (f"content={message.get('content')}, stop_reason="
                    f"{json.dumps(message.get('stop_reason'))}, usage={message['usage']}")

        elif kind == "content_block_start":
            # `index` is the block's position in the final content list. Every
            # later event for this block repeats it, so you file each delta under
            # its index instead of assuming "the current block".
            blocks[index] = dict(event["content_block"])
            json_parts[index] = []
            note = f"[{index}] a {blocks[index]['type']} block opens"

        elif kind == "content_block_delta":
            delta, block = event["delta"], blocks[index]
            if delta["type"] == "text_delta":
                block["text"] = block.get("text", "") + delta["text"]
                piece = delta["text"]
            elif delta["type"] == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta["thinking"]
                piece = delta["thinking"]
            elif delta["type"] == "signature_delta":
                # Sent just before a thinking block closes. The signature lets the
                # API verify the block when you send it back, so store it
                # untouched. A thinking block cut off before this delta is useless.
                block["signature"] = delta["signature"]
                piece = "(stored exactly as sent)"
            elif delta["type"] == "input_json_delta":
                # A tool call's input arrives as FRAGMENTS OF A JSON STRING, cut
                # anywhere: inside a word, inside a number. Do not parse here.
                # Only collect.
                json_parts[index].append(delta["partial_json"])
                piece = delta["partial_json"]
            elif delta["type"] == "citations_delta":
                # ONE citation for the text block that is open (lesson 3.7). Add it
                # to the block's list; never replace the list with it.
                block["citations"] = (block.get("citations") or []) + [delta["citation"]]
                piece = delta["citation"].get("cited_text", "")
            else:
                piece = "(a delta type this reader does not know: ignored)"
            note = f"[{index}] {delta['type']:<16} {json.dumps(piece)[:44]}"

        elif kind == "content_block_stop":
            # The block is finished. For a tool call this is the first moment the
            # collected JSON is whole, so this is where it is parsed (strictly).
            block = blocks[index]
            closed.add(index)
            if block["type"] == "tool_use":
                block["input"] = json.loads("".join(json_parts[index]) or "{}")
                note = f"[{index}] closed -> input parsed: {json.dumps(block['input'])}"
            else:
                note = f"[{index}] closed"

        elif kind == "message_delta":
            # Message-level news; there can be more than one. stop_reason arrives
            # HERE (it was null in message_start). The usage counts are CUMULATIVE
            # totals, not increments: replace what you hold. Adding double-counts.
            message.update(event.get("delta") or {})
            before = message["usage"].get("output_tokens")
            for name, count in (event.get("usage") or {}).items():
                if count is not None:
                    message["usage"][name] = count
            note = (f"stop_reason={message.get('stop_reason')}, output_tokens="
                    f"{message['usage'].get('output_tokens')} (replaces {before}, not added to it)")

        elif kind == "message_stop":
            # The terminal event, and the ONLY proof that the turn is complete.
            complete = True
            note = "terminal event: the turn is complete and may be committed"

        elif kind == "ping":
            note = "keep-alive, may appear anywhere: nothing to do"

        elif kind == "error":
            # A failure AFTER the HTTP 200 (step 4). Nothing more will arrive.
            raise StreamBroken(event["error"]["type"], event["error"]["message"], text_so_far(blocks))

        else:
            # New event types can be added to the API at any time. A reader that
            # crashes on a type it has never seen breaks on that day.
            note = "unknown event type: skipped"

        if trace:
            print(f"  {str(kind):<20} {note}")

    if not complete:
        if not trust_end_of_stream:
            raise StreamBroken("ended_without_message_stop",
                               f"the last event was a {kind}", text_so_far(blocks))
        # THE DEFECT: keep whatever arrived, and guess the rest of any open tool call.
        for index, block in blocks.items():
            if block["type"] == "tool_use" and index not in closed:
                block["input"] = tolerant_parse("".join(json_parts[index]))

    message["content"] = [blocks[index] for index in sorted(blocks)]
    return message


def tool_call_in(message):
    """The last tool_use block of an assembled message, or None if it has none."""
    calls = [block for block in message["content"] if block["type"] == "tool_use"]
    return calls[-1] if calls else None


def schema_problems(arguments):
    """Check a refund input by hand: every field present, with the right type."""
    problems = []
    for name, kind in REFUND_FIELDS.items():
        if not isinstance(arguments.get(name), kind):
            problems.append(f"{name} is missing or has the wrong type")
    return problems


def batch_entry(ticket):
    """One line of a batch: a `custom_id` plus `params`, where `params` is exactly
    what you would pass to an ordinary Messages call (model, max_tokens, messages...).
    `claude_request` builds those parameters without sending anything."""
    params = claude_request([{"role": "user", "content": ticket["text"]}],
                            system=CLASSIFY, max_tokens=200)
    if ticket["source"] == "old_importer":
        # A planted mistake: an older code path still sets a sampling parameter,
        # which the current API rejects with a 400 (lesson 2.1 met it as a plain call).
        params["temperature"] = 0.2
    return {"custom_id": ticket["custom_id"], "params": params}


def simulate_batch(entries, offline_script):
    """A stand-in for the batch service. It answers the entries ONE AFTER ANOTHER
    with whatever back end is selected, then returns result lines in the documented
    shape (the message abridged to the fields this lesson reads), shuffled.
    This is a sequential loop, NOT a batch: no discount and no asynchronous
    processing. It exists only so the result handling can be shown."""
    results = []
    for position, entry in enumerate(entries):
        params = entry["params"]
        if "temperature" in params:
            # The real service checks each entry's `params` while it PROCESSES the
            # batch, not when you submit it. A bad entry becomes an errored result.
            outcome = {"type": "errored", "error": {"type": "error", "error": {
                "type": "invalid_request_error",
                "message": "(simulated wording) temperature is not accepted: remove it"}}}
        elif position == len(entries) - 1:
            # Pretend the service never reached the last entry before the batch's
            # 24-hour limit, so you see this result type too.
            outcome = {"type": "expired"}
        else:
            reply = chat(params["messages"], system=params["system"],
                         max_tokens=params["max_tokens"], offline=offline_script)
            outcome = {"type": "succeeded", "message": {
                "type": "message", "role": "assistant", "model": reply.model, "content": reply.content,
                "stop_reason": reply.stop_reason, "usage": reply.usage}}
        results.append({"custom_id": entry["custom_id"], "result": outcome})
    random.Random(13).shuffle(results)      # a fixed shuffle: same order every run
    return results


def outcome_text(result):
    """A short label for one batch result: the answer's first words, or its type."""
    if result["type"] != "succeeded":
        return result["type"]
    words = "".join(b.get("text", "") for b in result["message"]["content"] if b["type"] == "text")
    return words.strip()[:14] or "(no text)"


def run_real_batch(entries):
    """Submit a real Message Batch and wait a short while. Returns the result lines
    as dicts, or None when the batch is still running or a call failed."""
    import anthropic                        # only needed on the claude back end

    client = claude_client()
    try:
        # The SDK also has typed helpers for the entries (`Request` and
        # `MessageCreateParamsNonStreaming`); plain dicts of the same shape work too.
        batch = client.messages.batches.create(requests=entries)
        for _ in range(10):
            show.value("batch " + batch.id, f"{batch.processing_status}  {batch.request_counts.to_dict()}")
            if batch.processing_status == "ended":
                # .results() downloads the result file and yields one result per
                # line, in ANY order.
                return [line.to_dict() for line in client.messages.batches.results(batch.id)]
            time.sleep(3)
            batch = client.messages.batches.retrieve(batch.id)      # polling
        show.note(f"Still {batch.processing_status} after 30 seconds, which is normal: most batches finish "
                  "within an hour, the limit is 24 hours. Results stay downloadable for 29 days after "
                  "the batch was created. Collect "
                  f"them later with client.messages.batches.results('{batch.id}').")
    except anthropic.AnthropicError as error:       # the base class of every SDK error
        show.note(f"The batch call failed: {error}")
    return None


def choose_mode(work):
    """Pick a delivery mode for a workload. Returns (mode, reason). The questions
    are asked in this order on purpose: who is waiting comes first."""
    if work["person_waiting"]:
        return "streamed call", ("A person is watching. The total time is the same, but text that starts "
                                 "at once feels far quicker than a spinner.")
    many = work["requests"] > 1
    if many and work["answer_needed_within_hours"] >= 24 and work["batches_available"]:
        return "message batch", ("Nobody is waiting and a day is acceptable: half price, and no connection "
                                 "to keep open. Most batches finish within an hour, but only the 24-hour "
                                 "limit is certain.")
    if work["minutes_per_request"] >= 10:
        return "streamed call, read only the final message", (
            "Nobody reads the pieces, but one reply this long should not sit on a silent connection: "
            "networks drop idle connections, and the SDK raises ValueError for a non-streaming request "
            "whose max_tokens is large enough to run past about 10 minutes.")
    if many:
        return "plain calls, a few at a time", (
            "Bulk work that cannot wait a day, or a platform without batches. This is a loop over the "
            "ordinary endpoint, not a batch: full price, and your rate limits set the pace.")
    return "plain call", ("A short back-end step. No one sees partial text, so streaming adds code and "
                          "failure modes for no benefit.")


# Step 9: what the service desk shows while a tool call is still arriving. One
# short phrase per tool name, so the status line never leaks the raw tool name.
TOOL_STATUS = {"issue_refund": "Arranging your refund...",
               "find_booking": "Looking up your booking..."}


def watchdog(times, total_events, first_limit, idle_limit):
    """Replay simulated arrival times against two limits and say what happens.

    `first_limit` is how long to wait for the FIRST event after sending (None:
    these limits do not cover that wait). `idle_limit` is the longest allowed
    silence between two events once the stream has started. Any event resets the
    idle clock, a `ping` included: it proves the connection is alive. Returns
    (verdict, seconds after sending at which the verdict is reached)."""
    previous, allowed = 0.0, first_limit
    for arrival in times:
        if allowed is not None and arrival - previous > allowed:
            return "cut", previous + allowed
        previous, allowed = arrival, idle_limit
    if len(times) == total_events:
        return "complete", previous
    if allowed is None:
        return "not covered", None                  # nothing arrived and no first limit
    return "cut", previous + allowed                # silence after the last event


def main() -> None:
    show.title("Lesson 2.3: Streaming events, terminal events and when to batch instead")
    events = list(read_sse(DATA / "03_tool_ok.sse"))
    tickets = json.loads((DATA / "03_batch_tickets.json").read_text(encoding="utf-8"))
    workloads = json.loads((DATA / "03_workloads.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ 1 --
    show.step("1. Feel it first: text that arrives while it is being written")
    # STREAMING means the reply is delivered piece by piece as the model writes
    # it, instead of in one response at the end. `on_text` is the lab's hook for
    # that: it is called with each piece of text the moment it arrives.
    #   On Claude the lab uses the SDK helper, which you would write as:
    #       with client.messages.stream(model=..., max_tokens=..., messages=...) as stream:
    #           for text in stream.text_stream: ...
    #           final = stream.get_final_message()   # the whole reply, as a plain call returns it
    #   (`client.messages.create(..., stream=True)` gives the raw events of step 2
    #   instead, and assembles nothing for you.)
    #   On Ollama the pieces arrive as one JSON object per line and the last line
    #   says "done": true. Another wire format, the same two ideas: pieces, then
    #   an explicit end marker.
    question = [{"role": "user", "content":
                 "In two sentences, why should a bicycle chain be replaced before it is badly worn?"}]
    arrivals = []                                   # seconds after sending, one per piece
    started = time.perf_counter()

    def on_text(piece):
        arrivals.append(time.perf_counter() - started)
        print(piece, end="", flush=True)            # flush: show it now, do not wait for a full line

    reply = chat(question, max_tokens=300, on_text=on_text,
                 offline="A worn chain grinds down the teeth of the cassette and chainrings, so "
                         "replacing it early is far cheaper than replacing the whole drivetrain "
                         "later. A fresh chain also shifts more cleanly and is less likely to snap.")
    print("\n")
    show.value("pieces of text", len(arrivals))
    if arrivals:
        show.value("first text after", f"{arrivals[0]:.2f} s")
        show.value("complete after", f"{reply.seconds:.2f} s  (stop_reason={reply.stop_reason})")
    if current_provider() == "offline":
        show.note("Offline the pieces are cut from a script, so these times are not a measurement.")
    show.say("""
        Streaming does not make the reply finish sooner. It moves the moment the reader
        sees SOMETHING from "complete after" to "first text after".
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. On the wire: typed events, assembled by block index")
    # The trace below replays a recorded stream (data/03_tool_ok.sse, hand-written
    # in the documented format) through `assemble()` above. Read it next to that
    # function. The order is always: message_start, then for each content block a
    # start, some deltas and a stop, then one or more message_delta events, then
    # message_stop. `ping` events may appear anywhere in between. (This recording
    # has no citations. With them switched on, lesson 3.7, `citations_delta` events
    # arrive inside the text block they belong to, and `assemble()` collects them.)
    show.note("Replaying data/03_tool_ok.sse, a hand-written recording in the documented wire format.")
    message = assemble(events, trace=True)
    print()
    show.messages([{"role": "assistant", "content": message["content"]}])
    show.value("stop_reason", message["stop_reason"])
    show.value("usage", message["usage"])

    if current_provider() == "claude":
        # The same function on LIVE events. Each SDK event object becomes a plain
        # dict with .to_dict(), and the trace prints as the events arrive. The
        # Python SDK drops `ping` events before your loop sees them, so the live
        # trace shows none.
        import anthropic
        import httpx2                       # the SDK's own HTTP library, installed with it

        show.note("Live events from client.messages.create(..., stream=True):")
        try:
            stream = claude_client().messages.create(**claude_request(question, max_tokens=300), stream=True)
            live = assemble((event.to_dict() for event in stream), trace=True)
            show.value("live stop_reason", live.get("stop_reason"))
        except (anthropic.APIError, httpx2.TransportError, StreamBroken) as error:
            # Two ways a live stream fails, and how the SDK reports each:
            # * An `error` event never reaches your loop. The SDK ends the stream
            #   and raises anthropic.APIStatusError. Its status is the stream's 200
            #   (or unset), so branch on error.type (e.g. "overloaded_error"), never
            #   on the status code.
            # * A connection that drops or stalls sends no event at all. The errors
            #   page lists httpx2.TransportError for it, which is NOT an
            #   anthropic.APIError. The SDK installed when this was written (2.20.0)
            #   raises anthropic.APIConnectionError instead (its subclass
            #   APITimeoutError for a stall), which is one.
            # Catch both, so the handler works whichever your version raises.
            show.note(f"The live stream failed: {error}")
    else:
        show.note("With --provider claude this step also feeds live API events to the same function.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. The stream stops early: act on nothing that did not close")
    # Simulate a lost connection by dropping the last four events of the
    # recording: the final JSON fragment, content_block_stop, message_delta and
    # message_stop. No exception, no error event: the events simply end.
    cut_events = events[:-4]
    history = [{"role": "user", "content": "I was charged twice for order SO-2291. Please fix it."}]

    # THE DEFECT. "The loop ended, so the reply is complete" plus a tolerant JSON
    # parser. The open tool call ended in `"amount_eur": 4`: the full value was
    # 45.0, but the API sends even a finished value in several chunks and the cut
    # fell between two of them. Closing the brace turns that into a valid object.
    partial = assemble(cut_events, trust_end_of_stream=True)
    call = tool_call_in(partial)
    if call is None:
        show.value("buggy reader", "holds no tool call yet, but still treats the reply as complete")
    else:
        show.value("buggy reader would run", f"{call['name']}({json.dumps(call['input'])})")
        show.value("schema check", schema_problems(call["input"])
                   or f"passes: {call['input']['amount_eur']} is a perfectly valid amount")
    show.value("stop_reason", f"{json.dumps(partial.get('stop_reason'))}  <- the only clue: message_delta never came")
    # Second half of the defect: the half-written turn is saved to the history.
    # The user then asks again ("Hello? Did the refund go through?"), a plain
    # text message. The saved turn holds a tool call, and the API requires the
    # very next message to answer every tool call with a tool_result (lesson
    # 2.2). So the next request is rejected for a NEW reason, which hides the
    # original network fault from whoever reads the logs.
    unanswered = [block["id"] for block in partial["content"] if block["type"] == "tool_use"]
    if unanswered:
        show.value("if saved to history", f"the next request has tool calls with no tool_result: {unanswered}")
    else:
        show.value("if saved to history", "a half-written answer is stored as if it were whole")
    # (A tool flagged `eager_input_streaming: true` makes this trap wider: the API
    # then streams tool input without buffering or validating it first, so a
    # cut-off or malformed input is yours to catch. Validate the parsed input and
    # refuse to run a tool when stop_reason is "max_tokens".)

    # THE FIX. No message_stop means no turn: keep nothing, save nothing, and
    # send the same request again from the last complete turn.
    try:
        assemble(cut_events)
    except StreamBroken as broken:
        show.value("careful reader", f"StreamBroken({broken})")
        show.value("history", f"unchanged, {len(history)} message: ready to retry")
    retried = assemble(events)                      # the retry; here, the full recording
    call = tool_call_in(retried)
    # Even a complete turn is checked before a tool runs: the stop reason must be
    # "tool_use" and the input must fit the tool's schema.
    if call and retried["stop_reason"] == "tool_use" and not schema_problems(call["input"]):
        history.append({"role": "assistant", "content": retried["content"]})
        show.value("after the retry", f"safe to run {call['name']}({json.dumps(call['input'])})")

    # ------------------------------------------------------------------ 4 --
    show.step("4. An error event after HTTP 200, and the one thing you can resume")
    # Once a stream has started, the HTTP status has already been sent as 200.
    # A later failure (here: the service is overloaded) arrives as an `error`
    # EVENT. The SDK does not retry it. What happens next is your decision;
    # lesson 2.5 covers which error types are worth another attempt.
    booking = "Confirm my booking: wheel truing on Thursday, drop-off before 9:00, ready by 17:00 the same day."
    received = ""
    try:
        assemble(read_sse(DATA / "03_error_mid_stream.sse"))
    except StreamBroken as broken:
        received = broken.partial_text
        show.value("error type", broken.error_type)
        show.value("text received so far", received)
    # WHAT CAN BE RESUMED? Only text. A half-received tool call or thinking block
    # cannot be completed and is thrown away. For text there are two honest
    # choices: discard it and repeat the request, or keep it and ask for the rest.
    # The streaming docs give two forms of the second choice. For Claude 4.6 and
    # later models (the current generation) it is a USER message that quotes the
    # partial text and asks the model to continue. For Claude 4.5 and earlier it
    # was the partial text placed as the start of an assistant message, a
    # "prefill" that Claude 4.6 and later models reject with a 400.
    resume = [{"role": "user", "content":
               f"{booking}\n\nYour previous response was interrupted and ended with:\n"
               f"<previous_response>{received}</previous_response>\n"
               "Continue from exactly where it left off. Write only the missing words."}]
    show.messages(resume)
    rest = chat(resume, max_tokens=300, offline=" collect it any time after 17:00 the same day.")
    show.reply(rest, label="continuation")
    show.note("Show the user the received text plus the continuation, and save the turn only once it is "
              "whole. A small local model may write more than the missing words; the request shape is "
              "the point here.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. A batch: many requests, one custom_id each, answers later")
    # The MESSAGE BATCHES API takes up to 100,000 requests (or 256 MB) in one
    # submission, processes them in the background at 50% of the normal price,
    # and gives you a result file when it is done. No stream, no open connection.
    # A few Messages parameters are refused inside a batch, among them `stream`,
    # `speed`, `fallbacks`, `max_tokens: 0` and the async-tool fields; the batch
    # docs keep the current list. A batch is scoped to the workspace it was
    # created in.
    # (The shared system prompt is the kind of prefix prompt caching can discount
    # further, lesson 1.7. In a batch, cache hits are best effort, and the docs
    # suggest the 1-hour cache lifetime because a batch can outlive 5 minutes.)
    entries = [batch_entry(ticket) for ticket in tickets]
    show.data(entries[0], "One entry (the others differ in custom_id and text; ticket-0004 also "
                          "carries the planted mistake)")
    # The docs require each custom_id to be unique within the batch and 1 to 64
    # characters long, using only letters, digits, hyphens and underscores.
    ids = [entry["custom_id"] for entry in entries]
    well_formed = all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", custom_id) for custom_id in ids)
    show.value("custom_ids", f"{len(ids)} ids, unique={len(set(ids)) == len(ids)}, well formed={well_formed}")

    # LIFECYCLE. Creating a batch returns at once with processing_status
    # "in_progress". You poll until it reads "ended" ("canceling" appears in
    # between if you cancel). The per-result counts stay at zero until the end.
    show.note("No batch service here: the simulator answers one entry at a time (see simulate_batch).")
    show.value("after create", f'processing_status="in_progress"  request_counts.processing={len(entries)}')
    results = simulate_batch(entries, Script(["billing", "booking", "repair", "billing"]))
    counts = {}
    for line in results:
        counts[line["result"]["type"]] = counts.get(line["result"]["type"], 0) + 1
    show.value("after the last poll", f'processing_status="ended"  request_counts={counts}')
    show.value("result file order", [line["custom_id"][-4:] for line in results])

    # ------------------------------------------------------------------ 6 --
    show.step("6. Match results by custom_id, never by position")
    # Results come back in ANY order, and some requests have no answer at all.
    # Pairing "first request with first result" therefore files answers under
    # the wrong tickets, silently. Build a lookup by custom_id instead.
    by_id = {line["custom_id"]: line["result"] for line in results}
    rows = []
    for position, ticket in enumerate(tickets):
        wrong = results[position]                   # THE DEFECT: matched by position
        right = by_id.get(ticket["custom_id"], {"type": "missing"})
        rows.append([ticket["custom_id"], ticket["text"][:26] + "..",
                     f"{outcome_text(wrong['result'])} (is {wrong['custom_id'][-4:]}'s)", outcome_text(right)])
    show.table(rows, ["request", "ticket", "by position (THE DEFECT)", "by custom_id"])
    print()

    # FOUR RESULT TYPES, and what each one asks of you. Only "succeeded" is billed.
    #   succeeded  use result.message (still check its stop_reason)
    #   errored    read result.error.error.type: "invalid_request_error" means the
    #              request itself is wrong, so fix it before resending; any other
    #              type was the service's fault, so resend as it is
    #   expired    not reached within 24 hours: resend as it is
    #   canceled   you canceled the batch first: resend if you still want it
    # Resend each one once, in a new batch and under the same custom_id, so your
    # own records can tell a retry from a new request. Lesson 10.3 splits a large job into
    # batches against a deadline and handles a batch that fails in part; lesson
    # 14.1 prices the resubmissions.
    resend = []
    for entry in entries:
        result = by_id.get(entry["custom_id"], {"type": "missing"})
        if result["type"] == "succeeded":
            continue
        params = dict(entry["params"])
        action = "resend unchanged"
        if result["type"] == "errored" and result["error"]["error"]["type"] == "invalid_request_error":
            params.pop("temperature", None)         # the fix for the planted mistake
            action = "fixed (temperature removed), then resend"
        resend.append({"custom_id": entry["custom_id"], "params": params})
        show.value(entry["custom_id"], f"{result['type']} -> {action}")

    # WHAT THE DISCOUNT IS WORTH. Arithmetic on this run's token counts at list
    # prices (lab/pricing.py, a dated snapshot): an illustration, not a quote.
    # Lesson 1.6 weighs this discount against the other ways to cut a bill.
    model = claude_model() if claude_model() in pricing.MODELS else "claude-opus-5-5"
    done = [r["message"]["usage"] for r in by_id.values() if r["type"] == "succeeded"]
    if done:
        tokens_in = sum(usage.get("input_tokens", 0) for usage in done) / len(done)
        tokens_out = sum(usage.get("output_tokens", 0) for usage in done) / len(done)
        nightly = 40_000                            # the nightly job of step 8
        standard = pricing.cost_usd(model, input_tokens=tokens_in, output_tokens=tokens_out) * nightly
        batched = pricing.cost_usd(model, input_tokens=tokens_in, output_tokens=tokens_out, batch=True) * nightly
        show.value("average ticket", f"{tokens_in:.0f} tokens in, {tokens_out:.0f} out (as counted by this back end)")
        show.value(f"{nightly:,} tickets a night", f"${standard:,.2f} as plain calls, ${batched:,.2f} as a batch")
        show.note(f"Arithmetic at {model} list prices as recorded in {pricing.PRICE_SNAPSHOT}: "
                  "an illustration, not a quote.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Dry-run one request shape, then send the batch")
    # The errored ticket cost a whole batch cycle to discover, because a batch
    # checks each entry's `params` only while processing. The cure is cheap: send
    # ONE entry's params as an ordinary Messages call first. A bad shape then
    # fails in a second instead of hours later.
    first_id, first = resend[0]["custom_id"], resend[0]["params"]
    if current_provider() == "claude":
        # Send `params` UNCHANGED with client.messages.create(**params). Going
        # through chat() instead would rebuild the request (the lab may add
        # fields of its own), so it would not test the shape the batch will send.
        import anthropic

        try:
            checked = claude_client().messages.create(**first)
            show.value(f"dry run of {first_id}", f"accepted (stop_reason={checked.stop_reason}): safe to batch")
        except anthropic.APIStatusError as error:
            show.value(f"dry run of {first_id}", f"rejected at once, HTTP {error.status_code}: fix it before batching")
    else:
        dry_run = chat(first["messages"], system=first["system"], max_tokens=first["max_tokens"], offline="parts")
        show.reply(dry_run, label=f"dry run of {first_id}")
        show.note("Only the Claude API can accept or reject a request's shape: with --provider claude "
                  "this dry run sends the params exactly as the batch would.")

    # A real batch is asynchronous and billed, so the lesson asks before sending
    # one. (Set LAB_BATCH_LIVE=1 to answer yes in advance for an unattended run.)
    real = None
    if current_provider() == "claude" and (
            os.environ.get("LAB_BATCH_LIVE") == "1"
            or show.confirm(f"Send a real batch of {len(resend)} small requests to Claude?")):
        real = run_real_batch(resend)
    if real is not None:
        for line in real:                           # by custom_id and by type, as in step 6
            show.value(line["custom_id"], outcome_text(line["result"]))
    else:
        print("  The three calls a real batch takes, with `resend` from step 6 as the entries:")
        print("      batch = client.messages.batches.create(requests=resend)")
        print("      batch = client.messages.batches.retrieve(batch.id)    # repeat until")
        print('                                                            # processing_status == "ended"')
        print("      for line in client.messages.batches.results(batch.id): ...")
        # expires_at is always 24 hours after created_at: the processing limit.
        # ended_at and results_url stay null until processing has ended.
        show.data({"id": "msgbatch_EXAMPLE", "type": "message_batch", "processing_status": "in_progress",
                   "request_counts": {"processing": len(resend), "succeeded": 0, "errored": 0,
                                      "canceled": 0, "expired": 0},
                   "created_at": "2026-01-01T02:00:00Z", "expires_at": "2026-01-02T02:00:00Z",
                   "ended_at": None, "cancel_initiated_at": None, "archived_at": None,
                   "results_url": None},
                  "Recorded example of what create returns (illustrative, not a measurement)")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Streamed call, plain call or batch?")
    # One question decides most cases: IS ANYONE WAITING? Real time (streamed or
    # plain) and batch never compete for the same request. Not every platform
    # that serves Claude offers the Message Batches API: when this was written the
    # documentation listed it for the Claude API, Claude Platform on AWS and the
    # Anthropic-managed offering on Google Cloud, and not for Amazon Bedrock,
    # Vertex AI (the Google-managed offering) or Microsoft Foundry. Check the
    # current availability table before you plan around the discount.
    for work in workloads:
        mode, reason = choose_mode(work)
        print(f"  {work['name']}")
        print(f"      -> {mode}")
        show.note(reason)

    # A workload with a bulk part and an urgent part (a nightly run plus a trickle
    # of urgent tickets) is two workloads: split it by deadline and ask the
    # questions above for each half. Lesson 10.3 sizes that split against a
    # deadline; lesson 14.1 prices it, resubmissions included.
    show.note("A workload with a bulk part and an urgent part is two workloads: split it by deadline. "
              "Lesson 10.3 sizes the split and lesson 14.1 prices it.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. A stream that goes quiet: two watchdog limits and a status line")
    # Step 3 met a stream that ENDS early. Worse is a stream that simply goes
    # quiet: the connection stays open, no error arrives, and the person at the
    # service desk watches a cursor that never moves. A WATCHDOG is a timer that
    # cuts such a stream so your code can retry. It needs two limits, because
    # two different waits can go wrong:
    #   * the wait for the FIRST event: queueing plus reading the prompt;
    #   * the SILENCE between two events once the stream runs. Thinking can be
    #     a long quiet stretch: with thinking display "omitted" (the default on
    #     current models) a thinking block streams one empty thinking_delta and
    #     then its signature, with no thinking text in between. A tool input can
    #     be quiet too: by default the API holds each value back until it is whole.
    # The traces are SIMULATED arrival times for the events of 03_tool_ok.sse.
    timings = json.loads((DATA / "03_stream_timings.json").read_text(encoding="utf-8"))
    traces = {name: times for name, times in timings.items() if not name.startswith("_")}

    # Set the idle limit from HEALTHY traffic, never from a guess: take the
    # longest quiet gap seen in streams that finished, and add a margin. A limit
    # below that gap cuts healthy replies (the "tight" column below) and every
    # cut becomes a paid retry. In your own system record the LONGEST gap of each
    # finished stream and take a high percentile of those, over thousands of
    # streams. Do not pool all gaps: a reply has hundreds of tiny ones, so even
    # their 99th percentile would still cut many healthy replies.
    # (Measure the gaps your own loop sees. The Python SDK drops `ping` events, so
    # a timer around its event loop is not reset by them.)
    def gaps(times):                                # silences AFTER the first event
        return [later - earlier for earlier, later in zip(times, times[1:])]

    healthy_gap = max(max(gaps(traces[name])) for name in ("healthy", "long_thinking"))
    # The first limit is a round guess here, because both healthy traces start at
    # 0.35 s. Set yours the same way, from recorded waits for the first event.
    first_limit, tight_idle = 10.0, 5.0
    idle_limit = float(math.ceil(healthy_gap * 1.5))    # half as much again, rounded up
    sdk_idle = 300.0                                # the Python SDK's default, see below
    show.note("Each trace below replays simulated arrival times. Columns 4 to 6 show what happens under "
              "the Python SDK's default idle limit alone, then under two watchdogs (first event / gap).")
    show.value("longest healthy gap", f"{healthy_gap:.1f} s, times 1.5 -> idle limit {idle_limit:.0f} s")
    text_at = next(i for i, e in enumerate(events) if e.get("delta", {}).get("type") == "text_delta")

    def verdict(times, first, idle):
        outcome, at = watchdog(times, len(traces["healthy"]), first, idle)
        return outcome if at is None else f"{outcome} at {at:.1f} s"

    rows = []
    for name, times in traces.items():
        rows.append([name, f"{max(gaps(times)):.1f} s" if times else "-",
                     f"{times[text_at]:.2f} s" if len(times) > text_at else "never",
                     verdict(times, None, sdk_idle), verdict(times, first_limit, tight_idle),
                     verdict(times, first_limit, idle_limit)])
    show.table(rows, ["trace (simulated)", "longest gap", "first text",
                      "SDK idle 300 s only", f"{first_limit:.0f} s / {tight_idle:.0f} s (tight)",
                      f"{first_limit:.0f} s / {idle_limit:.0f} s"])
    # Read the columns. With only the SDK's idle limit the stalled reply holds
    # the customer for five minutes more, and a reply that never starts is not
    # covered: that limit is documented for a stream that HAS started. The tight
    # watchdog catches both quickly but also cuts the healthy long_thinking reply.
    # An idle limit taken from healthy gaps catches the two bad traces and leaves
    # both good ones alone.
    show.note(f"The {tight_idle:.0f} s limit cuts long_thinking, which was healthy. The {idle_limit:.0f} s limit "
              "cuts only the two bad traces, and the stalled one minutes earlier than the default.")
    # After a cut, do what step 3 does: discard the partial turn, and send the
    # same request again from the last complete turn (step 4 if you keep text).
    # Retrying every stall can add load to a service that is already slow:
    # lesson 10.1 adds the retry budget and circuit breaker this step lacks.

    # TIME TO FIRST TEXT AND THE STATUS LINE. Replay the healthy trace with its
    # times. Time to first token (TTFT) ends at the first token of the reply, which
    # can be thinking. A reader feels the time to the first visible TEXT, so that
    # is what is held against the target here. Total time is when the turn may be
    # committed.
    # When a tool_use block OPENS, its name is already known, so the desk can show
    # a plain-language status at once, before the input is whole. The tool
    # still runs only after message_stop (step 3).
    healthy = traces["healthy"]
    for event, at in zip(events, healthy):
        block = event.get("content_block") or {}
        if event.get("type") == "content_block_start" and block.get("type") == "thinking":
            thinking_from = at
        elif event.get("type") == "content_block_stop" and event["index"] == 0:
            thinking_took = at - thinking_from
        elif block.get("type") == "tool_use":
            status_at = at
            print(f"  [{at:5.2f} s] status line: {TOOL_STATUS.get(block['name'], 'Working on it...')}")
        elif event.get("type") == "content_block_stop" and event["index"] == 2:
            print(f"  [{at:5.2f} s] tool input complete ({at - status_at:.2f} s after the status line)")
    target = 2.0                                    # a stated goal for first visible text
    first_text = healthy[text_at]
    show.value("first text", f"{first_text:.2f} s against a target of {target:.1f} s "
                             f"({'met' if first_text <= target else 'missed'}; thinking took {thinking_took:.2f} s)")
    show.value("total", f"{healthy[-1]:.2f} s  (message_stop: the turn may be committed)")
    show.note("Simulated times. Lesson 14.4 splits a real latency budget and ranks the levers for "
              "time to first text; measure first text and total on your own traffic.")

    # IN THE PRODUCT. The Python SDK page documents a built-in idle limit: a
    # stream that has started fails after 5 minutes with no data by default, and
    # `client.with_options(timeout=...)` on the streaming request changes it
    # (None for no limit). Passing your idle limit there is the simplest fix. The
    # page does not say what bounds the wait before the stream starts, so test
    # that wait. Step 2 shows which exception classes to catch.
    # A watchdog of your own adds a separate limit for the first event. A plain
    # `for event in stream` loop cannot be one: it is blocked exactly while
    # nothing arrives. With the async client, put each read inside
    # asyncio.wait_for(..., limit) and close the stream when it times out.
    show.data({"python_sdk_stream_idle_default_s": sdk_idle,
               "change_it": f"client.with_options(timeout={idle_limit:.0f}).messages.stream(...)",
               "your_watchdog": {"first_event_s": first_limit, "idle_s": idle_limit}},
              "Where each limit lives")

    show.takeaways([
        "Buffer by block index, parse a tool call at content_block_stop, commit the turn at "
        "message_stop. The end of the event loop proves nothing.",
        "stop_reason arrives in message_delta, and its usage counts are cumulative: replace, never add.",
        "A stream can fail after HTTP 200, as an error event or as silence. The SDK does not retry "
        "it; your code decides. Only text can be resumed; tool calls and thinking cannot. Catch "
        "silence with a watchdog: one limit for the first event, one for gaps, set from healthy traffic.",
        "Ignore ping and unknown event types instead of crashing on them.",
        "Ask whether anyone is waiting. Yes: a streamed or plain call. No, and a day is fine: a "
        "batch at half price. A loop over the ordinary endpoint is not a batch.",
        "In a batch, custom_id is the only reliable link between a request and its result, and a "
        "bad request shape only shows when the batch ends: dry-run one entry first.",
    ])

    # TRY THIS
    # --------
    # 1. In step 3 change `events[:-4]` to `events[:-5]` and to `events[:-2]`. What
    #    does the buggy reader run now? Does the careful reader ever commit?
    # 2. In data/03_tool_ok.sse, rename the made-up `usage_forecast` event and add
    #    another `ping`. The trace should change and the assembled message should not.
    #    (Step 9 pairs events with times by position, so its times shift a little.)
    # 3. Change the seed in `random.Random(13)` inside simulate_batch. Some seeds put
    #    a result in its own position by luck, which is how the position defect
    #    survives a quick test. The custom_id column never changes.
    # 4. In data/03_workloads.json set "answer_needed_within_hours" of the nightly
    #    job to 6 and read the new recommendation and its reason. (With
    #    --provider claude, also try the step 7 dry run on entries[3]["params"],
    #    the unfixed entry: the API rejects it with a 400 in a second.)


if __name__ == "__main__":
    run_lesson(main)
