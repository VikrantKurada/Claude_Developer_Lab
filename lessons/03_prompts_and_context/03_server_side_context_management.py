"""
Lesson 3.3: Let the API manage the window - context editing and compaction requests, exactly

WHAT YOU WILL LEARN
-------------------
* The exact Claude API request for four server-side features, and the beta
  header each one needs:
      TOOL-RESULT CLEARING   blank old tool results by rule
      THINKING CLEARING      drop old reasoning blocks by rule
      THRESHOLD COMPACTION   summarise automatically when the input gets large
      ON-DEMAND COMPACTION   summarise when your code asks for it
* What comes back and what your code must do with it: `applied_edits`, the
  `compaction` block, the "compaction" stop reason and `usage.iterations`.
* The mistakes that raise no error: a summary dropped by appending only text,
  a bill read from the wrong usage field, a cache rewritten on every turn.

WHY IT MATTERS
--------------
Lesson 3.2 pruned and compacted a history in your own code. That works on any
model, but on the newest Claude models (those with "preserved thinking", such
as Claude Opus 5.5) every reasoning ("thinking") block is tied to the exact
conversation that produced it, so rewriting earlier messages yourself can cost
the model its earlier reasoning or get the request refused. The server-side
versions do not count as edits. With context editing and threshold compaction
you keep sending the history you have, and the API changes only the copy the
model reads; with on-demand compaction the signed summary block marks the one
place where the conversation is allowed to restart. For a product
that runs for hours (a support desk, a coding agent) these features are how
the session stays inside the window. Each has a quiet failure that shows up
later as "the agent forgot the refund" or "the invoice is higher than our
dashboard".

HOW TO RUN
----------
    python run.py 3.3                    simulated server, summary written by your local model
    python run.py 3.3 --offline          simulated server, scripted summary, same output every run
    python run.py 3.3 --provider claude  sends the real requests (four small calls, a few cents)

WORDS USED
----------
context editing   the API removes content from the prompt by rule before the
                  model reads it. Nothing is summarised.
compaction        the API replaces older turns with a summary the model writes.
edit              one entry in `context_management.edits`: a rule the server applies.
trigger           the size at which an edit starts to act.
compaction block  a content block {"type": "compaction", ...} that holds the summary.
signature         an opaque string on an on-demand compaction block. Send it back
                  unchanged: the API refuses a block that was altered.
beta header      an opt-in name sent with a request to switch on a feature that
                  is not yet part of the stable API (`betas=[...]` in the SDK).
view              this lesson's word for the edited copy of the prompt that the
                  model reads. Your own history is never changed by the server.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import textwrap  # noqa: E402

from lab import (SetupError, chat, claude_client, claude_model, claude_request,  # noqa: E402
                 current_provider, estimate_tokens, pricing, run_lesson, show, text_of)

DATA = Path(__file__).resolve().parent / "data"

# The summary step sends the whole transcript to the local model. A local model
# is often run with a small context window, so we ask Ollama for 8,192 tokens.
# The claude back end never sends this entry: on Claude the window is a property
# of the model, not a request option.
LOCAL = {"ollama": {"options": {"num_ctx": 8192}}}

# Each feature is switched on by a `type` value, and each type belongs to ONE
# beta header. Sending a clearing edit with a compaction header (or the other
# way round) is a common slip, so this lesson never types a header by hand:
# claude_extra() below looks it up here.
BETA_FOR = {
    "clear_tool_uses_20250919": "context-management-2025-06-27",   # context editing
    "clear_thinking_20251015": "context-management-2025-06-27",    # context editing
    "compact_20260112": "compact-2026-01-12",                      # threshold compaction
    "summarize": "compact-2026-09-04",                             # on-demand compaction
}

# EDIT 1: TOOL-RESULT CLEARING. Every field except `type` is optional.
CLEAR_TOOL_RESULTS = {
    "type": "clear_tool_uses_20250919",
    # WHEN to act. Counted in "input_tokens" (size of the prompt) or "tool_uses"
    # (number of tool calls in it). Default: 100,000 input tokens.
    "trigger": {"type": "input_tokens", "value": 30_000},
    # How many of the NEWEST tool calls keep their results. The oldest are
    # cleared first. Default: 3.
    "keep": {"type": "tool_uses", "value": 3},
    # Do nothing unless at least this many tokens can be cleared. Every clear
    # breaks the cached prompt (step 8), so a small clear can cost more than it
    # saves. Default: no minimum.
    "clear_at_least": {"type": "input_tokens", "value": 5_000},
    # Tools whose calls and results are never cleared. Use it for output that
    # guides the whole task; here, the policy text.
    "exclude_tools": ["search_policy"],
    # False (the default) blanks only the RESULT and leaves the call visible, so
    # the model still knows which tool it ran and with what input. True also
    # clears the call's input.
    "clear_tool_inputs": False,
}
# The recorded session is far too small to reach 30,000 tokens. This is the
# same edit at lab scale: act after 5 tool calls, and clear at least 500 tokens.
LAB_CLEAR = {**CLEAR_TOOL_RESULTS, "trigger": {"type": "tool_uses", "value": 5},
             "clear_at_least": {"type": "input_tokens", "value": 500}}

# EDIT 2: THINKING CLEARING. `keep` is {"type": "thinking_turns", "value": N}
# (N > 0: the thinking of the N most recent turns stays; the turn in progress
# counts as one of them) or the string "all".
CLEAR_THINKING = {"type": "clear_thinking_20251015", "keep": {"type": "thinking_turns", "value": 2}}

# The summarisation prompt. It REPLACES the API's default prompt, it is not
# added to it. So it must say everything: what the summary is for, what must
# survive word for word, and (because the summariser can see the tool
# definitions) that no tool may be called.
INSTRUCTIONS = (
    "Summarise this service desk conversation in under 150 words so that a colleague can continue "
    "the case without the transcript. Keep exactly as written: every order id, repair ticket id "
    "and carrier claim number; every decision already made, with its amount; every tool error and "
    "how it was resolved; and any customer question not answered yet. Do not call any tools; "
    "reply with the summary text only."
)

# EDIT 3: THRESHOLD COMPACTION. One entry on your ORDINARY requests.
COMPACT_AT_THRESHOLD = {
    "type": "compact_20260112",
    # Default 150,000 input tokens. The API refuses a value below 50,000.
    "trigger": {"type": "input_tokens", "value": 50_000},
    "instructions": INSTRUCTIONS,
    # A third option, "pause_after_compaction": True, stops the response right
    # after the summary (stop_reason "compaction") so your code can add content
    # before the model continues. Default False: summary and reply arrive together.
}
LAB_TRIGGER = 2_000    # the simulator's stand-in for 50,000, so our small session reaches it

# ON-DEMAND COMPACTION is not an edit. It is a top-level request field, and it
# cannot share a request with `context_management`: a request asks for a
# summary OR carries edits. `instructions` may be up to 16,384 characters.
COMPACT_NOW = {"type": "summarize", "instructions": INSTRUCTIONS}

# The memory tool: a client-side tool with a fixed name and type. Claude asks
# for file operations under /memories and YOUR code carries them out, so what
# is written there outlives the conversation (step 3 says why it sits here).
MEMORY_TOOL = {"type": "memory_20250818", "name": "memory"}

# What the SIMULATOR writes in place of a cleared result. The real API inserts
# placeholder text of its own; its exact wording is not documented.
PLACEHOLDER = "[tool result cleared by the lab simulator]"

# Scripted model texts for the offline back end, and the fallback when a model
# returns no usable summary. SCRIPTED_LINE answers the follow-up question in step 6.
SCRIPTED_SUMMARY = (
    "Case: order LC-51907 (rear rim cracked in transit) and repair ticket RT-4410.\n"
    "Decisions: refund of 165.00 EUR for the rear rim approved under carrier claim NLF-CLM-80342; "
    "it returns to the Visa card ending 4471 in 3 to 5 working days; the customer keeps the cracked "
    "rim until the carrier releases it.\n"
    "Repair: RT-4410 waits for a replacement rim due Friday; the wheel is promised for Monday. The "
    "front wheel was inspected and is safe to ride.\n"
    "Tool error: get_repair_status failed when given the order id; it needs ticket id RT-4410.\n"
    "Shipping: 9.50 EUR standard was charged, not express. Open questions: none.")
SCRIPTED_REPLY = ("Your refund is 165.00 EUR under carrier claim NLF-CLM-80342, and repair RT-4410 "
                  "has your rear wheel promised for Monday.")
SCRIPTED_LINE = "Refund 165.00 EUR, claim NLF-CLM-80342; rear wheel (RT-4410) ready Monday."


# --------------------------------------------------------------------------- #
# Building, printing and sending the Claude requests
# --------------------------------------------------------------------------- #

def claude_extra(edits=None, compaction=None, carries_signed_block=False) -> dict:
    """The Claude-only fields of a request, for chat()/claude_request(extra=...).
    The beta headers are DERIVED from what the request asks for."""
    fields, betas = {}, set()
    if edits:
        fields["context_management"] = {"edits": edits}
        betas.update(BETA_FOR[edit["type"]] for edit in edits)
    if compaction:
        fields["compaction"] = compaction
        betas.add(BETA_FOR[compaction["type"]])
    if carries_signed_block:
        # Every LATER request that carries an on-demand block needs the header too.
        betas.add(BETA_FOR["summarize"])
    fields["betas"] = sorted(betas)
    return {"claude": fields}


def show_request(label: str, kwargs: dict) -> None:
    """Print a request as the SDK call you would type. Long values are named
    instead of printed: the history, the system prompt, the tool definitions and
    INSTRUCTIONS. What is SENT is always `kwargs` itself, unshortened."""
    named = {"messages": f"<{len(kwargs['messages'])} messages: the history, sent in full>",
             "system": "<the system prompt>",
             "tools": "<" + ", ".join(tool["name"] for tool in kwargs.get("tools", [])) + ">"}
    lines = [f"  {label}:", "    client.beta.messages.create("]
    for key, value in kwargs.items():
        if key == "context_management":          # one edit per group, one field per line
            lines.append("        context_management={'edits': [")
            for edit in value["edits"]:
                fields = [f"{name!r}: {setting!r}" for name, setting in edit.items()]
                for number, field in enumerate(fields):
                    opening = "{" if number == 0 else " "
                    closing = "}," if number == len(fields) - 1 else ","
                    lines.append("            " + opening + field + closing)
            lines.append("        ]},")
        else:
            lines.append(f"        {key}={named.get(key, repr(value))},")
    lines.append("    )")
    for line in lines:
        print(line.replace(repr(INSTRUCTIONS), "INSTRUCTIONS"))


def show_text(text: str) -> None:
    """Print a model's text in full, wrapped, keeping its own line breaks."""
    for line in text.splitlines() or [""]:
        print(textwrap.fill(line, show.WIDTH, initial_indent="    ", subsequent_indent="    ",
                            break_on_hyphens=False) or "    ")


def ask_claude(kwargs: dict, count_only: bool = False) -> dict | None:
    """Send `kwargs` (exactly what claude_request() built and the lesson printed)
    to the Claude API. Returns the response as a plain dict, or None when the API
    refuses the request. Only called on the claude back end.

    chat() wraps ordinary turns. These calls need a response field it does not
    surface (`context_management`) and one request that returns no reply, so they
    use the SDK client directly. Beta features live under `client.beta.messages`.
    to_dict() leaves out fields the API did not send, which matters for a
    compaction block: sent back with extra null fields, it is rejected."""
    import anthropic                     # only needed on this branch

    try:
        if count_only:                   # count_tokens takes the same fields, minus max_tokens
            counted = {key: value for key, value in kwargs.items() if key != "max_tokens"}
            return claude_client().beta.messages.count_tokens(**counted).to_dict()
        return claude_client().beta.messages.create(**kwargs).to_dict()
    except anthropic.APIStatusError as error:
        if error.status_code in (401, 403):
            raise SetupError(f"Claude rejected the credentials: {error.message}\n"
                             "  Stay local:  python run.py 3.3") from None
        # A beta feature may be missing on your model or cloud platform, and a
        # value may be out of range. Say so and let the lesson carry on.
        show.note(f"The API refused this request (status {error.status_code}): {error.message}")
        show.note("The lesson continues with the simulator.")
        return None
    except anthropic.APIConnectionError as error:
        raise SetupError(f"Could not reach the Claude API: {error}\n"
                         "  Stay local:  python run.py 3.3") from None
    except TypeError as error:
        # The SDK raises TypeError when it finds no credentials at all. Any other
        # TypeError is a bug in the request code, so it is not hidden.
        if "auth" not in str(error).lower() and "api_key" not in str(error).lower():
            raise
        raise SetupError("No Claude credentials were found.\n"
                         "  Stay local:  python run.py 3.3") from None


# --------------------------------------------------------------------------- #
# A small simulator of what the server does (documented behaviour only)
# --------------------------------------------------------------------------- #

def blocks_of(message: dict) -> list[dict]:
    """A message's content as a list of blocks (a plain string is one text block)."""
    content = message["content"]
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def request_tokens(messages: list[dict], system: str = "", tools: list | None = None) -> int:
    """ESTIMATED input tokens of a request (about 4 characters per token). Good
    for comparing before with after; only the API's own counter is exact."""
    return estimate_tokens(system + json.dumps(tools or []) + json.dumps([m["content"] for m in messages]))


def simulate_clear_tool_uses(messages, edit, system, tools) -> tuple[list[dict], list[dict]]:
    """Apply one clear_tool_uses edit the way the API documents it.
    Returns (view, applied_edits): the copy the model would read, and the report
    the API puts in `response.context_management.applied_edits`.
    `messages` itself is never touched: the server edits a copy on every request."""
    trigger = edit.get("trigger", {"type": "input_tokens", "value": 100_000})
    keep = edit.get("keep", {"type": "tool_uses", "value": 3})["value"]
    calls = [b for m in messages for b in blocks_of(m) if b["type"] == "tool_use"]   # oldest first
    measured = len(calls) if trigger["type"] == "tool_uses" else request_tokens(messages, system, tools)
    if measured <= trigger["value"]:
        return copy.deepcopy(messages), []                  # below the trigger: nothing happens
    # Candidates: everything except the newest `keep` calls and the excluded tools.
    # (In our session the excluded calls are old ones. How `keep` counts an
    # excluded call that is also recent is not something to guess: test it.)
    old = calls[:-keep] if keep else calls
    clear_ids = {call["id"] for call in old if call["name"] not in edit.get("exclude_tools", [])}
    view, cleared_tokens = copy.deepcopy(messages), 0
    for message in view:
        for block in blocks_of(message):
            if block["type"] == "tool_result" and block["tool_use_id"] in clear_ids:
                cleared_tokens += estimate_tokens(text_of(block["content"])) - estimate_tokens(PLACEHOLDER)
                block["content"] = PLACEHOLDER              # the pair tool_use/tool_result stays intact
            elif block["type"] == "tool_use" and block["id"] in clear_ids and edit.get("clear_tool_inputs"):
                cleared_tokens += estimate_tokens(json.dumps(block["input"]))
                block["input"] = {}
    # clear_at_least: if the clear would remove less than this, the strategy is
    # not applied at all and the prompt (and its cache) stays as it was.
    if not clear_ids or cleared_tokens < (edit.get("clear_at_least") or {}).get("value", 0):
        return copy.deepcopy(messages), []
    return view, [{"type": edit["type"], "cleared_tool_uses": len(clear_ids),
                   "cleared_input_tokens": cleared_tokens}]


def server_view(messages: list[dict]) -> list[dict]:
    """What reaches the model when the history holds a compaction block:
    everything in front of the NEWEST block is dropped and the summary stands in
    its place. A block whose content is null is ignored (no summary was made).
    How the server words the summary for the model is internal; this view only
    shows what survives."""
    view = messages
    for index, message in enumerate(messages):
        for position, block in enumerate(blocks_of(message)):
            if block["type"] == "compaction" and block.get("content"):
                summary = {"role": "user", "content": "[Summary of the earlier conversation]\n" + block["content"]}
                rest = blocks_of(message)[position + 1:]
                view = [summary] + ([{"role": "assistant", "content": rest}] if rest else []) + messages[index + 1:]
    return view


def simulate_on_demand(messages, text, stop_reason, system, tools) -> dict:
    """The response to a request with `compaction: {"type": "summarize"}`, in the
    documented shape: ONE compaction block with a signature, no reply, stop_reason
    "compaction". Top-level usage is zero because no reply was generated; the
    summarisation call is reported, and billed, under `usage.iterations`.

    A summary exists only when the summarisation call ends normally with text.
    Otherwise the response is still a success (HTTP 200) with EMPTY content, and
    stop_reason is whatever that call ended with."""
    made = stop_reason == "end_turn" and bool(text.strip())
    signature = "SIMULATED-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return {
        "content": [{"type": "compaction", "content": text.strip(), "signature": signature}] if made else [],
        "stop_reason": "compaction" if made else stop_reason,
        "usage": {"input_tokens": 0, "output_tokens": 0, "iterations": [
            {"type": "compaction", "input_tokens": request_tokens(messages, system, tools),
             "output_tokens": estimate_tokens(text)}]},
    }


def placement_error(messages: list[dict]) -> str | None:
    """Two documented 400 errors for a request that carries an on-demand block.
    (The simulator recognises an on-demand block by its signature.)"""
    found = [(index, position) for index, message in enumerate(messages)
             for position, block in enumerate(blocks_of(message))
             if block["type"] == "compaction" and block.get("signature")]
    if len(found) > 1:
        return "400: more than one compaction block; send exactly one, the newest"
    if found and found[0] != (0, 0):
        return "400 compaction_block_misplaced"     # summarised messages remain in front of the block
    return None


def simulate_threshold_turn(messages, edit, system, tools, summary, reply_text) -> dict:
    """One ORDINARY request that carries a compact_20260112 edit.
    If the input the model would read has reached the trigger, the server first
    summarises (one extra model call), then answers from the summary, and returns
    BOTH in one response: content = [compaction block, text]. This block FOLLOWS
    the messages it summarises, and the server drops them for you on later
    requests. The documented example shows only `type` and `content` on it;
    whatever fields a real block carries, send it back unchanged. `summary` and
    `reply_text` are supplied by the lesson: the simulator has no model."""
    trigger = (edit.get("trigger") or {"type": "input_tokens", "value": 150_000})["value"]
    seen = request_tokens(server_view(messages), system, tools)
    content, iterations = [], []
    if seen >= trigger:
        content.append({"type": "compaction", "content": summary})
        iterations.append({"type": "compaction", "input_tokens": seen, "output_tokens": estimate_tokens(summary)})
        seen = request_tokens(server_view([{"role": "assistant", "content": content}]), system, tools)
    content = content + [{"type": "text", "text": reply_text}]
    iterations.append({"type": "message", "input_tokens": seen, "output_tokens": estimate_tokens(reply_text)})
    # Top-level usage counts ONLY the "message" iterations. That is the trap of step 7.
    return {"content": content, "stop_reason": "end_turn",
            "usage": {"input_tokens": seen, "output_tokens": estimate_tokens(reply_text), "iterations": iterations}}


# --------------------------------------------------------------------------- #
# Code you would keep in a real client
# --------------------------------------------------------------------------- #

# On-demand compaction: what to do for each stop_reason that is not "compaction".
NO_SUMMARY = {
    "max_tokens": "the summary was cut off: resend with a larger max_tokens",
    "model_context_window_exceeded": "no room for the summary prompt: shorten instructions or send fewer messages",
    "tool_use": "a tool was called instead: resend with instructions that forbid tool calls",
    "refusal": "declined: continue without a summary (stop_details names the category)",
    "end_turn": "no text came back: continue without a summary",
}


def swap_in_summary(history: list[dict], response: dict) -> tuple[list[dict], str | None]:
    """Handle the response to an on-demand compaction request.
    Returns (history to continue with, the problem or None).

    CHECK stop_reason FIRST. A missing summary is not an error status: the call
    succeeds with empty content, so `response["content"][0]` would raise an
    IndexError in the middle of a session. In every such case the old history is
    still valid: keep it and compact later.

    On success the returned assistant message REPLACES every message the request
    carried. Not appended: replaced. The block goes back exactly as it came."""
    if response["stop_reason"] != "compaction":
        return history, NO_SUMMARY.get(response["stop_reason"], f"unexpected stop_reason {response['stop_reason']}")
    return [{"role": "assistant", "content": response["content"]}], None


def billed_tokens(usage: dict) -> tuple[int, int]:
    """(input, output) tokens a response really consumed. A response made with
    threshold compaction switched on, and the response to an on-demand summary
    request, list `usage.iterations`; a "compaction" entry there is the
    summarisation call. The top-level counters leave those entries out, so sum
    the list. Without the list, the top-level counters are the whole story.
    (Each entry also has cache_read_input_tokens and cache_creation_input_tokens;
    add them when you use prompt caching.)"""
    rows = usage.get("iterations") or [usage]
    return sum(row["input_tokens"] for row in rows), sum(row["output_tokens"] for row in rows)


def render(messages: list[dict]) -> str:
    """The conversation as plain text, for the client-side summariser of lesson 3.2."""
    lines = []
    for message in messages:
        for block in blocks_of(message):
            speaker = {"tool_use": f"ASSISTANT CALLED {block.get('name')}", "tool_result": "TOOL RESULT"}
            lines.append(f"{speaker.get(block['type'], message['role'].upper())}: {text_of([block])}")
    return "\n".join(lines)


def fingerprint(*parts) -> str:
    """A short hash of some prompt content. Equal fingerprints mean equal bytes,
    and equal bytes at the START of a prompt are what a prompt cache can reuse."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()[:8]


def main() -> None:
    show.title("Lesson 3.3: Let the API manage the window")
    session = json.loads((DATA / "03_session.json").read_text(encoding="utf-8"))
    system, tools, history = session["system"], session["tools"], session["messages"]
    question = {"role": "user", "content": session["next_question"]}
    turn = history + [question]          # the next ordinary request: history plus a new question
    on_claude = current_provider() == "claude"
    size = request_tokens(turn, system, tools)

    # ------------------------------------------------------------------ 1 --
    show.step("1. Four server-side features, three beta headers")
    # All four are BETA features of the Claude API. In the Python SDK a beta
    # request goes through `client.beta.messages.create(betas=[...], ...)`.
    # A local model has none of them, so on the other back ends this lesson
    # prints the exact Claude request and then simulates the server.
    edits_field = "context_management.edits"
    show.table([
        ["tool-result clearing", edits_field, "clear_tool_uses_20250919", BETA_FOR["clear_tool_uses_20250919"]],
        ["thinking clearing", edits_field, "clear_thinking_20251015", BETA_FOR["clear_thinking_20251015"]],
        ["threshold compaction", edits_field, "compact_20260112", BETA_FOR["compact_20260112"]],
        ["on-demand compaction", "compaction (top level)", "summarize", BETA_FOR["summarize"]],
    ], ["feature", "request field", "type", "beta header"])
    tool_calls = sum(block["type"] == "tool_use" for message in history for block in blocks_of(message))
    show.say(f"""
        The example is a recorded service desk session: {len(history)} messages, {tool_calls} tool
        calls, about {size:,} estimated tokens with its next question. Clearing PRUNES
        (content is removed), compaction SUMMARISES (content is rewritten shorter).
    """)
    if on_claude and claude_model() in pricing.MODELS:
        cost = pricing.cost_usd(claude_model(), input_tokens=2 * size + 1_000, output_tokens=2_000)
        show.note("The claude back end sends four small requests: a token count, one turn with clearing, "
                  f"one summary and one turn after it. About ${cost:.2f} at list price if the replies "
                  "total 2,000 output tokens.")
    # COST GATE. The summary request may use up to 4,096 output tokens, so at the
    # ceiling (every reply at its max_tokens) these calls pass ten cents. Ask
    # first; a "no" (or nobody at the keyboard) keeps the recorded responses and
    # the simulator, with scripted texts, exactly as on the offline back end.
    live = on_claude
    if on_claude:
        ceiling = "check the price of your model"
        if claude_model() in pricing.MODELS:
            dollars = pricing.cost_usd(claude_model(), input_tokens=2 * size + 1_000,
                                       output_tokens=300 + 4_096 + 500)
            ceiling = f"at most about ${dollars:.2f}"
        live = show.confirm(f"A token count plus 3 requests to {claude_model()} (about {2 * size + 1_000:,} "
                            f"input tokens; {ceiling} at list price if every reply hits max_tokens) "
                            "- send them?")
        if not live:
            show.note("Not sent. The lesson uses recorded responses and scripted texts instead.")
    # Used by the client-side fallback in step 4: scripted replies when declined.
    fallback = "offline" if on_claude and not live else None

    # ------------------------------------------------------------------ 2 --
    show.step("2. Tool-result clearing: the request, and what the server does with it")
    request = claude_request(turn, system=system, tools=tools, max_tokens=300,
                             extra=claude_extra(edits=[CLEAR_TOOL_RESULTS]))
    show_request("Tool-result clearing", request)
    # Nothing else changes in your code. You send the FULL history every time;
    # the server applies the edit to its copy before the model reads it. The
    # table runs the same history through three versions of the edit.
    too_strict = {**LAB_CLEAR, "clear_at_least": {"type": "input_tokens", "value": 5_000}}
    rows = []
    for label, edit in (("as written (trigger 30,000 tokens)", CLEAR_TOOL_RESULTS),
                        ("lab scale (trigger 5 tool uses, clear_at_least 500)", LAB_CLEAR),
                        ("lab scale, but clear_at_least 5,000", too_strict)):
        view, report = simulate_clear_tool_uses(turn, edit, system, tools)
        rows.append([label, report[0]["cleared_tool_uses"] if report else "0 (not applied)",
                     f"{request_tokens(view, system, tools):,}", f"{len(turn)} messages, {size:,}"])
    show.table(rows, ["edit", "tool uses cleared", "est. tokens the model reads", "your history"])
    lab_view, lab_report = simulate_clear_tool_uses(turn, LAB_CLEAR, system, tools)
    show.data({"applied_edits": lab_report}, "response.context_management, lab-scale edit (simulated, API shape)")
    # One row per tool call: what the model sees in place of its result. Calls
    # and results come in the same order, so the Nth name belongs to the Nth result.
    names = [b["name"] for m in turn for b in blocks_of(m) if b["type"] == "tool_use"]
    results = [b for m in lab_view for b in blocks_of(m) if b["type"] == "tool_result"]
    newest = LAB_CLEAR["keep"]["value"]
    rows = []
    for number, (name, result) in enumerate(zip(names, results), 1):
        if result["content"] == PLACEHOLDER:
            fate = "CLEARED"
        elif name in LAB_CLEAR["exclude_tools"]:
            fate = "kept: excluded tool"
        else:
            fate = f"kept: one of the newest {newest}"
        rows.append([number, name, fate])
    show.table(rows, ["tool call", "tool", "its result in the model's view (lab-scale edit)"])
    show.say(f"""
        Read the three rows. Below the trigger nothing happens. Past it, the oldest
        results are blanked, the newest {newest} and the excluded policy searches stay. When
        clear_at_least cannot be met the edit is skipped completely. In every row your
        own history is unchanged: there is nothing to sync, and an audit log still has
        every tool result. `applied_edits` is how you find out what the server did.
    """)
    # The token-counting endpoint accepts the same `context_management` field. It
    # answers with `input_tokens` (after clearing) and
    # `context_management.original_input_tokens` (before), and generates nothing.
    if live:
        live_request = claude_request(turn, system=system, tools=tools, max_tokens=300,
                                      extra=claude_extra(edits=[LAB_CLEAR]))
        counted = ask_claude(live_request, count_only=True)
        if counted:
            before = (counted.get("context_management") or {}).get("original_input_tokens", "not reported")
            show.value("count_tokens (live)", f"input_tokens {counted['input_tokens']:,} after clearing; "
                                              f"original_input_tokens {before}")
        answer = ask_claude(live_request)
        if answer:
            show.data(answer.get("context_management") or {"applied_edits": []}, "response.context_management (live)")
            if not (answer.get("context_management") or {}).get("applied_edits"):
                show.note("No edit was applied on this request: the trigger was not reached or "
                          "clear_at_least could not be met.")
    else:
        show.data({"input_tokens": 25000, "context_management": {"original_input_tokens": 70000}},
                  "RECORDED EXAMPLE of a count_tokens answer with clearing (illustrative, not a measurement)")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Thinking clearing, and the memory tool as a safety net")
    # THINKING CLEARING. When a model reasons before it answers, its thinking
    # blocks come back with the history on every later turn, and they add up.
    # `clear_thinking_20251015` drops them from older turns on the server, by
    # rule: you keep sending the full history and the server decides what the
    # model reads. Two rules:
    #   * if you combine edits, clear_thinking must be FIRST in the list;
    #   * listed without `keep`, it gets {"type": "thinking_turns", "value": 1}
    #     on every model. That one turn is the turn in progress, so when the
    #     request ends with a new user question, the thinking of every earlier
    #     assistant turn is cleared. (Leave the edit out and each model keeps
    #     its own default; the newest models keep all earlier thinking.)
    # Kept thinking leaves the prompt cache intact; cleared thinking invalidates
    # the cache from the point where it was removed.
    #
    # THE MEMORY TOOL. Clearing deletes; it does not summarise. A fact that lived
    # only in a tool result is gone once that result is cleared. With the memory
    # tool in `tools`, Claude receives an automatic warning when the conversation
    # approaches the clearing trigger, and can write what matters to its memory
    # files first. Clearing prunes, compaction summarises, memory persists.
    request = claude_request(turn, system=system, tools=tools + [MEMORY_TOOL], max_tokens=1024,
                             extra=claude_extra(edits=[CLEAR_THINKING, CLEAR_TOOL_RESULTS]))
    show_request("Both kinds of clearing, with the memory tool available", request)
    show.data({"applied_edits": [
        {"type": "clear_thinking_20251015", "cleared_thinking_turns": 3, "cleared_input_tokens": 15000},
        {"type": "clear_tool_uses_20250919", "cleared_tool_uses": 8, "cleared_input_tokens": 50000}]},
        "RECORDED EXAMPLE of response.context_management when both applied (illustrative)")
    show.note("Not run here: the recorded session has no thinking blocks, and the memory tool "
              "needs file-handling code on your side (the SDK has a helper class for it).")

    # ------------------------------------------------------------------ 4 --
    show.step("4. On-demand compaction: ask for a summary, then swap it in")
    # A compaction request is SEPARATE from your conversation turns. You send
    # the conversation as it stands (after a finished turn, with the same system
    # prompt and tools as always) plus the `compaction` field. The model writes
    # a summary and nothing else. The documentation recommends this form
    # wherever it is available; with it, YOUR code decides when it happens.
    # max_tokens caps the whole summarisation call, including any thinking the
    # model does first, so it is generous.
    request = claude_request(history, system=system, tools=tools, max_tokens=4096,
                             extra=claude_extra(compaction=COMPACT_NOW))
    show_request("On-demand compaction: ask for a summary", request)

    response = ask_claude(request) if live else None
    live_summary = response is not None
    if not live_summary:
        # No server-side compaction here, so fall back to the client-side remedy
        # of lesson 3.2: an ordinary request that asks a model for the summary.
        # The simulator then wraps the result in the response shape of the API.
        prompt = f"<transcript>\n{render(history)}\n</transcript>\n\n{INSTRUCTIONS}"
        written = chat([{"role": "user", "content": prompt}],
                       system="You write handoff summaries of customer service conversations.",
                       max_tokens=500, extra=LOCAL, offline=SCRIPTED_SUMMARY, provider=fallback)
        response = simulate_on_demand(history, written.text, written.stop_reason, system, tools)
    source = {"offline": "Simulated server behaviour; the summary is scripted in this file.",
              "ollama": "Simulated server behaviour, real local summary. Run again: the summary changes.",
              "claude": "Simulated server behaviour; the summary came from an ordinary request."}
    show.note("This response came from the Claude API." if live_summary
              else source[fallback or current_provider()])

    compacted, problem = swap_in_summary(history, response)
    if problem:
        show.note(f"No summary this time (stop_reason {response['stop_reason']}): {problem}. A real "
                  "client keeps its history and tries later. The lesson continues with a scripted summary.")
        response = simulate_on_demand(history, SCRIPTED_SUMMARY, "end_turn", system, tools)
        compacted, problem = swap_in_summary(history, response)
        live_summary = False
    summary_block = compacted[0]["content"][0]
    summary = summary_block["content"] or ""
    show.data({**response, "content": [{**summary_block, "content": "<the summary, printed below>"}]},
              "the response")
    show_text(summary)
    # The instructions named what must survive. Check it: these four strings are
    # facts a later turn will need (lesson 3.2 calls them canary facts).
    lost = [fact for fact in session["must_keep"] if fact not in summary]
    show.value("must-keep facts", "all four present" if not lost else f"MISSING {lost}: improve INSTRUCTIONS")
    show.value("history", f"{len(history)} messages, {request_tokens(history):,} est. tokens  ->  "
                          f"{len(compacted)} message, {request_tokens(compacted):,}")

    # THE NEXT TURN. The block is first in `messages`; the new question follows.
    print("  the next request's messages:")
    show.messages([{"role": "assistant", "content": [{**summary_block, "content": "<the summary>"}]}, question])
    request = claude_request(compacted + [question], system=system, tools=tools, max_tokens=500,
                             extra=claude_extra(carries_signed_block=True))
    show.value("beta header, still", request["betas"])
    reply_text = ""
    if live_summary:
        answer = ask_claude(request)
        if answer:
            print(f"  next turn, answered by the Claude API (stop_reason {answer['stop_reason']}):")
            for block in answer["content"]:
                show.block(block)
            reply_text = "".join(block.get("text", "") for block in answer["content"])
    else:
        # A local model cannot read a compaction block (and a simulated block
        # must never go to the real API). We send what the server would hand the
        # model instead: the summary where the block stood.
        # (Tools are left out of this one simulated turn so that a small model
        # answers from the summary instead of looking everything up again. The
        # real request above sends the same system prompt and tools as always.)
        reply = chat(server_view(compacted + [question]), system=system, max_tokens=200, extra=LOCAL,
                     offline=SCRIPTED_REPLY, provider=fallback)
        show.reply(reply, label="next turn (the model read only the summary and the question)")
        reply_text = reply.text
    if reply_text.strip() and "165" not in reply_text:
        show.note("This reply does not state the 165.00 refund. Models word things differently; "
                  "what matters is whether the summary it read held the fact (see above).")
    reply_text = reply_text.strip() or SCRIPTED_REPLY     # later steps need some reply text

    # ------------------------------------------------------------------ 5 --
    show.step("5. Getting the swap wrong, and a summary that never came")
    # The SDK tool runner can do the swap for you: call compact_before_next_turn()
    # on a runner created with the compact-2026-09-04 beta. By hand, these are
    # the outcomes. Of the two mistakes in the table, only one raises an error.
    rows = []
    for label, sent in (("block first, then the new turn (correct)", compacted + [question]),
                        ("old messages left in front of the block", history + compacted + [question]),
                        ("block left out", [question])):
        error = placement_error(sent)
        has_summary = any(b["type"] == "compaction" for m in sent for b in blocks_of(m))
        rows.append([label, error or "accepted", "-" if error else f"{request_tokens(server_view(sent)):,}",
                     "-" if error else ("yes" if has_summary else "NO")])
    show.table(rows, ["what was sent", "simulated server answer", "est. tokens read", "summary?"])
    show.say("""
        compaction_block_misplaced means: summarised messages remain in front of the
        block. Leaving the block out raises nothing; Claude simply gets no summary
        of what came before. A third mistake is silent too: summarised messages left AFTER the
        block are sent to the model again. And a block whose content or signature was
        changed, or that comes back with fields the API did not return, is refused.
    """)
    empty = {"content": [], "stop_reason": "max_tokens",
             "usage": {"input_tokens": 0, "output_tokens": 0,
                       "iterations": [{"type": "compaction", "input_tokens": 4100, "output_tokens": 4096}]}}
    show.data(empty, "RECORDED EXAMPLE: a compaction request that produced no summary (illustrative)")
    kept, problem = swap_in_summary(history, empty)
    show.value("swap_in_summary says", f"history kept ({len(kept)} messages); {problem}")
    show.table([[reason, advice] for reason, advice in NO_SUMMARY.items()], ["stop_reason", "what to do"])

    # ------------------------------------------------------------------ 6 --
    show.step("6. Threshold compaction: one edit on ordinary requests")
    request = claude_request(turn, system=system, tools=tools, max_tokens=1024,
                             extra=claude_extra(edits=[COMPACT_AT_THRESHOLD]))
    show_request("Threshold compaction on an ordinary turn", request)
    # Here the API decides when. The edit rides on every ordinary request and
    # does nothing until the input reaches the trigger. Then ONE response holds
    # the summary and the reply. The simulator uses LAB_TRIGGER instead of
    # 50,000 so that our session reaches it, and replays the texts of step 4.
    lab_edit = {**COMPACT_AT_THRESHOLD, "trigger": {"type": "input_tokens", "value": LAB_TRIGGER}}
    first = simulate_threshold_turn(turn, lab_edit, system, tools, summary, reply_text)
    show.note(f"Simulated with a lab trigger of {LAB_TRIGGER:,} tokens (the real minimum is 50,000), "
              "replaying the summary and the reply of step 4.")
    show.value("content blocks", [block["type"] for block in first["content"]])
    # The stop reason is ordinary. The signs of a compaction are the block in
    # the content and a "compaction" entry in usage.iterations.
    show.value("stop_reason", first["stop_reason"] + "  (ordinary: look for the block instead)")
    # THE RULE: append the WHOLE content list. The compaction block is part of
    # the conversation now. On the next request the server finds it and drops
    # everything in front of it, so you may keep sending your full history.
    # Append only the text and the block is gone: the server sees the whole
    # long history again, summarises it again, and bills that summary again,
    # on every turn from now on.
    full = turn + [{"role": "assistant", "content": first["content"]}]
    text_only = turn + [{"role": "assistant", "content": first["content"][-1]["text"]}]
    follow_up = {"role": "user", "content": session["follow_up"]}
    after_full = simulate_threshold_turn(full + [follow_up], lab_edit, system, tools, summary, SCRIPTED_LINE)
    after_text = simulate_threshold_turn(text_only + [follow_up], lab_edit, system, tools, summary, SCRIPTED_LINE)
    rows = []
    for label, second in (("response.content (all blocks)", after_full), ("only the text", after_text)):
        # Each "compaction" entry in usage.iterations is one summary the server wrote.
        summaries = sum(row["type"] == "compaction" for row in second["usage"]["iterations"])
        rows.append([label, summaries, f"{billed_tokens(second['usage'])[0]:,}"])
    show.table(rows, ["appended to history", "summaries written on the NEXT turn", "est. input tokens billed for it"])
    show.note("Without the block the server meets the whole history again, so it summarises again "
              "and bills for it again, on this turn and on every later one.")
    # With "pause_after_compaction": True the response stops after the block.
    # There, look for the BLOCK and test that its content is not null, instead
    # of testing stop_reason: a summary stopped by safeguards ends with
    # stop_reason "refusal" and a block whose content is null. (For on-demand
    # compaction the order is the opposite, as swap_in_summary() shows: the
    # content is empty, so stop_reason is all you have.)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Billing: sum usage.iterations, not the top-level counters")
    show.data(first["usage"], "usage of the threshold response from step 6 (simulated, API shape)")
    rows = []
    for label, usage in (("on-demand summary (step 4)", response["usage"]),
                         ("threshold turn with a summary (step 6)", first["usage"]),
                         ("the turn after appending only the text", after_text["usage"])):
        billed_in, billed_out = billed_tokens(usage)
        rows.append([label, f"{usage['input_tokens']:,} in / {usage['output_tokens']:,} out",
                     f"{billed_in:,} in / {billed_out:,} out"])
    show.table(rows, ["response", "top-level usage says", "sum of usage.iterations (billed)"])
    show.say("""
        The top-level counters describe only the reply. An on-demand summary has no
        reply, so they read zero while the summarisation call is billed and
        rate-limited like any other request. A cost dashboard that adds up top-level
        usage under-counts every session that compacts.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Prompt caching: what each edit does to the cached prefix")
    # Prompt caching (lesson 1.7) reuses a PREFIX of the prompt: tools, then the
    # system prompt, then the messages, byte for byte from the start. Whatever
    # changes the model's view in the middle ends the reusable part right there.
    # Compare the last request the model read (`turn`) with three possible next ones.
    grown = turn + [{"role": "assistant", "content": reply_text}, follow_up]
    rows = []
    for label, view in (("nothing fired (history only grew)", grown),
                        ("tool-result clearing fired", simulate_clear_tool_uses(grown, LAB_CLEAR, system, tools)[0]),
                        ("compaction replaced the history", server_view(compacted + [question]))):
        # Find the first message that differs from the last request. The cache
        # can serve everything in front of it, and nothing from it onwards.
        changed = None
        for index, (old, new) in enumerate(zip(turn, view)):
            if old != new:
                changed = index
                break
        if changed is None:
            reusable = "all of the last request"
        elif changed == 0:
            reusable = "tools + system only"
        else:
            reusable = f"tools + system + {changed} message(s)"
        rows.append([label, fingerprint(tools, system), fingerprint(view[:len(turn)]), reusable])
    show.table(rows, ["next request", "tools + system", "old conversation prefix", "still readable from cache"])
    show.say("""
        Equal fingerprints mean equal, reusable bytes. Row 1 is the conversation as the
        model last read it; rows 2 and 3 no longer match it. Clearing and compaction change
        the conversation, so if you use prompt caching, everything from the first changed
        message on is written to the cache again, at the cache-write price. Three
        consequences: set clear_at_least so that clears are few and large; put a cache
        breakpoint at the END of the system prompt so tools and system stay cached
        whatever happens to the conversation; and put one on the compaction block so
        the summary is cached for the turns after it.
    """)
    # The two breakpoints, as request fields. `system` becomes a list with one
    # text block so that the block can carry the marker. A prefix shorter than
    # the model's minimum cacheable length is not cached at all (lesson 1.7).
    print("  where the two breakpoints go (shape only):")
    print("    system=[{'type': 'text', 'text': <the system prompt>, 'cache_control': {'type': 'ephemeral'}}]")
    print("    messages=[{'role': 'assistant', 'content': [{'type': 'compaction', 'content': <the summary>,")
    print("               'cache_control': {'type': 'ephemeral'}}]}, <later turns>]")

    show.takeaways([
        "On Claude, prefer the server-side features to rewriting history yourself: your history "
        "stays complete and the model's earlier reasoning stays valid.",
        "Clearing prunes, compaction summarises, memory persists. Long-running agents often use all three.",
        "Context editing changes only the model's view. Read applied_edits to see what was cleared, "
        "and set clear_at_least so a clear is worth the cache write.",
        "The compaction block is part of the conversation. Threshold form: append the whole "
        "response content. On-demand form: the returned message replaces the history, block first.",
        "A missing summary is a successful response with empty content: check stop_reason first.",
        "Count cost from usage.iterations. The top-level counters leave the summarisation call out.",
        "Custom instructions replace the default summarisation prompt. Name what must survive, "
        "forbid tool calls, and test the result.",
    ])

    # TRY THIS
    # --------
    # 1. In LAB_CLEAR set "keep" to {"type": "tool_uses", "value": 1} and run with
    #    --offline. How many results are cleared now, and which ones are still there?
    # 2. Set "clear_tool_inputs": True in LAB_CLEAR. Compare cleared_input_tokens.
    #    What can the model no longer see about its own earlier tool calls?
    # 3. Delete the sentence about carrier claim numbers from INSTRUCTIONS and run
    #    on your local model a few times. Does "must-keep facts" start to fail?
    # 4. Raise LAB_TRIGGER to 9_000. Step 6 no longer compacts: check that the
    #    content has no compaction block and that usage.iterations has one entry.


if __name__ == "__main__":
    run_lesson(main)
