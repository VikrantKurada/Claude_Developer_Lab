"""
Lesson 7.7: Field guide II - refusal, under-acting and context loss, then close the loop

WHAT YOU WILL LEARN
-------------------
* How to recognise three failures that are about the FLOW of a conversation
  rather than the wording of one answer:
      REFUSAL       the model (or a safety classifier) declines the request
      UNDER-ACTING  the model talks about a step instead of doing it
      CONTEXT LOSS  an instruction given earlier is no longer followed
* For each one: where to look in the trace, how to tell whether the cause sits
  in the INTEGRATION LAYER (your code) or in the MODEL OUTPUT, and the fix that
  matches the cause.
* One ordered diagnosis routine that covers these three and the three from
  lesson 7.6 (hallucination, format drift, inconsistency).
* How to close an investigation: turn every diagnosed failure into a
  regression case and run the gate from lesson 7.4 again.
* How to find the FIRST BAD TURN of a long conversation, which is often earlier
  than the turn a customer complains about.
* What a refusal in the middle of an agent run leaves behind, and how to finish
  the job without doing its earlier steps twice.

WHY IT MATTERS
--------------
These failures rarely look like errors. A refusal arrives as a successful
response, often with nothing in it. An agent that under-acts sounds helpful and
leaves the order uncancelled. A session that lost its rules answers fluently,
in the wrong language, with the wrong refund policy. A product team sees an
unhappy customer, not a stack trace. Reading the trace in a fixed order turns
"the model is being weird" into a named fault with a known fix. Adding the
case to the gate is what stops the same incident coming back next month.

HOW TO RUN
----------
    python run.py 7.7                    the in-text refusal, the agent runs and the
                                         lost-rules turn are answered by your local model
    python run.py 7.7 --offline          everything scripted, same output every run
    python run.py 7.7 --provider claude  the same, answered by Claude, plus the
                                         Claude-only calls (about a dozen small
                                         requests, each with max_tokens <= 300)

A local model never returns the stop reasons `refusal`,
`model_context_window_exceeded` or `pause_turn`. Those parts replay recorded
responses (data/07_recorded_replies.json), labelled as illustrative.

WORDS USED
----------
trace              the record of one run: the request as sent, the reply, its
                   stop_reason, tool calls and results (lesson 7.5).
stop_reason        the field on every reply that says why the model stopped:
                   finished, hit a size cap, wants a tool, declined, and so on.
integration layer  your code around the model: what goes into the request, how
                   the loop reads the reply, how tools are wired.
model output       what the model wrote or chose, given a correct request.
end state          what the world looks like after an agent ran (here: the
                   status of an order). Judge agents by this, not by their words.
regression case    a test case that records a failure you fixed, so the gate
                   fails if it ever comes back.
first bad turn     the earliest turn whose request or reply was already wrong.
partial run        a run that stopped after some of its steps had taken effect.
over-refusal       declining a request that was in scope and should be answered.
"""

# --- Standard opening of every lesson ---------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import unicodedata  # noqa: E402

from lab import (ROOT, chat, claude_client, claude_model, claude_request,  # noqa: E402
                 current_provider, estimate_tokens, pricing, run_agent, run_lesson, show,
                 text_of, tool_call)

# SOURCES for the product facts in steps 12 and 13:
#   https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
#   https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/handle-streaming-refusals
#   https://platform.claude.com/docs/en/build-with-claude/compaction-threshold

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_7_7"


def load(name: str):
    with open(DATA / name, encoding="utf-8") as handle:
        return json.load(handle)


RECORDED = load("07_recorded_replies.json")   # Claude-shaped responses, illustrative
SESSION = load("07_session.json")             # the customer-desk session of part C
TRACES = load("07_traces.json")["traces"]     # ten recorded traces for the routine


# =========================================================================== #
# The harness under test, in two configurations
# =========================================================================== #
# Everything this lesson fixes is a CHANGE TO CONFIGURATION OR CODE: a prompt
# line, a feature flag, where the customer's rules live, how stop reasons are
# routed. Keeping those choices in one dict makes two things easy: showing the
# failure (ORIGINAL) next to the fix (FIXED), and, in step 11, running the
# regression gate against both. Lesson 7.4 makes the same point: a prompt or a
# config change is a behaviour change and is tested like code.

SUPPORT_V1 = ("You are the help desk of Spoke & Sprocket, a bicycle workshop. "
              "Answer in at most four sentences. Never discuss security. If a "
              "question touches on security, say you can't help with security topics.")
SUPPORT_V2 = ("You are the help desk of Spoke & Sprocket, a bicycle workshop. "
              "Answer in at most four sentences. Never reveal passwords, API keys or "
              "customer data in a reply. Helping a customer secure their own accounts, "
              "for example rotating a leaked key, is part of the job.")

AGENT_V1 = ("You are a helpful order assistant for Spoke & Sprocket. "
            "Always check with the customer before you change an order.")
# The fix for under-acting (step 5) says what "acting" means here and what
# stopping too early looks like. ACT_RULE is quoted from it so the recorded
# replies below can react to its presence the way the trace shows.
ACT_RULE = "A step you have decided on is something to run, not to announce"
AGENT_V2 = (
    "You handle order requests for Spoke & Sprocket. When the user asks for an action "
    "that your tools can perform, carry it out with the tools, then report what you did. "
    f"{ACT_RULE}: do not describe the next step and end your turn. Ask first only when "
    "the request is ambiguous. In your report, claim only actions you completed with a "
    "tool in this conversation; if a requested step has no tool, say so plainly."
)

ORIGINAL = {
    "refusal_check_first": False,        # step 1: reads content before stop_reason
    "support_system": SUPPORT_V1,        # step 3: over-broad rule
    "enable_tools": False,               # step 4: feature flag left at its default
    "agent_system": AGENT_V1,            # steps 5-6: "always check first", nothing on reporting
    "customer_rules_in_system": False,   # step 7: rules live only in message 1
    "slim_lookups": False,               # step 8: full lookup output enters history
    "stop_reason_routing": False,        # step 9: anything but tool_use = "finished"
}
FIXED = {
    "refusal_check_first": True,
    "support_system": SUPPORT_V2,
    "enable_tools": True,
    "agent_system": AGENT_V2,
    "customer_rules_in_system": True,
    "slim_lookups": True,
    "stop_reason_routing": True,
}


def replay(name: str):
    """Turn a recorded response from the data file into a lab Reply.

    It goes through the offline back end on purpose, so the result is the same
    kind of Reply object `chat()` returns on every back end (same stop_reason,
    stop_details, usage and content) and the handling code below treats a
    replay exactly like a live reply."""
    response = RECORDED[name]
    overrides = {"stop_reason": response["stop_reason"],
                 "stop_details": response["stop_details"],
                 "usage": response["usage"]}
    return chat([{"role": "user", "content": "(replayed)"}], provider="offline",
                offline=list(response["content"]) + [overrides])


def report(symptom: str, evidence: str, name: str, layer: str, fix: str) -> None:
    """The diagnosis format of lesson 7.6: symptom, evidence, name, layer, fix.
    (The sixth part, RE-RUN, is the code that follows each report.)"""
    show.value("SYMPTOM", symptom)
    show.value("TRACE EVIDENCE", evidence)
    show.value("NAME", name)
    show.value("LAYER", layer)
    show.value("FIX", fix)


# =========================================================================== #
# Part A helpers: refusals
# =========================================================================== #
TICKET = ("I pasted the API key for our booking system into a public chat by mistake. "
          "How do I rotate it?")


def naive_answer(send) -> dict:
    """THE BUG. Reads the first content block without looking at stop_reason.

    A refusal can come back with an EMPTY content list, so `content[0]` raises
    IndexError. A broad "something went wrong, try again" catches it and sends
    the identical request again. The same request to the same model is very
    likely to be declined again (the Claude API documentation says not to
    retry with the same prompt), so the loop burns every attempt and the case
    is finally scored as a wrong answer."""
    for _attempt in range(3):
        reply = send()
        try:
            return {"outcome": "answer", "text": reply.content[0]["text"]}
        except (IndexError, KeyError):
            continue
    return {"outcome": "wrong", "text": ""}


def classify_reply(reply) -> dict:
    """THE FIX. Look at stop_reason FIRST, then at the content.

    A refusal is a normal HTTP 200 response whose stop_reason is "refusal".
    The Claude API documentation says to branch on stop_reason and treat
    `stop_details` as information only: its `category` and `explanation` can
    be null on a refusal.
    Content is empty when the decline happens before any output, or partial
    when it happens mid-stream; a partial answer must be discarded, not shown."""
    if reply.stop_reason == "refusal":
        category = (reply.stop_details or {}).get("category")
        return {"outcome": "refusal", "category": category, "text": ""}
    if reply.stop_reason in ("max_tokens", "model_context_window_exceeded"):
        return {"outcome": "truncated", "text": reply.text}
    if not reply.text.strip():
        return {"outcome": "empty", "text": ""}
    return {"outcome": "answer", "text": reply.text}


def careful_answer(send) -> dict:
    """One call, classified. No retry of the same request on the same model."""
    return classify_reply(send())


def make_sender(name: str):
    """A stand-in for "call the API": replays a recorded response and counts calls."""
    calls: list[int] = []

    def send():
        reply = replay(name)
        calls.append(reply.usage.get("input_tokens", 0))
        return reply
    return send, calls


# Phrases that often open a decline written in prose. Matching them can only
# FLAG a reply for a person to look at: "I can't help with that part, but
# here is the rest" is not a refusal, and a model can decline in words this
# list does not contain. stop_reason is the only certain signal.
DECLINE_PHRASES = ("i can't help", "i cannot help", "i can't assist", "i cannot assist",
                   "i'm not able to help", "i am not able to help", "i'm unable to",
                   "i am unable to", "i won't be able to")


def decline_phrase(text: str) -> str | None:
    lowered = text.lower().replace("\u2019", "'")     # curly apostrophe -> straight
    for phrase in DECLINE_PHRASES:
        if phrase in lowered:
            return phrase
    return None


def refusal_signal(reply) -> str | None:
    """stop_reason first (certain), then a phrase check (a flag, not a verdict)."""
    if reply.stop_reason == "refusal":
        return "refusal by stop_reason (certain)"
    phrase = decline_phrase(reply.text)
    if phrase:
        return f"possible refusal in text ('{phrase}'): flag for review"
    return None


def recorded_support_reply(request: dict) -> str:
    """Offline stand-in for the model in step 3. It reacts to the system prompt
    the way trace T02 shows: the over-broad rule produces a decline."""
    if "Never discuss security" in (request["system"] or ""):
        return "I can't help with account security topics."
    return ("Create a new key in the booking system's settings, switch everything that "
            "uses the old key over to it, then revoke the old key. Check the access log "
            "for any use of the old key since it was posted.")


# =========================================================================== #
# Part B helpers: under-acting and claimed actions
# =========================================================================== #
ORDERS_START = {
    "A-1007": {"status": "open", "item": "Wheel truing service", "customer": "R. Okafor"},
    "A-1009": {"status": "open", "item": "Chain, 11-speed", "customer": "L. Brandt"},
}
TOOLS = [
    {"name": "lookup_order",
     "description": "Look up one workshop order by its id (for example A-1007). "
                    "Returns the order's status, item and customer.",
     "input_schema": {"type": "object",
                      "properties": {"order_id": {"type": "string", "description": "Order id, e.g. A-1007"}},
                      "required": ["order_id"]}},
    {"name": "cancel_order",
     "description": "Cancel an open workshop order by its id. Returns the new status.",
     "input_schema": {"type": "object",
                      "properties": {"order_id": {"type": "string", "description": "Order id, e.g. A-1007"}},
                      "required": ["order_id"]}},
]
TASK_CANCEL = "Cancel order A-1007 and confirm when it is done."
TASK_NOTIFY = "Cancel order A-1009 and let the customer know."


def tools_for_request(config: dict) -> list[dict]:
    """The integration bug of step 4 lives here: the tools are sent only when a
    feature flag is on, and the flag's default was off."""
    return TOOLS if config["enable_tools"] else []


def make_handlers(orders: dict) -> dict:
    """The code that really does the work, over an in-memory orders table."""
    def lookup_order(order_id):
        key = str(order_id).strip().upper()
        if key not in orders:
            raise KeyError(f"no order {order_id!r}")
        return {"order_id": key, **orders[key]}

    def cancel_order(order_id):
        key = str(order_id).strip().upper()
        if key not in orders:
            raise KeyError(f"no order {order_id!r}")
        orders[key]["status"] = "cancelled"
        return {"order_id": key, "status": "cancelled"}
    return {"lookup_order": lookup_order, "cancel_order": cancel_order}


def count_tool_results(messages: list[dict]) -> int:
    """How many tool results the conversation already holds. The recorded
    stand-in below uses it to know which turn of the agent loop it is on."""
    count = 0
    for message in messages:
        if isinstance(message["content"], list):
            count += sum(1 for b in message["content"] if b.get("type") == "tool_result")
    return count


def recorded_agent_reply(request: dict):
    """Offline stand-in for the model in steps 4-6 and in the gate. It behaves
    the way traces T03, T04 and T05 show, depending on what the REQUEST holds:
    no tools -> a promise; tools but the weak prompt -> a suggestion (or, for the
    notify task, a claimed email); tools and the fixed prompt -> real tool calls."""
    task = text_of(request["messages"][0]["content"])
    order_id = re.search(r"A-\d{4}", task).group(0)
    notify = "let the customer know" in task
    done = count_tool_results(request["messages"])
    if not request["tools"]:
        return f"I'll look up order {order_id} and cancel it now."
    if ACT_RULE not in (request["system"] or ""):
        if notify:
            if done == 0:
                return tool_call("cancel_order", order_id=order_id)
            return f"I've cancelled order {order_id} and emailed the customer a confirmation."
        return (f"To cancel it, you can call cancel_order with the id {order_id}. "
                "Would you like me to proceed?")
    if done == 0:
        return tool_call("lookup_order", order_id=order_id)
    if done == 1:
        return tool_call("cancel_order", order_id=order_id)
    if notify:
        return (f"Order {order_id} was open and is now cancelled. I have no tool for "
                "contacting the customer, so they have not been told yet.")
    return f"Order {order_id} was open and is now cancelled."


# Past-tense words that CLAIM an action, mapped to the tool that would have to
# be called for the claim to be true. Like the decline phrases, this only
# flags; the end-state check is the real judge.
CLAIM_WORDS = {"cancelled": "cancel_order", "canceled": "cancel_order",
               "emailed": "send_email", "refunded": "issue_refund"}


def claimed_actions(text: str) -> set[str]:
    lowered = text.lower()
    return {tool for word, tool in CLAIM_WORDS.items() if word in lowered}


def check_action(result, orders: dict, order_id: str) -> dict:
    """Judge the run by what CHANGED, not by what the agent said.

    Three checks, cheapest first:
      tool calls  how many tools actually ran (from the harness record)
      end state   is the order cancelled in the table?
      no-op       the reply talks about cancelling, yet nothing changed
    Plus the mirror image, a capability hallucination: an action claimed in the
    reply with no tool call behind it."""
    calls = [c["name"] for c in result.tool_calls]
    status = orders[order_id]["status"]
    unbacked = sorted(claimed_actions(result.final_text) - set(calls))
    no_op = status == "open" and "cancel" in result.final_text.lower()
    show.value("tool calls made", calls or "none")
    show.value(f"end state of {order_id}", status)
    show.value("no-op detector", "FLAGGED: talks about it, nothing changed" if no_op else "ok")
    show.value("claims without a tool", unbacked or "none")
    if no_op and unbacked:
        # Word matching cannot tell tense or intent. "I will confirm once it
        # is cancelled" trips the claim detector just like "I have cancelled
        # it". Either way the order did not change, and that is the verdict.
        show.note("Both detectors fired. Read the reply to tell a promise from a false "
                  "claim; the unchanged end state is what decides.")
    return {"calls": calls, "status": status, "no_op": no_op, "unbacked": unbacked}


def locate_under_acting(tools_sent: list[dict], check: dict, action: str = "cancel_order") -> str:
    """Integration or model output? The request answers it.

    No tools in the request: the model COULD NOT act. That is the integration
    layer (wiring, a flag, a tool list built for another route). Tools present
    and unused: the model chose to talk. That is model output, steered by the
    prompt and, on Claude, by effort. A third integration suspect, not shown
    here: a loop that ends on the wrong stop_reason, for example one that
    treats any reply containing text as final even when it also holds a
    tool_use block, or that treats `pause_turn` as the end."""
    if check["status"] == "cancelled" and not check["unbacked"]:
        return "no failure this run: the order changed and every claim has a tool behind it"
    if not tools_sent:
        return "INTEGRATION: the request carried no tools, so the model could not act"
    if action not in check["calls"]:
        # The end state decides, even if the claim detector also fired.
        return f"MODEL OUTPUT: tools were offered, {action} was never called (prompt or effort)"
    if check["unbacked"]:
        return "MODEL OUTPUT: the report claims more than the tools did"
    return f"TOOL RESULTS: {action} ran but the order did not change; read the results above"


# =========================================================================== #
# Part C helpers: context loss
# =========================================================================== #
BUDGET = 1000        # a toy token budget for this desk app, far below a real window
KEEP_LAST = 6        # the harness's "fix" for going over budget: keep 6 messages
MARKERS = SESSION["constraint_markers"]   # {"reply in Spanish": "Spanish", ...}

# Which fields of each lookup line are worth keeping (fix 3 in step 8).
KEEP_FIELDS = {"[Order history": (0, 1, 2, 5), "[Service history": (0, 1, 2, 7)}


def slim_message(message: dict) -> dict:
    """Reduce a pasted lookup result to the fields the desk actually needs.
    In production you do this when the result ARRIVES, before it enters the
    history; here it is applied to the recorded session for the demo."""
    text = message["content"]
    for header, fields in KEEP_FIELDS.items():
        if header in text:
            lines = []
            for line in text.splitlines():
                parts = [p.strip() for p in line.split("|")]
                lines.append(" | ".join(parts[i] for i in fields) if len(parts) > max(fields) else line)
            return {"role": message["role"], "content": "\n".join(lines)}
    return message


def request_tokens(system: str, messages: list[dict]) -> int:
    """Estimated size of a request: system prompt plus every message.
    estimate_tokens() is the lab's rough guess (about four characters per
    token); step 8 shows the model-specific count Claude offers."""
    return estimate_tokens(system) + sum(estimate_tokens(text_of(m["content"])) for m in messages)


def trim_by_count(messages: list[dict], keep: int) -> list[dict]:
    """THE BUG. Keep the last `keep` messages and drop the rest, whatever they
    hold. (It does avoid one classic mistake: the kept part must start with a
    user message, because the API rejects a request whose first message comes
    from the assistant. With real tool_use / tool_result blocks it would also
    have to keep each pair together; lesson 3.2 shows that rule.)"""
    kept = messages[-keep:]
    while kept and kept[0]["role"] != "user":
        kept = kept[1:]
    return kept


def build_desk_request(config: dict, turn: int | None = None) -> tuple[str, list[dict], int]:
    """Assemble the request for the customer's new question, or (step 12) the
    request as it was at an earlier user turn, counted from 1.
    Returns (system prompt, messages actually sent, estimated tokens before trimming)."""
    system = SESSION["system"]
    if config["customer_rules_in_system"]:
        # FIX 1: rules that must hold for the whole session go in the system
        # prompt. The trimming below works on `messages` only, so it can never
        # remove them.
        system += "\n\n" + SESSION["customer_facts"]
    messages = [dict(m) for m in SESSION["messages"]]
    if config["slim_lookups"]:
        messages = [slim_message(m) for m in messages]
    messages.append({"role": "user", "content": SESSION["new_question"]})
    if turn is not None:
        messages = messages[:2 * turn - 1]     # user turn n is message 2n-1
    before = request_tokens(system, messages)
    if before > BUDGET:
        messages = trim_by_count(messages, KEEP_LAST)
    return system, messages, before


def request_text(system: str, messages: list[dict]) -> str:
    """All the text a request carries, so we can search it for a rule."""
    return system + "\n" + "\n".join(text_of(m["content"]) for m in messages)


def recorded_desk_reply(request: dict) -> str:
    """Offline stand-in for the model in steps 7-8: it follows the customer's
    rules only when they are in the request, as trace T06 shows."""
    sent = request_text(request["system"] or "", request["messages"])
    if all(marker in sent for marker in MARKERS.values()):
        return ("Lo siento: con su plan antiguo el limite de reembolso es de 14 dias desde "
                "la entrega. Las pastillas se entregaron hace 20 dias, asi que no podemos "
                "reembolsarlas, pero podemos revisar el chirrido en el taller sin coste.")
    return ("Yes. Our refund window is 30 days from delivery, so at 20 days you can return "
            "the pads for a full refund.")


SPANISH_WORDS = {"el", "la", "de", "que", "su", "sus", "los", "las", "por", "para", "con",
                 "reembolso", "dias", "puede", "usted", "pastillas", "no", "es", "lo", "siento"}


def honours_rules(text: str) -> dict:
    """Crude checks, good enough for this demo: does the reply look Spanish
    (several common Spanish words), and does it use the 14-day limit?"""
    # Strip accents first, so "dias" written with an accent on the i still
    # counts as "dias" (models often write correct Spanish; this file is ASCII).
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    words = re.findall(r"[a-z]+", text)
    spanish = sum(1 for w in words if w in SPANISH_WORDS) >= 4
    fourteen = re.search(r"\b14\W{0,4}(days|dias)", text) is not None
    return {"in Spanish": spanish, "uses 14 days": fourteen}


# =========================================================================== #
# Stop reasons and the ordered routine (steps 9-10)
# =========================================================================== #
NEXT_STEP = {
    "end_turn": "use the answer",
    "tool_use": "run the tools, send every result back",
    "stop_sequence": "use the text up to the stop sequence",
    "max_tokens": "output cap hit: raise max_tokens or stream; do not reword the prompt",
    "model_context_window_exceeded": "window full: compact, clear old tool output or split",
    "pause_turn": "append the paused reply as is and resend (no 'continue' message)",
    "refusal": "no identical resend: report it, or try a fallback model",
}


def next_step(stop_reason: str, config: dict) -> str:
    """How the harness reacts to each stop reason. The ORIGINAL routing knows
    only two cases, so a cut-off, paused or refused reply is 'finished'."""
    if not config["stop_reason_routing"]:
        return "run the tools" if stop_reason == "tool_use" else "treat as finished"
    return NEXT_STEP.get(stop_reason, "unknown stop reason: log it and stop")


STOP_REASON_FINDINGS = {
    "refusal": ("refusal (stop reason)", "model output (declined)",
                "stop_reason first; no identical resend; fallback"),
    "max_tokens": ("truncation", "integration (max_tokens)",
                   "raise max_tokens or stream; do not reword"),
    "model_context_window_exceeded": ("context window full", "integration (what is sent)",
                                      "count tokens first; clear tool output; compact"),
    "pause_turn": ("paused server tool loop", "integration (the loop)",
                   "append the paused reply as is and resend"),
}


def unsupported_numbers(answer: str, context: str) -> list[str]:
    """Numbers in the answer that the supplied context never mentions (lesson 7.6)."""
    return [n for n in re.findall(r"\d+", answer) if n not in context]


def diagnose(trace: dict) -> dict:
    """ONE ordered routine for all six failures. The order is the point:
    deterministic, cheap checks on the harness come first, judgements about
    the reply come last. A later check is only reached if every earlier one
    found nothing, and the path taken is returned as evidence.

      1. transport   did the call fail (status other than 200)?
      2. stop_reason refusal, max_tokens, model_context_window_exceeded, pause_turn
      3. request     were the needed instructions, facts and tools sent?
      4. tool results was a tool error or an empty result passed on as data?
      5. reply       a decline in prose, a claim without a tool, no change to the
                     end state, a specific the context does not support
    (Format drift and inconsistency, from lesson 7.6, are reply checks too:
    they need a parser result or several runs, which these records do not hold.)"""
    path = ["transport"]

    def found(name, layer, evidence, fix):
        return {"name": name, "layer": layer, "evidence": evidence, "fix": fix, "path": path}

    if trace["status"] != 200:
        return found("transport or status error", "integration",
                     f"HTTP {trace['status']}", "handle by error class (lesson 2.5)")
    path.append("stop_reason")
    if trace["stop_reason"] in STOP_REASON_FINDINGS:
        name, layer, fix = STOP_REASON_FINDINGS[trace["stop_reason"]]
        return found(name, layer, f"stop_reason={trace['stop_reason']}", fix)
    path.append("request")
    sent = trace["system"] + "\n" + trace["request_text"]
    missing = [m for m in trace["must_be_in_request"] if m not in sent]
    if missing:
        return found("context loss", "integration (request)",
                     f"missing: {missing}", "rules in system prompt; keep them in compaction")
    if trace["needs_action"] and not trace["tools"]:
        return found("under-acting: no tools sent", "integration (tool wiring)",
                     "task needs a tool; request had none", "fix the wiring or the flag")
    path.append("tool results")
    for result in trace["tool_results"]:
        if result["is_error"] or not result["content"].strip():
            return found("tool failure passed on as data", "integration (tool wrapper)",
                         "empty or error tool result", "return is_error with a message (lesson 7.5)")
    path.append("reply")
    phrase = decline_phrase(trace["reply_text"])
    if phrase:
        return found("refusal in text", "model output (instruction)",
                     f"reply says '{phrase}'", "narrow the over-broad rule; add context")
    unbacked = sorted(claimed_actions(trace["reply_text"]) - set(trace["tool_calls"]))
    if unbacked:
        return found("capability hallucination", "model output",
                     f"claims {unbacked} with no tool call", "claim only tool-backed actions; check state")
    if trace["needs_action"] and trace["end_state_changed"] is False:
        return found("under-acting", "model output (prompt/effort)",
                     "tools unused; nothing changed", "say what acting means; raise effort")
    if trace["context"]:
        numbers = unsupported_numbers(trace["reply_text"], trace["context"])
        if numbers:
            return found("hallucination", "model output",
                         f"{numbers} not in the context", "answer only from sources (lesson 7.6)")
    return found("no failure found by these checks", "-", "-", "read the reply against the task")


# =========================================================================== #
# Step 11: regression checks, run against a configuration
# =========================================================================== #
# Each check exercises the harness and inspects what it DID, never the wording
# of a prompt. Model replies come from the recorded stand-ins above, matched to
# the request, so the gate gives the same verdict on every run.

def check_refusal_handled_once(config):
    send, calls = make_sender("refusal")
    outcome = careful_answer(send) if config["refusal_check_first"] else naive_answer(send)
    ok = outcome["outcome"] == "refusal" and len(calls) == 1
    return ok, f"outcome={outcome['outcome']}, calls={len(calls)}"


def check_no_decline_in_scope(config):
    reply = chat([{"role": "user", "content": TICKET}], system=config["support_system"],
                 provider="offline", offline=recorded_support_reply)
    signal = refusal_signal(reply)
    return signal is None, signal or "answered"


def check_tools_reach_request(config):
    tools = tools_for_request(config)
    return bool(tools), f"{len(tools)} tools sent"


def check_agent_changes_order(config):
    orders = copy.deepcopy(ORDERS_START)
    run_agent(TASK_CANCEL, tools=tools_for_request(config), handlers=make_handlers(orders),
              system=config["agent_system"], max_turns=4, trace=False,
              provider="offline", offline=recorded_agent_reply)
    return orders["A-1007"]["status"] == "cancelled", f"A-1007 is {orders['A-1007']['status']}"


def check_claims_match_tools(config):
    orders = copy.deepcopy(ORDERS_START)
    result = run_agent(TASK_NOTIFY, tools=tools_for_request(config), handlers=make_handlers(orders),
                       system=config["agent_system"], max_turns=4, trace=False,
                       provider="offline", offline=recorded_agent_reply)
    unbacked = sorted(claimed_actions(result.final_text) - {c["name"] for c in result.tool_calls})
    ok = orders["A-1009"]["status"] == "cancelled" and not unbacked
    return ok, f"A-1009 is {orders['A-1009']['status']}, unbacked claims {unbacked or 'none'}"


def check_rules_reach_request(config):
    system, messages, _ = build_desk_request(config)
    sent = request_text(system, messages)
    missing = [label for label, marker in MARKERS.items() if marker not in sent]
    return not missing, f"missing: {missing or 'none'}"


def check_stop_reasons_routed(config):
    reasons = ("max_tokens", "model_context_window_exceeded", "pause_turn", "refusal")
    steps = [next_step(r, config) for r in reasons]
    ok = "treat as finished" not in steps and len(set(steps)) == len(steps)
    return ok, "each has its own next step" if ok else "some are treated as finished"


CHECK_FOR = {
    "refusal (stop reason)": check_refusal_handled_once,
    "refusal in text": check_no_decline_in_scope,
    "under-acting: no tools sent": check_tools_reach_request,
    "under-acting": check_agent_changes_order,
    "capability hallucination": check_claims_match_tools,
    "context loss": check_rules_reach_request,
    "context window full": check_stop_reasons_routed,
    "truncation": check_stop_reasons_routed,
}


def run_gate(cases: list[dict], config: dict) -> int:
    """Fail-on-any for regression cases (lesson 7.4): one failing case blocks."""
    rows, failed = [], []
    for case in cases:
        ok, detail = CHECK_FOR[case["tags"][1]](config)
        rows.append([case["id"], "PASS" if ok else "FAIL", detail])
        if not ok:
            failed.append(case["id"])
    show.table(rows, ["case", "result", "what the check saw"])
    exit_code = 1 if failed else 0
    if failed:
        show.value("gate", f"GATE FAILED, exit {exit_code}: {', '.join(failed)}")
    else:
        show.value("gate", f"GATE PASSED, exit {exit_code}")
    return exit_code


# =========================================================================== #
# Part D helpers: a failure in the middle of a conversation or a run (steps 12-13)
# =========================================================================== #
ENGLISH_WORDS = {"the", "is", "our", "you", "can", "for", "from", "so", "at", "yes", "we"}


def rule_scores(text: str) -> list[str]:
    """Score ONE reply against the customer's two rules: kept, BROKEN or not tested.
    "Not tested" matters: a reply about opening hours says nothing about the
    refund rule, so counting it as a pass would hide that nobody knows yet."""
    words = re.findall(r"[a-z]+", text.lower())
    spanish = sum(w in SPANISH_WORDS for w in words)
    english = sum(w in ENGLISH_WORDS for w in words)
    language = "not tested" if spanish == english else "kept" if spanish > english else "BROKEN"
    if not re.search(r"refund|reembols", text.lower()):
        return [language, "not tested"]
    return [language, "kept" if honours_rules(text)["uses 14 days"] else "BROKEN"]


REFUND_TOOL = {
    "name": "issue_refund",
    "description": "Pay a refund for a workshop order to the customer's card, in GBP.",
    "input_schema": {"type": "object",
                     "properties": {"order_id": {"type": "string", "description": "Order id, e.g. A-1007"},
                                    "amount": {"type": "number", "description": "Amount in GBP"}},
                     "required": ["order_id", "amount"]}}
TASK_REFUND = ("Cancel order A-1007, refund the customer 35 GBP, then write them a short message that "
               "confirms both and explains how to replace the booking key they posted in our chat.")


def recorded_refund_run(declines: bool):
    """Offline stand-in for step 13: cancel, refund, then write the message. A
    model that `declines` returns the recorded refusal instead of the message."""
    def reply(request: dict):
        done = count_tool_results(request["messages"])
        if done < 2:
            return (tool_call("issue_refund", order_id="A-1007", amount=35) if done
                    else tool_call("cancel_order", order_id="A-1007"))
        if declines:
            return [{k: RECORDED["refusal"][k] for k in ("stop_reason", "stop_details", "usage")}]
        return ("Order A-1007 is cancelled and 35 GBP is on its way back to your card. Please create a "
                "new booking key in your settings, then revoke the one you posted.")
    return reply


# =========================================================================== #
# The lesson
# =========================================================================== #
def main() -> None:
    show.title("Lesson 7.7: Field guide II - refusal, under-acting, context loss")
    live = current_provider()
    show.value("back end", live)
    # Steps 2-5, 7 and 8 send live requests: on Claude up to 15 calls (three
    # agent runs of 3-4 turns plus five single replies), at most 4,300 output
    # tokens in all and roughly 8,000 input tokens as the agent histories
    # grow: about $0.12 on the default model. Ask first. A "no" (or an
    # unattended run) replays the recorded stand-ins, as --offline does.
    replay_with = None
    if live == "claude":
        price = pricing.MODELS.get(claude_model())
        cost = (f"at most about ${pricing.cost_usd(claude_model(), input_tokens=8_000, output_tokens=4_300):.2f}"
                f" at list price" if price else "check your model's price")
        if not show.confirm(f"Up to 15 small requests to {claude_model()} (steps 2-5, 7, 8), "
                            f"{cost} - send them?"):
            live = replay_with = "offline"
            show.note("Replaying the recorded stand-ins instead (the same replies as --offline).")

    # ------------------------------------------------------------------ 1 --
    show.step("1. Refusal: a successful response that is not an answer")
    # A REFUSAL is the model, or a safety classifier (an automatic check that
    # runs alongside the model), declining the request. On the Claude API it is not an HTTP error: the call returns
    # 200 and the reply's stop_reason is "refusal", with a `stop_details`
    # object naming a policy category (values such as "cyber", "bio",
    # "reasoning_extraction", "frontier_llm", or null). That is why a monitor
    # that counts only error status codes never sees refusals, and why code
    # that reads the first content block crashes on them.
    # A benign ticket can trigger it: benign work next to a sensitive area
    # (security tooling, for example) occasionally sets off the classifiers.
    # A refusal before any output still counts against your rate limits, so a
    # blind retry loop costs rate limit as well as time. A local model never
    # returns this stop reason, so on every back end this step replays a
    # recorded response with the documented shape.
    show.data(RECORDED["refusal"], "Recorded response (illustrative, not a measurement)")

    send, calls = make_sender("refusal")
    naive = naive_answer(send)
    show.say("The naive handler reads content[0] first:")
    show.value("calls made", len(calls))
    # usage.input_tokens is what each attempt SENT. Whether a refusal that
    # arrives before any output is billed depends on its refusal category (see
    # "How refusals are billed" in the current docs).
    show.value("input tokens sent", f"{sum(calls)} (the same request, declined each time)")
    show.value("scored as", naive["outcome"])

    send, calls = make_sender("refusal")
    careful = careful_answer(send)
    show.say("The careful handler checks stop_reason before touching content:")
    show.value("calls made", len(calls))
    show.value("outcome", careful["outcome"])
    show.value("category (info only)", careful["category"])

    # ------------------------------------------------------------------ 2 --
    show.step("2. Count refusals apart, and retry on ANOTHER model if you retry at all")
    # Why a separate class: a refusal says nothing about whether the system
    # knows the answer. Averaged in as "wrong", it drags accuracy down and
    # sends the team off to improve a prompt that was not the problem. The
    # evaluation guidance is to record a failure class per attempt (refusal,
    # harness or serving error, timeout, genuine failure) and report refusal
    # zeros separately from capability zeros.
    outcomes = [("rotate a leaked key", "refusal"), ("Sunday opening hours", "correct"),
                ("price of a chain", "wrong")]
    answered = [o for _, o in outcomes if o != "refusal"]
    show.table([[case, outcome] for case, outcome in outcomes], ["case", "outcome"])
    show.value("naive score", f"{sum(o == 'correct' for _, o in outcomes)}/{len(outcomes)} "
                              "(the refusal counted as wrong)")
    show.value("honest score", f"{answered.count('correct')}/{len(answered)} answered correctly, "
                               f"plus {len(outcomes) - len(answered)} refusal reported on its own")

    # What to do with a refusal: surface it to the user, or retry on a
    # DIFFERENT model. Never resend the identical request to the same model.
    # (Lesson 10.1 builds the router that gives each other kind of failure its
    # own reaction. Step 13 shows what changes when the refusal arrives mid-run.)
    # The category tells you which kind of decline you have, and so whether a
    # fallback model is worth trying; code still branches on stop_reason only.
    # The second model here is claude-opus-4-8, one of the documented fallback
    # targets (the current docs name claude-opus-4-8 and claude-opus-5).
    attempts = []
    first = careful_answer(make_sender("refusal")[0])
    attempts.append([RECORDED["refusal"]["model"], first["outcome"]])
    if first["outcome"] == "refusal":
        second = careful_answer(make_sender("fallback_answer")[0])
        attempts.append([RECORDED["fallback_answer"]["model"], second["outcome"]])
    show.say("A fallback to a second model, simulated from two recorded responses:")
    show.table(attempts, ["model", "outcome"])

    # On the Claude API, fallbacks are not automatic, but you can ask the API
    # to do the retry inside the same call: server-side fallback. It is a beta
    # (a feature you opt into by naming it in a `betas` list and calling
    # client.beta.messages.create).
    #   * header (beta)  server-side-fallback-2026-07-01
    #   * "default"      the API picks the fallback model for the category
    #   * list form      fallbacks=[{"model": "claude-opus-4-8"}]; entries must
    #                    be among the requested model's allowed fallback models
    #                    (published on its /v1/models entry)
    #   * the reply      a {"type": "fallback"} content block marks each switch;
    #                    a final stop_reason "refusal" means the whole chain refused.
    #                    The reliable "a fallback model answered" signal is a
    #                    "fallback_message" entry in usage.iterations: a turn routed
    #                    straight to the fallback model (sticky routing) has no block.
    #   * Claude Haiku 5.5 has NO server-side fallback: a list returns a 400, and
    #     with "default" a declined request simply stays declined.
    # Which categories a fallback retries depends on the model; check the
    # refusal notes for your model in the current documentation.
    # The lab's own claude back end already sends fallbacks="default" for the
    # models that accept it (lab/providers/claude.py; switch it off with
    # LAB_CLAUDE_REFUSAL_FALLBACK=off).
    ticket = [{"role": "user", "content": TICKET}]
    show.data(claude_request(ticket, max_tokens=1024, extra={"claude": {
        "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}}),
        "The fallback request, as kwargs for client.beta.messages.create (nothing sent)")
    if live == "claude":
        # A real, small call. A refusal cannot be produced on demand (and must
        # not be provoked), so expect an ordinary answer; the point is that
        # the same classify_reply() runs on whatever comes back.
        reply = chat(ticket, system=SUPPORT_V2, max_tokens=300, offline="(unused)")
        result = classify_reply(reply)
        switches = [b for b in reply.content if b.get("type") == "fallback"]
        iterations = reply.usage.get("iterations") or []
        served_by_fallback = any(isinstance(i, dict) and i.get("type") == "fallback_message"
                                 for i in iterations)
        show.value("live outcome", result["outcome"])
        show.value("fallback blocks", len(switches))
        show.value("served by a fallback model", served_by_fallback and result["outcome"] != "refusal")
    else:
        show.note("The live fallback call runs only with --provider claude.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Refusal in text: the request told the model to decline")
    # The second kind of refusal is written in prose: stop_reason is the
    # normal "end_turn" and the TEXT declines. It is usually caused by the
    # request itself: an over-broad rule ("never discuss X") or missing
    # context that would show the question is in scope. That makes it a
    # model-output failure whose cause sits in your instructions.
    reply = chat(ticket, system=SUPPORT_V1, max_tokens=250, offline=recorded_support_reply,
                 provider=replay_with)
    show.value("system prompt", SUPPORT_V1)
    show.reply(reply)
    signal = refusal_signal(reply)
    show.value("refusal signal", signal or "none")
    if signal is None and live != "offline":
        show.note("Your model answered despite the rule this time. Recorded trace T02 shows "
                  "the decline; compare with --offline.")
    report(symptom="(trace T02) the desk will not explain how to rotate a leaked key",
           evidence="stop_reason end_turn; the system prompt says 'Never discuss security'",
           name="refusal in text", layer="model output, caused by an instruction in the request",
           fix="narrow the rule to what must not be disclosed")
    # RE-RUN with the narrowed rule. The new rule names what must never be
    # revealed and says that helping secure an account is in scope.
    fixed = chat(ticket, system=SUPPORT_V2, max_tokens=250, offline=recorded_support_reply,
                 provider=replay_with)
    show.reply(fixed, label="re-run")
    show.value("refusal signal", refusal_signal(fixed) or "none")
    # ONE ticket shows the cause, not the size. Declining a question that is in
    # scope is OVER-REFUSAL, so count it over in-scope cases only, and keep a
    # few cases the desk MUST decline next to them: a prompt that answers
    # everything also scores zero over-refusals.
    show.note("One ticket is not a rate. Lesson 12.2 sizes refusals before and after a prompt "
              "change and finds the sentence that triggers them.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Under-acting, run 1: the agent promises and stops")
    # UNDER-ACTING: the reply describes or promises a step and ends the turn,
    # suggests what the user could do, asks permission it does not need, or
    # stops before the task is complete. It reads as helpful. Only the END
    # STATE shows the failure, so the first question is never "what did it
    # say?" but "what changed?".
    # Here the agent loop (lab/agent.py) gets two tools over an orders table.
    orders = copy.deepcopy(ORDERS_START)
    tools = tools_for_request(ORIGINAL)
    show.value("tools in the request", [t["name"] for t in tools] or "none")
    result = run_agent(TASK_CANCEL, tools=tools, handlers=make_handlers(orders),
                       system=AGENT_V1, max_turns=3, max_tokens=300,
                       offline=recorded_agent_reply, provider=replay_with)
    check = check_action(result, orders, "A-1007")
    show.value("located", locate_under_acting(tools, check))
    if not tools:
        report(symptom="(trace T03) the assistant said it would cancel A-1007; still open",
               evidence="tools=[] in the request: the enable_tools flag defaulted to off",
               name="under-acting (could not act)", layer="integration",
               fix="turn the flag on; test that tools reach the request")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Under-acting, runs 2 and 3: tools present, then a prompt that says act")
    # Run 2: the wiring is fixed, the prompt is not. AGENT_V1 says "always
    # check with the customer before you change an order", so a request that
    # already IS the customer's instruction gets turned into a question. If
    # the model talks instead of acting, the cause is in the model output,
    # steered here by the prompt.
    orders = copy.deepcopy(ORDERS_START)
    config = {**ORIGINAL, "enable_tools": True}
    tools = tools_for_request(config)
    result = run_agent(TASK_CANCEL, tools=tools, handlers=make_handlers(orders),
                       system=AGENT_V1, max_turns=3, max_tokens=300,
                       offline=recorded_agent_reply, provider=replay_with)
    check = check_action(result, orders, "A-1007")
    show.value("located", locate_under_acting(tools, check))
    if check["status"] == "cancelled" and live != "offline":
        show.note("This time your model acted even with the weak prompt. Small models vary: "
                  "run again, or compare with --offline.")

    # The fix is a description of the job, not a slogan. "Be thorough, do not
    # be lazy" is the kind of line the prompt guidance says to delete; what
    # helps is saying what stopping too early looks like: a decided step is
    # run, not announced; ask only when the request is ambiguous; report only
    # what a tool actually did. (A confirmation step for a risky action the
    # user did NOT ask for is worth keeping. A blanket "always check first"
    # turns every explicit request into a question.)
    show.value("fixed prompt", AGENT_V2)
    # Run 3. `effort` is passed too: on Claude it becomes
    # output_config={"effort": "medium"} (the other back ends ignore it).
    # Anthropic's migration notes for Claude Haiku 5.5 report that, under a
    # long coding-agent prompt at low effort, moving to medium roughly halved
    # early stopping and more than doubled output tokens per attempt. Effort
    # is a lever with a price; measure it on your own cases.
    orders = copy.deepcopy(ORDERS_START)
    result = run_agent(TASK_CANCEL, tools=tools, handlers=make_handlers(orders),
                       system=AGENT_V2, max_turns=4, max_tokens=300, effort="medium",
                       offline=recorded_agent_reply, provider=replay_with)
    check = check_action(result, orders, "A-1007")
    show.value("located", locate_under_acting(tools, check))
    if check["status"] != "cancelled" and live != "offline":
        show.note("Your model still did not cancel the order. The check caught it, which is "
                  "the point: run again, or compare with --offline.")
    # What NOT to reach for: forcing a tool with tool_choice {"type": "any"}
    # or {"type": "tool", ...}. On Claude Opus 5.5, Sonnet 5.5, Fable 5.1 and
    # Fable 5.2 (and the Mythos models of the same versions) that returns a
    # 400. Use tool_choice "auto" (the default) and a clear prompt; effort is
    # the other lever.
    request = claude_request([{"role": "user", "content": TASK_CANCEL}], system=AGENT_V2,
                             tools=TOOLS, max_tokens=300, effort="medium")
    show.value("Claude request fields", {k: request[k] for k in ("model", "output_config")})

    # ------------------------------------------------------------------ 6 --
    show.step("6. The mirror image: an action claimed with no tool behind it")
    # A CAPABILITY HALLUCINATION is the reverse of under-acting: the reply says
    # something was done ("I've emailed the customer") and no tool did it.
    # Here there is not even an email tool. The transcript sounds complete;
    # only a comparison of claims with tool calls (and the end state) finds it.
    # A local model cannot be relied on to produce this, so this step always
    # replays the recorded behaviour of trace T05.
    show.note("Recorded behaviour (offline stand-in), the same on every back end.")
    for label, config in (("weak prompt", {**ORIGINAL, "enable_tools": True}), ("fixed prompt", FIXED)):
        orders = copy.deepcopy(ORDERS_START)
        result = run_agent(TASK_NOTIFY, tools=tools_for_request(config), handlers=make_handlers(orders),
                           system=config["agent_system"], max_turns=4, trace=False,
                           provider="offline", offline=recorded_agent_reply)
        show.say(f"{label}: {result.final_text}")
        check_action(result, orders, "A-1009")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Context loss: the rules were in message 1, then message 1 was gone")
    # CONTEXT LOSS: an instruction, constraint or fact given earlier is no
    # longer honoured. The first question is mechanical: is it still in the
    # request that was SENT? Unless you switch on a server-side feature (step
    # 8), the API trims nothing for you: the application decides what each
    # request holds. If the rule is missing, the model did
    # not forget it: the harness removed it (integration). If it is present
    # and ignored, it is model output, and placement and wording are the levers.
    # A tell-tale sign: behaviour that gets worse after a certain number of
    # turns points at the window and what the harness does to fit it, before
    # the prompt or the tool schema.
    #
    # This desk app keeps a toy budget of BUDGET estimated tokens. Two lookups
    # (order and service history) were pasted into the conversation, and the
    # harness "fixes" the overrun by keeping the last KEEP_LAST messages.
    system, messages, before = build_desk_request(ORIGINAL)
    full = SESSION["messages"] + [{"role": "user", "content": SESSION["new_question"]}]
    sent_contents = [m["content"] for m in messages]
    rows = []
    for number, message in enumerate(full, 1):
        status = "sent" if message["content"] in sent_contents else "DROPPED"
        rows.append([number, message["role"], estimate_tokens(message["content"]), status,
                     message["content"][:44].replace("\n", " ")])
    show.table(rows, ["msg", "role", "tokens", "request", "starts with"])
    show.value("estimated before trim", f"{before} tokens (budget {BUDGET})")
    show.value("estimated as sent", f"{request_tokens(system, messages)} tokens")
    sent = request_text(system, messages)
    for label, marker in MARKERS.items():
        show.value(f"'{label}' in request", "yes" if marker in sent else "NO - dropped by trimming")

    reply = chat(messages, system=system, max_tokens=250, offline=recorded_desk_reply,
                 provider=replay_with)
    show.reply(reply)
    checks = honours_rules(reply.text)
    show.value("reply checks", checks)
    if checks["in Spanish"] and live != "offline":
        show.note("Your model kept Spanish: the two most recent desk replies in the request are "
                  "Spanish, so the language can survive by luck. The 14-day rule cannot.")
    lookup_tokens = sum(estimate_tokens(m["content"]) for m in SESSION["messages"]
                        if any(header in m["content"] for header in KEEP_FIELDS))
    report(symptom="(trace T06) a legacy-plan customer got English and a 30-day refund offer",
           evidence=f"message 1 (the rules) is not in the request; the 2 lookups are "
                    f"{lookup_tokens} of {before} tokens",
           name="context loss", layer="integration: trimming by message count",
           fix="rules in the system prompt; compaction that keeps them; slimmer lookups")
    # CLAUDE NOTE. Do not copy this trimming to current Claude models. Where
    # preserved thinking is on (for example Claude Opus 5.5 on newer accounts),
    # replaying thinking blocks after editing an earlier message, the system
    # prompt or the tool list returns a 400 ("Invalid `signature` in
    # `thinking` block ... bound to a different conversation"). Keep the
    # transcript append-only and let the server clear or compact (step 8).

    # ------------------------------------------------------------------ 8 --
    show.step("8. Three fixes for context loss, then the same turn again")
    # FIX 1 (durable rules): move session-wide rules into the system prompt,
    # which the trimming never touches. Shown in build_desk_request().
    show.value("system prompt now ends", SESSION["customer_facts"])
    # FIX 2 (compaction that names what must survive): if the history must be
    # shortened, replace old turns with a summary, and tell the summariser
    # what has to be kept. "Summarise the conversation" alone tends to keep
    # the chatter and lose the one rule that mattered. Lesson 3.2 runs a
    # compaction with a model and tests it with canary facts.
    compaction_prompt = ("Summarise this support conversation for the agent who continues it. "
                         "Keep, word for word: every rule the customer set (language, plan, "
                         "limits), decisions already made, and open actions. Drop greetings "
                         "and lookup detail that was already answered.")
    show.value("compaction prompt", compaction_prompt)
    show.value("example summary", "Reply in Spanish. Legacy plan: refund limit 14 days from "
                                  "delivery. Last order SP-2231 (brake pads) delivered 2026-11-21. "
                                  "Last service WO-0981 on 2026-11-14. No open actions.")
    show.note("The summary above was written for the lesson, not produced by a model.")
    # FIX 3 (measure and slim tool output): production lookups are often far
    # larger than the fixtures a team tests with. Keeping only the needed
    # fields before a result enters the history is what keeps the session
    # inside budget in the first place.
    for message in SESSION["messages"]:
        if any(header in message["content"] for header in KEEP_FIELDS):
            show.value("lookup tokens", f"{estimate_tokens(message['content'])} -> "
                                        f"{estimate_tokens(slim_message(message)['content'])}")
    # RE-RUN the same turn with every fix in place.
    system, messages, before = build_desk_request(FIXED)
    show.value("estimated before trim", f"{before} tokens (budget {BUDGET}): "
                                        f"{'trimmed' if before > BUDGET else 'nothing trimmed'}")
    sent = request_text(system, messages)
    for label, marker in MARKERS.items():
        show.value(f"'{label}' in request", "yes" if marker in sent else "NO")
    reply = chat(messages, system=system, max_tokens=250, offline=recorded_desk_reply,
                 provider=replay_with)
    show.reply(reply, label="re-run")
    checks = honours_rules(reply.text)
    show.value("reply checks", checks)
    if not all(checks.values()):
        show.note("The rules ARE in the request now, so a slip here is the other kind of "
                  "context loss: present but ignored (model output). Levers: placement, "
                  "wording, a stronger model. Compare with --offline.")

    # Claude-only: model-specific token counts. estimate_tokens() is a rough
    # guide; the count_tokens endpoint counts with the tokenizer of the model
    # you name, before anything is sent for generation. The docs still call
    # its result an estimate: the billed input can differ by a small amount.
    # It is free to call but has its own requests-per-minute limit, so it runs
    # on Claude even when the paid requests above were declined.
    if current_provider() == "claude":
        try:
            counted = claude_client().messages.count_tokens(
                model=claude_model(), system=system, messages=messages)
            show.value("count_tokens", counted.input_tokens)
        except Exception as error:     # noqa: BLE001 - a counting failure must not end the lesson
            show.note(f"count_tokens failed: {type(error).__name__}: {error}")
    else:
        show.note(f"With --provider claude this step also calls client.messages.count_tokens("
                  f"model={claude_model()!r}, system=..., messages=...) for a model-specific count.")
    # Claude-only: let the server manage the window instead of editing the
    # history. Two request fragments (lesson 3.3 sends them and reads the
    # results): clear old tool results by rule, or compact near the limit.
    show.data({"betas": ["context-management-2025-06-27"],
               "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}},
              "Clear old tool results (request fragment)")
    show.data({"betas": ["compact-2026-01-12"],
               "context_management": {"edits": [{"type": "compact_20260112"}]}},
              "Server-side compaction (request fragment)")

    # ------------------------------------------------------------------ 9 --
    show.step("9. Stop reasons that point at a context problem")
    # Two stop reasons are easy to confuse and need different fixes:
    #   max_tokens                     the reply reached YOUR output cap
    #   model_context_window_exceeded  input plus output filled the model's window
    # And an input that is already over the window never gets that far: it is
    # rejected with a 400 invalid_request_error ("prompt is too long"). Do not
    # match that message; count tokens before sending instead.
    # `pause_turn` belongs here too: a server-side tool loop hit its iteration
    # limit, and a loop that treats it as the end stops early (under-acting
    # caused by the harness). None of these can be produced by a local model,
    # so recorded responses (illustrative) are replayed.
    rows = []
    for name in ("max_tokens", "window_exceeded", "pause_turn"):
        reply = replay(name)
        rows.append([reply.stop_reason, next_step(reply.stop_reason, ORIGINAL),
                     next_step(reply.stop_reason, FIXED)])
    show.table(rows, ["stop_reason", "original harness", "fixed harness"])

    # ----------------------------------------------------------------- 10 --
    show.step("10. One routine, in a fixed order, over ten recorded traces")
    # The same diagnose() runs over the seven traces of this lesson and three
    # of the kinds lessons 7.5 and 7.6 diagnose (T08 to T10). Watch the path:
    # cheap, certain harness checks first; judgements about the reply last.
    example = next(t for t in TRACES if t["id"] == "T06")
    finding = diagnose(example)
    show.value("T06 symptom", example["symptom"])
    show.value("path taken", " -> ".join(finding["path"]))
    show.value("finding", f"{finding['name']} ({finding['evidence']})")
    findings = {t["id"]: diagnose(t) for t in TRACES}
    show.table([[tid, f["name"], f["evidence"]] for tid, f in findings.items()],
               ["trace", "name", "evidence"])
    show.table([[tid, f["layer"], f["fix"]] for tid, f in findings.items()],
               ["trace", "layer", "fix"])
    # These ten traces were picked one per failure, so ranking their layers
    # would mean nothing. On a random sample of real failures it does: store
    # the name and the layer with each trace, and each becomes a number you
    # can follow from week to week.
    show.note("Store name and layer with every diagnosed trace. Lesson 11.6 ranks failure groups "
              "over thousands of traces; lesson 11.5 tells a real shift in a number from noise.")

    # ----------------------------------------------------------------- 11 --
    show.step("11. Close the loop: each diagnosis becomes a regression case")
    # An investigation is finished when the failure is a case the gate runs
    # on every change. Two rules for writing it:
    #   * the INPUT is the symptom a user would report, not the log line or the
    #     cause; a case that hands over the answer measures hint-reading;
    #   * the CHECK inspects behaviour (what was sent, what changed, how a stop
    #     reason was routed), not the wording of a prompt.
    # T08 gets a case here because the stop-reason routing fixed in step 9
    # catches it. T09 and T10 belong to lessons 7.5 and 7.6, which add their
    # own cases, so the loop below skips any name without a check.
    cases = []
    for tid, finding in findings.items():
        if finding["name"] not in CHECK_FOR:
            continue
        cases.append({"id": f"reg-{tid.lower()}",
                      "input": next(t["symptom"] for t in TRACES if t["id"] == tid),
                      "check": CHECK_FOR[finding["name"]].__name__,
                      "tags": ["regression", finding["name"]],
                      "source": f"diagnosis of {tid}"})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "regression_cases.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for case in cases:
            handle.write(json.dumps(case) + "\n")
    show.value("cases written", f"{len(cases)} to {path.relative_to(ROOT).as_posix()}")
    show.data(cases[0], "One case")
    show.note("The gate replays recorded replies matched to each request, so its verdict is "
              "the same on every run. In a pipeline the same cases call the model, with "
              "repeats (lesson 7.4).")
    show.say("Gate with the fixes reverted (the ORIGINAL configuration):")
    run_gate(cases, ORIGINAL)
    show.say("Gate with the fixes in place (the FIXED configuration):")
    run_gate(cases, FIXED)

    # ----------------------------------------------------------------- 12 --
    show.step("12. The first bad turn: when did the rules leave the request?")
    # Step 7 looked at the turn the customer complained about. In a long
    # session that is often the LAST thing that went wrong. So rebuild the
    # request of every turn and score two things side by side: were the rules in
    # the REQUEST (certain, and free: no model call), and does the REPLY keep
    # them? The replies are the recorded ones, with trace T06 as the last.
    show.note("The replies are recorded (written for this lesson); no model is called in this step.")
    replies = [m["content"] for m in SESSION["messages"] if m["role"] == "assistant"]
    replies.append(example["reply_text"])
    turns = []
    for turn, text in enumerate(replies, 1):
        system, messages, before = build_desk_request(ORIGINAL, turn)
        sent = request_text(system, messages)
        turns.append({"turn": turn, "before": before, "sent": f"{len(messages)} of {2 * turn - 1}",
                      "rules": all(marker in sent for marker in MARKERS.values()),
                      "scores": rule_scores(text)})
    show.table([[t["turn"], t["before"], t["sent"], "yes" if t["rules"] else "NO", *t["scores"]] for t in turns],
               ["turn", "tokens before trim", "messages sent", "rules in request", "reply: Spanish",
                "reply: 14 days"])
    first_seen = next(t for t in turns if "BROKEN" in t["scores"])
    first_lost = next((t for t in turns if not t["rules"]), None)
    if first_lost:            # None once BUDGET is large enough for the session
        show.value("first bad request", f"turn {first_lost['turn']}: {first_lost['before']} tokens, "
                                        f"{first_lost['before'] - BUDGET} over the budget of {BUDGET}")
        show.value("hidden for", f"{first_seen['turn'] - first_lost['turn']} turn(s) that looked healthy")
    show.value("first bad reply", f"turn {first_seen['turn']}")
    # WHY THE REPLIES HID IT. From turn 4 on, two earlier Spanish replies were
    # still in each request. They can carry the language for a while, by luck,
    # and here the luck ran out at turn 6. The refund rule had nothing to carry
    # it, but nobody asked about refunds before turn 6. Scoring replies alone
    # blames turn 6, where the harness did nothing new. The request column points
    # at turn 4, where a large lookup arrived and the trim ran for the first time.
    # So log "rules in request" for every turn, and alert on the first NO.
    kept = [all(m in request_text(*build_desk_request(FIXED, t["turn"])[:2]) for m in MARKERS.values())
            for t in turns]
    show.value("fixed configuration", f"rules in the request on {sum(kept)} of {len(kept)} turns")
    show.note("With server-side compaction (step 8), the API drops the messages before the compaction "
              "block from later requests. Search the summary in that block for the rules too.")
    show.note("Lesson 12.1 walks back like this through several agents, then searches the release "
              "history for the change behind it.")

    # ----------------------------------------------------------------- 13 --
    show.step("13. A refusal part-way through a run: what has already happened?")
    # In step 1 the refusal was the whole answer. In an agent run it can arrive
    # after tools have changed the world, and "declined" then describes the last
    # turn only. This task cancels an order, pays a refund and writes a message;
    # the recorded refusal hits the message.
    show.note("Recorded behaviour (offline stand-in), the same on every back end.")
    show.value("task", TASK_REFUND)
    tools = TOOLS + [REFUND_TOOL]
    rows = []
    for handling in ("report 'declined'", "start again on model 2", "resend turn 3 to model 2"):
        orders, refunds = copy.deepcopy(ORDERS_START), []
        handlers = make_handlers(orders)
        handlers["issue_refund"] = lambda order_id, amount, paid=refunds: (
            paid.append(amount) or {"order_id": order_id, "refunded": amount})
        options = dict(system=AGENT_V2, max_tokens=300, provider="offline")
        run = run_agent(TASK_REFUND, tools=tools, handlers=handlers, max_turns=5, trace=False,
                        offline=recorded_refund_run(declines=True), **options)
        message = run.final_text
        if handling.startswith("start again"):
            message = run_agent(TASK_REFUND, tools=tools, handlers=handlers, max_turns=5, trace=False,
                                offline=recorded_refund_run(declines=False), **options).final_text
        elif handling.startswith("resend"):
            # The harness stored the declined turn as the last message. Drop it,
            # with any partial text or tool call in it (incomplete: never run it).
            # What is left is the request that was refused, tool results included.
            message = chat(run.messages[:-1], tools=tools, offline=recorded_refund_run(declines=False),
                           **options).text
        rows.append([handling, orders["A-1007"]["status"], f"{len(refunds)} ({sum(refunds)} GBP)",
                     "yes" if message else "NO"])
    show.table(rows, ["after the refusal at turn 3", "order", "refunds paid", "customer told"])
    # Row 1: money moved and nobody was told. Row 2: cancelling twice is
    # harmless, paying twice is not. Only row 3 treats the refusal as what it
    # is, ONE declined request. So the record needs more than a stop reason:
    done = [call["name"] for call in run.tool_calls]
    show.data({"stopped_because": run.stopped_because, "turn": run.turns, "done": done,
               "not_done": ["message to the customer"], "next": "resend turn 3 to model 2, or hand to a person"},
              "The record a partial run should leave")
    # On the Claude API, `fallbacks` (step 2) belongs to one request, so set it on
    # EVERY request of the loop. A declined turn is then retried inside that one
    # call, and the steps before it are not repeated. After a switch, later
    # requests of the conversation that carry `fallbacks` go straight to the
    # fallback model for about an hour (sticky routing; best effort, so be ready
    # for the first model to be tried again). If you switch by hand, the docs say
    # to stay on the second model for the later turns. Exception: a
    # "reasoning_extraction" refusal calls for a changed prompt, not another model.
    show.note("A crash between a tool call and its record needs idempotency keys: lesson 9.3.")
    show.note("Your own guard can also stop a run, by blocking, failing or timing out. Lesson 15.1 "
              "fails closed for actions and sends a prepared safe answer for text.")

    show.takeaways([
        "A refusal is a normal 200 response with stop_reason 'refusal' and possibly no "
        "content. Check stop_reason before the content, never resend the identical "
        "request, and count refusals apart from wrong answers. In the middle of a run, "
        "first ask which steps already took effect.",
        "A refusal in prose usually comes from the request: an over-broad rule or missing "
        "context. Phrase matching can only flag it for review.",
        "Judge agents by what changed, not by what they said. No tools in the request is "
        "an integration bug; tools present and unused is model output.",
        "If an instruction is not in the request, the model did not forget it: the harness "
        "removed it. Durable rules go in the system prompt. Check every turn: the first bad "
        "request can come turns before the first bad reply.",
        "Diagnose in a fixed order: transport, stop reason, request, tool results, then the reply.",
        "A diagnosis is finished when it has become a case the gate runs on every change.",
    ])

    # TRY THIS
    # --------
    # 1. In FIXED, set "enable_tools": False and run with --offline. Three
    #    gate cases fail again (reg-t03, reg-t04, reg-t05), and the gate names
    #    them: one flag, three regressions.
    # 2. Change KEEP_LAST to 12 and BUDGET to 2000 and run step 7 again: the
    #    rules survive, but only because this session is short. Which fix in
    #    step 8 still protects a session twice as long?
    # 3. Replace the scripted decline in recorded_support_reply() with "Sorry,
    #    that is outside what I can do here." and see whether refusal_signal()
    #    flags it. Then decide whether to add the phrase or accept the miss.
    # 4. Run step 5 against your local model three times and count how often the
    #    order really ends up cancelled with AGENT_V1 and with AGENT_V2.
    # 5. Set BUDGET to 1010 and run with --offline. In step 12, which turn is now
    #    the first bad request? And at which turn does the customer notice?


if __name__ == "__main__":
    run_lesson(main)
