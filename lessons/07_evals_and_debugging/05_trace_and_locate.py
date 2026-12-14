"""
Lesson 7.5: Where did it break? Traces, test levels and the integration seam

WHAT YOU WILL LEARN
-------------------
* What a trace is: a record of every step of one run - the request exactly as
  sent, each tool call and result, the reply with its stop_reason and usage,
  what the parser made of it, and how long each step took.
* The four test levels (unit, functional, integration, end-to-end), what each
  one cannot see, and why silent failures gather at the seam between parts.
* How to reproduce a failure by replaying the recorded request, then bisect:
  change the scaffold and keep the model, or change the model and keep the
  scaffold.
* A short, ordered checklist that decides with evidence whether a failure
  lives in the integration layer (your code) or in the model output.
* Why a trace must also keep what each stage HANDED OVER: without it, a fact
  that retrieval never found can look the same as one the next stage dropped.

WHY IT MATTERS
--------------
"The bot gave a customer the wrong refund window" is a symptom. The same wrong
answer can come from a model that made something up, or from your own code
handing the model a mangled prompt. Teams that blame the model first switch
models, rewrite prompts and lose weeks, while the real bug is a format mismatch
that a five-line test would have caught. A trace turns "the case failed" into
"step two, the prompt builder, cut the policy off before the answer".

HOW TO RUN
----------
    python run.py 7.5                    your local Ollama model answers
    python run.py 7.5 --offline          scripted replies, same result every run
    python run.py 7.5 --provider claude  Claude (optional setup)

WORDS USED
----------
trace          the step-by-step record of one run, saved as a JSON file
span           one timed step inside a trace: stage, milliseconds, tokens, error, and
               for a stage that is not a model call, the output it handed over
scaffold       everything around the model: retrieval, prompt building, tools,
               parsing, the loop. Also called the harness.
seam           the handoff where one component's output becomes another's input
replay         sending the recorded request again, unchanged
bisect         changing one layer at a time to find which one holds the fault
retrieval miss the needed text exists, but the search did not return it
"""

import copy
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (ROOT, SetupError, chat, claude_request, current_provider,  # noqa: E402
                 run_lesson, show, text_of, tool_call)

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_7_5"        # traces written at run time go here
RECORDED_TRACE = DATA / "05_seam_failure_rep0.json"  # a saved copy you can open without running
QUESTION = "How many days do I have to return a bike part for a refund?"
SYSTEM = ("You answer customer questions for the Spoke & Sprocket bicycle workshop. "
          "Use only the policy context in the user message. Reply with one line that "
          "starts with 'ANSWER:'. If the context does not contain the answer, say so.")
MAX_TOKENS = 400

# =========================================================================== #
# The system under test: a four-stage answer pipeline
#     retrieve(question) -> build_prompt(question, chunks) -> model -> parse_reply(text)
# It contains ONE planted bug, at the seam between the first two stages.
# =========================================================================== #

def retrieve(question: str) -> list[dict]:
    """Return the three policy chunks that share the most words with the question.

    Its output is a list of RECORDS: {"id", "text", "score"}. That shape is the
    contract the next stage must honour. (Real systems use embeddings; simple
    word overlap keeps this deterministic and readable.)"""
    def words(text):
        return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3}
    asked = words(question)
    chunks = json.loads((DATA / "05_policy_chunks.json").read_text(encoding="utf-8"))
    scored = [{"id": c["id"], "text": c["text"],
               "score": round(len(asked & words(c["text"])) / len(asked), 2)} for c in chunks]
    return sorted(scored, key=lambda c: -c["score"])[:3]


MAX_CONTEXT_CHARS = 400


def build_prompt(question: str, chunks) -> str:
    """THE PLANTED BUG. This builder was written when retrieve() returned one
    plain string; the size guard `[:400]` was harmless then. retrieve() later
    started returning records, and nobody changed this line. Now str() turns the
    list into Python's printed form ("[{'id': 'kb-12', 'text': ...") and the cut
    lands in the middle of the sentence that answers the question, before the
    number of days. Nothing raises an
    error: each side still passes its own tests. That is a seam failure."""
    context = str(chunks)[:MAX_CONTEXT_CHARS]
    return f"Policy context:\n{context}\n\nQuestion: {question}"


def build_prompt_fixed(question: str, chunks) -> str:
    """The repaired builder: it honours the contract (a list of records) and
    joins whole chunk texts. A real size guard should drop whole chunks and say
    so, never cut a sentence silently."""
    context = "\n\n".join(f"[{c['id']}] {c['text']}" for c in chunks)
    return f"Policy context:\n{context}\n\nQuestion: {question}"


def parse_reply(text: str) -> str:
    """Pull the answer out of the reply: the line labelled ANSWER: if there is
    one, otherwise the first non-empty line. It rejects only an empty reply,
    because a parser stricter than the prompt fails good answers."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in lines:
        if line.upper().startswith("ANSWER:"):
            return line[len("ANSWER:"):].strip()
    if lines:
        return lines[0]
    raise ValueError("the reply contained no text to parse")


def answer_or_none(text: str):
    """parse_reply for the lesson's own checks: an empty reply gives None, not a crash."""
    try:
        return parse_reply(text)
    except ValueError:
        return None


def gives_right_window(answer) -> bool:
    """The case's pass condition: the policy says 45 days."""
    return bool(answer) and "45" in answer


# Offline, these functions play the model. Each one reads the request it is given,
# so the scripted "model" reacts to the prompt the way a real one would.
def scripted_desk_model(request: dict) -> str:
    """Model A: answers well from good context, and from memory from bad context."""
    if "45 days" in text_of(request["messages"][-1]["content"]):
        return "ANSWER: Unused parts can be returned for a refund within 45 days of purchase (kb-12)."
    return "ANSWER: You can return a part for a full refund within 30 days of purchase."


def scripted_model_b(request: dict) -> str:
    """Model B, a stand-in for 'a stronger model', given the same broken context."""
    return ("ANSWER: I cannot tell. The policy context looks like a cut-off data dump "
            "rather than readable policy text, so I do not know the refund window.")


# =========================================================================== #
# The tracer: plain functions that append to one dict per run
# =========================================================================== #
# A trace file holds three lists:
#   turns  the conversation in a common transcript layout: one entry per turn,
#          role = system | user | assistant | tool_call | tool_result; a tool call
#          is its own {"role": "tool_call", "name", "content"} entry with the
#          arguments as pretty-printed JSON. A person reads this list.
#   calls  every model request exactly as this code passed it to chat()
#          (system, messages, tools, max_tokens) with a fingerprint, and the
#          reply (content, stop_reason, usage, model). This is what makes replay
#          possible. The model id is not in the recorded request here (chat()
#          picks it from your settings); a production trace should store it and
#          every other field it sends, as step 7's full Claude request shows.
#   spans  per-step instrumentation: stage, milliseconds, tokens, error. It
#          changes the question from "why is it slow / costly / failing" to
#          "which step, on which request". A non-model span also keeps the
#          stage's output, which step 8 needs (what you may store: lesson 11.2).
# Without the recorded request you can only guess what the model saw. Log only
# the final answer and you cannot tell which step failed.
# The spans here are a FLAT list: enough for one pipeline whose steps run one after
# another. Once steps nest (a model call starts a tool, a tool starts a second
# agent), each span also needs an id of its own, the id of its trace and the id of
# its parent. Lesson 11.1 builds that tree and lists what to record on a model span,
# prompt version included.

def new_trace(run_id: str) -> dict:
    return {"id": run_id, "rep": 0, "turns": [], "calls": [], "spans": []}


def add_turn(trace: dict, role: str, content: str, name: str | None = None) -> None:
    turn = {"role": role, "content": content}
    if name:
        turn["name"] = name
    trace["turns"].append(turn)


def fingerprint(request: dict) -> str:
    """A short hash of the request. Same fingerprint = the same request, field for
    field (keys are sorted first, so the order of keys in a dict does not matter)."""
    canonical = json.dumps(request, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def run_stage(trace: dict, stage: str, func, *args):
    """Run one non-model stage, timing it and recording any exception in a span.
    The error is RECORDED and handed back to the caller; it is never turned
    into empty data that looks like success."""
    span = {"stage": stage, "ms": 0, "input_tokens": "", "output_tokens": "", "stop_reason": "", "error": None}
    trace["spans"].append(span)
    started = time.perf_counter()
    try:
        span["output"] = func(*args)    # the handoff itself: step 8 reads it
        return span["output"], None
    except Exception as error:          # noqa: BLE001 - every failure goes into the trace
        span["error"] = f"{type(error).__name__}: {error}"
        return None, span["error"]
    finally:
        span["ms"] = round((time.perf_counter() - started) * 1000)


def call_model(trace: dict, stage: str, request: dict, offline, provider: str | None = None):
    """Send one request through chat() and record request, reply and span."""
    span = {"stage": stage, "ms": 0, "input_tokens": 0, "output_tokens": 0, "stop_reason": "", "error": None}
    call = {"request": request, "fingerprint": fingerprint(request), "reply": None}
    trace["spans"].append(span)
    trace["calls"].append(call)
    started = time.perf_counter()
    try:
        reply = chat(request["messages"], system=request["system"], tools=request["tools"] or None,
                     max_tokens=request["max_tokens"], offline=offline, provider=provider)
    except SetupError:
        raise                           # the machine is not ready: let run_lesson explain how to fix it
    except Exception as error:          # noqa: BLE001 - a failed call is evidence; record it
        # The SDK's status errors (anthropic.APIStatusError and its subclasses)
        # carry structured fields: status_code, type, request_id and, when the
        # API sends one, error_code. Keep those; code should branch on them,
        # never on message text. (A connection error has none of them, and an
        # error from a local model is a plain lab error.) The message is kept
        # too, cut short, so a person reading the trace sees what happened.
        call["error"] = {"class": type(error).__name__, "message": str(error)[:300]}
        for field in ("status_code", "type", "request_id", "error_code"):
            if getattr(error, field, None) is not None:
                call["error"][field] = getattr(error, field)
        label = type(error).__name__
        if "status_code" in call["error"]:
            label += f" {call['error']['status_code']}"
        one_line = " ".join(str(error).split())        # the message on one line, for the table
        span["error"] = f"{label}: {one_line[:48]}"
        span["ms"] = round((time.perf_counter() - started) * 1000)
        return None
    span.update(ms=round((time.perf_counter() - started) * 1000), stop_reason=reply.stop_reason,
                input_tokens=reply.usage.get("input_tokens", 0),
                output_tokens=reply.usage.get("output_tokens", 0))
    call["reply"] = {"content": reply.content, "stop_reason": reply.stop_reason,
                     "usage": reply.usage, "model": reply.model}
    if reply.provider == "claude":
        # The Claude API returns these; a local model does not. The message id
        # names the response. The request id (the SDK fills `_request_id` from
        # the response's request-id header) is the one to quote when reporting
        # a problem to Anthropic. Record both on every call, not only on failures.
        call["reply"]["id"] = getattr(reply.raw, "id", None)
        call["reply"]["request_id"] = getattr(reply.raw, "_request_id", None)
    return reply


def answer_question(question: str, build, run_id: str):
    """The whole pipeline, traced. Returns (answer or None, trace)."""
    trace = new_trace(run_id)
    chunks, error = run_stage(trace, "retrieve", retrieve, question)
    if error:
        return None, trace
    message, error = run_stage(trace, "build_prompt", build, question, chunks)
    if error:
        return None, trace
    request = {"system": SYSTEM, "messages": [{"role": "user", "content": message}],
               "tools": [], "max_tokens": MAX_TOKENS}
    add_turn(trace, "system", SYSTEM)
    add_turn(trace, "user", message)
    reply = call_model(trace, "model", request, offline=scripted_desk_model)
    if reply is None:
        return None, trace
    add_turn(trace, "assistant", reply.text)
    # Check WHY the reply stopped before parsing it. A reply cut off by
    # max_tokens or ended by a refusal can still look parseable, and a parser
    # run on it produces a confident half-answer.
    if reply.stop_reason != "end_turn":
        trace["spans"].append({"stage": "parse", "ms": 0, "input_tokens": "", "output_tokens": "",
                               "stop_reason": "", "error": f"skipped: stop_reason={reply.stop_reason}"})
        return None, trace
    answer, _ = run_stage(trace, "parse", parse_reply, reply.text)
    return answer, trace


def save_trace(trace: dict) -> Path:
    """Write traces/<id>_rep<k>.json. `rep` numbers repeated runs of the same
    case, because a model can answer one case differently each time (lesson 7.6)."""
    path = OUTPUT / "traces" / f"{trace['id']}_rep{trace['rep']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, indent=2, default=str), encoding="utf-8")
    return path


def print_trace(trace: dict) -> None:
    for number, turn in enumerate(trace["turns"], 1):
        label = turn["role"] + (f" {turn['name']}" if turn.get("name") else "")
        print(f"  {number}. {label}")
        shown = turn["content"] if turn["content"] != "" else "'' (an empty string)"
        show.block({"type": "text", "text": shown})
    print()
    show.table([[s["stage"], s["ms"], s["input_tokens"], s["output_tokens"], s["stop_reason"],
                 s["error"] or "-"] for s in trace["spans"]],
               ["stage", "ms", "in tok", "out tok", "stop_reason", "error"])


# =========================================================================== #
# locate(): the ordered checklist
# =========================================================================== #
# Integration-layer suspects come first because they are DETERMINISTIC: you can
# check each one by reading the trace, with no model and no statistics. The
# usual list: wrong or missing context, a format mismatch between components,
# a tool missing from the request, history trimmed too hard, a tool error
# swallowed, a parser that rejects valid output, a transport error or a
# truncated stream, an unexpected stop_reason. The six checks below cover them:
# wrong context, a format mismatch and trimmed history all show up as a needed
# fact missing from the request (check 3); a truncated stream shows up as a
# failed call (check 1) or a reply without a normal stop_reason (check 2).
# Check 3 says THAT the fact is missing, not which stage lost it: step 8 does.
# Only when every answer is "no" was the request right - and then the model
# output (its content, shape or action) is the suspect. Lessons 7.6 and 7.7
# name those model-output failures.

def locate(trace: dict, facts=(), tools=()) -> list[list[str]]:
    """Answer the six questions for one trace. `facts` are strings the right
    answer depends on; `tools` are tool names the case needs. Both come from the
    test case, because only you know what the model should have been given."""
    calls = trace["calls"]
    replies = [c["reply"] for c in calls if c["reply"]]
    rows = []

    def add(question, suspect, evidence):
        answer = "-" if suspect is None else ("YES" if suspect else "no")
        rows.append([question, answer, str(evidence)[:58]])

    failed = [s["error"] for s in trace["spans"] if s["stage"].startswith("model") and s["error"]]
    add("1. Did a model call fail (transport or error status)?", bool(failed),
        failed[0] if failed else "every call returned a reply")

    odd = [r["stop_reason"] for r in replies if r["stop_reason"] not in ("end_turn", "tool_use")]
    add("2. Did a reply stop for an unexpected reason?", bool(odd), ", ".join(odd) or "only end_turn / tool_use")

    sent = ""                           # all the text the model was given, across every call
    for call in calls:
        sent += " " + (call["request"]["system"] or "")
        for message in call["request"]["messages"]:
            sent += " " + text_of(message["content"])
    missing = [f for f in facts if f not in sent]
    add("3. Was a needed fact missing from the request?", bool(missing) if facts else None,
        f"missing: {missing}" if missing else ("all present" if facts else "no facts listed for this case"))

    offered = {t["name"] for c in calls for t in c["request"]["tools"]}
    absent = [t for t in tools if t not in offered]
    add("4. Was a needed tool missing from the request?", bool(absent) if tools else None,
        f"missing: {absent}" if absent else ("all offered" if tools else "no tools needed"))

    # An empty result is the trap. An is_error result also counts as YES, but it
    # means the harness reported correctly: the fault is in the dependency
    # behind the tool, still not in the model.
    bad = []                            # tool results that came back empty or flagged is_error
    for call in calls:
        for message in call["request"]["messages"]:
            if not isinstance(message["content"], list):
                continue                # plain text, so no tool results in it
            for block in message["content"]:
                if block.get("type") != "tool_result":
                    continue
                if block.get("is_error"):
                    bad.append("is_error: " + repr(block.get("content")))
                elif not str(block.get("content") or "").strip():
                    bad.append("empty: " + repr(block.get("content")))
    add("5. Did a tool result come back empty or as an error?", bool(bad), "; ".join(bad) or "none")

    # A parse step skipped because of the stop_reason (see answer_question) did
    # not run, so it cannot have rejected anything: the answer is "-" and check
    # 2 is the one that flags it.
    parses = [s for s in trace["spans"] if s["stage"] == "parse"]
    ran = [s for s in parses if not (s["error"] or "").startswith("skipped")]
    rejected = [s["error"] for s in ran if s["error"]]
    reply_had_text = any(text_of(r["content"]).strip() for r in replies)
    if not parses:
        add("6. Did the parser reject a non-empty reply?", None, "no parse step in this flow")
    elif not ran:
        add("6. Did the parser reject a non-empty reply?", None, parses[0]["error"])
    elif rejected:
        add("6. Did the parser reject a non-empty reply?", reply_had_text, rejected[0])
    else:
        add("6. Did the parser reject a non-empty reply?", False, "parsed")
    return rows


def verdict(rows) -> str:
    first = next((row[0] for row in rows if row[1] == "YES"), None)
    if first:
        return f"Integration layer. Fix this first, then judge the model: {first}"
    return "The request was right. Look at the model output: content, shape or action (lessons 7.6, 7.7)."


# =========================================================================== #
# who_lost_it(): follow one fact through the stages, for step 8
# =========================================================================== #
MISSED_QUESTION = "I ordered the wrong pedals online. How long do I have to bring them to the service desk?"
POLICY_WORDS = " refund unused part"     # the policy's own words for what that customer means


def who_lost_it(trace: dict, fact: str) -> list[str]:
    """[in the policy files?, retrieved?, in the request?, where to look].

    The FIRST "no" names the owner of the fault. A later stage cannot be blamed
    for text it was never given, so the order of the questions matters."""
    policy = json.loads((DATA / "05_policy_chunks.json").read_text(encoding="utf-8"))
    in_files = any(fact in chunk["text"] for chunk in policy)
    span = next((s for s in trace["spans"] if s["stage"] == "retrieve"), {})
    in_request = locate(trace, facts=[fact])[2][1] == "no"     # check 3: is it missing? "no" = it was sent
    if "output" not in span:            # saved by an older tracer
        found = "not recorded"
    else:
        found = "yes" if any(fact in chunk["text"] for chunk in span["output"]) else "no"
    if in_request:
        look_at = "nothing lost: read on from the reply"
    elif not in_files:
        look_at = "the documents: nobody wrote it down"
    elif found == "not recorded":
        look_at = "cannot tell: retrieve or build_prompt"
    else:
        look_at = "retrieve (a miss)" if found == "no" else "build_prompt (lost in the handoff)"
    return ["yes" if in_files else "no", found, "yes" if in_request else "no", look_at]


# =========================================================================== #
# A second seam: a tool wrapper
# =========================================================================== #
LOOKUP_ORDER = {
    "name": "lookup_order",
    "description": "Look up a workshop order by its id, for example SO-2291. Returns its status and dates.",
    "input_schema": {"type": "object",
                     "properties": {"order_id": {"type": "string", "description": "Order id such as SO-2291"}},
                     "required": ["order_id"]},
}
TOOL_SYSTEM = "You are the workshop's order assistant. Always call lookup_order before saying anything about an order."


def order_service(order_id: str) -> dict:
    """The dependency behind the tool. Today it is down (a simulated outage)."""
    raise TimeoutError("order service timeout after 5 s")


def result_swallowing(use: dict) -> dict:
    """THE BUG: the exception is caught and an empty string goes back as if the
    lookup worked. The model cannot tell 'no data' from 'the service failed'."""
    try:
        content = json.dumps(order_service(use["input"].get("order_id", "")))
    except Exception:                   # noqa: BLE001 - deliberately bad, for the lesson
        content = ""
    return {"type": "tool_result", "tool_use_id": use["id"], "content": content}


def result_reporting(use: dict) -> dict:
    """The fix: say what failed, flag it with is_error, and say what is unknown.
    (Lesson 4.2 covers how to word error results the model can act on.)"""
    try:
        content = json.dumps(order_service(use["input"].get("order_id", "")))
        return {"type": "tool_result", "tool_use_id": use["id"], "content": content}
    except Exception as error:          # noqa: BLE001 - reported, not hidden
        return {"type": "tool_result", "tool_use_id": use["id"], "is_error": True,
                "content": f"lookup_order failed: {error}. The order status is unknown; retrying later may work."}


def scripted_after_tool(request: dict) -> str:
    """Model A after the tool: it believes whatever the tool result implies."""
    result = request["messages"][-1]["content"][0]
    if result.get("is_error"):
        return ("I could not check order SO-2291: the order service timed out, so I do not "
                "know its status yet. Shall I try again in a few minutes?")
    return "Good news: order SO-2291 has shipped and should reach you in two to three days."


# =========================================================================== #
def main() -> None:
    show.title("Lesson 7.5: Where did it break? Traces, test levels and the integration seam")
    show.value("back end", current_provider())

    # ------------------------------------------------------------------ 1 --
    show.step("1. Four test levels, run for real")
    # Each level isolates something different, and each is blind to something:
    #   unit         one function with a fixed input. Fast, exact; blind to how
    #                its output is used next.
    #   functional   one model call with a hand-written input, checking the reply
    #                has the expected shape (here: it ended normally and parses
    #                to the right answer). Blind to the input the real
    #                pipeline would build.
    #   integration  the handoff between two real components with real data.
    #                Blind to the model's answer (it does not call the model).
    #   end-to-end   the whole flow, as a user runs it. Sees the symptom; blind
    #                to WHICH step broke, and the slowest and costliest to run.
    # Most silent failures live at integration: each side passes its own tests
    # while the handoff between them is broken.
    unit_parse = answer_or_none("ANSWER: Refunds are accepted within 45 days.") == "Refunds are accepted within 45 days."
    unit_retrieve = retrieve(QUESTION)[0]["id"] == "kb-12"
    handwritten = ("Policy context:\nRefunds: unused bike parts can be returned for a refund "
                   f"within 45 days of purchase with the receipt.\n\nQuestion: {QUESTION}")
    # call_model (defined above) records the call in a trace and returns None,
    # instead of stopping the lesson, if the model call itself fails.
    functional_trace = new_trace("functional")
    functional = call_model(functional_trace, "model",
                            {"system": SYSTEM, "messages": [{"role": "user", "content": handwritten}],
                             "tools": [], "max_tokens": MAX_TOKENS}, offline=scripted_desk_model)
    functional_ok = (functional is not None and functional.stop_reason == "end_turn"
                     and gives_right_window(answer_or_none(functional.text)))
    integration_ok = "45 days" in build_prompt(QUESTION, retrieve(QUESTION))   # real retrieve -> real builder
    e2e_answer, seam_trace = answer_question(QUESTION, build_prompt, "refund_window")
    e2e_ok = gives_right_window(e2e_answer)
    verdicts = {True: "PASS", False: "FAIL"}
    # The integration test is deterministic: same result on every back end.
    show.table([
        ["unit", "parse_reply on a sample reply", verdicts[unit_parse], "what real replies look like"],
        ["unit", "retrieve ranks kb-12 first", verdicts[unit_retrieve], "what the next stage does with it"],
        ["functional", "one model call, hand-written context", verdicts[functional_ok], "the context the pipeline builds"],
        ["integration", "real retrieve -> real build_prompt", verdicts[integration_ok], "the model's answer"],
        ["end-to-end", "the whole flow, as a user runs it", verdicts[e2e_ok], "which step broke"],
    ], ["level", "what it runs", "result", "what it cannot see"])
    if not integration_ok:
        show.note("Integration test: '45 days' is not in the message build_prompt made from real "
                  "retrieve() output. Step 2 shows why.")
    if functional is None:
        show.note(f"The functional test's model call failed ({functional_trace['spans'][-1]['error']}). "
                  "Run again.")
    elif not functional_ok:
        show.note("The functional test failed: even with good context the reply did not end "
                  "normally and parse to the right answer. Check its stop_reason, the reply and the "
                  "parser; on a real model, compare with "
                  "--offline (lesson 7.6 covers run-to-run variation).")
    if e2e_ok and not integration_ok:
        show.note("The end-to-end answer happened to be right this time, yet the integration test "
                  "still fails. That is why the integration test is the one to trust.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Read the trace of the failing run")
    # Read the request BEFORE judging the reply. Turn 2 below is exactly what
    # the model received: Python's printed form of a list, cut off mid-word
    # ("The refund windo") before the number of days. The span table shows no error and normal
    # timings: from the outside, this failure looks like success. Symptom is
    # not cause: the same wrong answer could come from a model that invents
    # facts, and only the recorded request tells the two apart.
    print_trace(seam_trace)
    path = save_trace(seam_trace)
    show.value("trace saved to", path.relative_to(ROOT))
    if not e2e_ok and not any(s["error"] for s in seam_trace["spans"]):
        show.note("No stage reported an error. The failure is silent; only the request shows it.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Reproduce: replay the recorded request from the file")
    # Reproduction means sending the RECORDED request unchanged - not
    # re-running the pipeline, which could build a different request. If the
    # failure reproduces from the trace alone, the fault is pinned to the
    # request and the model, and you can start changing one thing at a time.
    loaded = json.loads(path.read_text(encoding="utf-8"))
    recorded = loaded["calls"][0]
    show.value("fingerprint recorded", recorded["fingerprint"])
    show.value("fingerprint reloaded", fingerprint(recorded["request"]))
    if RECORDED_TRACE.exists():
        # A copy of this trace saved when the lesson was written. Same
        # fingerprint = the deterministic part of the pipeline (everything
        # before the model) still builds the same request.
        old = json.loads(RECORDED_TRACE.read_text(encoding="utf-8"))["calls"][0]["fingerprint"]
        show.value("same as data/ copy", "yes" if old == recorded["fingerprint"] else "no - the pipeline changed")
    replay_trace = new_trace("refund_window_replay")
    replayed = call_model(replay_trace, "model", recorded["request"], offline=scripted_desk_model)
    if replayed is not None:
        show.reply(replayed, label="replay")
        if replayed.provider != "offline":
            # A real model samples its words, so the replay need not match the
            # original text. Judge it on the property (does it say 45 days?),
            # and repeat it several times before trusting a rate (lesson 7.6).
            show.note("A real model can word the replay differently. Compare the property, not the text.")
        show.value("still wrong?", "yes - reproduced" if not gives_right_window(answer_or_none(replayed.text))
                   else "no - this run answered correctly; replay a few more times")
    else:
        show.note(f"The replay call itself failed ({replay_trace['spans'][-1]['error']}). "
                  "A failed call says nothing about the model's answer, so this is not a "
                  "reproduction; run again.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Bisect: change one layer at a time")
    # (a) Keep the model, change the scaffold: run the pipeline with the
    #     repaired prompt builder.
    # (b) Keep the scaffold, change the model: send the same broken request to
    #     a different model. Here Model B is scripted on every back end, so the
    #     lesson needs no second model; on your own system, use a real one.
    # (There is a second way to bisect: over TIME. If it worked last month, halve
    # the list of releases since then until one change is left. Lesson 12.1 does it.)
    # Changing the model to fix a format contract bug is the classic wasted
    # week: a better model may complain about the context, but it still cannot
    # read a sentence that was never sent.
    fixed_answer, fixed_trace = answer_question(QUESTION, build_prompt_fixed, "refund_window_fixed")
    other_trace = new_trace("refund_window_model_b")
    other = call_model(other_trace, "model", recorded["request"], offline=scripted_model_b, provider="offline")
    other_answer = answer_or_none(other.text) if other is not None else None
    show.value("model A", f"the model answering this lesson ({current_provider()} back end)")
    for label, answer in (("model A + broken builder (the original run)", e2e_answer),
                          ("(a) model A + fixed builder", fixed_answer),
                          ("(b) model B + broken builder (simulated)", other_answer)):
        print(f"  {label}:  {'right' if gives_right_window(answer) else 'WRONG'}")
        show.block({"type": "text", "text": answer or "(no answer)"}, indent="      ")
    show.note("Model B is a scripted stand-in, so row (b) is the same on every back end.")
    # The conclusion is computed from this run's answers, not written in advance.
    fixed_failed = [s["error"] for s in fixed_trace["spans"] if s["stage"] == "model" and s["error"]]
    if fixed_failed:
        show.say(f"The fixed-builder model call failed on this run ({fixed_failed[0]}), so this run "
                 "cannot bisect. Run again.")
    elif not gives_right_window(fixed_answer):
        show.say("Even with the repaired context the answer is wrong on this run. With the request "
                 "now shown to be right, the model output becomes the suspect (lessons 7.6, 7.7).")
    elif not gives_right_window(e2e_answer):
        if gives_right_window(other_answer):
            finding = "Fixing the scaffold fixed the answer, and so did changing the model."
        else:
            finding = "Fixing the scaffold fixed the answer; changing the model did not."
        show.say(finding + " The fact never reached model A: the fault is in the integration "
                 "layer (build_prompt).")
    elif integration_ok:
        show.say("Both builders gave the right answer: the seam is repaired.")
    else:
        show.say("Both builders gave the right answer on this run. The integration test in step 1 "
                 "still shows the broken builder dropping the fact, so fix it anyway.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. A second seam: a tool error swallowed as empty data")
    # The tool wrapper is the seam between your service and the model. When it
    # catches an exception and returns "" the call LOOKS successful, and the
    # model builds a confident answer on nothing. Tool errors must go back as
    # a tool_result with is_error true and a message that says what failed.
    tool_trace = new_trace("order_status")
    request1 = {"system": TOOL_SYSTEM, "messages": [{"role": "user", "content": "Has order SO-2291 shipped yet?"}],
                "tools": [LOOKUP_ORDER], "max_tokens": MAX_TOKENS}
    add_turn(tool_trace, "system", TOOL_SYSTEM)
    add_turn(tool_trace, "user", request1["messages"][0]["content"])
    first = call_model(tool_trace, "model turn 1", request1, offline=tool_call("lookup_order", order_id="SO-2291"))
    swallow_trace = None
    if first is None:
        show.note(f"Model turn 1 failed ({tool_trace['spans'][-1]['error']}), so there is no tool "
                  "call to inspect. Run again, or compare with --offline.")
    elif not first.tool_uses:
        show.note("The model did not call lookup_order this time, so there is no tool result to "
                  "inspect. Run again, or compare with --offline.")
        show.reply(first, label="turn 1")
    elif first.stop_reason != "tool_use":
        # The stop_reason check again, for tools: a reply that stopped at
        # max_tokens or with a refusal can carry a tool_use block whose input
        # was cut off part-way. Its input can still look like valid JSON, so
        # never run that turn's tools; for max_tokens, retry with a higher limit.
        show.note(f"Turn 1 asked for a tool but stopped with stop_reason={first.stop_reason}, "
                  "so its tool call is not run.")
    else:
        if first.text:
            add_turn(tool_trace, "assistant", first.text)
        for use in first.tool_uses:
            add_turn(tool_trace, "tool_call", json.dumps(use.get("input", {}), indent=2), name=use["name"])
        for label, wrapper in (("swallowing wrapper (bug)", result_swallowing),
                               ("reporting wrapper (fix)", result_reporting)):
            trace = copy.deepcopy(tool_trace)          # both runs share model turn 1
            trace["id"] = "order_status_" + wrapper.__name__
            # EVERY tool_use in the reply needs its own tool_result, all in one user message.
            results = []
            for use in first.tool_uses:
                block, error = run_stage(trace, f"tool {use['name']}", wrapper, use)
                if block is None:               # the wrapper itself crashed: report that
                    block = {"type": "tool_result", "tool_use_id": use["id"], "is_error": True,
                             "content": f"lookup_order crashed: {error}"}
                if block.get("is_error"):
                    trace["spans"][-1]["error"] = "is_error: reported to the model"
                results.append(block)
                add_turn(trace, "tool_result", block["content"])
            request2 = dict(request1, messages=request1["messages"] + [first.as_message(),
                                                                       {"role": "user", "content": results}])
            second = call_model(trace, "model turn 2", request2, offline=scripted_after_tool)
            if second is not None:
                add_turn(trace, "assistant", second.text or f"(no text; stop_reason={second.stop_reason})")
            show.say(label)
            print_trace(trace)
            if second is None:
                show.note("Model turn 2 failed this time (see the error column). The trace keeps "
                          "the failure as evidence; question 1 of locate() (step 6) is the check "
                          "that flags it. Run again to see the model's answer.")
            print()
            if wrapper is result_swallowing:
                swallow_trace = trace
        show.say("Look at the tool span in the first trace: no error. The wrapper hid the failure "
                 "from the model AND from your instrumentation.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. locate(): integration layer or model output?")
    # The same checklist, run on three traces. Any YES points at your code;
    # all "no" means the request was right and the model output is next.
    cases = [("refund_window (broken builder)", seam_trace, ["45 days"], []),
             ("refund_window_fixed (repaired builder)", fixed_trace, ["45 days"], [])]
    if swallow_trace:
        cases.insert(1, ("order_status (swallowing wrapper)", swallow_trace, [], ["lookup_order"]))
    for name, trace, facts, tools in cases:
        show.say(name)
        rows = locate(trace, facts=facts, tools=tools)
        show.table(rows, ["question", "answer", "evidence"])
        show.note(verdict(rows))
        print()

    # ------------------------------------------------------------------ 7 --
    show.step("7. On Claude: what the trace adds, and how to record an API error")
    # A local model returns no message id and no request id, and the SDK's typed
    # errors exist only on the claude back end, so the ids below are real only
    # there. claude_request() builds the Messages API arguments without sending
    # anything. (When the lab really sends to Claude, lab/providers/claude.py may
    # add its refusal-fallback option; a trace should record that too.)
    show.data(claude_request(seam_trace["calls"][0]["request"]["messages"], system=SYSTEM,
                             max_tokens=MAX_TOKENS), "The Messages API request for step 2's run")
    if current_provider() == "claude":
        reply_record = seam_trace["calls"][0]["reply"] or {}
        show.value("message id", reply_record.get("id"))
        show.value("request id", reply_record.get("request_id"))
        show.value("model that answered", reply_record.get("model"))
    else:
        show.data({"id": "msg_01AbCdEf...", "request_id": "req_01XyZ...", "model": "claude-opus-5-5",
                   "stop_reason": "end_turn",
                   "usage": {"input_tokens": 190, "output_tokens": 24,
                             "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}},
                  "Recorded example of the extra fields (illustrative, not a measurement)")
    # How the model stage should classify an API error before it lands in the
    # trace (lesson 2.5 goes deeper). Printed, not run:
    print(SDK_ERROR_SNIPPET)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Which side of the seam lost the fact?")
    # A second customer asks about the same policy in other words. Our retriever
    # matches words, and this question shares none with kb-12, so the chunk with
    # the 45 days is never returned. Ask locate() about both runs and it gives
    # ONE answer for two different faults: check 3, "a needed fact is missing".
    # Correct, and not enough: the two faults have different owners and fixes.
    missed_answer, missed_trace = answer_question(MISSED_QUESTION, build_prompt, "refund_window_missed")
    save_trace(missed_trace)
    show.value("second question", MISSED_QUESTION)
    show.value("answer", missed_answer or "(no answer)")
    runs = [("refund_window", seam_trace), ("refund_window_missed", missed_trace)]
    show.table([[name, locate(trace, facts=["45 days"])[2][1]] for name, trace in runs],
               ["run", "locate() check 3: fact missing from the request?"])
    print()
    # The recorded REQUEST is a weak witness, because it shows only what came out
    # of the last stage before the model. In step 2 a person can still spot the cut
    # end of kb-12 in it; had the builder dropped the whole chunk, there would be
    # nothing to spot. The recorded OUTPUT of each stage settles it every time:
    # look for the fact on both sides of every handoff.
    # The last row is the copy in data/. It was saved by a version of the tracer
    # that did not store stage outputs, so this check cannot name the stage.
    followed = [[name] + who_lost_it(trace, "45 days")
                for name, trace in runs + [("refund_window_fixed", fixed_trace)]]
    if RECORDED_TRACE.exists():
        old_trace = json.loads(RECORDED_TRACE.read_text(encoding="utf-8"))
        followed.append(["data/ copy, older tracer"] + who_lost_it(old_trace, "45 days"))
    show.table(followed, ["run", "in the files", "retrieved", "in the request", "look at"])
    if missed_trace["spans"][0].get("output"):
        show.value("retrieved for question 2", ", ".join(f"{c['id']} ({c['score']})"
                                                         for c in missed_trace["spans"][0]["output"]))
    show.note("These are exact-text searches: 'forty-five days' in a policy would be reported as missing. In your "
              "own version, list the accepted wordings of each fact, count a match on any one of them, and "
              "let a person read the doubtful cases.")
    print()
    # Now try each repair on both questions. This needs no model call: the test is
    # whether the fact reaches the message. Adding the policy's words to the query
    # stands in for a real retrieval repair (lesson 10.6 compares the real ones).
    repairs = [("as deployed", "", build_prompt), ("repair build_prompt", "", build_prompt_fixed),
               ("repair the query", POLICY_WORDS, build_prompt),
               ("both repairs", POLICY_WORDS, build_prompt_fixed)]
    reaches = {name: ["45 days" in build(question, retrieve(question + extra))
                      for question in (QUESTION, MISSED_QUESTION)] for name, extra, build in repairs}
    show.table([[name] + ["reaches the model" if ok else "lost" for ok in result] for name, result in reaches.items()],
               ["repair", "question 1", "question 2"])
    print()
    if reaches["both repairs"][1] and not (reaches["repair build_prompt"][1] or reaches["repair the query"][1]):
        show.say("Question 2 needs BOTH repairs. Its first fault hid the second: the builder could not "
                 "lose a chunk it was never given. So repair the earliest stage that failed, run the "
                 "case again, and expect the next fault to show itself. A repair that changes nothing "
                 "on its own is not proof that it was aimed at the wrong place.")
    else:
        show.say("You have changed the pipeline, so read the table as it stands: a question is repaired "
                 "when its fact reaches the model, and each 'lost' still has a first stage to name.")
    show.note("Next: lesson 10.7 gives each stage of a retrieval pipeline its own test (chunking, matching, "
              "ranking, assembly, citation and more); 11.1 turns this flat trace into a tree that survives tools and "
              "subagents; 12.1 bisects a change history to the change that broke a case.")

    show.takeaways([
        "Record the request as sent; most answers are in it.",
        "Reproduce from the trace, then change one layer at a time.",
        "Check the deterministic integration suspects before judging the model.",
        "An explicit error is a gift to the model; an empty result is a trap.",
        "Write the integration test for every handoff that failed once.",
        "Record each stage's output too: the first stage without the fact owns the fault.",
    ])

    # TRY THIS
    # --------
    # 1. Repair the seam: replace the body of build_prompt with the body of
    #    build_prompt_fixed. All five tests in step 1 turn green and locate()
    #    answers no YES for the first trace (questions that do not apply show "-").
    # 2. Break the parser instead: make parse_reply require a "RESULT:" label the
    #    prompt never asks for (raise ValueError otherwise). Run --offline: the
    #    parser unit test fails, and locate() answers YES to question 6 for the
    #    fixed trace - a different step named by the same checklist.
    # 3. Set MAX_TOKENS = 5 and run --offline: the reply is cut off, the parse
    #    span says "skipped: stop_reason=max_tokens", and question 2 fires.
    # 4. Open .lab_output/lesson_7_5/traces/refund_window_rep0.json in the editor
    #    and find the turn where the policy sentence is cut.
    # 5. In retrieve(), return all six chunks instead of three ([:6]); run --offline.
    #    In step 8 the second run moves from "retrieve (a miss)" to "build_prompt
    #    (lost in the handoff)": a wider search cured the first fault and
    #    uncovered the next one.


SDK_ERROR_SNIPPET = """
    try:
        message = client.messages.create(**request)
        # The SDK has already retried what is worth retrying (max_retries, default 2).
        # A retry loop of your own around this call multiplies the requests.
    except anthropic.NotFoundError as e:       # 404, e.g. a mistyped model id: fix config, do not retry
        record(e)
    except anthropic.RateLimitError as e:      # 429 still failing after the SDK's own retries
        record(e)
    except anthropic.APIStatusError as e:      # any other non-2xx response (and stream errors, below)
        record(e)
    except anthropic.APIConnectionError as e:  # no response at all (network); has no status_code
        record(e)
    # record(e) keeps e.status_code, e.type, e.request_id (and e.error_code when present)
    # in the span. Branch on those fields, never on the wording of the message.
    # Streaming: an error in the middle of a stream is not retried by the SDK and
    # arrives as APIStatusError with status 200 or unset, even for a rate limit,
    # so branch on e.type or e.error_code there.
    # Save the assistant turn only after get_final_message() returns - a read loop
    # that merely ended may have stopped halfway through a tool call.
"""


if __name__ == "__main__":
    run_lesson(main)
