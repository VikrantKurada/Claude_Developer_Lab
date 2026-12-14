"""
Lesson 11.1: Traces, logs and metrics for an agent - one run you can follow end to end

WHAT YOU WILL LEARN
-------------------
* How to record one agent run as a TRACE TREE: one trace id for the whole run,
  a span id for every step, and a parent id that says which step started it,
  with spans for the run, each model call and each tool call.
* How the tree survives a boundary (a subagent, a tool that calls another
  service): the caller hands over one short context string. And what you can
  no longer see when it does not.
* Which attributes belong on a model-call span, how a structured log event is
  joined to its span by id, and how metrics are derived from spans.
* How to decide where a fact goes (metric, log or trace) by counting how many
  different values it can take: its cardinality.
* The names OpenTelemetry and Claude's own products give to all of this.

WHY IT MATTERS
--------------
"Ticket T-5512 took ten seconds on Tuesday. Why?" One agent run is several
model calls, several tool calls and often a second agent, and other runs were
in flight at the same moment. A log of lines without ids can tell you that
something was slow. It cannot tell you which run it belonged to, which model
call asked for it, or what it used. With ids, the answer to "why" is a lookup.
The same records, summed up, become the numbers on your dashboards, so the
record of ONE run is the base of everything else in this module.

HOW TO RUN
----------
    python run.py 11.1                    the agent in step 2 is your local model
    python run.py 11.1 --offline          scripted replies, the same output every run
    python run.py 11.1 --provider claude  step 2 asks first, then sends at most 10 small requests

WORDS USED
----------
trace          the record of ONE run through the whole system, as a tree of spans.
span           one timed step: a name, a start, an end, a status and attributes.
trace id       the id all spans of one run share (32 hex). A span id names one span (16 hex).
parent id      the span id of the step that started this one. The root has none.
attribute      a key and a value on a span, such as the stop reason or a token count.
propagation    handing the trace id and the current span id across a boundary.
log event      one thing that happened at one moment, written as one JSON object.
metric         a number summed over many runs: a counter, or a histogram of durations.
label          a key on a metric (model, tool). Each combination of values is one series.
cardinality    how many different values a field can take. It decides where a fact goes.
exemplar       one trace id kept next to a metric value, as a way back to an example.
self time      a span's duration minus the time of its children: where the time went.
"""

import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (ROOT, Script, chat, claude_model, current_provider, get_settings,  # noqa: E402
                 pricing, run_lesson, show)

# SOURCES (the product facts in step 9 and in the comments come from these pages)
#   https://platform.claude.com/docs/en/manage-claude/opentelemetry
#   https://platform.claude.com/docs/en/manage-claude/opentelemetry/sdk
#   https://platform.claude.com/docs/en/manage-claude/opentelemetry/api
#   https://platform.claude.com/docs/en/api/opentelemetry/spans
#   https://platform.claude.com/docs/en/api/errors                (request ids)
#   https://platform.claude.com/docs/en/api/messages/create       (the usage block)
#   https://code.claude.com/docs/en/monitoring-usage
#   https://code.claude.com/docs/en/agent-sdk/observability
#   https://github.com/open-telemetry/semantic-conventions-genai  (docs/gen-ai, read at the
#     main branch and at commit e57c543b, the one the Claude span reference names)
#   https://www.w3.org/TR/trace-context/                          (the traceparent format)

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_11_1"      # the telemetry files this lesson writes
CASE = json.loads((DATA / "01_desk_run.json").read_text(encoding="utf-8"))
TICKET, TOOL_MS = CASE["ticket"], CASE["tool_ms"]

MAX_TURNS = 5            # model calls one agent may make (lesson 5.2)
MAX_TOKENS = 500         # ceiling for one reply
EFFORT = "low"           # a Claude setting; the other back ends ignore it (lesson 1.3)
LOCAL = {"ollama": {"options": {"num_ctx": 8192}}}    # keep local requests whole (lesson 3.1)
SERIES_BUDGET = 1000     # most time series one metric may create (step 8)
BUCKETS_S = [2.5, 5, 7.5, 10, 15, 30, 60]             # upper bounds of the duration histogram


class Tracer:
    """Collects the spans and log events of one process, in memory.

    A SPAN is a dict with three ids. `trace_id` is shared by every span of one
    run. `span_id` names this span. `parent_id` is the span id of the step
    that started it, or None for the root. With those three fields any pile of
    spans, from any number of services, can be sorted back into one tree per run.

    Time is SIMULATED: `now` is a counter in milliseconds that the lesson moves
    forward itself, so the offline output never changes. A real tracer reads a clock."""

    def __init__(self, seed: int, start_ms: int = 0):
        self.rng = random.Random(seed)     # ids come from a seeded generator, not the clock
        self.now = start_ms
        self.spans: list[dict] = []
        self.events: list[dict] = []

    def start(self, name: str, kind: str, parent: tuple | None, service: str, **attributes) -> dict:
        """Open a span. `parent` is a CONTEXT: (trace id, parent span id). With
        no context the span becomes the root of a NEW trace."""
        trace_id, parent_id = parent or (f"{self.rng.getrandbits(128):032x}", None)
        span = {"trace_id": trace_id, "span_id": f"{self.rng.getrandbits(64):016x}",
                "parent_id": parent_id, "name": name, "kind": kind, "service": service,
                "start_ms": self.now, "end_ms": None, "status": "unset", "attributes": attributes}
        self.spans.append(span)
        return span

    def end(self, span: dict, status: str = "ok", **attributes) -> None:
        """Close a span. Most attributes are only known now: they arrive with the reply."""
        span.update(end_ms=self.now, status=status)
        span["attributes"].update(attributes)

    def log(self, severity: str, event: str, span: dict, **fields) -> None:
        """One STRUCTURED LOG EVENT: something that happened at one moment. It
        carries the trace id and span id of the step it happened in: the join key."""
        self.events.append({"ts_ms": self.now, "severity": severity, "event": event,
                            "service": span["service"], "trace_id": span["trace_id"],
                            "span_id": span["span_id"], **fields})


def duration(span: dict) -> int:
    return span["end_ms"] - span["start_ms"]


# CONTEXT PROPAGATION. Inside one process a context is just a Python value. Across
# a boundary (an HTTP call, a subprocess, a queue, a subagent) it travels as text.
# The W3C Trace Context standard defines that text: a header named `traceparent`,
#     00 - <trace id, 32 hex> - <id of the calling span, 16 hex> - <flags, 2 hex>
# "00" is the version. In the flags, 01 means "sampled": the caller may have recorded
# this trace (00: it did not).
TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")


def inject(span: dict) -> dict:
    """The carrier a caller sends along: the trace id and ITS OWN span id."""
    return {"traceparent": f"00-{span['trace_id']}-{span['span_id']}-01"}


def extract(carrier: dict) -> tuple | None:
    """Read a carrier on the receiving side. Missing or malformed gives None and
    the receiver starts its own trace: telemetry must never make real work fail."""
    match = TRACEPARENT.match(str((carrier or {}).get("traceparent", "")))
    if not match or set(match[1]) == {"0"} or set(match[2]) == {"0"}:     # all-zero ids are invalid
        return None
    return match[1], match[2]


def prompt_version(system: str) -> str:
    """A version you cannot forget to bump: a hash of the system prompt text.
    One changed character gives a new value (lesson 2.7 hashes whole configs)."""
    return hashlib.sha256(system.encode("utf-8")).hexdigest()[:8]


def meters(usage: dict) -> dict:
    """The token meters of one reply, read from the fields of the Messages API
    `usage` block. A back end without such a meter reports 0 or leaves it out."""
    found = {"tokens.input": usage.get("input_tokens", 0) or 0,
             "tokens.cache_read": usage.get("cache_read_input_tokens", 0) or 0,
             "tokens.cache_write": usage.get("cache_creation_input_tokens", 0) or 0,
             "tokens.output": usage.get("output_tokens", 0) or 0}
    details = usage.get("output_tokens_details")
    if isinstance(details, dict) and details.get("thinking_tokens") is not None:
        # Thinking is billed as output. This meter says how much of the output
        # was reasoning, so it is a PART of tokens.output, never an addition.
        found["tokens.thinking"] = details["thinking_tokens"]
    return found


def total_input(attributes: dict) -> int:
    """Everything the model read. `input_tokens` alone is only the part that
    was neither read from nor written to the prompt cache (lesson 1.7)."""
    return attributes["tokens.input"] + attributes["tokens.cache_read"] + attributes["tokens.cache_write"]


# ---- The tools. Every handler is given ITS OWN span: that is context propagation
# into a tool. Tool latencies are simulated (they come from the data file).

def lookup_booking(tracer, span, world, booking_id: str = "") -> dict:
    tracer.now += TOOL_MS["lookup_booking"]
    if booking_id not in CASE["bookings"]:
        raise LookupError(f"There is no booking {booking_id!r}.")
    return CASE["bookings"][booking_id]


def search_catalogue(tracer, span, world, query: str = "") -> list:
    tracer.now += TOOL_MS["search_catalogue"]
    wanted = set(query.lower().split())             # rank by shared words, return the best two
    return sorted(CASE["catalogue"], key=lambda item: -len(
        wanted & set((item["name"] + " " + item["fits"]).lower().split())))[:2]


def check_stock(tracer, span, world, sku: str = "", branch: str = "leeds") -> dict:
    """Ask the stock service; on a timeout, retry. The model gets one result, so
    the ONLY places the retry can show up are the span and a log event. The event
    is written at the timeout, so its waited_ms is the wait alone. The span's
    retry.lost_ms is everything the retries cost: each wait plus the backoff after it."""
    retries, lost = 0, TOOL_MS["check_stock_timeout"] + TOOL_MS["check_stock_backoff"]
    while world["stock_timeouts"] > 0:
        world["stock_timeouts"] -= 1
        retries += 1
        tracer.now += TOOL_MS["check_stock_timeout"]
        tracer.log("WARN", "tool.retry", span, tool="check_stock", attempt=retries, error="timeout",
                   waited_ms=TOOL_MS["check_stock_timeout"])
        tracer.now += TOOL_MS["check_stock_backoff"]
    tracer.now += TOOL_MS["check_stock_ok"]
    span["attributes"].update({"retry.count": retries, "retry.lost_ms": retries * lost})
    key = f"{sku}@{str(branch).lower()}"
    if key not in CASE["stock"]:
        raise LookupError(f"No stock record for {key!r}.")
    return {"sku": sku, "branch": str(branch).lower(), "on_shelf": CASE["stock"][key]}


def ask_parts_desk(tracer, span, world, brief: str = "") -> str:
    """Delegation: run the parts desk agent and return its report (lesson 5.3).
    THE BOUNDARY. In production the parts desk is another process or service with
    its own tracer. All it receives is the brief and a carrier. With the carrier
    its spans hang under this tool span, in the same trace. Without it the parts
    desk starts a trace of its own (step 4 measures what that costs)."""
    # One hand-off per ticket. Every hand-off starts a whole agent run of up to
    # MAX_TURNS model calls, so without this cap MAX_TURNS would bound each agent
    # but not the ticket. With it a ticket costs at most 2 * MAX_TURNS requests.
    if world["delegations"] >= 1:
        raise LookupError("The parts desk was already asked once for this ticket. Use its report.")
    world["delegations"] += 1
    tracer.now += TOOL_MS["handoff"]
    carrier = inject(span) if world["propagate"] else {}
    tracer.log("INFO", "agent.delegated", span, to=CASE["parts"]["agent"], brief_chars=len(brief),
               carrier_keys=sorted(carrier))
    report = run_agent_traced(tracer, "parts", brief, carrier, world)["final"]
    return report or "(the parts desk returned no report)"


HANDLERS = {"lookup_booking": lookup_booking, "search_catalogue": search_catalogue,
            "check_stock": check_stock, "ask_parts_desk": ask_parts_desk}


def run_agent_traced(tracer: Tracer, role: str, task: str, carrier: dict, world: dict) -> dict:
    """The agent loop of lesson 5.2 with a span for the loop, one per model call
    and one per tool call. Model and tool spans are SIBLINGS under the agent span
    (the parent id says "inside that agent run"); which model call asked for
    which tool is answered by the tool call id that both spans record."""
    config = CASE[role]
    agent = tracer.start(f"invoke_agent {config['agent']}", "agent", extract(carrier),
                         config["service"], **{"agent.name": config["agent"]})
    allowed = {tool["name"] for tool in config["tools"]}
    script = Script(config["script"])
    messages, final, stopped, turn = [{"role": "user", "content": task}], "", "max_turns", 0
    for turn in range(1, MAX_TURNS + 1):
        inside = (agent["trace_id"], agent["span_id"])         # the context of every child span
        call = tracer.start("chat", "model", inside, config["service"], **{"agent.name": config["agent"], "turn": turn})
        first_text: list[float] = []
        began = time.perf_counter()

        def on_text(_piece: str) -> None:
            if not first_text:                     # the moment the first piece of text arrived
                first_text.append(time.perf_counter() - began)

        reply = chat(messages, system=config["system"], tools=config["tools"], max_tokens=MAX_TOKENS,
                     effort=EFFORT, on_text=on_text, offline=script, extra=LOCAL,
                     provider="offline" if world["replay"] else None)
        # Offline there is no model to time, so each scripted reply carries a made-up
        # latency ("sim" in the data file). On a real back end the duration is measured
        # and time to first text comes from the stream; a reply that is only a tool
        # call streams no text, so it gets no first-text time: absent, never zero.
        sim = reply.raw.get("sim", {}) if reply.provider == "offline" and isinstance(reply.raw, dict) else {}
        if reply.provider == "offline":
            tracer.now += round(sim.get("ms", 1000) * world["jitter"])
            first_ms = sim.get("ttft_ms")
        else:
            tracer.now += round(reply.seconds * 1000)
            first_ms = round(first_text[0] * 1000) if first_text else None
        # A setting such as "auto" names no model: the back end picks one and nothing
        # was swapped. Record the pick as the request, or every call looks like a mismatch.
        requested = reply.model if str(world["asked"]).strip().lower() in ("", "auto") else world["asked"]
        attributes = {
            "model.requested": requested, "model.served": reply.model,
            "provider": reply.provider, "stop_reason": reply.stop_reason,
            "request.max_tokens": MAX_TOKENS, "request.effort": EFFORT,
            "prompt.name": config["prompt_name"], "prompt.version": prompt_version(config["system"]),
            "response.tool_calls": [use["id"] for use in reply.tool_uses], **meters(reply.usage)}
        # Ids the PROVIDER gave this call. Every Claude response has a request-id
        # header, and the Python SDK exposes it as `_request_id` on a response object.
        # This lab streams its replies, and the message a stream helper assembles may
        # not carry it: then the attribute is absent. Offline the ids are scripted.
        for key, value in (("request.id", sim.get("request_id") or getattr(reply.raw, "_request_id", None)),
                           ("response.id", sim.get("message_id") or getattr(reply.raw, "id", None)),
                           ("ttft_ms", first_ms)):
            if value is not None:
                attributes[key] = value
        # STATUS. A refusal or a cut-off reply is still a completed request: the span is "ok"
        # and the stop reason says what happened. A failure of the PRODUCT is lesson 11.4.
        tracer.end(call, "ok", **attributes)
        messages.append(reply.as_message())
        if reply.stop_reason != "tool_use":
            final, stopped = reply.text, reply.stop_reason
            break

        results = []
        for use in reply.tool_uses:
            name, arguments = use["name"], use.get("input") or {}
            tool = tracer.start(f"execute_tool {name}", "tool", inside, config["service"],
                                **{"agent.name": config["agent"], "tool.name": name, "tool.call_id": use["id"]})
            try:
                if name not in allowed:
                    raise LookupError(f"Unknown tool {name!r}. Available: {', '.join(sorted(allowed))}")
                output, failed = HANDLERS[name](tracer, tool, world, **arguments), False
            except Exception as error:      # noqa: BLE001 - a tool failure becomes a result (lesson 4.2)
                output, failed = f"{type(error).__name__}: {error}", True
                tool["attributes"]["error.type"] = type(error).__name__
            tracer.end(tool, "error" if failed else "ok")
            result = {"type": "tool_result", "tool_use_id": use["id"],
                      "content": output if isinstance(output, str) else json.dumps(output)}
            if failed:
                result["is_error"] = True
            results.append(result)
        messages.append({"role": "user", "content": results})

    if stopped != "end_turn":
        tracer.log("WARN", "agent.stopped_early", agent, agent=config["agent"], stop_reason=stopped)
    tracer.end(agent, "ok" if stopped == "end_turn" else "error", turns=turn, stop_reason=stopped)
    return {"final": final.strip(), "stopped": stopped}


def desk_run(ticket: str, *, seed: int, replay: bool, start_ms: int = 0, jitter: float = 1.0,
             stock_timeouts: int = 1, propagate: bool = True) -> tuple[Tracer, dict]:
    """One ticket from the moment the desk API receives it to the answer.
    replay=True plays the scripted replies on every back end."""
    tracer, settings = Tracer(seed, start_ms), get_settings()
    # The model the requests ASK for. Not always the one that answers (step 5).
    asked = {"claude": settings.claude_model, "ollama": settings.ollama_model}.get(settings.provider)
    world = {"replay": replay, "jitter": jitter, "stock_timeouts": stock_timeouts, "propagate": propagate,
             "delegations": 0, "asked": "offline-script" if replay or not asked else asked}
    root = tracer.start("POST /desk/tickets", "server", None, CASE["lead"]["service"],
                        **{"ticket.id": ticket, "branch": TICKET["branch"], "customer.id": TICKET["customer_id"]})
    tracer.log("INFO", "ticket.received", root, ticket=ticket)
    tracer.now += 30                                   # the API's own work before the agent starts
    result = run_agent_traced(tracer, "lead", CASE["task"], inject(root), world)
    tracer.now += 15
    tracer.end(root, "ok" if result["stopped"] == "end_turn" else "error")
    tracer.log("INFO", "ticket.answered", root, ticket=ticket, ms=duration(root), stop_reason=result["stopped"])
    return tracer, result


# ---- Reading a trace ------------------------------------------------------- #

def children_of(spans: list[dict]) -> dict:
    kids: dict = {}
    for span in spans:
        kids.setdefault(span["parent_id"], []).append(span)
    return kids


def self_ms(span: dict, kids: dict) -> int:
    """Duration minus the children's durations. Correct while children run one
    after another; with parallel children, subtract the time they cover together."""
    return duration(span) - sum(duration(kid) for kid in kids.get(span["span_id"], []))


def label_of(span: dict) -> str:
    if span["kind"] == "model":
        return f"chat turn {span['attributes'].get('turn')} -> {span['attributes'].get('stop_reason')}"
    return span["name"]


def print_tree(spans: list[dict]) -> None:
    kids = children_of(spans)
    print(f"    {'span':<42}{'service':<11}{'start':>6}{'ms':>7}{'self':>7}  status")

    def walk(span: dict, depth: int) -> None:
        print(f"    {'  ' * depth + label_of(span):<42}{span['service']:<11}{span['start_ms']:>6}"
              f"{duration(span):>7}{self_ms(span, kids):>7}  {span['status']}")
        for kid in kids.get(span["span_id"], []):
            walk(kid, depth + 1)

    for root in kids.get(None, []):
        walk(root, 0)


def integrity(spans: list[dict]) -> dict:
    """Four cheap checks of the instrumentation itself: a broken trace looks like a short one."""
    by_id = {span["span_id"]: span for span in spans}
    parents = [(span, by_id.get(span["parent_id"])) for span in spans if span["parent_id"]]
    return {"traces": len({span["trace_id"] for span in spans}),
            "roots": sum(1 for span in spans if span["parent_id"] is None),
            "orphans": sum(1 for _, parent in parents if parent is None),
            "outside parent": sum(1 for span, parent in parents if parent and not (
                parent["start_ms"] <= span["start_ms"] and span["end_ms"] <= parent["end_ms"]))}


def ancestors(span: dict, spans: list[dict]) -> list[dict]:
    """The chain from a span up to its root: the answer to "inside what?"."""
    by_id, chain = {item["span_id"]: item for item in spans}, [span]
    while chain[-1]["parent_id"] in by_id:
        chain.append(by_id[chain[-1]["parent_id"]])
    return chain


def stamp(ms: int) -> str:
    return f"10:{14 + ms // 60000:02d}:{ms // 1000 % 60:02d}.{ms % 1000:03d}"


ID_FIELDS = ("ts_ms", "severity", "event", "service", "trace_id", "span_id")


def flat_lines(tracer: Tracer) -> list[tuple]:
    """What the OLD harness wrote: one text line when a step ends or something
    happens. The same facts as the spans and events, minus every id."""
    lines = []
    for span in tracer.spans:
        if span["kind"] in ("model", "tool"):
            what = "model call" if span["kind"] == "model" else "tool " + span["attributes"]["tool.name"]
            lines.append((span["end_ms"], "INFO", f"{what} done ms={duration(span)}"))
    for event in tracer.events:
        detail = " ".join(f"{key}={value}" for key, value in event.items()
                          if key not in ID_FIELDS and key != "carrier_keys")
        lines.append((event["ts_ms"], event["severity"], f"{event['event']} {detail}"))
    return sorted(lines)


# ---- From spans to metrics (steps 7, 8) and to OpenTelemetry names (step 9) - #

def simulated_day(tracer: Tracer, rng: random.Random, runs: int = 400) -> list[dict]:
    """A SIMULATED day of desk traffic: the traced run repeated `runs` times with
    a random pace, branch and customer, a stock timeout in about 6% of runs and
    a cut-off final reply in about 3%. Invented, so that there is something to count."""
    kids = children_of(tracer.spans)
    day = []
    for number in range(runs):
        pace = min(2.5, max(0.5, rng.lognormvariate(0, 0.25)))
        timeout, cut_off = rng.random() < 0.06, rng.random() < 0.03
        run = {"trace_id": f"{rng.getrandbits(128):032x}", "ticket.id": f"T-{6000 + number}",
               "branch": rng.choices(["leeds", "york", "hull"], [5, 3, 2])[0],
               "customer.id": f"C-{rng.randrange(1, 381):04d}", "ms": 0.0, "model": [], "tool": []}
        for span in tracer.spans:
            attributes = span["attributes"]
            wait = attributes.get("retry.lost_ms", 0)
            run["ms"] += (self_ms(span, kids) - wait) * pace * rng.uniform(0.85, 1.15) + (wait if timeout else 0)
            if span["kind"] == "model":
                run["model"].append({**attributes, "request.id": f"req_sim_{number:03d}_{len(run['model'])}"})
            elif span["kind"] == "tool":
                outcome = "error" if span["status"] == "error" else "retried" if wait and timeout else "ok"
                run["tool"].append({"tool.name": attributes["tool.name"], "outcome": outcome})
        if cut_off and run["model"]:
            run["model"][-1]["stop_reason"] = "max_tokens"
        run["ms"] = round(run["ms"])
        day.append(run)
    return day


def derive_metrics(day: list[dict]) -> tuple:
    """Metrics are spans with the detail thrown away ON PURPOSE. A counter keeps
    a sum per combination of label values. A histogram keeps a count per bucket,
    plus here one EXEMPLAR per bucket: the trace id of its slowest run."""
    calls, tokens, tools = Counter(), Counter(), Counter()
    buckets = [{"le": bound, "count": 0, "worst": -1, "exemplar": ""} for bound in BUCKETS_S + [float("inf")]]
    for run in day:
        for call in run["model"]:
            calls[(call["model.served"], call["stop_reason"])] += 1
            for meter in ("input", "cache_read", "cache_write", "output"):
                tokens[(call["model.served"], meter)] += call["tokens." + meter]
        for use in run["tool"]:
            tools[(use["tool.name"], use["outcome"])] += 1
        bucket = next(item for item in buckets if run["ms"] / 1000 <= item["le"])
        bucket["count"] += 1
        if run["ms"] > bucket["worst"]:
            bucket["worst"], bucket["exemplar"] = run["ms"], run["trace_id"]
    return calls, tokens, tools, buckets


# This lesson's attribute names -> the names in OpenTelemetry's GenAI semantic
# conventions. Anything without a convention gets a prefix of our own ("desk.").
GENAI = {"model.requested": "gen_ai.request.model", "model.served": "gen_ai.response.model",
         "response.id": "gen_ai.response.id", "request.max_tokens": "gen_ai.request.max_tokens",
         "request.effort": "gen_ai.request.reasoning.level", "prompt.name": "gen_ai.prompt.name",
         "prompt.version": "gen_ai.prompt.version", "agent.name": "gen_ai.agent.name",
         "tool.name": "gen_ai.tool.name", "tool.call_id": "gen_ai.tool.call.id",
         "tokens.output": "gen_ai.usage.output_tokens",
         "tokens.cache_read": "gen_ai.usage.cache_read.input_tokens",
         "tokens.cache_write": "gen_ai.usage.cache_write.input_tokens",
         "tokens.thinking": "gen_ai.usage.reasoning.output_tokens"}
ONLY_IF_NONZERO = {"tokens.cache_read", "tokens.cache_write", "tokens.thinking"}


def to_otel(span: dict) -> dict:
    """One span as an exporter would hand it to an OpenTelemetry backend."""
    attributes = span["attributes"]
    if span["kind"] == "model":
        name, kind = f"chat {attributes['model.requested']}", "CLIENT"
        out = {"gen_ai.operation.name": "chat",
               "gen_ai.provider.name": {"claude": "anthropic"}.get(attributes["provider"], attributes["provider"]),
               # THE TRAP: in the conventions, input tokens INCLUDE cache reads and writes.
               "gen_ai.usage.input_tokens": total_input(attributes),
               "gen_ai.response.finish_reasons": [attributes["stop_reason"]]}
        if "ttft_ms" in attributes:
            # NOT gen_ai.response.time_to_first_chunk. That one stops at the first chunk of
            # ANY output, thinking and tool-call arguments included; ours waits for the
            # first TEXT, so a reply that is only a tool call has none. Own measure, own name.
            out["desk.time_to_first_text"] = attributes["ttft_ms"] / 1000                  # seconds
    elif span["kind"] == "tool":
        name, kind, out = f"execute_tool {attributes['tool.name']}", "INTERNAL", {"gen_ai.operation.name": "execute_tool"}
    elif span["kind"] == "agent":
        name, kind, out = f"invoke_agent {attributes['agent.name']}", "INTERNAL", {"gen_ai.operation.name": "invoke_agent"}
    else:
        name, kind, out = span["name"], "SERVER", {}
    for key, value in attributes.items():
        if key in GENAI:
            if value or key not in ONLY_IF_NONZERO:
                out[GENAI[key]] = value
        elif key.startswith("error."):
            out[key] = value                     # error.type is a general OpenTelemetry attribute
        elif key not in ("tokens.input", "stop_reason", "ttft_ms", "provider"):
            out["desk." + key] = value
    return {"name": name, "kind": kind, "trace_id": span["trace_id"], "span_id": span["span_id"],
            "parent_span_id": span["parent_id"], "status": "ERROR" if span["status"] == "error" else "OK",
            "resource": {"service.name": span["service"]}, "duration_ms": duration(span), "attributes": out}


def main() -> None:
    show.title("Lesson 11.1: Traces, logs and metrics for an agent")

    # ------------------------------------------------------------------ 1 --
    show.step("1. The complaint, and what a log without ids can answer")
    show.say(CASE["task"])
    show.note("Replayed from scripts on every back end. Three tickets overlap in time; "
              "every latency in this lesson's tool calls is simulated.")
    # THE NAIVE RECORD. The old desk harness wrote a text line whenever a step
    # ended. Each line is true. The trouble starts when more than one ticket
    # is in flight: the lines interleave, and nothing on a line says whose it is.
    runs = [(n["ticket"], desk_run(n["ticket"], seed=n["seed"], replay=True, start_ms=n["start_ms"],
                                   jitter=n["jitter"], stock_timeouts=n["stock_timeouts"])[0])
            for n in CASE["neighbours"]]
    windows = {ticket: (run.spans[0]["start_ms"], run.spans[0]["end_ms"]) for ticket, run in runs}
    log = sorted((ts, level, text, ticket) for ticket, run in runs for ts, level, text in flat_lines(run))
    retry_at = next(index for index, line in enumerate(log) if "tool.retry" in line[2])
    for ts, level, text, _ in log[retry_at - 4:retry_at + 4]:
        print(f"    {stamp(ts)} {level:<5}{text}")
    unnamed = [line for line in log if "ticket=" not in line[2]]
    in_flight = {line: sum(1 for first, last in windows.values() if first <= line[0] <= last) for line in log}
    spread = Counter(in_flight[line] for line in unnamed)
    start, end = windows[TICKET["id"]]
    inside = [line for line in log if start <= line[0] <= end]
    print()
    show.value("lines in the log", f"{len(log)} from {len(runs)} tickets; {len(log) - len(unnamed)} name a ticket")
    show.value("the other lines", "; ".join(f"{count} fit {fits} ticket(s)" for fits, count in sorted(spread.items())))
    show.value(f"{TICKET['id']} took", f"{end - start} ms. {len(inside)} lines fall in that window, "
               f"{sum(1 for line in inside if line[3] == TICKET['id'])} are its own")
    show.value("timeout lines", f"{sum(1 for line in log if 'tool.retry' in line[2])} in the log; the one above could "
               f"belong to {in_flight[log[retry_at]]} of {len(runs)} tickets")
    show.say(f"""
        The log proves that a stock check timed out at {stamp(log[retry_at][0])}. It cannot say
        for which ticket, which agent was waiting, or which model call had asked for
        it. Guessing by time is wrong whenever runs overlap. A ticket number on every
        line would help a little, but a line still would not know its PLACE in the run.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The same ticket with a trace: three ids on every step")
    # Here the model is really in the loop: it decides which tools to call and
    # writes the answer, and the tracer records whatever it does.
    replay = False
    if current_provider() == "claude":
        model, most = claude_model(), 2 * MAX_TURNS      # two agent runs: ask_parts_desk allows one hand-off
        worst = (f"about ${most * pricing.cost_usd(model, input_tokens=1500, output_tokens=MAX_TOKENS):.2f}"
                 if model in pricing.MODELS else "an amount lab/pricing.py cannot estimate")
        replay = not show.confirm(f"Run the desk agent and the parts desk live: at most {most} requests "
                                  f"on {model}, worst case {worst} at list prices. Send it?")
        if replay:
            show.note("Not sent: the scripted run is replayed instead.")
    tracer, result = desk_run(TICKET["id"], seed=1101, replay=replay)
    delegated = any(span["name"] == f"invoke_agent {CASE['parts']['agent']}" for span in tracer.spans)
    retried = any(event["event"] == "tool.retry" for event in tracer.events)
    if not (delegated and retried and result["stopped"] == "end_turn"):
        # A model does not always follow the plan in its prompt. The lesson needs
        # a run that crosses the subagent boundary and meets the slow stock service.
        show.note(f"This live run ended with '{result['stopped']}', delegated: {delegated}, stock retry seen: "
                  f"{retried}. The steps below need all three, so they follow the scripted run instead.")
        tracer, result = desk_run(TICKET["id"], seed=1101, replay=True)
    spans, events, root = tracer.spans, tracer.events, tracer.spans[0]
    scripted = any(span["attributes"].get("provider") == "offline" for span in spans)
    print("  The answer the customer gets:")
    show.block({"type": "text", "text": result["final"] or "(no answer)"})
    show.value("recorded", f"{len(spans)} spans and {len(events)} log events for one ticket")
    first_tool = next(span for span in spans if span["kind"] == "tool")
    for span in (root, first_tool):
        show.data({key: span[key] for key in ("name", "trace_id", "span_id", "parent_id", "start_ms", "end_ms")})
    show.note("Model latencies are " + ("scripted (offline there is no model to time)" if scripted
              else "measured on this back end") + "; tool latencies are simulated. "
              "Times are milliseconds since the ticket arrived.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Follow the run end to end: the tree, and where the time went")
    # A tracing backend draws this tree from the three ids alone. Indent = parent.
    # "self" is a span's own work, not waiting for a child: the column sums to the run.
    print_tree(spans)
    kids = children_of(spans)
    by_kind = Counter()
    for span in spans:
        by_kind[span["kind"]] += self_ms(span, kids)
    total = duration(root)
    slowest = max(spans, key=lambda span: self_ms(span, kids))
    print()
    show.value("the whole run", f"{total} ms")
    show.value("self time by kind", ", ".join(f"{kind} {ms} ms ({100 * ms / max(total, 1):.0f}%)"
                                               for kind, ms in by_kind.most_common() if ms))
    show.value("largest self time", f"{label_of(slowest)}: {self_ms(slowest, kids)} ms")
    show.value("which is inside", " < ".join(label_of(span) for span in ancestors(slowest, spans)[1:3]))
    checks = integrity(spans)
    show.value("integrity", ", ".join(f"{count} {name}" for name, count in checks.items()))
    show.say("""
        One trace, one root, no span whose parent is missing, none that sticks out of
        its parent: the instrumentation is whole, and the tree answers the complaint by
        lookup. Read down the self column for the biggest number, then up the indentation.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Context propagation: what crosses the boundary")
    handoff = next((span for span in spans if span["attributes"].get("tool.name") == "ask_parts_desk"), first_tool)
    carrier = inject(handoff)
    show.value("the carrier", carrier["traceparent"])
    show.value("read on the other side", f"trace id {extract(carrier)[0][:8]}..., parent span {extract(carrier)[1]}")
    received = (carrier["traceparent"], carrier["traceparent"][:40], "00-" + "0" * 32 + "-" + "0" * 16 + "-01", "")
    show.table([[text or "(no header at all)",
                 "joins the caller's trace" if extract({"traceparent": text}) else "starts a NEW trace, no error"]
                for text in received], ["traceparent received", "the receiver"])
    # THE NAIVE VERSION: the lead calls the parts desk and passes only the
    # brief. Everything still works and every span is still written. The trace
    # is cut in two, and nothing links the halves. Both runs below are replays.
    table = []
    for name, propagate in (("carrier sent", True), ("carrier dropped", False)):
        run, _ = desk_run(TICKET["id"], seed=1101, replay=True, propagate=propagate)
        mine = [span for span in run.spans if span["trace_id"] == run.spans[0]["trace_id"]]
        calls = [span for span in run.spans if span["kind"] == "model"]
        seen = [span for span in calls if span in mine]
        gap = next(span for span in run.spans if span["attributes"].get("tool.name") == "ask_parts_desk")
        table.append([name, integrity(run.spans)["traces"], f"{len(mine)} of {len(run.spans)}",
                      f"{len(seen)} of {len(calls)}",
                      sum(total_input(s["attributes"]) + s["attributes"]["tokens.output"] for s in seen),
                      f"{self_ms(gap, children_of(mine))} ms",
                      "yes" if any(e["event"] == "tool.retry" and e["trace_id"] == mine[0]["trace_id"]
                                   for e in run.events) else "NO"])
    show.table(table, ["run", "traces", "spans", "model calls", "tokens", "hand-off self", "retry found"])
    show.say("""
        With the carrier dropped, the ticket's trace shows a hand-off that took
        seconds for no visible reason, and the parts desk's tokens are missing
        from the ticket's total. The spans exist, in a second trace nobody will
        connect to this ticket. The rule is the same on every hop (an HTTP header,
        an environment variable for a subprocess, metadata on a queue message):
        the receiver opens its first span with the caller's span id as parent.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. What to write on a model-call span")
    model_spans = [span for span in spans if span["kind"] == "model"]
    last_call = [span for span in model_spans if span["attributes"]["agent.name"] == CASE["lead"]["agent"]][-1]
    show.data(last_call["attributes"], "the attributes of the lead's last model call")
    # WHY EACH ONE.
    #   model.requested / served  an alias or a fallback can make them differ, and
    #                             behaviour follows the model that SERVED the reply
    #   request.id / response.id  the provider's ids; support asks for the request id
    #   stop_reason               the first thing to slice by when quality drops
    #   tokens.*                  meters priced differently; thinking is a share of
    #                             output. Cost itself is lesson 11.3
    #   prompt.name / version     ties a regression to the prompt change behind it
    #   request.effort, max_tokens  settings that change length, time and cost
    #   duration and ttft_ms      the wait for the whole reply, and for its first text
    # NOT here: prompts, replies, tool inputs and outputs. Content is a separate
    # decision with its own policy (lesson 11.2).
    show.table([[f"{a['agent.name']} #{a['turn']}", a["tokens.input"], a["tokens.cache_read"],
                 a["tokens.cache_write"], total_input(a), a["tokens.output"], a.get("tokens.thinking", "-"),
                 a.get("ttft_ms", "-")] for a in (span["attributes"] for span in model_spans)],
               ["model call", "input", "cache read", "cache write", "all input", "output", "thinking", "ttft_ms"])
    uncached = sum(span["attributes"]["tokens.input"] for span in model_spans)
    everything = sum(total_input(span["attributes"]) for span in model_spans)
    output = sum(span["attributes"]["tokens.output"] for span in model_spans)
    thinking = sum(span["attributes"].get("tokens.thinking", 0) for span in model_spans)
    differ = sum(1 for span in model_spans if span["attributes"]["model.requested"] != span["attributes"]["model.served"])
    show.value("input_tokens alone", f"{uncached} tokens; with cache reads and writes: {everything}")
    show.value("thinking", f"{thinking} of {output} output tokens" if thinking
               else "not reported by this back end (the attribute is absent, not 0)")
    show.value("requested != served", f"{differ} of {len(model_spans)} calls")
    if scripted:
        show.note("Offline the token meters and ids are scripted in the data file to look like a desk "
                  "with a long cached prompt. They are illustrative, not measurements.")
    cached = (f"A dashboard that sums only input_tokens would report {uncached} tokens read where the model read "
              f"{everything}." if everything > uncached else "This back end reported no cache meters, so here "
              "input_tokens is the whole input. With prompt caching on Claude it is only the uncached part.")
    show.say(f"""
        {cached} Record every meter separately and add them up at query time. Record
        the ids even though no chart will ever use them: they are how one span is
        matched to the provider's side of the same call.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Log events, joined to the trace by id")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, records in (("spans.jsonl", spans), ("events.jsonl", events)):
        (OUTPUT / name).write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    show.value("written", f"{OUTPUT.relative_to(ROOT).as_posix()}/spans.jsonl and events.jsonl")
    # A LOG EVENT is for something that happens at one moment: a retry, a
    # hand-off, a decision. One JSON object per event, a stable event name
    # instead of a sentence, a severity, and the two ids. The model and tool
    # lines of the old log are gone: a step with a start and an end is a span.
    warning = next(event for event in events if event["event"] == "tool.retry")
    show.data(warning, "one log event")
    where = next(span for span in spans if span["span_id"] == warning["span_id"])
    print("  Joined on span_id, then walked up the parent ids:")
    for depth, span in enumerate(reversed(ancestors(where, spans))):
        print(f"    {'  ' * depth}{label_of(span)}  [{span['service']}]")
    asked_by = next((span for span in model_spans
                     if where["attributes"].get("tool.call_id") in span["attributes"]["response.tool_calls"]), None)
    if asked_by:
        on_claude = asked_by["attributes"]["provider"] == "claude"
        missing = "id not recorded" if on_claude else "id not exposed by this back end"
        show.value("asked for by", f"{label_of(asked_by)} of {asked_by['attributes']['agent.name']} "
                   f"(request {asked_by['attributes'].get('request.id', missing)})")
        if on_claude and "request.id" not in asked_by["attributes"]:
            # A gap in THIS client, not in the provider (step 10 counts it).
            show.note("Every Claude response has a request-id header. This lab's streamed reply did not "
                      "keep it: in your own client, read the header and put it on the span.")
    lost = where["attributes"].get("retry.lost_ms", 0)
    show.value("on that span", f"retry.lost_ms {lost} = {where['attributes'].get('retry.count', 0)} x "
               f"({warning['waited_ms']} ms wait + {TOOL_MS['check_stock_backoff']} ms backoff)")
    show.value("its last attempt", f"{duration(where) - lost} ms, the rest of the span's {duration(where)} ms")
    known = {span["span_id"] for span in spans}
    complete = sum(1 for event in events if all(event.get(field) not in (None, "") for field in ID_FIELDS)
                   and event["span_id"] in known and event["severity"] in ("INFO", "WARN", "ERROR"))
    show.value("events that join", f"{complete} of {len(events)} have every required field and a span that exists")
    timed = sum(1 for span in spans if span["kind"] in ("model", "tool"))
    show.value("old log, same run", f"{timed} lines with a duration are now spans, {len(events)} moments are events")
    show.value("the timeout line", f"fits {len(runs)} tickets by time, exactly 1 trace by id")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Metrics: spans, summed")
    # A trace answers "why was THIS run slow". "How often are runs slow" needs
    # a number over all runs, cheap enough to keep for a year and to alert on.
    # That is a metric, and it can be derived from the spans you already have.
    day = simulated_day(tracer, random.Random(11))
    calls, tokens, tools, buckets = derive_metrics(day)
    show.note(f"A simulated day: {len(day)} runs made by varying the run above. Invented data.")
    show.table([[name, ", ".join(f"{key}={value}" for key, value in zip(keys, labels)), count]
                for name, keys, counter in (("desk.model.calls", ("model", "stop_reason"), calls),
                                            ("desk.tokens", ("model", "type"), tokens),
                                            ("desk.tool.calls", ("tool", "outcome"), tools))
                for labels, count in sorted(counter.items())], ["counter", "labels (one row = one series)", "value"])
    print()
    for bucket in buckets:
        bound = "more" if bucket["le"] == float("inf") else f"<= {bucket['le']} s"
        print(f"    desk.run.duration {bound:>9} {bucket['count']:>4}  {'#' * (bucket['count'] // 8):<22}"
              + (f" exemplar {bucket['exemplar'][:12]}..." if bucket["count"] else ""))
    ordered = sorted(run["ms"] for run in day)
    exact = ordered[max(0, -(-95 * len(ordered) // 100) - 1)]          # nearest-rank p95
    estimate = next(bucket for index, bucket in enumerate(buckets)
                    if sum(item["count"] for item in buckets[:index + 1]) >= 0.95 * len(day))
    print()
    show.value("p95 from the spans", f"{exact} ms")
    show.value("p95 from the histogram", "above the last bucket" if estimate["le"] == float("inf")
               else f"somewhere up to {estimate['le']} s (a bucket, not a value)")
    show.say(f"""
        The histogram keeps {len(buckets)} counts in place of {len(day)} durations. That is
        why it is cheap, and why it can only say which bucket holds the 95th
        percentile. The exemplar is the way back: one trace id per bucket, so "the
        slow bucket grew" leads to a real run you can open like the tree in step 3.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Metric, log or trace? Count the values")
    # CARDINALITY decides. Every distinct combination of label values is one time
    # series the metrics store keeps. A label with 3 values triples a metric; one
    # with a value per request makes it a very expensive copy of the log.
    base = len(tokens)
    facts = [("model served", [c["model.served"] for run in day for c in run["model"]], False),
             ("stop_reason", [c["stop_reason"] for run in day for c in run["model"]], False),
             ("tool name", [t["tool.name"] for run in day for t in run["tool"]], False),
             ("prompt version", [c["prompt.version"] for run in day for c in run["model"]], False),
             ("branch", [run["branch"] for run in day], False),
             ("customer id", [run["customer.id"] for run in day], False),
             ("ticket id / trace id", [run["trace_id"] for run in day], False),
             ("request id", [c["request.id"] for run in day for c in run["model"]], False),
             ("customer's message text", [run["ticket.id"] for run in day], True)]
    rows = []
    for name, values, is_content in facts:
        distinct, early = len(set(values)), len(set(values[:len(values) // 4]))
        grows = distinct > 1.5 * early          # still meeting new values late in the day?
        if is_content:
            home = "a capture policy decides (11.2)"
        elif grows or base * distinct > SERIES_BUDGET:
            home = "span and log event only"
        else:
            home = "metric label, and span"
        rows.append([name, distinct, "yes" if grows else "no", base * distinct, home])
    show.table(rows, ["fact", "values", "still growing", "series", "where it goes"])
    show.say(f"""
        The rule, as the code above applies it: a fact may be a metric label when its
        set of values is small, has stopped growing, and keeps the metric under its
        series budget (here {SERIES_BUDGET}; "series" is what desk.tokens, {base} series today, would
        become). Whatever identifies one customer, run or request goes on the span and
        the log event. You lose nothing: the exemplar leads from the metric to the detail.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. The same design in OpenTelemetry and in Claude's products")
    show.note("Shapes and recorded examples only. Nothing in this step is sent or switched on.")
    # (a) OPENTELEMETRY is the vendor-neutral standard for the three signals
    # (traces, metrics, logs) and for OTLP, the protocol that ships them. Its
    # SEMANTIC CONVENTIONS FOR GENERATIVE AI fix the names: spans "chat <model>",
    # "execute_tool <tool>", "invoke_agent <agent>", attributes under gen_ai.
    # They are still marked "Development" and names have changed between
    # versions (the metric names did, between the commit the Claude span
    # reference follows and today's main branch). Pin the version you emit.
    show.data(to_otel(last_call), "the model span of step 5 under the GenAI convention names")
    show.data(to_otel(where)["attributes"], f"and the attributes of '{to_otel(where)['name']}'")
    # (b) THE CLAUDE API can emit such spans itself (OpenTelemetry tracing, a
    # beta: names can still change). SDK tracing: the Anthropic SDK emits a
    # CLIENT span per request, anthropic.messages.create; its tool runner adds
    # anthropic.messages.tool_runner and "anthropic.custom_tool_use <tool>".
    # API tracing: the API sends a SERVER span of the same name to an OTLP
    # destination you add in the Console, with anthropic.model_request spans and
    # "anthropic.tool_use <tool>" spans for tools it runs itself. The API reads
    # the `traceparent` header of your request, so its spans hang under yours as
    # the parts desk did in step 4; with the sampled flag off it emits none.
    # Spans hold metadata only unless you turn the content mode on, and carry
    # anthropic.request.id, anthropic.message.stop_reason, gen_ai.response.model,
    # gen_ai.request.reasoning.level (effort) and gen_ai.usage.reasoning.output_tokens.
    recorded = CASE["recorded_api_trace"]
    show.note(recorded["label"])
    show.table([[s["source"], s["kind"], s["name"], s["span_id"], s["gen_ai.usage.input_tokens"]]
                for s in recorded["spans"]], ["from", "kind", "span name", "span id", "gen_ai.usage.input_tokens"])
    unique = {(s["trace_id"], s["span_id"]): s for s in recorded["spans"]}.values()
    once = sum(s["gen_ai.usage.input_tokens"] for s in unique
               if s["name"] == "anthropic.messages.create" and s["kind"] == "SERVER")
    show.value("summing every span", f"{sum(s['gen_ai.usage.input_tokens'] for s in recorded['spans'])} input tokens")
    show.value("counted once", f"{once} input tokens")
    show.note("Delivery is at-least-once: drop duplicates by trace id + span id, then sum ONE level of ONE source.")
    # (c) CLAUDE CODE AND THE AGENT SDK export all three signals when these
    # variables are set. The Agent SDK emits nothing itself: it runs Claude Code
    # as a child process and passes them on (ClaudeAgentOptions.env or the
    # process environment). Traces are a beta behind the second switch. Spans:
    # claude_code.interaction per prompt with claude_code.llm_request and
    # claude_code.tool children; a subagent's spans nest under the tool span
    # that spawned it. Agent SDK and `claude -p` runs read TRACEPARENT from
    # their environment and become a child of YOUR span (interactive sessions
    # ignore it); with tracing on, Bash and PowerShell commands the agent runs
    # inherit one too (behind a custom ANTHROPIC_BASE_URL only when
    # CLAUDE_CODE_PROPAGATE_TRACEPARENT=1 is set).
    show.data({
        "CLAUDE_CODE_ENABLE_TELEMETRY": "1", "CLAUDE_CODE_ENHANCED_TELEMETRY_BETA": "1",
        "OTEL_TRACES_EXPORTER": "otlp", "OTEL_METRICS_EXPORTER": "otlp", "OTEL_LOGS_EXPORTER": "otlp",
        "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
        "OTEL_EXPORTER_OTLP_ENDPOINT": "https://collector.spoke-sprocket.example:4318",
        "OTEL_SERVICE_NAME": "desk-agent",
        "OTEL_RESOURCE_ATTRIBUTES": "deployment.environment=production,branch=leeds",
    }, "environment for Claude Code or an Agent SDK agent (content stays off: lesson 11.2)")
    show.table([
        ["input tokens", "gen_ai.usage.input_tokens: cache included", "input_tokens: cache EXCLUDED"],
        ["cache read", "gen_ai.usage.cache_read.input_tokens", "cache_read_tokens"],
        ["cache write", "gen_ai.usage.cache_write.input_tokens", "cache_creation_tokens"],
        ["stop reason", "anthropic.message.stop_reason", "stop_reason"],
        ["request id", "anthropic.request.id", "request_id (also on log events)"],
        ["first chunk", "gen_ai.response.time_to_first_chunk, s", "ttft_ms: first stream event"],
    ], ["fact", "Claude API span", "claude_code.llm_request span"])
    # Two rows bite. "Input tokens" is two different sums in the two exports:
    # check before you add them. "Time to first token" stops at a different
    # event in each (the first content_block_delta, which may carry thinking
    # or tool input; the first stream event, which comes before any token).
    # This lesson's first TEXT is a third measure, hence its own name in (a).
    # Claude Code also has cardinality switches
    # of the kind step 8 argued for, such as OTEL_METRICS_INCLUDE_SESSION_ID,
    # and never puts its per-prompt id (prompt.id) on a metric.
    # (d) REQUEST IDS. Every Claude API response has a `request-id` header
    # (req_...); the Python and TypeScript SDKs expose it as `_request_id` on the
    # response object and an error body carries `request_id`. Put it on the
    # span: it is the id Anthropic support asks for, and the one Claude's own
    # spans record as anthropic.request.id.

    # ----------------------------------------------------------------- 10 --
    show.step("10. What to measure about your own telemetry")
    size = (OUTPUT / "spans.jsonl").stat().st_size + (OUTPUT / "events.jsonl").stat().st_size
    wanted = ("model.served", "stop_reason", "request.id", "response.id", "prompt.version")
    present = sum(1 for span in model_spans for key in wanted if span["attributes"].get(key))
    show.table([
        ["traces that are whole", "1 of 1" if checks["roots"] == 1 and not checks["orphans"] else "0 of 1",
         "a drop: a hop lost the carrier"],
        ["log events joined to a span", f"{complete} of {len(events)}", "a drop: code logs outside a span"],
        [f"{len(wanted)} key attributes, model spans", f"{present} of {len(wanted) * len(model_spans)}",
         "a gap: a question with no answer"],
        ["series per metric", f"{len(tokens)}, {len(calls)} and {len(tools)}", f"alert before the budget ({SERIES_BUDGET})"],
        ["telemetry bytes per run", f"{size}, or {size * len(day) / 1e6:.1f} MB a day", "a bill too (sampling: lesson 11.6)"],
        ["spans lost on export", "not measurable here", "compare sent with received"],
    ], ["measure", "this run", "why watch it"])
    show.takeaways([
        "Three ids make a run followable: a trace id shared by every step, a span id per step, "
        "and the parent's span id. The tree survives a boundary only if the caller hands over "
        "its context, so send the traceparent text on every hop and count broken traces.",
        "On a model span record the model that served, the provider's request id, the stop reason, "
        "every token meter separately, the prompt version and the settings. Leave content out.",
        "A step with a duration is a span, a moment is a log event carrying the span's ids, and a "
        "metric is spans summed. Derive the metric and keep an exemplar trace id as the way back.",
        "Cardinality decides where a fact lives: small, closed sets may be metric labels; whatever "
        "names one customer, run or request belongs on spans and log events.",
        "Use the published names (OpenTelemetry's gen_ai attributes, Claude's span reference) and "
        "check what each export means by 'input tokens' before you add numbers together.",
    ])


# TRY THIS
# --------
# 1. In data/01_desk_run.json, under "neighbours", set "stock_timeouts" of T-5513
#    to 1. Step 1 now counts two timeout lines and cannot tell whose either is.
# 2. In ask_parts_desk(), change inject(span) to inject(tracer.spans[0]). The parts
#    desk now hangs under the ROOT span. In step 3 the integrity checks still
#    pass, yet the hand-off shows seconds of unexplained self time and the root's
#    goes negative: a wrong parent is harder to notice than a missing one.
# 3. Set SERIES_BUDGET to 10 and read step 8 again. Which facts stop being metric
#    labels, and which question could a dashboard then no longer answer?
# 4. Change one word of the lead's system prompt in the data file and find the
#    attribute in step 5 that changed.
if __name__ == "__main__":
    run_lesson(main)
