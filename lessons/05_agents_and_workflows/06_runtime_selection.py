"""
Lesson 5.6: Your harness or a managed sandbox - choosing who runs the loop

WHAT YOU WILL LEARN
-------------------
* The four ways to run an agent loop, from "you write it" to "Anthropic hosts
  it", and exactly what you still own on each one.
* How to pick one from written requirements: run length, resuming, where files
  may live, how much control you need, beta tolerance and who can operate it.
* The building blocks of Claude Managed Agents: an agent (created once and
  versioned), an environment (a container template), a session (one run) and
  events (everything that goes in or comes out).
* How to drive a managed session correctly: open the stream first, answer tool
  events, read WHY the session went idle, and recover after a dropped connection.

WHY IT MATTERS
--------------
The runtime decides who is paged at 3 a.m. If you own the loop, you also own
the sandbox, the storage, the retries and every limit. If you hand the loop to
a hosted runtime, you get a sandbox and resumable sessions, but your data and
the run's history live with the provider and you work through its event
protocol. Picking by convenience and checking data rules afterwards is how
projects get rebuilt. And a client that misreads "idle" as "done" reports a
paused, half-finished run as a success.

HOW TO RUN
----------
    python run.py 5.6                    step 8 uses your local Ollama model
    python run.py 5.6 --offline          scripted replies, same result every run
    python run.py 5.6 --provider claude  step 8 uses Claude; step 9 offers a real
                                         managed session (asks first; it creates
                                         billable, persistent resources)

Steps 4 to 7 replay a RECORDED-SHAPE session through a simulator on every back
end: a managed session cannot run on a local model, and the simulator lets the
lesson cut the connection or hit a budget on demand.

WORDS USED
----------
harness         the code around the model that runs the loop, the tools and the limits
runtime         where and by whom the agent loop is run
sandbox         an isolated machine (usually a container) where tools run commands and code
managed runtime a hosted service that runs the loop for you (here: Claude Managed Agents)
agent object    a stored, versioned agent definition: model, system prompt, tools
environment     a template from which a session's container is made
session         one run of an agent object inside an environment
event           one message in or out of a session (agent.message, user.message, ...)
thread          one agent's own conversation and event stream inside a session; a
                session with several agents has several threads
stream          a long-lived connection that delivers new events as they happen
settle event    an event that resolves work already in progress (a tool result, an
                approval or an interrupt) instead of starting new work
budget          a hard spending cap set when a session is created
"""

import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (ROOT, Script, chat, claude_client, claude_model, current_provider,  # noqa: E402
                 run_lesson, show, tool_call)

DATA = Path(__file__).resolve().parent / "data"
# Files this lesson writes at run time live here, never in the lesson folder.
OUT = ROOT / ".lab_output" / "lesson_5_6"

# SOURCES for the notes that close steps 2 and 7, and for evaluated_permission
# https://code.claude.com/docs/en/claude-code-on-the-web             cloud sessions
# https://code.claude.com/docs/en/remote-control                     runs on your machine
# https://platform.claude.com/docs/en/managed-agents/session-threads threads, cross-posted calls
# https://platform.claude.com/docs/en/managed-agents/workflow-runs   when the work is done
# https://platform.claude.com/docs/en/managed-agents/budgets         one cap for all threads
# https://platform.claude.com/docs/en/managed-agents/permission-policies  allow, ask, deny


# =========================================================================== #
# The workshop's two custom tools. They are plain Python functions that run on
# YOUR machine, whichever runtime runs the loop. On a managed runtime they are
# "custom tools": the agent asks for them with an event and your program
# answers with the result (step 5).
# =========================================================================== #
SUPPLIER_STOCK = {"RD-R7000": {"in_stock": 3, "price_gbp": 41.50}}


def lookup_supplier(part: str) -> str:
    item = SUPPLIER_STOCK.get(part.strip().upper())
    if item is None:
        return f"No supplier record for {part!r}."
    return f"{item['in_stock']} in stock at {item['price_gbp']:.2f} GBP each."


def draft_purchase_order(part: str, quantity: int = 1) -> str:
    # A DRAFT only. Sending an order is a side effect a person should approve.
    return f"Draft PO-0077 saved for review: {quantity} x {part}. Not sent."


CUSTOM_TOOLS = {"lookup_supplier": lookup_supplier, "draft_purchase_order": draft_purchase_order}


def run_custom_tool(name: str, tool_input: dict) -> str:
    """Run one custom tool. Any failure becomes a text result, never a crash,
    because a model can send a wrong tool name or wrong arguments (a missing
    field, a number where text was expected). The model reads the error text
    and can try again; a crash would kill the whole run."""
    if name not in CUSTOM_TOOLS:
        return f"Unknown tool {name!r}. Available: {', '.join(CUSTOM_TOOLS)}"
    try:
        return CUSTOM_TOOLS[name](**tool_input)
    except Exception as error:
        return f"Tool {name} failed with these arguments: {error}"


# =========================================================================== #
# PART 1 - choosing a runtime from requirements
# The five possible answers below are explained one by one in step 1 of
# main(); "no fit yet" means no runtime meets every requirement today.
# =========================================================================== #
MANUAL = "your own loop (Messages API)"
TOOL_RUNNER = "SDK tool runner"
AGENT_SDK = "Agent SDK in your process"
MANAGED_CLOUD = "managed runtime, cloud sandbox"
MANAGED_SELF = "managed runtime, self-hosted sandbox"
NO_FIT = "no fit yet"

# What stays YOUR job on each choice. Read these before the "why": they are
# the real cost of the decision.
YOU_OWN = {
    MANUAL: "the loop, tool execution, any sandbox, history storage, limits, retries policy",
    TOOL_RUNNER: "tool functions, any sandbox, history storage, limits (the SDK runs the loop)",
    AGENT_SDK: "the machine or container it runs on, its session files, permissions and hooks",
    MANAGED_CLOUD: "the agent definition, your app, answers to custom tools and approvals, the budget",
    MANAGED_SELF: "as cloud, plus the worker and container that run the tools, and their security",
    NO_FIT: "a decision: relax a requirement or build the missing capability first",
}

# A rule of thumb for this lab, not a documented number: runs this long are
# where losing the connection, or the laptop, becomes a normal event.
LONG_RUN_MINUTES = 30


def choose_runtime(card: dict) -> tuple[str, str]:
    """Return (choice, reason). Hard constraints are checked FIRST, convenience
    last: a constraint you discover after building is a rebuild."""
    long_run = card["max_run_minutes"] >= LONG_RUN_MINUTES or card["needs_resume_after_disconnect"]
    # "heavy" work is what a managed runtime is built for: long, resumable,
    # or running shell commands and code that need an isolated machine.
    heavy = long_run or card["needs_sandboxed_code_execution"]

    # 1. Something only a hand-written loop can do. A "transport" is the way
    #    requests travel to the API, for example through a company gateway
    #    that signs each request. The reference names custom transports and
    #    request shapes an SDK cannot build as the reasons to
    #    own the whole loop (approval gates and logging are NOT reasons: the
    #    tool runner supports both).
    if card["needs_custom_transport_or_request_shapes"]:
        return MANUAL, "requests go through a transport no SDK helper can drive"

    # 2. Long, resumable or sandboxed work: the case a managed runtime exists
    #    for. It is a beta API, so it needs a team that accepts beta surfaces.
    if heavy and card["beta_acceptable"]:
        if card["files_must_stay_in_own_network"]:
            if card["team_can_operate_a_sandbox"]:
                return MANAGED_SELF, "long sandboxed run, files must stay home: hosted loop, your tool machines"
            return NO_FIT, "files must stay home, which needs a sandbox the team cannot run yet"
        return MANAGED_CLOUD, "long, resumable, sandboxed run and no rule against a hosted sandbox"

    # 3. Same need, but no beta allowed. The tool runner is beta too, so what
    #    is left is a loop on the Messages API, plus everything a managed
    #    runtime would have supplied: a sandbox, stored history, resuming.
    if heavy:
        if card["team_can_operate_a_sandbox"]:
            return MANUAL, "beta not allowed: you build the sandbox, storage and resume yourself"
        return NO_FIT, "needs a sandbox and resuming, but no beta and no team to run one"

    # 4. Short work. Claude Code's tools and project files point to the Agent SDK.
    if card["wants_claude_code_tools_and_project_config"]:
        return AGENT_SDK, "wants Claude Code's tools and project files inside its own program"
    if card["beta_acceptable"]:
        return TOOL_RUNNER, "short custom-tool agent: the SDK runs the loop, your functions are the tools"
    return MANUAL, "short agent and no beta dependency allowed"


# =========================================================================== #
# PART 2 - the managed building blocks, as the exact keyword arguments you
# would pass to client.beta.environments / agents / sessions .create(...).
# Nothing here sends anything; step 9 is the only place a real call can happen.
# =========================================================================== #
TASK = ("Work order WO-1042 needs an RD-R7000 rear derailleur. Check supplier stock "
        "and draft a purchase order if we need one.")


def environment_body(kind: str) -> dict:
    if kind == "cloud":
        # The container runs on Anthropic's infrastructure. "limited" networking
        # allows package managers and MCP servers here and nothing else unless
        # you list hosts in allowed_hosts. "unrestricted" would give the whole
        # sandbox full internet access (apart from a general safety blocklist).
        return {"name": "workshop-env", "config": {"type": "cloud", "networking": {
            "type": "limited", "allow_package_managers": True, "allow_mcp_servers": True}}}
    # self_hosted: that one field is the whole config. Your worker polls
    # Anthropic for work (outbound only) and runs bash, file and code tools in
    # YOUR container. The loop itself still runs on Anthropic's side, and tool
    # inputs and outputs still travel there so the model can read them.
    # web_search and web_fetch run on Anthropic's servers with either type.
    return {"name": "workshop-env-onprem", "config": {"type": "self_hosted"}}


def agent_body(model: str) -> dict:
    # The agent object holds model, system and tools. It is created ONCE and
    # stored; every update that changes it creates a new immutable version.
    return {
        "name": "Workshop parts assistant",
        "model": model,
        "system": "You help a bicycle workshop check supplier stock and draft purchase "
                  "orders. Never send an order; drafts only.",
        "tools": [
            {
                # The pre-built toolset: bash, read, write, edit, glob, grep,
                # web_fetch, web_search, all running in the session's container
                # (the two web tools on Anthropic's servers). Both web tools are
                # switched off below; turn on only what the job needs.
                # permission_policy is the managed version of the approval gate
                # from lesson 4.3:
                #   always_allow  run without asking (the toolset's default)
                #   always_ask    pause; the session waits for user.tool_confirmation
                #   auto          the server decides per call: run, deny, or pause
                # "auto" is NOT a human checkpoint: a call it judges safe runs
                # before anyone sees it. Put always_ask on any tool a person
                # must review, e.g. configs: [{"name": "bash", "permission_policy":
                # {"type": "always_ask"}}].
                "type": "agent_toolset_20260401",
                "default_config": {"enabled": True, "permission_policy": {"type": "auto"}},
                "configs": [{"name": "web_fetch", "enabled": False},
                            {"name": "web_search", "enabled": False}],
            },
            # Custom tools: the managed version of client-side tools. The agent
            # never runs them; it emits agent.custom_tool_use and waits for your
            # program. They default to always_allow, but a custom tool may carry
            # its own "permission_policy" too. Either way, each agent.custom_tool_use
            # event says what to do in evaluated_permission: "allow" run it,
            # "ask" answer user.tool_confirmation first, "deny" skip it (the
            # server closes the call itself). handle() below checks this, so a
            # client never runs a call the policy denied.
            {"type": "custom", "name": "lookup_supplier",
             "description": "Stock and price of one part at our supplier. Input: the part code.",
             "input_schema": {"type": "object", "properties": {"part": {"type": "string"}},
                              "required": ["part"]}},
            {"type": "custom", "name": "draft_purchase_order",
             "description": "Save a draft purchase order for review. Never sends anything.",
             "input_schema": {"type": "object", "properties": {
                 "part": {"type": "string"}, "quantity": {"type": "integer"}},
                 "required": ["part", "quantity"]}},
        ],
    }


def session_body(agent_id: str, version: int, environment_id: str) -> dict:
    return {
        # Pinned: this run uses version N even if someone updates the agent
        # while it runs. The string form agent="agent_..." means "latest".
        "agent": {"type": "agent", "id": agent_id, "version": version},
        "environment_id": environment_id,
        "title": "WO-1042 derailleur",
        # A hard spending cap, in minor units as an integer STRING: "100" is
        # 1.00 USD (USD is the only currency). It can only be ADDED when the
        # session is created; later it can be changed or removed, never added.
        # It is priced at public list rates, not your contracted price.
        "budget": {"type": "limit", "max_list_cost": {"amount": "100", "currency": "USD"}},
    }


def review_session_body(body: dict) -> list[str]:
    """Catch the commonest setup mistake before it reaches the API."""
    # model/system/tools are not top-level sessions.create() fields. They live
    # on the agent object. To change one for a single run, the session's
    # `agent` takes a third form, {"type": "agent_with_overrides", "id": ...,
    # "model": ...}, which replaces that field for this session only and
    # creates no new agent version.
    problems = [f"`{key}` belongs on agents.create() (or inside an agent_with_overrides "
                "reference), not at the top level of sessions.create()"
                for key in ("model", "system", "tools") if key in body]
    if "agent" not in body:
        problems.append("a session must reference an agent object that already exists")
    return problems


def ensure_setup(state_path: Path, create_environment, create_agent) -> tuple[dict, list[str]]:
    """Create the environment and agent only if no stored id exists. Every run
    calls this; only the first one creates anything."""
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    created = []
    if "environment_id" not in state:
        state["environment_id"] = create_environment()
        created.append("environment")
    if "agent_id" not in state:
        state["agent_id"], state["agent_version"] = create_agent()
        created.append("agent")
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state, created


# =========================================================================== #
# PART 3 - a session simulator with the same three calls as the SDK:
#   stream(session_id)          client.beta.sessions.events.stream(session_id=...)
#   send(session_id, events)    client.beta.sessions.events.send(session_id=..., events=...)
#   list(session_id)            client.beta.sessions.events.list(session_id=...)
# It replays a recorded-shape event file, pausing wherever the recording
# waits for your answers. Events are plain dicts (an SDK event's .to_dict()).
# =========================================================================== #
class SimulatedAPIError(Exception):
    """What the simulator raises where the real API would answer 400."""


class EventLog:
    """Shared part of both services below: a history plus any open streams."""

    def __init__(self):
        self.history: list[dict] = []
        self.streams: list = []
        self.drop_next_stream_after = None   # simulator-only knob for step 6
        self.counter = 0

    def stream(self, session_id: str):
        s = FakeStream(self, self.drop_next_stream_after)
        self.drop_next_stream_after = None
        self.streams.append(s)
        return s

    def list(self, session_id: str) -> list[dict]:
        return list(self.history)            # a snapshot of every persisted event

    def emit(self, event: dict) -> None:
        # Every event is persisted (history) and delivered to streams that are
        # open RIGHT NOW. A stream opened later never receives it: no replay.
        self.history.append(event)
        for s in self.streams:
            s.buffer.append(event)

    def echo(self, event: dict) -> None:
        # The real stream echoes events you send, with a server-assigned id.
        self.counter += 1
        self.emit(dict(event, id=f"sevt_echo_{self.counter:02d}"))


class FakeStream:
    """One connection. It receives only events emitted while it is open, and
    can be told to "drop" after N events to imitate a network failure."""

    def __init__(self, service: EventLog, drop_after):
        self.service, self.drop_after = service, drop_after
        self.buffer: list[dict] = []
        self.delivered = 0

    # __enter__ and __exit__ let the stream be used in a `with` block, which
    # closes the connection at the end of the block even after an error, as
    # the SDK's stream object does.
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.buffer.clear()
        if self in self.service.streams:
            self.service.streams.remove(self)

    def __iter__(self):
        while self.buffer:
            self.delivered += 1
            yield self.buffer.pop(0)
            if self.drop_after and self.delivered >= self.drop_after:
                show.note("[simulator] the connection dropped here")
                self.close()                 # undelivered events are lost to this connection
                return
        # A real stream would now stay open, sending heartbeats, waiting for
        # events that may never come. The simulator ends the iteration instead.


class FakeSessionService(EventLog):
    def __init__(self, recorded: list[dict]):
        super().__init__()
        # Split the recording into segments, each ending at a session.status_idle.
        self.segments, current = [], []
        for event in recorded:
            current.append(event)
            if event["type"] == "session.status_idle":
                self.segments.append(current)
                current = []
        self.next_segment = 0
        self.pending: set[str] = set()       # event ids the session is waiting on
        self.idle_reason = None

    def send(self, session_id: str, events: list[dict]) -> None:
        start = False
        for event in events:
            kind = event["type"]
            # Validate like the real API: while waiting on you, or paused at the
            # budget, only SETTLE events are accepted.
            if kind == "user.message" and self.idle_reason in ("requires_action", "budget_reached"):
                raise SimulatedAPIError(
                    f"400: session is idle with stop_reason {self.idle_reason}; only settle events "
                    "(user.tool_confirmation, user.tool_result, user.custom_tool_result, "
                    "user.interrupt) are accepted")
            # Documented: a confirmation for a call that is not waiting on "ask"
            # is a 400. Refusing ANY answer to an id that is not pending is a
            # simplification of this simulator.
            target = event.get("custom_tool_use_id") or event.get("tool_use_id")
            if target is not None and target not in self.pending:
                raise SimulatedAPIError(f"400: {target} is not waiting for an answer")
            self.echo(event)
            self.pending.discard(target)
            start = start or kind == "user.message"
        if start or (self.idle_reason == "requires_action" and not self.pending):
            self.advance()
        elif self.idle_reason == "requires_action" and events:
            # Some requests answered, some not: the session goes idle again and
            # lists only the ids still waiting.
            self.counter += 1
            self.emit({"id": f"sevt_idle_{self.counter:02d}", "type": "session.status_idle",
                       "stop_reason": {"type": "requires_action", "event_ids": sorted(self.pending)}})

    def advance(self) -> None:
        if self.next_segment >= len(self.segments):
            return
        segment = self.segments[self.next_segment]
        self.next_segment += 1
        for event in segment:
            self.emit(dict(event))
        stop = segment[-1]["stop_reason"]
        self.idle_reason = stop["type"]
        self.pending = set(stop.get("event_ids", [])) if self.idle_reason == "requires_action" else set()


def load_events(name: str) -> list[dict]:
    lines = (DATA / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# =========================================================================== #
# PART 4 - the client. With a managed runtime you do not write a loop that
# calls the model. You SEND events and READ events; the loop runs elsewhere.
# This code is written against the three calls above, so it is the code you
# would point at the real SDK (step 9 does exactly that).
# =========================================================================== #
def describe(event: dict) -> str:
    kind = event["type"]
    if kind == "agent.message":
        text = " ".join(b.get("text", "") for b in event.get("content", []) if b.get("type") == "text")
        short = textwrap.shorten(text, 100, placeholder=" ...")
        return f'agent.message "{short}"'
    if kind in ("agent.custom_tool_use", "agent.tool_use", "agent.mcp_tool_use"):
        extra = f"  evaluated_permission={event['evaluated_permission']}" if "evaluated_permission" in event else ""
        return f"{kind} {event.get('name')}({json.dumps(event.get('input', {}))}){extra}"
    if kind == "session.usage":
        # The cumulative figures sit under "usage"; list_cost is minor units.
        cost = (event.get("usage") or {}).get("list_cost") or {}
        return f"{kind} list_cost={cost.get('amount', '?')} {cost.get('currency', '')} (minor units)"
    if "stop_reason" in event:
        return f"{kind} stop_reason={(event['stop_reason'] or {}).get('type')}"
    if kind.startswith("user."):
        return f"{kind} (echo of what we sent)"
    return kind


def handle(event: dict, service, session_id: str) -> str | None:
    """React to one event. Returns an outcome label once the run has settled,
    or None to keep reading."""
    print(f"    <- {event.get('id', '?'):<14} {describe(event)}")
    kind = event["type"]

    if kind == "agent.custom_tool_use" and event.get("evaluated_permission") == "deny":
        # The tool's permission policy refused this call. Do not run it: the
        # server already closed it with an error result for the agent.
        print(f"    -> nothing to send for {event['id']}: the policy denied it")

    elif kind == "agent.custom_tool_use" and event.get("evaluated_permission") == "ask":
        # A custom tool whose policy wants approval first. Unattended, so deny
        # it, and do not run it (only an allowed call is run and answered).
        print(f"    -> user.tool_confirmation for {event['id']}: deny (unattended run)")
        service.send(session_id, events=[{
            "type": "user.tool_confirmation", "tool_use_id": event["id"], "result": "deny",
            "deny_message": "No one is available to approve this call."}])

    elif kind == "agent.custom_tool_use":
        # Allowed (the default policy), or the field is absent: on Amazon
        # Bedrock and self-hosted Managed Agents it appears only when one of the
        # agent's custom tools sets a policy. The session is waiting for US. Run
        # our function and answer as soon as the event arrives, pointing at the
        # EVENT id (sevt_...). The Messages API links a result to a toolu_...
        # id instead; mixing the two up is a common porting bug.
        result = run_custom_tool(event.get("name", ""), event.get("input") or {})
        print(f'    -> user.custom_tool_result for {event["id"]}: "{result}"')
        service.send(session_id, events=[{
            "type": "user.custom_tool_result", "custom_tool_use_id": event["id"],
            "content": [{"type": "text", "text": result}]}])

    elif kind in ("agent.tool_use", "agent.mcp_tool_use") and event.get("evaluated_permission") == "ask":
        # A built-in or MCP call paused for approval (always_ask, or auto with
        # no determination). Nobody is watching this run, so the only safe
        # answer is deny. Answering allow to everything turns the gate off.
        print(f"    -> user.tool_confirmation for {event['id']}: deny (unattended run)")
        service.send(session_id, events=[{
            "type": "user.tool_confirmation", "tool_use_id": event["id"], "result": "deny",
            "deny_message": "No one is available to approve shell commands; use lookup_supplier."}])

    elif kind == "session.status_idle":
        # IDLE IS NOT DONE. Always read stop_reason.type:
        reason = (event.get("stop_reason") or {}).get("type")
        if reason == "requires_action":
            return None                       # waiting on our answers: keep reading
        if reason == "end_turn":
            return "finished (end_turn)"      # also what an interrupted turn reports
        if reason == "budget_reached":
            return "PAUSED at its budget - not finished"
        if reason == "retries_exhausted":
            return "FAILED (retries_exhausted) - fetch the session for the error"
        if reason == "refusal":
            # Listed as a stop reason by the installed anthropic SDK (2.20.0):
            # the model's response was refused. Not a success either.
            return "ended with a refusal - read stop_details, not finished"
        # New stop reasons can appear in a beta API: never read one as success.
        return f"idle for an unknown reason ({reason}) - treat as not finished"

    elif kind == "session.status_terminated":
        # Terminated means ended for good: on completion OR on an error.
        return "terminated - fetch the session to tell completion from failure"
    return None


def consume(events, service, session_id: str, seen: set) -> str | None:
    for event in events:
        seen.add(event.get("id"))
        outcome = handle(event, service, session_id)
        if outcome:
            return outcome
    return None                               # the stream ended before the session settled


def start_run(service, session_id: str, text: str, seen: set) -> str | None:
    # STREAM FIRST: open the stream, THEN send. The stream only delivers
    # events that happen after it opens.
    message = {"type": "user.message", "content": [{"type": "text", "text": text}]}
    with service.stream(session_id) as stream:
        print(f'    -> user.message "{text[:70]}"' + (" ..." if len(text) > 70 else ""))
        service.send(session_id, events=[message])
        return consume(stream, service, session_id, seen)


def connect_with_consolidation(service, session_id: str, seen: set, recovered: list):
    """Reconnect safely: open the stream, fetch the history to cover the gap,
    hand over history first, then live events, skipping ids already seen.

    This is a generator: each `yield` hands one event to the caller and waits
    for the next request, so consume() can read it exactly like a stream."""
    with service.stream(session_id) as stream:       # 1. stream first
        for event in service.list(session_id):        # 2. history covers the gap
            if event.get("id") not in seen:
                recovered.append(event["id"])
                yield event
        for event in stream:                          # 3. then live events
            if event.get("id") not in seen:
                yield event


def waiting_on(history: list[dict]) -> list[str]:
    """Request ids in the history that nobody has answered."""
    asked, answered = [], set()
    for e in history:
        if e.get("evaluated_permission") == "deny":
            continue                          # closed by the server; nothing to answer
        if e["type"] == "agent.custom_tool_use" or e.get("evaluated_permission") == "ask":
            asked.append(e["id"])
        elif e["type"] in ("user.custom_tool_result", "user.tool_confirmation"):
            answered.add(e.get("custom_tool_use_id") or e.get("tool_use_id"))
    return [event_id for event_id in asked if event_id not in answered]


# =========================================================================== #
# PART 5 - your OWN loop behind the same event protocol. Each user.message or
# set of tool results triggers one model call through chat(); the reply is
# turned into agent.message / agent.custom_tool_use / session.status_idle.
# =========================================================================== #
CHAT_TOOLS = [{"name": "lookup_supplier",
               "description": "Stock and price of one part at our supplier. Input: the part code.",
               "input_schema": {"type": "object", "properties": {"part": {"type": "string"}},
                                "required": ["part"], "additionalProperties": False}}]


class LocalSessionService(EventLog):
    def __init__(self, offline_script: Script, max_model_calls: int = 4):
        super().__init__()
        self.messages: list[dict] = []       # the Messages API conversation WE store
        self.pending: dict[str, str] = {}    # event id -> the model's toolu_ id
        self.results: list[dict] = []
        self.script, self.calls, self.max_calls = offline_script, 0, max_model_calls
        self.last_model_stop_reason = None

    def send(self, session_id: str, events: list[dict]) -> None:
        for event in events:
            self.echo(event)
            if event["type"] == "user.message":
                self.messages.append({"role": "user", "content": event["content"][0]["text"]})
            elif event["type"] == "user.custom_tool_result":
                toolu_id = self.pending.pop(event["custom_tool_use_id"])
                self.results.append({"type": "tool_result", "tool_use_id": toolu_id,
                                     "content": event["content"][0]["text"]})
        if self.results and not self.pending:          # every tool call answered
            self.messages.append({"role": "user", "content": self.results})
            self.results = []
        if not self.pending:
            self.model_turn()

    def model_turn(self) -> None:
        if self.calls >= self.max_calls:     # the limit YOU must enforce on your own loop
            self.emit({"id": "sevt_local_cap", "type": "session.status_terminated"})
            return
        self.calls += 1
        self.emit({"id": f"sevt_local_r{self.calls}", "type": "session.status_running"})
        reply = chat(self.messages, tools=CHAT_TOOLS, max_tokens=300, offline=self.script,
                     system="You help a bicycle workshop. Use lookup_supplier for stock questions. "
                            "Answer in one or two sentences.")
        self.last_model_stop_reason = reply.stop_reason
        self.messages.append(reply.as_message())
        if reply.text.strip():
            self.emit({"id": f"sevt_local_m{self.calls}", "type": "agent.message",
                       "content": [{"type": "text", "text": reply.text.strip()}]})
        if reply.stop_reason == "tool_use" and reply.tool_uses:
            for n, use in enumerate(reply.tool_uses, 1):
                event_id = f"sevt_local_t{self.calls}{n}"
                self.pending[event_id] = use["id"]
                # Our loop has no policy engine, so it reports the default one.
                self.emit({"id": event_id, "type": "agent.custom_tool_use",
                           "name": use["name"], "input": use.get("input", {}),
                           "evaluated_permission": "allow", "evaluation": {"type": "always_allow"}})
            self.emit({"id": f"sevt_local_i{self.calls}", "type": "session.status_idle",
                       "stop_reason": {"type": "requires_action", "event_ids": list(self.pending)}})
        else:
            self.emit({"id": f"sevt_local_i{self.calls}", "type": "session.status_idle",
                       "stop_reason": {"type": "end_turn"}})


# =========================================================================== #
# PART 6 - the real SDK behind the same three calls (claude back end only).
# =========================================================================== #
class RealStream:
    def __init__(self, sdk_stream):
        self.sdk_stream = sdk_stream

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.sdk_stream.close()

    def __iter__(self):
        for event in self.sdk_stream:
            yield event.to_dict()


class RealSessionService:
    def __init__(self, client):
        self.events = client.beta.sessions.events

    def stream(self, session_id):
        return RealStream(self.events.stream(session_id=session_id))

    def send(self, session_id, events):
        self.events.send(session_id=session_id, events=events)

    def list(self, session_id):
        # order="asc": oldest first, so history replays in the order it happened.
        # Iterating the returned page fetches further pages automatically.
        page = self.events.list(session_id=session_id, order="asc")
        return [event.to_dict() for event in page]


def run_real_managed_session(state_path: Path) -> None:
    """Step 9 on the claude back end, after the learner said yes. The same
    ensure_setup() as step 3, with real create calls, then the same client."""
    try:
        import anthropic
    except ImportError:
        show.note("Step 9 needs the anthropic package: pip install anthropic. Skipped.")
        return
    client = claude_client()

    def create_environment() -> str:
        return client.beta.environments.create(**environment_body("cloud")).id

    def create_agent() -> tuple[str, int]:
        agent = client.beta.agents.create(**agent_body(claude_model()))
        return agent.id, agent.version

    try:
        state, created = ensure_setup(state_path, create_environment, create_agent)
        show.value("created now", ", ".join(created) or "nothing - reused the stored ids")
        session = client.beta.sessions.create(
            **session_body(state["agent_id"], state["agent_version"], state["environment_id"]))
        print(f"  Trace: https://platform.claude.com/workspaces/default/sessions/{session.id}"
              "  (use your workspace id if the key is not in the Default workspace)")
        outcome = start_run(RealSessionService(client), session.id, TASK, set())
        show.value("outcome", outcome or "the stream ended before the session settled")
    except anthropic.APIError as error:
        show.note(f"The API refused: {error}")
    # Nothing is archived or deleted here: archiving is permanent, and a session
    # is your debugging record in the Console. Clean up only when you decide to.


def main() -> None:
    show.title("Lesson 5.6: Your harness or a managed sandbox")

    # ------------------------------------------------------------------ 1 --
    show.step("1. Four ways to run the loop, and what you own on each")
    # Every agent is the same loop: model asks for a tool, something runs it,
    # the result goes back, repeat until done (lesson 5.2). The runtime question
    # is WHO runs that loop, and then WHERE the tools run:
    #
    # * Your own loop on the Messages API (lesson 5.2). You own everything. The
    #   reference reserves this for needs the tool runner cannot meet: a custom
    #   transport, request shapes the SDK cannot build, no beta dependency.
    # * The SDK tool runner (beta). The client SDK runs the same loop in your
    #   process and calls your Python functions. The reference says to default
    #   to it for custom-tool agents on the Messages API.
    # * The Agent SDK (lesson 5.4): "a library that runs the Claude Code
    #   binary" in a process you operate, with Claude Code's built-in tools,
    #   permissions, hooks, sessions and context management. Its session files
    #   are local to the machine that created them (to resume on another host
    #   you attach a session store adapter or move the file yourself).
    # * Claude Managed Agents (beta): Anthropic's orchestration layer runs the
    #   loop; tools run in a container, Anthropic's ("cloud") or yours
    #   ("self_hosted"). Sessions, with compaction and prompt caching built in,
    #   are stored on Anthropic's servers.
    show.table([
        ["your own loop", "your code", "your process", "yours to build", "your storage"],
        ["SDK tool runner", "the SDK, in your process", "your functions", "yours to build", "your storage"],
        ["Agent SDK", "Claude Code, in your process", "your machine", "your machine", "files on that machine"],
        ["managed, cloud", "Anthropic", "Anthropic's container", "provided", "Anthropic's servers"],
        ["managed, self-hosted", "Anthropic", "your container", "yours to run", "Anthropic's servers"],
    ], ["rung", "runs the loop", "tools execute in", "sandbox", "session history"])
    print()
    show.say("""
        Moving between rungs is a rewrite of the definition, not an export: an Agent SDK
        agent is ClaudeAgentOptions in your code, a managed agent is an object created
        through the API. Where session history is kept matters for data rules: the Managed
        Agents docs say session transcripts persist until you delete them. Check the current
        docs on data retention eligibility before putting regulated data in a hosted session.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Pick a runtime from requirements, constraints first")
    # Each card is one feature a team wants. choose_runtime() checks the hard
    # constraints (transport, beta policy, where files may live, who can run a
    # sandbox) before the conveniences. Two classic mistakes it avoids: a
    # hosted sandbox for a three-second lookup, and a hand-built sandbox with
    # resumable storage for a two-hour job that a managed runtime would host.
    cards = json.loads((DATA / "06_runtime_cards.json").read_text(encoding="utf-8"))["cards"]
    for card in cards:
        choice, why = choose_runtime(card)
        print(f"  {card['name']}")
        print(f"      -> {choice}: {why}")
        print(f"         you own: {YOU_OWN[choice]}")
    # These cards are features you build. If the agent is Claude Code itself,
    # working on a repository with nobody watching, the question becomes WHICH
    # MACHINE it runs on. Remote Control is easy to misread here: it moves the
    # screen to your phone or browser, not the work. Lesson 16.4 compares the
    # places and what each one can reach.
    print()
    show.note("Running Claude Code itself unattended? A cloud session keeps going after you close "
              "the laptop. A Remote Control session runs on your own machine: the machine has "
              "to stay on and the claude process has to keep running. Lesson 16.4 chooses between a developer machine, CI and a cloud session.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Managed building blocks: create once, run many")
    # Environment = container template. Two placements of the sandbox:
    show.data(environment_body("cloud"), "client.beta.environments.create(**...)  cloud sandbox")
    show.data(environment_body("self_hosted"), "the same, sandbox on your own machines")
    show.note("self_hosted keeps files and tool execution on your machines, but the loop "
              "runs at Anthropic and every tool input and output still travels there.")
    print()
    show.data(agent_body(claude_model()), "client.beta.agents.create(**...)  ONCE, then store id and version")
    # The SDK adds the managed-agents-2026-04-01 beta header itself on
    # client.beta.agents / environments / sessions calls.
    #
    # Setup versus runtime. Agents and environments are created once and their
    # ids stored (a config file here; a secrets store or `ant apply` in a real
    # team). Calling agents.create() on every run leaves orphan agents behind,
    # adds latency and defeats versioning. The simulated "create" functions
    # below hand out fixed ids so you can see run 2 reuse them. The lesson
    # deletes ITS OWN simulated state file first, so every lesson run shows
    # both cases.
    state_path = OUT / "simulated_managed_state.json"
    state_path.unlink(missing_ok=True)
    for run in (1, 2):
        state, created = ensure_setup(state_path, lambda: "env_sim_0001", lambda: ("agent_sim_0001", 1))
        show.value(f"run {run} created", ", ".join(created) or "nothing - reused the stored ids")
        show.value(f"run {run} session for", f"{state['agent_id']} v{state['agent_version']}")
    show.data(session_body(state["agent_id"], state["agent_version"], state["environment_id"]),
              "client.beta.sessions.create(**...)  EVERY run")
    # The commonest mistake, caught before it is sent:
    wrong = {"agent": "agent_sim_0001", "environment_id": "env_sim_0001",
             "model": claude_model(), "system": "You help a bicycle workshop.", "tools": []}
    for problem in review_session_body(wrong):
        show.note(f"wrong session request: {problem}")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Wrong order: send first, open the stream second")
    # The simulator replays data/06_session_events.jsonl, a session in the
    # documented event shapes (recorded shape, illustrative, not a measurement).
    show.say("Simulated managed session (same on every back end). The client sends, THEN opens the stream:")
    service = FakeSessionService(load_events("06_session_events.jsonl"))
    service.send("sesn_sim_1", events=[{"type": "user.message", "content": [{"type": "text", "text": TASK}]}])
    with service.stream("sesn_sim_1") as stream:
        outcome = consume(stream, service, "sesn_sim_1", set())
    show.value("stream delivered", f"{outcome or 'nothing'}")
    # The session ran the moment the message arrived. Its first events,
    # including two requests addressed to us, happened before the stream
    # existed, so this client never saw them. The session is now idle with
    # requires_action, waiting for answers that will never come. (The
    # reference also describes the milder case where early events arrive late,
    # in one buffered batch. Either way the client cannot react as they
    # happen; the simulator shows the strict case.)
    show.value("session waiting on", ", ".join(waiting_on(service.list("sesn_sim_1"))))
    show.note("Session idle, waiting on you; this client never saw the requests in time "
              "(the simulator drops them; the docs say early events can also arrive late in "
              "one batch). A real stream would now sit open on heartbeats indefinitely.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Right order, and the event loop")
    # Same recording, stream opened first. Read the trace against handle():
    #   agent.custom_tool_use        run our function, send user.custom_tool_result
    #                                (only if evaluated_permission allows it)
    #   agent.tool_use, permission   unattended, so send user.tool_confirmation deny
    #     "ask"
    #   idle, requires_action        keep reading: the session is waiting on us
    #   idle, end_turn               the turn is finished
    # A call the server DENIED under auto (evaluated_permission "deny") needs
    # nothing from us: the agent gets an error result and carries on, and a
    # confirmation sent for it would be rejected. The first idle event lists
    # two ids in stop_reason.event_ids: answer one event per request. Answering
    # only some of them makes the session send another idle event listing the
    # rest (sevt_idle_... below). Several idle events can name the same id, so
    # this client acts on the request events themselves, never on idle lists:
    # each call runs once.
    service = FakeSessionService(load_events("06_session_events.jsonl"))
    outcome = start_run(service, "sesn_sim_2", TASK, set())
    show.value("outcome", outcome)

    # ------------------------------------------------------------------ 6 --
    show.step("6. A dropped connection: reconnect with history")
    # The stream has no replay. If it drops while a request to you is pending,
    # the session waits for an answer and the client waits for an event: a
    # deadlock. The cure is to overlap a new stream with the history list and
    # skip event ids already handled.
    service = FakeSessionService(load_events("06_session_events.jsonl"))
    service.drop_next_stream_after = 5       # simulator only: cut after the 5th event
    seen: set = set()
    outcome = start_run(service, "sesn_sim_3", TASK, seen)
    show.value("first connection ended", outcome or "before the session settled")

    show.say("Naive reconnect: open a new stream only.")
    with service.stream("sesn_sim_3") as stream:
        outcome = consume(stream, service, "sesn_sim_3", seen)
    show.value("delivered", outcome or "nothing")
    show.value("session waiting on", ", ".join(waiting_on(service.list("sesn_sim_3"))))

    show.say("Reconnect with consolidation: stream first, then history, deduplicated by id.")
    # `seen` lives as long as the client. A client that restarts from scratch
    # would rebuild it from the history, answering only requests nobody has
    # answered yet (waiting_on() shows how to find them).
    recovered: list = []
    events = connect_with_consolidation(service, "sesn_sim_3", seen, recovered)
    try:
        outcome = consume(events, service, "sesn_sim_3", seen)
    finally:
        # consume() stops reading as soon as the run settles. Closing the
        # generator runs the end of its `with` block, which closes the stream.
        events.close()
    show.value("recovered from history", ", ".join(recovered))
    show.value("outcome", outcome)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Idle is not done: a session paused at its budget")
    # At the cap the session pauses (it is not terminated): a thread-level
    # idle, then session.usage (its "usage" object holds the list cost so far,
    # rounded to the cent, and active_seconds; the recording leaves out the
    # token counts), then session.status_idle with budget_reached. Key on that
    # last, session-level stop_reason. The cap is checked before each model
    # request and the request that crosses it still completes, so the cost can
    # end slightly above it.
    service = FakeSessionService(load_events("06_session_events_budget.jsonl"))
    outcome = start_run(service, "sesn_sim_4", "Compare prices for every derailleur we stock.", set())
    show.value("outcome", outcome)
    nudge = {"type": "user.message", "content": [{"type": "text", "text": "Please continue."}]}
    try:
        service.send("sesn_sim_4", events=[nudge])
    except SimulatedAPIError as error:
        show.value("sending 'continue'", error)
    # No event resumes a paused session. Change the budget (above the cost
    # already used) or remove it; the accepted update resumes the work:
    show.data({"session_id": "sesn_sim_4",
               "budget": {"type": "limit", "max_list_cost": {"amount": "300", "currency": "USD"}}},
              "client.beta.sessions.update(**...)  raise the cap to 3.00 USD")
    # The thread-level idle in that trace matters more once the agent has
    # subagents: each works in its own thread and one thread's idle says nothing
    # about the others. The request branches of handle() still work: a
    # subagent's request that needs you is cross-posted to this stream, you
    # answer with the event's id as before, and the server routes your answer to
    # the right thread. The end_turn branch needs a change if the agent may start
    # workflow runs (in a run, the server executes a program the agent wrote that
    # drives many agents). Then an end_turn idle counts as done only if it comes
    # after workflow_run.status_ended for every run that was created. Lesson 9.1
    # sets up the subagents and reads their thread events.
    print()
    show.note("session.thread_status_idle is ONE agent stopping; session.status_idle is the whole "
              "session. This run had one agent. With several, they share the one budget, and "
              "lesson 9.1 shows how to tell which of them has reported.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Your own loop behind the same protocol")
    # A managed session cannot run on a local model. So here the SAME client
    # code (start_run / handle) drives LocalSessionService: lesson 5.2's loop
    # with chat() inside, speaking managed events. What it does NOT give you
    # is everything a managed runtime adds: a sandbox, stored history you can
    # reconnect to, a platform-enforced budget. Those would be yours to build.
    show.value("answered by", current_provider())
    service = LocalSessionService(Script([
        tool_call("lookup_supplier", part="RD-R7000"),
        "Yes. The supplier has 3 RD-R7000 derailleurs in stock at 41.50 GBP each.",
    ]))
    outcome = start_run(service, "sesn_local_1", "Is part RD-R7000 in stock at our supplier?", set())
    show.value("outcome", outcome or "the session never settled")
    show.value("model calls", service.calls)
    used_tool = any(e["type"] == "agent.custom_tool_use" for e in service.history)
    if any(e["id"] == "sevt_local_cap" for e in service.history):
        show.note(f"Our own loop stopped at its cap of {service.max_calls} model calls: the "
                  "model kept asking for tools. On a managed runtime the budget plays this role.")
    elif not used_tool:
        show.note("The model answered without calling lookup_supplier this time. Run again, "
                  "or compare with --offline.")
    if service.last_model_stop_reason in ("max_tokens", "refusal"):
        show.note(f"The last reply ended with {service.last_model_stop_reason}; treat the "
                  "answer as incomplete.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. The real thing (claude back end only, asks first)")
    real_state = OUT / "managed_state_real.json"   # never reset: real ids are created ONCE
    if current_provider() != "claude":
        show.say("""
            On --provider claude this step can create a real environment and agent (once,
            ids kept in .lab_output/lesson_5_6/managed_state_real.json), then a session
            capped at 1.00 USD, and drive it with start_run() above. It never archives or
            deletes anything: sessions are your debugging record in the Console.
        """)
    elif show.confirm("Create REAL Managed Agents resources (persistent, billed, budget 1.00 USD)?"):
        run_real_managed_session(real_state)

    show.takeaways([
        "The first runtime question is who runs the loop; the second is who owns the sandbox.",
        "Own the loop when you need control or have constraints a hosted runtime cannot meet; "
        "hand it over when run length, files and resuming dominate.",
        "Managed clients send and read events: open the stream first, answer custom tools and "
        "paused calls, branch on why the session is idle, and reconcile with history after a drop.",
        "Agents are created once and versioned; sessions are created per run, can be pinned to "
        "a version and can carry a hard budget.",
        "Constraints choose the runtime before convenience does.",
    ])

    # TRY THIS
    # --------
    # 1. In data/06_runtime_cards.json set team_can_operate_a_sandbox to false
    #    on the "customer files must stay on our network" card. The choice
    #    becomes "no fit yet": the constraint needs infrastructure first.
    # 2. In step 5, change handle() to answer "allow" to paused calls. Nothing
    #    breaks in the trace - which is the danger: an unattended run would
    #    now run any shell command the server could not judge.
    # 3. In step 6, set drop_next_stream_after to 9 instead of 5 and see which
    #    events come back from history.
    # 4. Delete `if reason == "requires_action": return None` in handle() and
    #    watch step 5 stop reading at the first idle event, before the
    #    purchase order is ever drafted.


if __name__ == "__main__":
    run_lesson(main)
