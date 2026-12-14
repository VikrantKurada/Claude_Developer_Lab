"""
Lesson 14.5: Parallel tools and programmatic tool calling - fewer round trips, less in the window

WHAT YOU WILL LEARN
-------------------
* How to read a tool plan as a dependency graph: which calls can share one
  reply (a wave), why the wait is the longest chain and not the sum, and
  what a concurrency cap and a per-call timeout do to a wave.
* The rule for calls that change something: read-only calls run together,
  mutating calls run one at a time in the order they appear, and a call you
  did not run still gets a tool_result.
* How to answer several tool_use blocks (every result, one user message,
  results first), how to measure whether a model batches its calls, and
  what to change when it does not.
* Programmatic tool calling: the model writes a script that calls your
  tools from a sandbox, so bulk results never enter the context window.
  How many model passes and tokens that saves on a worked example, where
  the break-even lies, and what a script can hide from you.

WHY IT MATTERS
--------------
A tool call is cheap. The model pass around it is not: every pass re-reads
the whole conversation, writes its reply token by token, and makes the user
wait. An agent that asks for one tool per reply pays that price once per
call. An agent that pulls fifty records into its window to compare two
numbers in each pays for every row on every later pass. Both are design
faults of the loop, not of the model, and both show up as a slow product
and a large bill. The fixes also have a price: a write that runs beside
another write can lose data, and a script that filters rows can filter the
wrong ones without anyone seeing them. This lesson puts numbers on each.

HOW TO RUN
----------
    python run.py 14.5                    steps 5 and 6 ask your local model; the rest is computed
    python run.py 14.5 --offline          scripted replies, the same output every run
    python run.py 14.5 --provider claude  steps 5 and 6 make three small Claude calls

WORDS USED
----------
model pass       one request in which the model reads the conversation and writes a reply.
round trip       a model pass plus the tool work it asked for, before the next pass.
wave             the tool calls of ONE reply: none of them needs another's result.
critical path    the longest chain of calls that must wait for each other.
read-only        a call that changes nothing, so running it twice or beside others is safe.
mutating         a call that changes something: a booking, a stock count, a file.
lost update      two writers read the same value, then both write; one change vanishes.
programmatic     tool calling in which the model writes code that calls the tools,
tool calling     instead of asking for each call in a reply of its own.
sandbox          the isolated container that runs the model's code (here: a stand-in).
caller           the field on a tool_use block that says who asked: the model or its code.
"""

import ast
import json
import math
import random
import re
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    LabError, SetupError, chat, claude_request, current_provider, estimate_tokens, pricing,
    run_lesson, show, tool_call,
)

# SOURCES (product facts in this lesson come from these pages, read in December 2026)
# -------
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/async-tools
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools  (section "Forcing tool use")
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/code-execution-tool
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference  (allowed_callers values)
# https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-fable-5-1
#   (section "Batch independent tool calls in agent loops")
# https://code.claude.com/docs/en/agent-sdk/agent-loop  (section "Parallel tool execution")
# https://code.claude.com/docs/en/agent-sdk/custom-tools  (section "Add tool annotations")
# Prices and model ids come from lab/pricing.py, never from this file.

DATA = Path(__file__).resolve().parent / "data"
PLAN = json.loads((DATA / "05_tool_plan.json").read_text(encoding="utf-8"))
WEEK = json.loads((DATA / "05_workshop_week.json").read_text(encoding="utf-8"))
TURN_LOGS = json.loads((DATA / "05_turn_logs.json").read_text(encoding="utf-8"))
SCRIPT = (DATA / "05_stock_check_script.txt").read_text(encoding="utf-8")

# EVERY SECOND AND MOST TOKEN COUNTS BELOW ARE SIMULATED. The durations and
# sizes come from the data files and are made up; only the arithmetic is real.
# The simple latency model (a fixed wait, a little time per prompt token, the
# reply written at a steady rate) is taken apart properly in lesson 14.4.
SIM = PLAN["simulated"]
SIM_MODEL = "claude-opus-5-5"           # the model whose list prices the tables use
BASE_TOKENS = SIM["base_prompt_tokens"]  # system prompt + tool definitions, sent on every pass
CALL_TOKENS = SIM["tool_use_block_tokens"]   # what one tool_use block costs the model to write
ANSWER_TOKENS = SIM["answer_tokens"]
WORKERS = 8                              # most calls the harness runs at once in steps 7 to 9
DESK = PLAN["desk"]

# One sentence, in the SYSTEM prompt, is the first thing to try when a model
# asks for one tool per reply. Its second half matters as much as its first:
# a model told only to "batch" will also batch a call with the call it needs.
BATCH_RULE = ("When you need several lookups that do not depend on each other, request all of them "
              "in the same reply. Put calls in one reply only when none of them needs another's result.")
DESK_SYSTEM = ("You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. Use the "
               "tools for stock, prices and slots; never state a figure a tool did not give you. If a "
               "tool reports an error, say what you could not confirm.")


def tool(name: str, description: str, **properties: str) -> dict:
    """A tool definition in the Messages API shape; every property is a required string."""
    return {"name": name, "description": description, "input_schema": {
        "type": "object", "required": list(properties),
        "properties": {key: {"type": "string", "description": text} for key, text in properties.items()}}}


DESK_TOOLS = [
    tool("get_stock", "How many of one part are on the shelf. Read-only.", sku="Part number, e.g. BP-220."),
    tool("get_price", "The price of one service in GBP. Read-only.",
         service="One of: brake_service, gear_tune, wheel_true, full_service."),
    tool("list_slots", "Free workshop slots on one day. Read-only.", day="Mon, Tue, Wed, Thu or Fri."),
    tool("reserve_part", "Reserve one unit of a part for a job. CHANGES the stock count.",
         sku="Part number.", job_id="The job the part is for, e.g. J-311."),
]
# THE HARNESS, NOT THE MODEL, KNOWS WHICH TOOLS CHANGE THINGS. List the tools
# that are SAFE to run side by side, so that a new tool nobody classified is
# treated as a write. (The Agent SDK has the same default: a custom tool runs
# sequentially unless it is marked readOnlyHint; step 10.)
READ_ONLY = {"get_stock", "get_price", "list_slots"}
# The bulk job of steps 7 to 9. Each description says what the result looks
# like: a script can only parse a result whose format it was told.
WEEK_TOOLS = [
    tool("list_bookings", "Job ids booked in one ISO week. Returns a JSON array of strings.", week="e.g. 2026-W51"),
    tool("get_job", "One job card. Returns a JSON object: job_id, day, service, parts (array of "
         "{sku, qty}), customer, bike, tasks, notes.", job_id="e.g. J-301"),
    tool("get_stock", "One stock record. Returns a JSON object: sku, name, on_hand (integer), "
         "reserved (integer, already promised to other jobs), lead_days, supplier, bin.", sku="e.g. BP-220"),
]


# --------------------------------------------------------------------------- #
# The simulator: time and tokens of a conversation (steps 1 to 3, 7 to 9)
# --------------------------------------------------------------------------- #

def model_seconds(prompt_tokens: float, output_tokens: float) -> float:
    """Simulated duration of one model pass (lesson 14.4 builds this model)."""
    return (SIM["first_token_seconds"] + prompt_tokens / 1000 * SIM["seconds_per_1k_prompt_tokens"]
            + output_tokens / SIM["output_tokens_per_second"])


def wave_seconds(durations: list[float], workers: int | None = None) -> float:
    """How long a wave takes when at most `workers` calls run at once.
    No cap: the slowest call. With a cap: each call, in the order it appears,
    goes to the worker that is free first, and the wave ends with the last one."""
    if not durations:
        return 0.0
    if not workers or workers >= len(durations):
        return max(durations)
    free_at = [0.0] * workers
    for seconds in durations:
        soonest = free_at.index(min(free_at))
        free_at[soonest] += seconds
    return max(free_at)


def waves_of(calls: list[dict]) -> list[list[dict]]:
    """Group calls into waves: wave 1 needs nothing, wave 2 needs only wave 1,
    and so on. This is the best a model in the loop can do, because a call's
    input exists only after the model has READ the results it is built from."""
    done, left, waves = set(), list(calls), []
    while left:
        ready = [call for call in left if set(call["needs"]) <= done]
        if not ready:
            raise LabError("The tool plan has a cycle: some calls wait for each other.")
        waves.append(ready)
        done |= {call["id"] for call in ready}
        left = [call for call in left if call["id"] not in done]
    return waves


def critical_path(calls: list[dict]) -> tuple[float, list[str]]:
    """The longest chain of calls that wait for each other: (seconds, ids).
    Earliest finish of a call = its own time + the latest finish among the
    calls it needs. Nothing can make the plan faster than its longest chain."""
    finish, before = {}, {}
    for wave in waves_of(calls):
        for call in wave:
            last = max(call["needs"], key=lambda need: finish[need], default=None)
            finish[call["id"]] = call["seconds"] + (finish[last] if last else 0.0)
            before[call["id"]] = last
    end = max(finish, key=lambda call_id: finish[call_id])
    chain, step = [], end
    while step:
        chain.insert(0, step)
        step = before[step]
    return finish[end], chain


def passes_for(waves: list[list[dict]], workers: int | None = None) -> list[dict]:
    """One model pass per wave, then one pass that writes the answer."""
    passes = [{"out": CALL_TOKENS * len(wave),
               "into_window": sum(call["result_tokens"] for call in wave),
               "tool_seconds": wave_seconds([call["seconds"] for call in wave], workers)} for wave in waves]
    return passes + [{"out": ANSWER_TOKENS, "into_window": 0, "tool_seconds": 0.0}]


def converse(passes: list[dict], question_tokens: int) -> dict:
    """Add up a whole conversation. THE API IS STATELESS: every pass sends the
    system prompt, the tools, the question and ALL earlier calls and results
    again. So a result that entered the window on pass 2 is paid for on passes
    3, 4, 5, ... as well. `cached` prices the same conversation with the prompt
    cache doing its best (lesson 1.7): the part sent before is read at the
    cache-read price, the new part is written at the 5-minute write price."""
    total = {"passes": len(passes), "input": 0, "output": 0, "seconds": 0.0, "cost": 0.0,
             "cached": 0.0, "window": 0}
    history = previous = 0
    for one in passes:
        prompt = BASE_TOKENS + question_tokens + history
        total["input"] += prompt
        total["output"] += one["out"]
        total["seconds"] += model_seconds(prompt, one["out"]) + one["tool_seconds"]
        total["cost"] += pricing.cost_usd(SIM_MODEL, input_tokens=prompt, output_tokens=one["out"])
        total["cached"] += pricing.cost_usd(SIM_MODEL, cache_read_tokens=previous,
                                            cache_write_tokens=prompt - previous, output_tokens=one["out"])
        previous = total["window"] = prompt
        history += one["out"] + one["into_window"]
    return total


def row(label: str, run: dict) -> list:
    return [label, run["passes"], f"{run['input']:,}", f"{run['window']:,}", f"{run['seconds']:.1f}",
            f"${run['cost']:.4f}", f"${run['cached']:.4f}"]


RUN_HEADERS = ["design", "model passes", "input tokens billed", "last window", "seconds (sim.)",
               "cost", "cost, cached"]


# --------------------------------------------------------------------------- #
# Running the calls of ONE reply (steps 4 and 5)
# --------------------------------------------------------------------------- #

def desk_tool(name: str, tool_input: dict) -> tuple[float, str]:
    """The Python behind the desk tools: (simulated seconds, result text).
    The data is a dictionary, so nothing really waits; the seconds come from
    the data file. A lookup listed under "hangs" never answers in time."""
    argument = {"get_stock": "sku", "get_price": "service", "list_slots": "day", "reserve_part": "sku"}
    if name not in argument:
        raise LookupError(f"unknown tool {name!r}; available: {', '.join(argument)}")
    seconds, key = DESK["tool_seconds"][name], str(tool_input.get(argument[name], ""))
    if key in DESK["hangs"].get(name, []):
        return 30.0, ""
    if name == "get_stock":
        if key not in DESK["stock"]:
            raise KeyError(f"no part with sku {key!r}")
        return seconds, json.dumps({"sku": key, "on_hand": DESK["stock"][key]})
    if name == "get_price":
        return seconds, json.dumps({"service": key, "price_gbp": DESK["prices_gbp"][key]})
    if name == "list_slots":
        return seconds, json.dumps({"day": key, "free": DESK["slots"][key]})
    if DESK["stock"].get(key, 0) < 1:
        raise ValueError(f"cannot reserve {key}: none left on the shelf")
    return seconds, json.dumps({"reserved": key, "job_id": tool_input.get("job_id")})


def run_reply(tool_uses: list[dict], *, timeout: float = 3.0, workers: int = 4) -> tuple[dict, float, list]:
    """Execute EVERY tool_use block of one reply; return (the one user message
    that answers them, simulated seconds, a timeline for printing).

    The policy, in three lines:
      1. read-only calls start together (at most `workers` at once);
      2. mutating calls run afterwards, one at a time, in the order they appear;
      3. after a failed write, the writes behind it are NOT run - but each still
         gets a tool_result with is_error, so no tool_use is left unanswered.
    In production line 1 is a thread pool or asyncio.gather around real I/O."""
    outcome, timeline, read_times, elapsed, failed = {}, [], [], 0.0, None
    reads = [call for call in tool_uses if call["name"] in READ_ONLY]
    writes = [call for call in tool_uses if call["name"] not in READ_ONLY]
    for call in reads + writes:
        mutating = call["name"] not in READ_ONLY
        if mutating and failed:
            seconds, text, error = 0.0, f"Not executed: the earlier {failed} call failed.", True
        else:
            try:
                seconds, text = desk_tool(call["name"], call.get("input") or {})
                error = False
                if seconds > timeout:
                    # A TIMEOUT PER CALL keeps one slow system from holding the whole
                    # wave. The model is told what is unknown instead of waiting.
                    seconds, text, error = timeout, (f"Timed out after {timeout:.0f} s. The value is "
                                                     "unknown; say so and do not guess it."), True
            except Exception as problem:      # noqa: BLE001 - any tool failure becomes a result
                seconds, text, error = 0.1, f"{type(problem).__name__}: {problem}", True
            if mutating and error:
                failed = call["name"]
        if mutating:
            elapsed += seconds                # writes queue up behind the reads
        else:
            read_times.append(seconds)
        outcome[call["id"]] = (text, error)
        timeline.append([call["name"], json.dumps(call.get("input") or {}), "write, in order" if mutating
                         else "read, together", f"{seconds:.1f}", "ERROR" if error else "ok"])
    elapsed += wave_seconds(read_times, workers)
    # ONE user message, one tool_result per tool_use, in the order the calls
    # were made, matched by id. Nothing else goes in front of them.
    content = []
    for call in tool_uses:
        text, error = outcome[call["id"]]
        block = {"type": "tool_result", "tool_use_id": call["id"], "content": text}
        if error:
            block["is_error"] = True
        content.append(block)
    return {"role": "user", "content": content}, elapsed, timeline


def shape_problems(assistant_content: list[dict], following: list[dict]) -> list[str]:
    """Check the messages that FOLLOW an assistant turn with tool calls."""
    asked = [block["id"] for block in assistant_content if block.get("type") == "tool_use"]
    first = following[0]["content"] if following and isinstance(following[0].get("content"), list) else []
    answered = {block.get("tool_use_id") for block in first if block.get("type") == "tool_result"}
    later = any(block.get("type") == "tool_result" for message in following[1:]
                for block in (message["content"] if isinstance(message.get("content"), list) else []))
    problems, seen_text = [], False
    missing = [call_id for call_id in asked if call_id not in answered]
    if missing and later:
        problems.append("results are spread over several user messages")
    elif missing:
        problems.append(f"{len(missing)} tool_use block(s) have no tool_result")
    for block in first:
        seen_text = seen_text or block.get("type") == "text"
        if block.get("type") == "tool_result" and seen_text:
            problems.append("text comes before a tool_result")
            break
    return problems


def ask(messages: list[dict], **options):
    """chat(), but a model that fails mid-lesson gives None instead of a crash.
    (A back end that is not set up at all still stops the lesson with advice.)"""
    try:
        return chat(messages, tools=DESK_TOOLS, max_tokens=500, temperature=0, **options)
    except SetupError:
        raise
    except LabError as problem:
        show.note(f"The model call failed ({str(problem)[:120]}).")
        return None


# --------------------------------------------------------------------------- #
# Reading a log of tool turns (step 6)
# --------------------------------------------------------------------------- #

def link_calls(task: list[list[dict]]) -> list[dict]:
    """Rebuild the dependency graph of one logged task. A call NEEDS an earlier
    call when one of its input values first appeared in that call's result
    (an id, mostly). A heuristic: it misses a dependency that runs through the
    model's judgement, so read the saving it finds as an upper bound."""
    calls = []
    for turn in task:
        for logged in turn:
            values = {str(value) for value in logged["input"].values()}
            needs = [earlier["id"] for earlier in calls if values & set(earlier["gives"])]
            calls.append({"id": f"k{len(calls)}", "needs": needs, "gives": logged["gives"]})
    return calls


# --------------------------------------------------------------------------- #
# The bulk job, and a stand-in for the sandbox (steps 7 to 9)
# --------------------------------------------------------------------------- #

def serve(name: str, arguments: dict) -> tuple[str, float]:
    """YOUR side of a tool call for the week's stock check: (result text, simulated
    seconds). The same function answers a direct call and a call made by a script."""
    key = next(iter(arguments.values()), "")
    seconds = WEEK["slow_calls"].get(key, WEEK["tool_seconds"][name])
    if name == "list_bookings":
        return json.dumps(sorted(WEEK["jobs"])), seconds
    record = WEEK["jobs" if name == "get_job" else "stock"].get(key)
    return (json.dumps(record) if record else f"Error: nothing found for {key!r}"), seconds


def week_calls() -> list[dict]:
    """The stock check as a tool plan: one list call, one job card per booking,
    one stock record per part number that any job needs."""
    job_ids = sorted(WEEK["jobs"])
    skus = sorted({part["sku"] for job in WEEK["jobs"].values() for part in job["parts"]})
    calls = [{"id": "list", "tool": "list_bookings", "input": {"week": WEEK["week"]}, "needs": []}]
    calls += [{"id": job_id, "tool": "get_job", "input": {"job_id": job_id}, "needs": ["list"]} for job_id in job_ids]
    calls += [{"id": sku, "tool": "get_stock", "input": {"sku": sku}, "needs": job_ids} for sku in skus]
    for call in calls:
        text, call["seconds"] = serve(call["tool"], call["input"])
        call["result_tokens"] = estimate_tokens(text)
    return calls


def true_shortages() -> dict:
    """The right answer, computed directly: {sku: [job ids that need it]} for every
    part where this week's jobs need more than is free (on_hand minus reserved)."""
    need: dict = {}
    for job_id in sorted(WEEK["jobs"]):
        for part in WEEK["jobs"][job_id]["parts"]:
            need.setdefault(part["sku"], []).append((job_id, part["qty"]))
    return {sku: [job_id for job_id, _ in users] for sku, users in sorted(need.items())
            if sum(qty for _, qty in users) > WEEK["stock"][sku]["on_hand"] - WEEK["stock"][sku]["reserved"]}


def run_script(source: str) -> dict:
    """Run a tool-calling script the way the code execution container would,
    and count what crosses each boundary.

    THIS IS A STAND-IN, NOT A SANDBOX. It runs a script from this lesson's own
    data folder with a short list of builtins so the counting is easy to read.
    A short list of builtins does not contain hostile code. Text that a model
    has just written belongs in a real sandbox: Anthropic's container, or one
    you operate. This lesson never executes a model's reply.

    What it imitates, from the documentation: each tool is an async function
    that takes ONE dict and returns a STRING (the text of your tool_result);
    the script awaits at top level and may use asyncio.gather. Time is a
    virtual clock: an awaited call adds its simulated seconds, and gather
    takes as long as a wave of its branches (the same cap as design B).
    `awaits` counts how often the running script stops for results: once per
    call awaited on its own (so once per turn of a loop), once per gather."""
    clock = types.SimpleNamespace(now=0.0, awaits=0, in_gather=False)
    served, printed = [], []

    def expose(name: str):
        async def call(arguments: dict) -> str:
            text, seconds = serve(name, arguments)       # your code still runs every call
            served.append({"tool": name, "input": arguments, "text": text, "tokens": estimate_tokens(text)})
            clock.now += seconds
            clock.awaits += not clock.in_gather
            return text
        return call

    async def gather(*branches):
        start, ends, results = clock.now, [], []
        clock.awaits += not clock.in_gather
        outer, clock.in_gather = clock.in_gather, True
        for branch in branches:
            clock.now = start
            results.append(await branch)
            ends.append(clock.now)
        clock.in_gather = outer
        clock.now = start + wave_seconds([end - start for end in ends], WORKERS)
        return results

    modules = {"json": json, "asyncio": types.SimpleNamespace(gather=gather)}

    def importer(name, *_args, **_kwargs):
        if name not in modules:
            raise ImportError(f"module {name!r} is not available in this stand-in")
        return modules[name]

    builtins = {name: __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
                for name in ("len", "sum", "sorted", "min", "max", "set", "dict", "list", "tuple", "str",
                             "int", "float", "range", "enumerate", "zip", "any", "all", "round", "abs")}
    builtins.update({"__import__": importer, "print": lambda *parts: printed.append(" ".join(map(str, parts)))})
    namespace = {"__builtins__": builtins, **{entry["name"]: expose(entry["name"]) for entry in WEEK_TOOLS}}
    error = ""
    try:
        # Top-level `await` needs this compile flag; the result of eval() is then
        # a coroutine. Our tool functions never really wait, so one send() runs
        # the whole script to its end.
        pending = eval(compile(source, "<script>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), namespace)
        if hasattr(pending, "send"):               # a coroutine: the script used await
            try:
                pending.send(None)
                pending.close()
                error = "the script waited for something that is not a tool"
            except StopIteration:
                pass
    except Exception as problem:              # noqa: BLE001 - a bad script must not stop the lesson
        error = f"{type(problem).__name__}: {problem}"   # the real tool reports this in stderr
    stdout = "\n".join(printed)
    flagged = re.findall(r"^([A-Z]{2}-\d+):", stdout, flags=re.MULTILINE)
    return {"stdout": stdout, "stderr": error, "served": served, "seconds": clock.now,
            "awaits": clock.awaits, "flagged": flagged,
            "result_tokens": sum(entry["tokens"] for entry in served)}


def script_passes(run: dict, script_tokens: int) -> list[dict]:
    """A programmatic run as model passes: one writes the script, one reads its
    printed output and answers. The tool results are NOT in `into_window`."""
    waiting = SIM["container_start_seconds"] + run["seconds"] + SIM["relay_seconds"] * run["awaits"]
    return [{"out": script_tokens, "into_window": estimate_tokens(run["stdout"]), "tool_seconds": waiting},
            {"out": ANSWER_TOKENS, "into_window": 0, "tool_seconds": 0.0}]


def fan_out(calls: int, result_tokens: int, keep: float, script_tokens: int) -> tuple[dict, dict]:
    """One wave of `calls` look-alike lookups, priced both ways. `keep` is the
    share of each result the model really needs to see."""
    wave = [{"result_tokens": result_tokens, "seconds": 0.6}] * calls
    direct = converse(passes_for([wave]), 60)
    script = converse([{"out": script_tokens, "into_window": round(calls * result_tokens * keep),
                        "tool_seconds": SIM["container_start_seconds"] + 0.6 + SIM["relay_seconds"]},
                       {"out": ANSWER_TOKENS, "into_window": 0, "tool_seconds": 0.0}], 60)
    return direct, script


def choose(card: dict, break_even_calls: float) -> tuple[str, str]:
    """Direct calls or a script? The ORDER of the questions is the lesson:
    first what rules a script out, then whether there is anything to gain."""
    if card["blocked"]:
        return "DIRECT", card["blocked"]
    if card["model_judges_each_result"]:
        # A script cannot skip a pass in which the model must think.
        return "DIRECT, one wave per decision", "each result decides the next call"
    if card["person_between_calls"]:
        return "DIRECT", "a person must see or approve something between the calls"
    if card["calls"] > break_even_calls and card["keep"] < 0.5:
        return "SCRIPT", f"{card['calls']} calls, and the model needs {card['keep']:.0%} of what they return"
    return "DIRECT, in one reply", "few calls, or the model needs most of each result"


# work, calls, share of each result the model needs, model judges each result,
# a person acts between calls, and what (if anything) rules a script out.
CARDS = [dict(zip(("work", "calls", "keep", "model_judges_each_result", "person_between_calls", "blocked"), card))
         for card in (
    ("Stock check across the week's jobs (steps 7, 8)", 56, 0.03, False, False, ""),
    ("Three lookups for one customer (step 5)", 3, 1.0, False, False, ""),
    ("Diagnose a fault: each test picks the next test", 6, 1.0, True, False, ""),
    ("Refund 30 customers, each approved by staff", 30, 0.1, False, True, ""),
    ("Read 40 supplier price lists, keep the cheapest", 40, 0.05, False, False, ""),
    ("40 lookups through tools from an MCP connector", 40, 0.05, False, False,
     "MCP connector tools cannot be called from code"),
    ("40 calls to a tool defined with strict: true", 40, 0.05, False, False,
     "strict tools are not supported with programmatic calling"),
)]


def main() -> None:
    show.title("Lesson 14.5: Parallel tools and programmatic tool calling")
    calls = PLAN["calls"]
    question_tokens = estimate_tokens(PLAN["request"])
    price = pricing.MODELS[SIM_MODEL]

    show.step("1. One request, nine tool calls, one call per reply")
    show.note("Durations and sizes in steps 1 to 4 are SIMULATED (data/05_tool_plan.json), and so is "
              f"every 'seconds' figure in this lesson. Costs are list prices of {SIM_MODEL} "
              f"({pricing.PRICE_SNAPSHOT}).")
    show.say("The service desk receives: " + PLAN["request"])
    show.table([[call["id"], call["tool"], ", ".join(call["needs"]) or "-", f"{call['seconds']:.1f}",
                 "yes" if call["mutates"] else "no", call["result_tokens"]] for call in calls],
               ["call", "tool", "needs", "seconds", "changes data", "result tokens"])
    # THE NAIVE LOOP: the model asks for one tool, the harness runs it, the model
    # reads the result and asks for the next. Nothing is wrong with any single
    # step. The cost is in the count: nine calls make ten model passes, and each
    # pass re-reads everything before it.
    in_order = [call for wave in waves_of(calls) for call in wave]
    naive = converse(passes_for([[call] for call in in_order]), question_tokens)
    tool_sum = sum(call["seconds"] for call in calls)
    print()
    show.value("model passes", f"{naive['passes']} (one per call, plus the answer)")
    show.value("the customer waits", f"{naive['seconds']:.1f} s, of which the tools are only {tool_sum:.1f} s")
    show.value("input tokens billed", f"{naive['input']:,}, for a conversation whose last window is {naive['window']:,}")
    show.say(f"""
        The tools are {tool_sum / naive['seconds']:.0%} of the wait. The rest is the model
        starting up ten times and re-reading a growing history ten times. Making a tool
        faster would hardly show. Making fewer passes would.
    """)

    show.step("2. The plan as a graph: waves and the critical path")
    # The "needs" column is a dependency graph. Calls that need nothing can all
    # be asked for in the first reply. Calls that need only those can share the
    # second reply. Each such group is a WAVE.
    waves = waves_of(calls)
    for number, wave in enumerate(waves, 1):
        slowest = max(wave, key=lambda call: call["seconds"])
        print(f"    wave {number}: {', '.join(call['id'] for call in wave):<15} "
              f"ends after {slowest['seconds']:.1f} s (its slowest call, {slowest['id']} {slowest['tool']})")
    path_seconds, chain = critical_path(calls)
    wave_total = sum(wave_seconds([call["seconds"] for call in wave]) for wave in waves)
    print()
    show.table([["one after another", f"{tool_sum:.1f}", "the sum of all nine calls"],
                ["wave by wave", f"{wave_total:.1f}", "the slowest call of each wave, added up"],
                ["critical path", f"{path_seconds:.1f}", " -> ".join(chain) + ", the longest chain"]],
               ["tool time", "seconds", "what it is"])
    # Wave by wave is a little slower than the critical path: wave 1 waits for
    # c4 (0.7 s) although c2 needs only c1 (0.4 s). A model in the loop cannot
    # avoid that: it sees results only when the whole wave is sent back. Code
    # that drives the calls itself (step 8) is not bound to waves: it can start
    # c2 the moment c1 returns.
    batched = converse(passes_for(waves), question_tokens)
    print()
    show.table([row("one call per reply", naive), row("one wave per reply", batched)], RUN_HEADERS)
    show.say(f"""
        Same nine calls, same results, same final window. {naive['passes'] - batched['passes']} model
        passes are gone, and with them about {naive['seconds'] - batched['seconds']:.0f} s and
        {1 - batched['input'] / naive['input']:.0%} of the billed input. With a cached prefix the
        saving in dollars is smaller ({1 - batched['cached'] / naive['cached']:.0%} here), because re-read
        tokens are then cheap; the saving in seconds is not. As long as the model asks for
        every call itself, the number of passes cannot go below the depth of the graph plus
        one: {len(waves)} waves, {batched['passes']} passes. Step 8 shows the way around that.
    """)

    show.step("3. A cap and a timeout: a wave waits for its slowest call")
    # WHY CAP AT ALL. Twenty calls started together are twenty connections to
    # systems that have their own limits: a stock system that allows two
    # requests at once answers the other eighteen with errors. The cap belongs
    # to the slowest system behind the tools, and it costs less than it seems.
    show.table([[label, f"{sum(wave_seconds([call['seconds'] for call in wave], cap) for wave in waves):.1f}"]
                for label, cap in (("1 (no parallelism)", 1), ("2", 2), ("3", 3), ("no cap", None))],
               ["calls running at once", "tool seconds, all four waves"])
    # A WAVE IS AS SLOW AS ITS SLOWEST CALL, because all results travel back in
    # one message. So one hanging system holds every other result hostage.
    # (For a custom tool that takes MINUTES the Messages API has async tools:
    # answer the call at once with a tool_result whose status is "running", and
    # send the output in a later message. For seconds, a timeout is simpler.)
    hang = PLAN["hang"]
    hung = [dict(call, seconds=hang["seconds"]) if call["id"] == hang["call"] else call for call in calls]
    stuck = sum(wave_seconds([call["seconds"] for call in wave]) for wave in waves_of(hung))
    # With a timeout, the hung call is answered with an error after 3 s, and the
    # call that needed its value (c9) is never asked for.
    orphans = [call["id"] for call in calls if hang["call"] in call["needs"]]
    cut = [dict(call, seconds=min(call["seconds"], hang["timeout_seconds"])) for call in hung
           if call["id"] not in orphans]
    bounded = sum(wave_seconds([call["seconds"] for call in wave]) for wave in waves_of(cut))
    print()
    show.value(f"{hang['call']} hangs, no timeout", f"{stuck:.1f} s of tool time: wave 3 waits for it")
    show.value(f"with a {hang['timeout_seconds']:.0f} s timeout", f"{bounded:.1f} s; {', '.join(orphans)} is not run, "
               "and the model can say the pads are unconfirmed")
    show.block({"type": "tool_result", "tool_use_id": "toolu_c7", "is_error": True,
                "content": "Timed out after 3 s. The value is unknown; say so and do not guess it."})
    show.note("A timed-out call is still ANSWERED. A tool_use block without a tool_result is a "
              "broken history; an error result is a fact the model can work with (lesson 4.2).")

    show.step("4. A mutating call in a parallel wave")
    # Two customers, two jobs, ONE pair of pads left. The model, asked to
    # reserve parts for both jobs, puts two reserve_part calls in one reply.
    # A reservation is read-then-write: read the count, check it, write count-1.

    def reserve(shelf: dict, job: str):
        seen = shelf["on_hand"]
        yield f"{job} reads on_hand={seen}"
        if seen < 1:
            yield f"{job} is refused: none left"
            return
        shelf["on_hand"] = seen - 1
        shelf["promised"].append(job)
        yield f"{job} writes on_hand={seen - 1}, confirmed"

    for label, together in (("started together", True), ("one at a time, in order", False)):
        shelf = {"on_hand": 1, "promised": []}
        first, second = reserve(shelf, "J-311"), reserve(shelf, "J-312")
        steps = [step for pair in zip(first, second) for step in pair] if together else list(first) + list(second)
        print(f"  {label}:")
        print("    " + "; ".join(steps))
        show.value("outcome", f"{len(shelf['promised'])} job(s) promised the 1 pair; the record says on_hand={shelf['on_hand']}")
    print()
    show.say("""
        Started together, both calls read 1, both write 0, both confirm. That is a lost
        update: two customers are promised one pair of pads, and the stock record
        looks perfectly normal (0, not -1), so nothing will flag it. The proper cure is
        inside the tool (a transaction, or a conditional write). But the harness must
        not depend on every tool behind it being written that well.
    """)
    # WHAT THE SAFE POLICY COSTS. 200 simulated replies, each with 1 to 5 reads
    # and 0 to 3 writes on a handful of records, timed under four policies.
    rng = random.Random(145)
    records = ["stock BP-220", "stock CH-11", "stock TU-700", "bookings Thu", "bookings Fri"]
    replies = [([rng.uniform(0.2, 1.5) for _ in range(rng.randint(1, 5))],
                [(rng.choice(records), rng.uniform(0.3, 0.9)) for _ in range(rng.randint(0, 3))])
               for _ in range(200)]

    def per_record(writes: list) -> float:
        queues: dict = {}
        for record, seconds in writes:
            queues[record] = queues.get(record, 0.0) + seconds
        return max(queues.values(), default=0.0)

    exposed = sum(len({record for record, _ in writes}) < len(writes) for _, writes in replies)
    policies = [
        ("everything one after another", lambda reads, writes: sum(reads) + sum(s for _, s in writes), 0),
        ("everything together", lambda reads, writes: max(reads + [s for _, s in writes]), exposed),
        ("reads together, then writes in order", lambda reads, writes: max(reads) + sum(s for _, s in writes), 0),
        ("reads together, writes queued per record", lambda reads, writes: max(reads) + per_record(writes), 0),
    ]
    averages = [sum(timing(*reply) for reply in replies) / len(replies) for _, timing, _ in policies]
    show.table([[name, f"{average:.2f}", risky] for (name, _, risky), average in zip(policies, averages)],
               ["policy for the calls of one reply", "avg seconds (sim.)", "replies with 2 writes to 1 record at once"])
    show.say(f"""
        "Everything together" is the fastest row and the only one that can lose data:
        {exposed} of 200 replies put two writes to the same record side by side. Running
        the reads together and the writes in order costs {averages[2] - averages[1]:.1f} s per reply on average
        and removes the risk WITHIN one reply. Two conversations running at the same
        time can still collide, so the transaction inside the tool is needed as well.
        Order of appearance matters too: "cancel the old booking, create the new one"
        only works in that order. The fourth row is for when writes are slow: it needs
        a record key per call, which is more to get wrong.
    """)

    show.step("5. Live: several tool_use blocks in one reply, all results in one message")
    recorded = [tool_call("get_stock", sku="BP-220"), tool_call("get_stock", sku="CH-11"),
                tool_call("get_price", service="brake_service"), tool_call("list_slots", day="Thu")]
    history = [{"role": "user", "content": DESK["question"]}]
    system = DESK_SYSTEM + " " + BATCH_RULE
    reply = ask(history, system=system, offline=recorded)
    if reply is None or not reply.tool_uses:
        # Whether and how a model batches is its own decision. So that the rest
        # of the step has calls to run, fall back to a recorded reply.
        show.note("This reply holds no tool call. Continuing with a RECORDED reply (illustrative).")
        reply = chat(history, tools=DESK_TOOLS, offline=recorded, provider="offline")
    show.reply(reply)
    batched_calls = len(reply.tool_uses)
    history.append(reply.as_message())       # the WHOLE content: every tool_use block goes back
    # stop_reason is "tool_use" and the reply may hold several blocks. How they
    # run is the harness's decision; the API prescribes no order. This harness
    # applies the policy of step 4 and the timeout of step 3. In the data file
    # the stock system never answers for CH-11.
    results, seconds, timeline = run_reply(reply.tool_uses)
    print()
    show.table(timeline, ["tool", "input", "how it ran", "seconds (sim.)", "result"])
    show.value("the wave took", f"{seconds:.1f} s (simulated); one after another: "
               f"{sum(float(line[3]) for line in timeline):.1f} s; without the timeout: 30 s or more")
    print("  The ONE user message that answers the reply:")
    for block in results["content"]:
        show.block(block)
    # THREE WAYS TO GET THE ANSWER WRONG, checked in code before anything is sent.
    blocks = results["content"]
    shapes = [("all in one message", [results]),
              ("text before results", [{"role": "user", "content": [{"type": "text", "text": "Results:"}] + blocks}]),
              ("last result left out", [{"role": "user", "content": blocks[:-1]}])]
    if batched_calls > 1:
        shapes.insert(1, ("one message per result", [{"role": "user", "content": [block]} for block in blocks]))
    print()
    for label, following in shapes:
        show.value(label, "; ".join(shape_problems(reply.content, following)) or "ok")
    # "One message per result" is the quiet one. The documentation names it as
    # the most common reason a model stops asking for calls in parallel: a
    # history in which results arrive one message at a time shows the model
    # that single calls are how this conversation works.
    history.append(results)
    final = ask(history, system=system, offline=DESK["recorded_answer"])
    if final is not None and final.tool_uses:
        show.note("The model asked for more tools instead of answering. A full loop would run them "
                  "and go round again (lesson 5.2); this step stops here.")
    elif final is None or not final.text.strip():
        show.note("No usable final answer this time. Compare with --offline.")
    else:
        show.reply(final, label="final answer")

    show.step("6. When the model does not parallelise")
    # First, a single sample: the same question without the batching sentence.
    single = ask([{"role": "user", "content": DESK["question"]}], system=DESK_SYSTEM, offline=[recorded[0]])
    show.table([["without the batching sentence", len(single.tool_uses) if single else "no reply"],
                ["with it (step 5)", batched_calls]], ["system prompt", "tool calls in the first reply"])
    show.note("Offline both replies are scripted, to show the two shapes." if current_provider() == "offline"
              else "One sample each: a model may batch without being asked, or not batch when asked.")
    # One sample proves nothing, so measure it over a log. Each version below
    # is ten desk tasks. The DEPTH of a task's dependency graph is the number
    # of tool turns it needs; every turn beyond that is an avoidable model pass.
    # (Do not use "share of turns with several calls" as the measure: a chain
    # of dependent calls is rightly one call per turn.)
    print()
    pass_seconds = model_seconds(BASE_TOKENS + 600, CALL_TOKENS)
    log_rows = []
    for version in TURN_LOGS["versions"]:
        show.value(version["name"], version["harness"])
        turns = [turn for task in version["tasks"] for turn in task]
        needed = sum(len(waves_of(link_calls(task))) for task in version["tasks"])
        log_rows.append([version["name"], len(turns), needed, len(turns) - needed,
                         f"{sum(len(turn) for turn in turns) / len(turns):.2f}",
                         f"{(len(turns) - needed) * pass_seconds / len(version['tasks']):.1f}"])
    show.table(log_rows, ["log", "tool turns", "turns needed (depth)", "avoidable passes", "calls per turn",
                          "seconds lost per task (sim.)"])
    show.note("RECORDED EXAMPLE (illustrative, not a measurement): the logs are made up to show how "
              "the measure is computed. What each change does to YOUR model is for your own log to say.")
    show.table([
        ["results go back one message each", "shape check of step 5", "all results in ONE user message"],
        ["nothing asks for batching", "calls per turn, fixed task set", "a sentence like BATCH_RULE"],
        ["next calls only implied (long loops)", "avoidable passes by turn number", "a short reminder after each round of results"],
        ["parallel calls were switched off", "tool_choice in the request log", "drop disable_parallel_tool_use"],
        ["dependent calls batched, then fail", "is_error results in batched turns", "the second half of BATCH_RULE"],
    ], ["cause", "how to see it", "fix"])
    # Row 3 is documented for one model, Claude Fable 5.1, in long agent loops:
    # calls are batched when the request names them, less so when they are only
    # implied. The fix there is one sentence (list what you need next, then
    # request every independent item in this reply) sent again after EVERY round
    # of results: as a turn-scoped system message (clear_at: "next_user_message",
    # beta header mid-conversation-system-clear-at-2026-08-21) or, without the
    # beta, as a text block after the tool_result blocks.

    show.step("7. The bulk job: every result enters the window")
    show.say("Monday morning, the back office asks: " + WEEK["question"])
    bulk = week_calls()
    bulk_waves = waves_of(bulk)
    result_tokens = sum(call["result_tokens"] for call in bulk)
    week_tokens = estimate_tokens(WEEK["question"])
    truth = true_shortages()
    one_each = converse(passes_for([[call] for wave in bulk_waves for call in wave]), week_tokens)
    in_waves = converse(passes_for(bulk_waves, WORKERS), week_tokens)
    show.value("the plan", f"{len(bulk)} calls in {len(bulk_waves)} waves: "
               + ", then ".join(f"{len(wave)} x {wave[0]['tool']}" for wave in bulk_waves))
    show.value("tool results", f"{result_tokens:,} tokens of JSON (estimated from the records in the data file)")
    show.value("what the answer needs", f"{len(truth)} part numbers and the jobs that need them: a few lines")
    print()
    show.table([row("A  one call per reply", one_each), row("B  one wave per reply", in_waves)], RUN_HEADERS)
    # The job cards grow with the bookings. The stock records hardly do: there are
    # only so many part numbers, so they are counted once and not scaled.
    stock_tokens = sum(call["result_tokens"] for call in bulk if call["tool"] == "get_stock")
    at_600 = (result_tokens - stock_tokens) * 600 // len(WEEK["jobs"]) + stock_tokens
    show.say(f"""
        Waves repair the pass count ({one_each['passes']} to {in_waves['passes']}) and most of the bill.
        They do not repair the window: every job card and stock record still enters it,
        {result_tokens:,} tokens, to answer a question that is a sum and a comparison. Most
        of design B's wait is the model WRITING {len(bulk)} tool_use blocks, token by token.
        At 600 bookings the same plan would put about {at_600:,} tokens of rows in front
        of the model, which then has to do the arithmetic by reading.
    """)

    show.step("8. Programmatic tool calling: the model writes the loop")
    # THE IDEA. Instead of asking for 56 calls and reading 56 results, the model
    # writes ONE piece of code that makes the calls, does the arithmetic, and
    # prints only what it needs. The code runs in a sandbox. Each tool call the
    # code makes still comes to YOUR application to be executed, exactly as a
    # direct call does; the result goes back to the running code, not into the
    # model's context. Only what the code prints enters the window.
    show.note("RECORDED EXAMPLE: data/05_stock_check_script.txt is the kind of script a model writes "
              "for this task. The stand-in below really runs it against the week's data.")
    for line in SCRIPT.strip().splitlines():
        print("    | " + line)
    run = run_script(SCRIPT)
    script_tokens = estimate_tokens(SCRIPT)
    scripted = converse(script_passes(run, script_tokens), week_tokens)
    counts = {name: sum(entry["tool"] == name for entry in run["served"]) for name in WEEK["tool_seconds"]}
    print()
    show.value("calls your code served", f"{len(run['served'])} ({', '.join(f'{count} x {name}' for name, count in counts.items())})")
    show.value("stayed in the sandbox", f"{run['result_tokens']:,} tokens of results the model never reads")
    show.value("entered the window", f"{estimate_tokens(run['stdout'])} tokens of printed output:")
    for line in (run["stdout"] or run["stderr"]).splitlines():
        print("      " + line)
    show.value("checked against truth", "the same parts as the direct computation" if sorted(run["flagged"]) == sorted(truth)
               else f"DIFFERENT: script {sorted(run['flagged'])}, truth {sorted(truth)}")
    print()
    show.table([row("A  one call per reply", one_each), row("B  one wave per reply", in_waves),
                row("C  one script", scripted)], RUN_HEADERS)
    show.say(f"""
        Design C makes the same {len(run['served'])} tool calls and {scripted['passes']} model passes: one
        to write {script_tokens} tokens of code, one to read {estimate_tokens(run['stdout'])} tokens of output.
        Its window ends at {scripted['window']:,} tokens against {in_waves['window']:,}. Most of the
        time saved is output the model no longer writes: {len(bulk)} tool_use blocks became one
        short script. The simulated wait includes an assumed {SIM['container_start_seconds']} s to start the
        container and {SIM['relay_seconds']} s per await for results to travel. Those two are guesses.
        The token counts are estimates too (four characters per token, an assumed
        {CALL_TOKENS} tokens per tool_use block), and they leave out whatever the code execution
        tool adds to the prompt. The gap between the designs is the lesson, not the
        exact figures.
    """)
    # WHAT THIS MODEL LEAVES OUT: whatever the code execution tool itself adds
    # to the prompt, and the container's own charge, which is billed by
    # execution time and not by tokens. The documentation's advice is the right
    # one: compare billed input tokens with and without the feature on a sample
    # of your own traffic before you switch it on widely.

    show.step("9. When the script pays, and what it can hide")
    # THE BREAK-EVEN. A script costs its own tokens once. Direct calls cost a
    # tool_use block each, and their results stay in the window. With s = script
    # tokens, c = tokens per tool_use block, r = tokens per result, keep = the
    # share of each result the model must see, and p = output price / input price:
    #     a script is cheaper above  n = s(1 + p) / (c(1 + p) + r(1 - keep))  calls
    ratio = price.output / price.input
    sweep = []
    for size in (60, 400, 2500):
        for keep in (1.0, 0.05):
            by_formula = script_tokens * (1 + ratio) / (CALL_TOKENS * (1 + ratio) + size * (1 - keep))
            pairs = [(count, *fan_out(count, size, keep, script_tokens)) for count in range(1, 80)]
            cheaper = next((count for count, direct, script in pairs if script["cost"] < direct["cost"]), "never")
            faster = next((count for count, direct, script in pairs if script["seconds"] < direct["seconds"]), "never")
            sweep.append([size, f"{keep:.0%}", f"{by_formula:.1f}", cheaper, faster])
    show.table(sweep, ["tokens per result", "model needs", "break-even calls (formula)",
                       "cheaper from (simulated)", "faster from (simulated)"])
    show.say(f"""
        Read the two extremes. Large results of which the model needs 5%: a script wins
        from the first or second call. Small results the model needs in full: the
        script only saves the tool_use blocks, and pays from about {script_tokens // CALL_TOKENS + 1} calls. One
        case is not in the table because no script helps it: steps where the model
        must think about each result before choosing the next call. The documentation
        reports both sides from Anthropic's own tests: about 38% fewer billed input
        tokens on a 75-tool agent benchmark, and about 8% MORE cost where every turn
        makes one or two sequential calls.
    """)
    decisions = []
    for card in CARDS:
        even = script_tokens * (1 + ratio) / (CALL_TOKENS * (1 + ratio) + 400 * (1 - card["keep"]))
        decisions.append([card["work"], *choose(card, even)])
    show.table(decisions, ["work", "decision", "because"])
    # WHAT A SCRIPT CAN HIDE. In design B the model saw every row, and so does
    # anyone who reads the transcript. In design C nobody sees the rows. Here
    # is the same script with one slip: it forgets that part of the shelf is
    # already reserved for other jobs.
    slip = SCRIPT.replace('record["on_hand"] - record["reserved"]', 'record["on_hand"]')
    wrong = run_script(slip)
    missed = sorted(set(truth) - set(wrong["flagged"]))
    affected_jobs = sorted({job_id for sku in missed for job_id in truth[sku]})
    print()
    show.value("correct script prints", run["stdout"].splitlines()[0] if run["stdout"] else run["stderr"])
    show.value("script with the slip", wrong["stdout"].splitlines()[0] if wrong["stdout"] else wrong["stderr"])
    show.value("missed", f"{len(missed)} parts ({', '.join(missed)}) that {len(affected_jobs)} jobs depend on")
    # Both outputs look equally tidy, and the model will report either with
    # the same confidence. But YOUR code served every call, so it holds the rows
    # the model never saw. A spot check: recompute k of the parts the script
    # called fine. The chance that k samples include at least one wrong part is
    # 1 - C(fine - wrong, k) / C(fine, k).
    fine = sorted({entry["input"]["sku"] for entry in wrong["served"] if entry["tool"] == "get_stock"}
                  - set(wrong["flagged"]))
    show.table([[k, f"{1 - math.comb(len(fine) - len(missed), k) / math.comb(len(fine), k):.0%}"]
                for k in (1, 3, 5, 8) if k <= len(fine)],
               [f"parts re-checked (of {len(fine)} reported fine)", "chance the slip is caught"])
    sample = random.Random(145).sample(fine, min(5, len(fine)))
    show.value("one seeded sample of 5", f"{', '.join(sample)} -> wrong: {', '.join(s for s in sample if s in truth) or 'none found'}")
    show.note("Better than catching the slip is removing the chance: let get_stock return a `free` "
              "field, so the rule lives in the tool and no script has to re-derive it.")

    show.step("10. The same controls in Claude's products")
    # Nothing in this step is sent. On the Messages API, programmatic tool
    # calling is the code execution tool (version code_execution_20260120 or
    # later) plus ONE field on each of your tools: allowed_callers.
    ptc_tools = [{"type": "code_execution_20260120", "name": "code_execution"}] + [
        dict(entry, allowed_callers=["code_execution_20260120"]) for entry in WEEK_TOOLS]
    request = claude_request([{"role": "user", "content": WEEK["question"]}], tools=ptc_tools,
                             max_tokens=4096, model=SIM_MODEL)
    request["tools"] = [request["tools"][0]] + [dict(entry, description="(as above)", input_schema="(as above)")
                                                for entry in request["tools"][1:]]
    show.data(request, "The first request (shown, not sent; descriptions and schemas shortened)")
    show.data({"stop_reason": "tool_use",
               "container": {"id": "container_EXAMPLE01", "expires_at": "2026-12-14T09:20:00Z"},
               "content": [
                   {"type": "server_tool_use", "id": "srvtoolu_EXAMPLE01", "name": "code_execution",
                    "input": {"code": "job_ids = json.loads(await list_bookings({'week': '2026-W51'})) ..."}},
                   {"type": "tool_use", "id": "toolu_EXAMPLE02", "name": "list_bookings",
                    "input": {"week": "2026-W51"},
                    "caller": {"type": "code_execution_20260120", "tool_id": "srvtoolu_EXAMPLE01"}}]},
              "The response pauses when the code calls a tool - RECORDED EXAMPLE (illustrative, not a measurement)")
    show.data({"model": SIM_MODEL, "max_tokens": 4096, "container": "container_EXAMPLE01",
               "tools": "(the same array as in the first request)",
               "messages": ["(the conversation so far, the paused assistant turn included)",
                            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_EXAMPLE02",
                                                          "content": "[\"J-301\", \"J-302\", \"...\"]"}]}]},
              "Your next request: same model and tools, the container id, a user message of tool_result blocks only")
    # YOUR LOOP HARDLY CHANGES: run the tool, send the result. Three rules are
    # stricter than for a direct call. The container id is REQUIRED while a
    # programmatic call is pending. The user message may hold ONLY tool_result
    # blocks (no text, not even after them). And each result's content must be
    # a string or text blocks. Look at `caller` on every tool_use to know which
    # kind you are answering. allowed_callers is guidance to the model, not a
    # security boundary: be ready for a direct call to any tool you define.
    off = claude_request([{"role": "user", "content": "..."}], tools=DESK_TOOLS,
                         extra={"claude": {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}})
    show.data(off["tool_choice"], "Parallel tool use is on by default. The switch is INSIDE tool_choice")
    show.table([
        ["one call per reply at most", "tool_choice auto + disable_parallel_tool_use", "any / tool: exactly one call"],
        ["a call you did not run", "tool_result with is_error: true", "every tool_use gets a result"],
        ["a tool the script may call", 'allowed_callers: ["code_execution_20260120"]', 'default: ["direct"]'],
        ["who made this call", "tool_use.caller.type", "direct or code_execution_20260120, whichever you declare"],
        ["continue a paused script", "top-level `container` id", "required while calls are pending"],
        ["a pending call's patience", "about 4 minutes", "then TimeoutError inside the code"],
        ["one cell of the script", "90-second wall-clock limit", "code_execution_20260521 tells the model"],
        ["can this model do it", "capabilities.code_execution.supported", "from the Models API"],
    ], ["what you want", "field or value", "note"])
    # LIMITS, all from the documentation. A tool with strict: true cannot list a
    # code execution caller. tool_choice cannot force a call from code, and
    # naming a tool whose allowed_callers omits "direct" returns a 400.
    # disable_parallel_tool_use: true is not supported with programmatic calling.
    # Tools from an MCP connector and the computer use and browser use toolsets
    # cannot be called from code. Each programmatic call counts toward rate limits.
    # The feature runs on code execution containers, so it is not eligible for
    # zero data retention (container data is kept up to 30 days), and it is not
    # available in Managed Agents, where parallel tool use is always on.
    # tool_choice "any" and "tool" return a 400 error on several current models;
    # changing tool_choice mid-conversation also invalidates cached messages.
    #
    # THE AGENT SDK applies step 4's policy for you: read-only tools (Read,
    # Glob, Grep, MCP tools marked read-only) can run concurrently, tools that
    # modify state (Edit, Write, Bash) run sequentially, and a custom tool runs
    # sequentially unless its annotations set readOnlyHint. The annotation is
    # metadata, not enforcement: mark a tool read-only only if its handler is.
    show.note("A strict tool or an MCP connector tool cannot be called from code (other tools in the same "
              "request still can), tool_choice cannot force a call from code, and the feature is not eligible "
              "for zero data retention. Check the feature page for your model and platform first.")

    show.step("11. What to measure in your own system")
    v1, v3 = log_rows[0], log_rows[-1]
    # A result is billed on every pass AFTER the wave that fetched it.
    rebilled = sum(call["result_tokens"] * (len(bulk_waves) - number)
                   for number, wave in enumerate(bulk_waves) for call in wave)
    show.table([
        ["tool calls per tool turn", f"{v1[4]} to {v3[4]} in step 6", "falls when the history shape breaks"],
        ["avoidable passes per task", f"{v1[3] / 10:.1f} to {v3[3] / 10:.1f} in step 6", "tool turns minus graph depth"],
        ["wave time against its slowest call", f"{seconds:.1f} s with a timeout (step 5)", "alert on waves, not on calls"],
        ["tool results in billed input", f"{rebilled:,} of {in_waves['input']:,} (design B, step 7)", "the share a script could remove"],
        ["billed input per task", f"{in_waves['input']:,} direct, {scripted['input']:,} scripted", "A/B it with allowed_callers"],
        ["caller mix", "direct against code execution", "from `caller` on each tool_use"],
        ["writes started together", f"0 allowed; {exposed} of 200 in step 4", "count per record key"],
        ["script answers re-checked", f"5 of {len(fine)} parts in step 9", "sampled from your own call log"],
    ], ["measure", "value here", "note"])

    show.takeaways([
        "The wait is model passes, not tool time. Group calls into waves by what they need: with "
        "direct calls the fewest passes you can reach is the depth of the dependency graph plus "
        "one, however many calls there are.",
        "An ordinary wave is as slow as its slowest call. Cap how many calls run at once to what the "
        "systems behind them allow, and give each call a timeout that returns an error result.",
        "Run read-only calls together and mutating calls one at a time in the order they appear. "
        "Answer every tool_use, also the ones you skipped, in one user message with results first.",
        "Whether a model batches is measurable: tool calls per turn and avoidable passes. Fix the "
        "history shape first, then the prompt, and check for a switch that turned batching off.",
        "A script that calls the tools keeps bulk results out of the window. It pays for many "
        "calls or large results of which the model needs little; it does not help where the model "
        "must judge each result.",
        "Rows the model never sees are rows nobody reviews. Keep the business rule in the tool, "
        "have the script print its counts, and re-check a sample from your own call log.",
    ])

    # TRY THIS
    # --------
    # 1. In data/05_tool_plan.json set the "seconds" of c7 to 0.2 and run with
    #    --offline. Which chain is the critical path now, and why did the
    #    wave-by-wave time fall by less than 1.4 s?
    # 2. In step 5 call run_reply(reply.tool_uses, workers=1), then timeout=60.
    #    Which of the two changes hurts more, and which line of the table shows it?
    # 3. In data/05_stock_check_script.txt replace the second asyncio.gather
    #    with a plain loop that awaits get_stock one part at a time. What
    #    happens to the seconds of design C in step 8, and what does not change?
    # 4. Make the script print every stock record it reads (print(text) for
    #    each one). How large is the window of design C now, and which column
    #    of the step 9 table does that correspond to?


if __name__ == "__main__":
    run_lesson(main)
