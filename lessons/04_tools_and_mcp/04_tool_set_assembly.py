"""
Lesson 4.4: Assembling a tool set that performs

WHAT YOU WILL LEARN
-------------------
* How to audit a tool catalogue: what its definitions cost on every request,
  which tools overlap, and which tasks have no tool at all.
* The two fixes for overlap: sharpen the descriptions, or consolidate several
  tools into one with an `action` or `mode` argument. And why names carry a
  service prefix (namespacing).
* Deferred loading and tool search: declare every tool, load a small core, and
  let the model discover the rest when it needs them. First with your own
  search tool (works on any model), then the form Claude runs on its servers,
  the same switch on an MCP toolset, and the Claude Code setting.
* Why the tools list must stay byte-for-byte stable for the prompt cache.
* Parallel tool use: independent calls in one reply, run at the same time,
  answered in ONE message.
* How to prove a change helped: a small labelled routing check, run before and
  after. Then a fuller one: the list of calls each question needs, a format
  check on every argument, repeated trials and an interval, and the fix that
  goes with each symptom (descriptions, merging, input_examples).

WHY IT MATTERS
--------------
Lessons 4.1 to 4.3 made ONE tool good. Products fail one level up: the set.
Every team that connects a few services ends up with dozens of tools, and two
things happen quietly. The bill grows, because every definition is sent again
with every request. And the agent gets worse, because it has to choose among
look-alikes: it files the refund question under invoices, or texts a customer
with the tool nobody monitors. Nothing crashes. You only see it if you count
and measure, which is what this lesson does.

HOW TO RUN
----------
    python run.py 4.4                    your local Ollama model picks the tools
    python run.py 4.4 --offline          scripted and recorded picks, same every run
    python run.py 4.4 --provider claude  Claude (optional setup)

WORDS USED
----------
tool set         all the tool definitions you send with a request
over-tooling     too many or overlapping tools: the model's choice becomes erratic
under-tooling    a task has no tool: the model improvises or returns partial work
routing          the model's choice of WHICH tool to call for a request
namespacing      a shared prefix on related tool names: payments_refund, payments_get_invoice
defer_loading    a flag on a tool definition: "declared, but keep it out of the context for now"
tool search      a tool whose job is to find other tools and load them on demand
tool_reference   a content block that names a tool to load; the API expands it into the full definition
parallel tool use  several tool_use blocks in one reply
prefix           the start of the prompt (tools, then system, then messages) that a cache can reuse
input_examples   an optional array of example inputs on a tool definition; each must fit the schema
call list        every tool call a question needs, with repeats: one fact should cost one call
trial            one run of one question; several trials show what changes from run to run
"""

import hashlib
import itertools
import json
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (LabError, Script, SetupError, chat, claude_client, claude_model, claude_request,  # noqa: E402
                 current_provider, estimate_tokens, pricing, run_lesson, show, tool_call)

# SOURCES (input_examples and the symptom table of step 9):
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/troubleshooting-tool-use
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use
#   https://platform.claude.com/docs/en/build-with-claude/structured-outputs  (string formats strict mode accepts)

DATA = Path(__file__).resolve().parent / "data"
_catalog_file = json.loads((DATA / "04_catalog_48.json").read_text(encoding="utf-8"))
CATALOG = _catalog_file["tools"]        # 48 definitions: {"name", "description", "input_schema"}
CORE = _catalog_file["core"]            # the four tools this desk uses most
CASES = json.loads((DATA / "04_routing_cases.json").read_text(encoding="utf-8"))["cases"]

SESSION_TURNS = 20        # model requests in one support session, for the cost arithmetic
SMALL_WINDOW = 8_192      # an EXAMPLE of a small context window; set it to what your model runs with
OVERLAP_THRESHOLD = 0.6   # description similarity (0 to 1) above which two tools get a second look
SEARCH_LIMIT = 5          # the API's tool search also returns up to 5 tools by default


def ask(messages: list, **options):
    """chat(), except that a reply the back end could not use is returned as an
    error TEXT instead of stopping the lesson.

    A small local model sometimes asks for a tool that is not in the request.
    Ollama rejects such a reply outright ("tool 'x' not found"). In a tool-set
    lesson that is a finding to report, not a reason to stop. A SetupError
    (Ollama not running, no credentials) still stops the lesson with advice."""
    try:
        return chat(messages, **options)
    except SetupError:
        raise
    except LabError as error:
        return str(error)


# --- MEASURING A TOOL SET ----------------------------------------------------
def tokens_of(tools: list) -> int:
    """Estimated tokens the definitions add to EVERY request that carries them.

    A tool definition is prompt text. The API writes names, descriptions and
    schemas into the prompt in front of your system prompt, and the model reads
    all of it on every request, whether or not a tool gets used. The estimate is
    about four characters per token; only the model's own counter is exact."""
    return sum(estimate_tokens(json.dumps(tool)) for tool in tools)


def service_of(name: str) -> str:
    """'payments_refund' -> 'payments'. This works only because the names are namespaced."""
    return name.split("_", 1)[0]


def overlaps(tools: list) -> list:
    """A cheap first pass for over-tooling: pairs of tools a model could confuse.

    For every pair we compare the WORDS of the two descriptions (Jaccard
    similarity: shared words divided by all words, 0 = nothing in common,
    1 = identical) and the argument names. Similar text AND the same arguments
    means the model has nothing to choose by: call those TWINS. Similar text
    with different arguments means two jobs described too thinly: LOOK-ALIKES.
    This is a smoke detector, not a judge. The judge is the routing check in
    step 8."""
    def words(tool):
        return set(re.findall(r"[a-z0-9]+", tool["description"].lower()))

    found = []
    for a, b in itertools.combinations(tools, 2):
        similarity = len(words(a) & words(b)) / len(words(a) | words(b))
        if similarity >= OVERLAP_THRESHOLD:
            same_arguments = sorted(a["input_schema"]["properties"]) == sorted(b["input_schema"]["properties"])
            found.append({"a": a["name"], "b": b["name"], "similarity": similarity,
                          "kind": "twins" if same_arguments else "look-alikes"})
    return sorted(found, key=lambda pair: -pair["similarity"])


# --- THE TWO FIXES FOR OVERLAP -----------------------------------------------
# FIX 1, DISAMBIGUATE: both tools are needed, so rewrite the descriptions until
# each says what it is for, when to use it, and when to use the OTHER one.
SHARPENED = {
    "calendar_find_slot":
        "Find the FREE workshop slots on a given day that are long enough for a job of the given "
        "length. Use it to offer a customer a drop-off time. Read-only.",
    "calendar_list_slots":
        "Show the full timetable of a given day: every slot, free or booked, with the mechanic "
        "assigned. This is the staff view; to offer a customer a time use calendar_find_slot. Read-only.",
}

# FIX 2, CONSOLIDATE: several tools do one job, so make them one tool and move
# the difference into an argument. Three twins become one search with a `mode`:
PARTS_SEARCH = {
    "name": "parts_search",
    "description": "Search the parts catalogue. Use mode 'keyword' for a name or description such as "
                   "'11-speed chain', and mode 'sku' when you have an exact SKU such as DR-CH-011. "
                   "Returns matching parts with SKU, price in EUR and stock. Read-only.",
    "input_schema": {"type": "object", "properties": {
        "query": {"type": "string", "description": "The keyword(s) or the exact SKU."},
        "mode": {"type": "string", "enum": ["keyword", "sku"], "description": "How to read the query."}},
        "required": ["query", "mode"]},
}
# ...and a create / update / close trio (one tool per API endpoint) becomes one
# tool per TASK, with an `action`. The cost of this fix: a flat schema cannot say
# "resolution is required only when action is close", so the description must,
# and the tool must answer a missing argument with an error the model can act on
# (lesson 4.2).
WORKORDERS_MANAGE = {
    "name": "workorders_manage",
    "description": "Create, update or close a work order. This is the only tool for those three jobs. To "
                   "open a job for a bike just dropped off, call it with action 'create', customer_ref, bike "
                   "and reported_problem. To change one field, call it with action 'update', order_id, field "
                   "and value. To close a finished job (bike collected and paid for), call it with action "
                   "'close', order_id and resolution. Returns the work order.",
    "input_schema": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["create", "update", "close"], "description": "What to do."},
        "order_id": {"type": "string", "description": "The work order id, for example WO-1042. Not for create."},
        "customer_ref": {"type": "string", "description": "The customer reference, for example C-0192. For create."},
        "bike": {"type": "string", "description": "A short description of the bike. For create."},
        "reported_problem": {"type": "string", "description": "What the customer says is wrong. For create."},
        "field": {"type": "string", "enum": ["status", "diagnosis", "due_date"], "description": "For update."},
        "value": {"type": "string", "description": "The new value of the field. For update."},
        "resolution": {"type": "string", "description": "One sentence on how the job ended. For close."}},
        "required": ["action"]},
}
# WHAT NOT TO MERGE: payments_refund_preview and payments_refund take the same
# arguments, but one only calculates and the other moves money. A human gate, a
# permission rule or a hook attaches to a tool NAME (lesson 4.3). Fold the two
# into one tool and your gate has to inspect arguments instead. Consolidate
# tools that share consequences, not tools that merely share a noun.
REMOVED = ["parts_find", "parts_lookup", "notify_text_customer",
           "workorders_create", "workorders_update", "workorders_close"]


def consolidate(catalog: list) -> list:
    """Apply both fixes and return the new tool set, in the same stable order."""
    result = []
    for tool in catalog:
        name = tool["name"]
        if name == "workorders_create":
            result.append(WORKORDERS_MANAGE)             # the trio's place in the list
        if name in REMOVED:
            continue
        if name == "parts_search":
            tool = PARTS_SEARCH
        elif name in SHARPENED:
            tool = dict(tool, description=SHARPENED[name])
        result.append(tool)
    return result


# --- THE TOOLS THAT REALLY RUN IN THIS LESSON --------------------------------
# Only three tools have code behind them; every other tool answers with a
# labelled stand-in result. That is enough to follow the traffic.
WORK_ORDERS = {
    "WO-1041": {"id": "WO-1041", "bike": "City bike, 3-speed hub", "status": "ready_for_pickup",
                "parts": ["WH-TB-700"], "total_eur": 48.50},
    "WO-1042": {"id": "WO-1042", "bike": "Gravel bike, 1x11 drivetrain", "status": "waiting_for_parts",
                "parts": ["DR-RD-510", "DR-CH-011"], "total_eur": 166.90},
}
PARTS = [
    {"sku": "DR-CH-011", "name": "Chain, 11-speed, 116 links", "price_eur": 27.90, "stock": 12},
    {"sku": "DR-RD-510", "name": "Rear derailleur, 11-speed, medium cage", "price_eur": 64.00, "stock": 3},
    {"sku": "BR-PD-034", "name": "Disc brake pads, resin, pair", "price_eur": 14.50, "stock": 20},
]


def workorders_get(order_id: str) -> dict:
    if order_id not in WORK_ORDERS:
        raise LookupError(f"No work order {order_id!r}. Known ids: {', '.join(WORK_ORDERS)}.")
    return WORK_ORDERS[order_id]


def parts_search(query: str, mode: str = "keyword") -> list:
    """mode 'sku': exact SKU match. mode 'keyword': any word of the query in the part name."""
    query = str(query).lower()
    matches = []
    for part in PARTS:
        if mode == "sku":
            if part["sku"].lower() == query:
                matches.append(part)
        elif any(word in part["name"].lower() for word in query.split()):
            matches.append(part)
    return matches


def payments_refund_preview(order_id: str, amount_eur: float, reason: str = "") -> dict:
    """Calculates a refund and moves no money (money_moved is always False)."""
    order = workorders_get(order_id)
    allowed = min(float(amount_eur), round(order["total_eur"] * 0.25, 2))    # invented policy: up to 25%
    return {"order_id": order_id, "requested_eur": float(amount_eur), "allowed_eur": allowed,
            "needs_manager": float(amount_eur) > allowed, "money_moved": False}


HANDLERS = {"workorders_get": workorders_get, "parts_search": parts_search,
            "payments_refund_preview": payments_refund_preview}


def run_tool(name: str, tool_input: dict) -> tuple[str, bool]:
    """Run one tool call and return (result text, is_error). A failure is reported
    to the model as an error result, never raised: the model can often correct
    itself when it reads what went wrong (lesson 4.2)."""
    if name not in HANDLERS:
        return json.dumps({"ok": True, "note": f"{name} is simulated in this lesson"}), False
    try:
        return json.dumps(HANDLERS[name](**tool_input)), False
    except Exception as error:      # noqa: BLE001 - whatever a model sends, the lesson carries on
        return f"{type(error).__name__}: {error}", True


# --- TOOL SEARCH, BUILT BY HAND ----------------------------------------------
# The idea: the model does not need 43 definitions in front of it to answer one
# question. Give it the few tools it uses all the time plus ONE tool that can
# find the others. This "search tool" is an ordinary tool of your own.
# The same search-then-read loop works over documents instead of tools:
# lesson 10.6 measures that agentic search against one-shot retrieval.
FIND_TOOLS = {
    "name": "find_tools",
    "description": "Search the catalogue of tools that are not loaded yet and load the matches. Call it "
                   "when none of your loaded tools fits the request. The pattern is a regular expression, "
                   "matched without regard to case against tool names, descriptions and argument names, "
                   "for example 'refund' or '^calendar_'. At most 5 tools are loaded per search.",
    "input_schema": {"type": "object", "properties": {
        "pattern": {"type": "string", "description": "A short regular expression, for example 'refund'."}},
        "required": ["pattern"]},
}
# The system prompt names the CATEGORIES that can be searched, not individual
# tools. (Naming a tool in a prompt that is not in the request is a classic
# bug: the model calls something that does not exist.)
SEARCH_SYSTEM = ("You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. Only a few "
                 "tools are loaded. More exist for work orders (workorders_), parts (parts_), payments and "
                 "refunds (payments_), the workshop calendar (calendar_) and customer messages (notify_). "
                 "If no loaded tool fits, call find_tools with a short pattern, then call the tool you "
                 "need. Never claim something you have not done with a tool. Answer in two sentences.")


def search_tools(pattern: str, tools: list, limit: int = SEARCH_LIMIT) -> list:
    """Return the names of up to `limit` tools matching a regular expression.

    It copies what the documentation says of Claude's own regex tool search:
    Python `re.search`, case-insensitive, at most 200 characters, looking at
    the tool name, its description, the argument names and their descriptions.
    Searching each field on its own is this lesson's choice (the documentation
    does not say how the fields are combined). It means '^' anchors at the
    start of a field, so '^payments_' in practice matches tool NAMES."""
    if len(pattern) > 200:
        raise ValueError("pattern is longer than 200 characters")
    regex = re.compile(pattern, re.IGNORECASE)          # raises re.error on a broken pattern
    names = []
    for tool in tools:
        properties = tool["input_schema"]["properties"]
        fields = [tool["name"], tool["description"], *properties,
                  *(spec.get("description", "") for spec in properties.values())]
        if any(regex.search(field) for field in fields):
            names.append(tool["name"])
    return names[:limit]


def with_deferral(search_tool: dict, tools: list, core: list) -> list:
    """The `tools` array for a Claude request that uses tool search.

    EVERY definition is still in the array, on every request. `defer_loading`
    does not shrink what you send; it controls what enters the model's context.
    The API needs the full definitions on its side to search them and to expand
    a tool_reference into a definition. Listing the loaded tools first is this
    lesson's choice, not an API rule; it keeps what the model always sees together."""
    loaded = [tool for tool in tools if tool["name"] in core]
    deferred = [dict(tool, defer_loading=True) for tool in tools if tool["name"] not in core]
    return [search_tool] + loaded + deferred


def deferral_problem(tools: list) -> str | None:
    """Two mistakes the API answers with HTTP 400, caught here before sending."""
    if tools and all(tool.get("defer_loading") for tool in tools):
        # This is the API's own message for this case.
        return "At least one tool must have defer_loading=false. All tools cannot be deferred."
    for tool in tools:
        if tool.get("defer_loading") and "cache_control" in tool:
            return (f"{tool['name']}: a deferred tool cannot carry cache_control "
                    "(put the cache breakpoint on a tool that is loaded)")
    return None


def run_with_tool_search(task: str, tools: list, core: list, script: Script) -> dict:
    """A tool loop in which the model finds its own tools. Returns what happened.

    The loop is written by hand so you can see every message. (In production the
    SDK's tool runner can run the loop for you; lesson 2.2 has the details.)

    ONE DIFFERENCE BETWEEN BACK ENDS, and it is the heart of this step:
      claude   We send the SAME tools array every turn (search tool + core +
               everything else with defer_loading). Our search tool answers
               with `tool_reference` blocks, and the API turns each one into the
               full definition for the model.
      others   A local model has no such server. This harness does the API's
               job by hand: it answers in text and ADDS the found definitions
               to the tools it sends on the next turn.
    """
    on_claude = current_provider() == "claude"
    by_name = {tool["name"]: tool for tool in tools}
    hidden = [tool for tool in tools if tool["name"] not in core]        # what find_tools searches
    claude_tools = with_deferral(FIND_TOOLS, tools, core)                # never changes during the run
    loaded = [FIND_TOOLS] + [by_name[name] for name in core]             # grows on other back ends
    messages = [{"role": "user", "content": task}]
    outcome = {"discovered": [], "called": [], "final": "", "turns": 0}

    for turn in range(1, 6):                 # a hard ceiling (5 turns): an agent loop always needs one
        reply = ask(messages, system=SEARCH_SYSTEM, tools=claude_tools if on_claude else loaded,
                    max_tokens=300, temperature=0, offline=script)
        if isinstance(reply, str):
            show.note(f"Turn {turn} gave no usable reply ({reply}). The loop stops here.")
            break
        show.reply(reply, label=f"turn {turn}")
        messages.append(reply.as_message())
        outcome["turns"] = turn
        if reply.stop_reason != "tool_use":
            outcome["final"] = reply.text
            break

        results = []
        for call in reply.tool_uses:
            name, tool_input = call["name"], call.get("input") or {}
            outcome["called"].append(name)
            is_error = False
            if name == "find_tools":
                try:
                    found = search_tools(str(tool_input.get("pattern", "")), hidden)
                except (re.error, ValueError) as error:
                    found, content, is_error = [], f"Invalid pattern: {error}", True
                else:
                    outcome["discovered"] += [n for n in found if n not in outcome["discovered"]]
                    if not found:
                        content = "No tool matched. Try a broader pattern, for example a service prefix."
                    elif on_claude:
                        # THE CLAUDE FORM: an ordinary tool_result whose content is a
                        # list of tool_reference blocks. Each name must have a
                        # definition in `tools` (ours do, marked defer_loading).
                        content = [{"type": "tool_reference", "tool_name": n} for n in found]
                    else:
                        loaded += [by_name[n] for n in found if by_name[n] not in loaded]
                        content = "Loaded, you can call them now: " + ", ".join(found)
            elif not on_claude and name not in [tool["name"] for tool in loaded]:
                content, is_error = f"{name} is not loaded. Call find_tools first.", True
            else:
                content, is_error = run_tool(name, tool_input)
            result = {"type": "tool_result", "tool_use_id": call["id"], "content": content}
            if is_error:
                result["is_error"] = True
            show.block(result)
            results.append(result)
        messages.append({"role": "user", "content": results})
    else:
        # Python runs the `else` of a `for` loop only when the loop was NOT left
        # by `break`: here, when all 5 turns ended in tool calls. Without the
        # ceiling a model that keeps calling tools would loop (and bill) forever.
        show.note("The loop reached its ceiling of 5 turns without a final answer.")

    outcome["loaded_tools"] = [FIND_TOOLS] + [by_name[n] for n in core + outcome["discovered"]]
    return outcome


# A RECORDED EXAMPLE of the reply to a request that uses Claude's SERVER-SIDE
# tool search. The shape follows the documentation; the content is illustrative.
RECORDED_SERVER_SEARCH = [
    {"type": "server_tool_use", "id": "srvtoolu_01EXAMPLE", "name": "tool_search_tool_regex",
     "input": {"pattern": "refund"}},
    {"type": "tool_search_tool_result", "tool_use_id": "srvtoolu_01EXAMPLE",
     "content": {"type": "tool_search_tool_search_result", "tool_references": [
         # The regex also runs over descriptions, so 'refund' finds
         # payments_list_transactions too ("List the payments and refunds ...").
         {"type": "tool_reference", "tool_name": "payments_refund_preview"},
         {"type": "tool_reference", "tool_name": "payments_refund"},
         {"type": "tool_reference", "tool_name": "payments_list_transactions"}]}},
    {"type": "tool_use", "id": "toolu_01EXAMPLE", "name": "payments_refund_preview",
     "input": {"order_id": "WO-1042", "amount_eur": 20, "reason": "repair is late"}},
]


# --- THE CACHE PREFIX --------------------------------------------------------
def fingerprint(tools: list) -> str:
    """A short hash of the tools array exactly as it would be serialised.

    It stands in for the prompt cache key. The real key is computed by the API
    from the rendered prompt, in the order tools -> system -> messages, and it
    matches only if every byte before the cache breakpoint is identical. Tools
    come FIRST, so a change in the tools list changes the key for everything.
    This hash covers the whole array, deferred tools included, so it is a little
    stricter than the real key: the API leaves deferred definitions out of the
    prompt prefix. Every row in step 6 changes a LOADED tool, where both agree."""
    return hashlib.sha256(json.dumps(tools).encode("utf-8")).hexdigest()[:12]


# --- PARALLEL TOOL USE -------------------------------------------------------
PARALLEL_SYSTEM = ("You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. When "
                   "several lookups do not depend on each other, request all of them in the same reply. "
                   "Answer in two sentences.")
TOOL_DELAY = 0.3          # seconds; stands in for the network time of a real tool


def slow_tool(call: dict) -> dict:
    """Run one tool call the way a real one behaves: it takes a while. Returns
    the tool_result block for it."""
    time.sleep(TOOL_DELAY)
    content, is_error = run_tool(call["name"], call.get("input") or {})
    result = {"type": "tool_result", "tool_use_id": call["id"], "content": content}
    if is_error:
        result["is_error"] = True
    return result


def answer_shape_problems(calls: list, following: list) -> list:
    """Check how a reply with several tool calls was answered.

    The rules (lesson 2.2 covers the single-call case):
      * one tool_result for EVERY tool_use, matched by id;
      * all of them together in the NEXT user message, not one message each;
      * the tool_result blocks come before any text in that message.
    If you did not run a call, it still gets a result (is_error and a reason)."""
    problems = []
    first = following[0]["content"] if following else []
    answered = [block["tool_use_id"] for block in first if block["type"] == "tool_result"]
    missing = [call["id"] for call in calls if call["id"] not in answered]
    if missing:
        problems.append(f"{len(missing)} of {len(calls)} results are not in the next user message")
    kinds = [block["type"] for block in first]
    if "text" in kinds and "tool_result" in kinds[kinds.index("text"):]:
        problems.append("text comes before a tool_result block")
    return problems


# --- THE ROUTING CHECK -------------------------------------------------------
ROUTER_SYSTEM = ("You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. For every "
                 "request, call the one tool that fits best. Do not answer in text.")


def routing_check(tools: list, expect_key: str, recorded_key: str, twins: dict, replay: bool) -> dict:
    """Ask every labelled question once and compare the tool picked with the tool expected.

    This is the smallest useful evaluation of a tool set: fixed questions, a
    known right answer, the same run before and after a change. `replay=True`
    plays the hand-written picks from the data file instead of asking a model.

    temperature=0 and a fixed seed make a local model give the same pick for
    the same question almost every time, so a difference between the two sets
    comes mostly from the tool set and not from chance. (Claude accepts no sampling settings;
    there you repeat the check a few times instead.)"""
    rows, counts = [], {"correct": 0, "twin": 0, "wrong": 0}
    for case in CASES:
        reply = ask([{"role": "user", "content": case["question"]}], system=ROUTER_SYSTEM, tools=tools,
                    max_tokens=120, temperature=0, seed=7,
                    offline=tool_call(case[recorded_key]), provider="offline" if replay else None)
        if isinstance(reply, str):
            # The model named a tool that is not in the request: an invented call.
            invented = re.search(r"tool '([^']+)' not found", reply)
            picked = f"{invented.group(1)} (not in the set)" if invented else "(unusable reply)"
        else:
            picked = reply.tool_uses[0]["name"] if reply.tool_uses else "(no tool call)"
        expected = case[expect_key]
        if picked == expected:
            verdict = "correct"
        elif picked in twins.get(expected, ()):
            verdict = "twin"          # a duplicate of the right tool: it worked by luck
        else:
            verdict = "wrong"
        counts[verdict] += 1
        rows.append([case["id"], picked, verdict, "" if verdict == "correct" else expected])
    return {"rows": rows, "counts": counts}


# --- THE FULLER CHECK (step 9) -----------------------------------------------
# Step 8 scores only the first tool named. A reply can name the right tool and
# still fail: two calls for one fact, a forgotten second lookup, "tomorrow"
# where the tool needs 2026-03-05. So each case lists EVERY call expected.
TRIALS = json.loads((DATA / "04_routing_trials.json").read_text(encoding="utf-8"))
# argument name -> regular expression the value must match in full. These are the
# TEAM'S rules, taken from the descriptions: the schemas only say "string".
FORMATS = TRIALS["formats"]
# ROUTER_SYSTEM asks for ONE tool. Here some questions need two calls, so the
# prompt must allow them, or the check would mark the model down for obeying.
CALLS_SYSTEM = ("You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. Call every "
                "tool the request needs, once each; put independent lookups in the same reply. "
                "Do not answer in text.")
JSON_TYPES = {"string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,)}


def argument_problems(tool_input: dict, schema: dict) -> list:
    """Required and unknown keys, types, enums and format rules. It checks the
    model's calls AND the input_examples you are about to send. It reads the FORM
    of a value, not its truth: the wrong day, well written, passes."""
    problems = [f"missing {key}" for key in schema.get("required", []) if key not in tool_input]
    for key, value in tool_input.items():
        spec = schema["properties"].get(key)
        if spec is None:
            problems.append(f"unknown argument {key}")
            continue
        types = JSON_TYPES.get(spec.get("type"), (object,))
        if not isinstance(value, types) or (isinstance(value, bool) and bool not in types):
            problems.append(f"{key}={value!r} is not {spec['type']}")
        elif "enum" in spec and value not in spec["enum"]:
            problems.append(f"{key}={value!r} not in enum")
        elif key in FORMATS and isinstance(value, str) and not re.fullmatch(FORMATS[key], value):
            problems.append(f"{key}={value!r} breaks the format")
    return problems


def grade_calls(calls: list, expected: list, schemas: dict) -> tuple[str, str]:
    """One trial -> (symptom, detail). The NAMES are compared first, as a
    multiset (order does not matter, a repeat does); arguments only when the
    names are right, so every failed trial gets exactly one symptom."""
    names, want = Counter(name for name, _ in calls), Counter(expected)
    if not calls:
        return "no call", ""
    if names != want:
        if not want - names:
            return "extra calls", ", ".join((names - want).elements())
        if set(names) <= set(want):
            return "missing call", ", ".join((want - names).elements())
        return "wrong tool", ", ".join(sorted(set(names) - set(want)))
    for name, tool_input in calls:
        problems = argument_problems(tool_input, schemas[name])
        if problems:
            return "bad argument", problems[0]
    return "pass", ""


def run_trials(tools: list, variant: str) -> dict:
    """Replay one variant's recorded trials through chat() and grade each one.

    To measure YOUR model, drop provider="offline". That is 180 requests, and on
    Claude they cost money. The lab's Ollama back end drops input_examples (a
    Claude-only field), so there a and b are the same request."""
    schemas = {tool["name"]: tool["input_schema"] for tool in tools}
    symptoms, details = {}, Counter()
    for case in TRIALS["cases"]:
        symptoms[case["id"]] = []
        for trial in case[variant]:
            recorded = [tool_call(name, **tool_input) for name, tool_input in trial]
            reply = ask([{"role": "user", "content": case["question"]}], system=CALLS_SYSTEM, tools=tools,
                        max_tokens=200, offline=recorded, provider="offline")
            calls = [] if isinstance(reply, str) else [(use["name"], use["input"]) for use in reply.tool_uses]
            symptom, detail = grade_calls(calls, case["expect"], schemas)
            symptoms[case["id"]].append(symptom)
            if symptom != "pass":
                details[(symptom, case["id"], detail)] += 1
    return {"symptoms": symptoms, "details": details}


def paired_interval(a: dict, b: dict, case_ids: list, trials: int, rng: random.Random, draws: int = 2000) -> tuple:
    """95% bootstrap interval for the pass-rate difference b - a, paired by case (lesson 7.3)."""
    differences = [(b[cid][:trials].count("pass") - a[cid][:trials].count("pass")) / trials for cid in case_ids]
    means = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(draws))
    return sum(differences) / len(differences), means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def main() -> None:
    show.title("Lesson 4.4: Assembling a tool set that performs")
    provider = current_provider()

    # ------------------------------------------------------------------ 1 --
    show.step("1. The catalogue: what 48 definitions cost before any work is done")
    # The workshop connected five services and exposed every operation as a
    # tool. Nobody decided to have 48 tools; it is what you get by adding one
    # tool per API endpoint. Before judging quality, count the cost.
    by_service: dict[str, list] = {}
    for tool in CATALOG:
        by_service.setdefault(service_of(tool["name"]), []).append(tool)
    show.table([[service, len(tools), tokens_of(tools)] for service, tools in by_service.items()]
               + [["TOTAL", len(CATALOG), tokens_of(CATALOG)]],
               ["service (name prefix)", "tools", "est. tokens"])
    per_request = tokens_of(CATALOG)
    per_session = per_request * SESSION_TURNS
    # A model is stateless: each request carries the whole tools list again. So
    # the definitions are not paid once per session but once per REQUEST. (Prompt
    # caching makes the repeats much cheaper; that is step 6 and lesson 1.7.)
    price_model = claude_model() if claude_model() in pricing.MODELS else "claude-opus-5-5"
    show.value("per request", f"about {per_request:,} tokens of definitions, used or not")
    show.value(f"{SESSION_TURNS}-request session", f"about {per_session:,} input tokens without caching")
    show.value("at list price", f"${pricing.cost_usd(price_model, input_tokens=per_session):.2f} per session, "
               f"${pricing.cost_usd(price_model, input_tokens=per_session) * 1000:,.0f} per 1,000 sessions "
               f"({price_model}, {pricing.PRICE_SNAPSHOT} price table)")
    show.value("share of the window", f"{per_request / pricing.MODELS[price_model].context_window:.1%} of "
               f"{pricing.MODELS[price_model].context_window:,} tokens; {per_request / SMALL_WINDOW:.0%} of "
               f"a small {SMALL_WINDOW:,}-token window")
    if provider == "claude":
        # The exact figure comes from the token counting endpoint: it counts a
        # request without running it. It also counts the instruction text the API
        # itself adds whenever tools are present, which our estimate cannot see.
        try:
            exact = claude_client().messages.count_tokens(
                model=claude_model(), tools=CATALOG, messages=[{"role": "user", "content": "hi"}])
            show.value("exact (count_tokens)", f"{exact.input_tokens:,} input tokens for this tools list plus 'hi'")
        except Exception as error:      # noqa: BLE001 - the count is a bonus, never a reason to stop
            show.note(f"count_tokens was not available here ({type(error).__name__}); the estimate stands.")
    show.say("""
        These are small tools with short descriptions. The Claude documentation gives the
        scale of a real setup: five connected services can take about 55,000 tokens of
        definitions before any work is done, and the model's ability to pick the right
        tool degrades beyond roughly 30 to 50 available tools.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Two ways to get the set wrong: too many tools, or too few")
    # OVER-TOOLING is the commoner fault. When several tools could plausibly
    # answer the same request, the model's choice becomes a coin toss, and the
    # coin lands differently for small changes in wording.
    pairs = overlaps(CATALOG)
    show.table([[f"{pair['similarity']:.2f}", pair["a"], pair["b"], pair["kind"]] for pair in pairs],
               ["similarity", "tool", "tool", "verdict"])
    show.say(f"""
        {len(pairs)} pairs score {OVERLAP_THRESHOLD} or more. Twins: same arguments, same words, nothing
        for a model to choose by. Look-alikes: different arguments, descriptions too thin
        to tell apart. The detector is deliberately crude; it tells you where to look.
    """)
    # UNDER-TOOLING is the opposite fault: a task with no tool. The model then
    # improvises (answers from memory, bends another tool) or returns half the
    # work. You find it the same way you find everything else in this lesson:
    # from a list of real tasks. Here, the labelled questions of step 8 against
    # a set of only three tools.
    minimal = ["workorders_get", "parts_search", "notify_send_sms"]
    gaps = [case for case in CASES if case["expect_after"] not in minimal]
    show.value("with only 3 tools", f"{len(gaps)} of {len(CASES)} everyday tasks have no tool, for example:")
    show.table([[case["id"], case["question"][:48] + "...", case["expect_after"]] for case in gaps[:3]],
               ["case", "task", "tool it needs"])
    show.say("""
        The working rule: start with the smallest set that covers the tasks you have
        actually seen, and add a tool only for a confirmed gap like the ones above. A
        tool added "in case" costs tokens on every request and gives the model one more
        wrong door to open.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Fix the overlap: sharpen descriptions, consolidate, keep the prefixes")
    # The fixes are plain data, defined near the top of this file: SHARPENED
    # (fix 1) and PARTS_SEARCH / WORKORDERS_MANAGE (fix 2). consolidate()
    # applies them and leaves every other tool, and the order, untouched.
    consolidated = consolidate(CATALOG)
    show.table([["original", len(CATALOG), tokens_of(CATALOG), len(overlaps(CATALOG))],
                ["consolidated", len(consolidated), tokens_of(consolidated), len(overlaps(consolidated))]],
               ["tool set", "tools", "est. tokens", "overlapping pairs"])
    show.data(WORKORDERS_MANAGE["input_schema"]["properties"]["action"], "The argument that replaced three tools")
    # NAMESPACING: every name starts with its service. That is not decoration.
    # Related tools sort together in any listing, a model can tell
    # payments_get_invoice from workorders_get at a glance, a permission rule or
    # a log filter can match a whole service, and (next step) one search pattern
    # can load the whole group. Two servers that both expose a tool called
    # `search` give the model nothing to go on. Claude Code namespaces MCP tools
    # for you in the same spirit: mcp__<server>__<tool>.
    prefixes = sorted({service_of(tool["name"]) for tool in consolidated})
    show.value("name prefixes", ", ".join(prefix + "_" for prefix in prefixes))
    remaining = len(overlaps(consolidated))
    left = "no overlapping pair left" if remaining == 0 else f"{remaining} overlapping pair(s) still left"
    show.say(f"""
        {len(CATALOG) - len(consolidated)} tools fewer and {left}. Still, {len(consolidated)} tools is more than
        a model should have to read for one question. Consolidation removes duplicates.
        It does not make a large catalogue small. For that, stop LOADING what is not needed.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Deferred loading: a small core, and a search tool that finds the rest")
    # The plan: load find_tools plus the four tools this desk uses most (in a
    # real product you read "most used" from your logs), and keep the other
    # definitions out of the model's context until it asks. The Claude
    # documentation suggests this once you have ten or more tools, or more than
    # about 10,000 tokens of definitions, and keeping 3 to 5 tools loaded.
    # A search is not free: it can cost the model an extra turn before the real
    # call. Anthropic's cost guidance says the saving shows once definitions run
    # past roughly 10,000 tokens; below that, measure before you switch.
    task = ("A customer asks for 20 EUR back on work order WO-1042 because the repair is late. "
            "Do not refund anything yet: tell me what the refund would look like.")
    show.value("loaded at the start", ", ".join(["find_tools"] + CORE))
    show.value("declared, not loaded", f"{len(consolidated) - len(CORE)} tools")
    show.value("task", task)
    script = Script([
        tool_call("find_tools", pattern="refund"),
        tool_call("payments_refund_preview", order_id="WO-1042", amount_eur=20, reason="repair is late"),
        "A 20 EUR refund on WO-1042 is within policy and needs no manager approval. Nothing has been paid back yet.",
    ])
    outcome = run_with_tool_search(task, consolidated, CORE, script)
    if "find_tools" not in outcome["called"]:
        show.note("The model did not search for a tool this time, so the refund preview never ran: "
                  "whatever it said about the refund is unchecked. Run again, or compare with --offline.")
    elif "payments_refund_preview" not in outcome["called"]:
        show.note("The model searched but did not go on to call the refund preview. That happens, more "
                  "often with small models: run again, or compare with --offline.")
    show.table([["everything loaded (48)", tokens_of(CATALOG)],
                [f"consolidated, all loaded ({len(consolidated)})", tokens_of(consolidated)],
                [f"core + search tool ({len(CORE) + 1})", tokens_of([FIND_TOOLS] + [t for t in consolidated if t["name"] in CORE])],
                [f"core + search + discovered ({len(outcome['loaded_tools'])})", tokens_of(outcome["loaded_tools"])]],
               ["what the model has to read", "est. tokens per request"])
    # Namespacing pays off here: one anchored pattern reaches a whole service.
    hidden = [tool for tool in consolidated if tool["name"] not in CORE]
    show.value("search '^payments_'", ", ".join(search_tools("^payments_", hidden)) + f"  (first {SEARCH_LIMIT})")
    if provider != "claude":
        show.say("""
            On this back end the harness added the discovered definitions to the next
            request by hand. That is fine for a local model, which has no prompt cache you
            manage. On Claude you never edit the tools list mid-conversation (step 6
            shows why): you declare everything once and let the API do the loading.
        """)
    else:
        show.say("""
            On Claude the tools array was identical on every turn. A discovery travels as
            tool_reference blocks inside the tool_result, and the API loads those definitions
            for the model. The harness never touched the list.
        """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. The same idea on Claude: server-side search, MCP toolsets, Claude Code")
    # Claude has tool search built in as a SERVER tool: you declare it by type,
    # the search runs on Anthropic's servers, and your code runs nothing for it.
    # Two variants, no beta header needed:
    #   tool_search_tool_regex_20251119   Claude writes a regular expression
    #                                     (Python re.search, case-insensitive,
    #                                     at most 200 characters)
    #   tool_search_tool_bm25_20251119    Claude writes a plain-language query
    #                                     (at most 500 characters)
    # Both look at tool names, descriptions, argument names and argument
    # descriptions, and return up to 5 tools unless Claude sets its own `limit`
    # in the search input.
    server_search = {"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
    server_tools = with_deferral(server_search, consolidated, CORE)
    request = claude_request([{"role": "user", "content": task}], system=SEARCH_SYSTEM.replace("find_tools", "tool search"),
                             tools=server_tools, max_tokens=400)
    deferred_example = next((tool for tool in request["tools"] if tool["name"] == "calendar_cancel"),
                            request["tools"][-1])
    show.data([request["tools"][0], deferred_example], f"Two of the {len(request['tools'])} entries in `tools`")
    show.value("in this request", f"1 search tool, {len(CORE)} loaded tools, "
               f"{sum(1 for tool in server_tools if tool.get('defer_loading'))} with defer_loading: true")
    # Never defer everything: at least one tool, normally the search tool, must
    # be loaded, or there is nothing to search with. The API refuses such a
    # request; deferral_problem() catches it before it is sent.
    all_deferred = [dict(tool, defer_loading=True) for tool in server_tools]
    show.value("every tool deferred", f"400: {deferral_problem(all_deferred)}")

    if provider == "claude":
        reply = chat([{"role": "user", "content": task}], system=SEARCH_SYSTEM.replace("find_tools", "tool search"),
                     tools=server_tools, max_tokens=400, offline="(not used: this branch only runs on Claude)")
        show.reply(reply, label="reply with server-side tool search")
        searches = [block for block in reply.content if block.get("type") == "server_tool_use"]
        if not searches:
            show.note("No server_tool_use block in this reply: no search was made this time. "
                      "The recorded shape is in RECORDED_SERVER_SEARCH in this file.")
    else:
        show.note("Server-side tool search needs the claude back end. RECORDED EXAMPLE of the reply's "
                  "content (documented shape, illustrative content, not a measurement):")
        show.data(RECORDED_SERVER_SEARCH)
    show.say("""
        How to read that reply. server_tool_use is Claude calling the search; the API ran
        it and put the answer right behind it as tool_search_tool_result. Neither is yours
        to answer: never send a tool_result for an id that starts with srvtoolu_. The
        tool_use block IS yours: run it and answer it as always. On the next request send
        the assistant content back unchanged and the same tools array; the references in
        the history keep the discovered tools available without a second search.
    """)

    # MCP: when tools come from a remote MCP server through the Messages API's
    # MCP connector (a beta feature; lesson 4.6 covers it), you do not get
    # individual definitions to mark. The same two switches sit on the toolset:
    #   enabled        false: the tool is not offered to the model at all
    #   defer_loading  true: kept out of context until tool search finds it
    # `default_config` sets them for every tool of the server, `configs`
    # overrides per tool. Default off plus a few `enabled: true` is an
    # ALLOWLIST; default on plus a few `enabled: false` is a DENYLIST.
    mcp_request = claude_request(
        [{"role": "user", "content": task}], max_tokens=400,
        tools=[server_search,
               {"type": "mcp_toolset", "mcp_server_name": "workshop",
                "default_config": {"enabled": False},
                "configs": {"parts_search": {"enabled": True},
                            "workorders_get": {"enabled": True},
                            "payments_refund_preview": {"enabled": True, "defer_loading": True}}}],
        extra={"claude": {"betas": ["mcp-client-2025-11-20"],
                          "mcp_servers": [{"type": "url", "name": "workshop",
                                           "url": "https://mcp.example.com/workshop"}]}})
    show.data({key: mcp_request[key] for key in ("betas", "mcp_servers", "tools")},
              "An allowlist on an MCP toolset (shown, not sent: it needs a reachable MCP server)")
    # Claude Code applies the same idea to the MCP servers you connect to it,
    # with no code from you: tool search is on by default there. One
    # environment variable changes that:
    show.table([["(unset) or true", "MCP tools are deferred and discovered on demand (the default)"],
                ["auto", "load upfront while definitions stay under 10% of the context window; defer at 10% or more"],
                ["auto:N", "the same with your own percentage, for example auto:5"],
                ["false", "load every MCP tool upfront"]],
               ["ENABLE_TOOL_SEARCH (Claude Code)", "effect"])

    # ------------------------------------------------------------------ 6 --
    show.step("6. Keep the tools list stable: it is the front of the cached prefix")
    # Prompt caching (lesson 1.7) lets the API reuse the start of a prompt it
    # has already processed, at a fraction of the input price. It is a PREFIX
    # match and tools are rendered first. So: add a tool, remove one, reorder
    # them or edit one description mid-conversation, and nothing after that
    # point can be read from the cache: system prompt and history included.
    # No error tells you. The bill does.
    # The array below is the Claude form from step 4: search tool, core, and
    # every other tool with defer_loading. On Claude it is sent unchanged on
    # every turn. (The local-model harness of step 4 did grow its list; a local
    # model has no prompt cache you pay for, so nothing is lost there.)
    sent_every_turn = with_deferral(FIND_TOOLS, consolidated, CORE)
    baseline = fingerprint(sent_every_turn)
    extra_tool = dict(by_service["notify"][0], name="notify_send_postcard")
    edited = [dict(tool, description=tool["description"] + " ") if tool["name"] == "workorders_get" else tool
              for tool in sent_every_turn]
    variants = [
        ["turn 1", sent_every_turn],
        ["turn 2, after find_tools discovered more tools", sent_every_turn],
        ["a tool appended mid-conversation", sent_every_turn + [extra_tool]],
        ["same tools, sorted differently", sorted(sent_every_turn, key=lambda tool: tool["name"])],
        ["one space added to one description", edited],
    ]
    show.table([[label, fingerprint(tools), "same" if fingerprint(tools) == baseline else "CHANGED"]
                for label, tools in variants], ["tools array sent", "fingerprint", "prefix"])
    show.say("""
        Row 2 is the reason tool search and caching work together. A discovery does not
        touch the tools array: it arrives inside the conversation as a tool_reference
        block, and the conversation only ever grows at its end. The prefix is untouched.
    """)
    # Practical rules that follow:
    #   * Build the list the same way every time: fixed order, no dict or set
    #     whose order can vary, no timestamp or user name inside a description.
    #   * To cache the tools, put cache_control on a tool that is LOADED (not
    #     deferred); in this lesson's order that is the last core tool. The
    #     API keeps deferred tools out of the prompt prefix, and a deferred
    #     tool cannot carry cache_control at all (HTTP 400):
    misplaced = [dict(tool, cache_control={"type": "ephemeral"}) if tool["name"] == "payments_refund" else tool
                 for tool in sent_every_turn]
    show.value("breakpoint on a deferred tool", deferral_problem(misplaced))
    #   * MCP servers are asked to help: the 2026-07-28 revision of the
    #     specification says a server SHOULD return tools/list in a
    #     deterministic order, for exactly this reason.
    #   * When YOUR APPLICATION must change the set mid-conversation (a mode
    #     switch, a revoked capability), that is a different, beta feature
    #     ("mid-conversation tool changes"); check the current documentation.

    # ------------------------------------------------------------------ 7 --
    show.step("7. Parallel tool use: independent calls in one reply, answered in one message")
    # By default Claude may put SEVERAL tool_use blocks in one reply when the
    # lookups do not depend on each other, and a local model may too. That saves
    # whole round trips: one request instead of two, and your code can run the
    # tools at the same time.
    two_tools = [tool for tool in consolidated if tool["name"] in ("workorders_get", "parts_search")]
    question = "Look up work order WO-1042 and, at the same time, search the parts catalogue for a chain."
    recorded = [tool_call("workorders_get", order_id="WO-1042"),
                tool_call("parts_search", query="chain", mode="keyword")]
    history = [{"role": "user", "content": question}]
    reply = ask(history, system=PARALLEL_SYSTEM, tools=two_tools, max_tokens=200, temperature=0, offline=recorded)
    if not isinstance(reply, str):
        show.reply(reply)
    if isinstance(reply, str) or len(reply.tool_uses) < 2:
        # Whether a model batches its calls is its decision. So that the rest of
        # the step always has two calls to work with, fall back to a recorded reply.
        show.note("This reply does not hold two tool calls. Continuing with a RECORDED reply that "
                  "has two (illustrative).")
        reply = chat(history, tools=two_tools, offline=recorded, provider="offline")
        show.reply(reply, label="recorded reply")
    history.append(reply.as_message())
    calls = reply.tool_uses

    # How the calls run is YOUR decision; the API prescribes no order. Read-only
    # lookups are safe to run together. A thread pool starts them all and
    # `map` hands the results back in the order of the calls.
    started = time.perf_counter()
    one_by_one = [slow_tool(call) for call in calls]
    sequential_seconds = time.perf_counter() - started
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        results = list(pool.map(slow_tool, calls))
    parallel_seconds = time.perf_counter() - started
    # Clock readings jitter by a few milliseconds; round them to whole tool
    # delays so the printed figures are the same on every run.
    sequential_seconds, parallel_seconds = (round(s / TOOL_DELAY) * TOOL_DELAY
                                            for s in (sequential_seconds, parallel_seconds))
    show.value("one after another", f"{sequential_seconds:.2f} s for {len(one_by_one)} tools of {TOOL_DELAY} s each")
    show.value("at the same time", f"{parallel_seconds:.2f} s")

    # The answer has a fixed shape: ALL results in ONE user message.
    right = [{"role": "user", "content": results}]
    wrong = [{"role": "user", "content": [result]} for result in results]
    show.value("one message, all results", "; ".join(answer_shape_problems(calls, right)) or "ok")
    show.value("one message per result", "; ".join(answer_shape_problems(calls, wrong)) or "ok")
    # The second form is the commonest mistake, and it has a quiet effect that
    # the documentation points out: a history in which results arrive one
    # message at a time teaches the model to stop batching its calls.
    history += right
    final = ask(history, system=PARALLEL_SYSTEM, tools=two_tools, max_tokens=200, temperature=0,
                offline="WO-1042 is a gravel bike waiting for parts, and the 11-speed chain it needs is "
                        "in stock (12 on the shelf, 27.90 EUR).")
    if isinstance(final, str):
        show.note(f"No usable final answer this time ({final}).")
    else:
        show.reply(final, label="final answer")
    show.say("""
        DEPENDENT calls stay sequential. "Find the customer's open work order, then book a
        slot for it" cannot be one batch: the second call needs the id the first returns.
        A model that batches them has to guess the id. Say so in the system prompt
        (batch only calls that do not depend on each other), and if a batched call fails
        because its prerequisite was missing, return it as an error result (never leave
        it unanswered): the model can then reissue it on the next turn.
    """)
    # To switch batching off (a tool with side effects where order matters),
    # the flag lives INSIDE tool_choice, not at the top of the request. With
    # "auto" it means: at most one tool call per reply.
    off = claude_request(history, tools=two_tools,
                         extra={"claude": {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}})
    show.data(off["tool_choice"], "tool_choice that limits Claude to one call per reply")
    # Two more levers on the NUMBER of calls, both Claude-only: a lower `effort`
    # leads to fewer, more consolidated tool calls (lesson 1.3), and programmatic
    # tool calling lets Claude write a script that chains many calls inside the
    # code execution sandbox so only the final output enters the context. Reach
    # for the second when chains are long or intermediate results are large.
    show.note("Lesson 14.5 plans calls that depend on each other: which may run together, "
              "the critical path, and a timed-out call answered as an error result.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Measure the set: one routing check, before and after")
    # A tool set is prompt text, so treat a change to it like a prompt change:
    # measure it. Twelve labelled questions, each with the tool the team expects.
    # "twin" below means the model picked a duplicate of the expected tool: the
    # request was served, by luck, through a tool your logs and gates may not cover.
    twins: dict[str, set] = {}
    for pair in overlaps(CATALOG):
        if pair["kind"] == "twins":
            twins.setdefault(pair["a"], set()).add(pair["b"])
            twins.setdefault(pair["b"], set()).add(pair["a"])
    replay = provider == "offline"
    if provider == "claude":
        tokens = (tokens_of(CATALOG) + tokens_of(consolidated)) * len(CASES)
        cost = pricing.cost_usd(price_model, input_tokens=tokens)
        replay = not show.confirm(f"Run the routing check on Claude? {2 * len(CASES)} small requests, "
                                  f"about ${cost:.2f} at list price.")
    if replay:
        show.note("RECORDED picks from 04_routing_cases.json, written by hand to show how a result is "
                  "read. Illustrative, not a measurement of any model.")
    else:
        show.note(f"Asking the model {2 * len(CASES)} short questions (each run: one question, one tool pick)...")
    before = routing_check(CATALOG, "expect_before", "recorded_before", twins, replay)
    after = routing_check(consolidated, "expect_after", "recorded_after", {}, replay)
    for label, result in ((f"original set, {len(CATALOG)} tools", before),
                          (f"consolidated set, {len(consolidated)} tools", after)):
        print(f"\n  {label}:")
        show.table(result["rows"], ["case", "tool picked", "verdict", "expected"])
    for label, result in (("original", before), ("consolidated", after)):
        counts = result["counts"]
        show.value(label, f"{counts['correct']} of {len(CASES)} correct, {counts['twin']} via a twin, "
                          f"{counts['wrong']} wrong")
    if any("(not in the set)" in row[1] for row in before["rows"] + after["rows"]):
        show.note("'(not in the set)': the model asked for a tool that was not in the request. It "
                  "invented a plausible name from the pattern of the others.")
    # The lesson does not know in advance which set wins on YOUR model, so it
    # reads the result instead of assuming it.
    gain = after["counts"]["correct"] - before["counts"]["correct"]
    if gain > 0:
        show.say(f"On this run the consolidated set routed {gain} more of the {len(CASES)} questions correctly.")
    elif gain == 0:
        show.say("On this run the two sets scored the same. The consolidated one does it with fewer "
                 "tools and fewer tokens.")
    else:
        show.say(f"""
            On this run the consolidated set did WORSE, by {-gain}. That is a result, not a fault
            in the lesson. A merged tool asks the model to choose an action as well as a tool,
            and a small model can find that harder than a tool whose name says it all. This
            is exactly why the check exists: you find out before your users do, and you
            decide with evidence whether to improve the merged description, keep those tools
            apart, or use a stronger model.
        """)
    show.say("""
        How to read a routing check. It scores the FIRST tool the model reaches for.
        Count first, then read the misses one by one: each names two tools the model
        could not tell apart, which is your next description to fix. A miss that appears
        in both runs has another cause than the one you fixed. And twelve questions
        asked once is a smoke test: a difference of one or two cases can be chance.
        Module 7 turns this into a proper evaluation (more cases, repeated runs, a pass
        mark).
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. A fuller check: call lists, argument formats, repeated runs")
    show.say(f"""
        The check grown up, on the consolidated set: {len(TRIALS["cases"])} questions, each with the LIST
        of calls expected, three trials each. Two variants are compared: a = the set as it
        is, b = the same set plus input_examples (filled-in sample inputs on the tool
        definition) for {len(TRIALS["input_examples"])} tools that take a date, a time or an id.
    """)
    # Each example must be valid against input_schema. Validate them yourself:
    # the API usually answers an invalid one with a 400, but in some cases (a
    # schema with a `pattern`) it skips the check and the model sees it. The
    # example dropped below would get past the API anyway: the schema says only
    # "string", so it is OUR format rule that catches it.
    kept, dropped = {}, []
    for name, examples in TRIALS["input_examples"].items():
        schema = next(tool["input_schema"] for tool in consolidated if tool["name"] == name)
        for number, example in enumerate(examples, 1):
            problems = argument_problems(example, schema)
            if problems:
                dropped.append(f"{name} example {number}: {problems[0]}")
            else:
                kept.setdefault(name, []).append(example)
    with_examples = [dict(tool, input_examples=kept[tool["name"]]) if tool["name"] in kept else tool
                     for tool in consolidated]
    total = sum(len(examples) for examples in TRIALS["input_examples"].values())
    show.value("input_examples checked", f"{total - len(dropped)} of {total} pass; dropped: {'; '.join(dropped) or 'none'}")
    show.note("RECORDED trials from 04_routing_trials.json, written by hand to show how a result is read. "
              "Illustrative, not a measurement of any model.")
    a = run_trials(consolidated, "a")
    b = run_trials(with_examples, "b")
    # Each symptom points at a different fix, so record the symptom, not pass/fail.
    # strict: true (lesson 4.1) holds inputs to the SCHEMA: it rules out quantity="two",
    # but "tomorrow" is still a string. To have strict mode enforce a date as
    # well, declare it in the schema: {"type": "string", "format": "date"}.
    remedy = {"wrong tool": "sharpen both descriptions (WHEN to use each); merge twins",
              "extra calls": "description: say what one call returns",
              "missing call": "system prompt: ask for every lookup needed (step 7)",
              "bad argument": "state the format; input_examples; strict: true for types",
              "no call": "duplicate names? vague schema? is the tool loaded?"}
    count = {label: Counter(s for trials in run["symptoms"].values() for s in trials)
             for label, run in (("a", a), ("b", b))}
    show.table([[symptom, count["a"][symptom], count["b"][symptom], fix] for symptom, fix in remedy.items()
                if count["a"][symptom] or count["b"][symptom]],
               ["symptom", "a: trials", "b: trials", "what to change"])
    misses = sorted(set(a["details"]) | set(b["details"]), key=lambda key: (key[1], key[0], key[2]))
    show.table([[case_id, symptom, detail[:44], a["details"][(symptom, case_id, detail)] or "",
                 b["details"][(symptom, case_id, detail)] or ""] for symptom, case_id, detail in misses],
               ["case", "symptom", "detail", "a", "b"])
    # Is b better? Paired by case with a bootstrap interval (lesson 7.3), at
    # step 8's size and at the full size.
    rng = random.Random(44)
    case_ids = [case["id"] for case in TRIALS["cases"]]
    rows = []
    for label, ids, trials in (("12 cases x 1 trial (step 8's size)", case_ids[:12], 1),
                               (f"{len(case_ids)} cases x 3 trials", case_ids, 3)):
        diff, low, high = paired_interval(a["symptoms"], b["symptoms"], ids, trials, rng)
        rates = [sum(run["symptoms"][cid][:trials].count("pass") for cid in ids) / (len(ids) * trials)
                 for run in (a, b)]
        verdict = "b is better" if low > 0 else "b is worse" if high < 0 else "cannot tell"
        rows.append([label, f"{100 * rates[0]:.0f}%", f"{100 * rates[1]:.0f}%", f"{100 * diff:+.1f}",
                     f"{100 * low:+.1f} .. {100 * high:+.1f}", verdict])
    show.table(rows, ["design", "a passes", "b passes", "diff (points)", "95% interval", "verdict"])
    show.say("""
        Read the misses before the totals. In this recording bad arguments fall from 10
        trials to 3, and every one that went away was on a tool that got examples. R11 picks
        the wrong tool three times of three in both, and neither tool in that mix-up has an
        example: start with the two descriptions. The extra and missing calls are as frequent
        in b as in a.
    """)
    show.say("""
        Now the totals. The small design says b is one case WORSE. That case is R01, which
        fails one trial in three in BOTH variants; b just failed it first. The interval
        reaches zero, so: cannot tell. Repeats expose that kind of chance, but they would not
        rescue those 12 questions: none of them has a format problem, so they cannot show
        this fix at all. The added questions can. Even so the gain comes from four of them
        (R13, R14, R15, R20): add more of that kind before you lean on the number.
    """)
    show.say("""
        What the check does not see: a value that is well formed and wrong. R07's recorded
        calls fill in the reason "repair is late", which the question never says, and they
        pass. Where a value matters, put the expected value in the case too.
    """)
    # Examples cost input tokens whenever the tool is loaded: the documentation
    # says about 100 per example with a few flat values, about 200 with nested
    # objects. A deferred tool's examples arrive with it when tool search finds it.
    show.data({"name": "calendar_find_slot", "input_examples": kept["calendar_find_slot"]},
              "the new field on one definition (shown, not sent)")
    # Lesson 13.2 grades whole agent runs: pass@k, outcome and path, and
    # infrastructure noise told apart from a real regression.

    show.takeaways([
        "Fewer, clearer, namespaced tools beat a long list. Start with the smallest set that covers "
        "real tasks and add a tool only for a confirmed gap.",
        "Count what your loaded definitions cost: the model reads them, and you pay for them, "
        "on every request.",
        "Overlap has two fixes: sharpen the descriptions when both tools are needed, consolidate "
        "into one tool with an action or mode when they do one job. Do not merge across a gate.",
        "Past about ten tools, keep a small core loaded and defer the rest behind tool search. "
        "defer_loading keeps a definition out of the context, not out of the request.",
        "Keep the tools array byte-for-byte stable and in a fixed order: it is the front of the "
        "cached prefix. Tool search discovers tools without touching it.",
        "Run independent calls in parallel and answer them all in one user message; dependent "
        "calls stay sequential.",
        "Treat the tool set like a prompt: a labelled routing check before and after every change. "
        "Grade the whole call list and the form of every argument, repeat the runs, and call a one-case difference "
        "'cannot tell'.",
    ])

    # TRY THIS
    # --------
    # 1. In step 4 change the scripted pattern (or, on a model, the task) so the
    #    search uses '^payments_'. More tools load than the task needs: compare
    #    the last row of the token table. A broad search is a small bloat of its own.
    # 2. Add "notify_list_sent" to REMOVED and run with --offline. Nothing in the
    #    routing check notices, because no case needs it. Then add a case to
    #    04_routing_cases.json that does. A gap only shows where you look.
    # 3. Undo one fix: empty the SHARPENED dictionary and run on your local
    #    model. Step 3 reports the look-alike pair again; does case R08 change?
    # 4. In step 7 raise TOOL_DELAY to 1.0 and add a third call to `recorded`.
    #    Sequential time grows with every call; parallel time barely moves.
    # 5. In 04_routing_trials.json fix the third calendar_find_slot example
    #    ('next Tuesday' -> '2026-03-17') and run again: step 9 keeps all
    #    seven. Then change one 'b' trial of R13 back to 'tomorrow' and watch
    #    the interval of the 30 x 3 row move.


if __name__ == "__main__":
    run_lesson(main)
