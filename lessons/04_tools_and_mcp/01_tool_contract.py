"""
Lesson 4.1: A tool is a contract - name, description and input schema

WHAT YOU WILL LEARN
-------------------
* The model never runs a tool. It reads three things you wrote (a name, a
  description and an input schema) and replies with a REQUEST to call the tool.
  Those three things are the whole interface between the model and your code.
* How to write each of the three so the tool is called at the right moment with
  usable arguments, and how to keep two similar tools apart.
* Two small checks to run before a definition ships: a linter for the definition
  and a validator for the arguments a model sends.
* What the Claude API adds on top (`input_examples`, `strict`, `tool_choice`), and
  why the newest models no longer let you force a tool call.

WHY IT MATTERS
--------------
When an assistant "has access to the order system", what it really has is a few
paragraphs of text describing that system. If the text is vague, the assistant
calls the wrong tool, makes up a value the schema demanded, or answers from
memory and never looks anything up. Customers see that as a wrong answer given
with confidence. The Claude documentation calls the tool description by far
the most important factor in tool performance, so the first fix is usually to
rewrite the tool definition, not to swap the model or grow the system prompt.
That fix is cheap, and a product manager can review it, because it is plain
language.

HOW TO RUN
----------
    python run.py 4.1                    the local model chooses the tools
    python run.py 4.1 --offline          scripted replies, the same every run
    python run.py 4.1 --provider claude  Claude chooses; strict and input_examples take effect

WORDS USED
----------
tool definition  the text you send: {"name", "description", "input_schema"}
tool_use         the content block in which the model ASKS for a tool call
tool_result      the content block in which YOUR code sends the tool's output (or an error) back
input schema     a JSON Schema: the names, types and allowed values of the arguments
enum             a schema keyword listing the only values a field may take
routing          the model's choice of which tool (if any) fits the question
linter           a small program that checks a text against a list of rules before it is used
harness         your code around the model: it runs the tools and enforces the rules
strict           a Claude API switch that makes tool arguments always fit the schema
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (Script, chat, claude_model, claude_request, current_provider,  # noqa: E402
                 estimate_tokens, pricing, run_lesson, show, tool_call)

DATA = Path(__file__).resolve().parent / "data"


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


# Two drafts of the SAME three capabilities of a bicycle workshop's service desk:
# read one work order, search the parts catalogue, search the customer policies.
# Open both files side by side. The code behind the tools would be the same for
# both drafts; what differs is the contract: the names, descriptions and schemas.
TOOLS_V1 = load("01_workshop_tools_v1.json")["tools"]     # get_data, search, find
TOOLS_V2 = load("01_workshop_tools_v2.json")["tools"]     # workorders_get, parts_search, policies_search
EXAMPLE_INPUTS = load("01_recorded_tool_inputs.json")["inputs"]

# The same system prompt is used with both drafts, so that any difference in
# behaviour comes from the tool definitions and from nothing else.
SYSTEM = ("You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. Look facts up "
          "with the tools. Never answer a question about an order, a part or a policy from memory.")


# --------------------------------------------------------------------------- #
# CHECK 1: validate the ARGUMENTS a model sent, before running anything
# --------------------------------------------------------------------------- #

# JSON Schema type name -> the Python type that json.loads() produces for it.
JSON_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool,
              "integer": int, "number": (int, float), "null": type(None)}


def validate_input(schema: dict, value, where: str = "input") -> list[str]:
    """Compare a value with a JSON Schema. Returns a list of problems in plain
    words; an empty list means the value is acceptable.

    It covers the four keywords the tools in this lesson rely on: `type`,
    `required`, `enum` and `additionalProperties: false`, and it follows nested
    objects and arrays. A product would use a full validator (the `jsonschema`
    package, or a pydantic model); this one is short enough to read in a minute
    and shows there is no magic in the idea."""
    wanted = schema.get("type")
    # `type` may also be a list such as ["string", "null"]; this short
    # validator does not check that form (a full validator does).
    if isinstance(wanted, str) and wanted in JSON_TYPES:
        fits = isinstance(value, JSON_TYPES[wanted])
        # A Python quirk: True and False also count as integers. JSON keeps
        # booleans and numbers apart, so we do too.
        if isinstance(value, bool) and wanted in ("integer", "number"):
            fits = False
        # JSON Schema counts a number with no fractional part (3.0) as an
        # integer; json.loads() turns it into a Python float, so allow that.
        if wanted == "integer" and isinstance(value, float) and value.is_integer():
            fits = True
        if not fits:
            return [f"{where}: expected {wanted}, got {json.dumps(value)}"]
    problems: list[str] = []
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{where}: {json.dumps(value)} is not one of {schema['enum']}")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                problems.append(f"{where}: required field '{name}' is missing")
        for name, item in value.items():
            if name in properties:
                problems += validate_input(properties[name], item, f"{where}.{name}")
            elif schema.get("additionalProperties") is False:
                # "additionalProperties": false means: no fields except the listed ones.
                problems.append(f"{where}: field '{name}' is not in the schema")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value):
            problems += validate_input(schema["items"], item, f"{where}[{index}]")
    return problems


# Schema keywords that `strict: true` does not accept (the documented list of
# unsupported numeric and string constraints). Put such limits in the property's
# description and check them in your own code instead. (Some SDK helpers that
# build a schema from a Python type, such as messages.parse(), move these
# keywords into the description for you; a hand-written dict like the ones
# here is sent as it is.)
STRICT_UNSUPPORTED = ("minimum", "maximum", "multipleOf", "minLength", "maxLength")


def strict_problems(schema: dict, where: str = "input_schema") -> list[str]:
    """What to fix in a schema before adding `strict: true` to its tool. Two
    documented rules are checked: every object must say
    "additionalProperties": false, and the keywords above must be absent.
    (Recursive schemas are not supported either; that is not checked here.)"""
    problems = []
    if schema.get("type") == "object" and schema.get("additionalProperties") is not False:
        problems.append(f"{where}: additionalProperties must be false")
    problems += [f"{where}: keyword '{key}' is not supported" for key in STRICT_UNSUPPORTED if key in schema]
    for name, sub_schema in schema.get("properties", {}).items():
        problems += strict_problems(sub_schema, f"{where}.{name}")
    if isinstance(schema.get("items"), dict):
        problems += strict_problems(schema["items"], f"{where}[]")
    return problems


# --------------------------------------------------------------------------- #
# CHECK 2: lint the DEFINITION, before any model sees it
# --------------------------------------------------------------------------- #

NAME_RULE = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")      # the pattern the Claude API enforces
VAGUE_NAMES = ("get", "get_data", "search", "find", "lookup", "query", "run", "process", "handle")
WHEN_CUES = ("use it when", "call it when", "use this tool when", "call this tool when")
WHEN_NOT_CUES = ("do not use", "do not call", "never use", "never call")
CLOSED_SET_NAMES = ("status", "category", "type", "mode", "action", "unit", "priority", "detail")
REASONING_NAMES = ("reasoning", "thinking", "thoughts", "chain_of_thought", "step_by_step")


def lint_tool(tool: dict) -> dict:
    """Run the checklist on one tool definition. Returns {check name: True, False,
    or None when the check does not apply}.

    Most of these checks are HEURISTICS: they look for the signs of a good
    definition (a sentence that starts "Use it when"), not for its truth. A linter
    catches the lazy definition. Whether a careful one routes correctly can only
    be found out by asking real questions (step 4)."""
    name = tool.get("name", "")
    description = tool.get("description", "")
    lowered = description.lower()
    schema = tool.get("input_schema", {})
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    results = {}

    # NAME. The API rejects a name outside this pattern: letters, digits, "_" and
    # "-" only, at most 128 characters. No spaces, no dots.
    results["name fits the API pattern"] = bool(NAME_RULE.fullmatch(name))

    # The name is the FIRST routing signal: it is the shortest summary of the
    # tool, and it is the word the model must write to make the call.
    # "search" says nothing about WHAT is searched. Name the resource and the
    # action (parts_search, workorders_get). When tools come from several
    # services, start with the service (github_list_prs, slack_send_message) so
    # that the set stays unambiguous as it grows.
    results["name says resource + action"] = ("_" in name or "-" in name) and name not in VAGUE_NAMES

    # DESCRIPTION. This is the most important part of the contract. The
    # documentation asks for at least three or four sentences covering: what the
    # tool does, when to use it, when NOT to use it, what the parameters mean,
    # and limits such as what it does not return.
    sentences = [part for part in re.split(r"[.!?](?:\s+|$)", description) if part.strip()]
    results["description has 3+ sentences"] = len(sentences) >= 3

    # Be PRESCRIPTIVE: "Use it when the customer asks ..." is a trigger the model
    # can match against the conversation. A bare statement of what the tool does
    # ("Gets data.") leaves the decision to guesswork. The API reference adds
    # that recent Claude Opus models reach for tools more conservatively, so a
    # stated trigger raises the chance that the tool is called when it should be.
    results["description says when to call"] = any(cue in lowered for cue in WHEN_CUES)

    # The exclusion sentence. "Do not use it for X: call other_tool" is what lets
    # the model choose between two tools that look alike (see neighbours() below).
    results["description says when NOT to"] = any(cue in lowered for cue in WHEN_NOT_CUES)

    # SCHEMA. Each property's description is the only place to explain a format
    # ("WO- followed by four digits, for example WO-1042") or where the value
    # comes from. An undescribed "id" invites any id the model has seen.
    results["every property is described"] = all(prop.get("description") for prop in properties.values())

    # `required` is for what the call cannot work without. Everything else is
    # optional, with the default stated in its description. If EVERY field is
    # required, the model must send a value even when the user never gave one,
    # so it invents one. (A tool with a single property is exempt.)
    results["required is kept minimal"] = set(required) <= set(properties) and (
        len(properties) < 2 or len(required) < len(properties))

    # A field with a closed set of values (a status, a category) should list
    # them with `enum`. Free text gets you "open", "Open", "in progress",
    # "waiting" ... and your code has to guess what was meant. The linter can
    # only go by the field's name here, so treat a failure as a question to ask.
    results["closed sets use enum"] = not any(
        prop_name in CLOSED_SET_NAMES and prop.get("type") == "string" and "enum" not in prop
        for prop_name, prop in properties.items())

    # Do not add a parameter that asks the model for its reasoning or its
    # step-by-step thinking: the Claude documentation warns that it can lead to
    # a refusal (reason "reasoning_extraction"). If you want to log WHY a call
    # was made, ask for a short explanation or the supporting evidence instead.
    results["no 'reasoning' parameter"] = not any(prop_name in REASONING_NAMES for prop_name in properties)

    # The last two checks apply only to the Claude-only keys taught in step 5.
    results["strict: schema is ready"] = None
    if tool.get("strict"):
        results["strict: schema is ready"] = not strict_problems(schema)
    results["input_examples fit the schema"] = None
    if "input_examples" in tool:
        results["input_examples fit the schema"] = all(
            not validate_input(schema, example) for example in tool["input_examples"])
    return results


OUTCOME_WORDS = {True: "ok", False: "FAIL", None: "-"}


def signature(tool: dict) -> tuple:
    """The shape of a call as the model sees it: the required argument names and types."""
    schema = tool.get("input_schema", {})
    properties = schema.get("properties", {})
    return tuple(sorted((name, properties.get(name, {}).get("type")) for name in schema.get("required", [])))


def neighbours(tools: list[dict]) -> list[tuple[str, str]]:
    """THE NEIGHBOUR TEST. Two tools with the same signature (here: both take one
    required `query` string) cannot be told apart by their schemas. Only the
    names and the descriptions separate them, so each needs a sentence that says
    when NOT to use it and which tool to call instead."""
    pairs = []
    for index, first in enumerate(tools):
        for second in tools[index + 1:]:
            if signature(first) == signature(second):
                pairs.append((first["name"], second["name"]))
    return pairs


def show_lint(label: str, tools: list[dict]) -> None:
    """Print the checklist as a table (one column per tool) and the neighbour test."""
    reports = {tool["name"]: lint_tool(tool) for tool in tools}
    rows = []
    for check in lint_tool(tools[0]):             # the check names, in order (same for every tool)
        outcomes = [reports[name][check] for name in reports]
        if any(outcome is not None for outcome in outcomes):      # leave out checks that apply to no tool
            rows.append([check] + [OUTCOME_WORDS[outcome] for outcome in outcomes])
    show.table(rows, ["check (" + label + ")"] + list(reports))
    for name, report in reports.items():
        failed = sum(1 for outcome in report.values() if outcome is False)
        applied = sum(1 for outcome in report.values() if outcome is not None)
        show.value(name, f"{failed} of {applied} checks failed")
    for first, second in neighbours(tools):
        told_apart = all(lint_tool(tool)["description says when NOT to"]
                         for tool in tools if tool["name"] in (first, second))
        show.note(f"Neighbours: {first} and {second} take the same arguments. "
                  + ("Each description says when not to use it: ok." if told_apart else
                     "At least one of them does not say when NOT to use it, so the model has to guess: FAIL."))


# --------------------------------------------------------------------------- #
# The routing experiment (step 4)
# --------------------------------------------------------------------------- #

# Three questions, each with exactly one sensible first tool. `right_tool` names
# it in both drafts. `recorded` is the reply the offline back end plays back: an
# illustration of typical behaviour, written for this lesson, NOT a measurement.
ROUTING_CASES = [
    {"question": "What is the status of work order WO-1042?",
     "right_tool": {"v1": "get_data", "v2": "workorders_get"},
     "recorded": {"v1": tool_call("get_data", id="WO-1042", status="open", customer_email="customer@example.com"),
                  "v2": tool_call("workorders_get", order_id="WO-1042")}},
    {"question": "Do you have an 11-speed chain in stock?",
     "right_tool": {"v1": "search", "v2": "parts_search"},
     "recorded": {"v1": tool_call("find", query="11-speed chain in stock", customer_email="unknown"),
                  "v2": tool_call("parts_search", query="11-speed chain", in_stock_only=True)}},
    {"question": "How long is the warranty on a repair?",
     "right_tool": {"v1": "find", "v2": "policies_search"},
     "recorded": {"v1": "Repairs normally come with a 12-month warranty on parts and labour.",
                  "v2": tool_call("policies_search", query="warranty on repairs")}},
]

# In none of the three questions does the customer give an e-mail address or a
# status value. A call that carries one of these fields carries FILLER: a value
# the model invented, or an empty placeholder it sent because the schema
# demanded something. Either way the tool receives junk.
NOBODY_SAID = ("customer_email", "status")


def judge_call(reply, tools: list[dict], right_tool: str) -> dict:
    """Check ONE model reply the way a harness should before it runs a tool:
    did a call come back, does the tool exist, do the arguments fit its schema,
    and did the reply end normally (stop_reason)?"""
    verdict = {"called": "(no tool call)", "right": False, "valid": None, "filler": [], "problems": []}
    if not reply.tool_uses:
        verdict["problems"].append("replied in text and called no tool")
        return verdict
    call = reply.tool_uses[0]             # judge the first call; a reply may hold several
    call_input = call.get("input") or {}
    verdict["called"] = call["name"]
    verdict["right"] = call["name"] == right_tool
    definitions = {tool["name"]: tool for tool in tools}
    if call["name"] not in definitions:
        verdict["problems"].append(f"'{call['name']}' is not one of the tools that were offered")
    else:
        verdict["problems"] += validate_input(definitions[call["name"]]["input_schema"], call_input)
    if reply.stop_reason == "max_tokens":
        # A reply cut off by the length limit can carry half-written arguments
        # that still look like a complete object. Never run such a call.
        verdict["problems"].append("the reply was cut off by max_tokens; the arguments may be incomplete")
    elif reply.stop_reason == "refusal":
        # On Claude a declined request ends with stop_reason "refusal", which can
        # also cut a tool_use block off mid-input. Never run that turn's tools.
        verdict["problems"].append("the reply ended in a refusal; do not run its tool calls")
    verdict["valid"] = not verdict["problems"]
    if isinstance(call_input, dict):          # a misbehaving model may send something else
        verdict["filler"] = [f"{field}={json.dumps(call_input[field])}"
                             for field in sorted(call_input) if field in NOBODY_SAID]
    return verdict


def run_routing(version: str, tools: list[dict], max_tokens: int, provider: str | None = None) -> dict:
    """Ask the three questions with one draft of the tools and print what came back.
    provider="offline" plays the recorded replies instead of asking a model."""
    rows, remarks, score = [], [], {"right": 0, "valid": 0, "filler": 0}
    for number, case in enumerate(ROUTING_CASES, 1):
        reply = chat([{"role": "user", "content": case["question"]}], system=SYSTEM, tools=tools,
                     max_tokens=max_tokens, offline=case["recorded"][version], provider=provider)
        verdict = judge_call(reply, tools, case["right_tool"][version])
        if verdict["right"]:
            score["right"] += 1
        if verdict["valid"]:
            score["valid"] += 1
        if verdict["filler"]:
            score["filler"] += 1
        rows.append([f"Q{number}", verdict["called"], "yes" if verdict["right"] else "NO",
                     {True: "valid", False: "INVALID", None: "-"}[verdict["valid"]],
                     len(verdict["filler"]) or "-"])
        remarks += [f"{version} Q{number}: {problem}" for problem in verdict["problems"]]
        if verdict["filler"]:
            remarks.append(f"{version} Q{number} had to fill in what nobody supplied: " + ", ".join(verdict["filler"]))
    show.table(rows, [f"{version} tools", "tool called", "right tool", "arguments", "filler fields"])
    for remark in remarks:
        show.note(remark)
    return score


# --------------------------------------------------------------------------- #
# Claude-only keys and tool_choice (steps 5 and 6)
# --------------------------------------------------------------------------- #

# Example inputs for two of the v2 tools. They show the FORMAT of an order id and
# a SKU, and that optional fields are sometimes present and sometimes left out.
INPUT_EXAMPLES = {
    "workorders_get": [{"order_id": "WO-1042"}, {"order_id": "WO-1044", "detail": "full"}],
    "parts_search": [{"query": "rear derailleur 11-speed"},
                     {"query": "DR-CH-011", "in_stock_only": True},
                     {"query": "brake pads", "category": "brakes"}],
}


def claude_ready(tools: list[dict]) -> list[dict]:
    """Add the two Claude-only keys to copies of the definitions."""
    ready = []
    for tool in tools:
        tool = dict(tool, strict=True)                    # a copy: the originals stay untouched
        if tool["name"] in INPUT_EXAMPLES:
            tool["input_examples"] = INPUT_EXAMPLES[tool["name"]]
        ready.append(tool)
    return ready


# Model ids that answer 400 to a forced tool_choice ("any" or "tool"), and two
# that accept it. Copied on 2026-12-11 from the Claude API tool use reference.
# Lists like this go out of date with every release: check the current
# documentation, and treat a model id you do not know as "does not accept".
# Even where forcing is accepted it has a side effect: a forced call skips
# thinking (the reply starts with the tool_use block), and manual extended
# thinking (thinking type "enabled") does not allow forcing at all.
REJECTS_FORCED = ("claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5-1", "claude-mythos-5-1",
                  "claude-opus-5-5", "claude-sonnet-5-5")
ACCEPTS_FORCED_EXAMPLES = ("claude-opus-5", "claude-sonnet-5")

# The choice that works on every Claude model: the model decides ("auto"), and
# `disable_parallel_tool_use` limits the reply to at most ONE tool call. The
# other back ends ignore this field (the lab only forwards it to Claude).
AUTO_ONE_CALL = {"claude": {"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}}}


def tool_choice_for(model: str, tool_name: str) -> tuple[dict, str]:
    """The tool_choice to send when you need `tool_name` to be called, and what
    then makes sure that it really is."""
    if model in ACCEPTS_FORCED_EXAMPLES:
        return {"type": "tool", "name": tool_name}, "the API forces the call"
    return AUTO_ONE_CALL["claude"]["tool_choice"], "prompt + strict + your own check"


def ask_until_tool_call(question: str, tools: list[dict], wanted: str, max_tokens: int, offline):
    """`auto` does not guarantee a call, so the harness checks. If the reply holds
    no tool_use block, ask ONCE more, more firmly; then give up and say so.
    Returns the reply that holds a tool call, or None."""
    # State the expectation in the user message. With "auto" this instruction is
    # what steers the model towards the tool.
    messages = [{"role": "user", "content": f"{question}\nUse the {wanted} tool to answer."}]
    for attempt in (1, 2):
        reply = chat(messages, system=SYSTEM, tools=tools, max_tokens=max_tokens,
                     extra=AUTO_ONE_CALL, offline=offline)
        show.reply(reply, label=f"attempt {attempt}")
        if reply.tool_uses:
            return reply
        if attempt == 1:
            show.note("No tool_use block came back. Asking once more, with a firmer instruction.")
            if reply.content:
                messages.append(reply.as_message())       # keep the model's own turn in the history
            messages.append({"role": "user", "content": f"You answered without calling a tool. Call {wanted} "
                                                        "now, with the work order id from my question."})
    return None


def main() -> None:
    show.title("Lesson 4.1: A tool is a contract - name, description and input schema")
    provider = current_provider()
    # Claude models that think before answering spend part of max_tokens on that
    # thinking, so the limit is set higher on the claude back end.
    claude_max_tokens = 1000
    max_tokens = claude_max_tokens if provider == "claude" else 250

    # ------------------------------------------------------------------ 1 --
    show.step("1. What the model sees: three pieces of text")
    # A tool definition is DATA, not code. The model never receives your Python
    # function and never runs anything. It reads the definition, and when it
    # decides the tool would help it writes a `tool_use` block: the tool's name
    # plus an `input` object that should fit the schema. Your code runs the real
    # function and sends the result back (lesson 2.2 builds that loop; lesson 4.2
    # is about what to send back). So the definition is the WHOLE interface:
    # anything the model must know to use the tool well has to be written in it.
    show.data(TOOLS_V1[1], "The same capability, first draft")
    show.data(TOOLS_V2[1], "The same capability, second draft")
    # Definitions are not free. The API turns the tools into extra prompt text,
    # so each definition is paid for as input tokens on EVERY request that
    # carries it. The figures below are a rough local estimate (about four
    # characters per token), not a count from a model.
    for label, tools in (("first draft, 3 tools", TOOLS_V1), ("second draft, 3 tools", TOOLS_V2)):
        show.value(label, f"about {estimate_tokens(json.dumps(tools))} tokens per request (estimate)")
    show.say("""
        The second draft costs several times more tokens on every request. That is the
        price of a contract the model can act on; the rest of the lesson shows what it
        buys. Keeping a whole tool set small is lesson 4.4, and caching the definitions
        so that repeats cost less is lesson 1.7.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Lint the definition before a model ever sees it")
    # Each row of the table is one rule from lint_tool() above; the reason for
    # each rule is written next to it in that function.
    show_lint("first draft", TOOLS_V1)
    print()
    show_lint("second draft", TOOLS_V2)
    show.say("""
        If two neighbours need longer and longer descriptions to stay apart, stop
        adding sentences and MERGE them: one tool with a parameter that selects the
        mode, for example knowledge_search(source: "parts" | "policies", query). The
        choice then becomes an enum value, which a schema can check, instead of a
        choice between two tools, which it cannot. Fewer, more capable tools leave
        the model less to confuse.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Validate the arguments before running the tool")
    # A model's tool_use.input is model OUTPUT. Treat it like any other input
    # from outside your program: check it against the schema before you execute
    # anything, whichever model produced it. Without strict mode (step 5) any
    # model can send "2" where a number belongs or leave out a required field;
    # small models do it more often, and "rarely" still means it will happen in
    # production. The six inputs below are examples written for this lesson.
    definitions = {tool["name"]: tool for tool in TOOLS_V2}
    rows, reasons, first_rejection = [], [], None
    for sample in EXAMPLE_INPUTS:
        problems = validate_input(definitions[sample["tool"]]["input_schema"], sample["input"])
        rows.append([sample["label"], json.dumps(sample["input"]), "reject" if problems else "accept"])
        reasons += [f"{sample['label']} ({sample['tool']}): {problem}" for problem in problems]
        if problems and first_rejection is None:
            first_rejection = (sample, problems)
    show.table(rows, ["example", "input the model sent", "verdict"])
    for reason in reasons:
        show.note(reason)
    # What to do with a rejected call: do NOT run the tool, and do not crash.
    # Send the reasons back as a tool_result marked "is_error": true. The model
    # reads the error and typically tries again with corrected input, takes a
    # different approach, or asks the user for what is missing.
    sample, problems = first_rejection
    show.data({"type": "tool_result", "tool_use_id": "toolu_...", "is_error": True,
               "content": "Invalid input for " + sample["tool"] + ": " + "; ".join(problems)},
              "What the harness sends back for the first rejected call")
    show.say("""
        All four rejections are schema violations, which is exactly what strict: true
        on the Claude API prevents at the source (step 5). The last row shows the limit
        of any schema: WO-9999 has the right shape and names no real order. Only the
        tool itself can find that out and report it (lesson 4.2).
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Routing: the same three questions, two drafts of the tools")
    # ROUTING is the model's choice of tool. A schema that validates says nothing
    # about it: step 3 would accept a perfectly formed call to the WRONG tool.
    # So routing is tested with questions, not with a validator.
    for number, case in enumerate(ROUTING_CASES, 1):
        show.value(f"Q{number}", case["question"])
    # THE COST GATE. On Claude this step is six requests, and each may use all
    # of its max_tokens (thinking counts as output), so it can pass 0.10 USD.
    # The lab asks before spending that much. A "no", or nobody at the keyboard,
    # plays the recorded replies instead, exactly as the offline back end does.
    replay = False
    if provider == "claude":
        requests = 2 * len(ROUTING_CASES)
        input_tokens = sum(estimate_tokens(SYSTEM + json.dumps(tools) + case["question"])
                           for tools in (TOOLS_V1, TOOLS_V2) for case in ROUTING_CASES)
        price_model = claude_model() if claude_model() in pricing.MODELS else "claude-opus-5-5"
        cost = pricing.cost_usd(price_model, input_tokens=input_tokens, output_tokens=requests * max_tokens)
        replay = not show.confirm(f"Routing check on Claude: {requests} requests (3 questions x 2 drafts of "
                                  f"the tools), up to about ${cost:.2f} at list price - send it?")
    if provider == "offline":
        show.note("Offline, the replies below are a recorded illustration, not a measurement.")
    elif replay:
        show.note("Not sent. The replies below are the recorded illustration, not a measurement.")
    scores = {}
    for version, tools in (("v1", TOOLS_V1), ("v2", TOOLS_V2)):
        print()
        scores[version] = run_routing(version, tools, max_tokens, provider="offline" if replay else None)
    print()
    total = len(ROUTING_CASES)
    show.table([[version, f"{score['right']} of {total}", f"{score['valid']} of {total}",
                 f"{score['filler']} of {total}"] for version, score in scores.items()],
               ["tools", "right tool", "valid arguments", "calls carrying filler"])
    show.say("""
        In the first draft the model cannot know that "search" means parts and "find"
        means policies: the author knew and never wrote it down. A right choice there
        is a lucky guess. Where the schema requires customer_email and status, a call
        can only be made by inventing them or sending an empty placeholder. Notice
        that such filler still VALIDATES: the validator checks shape, not truth. The
        cure is in the contract: stop requiring what the caller cannot know.
    """)
    if provider == "ollama":
        show.note("A local model answered, so your table can differ from run to run. Three questions asked "
                  "once are an anecdote; lesson 7.1 turns this into a scored test set.")
    elif provider == "claude" and not replay:
        show.note("Three questions asked once are an anecdote, not an evaluation (lesson 7.1).")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Claude-only keys: input_examples and strict")
    # INPUT_EXAMPLES: an optional list of example inputs on the definition. Use it
    # when a format matters (WO-1042, a SKU) or the input is nested, and a
    # description alone leaves room for doubt. Descriptions come first; examples
    # support them. Each example must fit the tool's own schema: the API usually
    # answers 400 to one that does not, so check them yourself first. The
    # documentation puts the cost at about 100 input tokens per flat example and
    # about 200 for a nested one, on every request.
    #
    # STRICT: with "strict": true the API constrains the model's output while it
    # is being generated, so the tool name and the arguments fit the schema every
    # time: no missing required field, no value outside an enum, no "2" where a
    # number belongs. (The exceptions are a reply cut off by max_tokens and a
    # declined request, which is why judge_call() also checks stop_reason.) The schema
    # must set "additionalProperties": false on every object and avoid a few
    # keywords (see strict_problems above). A new schema is slower on its first
    # request, because it is compiled into a grammar; the compiled form is
    # cached for up to 24 hours after its last use.
    #
    # What strict does NOT promise: that the model calls a tool at all, that it
    # picks the right one, or that the values are true. Steps 3 and 4 still apply.
    ready = claude_ready(TOOLS_V2)
    rows = []
    for tool in ready:
        report = lint_tool(tool)
        rows.append([tool["name"], OUTCOME_WORDS[report["strict: schema is ready"]],
                     OUTCOME_WORDS[report["input_examples fit the schema"]]])
    show.table(rows, ["second draft + Claude keys", "strict: schema is ready", "input_examples fit the schema"])
    # Two things these checks refuse, shown here so that you see the checks fire.
    bad_example = {"order_id": "WO-1042", "detail": "everything"}
    show.note("An input example outside the enum is caught before the API sees it: "
              + "; ".join(validate_input(ready[0]["input_schema"], bad_example)))
    show.note("The first draft of get_data is not ready for strict: "
              + "; ".join(strict_problems(TOOLS_V1[0]["input_schema"])))

    wanted = "workorders_get"
    question = "Is work order WO-1042 ready for pickup?"
    request = claude_request([{"role": "user", "content": f"{question}\nUse the {wanted} tool to answer."}],
                             system=SYSTEM, tools=ready, max_tokens=claude_max_tokens, extra=AUTO_ONE_CALL)
    show.data({"model": request["model"], "max_tokens": request["max_tokens"],
               "tool_choice": request["tool_choice"], "tools": [request["tools"][0], "... two more tools ..."]},
              "The request for Claude (shortened; nothing is sent yet)")
    if provider == "claude":
        show.note("Step 6 sends exactly this request.")
    else:
        show.note("`strict` and `input_examples` are Claude API keys. The lab does not pass them on to a "
                  "local model, so on this back end your own validator is the only guarantee.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. tool_choice, and checking that a call came back")
    # `tool_choice` is a request field that says whether the model may, must or
    # must not call a tool. By default a single reply may hold several tool
    # calls. "disable_parallel_tool_use": true inside the tool_choice object
    # turns that off: with "auto" the reply holds AT MOST one call (or none);
    # with "any" or "tool" it holds EXACTLY one. (It is not a top-level request
    # field, and it means nothing with "none".)
    show.table([
        ['{"type": "auto"}', "the model decides; the default when tools are sent"],
        ['{"type": "any"}', "the model must call one of the tools (forced)"],
        ['{"type": "tool", "name": "workorders_get"}', "the model must call this tool (forced)"],
        ['{"type": "none"}', "the model may not call a tool"],
    ], ["tool_choice", "meaning"])
    # The two FORCED values are refused by the newest models: the request fails
    # with HTTP 400 and nothing is generated. That is a property of those
    # models, not a mistake in the request. What replaces forcing is three
    # things used together: "auto", an instruction in the prompt ("Use the ...
    # tool"), and strict: true to keep the guarantee about the arguments.
    # Because "auto" can still produce a plain text answer, the harness checks
    # that a tool_use block came back and asks again if it did not.
    models = [claude_model()]                     # the model this lab is configured to use
    for example in ("claude-opus-5-5", "claude-opus-5"):
        if example not in models:
            models.append(example)
    rows = []
    for model in models:
        choice, ensured_by = tool_choice_for(model, wanted)
        forcing = ("rejected (400)" if model in REJECTS_FORCED
                   else "accepted" if model in ACCEPTS_FORCED_EXAMPLES else "not in this list")
        rows.append([model, forcing, choice["type"], ensured_by])
    show.table(rows, ["model", "a forced choice is", "send type", "what ensures the call"])
    show.note('Documented reply to a forced choice on a model that rejects it (shown, not sent): 400 '
              'invalid_request_error, tool_choice: type "tool" and "any" are not supported for this model.')

    # Offline, the script first answers in text on purpose, so that you see the
    # guard work; the second scripted reply is the tool call.
    script = Script(["I can check that for you. One moment while I look up the order.",
                     tool_call(wanted, order_id="WO-1042")])
    reply = ask_until_tool_call(question, ready, wanted, max_tokens, script)
    if reply is None:
        show.note("Still no tool call after two attempts. A product would now stop and report it, not "
                  "loop for ever. Run again, or compare with --offline.")
    else:
        verdict = judge_call(reply, ready, wanted)
        show.value("tool called", verdict["called"] + ("" if verdict["right"] else "  (not the one asked for)"))
        show.value("arguments", "valid" if verdict["valid"] else "INVALID: " + "; ".join(verdict["problems"]))
        if not verdict["valid"]:
            show.note("This is the case step 3 prepares for: do not run the tool, send the reasons back as "
                      "an error result.")
        elif provider == "claude":
            show.note("On Claude these arguments were produced under strict: true, so the validator had "
                      "nothing to reject. It stays in the harness all the same: it costs nothing, and it "
                      "covers every model and every tool that is not strict.")
    # A note for products: the official SDKs include a "tool runner" (in beta)
    # that does the call-run-reply loop for you, and the API reference recommends
    # it over a hand-written loop. This lab writes the steps by hand so that you
    # can see them.

    show.takeaways([
        "Of a tool, the model only ever sees its definition: the name, the description and the input "
        "schema (plus input_examples if you add them). Whatever it must know to use the tool well "
        "has to be written there.",
        "The description decides whether the tool is called correctly: say what it does, when to "
        "use it and when NOT to use it.",
        "Keep `required` minimal, use enums for closed sets and describe every property. A required "
        "field the caller cannot know gets filled with a made-up value.",
        "Two tools with the same arguments are told apart only by their descriptions. If they "
        "need ever longer descriptions to stay apart, merge them.",
        "On Claude use strict: true for arguments that always fit the schema, and auto plus a "
        "prompt instruction instead of a forced tool_choice. Then check that a call came back.",
        "Validate tool input in your own code before running anything, whatever the model.",
    ])

    # TRY THIS
    # --------
    # 1. In data/01_workshop_tools_v2.json delete the sentence "Do not use it for
    #    rules such as ..." from parts_search. Run step 2 again (the neighbour test
    #    fails), then run on the local model a few times and watch Q3.
    # 2. Add "customer_email" to the `required` list of workorders_get in the same
    #    file (and to its properties, with a description). The linter still passes:
    #    it cannot know the caller has no e-mail address. Step 4 shows what the
    #    model does about it.
    # 3. Add {"type": "integer", "minimum": 1, "description": "How many to return."}
    #    as a `limit` property of parts_search and read the "strict" column in step 5.
    # 4. Merge parts_search and policies_search into one knowledge_search tool with
    #    a `source` enum. How do the neighbour test and the token estimate change?


if __name__ == "__main__":
    run_lesson(main)
