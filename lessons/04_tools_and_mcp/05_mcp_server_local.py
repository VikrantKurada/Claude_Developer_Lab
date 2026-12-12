"""
Lesson 4.5: Build an MCP server: tools, resources and prompts over stdio

WHAT YOU WILL LEARN
-------------------
* What an MCP server is, and when it beats a tool wired directly into one app.
* How to build one: a tool, a direct resource, a resource template and a prompt.
* What actually crosses the wire: JSON-RPC requests, results and errors, as
  single lines of text between two processes (the stdio transport).
* The bridge to a model: tools/list becomes the `tools` of a model request, a
  tool_use block becomes tools/call, its result becomes a tool_result block.
* Which failures go to the model (a result marked isError) and which go to the
  developer (a JSON-RPC error).
* How the official Python SDK maps onto the hand-built version, and how a
  local server is registered in Claude Code.

WHY IT MATTERS
--------------
Lessons 4.1 to 4.4 wired tools straight into one application: the schema and
the function lived in that application's code. That is fine for one product.
The moment a second product needs the same capability (the support chatbot AND
the mechanics' coding assistant both need the parts catalogue) you would copy
it, and the copies drift apart. An MCP server describes the capability once, in
its own process, and every MCP-aware application can use it without new glue
code. For a product team that changes who owns what: the team that owns the
data ships the server; the teams that own AI products just connect to it.

HOW TO RUN
----------
    python run.py 4.5                    your local Ollama model decides when to call the tool
    python run.py 4.5 --offline          scripted model replies, same trace every run
    python run.py 4.5 --provider claude  Claude (optional setup)

Nothing needs to be installed for the main path. Steps 8 and 9 show more when
the official packages are importable (`mcp`, and `anthropic` with its `mcp`
extra). If the project has a virtual environment with them, start the lesson
with that Python, for example:  .venv\\Scripts\\python run.py 4.5 --offline

THIS FILE PLAYS TWO ROLES
-------------------------
Started normally, it is the HOST: it runs main() below. main() then starts this
same file a second time, as a child process, with the argument --serve. That
second copy is the SERVER. You get a real client and a real server talking over
real pipes, in one file you can read top to bottom.

WORDS USED
----------
MCP         Model Context Protocol: an open standard for plugging capabilities
            into AI applications
server      a program that describes and provides capabilities (this file, with --serve)
host        the AI application that uses servers (Claude Code, a chat app, main() below)
client      the part of the host that holds the connection to ONE server
JSON-RPC    a small convention for calling functions with JSON messages:
            a request has an id and a method; the response repeats the id
transport   how the messages travel. stdio = through the child process's
            standard input and output. (HTTP is lesson 4.6.)
revision    a dated version of the MCP specification, e.g. 2025-11-25
URI         an address written as a string, e.g. workshop://price-list
tool        a function the MODEL may decide to call
resource    read-only data with an address (a URI) that the APPLICATION loads
prompt      a message template that the USER picks
MIME type   a label for the kind of data, e.g. text/plain or application/json
"""

import asyncio
import os
import sys
import textwrap
from pathlib import Path
from typing import Annotated

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    ROOT, LabError, chat, claude_model, claude_request, current_provider, run_lesson, show, tool_call,
)
from lab.mcp_mini import (  # noqa: E402
    MiniServer, ProtocolError, StdioClient, ToolError, TransportError, result_to_tool_result, tools_to_claude,
)

# The workshop's own code and data live in mcp_servers/ (shared with lesson 4.6).
# workshop_data.py knows nothing about MCP: plain functions over JSON files.
# That folder is shared and treated as read-only, so Python is told not to
# leave a compiled copy (__pycache__) next to it when importing. The same
# switch is passed to every server process this lesson starts (NO_PYC).
sys.dont_write_bytecode = True
NO_PYC = {"PYTHONDONTWRITEBYTECODE": "1"}
sys.path.insert(0, str(ROOT / "mcp_servers"))
import workshop_data as workshop  # noqa: E402

THIS_FILE = Path(__file__).resolve()
SDK_SERVER = ROOT / "mcp_servers" / "workshop_server.py"        # the same server, written with the official SDK
VENV_PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
OUTPUT = ROOT / ".lab_output" / "lesson_4_5"                    # files this lesson writes while it runs


# =========================================================================== #
# PART 1 - THE SERVER
# =========================================================================== #
# A real MCP server is usually a THIN layer. The business logic already exists
# somewhere (here: workshop_data.py). The server adds three things on top:
# a NAME for each capability, a DESCRIPTION a model or a person can read, and a
# SCHEMA for the inputs. Everything else is plumbing that a library does for you.
#
# WHEN NOT TO BOTHER: a capability that exactly one application uses is simpler
# as a directly wired tool (lessons 4.1 to 4.4): no second process, no protocol,
# nothing to register. A server earns its keep when several applications, or
# several teams, need the same capability.
#
# The library used here is lab/mcp_mini.py, a teaching miniature in standard
# library Python, so that every line that crosses the wire can be read. Real
# projects use the official SDK; step 8 shows that it has the same decorators.
#
# `instructions` is optional text the server hands over when a client connects.
# A host may show it to the model as a hint about the server as a whole.
server = MiniServer(
    "workshop",
    version="1.0.0",
    instructions="Bicycle workshop desk: search parts, read the labour price list and work orders.",
)


# --- A TOOL: the MODEL decides when to call it ----------------------------- #
# The decorator registers the function and builds its public description from
# the function itself, so the two cannot drift apart:
#   function name          -> the tool's `name`
#   docstring              -> the tool's `description` (the model reads this to
#                             decide WHEN to call; lesson 4.1 is about writing it)
#   type hints             -> the `inputSchema`, a JSON Schema for the arguments
#   Annotated[type, "..."] -> the description of one argument
#   a default value        -> that argument is optional
# `title` is a display name for people. `annotations` are hints for the HOST,
# not for the model: readOnlyHint says "this tool changes nothing", which a host
# can take into account when it decides whether to ask the user before a call.
# A host should only believe such hints from a server it trusts (lesson 4.3
# covers approval).
@server.tool(title="Search the parts catalogue", annotations={"readOnlyHint": True})
def parts_search(
    query: Annotated[str, "Words to look for in part names, categories or SKUs, e.g. 'derailleur' or 'brake pads'."],
    in_stock_only: Annotated[bool, "If true, leave out parts with zero stock."] = False,
) -> dict:
    """Search the workshop's parts catalogue by keyword. Returns the matching
    parts with SKU, name, category, price in EUR and number in stock. Use it to
    check price and availability before quoting a repair. It does not order parts."""
    try:
        matches = workshop.search_parts(query, in_stock_only)
    except ValueError as error:
        # ToolError means: "the call was understood, but it could not be done".
        # The server turns it into a NORMAL result marked isError, and the text
        # travels to the model, which can correct itself. Step 4 shows it.
        raise ToolError(str(error)) from None
    if not matches:
        # An empty search is reported as an error WITH a way forward. A bare
        # empty list tempts a model to guess; a hint lets it fix the query.
        raise ToolError(
            f"No part matches {query!r}. Try a single keyword such as a part type, "
            f"or one of the categories: {', '.join(workshop.categories())}."
        )
    # Returning a dict gives the client the same data twice: as JSON text in
    # `content` (what a model reads) and as `structuredContent` (what a program
    # uses without parsing text).
    return {"query": query, "count": len(matches), "parts": matches}


# --- RESOURCES: the APPLICATION decides when to load them ------------------ #
# A resource is read-only data with an address, a URI. Nothing is "called": the
# host reads it (because the user pointed at it, or because the application
# always wants it) and puts the content into the conversation as context.
#
# A URI without braces is a DIRECT resource: one fixed address, one document.
# The MIME type tells the host what kind of data it will get.
@server.resource("workshop://price-list", name="price-list", title="Labour price list", mime_type="text/plain")
def price_list() -> str:
    """Fixed labour prices and the hourly rate, in EUR."""
    return workshop.price_list()


# A URI with {braces} is a RESOURCE TEMPLATE: a whole family of addresses.
# Reading workshop://workorders/WO-1042 calls work_order("WO-1042"). The function
# runs only when somebody reads the resource; listing costs nothing.
# get_order() raises LookupError for an unknown id; the server library turns
# that into a "resource not found" protocol error (there is no isError here: a
# resource is read by the application, not called by the model).
@server.resource("workshop://workorders/{order_id}", name="work-order", title="Work order",
                 mime_type="application/json")
def work_order(order_id: str) -> dict:
    """One work order as JSON. Replace {order_id} with an id such as WO-1042."""
    return workshop.get_order(order_id)


# --- A PROMPT: the USER decides when to use it ----------------------------- #
# A prompt is a reusable, tested piece of prompt text that the server's author
# ships with the server: "this is how to ask a model about OUR data". Hosts list
# prompts in a menu (Claude Code shows them as slash commands). The function's
# parameters become the prompt's arguments. Prompt arguments have no types:
# every value arrives as a string. The server only fills in the template and
# returns messages; sending them to a model is the host's job.
@server.prompt(title="Summarise a work order")
def intake_summary(
    order_id: Annotated[str, "The work order to summarise, e.g. 'WO-1042'."],
    audience: Annotated[str, "Who the summary is for: 'customer' (default) or 'mechanic'."] = "customer",
) -> str:
    """Draft a short status summary of a work order, for the customer or for a mechanic."""
    return workshop.intake_summary_text(order_id, audience)


def resolve_inside(folder: Path, name: str) -> Path:
    """What every server that accepts a FILE NAME from a model must do (step 10):
    work out the real location and refuse anything outside the allowed folder.

    resolve() removes ".." steps and follows symbolic links, so the comparison
    is made on the path the operating system would really open."""
    target = (folder / name).resolve()
    if not target.is_relative_to(folder.resolve()):
        raise ToolError("That path is outside the folder this server may read.")
    return target


# =========================================================================== #
# PART 2 - THE HOST
# =========================================================================== #
DESK_SYSTEM = ("You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. For anything "
               "about parts, prices or stock, call the parts_search tool with one or two keywords; never "
               "answer from memory. Answer in one or two short sentences.")
QUESTION = "Do we have a rear derailleur in stock, and what does it cost?"


def show_wire(client: StdioClient, start: int, limit: int = 260) -> int:
    """Print the JSON lines exchanged since position `start` of the client's
    transcript, and return the new position. `-->` is a line the host wrote to
    the server's standard input, `<--` a line the server wrote to its standard
    output. Long lines are shortened for display only."""
    for direction, line in client.transcript[start:]:
        arrow = "-->" if direction == "send" else "<--"
        if len(line) > limit:
            line = f"{line[:limit]} ... [{len(line) - limit} more characters]"
        print(textwrap.fill(line, show.WIDTH, initial_indent=f"  {arrow} ", subsequent_indent="      ",
                            break_on_hyphens=False))
    return len(client.transcript)


def main() -> None:
    show.title("Lesson 4.5: Build an MCP server - tools, resources and prompts over stdio")
    model_calls = 0     # counted so that step 5 can compare two routes honestly

    # ------------------------------------------------------------------ 1 --
    show.step("1. Start the server as a child process and shake hands")
    # THREE ROLES. The HOST is the AI application (here: this function). For
    # each server it uses, the host creates one CLIENT, an object that holds
    # that one connection (here: StdioClient). The SERVER is a separate program
    # (here: this file again, started with --serve).
    #
    # THE STDIO TRANSPORT. The client STARTS the server as a child process and
    # talks to it through two pipes: it writes to the server's standard input
    # and reads the server's standard output. Each message is one line of JSON.
    # No network, no port, no login: the server runs on your machine with your
    # rights. sys.executable (the Python running right now) is the reliable way
    # to start Python on any system; StdioClient uses it by default.
    #
    # `with` guarantees the child process is shut down when the block ends, even
    # if something fails in between.
    with StdioClient(THIS_FILE, args=["--serve"]) as client:
        show.value("server command", " ".join(Path(part).name for part in client.command))
        show.say("Every line that crossed the pipes so far (--> to the server, <-- from it):")
        mark = show_wire(client, 0)
        # JSON-RPC IN THREE LINES. Look at the trace:
        #   line 1  a REQUEST: it has an "id" and a "method". It must be answered.
        #   line 2  the RESPONSE: the same "id", and a "result" (or an "error").
        #   line 3  a NOTIFICATION: a method but NO id. It is never answered.
        #
        # THE HANDSHAKE. In protocol revisions up to 2025-11-25 a connection
        # opens with `initialize`: the client names the revision it speaks and
        # what it can do; the server answers with the revision to use, its
        # CAPABILITIES (which groups of features it has) and its name. Then
        # the client confirms with notifications/initialized.
        show.value("protocol revision", client.server["protocolVersion"])
        show.value("server", f"{client.server['serverInfo']['name']} {client.server['serverInfo']['version']}")
        show.value("capabilities", ", ".join(client.server["capabilities"]))

        # THE NEWER, STATELESS STYLE. Revision 2026-07-28 removes the handshake.
        # Every request carries the protocol revision and the client's
        # capabilities itself (in a `_meta` field), so a server needs no memory
        # of earlier requests, and servers answer a method called
        # `server/discover` that reports their revisions, capabilities and name.
        # Our miniature speaks the older style, so it does not know that method.
        # Asking anyway shows the other form a response can take: an ERROR
        # response, with the request's id and an "error" instead of a "result":
        try:
            client.request("server/discover")
        except ProtocolError as error:
            mark = show_wire(client, mark)
            show.value("server/discover", f"JSON-RPC error {error.code}: {error.message}")
        # The 2026-07-28 specification names exactly this use: on stdio a client
        # may send server/discover as a probe to find out which generation the
        # server speaks.
        show.say("""
            A client that speaks both styles can send server/discover first. A proper answer
            means "new style"; an error like the one above means "older server, use
            initialize". Step 8 shows the official client doing exactly that with this
            server (when the `mcp` package is installed).
        """)

        # -------------------------------------------------------------- 2 --
        show.step("2. Discovery: what the server offers, and what the model gets to see")
        # A host does not hard-code a server's tools. It ASKS: tools/list returns
        # one DESCRIPTOR per tool. That is the difference from a directly wired
        # tool: the description lives with the server, and every host that
        # connects receives the current one.
        mcp_tools = client.request("tools/list")["tools"]
        mark = show_wire(client, mark)
        show.data(mcp_tools[0], "The tool descriptor, as the server sent it")

        # A MODEL NEVER SPEAKS MCP. The host translates. An MCP tool descriptor
        # and a Messages API tool definition are nearly the same thing; the
        # schema key is spelled differently (inputSchema / input_schema) and the
        # fields meant for the host stay with the host.
        claude_tools = tools_to_claude(mcp_tools)
        show.table(
            [["name", "name", "how the model refers to the tool"],
             ["description", "description", "the model reads it to decide WHEN to call"],
             ["inputSchema", "input_schema", "same JSON Schema, different spelling"],
             ["title", "(not sent)", "a display name for people, shown by the host"],
             ["annotations", "(not sent)", "hints for the host, e.g. ask the user first?"],
             ["outputSchema", "(not sent)", "optional: the shape of structuredContent"]],
            ["MCP descriptor", "Messages API tool", "what it is for"],
        )
        show.value("keys sent to the model", ", ".join(claude_tools[0]))
        # If a host connects several servers, two of them may both offer a tool
        # called "search". Hosts therefore add a prefix: Claude Code presents this
        # tool to the model as mcp__workshop__parts_search. tools_to_claude()
        # takes an optional `prefix` for that; one server needs none.

        # -------------------------------------------------------------- 3 --
        show.step("3. A model turn through the bridge: tool_use -> tools/call -> tool_result")
        # The loop is the one from lesson 2.2. Only the middle changed: instead
        # of running a Python function, the host forwards the model's request
        # to the server and hands the answer back.
        #
        #   model replies with tool_use {name, input}
        #        host sends      tools/call {name, arguments}       (MCP)
        #        server answers  {content, isError, ...}            (MCP)
        #   host sends tool_result {tool_use_id, content, is_error} back to the model
        #
        # The model cannot tell that an MCP server was involved. That is why MCP
        # works with any model that supports tools: a local model through
        # Ollama, Claude, or another vendor's model. The protocol sits between
        # the HOST and the SERVER, not between the host and the model.
        messages = [{"role": "user", "content": QUESTION}]
        show.messages(messages)
        scripted_call = tool_call("parts_search", query="rear derailleur")
        reply = chat(messages, system=DESK_SYSTEM, tools=claude_tools, max_tokens=300, offline=scripted_call)
        model_calls += 1
        if not reply.tool_uses:
            # A small local model sometimes answers from memory instead of
            # calling the tool. That is a model behaviour, not a bridge bug, so
            # the lesson says so and continues with the scripted call.
            show.reply(reply, label="model call 1")
            show.note("The model answered without calling the tool this time. The scripted tool call is "
                      "used instead so you can follow the bridge; run again, or compare with --offline.")
            reply = chat(messages, system=DESK_SYSTEM, tools=claude_tools, max_tokens=300,
                         offline=scripted_call, provider="offline")
            show.reply(reply, label="scripted stand-in for model call 1")
        else:
            show.reply(reply, label="model call 1")
        # The assistant turn goes into the history in full, tool_use blocks included.
        messages.append(reply.as_message())

        results = []
        for use in reply.tool_uses:
            try:
                # THE BRIDGE, one line: the model's tool_use becomes tools/call.
                mcp_result = client.request("tools/call", {"name": use["name"], "arguments": use["input"]})
            except ProtocolError as error:
                # The server rejected the REQUEST (step 4 explains). A host may
                # pass such an error on to the model; we do, marked as an error,
                # because every tool_use must get a tool_result.
                mcp_result = {"content": [{"type": "text", "text": f"The call was rejected: {error.message}"}],
                              "isError": True}
            mark = show_wire(client, mark)
            # An MCP tool result has up to three parts:
            #   content            a list of blocks (here one text block): for the model
            #   isError            true when the tool failed (step 4)
            #   structuredContent  the same data as plain JSON, for programs;
            #                      present when the tool returned a dict
            show.value("MCP result fields", ", ".join(mcp_result))
            # ... and the bridge back: `content` becomes the content of a
            # tool_result block, `isError` (MCP) becomes `is_error` (Messages
            # API). structuredContent is not sent to the model: the text
            # already says the same.
            results.append(result_to_tool_result(use["id"], mcp_result))
        show.say("The tool_result block(s) the host sends back to the model:")
        for block in results:
            show.block(block)
        # All results of one model reply travel back together in ONE user message.
        messages.append({"role": "user", "content": results})

        final = chat(messages, system=DESK_SYSTEM, tools=claude_tools, max_tokens=300,
                     offline="Yes. The rear derailleur (DR-RD-510, 11-speed, medium cage) costs 64.00 EUR "
                             "and 3 are in stock.")
        model_calls += 1
        show.reply(final, label="model call 2")
        if final.stop_reason == "tool_use":
            show.note("The model asked for another tool call. A full agent loop would keep going until it "
                      "answers (lesson 5.2 builds that loop); this step stops after one round.")
        tool_route_calls = model_calls
        # NOTE FOR PRODUCTION CODE: the Claude API reference recommends the
        # SDK's tool runner over a hand-written loop like this one. Step 9 shows
        # the runner fed with MCP tools. The loop is written out here because
        # the point of this step is to see each translation.

        # -------------------------------------------------------------- 4 --
        show.step("4. Two kinds of failure, two different readers")
        # No model is involved in this step: we send two failing requests
        # ourselves and look at what comes back.
        #
        # (a) A TOOL EXECUTION ERROR. The request was fine; the work failed (bad
        # input, missing record, a system that is down). It comes back as a
        # normal RESULT with isError true. The text is written for the MODEL:
        # it says what went wrong and what to try, so the model can recover.
        failed = client.request("tools/call", {"name": "parts_search", "arguments": {"query": "hoverboard"}})
        mark = show_wire(client, mark)
        show.say("What the model would read (the bridge turns isError into is_error):")
        show.block(result_to_tool_result("toolu_example", failed))
        print()

        # (b) A PROTOCOL ERROR. The REQUEST itself is wrong: here the tool name
        # is misspelled, as a host bug would do it. It comes back as a JSON-RPC
        # `error` with a numeric code, there is no result at all, and our client
        # raises it as an exception. The reader is the DEVELOPER of the host:
        # a model can rarely repair a request it did not build.
        try:
            client.request("tools/call", {"name": "parts_serach", "arguments": {"query": "chain"}})
        except ProtocolError as error:
            mark = show_wire(client, mark)
            show.value("raised in the host", f"ProtocolError {error.code}: {error.message}")
        print()
        show.table(
            [["nothing found, bad argument, backend down", "a result with isError: true", "the model"],
             ["unknown tool or method, malformed request", "a JSON-RPC error", "the host's developer"]],
            ["what went wrong", "travels as", "written for"],
        )
        # THE TWO CLASSIC MISTAKES, both on the server side:
        #  * returning the error text as ordinary content (isError false). The
        #    model then sees a "successful" call whose result happens to say
        #    "not found", and may carry on as if all were well. In this file
        #    that would be `return "No part matches ..."` instead of `raise ToolError`.
        #  * raising a protocol error for something the model could have fixed
        #    (a wrong id, a date in the wrong format). The reason never reaches
        #    the model, so it cannot correct itself.
        # Lesson 4.2 is about wording such error results.

        # -------------------------------------------------------------- 5 --
        show.step("5. Resources: the application loads context, no tool call needed")
        # Two list methods, because there are two kinds of resource: fixed
        # addresses, and templates with a {placeholder} the host fills in.
        direct = client.request("resources/list")["resources"]
        templates = client.request("resources/templates/list")["resourceTemplates"]
        show.table(
            [[item["uri"], item["mimeType"], "resources/list"] for item in direct]
            + [[item["uriTemplate"], item["mimeType"], "resources/templates/list"] for item in templates],
            ["address", "MIME type", "listed by"],
        )
        # The user is looking at work order WO-1042 in the application. The
        # application KNOWS the model will need it, so it reads the resource
        # itself and puts it into the request. The model does not have to ask.
        mark = len(client.transcript)
        uri = "workshop://workorders/WO-1042"
        part = client.request("resources/read", {"uri": uri})["contents"][0]
        mark = show_wire(client, mark)
        # A resource read returns `contents`: a list of parts, each with its
        # uri, its mimeType and the text. Pasting the text into the user message
        # between simple tags is all the "bridge" a resource needs.
        resource_question = "When is this bike due, and what is it still waiting for?"
        messages = [{"role": "user", "content": [
            {"type": "text", "text": f"<resource uri=\"{part['uri']}\">\n{part['text']}\n</resource>"},
            {"type": "text", "text": resource_question},
        ]}]
        reply = chat(messages, system="You are the service desk assistant of a bicycle workshop. Answer from "
                                      "the work order in the message, in one or two short sentences.",
                     max_tokens=200,
                     offline="It is due on 2026-03-06. It is waiting for two parts: the rear derailleur "
                             "(DR-RD-510) and the chain (DR-CH-011).")
        show.value("question", resource_question)
        show.reply(reply, label="answer with the resource in context")
        show.table(
            [["tool (step 3)", tool_route_calls, "the model: it asks first, then answers"],
             ["resource (this step)", 1, "the application: the data is in the first request"]],
            ["route", "model calls", "who decides to fetch"],
        )
        # RULE OF THUMB. Data the application knows it needs -> a resource: one
        # model call instead of two, and no chance that the model forgets to
        # look. Data only the model can know it needs, or anything that DOES
        # something -> a tool. Whether and how a host surfaces resources is the
        # host's decision (the protocol prescribes no user interface), so check
        # the hosts you target. Claude Code, for example, lets the user attach a
        # resource with an @ mention (step 9) and also gives the model its own
        # tools to list and read resources; a simpler host may do neither. If the
        # model itself must be able to fetch the data in every host, offer a tool.
        #
        # A failed read is always a protocol error (no isError for resources):
        try:
            client.request("resources/read", {"uri": "workshop://workorders/WO-9999"})
        except ProtocolError as error:
            show.value("unknown work order", f"JSON-RPC error {error.code}: {error.message}")
        # The code is -32002 in revision 2025-11-25; revision 2026-07-28 changes
        # it to -32602. A careful host relies on "it is an error", not on the number.

        # -------------------------------------------------------------- 6 --
        show.step("6. Prompts: the user picks a template, the server fills it in")
        prompt = client.request("prompts/list")["prompts"][0]
        show.data(prompt, "prompts/list: the one prompt this server ships")
        # Imagine the user picked "Summarise a work order" from a menu and typed
        # the order id. The host sends prompts/get with the arguments (strings,
        # always) and receives finished MESSAGES.
        mark = len(client.transcript)
        filled = client.request("prompts/get", {"name": "intake_summary",
                                                "arguments": {"order_id": "WO-1042", "audience": "customer"}})
        mark = show_wire(client, mark)
        # An MCP prompt message is {"role", "content": {"type": "text", "text"}}:
        # ONE content block, not a list. The Messages API wants a string or a
        # list of blocks, so the bridge is one line.
        prompt_messages = [{"role": item["role"], "content": item["content"]["text"]} for item in filled["messages"]]
        reply = chat(prompt_messages, max_tokens=250,
                     offline="Your gravel bike came in because the gears were skipping and the chain kept "
                             "dropping off. We found a bent rear derailleur and a worn chain. Both parts are "
                             "on order, and we will fit them as soon as they arrive. The bike is due on "
                             "6 March 2026.")
        show.reply(reply, label="the model's answer to the prompt")
        show.say("""
            The team that owns the work orders wrote that prompt once, next to the data it
            describes. Every host that connects gets the same tested wording instead of each
            user improvising their own.
        """)

    # ---------------------------------------------------------------------- 7 --
    show.step("7. The transport up close: closing, logging, and one way to break it")
    # Leaving the `with` block closed the server's standard input. On stdio
    # that IS the shutdown signal: there is no "goodbye" message. The server's
    # read loop ends and the process exits. Exit code 0 means a clean exit.
    show.value("server exit code", client.process.returncode)

    # LOGS GO TO STDERR. A process has a third stream, standard error. The
    # stdio transport leaves it free for log text; the host may show it, store
    # it or ignore it. Our client collected it in the background:
    # Only the first four lines and the last one are printed, to keep it short.
    log_lines = client.stderr_lines
    shown = log_lines if len(log_lines) <= 5 else log_lines[:4] + ["..."] + log_lines[-1:]
    for line in shown:
        print(f"  server log | {line}")
    show.value("log lines in total", len(log_lines))

    # WHY NOT STDOUT? Because standard output is the protocol channel: the
    # specification forbids a server to write anything there that is not a
    # protocol message. One forgotten print() in a tool is enough to break it.
    # It may even break LATER than you expect: Python keeps print() output to a
    # pipe in a buffer, so the stray line may only leave when the buffer fills
    # or the process ends, which makes the bug look random.
    # The environment variable below makes OUR server print a stray line on
    # purpose, with flush=True so that it leaves at once (see the bottom of
    # this file). The client reads a line that is not JSON:
    try:
        with StdioClient(THIS_FILE, args=["--serve"], env={"LAB_BREAK_STDOUT": "1"}):
            show.note("Unexpected: the connection survived the stray output.")
    except TransportError as error:
        show.note(f"TransportError: {str(error).splitlines()[0]}")
    show.say("""
        In a server, send diagnostics to standard error (in Python: print(..., file=sys.stderr),
        or the logging module, which writes there by default). Passing settings to a stdio
        server works the same way as the switch used here: through environment variables.
    """)

    # ---------------------------------------------------------------------- 8 --
    show.step("8. The same server with the official SDK")
    # mcp_servers/workshop_server.py offers the same workshop with the official
    # Python SDK (the `mcp` package, version 2). Every piece of PART 1 has a twin:
    show.table(
        [['server = MiniServer("workshop")', 'mcp = MCPServer("workshop")'],
         ["@server.tool()", "@mcp.tool()"],
         ['@server.resource("workshop://...")', '@mcp.resource("workshop://...")'],
         ["@server.prompt()", "@mcp.prompt()"],
         ["raise ToolError(...)", "raise ToolError(...)"],
         ["server.serve_stdio()", "mcp.run()     (stdio is the default transport)"],
         ["StdioClient(script)", "Client(StdioServerParameters(command=..., args=[...]))"]],
        ["this lesson (lab/mcp_mini.py)", "official SDK, version 2"],
    )
    # Where the SDK names come from:
    #   from mcp.server import MCPServer
    #   from mcp.server.mcpserver.exceptions import ToolError
    #   from mcp import Client, StdioServerParameters
    # IF YOU MEET OLDER CODE: in version 1 of the SDK the server class was
    # called FastMCP (from mcp.server.fastmcp import FastMCP). With version 2
    # installed that import fails; the class is now MCPServer. Tutorials written
    # for version 1 need the migration guide, or a pinned dependency (mcp<2).
    #
    # (a) Our own raw client talks to the SDK server. It must be started with a
    # Python that has the `mcp` package: the project's virtual environment if
    # there is one, else the current Python.
    #
    # For the comparison we need our own tool descriptor once more. The server
    # object exists in this process too (PART 1 ran when the file was loaded),
    # and handle() is the whole server without a transport: one message in, one
    # response out. Handy in tests.
    ours = server.handle({"jsonrpc": "2.0", "id": 0, "method": "tools/list"})["result"]["tools"][0]
    try:
        with StdioClient(SDK_SERVER, python=VENV_PYTHON if VENV_PYTHON.exists() else sys.executable,
                         env=NO_PYC, timeout=30) as sdk:
            theirs = next(tool for tool in sdk.request("tools/list")["tools"] if tool["name"] == "parts_search")
            sdk_failed = sdk.request("tools/call", {"name": "parts_search", "arguments": {"query": "hoverboard"}})
        show.say("Our own client, connected to the SDK server, compared with the hand-built server:")
        show.table(
            [["tool name", ours["name"], theirs["name"]],
             ["argument names", ", ".join(ours["inputSchema"]["properties"]), ", ".join(theirs["inputSchema"]["properties"])],
             ["required arguments", ", ".join(ours["inputSchema"]["required"]), ", ".join(theirs["inputSchema"]["required"])],
             ["publishes an outputSchema", "outputSchema" in ours, "outputSchema" in theirs],
             ["failed search has isError", failed["isError"], sdk_failed["isError"]]],
            ["on the wire", "hand-built server", "official SDK server"],
        )
        show.say("""
            Same names, same arguments, same error mechanism. The SDK adds what the miniature
            leaves out (argument type checking, an output schema, HTTP, newer protocol
            revisions). Small details differ between implementations, such as the exact
            wording of an error, so a host should rely on the documented shapes only.
        """)
    except (TransportError, ProtocolError) as error:
        show.note(f"The SDK server could not be started here ({str(error).splitlines()[0]}).")
        show.note('It needs the official SDK:  pip install "mcp[cli]"  - the rest of the lesson does not.')

    # (b) The official CLIENT talks to OUR hand-built server. This needs the
    # `mcp` package in the Python that runs this lesson.
    try:
        import mcp  # noqa: F401  (only to find out whether the package is here)
        have_mcp = True
    except ImportError:
        have_mcp = False
    if have_mcp:
        try:
            asyncio.run(official_client_demo())
        except Exception as error:      # noqa: BLE001 - an optional demonstration must not end the lesson
            show.note(f"The official client demonstration did not complete: {type(error).__name__}: {error}")
    else:
        show.note("The `mcp` package is not installed in this Python, so the official client is not run. "
                  "With it, this step connects mcp.Client to the hand-built server above and to the SDK server.")

    # ---------------------------------------------------------------------- 9 --
    show.step("9. With Claude: the request, the SDK helpers, registering the server")
    # WHAT CLAUDE RECEIVES. claude_request() builds the exact arguments of
    # client.messages.create() without sending anything. Nothing in it says
    # "MCP": by the time a request leaves the host, a tool from a server is an
    # ordinary tool definition.
    show.data(
        claude_request([{"role": "user", "content": QUESTION}], system=DESK_SYSTEM, tools=claude_tools, max_tokens=300),
        "The request the host would send to Claude for step 3 (nothing is sent here)",
    )

    # THE SDK'S HELPERS. The `anthropic` package ships conversion helpers (in
    # beta) that do this lesson's bridge for you: anthropic.lib.tools.mcp, see
    # anthropic_helpers_demo() below. They pair with the official MCP client and
    # the SDK's tool runner, which runs the tool loop of step 3 by itself. Use
    # them for LOCAL servers, prompts and resources. For a REMOTE server the
    # Messages API can also connect by itself (the MCP connector, lesson 4.6).
    try:
        import anthropic.lib.tools.mcp  # noqa: F401  (imports only when `anthropic` AND `mcp` are installed)
        have_helpers = True
    except ImportError:
        have_helpers = False
    live = current_provider() == "claude"
    if have_helpers:
        try:
            asyncio.run(anthropic_helpers_demo(live))
        except Exception as error:      # noqa: BLE001 - an optional demonstration must not end the lesson
            show.note(f"The helper demonstration did not complete: {type(error).__name__}: {error}")
    else:
        show.note('The helpers need:  pip install "anthropic[mcp]"  - they are not installed in this Python. '
                  "The code is in anthropic_helpers_demo() in this file; it converts MCP tools, prompt "
                  "messages and resources into Messages API shapes and, on the claude back end, runs the "
                  "tool runner with them.")
    if not (live and have_helpers):
        # The tool runner calls the Claude API, so it only runs on the claude
        # back end. What its loop yields looks like this:
        show.note("The tool runner runs only with --provider claude. A recorded example of the replies "
                  "it yields (illustrative, not a measurement):")
        print("      reply 1   tool_use parts_search({'query': 'rear derailleur'})")
        print("      reply 2   end_turn: Yes, the rear derailleur is in stock (3) and costs 64.00 EUR.")

    # REGISTERING THE SERVER IN A HOST. The lesson never runs these commands;
    # they are printed for you to try in your own terminal (they come from the
    # Claude Code documentation, code.claude.com/docs/en/mcp).
    # The script is given as an ABSOLUTE path. The Claude Code documentation
    # does not promise which working directory a stdio server starts in (for
    # paths a server works out itself it points to the CLAUDE_PROJECT_DIR
    # variable instead), so a relative path here could fail to resolve.
    # The interpreter is the Python running this lesson, also as an absolute
    # path: a bare `python` may be missing (some systems only have `python3`)
    # or may be a different Python.
    print()
    print("  To use this server from Claude Code, run in the project root:")
    print(f'    claude mcp add --transport stdio workshop -- "{sys.executable}" "{THIS_FILE}" --serve')
    print("  Then, inside a Claude Code session:")
    show.table(
        [["/mcp", "shows the connected servers and their status"],
         ["a normal question about parts", "Claude may call mcp__workshop__parts_search"],
         ["@workshop:workshop://price-list", "attaches the resource to your message"],
         ["/mcp__workshop__intake_summary WO-1042", "runs the prompt with order_id = WO-1042"]],
        ["you type", "what happens"],
    )
    # Prompt arguments follow the command, separated by spaces. Typing "/"
    # shows the prompt in the command menu as /workshop:intake_summary (MCP);
    # the /mcp__workshop__intake_summary form runs the same prompt.
    # `workshop` is the name you give the server. Everything after the lone
    # `--` is the command that starts it, passed on untouched: that is how our
    # own --serve flag reaches this file instead of confusing Claude Code.
    # Without --scope the server is registered for you alone, in this project.
    # Sharing a server with a team (a .mcp.json file) is covered in lesson 4.6.

    # --------------------------------------------------------------------- 10 --
    show.step("10. Two things the protocol does not do for you")
    # (a) DO NOT BUILD ON THE DEPRECATED EXTRAS. Older material presents three
    # more features: SAMPLING (the server asks the client to run a model call
    # for it), ROOTS (the client tells the server which folders are relevant)
    # and protocol LOGGING (log messages sent to the client as notifications).
    # Revision 2026-07-28 deprecates all three. They still work for a while,
    # but new servers should not adopt them. The specification's suggestions:
    show.table(
        [["sampling", "call a model API directly from the server"],
         ["roots", "pass folders as tool arguments, resource URIs or configuration"],
         ["protocol logging", "log to standard error (stdio), or use OpenTelemetry"]],
        ["deprecated", "what to do instead"],
    )
    # (b) CHECK EVERY PATH IN THE SERVER. Roots were guidance, never a lock:
    # the protocol does not stop a server from opening a file outside them. And
    # a path that arrives as a tool argument was written by a model, which may
    # have been steered by text it read (lesson 8.3 goes deeper). So the check
    # is ordinary code in the server, like resolve_inside() in PART 1:
    allowed_folder = workshop.DATA
    for label, name in [("price_list.txt", "price_list.txt"),
                        ("../workshop_data.py", "../workshop_data.py"),
                        ("an absolute path", sys.executable)]:           # this Python: absolute on any system
        try:
            target = resolve_inside(allowed_folder, name)
            verdict = f"allowed -> {target.relative_to(ROOT).as_posix()}"
        except ToolError as error:
            verdict = f"refused -> {error}"
        show.value(label, verdict)
    show.say("""
        The second name tries to climb out of the data folder with "..", the third names a
        file somewhere else entirely. Both are refused in the server, before any file is opened.
    """)

    show.takeaways([
        "An MCP server is a separate program that describes its own capabilities. A host discovers them "
        "at run time and translates them into the shapes its model needs; the model never sees MCP.",
        "Tools are for the model to act, resources for the application to load as context, prompts for "
        "the user to pick. Choosing the right one saves model calls and avoids missed lookups.",
        "A failure the model can fix goes back as a result with isError; a broken request is a JSON-RPC "
        "error for the developer. Never return an error as ordinary content.",
        "stdio means: the host starts the server as a child process and exchanges one JSON message per "
        "line. Standard output belongs to the protocol; logs go to standard error.",
        "The official SDK's decorators generate what the hand-built server showed line by line. Wire one "
        "tool directly when a single application needs it; build a server when several do.",
    ])

    # TRY THIS
    # --------
    # 1. In parts_search, replace the second `raise ToolError(...)` with
    #    `return "No part matches."` and run with --offline. In step 4 the
    #    result now has isError false: the model would be told the call worked.
    # 2. Add `print("searching", query)` as the first line of parts_search and
    #    run with --offline. Nothing seems wrong: the line waits in the
    #    server's output buffer (step 7). Now make it
    #    print("searching", query, flush=True): the lesson stops in step 3,
    #    because the client read a line that is not JSON. Change it to
    #    print("searching", query, file=sys.stderr) and the lesson runs again;
    #    the line is now in the server's log (print more than the first 4 log
    #    lines in step 7 to see it).
    # 3. Add a second tool with the decorator, for example get_work_order(order_id)
    #    returning workshop.get_order(order_id) (turn LookupError into ToolError).
    #    Run with a model and ask about WO-1042 in QUESTION: two model calls,
    #    where the resource route of step 5 needed one.
    # 4. In step 6, leave "order_id" out of the arguments. A missing required
    #    prompt argument is a protocol error (-32602), not a tool-style result;
    #    wrap the request in try/except ProtocolError to see it.


async def official_client_demo() -> None:
    """Step 8(b): the official MCP client, first against the hand-built server
    in this file, then against the SDK server. Called only when `mcp` imports."""
    from mcp import Client, StdioServerParameters, stdio_client

    # The official client is asynchronous: every call is awaited. It starts the
    # server from a description of the command, exactly as StdioClient does.
    # By default the server's standard error would land in our own terminal;
    # `errlog` sends it to a file instead, which we read back afterwards.
    # (Client(StdioServerParameters(...)) alone also works; stdio_client() is
    # used only to get at that `errlog` option.)
    # `env` adds variables for the child. Unlike StdioClient, the official
    # client passes on only a short list of "safe" variables from our own
    # environment (PATH and a few others), plus whatever `env` names.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    log_path = OUTPUT / "official_client_server_log.txt"
    with open(log_path, "w", encoding="utf-8") as errlog:
        ours = StdioServerParameters(command=sys.executable, args=[str(THIS_FILE), "--serve"], env=NO_PYC)
        async with Client(stdio_client(ours, errlog=errlog)) as client:
            listed = await client.list_tools()
            # call_tool() does not raise when a tool fails: like our own client
            # it returns the result, and the flag is spelled is_error in Python.
            result = await client.call_tool("parts_search", {"query": "hoverboard"})
            rows = [["hand-built (this file)", client.protocol_version, len(listed.tools),
                     f"is_error={result.is_error}"]]
        theirs = StdioServerParameters(command=sys.executable, args=[str(SDK_SERVER)], env=NO_PYC)
        async with Client(stdio_client(theirs, errlog=errlog)) as client:
            listed = await client.list_tools()
            result = await client.call_tool("parts_search", {"query": "hoverboard"})
            rows.append(["official SDK server", client.protocol_version, len(listed.tools),
                         f"is_error={result.is_error}"])
    show.say("The official client (mcp.Client), connected to each server in turn:")
    show.table(rows, ["server", "revision agreed", "tools listed", "a failed search"])
    # The log file now holds what both servers wrote to standard error. Lines
    # from our miniature look like "[workshop] received <method>".
    first_requests = [line.split("received ", 1)[1] for line in log_path.read_text(encoding="utf-8").splitlines()
                      if line.startswith("[workshop] received ")][:3]
    show.value("our server received", " | ".join(first_requests))
    # The sentence below describes what the installed SDK versions do; it is
    # printed only when the log shows that probe-then-fallback order.
    if first_requests[:2] == ["server/discover", "initialize"]:
        show.say(f"""
            Read that last line against step 1: the official client first probed with
            server/discover, got an error from our older-style server, and fell back to
            initialize. With the SDK server it agreed on {rows[1][1]}. Same client code,
            two servers, two generations of the protocol: that is what a standard buys.
        """)


async def anthropic_helpers_demo(live: bool) -> None:
    """Step 9: the `anthropic` package's MCP helpers (beta), which replace the
    hand-written bridge of steps 2 to 6. Called only when `anthropic` and `mcp`
    both import. The conversions are plain data work and run on any back end;
    the tool runner calls the Claude API and runs only when `live` is true."""
    from anthropic.lib.tools.mcp import async_mcp_tool, mcp_message, mcp_resource_to_content
    from mcp import Client, StdioServerParameters, stdio_client

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "helpers_server_log.txt", "w", encoding="utf-8") as errlog:
        command = StdioServerParameters(command=sys.executable, args=[str(THIS_FILE), "--serve"], env=NO_PYC)
        async with Client(stdio_client(command, errlog=errlog)) as mcp_client:
            # 1. TOOLS (step 2 and 3 in one object). async_mcp_tool() wraps an
            # MCP tool for the tool runner: it carries the Messages API tool
            # definition AND knows how to call the server when the model asks.
            listed = await mcp_client.list_tools()
            runner_tools = [async_mcp_tool(tool, mcp_client) for tool in listed.tools]
            rows = [["async_mcp_tool(tool, client)", "an MCP tool",
                     "a runnable tool: " + ", ".join(runner_tools[0].to_dict())]]

            # 2. PROMPTS (step 6). mcp_message() turns one MCP prompt message
            # into a Messages API message.
            prompt = await mcp_client.get_prompt("intake_summary", {"order_id": "WO-1042"})
            api_messages = [mcp_message(message) for message in prompt.messages]
            rows.append(["mcp_message(message)", "a prompt message",
                         f"a {api_messages[0]['role']} message with {len(api_messages[0]['content'])} "
                         f"{api_messages[0]['content'][0]['type']} block"])

            # 3. RESOURCES (step 5). mcp_resource_to_content() turns a resource
            # read into a content block for a user message. It converts only
            # the kinds of data it has a block for and raises
            # UnsupportedMCPValueError otherwise, so we use the plain-text price
            # list here; for other data, paste the text yourself as in step 5.
            resource = await mcp_client.read_resource("workshop://price-list")
            block = mcp_resource_to_content(resource)
            rows.append(["mcp_resource_to_content(result)", "a resource read",
                         f"a {block['type']} block ({block['source'].get('media_type')})"])
            show.say("The helpers, run against this lesson's server (no model call involved):")
            show.table(rows, ["helper", "takes", "returns"])

            if not live:
                return
            # 4. THE TOOL RUNNER (beta) does the loop of step 3: it sends the
            # request, runs every tool the model asks for (through the MCP
            # client), sends the results back, and stops when the model answers.
            # Each pass of the `async for` is one model reply.
            #   thread=False   send the whole conversation on every turn, the
            #                  plain stateless behaviour used throughout this
            #                  lab. (By default this SDK version runs the loop
            #                  over a message thread, so each turn sends only
            #                  the new messages.)
            #   max_iterations a hard ceiling on model calls, like max_turns
            #                  in lab.run_agent. Without it the runner keeps
            #                  going (and billing) for as long as the model
            #                  keeps asking for tools; 4 keeps this demo cheap.
            import anthropic
            show.say("The tool runner, live, with the MCP tool:")
            api = anthropic.AsyncAnthropic()      # finds credentials the same way lab/providers/claude.py does
            runner = api.beta.messages.tool_runner(
                model=claude_model(), max_tokens=300, max_iterations=4, system=DESK_SYSTEM, thread=False,
                tools=runner_tools, messages=[{"role": "user", "content": QUESTION}],
            )
            turn = 0
            try:
                async for message in runner:
                    turn += 1
                    for part in message.content:
                        if part.type == "tool_use":
                            show.value(f"runner, reply {turn}", f"tool_use {part.name}({part.input})")
                        elif part.type == "text":
                            show.value(f"runner, reply {turn}", f"{message.stop_reason}: {part.text}")
            except anthropic.APIError as error:
                show.note(f"The Claude API returned an error: {error}")


def main_with_plain_errors() -> None:
    """Run main(), and if the connection to the server breaks (TRY THIS 2 makes
    it break), stop with a plain explanation instead of a Python traceback."""
    try:
        main()
    except TransportError as error:
        raise LabError(f"The connection to the MCP server broke. {error}") from None


if __name__ == "__main__":
    if "--serve" in sys.argv:
        # ROLE 2: THE SERVER. Started by a host (main() above, or Claude Code),
        # never by hand in normal use.
        if os.environ.get("LAB_BREAK_STDOUT") == "1":
            # THE DELIBERATE BUG of step 7: an ordinary print() puts a line that
            # is not JSON on the protocol channel.
            print("debug: workshop server starting", flush=True)
        # Read one JSON message per line from standard input, answer on standard
        # output, log to standard error, and return when the input is closed.
        server.serve_stdio()
    else:
        # ROLE 1: THE HOST, i.e. the lesson.
        run_lesson(main_with_plain_errors)
