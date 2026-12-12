"""
The bicycle workshop as an MCP server, written with the teaching miniature.

WHAT THIS FILE IS
-----------------
A complete MCP server in one short file, using lab/mcp_mini.py (standard library
only, nothing to install). It offers every MCP building block:

    tools       parts_search          search the parts catalogue        (read-only)
                get_work_order        look up one repair job            (read-only)
                add_work_order_note   append a note to a repair job     (a WRITE)
    resources   workshop://price-list              a direct resource (fixed URI)
                workshop://workorders/{order_id}   a resource template (a family of URIs)
    prompt      intake_summary        arguments: order_id (required), audience (optional)

mcp_servers/workshop_server.py is the same server written with the official MCP
SDK. Read the two side by side: every decorator here has a twin there.

HOW TO RUN
----------
A stdio server is not started by hand in normal use: the AI application (the
"host") starts it as a child process and talks to it through its standard input
and output. To play the host yourself, start Python in the project root:

    from lab.mcp_mini import StdioClient
    with StdioClient("mcp_servers/workshop_mini_server.py") as client:
        print(client.request("tools/list"))

You CAN start it directly and type one JSON-RPC message per line:

    python mcp_servers/workshop_mini_server.py
    {"jsonrpc": "2.0", "id": 1, "method": "ping"}

(end with Ctrl+Z then Enter on Windows, Ctrl+D elsewhere: closing the input is
how a stdio server is told to stop).

AN EXPERIMENT SWITCH
--------------------
Set the environment variable LAB_BREAK_STDOUT=1 and the server prints one
ordinary debug line to standard output while starting. That single line breaks
the connection, because on stdio the output stream is reserved for protocol
messages. It is a classic bug in home-made stdio servers (a forgotten print()
is enough); here you can cause it on purpose and watch the client fail.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Annotated

# Do not write __pycache__ folders when importing workshop_data and lab: a host
# may start this server from any Python, and the folders are only clutter.
sys.dont_write_bytecode = True

# Make `import lab` (project root) and `import workshop_data` (this folder) work
# however this file is started: directly, by a host, or imported by a lesson.
HERE = Path(__file__).resolve().parent
for folder in (str(HERE.parent), str(HERE)):
    if folder not in sys.path:
        sys.path.insert(0, folder)

import workshop_data as workshop                                      # noqa: E402
from lab.mcp_mini import MiniServer, ToolError                        # noqa: E402

# The server object is the registry: the decorators below add entries to it.
# `instructions` is optional text returned in the handshake; a host may show it
# to the model as a hint on how to use this server as a whole.
server = MiniServer(
    "workshop",
    version="1.0.0",
    instructions="Bicycle workshop desk: look up parts and work orders, add notes to work orders.",
)


# --------------------------------------------------------------------------- #
# Tools: the MODEL decides when to call these
# --------------------------------------------------------------------------- #
# The function name becomes the tool name, the docstring the description, and
# the type hints the input schema. Annotated[type, "text"] adds a description to
# one argument. A parameter with a default value is optional.
#
# `annotations` are hints for the host, not for the model: readOnlyHint says the
# tool changes nothing, so a host may let it run without asking the user.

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
        # ToolError = "the call was understood but could not be done". The text
        # is sent to the model in a result marked isError, so make it useful.
        raise ToolError(str(error)) from None
    if not matches:
        # An empty search is reported as an error WITH a way forward. A bare
        # "[]" tempts a model to guess; a hint lets it correct the query.
        raise ToolError(
            f"No part matches {query!r}. Try a single keyword such as a part type, "
            f"or one of the categories: {', '.join(workshop.categories())}."
        )
    # Returning a dict gives the client two views of the same data: JSON text
    # (for the model) and `structuredContent` (for programs).
    return {"query": query, "count": len(matches), "parts": matches}


@server.tool(title="Look up a work order", annotations={"readOnlyHint": True})
def get_work_order(
    order_id: Annotated[str, "The work order id, e.g. 'WO-1042'."],
) -> dict:
    """Return one work order: bike, status, reported problem, diagnosis, parts
    needed (as SKUs), labour minutes, due date and notes. Use it when the user
    asks about a specific repair job."""
    try:
        return workshop.get_order(order_id)
    except LookupError as error:
        # The message lists the valid ids, so the model can fix its own mistake.
        raise ToolError(str(error)) from None


# A WRITE tool. The hints say so: it is not read-only; it only adds (it does not
# destroy anything); and calling it twice adds two notes (it is not idempotent).
# Hosts typically ask the user before running a tool like this one.
@server.tool(
    title="Add a note to a work order",
    annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
)
def add_work_order_note(
    order_id: Annotated[str, "The work order id, e.g. 'WO-1042'."],
    note: Annotated[str, "The note to append, one or two sentences, at most 500 characters."],
) -> str:
    """Append a note to a work order, for example a message from the customer or
    a finding by the mechanic. This changes the work order. It cannot edit or
    delete existing notes."""
    try:
        order = workshop.add_note(order_id, note)
    except (LookupError, ValueError) as error:
        raise ToolError(str(error)) from None
    return f"Note added to {order['id']}. It now has {len(order['notes'])} note(s)."


# --------------------------------------------------------------------------- #
# Resources: the APPLICATION decides when to load these
# --------------------------------------------------------------------------- #
# A resource is read-only data with an address (a URI). Nothing is "called": the
# host reads it, usually because the user pointed at it, and puts the content
# into the conversation as context. Good for reference material the model
# should simply have in front of it.

@server.resource("workshop://price-list", name="price-list", title="Labour price list", mime_type="text/plain")
def price_list() -> str:
    """Fixed labour prices and the hourly rate, in EUR."""
    return workshop.price_list()


# A TEMPLATE: the part in braces is a variable. Reading workshop://workorders/WO-1042
# calls work_order("WO-1042"). A LookupError here becomes "Resource not found".
@server.resource(
    "workshop://workorders/{order_id}",
    name="work-order",
    title="Work order",
    mime_type="application/json",
)
def work_order(order_id: str) -> dict:
    """One work order as JSON. Replace {order_id} with an id such as WO-1042."""
    return workshop.get_order(order_id)


# --------------------------------------------------------------------------- #
# Prompts: the USER decides when to use these
# --------------------------------------------------------------------------- #
# A prompt is a reusable, tested piece of prompt text that the server's author
# ships with the server. Hosts list prompts in a menu (in Claude Code they show
# up as slash commands). The server only fills in the template and returns the
# messages; the host sends them to the model.

@server.prompt(title="Summarise a work order")
def intake_summary(
    order_id: Annotated[str, "The work order to summarise, e.g. 'WO-1042'."],
    audience: Annotated[str, "Who the summary is for: 'customer' (default) or 'mechanic'."] = "customer",
) -> str:
    """Draft a short status summary of a work order, for the customer or for a mechanic."""
    return workshop.intake_summary_text(order_id, audience)


if __name__ == "__main__":
    if os.environ.get("LAB_BREAK_STDOUT") == "1":
        # THE DELIBERATE BUG (see the module docstring). A harmless-looking
        # print() puts a line that is not JSON on the protocol channel.
        print("debug: workshop server starting", flush=True)
    server.serve_stdio()
