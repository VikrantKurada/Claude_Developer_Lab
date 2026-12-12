"""
The bicycle workshop as an MCP server, written with the official MCP Python SDK.

WHAT THIS FILE IS
-----------------
The same server as workshop_mini_server.py (same tools, resources and prompt,
same data), built the way a real project would build it: with the `mcp` package.
Read the two files side by side. Each decorator here has a twin there. What the
miniature spells out in lab/mcp_mini.py (reading lines, the handshake, building
schemas from type hints, turning exceptions into the right kind of error) the
SDK does for you, along with everything the miniature leaves out: the HTTP
transport, authorization, newer protocol revisions, pagination, validation.

    tools       parts_search, get_work_order, add_work_order_note
    resources   workshop://price-list   and the template   workshop://workorders/{order_id}
    prompt      intake_summary(order_id, audience="customer")

NEEDS
-----
The `mcp` package, version 2. It is in the project's virtual environment;
install it elsewhere with:  pip install "mcp[cli]"
(The SDK's documentation asks for Python 3.11 or newer; the 2.3.0 package
itself declares 3.10 as its minimum.)

HOW TO RUN
----------
Like every stdio server, this one is started by the AI application that uses
it, not by hand. To play that application yourself, start Python from the
project's virtual environment (.venv/Scripts/python on Windows, .venv/bin/python
elsewhere) in the project root and use the lab's small client:

    import sys
    from lab.mcp_mini import StdioClient
    with StdioClient("mcp_servers/workshop_server.py", python=sys.executable) as client:
        print(client.request("tools/list"))

mcp_servers/README.md has one-line versions of this and shows how to register
the server in Claude Code.

Started without the `mcp` package, this file prints what to install on standard
error and stops with exit code 1. Imported without it (the server object is the
module-level name `mcp`), it raises an ordinary ImportError for the importing
program to handle.

IF YOU MEET OLDER CODE
----------------------
In version 1 of the SDK the same class was called FastMCP:

    from mcp.server.fastmcp import FastMCP        # SDK v1 - fails on v2
    mcp = FastMCP("workshop")

In version 2 it is MCPServer and that old import raises ModuleNotFoundError with
a pointer to the migration guide. The decorators (@mcp.tool(), @mcp.resource(),
@mcp.prompt()) kept their names and arguments. Other parts of the SDK changed
as well, so read the migration guide before moving a v1 server over. A project
that must stay on v1 pins the dependency: mcp<2.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Any

# Do not write a __pycache__ folder next to workshop_data.py when we import it:
# a host may start this server from any Python, and the folder is only clutter.
sys.dont_write_bytecode = True

# Make `import workshop_data` (this folder) work however the file is started.
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import workshop_data as workshop                                      # noqa: E402

try:
    # SDK v2. (`from mcp.server import MCPServer` is the same class, shorter.)
    from mcp import MCPError
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ResourceNotFoundError, ToolError
    from mcp.types import INVALID_PARAMS, ToolAnnotations
    # pydantic is installed with the SDK. Field(description=...) attaches a
    # description to one argument; the SDK copies it into the input schema.
    from pydantic import Field
except ImportError as error:
    if __name__ != "__main__":
        # Imported by another program (a lesson, a test): pass the ImportError
        # on, so that program can catch it and carry on without the SDK.
        raise
    # Started as a server: explain and stop with exit code 1. The text goes to
    # STDERR because on a stdio server stdout is reserved for the protocol.
    print(
        f"This server needs the official MCP SDK, version 2 ({error}).\n"
        '  Install it:        pip install "mcp[cli]"\n'
        "  Or run the lab's standard-library version:  python mcp_servers/workshop_mini_server.py",
        file=sys.stderr,
    )
    raise SystemExit(1) from None

# The server object. The first argument is the server's name, reported to the
# client in the handshake. `instructions` is optional guidance a host may pass
# on to the model.
mcp = MCPServer(
    "workshop",
    version="1.0.0",
    instructions="Bicycle workshop desk: look up parts and work orders, add notes to work orders.",
)


# --------------------------------------------------------------------------- #
# Tools: the MODEL decides when to call these
# --------------------------------------------------------------------------- #
# The SDK reads the function exactly as the miniature does: name -> tool name,
# docstring -> description, type hints -> input schema, default value ->
# optional argument. It also VALIDATES the arguments against that schema before
# the function runs, and reports a failure to the model as a tool error.
#
# The return type matters too. The two lookup tools declare `-> dict[str, Any]`,
# so the SDK publishes an `outputSchema` for them and returns the dict twice: as
# JSON text in `content` (for the model) and as `structuredContent` (for
# programs). With SDK 2.3 a bare `-> dict` produces the text only, and `-> str`
# (the note tool below) produces the text plus structuredContent {"result": text}.

@mcp.tool(title="Search the parts catalogue", annotations=ToolAnnotations(read_only_hint=True))
def parts_search(
    query: Annotated[str, Field(description="Words to look for in part names, categories or SKUs, "
                                            "e.g. 'derailleur' or 'brake pads'.")],
    in_stock_only: Annotated[bool, Field(description="If true, leave out parts with zero stock.")] = False,
) -> dict[str, Any]:
    """Search the workshop's parts catalogue by keyword. Returns the matching
    parts with SKU, name, category, price in EUR and number in stock. Use it to
    check price and availability before quoting a repair. It does not order parts."""
    try:
        matches = workshop.search_parts(query, in_stock_only)
    except ValueError as error:
        # ToolError -> a normal result with isError true. The model reads the
        # text and can try again. (Returning the text instead of raising would
        # look like a SUCCESSFUL call to the model: never do that.)
        raise ToolError(str(error)) from None
    if not matches:
        raise ToolError(
            f"No part matches {query!r}. Try a single keyword such as a part type, "
            f"or one of the categories: {', '.join(workshop.categories())}."
        )
    return {"query": query, "count": len(matches), "parts": matches}


@mcp.tool(title="Look up a work order", annotations=ToolAnnotations(read_only_hint=True))
def get_work_order(
    order_id: Annotated[str, Field(description="The work order id, e.g. 'WO-1042'.")],
) -> dict[str, Any]:
    """Return one work order: bike, status, reported problem, diagnosis, parts
    needed (as SKUs), labour minutes, due date and notes. Use it when the user
    asks about a specific repair job."""
    try:
        return workshop.get_order(order_id)
    except LookupError as error:
        raise ToolError(str(error)) from None


# A WRITE tool: not read-only, adds without destroying, and two calls add two
# notes (not idempotent). Hosts use these hints to decide when to ask the user.
@mcp.tool(
    title="Add a note to a work order",
    annotations=ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False),
)
def add_work_order_note(
    order_id: Annotated[str, Field(description="The work order id, e.g. 'WO-1042'.")],
    note: Annotated[str, Field(description="The note to append, one or two sentences, at most 500 characters.")],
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
# A URI without braces is a direct resource (listed by resources/list). A URI
# with {braces} is a template (listed by resources/templates/list); the names in
# the braces must match the function's parameter names.

@mcp.resource("workshop://price-list", name="price-list", title="Labour price list", mime_type="text/plain")
def price_list() -> str:
    """Fixed labour prices and the hourly rate, in EUR."""
    return workshop.price_list()


@mcp.resource(
    "workshop://workorders/{order_id}",
    name="work-order",
    title="Work order",
    mime_type="application/json",
)
def work_order(order_id: str) -> dict:
    """One work order as JSON. Replace {order_id} with an id such as WO-1042."""
    try:
        return workshop.get_order(order_id)        # a dict is sent as JSON text
    except LookupError as error:
        # Resources have no isError: a failed read is always a protocol error.
        raise ResourceNotFoundError(str(error)) from None


# --------------------------------------------------------------------------- #
# Prompts: the USER decides when to use these
# --------------------------------------------------------------------------- #
# Returning a string produces one user message. Prompt arguments are always
# strings; one without a default is required, and the SDK rejects a request
# that leaves it out before this function runs.
#
# A prompt has no isError either. For an argument that is present but unusable
# (an unknown order id) we raise MCPError, which fails the request with the
# JSON-RPC error code we choose: -32602, "invalid params".

@mcp.prompt(title="Summarise a work order")
def intake_summary(
    order_id: Annotated[str, Field(description="The work order to summarise, e.g. 'WO-1042'.")],
    audience: Annotated[str, Field(description="Who the summary is for: 'customer' (default) or 'mechanic'.")] = "customer",
) -> str:
    """Draft a short status summary of a work order, for the customer or for a mechanic."""
    try:
        return workshop.intake_summary_text(order_id, audience)
    except (LookupError, ValueError) as error:
        raise MCPError(INVALID_PARAMS, str(error)) from None


if __name__ == "__main__":
    # run() with no argument serves over stdio: it reads JSON-RPC messages from
    # standard input and writes them to standard output until the client closes
    # the input. The SDK's own log lines go to standard error.
    # mcp.run(transport="streamable-http") would serve the same server over HTTP.
    mcp.run()
