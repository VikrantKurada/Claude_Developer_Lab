#!/usr/bin/env python3
"""workshop_server.py - a tiny MCP server for the pretend bicycle workshop.

Registered in .mcp.json under the name "workshop", so Claude Code shows its
tools as  mcp__workshop__<tool>  (the names the permission rules in
.claude/settings.json refer to).

Transport: stdio. The client starts this file as a child process and the two
sides exchange JSON-RPC 2.0 messages, one JSON object per line. stdout
carries protocol messages ONLY; anything else must go to stderr.

Protocol revisions: 2025-11-25 and 2025-06-18. In both, a connection opens
with a handshake: the client sends "initialize", the server answers, the
client sends the notification "notifications/initialized". The newest
revision of the specification (2026-07-28) drops that handshake and starts
with a method called "server/discover" instead. This server does not speak
it and answers "Method not found", which is how a client that knows both
styles recognises an older server and falls back to "initialize".

Two kinds of failure, as the specification separates them:
    protocol error   the REQUEST is wrong (unknown method, unknown tool,
                     malformed parameters). Answered with a JSON-RPC "error".
    tool error       the request is fine but the tool could not do the job
                     (no such work order, a missing or wrong argument, a
                     refund without an approver). Answered with a normal
                     result that carries "isError": true and a text the
                     model can read and act on.

Written with the standard library so the wire format stays visible. A real
server would use an MCP SDK. Nothing here changes any file: the "refund"
tool only validates and answers.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# Do not leave __pycache__ folders in the workspace when the imports below run.
sys.dont_write_bytecode = True

from services.billing import invoice  # noqa: E402
from services.workorders import orders  # noqa: E402

# Newest first. The first entry is what the server offers when a client asks
# for a revision that is not in this list.
SUPPORTED_VERSIONS = ("2025-11-25", "2025-06-18")

# JSON-RPC error codes used below.
PARSE_ERROR = -32700       # the line was not valid JSON
INVALID_REQUEST = -32600   # valid JSON, but not a request object
METHOD_NOT_FOUND = -32601  # the server has no such method
INVALID_PARAMS = -32602    # the method exists, its parameters are wrong


class ProtocolError(Exception):
    """The request itself is wrong. Becomes a JSON-RPC "error" answer."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code
        self.message = message


def _schema(**properties):
    """A JSON Schema for an argument object in which every field is required."""
    return {"type": "object", "properties": properties, "required": list(properties)}


TEXT = {"type": "string"}
CENTS = {"type": "integer", "description": "Amount in cents"}
TOOLS = [
    {"name": "parts_search", "description": "Search the parts list by name or SKU.",
     "inputSchema": _schema(query=TEXT)},
    {"name": "workorders_get", "description": "Read one work order, for example WO-1042.",
     "inputSchema": _schema(order_id=TEXT)},
    {"name": "payments_refund_preview",
     "description": "Check a refund WITHOUT making it. Read-only.",
     "inputSchema": _schema(order_id=TEXT, amount_cents=CENTS)},
    {"name": "payments_refund",
     "description": "Issue a refund (pretend). Above 100.00 an approver is required.",
     "inputSchema": {"type": "object", "required": ["order_id", "amount_cents"],
                     "properties": {"order_id": TEXT, "amount_cents": CENTS,
                                    "approved_by": TEXT}}},
]
SCHEMAS = {tool["name"]: tool["inputSchema"] for tool in TOOLS}


def check_arguments(name, args):
    """Compare the arguments with the tool's schema; raise ValueError if off.

    Only what these four tools need: required fields, text, whole numbers.
    """
    schema = SCHEMAS[name]
    for field in schema["required"]:
        if field not in args:
            raise ValueError("missing argument '%s'" % field)
    for field, value in args.items():
        kind = schema["properties"].get(field, {}).get("type")
        if kind == "string" and not isinstance(value, str):
            raise ValueError("argument '%s' must be text" % field)
        # bool is a kind of int in Python, so it is ruled out by name.
        if kind == "integer" and (not isinstance(value, int) or isinstance(value, bool)):
            raise ValueError("argument '%s' must be a whole number" % field)


def call_tool(name, args):
    """Run one tool and return plain text for the model."""
    check_arguments(name, args)
    if name == "parts_search":
        return json.dumps(orders.search_parts(args["query"]))
    if name == "workorders_get":
        return json.dumps(orders.get_work_order(args["order_id"]))
    if name == "payments_refund_preview":
        orders.get_work_order(args["order_id"])
        limit = invoice.REFUND_APPROVAL_LIMIT_CENTS
        needs = args["amount_cents"] > limit
        return json.dumps({"would_refund_cents": args["amount_cents"],
                           "needs_approval": needs})
    # The only tool left: handle() has already refused unknown names.
    orders.get_work_order(args["order_id"])
    record = invoice.check_refund(args["amount_cents"], args.get("approved_by"))
    return "PRETEND refund recorded, nothing was paid: " + json.dumps(record)


def handle(message):
    """Return the result for one JSON-RPC request, or raise ProtocolError."""
    method = message.get("method")
    params = message.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ProtocolError(INVALID_PARAMS, "Invalid params: 'params' must be an object")

    if method == "initialize":
        # Version negotiation: answer with the client's revision when this
        # server supports it, otherwise with the newest one it does support.
        # The client then decides whether it can work with that.
        requested = params.get("protocolVersion")
        version = requested if requested in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0]
        return {"protocolVersion": version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "workshop", "version": "1.0.0"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(name, str):
            raise ProtocolError(INVALID_PARAMS, "Invalid params: 'name' must be a tool name")
        if name not in SCHEMAS:
            raise ProtocolError(INVALID_PARAMS, "Unknown tool: %s" % name)
        if not isinstance(args, dict):
            raise ProtocolError(INVALID_PARAMS, "Invalid params: 'arguments' must be an object")
        try:
            text = call_tool(name, args)
            return {"content": [{"type": "text", "text": text}], "isError": False}
        except Exception as error:  # a tool failure is reported to the model
            # str() of a KeyError puts quotes around the text; args[0] is
            # the plain message.
            reason = error.args[0] if isinstance(error, KeyError) and error.args else error
            return {"content": [{"type": "text", "text": "Error: %s" % reason}],
                    "isError": True}
    raise ProtocolError(METHOD_NOT_FOUND, "Method not found: %s" % method)


def send(reply):
    """Write one protocol message: a single line of JSON on stdout."""
    sys.stdout.buffer.write((json.dumps(reply) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()


def main():
    print("workshop server: database setting is %s"
          % os.environ.get("WORKSHOP_DB", "(unset)"), file=sys.stderr)
    # The loop ends when the client closes stdin, which is how a stdio
    # client asks its server to stop.
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        try:
            message = json.loads(raw.decode("utf-8"))
        except ValueError:
            # No id could be read, so the error answer carries none.
            send({"jsonrpc": "2.0",
                  "error": {"code": PARSE_ERROR, "message": "Parse error"}})
            continue
        if not isinstance(message, dict) or not isinstance(message.get("method"), str):
            reply = {"jsonrpc": "2.0",
                     "error": {"code": INVALID_REQUEST, "message": "Invalid Request"}}
            if isinstance(message, dict) and isinstance(message.get("id"), (str, int)):
                reply["id"] = message["id"]
            send(reply)
            continue
        if "id" not in message:
            continue  # a notification (for example notifications/initialized)
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        try:
            reply["result"] = handle(message)
        except ProtocolError as error:
            reply["error"] = {"code": error.code, "message": error.message}
        send(reply)


if __name__ == "__main__":
    main()
