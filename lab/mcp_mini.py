"""
A miniature MCP server and client in standard-library Python, for teaching.

WHAT MCP IS, IN ONE PARAGRAPH
-----------------------------
The Model Context Protocol (MCP) is an open standard for plugging capabilities
into AI applications. A SERVER is a small program that describes what it offers.
A HOST is the AI application (Claude Code, a chat app, your own agent); inside
it, one CLIENT per server holds the connection. A server offers three kinds of
things, each controlled by a different party:

    tools      functions the MODEL decides to call     tools/list, tools/call
    resources  read-only data the APPLICATION loads    resources/list, resources/read
    prompts    message templates the USER picks        prompts/list, prompts/get

THE WIRE FORMAT: JSON-RPC 2.0
-----------------------------
    request       {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {...}}
    response      {"jsonrpc": "2.0", "id": 1, "result": {...}}           (same id)
               or {"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "..."}}
    notification  {"jsonrpc": "2.0", "method": "notifications/initialized"}
                  (no "id": a notification is never answered)

Over the STDIO transport the host starts the server as a child process and the
two exchange these objects as single lines of text: requests go to the server's
standard input, responses come back on its standard output.

WHAT IS IN THIS FILE
--------------------
    MiniServer    decorators that register tools, resources and prompts; handle(),
                  which turns one message into one response; serve_stdio()
    StdioClient   starts a server as a subprocess, performs the handshake, sends
                  requests, records every line, always shuts the server down
    helpers       convert MCP tools and tool results into Claude API shapes

THIS IS A TEACHING MINIATURE. REAL PROJECTS USE THE OFFICIAL SDK.
----------------------------------------------------------------
The official Python SDK (`pip install mcp`) does all of this properly; the same
server written with it is mcp_servers/workshop_server.py. This file exists so you
can read every line that crosses the wire. It speaks protocol revision
2025-11-25, the newest one that opens with the `initialize` handshake, and
deliberately leaves out:

  * the Streamable HTTP transport and authorization (see lesson 4.6)
  * revision 2026-07-28, which removes the handshake (and `ping`): every
    request carries the protocol version in `_meta`, and servers answer
    `server/discover`. (This server answers that method with "Method not
    found". A client that speaks both generations takes such an error as its
    cue to fall back to `initialize`.)
  * pagination, list-changed notifications, subscriptions, progress, cancellation
  * image, audio and binary content, `outputSchema`, icons
  * requests from server to client (sampling, roots, elicitation)
  * checking argument TYPES against the schema, concurrency, async handlers

Specification: https://modelcontextprotocol.io/specification/2025-11-25
"""

from __future__ import annotations

import atexit
import inspect
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import types
import typing
from typing import Any, Callable

# A protocol revision is named by a date. Client and server must agree on one
# before any real work happens; that is the first job of `initialize`.
PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_VERSIONS = ("2025-11-25", "2025-06-18")

# JSON-RPC error codes. The first five come from JSON-RPC 2.0 itself.
PARSE_ERROR = -32700        # the line was not valid JSON
INVALID_REQUEST = -32600    # valid JSON, but not a JSON-RPC message
METHOD_NOT_FOUND = -32601   # the server has no such method
INVALID_PARAMS = -32602     # the method exists, its parameters are wrong
INTERNAL_ERROR = -32603     # the server itself failed
# MCP's code for "no resource has this URI" in revision 2025-11-25. Revision
# 2026-07-28 renumbers it to -32602, and the official SDK already answers
# -32602, so a careful client treats both as "not found".
RESOURCE_NOT_FOUND = -32002


class ToolError(Exception):
    """Raise inside a tool for a failure THE MODEL should read and react to
    ("no such order; valid ids are ..."). It becomes a normal result marked
    `isError: true`, so the model sees the text and can try again."""


class ProtocolError(Exception):
    """A JSON-RPC error: the REQUEST was wrong (unknown method, unknown tool,
    missing parameter). It travels in the `error` member of a response and is
    addressed to the host and its developer. A host may pass it on to the
    model, but a model can rarely repair a request it did not build.
    The server raises it to send one; StdioClient.request() raises it on
    receiving one."""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"{message} (JSON-RPC error {code})")
        self.code, self.message, self.data = code, message, data


class TransportError(RuntimeError):
    """The connection failed: the server did not start, exited, stayed silent,
    or wrote something to stdout that is not a JSON-RPC message."""


def log(text: str) -> None:
    """Write a log line to STANDARD ERROR, never to standard output.

    On the stdio transport, stdout IS the protocol channel: the specification
    forbids a server to write anything there that is not an MCP message. One
    stray print() and the client reads a line that is not JSON. stderr is free
    for logs; the client may show, store or ignore them."""
    print(text, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# From Python type hints to JSON Schema
# --------------------------------------------------------------------------- #
# Every tool publishes an `inputSchema`: a JSON Schema object describing its
# arguments. It is how the model learns what it may send. A schema written by
# hand next to the function tends to drift away from it, so (like the official
# SDK) we derive the schema from the function's signature.

_JSON_TYPE = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def schema_for(hint: Any) -> dict:
    """One type hint -> one JSON Schema fragment.

        str                         {"type": "string"}
        list[str]                   {"type": "array", "items": {"type": "string"}}
        Literal["a", "b"]           {"type": "string", "enum": ["a", "b"]}
        int | None                  {"type": "integer"}
        Annotated[str, "the text"]  {"type": "string", "description": "the text"}
    """
    description = None
    if typing.get_origin(hint) is typing.Annotated:
        # Annotated[T, "text"] attaches a note to a type. We use it as the
        # argument's description, the part of a schema a model leans on most.
        hint, *notes = typing.get_args(hint)
        description = next((note for note in notes if isinstance(note, str)), None)
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is typing.Literal:
        schema = {"type": _JSON_TYPE.get(type(args[0]), "string"), "enum": list(args)}
    elif origin is list and args:
        schema = {"type": "array", "items": schema_for(args[0])}
    elif origin in (typing.Union, types.UnionType):          # "X | None": describe X
        real = [arg for arg in args if arg is not type(None)]
        schema = schema_for(real[0]) if len(real) == 1 else {}
    elif (origin or hint) in _JSON_TYPE:
        schema = {"type": _JSON_TYPE[origin or hint]}
    else:
        schema = {}                                          # unknown hint: accept anything
    if description:
        schema["description"] = description
    return schema


def input_schema(function: Callable) -> dict:
    """Build a tool's `inputSchema` from a function signature. A parameter
    without a default is required; one with a default is optional.
    `additionalProperties: false` means "no arguments other than these"."""
    hints = typing.get_type_hints(function, include_extras=True)
    properties: dict[str, dict] = {}
    required: list[str] = []
    for name, parameter in inspect.signature(function).parameters.items():
        properties[name] = schema_for(hints.get(name))
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
        else:
            properties[name]["default"] = parameter.default
    schema: dict = {"type": "object", "properties": properties, "additionalProperties": False}
    if required:
        schema["required"] = required
    return schema


def _describe(descriptor: dict, function: Callable, title: str | None, description: str | None) -> dict:
    """Add the fields every DESCRIPTOR shares. A descriptor is the JSON a client
    receives from a */list request. `title` is a display name for people;
    `description` defaults to the function's docstring."""
    if title:
        descriptor["title"] = title
    descriptor["description"] = description or inspect.getdoc(function) or ""
    return descriptor


def _as_text(value: Any) -> str:
    """Tools and resources may return text or plain data; data travels as JSON text."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# The server
# --------------------------------------------------------------------------- #

class MiniServer:
    """A registry of tools, resources and prompts plus the code that answers
    protocol messages about them.

        server = MiniServer("workshop")

        @server.tool()
        def add(a: int, b: int) -> int:
            "Add two numbers."            # the docstring becomes the description
            return a + b

        server.serve_stdio()              # or, in a test: server.handle({...})
    """

    def __init__(self, name: str, version: str = "0.1.0", instructions: str | None = None) -> None:
        self.name, self.version, self.instructions = name, version, instructions
        # Each registry maps a public name to (descriptor, function).
        self._tools: dict[str, tuple[dict, Callable]] = {}
        self._resources: dict[str, tuple[dict, Callable]] = {}
        self._templates: list[tuple[dict, Callable, re.Pattern]] = []
        self._prompts: dict[str, tuple[dict, Callable]] = {}
        self.initialized = False          # True once the client has confirmed the handshake
        # Method name -> the function that produces its `result`.
        self._methods: dict[str, Callable[[dict], dict]] = {
            "initialize": self._initialize,
            "ping": lambda params: {},    # "are you alive?" - the answer is an empty result
            "tools/list": lambda params: {"tools": [d for d, _ in self._tools.values()]},
            "tools/call": self._call_tool,
            "resources/list": lambda params: {"resources": [d for d, _ in self._resources.values()]},
            "resources/templates/list": lambda params: {"resourceTemplates": [d for d, _, _ in self._templates]},
            "resources/read": self._read_resource,
            "prompts/list": lambda params: {"prompts": [d for d, _ in self._prompts.values()]},
            "prompts/get": self._get_prompt,
        }

    # ---- registration: three decorators ------------------------------------

    def tool(self, name: str | None = None, *, title: str | None = None,
             description: str | None = None, annotations: dict | None = None) -> Callable:
        """Register a function as a TOOL, something the model may call.

        The name defaults to the function name. The description is what the
        model reads to decide WHEN to call the tool, so it deserves care.
        `annotations` are optional behaviour hints such as {"readOnlyHint": True}.
        A host may use them to decide whether to ask the user first; it should
        not trust them from a server it does not trust."""
        def register(function: Callable) -> Callable:
            descriptor = _describe({"name": name or function.__name__}, function, title, description)
            descriptor["inputSchema"] = input_schema(function)
            if annotations:
                descriptor["annotations"] = annotations
            self._tools[descriptor["name"]] = (descriptor, function)
            return function
        return register

    def resource(self, uri: str, *, name: str | None = None, title: str | None = None,
                 description: str | None = None, mime_type: str = "text/plain") -> Callable:
        """Register a function as a RESOURCE: read-only data addressed by a URI.

        A plain URI ("workshop://price-list") is a DIRECT resource: listed by
        resources/list, function without arguments. A URI with {braces}
        ("workshop://workorders/{order_id}") is a TEMPLATE: listed by
        resources/templates/list, it stands for a family of resources, and the
        function receives the values found in the braces. The function runs only
        when a client reads the resource; it should raise LookupError (KeyError
        is one) when the requested item does not exist."""
        def register(function: Callable) -> Callable:
            is_template = "{" in uri
            address = {"uriTemplate" if is_template else "uri": uri, "name": name or function.__name__}
            descriptor = _describe(address, function, title, description)
            descriptor["mimeType"] = mime_type
            if is_template:
                # "a://b/{x}" becomes the regular expression ^a://b/(?P<x>[^/]+)$ .
                # A placeholder matches anything except "/", so a value can never
                # spill into another path segment.
                parts = re.split(r"\{(\w+)\}", uri)          # text, name, text, name, ...
                pattern = "".join(f"(?P<{part}>[^/]+)" if index % 2 else re.escape(part)
                                  for index, part in enumerate(parts))
                self._templates.append((descriptor, function, re.compile(f"^{pattern}$")))
            else:
                self._resources[uri] = (descriptor, function)
            return function
        return register

    def prompt(self, name: str | None = None, *, title: str | None = None,
               description: str | None = None) -> Callable:
        """Register a function as a PROMPT: a reusable message template that a
        person picks, typically from a slash-command menu.

        The function's parameters become the prompt's arguments. Prompt
        arguments are always STRINGS: there is no schema, only a name, a
        description and a required flag. The function returns the text of one
        user message, or a list of {"role": ..., "content": "text"} messages."""
        def register(function: Callable) -> Callable:
            hints = typing.get_type_hints(function, include_extras=True)
            arguments = []
            for parameter_name, parameter in inspect.signature(function).parameters.items():
                argument: dict = {"name": parameter_name}
                note = schema_for(hints.get(parameter_name)).get("description")
                if note:
                    argument["description"] = note
                argument["required"] = parameter.default is inspect.Parameter.empty
                arguments.append(argument)
            descriptor = _describe({"name": name or function.__name__}, function, title, description)
            descriptor["arguments"] = arguments
            self._prompts[descriptor["name"]] = (descriptor, function)
            return function
        return register

    # ---- one message in, one response out ----------------------------------

    def handle(self, message: Any) -> dict | None:
        """Answer one decoded JSON-RPC message.

        Returns the response to send, or None when nothing must be sent. Nothing
        is read or written here, which makes it easy to test: build a dict, call
        handle(), inspect the dict that comes back. The same function can sit
        behind any transport (stdio below, HTTP in lesson 4.6).

        Not enforced, to keep the miniature small: the rule that `initialize`
        comes before any other request."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return _error(None, INVALID_REQUEST, "Invalid Request: expected a JSON-RPC 2.0 object")
        method, request_id = message.get("method"), message.get("id")
        # MCP is stricter than plain JSON-RPC about ids: a request id must be a
        # string or an integer, never null. (bool is excluded by hand because
        # Python counts True and False as integers.)
        id_is_usable = isinstance(request_id, str) or (isinstance(request_id, int) and not isinstance(request_id, bool))
        if not isinstance(method, str):
            # No method: a response (we never asked anything, so ignore it) or nonsense.
            is_response = "result" in message or "error" in message
            return None if is_response else _error(request_id if id_is_usable else None,
                                                   INVALID_REQUEST, "Invalid Request: no method")
        if "id" not in message:
            # A NOTIFICATION. The rule is absolute: never answer one, not even
            # with an error. The only one this server acts on ends the handshake.
            if method == "notifications/initialized":
                self.initialized = True
            return None
        if not id_is_usable:
            # The id is unusable, so the error cannot echo it and goes out without one.
            return _error(None, INVALID_REQUEST, "Invalid Request: the id must be a string or an integer")
        try:
            if method not in self._methods:
                raise ProtocolError(METHOD_NOT_FOUND, f"Method not found: {method}")
            params = message.get("params")
            if params is None:
                params = {}                                  # `params` may be left out
            if not isinstance(params, dict):
                # MCP parameters are always passed by name, in a JSON object.
                raise ProtocolError(INVALID_PARAMS, "Invalid params: 'params' must be a JSON object")
            result = self._methods[method](params)
        except ProtocolError as error:
            return _error(request_id, error.code, error.message, error.data)
        except Exception:                                    # noqa: BLE001 - a bug in the server
            # Tell the client only THAT something broke. The details (which may
            # contain paths or data) go to the log, not across the wire.
            log(traceback.format_exc())
            return _error(request_id, INTERNAL_ERROR, "Internal error")
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    # ---- the methods --------------------------------------------------------

    def _initialize(self, params: dict) -> dict:
        """The handshake. The client names the protocol revision it wants; the
        server answers with the revision to use, its CAPABILITIES (which feature
        groups exist here) and its name. Version rule: a server that supports
        the requested revision answers with the same one; otherwise with one it
        does support, and the client decides whether to carry on."""
        requested = params.get("protocolVersion")
        # A server declares only what it has. `listChanged: false` means "I will
        # not notify you when this list changes" (ours never does).
        capabilities: dict = {}
        if self._tools:
            capabilities["tools"] = {"listChanged": False}
        if self._resources or self._templates:
            capabilities["resources"] = {"subscribe": False, "listChanged": False}
        if self._prompts:
            capabilities["prompts"] = {"listChanged": False}
        result: dict = {
            "protocolVersion": requested if requested in SUPPORTED_VERSIONS else PROTOCOL_VERSION,
            "capabilities": capabilities,
            "serverInfo": {"name": self.name, "version": self.version},
        }
        if self.instructions:
            result["instructions"] = self.instructions      # usage hints a host may show the model
        return result

    def _call_tool(self, params: dict) -> dict:
        """tools/call, and the most important distinction in MCP error handling.

        PROTOCOL ERROR (a JSON-RPC `error`): the request itself is wrong, e.g.
        the tool does not exist or `arguments` is not a JSON object. That is a
        bug in the host; a host may show it to the model, but the model can
        rarely repair it.
        TOOL EXECUTION ERROR (a normal `result` with `isError: true`): the call
        was understood but failed - a bad argument, a missing record, a system
        that is down. The text goes to the model, which can correct itself and
        try again. Arguments that fail validation belong here too."""
        name, arguments = params.get("name"), params.get("arguments")
        if arguments is None:
            arguments = {}                                   # `arguments` may be left out
        if not isinstance(name, str) or name not in self._tools:
            raise ProtocolError(INVALID_PARAMS, f"Unknown tool: {name}")
        if not isinstance(arguments, dict):
            raise ProtocolError(INVALID_PARAMS, "Invalid params: 'arguments' must be a JSON object")
        function = self._tools[name][1]
        try:
            # The arguments were written by a model, and models get them wrong
            # now and then. bind() checks the NAMES (missing or unknown ones)
            # without running the tool. Types are not checked here; the SDK does.
            inspect.signature(function).bind(**arguments)
        except TypeError as error:
            return _tool_result(f"Invalid arguments for tool {name}: {error}.", is_error=True)
        try:
            return _tool_result(function(**arguments))
        except ToolError as error:                           # a failure the tool's author foresaw
            return _tool_result(str(error), is_error=True)
        except ProtocolError:
            raise
        except Exception:                                    # noqa: BLE001 - a bug in the tool
            # Still a result the model can read, but without internal details.
            log(traceback.format_exc())
            return _tool_result(f"Error executing tool {name}", is_error=True)

    def _read_resource(self, params: dict) -> dict:
        """resources/read: find the function behind a URI and return its content.
        There is no isError here: a resource is read by the application, not
        called by the model, so every failure is a protocol error."""
        uri = params.get("uri")
        if not isinstance(uri, str):
            raise ProtocolError(INVALID_PARAMS, "resources/read needs a string 'uri'")
        not_found = ProtocolError(RESOURCE_NOT_FOUND, "Resource not found", {"uri": uri})
        try:
            if uri in self._resources:                       # a direct resource
                descriptor, function = self._resources[uri]
                value = function()
            else:                                            # otherwise try each template
                for descriptor, function, pattern in self._templates:
                    match = pattern.match(uri)
                    if match:
                        value = function(**match.groupdict())
                        break
                else:
                    raise not_found
        except LookupError:                                  # the function found no such item
            raise not_found from None
        # `contents` is a list because one URI may yield several parts. Each part
        # repeats the URI and states its MIME type (what kind of data it is).
        return {"contents": [{"uri": uri, "mimeType": descriptor["mimeType"], "text": _as_text(value)}]}

    def _get_prompt(self, params: dict) -> dict:
        """prompts/get: fill the template with the user's arguments and return
        ready-made messages. The server only RETURNS them; sending them to a
        model is the host's job."""
        name, arguments = params.get("name"), params.get("arguments")
        if arguments is None:
            arguments = {}                                   # `arguments` may be left out
        if not isinstance(name, str) or name not in self._prompts:
            raise ProtocolError(INVALID_PARAMS, f"Unknown prompt: {name}")
        if not isinstance(arguments, dict):
            raise ProtocolError(INVALID_PARAMS, "Invalid params: 'arguments' must be a JSON object")
        descriptor, function = self._prompts[name]
        known = [argument["name"] for argument in descriptor["arguments"]]
        missing = [a["name"] for a in descriptor["arguments"] if a["required"] and a["name"] not in arguments]
        if missing:
            raise ProtocolError(INVALID_PARAMS, f"Missing required arguments: {', '.join(missing)}")
        try:
            value = function(**{key: str(arguments[key]) for key in known if key in arguments})
        except (LookupError, ValueError) as error:           # present, but unusable
            raise ProtocolError(INVALID_PARAMS, str(error)) from None
        if isinstance(value, str):
            value = [{"role": "user", "content": value}]
        # A prompt message carries exactly one content block; here always text.
        messages = [{"role": item["role"], "content": {"type": "text", "text": item["content"]}} for item in value]
        return {"description": descriptor["description"], "messages": messages}

    # ---- the stdio transport ------------------------------------------------

    def serve_stdio(self) -> None:
        """Serve until the client closes our standard input.

        The whole stdio transport: the client starts this program as a child
        process; each message is ONE line of UTF-8 JSON ending in a newline; a
        message never contains a raw newline (json.dumps writes a newline inside
        a string as the two characters backslash and n, so that holds). There is
        no "goodbye" message: the client closes stdin, the loop ends, the
        process exits.

        We use the BINARY streams (`.buffer`) and encode by hand. On Windows the
        text streams may use a legacy encoding and rewrite line endings; the
        protocol demands UTF-8, so we take no chances."""
        log(f"[{self.name}] ready on stdio, protocol {PROTOCOL_VERSION} (logs go to stderr)")
        for raw_line in sys.stdin.buffer:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                response: dict | None = _error(None, PARSE_ERROR, "Parse error: the line is not valid JSON")
            else:
                if isinstance(message, dict):
                    log(f"[{self.name}] received {message.get('method', 'a response')}")
                response = self.handle(message)
            if response is not None:
                try:
                    sys.stdout.buffer.write(json.dumps(response).encode("utf-8") + b"\n")
                    # Flush after every message: output to a pipe is buffered, and
                    # an unflushed response leaves the client waiting forever.
                    sys.stdout.buffer.flush()
                except OSError:                              # the client has gone away
                    break
        log(f"[{self.name}] stdin closed, exiting")


def _error(request_id: Any, code: int, message: str, data: Any = None) -> dict:
    """Build a JSON-RPC error response. It echoes the request's id so the client
    can match it; the id is left out only when the request's id could not be
    read (the line was not JSON) or is not a usable id."""
    error: dict = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    response: dict = {"jsonrpc": "2.0", "error": error}
    if request_id is not None:
        response["id"] = request_id
    return response


def _tool_result(value: Any, is_error: bool = False) -> dict:
    """Wrap what a tool returned in the tools/call result shape.

    `content` is a list of content blocks; here always one text block. When the
    tool returned a dict, the same data is also sent as `structuredContent`:
    programs use that without parsing text, while a model reads the text."""
    result: dict = {"content": [{"type": "text", "text": _as_text(value)}], "isError": is_error}
    if isinstance(value, dict) and not is_error:
        result["structuredContent"] = value
    return result


# --------------------------------------------------------------------------- #
# The client
# --------------------------------------------------------------------------- #

class StdioClient:
    """Start an MCP server as a subprocess and talk to it over stdio.

        with StdioClient("mcp_servers/workshop_mini_server.py") as client:
            tools = client.request("tools/list")["tools"]
            result = client.request("tools/call", {"name": "parts_search",
                                                   "arguments": {"query": "chain"}})
        for direction, line in client.transcript:      # every line that crossed the wire
            print("->" if direction == "send" else "<-", line)

    script, args   the server program and its arguments. It is started with
                   `python` (default: sys.executable, the Python running right
                   now - the reliable way to start Python on any system). Pass
                   another interpreter's path to run the server in a different
                   environment, e.g. the project's .venv for the SDK server.
    env            extra environment variables for the server. This is how a
                   stdio server receives its settings and credentials.
    timeout        seconds to wait for each response
    initialize     perform the handshake at once (False: call initialize() yourself)

    Leaving the `with` block (or calling close()) always ends the subprocess."""

    def __init__(self, script: Any, *, args: tuple | list = (), python: Any = None,
                 env: dict | None = None, timeout: float = 10.0, initialize: bool = True) -> None:
        interpreter = str(python or sys.executable)
        if os.path.isfile(interpreter):
            # Windows cannot start a program from a relative path written with
            # forward slashes (".venv/Scripts/python.exe"). An absolute path
            # works everywhere, so an interpreter given as a file path is made
            # absolute. A bare command name such as "python3" is left alone and
            # found through PATH as usual.
            interpreter = os.path.abspath(interpreter)
        self.command = [interpreter, *(str(part) for part in (script, *args))]
        self.timeout = timeout
        self.transcript: list[tuple[str, str]] = []   # ("send" | "recv", the exact JSON line)
        self.stderr_lines: list[str] = []             # the server's log output so far
        self.server: dict = {}                        # the `initialize` result, once known
        self._next_id = 0
        self._closed = False
        self._incoming: queue.Queue = queue.Queue()   # stdout lines; None marks the end
        try:
            self.process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env={**os.environ, **(env or {})})
        except OSError as error:
            raise TransportError(f"Could not start the server {self.command}: {error}") from None
        # Two background threads drain the server's two output pipes. Reading a
        # pipe blocks, so without threads we could neither give up on a silent
        # server nor keep stderr from filling up (a full pipe freezes its writer).
        self._threads = [
            threading.Thread(target=self._drain, args=(self.process.stdout, self._incoming.put, True), daemon=True),
            threading.Thread(target=self._drain, args=(self.process.stderr, self.stderr_lines.append, False), daemon=True),
        ]
        for thread in self._threads:
            thread.start()
        atexit.register(self.close)                   # a safety net if the caller forgets close()
        if initialize:
            try:
                self.initialize()
            except BaseException:
                self.close()                          # never leave a half-started server behind
                raise

    @staticmethod
    def _drain(pipe: Any, deliver: Callable, mark_end: bool) -> None:
        """Runs in a background thread: pass on each line the server writes."""
        for raw_line in pipe:
            deliver(raw_line.decode("utf-8", "replace").rstrip("\r\n"))
        if mark_end:
            deliver(None)                             # the pipe closed: the server is gone

    def __enter__(self) -> "StdioClient":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def _send(self, message: dict) -> None:
        line = json.dumps(message)                    # one line: json.dumps emits no raw newline
        self.transcript.append(("send", line))
        try:
            self.process.stdin.write(line.encode("utf-8") + b"\n")
            self.process.stdin.flush()
        except (OSError, ValueError):
            raise TransportError("The server is not reading its input (it has exited)." + self._log_tail()) from None

    def _receive(self, timeout: float) -> dict:
        try:
            line = self._incoming.get(timeout=timeout)
        except queue.Empty:
            raise TransportError(f"No response from the server within {timeout} seconds.") from None
        if line is None:
            raise TransportError("The server closed its output (it has exited)." + self._log_tail())
        self.transcript.append(("recv", line))
        try:
            message = json.loads(line)
        except ValueError:
            message = None
        if not isinstance(message, dict):
            # A production client might skip such a line. We stop, loudly: this
            # is the classic stdio bug, a server that printed something other
            # than a protocol message to stdout.
            raise TransportError(f"The server wrote a line to stdout that is not a JSON-RPC message: {line!r}")
        return message

    def _log_tail(self) -> str:
        time.sleep(0.1)                               # let the stderr thread catch up
        tail = self.stderr_lines[-5:]
        return ("\nLast lines of its stderr:\n  " + "\n  ".join(tail)) if tail else ""

    def request(self, method: str, params: dict | None = None, *, timeout: float | None = None) -> dict:
        """Send a request and wait for ITS response. Returns the `result`.

        Raises ProtocolError (.code, .message, .data) when the server answers
        with a JSON-RPC error, TransportError when no usable answer arrives.
        A tool that fails does NOT raise: it returns a result with isError true."""
        self._next_id += 1                            # an id must be unique within a connection
        message: dict = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)
        while True:
            reply = self._receive(timeout or self.timeout)
            # Match the response to the request by id. Anything else (a log
            # notification from the server, say) stays in the transcript and
            # is otherwise ignored; we keep waiting for our answer.
            if "method" not in reply and reply.get("id") == self._next_id:
                if "error" in reply:
                    error = reply["error"]
                    raise ProtocolError(error.get("code"), error.get("message"), error.get("data"))
                return reply.get("result", {})

    def notify(self, method: str, params: dict | None = None) -> None:
        """Send a notification: a message without an id, which gets no answer."""
        message: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        self._send(message)

    def initialize(self) -> dict:
        """The opening handshake, three messages:

            client -> server   `initialize` request: revision wanted, client capabilities, client name
            server -> client   response: revision to use, server capabilities, server name
            client -> server   `notifications/initialized`: "understood, normal work can begin"

        Our capabilities are empty: this client offers the server nothing extra."""
        self.server = self.request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "lab-mini-client", "version": "0.1.0"},
        })
        if self.server.get("protocolVersion") not in SUPPORTED_VERSIONS:
            # The server proposed a revision we do not speak: disconnect.
            raise TransportError(f"The server wants protocol {self.server.get('protocolVersion')!r}, "
                                 f"this client speaks {SUPPORTED_VERSIONS}.")
        self.notify("notifications/initialized")
        return self.server

    def close(self) -> int | None:
        """Shut the server down the way the specification describes for stdio:
        close its input, wait for it to exit, and only if it does not, terminate
        it, then kill it. Safe to call twice. Returns the server's exit code.
        Afterwards `stderr_lines` holds everything the server logged."""
        if self._closed:
            return self.process.returncode
        self._closed = True
        atexit.unregister(self.close)                 # the safety net is no longer needed
        try:
            self.process.stdin.close()                # end of input means "please exit"
        except OSError:
            pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.terminate()                  # ask firmly (on Windows this already kills)
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()                   # last resort
                self.process.wait()
        for thread in self._threads:                  # let the readers collect the last lines
            thread.join(timeout=2)
        self.process.stdout.close()
        self.process.stderr.close()
        return self.process.returncode


# --------------------------------------------------------------------------- #
# Bridging MCP shapes to the Claude Messages API
# --------------------------------------------------------------------------- #
# A model never speaks MCP. The host stands in between: it LISTS the server's
# tools and offers them to the model as ordinary tool definitions; when the model
# answers with a `tool_use` block, the host sends tools/call to the server and
# hands the result back as a `tool_result` block. These helpers are those
# translation steps. (The `anthropic` package ships its own conversion helpers,
# in beta, in `anthropic.lib.tools.mcp`.)

def tools_to_claude(mcp_tools: list[dict], prefix: str = "") -> list[dict]:
    """MCP tool descriptors (from tools/list) -> Claude tool definitions.

    The shapes are nearly identical: the schema key is renamed from
    `inputSchema` (MCP) to `input_schema` (Claude). `title` and `annotations`
    are meant for the host and are not sent to the model.

    prefix   put in front of every name to keep tools from several servers
             apart (Claude Code uses "mcp__<server>__"). Strip it again with
             name.removeprefix(prefix) before sending tools/call.

    MCP allows dots in tool names; a Claude tool name may contain only letters,
    digits, "_" and "-", at most 128 characters including any prefix. A real
    bridge renames tools that do not fit and keeps a lookup table."""
    return [{"name": prefix + tool["name"],
             "description": tool.get("description", ""),
             "input_schema": tool["inputSchema"]} for tool in mcp_tools]


def result_to_claude_content(result: dict) -> list[dict]:
    """The `result` of tools/call -> the `content` of a Claude tool_result block.

    MCP text becomes a text block and an MCP image a Claude image block (the
    same base64 data under different key names). Content this small bridge
    cannot pass on is replaced by a short note instead of vanishing silently."""
    blocks: list[dict] = []
    for item in result.get("content", []):
        kind = item.get("type")
        if kind == "text":
            blocks.append({"type": "text", "text": item["text"]})
        elif kind == "image":
            blocks.append({"type": "image", "source": {
                "type": "base64", "media_type": item["mimeType"], "data": item["data"]}})
        else:
            blocks.append({"type": "text", "text": f"[{kind} content not passed on by this bridge]"})
    return blocks or [{"type": "text", "text": "(the tool returned no content)"}]


def result_to_tool_result(tool_use_id: str, result: dict) -> dict:
    """The complete tool_result block that answers one tool_use block. MCP's
    `isError` becomes Claude's `is_error`: same meaning, different spelling."""
    block: dict = {"type": "tool_result", "tool_use_id": tool_use_id, "content": result_to_claude_content(result)}
    if result.get("isError"):
        block["is_error"] = True
    return block
