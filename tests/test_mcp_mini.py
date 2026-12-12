"""
Tests for lab/mcp_mini.py, the teaching miniature of an MCP server and client.

Four groups:

  * HandleTests       call MiniServer.handle() with plain dicts. No process, no
                      pipes: a message goes in, a response comes out. This is
                      why handle() is kept free of reading and writing.
  * BridgeTests       the helpers that turn MCP shapes into Claude API shapes.
  * StdioEndToEnd     start mcp_servers/workshop_mini_server.py as a real
                      subprocess and talk to it through StdioClient.
  * SdkServerSpeaksTheSameProtocol
                      the same conversation with the official-SDK server. It
                      needs the `mcp` package in the project's .venv and is
                      skipped when that is not there.

Everything else runs on the standard library alone:

    python -m unittest tests.test_mcp_mini -v
"""

from __future__ import annotations

import contextlib
import importlib
import io
import json
import os
import sys
import unittest
from pathlib import Path
from typing import Annotated, Literal

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lab import mcp_mini  # noqa: E402
from lab.mcp_mini import MiniServer, ProtocolError, StdioClient, ToolError, TransportError  # noqa: E402

MINI_SERVER = ROOT / "mcp_servers" / "workshop_mini_server.py"
SDK_SERVER = ROOT / "mcp_servers" / "workshop_server.py"
# Where a virtual environment keeps its interpreter: Windows first, then the rest.
VENV_PYTHONS = [ROOT / ".venv" / "Scripts" / "python.exe", ROOT / ".venv" / "bin" / "python"]


def build_server() -> MiniServer:
    """A tiny server with one of everything, independent of the workshop data."""
    server = MiniServer("test-server", version="9.9.9", instructions="Only for tests.")

    @server.tool(title="Add", annotations={"readOnlyHint": True})
    def add(a: Annotated[int, "first number"], b: int = 1) -> dict:
        """Add two numbers."""
        return {"sum": a + b}

    @server.tool()
    def shout(text: str, mood: Literal["calm", "loud"] = "loud") -> str:
        """Upper-case a text."""
        if not text:
            raise ToolError("The text is empty. Send at least one character.")
        return text.upper() if mood == "loud" else text

    @server.tool()
    def broken() -> str:
        """Always crashes (a bug in the tool)."""
        raise RuntimeError("secret internal detail")

    @server.resource("test://greeting", name="greeting", mime_type="text/plain")
    def greeting() -> str:
        """A fixed text."""
        return "hello"

    @server.resource("test://items/{item_id}", name="item", mime_type="application/json")
    def item(item_id: str) -> dict:
        """One item by id."""
        return {"a": {"id": "a", "price": 2}}[item_id]      # KeyError for anything but "a"

    @server.prompt(title="Explain")
    def explain(topic: Annotated[str, "what to explain"], level: str = "beginner") -> str:
        """Ask for an explanation."""
        return f"Explain {topic} to a {level}."

    return server


def ask(server: MiniServer, method: str, params: dict | None = None, request_id: int = 1) -> dict:
    """Send one request through handle() and return the whole response."""
    message: dict = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return server.handle(message)


class HandleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.server = build_server()

    # ---- lifecycle ----------------------------------------------------------

    def test_initialize_echoes_a_supported_version_and_lists_capabilities(self) -> None:
        response = ask(self.server, "initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "t", "version": "0"}}, request_id=7)
        self.assertEqual(response["jsonrpc"], "2.0")
        self.assertEqual(response["id"], 7)                 # a response repeats the request id
        result = response["result"]
        self.assertEqual(result["protocolVersion"], "2025-06-18")
        self.assertEqual(result["serverInfo"], {"name": "test-server", "version": "9.9.9"})
        self.assertEqual(set(result["capabilities"]), {"tools", "resources", "prompts"})
        self.assertEqual(result["instructions"], "Only for tests.")

    def test_initialize_answers_an_unknown_version_with_its_own_latest(self) -> None:
        result = ask(self.server, "initialize", {"protocolVersion": "1999-01-01"})["result"]
        self.assertEqual(result["protocolVersion"], mcp_mini.PROTOCOL_VERSION)

    def test_a_server_declares_only_the_capabilities_it_has(self) -> None:
        result = ask(MiniServer("empty"), "initialize", {})["result"]
        self.assertEqual(result["capabilities"], {})

    def test_notifications_are_never_answered(self) -> None:
        self.assertFalse(self.server.initialized)
        self.assertIsNone(self.server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertTrue(self.server.initialized)
        # Even a notification the server has never heard of gets no reply.
        self.assertIsNone(self.server.handle({"jsonrpc": "2.0", "method": "notifications/unheard-of"}))

    def test_ping_returns_an_empty_result(self) -> None:
        self.assertEqual(ask(self.server, "ping")["result"], {})

    # ---- tools ---------------------------------------------------------------

    def test_tools_list_derives_the_schema_from_type_hints(self) -> None:
        tools = {tool["name"]: tool for tool in ask(self.server, "tools/list")["result"]["tools"]}
        self.assertEqual(set(tools), {"add", "shout", "broken"})
        add = tools["add"]
        self.assertEqual(add["title"], "Add")
        self.assertEqual(add["description"], "Add two numbers.")
        self.assertEqual(add["annotations"], {"readOnlyHint": True})
        self.assertEqual(add["inputSchema"], {
            "type": "object",
            "properties": {
                "a": {"type": "integer", "description": "first number"},
                "b": {"type": "integer", "default": 1},
            },
            "additionalProperties": False,
            "required": ["a"],                              # b has a default, so it is optional
        })
        self.assertEqual(tools["shout"]["inputSchema"]["properties"]["mood"],
                         {"type": "string", "enum": ["calm", "loud"], "default": "loud"})
        # A tool without parameters still publishes a valid object schema.
        self.assertEqual(tools["broken"]["inputSchema"],
                         {"type": "object", "properties": {}, "additionalProperties": False})

    def test_tools_call_returns_text_and_structured_content(self) -> None:
        result = ask(self.server, "tools/call", {"name": "add", "arguments": {"a": 2, "b": 3}})["result"]
        self.assertFalse(result["isError"])
        self.assertEqual(result["structuredContent"], {"sum": 5})
        self.assertEqual(json.loads(result["content"][0]["text"]), {"sum": 5})
        text_only = ask(self.server, "tools/call", {"name": "shout", "arguments": {"text": "hi"}})["result"]
        self.assertEqual(text_only["content"], [{"type": "text", "text": "HI"}])
        self.assertNotIn("structuredContent", text_only)

    def test_a_tool_error_is_a_result_with_is_error_not_a_protocol_error(self) -> None:
        response = ask(self.server, "tools/call", {"name": "shout", "arguments": {"text": ""}})
        self.assertNotIn("error", response)                 # the request itself succeeded
        self.assertTrue(response["result"]["isError"])
        self.assertIn("The text is empty", response["result"]["content"][0]["text"])

    def test_wrong_argument_names_are_reported_to_the_model(self) -> None:
        missing = ask(self.server, "tools/call", {"name": "add", "arguments": {}})["result"]
        self.assertTrue(missing["isError"])
        self.assertIn("'a'", missing["content"][0]["text"])
        unknown = ask(self.server, "tools/call", {"name": "add", "arguments": {"a": 1, "zzz": 2}})["result"]
        self.assertTrue(unknown["isError"])
        self.assertIn("zzz", unknown["content"][0]["text"])

    def test_a_crashing_tool_hides_its_internals(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as log_output:
            result = ask(self.server, "tools/call", {"name": "broken", "arguments": {}})["result"]
        self.assertTrue(result["isError"])
        self.assertEqual(result["content"][0]["text"], "Error executing tool broken")
        self.assertIn("secret internal detail", log_output.getvalue())   # the log has the details

    def test_an_unknown_tool_is_a_protocol_error(self) -> None:
        response = ask(self.server, "tools/call", {"name": "no_such_tool", "arguments": {}}, request_id=3)
        self.assertNotIn("result", response)
        self.assertEqual(response["id"], 3)
        self.assertEqual(response["error"]["code"], mcp_mini.INVALID_PARAMS)      # -32602
        self.assertIn("no_such_tool", response["error"]["message"])

    # ---- resources -----------------------------------------------------------

    def test_direct_resources_and_templates_are_listed_separately(self) -> None:
        resources = ask(self.server, "resources/list")["result"]["resources"]
        self.assertEqual(resources, [{"uri": "test://greeting", "name": "greeting",
                                      "description": "A fixed text.", "mimeType": "text/plain"}])
        templates = ask(self.server, "resources/templates/list")["result"]["resourceTemplates"]
        self.assertEqual([t["uriTemplate"] for t in templates], ["test://items/{item_id}"])
        self.assertNotIn("uri", templates[0])

    def test_resources_read_direct_and_through_a_template(self) -> None:
        direct = ask(self.server, "resources/read", {"uri": "test://greeting"})["result"]
        self.assertEqual(direct, {"contents": [{"uri": "test://greeting", "mimeType": "text/plain", "text": "hello"}]})
        templated = ask(self.server, "resources/read", {"uri": "test://items/a"})["result"]["contents"][0]
        self.assertEqual(templated["mimeType"], "application/json")
        self.assertEqual(json.loads(templated["text"]), {"id": "a", "price": 2})

    def test_an_unknown_resource_is_a_protocol_error_with_the_uri(self) -> None:
        for uri in ("test://nothing", "test://items/zzz", "test://items/a/b"):
            error = ask(self.server, "resources/read", {"uri": uri})["error"]
            self.assertEqual(error["code"], mcp_mini.RESOURCE_NOT_FOUND)         # -32002
            self.assertEqual(error["data"], {"uri": uri})
        self.assertEqual(ask(self.server, "resources/read", {})["error"]["code"], mcp_mini.INVALID_PARAMS)

    # ---- prompts -------------------------------------------------------------

    def test_prompts_list_describes_the_arguments(self) -> None:
        prompts = ask(self.server, "prompts/list")["result"]["prompts"]
        self.assertEqual(prompts, [{
            "name": "explain", "title": "Explain", "description": "Ask for an explanation.",
            "arguments": [
                {"name": "topic", "description": "what to explain", "required": True},
                {"name": "level", "required": False},
            ],
        }])

    def test_prompts_get_returns_ready_made_messages(self) -> None:
        result = ask(self.server, "prompts/get", {"name": "explain", "arguments": {"topic": "gears"}})["result"]
        self.assertEqual(result["messages"], [
            {"role": "user", "content": {"type": "text", "text": "Explain gears to a beginner."}}])

    def test_prompt_problems_are_protocol_errors(self) -> None:
        missing = ask(self.server, "prompts/get", {"name": "explain", "arguments": {}})["error"]
        self.assertEqual(missing["code"], mcp_mini.INVALID_PARAMS)
        self.assertIn("topic", missing["message"])
        unknown = ask(self.server, "prompts/get", {"name": "nope"})["error"]
        self.assertEqual(unknown["code"], mcp_mini.INVALID_PARAMS)

    # ---- malformed traffic ---------------------------------------------------

    def test_an_unknown_method_is_method_not_found(self) -> None:
        response = ask(self.server, "server/discover", request_id="abc")
        self.assertEqual(response["id"], "abc")             # ids may be strings as well as integers
        self.assertEqual(response["error"]["code"], mcp_mini.METHOD_NOT_FOUND)   # -32601

    def test_things_that_are_not_requests(self) -> None:
        self.assertEqual(self.server.handle(["not", "an", "object"])["error"]["code"], mcp_mini.INVALID_REQUEST)
        self.assertEqual(self.server.handle({"id": 1, "method": "ping"})["error"]["code"], mcp_mini.INVALID_REQUEST)
        self.assertEqual(self.server.handle({"jsonrpc": "2.0", "id": 1})["error"]["code"], mcp_mini.INVALID_REQUEST)
        # A response from the client (to a request this server never sends) is ignored.
        self.assertIsNone(self.server.handle({"jsonrpc": "2.0", "id": 1, "result": {}}))

    def test_a_request_id_must_be_a_string_or_an_integer(self) -> None:
        # MCP forbids null ids (plain JSON-RPC allows them) and anything that is
        # not a string or an integer. The error cannot echo such an id.
        for bad_id in (None, 1.5, True, [1], {"a": 1}):
            response = self.server.handle({"jsonrpc": "2.0", "id": bad_id, "method": "ping"})
            self.assertEqual(response["error"]["code"], mcp_mini.INVALID_REQUEST, bad_id)
            self.assertNotIn("id", response)
            self.assertNotIn("result", response)

    def test_malformed_params_are_invalid_params_not_a_server_crash(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as log_output:
            for method, params in (
                ("tools/call", ["add"]),                                # params must be an object
                ("tools/call", {"name": ["add"], "arguments": {}}),     # name must be a string
                ("tools/call", {"name": "add", "arguments": [1, 2]}),   # arguments must be an object
                ("prompts/get", {"name": ["explain"]}),
                ("prompts/get", {"name": "explain", "arguments": ["topic"]}),
            ):
                response = ask(self.server, method, params)
                self.assertNotIn("result", response, (method, params))
                self.assertEqual(response["error"]["code"], mcp_mini.INVALID_PARAMS, (method, params))
        self.assertEqual(log_output.getvalue(), "")         # nothing crashed, so no traceback was logged
        # Leaving `params` or `arguments` out altogether is allowed.
        self.assertEqual(self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": None})["result"], {})
        self.assertTrue(ask(self.server, "tools/call", {"name": "add"})["result"]["isError"])   # 'a' is missing


class BridgeTests(unittest.TestCase):
    def test_tools_to_claude_renames_the_schema_key(self) -> None:
        mcp_tools = ask(build_server(), "tools/list")["result"]["tools"]
        claude_tools = mcp_mini.tools_to_claude(mcp_tools, prefix="mcp__test__")
        first = claude_tools[0]
        self.assertEqual(set(first), {"name", "description", "input_schema"})
        self.assertEqual(first["name"], "mcp__test__add")
        self.assertEqual(first["input_schema"], mcp_tools[0]["inputSchema"])

    def test_result_to_tool_result(self) -> None:
        ok = mcp_mini.result_to_tool_result("toolu_1", {"content": [{"type": "text", "text": "fine"}], "isError": False})
        self.assertEqual(ok, {"type": "tool_result", "tool_use_id": "toolu_1",
                              "content": [{"type": "text", "text": "fine"}]})
        failed = mcp_mini.result_to_tool_result("toolu_2", {"content": [{"type": "text", "text": "no"}], "isError": True})
        self.assertTrue(failed["is_error"])
        image = mcp_mini.result_to_claude_content({"content": [{"type": "image", "data": "QUJD", "mimeType": "image/png"}]})
        self.assertEqual(image, [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}])
        self.assertEqual(mcp_mini.result_to_claude_content({"content": []})[0]["type"], "text")


def workshop_conversation(test: unittest.TestCase, client: StdioClient) -> None:
    """The same checks for both workshop servers: whatever the implementation,
    a client must be able to hold this conversation with it."""
    test.assertEqual(client.server["protocolVersion"], mcp_mini.PROTOCOL_VERSION)
    test.assertEqual(client.server["serverInfo"]["name"], "workshop")
    test.assertEqual(set(client.server["capabilities"]), {"tools", "resources", "prompts"})
    test.assertEqual(client.request("ping"), {})

    tools = client.request("tools/list")["tools"]
    test.assertEqual([tool["name"] for tool in tools], ["parts_search", "get_work_order", "add_work_order_note"])
    for tool in tools:
        test.assertEqual(tool["inputSchema"]["type"], "object")
    test.assertEqual(tools[0]["inputSchema"]["required"], ["query"])
    test.assertTrue(tools[0]["annotations"]["readOnlyHint"])

    found = client.request("tools/call", {"name": "parts_search", "arguments": {"query": "derailleur"}})
    test.assertFalse(found["isError"])
    test.assertEqual(found["structuredContent"]["count"], 2)
    test.assertIn("DR-RD-510", found["content"][0]["text"])

    nothing = client.request("tools/call", {"name": "parts_search", "arguments": {"query": "unicorn"}})
    test.assertTrue(nothing["isError"])                     # a tool failure is a RESULT ...
    test.assertIn("No part matches", nothing["content"][0]["text"])

    noted = client.request("tools/call", {"name": "add_work_order_note",
                                          "arguments": {"order_id": "WO-1042", "note": "Parts arrived."}})
    test.assertIn("3 note(s)", noted["content"][0]["text"])

    test.assertEqual(client.request("resources/list")["resources"][0]["uri"], "workshop://price-list")
    test.assertEqual(client.request("resources/templates/list")["resourceTemplates"][0]["uriTemplate"],
                     "workshop://workorders/{order_id}")
    prices = client.request("resources/read", {"uri": "workshop://price-list"})["contents"][0]
    test.assertIn("Hourly labour rate", prices["text"])
    order = client.request("resources/read", {"uri": "workshop://workorders/WO-1042"})["contents"][0]
    test.assertEqual(order["mimeType"], "application/json")
    test.assertIn("Parts arrived.", json.loads(order["text"])["notes"])       # the write above is visible
    with test.assertRaises(ProtocolError) as missing:       # ... a missing resource is an ERROR
        client.request("resources/read", {"uri": "workshop://workorders/WO-0000"})
    # -32002 in protocol revision 2025-11-25, -32602 from revision 2026-07-28 on.
    test.assertIn(missing.exception.code, (mcp_mini.RESOURCE_NOT_FOUND, mcp_mini.INVALID_PARAMS))

    prompt = client.request("prompts/list")["prompts"][0]
    test.assertEqual(prompt["name"], "intake_summary")
    test.assertEqual([(a["name"], a["required"]) for a in prompt["arguments"]],
                     [("order_id", True), ("audience", False)])
    messages = client.request("prompts/get", {"name": "intake_summary",
                                              "arguments": {"order_id": "WO-1042"}})["messages"]
    test.assertEqual(messages[0]["role"], "user")
    test.assertEqual(messages[0]["content"]["type"], "text")
    test.assertIn("WO-1042", messages[0]["content"]["text"])

    with test.assertRaises(ProtocolError) as unknown:
        client.request("no/such/method")
    test.assertEqual(unknown.exception.code, mcp_mini.METHOD_NOT_FOUND)


class StdioEndToEnd(unittest.TestCase):
    def test_full_conversation_with_the_mini_server(self) -> None:
        with StdioClient(MINI_SERVER) as client:
            workshop_conversation(self, client)
            # The miniature follows the specification's example: an unknown
            # tool is a protocol error with code -32602.
            with self.assertRaises(ProtocolError) as unknown_tool:
                client.request("tools/call", {"name": "no_such_tool", "arguments": {}})
            self.assertEqual(unknown_tool.exception.code, mcp_mini.INVALID_PARAMS)
        self.assertEqual(client.process.returncode, 0)      # closing stdin made the server exit cleanly

        # The transcript holds every line, in order, and every line is one JSON object.
        directions = [direction for direction, _ in client.transcript]
        self.assertEqual(directions[:3], ["send", "recv", "send"])   # initialize, its answer, initialized
        for _, line in client.transcript:
            self.assertNotIn("\n", line)
            self.assertEqual(json.loads(line)["jsonrpc"], "2.0")
        self.assertEqual(json.loads(client.transcript[2][1]), {"jsonrpc": "2.0", "method": "notifications/initialized"})
        # Logs travelled on stderr, never on stdout.
        self.assertTrue(any("ready on stdio" in line for line in client.stderr_lines))
        self.assertEqual(client.close(), 0)                 # closing twice is harmless

    def test_a_print_to_stdout_breaks_the_connection(self) -> None:
        with self.assertRaises(TransportError) as failure:
            StdioClient(MINI_SERVER, env={"LAB_BREAK_STDOUT": "1"})
        self.assertIn("not a JSON-RPC message", str(failure.exception))

    def test_a_server_that_cannot_start_is_reported(self) -> None:
        with self.assertRaises(TransportError):                 # the script does not exist
            StdioClient(ROOT / "mcp_servers" / "no_such_server.py")
        with self.assertRaises(TransportError) as failure:      # the interpreter does not exist
            StdioClient(MINI_SERVER, python=ROOT / "no_such_folder" / "python")
        self.assertIn("Could not start the server", str(failure.exception))

    def test_an_interpreter_given_as_a_relative_path_is_made_absolute(self) -> None:
        # Windows cannot start ".venv/Scripts/python.exe" as written (relative,
        # forward slashes), so the client turns an existing file path into an
        # absolute one before starting the subprocess.
        folder, file_name = os.path.split(sys.executable)
        before = os.getcwd()
        os.chdir(folder)                                    # so that "./python..." is a valid relative path
        try:
            with StdioClient(MINI_SERVER, python="./" + file_name) as client:
                self.assertTrue(os.path.isabs(client.command[0]))
                self.assertEqual(client.request("ping"), {})
        finally:
            os.chdir(before)


class SdkServerSpeaksTheSameProtocol(unittest.TestCase):
    def test_full_conversation_with_the_sdk_server(self) -> None:
        python = next((path for path in VENV_PYTHONS if path.exists()), None)
        if python is None:
            self.skipTest("no .venv in the project: the official SDK is not installed")
        try:
            client = StdioClient(SDK_SERVER, python=python, timeout=30)
        except TransportError as error:
            self.skipTest(f"the SDK server did not start (is `mcp` installed in .venv?): {error}")
        with client:
            workshop_conversation(self, client)
        self.assertEqual(client.process.returncode, 0)

    def test_importing_the_sdk_server_without_the_sdk_is_an_import_error(self) -> None:
        # A lesson may import the server module to look at it. Without the `mcp`
        # package that must be a catchable ImportError, never a SystemExit that
        # would end the importing program.
        try:
            module = importlib.import_module("mcp_servers.workshop_server")
        except ImportError:
            return                                          # no SDK in this interpreter: the expected outcome
        self.assertEqual(type(module.mcp).__name__, "MCPServer")   # SDK present: the server object exists


if __name__ == "__main__":
    unittest.main()
