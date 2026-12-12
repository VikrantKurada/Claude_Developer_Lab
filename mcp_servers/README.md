# mcp_servers - one small MCP server, written twice

This folder holds a pretend bicycle workshop exposed as an MCP server (Model
Context Protocol: the open standard for plugging tools and data into AI
applications). The same server exists in two versions so you can compare them
line by line:

| File | What it is | Needs |
| --- | --- | --- |
| `workshop_mini_server.py` | The server written with the lab's teaching miniature, `lab/mcp_mini.py`. Every step of the protocol is readable Python. | Python only |
| `workshop_server.py` | The same server written with the official MCP Python SDK (`MCPServer`). This is how a real project does it. | `pip install "mcp[cli]"` (already in the project's `.venv`) |
| `workshop_data.py` | The workshop itself: plain functions over the data, no MCP. Both servers import it. | Python only |
| `data/parts.json` | Twelve invented parts: SKU, name, category, price, stock. | |
| `data/work_orders.json` | Four invented repair jobs, `WO-1041` to `WO-1044`. Customers are reference numbers; there are no real people. | |
| `data/price_list.txt` | Labour prices, served as a resource. | |

`lab/mcp_mini.py` also contains `StdioClient`, a small client that starts a
server as a subprocess and records every line exchanged with it. Lessons 4.5
and 4.6 use these files.

## What the server offers

| Kind | Name | Notes |
| --- | --- | --- |
| tool | `parts_search(query, in_stock_only=false)` | read-only; no match is reported as a tool error with a hint |
| tool | `get_work_order(order_id)` | read-only; an unknown id is a tool error listing the valid ids |
| tool | `add_work_order_note(order_id, note)` | a write; the note is kept in memory only and is gone when the server exits |
| resource | `workshop://price-list` | direct resource, `text/plain` |
| resource template | `workshop://workorders/{order_id}` | e.g. `workshop://workorders/WO-1042`, `application/json` |
| prompt | `intake_summary(order_id, audience="customer")` | `audience` is `customer` or `mechanic` |

The data files are never written, so every run starts from the same state.

## Run a server

A stdio server is normally started by the AI application that uses it (the
"host"), which then talks to it over the server's standard input and output.
You can play the host yourself. Run these from the project root.

Drive the miniature with the lab's client and print the wire traffic:

```
python -c "from lab.mcp_mini import StdioClient; c = StdioClient('mcp_servers/workshop_mini_server.py'); c.request('tools/list'); c.close(); [print(d, line[:100]) for d, line in c.transcript]"
```

Drive the SDK version the same way. It must be started with the Python that has
the `mcp` package, so run the command with the virtual environment's interpreter
(`.venv\Scripts\python` on Windows, `.venv/bin/python` elsewhere):

```
.venv\Scripts\python -c "import sys; from lab.mcp_mini import StdioClient; c = StdioClient('mcp_servers/workshop_server.py', python=sys.executable); print([t['name'] for t in c.request('tools/list')['tools']]); c.close()"
```

Or start a server directly and type JSON-RPC messages, one per line:

```
python mcp_servers/workshop_mini_server.py
{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "me", "version": "0"}}}
{"jsonrpc": "2.0", "method": "notifications/initialized"}
{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "parts_search", "arguments": {"query": "chain"}}}
```

Responses appear on standard output, log lines on standard error. Close the
input to stop the server (Ctrl+Z then Enter on Windows, Ctrl+D elsewhere).

The tests do all of this automatically, including one conversation with each
server:

```
python -m unittest tests.test_mcp_mini -v
```

### An experiment: break the protocol on purpose

```
python -c "from lab.mcp_mini import StdioClient; StdioClient('mcp_servers/workshop_mini_server.py', env={'LAB_BREAK_STDOUT': '1'})"
```

With `LAB_BREAK_STDOUT=1` the miniature server prints one ordinary debug line to
standard output. The client stops with a `TransportError`, because on stdio the
output stream may carry protocol messages and nothing else. Logs belong on
standard error.

## Register a server in Claude Code

These are commands for you to run in your own terminal. Nothing in the lab runs
them. They are taken from the Claude Code documentation
(https://code.claude.com/docs/en/mcp); check there if a command has changed.

Add the server (run from the project root):

```
claude mcp add --transport stdio workshop -- python mcp_servers/workshop_mini_server.py
```

* `workshop` is the name you give the server. Everything after `--` is the
  command that starts it; Claude Code passes that part on untouched.
* For the SDK version, use the interpreter that has `mcp` installed and the
  other file, for example on Windows:
  `claude mcp add --transport stdio workshop -- .venv\Scripts\python.exe mcp_servers\workshop_server.py`
* The relative paths above only work when the server process is started with
  the project root as its working directory. If the server does not start,
  write absolute paths instead.
* A stdio server gets its settings and secrets from environment variables:
  `claude mcp add --env KEY=value --transport stdio workshop -- python ...`.
  Keep another option between `--env` and the server name, as shown.

By default the server is added at **local** scope: only for you, only in this
project, stored in `~/.claude.json`. `--scope user` makes it available to you in
all projects. `--scope project` stores it in a `.mcp.json` file in the project
root, meant to be committed so the whole team gets the server. A stdio entry in
that file has this shape:

```json
{
  "mcpServers": {
    "workshop": {
      "command": "python",
      "args": ["mcp_servers/workshop_mini_server.py"],
      "env": {}
    }
  }
}
```

You can also write that file by hand. Values in `command`, `args` and `env` may
refer to environment variables as `${VAR}` or `${VAR:-default}`, so no secret
has to be written into the file. In an interactive session Claude Code asks for
your approval before it uses a server that comes from a project's `.mcp.json`.

Remember what a stdio entry in a shared file means: every teammate's machine
starts its own local copy of the server and needs Python (and the data) to do
so. A server that is truly shared runs somewhere central and is reached over
HTTP; lesson 4.6 covers that.

When the same server name is defined at more than one scope, Claude Code uses
the whole entry from the highest-ranking one: local first, then project, then
user.

Check and remove:

```
claude mcp list
claude mcp get workshop
claude mcp remove workshop
```

Inside a Claude Code session:

| You type | What happens |
| --- | --- |
| `/mcp` | shows the connected servers and their status |
| a normal request, e.g. "is a rear derailleur in stock?" | Claude may call the tool; its full name is `mcp__workshop__parts_search` |
| `@workshop:workshop://price-list` | attaches the resource to your message |
| `/` | lists the available commands; the prompt appears there as `/workshop:intake_summary (MCP)` |
| `/mcp__workshop__intake_summary WO-1042` | runs the prompt; arguments follow the command separated by spaces, so `order_id` = `WO-1042` |

## The two servers side by side

Both servers pass the same conversation in `tests/test_mcp_mini.py`: handshake,
`tools/list`, `tools/call`, `resources/read`, `prompts/get`. They differ in a few
details. The list below is what was observed with `mcp` 2.3.0; details like
these can change between SDK releases.

| Situation | Miniature | SDK server |
| --- | --- | --- |
| Tool input schema | derived from type hints, with `additionalProperties: false` | derived from type hints by pydantic, with extra `title` fields and no `additionalProperties` |
| Tool returns a dict | JSON text (one line) plus `structuredContent` | JSON text (indented) plus `structuredContent`, and an `outputSchema` in `tools/list` (needs a typed return such as `dict[str, Any]`) |
| Tool returns a string | the text only | the text plus `structuredContent` `{"result": "<the text>"}` and an `outputSchema` |
| Tool raises `ToolError("text")` | result with `isError: true` and `text` | result with `isError: true` and `Error executing tool <name>: text` |
| A required argument is missing | tool error naming the argument | tool error with pydantic's validation report |
| An argument the tool does not have | tool error naming the argument | ignored; the tool runs |
| Argument of the wrong type | not checked (the tool may then fail with a generic tool error) | rejected before the tool runs, as a tool error describing the problem |
| `tools/call` for an unknown tool | JSON-RPC error `-32602` (as in the specification's example) | result with `isError: true` and `Unknown tool: <name>` |
| `resources/read` for an unknown URI | JSON-RPC error `-32002` (protocol revision 2025-11-25) | JSON-RPC error `-32602` (the code from revision 2026-07-28 on) |
| `prompts/get` without a required argument, or for an unknown prompt | JSON-RPC error `-32602` (as the specification asks) | a JSON-RPC error with code `0` over stdio (the SDK's documentation names `-32602` for the missing argument) |
| Protocol revisions | 2025-11-25 and 2025-06-18, stdio only | 2024-11-05 to 2026-07-28, stdio and Streamable HTTP |

The lesson to take from the table: a client should rely on the documented
shapes (a `result` or an `error`; `isError` inside a tool result) and not on the
exact wording or numbering one particular server happens to use.
