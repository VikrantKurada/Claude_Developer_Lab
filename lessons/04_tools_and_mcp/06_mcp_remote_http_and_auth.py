"""
Lesson 4.6: Deploy an MCP server: Streamable HTTP, authentication and scope

WHAT YOU WILL LEARN
-------------------
* When an MCP server should speak stdio and when Streamable HTTP, and what one
  HTTP exchange with a server looks like on the wire.
* How a protected server tells a client where to sign in, what an access token
  carries, and how to read a 401, a 403 and a 400.
* What the server checks on every request: signature, expiry, audience, scope
  and Origin.
* How to keep credentials out of committed configuration, and which
  configuration scope puts a server in front of which people.
* How one remote server is registered with three hosts: Claude Code, the
  Messages API (the MCP connector) and a managed agent.

WHY IT MATTERS
--------------
Lesson 4.5 built a server that one person runs on one machine. As soon as a
second person needs it, three decisions appear, and each has a wrong answer
that works fine in a demo:

    transport   a "shared" server that is really a private copy on every laptop
    identity    a server that accepts any token, or one key used by everybody,
                so nobody can say afterwards who changed a work order
    secrets     a key pasted into a committed file "for now"

None of these fails loudly. They fail later, as a leaked key or an audit trail
that names nobody. This lesson makes each one visible in a trace.

HOW TO RUN
----------
    python run.py 4.6                    a local model makes the tool calls in step 7
    python run.py 4.6 --offline          scripted replies, same trace every time
    python run.py 4.6 --provider claude  Claude makes the tool calls in step 7

Only step 7 uses a model (and step 10, on the claude back end, if you point it
at a public MCP server of your own). The rest is protocol and configuration,
which do not depend on the model and print the same on every back end.

WORDS USED
----------
transport       how MCP messages travel: stdio (two processes on one machine)
                or Streamable HTTP (requests over a network)
access token    a string a client presents to prove what it may do, sent as the
                header "Authorization: Bearer <token>"
scope           a named permission inside a token, e.g. workshop:read
audience        the one server a token was issued FOR
resource server the server that holds the data and checks tokens: the MCP server
authorization   the server that signs users in and issues tokens; usually a
server          separate product (your organisation's identity provider)
PKCE            "proof key for code exchange": a one-time secret that ties a
                sign-in to the client that started it
Origin          the header a browser adds to say which web site sent a request
"""

import base64
import functools
import hashlib
import hmac
import itertools
import json
import os
import re
import sys
import textwrap
import threading
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (ROOT, LabError, Script, chat, claude_request, current_provider,  # noqa: E402
                 run_agent, run_lesson, show, tool_call)
from lab.mcp_mini import PROTOCOL_VERSION, SUPPORTED_VERSIONS, tools_to_claude  # noqa: E402

# The server of lesson 4.5, imported instead of started as a subprocess. Its
# handle() function turns one JSON-RPC message into one response and knows
# nothing about transports. That is the point of the first half of this
# lesson: the MCP part stays as it is; HTTP and authorization go AROUND it.
# Importing a module normally leaves a compiled copy in a __pycache__ folder
# next to it. mcp_servers/ is shared by every lesson, so this one writes none.
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "mcp_servers"))
import workshop_mini_server  # noqa: E402

# SOURCES for the Claude Code facts in the notes at the end of step 11
#   https://code.claude.com/docs/en/mcp             list_changed: what Claude Code refreshes
#   https://code.claude.com/docs/en/permissions     mcp__ rule forms; no parameters in settings
#   https://code.claude.com/docs/en/managed-mcp     allowedMcpServers: empty against not set

WORKSHOP = workshop_mini_server.server
DATA = Path(__file__).resolve().parent / "data"
SAMPLE = ROOT / "sample_workspace"

# The pretend deployment. Names ending in ".example" never resolve, and no
# request in this lesson leaves this machine.
MCP_URL = "https://mcp.workshop.example/mcp"            # the MCP endpoint; also the token audience
METADATA_URL = "https://mcp.workshop.example/.well-known/oauth-protected-resource/mcp"
AUTH_SERVER = "https://auth.workshop.example"           # the authorization server (the "issuer")
ALLOWED_ORIGINS = {"https://desk.workshop.example"}     # web pages that may call the server
REDIRECT_URI = "http://localhost:53682/callback"        # where the desk app receives sign-in codes
NOW = 1_800_000_000                                     # a fixed clock, so expiry is repeatable

# Which scope each tool needs. Scopes are how ONE server gives different people
# different powers: a token carries the scopes its user was granted.
TOOL_SCOPES = {
    "parts_search": "workshop:read",
    "get_work_order": "workshop:read",
    "add_work_order_note": "workshop:write",
}


# --------------------------------------------------------------------------- #
# A miniature authorization server
# --------------------------------------------------------------------------- #
# In production this is a separate product, your identity provider. It is in
# this file only so that the whole exchange can be read in one place.

# The key that signs tokens: a lab value, deliberately not a secret. One shared
# key (HMAC) both signs and checks, which works only when one team runs both
# servers. Real deployments usually sign with a private key and give the MCP
# server the public half, or let it ask the authorization server whether a
# token is valid ("introspection").
SIGNING_KEY = b"lab-demo-signing-key"
REGISTERED_CLIENTS = {"desk-app": [REDIRECT_URI]}       # client id -> its redirect URIs
PENDING_CODES: dict[str, dict] = {}                     # sign-in codes handed out, not yet exchanged


def b64url(data: bytes) -> str:
    """Base64 in the URL-safe alphabet without padding, as OAuth uses it."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def pkce_challenge(verifier: str) -> str:
    """PKCE, method S256: the challenge is the SHA-256 hash of the verifier.
    The client sends the CHALLENGE when sign-in starts and the VERIFIER when it
    collects the token. Someone who intercepts the sign-in code in between has
    seen only the hash, cannot produce the verifier, and gets no token."""
    return b64url(hashlib.sha256(verifier.encode("ascii")).digest())


def signature(payload: str) -> str:
    """HMAC-SHA256 of the payload under SIGNING_KEY: a short code that only a
    holder of the key can compute, and that changes if one byte changes."""
    return b64url(hmac.new(SIGNING_KEY, payload.encode("utf-8"), hashlib.sha256).digest())


def mint_token(subject: str, scope: str, audience: str, expires_at: int) -> str:
    """Issue an access token: the claims, a dot, a signature over the claims.

        sub    who the token speaks for (a user or a service account)
        scope  what it may do, separated by spaces
        aud    the ONE server it is meant for
        exp    when it stops being valid (seconds since 1970)

    The claims are encoded, not encrypted: whoever holds the token can read
    them. What nobody can do without the key is change them."""
    claims = {"iss": AUTH_SERVER, "sub": subject, "scope": scope, "aud": audience, "exp": expires_at}
    payload = b64url(json.dumps(claims).encode("utf-8"))
    return payload + "." + signature(payload)


def read_token(token: str) -> dict | None:
    """Check the signature and return the claims, or None for a forged token.
    compare_digest takes the same time wherever the first difference is, so a
    signature cannot be guessed one character at a time."""
    payload, _, signed = token.partition(".")
    if not hmac.compare_digest(signed.encode("utf-8"), signature(payload).encode("ascii")):
        return None
    return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))


def authorize(client_id: str, redirect_uri: str, code_challenge: str, scope: str,
              resource: str, user: str) -> dict:
    """The authorization endpoint, without the browser. For real, the user
    signs in on a web page and clicks Allow; here `user` is passed in.

    The REDIRECT URI is where the browser is sent back with the code. It must
    equal a registered value exactly; otherwise a crafted link could deliver
    the code to somebody else's site."""
    if redirect_uri not in REGISTERED_CLIENTS.get(client_id, []):
        return {"error": "invalid_request", "error_description": "redirect_uri is not registered for this client"}
    code = f"code-{len(PENDING_CODES) + 1}"            # for real: long and random
    PENDING_CODES[code] = {"challenge": code_challenge, "scope": scope, "resource": resource, "user": user}
    return {"code": code}


def token_endpoint(code: str, code_verifier: str, resource: str) -> dict:
    """Exchange the one-time code for an access token."""
    grant = PENDING_CODES.pop(code, None)              # a code works once
    if grant is None or pkce_challenge(code_verifier) != grant["challenge"]:
        return {"error": "invalid_grant", "error_description": "unknown code, or the PKCE verifier does not match"}
    if resource != grant["resource"]:
        return {"error": "invalid_target", "error_description": "resource differs from the authorization request"}
    # `resource` becomes the audience: the token is good for that server only.
    token = mint_token(grant["user"], grant["scope"], audience=resource, expires_at=NOW + 600)
    return {"access_token": token, "token_type": "Bearer", "expires_in": 600, "scope": grant["scope"]}


def sign_in(scope: str, verifier: str) -> str:
    """The client's two calls in a row: ask for a code, exchange it for a token.

    `resource` names the MCP server the token is FOR. The client sends it in
    BOTH requests, and it ends up as the token's audience."""
    grant = authorize("desk-app", REDIRECT_URI, pkce_challenge(verifier), scope, resource=MCP_URL, user="mechanic-07")
    return token_endpoint(grant["code"], verifier, resource=MCP_URL)["access_token"]


# --------------------------------------------------------------------------- #
# The MCP server behind HTTP: one request in, one response out
# --------------------------------------------------------------------------- #

def new_app(name: str) -> dict:
    """One running copy ("instance") of the HTTP server and what it remembers:
    its open sessions and a log of who asked for what."""
    return {"name": name, "sessions": {}, "log": []}


def handle_http(app: dict, method: str, url: str, headers: dict, body=None, now: int = NOW) -> dict:
    """The Streamable HTTP transport for the workshop server as a plain
    function: no socket, no hidden clock. Step 6 puts it on a real socket.

    Returns {"status", "headers", "body", "why"}. `why` is this lab's one-line
    explanation; a real server writes such a line to its log, not to the client."""
    headers = {name.lower(): value for name, value in headers.items()}   # header names ignore case
    address = urlsplit(url)
    entry = {"who": "-", "what": f"{method} {address.path}"}

    # Every way out of this function goes through answer(), so every request,
    # refused or not, lands in the instance's log with who asked and the status.
    def answer(status: int, why: str, extra: dict | None = None, payload=None) -> dict:
        app["log"].append({**entry, "status": status})
        return {"status": status, "headers": extra or {}, "body": payload, "why": why}

    # 1. ORIGIN. A browser adds this header to say which web site is calling.
    #    Without the check, any page the user opens could send requests to a
    #    server on their machine or network (an attack called DNS rebinding).
    #    Present and not on the list: 403, as the specification requires.
    #    Programs that are not browsers usually send no Origin header and pass.
    origin = headers.get("origin")
    if origin is not None and origin not in ALLOWED_ORIGINS:
        return answer(403, f"Origin {origin} is not allowed")

    # 2. THE METADATA DOCUMENT. Public on purpose: it tells a client that has
    #    no token yet where tokens come from.
    if method == "GET" and address.path == urlsplit(METADATA_URL).path:
        return answer(200, "public metadata, no token needed", {"Content-Type": "application/json"}, {
            "resource": MCP_URL,
            "authorization_servers": [AUTH_SERVER],
            "scopes_supported": ["workshop:read", "workshop:write"],
        })
    if address.path != "/mcp":
        return answer(404, "no such path: the MCP endpoint is /mcp")

    # 3. AUTHORIZATION, before anything is parsed or run. The token is read
    #    from the Authorization header ONLY. A token in the URL is ignored,
    #    because URLs are written to access logs, proxies and browser histories.
    credentials = headers.get("authorization", "")
    if not credentials.lower().startswith("bearer "):
        why = "no bearer token in the Authorization header"
        if "token=" in address.query:
            why += " (a token in the URL is never read)"
        return answer(401, why, {
            "WWW-Authenticate": f'Bearer resource_metadata="{METADATA_URL}", scope="workshop:read"'})
    claims = read_token(credentials[7:])
    problem = None
    if claims is None:
        problem = "the signature does not match the claims"
    elif claims["exp"] <= now:
        problem = "the token has expired"
    elif claims["aud"] != MCP_URL:
        # AUDIENCE. This token is genuine and signed by our own authorization
        # server, but it was issued for another server. Accepting it would let
        # a token obtained for one service be replayed against every other
        # service that trusts the same issuer.
        problem = f"the token was issued for {claims['aud']}, not for this server"
    if problem:
        return answer(401, "invalid token: " + problem, {
            "WWW-Authenticate": f'Bearer error="invalid_token", error_description="{problem}", '
                                f'resource_metadata="{METADATA_URL}"'})
    entry["who"] = claims["sub"]

    # 4. TRANSPORT RULES. Every client message is its own POST whose body is one
    #    JSON-RPC message. (Up to revision 2025-11-25 a GET may open a stream
    #    for server-to-client messages; a server that offers none answers 405.)
    if method != "POST":
        return answer(405, "this endpoint accepts POST only")
    version = headers.get("mcp-protocol-version")
    if version is not None and version not in SUPPORTED_VERSIONS:
        return answer(400, f"unsupported MCP-Protocol-Version {version}")
    if not isinstance(body, dict):
        return answer(400, "the body is not a JSON-RPC message")
    rpc_method = body.get("method")
    params = body.get("params") if isinstance(body.get("params"), dict) else {}
    entry["what"] = f"{rpc_method} {params.get('name', '')}".strip()

    # 5. SESSIONS (revisions up to 2025-11-25). The server may hand out a
    #    session id in its answer to `initialize`; the client then repeats it on
    #    every request. A session id is NOT a credential: the token is checked
    #    first, and here the id works only for the user who opened the session.
    extra = {"Content-Type": "application/json"}
    session = headers.get("mcp-session-id")
    if rpc_method == "initialize":
        session = f"{app['name']}-session-{len(app['sessions']) + 1}"    # for real: long and random
        app["sessions"][session] = claims["sub"]
        extra["MCP-Session-Id"] = session
    elif session is None:
        return answer(400, "MCP-Session-Id header is missing")
    elif app["sessions"].get(session) != claims["sub"]:
        return answer(404, f"instance {app['name']} has no session {session}: start again with initialize")

    # 6. SCOPE, per tool. The token is valid, but is it ENOUGH for this call?
    #    A tool missing from the table needs the stronger scope, so that
    #    forgetting to list a new tool does not open it to everybody.
    #    The `scope` in the 403 challenge is the set the client should ask for
    #    next, and clients treat it as authoritative. So it lists the scopes the
    #    token already has PLUS the missing one (the approach the specification
    #    recommends). Naming only the missing scope could leave the client
    #    with a new token that has lost its read access.
    if rpc_method == "tools/call":
        needed = TOOL_SCOPES.get(params.get("name"), "workshop:write")
        granted = claims["scope"].split()
        if needed not in granted:
            challenged = " ".join(granted + [needed])
            return answer(403, f"insufficient scope: needs {needed}, the token has {claims['scope']}", {
                "WWW-Authenticate": f'Bearer error="insufficient_scope", scope="{challenged}", '
                                    f'resource_metadata="{METADATA_URL}"'})

    # 7. Only now does the message reach the MCP server of lesson 4.5. Note
    #    what is NOT handed over: the token. When a tool has to call another
    #    system (a supplier's API, a database), the server uses a credential of
    #    its OWN, taken from its environment. Forwarding the caller's token
    #    ("token passthrough") is forbidden by the specification: that token
    #    was issued for this server and no other system should accept it.
    response = WORKSHOP.handle(body)
    if response is None:                               # a notification: nothing to send back
        return answer(202, "notification accepted, no body")
    return answer(200, f"token valid for {claims['sub']}; request passed on to the MCP server", extra, response)


# --------------------------------------------------------------------------- #
# Playing the client
# --------------------------------------------------------------------------- #

_ids = itertools.count(1)        # JSON-RPC request ids: unique, counting upwards


def rpc(method: str, params: dict | None = None) -> dict:
    """Build one JSON-RPC message. A method named "notifications/..." is a
    notification: it carries no id and gets no JSON-RPC answer."""
    message: dict = {"jsonrpc": "2.0", "method": method}
    if not method.startswith("notifications/"):
        message["id"] = next(_ids)
    if params is not None:
        message["params"] = params
    return message


def client_headers(token: str | None = None, session: str | None = None, origin: str | None = None) -> dict:
    """The headers an MCP client sends with a POST.

    Accept                lists BOTH answer formats. Per request the server
                          picks one JSON object (application/json) or a stream
                          of events ending in the result (text/event-stream).
    MCP-Protocol-Version  the revision agreed during initialize. The client
                          must send it on every request after that, so the
                          server can tell which rules apply. A server that does
                          not support the value answers 400. (In revision
                          2026-07-28 it is one of several headers that copy
                          body fields, so proxies and load balancers can route
                          without reading the body.)
    Authorization         the access token, on EVERY request."""
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
               "MCP-Protocol-Version": PROTOCOL_VERSION}
    if token:
        headers["Authorization"] = "Bearer " + token
    if session:
        headers["MCP-Session-Id"] = session
    if origin:
        headers["Origin"] = origin
    return headers


def clip(text: str, limit: int = 70) -> str:
    """Shorten text for display (also used so a token is never printed whole)."""
    return text if len(text) <= limit else text[:limit] + "..."


def indented(prefix: str, text: str) -> None:
    """Print wrapped text after a label. Lines break at spaces only, so a long
    URL stays in one piece (and can be copied) even if its line runs long."""
    print(textwrap.fill(text, show.WIDTH, initial_indent=prefix, subsequent_indent=" " * len(prefix),
                        break_on_hyphens=False, break_long_words=False))


def exchange(app: dict, label: str, method: str | None = None, params: dict | None = None, *,
             token: str | None = None, session: str | None = None,
             http_method: str = "POST", url: str = MCP_URL) -> dict:
    """Send one request to an instance and print both sides of the exchange."""
    headers = client_headers(token, session) if method else {"Accept": "application/json"}
    response = handle_http(app, http_method, url, headers, rpc(method, params) if method else None)
    print(f"\n  {label}")
    print(f"    -> {http_method} {urlsplit(url).path}" + (f"   body: {method}" if method else ""))
    # Only the start of a token is ever printed. Logs are where tokens leak.
    sent = [f"{name}: {clip(headers[name], 22)}" for name in ("Authorization", "MCP-Session-Id") if name in headers]
    if sent:
        print("       " + "   ".join(sent))
    print(f"    <- {response['status']} {HTTPStatus(response['status']).phrase}")
    for name in ("WWW-Authenticate", "MCP-Session-Id"):
        if name in response["headers"]:
            indented("       ", f"{name}: {response['headers'][name]}")
    result = (response["body"] or {}).get("result", {})
    if "tools" in result:
        indented("       ", "tools: " + ", ".join(tool["name"] for tool in result["tools"]))
    if "content" in result:
        indented("       ", "tool result: " + clip(result["content"][0]["text"]))
    indented("       why: ", response["why"])
    return response


def call_tool_over_http(app: dict, token: str, session: str, tool_name: str, **arguments) -> str:
    """What a host does when the model asks for a tool: one authenticated POST.
    Returns the tool's text. Raises when the call fails; lab.run_agent turns an
    exception into a tool_result block with is_error set."""
    response = handle_http(app, "POST", MCP_URL, client_headers(token, session),
                           rpc("tools/call", {"name": tool_name, "arguments": arguments}))
    if response["status"] != 200:
        # An authorization failure is not the model's to repair. A complete
        # client first tries to get a better token (step 7 shows that). We
        # report a failed tool call, in words the model can pass on.
        raise PermissionError(f"HTTP {response['status']}: {response['why']}. The assistant cannot fix "
                              "this; the user must reconnect with more access.")
    body = response["body"]
    if "error" in body:                                # a JSON-RPC error: the request was wrong
        raise RuntimeError(body["error"]["message"])
    text = body["result"]["content"][0]["text"]
    if body["result"].get("isError"):                  # the tool ran and reported a failure
        raise RuntimeError(text)
    return text


def first_contact_over_socket(app: dict, message: dict) -> tuple[int, str]:
    """Serve handle_http on a real socket for ONE request and send that request.
    Returns (status, WWW-Authenticate header)."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            response = handle_http(app, "POST", self.path, dict(self.headers), body)
            self.send_response(response["status"])
            for name, value in response["headers"].items():
                self.send_header(name, value)
            self.end_headers()
            if response["body"] is not None:
                self.wfile.write(json.dumps(response["body"]).encode("utf-8"))

        def log_message(self, *args) -> None:          # keep the lesson's output clean
            pass

    # "127.0.0.1" is the loopback address: only programs on THIS machine can
    # connect. "0.0.0.0" would accept connections from the whole network, which
    # a server under development should never do. Port 0 lets the operating
    # system pick a free port (handy in a lab; a service uses a fixed one).
    listener = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = listener.server_address[1]
    threading.Thread(target=listener.serve_forever, daemon=True).start()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/mcp", data=json.dumps(message).encode("utf-8"),
                                     headers=client_headers(), method="POST")
    try:
        # An empty ProxyHandler: ignore any HTTP_PROXY setting on this machine,
        # so the request goes straight to 127.0.0.1 and not to a company proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=5) as reply:
            return reply.status, reply.headers.get("WWW-Authenticate", "")
    except urllib.error.HTTPError as error:            # urllib raises on a 401; it is still an answer
        return error.code, error.headers.get("WWW-Authenticate", "")
    finally:
        listener.shutdown()                            # the lesson always stops what it started
        listener.server_close()


# --------------------------------------------------------------------------- #
# Configuration checks (steps 8 to 10)
# --------------------------------------------------------------------------- #

# ${VAR} or ${VAR:-default}: the two reference forms Claude Code expands in the
# command, args, env, url and headers of an .mcp.json entry.
REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
SECRET_WORDS = ("authorization", "key", "token", "secret", "password")


def expand(text: str, env: dict) -> tuple[str, list[str]]:
    """Expand references as the Claude Code documentation describes. Returns
    the expanded text and the names that were not set.

      set, even to an empty string  -> the variable's value
      unset, with a default         -> the default
      unset, no default             -> the text stays as written, and
                                       `claude mcp list` shows a warning"""
    missing: list[str] = []

    def replace(match: re.Match) -> str:
        name, default = match.group(1), match.group(2)
        if name in env:
            return env[name]
        if default is not None:
            return default
        missing.append(name)
        return match.group(0)

    return REFERENCE.sub(replace, text), missing


def audit_entry(entry: dict, env: dict) -> tuple[str, list[tuple[str, str]]]:
    """Review one server entry of a committed .mcp.json file. Returns the
    transport and a list of (level, finding); level is "fix" or "note"."""
    findings: list[tuple[str, str]] = []
    if "url" in entry and "type" not in entry:
        # Claude Code reads an entry without "type" as a stdio server. This one
        # has a url instead of a command, so it is skipped with an error.
        transport = "skipped"
        findings.append(("fix", 'has "url" but no "type": read as stdio and skipped. Add "type": "http".'))
    else:
        transport = entry.get("type", "stdio")
    if transport == "sse":
        findings.append(("fix", "the sse transport is deprecated: ask the provider for a Streamable HTTP endpoint."))
    if transport == "stdio":
        findings.append(("note", "stdio in a committed file is not a shared server: every clone starts "
                                 "its own local copy and needs the runtime installed."))
    # A literal credential: a header or environment variable whose NAME says
    # "secret" and whose VALUE is more than references and the word Bearer.
    named = [("header " + key, value) for key, value in entry.get("headers", {}).items()]
    named += [("env " + key, value) for key, value in entry.get("env", {}).items()]
    for label, value in named:
        literal = REFERENCE.sub("", value).replace("Bearer", "").strip()
        if literal and any(word in label.lower() for word in SECRET_WORDS):
            findings.append(("fix", f"{label} holds a literal credential. It stays in the repository's "
                                    "history: revoke and replace it, then write a ${VAR} reference."))
    if any(word + "=" in entry.get("url", "").lower() for word in ("key", "token")):
        findings.append(("fix", "credential in the URL, where it gets logged and displayed: revoke and "
                                "replace it, and send the new one in a header."))
    texts = [entry.get("command", ""), entry.get("url", ""), *entry.get("args", []),
             *entry.get("env", {}).values(), *entry.get("headers", {}).values()]
    for name in sorted({name for text in texts for name in expand(text, env)[1]}):
        findings.append(("note", f"${{{name}}} is not set on this machine and has no default: the text "
                                 "is sent as written, so expect a 401 until the variable is set."))
    return transport, findings


def print_audit(path: Path, env: dict) -> None:
    """Audit every server in one file. Only field NAMES are printed: a checker
    must never echo a value it suspects of being a secret."""
    print(f"\n  {path.relative_to(ROOT).as_posix()}")
    for name, entry in json.loads(path.read_text(encoding="utf-8"))["mcpServers"].items():
        transport, findings = audit_entry(entry, env)
        print(f"    {name}  ({transport})")
        for level, finding in findings or [("ok", "nothing to fix: credentials are references, not values.")]:
            indented(f"      {level:<5}", finding)


def resolve_scope(name: str, scopes: dict) -> tuple[str, dict]:
    """Which definition of a server name does Claude Code use? The first one
    found in the order local, project, user. The WHOLE entry is taken from that
    scope; fields are never merged across scopes. (The full order continues
    below user with plugin servers, then claude.ai connectors. A server the
    organisation provides with the managedMcpServers managed setting outranks
    all of them. This lab simulates only the three scopes.)"""
    for scope in ("local", "project", "user"):
        if name in scopes[scope]:
            return scope, scopes[scope][name]
    raise KeyError(name)


def check_connector_request(request: dict) -> list[str]:
    """The Messages API rules for the MCP connector, checked before sending:
    every server is used by exactly one toolset, every toolset names an
    existing server, and the URL is https. (Anthropic's servers make the
    connection, so the MCP server must be reachable from the internet.)"""
    problems = []
    servers = request.get("mcp_servers", [])
    toolsets = [tool for tool in request.get("tools", []) if tool.get("type") == "mcp_toolset"]
    for server in servers:
        uses = sum(1 for toolset in toolsets if toolset.get("mcp_server_name") == server["name"])
        if uses != 1:
            problems.append(f"server {server['name']!r} is named by {uses} mcp_toolset entries; it must be exactly 1")
        if not server["url"].startswith("https://"):
            problems.append(f"server {server['name']!r}: the url must start with https:// "
                            "(the connector cannot reach a localhost or stdio server)")
    for toolset in toolsets:
        if toolset.get("mcp_server_name") not in [server["name"] for server in servers]:
            problems.append(f"mcp_toolset names {toolset.get('mcp_server_name')!r}, which is not in mcp_servers")
    return problems


# --------------------------------------------------------------------------- #
# The lesson
# --------------------------------------------------------------------------- #

def main() -> None:
    show.title("Lesson 4.6: Deploy an MCP server - Streamable HTTP, authentication and scope")

    # ------------------------------------------------------------------ 1 --
    show.step("1. stdio or Streamable HTTP?")
    # MCP defines two standard transports. The choice follows from WHO USES THE
    # SERVER, not from which one is newer. A third name still appears in older
    # material: "HTTP+SSE", the transport of protocol revision 2024-11-05 (SSE,
    # server-sent events, is an HTTP response that stays open and delivers
    # messages one at a time). It is deprecated; do not build new servers on
    # it. Streamable HTTP may still use an SSE stream inside one response.
    show.table([
        ["who starts it", "the host, as a child process", "an operator: it runs as a service"],
        ["who uses it", "one person, on that machine", "many clients at once"],
        ["messages", "lines on stdin and stdout", "HTTP POST to one endpoint"],
        ["credentials", "environment variables", "a token on every request"],
        ["an update reaches", "each machine, one by one", "everyone, on the next request"],
    ], ["", "stdio", "Streamable HTTP"])
    show.say("""
        Rule of thumb: stdio for local and personal, Streamable HTTP for shared and
        remote. The rest of this lesson takes the stdio server of lesson 4.5 and
        deploys it the second way without changing a line of the server itself.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. First contact: a 401 that says where to sign in")
    # Authorization in MCP is OPTIONAL and belongs to the transport. On HTTP a
    # protected server follows OAuth 2.1 and plays the "resource server". (A
    # stdio server does no OAuth: its credentials come from its environment.)
    #
    # A new client knows one thing, the URL, and sends its first message with
    # no token. The 401 it gets is not a dead end: the WWW-Authenticate header
    # gives the address of a small public document, the PROTECTED RESOURCE
    # METADATA (RFC 9728), which names the authorization server to go to.
    app = new_app("A")
    hello = {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
             "clientInfo": {"name": "lab-http-client", "version": "0.1.0"}}
    first = exchange(app, "The client knows only the URL and has no token", "initialize", hello)
    pointer = re.search(r'resource_metadata="([^"]+)"', first["headers"]["WWW-Authenticate"]).group(1)
    metadata = exchange(app, "It fetches the document the 401 pointed at", http_method="GET", url=pointer)["body"]
    print()
    show.data(metadata, "Protected resource metadata")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Getting a token: PKCE, the resource parameter, an exact redirect URI")
    # The client now turns to the AUTHORIZATION SERVER named in the metadata.
    # It reads that server's own metadata first (RFC 8414; for an issuer with
    # no path, at <issuer>/.well-known/oauth-authorization-server, else the
    # OpenID Connect equivalent) and must refuse to go on when
    # `code_challenge_methods_supported` is missing: no PKCE, no sign-in.
    #
    # How does the authorization server know the client? Three ways exist:
    #   pre-registration      an administrator enters the client and its redirect
    #                         URIs in advance. This lab does that (REGISTERED_CLIENTS).
    #   Client ID Metadata    the client id is an https URL pointing at a small JSON
    #   Document              file about the client, which the server fetches. For
    #                         a client and server that have never met.
    #   Dynamic Client        the client registers itself through an API. Deprecated
    #   Registration          in revision 2026-07-28; kept for authorization
    #                         servers that do not support metadata documents.
    # A client that supports all three uses its pre-registered details if it has
    # them, then a metadata document, and dynamic registration only as a fallback.
    show.value("authorization server", metadata["authorization_servers"][0])

    # The verifier is fixed so that every run prints the same trace. A real
    # client makes a fresh random one per sign-in: secrets.token_urlsafe(48).
    verifier = "lab-demo-verifier-" + "x7Kq" * 8

    # A classic move-to-production failure: sign-in worked in testing, then the
    # deployed app sends its own redirect URI, which nobody registered.
    refused = authorize("desk-app", "https://desk.workshop.example/callback", pkce_challenge(verifier),
                        "workshop:read", resource=MCP_URL, user="mechanic-07")
    show.value("unregistered redirect", refused["error_description"])

    # The real sign-in asks for the least it needs: read access.
    read_token_value = sign_in("workshop:read", verifier)
    show.value("registered redirect", "code issued, then exchanged together with the PKCE verifier")
    show.value("access token", f"{clip(read_token_value, 24)}  ({len(read_token_value)} characters)")
    show.data(read_token(read_token_value), "The claims inside it")
    show.say("""
        "mechanic-07" stands for a person who signed in through a browser. The token
        lives for 600 seconds: a leaked token is useful only until it expires. If
        the authorization server also issued a refresh token, the client renews the
        access token with it, without a new sign-in.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. With the token: a session, and why the newest revision removes it")
    # The same first message, now with "Authorization: Bearer <token>". In
    # revisions up to 2025-11-25 a connection opens with three exchanges:
    #   POST initialize                 200; the server MAY assign a session id
    #   POST notifications/initialized  202 Accepted, no body (a notification)
    #   POST tools/list, ...            200 with one JSON object, or a stream of
    #                                   events when the server wants to send
    #                                   progress before the result
    opened = exchange(app, "initialize, this time with the token", "initialize", hello, token=read_token_value)
    session = opened["headers"]["MCP-Session-Id"]
    exchange(app, "The closing notification of the handshake", "notifications/initialized",
             token=read_token_value, session=session)
    listed = exchange(app, "A normal request", "tools/list", token=read_token_value, session=session)
    mcp_tools = listed["body"]["result"]["tools"]

    # The price of a session: start a second copy of the server, as you would
    # behind a load balancer, and let the next request land there.
    exchange(new_app("B"), "The same request reaches a second copy of the server", "tools/list",
             token=read_token_value, session=session)
    show.say("""
        Instance B never saw that session. With sessions, a deployment needs sticky
        routing (one client always reaches the same instance) or a session store
        shared by all instances. Revision 2026-07-28 removes the problem by removing
        the session:
    """)
    show.table([
        ["opening", "initialize + notifications/initialized", "none: each request states its version"],
        ["session", "MCP-Session-Id header (optional)", "removed"],
        ["server description", "the initialize result", "the server/discover method"],
        ["headers for proxies", "MCP-Protocol-Version", "plus Mcp-Method and Mcp-Name"],
        ["GET stream, resuming", "available", "removed (subscriptions/listen)"],
        ["several instances", "sticky routing or a shared store", "any instance answers"],
    ], ["", "up to 2025-11-25", "2026-07-28"])
    show.note("For a new server: keep per-user state in your own storage, keyed by the token's subject or by "
              "an id passed as a tool argument. Do not keep it in the connection.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. What the server must refuse")
    # Four tokens besides the one from step 3. All but the last carry a valid
    # signature from our own authorization server, so "the signature is fine"
    # is clearly not a sufficient check.
    forged_claims = {**read_token(read_token_value), "scope": "workshop:read workshop:write"}
    tokens = {
        "read": read_token_value,
        "write": sign_in("workshop:read workshop:write", verifier),
        "other_audience": mint_token("mechanic-07", "workshop:read", "https://billing.workshop.example/mcp", NOW + 600),
        "expired": mint_token("mechanic-07", "workshop:read", MCP_URL, NOW - 60),
        # Someone edited the claims to add the write scope and kept the old signature.
        "tampered": b64url(json.dumps(forged_claims).encode("utf-8")) + "." + read_token_value.split(".")[1],
    }
    cases = json.loads((DATA / "06_http_cases.json").read_text(encoding="utf-8"))["cases"]
    as_expected = 0
    for case in cases:
        token = tokens[case["token"]]
        in_url = case.get("token_in_url", False)
        response = handle_http(
            app, "POST", MCP_URL + (f"?access_token={token}" if in_url else ""),
            client_headers(None if in_url else token, None if case.get("no_session") else session, case.get("origin")),
            rpc("tools/call", {"name": case["tool"], "arguments": case["arguments"]}))
        as_expected += response["status"] == case["expect"]
        print(f"\n  {response['status']} {HTTPStatus(response['status']).phrase:<13}{case['name']}"
              + ("" if response["status"] == case["expect"] else f"   <- the case file expected {case['expect']}"))
        indented("      ", response["why"])
        if response["status"] == 403 and "WWW-Authenticate" in response["headers"]:
            indented("      ", "WWW-Authenticate: " + response["headers"]["WWW-Authenticate"])
    print()
    show.value("as the case file expects", f"{as_expected} of {len(cases)}")
    # How a client reads the status. Look at the WWW-Authenticate header, not
    # only at the number: this server's 403 has two different meanings.
    show.table([
        ["401", "no token, or not an acceptable one", "sign in (again); the header says where"],
        ["403 + insufficient_scope", "token fine, permission missing", "ask the user for the scope named"],
        ["403 without that header", "the request is not allowed at all", "do not retry (here: Origin)"],
        ["400", "the request itself is malformed", "fix the client; a new token changes nothing"],
    ], ["status", "meaning", "what the client does"])

    # ------------------------------------------------------------------ 6 --
    show.step("6. The same function on a real socket, and in the official SDK")
    # Everything so far called handle_http() directly. Nothing in it was
    # pretend HTTP; only the socket was missing. Here it is for one request
    # (read first_contact_over_socket: it binds to 127.0.0.1, not 0.0.0.0).
    # Plain http is acceptable on the loopback address while developing.
    # Anything remote must be https: a bearer token sent in clear text can be
    # read and reused by whoever sees the traffic.
    try:
        # The port changes on every run, so it is not printed: the trace stays the same.
        status, challenge = first_contact_over_socket(new_app("socket"), rpc("initialize", hello))
        show.value("POST to 127.0.0.1/mcp", f"{status} {HTTPStatus(status).phrase}, WWW-Authenticate: "
                                            f"{clip(challenge, 30)}")
        show.say("The same 401 as in step 2: the socket carries bytes and adds no logic of its own.")
    except OSError as error:
        show.note(f"No local socket here ({error}); nothing later depends on this step.")

    # A real project does not write this layer by hand. The official Python SDK
    # (`pip install mcp`, 2.x) contains it, and the decisions made above turn
    # into arguments. Checked against mcp 2.3.0:
    print()
    for line in (
        'server = MCPServer("workshop", token_verifier=MyVerifier(), auth=AuthSettings(',
        '    issuer_url="https://auth.workshop.example",',
        '    resource_server_url="https://mcp.workshop.example/mcp",',
        '    required_scopes=["workshop:read"], validate_token_resource=True))',
        'server.run(transport="streamable-http", json_response=True, stateless_http=True)',
    ):
        print("    " + line)
    # token_verifier   your object with one async method, verify_token(token),
    #                  returning an AccessToken or None. Give it together with `auth`.
    # validate_token_resource=True
    #                  refuse a token whose resource is not resource_server_url.
    #                  The SDK compares AccessToken.resource, which YOUR
    #                  verifier must fill in from the token's audience. In
    #                  2.3.0 the check is off (with a warning) unless you set
    #                  it; the SDK says 3.0 will turn it on by default.
    # required_scopes  needed on every request; without them the SDK answers
    #                  403 insufficient_scope. For a per-tool rule like
    #                  TOOL_SCOPES, the tool reads the caller with
    #                  get_access_token() (in mcp.server.auth.middleware.
    #                  auth_context) and decides itself.
    # run(...)         serves on 127.0.0.1, port 8000, path /mcp unless told
    #                  otherwise. json_response=True answers a POST with one
    #                  JSON object; stateless_http=True keeps no session.
    # Origin checks    on 127.0.0.1 (or localhost) the SDK switches its Host and
    #                  Origin checks on by itself. Under any other host they are
    #                  OFF unless you pass transport_security=
    #                  TransportSecuritySettings(allowed_hosts=[...],
    #                  allowed_origins=[...]) to run().

    # ------------------------------------------------------------------ 7 --
    show.step("7. Who is calling? A model on the authenticated path")
    # The model never speaks HTTP and never sees a token. The host (this code)
    # offers the listed tools to the model, and when the model answers with a
    # tool_use block the host makes the HTTP request and attaches the token
    # there. lab.run_agent runs the tool loop of lesson 2.2; the new part is
    # call_tool_over_http(). run_agent wants one handler per tool name that
    # takes only the model's arguments; functools.partial fills in the first
    # four arguments (instance, token, session, tool name) now, and run_agent
    # supplies the model's arguments when it calls the handler.
    def handlers(token: str, names: list[str]) -> dict:
        return {name: functools.partial(call_tool_over_http, app, token, session, name) for name in names}

    tools = tools_to_claude(mcp_tools)                 # inputSchema -> input_schema, as in lesson 4.5
    system = ("You are the service desk assistant of a bicycle workshop. Use the tools to look things up "
              "or record things. If a tool fails, say so plainly. Answer in one or two sentences.")
    log_start = len(app["log"])

    print("\n  Run 1: a read question, with the read-only token")
    read_tools = [tool for tool in tools if TOOL_SCOPES.get(tool["name"]) == "workshop:read"]
    first_run = run_agent(
        "Is a rear derailleur in stock, and what does it cost?",
        tools=read_tools, handlers=handlers(read_token_value, [tool["name"] for tool in read_tools]),
        system=system, max_turns=4, max_tokens=300,
        offline=Script([tool_call("parts_search", query="rear derailleur"),
                        "Yes: the 11-speed rear derailleur (DR-RD-510) is in stock, 3 pieces, at 64.00 EUR."]))
    seen_by_the_model = json.dumps([system, read_tools, first_run.messages], default=str)
    show.value("token in the model's input", read_token_value in seen_by_the_model)
    show.say("""
        False, and it has to be. The token travels in HTTP headers between this
        program and the server. Text that reaches a model can be repeated by it,
        stored with the conversation or drawn out by a prompt injection, so a
        credential never belongs in a prompt, a tool description or a tool result.
    """)

    print("  Run 2: a write request, still with the read-only token")
    # Only the one tool this task needs is offered (lesson 4.4). The SERVER,
    # not the tool list, enforces the permission: the call comes back as 403.
    note_tool = [tool for tool in tools if tool["name"] == "add_work_order_note"]
    second_run = run_agent(
        "Add this note to work order WO-1042: the customer will collect the bike on Friday.",
        tools=note_tool, handlers=handlers(read_token_value, ["add_work_order_note"]),
        system=system, max_turns=4, max_tokens=300,
        offline=Script([tool_call("add_work_order_note", order_id="WO-1042",
                                  note="The customer will collect the bike on Friday."),
                        "I could not add the note: this connection has read access only. Please reconnect "
                        "with write access, or ask a colleague who has it."]))
    if any("HTTP 403" in str(call["result"]) for call in second_run.tool_calls):
        show.value("refused with 403", "yes: the model received an error result instead of a success")
    else:
        show.note("The model did not call the note tool this time, so there was no 403 to see. "
                  "Run again, or compare with --offline.")

    # What a client does about 403 insufficient_scope is called STEP-UP: it
    # asks the user to approve the scope set the challenge named (this server
    # names the scopes the token had plus the missing one: "workshop:read
    # workshop:write"), receives a new token and repeats the call a limited
    # number of times.
    exchange(app, "After the user approves workshop:write, the same call again", "tools/call",
             {"name": "add_work_order_note", "arguments": {
                 "order_id": "WO-1042", "note": "The customer will collect the bike on Friday."}},
             token=sign_in("workshop:read workshop:write", verifier), session=session)

    print("\n  The server's log of this step: who asked for what")
    show.table([[line["who"], line["what"], line["status"]] for line in app["log"][log_start:]],
               ["who", "request", "status"])
    show.say("""
        Every line names a person, because every token was issued to one. That is
        USER IDENTITY: the server can apply that user's own permissions, and the log
        can answer "who changed WO-1042?". The alternative is SERVICE IDENTITY: one
        static key or service account in a header, used by everybody. It is simpler
        to set up, but every line of this log would carry the same name, and the
        model could reach whatever the key can reach, whoever is asking. Find out
        which of the two a server uses before you connect it.

        (The status column is HTTP's. A tool that ran but reported a failure, such
        as a search with no match, still comes back as 200 with isError set in the
        body: authorization passed, the tool itself said no.)
    """)
    # A service identity is not always the wrong choice. The fault described
    # above is ONE identity shared by many people. An agent that runs on a
    # schedule acts for nobody in particular, so it gets an identity that
    # belongs to it alone, and the log can still name who acted.
    show.note("An agent that runs with nobody signed in needs a service identity of its own. Lesson 15.6 "
              "compares that with acting for a user, and builds an audit log that records both.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Configuration files hold references, never values")
    # In Claude Code, a server shared with a team is described in `.mcp.json`
    # at the root of the repository, and that file is committed. So it must
    # hold no credential. It holds a REFERENCE, ${NAME}; each person (or the
    # build system) supplies the value through the environment at run time,
    # from a secret manager or a login step.
    #
    # First the sample workspace's file as it looks on a new teammate's machine
    # (nothing set yet), then a copy with four mistakes in it.
    print_audit(SAMPLE / ".mcp.json", env={})
    print_audit(DATA / "06_bad.mcp.json", env={})
    print("\n  How a reference expands")
    rows = []
    for text, state, env in [
        ("Bearer ${WORKSHOP_MCP_TOKEN}", "set", {"WORKSHOP_MCP_TOKEN": "<value from the secret manager>"}),
        ("Bearer ${WORKSHOP_MCP_TOKEN}", "unset", {}),
        ("${WORKSHOP_DB:-./data/workshop.db}", "unset", {}),
        ("${WORKSHOP_DB:-./data/workshop.db}", "set to empty", {"WORKSHOP_DB": ""}),
    ]:
        rows.append([text, state, expand(text, env)[0] or "(an empty string)"])
    show.table(rows, ["written in the file", "variable is", "what the server receives"])
    show.say("""
        Two things to remember. A variable set to an empty string counts as set, so
        the default is NOT used. And replacing a pasted key by a reference in a
        later commit does not un-leak it: the old value stays in the repository's
        history. A committed key is a leaked key. Revoke it and issue a new one.
        (Lesson 8.7 covers rotation; lessons 6.5 and 8.4 build hooks that can stop
        such a write before it happens.)
    """)
    # One more documented rule: in the url and headers of a remote server,
    # Claude Code reads its own credentials (ANTHROPIC_API_KEY and similar
    # names) as empty, so that a project file cannot send your Claude
    # credentials to a server it names. Give an MCP credential its own name.

    # ------------------------------------------------------------------ 9 --
    show.step("9. Scope: who gets the server")
    # A second meaning of the word, unrelated to token scopes: in Claude Code a
    # scope is WHERE a server definition is stored, which decides who has it.
    show.table([
        ["local (the default)", "~/.claude.json, under the project's path", "you, in this project"],
        ["project", ".mcp.json in the repository, committed", "everyone working in the repository"],
        ["user", "~/.claude.json", "you, in all your projects"],
        ["managed", "managed-mcp.json, or managedMcpServers in managed settings", "everyone in the organisation"],
    ], ["scope", "stored in", "who gets the server"])

    # The same name at several scopes: one definition wins, as a whole. The
    # local and user entries are simulated in a data file (a lesson never reads
    # your real ~/.claude.json); the project entry is the sample workspace's.
    scope_file = json.loads((DATA / "06_scopes.json").read_text(encoding="utf-8"))
    scopes = {
        "local": scope_file["local"]["mcpServers"],
        "project": json.loads((SAMPLE / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"],
        "user": scope_file["user"]["mcpServers"],
    }
    winner, entry = resolve_scope("suppliers", scopes)
    print()
    for scope in ("local", "project", "user"):
        print(f"    {scope:<8} suppliers -> {scopes[scope]['suppliers']['url']}" + ("   <- used" if scope == winner else ""))
    show.value("headers of the winner", entry.get("headers", "none: nothing is merged in from the project entry"))
    show.say("""
        Local beats project beats user. Handy for pointing your own sessions at a
        test server, and a trap when you forget the override exists. A server from
        a project's .mcp.json also waits for your approval in an interactive session.
    """)
    # Transport and scope have to agree, and authentication with both:
    show.table([
        ["stdio + local or user", "a personal tool on your machine", "fits"],
        ["stdio + project", "looks shared; each clone runs its own copy", "per-developer tools only"],
        ["http + project", "one server for the team", "fits; reference or sign-in"],
        ["http + managed", "one server for the organisation", "fits; per-user sign-in"],
    ], ["transport + scope", "what you really get", "verdict"])

    # ----------------------------------------------------------------- 10 --
    show.step("10. One remote server, three hosts")
    # (a) CLAUDE CODE. Commands for your own terminal: the lesson prints them
    # and runs none. In the first one, everything after "--" is the command
    # that starts the stdio server.
    print("  (a) Claude Code\n")
    for command in (
        "claude mcp add --transport stdio --scope project workshop -- python mcp_server/workshop_server.py",
        "claude mcp add --transport http --scope project suppliers https://suppliers.example.com/mcp",
        'claude mcp add --transport http suppliers https://suppliers.example.com/mcp --header "Authorization: Bearer <token>"',
    ):
        print("    " + command)
    show.say("""

        The second command stores only the URL. If the server uses OAuth, each
        person signs in with /mcp inside Claude Code (or `claude mcp login
        suppliers`): a browser opens, and the tokens are stored securely and
        refreshed automatically. The third command stores a fixed header, so it
        stays at local scope. At project scope the entry is in the committed
        .mcp.json, where the header must be a ${VAR} reference. For credentials
        that change often, `headersHelper` names a command that prints fresh
        headers each time Claude Code connects.
    """)

    # (b) THE MESSAGES API: the MCP connector (a beta feature). Your application
    # contains no MCP client. It names the server in the request; Anthropic's
    # servers connect to it, list its tools and call them during the turn.
    # Know the limits before choosing it: tool calls only (no resources, no
    # prompts); the server must be reachable from the internet over https; your
    # application obtains and renews the access token itself; and the feature
    # is not covered by zero-data-retention arrangements.
    print("  (b) The Messages API: the MCP connector\n")
    # To try it against a public server of your own, set LAB_REMOTE_MCP_URL and,
    # if the server needs one, LAB_REMOTE_MCP_TOKEN. They are read from the
    # environment and never from a file in the repository (step 8).
    remote_url = os.environ.get("LAB_REMOTE_MCP_URL", "")
    remote_token = os.environ.get("LAB_REMOTE_MCP_TOKEN", "") if remote_url else ""
    server_entry = {"type": "url", "url": remote_url or MCP_URL, "name": "workshop"}
    if not remote_url:
        server_entry["authorization_token"] = "<an access token for that server>"
    elif remote_token:
        server_entry["authorization_token"] = remote_token
    question = [{"role": "user", "content": "Is a rear derailleur in stock?"}]
    connector = {"claude": {"betas": ["mcp-client-2025-11-20"], "mcp_servers": [server_entry]}}
    toolset = [{"type": "mcp_toolset", "mcp_server_name": "workshop"}]
    request = claude_request(question, tools=toolset, max_tokens=300, extra=connector)
    # A deep copy for display: hiding the token in it leaves the real request untouched.
    printable = json.loads(json.dumps(request))
    if remote_token:
        printable["mcp_servers"][0]["authorization_token"] = "<hidden: from LAB_REMOTE_MCP_TOKEN>"
    show.data(printable, "client.beta.messages.create(**this)")
    problems = check_connector_request(request)
    show.value("local check", "; ".join(problems) or "passes")
    # The mistake the check exists for: pointing the connector at the server on
    # your own machine, and leaving out the toolset entry.
    localhost = {"mcp_servers": [{"type": "url", "url": "http://localhost:8000/mcp", "name": "workshop"}], "tools": []}
    for problem in check_connector_request(localhost):
        indented("    with a localhost url: ", problem)
    print()

    if current_provider() == "claude" and remote_url and not problems:
        try:
            reply = chat(question, tools=toolset, max_tokens=300, extra=connector, offline="(not used)")
        except LabError:
            raise                                      # setup problems: run_lesson prints the advice
        except Exception as error:                     # noqa: BLE001 - e.g. the API could not reach your server
            show.note(f"The request was not completed: {type(error).__name__}: {clip(str(error), 200)}")
        else:
            show.reply(reply, label="reply through the connector")
    else:
        show.note("Not sent: this needs the claude back end and a public https server. Set LAB_REMOTE_MCP_URL "
                  "(and LAB_REMOTE_MCP_TOKEN if the server wants a token), then run with --provider claude.")
        # Illustrative, not a measurement: the documented shape of the two
        # block types the connector adds. Call and result arrive in the SAME
        # assistant message, because the tool ran on the server side.
        show.data([
            {"type": "mcp_tool_use", "id": "mcptoolu_EXAMPLE", "name": "parts_search",
             "server_name": "workshop", "input": {"query": "rear derailleur"}},
            {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_EXAMPLE", "is_error": False,
             "content": [{"type": "text", "text": "(the tool's text)"}]},
        ], "Recorded example of the extra content blocks (illustrative)")

    # (c) MANAGED AGENTS. The configuration is split so that a reusable agent
    # definition never contains a secret: the AGENT names the server, a VAULT
    # holds the credential, a SESSION joins the two. Anthropic matches the
    # credential to the server by URL and adds it outside the agent's sandbox.
    # Lesson 5.6 covers when a managed agent is the right runtime.
    print("\n  (c) A managed agent\n")
    show.data({
        "1. on the agent (no credential field exists)": {
            "mcp_servers": [{"type": "url", "name": "workshop", "url": MCP_URL}],
            "tools": [{"type": "mcp_toolset", "mcp_server_name": "workshop"}]},
        "2. a credential added to a vault (keyed by the server's URL)": {
            "display_name": "Workshop MCP",
            "auth": {"type": "static_bearer", "mcp_server_url": MCP_URL, "token": "<the token>"}},
        "3. on the session": {"agent": "<agent id>", "environment_id": "<environment id>", "vault_ids": ["<vault id>"]},
    })
    show.note('A hosted MCP server usually expects an OAuth access token (vault type "mcp_oauth", which Anthropic '
              "can refresh for you), not the API key of the service's ordinary REST API. They are different systems.")

    # ----------------------------------------------------------------- 11 --
    show.step("11. Controls for whoever operates this")
    # Connecting a server is a grant of power. These levers keep the grant as
    # small as the job. The first is read from the sample workspace's settings:
    # a rule names one tool (mcp__<server>__<tool>) or a whole server
    # (mcp__<server>).
    permissions = json.loads((SAMPLE / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]
    for kind in ("allow", "ask", "deny"):
        rules = [rule.removeprefix("mcp__") for rule in permissions.get(kind, []) if rule.startswith("mcp__")]
        show.value(f"{kind} (after mcp__)", ", ".join(rules) or "no MCP rules")
    print()
    show.table([
        ["per-tool permission", "allow / ask / deny rules, as above", "what Claude may call unasked"],
        ["connector tool list", "mcp_toolset: default_config, configs", "which tools a request exposes"],
        ["approved servers", "allowedMcpServers, deniedMcpServers", "what users may add; deny wins"],
        ["fixed server set", "managed-mcp.json, deployed by IT", "users' own servers do not load"],
        ["pinned versions", "an exact version in the start command", "no surprise change of tools"],
        ["redirect URIs", "one registered per environment", "sign-in that works in production"],
    ], ["control", "where it is set", "what it decides"])
    show.say("""
        Match approved servers by URL or by exact command: a name is only a label
        the user chose. And pin what you depend on. A server you do not operate can
        rename a tool or change a schema on any day, and a workflow then fails for
        reasons nobody on your team changed.
    """)
    # Two facts about the rules above shape a production set-up.
    # 1. In a settings file an MCP rule names a server and a tool, never the
    #    tool's arguments: Claude Code skips any mcp__ rule with parentheses
    #    there. (To match a parameter of an MCP tool you pass a deny rule on
    #    the command line, with --disallowedTools.) So "write to the test
    #    system only" cannot be an allow rule on one shared server. Run one
    #    server per environment, each with its own name, URL and token
    #    audience; the server name then carries the environment.
    # 2. A server can change its tool list while connected and announce it with
    #    a list_changed notification. Claude Code then fetches the new list
    #    (and keeps the old one if that fetch fails). So a tool can get a new
    #    name in the middle of a session, and a rule that spells out the old
    #    name does not match the new one.
    show.say("""
        A rule in a settings file cannot look at the arguments of an MCP tool, so it
        cannot say "only in the test system". With one server per environment the
        server's name says it, and each environment can sit in a different list. One
        possible choice:
    """)
    for env, kind in (("dev", "allow"), ("staging", "ask"), ("prod", "deny")):
        show.value(f"{env} ({kind})", f"mcp__workshop-{env}__add_work_order_note")
    print()
    show.note("Lesson 10.4 takes this further: one server per environment, tool lists that change, replay and "
              "rollback. Lesson 16.6 checks a whole organisation's MCP server policy. One trap to know now: an "
              "EMPTY allowedMcpServers list blocks every server except a few documented exceptions, while "
              "leaving the setting out blocks none.")

    show.takeaways([
        "stdio for local and personal, Streamable HTTP for shared and remote. HTTP+SSE is deprecated and the "
        "newest revision drops sessions, so do not design around connection state.",
        "On HTTP a protected server is an OAuth resource server: 401 tells the client where to sign in, "
        "403 insufficient_scope tells it which permission is missing.",
        "Check signature, expiry, audience and scope on every request, validate Origin, and never forward "
        "the caller's token to another system.",
        "The token lives in the Authorization header: not in the URL, not in a prompt, not in a tool result.",
        "Committed configuration holds ${VAR} references, never values. A committed key is a leaked key.",
        "Transport, configuration scope and authentication are separate choices that have to agree. A stdio "
        "entry in a shared file is a private copy for each person.",
        "One remote server plugs into Claude Code (sign-in or header), the Messages API connector (token in "
        "the request) and a managed agent (credential in a vault). The server stays; the credential handling changes.",
    ])

    # TRY THIS
    # --------
    # 1. In step 3, exchange a code with the wrong verifier and print the result:
    #        grant = authorize("desk-app", REDIRECT_URI, pkce_challenge(verifier),
    #                          "workshop:read", resource=MCP_URL, user="mechanic-07")
    #        print(token_endpoint(grant["code"], "someone-else", resource=MCP_URL))
    #    This is what PKCE does to a stolen code.
    # 2. In handle_http, delete the two lines of the audience check (`elif
    #    claims["aud"] != MCP_URL` and the line after its comment). Step 5 then
    #    shows a token for the billing server being accepted here.
    # 3. Add a case to data/06_http_cases.json, for example the "write" token
    #    with "origin": "https://desk.workshop.example", decide what "expect"
    #    should be, and check yourself.
    # 4. Remove "add_work_order_note" from TOOL_SCOPES. Does the read-only token
    #    gain write access? Read part 6 of handle_http to see why not.


if __name__ == "__main__":
    run_lesson(main)
