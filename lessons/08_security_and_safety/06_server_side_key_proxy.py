"""
Lesson 8.6: Keep the key on the server - a backend proxy and clean secret loading

WHAT YOU WILL LEARN
-------------------
* Why a key inside a web page or a mobile app is a public key.
* The backend-for-frontend pattern: the browser talks to YOUR server, and only
  your server talks to the model API.
* What that server must own: the credential, the system prompt, the model, the
  length limit, the tools, per-user sign-in and limits, and the log.
* Why the server builds a NEW upstream request instead of forwarding the
  browser's request.
* How code finds its credential on a laptop, in CI and on a server, and why
  short-lived tokens beat long-lived keys where you can get them.
* How to scan code and build output for key-shaped strings, and why a
  committed key must be rotated, not just deleted.

WHY IT MATTERS
--------------
A key in front-end code is read by the first curious visitor, then used to run
up your bill, read your files or burn your rate limit. A proxy that simply
forwards whatever the browser sends is barely better: the visitor still picks
the model, the prompt, the tools and the length, and you pay. The fix is a thin
server with firm rules, plus boring discipline about where secrets live.

HOW TO RUN
----------
    python run.py 8.6                    the proxy's upstream calls go to your local model
    python run.py 8.6 --offline          scripted replies, same output every run
    python run.py 8.6 --provider claude  the proxy calls Claude (optional setup)

Only the reply text changes between back ends. Every security check gives the
same result, because the checks live in the proxy, not in the model.

WORDS USED
----------
credential     Whatever proves to the model API who is calling: an API key or
               a short-lived access token.
proxy          Here: your own small server that sits between the browser and
               the model API and decides what is allowed through.
session token  Your app's own sign-in token for one user. It works only with
               your server and you can revoke it. It is NOT a model API key.
secret store   A service that holds secrets and hands them to a process at
               start-up (a cloud secrets manager, or a CI system's secrets).
rotate         Create a new key, switch the code to it, then disable and
               delete the old one.
CI             Continuous integration: the automated system that tests and
               builds your code on every change.
"""

# --- Standard opening of every lesson ---------------------------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

from lab import ROOT, chat, claude_request, current_provider, run_lesson, show  # noqa: E402

# SOURCES for the key and token lifetimes in step 7 (read 2026-12-14):
#   https://platform.claude.com/docs/en/manage-claude/api-keys
#   https://platform.claude.com/docs/en/manage-claude/workload-identity-federation
#   https://platform.claude.com/docs/en/manage-claude/wif-reference

DATA = Path(__file__).resolve().parent / "data"

# A FAKE key, assembled at run time. Writing a key-shaped string literally into
# source code would trip secret scanners (yours, your host's, your colleagues')
# and teach the very habit this lesson warns against. Building it from pieces
# means no key-shaped text exists in any file of this lab.
KEY_PREFIX = "sk-" + "ant-"
FAKE_KEY = KEY_PREFIX + "EXAMPLE0" * 3

# What "key-shaped" means for our scanner: the prefix followed by a long run of
# key characters. Real scanners use many such patterns (one per provider) plus
# entropy checks; one pattern is enough to show the idea.
KEY_PATTERN = re.compile(re.escape(KEY_PREFIX) + r"[A-Za-z0-9_\-]{16,}")

# --- The proxy's own policy. These values live on the SERVER. ---------------
# The browser can never change them, because it never sends them: it sends a
# question, and the server decides everything else.
SYSTEM_PROMPT = (
    "You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. "
    "Answer in at most two short sentences. You cannot see order records: if asked "
    "about a specific order, say a staff member will confirm by email."
)
UPSTREAM_MAX_TOKENS = 200        # a cap on every reply, so no caller can order an essay
MAX_MESSAGE_CHARS = 2000         # a cap on every question, so no caller can send a book
MAX_BODY_BYTES = 20_000          # refuse to even read a body larger than this
RATE_LIMIT_PER_MINUTE = 4        # per signed-in user (small, so the demo reaches it)
# NOTE: this limit counts REQUESTS. A 2000-character question and a ten-word
# question count the same, although the long one uses many more input tokens.
# Lesson 10.3 builds limits in tokens: a ledger (a running token count) per
# tenant (one customer of a shared service), and fair sharing of one provider
# limit between tenants. This lesson keeps the simple per-user request count.

# Your app's sessions: created when a person signs in to YOUR site. A real app
# keeps these in a database or a signed cookie, and the browser usually sends
# them as a cookie. A dict and a plain header keep the demo short.
SESSIONS = {"sess-alice-7f3a": "alice", "sess-bob-21c9": "bob"}

OFFLINE_REPLY = "Thanks for asking. A staff member will check and confirm by email today."


def scan_for_keys(text: str, where: str) -> list[str]:
    """Return 'where:line: text' for every line holding a key-shaped string."""
    hits = []
    for number, line in enumerate(text.splitlines(), 1):
        if KEY_PATTERN.search(line):
            hits.append(f"{where}:{number}: {line.strip()}")
    return hits


def load_credential(env: dict) -> dict | None:
    """Read the upstream credential BY REFERENCE: from a named environment
    variable, which a secret store fills when the process starts. The code names
    the variable; it never contains the value. Returns None when it is not set.

    The SDK does the same by itself: `Anthropic()` reads ANTHROPIC_API_KEY, or
    you pass a key fetched from a secrets manager with
    `Anthropic(api_key=key_from_your_secrets_manager)`. Keys never belong in
    source control, in client-side code, or in prompts."""
    value = env.get("ANTHROPIC_API_KEY", "")
    if not value:
        return None
    return {"source": "environment variable ANTHROPIC_API_KEY", "value": value}


def build_upstream_request(message: str) -> dict:
    """A brand-new request, built from the server's settings plus ONE field
    taken from the client: the question text.

    Not `request = client_body`, and not a copy of the client's headers. A
    request the browser shaped would carry its choices (model, system prompt,
    tools, max_tokens) and its `Origin` header (the header a browser adds to
    say which website made the request). The Claude API treats a request
    with an `Origin` header as a browser request, and rejects it unless it opts
    in with a special header (see step 1). Building fresh avoids all of that."""
    return {
        "messages": [{"role": "user", "content": message}],
        "system": SYSTEM_PROMPT,
        "max_tokens": UPSTREAM_MAX_TOKENS,
        # The model is a server setting too. Here it is the lab's configured
        # model (LAB_CLAUDE_MODEL or the local Ollama model), never the client's.
    }


def allow_request(state: dict, user: str) -> bool:
    """Per-user sliding-window limit: at most RATE_LIMIT_PER_MINUTE requests in
    the last 60 seconds ("sliding" because the 60 seconds are counted back from
    now, so old requests drop out as the clock moves on). Without it, one signed-in account (or a stolen session)
    can turn your proxy into a free, unlimited endpoint billed to you. A real
    service with several server processes keeps these counts in a shared store."""
    now = time.monotonic()
    recent = [t for t in state["hits"].get(user, []) if now - t < 60]
    allowed = len(recent) < RATE_LIMIT_PER_MINUTE
    if allowed:
        recent.append(now)
    state["hits"][user] = recent
    return allowed


def finish(state, request_id, user, status, body, usage=None, note=""):
    """Write one structured log entry and return the HTTP answer.
    The log records WHO, WHAT HAPPENED and HOW MUCH - never headers, never the
    credential, never the full question (it may hold personal data)."""
    usage = usage or {}
    state["log"].append({
        "request_id": request_id, "user": user, "status": status,
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0), "note": note,
    })
    return status, body


def handle_chat(state: dict, headers, raw_body: bytes) -> tuple[int, dict]:
    """The whole policy of the proxy, in the order it is applied."""
    # The lock lets one request at a time touch the shared state (counters,
    # log). Holding it for the whole call, model call included, keeps the demo
    # simple. A real proxy would hold it only around the counters: otherwise
    # one slow model reply makes every other user wait.
    with state["lock"]:
        state["counter"] += 1
        request_id = f"req-{state['counter']:04d}"

        # 1. WHO is calling? Your own sign-in, checked on every request.
        user = SESSIONS.get(headers.get("X-App-Session", ""))
        if user is None:
            return finish(state, request_id, "-", 401, {"error": "Please sign in first."},
                          note="no valid session")

        # 2. HOW OFTEN? Checked before any work is done, so refused calls are cheap.
        if not allow_request(state, user):
            return finish(state, request_id, user, 429,
                          {"error": "Too many requests. Try again in a minute."},
                          note="rate limit")

        # 3. WHAT exactly? Accept one field, a string of bounded length.
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            body = None
        message = body.get("message") if isinstance(body, dict) else None
        if not isinstance(message, str) or not message.strip():
            return finish(state, request_id, user, 400, {"error": "Send {\"message\": text}."},
                          note="bad body")
        if len(message) > MAX_MESSAGE_CHARS:
            return finish(state, request_id, user, 400,
                          {"error": f"Messages are limited to {MAX_MESSAGE_CHARS} characters."},
                          note=f"{len(message)} chars")
        # Anything else the client sent is IGNORED (rejecting it with 400 is
        # equally good). What matters: it is never forwarded.
        dropped = sorted(key for key in body if key != "message")

        # 4. Build a fresh upstream request and remember it for the trace.
        upstream = build_upstream_request(message)
        state["upstream"][request_id] = {
            "request": upstream,
            "client_fields_dropped": dropped,
            "client_headers_seen": sorted(headers.keys()),
        }

        # 5. Call the model. The credential is used here, inside the server,
        # and nowhere else. (On the claude back end the lab's shared SDK client
        # is created once, with no arguments, so it takes its credential from
        # the environment - the same as `client = Anthropic()` at the start of
        # a real service.)
        try:
            reply = chat(**upstream, offline=OFFLINE_REPLY)
        except Exception as error:  # noqa: BLE001 - any upstream failure, on purpose
            # The model service is down, not set up, overloaded or rejected the
            # call. A server catches every failure here, so one bad upstream
            # call never crashes the request. 502 means "Bad Gateway": the
            # service behind us failed. Tell the client as little as possible;
            # keep the detail for the operator.
            state["errors"].append(error)
            return finish(state, request_id, user, 502,
                          {"error": "The assistant is unavailable right now."},
                          note="upstream error")
        state["upstream"][request_id]["answered_by"] = reply.model
        text = reply.text.strip() or "(the model returned no text this time)"
        # stop_reason "refusal" means Claude declined to answer; the page gets
        # one fixed, polite sentence instead of the raw reply.
        if reply.stop_reason == "refusal":
            text = "Sorry, I can't help with that request."
        note = f"dropped {', '.join(dropped)}" if dropped else ""
        # 6. Return ONLY what the page needs: the answer and an id to quote to
        # support. Not the model name, not usage, not the upstream request.
        return finish(state, request_id, user, 200, {"request_id": request_id, "reply": text},
                      usage=reply.usage, note=note)


class ProxyHandler(BaseHTTPRequestHandler):
    """HTTP plumbing only: read the body, call handle_chat(), write JSON back.
    A production proxy would use a web framework behind HTTPS; the policy in
    handle_chat() would be the same."""

    def do_POST(self):
        if self.path != "/chat":
            return self.reply(404, {"error": "not found"})
        # Content-Length is the body size the client claims. Check it before
        # reading, so nobody can make the server read (and hold) a huge body.
        # 413 means "Payload Too Large".
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            return self.reply(400, {"error": "bad Content-Length"})
        if length > MAX_BODY_BYTES:
            return self.reply(413, {"error": "request too large"})
        status, body = handle_chat(self.server.state, self.headers, self.rfile.read(length))
        self.reply(status, body)

    def reply(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.server.state["bodies"].append(data.decode("utf-8"))

    def log_message(self, *args):
        # The default handler prints a line per request to the console. We keep
        # our own structured log instead (see finish()).
        pass


def call_proxy(port: int, session: str | None, body: dict) -> tuple[int, dict]:
    """The simulated browser: one POST to the proxy, like a page's fetch() call."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/chat", data=json.dumps(body).encode("utf-8"), method="POST",
        # Browsers add an Origin header to cross-site requests by themselves.
        headers={"Content-Type": "application/json", "Origin": "https://shop.example"})
    if session:
        request.add_header("X-App-Session", session)
    # An opener with no proxy settings, so this local call never goes through a
    # corporate HTTP proxy configured on the machine.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=180) as response:
            return response.status, json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as error:
        # urllib raises for every 4xx/5xx answer; those are normal answers here.
        return error.code, json.loads(error.read() or b"{}")
    except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
        # No answer at all (for example a local model slower than the timeout).
        # Status 0 is our own marker for "no HTTP answer", not a real status.
        return 0, {"error": f"no answer from the proxy ({error})"}


def resolve_credential(env: dict, signed_in_profile: bool) -> str:
    """Which credential the SDK would pick, simplified from its documented order
    (first match wins): a credential passed in code, then ANTHROPIC_API_KEY /
    ANTHROPIC_AUTH_TOKEN, then a profile named by ANTHROPIC_PROFILE, then the
    Workload Identity Federation variables, then the active sign-in profile.
    This demo never passes a credential in code, so it starts at step two.
    Federation needs all three of: the rule id, the organisation id, and an
    identity token (a file path or the token itself); with one missing, the
    SDK moves on to the next source.
    The demo treats an empty variable as unset. The real SDK may not: the
    docs warn that a variable set to "" can still take its slot, so unset
    unused credential variables instead of blanking them.
    The full table is on the platform's 'WIF reference' page; check it there."""
    if env.get("ANTHROPIC_API_KEY"):
        return "API key from the environment (long-lived secret)"
    if env.get("ANTHROPIC_AUTH_TOKEN"):
        return "the access token in ANTHROPIC_AUTH_TOKEN"
    if env.get("ANTHROPIC_PROFILE"):
        return "the named profile"
    if (env.get("ANTHROPIC_FEDERATION_RULE_ID") and env.get("ANTHROPIC_ORGANIZATION_ID")
            and (env.get("ANTHROPIC_IDENTITY_TOKEN_FILE") or env.get("ANTHROPIC_IDENTITY_TOKEN"))):
        return "Workload Identity Federation (short-lived token, no stored key)"
    if signed_in_profile:
        return "CLI sign-in profile (short-lived token, no key)"
    return "NOTHING: the first request fails with 'Could not resolve authentication method'"


def check_repo_hygiene(files: dict, tracked: list) -> list[str]:
    """Problems that should stop a deploy. Empty list = clean."""
    problems = []
    ignored = [line.strip() for line in files.get(".gitignore", "").splitlines()]
    if ".env" not in ignored:
        problems.append(".env is not in .gitignore, so `git add .` would commit your secrets")
    for line in files.get(".env.example", "").splitlines():
        name, _, value = line.partition("=")
        if any(word in name.upper() for word in ("KEY", "TOKEN", "SECRET")) and value.strip():
            problems.append(f".env.example gives {name.strip()} a value; it should be empty")
    for path in tracked:
        problems += [f"key-shaped string in tracked file {hit}"
                     for hit in scan_for_keys(files.get(path, ""), path)]
    return problems


def main() -> None:
    show.title("Lesson 8.6: Keep the key on the server")
    provider = current_provider()
    show.value("back end", provider)

    # ------------------------------------------------------------------ 1 --
    show.step("1. The leak: anything shipped to a browser is readable")
    # A "bundle" is the JavaScript a website sends to every visitor. The
    # visitor's browser must have the key in order to send it, so the visitor
    # has it too: View Source, the developer tools' Network tab, or a scanner
    # like the one below. Obfuscation (splitting, base64, minifying) only slows
    # a reader down - the browser reassembles the key and sends the whole of
    # it with every request, where the Network tab shows it. HTTPS hides it
    # from the network, not from the person using the browser. The same holds
    # for a mobile app package.
    bundle = (DATA / "06_frontend_bundle_template.txt").read_text(encoding="utf-8")
    bundle = bundle.replace("{KEY}", FAKE_KEY)
    hits = scan_for_keys(bundle, "app.bundle.js")
    for hit in hits:
        show.note(f"found: {hit}")
    show.value("key-shaped strings", len(hits))
    show.say("""
        That one line is all a visitor needs to call the model API as you, with
        your rate limits and your bill, from anywhere.
    """)
    # `dangerouslyAllowBrowser` is the TypeScript SDK's opt-in for exactly this.
    # With it, the SDK adds the header below. The Claude API refuses a
    # cross-origin request (one carrying an `Origin` header, which browsers add)
    # unless that header is present. Some settings block browser requests even
    # with the header: zero data retention, or a customer-managed encryption
    # key attached to a workspace. The API then answers 401
    # authentication_error although the key is valid. For the cases where
    # exposing a key this way is acceptable, see the TypeScript SDK guide
    # ("Runtime support"); for a product used by the public, it is the thing
    # not to do.
    show.data({"anthropic-dangerous-direct-browser-access": "true"},
              "Header a browser request needs (shown as what NOT to ship)")
    # One documented exception: App Attest lets an iOS or macOS app call
    # Claude from the device with NO key inside the app. A web page has no
    # equivalent, so web front ends go through a server.

    # ------------------------------------------------------------------ 2 --
    show.step("2. The fix: a small proxy that owns the credential and the rules")
    # Backend-for-frontend: the page talks only to YOUR server with YOUR
    # session token; the server holds the model credential and calls the API.
    #
    #   browser --(session token, {"message"})--> proxy --(credential, fresh request)--> model API
    #
    # Where the credential comes from depends on the back end:
    #   claude          the real environment: your key in ANTHROPIC_API_KEY
    #   offline/ollama  a local model needs no key at all, so we load the FAKE
    #                   key from a pretend environment. The proxy treats it
    #                   exactly like a real one, and step 4 checks it never leaked.
    if provider == "claude":
        credential = load_credential(dict(os.environ))
    else:
        credential = load_credential({"ANTHROPIC_API_KEY": FAKE_KEY})
    if credential:
        show.value("credential loaded from", credential["source"] + " (value never printed)")
    else:
        show.note("ANTHROPIC_API_KEY is not set; the SDK will use another credential "
                  "(for example your sign-in). The leak check in step 4 is skipped.")

    state = {"lock": threading.Lock(), "counter": 0, "hits": {}, "log": [],
             "upstream": {}, "errors": [], "bodies": []}
    # Port 0 = let the operating system pick a free port (so the number changes
    # every run and is not printed). 127.0.0.1 = reachable only from this
    # computer. A daemon thread is a background thread that never keeps the
    # program alive on its own; it serves requests while main() goes on.
    server = ThreadingHTTPServer(("127.0.0.1", 0), ProxyHandler)
    server.daemon_threads = True
    server.state = state
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    show.value("proxy listening on", "http://127.0.0.1:<free port>/chat")
    show.table([
        ["credential", "environment variable, read once at start-up"],
        ["system prompt", "fixed on the server"],
        ["model", "server setting (the lab's configured model)"],
        ["max_tokens", UPSTREAM_MAX_TOKENS],
        ["tools", "none exposed to callers"],
        ["question size", f"at most {MAX_MESSAGE_CHARS} characters"],
        ["per-user limit", f"{RATE_LIMIT_PER_MINUTE} requests per minute"],
        ["log", "user, status, tokens - no headers, no secrets"],
    ], headers=["the proxy owns", "how"])

    # ------------------------------------------------------------------ 3 --
    show.step("3. A simulated web page makes seven calls")
    calls = json.loads((DATA / "06_proxy_client_calls.json").read_text(encoding="utf-8"))["calls"]
    results = []
    try:
        for number, call in enumerate(calls, 1):
            body = dict(call["body"])
            if call.get("repeat"):
                body["message"] = body["message"] * call["repeat"]
            status, answer = call_proxy(port, call["session"], body)
            results.append((number, call, status, answer))
    finally:
        # Always stop the server, even if something above failed.
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    rows = []
    for number, call, status, answer in results:
        shown = answer.get("reply") or answer.get("error") or ""
        shown = shown if len(shown) <= 46 else shown[:43] + "..."
        verdict = "as expected" if status == call["expect"] else f"EXPECTED {call['expect']}"
        rows.append([number, call["label"], status, verdict, shown])
    show.table(rows, headers=["#", "call", "status", "check", "what the page received"])
    show.say("""
        401 = not signed in to our app. 400 = not a bounded question. 429 = the
        per-user limit. None of these refused calls reached the model, so none
        cost anything. Call 4 still counted towards alice's limit, because the
        limit is checked before the body is read; that is why her call 7 is the
        one refused. Bob has his own count.
    """)
    if state["errors"]:
        error = state["errors"][0]
        first = (str(error) or type(error).__name__).splitlines()[0]
        show.note(f"The proxy could not reach the model ({first}). The 401/400/429 "
                  "checks still ran. Fix the back end's setup, or compare with --offline.")
    if provider == "ollama":
        show.note("With a local model there is no key at all, yet every control above still "
                  "matters: the proxy also protects cost, the prompt and the tool surface.")
    show.note("The per-user limit counts requests, not tokens, and treats every user alike. "
              "Lesson 10.3 adds a running token count per tenant (one customer of a shared "
              "service) and fair shares between tenants.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. What went upstream, and what never left the server")
    # Call 3 tried to choose the model, the length, the system prompt and the
    # tools. Compare what it sent with the request the proxy actually built.
    smuggled = next((r for r in results if r[1]["label"] == "smuggled fields"), None)
    entry = state["upstream"].get(smuggled[3].get("request_id", "")) if smuggled else None
    if entry:
        show.data(smuggled[1]["body"], "What the page sent (call 3)")
        show.value("fields dropped", ", ".join(entry["client_fields_dropped"]))
        show.note("client headers seen: " + ", ".join(entry["client_headers_seen"]))
        show.value("headers forwarded", "none (the request below is built from scratch)")
        # claude_request() shows the exact arguments this request would give
        # the Claude SDK. Nothing is sent by printing it. On a local back end
        # the same messages, system prompt and length cap went to the local
        # model instead, translated by the lab into Ollama's request format and
        # with the local model's name in place of "model".
        show.data(claude_request(**entry["request"]),
                  "What the proxy built, in Claude's request shape")
        if provider != "claude":
            show.note("This run used another back end: the same messages, system prompt and "
                      "length cap went to it, with its own model name in place of \"model\".")
        show.value("answered this run by", entry.get("answered_by", "(no answer)"))
    else:
        show.note("Call 3 did not reach the model this time, so there is no upstream request to show.")

    # The credential check: the secret must appear in no response the page
    # received, no log line and no upstream request body. A key pasted into a
    # prompt is a leak too: the model can repeat a prompt back to a user, and
    # prompts often end up in logs and traces.
    if credential:
        places = state["bodies"] + [json.dumps(e) for e in state["log"]]
        places += [json.dumps(u["request"]) for u in state["upstream"].values()]
        leaks = [p for p in places if credential["value"] in p]
        show.value("places checked", len(places))
        show.value("credential found in", f"{len(leaks)} of them" + (" - LEAK!" if leaks else " - good"))
    show.table([[e["request_id"], e["user"], e["status"], e["input_tokens"], e["output_tokens"],
                 e["note"]] for e in state["log"]],
               headers=["request", "user", "status", "in tok", "out tok", "note"])

    # ------------------------------------------------------------------ 5 --
    show.step("5. Which credential will the code use, and where?")
    # Choose the credential by WHERE the code runs:
    #   your own computer        CLI sign-in (`ant auth login`): short-lived token
    #   CI / server with an      Workload Identity Federation: the platform's
    #   identity provider        identity token is exchanged for a short-lived
    #                            access token; no key to store, copy or rotate
    #   server with no identity  a Developer API key (ideally a service account
    #   provider                 key) held in the platform's secret store
    # Never copy a developer's sign-in file or token to CI or a server.
    # The trap in row 2: a leftover ANTHROPIC_API_KEY beats sign-in and
    # federation. The Python SDK only logs a one-time warning on its
    # `anthropic` logger, which many apps never display; `ant auth status`
    # shows which credential won. Unset the key everywhere when you move off keys.
    setup = json.loads((DATA / "06_secret_loading.json").read_text(encoding="utf-8"))
    for environment in setup["environments"]:
        print(f"  {environment['name']}")
        show.value("  variables set", ", ".join(environment["env"]) or "(none)")
        show.value("  signed in with ant", "yes" if environment["signed_in_profile"] else "no")
        show.value("  the SDK uses",
                   resolve_credential(environment["env"], environment["signed_in_profile"]))

    # ------------------------------------------------------------------ 6 --
    show.step("6. Before deploying: check the repository and refuse to start on a committed key")
    # A secret in a committed file stays in the repository's HISTORY even after
    # you delete the line; every clone already has it. So a committed (or
    # shipped) key is a leaked key: rotate it - create a new key, switch the
    # code to it, disable and delete the old one. Cleaning the file is still
    # needed, but it does not un-leak anything. Lesson 8.7 covers rotation.
    repo = setup["demo_repo"]
    files = {path: text.replace("{FAKE_KEY}", FAKE_KEY) for path, text in repo["files"].items()}
    problems = check_repo_hygiene(files, repo["tracked"])
    for problem in problems:
        show.note(problem)
    if problems:
        show.value("decision", "REFUSE TO START - rotate the key, then fix the files")
    fixed = dict(files, **repo["after_fix"])
    show.value("after the fix", "clean" if not check_repo_hygiene(fixed, repo["tracked"])
               else "still has problems")
    show.say("""
        The fixed settings file names the variable (api_key_env = "ANTHROPIC_API_KEY")
        instead of holding the value: a credential by reference. The secret store
        fills that variable when the process starts.
    """)
    # The same scanner on a real folder: the lab's pretend team repository.
    workspace = ROOT / "sample_workspace"
    scanned, found = 0, []
    for path in sorted(workspace.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".json", ".md", ".env", ".txt", ".toml", ""):
            scanned += 1
            found += scan_for_keys(path.read_text(encoding="utf-8", errors="replace"),
                                   str(path.relative_to(ROOT)))
    show.value("sample_workspace files", f"{scanned} scanned, {len(found)} key-shaped strings")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Keyless CI, shown but not run")
    # With Workload Identity Federation, CI holds no Claude secret at all. An
    # organisation admin first creates the federation rule in the Claude
    # Console; the pipeline then sets these variables and builds the client
    # with NO arguments. The SDK exchanges the identity token for a short-lived
    # access token and refreshes it before it expires. No local model has an
    # equivalent, and running it needs a real identity provider, so this step
    # only prints the configuration.
    show.data({
        "ANTHROPIC_FEDERATION_RULE_ID": "fdrl_...",
        "ANTHROPIC_ORGANIZATION_ID": "<your organisation id>",
        "ANTHROPIC_SERVICE_ACCOUNT_ID": "svac_...  (optional; if set, must be the rule's service account)",
        "ANTHROPIC_IDENTITY_TOKEN_FILE": "/path/to/the/identity/token",
    }, "CI environment for Workload Identity Federation")
    show.say("""
        Python, in the pipeline: client = anthropic.Anthropic()   # no key argument.
        If the rule is enabled for all workspaces or for more than one, also set
        ANTHROPIC_WORKSPACE_ID to the workspace the token should be for.
    """)
    # The expiry of an API key is chosen when the key is created and cannot be
    # changed later. The access token's lifetime is the smaller of the rule's
    # token_lifetime_seconds and twice the time the identity token has left
    # (but never under 60 seconds), so the rule's value is an upper limit.
    show.note("Why bother: a stolen API key works until someone disables or deletes it, or until "
              "its expiry date if it was created with one. A stolen access token from this "
              "exchange stops by itself: it lives at most the federation rule's "
              "token_lifetime_seconds (60 to 86,400, default 3,600).")
    show.note("Lesson 15.5 simulates the exchange, with the callers it must refuse, and compares "
              "what a thief can do with a stolen key and with a stolen token.")
    # Agents get the same rule: never put a Claude API key or access token in a
    # system prompt, an agent definition, a message or an agent's memory files.
    # Code the agent runs could use it to call the API directly, outside the
    # agent's tool settings, approvals and budget.

    show.takeaways([
        "The browser gets a session with your server, never a credential for the model API.",
        "A proxy is a policy point: it fixes the prompt, the model, the limits and the tool "
        "surface, builds a fresh upstream request, and logs without secrets.",
        "Load credentials by reference, and prefer short-lived tokens (sign-in on a laptop, "
        "federated identity in CI) to long-lived keys where the platform offers them.",
        "If a key was ever committed or shipped, treat it as leaked and rotate it.",
    ])

    # TRY THIS
    # --------
    # 1. Let the page choose: in handle_chat, after `upstream = ...`, add
    #    `upstream["system"] = body.get("system", SYSTEM_PROMPT)` and
    #    `upstream["max_tokens"] = body.get("max_tokens", UPSTREAM_MAX_TOKENS)`,
    #    then run --offline. Step 4 now shows the page's system prompt and its
    #    100000-token limit going upstream, paid for with your credential.
    # 2. Put the key into the prompt: add `+ FAKE_KEY` to the end of the
    #    SYSTEM_PROMPT definition and run --offline. The leak check in step 4
    #    fails.
    # 3. In data/06_secret_loading.json, add "ANTHROPIC_API_KEY": "x" to the CI
    #    environment and watch federation lose in step 5.
    # 4. Set RATE_LIMIT_PER_MINUTE = 2 and predict which calls now get 429.


if __name__ == "__main__":
    run_lesson(main)
