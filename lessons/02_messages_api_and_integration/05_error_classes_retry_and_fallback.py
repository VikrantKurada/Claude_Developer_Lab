"""
Lesson 2.5: Error classes, retries that help and fallbacks with a name

WHAT YOU WILL LEARN
-------------------
* How to read a failed API call: the HTTP status, `error.type` and the error
  code. Never the message text.
* The one question that sorts every failure: would sending the SAME request
  again, a little later, plausibly work?
* How a retry should wait (the server's `retry-after`, otherwise exponential
  backoff with jitter) and why there must be exactly ONE retry layer.
* Three look-alikes that need their own handling: a spend cap that arrives as a
  429, an error inside a stream whose status is 200, and a refusal, which is
  not an error at all.
* How to give every failure that cannot be recovered a fallback with a name,
  and why the request id belongs in every log line.
* How retry layers multiply (client, application, job queue) and where this
  lesson stops: what a production retry layer adds and which lesson builds it.

WHY IT MATTERS
--------------
A model API fails in a handful of distinct ways and each one needs a different
reaction. Code that treats them alike hurts in both directions. It gives up on
a two-second rate limit that waiting would have cured, or it hammers the API
with a request that can never succeed and turns one failed call into dozens.
For the product the difference is a customer who waits two seconds instead of
seeing an error, and an account problem that pages the right person today
instead of being discovered at the end of the month. What to retry, for how
long, and what the customer sees when retries run out are product decisions.
Make them before the incident, not during it.

HOW TO RUN
----------
    python run.py 2.5                    a local model answers step 1; step 7
                                         provokes three REAL local failures
    python run.py 2.5 --offline          scripted, same output every run
    python run.py 2.5 --provider claude  step 7 catches a real typed exception

Rate limits, overloads and spend caps cannot be produced on demand, so steps 2
to 6 and step 8 run on a small SIMULATOR: scripted responses with the documented
shape (data/05_faults.json) and a pretend clock, so nothing really sleeps.

WORDS USED
----------
    status       the three-digit HTTP code of a response: 200 ok, 4xx your side,
                 5xx the server's side
    error.type   a short name inside the error body, e.g. "rate_limit_error"
    error code   an optional, more exact name for one cause inside a type
    retriable    the same request may work later; terminal: it never will
    backoff      waiting longer after each failed attempt
    jitter       a random part in each wait, so many clients do not retry together
    fallback     what the product does instead when the call cannot succeed
    request id   the API's own name for one request ("req_..."), for support
    redelivery   a job queue running a failed job again from the start. Like a
                 retry, it comes on top of the first run: 2 redeliveries = 3 runs
    circuit breaker  a switch in the client that stops sending for a while when
                 too many calls fail
"""

# --- Standard opening of every lesson ---------------------------------------
import json
import random
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (chat, claude_client, claude_model, claude_request,  # noqa: E402
                 current_provider, get_settings, run_lesson, show)

# SOURCES for the product facts behind step 8 and the pointers to later lessons
# (read 2026-12-14):
#   https://platform.claude.com/docs/en/api/errors        SDK default: 2 retries, 3 attempts in all
#   https://platform.claude.com/docs/en/api/rate-limits   token bucket, refilled continuously; headers

FAULTS_FILE = Path(__file__).resolve().parent / "data" / "05_faults.json"

# The retry numbers of the official SDK, reused by the simulator below.
MAX_RETRIES = 2     # 2 retries = 3 attempts in all. The SDK default.
BASE_DELAY = 0.5    # seconds: the first backoff wait is at most this long ...
MAX_DELAY = 8.0     # ... it doubles after each failure, and never exceeds this.


# --------------------------------------------------------------------------- #
# The pretend API: one failing response, a request counter and a fake clock
# --------------------------------------------------------------------------- #
# A "transport" is the part of a client that carries a request to the API and
# brings the response back. Here it is a plain dict that pretends to be the
# API, so every failure can be replayed on demand and every request counted.

def new_transport(scenario: dict, ok: dict) -> dict:
    """A pretend API for one scenario from the data file. It returns the
    scenario's failing response until `lasts` simulated seconds have passed
    (None = for ever), then the normal reply `ok`."""
    return {"fault": scenario["response"], "lasts": scenario["lasts_seconds"], "ok": ok,
            "sent": 0,                     # how many requests reached the API
            "clock": 0.0,                  # simulated seconds; only wait() moves it
            "log": [],                     # a readable timeline
            "jitter": random.Random(5)}    # seeded: the "random" waits repeat on every run


def send(transport: dict) -> dict:
    """One request to the pretend API. Every call is counted."""
    transport["sent"] += 1
    failing = transport["lasts"] is None or transport["clock"] < transport["lasts"]
    return transport["fault"] if failing else transport["ok"]


def wait(transport: dict, seconds: float) -> None:
    """Stand-in for time.sleep(): moves the fake clock, returns at once."""
    transport["clock"] += seconds


# --------------------------------------------------------------------------- #
# Reading a failure, then classifying it
# --------------------------------------------------------------------------- #

def read_failure(response: dict) -> dict:
    """Pull out the only fields code is allowed to branch on.

    An error response from the Claude API looks like this:

        HTTP 429                                     <- the STATUS
        retry-after: 2                               <- header: seconds to wait before resending
        anthropic-ratelimit-requests-remaining: 0    <- header: what is left of your limit
        request-id: req_...                          <- header: quote it to support
        {"type": "error",
         "error": {"type": "rate_limit_error",       <- error.type
                   "message": "...",                 <- for PEOPLE; the wording can change
                   "details": {"error_code": "..."}},   <- error code; only some errors have one
         "request_id": "req_..."}

    The message is deliberately NOT copied into the result. Code that searches
    it for a word breaks the day the wording changes, and step 4 shows it can
    also match the wrong error.

    The `anthropic-ratelimit-*` headers come in four families (requests, tokens,
    input-tokens, output-tokens), each with -limit, -remaining and -reset. They
    let a busy client slow down BEFORE it is refused. This lesson only reads the
    two headers that decide a retry: `retry-after` and `x-should-retry`. Lesson
    10.2 paces calls from the `anthropic-ratelimit-*` headers, and shows why a
    429 can arrive below the per-minute figure: the limit is a token bucket (an
    allowance that refills continuously, not once a minute), and a short burst
    can empty it."""
    body = response.get("body") or {}
    # An error INSIDE a stream arrives as an "error" event after the HTTP 200 was
    # already sent. The event carries the same {"type", "message"} object.
    in_stream = "stream_error" in response
    error = response["stream_error"]["error"] if in_stream else (body.get("error") or {})
    headers = response.get("headers") or {}
    return {
        "status": response.get("status"),             # None when no response arrived at all
        "type": error.get("type"),
        "code": (error.get("details") or {}).get("error_code"),
        "headers": headers,
        "in_stream": in_stream,
        "client_error": response.get("client_error"),  # "timeout" or "connection": our side gave up
        "stop_reason": body.get("stop_reason"),         # only successful (200) replies have one
        "request_id": body.get("request_id") or headers.get("request-id"),
    }


# What to do about statuses that resending cannot cure. The request, the
# credential or the account has to change first.
TERMINAL = {
    400: "fix the request",              # also: a prompt longer than the context window
    401: "fix the credential",
    403: "fix the permission",
    404: "fix the model id or path",
    413: "send a smaller body",          # too many BYTES in the request (see step 2). On the
                                         # Claude API the edge network returns it before the
                                         # request reaches the API servers, so a real 413 may
                                         # lack parts of the usual body: branch on the status.
    422: "fix the request",
}
# The error.type values that name a passing fault. classify() needs them for an
# error inside a stream, where the status (200) cannot tell you anything.
RETRIABLE_TYPES =("rate_limit_error", "overloaded_error", "api_error", "timeout_error")


def classify(failure: dict) -> tuple[str, str]:
    """Decide what to do with one response. Returns (decision, short reason).

    The question behind every branch: WOULD THE IDENTICAL REQUEST PLAUSIBLY
    SUCCEED IF WE WAITED AND SENT IT AGAIN?

        RETRY      yes: the fault is temporary and not caused by the request
        FAIL_FAST  no: the request or the configuration is wrong; a developer must fix it
        ALERT      no: the ACCOUNT is blocked; every request fails until a person acts
        FALLBACK   no, and there is nothing for you to fix: this call will not give
                   an answer, so the product uses its planned alternative
        OK         there is nothing to handle

    The ORDER of the checks is part of the logic: the most specific signal
    (an error code) is tested before the general one (a status)."""
    status, kind, code = failure["status"], failure["type"], failure["code"]

    if failure["client_error"]:
        # No response at all: the connection failed or OUR timeout ran out. The
        # request may never have arrived, so resending is reasonable.
        return "RETRY", "no response; resend, bounded"

    if code == "enforced_spend_limit_reached":
        # The monthly spend cap. It arrives as a 429 with type rate_limit_error,
        # exactly like a rate limit, but it has no retry-after and keeps failing
        # until access resumes (next month, or a higher limit). Waiting two
        # seconds changes nothing, so it must be caught BEFORE the 429 branch.
        # (A spend limit you set yourself arrives as a 400 instead. Other 429
        # codes exist too, such as ramp_limit_exceeded for a sharp jump in usage;
        # that one does clear by waiting, so it falls through to the 429 rule.)
        # Not every error has a code, and new codes get added. A missing or
        # unknown code simply falls through to the type and status rules below.
        return "ALERT", "monthly cap; page the owner"

    if failure["in_stream"]:
        # The HTTP status was 200 before the trouble started, so the status says
        # nothing. Only error.type (or a code) tells you what happened. The
        # Python SDK raises such an event as the general APIStatusError, even
        # when its type is rate_limit_error, and never retries it (step 5).
        if kind in RETRIABLE_TYPES:
            return "RETRY", "by type: the status is 200"
        return "FAIL_FAST", "by type: not a passing fault"

    if status == 200:
        if failure["stop_reason"] == "refusal":
            # The model or a safety classifier declined (both arrive as
            # stop_reason "refusal"). This is a successful response, no
            # exception is raised, and it is not a passing fault. It needs a
            # planned alternative (another model, a person), not a resend.
            return "FALLBACK", "a decline, not an error"
        return "OK", "use the reply"

    # `x-should-retry` is the server's own verdict. When present it wins over
    # the status rules below: a 500 that says "false" must not be resent.
    hint = failure["headers"].get("x-should-retry")
    if hint == "false":
        return "FALLBACK", "server says do not resend"
    if hint == "true":
        return "RETRY", "server says resend"

    if status == 429:
        # Rate limit: YOUR organization sent too much, too fast. Slow down.
        return "RETRY", "your usage; wait, then resend"
    if status == 529 or kind == "overloaded_error":
        # Overloaded: high traffic across ALL users. Nothing to fix on your side.
        # The type is checked as well because a 503 can carry it too.
        return "RETRY", "busy for everyone; back off"
    if status == 504 or kind == "timeout_error":
        # Timeout: resending may work, but a request that is simply long will
        # time out again. The lasting fix is to stream, shorten or batch it.
        # The type is checked as well: the API can send timeout_error with
        # another status, such as a 500.
        return "RETRY", "resend; stream long requests"
    if status in (408, 409) or (status or 0) >= 500:
        return "RETRY", "passing fault; resend, bounded"
    if status == 402:
        return "ALERT", "billing; page the owner"
    # Everything else, including any status this code has never seen. When
    # unsure, treat a failure as terminal: a wrong "retry" costs requests for ever.
    return "FAIL_FAST", TERMINAL.get(status, "not retriable; treat as terminal")


def label(failure: dict) -> str:
    """One short phrase describing a response, for the printed timelines."""
    if failure["client_error"]:
        return f"no response ({failure['client_error']})"
    if failure["in_stream"]:
        return f"200, then error event {failure['type']}"
    if failure["stop_reason"]:
        return f"200 stop_reason={failure['stop_reason']}"
    return f"{failure['status']} {failure['type'] or '(no error.type)'}"


# --------------------------------------------------------------------------- #
# The one retry layer
# --------------------------------------------------------------------------- #

def send_with_retries(transport: dict, max_retries: int = MAX_RETRIES) -> tuple[dict, str]:
    """Send, classify, and resend only what is retriable. Returns
    (what the last response was, outcome); the outcome is a decision from
    classify() or "GAVE_UP" when a retriable fault outlived the attempts.

    The rules are the ones the official SDK documents for itself: up to 2
    retries; obey `x-should-retry`; otherwise retry connection errors, timeouts
    and statuses 408, 409, 429 and 500+; wait as long as `retry-after` says,
    otherwise back off from 0.5 to 8 seconds. With the SDK you get all of this
    without writing it. You write it only when you call the HTTP API directly.

    Two differences. First, the SDK never retries an error that arrives INSIDE a
    stream; handling it is left to your code. This function does retry it,
    standing in for the handler you would write yourself (lesson 2.3 covers what
    to do with the text that had already arrived). Second, the SDK decides by
    status alone, so it retries the spend-cap 429 like any other 429 (the
    documentation says those retries fail until access resumes). This function
    reads the error code first and stops after one request.

    What it does NOT have: a circuit breaker that stops every caller at once
    while the API is overloaded, a retry budget (a cap on retries for the whole
    client, not per call), or a total deadline that retries and fallbacks share.
    Lesson 10.1 builds the first two, lesson 14.4 the deadline. Step 8 lists them."""
    for attempt in range(max_retries + 1):
        failure = read_failure(send(transport))
        decision, reason = classify(failure)
        transport["log"].append(f"t={transport['clock']:4.1f}s  request {transport['sent']}: "
                                f"{label(failure)} -> {decision} ({reason})")
        if decision != "RETRY":
            return failure, decision          # resending cannot help: stop at once
        if attempt == max_retries:
            return failure, "GAVE_UP"         # retriable, but the attempts are used up

        retry_after = failure["headers"].get("retry-after")
        if retry_after is not None:
            # The server knows when capacity returns. Its number beats any formula;
            # the documentation warns that earlier retries might fail.
            seconds, why = float(retry_after), "the server's retry-after"
        else:
            # EXPONENTIAL BACKOFF: the ceiling doubles each time (0.5, 1, 2 ... 8),
            # so a short fault costs little and a long one is not hammered.
            # JITTER: wait a RANDOM time up to that ceiling. Without it, a thousand
            # clients that failed together would all return together and cause the
            # next overload. (This is "full jitter". The SDK is milder: version
            # 2.20.0, the one this lab was checked with, waits 75-100% of the ceiling.)
            ceiling = min(MAX_DELAY, BASE_DELAY * 2 ** attempt)
            seconds, why = transport["jitter"].uniform(0, ceiling), f"backoff: random up to {ceiling:g}s"
        transport["log"].append(f"           wait {seconds:.1f}s ({why})")
        wait(transport, seconds)
    raise AssertionError("unreachable: the loop always returns")


def tally(transport: dict, result: str) -> str:
    """The cost of one call, for the tables: requests sent, simulated wait, result."""
    return f"{transport['sent']} sent, {transport['clock']:.1f}s, {result}"


# --------------------------------------------------------------------------- #
# The repair bench: integrations with one planted defect each
# --------------------------------------------------------------------------- #

def broken_retry_at_once(transport: dict) -> str:
    """DEFECT: any failure is retried immediately, without looking at it."""
    for _ in range(40):                      # cut off at 40 so the lesson ends
        if send(transport).get("status") == 200:
            return "OK"
    return "no answer"


def broken_loop_around_client(transport: dict) -> str:
    """DEFECT: a hand-written 5-attempt loop AROUND a client that already makes
    3 attempts. The two layers multiply: 5 x 3 = 15 requests for one call."""
    outcome = "GAVE_UP"
    for _ in range(5):
        _, outcome = send_with_retries(transport)
        if outcome == "OK":
            break
        wait(transport, 1.0)
    return outcome


def broken_match_message(transport: dict) -> str:
    """DEFECT: decides by searching the message text. The spend-cap message also
    contains the word "limit", so the cap is treated as a rate limit."""
    for _ in range(30):                      # the real code said `while True`
        response = send(transport)
        if response["status"] == 200:
            return "OK"
        if "limit" not in response["body"]["error"]["message"].lower():
            return "stopped"
        wait(transport, 1.0)
    return "still looping"


def broken_queue_redelivery(transport: dict, redeliveries: int = 2) -> str:
    """DEFECT one level up: a job queue runs a failed job again, the job is
    broken_loop_around_client() above, and that loop calls a 3-attempt client.
    The first run plus 2 redeliveries is 3 runs, so three layers that each look
    sensible on their own send 3 x 5 x 3 = 45 requests for one call."""
    outcome = broken_loop_around_client(transport)      # the first run of the job
    for _ in range(redeliveries):
        if outcome == "OK":
            break
        wait(transport, 5.0)                 # the queue's own short pause before it redelivers
        outcome = broken_loop_around_client(transport)
    return outcome


def broken_status_only(failure: dict) -> str:
    """DEFECT: looks only at the status, which is 200 for an error in a stream."""
    if failure["status"] == 429 or failure["status"] >= 500:
        return "RETRY"
    return "FAIL_FAST"


# --------------------------------------------------------------------------- #
# Exception classes of the Python SDK: who is whose parent
# --------------------------------------------------------------------------- #

# child class -> parent class. An `except Parent` clause also catches every
# child, and Python uses the FIRST clause that matches, top to bottom.
SDK_PARENT = {
    "EnforcedSpendLimitReachedError": "RateLimitError",   # 429 + the spend-cap code
    "RateLimitError": "APIStatusError",                   # 429
    "OverloadedError": "InternalServerError",             # 529
    "GatewayTimeoutError": "InternalServerError",         # 504
    "InternalServerError": "APIStatusError",              # every 5xx
    "BadRequestError": "APIStatusError",                  # 400
    "APITimeoutError": "APIConnectionError",              # our own timeout ran out
    "APIStatusError": "APIError",                         # any error response
    "APIConnectionError": "APIError",                     # no response arrived
}


def caught_by(raised: str, clauses: list[str]) -> str:
    """Which `except` clause, in order, would catch an error of class `raised`?"""
    for clause in clauses:
        name = raised
        while name is not None:              # walk up: the class, its parent, ...
            if name == clause:
                return clause
            name = SDK_PARENT.get(name)
    return "(not caught)"


# --------------------------------------------------------------------------- #
# The fallback ladder
# --------------------------------------------------------------------------- #

RUNGS = {
    "queue_for_later": "Keep the request and answer later; tell the customer when. Work that "
                       "is not urgent can go through the Message Batches API (lesson 2.3).",
    "cached_answer": "Serve the last good answer to the same question, labelled as possibly "
                     "out of date, and page the account owner.",
    "human_handoff": "Pass the conversation to a person, with the request id attached.",
    "clear_error": "Say plainly that it failed and show a reference; log status, type and "
                   "request id for the developers.",
}


def fallback_for(outcome: str, failure: dict) -> str:
    """Pick the rung for a call that did not end in a usable answer."""
    if outcome == "GAVE_UP":
        return "queue_for_later"      # a passing fault that outlasted the retries
    if outcome == "ALERT":
        return "cached_answer"        # the account is blocked; nothing new can be generated
    if outcome == "FALLBACK" and failure["stop_reason"] == "refusal":
        return "human_handoff"        # the model declined; a person decides what happens next
    return "clear_error"              # a bug, a bad configuration, or "do not resend"


# --------------------------------------------------------------------------- #
# Real failures (step 7)
# --------------------------------------------------------------------------- #

def probe_local(url: str, body: dict, timeout: float) -> dict:
    """POST to a local model server and return the result in the same shape the
    simulator uses, so the SAME classify() can judge a real failure.

    Note the order of the `except` clauses: HTTPError is a kind of URLError,
    which is a kind of OSError. The specific class must come first here too."""
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return {"status": response.status}
    except urllib.error.HTTPError as error:       # the server answered with an error status
        return {"status": error.code}
    except (TimeoutError, socket.timeout):        # we stopped waiting for the answer
        return {"status": None, "client_error": "timeout"}
    except (urllib.error.URLError, OSError) as error:      # nothing answered at that address
        timed_out = isinstance(getattr(error, "reason", None), TimeoutError)
        return {"status": None, "client_error": "timeout" if timed_out else "connection"}


def real_local_failures(model: str) -> list[list]:
    """Provoke three real failures on the local Ollama server. Each one is cheap."""
    host = get_settings().ollama_host
    # Port 0 asks the system for any free port. The socket closes when the `with`
    # block ends, so by the time we connect nothing listens on that port.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
    # One small request in Ollama's own format. The prompt asks for a long answer
    # so that it cannot finish within 0.05 seconds; `num_predict` (Ollama's
    # max_tokens) caps it at 48 tokens, so even the request we stop waiting for
    # costs the local server little.
    ask = {"messages": [{"role": "user", "content": "Write 300 words about bicycle chains."}],
           "stream": False, "options": {"num_predict": 48}}
    # (what we provoke, where we send it, the body, how many seconds we wait).
    # dict(ask, model=...) is a copy of `ask` with the model name added.
    probes = [
        ("nothing listens there", f"http://127.0.0.1:{closed_port}/api/chat", dict(ask, model=model), 5.0),
        ("a model that is not installed", host + "/api/chat", dict(ask, model="lab-no-such-model"), 30.0),
        ("we wait only 0.05 seconds", host + "/api/chat", dict(ask, model=model), 0.05),
    ]
    rows = []
    for what, url, body, timeout in probes:
        failure = read_failure(probe_local(url, body, timeout))
        decision, reason = classify(failure)
        rows.append([what, label(failure), decision, reason])
    return rows


def real_claude_failure(question: str) -> None:
    """On the claude back end: read the request id of a good call, then catch one
    deliberately invalid request with the SDK's typed exceptions."""
    try:
        import anthropic                      # the official SDK; only this branch needs it
    except ImportError:
        show.note("The anthropic package is not installed (pip install anthropic); skipping the live part.")
        return
    # The retry policy belongs to the client. `anthropic.Anthropic(max_retries=5,
    # timeout=60.0)` sets it for every call (the defaults are 2 retries and a
    # 10-minute timeout). `with_options()` returns a copy of the client with a
    # different policy for these calls only. max_retries=0 turns the SDK's own
    # retries off, so the error below reaches us after exactly one request.
    client = claude_client().with_options(max_retries=0, timeout=60.0)
    request = {"model": claude_model(), "max_tokens": 64,
               "messages": [{"role": "user", "content": question}]}
    caught, plan = None, "no error: the request was accepted"
    try:
        # `with_raw_response` gives access to the HTTP headers; `.parse()` then
        # returns the usual message object. Every response has a request id,
        # successes included: log it always, not only when something fails.
        raw = client.messages.with_raw_response.create(**request)
        show.value("request-id header", raw.headers.get("request-id"))
        show.value("message._request_id", raw.parse()._request_id)
        # retry-after is a wait-before-retrying hint for refused requests, so
        # expect None here (and not every 429 carries one either).
        show.value("retry-after header", raw.headers.get("retry-after"))

        # The planted mistake: a tool_result that answers a tool call the model
        # never made (no tool_use block has this id). The documented rule is that
        # each tool_result must immediately follow its own tool_use (lesson 2.2).
        # The request itself is wrong, so expect a 400 invalid_request_error.
        show.note("Now one request with a planted mistake: a tool_result that answers a tool "
                  "call the model never made.")
        orphan = {"type": "tool_result", "tool_use_id": "toolu_lab_never_issued", "content": "In stock."}
        client.messages.create(**dict(request, messages=[{"role": "user", "content": [orphan]}]))
    # Most specific class first. Each clause is one decision from classify().
    # With a normal client these clauses run only AFTER the SDK's own retries.
    # This client has them switched off, so here any error arrives after one try.
    except anthropic.EnforcedSpendLimitReachedError as error:    # 429 + spend-cap code
        caught, plan = error, "ALERT: the spend cap; page the owner, serve the cached answer"
    except anthropic.RateLimitError as error:                    # every other 429
        caught, plan = error, "GAVE_UP: still rate limited (normally after the SDK's retries); queue it"
    except anthropic.OverloadedError as error:                   # 529
        caught, plan = error, "GAVE_UP: still overloaded (normally after the SDK's retries); queue it"
    except anthropic.GatewayTimeoutError as error:               # 504
        caught, plan = error, "GAVE_UP: timed out; stream it, shorten it or batch it"
    except anthropic.InternalServerError as error:               # any other 5xx
        caught, plan = error, "GAVE_UP or do-not-resend: show a clear error with the request id"
    except anthropic.BadRequestError as error:                   # 400
        caught, plan = error, "FAIL_FAST: fix the request; resending it would fail the same way"
    except anthropic.APITimeoutError as error:                   # our timeout ran out
        caught, plan = error, "GAVE_UP: no answer in time; stream it or queue it"
    except anthropic.APIConnectionError as error:                # nothing came back
        caught, plan = error, "GAVE_UP: the API could not be reached; queue it"
    except anthropic.APIStatusError as error:                    # 401, 403, 404, 413 ...
        # 402 (billing) has no class of its own and also lands here: a real
        # handler compares error.status_code and pages the owner for it.
        caught, plan = error, "FAIL_FAST: credential, permission, model id or size; fix the setup"
    if caught is not None:
        show.value("exception class", type(caught).__name__)
        # These attributes exist on every error RESPONSE (an APIStatusError).
        for name in ("status_code", "type", "error_code", "request_id"):
            show.value(f"error.{name}", getattr(caught, name, "(no response, so not set)"))
    show.value("handled as", plan)


def main() -> None:
    show.title("Lesson 2.5: Error classes, retries that help and fallbacks with a name")
    data = json.loads(FAULTS_FILE.read_text(encoding="utf-8"))
    ok, scenarios = data["ok"], data["scenarios"]
    by_name = {scenario["name"]: scenario for scenario in scenarios}

    # ------------------------------------------------------------------ 1 --
    show.step("1. A healthy call: the thing we are protecting")
    # The pretend product is the service desk of a bicycle workshop. One normal
    # call first. A success has a `stop_reason` and content; a failure has
    # neither, it has a status and an error body. They are different channels,
    # and you need a handler for each. The answer is kept: step 6 uses it as
    # the "last good answer" a fallback can serve.
    question = "Do I need to book ahead for a puncture repair? Answer in one sentence."
    reply = chat(
        [{"role": "user", "content": question}],
        system="You answer for the service desk of a bicycle workshop. Be brief.",
        max_tokens=300,
        offline="No booking is needed: puncture repairs are done while you wait.",
    )
    show.reply(reply)
    if reply.stop_reason == "refusal":
        # Not an exception and not a failed call: step 2 files it under FALLBACK.
        show.note("The model declined this request (stop_reason is refusal). No exception was raised.")
    last_good_answer = " ".join(reply.text.split()) or "(the model returned no text this time)"

    # ------------------------------------------------------------------ 2 --
    show.step("2. Twelve failures, sorted by one question")
    # Each row is one scripted response from data/05_faults.json, read with
    # read_failure() and judged by classify(). Read the comments in classify():
    # they are the heart of this lesson. The four families to tell apart:
    #   rate limit       YOUR usage was too fast    -> slow down, then resend
    #   overloaded       the API is busy for all    -> wait, then resend
    #   invalid request  the request is wrong       -> fix the code, never resend
    #   timeout          no answer in time          -> resend once or twice, then
    #                                                  stream, shorten or defer it
    # One more distinction: 413 means too many BYTES in the request (128 MB on
    # the Messages API). Too many TOKENS for the context window is a 400.
    rows = []
    for scenario in scenarios:
        failure = read_failure(scenario["response"])
        decision, reason = classify(failure)
        kind = failure["type"] or (f"(stop: {failure['stop_reason']})" if failure["stop_reason"] else "-")
        rows.append([scenario["name"], failure["status"] or "none", kind, decision, reason])
    show.table(rows, ["fault", "status", "error.type", "decision", "why"])
    show.note("Simulated responses with the documented shape; none of this was measured.")
    show.note("'rate limit' and 'spend cap' share status AND type. Only the error code reliably "
              "separates 'wait two seconds' from 'wait until next month'.")
    show.note("Status 200 appears twice and neither row is fine: an error event that arrived "
              "inside a stream, and a refusal, which is no error at all.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. One retry layer: server hints first, then backoff with jitter")
    # Three timelines from send_with_retries(). `t` is simulated time.
    #   rate limit    the server said retry-after: 2, so the wait is exactly 2s
    #   overloaded    this scripted 529 carries no retry-after, so the wait is
    #                 random, under a doubling ceiling
    #   500 no-retry  x-should-retry: false, so there is no second request
    for name in ("rate limit", "overloaded", "500 no-retry"):
        transport = new_transport(by_name[name], ok)
        _, outcome = send_with_retries(transport)
        print(f"  {name}: {tally(transport, outcome)}")
        for line in transport["log"]:
            print("    " + line)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Repair bench: the same faults against broken and repaired code")
    # Each broken function above has ONE planted defect. It runs against the
    # pretend API, then the repaired version (send_with_retries) runs against a
    # fresh copy of the same fault. Count the requests.
    # "long overload" is the overload from the data file, lasting a minute.
    long_overload = dict(by_name["overloaded"], name="long overload", lasts_seconds=60.0)
    by_name["long overload"] = long_overload
    rows = []
    for defect, name, broken in (("retry at once", "rate limit", broken_retry_at_once),
                                 ("retry at once", "bad request", broken_retry_at_once),
                                 ("loop around client", "long overload", broken_loop_around_client),
                                 ("match on message", "spend cap", broken_match_message)):
        before, after = new_transport(by_name[name], ok), new_transport(by_name[name], ok)
        broken_result = broken(before)
        _, repaired_result = send_with_retries(after)
        rows.append([defect, name, tally(before, broken_result), tally(after, repaired_result)])
    stream_failure = read_failure(by_name["error in stream"]["response"])
    rows.append(["status-only check", "error in stream",
                 broken_status_only(stream_failure) + " (wrong)", classify(stream_failure)[0] + " (by type)"])
    show.table(rows, ["defect", "fault", "broken code", "repaired code"])
    show.say("""
        Row 1: forty requests in zero seconds, all rejected; waiting the two seconds
        the server asked for needs only two requests. Row 2: a 400 fails the same way every time,
        so one request is enough to know. Row 3: fifteen requests instead of three;
        with the SDK, change the count with max_retries, never with a loop around
        it. Row 4: the loop would never end (it is cut off here after 30 requests),
        because the spend cap does not clear by waiting. Row 5: the status-only
        check files a passing overload as a bug in the request.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Catch order: the specific class before its parent")
    # With the SDK you rarely compare numbers: most statuses have their own
    # exception class (402 does not: catch APIStatusError and check
    # status_code), and a few classes are children of others (SDK_PARENT above). If a
    # parent is listed first, the child's own clause can never run. The same
    # rule you saw in classify(): spend cap before rate limit.
    parent_first = ["RateLimitError", "InternalServerError", "EnforcedSpendLimitReachedError",
                    "OverloadedError", "GatewayTimeoutError", "APIStatusError"]
    specific_first = ["EnforcedSpendLimitReachedError", "RateLimitError", "OverloadedError",
                      "GatewayTimeoutError", "InternalServerError", "APIStatusError"]
    rows = []
    for raised in ("EnforcedSpendLimitReachedError", "OverloadedError", "GatewayTimeoutError",
                   "APIStatusError"):
        rows.append([raised, caught_by(raised, parent_first), caught_by(raised, specific_first)])
    show.table(rows, ["error raised", "parent-first chain runs", "specific-first chain runs"])
    # The last row is how an error event inside a stream arrives: as the general
    # class, whatever its type. No status-specific clause sees it, so the
    # general clause must look at `error.type` itself (classify() does).
    show.note("In the parent-first chain the spend cap is handled as a rate limit and the clauses "
              "for 'overloaded' and 'timeout' can never run.")
    show.note("Last row: an error event inside a stream is raised as plain APIStatusError, even "
              "for a rate limit. That clause has to branch on error.type.")
    try:
        import anthropic          # only to CHECK the parent table above; nothing is sent
    except ImportError:
        show.note("The anthropic package is not installed for this Python, so the parent table "
                  "was not checked here. Run with the claude back end's Python to check it.")
    else:
        wrong = []
        for child, parent in SDK_PARENT.items():
            child_class, parent_class = getattr(anthropic, child, None), getattr(anthropic, parent, None)
            if child_class is None or parent_class is None or not issubclass(child_class, parent_class):
                wrong.append(child)
        show.value(f"checked with anthropic {anthropic.__version__}",
                   "every parent link in SDK_PARENT is real" if not wrong else f"differs: {wrong}")

    # ------------------------------------------------------------------ 6 --
    show.step("6. When the call cannot succeed: a fallback with a name")
    # Every fault goes through the one retry layer. Whatever does not end OK
    # lands on a rung of the ladder (RUNGS above), chosen by fallback_for().
    # The point is that the choice exists BEFORE the incident: nobody decides
    # at 3 a.m. what the customer should see.
    # (One failure is not a model-call failure at all: a TOOL that fails inside
    # an agent loop. Its fallback is to tell the model, in a tool_result with
    # is_error true, so the loop continues. Lesson 2.2 shows that.)
    rows = []
    for scenario in scenarios + [long_overload]:
        transport = new_transport(scenario, ok)
        failure, outcome = send_with_retries(transport)
        rung = "-" if outcome == "OK" else fallback_for(outcome, failure)
        rows.append([scenario["name"], transport["sent"], f"{transport['clock']:.1f}s", outcome, rung])
    show.table(rows, ["fault", "requests", "waited", "outcome", "fallback"])
    for rung, meaning in RUNGS.items():
        show.note(f"{rung}: {meaning}")
    # Two rungs written out, for the 500 the server told us not to resend. The
    # request id goes into the log line AND into what the customer sees: it is
    # the one value support can use to find this request on the API's side.
    failure = read_failure(by_name["500 no-retry"]["response"])
    print(f"\n  log line   status={failure['status']} type={failure['type']} code={failure['code']} "
          f"request_id={failure['request_id']}")
    print(f"  customer   Sorry, we could not answer just now. Reference: {failure['request_id']}")
    # And the cached_answer rung, serving the reply kept in step 1.
    show.note(f"cached_answer, as the customer sees it: {last_good_answer} "
              "[saved earlier; may be out of date]")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Real failures on this back end, and what only Claude has")
    # Server-side model fallback is the planned alternative for a refusal: the
    # API re-runs a declined request on another model inside the same call.
    # It triggers on policy declines ONLY. A rate limit, an overload or a server
    # error is returned as it is, so it replaces none of the retry logic above.
    # It is a beta feature (hence `betas`), is rejected inside a batch, and is
    # not offered on every cloud platform: check the current documentation.
    # (Failing over to another platform or region needs that check for EVERY
    # feature a request uses; lesson 10.1 runs it before it fails over.)
    # "default" lets the API pick the model; a list of {"model": ...} names your own.
    # It does not rescue every refusal: some refusal categories have no fallback
    # model, and some models have no server-side fallback at all, so a declined
    # request can still come back as a refusal and needs your own fallback rung.
    # The lab's claude back end adds these two fields to every chat() call for
    # the models it lists as accepting them, unless LAB_CLAUDE_REFUSAL_FALLBACK=off
    # (see lab/providers/claude.py).
    shape = claude_request([{"role": "user", "content": question}], max_tokens=120,
                           extra={"claude": {"fallbacks": "default",
                                             "betas": ["server-side-fallback-2026-07-01"]}})
    show.data(shape, "client.beta.messages.create(**this)")
    show.note("This covers the 'refusal' row only. Waiting for it to rescue a rate limit or an "
              "overload is a defect: those come back unchanged and need the retry layer.")

    provider = current_provider()
    if provider == "claude":
        real_claude_failure(question)
    elif provider == "ollama":
        # A local Ollama server has no spend caps or Anthropic headers and does
        # not rate-limit you (its nearest relative is a 503 when its request
        # queue is full). Its error body is {"error": "some text"}, with no
        # error.type. The status and the kind of client error are still there,
        # and they are enough for the same classify().
        show.table(real_local_failures(reply.model), ["real failure", "what came back", "decision", "why"])
        show.note("These three rows are real; every earlier table was simulated.")
    else:
        show.note("Offline: nothing real to fail. Run without --offline to provoke three real "
                  "local failures, or with --provider claude to catch a typed SDK exception.")
    if provider != "claude":
        show.data({"exception class": "BadRequestError", "error.status_code": 400,
                   "error.type": "invalid_request_error", "error.error_code": None,
                   "error.request_id": "req_011CSHoEeqs5C35K2UUqR7Fy",
                   "handled as": "FAIL_FAST: fix the request; resending it would fail the same way"},
                  "RECORDED EXAMPLE (illustrative, not a measurement) of what the claude back end "
                  "prints\n  after sending a tool_result that answers a tool call the model never made")

    # ------------------------------------------------------------------ 8 --
    show.step("8. Layers that multiply, and what a production retry layer adds")
    # Step 4 showed two retry layers multiplying. Real systems often have a
    # third: the job queue that ran the code redelivers a job that failed. Each
    # layer looks reasonable on its own. Together they multiply: the worst case
    # is the PRODUCT of the attempts of every layer.
    # Count ATTEMPTS, not retries: 2 retries are 3 attempts, 2 redeliveries 3 runs.
    # The 3 of the SDK is its default; the 5 and the 3 below it are made up here.
    layers = [(f"SDK client (max_retries={MAX_RETRIES})", MAX_RETRIES + 1),
              ("application loop around it", 5),
              ("job queue (2 redeliveries)", 3)]
    rows, product = [], 1
    for layer, attempts in layers:
        product *= attempts
        rows.append([layer, attempts, product])
    show.table(rows, ["layer", "attempts at this layer", "requests per call, worst case"])
    # Now the same three layers against the long overload from step 4 (it lasts
    # 60 simulated seconds), and the repair: only the client resends at short
    # intervals; when it gives up, the job takes the queue_for_later rung once.
    before = new_transport(long_overload, ok)
    stacked = broken_queue_redelivery(before)
    after = new_transport(long_overload, ok)
    failure, outcome = send_with_retries(after)
    show.note("Now one call with the three layers, and one with a single layer, during the "
              "one-minute overload of step 4 (simulated):")
    show.table([["three layers", tally(before, stacked), "-"],
                ["one layer", tally(after, outcome), fallback_for(outcome, failure)]],
               ["design", "simulated cost of one call", "then"])
    show.note("Every one of those extra requests arrives while the API is already overloaded. "
              "Retry in one layer; the others pass the outcome on or schedule the job much later.")
    # This lesson's retry layer handles one call of one client. A product in
    # operation needs more around it. Each part below has its own lesson.
    show.note("What this retry layer leaves out, and the lesson that builds it:")
    show.table([["many clients retrying together; a circuit breaker", "10.1"],
                ["own reactions to 'prompt too long' and a max_tokens stop", "10.1"],
                ["a feature check before failing over to another platform", "10.1"],
                ["a 429 below the per-minute figure; pacing from headers", "10.2"],
                ["shedding low-priority work first under overload", "10.3"],
                ["which outcomes count against availability", "11.4"],
                ["one deadline shared by retries and fallbacks", "14.4"]],
               ["not in this retry layer", "lesson"])

    show.takeaways([
        "Classify first, by status, error.type or error code, never by message text. Then ask: "
        "would the identical request plausibly succeed later?",
        "Rate limit means slow down; overloaded means wait; invalid request means fix the code; "
        "timeout means stream, shorten or defer.",
        "Retries belong in ONE layer, with a cap, backoff, jitter and respect for retry-after "
        "and x-should-retry. The SDK is that layer: tune max_retries, do not wrap it in a loop, "
        "and do not let a job queue redeliver at once on top of that (all three layers: "
        "3 x 5 x 3 = 45 requests).",
        "Same status, different meaning: a spend-cap 429 needs a person, an error inside a "
        "stream has status 200, and a refusal is a 200 with nothing wrong on the wire.",
        "A fallback is a design decision with a name, made before the incident, and every "
        "failure is logged with its request id.",
    ])

    # TRY THIS
    # --------
    # 1. In data/05_faults.json set "lasts_seconds" of "overloaded" to 30 and run
    #    with --offline: the outcome becomes GAVE_UP and lands on queue_for_later.
    # 2. In classify(), move the spend-cap check below the `status == 429` check.
    #    Step 6 now spends three requests on the cap and queues it instead of
    #    paging anyone. Order is logic.
    # 3. Set MAX_RETRIES = 0 at the top. Which rows of step 6 change, and which
    #    never depended on retries at all?
    # 4. Change the seed in new_transport() (random.Random(5)) and watch the
    #    backoff waits in step 3 change while the retry-after wait stays at 2.0s.
    # 5. In step 8, call broken_queue_redelivery(before, redeliveries=0). The
    #    three-layer row drops to 15 requests: still five times the one layer.


if __name__ == "__main__":
    run_lesson(main)
