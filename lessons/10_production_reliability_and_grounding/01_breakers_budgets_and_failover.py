"""
Lesson 10.1: Breakers, budgets and failover - a different reaction for each kind of failure

WHAT YOU WILL LEARN
-------------------
* How retries multiply: three layers that each try three times send 27 calls
  for one doomed request, and a fleet that does this keeps a service down
  after the original fault has gone.
* The three tools that stop it and what each is for: backoff with jitter
  (spread the retries), a retry budget (cap them for the whole client) and a
  circuit breaker (stop calling, fail fast, probe for recovery).
* That "failure" is not one thing. A rate limit, a spend limit, an overload,
  a server error, a refusal, a full context window, a max_tokens stop and an
  error inside a stream each need their own reaction, and only some of them
  say anything about the health of the service.
* How to fail over to another model, region or platform only after a parity
  check, and how to write the degradation ladder that takes over when no
  failover target is allowed.

WHY IT MATTERS
--------------
The fault itself is rarely what takes a product down for an hour. The
reaction is. Every layer retries, the load triples and triples again, and the
service cannot get back up while its own callers keep knocking. The opposite
mistake costs as much: code that reads a refusal, a cut-off reply or a spend
limit as "the API is failing" resends requests that can never succeed, pages
nobody and shows customers half an answer. Each kind of failure has one
reaction that helps. Choosing it in code before the incident is the
difference between thirty seconds of plainer answers and a Saturday morning
with the service desk dark.

HOW TO RUN
----------
    python run.py 10.1                    steps 1-6 are simulators and tables; step 7 asks your local model twice
    python run.py 10.1 --offline          scripted replies, the same output every run
    python run.py 10.1 --provider claude  step 7 makes two small Claude calls

Lesson 2.5 built a first retry loop for one client. This lesson is about many
clients at once, and about what to do when retrying is the wrong answer.

WORDS USED
----------
upstream             the service your code calls. Here it can answer only so many calls a second.
retry amplification  one failed call becoming many because several layers resend it.
backoff              waiting longer after each failed attempt.
jitter               a random part in each wait, so callers do not come back together.
retry budget         a cap on retries for a whole client, as a share of its first attempts.
circuit breaker      a switch in the client. Closed: calls pass. Open: calls are refused
                     locally, at once. Half-open: a few probe calls test the service.
probe                one of the few calls a half-open breaker lets through.
blackout / brownout  the service answers nothing / answers only part of its load.
failover             sending the request to another model, region or platform.
parity check         comparing a request with what a failover target supports, before sending.
degradation ladder   the planned, ordered list of lesser answers for one kind of request.
"""

import json
import math
import random
import re
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import chat, claude_request, pricing, run_lesson, show  # noqa: E402

# SOURCES (the product facts in this lesson were read from these pages)
# ---------------------------------------------------------------------
# https://platform.claude.com/docs/en/api/errors            statuses, error.type, SDK retries, x-should-retry
# https://platform.claude.com/docs/en/api/handle-errors     typed exceptions, an error inside a stream
# https://platform.claude.com/docs/en/api/messages/create   the list of error.details.error_code values
# https://platform.claude.com/docs/en/api/rate-limits       retry-after, spend cap and limits, ramp limits, headers
# https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons   every stop_reason value
# https://platform.claude.com/docs/en/build-with-claude/context-windows         a prompt that is too long (400)
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback   categories, `fallbacks`, pitfalls
# https://platform.claude.com/docs/en/build-with-claude/fallback-credit         the permitted fallback targets per model
# https://platform.claude.com/docs/en/build-with-claude/streaming               error events, resuming a broken stream
# https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python            max_retries, timeout, platform clients
# https://platform.claude.com/docs/en/build-with-claude/fast-mode               where `speed` is accepted
# https://platform.claude.com/docs/en/manage-claude/data-residency              inference_geo
# https://platform.claude.com/docs/en/build-with-claude/claude-platform-on-aws  model ids, separate capacity pool
# https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock   `anthropic.` ids, missing features
# https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/google-managed   same two topics
# https://platform.claude.com/docs/en/build-with-claude/claude-in-microsoft-foundry   deployment names, headers
# https://platform.claude.com/docs/en/api/models/list       the `capabilities` object of a model
# plus the `supportedPlatforms` list at the top of each feature page named in data/01_failover_targets.json

DATA = Path(__file__).resolve().parent / "data"


TRACE = [json.loads(line) for line in
         (DATA / "01_fault_trace.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
FAILOVER = json.loads((DATA / "01_failover_targets.json").read_text(encoding="utf-8"))
LADDER = json.loads((DATA / "01_degradation_ladder.json").read_text(encoding="utf-8"))

# --------------------------------------------------------------------------- #
# The fleet simulator (steps 1 to 3)
# --------------------------------------------------------------------------- #
# Time is a counter of simulated seconds; nothing sleeps. Every second ARRIVALS
# customers ask the service desk a question, and the desk's back end makes one
# call to an UPSTREAM service for each. The upstream stands for any dependency
# with a ceiling: your share of a model API, your own gateway, the booking
# database. It answers at most CAPACITY calls a second and turns the rest away.
ARRIVALS = 40          # new questions per second
CAPACITY = 60          # calls per second the healthy upstream can answer
RUN = 150              # simulated seconds in one run
START, END = 30, 60    # the fault lasts from second 30 up to second 60
TIMEOUT = 10           # seconds a call hangs in a blackout before the client gives up
# AN ASSUMPTION OF THIS SIMULATOR, NOT A MEASUREMENT: turning a call away is
# not free. Each rejected call uses up this share of one answer in the next
# second (the upstream still has to accept the connection, read the request
# and say no). This feedback is what lets a pile of retries hold a service
# down. TRY THIS 1 switches it off.
REJECT_COST = 0.05
INCIDENTS = {
    "blackout": {"capacity": 0, "hangs": True},     # unreachable: every call hangs until TIMEOUT
    "brownout": {"capacity": 20, "hangs": False},   # a third of normal; the rest is refused at once
}
# attempts = tries per question in all. backoff = wait longer each time, with
# jitter. budget = retries allowed per first attempt. breaker = failure rate
# that opens the circuit breaker.
POLICIES = {
    "naive: 3 layers x 3 tries": {"attempts": 27},
    "one layer, backoff + jitter": {"attempts": 3, "backoff": True},
    "+ retry budget 10%": {"attempts": 3, "backoff": True, "budget": 0.10},
    "+ breaker at 50%": {"attempts": 3, "backoff": True, "budget": 0.10, "breaker": 0.5},
    "+ breaker at 80%": {"attempts": 3, "backoff": True, "budget": 0.10, "breaker": 0.8},
}


def doomed_calls(layers: int, attempts: int = 3) -> int:
    """Calls that reach the upstream when `layers` nested retry loops each make
    `attempts` tries of a request that cannot succeed. Counted by running the
    loops, not by a formula."""
    if layers == 0:
        return 1                                  # the call itself, which fails
    return sum(doomed_calls(layers - 1, attempts) for _ in range(attempts))


class Breaker:
    """A circuit breaker with a failure-RATE window.

    CLOSED     calls pass. Each result is kept for `window` seconds. When at
               least `min_calls` results are in the window and the failed share
               reaches `threshold`, the breaker opens. (A rate, not "5 failures
               in a row": at 40 calls a second five failures are normal noise,
               and min_calls stops two bad calls at 3 a.m. from opening it.)
    OPEN       no call is sent. The caller gets "no" at once and goes to its
               fallback. This is the whole point: fail in 0 seconds, not after
               a timeout, and give the upstream room to recover.
    HALF-OPEN  after `open_for` seconds, `probes` calls are let through as a
               test. All pass: closed again. One fails: open again.

    This breaker lives in ONE process. A fleet of processes has one each unless
    they share its state, so each of them must see `min_calls` on its own."""

    def __init__(self, threshold, window=10, min_calls=20, open_for=5, probes=5):
        self.threshold, self.window, self.min_calls = threshold, window, min_calls
        self.open_for, self.probes = open_for, probes
        self.state, self.results, self.log = "closed", deque(), []
        self.opened_at = self.probes_left = self.probes_passed = 0

    def _to(self, state, now, why):
        self.log.append((now, self.state, state, why))
        self.state = state
        if state == "open":
            self.opened_at = now

    def allow(self, now) -> str:
        """'yes', 'probe' or 'no' for one call that wants to go out now."""
        if self.state == "open" and now - self.opened_at >= self.open_for:
            self._to("half-open", now, f"{self.open_for}s have passed: let {self.probes} probes through")
            self.probes_left, self.probes_passed = self.probes, 0
        if self.state == "closed":
            return "yes"
        if self.state == "half-open" and self.probes_left:
            self.probes_left -= 1
            return "probe"
        return "no"

    def record(self, now, ok, probe=False):
        """Tell the breaker how one call ended."""
        if self.state == "half-open" and probe:
            if not ok:
                self._to("open", now, "a probe failed")
            else:
                self.probes_passed += 1
                if self.probes_passed == self.probes:
                    self.results.clear()             # start the window afresh
                    self._to("closed", now, "every probe passed")
            return
        if self.state != "closed":
            # A late result of a call sent BEFORE the breaker opened. Counting it
            # as a probe is a bug: old timeouts would lock a healthy service out.
            return
        self.results.append((now, ok))
        while self.results[0][0] <= now - self.window:
            self.results.popleft()
        failed = sum(1 for _, good in self.results if not good)
        if len(self.results) >= self.min_calls and failed / len(self.results) >= self.threshold:
            self._to("open", now, f"{failed} of {len(self.results)} calls failed in the last {self.window}s")


def simulate(policy: dict, incident: str, seed: int = 11) -> dict:
    """One run of the whole fleet against one incident. Simulated, seeded."""
    rng = random.Random(seed)
    fault = INCIDENTS[incident]
    breaker = Breaker(policy["breaker"]) if policy.get("breaker") else None
    budget = 0.0                    # retry tokens in the bucket (see step 2)
    due, returning = {}, {}         # second -> questions to resend / hung calls that time out then
    out = {"sent": 0, "sent_in_incident": 0, "answered": 0, "gave_up": 0, "peak": 0, "hung_seconds": 0,
           "breaker_open": 0}
    waits, answers_per_second, penalty, hung = [], [], 0.0, 0

    def give_up(question, now):     # the customer gets the fallback, or an error
        out["gave_up"] += 1
        waits.append(now - question["at"])

    def failed(question, now):
        if breaker:
            breaker.record(now, False, question["probe"])
        if question["tries"] >= policy["attempts"]:
            return give_up(question, now)
        # BACKOFF: the ceiling doubles after each failure (1, 2, 4, 8 seconds).
        # JITTER: wait a RANDOM time up to the ceiling ("full jitter").
        # The naive fleet has neither: it resends in the next second.
        ceiling = min(8, 2 ** (question["tries"] - 1)) if policy.get("backoff") else 1
        due.setdefault(now + 1 + int(rng.random() * ceiling), []).append(question)

    for now in range(RUN):
        back = returning.pop(now, [])               # hung calls whose timeout fires now
        hung -= len(back)
        for question in back:
            failed(question, now)
        calls = [{"at": now, "tries": 0, "probe": False} for _ in range(ARRIVALS)] + due.pop(now, [])
        going = []
        for question in calls:
            gate = breaker.allow(now) if breaker else "yes"
            if gate == "no":
                give_up(question, now)              # failed fast: 0 seconds, 0 calls
                continue
            if policy.get("budget") is not None:
                # RETRY BUDGET as a token bucket: every first attempt pays in
                # `budget` tokens, every retry takes one out. No token, no retry.
                if question["tries"] == 0:
                    budget = min(budget + policy["budget"], 20.0)
                elif budget >= 1:
                    budget -= 1
                else:
                    give_up(question, now)
                    continue
            question["probe"] = gate == "probe"
            going.append(question)
        in_incident = START <= now < END
        capacity = max(0, int((fault["capacity"] if in_incident else CAPACITY) - penalty))
        rng.shuffle(going)                          # the upstream cannot tell a retry from a first call
        out["sent"] += len(going)
        out["sent_in_incident"] += len(going) if in_incident else 0
        out["peak"] = max(out["peak"], len(going))
        for position, question in enumerate(going):
            question["tries"] += 1
            if position < capacity:
                if breaker:
                    breaker.record(now, True, question["probe"])
                out["answered"] += 1
                waits.append(now - question["at"])
            elif in_incident and fault["hangs"]:
                returning.setdefault(now + TIMEOUT, []).append(question)
                hung += 1
            else:
                failed(question, now)
        out["hung_seconds"] += hung                 # calls stuck waiting: each holds a worker
        # Counted when the second is over, so it agrees with the timeline of step 3.
        out["breaker_open"] += bool(breaker and breaker.state != "closed")
        penalty = REJECT_COST * max(0, len(going) - capacity)
        answers_per_second.append(min(capacity, len(going)))
    # "Back to normal": the first second after which at least 95% of each
    # second's arrivals are answered, for the rest of the run. None = never.
    bad = [t for t, n in enumerate(answers_per_second) if t >= END and n < 0.95 * ARRIVALS]
    recovered = 0 if not bad else None if bad[-1] >= RUN - 5 else bad[-1] + 1 - END
    out.update(questions=RUN * ARRIVALS, slow=sum(1 for w in waits if w >= TIMEOUT),
               recovered=recovered, breaker=breaker,
               answered_late=out["answered"] - START * ARRIVALS,
               load=out["sent_in_incident"] / (ARRIVALS * (END - START)))
    return out


def retry_wave(jitter: bool, clients: int = 400, capacity: int = CAPACITY, seed: int = 3):
    """`clients` callers fail in the SAME second (a one-second blip) and then
    retry with ceilings 2, 4, 8, 8 ... seconds. Returns (largest RETRY wave in
    one second, seconds until the last caller is served, calls sent)."""
    rng = random.Random(seed)
    due, peak, sent, now = {0: [0] * clients}, 0, 0, 0
    while due:
        now = min(due)
        wave = due.pop(now)
        peak, sent = max(peak, len(wave) if now else 0), sent + len(wave)
        for tries in wave[capacity:]:               # the first `capacity` are served
            ceiling = min(8, 2 ** (tries + 1))
            wait = 1 + int(rng.random() * ceiling) if jitter else ceiling
            due.setdefault(now + wait, []).append(tries + 1)
    return peak, now, sent


# --------------------------------------------------------------------------- #
# The router: one reaction per kind of failure (step 5)
# --------------------------------------------------------------------------- #
# Reactions that send one more request. The others end the call.
RESENDS = {"WAIT_RETRY_AFTER", "WAIT_THEN_RAMP", "BACKOFF_RETRY", "FALLBACK_MODEL",
           "SHRINK_CONTEXT", "RAISE_MAX_TOKENS", "RESUME_STREAM", "RESEND_WHOLE"}


def route(response: dict, context: dict | None = None) -> dict:
    """Choose the reaction to ONE response. Returns the signal that was read,
    the reaction, whether the result counts as a failure for the circuit
    breaker, and why.

    It reads the status, error.type, the error code, two headers, the
    stop_reason and the state of the stream. Never the message text.
    The ORDER is part of the logic: the stream and the stop_reason first
    (their status is 200, so a status check would call them fine), then the
    exact error code, then the server's own hint, then the status."""
    context = context or {}
    body, headers = response.get("body") or {}, response.get("headers") or {}
    error = body.get("error") or {}
    status, kind = response.get("status"), error.get("type")
    code = (error.get("details") or {}).get("error_code")

    def react(signal, reaction, breaker, why):
        return {"signal": signal, "reaction": reaction, "breaker": breaker, "why": why}

    if response.get("client_error"):
        # Nothing came back: the request may never have arrived.
        return react("no response", "BACKOFF_RETRY", True, "resend, bounded and within the retry budget")

    stream = response.get("stream")
    if stream and not stream.get("message_stop"):
        # The stream ended without its final message_stop event: either an
        # `error` event arrived after the HTTP 200, or the connection dropped.
        # The SDK does not retry this. What can be saved depends on the block
        # that was open: text can be continued, a half-written tool call or
        # thinking block cannot.
        cause = (stream.get("error") or {}).get("type") or "connection lost"
        if (stream.get("received") or [{}])[-1].get("type") == "text":
            return react(f"200, then {cause}", "RESUME_STREAM", True,
                         "keep the text; a new request asks the model to continue from it")
        return react(f"200, then {cause}", "RESEND_WHOLE", True,
                     "discard the partial block and send the request again")

    if status == 200:
        stop = body.get("stop_reason")
        last = (body.get("content") or [{}])[-1].get("type")
        if stop == "refusal":
            # A decline is a normal 200 response. The same model would usually
            # decline again, so the resend goes to ANOTHER model. One category
            # is different: reasoning_extraction is caused by the prompt asking
            # for the model's raw reasoning, and has no fallback model.
            category = (body.get("stop_details") or {}).get("category")
            if category == "reasoning_extraction":
                return react("200 refusal (reasoning_extraction)", "CHANGE_PROMPT", False,
                             "the prompt asks for raw reasoning: reword it, no model fallback")
            return react(f"200 refusal ({category})", "FALLBACK_MODEL", False,
                         "another model usually answers; count refusals as their own metric")
        if stop == "max_tokens":
            # Our own limit cut the reply. A cut-off tool call has invalid
            # input and must be regenerated with a higher limit; cut-off text
            # can also be continued.
            return react(f"200 max_tokens (in {last})", "RAISE_MAX_TOKENS", False,
                         "our limit, not a fault: resend with a higher max_tokens")
        if stop == "model_context_window_exceeded":
            return react("200 context window full", "SHRINK_CONTEXT", False,
                         "the reply is cut off: compact or trim the history, then resend")
        return react(f"200 {stop}", "USE_REPLY", False, "nothing to handle")

    if code and code.endswith("spend_limit_reached"):
        # enforced_spend_limit_reached is the monthly cap of the usage tier:
        # same status and type as a rate limit, no retry-after, and it lasts
        # until next month or a higher limit. The documented codes for a
        # contract's and a linked organization's limit end the same way.
        # Must be tested BEFORE the 429 rule.
        return react(f"{status} + code spend limit", "STOP_AND_PAGE", False,
                     "every call fails until a person acts: stop sending, go to the ladder")
    if code == "ramp_limit_exceeded":
        return react("429 + code ramp limit", "WAIT_THEN_RAMP", False,
                     f"wait {headers.get('retry-after', '?')}s, then raise traffic one step a minute")
    if headers.get("x-should-retry") == "false":
        return react(f"{status} + x-should-retry false", "DEGRADE_NO_RESEND", True,
                     "the server says a resend will not help: go to the ladder")
    if status == 429:
        if "retry-after" in headers:
            return react(f"429 + retry-after {headers['retry-after']}", "WAIT_RETRY_AFTER", False,
                         "our own usage: wait exactly that long, then pace (lesson 10.2)")
        return react("429, no retry-after", "BACKOFF_RETRY", False, "bounded: waiting may not clear it")
    if status == 409:
        # conflict_error: the request clashes with the state of a resource. The
        # SDK resends it, but it says nothing about the health of the service,
        # so it must not count for the breaker.
        return react(f"409 {kind}", "BACKOFF_RETRY", False,
                     "a conflict on a resource, not service health: resolve it, then resend")
    if (status == 529 or kind in ("overloaded_error", "timeout_error") or status == 408
            or (status or 0) >= 500 or headers.get("x-should-retry") == "true"):
        return react(f"{status} {kind}", "BACKOFF_RETRY", True, "passing fault: resend within the retry budget")
    if status == 400:
        if context.get("prompt_tokens", 0) > context.get("context_window", math.inf):
            # The API has no code for "prompt too long": our own token ledger
            # (lessons 1.1 and 3.1) is what tells this 400 from a bug.
            return react("400, our ledger: prompt > window", "SHRINK_CONTEXT", False,
                         "resending the same prompt fails for ever: compact or trim first")
        if context.get("shape_worked_before"):
            # A spend limit YOU set arrives as a plain 400 with no code. A 400
            # on a request shape that worked a minute ago is therefore an alert.
            return react("400 on a shape that worked", "STOP_AND_PAGE", False,
                         "suspect a spend limit you set, or a changed setting: page the owner")
        return react("400 invalid_request_error", "FIX_REQUEST", False, "a bug in the request: never resend")
    if status in (401, 402, 403):
        return react(f"{status} {kind}", "STOP_AND_PAGE", False, "key, billing or permission: a person acts")
    # Anything unknown is treated as terminal: a wrong "retry" costs requests for ever.
    return react(f"{status} {kind}", "FIX_REQUEST", False, "unknown: do not resend")


def naive_reaction(response: dict) -> str:
    """A common first version: use any HTTP 200, resend anything else (3 requests, 1 s apart)."""
    return "USE_REPLY" if response.get("status") == 200 else "RETRY_AT_ONCE"


def score(row: dict, reaction: str) -> tuple[int, bool]:
    """(requests sent, was the customer served correctly) for one trace row.
    `clears_in` says after how many seconds the SAME request would succeed
    (null: never); `cured_by` lists the reactions that do cure the fault."""
    if reaction == "RETRY_AT_ONCE":                 # requests at seconds 0, 1 and 2
        clears = row["clears_in"]
        return (1 + math.ceil(clears), True) if clears is not None and clears <= 2 else (3, False)
    return (2 if reaction in RESENDS else 1), reaction in row["cured_by"]


# --------------------------------------------------------------------------- #
# Failover with a parity check (step 6) and the degradation ladder (step 7)
# --------------------------------------------------------------------------- #

def parity_check(request: dict, target: dict) -> dict:
    """Would this target serve this request AS WRITTEN? Compares the request's
    model, features and fields with data/01_failover_targets.json.

        ok        only the client and the endpoint change
        rewrite   it works after the listed changes, which the router can make
        BLOCKED   something the request depends on is missing: not a target"""
    platform = FAILOVER["platforms"][target["platform"]]
    model = target["model_map"].get(request["model"], request["model"])
    blocked, rewrites = [], []
    if model in platform["models_missing"]:
        blocked.append(f"{model} is not offered there")
    if platform["model_id"] != "{id}":
        rewrites.append("model id becomes " + platform["model_id"].format(id=model))
    for name in request["features"]:
        feature = FAILOVER["features"][name]
        # Some pages list platforms per model: `on_by_model` then replaces `on`.
        if target["platform"] not in feature.get("on_by_model", {}).get(model, feature["on"]):
            if "rewrite" in feature:
                rewrites.append(feature["rewrite"])
            else:
                blocked.append(f"{name} is not available there")
    for name in request["fields"]:
        rule = FAILOVER["model_rules"][name]
        if model in rule["rejected_by"]:
            rewrites.append(rule["rewrite"])
    # PARITY OF QUALITY. A target that accepts the request may still answer it
    # worse. Only a model that passed THIS request's eval (lessons 1.5 and 7.4)
    # is a failover target for it.
    result = request["eval_score"].get(model)
    if result is None or result < request["min_score"]:
        blocked.append(f"{model} is not qualified for this request "
                       f"(eval {result if result is not None else 'never run'}, needs {request['min_score']})")
    verdict = "BLOCKED" if blocked else "rewrite" if rewrites else "ok"
    return {"model": model, "verdict": verdict, "blocked": blocked, "rewrites": rewrites}


def choose_rung(kind: dict, world: dict) -> str:
    """The first rung of this request class's ladder that is usable right now."""
    tools_ok = world["tools"] or not kind["needs_tools"]
    usable = {
        "primary": world["primary_model"] and tools_ok,
        "smaller_model": world["smaller_model"] and tools_ok,
        "reduced_feature": world["primary_model"] or world["smaller_model"],
        # A cached answer is usable only while it is younger than this class allows.
        "cached_answer": world["cache_age_min"].get(kind["name"], math.inf) <= kind["max_cache_age_min"],
        "queue": world["queue_free"] > 0,
        "human": world["staff_on_shift"],
    }
    return next((rung for rung in kind["ladder"] if usable[rung]), "honest_error")


def as_response(reply) -> dict:
    """A lab Reply in the shape route() reads, so a REAL reply takes the same path."""
    return {"status": 200, "body": {"stop_reason": reply.stop_reason, "content": reply.content,
                                    "stop_details": reply.stop_details}}


WAITED = f"waited {TIMEOUT}s+"


def describe(result: dict) -> dict:
    """One simulator run as printable cells."""
    back = result["recovered"]
    return {"calls sent": result["sent"], "peak calls/s": result["peak"],
            "calls per question*": f"{result['load']:.2f}",
            "answered": f"{result['answered']} of {result['questions']}",
            WAITED: result["slow"], "hung call-seconds": result["hung_seconds"],
            "back to normal": "never" if back is None else f"after {back}s",
            "breaker moves": len(result["breaker"].log) if result["breaker"] else "-"}


def fleet_table(runs: list, keys: list) -> None:
    show.table([[incident, name] + [describe(result)[key] for key in keys] for incident, name, result in runs],
               ["incident", "policy"] + keys)


def main() -> None:
    show.title("Lesson 10.1: Breakers, budgets and failover")
    runs = {(incident, name): simulate(policy, incident)
            for incident in INCIDENTS for name, policy in POLICIES.items()}

    def pick(*names):
        return [(incident, name, runs[incident, name]) for incident in INCIDENTS for name in names]

    # ------------------------------------------------------------------ 1 --
    show.step("1. Saturday, 10:00: one fault, three retry layers, a desk that stays dark")
    # The service desk of Spoke & Sprocket has three places that retry: the
    # SDK inside the back end (3 attempts by default), a "just in case" loop
    # the team wrote around it, and the web page's own resend. Each layer sees
    # the layers below as one call. For a request that cannot succeed the
    # attempts therefore MULTIPLY.
    show.table([[layers, what, doomed_calls(layers)] for layers, what in
                [(1, "the SDK alone"), (2, "+ a loop around the SDK"), (3, "+ the web page resends")]],
               ["retry layers", "what retries", "calls for one doomed request"])
    # Now the whole fleet. 40 questions arrive every second, the upstream can
    # answer 60, and for 30 seconds it is in trouble. Two kinds of trouble:
    # a BLACKOUT (nothing answers, calls hang for 10 s) and a BROWNOUT (a third
    # of the capacity is left, the rest is refused at once).
    naive = "naive: 3 layers x 3 tries"
    fleet_table(pick(naive), ["calls sent", "peak calls/s", "answered", "back to normal"])
    show.note(f"Simulated. 'Back to normal' counts from the moment the 30-second fault ended. An assumption "
              f"made up for this lesson: each call the upstream (the service being called) turns away costs "
              f"it {REJECT_COST:g} of an answer in the next second. With 0 the naive fleet recovers (TRY THIS 1).")
    worst = max(runs[incident, naive]["peak"] for incident in INCIDENTS)
    late = (RUN - START) * ARRIVALS
    # The sentences follow the result, so they stay true when you change a constant.
    stuck = [incident for incident in INCIDENTS if runs[incident, naive]["recovered"] is None]
    outcome = ("The desk did not come back in either run." if len(stuck) == len(INCIDENTS) else
               f"The desk did not come back in the {stuck[0]}." if stuck else
               "With these settings the desk came back in both runs.")
    spiral = ("each rejected call costs the upstream a little, so it never gets its head above water. "
              "The trigger is gone and the outage feeds itself." if stuck else
              "a rejected call costs the upstream too little here to hold it down once the fault is over.")
    show.say(f"""
        The fault ended after 30 seconds. {outcome} At the peak {worst} calls
        a second hit a service built for {CAPACITY}: about {worst // ARRIVALS}
        times the real demand of {ARRIVALS} questions a second. Nearly all of
        those calls are retries, and {spiral} From the
        start of the fault to the end of the run {late} questions arrived. In
        the brownout, where the service was never fully down,
        {'only ' if stuck else ''}{runs['brownout', naive]['answered_late']} of them were answered.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Retries cannot create capacity: jitter, backoff and a retry budget")
    # JITTER first, on its own. 400 callers failed in the same second and all
    # come back at second 0, with waits that double: 2, 4, 8, 8 ... Without
    # jitter they stay in step and return as one wave after another. With a
    # random wait up to the ceiling they spread out, and the upstream works
    # near its capacity every second and not in bursts.
    waves = [("fixed waits (2, 4, 8 ...)", retry_wave(False)), ("random waits (up to 2, 4, 8 ...)", retry_wave(True))]
    show.table([[name, peak, f"{done}s", sent] for name, (peak, done, sent) in waves],
               ["400 callers failed together", "largest retry wave", "last one served after", "calls sent"])
    # Now the fleet again, with ONE retry layer (3 attempts; the other two
    # layers no longer resend), backoff and jitter. Then the same with a RETRY
    # BUDGET: retries may be at most 10% of first attempts, counted for the
    # whole client, not per request. 40 first attempts x 0.10 = 4 retries a
    # second: about 1.10 calls per question however bad the failure rate gets.
    fleet_table(pick("one layer, backoff + jitter", "+ retry budget 10%"),
                ["calls sent", "peak calls/s", "calls per question*", "answered", "back to normal"])
    show.note("* calls sent during the 30 fault seconds / questions that arrived in them.")
    plain, capped = runs["brownout", "one layer, backoff + jitter"], runs["brownout", "+ retry budget 10%"]
    dark, dim = runs["blackout", "one layer, backoff + jitter"], runs["blackout", "+ retry budget 10%"]
    gain, loss = capped["answered"] - plain["answered"], dark["answered"] - dim["answered"]
    effect = (f"{gain} more customers were answered because fewer rejections were wasting its capacity"
              if gain > 0 else
              f"{-gain} fewer customers were answered: in this run the retries it stopped would have found room")
    show.say(f"""
        One layer with backoff already ends the self-feeding outage: both
        incidents are over when the fault is over. The budget then caps the
        load. In the brownout the upstream could answer 20 calls a second and
        no retry policy changes that number: retries only decide WHO gets an
        answer and how much extra load the sick service carries. Without the
        budget it carried {plain['load']:.2f} calls per question, with it
        {capped['load']:.2f}, and {effect}. In the
        blackout the budget COSTS {loss} answers: retries that outlived the
        fault would have got through. What it buys there is the peak, down
        from {dark['peak']} to {dim['peak']} calls a second. That is the trade.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. A circuit breaker: closed, open, half-open")
    # In the blackout the budget still lets every NEW question make its first
    # call, and each of those calls hangs for 10 seconds before the customer
    # gets the fallback. A breaker notices that calls are failing and stops
    # sending: the fallback comes at once. Its timeline in the blackout:
    for now, before, after, why in runs["blackout", "+ breaker at 50%"]["breaker"].log:
        print(f"    second {now:3}: {before:9} -> {after:9} {why}")
    show.say(f"""
        The fault began at second {START}; the breaker opened at second
        {runs['blackout', '+ breaker at 50%']['breaker'].log[0][0]}. It cannot be faster than the
        {TIMEOUT}-second timeout, because a hung call tells it nothing until it
        fails. A breaker is only as quick as your timeout is short.
    """)
    fleet_table(pick("+ retry budget 10%", "+ breaker at 50%", "+ breaker at 80%"),
                ["answered", WAITED, "hung call-seconds", "breaker moves"])
    flap, calm = runs["brownout", "+ breaker at 50%"], runs["brownout", "+ breaker at 80%"]
    shut = runs["blackout", "+ breaker at 50%"]
    fewer_slow = f"{shut['slow'] / max(1, dim['slow']):.0%}"
    fewer_hung = f"{shut['hung_seconds'] / max(1, dim['hung_seconds']):.0%}"
    show.say(f"""
        Blackout: the breaker cut the customers who waited {TIMEOUT} seconds or
        more to {fewer_slow} of what the budget alone left, and the call-seconds
        spent hanging (each one holds a worker and a connection) to
        {fewer_hung}. Its price is {dim['answered'] - shut['answered']} answers:
        a question refused locally never makes the late retry that would have
        got through after second {END}.
        Brownout: the threshold decides. A third of the capacity means a little
        over half the calls fail, so the 50% breaker opens, its probes pass, it
        closes, and it opens again: {len(flap['breaker'].log)} moves, and
        {calm['answered'] - flap['answered']} fewer answers than the 80% breaker, which
        stays closed and lets the budget do the work. An open breaker throws
        away whatever capacity is still there.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. How to decide: what a retry buys, and where the threshold goes")
    # WHAT A RETRY BUYS. If each attempt fails with probability p,
    # independently, three attempts succeed with 1 - p^3 and cost 1 + p + p^2
    # calls. The answers gained per extra call come out as exactly 1 - p: a
    # retry is as good as the service is healthy.
    rows = []
    for p in (0.02, 0.2, 0.5, 0.8, 1.0):
        extra_calls, gained = p + p * p, (1 - p ** 3) - (1 - p)
        rows.append([f"{p:.0%}", f"{1 - p:.1%}", f"{1 - p ** 3:.1%}", f"{1 + extra_calls:.2f}",
                     f"{gained / extra_calls:.2f}"])
    show.table(rows, ["attempts that fail", "answered, 1 try", "answered, 3 tries", "calls per question",
                      "answers per extra call"])
    # WHERE THE BREAKER'S THRESHOLD GOES. Keep calling and you get a full
    # answer with probability 1 - p, otherwise the fallback after the failed
    # call's T seconds. Open the breaker and you get the fallback now. With a
    # fallback worth f of a full answer and each second of waiting costing w
    # of an answer, calling is better only while
    #     p < (1 - f) / ((1 - f) + w x T)
    # (one attempt, no load effects: a planning rule, then measure).
    wait_cost = 0.05             # a product decision: 20 s of waiting cancels the answer's value
    show.note(f"Next table, made-up weights. Each cell: the failure rate above which opening the breaker "
              f"beats calling on. 'Worth 0.3': the fallback is worth 0.3 of a full answer. Each second of "
              f"waiting costs {wait_cost:g} of one. Rule: open when the failure rate is above "
              f"(1 - worth) / ((1 - worth) + {wait_cost:g} x seconds).")
    show.table([[f"{seconds:g}s"] + [f"{(1 - worth) / ((1 - worth) + wait_cost * seconds):.0%}"
                                     for worth in (0.3, 0.6, 0.9)]
                for seconds in (0.2, 2, 10)],
               ["a failed call takes", "fallback worth 0.3", "worth 0.6", "worth 0.9"])
    show.say("""
        Read the corners. Failures that come back at once and a poor fallback:
        the threshold is near 100%, so keep the breaker shut and let the retry
        budget limit the load (the brownout above). Failures that hang for ten
        seconds and a good fallback: open well before half the calls fail.
    """)
    show.table([
        ["rare, unrelated failures", "bounded retry, backoff, ONE layer"],
        ["many callers failed in the same second", "jitter"],
        ["the failure rate rises with the load", "retry budget; shed load (lesson 10.3)"],
        ["calls hang, or nearly all fail", "circuit breaker, then failover or the ladder"],
        ["the same request can never succeed", "no retry at all: the router of step 5"],
    ], ["what you see", "the tool"])

    # ------------------------------------------------------------------ 5 --
    show.step("5. One router, a different reaction for each kind of failure")
    # Steps 1 to 4 treated every failure alike: "the call failed". A trace of
    # 19 responses (data/01_fault_trace.jsonl: documented shapes, made-up ids
    # and wording) shows how unlike they are. route() above reads each one.
    rows, tally, hopeless = [], {"naive": [0, 0], "router": [0, 0]}, {"naive": 0, "router": 0}
    for row in TRACE:
        decision = route(row["response"], row.get("context"))
        rows.append([row["name"], decision["signal"], decision["reaction"], "yes" if decision["breaker"] else "-"])
        for who, reaction in (("naive", naive_reaction(row["response"])), ("router", decision["reaction"])):
            requests, served = score(row, reaction)
            tally[who][0] += requests
            tally[who][1] += served
            # Every request after the first that still left the customer unserved.
            hopeless[who] += 0 if served else requests - 1
    show.table(rows, ["what happened", "signal the router read", "reaction", "breaker"])
    show.note("Simulated responses in the documented shape; none of this was measured. 'Served correctly' "
              "is judged against each row's `cured_by` list, an answer key written from the documentation.")
    for who, (requests, served) in tally.items():
        show.value(f"{who} handler", f"{requests} requests sent, {served} of {len(TRACE)} customers served correctly")
    health = sum(1 for row in rows if row[3] == "yes")
    show.say(f"""
        The naive handler (any 200 is fine, anything else is sent again three
        times) sends more requests and gets most rows wrong in both directions.
        It hammers a spend limit that only a person can lift, gives up on a rate
        limit that asked for 12 seconds ({hopeless['naive']} resends in all that could not
        succeed), and shows the customer a declined reply, a cut-off reply and
        half a stream as if they were answers, because all three arrive with
        status 200. Only {health} of the
        {len(TRACE)} rows count for the circuit breaker: the ones that say the
        SERVICE is unwell. A breaker that also counts refusals, cut-off replies
        or our own bad requests would lock a healthy service out.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Failover across model, region and platform: a parity check first")
    # When the breaker for the usual route is open, the next question is
    # whether another route can serve THIS request. Three directions:
    #   MODEL     the next model on the same platform. Rate limits are set per
    #             model class, so it also helps when one model's limit is hit.
    #   PLATFORM  the same model through a cloud platform with its own capacity.
    #   REGION    another geography. A request pinned to one (`inference_geo`)
    #             for a data rule must keep its pin, and on the Claude API all
    #             inference_geo values draw from one rate-limit pool, so
    #             unpinning buys no headroom against a 429.
    # A target that lacks one feature of the request fails the failover at the
    # worst moment. So the check runs BEFORE the incident: every request shape
    # the desk sends against every target it might use.
    targets, grid, cells = FAILOVER["targets"], [], {}
    for request in FAILOVER["requests"]:
        line = [request["name"], request["model"].removeprefix("claude-")]
        for target in targets:
            check = cells[request["name"], target["name"]] = parity_check(request, target)
            changes = len(check["rewrites"]) + len(check["blocked"])
            line.append(check["verdict"] + (f" ({changes})" if changes else ""))
        grid.append(line)
    show.table(grid, ["request shape", "model"] + [target["name"] for target in targets])
    show.note(f"Platform and model facts as read in the documentation on {FAILOVER['read_on']}; "
              "the request shapes and eval scores are made up. Check the pages again before relying on a cell.")
    for name, target in (("desk_answer", "Bedrock"), ("booking_extract", "next model"),
                         ("warranty_review", "Bedrock"), ("warranty_review", "next model")):
        check = cells[name, target]
        print(f"\n  {name} -> {target} ({check['model']}): {check['verdict']}")
        for reason in check["blocked"] + check["rewrites"]:
            show.note(reason)
    not_ok = sum(1 for check in cells.values() if check["verdict"] != "ok")
    # The price and quality of each hop for one shape. Scores: made up for the
    # lesson. Cost: lab/pricing.py at this shape's typical token counts.
    desk = FAILOVER["requests"][0]
    used = {"input_tokens": desk["tokens"]["input"], "output_tokens": desk["tokens"]["output"]}
    print()
    show.table([[model, result, f"${pricing.cost_usd(model, **used):.4f}",
                 "qualified" if result >= desk["min_score"] else f"below {desk['min_score']}: not a target"]
                for model, result in desk["eval_score"].items()],
               ["desk_answer on", "eval score (made up)", "list price per call", "as a failover target"])
    show.say(f"""
        {not_ok} of {len(cells)} failovers would not be served as written, so
        "just point the client somewhere else" fails in most cells. A rewrite
        the router can make by itself (a model id, a dropped field) is fine. A
        rewrite that changes behaviour (forced tool choice becoming "auto")
        needs its eval run on the target first. BLOCKED means the target is
        not a target for that shape: go to the ladder.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. The degradation ladder, drilled, with a real model on one rung")
    # When no failover target is allowed, the product still has to do
    # SOMETHING, and what is acceptable depends on the request. A day-old
    # answer about opening hours is fine; a day-old price is not; a question
    # about a safety recall goes to a person or to nobody. So each request
    # class has its own ladder (data/01_degradation_ladder.json). The drill
    # injects four outages and checks where every class lands.
    worlds = LADDER["worlds"]
    landing = {(kind["name"], world["name"]): choose_rung(kind, world)
               for kind in LADDER["classes"] for world in worlds}
    for number, world in enumerate(worlds, 1):
        show.value(f"drill {number}", world["name"])
    show.table([[kind["name"]] + [landing[kind["name"], world["name"]] for world in worlds]
                for kind in LADDER["classes"]],
               ["request class"] + [f"drill {number}" for number in range(1, len(worlds) + 1)])
    dead_ends = sum(1 for rung in landing.values() if rung == "honest_error")
    where = sorted({world for (_, world), rung in landing.items() if rung == "honest_error"})
    show.note(f"{dead_ends} of {len(landing)} cells end in honest_error (in: {'; '.join(where) or 'no drill'}). "
              "Whether that is acceptable is a product decision; the drill makes it visible in advance.")

    # One rung for real. Drill 2: the booking system is down, the model is up.
    # "book_a_repair" lands on reduced_feature: the model, WITHOUT its booking
    # tool, takes the details and promises nothing. The first call uses a far
    # too small max_tokens on purpose, so a real reply goes through route().
    mode = LADDER["reduced_mode"]
    messages = [{"role": "user", "content": mode["customer"]}]
    reply = chat(messages, system=mode["system"], max_tokens=16, offline=mode["scripted_reply"])
    decision = route(as_response(reply))
    show.value("first reply", f"stop_reason={reply.stop_reason}, {len(reply.text)} characters of text")
    show.value("router says", f"{decision['reaction']}; counts for the breaker: {decision['breaker']}")
    show.note(decision["why"])
    if decision["reaction"] == "RAISE_MAX_TOKENS":
        reply = chat(messages, system=mode["system"], max_tokens=600, offline=mode["scripted_reply"])
        decision = route(as_response(reply))
    else:
        show.note("This model was not cut off at 16 tokens, so there is nothing to resend.")
    show.reply(reply, "reduced-feature reply")
    # Never trust the rung blindly: check the reply against the rung's own
    # rule (no promised slot). A local model may word things differently; an
    # empty, declined or over-promising reply goes one rung further down.
    promised = re.search(r"\b(is|are|have been|has been|you're|you are) (booked|confirmed)\b", reply.text, re.I)
    if decision["reaction"] == "USE_REPLY" and reply.text.strip() and not promised:
        show.note("Usable: complete, and it promises no slot. The customer gets this reply.")
    else:
        show.note(f"Not usable here (router: {decision['reaction']}; promised a slot: {bool(promised)}). "
                  f"Next rung, queue: \"{mode['next_rung_message']}\"")

    # ------------------------------------------------------------------ 8 --
    show.step("8. The same reactions in Claude's API and SDKs")
    # WHERE EACH SIGNAL LIVES. route() read exactly these places and no others.
    show.table([
        ["HTTP status + error.type", "429 rate_limit_error, 529 overloaded_error, 500 api_error ..."],
        ["error.details.error_code", "enforced_spend_limit_reached, ramp_limit_exceeded"],
        ["header retry-after", "seconds to wait; not on every 429, never on the spend cap"],
        ["header x-should-retry", "the server's own verdict; the SDK follows it"],
        ["stop_reason (HTTP 200)", "refusal, max_tokens, model_context_window_exceeded"],
        ["stop_details.category", "which policy area declined; can be null"],
        ["`error` event in a stream", "arrives after the 200; the SDK raises it and never retries"],
        ["header request-id", "log it with every failure"],
    ], ["signal", "what it carries"])
    # THE RETRY LAYER YOU ALREADY HAVE. The official SDK retries by itself, so
    # it is layer one of step 1 whether you planned it or not.
    show.data({
        "max_retries": "2 by default (3 attempts in all); 0 switches the SDK's retries off",
        "retried": "connection errors, timeouts, 408, 409, 429, 500 and above; x-should-retry overrides",
        "wait": "retry-after when the response has one, otherwise backoff from 0.5 to 8 seconds",
        "timeout": "10 minutes by default; a started stream fails after 5 minutes without data",
    }, "Python SDK: retry and timeout behaviour")
    show.say("""
        Keep ONE layer. If your router, budget and breaker decide about
        resending, build the client with max_retries=0 and let them decide; if
        you keep the SDK's retries, your own code must not loop around them.
        The pages read for this lesson describe per-request retries only. A
        retry budget shared by a fleet and a circuit breaker are not in them:
        plan to build both around the client, as this lesson did.
    """)
    # FALLBACK_MODEL has first-class support, for refusals only. On the Claude
    # API and on Claude Models on Google Cloud (Anthropic managed) the request
    # can name up to three fallback models, and the API retries a declined
    # request on them inside the same call (a beta; Claude Haiku 5.5 has no
    # server-side fallback). A rate limit, an overload or a server error is
    # NOT rescued by this field.
    # YOU CANNOT NAME JUST ANY MODEL. Each entry must be one of the requested
    # model's permitted targets: `allowed_fallback_models` on its entry in the
    # Models API, returned only when you send this same beta header. For Claude
    # Opus 5.5 they are claude-opus-5 and claude-opus-4-8. Sonnet 5.5, which
    # passed desk_answer's eval in step 6, is not among them: going there is a
    # second request that your own router sends. A list also belongs to ONE
    # requested model: when the router changes `model`, the list must change too.
    primary = desk["model"]
    assert primary in pricing.MODELS, "unknown model id in the data file"
    # Typed here because lab/pricing.py lists current models only.
    refusal_backup = "claude-opus-5"
    shape = claude_request([{"role": "user", "content": "Is my 2019 frame part of the recall?"}],
                           model=primary, max_tokens=300,
                           extra={"claude": {"fallbacks": [{"model": refusal_backup}],
                                             "betas": ["server-side-fallback-2026-07-01"]}})
    show.data(shape, "client.beta.messages.create(**this)")
    show.data({"model": refusal_backup, "stop_reason": "end_turn",
               "content": [{"type": "fallback", "from": {"model": primary},
                            "to": {"model": refusal_backup},
                            "trigger": {"type": "refusal", "category": "cyber"}},
                           {"type": "text", "text": "..."}],
               "usage": {"iterations": [{"type": "message", "model": primary},
                                        {"type": "fallback_message", "model": refusal_backup}]}},
              "RECORDED EXAMPLE (illustrative, not a measurement), trimmed: the hop is marked twice")
    show.note(f"Every entry in `fallbacks` must be a permitted target of the requested model. For {primary} "
              f"the documentation names {refusal_backup} and claude-opus-4-8, and not Claude Sonnet 5.5, so "
              "passing the eval of step 6 does not put a model on this list. The eval still counts: "
              f"step 6 has no eval score for {refusal_backup}. Run the eval on it before you name it.")
    show.note("On platforms without the `fallbacks` field the SDK's refusal-fallback middleware does the "
              "same job in the client. A refusal is an HTTP 200, so no error-rate alert sees it: count "
              "refusals and fallback-served replies as two metrics of their own.")
    # PLATFORM FAILOVER is a different client object, a different credential
    # and sometimes a different model id. Feature by feature, the
    # `supportedPlatforms` list at the top of each documentation page is the
    # source for step 6. Model by model, the Models API returns
    # max_input_tokens, max_tokens and a `capabilities` object, where offered.
    show.table([[platform["name"], platform["sdk_client"], platform["model_id"].format(id=primary),
                 platform["limits_managed_by"]] for platform in FAILOVER["platforms"].values()],
               ["platform", "Python SDK client", f"model id for {primary}", "rate limits managed by"])
    show.note("Claude Platform on AWS is documented as a separate capacity pool from the Claude API and "
              "from Amazon Bedrock. On Microsoft Foundry `model` is your deployment name, and the "
              "anthropic-ratelimit-* headers are not returned, so pacing code that reads them needs another input.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. What to measure in your own system")
    # Each number below was computed in this run; in production each is a
    # counter or a gauge with an alert on it.
    final = runs["blackout", "+ breaker at 80%"]
    refusals = sum(1 for row in rows if "refusal" in row[1])
    rescued = sum(1 for row in rows if row[2] == "FALLBACK_MODEL")
    loads = ", ".join(f"{label} {runs['brownout', name]['load']:.2f}"
                      for label, name in zip(("naive", "one layer", "+ budget"), POLICIES))
    show.table([
        ["calls per question in the brownout", loads, "far above 1 + budget: a layer too many"],
        ["seconds the breaker was not closed*", final["breaker_open"], "open while healthy: threshold too low"],
        [f"customers who waited {TIMEOUT}s or more*", final["slow"], "many: the timeout is too long"],
        ["resends that could not succeed", f"naive {hopeless['naive']}, router {hopeless['router']}",
         "any: a failure class is missing"],
        ["refusals / sent on to another model", f"{refusals} / {rescued}", "a gap: declines shown to customers"],
        ["failover cells that are not 'ok'", f"{not_ok} of {len(cells)}", "re-check when a request or platform changes"],
        ["drill cells ending in honest_error", f"{dead_ends} of {len(landing)}", "review per class with the product owner"],
    ], ["measure", "in this lesson's runs", "what a bad value tells you"])
    show.note("* In the blackout run with the 80% breaker (step 3). "
              "Simulated runs and made-up data: the method carries over, the values do not.")

    show.takeaways([
        "Retries multiply across layers (3 x 3 x 3 = 27) and cannot create capacity. Keep one retry "
        "layer, with backoff and jitter, and cap retries for the whole client with a budget.",
        "A circuit breaker turns slow failures into instant fallbacks and gives the service room. It is "
        "only as quick as your timeout, and a threshold set too low throws away a half-working service.",
        "Classify before reacting. Rate limit: wait what the server says. Spend limit: stop and page. "
        "Overload or server error: back off, and count it for the breaker. Refusal: another model. Full "
        "window: shrink. max_tokens: raise the limit. Broken stream: resume the text or resend.",
        "Four of those (refusal, a reply that fills the window, max_tokens, broken stream) arrive after "
        "an HTTP 200; a prompt that is already too long is a plain 400. A handler that looks only at the "
        "status shows customers declined and cut-off replies as answers.",
        "Fail over only to a target that passed a parity check for that exact request: features, "
        "fields, model id and an eval score. Run the check before the incident.",
        "Write the degradation ladder per request class, drill it with injected outages, and measure "
        "calls per question, breaker time, refusals and dead ends.",
    ])

    # TRY THIS
    # --------
    # 1. Set REJECT_COST = 0 and run with --offline. The naive fleet now comes
    #    back, and in step 2 the budget no longer pays for itself in the brownout.
    #    What did the peak do, and would you bet the desk on free rejections?
    # 2. Set TIMEOUT = 3. When does the breaker open in step 3, and what
    #    happens to the customers who waited and to the hung call-seconds? (The
    #    10-second window still holds earlier successes, so the breaker opens a
    #    few seconds after the first timeouts, not at once.)
    # 3. In route(), move the `if status == 429:` block above the two error-code
    #    checks. Step 5 now waits on the ramp limit like a plain rate limit and
    #    resends against the spend cap: read the router's new score, and its
    #    "resends that could not succeed" in step 9.
    # 4. In data/01_degradation_ladder.json give drill 4 a "queue_free" of 10,
    #    and in data/01_failover_targets.json lower warranty_review's "min_score"
    #    to 0.80. Which cells of steps 6 and 7 change? Would you sign off on both?


if __name__ == "__main__":
    run_lesson(main)
