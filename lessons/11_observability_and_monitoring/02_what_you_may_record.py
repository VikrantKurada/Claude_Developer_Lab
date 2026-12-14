"""
Lesson 11.2: What you may record - a content capture policy that survives a strict data agreement

WHAT YOU WILL LEARN
-------------------
* Why telemetry is a second copy of your product's data: an exporter that ships
  whole spans stores prompts, replies, tool inputs and personal data in a
  system that nobody made a promise about.
* A capture policy that decides field by field (keep, hash, truncate, redact,
  drop), runs inside the process before anything is exported, and has three
  profiles: development, production, and a tenant under a strict agreement.
* A leak scan that turns "we do not log content" from a belief into a test, and
  finds content hiding in fields that everybody called metadata.
* How far sizes, hashes, stop reasons and ids take you when you debug, and how
  a break-glass capture with consent, an expiry and an audit trail covers the
  rest.
* Why content and metadata are sampled differently, and what zero data
  retention on the Claude API covers and what it leaves to you.

WHY IT MATTERS
--------------
A data agreement is usually written about the product: "we do not keep your
riders' messages". The trace exporter added three sprints later is not the
product, so nobody reads the agreement again. It copies every prompt and tool
result to a backend that keeps them for a year, and the promise is broken by
a debugging tool. The provider cannot fix this for you. A zero-data-retention
arrangement with Anthropic is about what Anthropic stores. What your own
process sends to your own telemetry backend is outside it. This lesson builds
the part that is yours: the policy, the proof, and a way to keep debugging.

HOW TO RUN
----------
    python run.py 11.2                    two small calls go to your local model
    python run.py 11.2 --offline          scripted replies, the same output every run
    python run.py 11.2 --provider claude  the same two calls go to Claude

WORDS USED
----------
span            one timed step of a run (a model call, a tool call) with attributes (lesson 11.1).
exporter        the code that sends finished spans out of the process to a telemetry backend.
content         what people, tools and the model wrote: prompts, replies, tool inputs and results.
thinking block  the model's reasoning: a summary or an empty text, with an opaque signature (lesson 2.2).
metadata        facts about a step that are not its text: ids, sizes, counts, timings, status.
capture policy  a table that gives every span field one action per profile.
profile         a named set of actions: dev, prod, or zdr (the strict one).
keyed hash      HMAC: a hash mixed with a secret key, so equal inputs still match but cannot be guessed.
redact          replace the parts of a text that a pattern recognises (an email, a phone number).
allowlist       only named fields may leave; a field nobody listed is dropped.
leak scan       a check that compares what was exported with what must never appear in it.
break-glass     a time-limited, approved and logged exception that captures content for one problem.
ZDR             zero data retention: an arrangement about what the model provider stores.
"""

import hashlib
import hmac
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, claude_request, current_provider, estimate_tokens, pricing, run_lesson, show  # noqa: E402

# SOURCES (the product facts in step 10 and in the comments come from these pages)
#   https://platform.claude.com/docs/en/manage-claude/api-and-data-retention
#   https://platform.claude.com/docs/en/manage-claude/opentelemetry
#   https://platform.claude.com/docs/en/manage-claude/opentelemetry/sdk
#   https://platform.claude.com/docs/en/manage-claude/opentelemetry/api
#   https://platform.claude.com/docs/en/api/opentelemetry/spans
#   https://platform.claude.com/docs/en/build-with-claude/thinking
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference
#   https://platform.claude.com/docs/en/agents-and-tools/mcp-connector
#   https://code.claude.com/docs/en/monitoring-usage
#   https://code.claude.com/docs/en/settings
#   https://code.claude.com/docs/en/settings-reference
#   https://code.claude.com/docs/en/server-managed-settings
#   https://code.claude.com/docs/en/agent-sdk/observability
#   https://code.claude.com/docs/en/zero-data-retention
#   https://code.claude.com/docs/en/data-usage

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_11_2"       # the audit log this lesson writes
REC = json.loads((DATA / "02_recorded_runs.json").read_text(encoding="utf-8"))
POLICY_V1 = json.loads((DATA / "02_capture_policy.json").read_text(encoding="utf-8"))
SYSTEM, TENANTS, CUSTOMERS = REC["system"], REC["tenants"], REC["customers"]
# The model named in the recorded spans. Model ids are read from lab/pricing.py,
# and the request bodies of step 10 in the data file are checked against it.
DESK_MODEL = next(m for m in pricing.MODELS if m.startswith("claude-sonnet"))
assert all(c["body"]["model"] in pricing.MODELS for c in POLICY_V1["requests_to_check"]), \
    "02_capture_policy.json names a model id that lab/pricing.py does not list"
PROFILES = ("dev", "prod", "zdr")

# THE KEY OF THE KEYED HASH. In a real system it comes from a secret store, has
# an id, and is rotated. The id travels with every hash ("k1:..."), so after a
# rotation you can tell which hashes are still comparable. This one is fake.
HASH_KEY_ID, HASH_KEY = "k1", b"lab-demo-key-not-a-secret"

# Which fields hold content is a property of the POLICY, not of the scanner:
# the leak scan checks every field the policy classifies as content. "opaque" is
# the signature of a thinking block: the reasoning itself, encrypted.
CONTENT_FIELDS = [name for name, rule in POLICY_V1["fields"].items() if rule["class"] in ("content", "opaque")]
# Values the scan must never find in an export: every personal value on file.
KNOWN = sorted({str(value).lower() for person in CUSTOMERS.values()
                for key, value in person.items() if key != "tenant"})


# --------------------------------------------------------------------------- #
# A very small tracer: one recorded run becomes a list of spans
# --------------------------------------------------------------------------- #

def spans_of(run: dict, model: str = DESK_MODEL) -> list[dict]:
    """Build the spans of one service desk run: the run, each model call, each
    tool call (lesson 11.1 builds the real tracer). The message list is
    simplified: tool results travel as plain text."""
    trace, spans = run["trace_id"], []

    def span(kind, parent, **attributes):
        spans.append({"trace_id": trace, "span_id": f"{trace}.{len(spans) + 1}", "parent_id": parent,
                      "kind": kind, "tenant": run["tenant"], **attributes})
        return spans[-1]

    system = run.get("system", SYSTEM)
    email = CUSTOMERS[run["customer_id"]]["email"]
    root = span("run", None, route=run["route"], http_path=f"/desk/customers/{email}/chat",
                customer_id=run["customer_id"], prompt_version=REC["prompt_version"],
                user_text=run["user"], status="ok", latency_ms=0, **run.get("extra", {}))
    messages = [{"role": "user", "content": run["user"]}]

    def model_span(letter, text, stop_reason, output_tokens, thinking=None):
        content = {"output_text": text} if text else {}
        if thinking:             # a thinking block came back before the reply
            content.update(thinking_tokens=thinking["tokens"], thinking_text=thinking["text"],
                           thinking_signature=thinking["signature"])
        span("model", root["span_id"], model=model, request_id=f"req_lab_{trace[-4:]}{letter}",
             stop_reason=stop_reason, input_tokens=estimate_tokens(system + json.dumps(messages)),
             output_tokens=output_tokens, max_tokens=REC["max_tokens"], latency_ms=350 + 9 * output_tokens,
             system_prompt=system, input_messages=[dict(m) for m in messages], **content)

    if run["tools"]:
        # Turn 1: the model asks for its tools. Then one span per tool call.
        model_span("a", "", "tool_use", estimate_tokens(json.dumps([t["input"] for t in run["tools"]])))
        for call in run["tools"]:
            failed = "error_type" in call
            outcome = ({"error_type": call["error_type"], "error_message": call["error_message"]}
                       if failed else {"tool_result": call["result"]})
            span("tool", root["span_id"], tool_name=call["name"], tool_input=call["input"],
                 status="error" if failed else "ok", latency_ms=call["ms"], **outcome)
            messages.append({"role": "user",
                             "content": "tool result: " + (call.get("result") or call["error_message"])})
    model_span("b", run["reply"], run["stop_reason"], run.get("output_tokens") or estimate_tokens(run["reply"]),
               run.get("thinking"))
    root["latency_ms"] = sum(s["latency_ms"] for s in spans[1:])
    return spans


def size(thing) -> int:
    """Bytes this would take on the wire as JSON."""
    return len(json.dumps(thing, ensure_ascii=False).encode("utf-8"))


# --------------------------------------------------------------------------- #
# The five actions (step 3) and the three exporters (steps 2 and 4)
# --------------------------------------------------------------------------- #

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")              # 13 to 19 digits, spaces or hyphens allowed
PHONE = re.compile(r"(?<!\w)\+?\d[\d ()-]{8,}\d(?!\w)")     # 10 or more digits and separators


def luhn_ok(number: str) -> bool:
    """The checksum that payment card numbers satisfy. It keeps order numbers
    and other long digit runs from being reported as cards."""
    digits = [int(c) for c in number if c.isdigit()][::-1]
    return sum(d if i % 2 == 0 else (d * 2 - 9 if d > 4 else d * 2) for i, d in enumerate(digits)) % 10 == 0


def mask(text: str) -> str:
    """REDACT: replace what a pattern can recognise. A pattern recognises a
    SHAPE (an email, a phone number, a card number). It has no idea what a name
    or a street looks like, which is the limit step 2 measures. (Redacting the
    product's own inputs and outputs is lesson 15.1.)"""
    text = EMAIL.sub("[EMAIL]", text)
    text = CARD.sub(lambda m: "[CARD]" if luhn_ok(m.group()) else m.group(), text)
    return PHONE.sub("[PHONE]", text)


def count_patterns(text: str) -> int:
    cards = [m for m in CARD.findall(text) if luhn_ok(m)]
    return len(EMAIL.findall(text)) + len(cards) + len(PHONE.findall(CARD.sub(" ", text)))


def as_text(value) -> str:
    """Lists and dicts (a message list, a tool input) are hashed and measured
    in one canonical JSON form, so the same value always gives the same hash."""
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, ensure_ascii=False)


def keyed_hash(text: str, key: bytes = HASH_KEY) -> str:
    """HASH: HMAC-SHA256 with a secret key, cut to 16 hex digits (64 bits, plenty
    for joining records). Equal texts give equal hashes, so you can still ask
    "is this the same prompt?", and nobody without the key can test a guess."""
    return HASH_KEY_ID + ":" + hmac.new(key, text.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def apply_action(action: str, name: str, value, limit: int) -> dict:
    """One field in; zero, one or two exported attributes out."""
    text = as_text(value)
    if action == "keep":
        return {name: value}
    if action == "hash":         # the size is metadata worth having next to the hash
        return {name + ".sha": keyed_hash(text), name + ".chars": len(text)}
    if action == "truncate":     # a SIZE control for development. Never a privacy control.
        return {name: text[:limit] + ("..." if len(text) > limit else ""), name + ".chars": len(text)}
    if action == "redact":
        return {name: mask(text)}
    return {}                    # drop: the field does not leave the process

def export_naive(spans: list[dict]) -> list[dict]:
    """Ship every attribute of every span."""
    return [dict(span) for span in spans]


def export_regex_patch(spans: list[dict]) -> list[dict]:
    """The first fix most teams try: still ship everything, but mask what a
    pattern can see. This is a DENYLIST: anything nobody thought of goes out."""
    return [json.loads(mask(json.dumps(span, ensure_ascii=False))) for span in spans]


def resolve_profile(environment: str, tenant: str | None) -> str:
    """Which profile applies to a span. The strict tenant gets the strict
    profile wherever the code runs, and a tenant the table does not know is
    treated as strict: when in doubt, the exporter fails CLOSED."""
    info = TENANTS.get(tenant)
    return "zdr" if info is None or info["strict"] else environment


def export_policy(spans, policy, environment="prod", content_sampled=(), profile=None):
    """The policy exporter. It runs in the process, before the network: what it
    does not emit cannot leak from a collector, a queue or a vendor later.

    It is an ALLOWLIST: a field with no rule is dropped and counted. Returns
    the exported spans and a count of what happened to the fields."""
    exported, stats = [], Counter()
    for span in spans:
        chosen = profile or resolve_profile(environment, span.get("tenant"))
        out = {"capture.profile": chosen}
        for name, value in span.items():
            rule = policy["fields"].get(name)
            if rule is None:
                action = "drop"
                stats["unknown field: " + name] += 1
            else:
                action = rule[chosen]
                # A trace picked for content sampling (step 8) keeps its content
                # as redacted text. Only the prod profile ever does this.
                if rule["class"] == "content" and chosen == "prod" and span["trace_id"] in content_sampled:
                    action = "redact"
            stats[action] += 1
            out.update(apply_action(action, name, value, policy["truncate_chars"]))
        exported.append(out)
    return exported, stats


# --------------------------------------------------------------------------- #
# The leak scan (step 5)
# --------------------------------------------------------------------------- #

WINDOW, STRIDE, SHORTEST = 24, 6, 12


def leaves(value):
    """Every string inside a value, however deeply nested."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, (dict, list)):
        for item in (value.values() if isinstance(value, dict) else value):
            yield from leaves(item)


def windows_of(span: dict) -> set[str]:
    """Pieces of the raw content of one span: every 24-character window, taken
    every 6 characters. If one of them shows up in the export, raw text got
    out, even if it was cut or partly masked on the way. Strings under 12
    characters are skipped (a word like "Friday" proves nothing); short
    personal values are covered by the KNOWN list instead."""
    found = set()
    for name in CONTENT_FIELDS:
        for leaf in leaves(span.get(name)):
            if SHORTEST <= len(leaf) <= WINDOW:
                found.add(leaf)
            found.update(leaf[i:i + WINDOW] for i in range(0, len(leaf) - WINDOW + 1, STRIDE))
    return found


def scan_strings(strings: list[str], windows: set[str]) -> tuple[bool, int, int]:
    """Three independent detectors: raw content, known personal values, and
    patterns. They fail in different ways, which is why there are three."""
    raw = any(window in text for text in strings for window in windows)
    personal = sum(1 for text in strings for value in KNOWN if value in text.lower())
    return raw, personal, sum(count_patterns(text) for text in strings)


def leak_scan(exported: list[dict], sources: dict) -> tuple[Counter, Counter]:
    """Compare every exported span with the raw span it came from. Returns the
    totals and a count of WHICH exported attribute carried each finding."""
    total, where = Counter(), Counter()
    for out in exported:
        source = sources[out["span_id"]]
        windows, span_has_raw = windows_of(source), False
        for key, value in out.items():
            raw, personal, patterns = scan_strings(list(leaves(value)), windows)
            span_has_raw |= raw
            total["personal"] += personal
            total["patterns"] += patterns
            for label, hit in (("raw content", raw), ("personal value", personal), ("pattern", patterns)):
                if hit:
                    where[(key.split(".")[0], label)] += 1
        total["spans"] += 1
        total["raw"] += span_has_raw
        total["raw " + source["kind"]] += span_has_raw
    return total, where


def scan_row(label, exported, sources):
    """One line of the scan table, and where the findings were."""
    total, where = leak_scan(exported, sources)
    clean = not (total["raw"] or total["personal"] or total["patterns"])
    return ([label, total["spans"], total["raw"], total["personal"], total["patterns"],
             f"{size(exported):,}", "clean" if clean else "LEAKS"], where)


# --------------------------------------------------------------------------- #
# Debugging from metadata (step 6) and break-glass capture (step 7)
# --------------------------------------------------------------------------- #

def diagnose(exported: list[dict]) -> list[list]:
    """Four rules that read only what the strict profile exports."""
    traces, findings, first_seen, failed_calls = {}, [], {}, {}
    for span in exported:
        traces.setdefault(span["trace_id"], []).append(span)
    for trace, spans in traces.items():
        root, last = spans[0], spans[-1]
        for span in spans:
            if span.get("stop_reason") == "max_tokens":
                findings.append(["cut_off_reply", trace, span["span_id"],
                                 f"stop_reason=max_tokens, output_tokens={span['output_tokens']}"
                                 f" of max_tokens={span['max_tokens']}"])
        for span in (s for s in spans if s["kind"] == "tool"):
            key = (root["customer_id.sha"], span["tool_name"])
            if span["status"] == "error":
                failed_calls[key] = (trace, span["tool_input.sha"])
                if last.get("stop_reason") == "end_turn":
                    findings.append(["answered_after_tool_error", trace, span["span_id"],
                                     f"{span['tool_name']}: {span['error_type']}, then end_turn with a "
                                     f"{last['output_text.chars']}-character reply"])
            elif key in failed_calls and failed_calls[key][1] != span["tool_input.sha"]:
                findings.append(["argument_changed", trace, span["span_id"],
                                 f"same customer and tool as the failed call in {failed_calls[key][0]}, "
                                 "new tool_input hash"])
        question = (root["customer_id.sha"], root["user_text.sha"])
        if question in first_seen:
            findings.append(["repeated_question", trace, root["span_id"],
                             f"same customer hash and user_text hash as {first_seen[question]}"])
        first_seen.setdefault(question, trace)
    return findings


def parse_diagnosis(text: str, span_ids: set, causes: list) -> dict | None:
    """Accept the model's answer only if it is JSON with a span id that exists
    and a cause from the list. Anything else is None, never an exception."""
    try:
        answer = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return None
    if not isinstance(answer, dict):
        return None
    span, cause = answer.get("failed_span"), answer.get("cause")
    # Types first: a list or an object in "failed_span" cannot be looked up in a set.
    if isinstance(span, str) and isinstance(cause, str) and span in span_ids and cause in causes:
        return answer
    return None

def decide_grant(grant: dict) -> str | None:
    """Why a grant is refused, or None when it may start. Two people, and for a
    strict tenant the customer's own consent on file."""
    if grant["requested_by"] == grant["approved_by"]:
        return "the requester approved their own request"
    if TENANTS[grant["tenant"]]["strict"] and not grant["consent_ref"]:
        return "strict tenant and no reference to the customer's consent"
    return None


def run_break_glass(runs: list[dict], grants: list[dict]):
    """Replay the day on a simulated clock (ticks). Content is captured only
    inside an approved, unexpired grant, into a vault the workshop owns, and only
    the fields the grant names. Every decision is written to an audit log that
    itself holds no content."""
    audit, vault, vault_sizes, active, used = [], {}, {}, None, 0

    def log(tick, event, grant, actor, detail):
        audit.append({"seq": len(audit) + 1, "tick": tick, "event": event, "grant": grant,
                      "actor": actor, "detail": detail})

    for tick in range(0, 105, 5):
        for grant in (g for g in grants if g["tick"] == tick):
            refusal = decide_grant(grant)
            log(tick, "grant_refused" if refusal else "grant_approved", grant["id"], grant["approved_by"],
                refusal or f"{grant['tenant']}/{grant['route']}, max {grant['max_captures']} captures, "
                           f"to tick {grant['capture_until']}, consent {grant['consent_ref']}")
            if not refusal:
                active, used = grant, 0
        if active and tick == active["capture_until"]:
            log(tick, "grant_expired", active["id"], "clock", f"{used} captures were made")
        if active and tick == active["delete_at"]:
            log(tick, "content_deleted", active["id"], "clock", f"{len(vault)} vault records removed")
            vault.clear()
        for run in (r for r in runs if r["tick"] == tick):
            if not active or (run["tenant"], run["route"]) != (active["tenant"], active["route"]):
                continue
            if tick > active["capture_until"]:
                log(tick, "capture_refused", active["id"], "exporter", f"{run['trace_id']}: the grant has expired")
            elif used >= active["max_captures"]:
                log(tick, "capture_refused", active["id"], "exporter", f"{run['trace_id']}: capture limit reached")
            else:
                used += 1
                # The signature is not on offer: no person can read it, so no grant needs it.
                content = {"user_text": run["user"], "output_text": run["reply"],
                           "thinking_text": run.get("thinking", {}).get("text")}
                taken = {name: content[name] for name in active["fields"] if content.get(name)}
                vault[run["trace_id"]] = taken
                log(tick, "captured", active["id"], "exporter",
                    f"{run['trace_id']}: {', '.join(taken)}; {sum(map(len, taken.values()))} characters")
        vault_sizes[tick] = len(vault)
    return audit, vault_sizes


# --------------------------------------------------------------------------- #
# Sampling (step 8) and the rule for a new field (step 9)
# --------------------------------------------------------------------------- #

def sampled(identifier: str, rate: float) -> bool:
    """A sampling decision that is a pure function of the id: every service that
    sees the same trace id decides the same way, with no shared state."""
    return int(hashlib.sha256(identifier.encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32 < rate


def decide(field: dict) -> dict:
    """Four questions about a field give its action in each profile."""
    person, need = field["identifies_person"], field["need"]
    if field["written_by"] == "code" and field["bounded"] and not person:
        return {"dev": "keep", "prod": "keep", "zdr": "keep"}        # a label or a number
    if need == "none":
        return {"dev": "drop", "prod": "drop", "zdr": "drop"}        # nobody reads it: do not ship it
    if person:
        strict = "hash" if need == "equality" else "drop"
        return {"dev": "keep", "prod": strict, "zdr": strict}        # a pseudonym at most
    if field["written_by"] == "code":
        return {"dev": "keep", "prod": "redact", "zdr": "drop"}      # text our code built around values
    return {"dev": "truncate", "prod": "hash", "zdr": "hash"}        # a person, a tool or the model wrote it


# --------------------------------------------------------------------------- #
# What the documentation marks as outside a ZDR arrangement (step 10)
# --------------------------------------------------------------------------- #

# The models the data retention page listed as "Covered Models" when this
# lesson was written; ids as they appear in the documentation's model lists.
COVERED_MODELS = {"claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5-1", "claude-mythos-5-1",
                  "claude-fable-5", "claude-mythos-5"}


def zdr_lint(endpoint: str, body: dict) -> list[str]:
    """Check one request against the feature eligibility table of the data
    retention page. The page says not to rely on the API to block a feature
    that is outside the arrangement, so this check belongs in your own tests."""
    notes = []
    if endpoint.startswith("/v1/messages/batches"):
        notes.append("NO   batch processing: 29-day retention, the results have to be stored")
    if body.get("model") in COVERED_MODELS:
        notes.append("NO   Covered Model: needs 30-day retention unless Anthropic expressly authorized it")
    if "mcp_servers" in body:
        notes.append("NO   MCP connector: data kept under the standard policy")
    if "thread" in body:
        notes.append("NO   message threads: held in memory up to 1 hour after the last use")
    for tool in body.get("tools", []):
        kind = tool.get("type", "")
        if kind.startswith("code_execution"):
            notes.append("NO   code execution: container data kept up to 30 days")
        if kind.startswith(("web_search_", "web_fetch_")) and kind[-8:] >= "20260209" \
                and tool.get("allowed_callers") != ["direct"]:
            notes.append(f"NO   {kind}: its dynamic filtering relies on code execution; "
                         'set "allowed_callers": ["direct"] on the tool to turn that off')
    for message in body.get("messages", []):
        blocks = message["content"] if isinstance(message["content"], list) else []
        if any(isinstance(b.get("source"), dict) and b["source"].get("type") == "file" for b in blocks):
            notes.append("NO   Files API: a file stays until it is deleted or expires")
    if body.get("output_config", {}).get("format") or any(t.get("strict") for t in body.get("tools", [])):
        notes.append("YES (qualified) structured outputs: the schema is cached up to 24 hours since "
                     "last use; keep customer data out of it")
    return notes or ["YES  nothing outside the arrangement found by this check"]


def main() -> None:
    show.title("Lesson 11.2: What you may record - a content capture policy that survives a strict data agreement")
    backend = REC["backend"]

    # ------------------------------------------------------------------ 1 --
    show.step("1. The promise, and what one span holds")
    show.say("""
        Spoke & Sprocket runs a service desk assistant for walk-in customers and for two
        fleets. The team traces every run (lesson 11.1) and sends the spans to a hosted
        backend. One fleet, Harbour Couriers, signed a strict data agreement. Its five
        clauses are the test this lesson's exporter has to pass. Every person, number and
        timing in the recorded runs is made up.
    """)
    show.table([[c["id"], c["text"]] for c in REC["agreement"]], headers=["clause", "what was promised"])

    # ONE REAL REPLY GOES THROUGH THE SAME PIPE. Nine runs are recorded in the
    # data file. The tenth is made now, by whichever model is configured, for a
    # rider of the strict tenant. Nobody has seen this reply before, so no rule
    # in this file can have been written to fit it. The scan in step 5 has to
    # prove that it stayed inside the process anyway.
    live = dict(REC["live_run"], tools=[], system=SYSTEM + " " + REC["live_run"]["booking_note"])
    reply = chat([{"role": "user", "content": live["user"]}], system=live["system"],
                 max_tokens=REC["max_tokens"], offline=live["recorded_reply"])
    show.reply(reply, "the live reply (step 5 checks that none of it is exported for this tenant)")
    live["reply"] = reply.text.strip() or live["recorded_reply"]
    live["stop_reason"] = reply.stop_reason or "end_turn"
    live["output_tokens"] = reply.usage.get("output_tokens") or estimate_tokens(live["reply"])
    runs = REC["runs"] + [live]

    spans = [span for run in runs for span in spans_of(run, reply.model if run is live else DESK_MODEL)]
    sources = {span["span_id"]: span for span in spans}
    content_bytes = sum(size(span[name]) for span in spans for name in CONTENT_FIELDS if name in span)
    show.value("runs / spans", f"{len(runs)} runs, {len(spans)} spans "
               f"({', '.join(f'{n} {k}' for k, n in Counter(s['kind'] for s in spans).items())})")
    show.value("bytes in the spans", f"{size(spans):,}, of which {content_bytes:,} "
               f"({100 * content_bytes / size(spans):.0f}%) are content fields")
    show.data({k: (v if len(as_text(v)) < 70 else as_text(v)[:67] + "...") for k, v in sources["tr-0002.3"].items()},
              "one tool span of a Harbour Couriers run, as the tracer holds it (made-up data)")

    # ------------------------------------------------------------------ 2 --
    show.step("2. Ship everything, then patch it with a regex: the promise stays broken")
    # NAIVE: every attribute of every span goes to the backend. The scan
    # counts, for the strict tenant alone, how often each clause is broken.
    strict_spans = [s for s in spans if TENANTS[s["tenant"]]["strict"]]
    naive_total, _ = leak_scan(export_naive(strict_spans), sources)
    patch_total, _ = leak_scan(export_regex_patch(strict_spans), sources)
    show.table([
        ["A1 prompt and reply text", f"{naive_total['raw run'] + naive_total['raw model']} spans",
         f"{patch_total['raw run'] + patch_total['raw model']} spans"],
        ["A2 tool input and result", f"{naive_total['raw tool']} spans", f"{patch_total['raw tool']} spans"],
        ["A3 rider data, known values", naive_total["personal"], patch_total["personal"]],
        ["A3 rider data, by pattern", naive_total["patterns"], patch_total["patterns"]],
    ], headers=[f"breaches in {len(strict_spans)} Harbour Couriers spans", "ship everything", "regex patch"])
    show.say(f"""
        Shipping everything breaks every clause, and the backend in this scenario keeps
        spans for {backend['retention_days']} days. The patch masks emails, phone numbers
        and card numbers in whatever goes out. The last row drops to zero, which proves
        little: the scan uses the same three patterns as the patch. The rows above it
        hardly move. A pattern knows the shape of an email. It does not know that "Dana
        Whitlock" is a name, that "14 Quay Lane" is a home, or that a whole prompt is
        covered by clause A1 whatever it contains.
    """)
    show.note("The patch is a denylist: remove what you thought of. The agreement needs an "
              "allowlist: export only what you decided about, field by field.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Five actions for one field")
    limit = POLICY_V1["truncate_chars"]
    user_text = sources["tr-0002.1"]["user_text"]
    outcomes = {a: json.dumps(apply_action(a, "user_text", user_text, limit), ensure_ascii=False)
                for a in POLICY_V1["actions"]}
    show.table([[a, out if len(out) < 110 else out[:52] + " [...] " + out[-50:]] for a, out in outcomes.items()],
               headers=["action", "what leaves the process for user_text (long values shortened for display)"])
    show.say("""
        TRUNCATE keeps the first characters, and those hold the rider's name: it limits
        size, it does not protect anybody. REDACT keeps the sentence and removes the
        phone number, and the name and the address are still there. HASH and DROP are the
        only two that remove the text. HASH also leaves a size and something to compare.
    """)
    # WHY THE HASH NEEDS A KEY. A phone number has few possible values. Anyone
    # who holds a plain SHA-256 of one can hash every candidate and compare. Here
    # the candidates are the 1,000 numbers of the made-up range in the data file.
    # A real attacker walks every mobile number of a country: the same idea.
    phone = CUSTOMERS["C-2291"]["phone"]
    candidates = [f"+44 7700 900{n:03d}" for n in range(1000)]
    plain = hashlib.sha256(phone.encode("utf-8")).hexdigest()
    tries = next(i for i, c in enumerate(candidates, 1) if hashlib.sha256(c.encode("utf-8")).hexdigest() == plain)
    keyed = keyed_hash(phone)
    without_key = sum(1 for c in candidates if keyed_hash(c, key=b"") == keyed)
    show.value("plain SHA-256", f"phone number recovered after {tries} guesses")
    show.value("keyed hash (HMAC)", f"{without_key} of {len(candidates)} guesses match without the key")
    show.note("A keyed hash is a pseudonym, not anonymity: it still says 'the same rider again'. "
              "Ask whoever owns the agreement whether pseudonyms may be kept. If not, drop the field.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. A policy per field, three profiles, and which one applies")
    classes = {}
    for name, rule in POLICY_V1["fields"].items():
        classes.setdefault((rule["class"], *(rule[p] for p in PROFILES)), []).append(name)
    show.table([[key[0] if i == 0 else "", ", ".join(names[i:i + 5]), *(key[1:] if i == 0 else ["", "", ""])]
                for key, names in classes.items() for i in range(0, len(names), 5)],
               headers=["class", "fields (policy version 1)", *PROFILES])
    show.note("thinking_text is content like the reply: a summary of the reasoning retells what the customer "
              "wrote. thinking_signature is dropped everywhere. It is an encrypted copy of the reasoning that only "
              "the API can read; its one use is to go back to the API, unchanged (lesson 2.2).")
    # THE SAME SPANS UNDER EACH PROFILE, to see what each one keeps and costs.
    rows, unknown = [], {}
    for profile, info in POLICY_V1["profiles"].items():
        exported, stats = export_policy(spans, POLICY_V1, profile=profile)
        rows.append([profile, info["where"]] + [stats[a] for a in POLICY_V1["actions"]] + [f"{size(exported):,}"])
        unknown = {k: n for k, n in stats.items() if k.startswith("unknown field")}
    show.table(rows, headers=["profile", "meant for"] + POLICY_V1["actions"] + ["bytes out"])
    show.value("fields with no rule", f"{unknown} -> dropped and counted, in every profile")
    show.note("Someone added customer_note to the run span last sprint and told nobody. The naive exporter "
              "and the regex patch shipped it. Here it stays in the process, and the counter asks for a decision.")
    # WHICH PROFILE? The environment picks dev or prod. The tenant can only make
    # it stricter. The decision is made per span, inside the exporter.
    cases = [("dev", "retail"), ("prod", "retail"), ("prod", "harbour-couriers"),
             ("dev", "harbour-couriers"), ("prod", None), ("prod", "new-fleet-not-in-the-table")]
    show.table([[env, tenant, resolve_profile(env, tenant)] for env, tenant in cases],
               headers=["process runs in", "span's tenant", "profile applied"])

    # ------------------------------------------------------------------ 5 --
    show.step("5. The leak scan: a belief becomes a test")
    show.say("""
        The scan runs on the exporter's output and compares it with the raw spans, which
        only the process itself has. Three detectors: pieces of raw content, the personal
        values on file, and patterns. The first rows scan all spans under each exporter.
        The last two rows are production as deployed, split by the profile that applied.
    """)
    ordinary = [s for s in spans if not TENANTS[s["tenant"]]["strict"]]
    headers = ["what was exported", "spans", "with raw content", "personal values", "pattern hits",
               "bytes", "verdict"]
    table = [scan_row("ship everything", export_naive(spans), sources)[0],
             scan_row("regex patch", export_regex_patch(spans), sources)[0],
             scan_row("dev profile on production data", export_policy(spans, POLICY_V1, profile="dev")[0], sources)[0]]
    prod_row, prod_where = scan_row("prod v1, ordinary tenants", export_policy(ordinary, POLICY_V1)[0], sources)
    zdr_row, zdr_where = scan_row("zdr v1, strict tenant", export_policy(strict_spans, POLICY_V1)[0], sources)
    show.table(table + [prod_row, zdr_row], headers=headers)
    show.table([[key, label, n] for (key, label), n in sorted((prod_where + zdr_where).items())],
               headers=["exported attribute (v1, as deployed)", "what the scan found in it", "spans"])
    show.note(f"Ship everything: raw content is flagged in {table[0][2]} of {table[0][1]} spans, yet none was "
              "clean. The failed lookup of tr-0005 passes because its only content is a 7-character booking "
              "reference, under the scan's floor. A scan undercounts: the allowlist is the control, the scan its test.")
    show.say("""
        Version 1 looked careful and still leaks, through two fields that everybody called
        metadata. http_path is a URL with the customer's email in it. error_message is text
        our own tool wrote around a rider's name, and redaction removed only the email. The
        dev row shows why that profile must never see production data. The fix is a change
        to the policy, not to the scanner.
    """)
    # VERSION 2. route already says which endpoint was called and error_type what
    # went wrong. Drop the two free-text fields where a promise depends on it.
    policy = json.loads(json.dumps(POLICY_V1))
    policy["fields"]["http_path"].update(dev="drop", prod="drop", zdr="drop")
    policy["fields"]["error_message"].update(zdr="drop")
    prod_out, _ = export_policy(ordinary, policy)
    strict_out, _ = export_policy(strict_spans, policy)
    sampled_out, _ = export_policy(ordinary, policy, content_sampled={s["trace_id"] for s in ordinary})
    table = [scan_row("prod v2, ordinary tenants", prod_out, sources)[0],
             scan_row("zdr v2, strict tenant (live reply included)", strict_out, sources)[0],
             scan_row("zdr v2, only the calls with a thinking block",
                      [s for s in strict_out if "thinking_tokens" in s], sources)[0],
             scan_row("prod v2, content-sampled traces", sampled_out, sources)[0]]
    show.table(table, headers=headers)
    strict_clean = table[1][-1] == "clean"
    show.note("The last row is step 8's sampled content path: redacted text is still content and "
              "still names people. It is for ordinary tenants only, in small amounts, for a short time.")
    show.note("Run the scan in the build, and on a sample of live exports before they leave the process.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Debugging the strict tenant with metadata only")
    show.data(next(s for s in strict_out if s["span_id"] == "tr-0005.3"),
              "the failed tool call of tr-0005, as the strict profile exports it")
    findings = diagnose(strict_out)
    show.table(findings, headers=["finding", "trace", "span", "evidence (no content involved)"])
    prompts = {s["system_prompt.sha"] for s in strict_out if s["kind"] == "model"}
    show.say(f"""
        {len(findings)} findings, and none of them needed a word of what the riders wrote.
        Sizes, stop reasons and status fields show WHERE a run went wrong. The keyed hashes
        add "the same as" and "different from": the same question twice, a corrected
        argument. They also show {len(prompts)} different system prompts under the single
        label {REC['prompt_version']}: a label says what was deployed, a hash says what was sent.
    """)
    # THINKING WITHOUT ITS TEXT. The current models return an empty thinking text
    # unless the request asks for display "summarized" (lesson 1.3). So an empty
    # text does not mean "did not think". The token count does not depend on the
    # display setting, and thinking counts toward max_tokens, so read the count
    # next to output_tokens, max_tokens and stop_reason.
    thought = [s for s in strict_out if "thinking_tokens" in s]
    show.table([[s["span_id"], s["thinking_tokens"], s["output_tokens"],
                 f"{100 * s['thinking_tokens'] / s['output_tokens']:.0f}%", s["max_tokens"], s["stop_reason"],
                 s["thinking_text.chars"]] for s in thought],
               headers=["model call", "thinking tokens", "of output tokens", "share", "max_tokens",
                        "stop_reason", "thinking_text.chars"])
    show.note("tr-0002 spent most of its limit on thinking before the reply ran out of room: raise max_tokens or "
              "lower the effort. tr-0006 ran with the thinking display omitted: 0 characters of text, and it thought "
              "all the same. The signal is the token share next to the limit, not the text.")
    # A MODEL CAN READ METADATA TOO. The spans of one trace go to the model as
    # they were exported. Before sending, the prompt goes through the same
    # scan: a diagnostic prompt is one more place where content could travel.
    causes = REC["diagnosis"]["causes"]
    trace = [s for s in strict_out if s["trace_id"] == "tr-0005"]
    question = ("These are the exported spans of one service desk request. Content was never recorded: "
                "you see ids, sizes, keyed hashes and status fields only.\n" + json.dumps(trace, indent=1)
                + f"\nWhich span failed, and what is the most likely cause? Causes: {', '.join(causes)}.\n"
                'Answer with JSON only: {"failed_span": "<span_id>", "cause": "<one cause>"}')
    all_windows = set().union(*(windows_of(s) for s in spans))
    prompt_scan = scan_strings([question], all_windows)
    show.value("scan of the prompt", f"raw content {prompt_scan[0]}, personal values {prompt_scan[1]}, "
               f"pattern hits {prompt_scan[2]}")
    verdict = chat([{"role": "user", "content": question}], max_tokens=200,
                   system="You read telemetry of a support assistant and name the failing step. JSON only.",
                   offline=REC["diagnosis"]["recorded_reply"])
    answer = parse_diagnosis(verdict.text, {s["span_id"] for s in trace}, causes)
    rule = next(f for f in findings if f[1] == "tr-0005")
    if answer is None:
        show.note(f"The {current_provider()} model's answer was not usable JSON with a known span and cause. "
                  f"The rule's finding stands: {rule[0]} at {rule[2]}.")
    else:
        agrees = (answer["cause"], answer["failed_span"]) == (rule[0], rule[2])
        show.value("model says", f"{answer['cause']} at {answer['failed_span']} "
                   f"({'the same as' if agrees else 'not the same as'} the rule)")
    show.note("What metadata cannot say: WHAT the cut-off reply of tr-0002 was missing. That needs "
              "the text, and the text needs an exception.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Break-glass: content for one problem, with consent, expiry and audit")
    audit, vault_sizes = run_break_glass(runs, POLICY_V1["grants"])
    show.table([[e["seq"], e["tick"], e["event"], e["grant"], e["actor"], e["detail"]] for e in audit],
               headers=["#", "tick", "event", "grant", "by", "detail"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    audit_text = "\n".join(json.dumps(entry, ensure_ascii=False) for entry in audit) + "\n"
    (OUTPUT / "break_glass_audit.jsonl").write_text(audit_text, encoding="utf-8")
    audit_scan = scan_strings([audit_text], all_windows)
    captures = sum(1 for e in audit if e["event"] == "captured")
    show.value("vault records", f"tick 20: {vault_sizes[20]}, tick 90: {vault_sizes[90]}, "
               f"tick 100: {vault_sizes[100]} (deleted on schedule)")
    show.value("scan of the audit log", f"raw content {audit_scan[0]}, personal values {audit_scan[1]}, "
               f"pattern hits {audit_scan[2]} (file: .lab_output/lesson_11_2/)")
    show.say(f"""
        Two requests were refused before any content moved: one person cannot approve
        their own request, and for the strict tenant the grant must point at the
        customer's consent (clause A4). The third grant captured {captures} runs into a
        vault the workshop owns, refused the rest, expired, and its content was deleted.
        The trace backend never saw any of it. The captured reply of tr-0002 ends with
        "...{runs[1]['reply'][-28:]}": the sentence stops in the middle, which is what the
        rider reported. This grant also names thinking_text, and the captured summary
        holds the day the reply never reached. It exists only because that call asked for
        summarized thinking: with the display omitted, as in tr-0006, no grant could
        capture a text the API did not send. The audit log records who, why and how much, and never the text
        (lesson 15.6 makes such a log tamper-evident).
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Sampling: all of the metadata, a little of the content")
    traffic = POLICY_V1["traffic"]
    per_day, rate = traffic["requests_per_day"], POLICY_V1["profiles"]["prod"]["content_sample_rate"]
    rng = random.Random(112)
    tenants = rng.choices(list(traffic["tenant_share"]), weights=list(traffic["tenant_share"].values()), k=per_day)
    day = [(f"day1-{i:05d}", tenant) for i, tenant in enumerate(tenants)]
    eligible = [trace for trace, tenant in day if not TENANTS[tenant]["strict"]]
    picked = [trace for trace in eligible if sampled(trace, rate)]
    # Sizes per trace are taken from this lesson's own exports, so the ratio is
    # real for these spans. The traffic volume is a setting of the scenario.
    meta_bytes = (size(prod_out) + size(strict_out)) / len(runs)
    full_bytes = size(export_naive(spans)) / len(runs)
    sampled_bytes = size(sampled_out) / len({s["trace_id"] for s in ordinary})
    keep_days = POLICY_V1["profiles"]["prod"]["retention_days"]
    show.table([
        ["ship everything", "100%", "100%", f"{per_day * full_bytes / 1e6:.1f}",
         f"{per_day * backend['retention_days']:,}", f"{backend['retention_days']} days"],
        ["policy, as deployed", "100%", f"{100 * rate:.0f}% of ordinary tenants, redacted",
         f"{(per_day * meta_bytes + len(picked) * (sampled_bytes - meta_bytes)) / 1e6:.1f}",
         f"{len(picked) * keep_days:,}", f"{keep_days} days"],
        ["strict tenant alone", "100%", "0% (break-glass only)", "-", "0", "none"],
    ], headers=["design", "metadata", "content", "MB per day (simulated)", "traces with content at rest", "kept for"])
    show.say(f"""
        Every count, rate and alert depends on metadata, and its size does not grow with
        the conversation, so it is kept for every request (lessons 11.4 and 11.6). Content
        grows with every turn and tool result, it is the risky part, and you read it one
        trace at a time, so a small share is enough. Here {len(picked)} of {len(eligible):,}
        eligible traces were picked (expected {rate * len(eligible):.0f}, give or take
        {(len(eligible) * rate * (1 - rate)) ** 0.5:.0f}). What matters for
        risk is the fifth column: how many traces with someone's words in them exist at
        any moment. That is rate x volume x retention.
    """)
    # SAMPLE BY TRACE, NOT BY SPAN. If every span rolls its own dice, a trace of
    # four spans is complete with probability rate ** 4.
    by_span = [sum(sampled(f"{trace}.{k}", rate) for k in range(1, 5)) for trace in eligible]
    show.value("sampling by trace", f"{len(picked)} complete traces")
    show.value("sampling by span", f"{sum(1 for n in by_span if n == 4)} complete traces and "
               f"{sum(1 for n in by_span if 0 < n < 4):,} fragments (chance of a complete one: {rate ** 4:.7f})")
    # HOW MUCH IS ENOUGH? To collect k examples of a failure that happens in a
    # share f of requests, within d days: rate >= k / (eligible per day x f x d).
    failure = traffic["failure_class"]
    needed = failure["examples_needed"] / (len(eligible) * failure["share_of_requests"] * failure["within_days"])
    got = len(picked) * failure["share_of_requests"] * failure["within_days"]
    show.value("rate needed", f"{100 * needed:.1f}% to see {failure['examples_needed']} examples of "
               f"'{failure['name']}' in {failure['within_days']} days; at {100 * rate:.0f}% expect {got:.0f}")
    show.note(f"{per_day - len(eligible):,} of {per_day:,} requests belong to the strict tenant and are never "
              "sampled. Anything learned from sampled content says nothing about that tenant (lesson 13.5).")

    # ------------------------------------------------------------------ 9 --
    show.step("9. The rule for a field nobody has decided about yet")
    show.say("""
        A new attribute arrives with every feature. Four questions settle it: who wrote
        the value, is the set of values bounded, can it identify a person, and what do you
        need from it later (the value, equality, the size, or nothing).
    """)
    show.table([[f["name"], f["written_by"], "yes" if f["bounded"] else "no",
                 "yes" if f["identifies_person"] else "no", f["need"], *decide(f).values()]
                for f in POLICY_V1["new_fields"]],
               headers=["new field", "written by", "bounded", "identifies a person", "needed for", *PROFILES])
    # The same rule, asked about the three fields of this lesson's story.
    asked = POLICY_V1["story_fields"]
    agree = sum(decide(f) == {p: policy["fields"][f["name"]][p] for p in PROFILES} for f in asked)
    show.note(f"Asked about http_path, error_message and user_text, the rule gives the patched policy "
              f"of step 5 for {agree} of {len(asked)}. Had it been asked first, version 1 would not have leaked.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same decisions in Claude's products")
    show.say("""
        Zero data retention (ZDR) is an arrangement with Anthropic. The documentation says
        that under it Anthropic does not store prompts or responses at rest after the API
        response is returned. It also lists what stays outside. (The page now calls this
        arrangement Legacy ZDR and describes a second, beta arrangement, Enterprise
        Frontier Safeguards. Read the page for your own contract; this is a summary.)
    """)
    show.table([
        ["Messages API and token counting, eligible features", "covered"],
        ["Marked No: batches, Files API, code execution, MCP connector ...",
         "outside; do not rely on the API to block them"],
        ["Claude Managed Agents sessions (not self-hosted)", "outside: transcripts stay until you delete them"],
        ["Claude Code with API keys of a Commercial organization", "covered, except usage statistics with metrics on"],
        ["Claude Console, including the playground", "outside"],
        ["Covered Models (the Claude Fable and Mythos 5.x models)", "need 30-day retention unless authorized"],
        ["Flagged content, and what the law requires", "may be retained; flagged content up to 2 years"],
        ["Third-party tools and YOUR telemetry backend", "outside: held by the service you chose, under its rules"],
    ], headers=["what", "under a ZDR arrangement, per the data retention page"])
    # A REQUEST CHECK YOU CAN RUN IN YOUR TESTS. Four request bodies are
    # checked against the table. Nothing is sent.
    desk_request = claude_request(
        [{"role": "user", "content": "Is my cargo bike ready?"}], system=SYSTEM, model=DESK_MODEL, max_tokens=300,
        output_schema={"type": "object", "properties": {"ready": {"type": "boolean"}},
                       "required": ["ready"], "additionalProperties": False})
    checks = [{"label": "desk reply with a JSON schema", "endpoint": "/v1/messages", "body": desk_request}]
    for check in checks + POLICY_V1["requests_to_check"]:     # three more request bodies are in the data file
        show.value("request", f"{check['label']}: POST {check['endpoint']}")
        for finding in zdr_lint(check["endpoint"], check["body"]):
            show.note(finding)
    show.note("Telemetry is the second half. Each surface has content switches, and the documentation "
              "lists them as off until you set them:")
    show.table([
        ["API tracing (beta), SDK", "traces.content_mode", "metadata_only", "content"],
        ["API tracing (beta), destination", '"traces": {"content_mode": ...}', "metadata_only", "content"],
        ["Claude Code, Agent SDK", "OTEL_LOG_USER_PROMPTS", "off: prompt_length only", "1: prompt text"],
        ["Claude Code, Agent SDK", "OTEL_LOG_ASSISTANT_RESPONSES", "unset: follows the row above", "1: reply text"],
        ["Claude Code, Agent SDK", "OTEL_LOG_TOOL_DETAILS", "off", "1: commands, paths, tool input"],
        ["Claude Code, Agent SDK", "OTEL_LOG_TOOL_CONTENT", "off", "1: tool output on trace spans"],
        ["Claude Code, Agent SDK", "OTEL_LOG_RAW_API_BODIES", "off", "1 or file:<dir>: raw API bodies"],
    ], headers=["surface", "switch", "default", "set to capture content"])
    show.data({
        "managed settings for Claude Code on the strict profile": {"env": {
            "CLAUDE_CODE_ENABLE_TELEMETRY": "1", "OTEL_METRICS_EXPORTER": "otlp", "OTEL_LOGS_EXPORTER": "otlp",
            "OTEL_EXPORTER_OTLP_PROTOCOL": "http/protobuf",
            "OTEL_EXPORTER_OTLP_ENDPOINT": "https://collector.spoke-sprocket.example:4318",
            "OTEL_LOG_USER_PROMPTS": "0", "OTEL_LOG_ASSISTANT_RESPONSES": "0", "OTEL_LOG_TOOL_DETAILS": "0",
            "OTEL_LOG_TOOL_CONTENT": "0", "OTEL_LOG_RAW_API_BODIES": "0",
            "OTEL_METRICS_INCLUDE_ACCOUNT_UUID": "false"}},
        "body of POST /v1/organizations/telemetry_destinations (beta header telemetry-destinations-2026-08-11)": {
            "endpoint_url": "https://collector.spoke-sprocket.example/otlp",
            "headers": {"authorization": "Bearer MADE-UP-COLLECTOR-TOKEN"},
            "traces": {"content_mode": "metadata_only"}, "workspaces": {"type": "all"}},
    }, "shown, not sent: the strict choices written down")
    for line in (
        "The span reference tags the attributes that exist only in content mode with 'Content'. "
        "Among them are gen_ai.system_instructions, gen_ai.input.messages, gen_ai.output.messages, "
        "gen_ai.tool.call.arguments and anthropic.tool_result.content: the fields this lesson's "
        "policy classed as content. The list is longer: gen_ai.request.stop_sequences has the tag too. "
        "ZDR does not choose the mode for you: the docs say full content stays available under it.",
        "Thinking follows the same split there. The token count is gen_ai.usage.reasoning.output_tokens. In "
        "content mode a thinking block becomes a message part of type reasoning, without its signature. Claude "
        "Code redacts thinking from the raw API bodies whatever the switches below say.",
        "Ids need care too. The SDK's conversation_id is exported in both modes, so the docs say to "
        "keep personal data out of it, and user.id must be opaque: the API drops one that holds an email.",
        "Claude Code adds user.email to telemetry when you sign in with OAuth, and it keeps local "
        "transcripts in plaintext under ~/.claude/projects/ for 30 days by default (cleanupPeriodDays). "
        "Both are yours to filter or shorten.",
        "A repository's own .claude/settings.json cannot switch these exporter variables on: Claude "
        "Code ignores them there, so content capture is decided in managed, user or shell settings.",
        "So the managed block above pins all five content switches to 0. Managed settings rank "
        "highest, and an env value in a settings file overwrites the same variable from the shell, so "
        "a developer who sets 1 in user settings or in a shell changes nothing. A switch left unset "
        "could still be turned on there. (The settings reference names an exception: for a session "
        "started by the Desktop app or a self-hosted runner, the environment it builds comes first.)",
        "Claude Code on Claude for Enterprise has its own ZDR offering. Under it some features are "
        "switched off at the backend, among them cloud sessions, Remote Control and /feedback.",
    ):
        show.note(line)

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure in your own system")
    refused = sum(1 for e in audit if e["event"] in ("grant_refused", "capture_refused"))
    show.table([
        ["leak-scan verdict, strict exports", "clean" if strict_clean else "LEAKS", "clean, or no release"],
        ["fields dropped for having no rule", sum(unknown.values()), "0 after triage; each is a decision owed"],
        ["spans exported per profile", dict(Counter(s["capture.profile"] for s in prod_out + strict_out)),
         "strict share matches the strict tenants' traffic"],
        ["traces with content at rest", f"{len(picked) * keep_days:,} (simulated)", "rate x volume x retention"],
        ["break-glass", f"{captures} captures, {refused} refusals, vault now {vault_sizes[100]}",
         "every grant expired, every capture deleted on time"],
        ["located from metadata alone", f"{len(findings)} findings, 1 needed the text",
         "fewer need break-glass as metadata improves"],
    ], headers=["measure", "this run", "what good looks like"])

    show.takeaways([
        "Telemetry is a second copy of your data. A promise about prompts, replies and tool "
        "results has to be kept by the exporter too, inside the process, before the network.",
        "Decide per field with an allowlist: keep labels and numbers, hash what you only compare, "
        "drop what nobody reads. Truncation limits size and redaction removes shapes; neither "
        "makes text safe to keep.",
        "Prove it with a scan that knows the raw content, and expect it to find leaks in "
        "'metadata': a URL with an email in it, an error message around a name.",
        "Sizes, stop reasons, status, the thinking-token share and keyed hashes locate most problems. "
        "Thinking text is content and its signature is never logged. For the rest use a "
        "break-glass grant: two people, the customer's consent, a limit, an expiry, a deletion "
        "date, and an audit log without content.",
        "Keep all of the metadata and sample the content, by trace, at the rate the question "
        "needs. Exposure is rate x volume x retention.",
        "A ZDR arrangement covers what Anthropic stores for eligible features. Features outside "
        "it and your own telemetry backend are your responsibility, and the content switches in "
        "Claude's telemetry stay off until you turn them on.",
    ])

    # TRY THIS
    # --------
    # 1. In data/02_capture_policy.json set "error_message" to "keep" for zdr
    #    and rerun: which rows of step 5 change, and which clause is broken?
    # 2. In the "fields" of the policy file add "customer_note": {"class": "content",
    #    "dev": "truncate", "prod": "hash", "zdr": "hash"}. The counter of step 4
    #    becomes empty and step 11 shows 0. Does the scan stay clean?
    # 3. Change HASH_KEY and HASH_KEY_ID (to "k2") and rerun. Step 6 still finds the
    #    repeated question inside this run, but the hashes now start with k2 and
    #    match none from the earlier run: a key rotation ends joins across its date.
    # 4. In the "grants" list, give G-3 "max_captures": 4 and "capture_until":
    #    55. Predict the audit log of step 7 before you run it.


if __name__ == "__main__":
    run_lesson(main)
