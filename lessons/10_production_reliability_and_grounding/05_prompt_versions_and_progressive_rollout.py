"""
Lesson 10.5: Prompt versions and progressive roll-out - canary, health checks and automatic rollback

WHAT YOU WILL LEARN
-------------------
* How to treat a prompt as a deployed artefact (version, hash, owner, an
  evaluation result attached), and why a release is a BUNDLE that pins the
  prompt, the model ID, the tool versions and the request settings together.
* How to send a small, sticky share of conversations to a new bundle, and
  which signals in live replies say whether it is healthy: error rate,
  stop-reason mix, refusals, format-valid rate, latency and cost per task.
* How a stage table (1%, 10%, 50%, 100%) moves forward on its own and rolls
  back on its own, and what such a guard can and cannot see at each stage.
* How to find configuration drift between environments and platforms, and
  what a gateway in front of the model must pass through unchanged.

WHY IT MATTERS
--------------
An offline evaluation answers "is the new prompt right on the cases we thought
of?". Live traffic contains the cases nobody thought of. A prompt edit that
passed 40 of 40 evaluation cases can still cut off long replies, and if it goes to
all customers at once the first alarm is a person looking at a full queue forty
minutes later. A progressive roll-out makes that a small, measured exposure: a
few conversations first, the same health numbers for old and new side by side,
and a rule that takes the new version away without waiting for anybody. It only
works when "the new version" is one named thing that can be put back.

HOW TO RUN
----------
    python run.py 10.5                    step 2 asks your local model six short questions
    python run.py 10.5 --offline          scripted replies, the same output every run
    python run.py 10.5 --provider claude  step 2 makes six small calls to the pinned model

Steps 3 to 7 run on a traffic simulator with INVENTED failure rates (they measure
no model). Steps 8 to 10 read files and print request shapes; nothing is sent.

WORDS USED
----------
bundle      everything that decides behaviour, pinned as one release (prompt,
            model ID, request settings, tool versions) under one fingerprint.
canary      the small share of traffic that gets the new bundle first. The rest,
            still on the current bundle, is the control.
sticky      an assignment that depends only on the conversation, not on the request.
stage       one step of the roll-out: a share of traffic and a sample to collect.
guard       a rule on one health metric that can stop the roll-out.
margin      the smallest gap between two rates that matters to the business.
noise       two standard errors of that gap: what luck alone can produce at
            this sample size.
fast trip   a rollback on a handful of requests when one metric is at a
            catastrophic level, without waiting for the stage's sample.
p95         the latency that 95 of 100 replies beat.
rollback    setting the canary share to 0: all traffic is on the previous bundle again.
parity      two environments resolve to the same configuration where it matters.
drift       a difference between two environments that nobody decided.
gateway     a proxy your organisation runs between its applications and the
            model provider: one place for keys, limits, logs and routing.
alias       a short name that is re-pointed to another model over time.
"""

import hashlib
import json
import math
import random
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import chat, current_provider, estimate_tokens, pricing, run_lesson, show  # noqa: E402

# SOURCES (read on 2026-12-13; the product facts in this lesson come from these pages)
# -------
# https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
# https://platform.claude.com/docs/en/about-claude/model-deprecations
# https://platform.claude.com/docs/en/models/overview
# https://platform.claude.com/docs/en/api/models/retrieve
# https://platform.claude.com/docs/en/api/versioning
# https://platform.claude.com/docs/en/api/beta-headers
# https://platform.claude.com/docs/en/api/errors
# https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
# https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching
# https://platform.claude.com/docs/en/build-with-claude/claude-on-amazon-bedrock-legacy
# https://platform.claude.com/docs/en/managed-agents/agent-setup
# https://platform.claude.com/docs/en/managed-agents/sessions
# https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/python
# https://code.claude.com/docs/en/model-config
# https://code.claude.com/docs/en/gateways
# https://code.claude.com/docs/en/llm-gateway
# https://code.claude.com/docs/en/llm-gateway-connect
# https://code.claude.com/docs/en/llm-gateway-rollout
# https://code.claude.com/docs/en/llm-gateway-protocol
# https://code.claude.com/docs/en/settings-reference

DATA = Path(__file__).resolve().parent / "data"
SEED = 11                                         # every simulated number follows from this
CONTROL = "r41"                                   # the bundle that is live today

# The reply format of the desk assistant. A reply the back office cannot parse
# reaches the customer as an apology, so "format valid" is this product's task success.
INTENTS = ("question", "booking", "quote", "other")
DESK_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["intent", "reply", "needs_human"],
    "properties": {"intent": {"type": "string", "enum": list(INTENTS)},
                   "reply": {"type": "string"}, "needs_human": {"type": "boolean"}},
}


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def short(value, limit=14):
    text = str(value)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---- Bundles (step 1) and sticky assignment (step 4) ----

def fingerprint(bundle, keys):
    """One hash for everything the bundle pins. The JSON is written in a fixed
    form (sorted keys, no spaces), so the same content always gives the same hash."""
    pins = {key: bundle[key] for key in keys}
    return sha256_text(json.dumps(pins, sort_keys=True, separators=(",", ":")))


def lint_bundle(bundle, versions, release):
    """Reasons this bundle may not be released. An empty list means: go on."""
    problems = []
    # lab/pricing.py stands in for the list of approved full model IDs: no alias, no nickname.
    if bundle["model"] not in pricing.MODELS:
        problems.append(f"'{bundle['model']}' is not a full model ID (a short name can be re-pointed)")
    version = versions.get(bundle["prompt"]["version"])
    if version is None or sha256_text(version["text"]) != bundle["prompt"]["sha256"]:
        problems.append("prompt hash does not match the registry text")
    elif version["eval"]["bundle_fingerprint"] != fingerprint(bundle, release["pinned_keys"]):
        problems.append("the attached eval was run on a different bundle")
    elif version["eval"]["passed"] / version["eval"]["cases"] < release["pass_bar"]:
        problems.append("the attached eval is below the bar")
    if not bundle.get("previous"):
        problems.append("no rollback target named")
    return problems


def flatten(value, prefix=""):
    """{'request': {'max_tokens': 160}} -> {'request.max_tokens': 160}; a list gives one key per item."""
    if isinstance(value, dict):
        flat = {}
        for key, inner in value.items():
            flat.update(flatten(inner, f"{prefix}.{key}" if prefix else key))
        return flat
    if isinstance(value, list):
        return {f"{prefix}:{item}": "present" for item in value}
    return {prefix: value}


def changed(old, new, keys):
    """Every listed value that differs: [(path, old value, new value), ...]."""
    a, b = flatten({k: old[k] for k in keys if k in old}), flatten({k: new[k] for k in keys if k in new})
    return [(path, a.get(path, "absent"), b.get(path, "absent"))
            for path in sorted(set(a) | set(b)) if a.get(path) != b.get(path)]


def bucket(conversation_id, salt):
    """A stable number from 0 to 9,999 for this conversation in this roll-out.
    sha256, not Python's hash(), which changes from one process to the next: two
    servers must agree. 10,000 buckets allow a 0.5% stage. The salt names the roll-out."""
    return int(sha256_text(f"{salt}:{conversation_id}")[:8], 16) % 10_000


def in_canary(conversation_id, salt, percent):
    return bucket(conversation_id, salt) < percent * 100


def rollout_salt(policy, bundle_id):
    """The salt of ONE roll-out: the policy's prefix plus the candidate's ID, so
    that every candidate shuffles the buckets its own way (step 4 says why)."""
    return f"{policy['salt_prefix']}:{bundle_id}"


# ---- Health rows, health metrics, guards and the roll-out controller (steps 2 to 7) ----

def parse_desk_reply(text):
    """The desk reply as a dict, or None when it is not usable. Never raises:
    a cut-off reply, prose around the JSON or a wrong key all end in None."""
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    usable = (data.get("intent") in INTENTS and isinstance(data.get("reply"), str)
              and data["reply"].strip() and isinstance(data.get("needs_human"), bool))
    return data if usable else None


def observe(reply, bundle):
    """ONE HEALTH ROW FROM ONE REPLY: why it stopped, what it used, whether the
    application could use it. Nothing here asks a second model for an opinion."""
    usage = reply.usage or {}
    tokens_in, tokens_out = usage.get("input_tokens", 0) or 0, usage.get("output_tokens", 0) or 0
    return {"status": reply.stop_reason,
            "valid": reply.stop_reason == "end_turn" and parse_desk_reply(reply.text) is not None,
            "input_tokens": tokens_in, "output_tokens": tokens_out, "seconds": reply.seconds,
            "cost": pricing.cost_usd(bundle["model"], input_tokens=tokens_in, output_tokens=tokens_out)}


def simulate_request(bundle, sim, segment, rng):
    """A made-up health row for one request, drawn from the bundle's profile of
    invented outcome chances. Same keys as observe(), so health() takes both."""
    profile = sim["profiles"][bundle["id"]]
    cap = bundle["request"]["max_tokens"]
    tokens_in = bundle["prompt_tokens"] + sim["tools_and_schema_tokens"] + sim["message_tokens"][segment]
    if rng.random() < profile["error"]:
        # No reply at all (an error that outlived the retries of lesson 2.5).
        return {"status": "error", "valid": False, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0, "cost": 0.0}
    if rng.random() < profile["refusal"]:
        status, tokens_out, valid = "refusal", 0, False
    elif rng.random() < profile["truncated"][segment]:
        status, tokens_out, valid = "max_tokens", cap, False       # cut off: the JSON never closes
    else:
        mean = profile["out_tokens"][segment]
        status, tokens_out = "end_turn", min(cap, max(10, round(rng.gauss(mean, 0.15 * mean))))
        valid = rng.random() >= profile["invalid"]
    # The simulator bills nothing for a refusal. Whether a real one is billed
    # depends on its category (see the refusals page in SOURCES).
    cost = 0.0 if status == "refusal" else pricing.cost_usd(
        bundle["model"], input_tokens=tokens_in, output_tokens=tokens_out)
    return {"status": status, "valid": valid, "input_tokens": tokens_in, "output_tokens": tokens_out,
            "seconds": (0.4 + 0.012 * tokens_out) * rng.uniform(0.8, 1.6), "cost": cost}


def pick_segment(sim, rng):
    return rng.choices(list(sim["segments"]), weights=list(sim["segments"].values()))[0]


def traffic(bundle, sim, count, rng):
    return [simulate_request(bundle, sim, pick_segment(sim, rng), rng) for _ in range(count)]


def health(rows):
    """The health metrics of a set of rows. Each rate names its denominator:
    errors are counted over REQUESTS, the other three over REPLIES."""
    replies = [r for r in rows if r["status"] != "error"]
    answered = max(1, len(replies))
    valid = sum(1 for r in rows if r["valid"])
    seconds = sorted(r["seconds"] for r in replies) or [0.0]
    return {
        "n": len(rows), "replies": len(replies), "failed": len(rows) - valid,
        "error_rate": (len(rows) - len(replies)) / max(1, len(rows)),
        "invalid_rate": 1 - valid / answered,
        "truncated_share": sum(1 for r in replies if r["status"] == "max_tokens") / answered,
        "refusal_share": sum(1 for r in replies if r["status"] == "refusal") / answered,
        "p95_seconds": seconds[min(len(seconds) - 1, int(0.95 * len(seconds)))],
        # The whole bill over the usable replies: a failed reply is still paid for. None = none usable.
        "cost_per_task": sum(r["cost"] for r in rows) / valid if valid else None,
    }


def metric_text(name, value):
    if value is None:
        return "n/a"
    return {"p95_seconds": f"{value:.1f} s", "cost_per_task": f"${value:.5f}"}.get(name, pct(value))


def judge(cand, ctrl, guards):
    """Compare the candidate's health with the control's, one guard at a time.
    A RATE guard is breached when the gap is BOTH larger than the margin (big
    enough to matter) AND larger than the noise (two standard errors of the
    difference of two proportions, so probably not luck).
    A RATIO guard is breached when candidate / control is over the limit."""
    findings = []
    for guard in guards:
        name = guard["metric"]
        c, k = cand[name], ctrl[name]
        if guard["kind"] == "rate":
            size = "n" if name == "error_rate" else "replies"
            gap = c - k
            noise = 2 * math.sqrt(c * (1 - c) / max(1, cand[size]) + k * (1 - k) / max(1, ctrl[size]))
            breach = gap > guard["margin"] and gap > noise
            detail = f"gap {100 * gap:+.1f} pts (margin {100 * guard['margin']:.1f}, noise {100 * noise:.1f})"
        elif c is None or not k:
            breach, detail = c is None, "no usable reply to divide by"
        else:
            breach, detail = c / k > guard["limit"], f"x{c / k:.2f} of control (limit x{guard['limit']})"
        findings.append({"metric": name, "cand": c, "ctrl": k, "detail": detail,
                         "breach": breach, "action": guard["action"]})
    return findings


def run_rollout(candidate, control, policy, stages, seed, reference):
    """Drive one roll-out through its stages on simulated traffic.
    Each tick the traffic is split by the sticky bucket. Two checks run:
      * FAST TRIP, every tick: a catastrophic level on a handful of requests
        ends the roll-out at once, without waiting for the sample.
      * STAGE DECISION, once the stage has its sample and soak time: judge()
        against the control traffic of the SAME minutes, so that a busy hour
        hits both arms alike. Rollback, hold for a person, or the next stage.
    `reference` (the last healthy control window) judges a stage that has no
    control arm of its own (100%)."""
    sim, rng, salt = policy["simulator"], random.Random(seed), rollout_salt(policy, candidate["id"])
    minutes, serial, exposed, failed = 0, 0, 0, 0
    events, outcome, findings, last_control = [], None, [], reference
    for stage in stages:
        share, cand_rows, ctrl_rows, ticks = stage["percent"], [], [], 0
        events.append([minutes, f"{share}%", 0, "stage starts"])
        while outcome is None:
            ticks += 1
            minutes += policy["tick_minutes"]
            for _ in range(policy["requests_per_tick"]):
                serial += 1
                segment = pick_segment(sim, rng)
                if in_canary(f"conv-{seed}-{serial}", salt, share):
                    cand_rows.append(simulate_request(candidate, sim, segment, rng))
                else:
                    ctrl_rows.append(simulate_request(control, sim, segment, rng))
            if not cand_rows:
                continue
            cand = health(cand_rows)
            tripped = [g for g in policy["guards"] if "fast_trip" in g and cand["n"] >= policy["fast_min"]
                       and cand[g["metric"]] >= g["fast_trip"]]
            if tripped:
                outcome = "rolled back"
                reason = ", ".join(f"{g['metric']} {pct(cand[g['metric']])} >= {pct(g['fast_trip'], 0)}" for g in tripped)
                events.append([minutes, f"{share}%", cand["n"], "FAST TRIP, rolled back: " + reason])
            elif cand["n"] >= stage["min_sample"] and ticks >= stage["min_ticks"]:
                findings = judge(cand, health(ctrl_rows or last_control), policy["guards"])
                breaches = [f for f in findings if f["breach"]]
                if any(f["action"] == "rollback" for f in breaches):
                    outcome = "rolled back"
                    events.append([minutes, f"{share}%", cand["n"], "ROLLED BACK: " + ", ".join(
                        f["metric"] for f in breaches if f["action"] == "rollback")])
                elif breaches:
                    outcome = "held"
                    events.append([minutes, f"{share}%", cand["n"], "HELD for a person: " + ", ".join(
                        f"{f['metric']} {f['detail']}" for f in breaches)])
                else:
                    last = stage is stages[-1]
                    events.append([minutes, f"{share}%", cand["n"],
                                   "PROMOTED: every guard inside its limit" if last else "advance: no guard breached"])
                    outcome = "promoted" if last else None
                    break
        exposed += len(cand_rows)
        failed += sum(1 for r in cand_rows if not r["valid"])
        last_control = ctrl_rows or last_control
        if outcome:
            break
    return {"outcome": outcome, "stage": share, "minutes": minutes, "exposed": exposed,
            "failed": failed, "events": events, "findings": findings}


def true_invalid_rate(profile, sim):
    """The invalid rate the simulator produces in the long run, worked out from
    its profile. Only a simulator knows this; real traffic never tells."""
    complete = sum(share * (profile["truncated"][seg] + (1 - profile["truncated"][seg]) * profile["invalid"])
                   for seg, share in sim["segments"].items())
    return profile["refusal"] + (1 - profile["refusal"]) * complete


def binomial(n, p, rng):
    """How many of n tries succeed when each succeeds with chance p. Exact: it
    jumps from one success to the next, which is quick when p is small."""
    count, position, log_q = 0, 0, math.log(1 - p)
    while True:
        position += int(math.log(1 - rng.random()) / log_q) + 1
        if position > n:
            return count
        count += 1


# ---- Parity (step 8) and the gateway (step 9) ----

def plain_model(model, spelling):
    """Undo a platform's spelling of a model name, so that two environments on
    different platforms can be compared: eu.anthropic.claude-x -> claude-x."""
    for prefix in spelling.get("prefixes", []) + [spelling.get("vendor", "")]:
        if prefix and model.startswith(prefix):
            model = model[len(prefix):]
    return model


def parity(env, reference, config):
    """What differs between one environment and the reference on the keys that
    decide behaviour: [(path, reference value, this value, verdict), ...]."""
    gaps = config["platform_gaps"].get(env["platform"], {})
    rows = []
    for path, ours, theirs in changed(reference, env, config["must_match"]):
        if path == "model" and plain_model(theirs, config["model_spelling"][env["platform"]]) == ours:
            rows.append((path, ours, theirs, "same model, platform spelling"))
        else:
            rows.append((path, ours, theirs, "platform gap: " + gaps[path] if path in gaps else "DRIFT"))
    return rows


GATEWAY_KEYS = {"Bearer gw-FAKE-desk-team-0001": "desk-assistant"}       # made-up caller credentials
PROVIDER_KEY = "PROVIDER-KEY-FAKE-kept-inside-the-gateway"               # never leaves the gateway
# One row per model the bundles pin. The IDs are read from the bundles file, not
# typed here; the release lint of step 1 checks them against lab/pricing.py.
ROUTES = {model: {"claude_api": model, "bedrock_runtime": "eu.anthropic." + model}
          for model in sorted({b["model"] for b in load("05_release_bundles.json")["bundles"]})}
BUILDS = {
    # An "allowlist" gateway forwards only the headers it knew on the day it was set up,
    # tidies the system prompt into one string and wraps upstream errors. Each sounds careful.
    "allowlist build": {"headers": ("content-type", "anthropic-version"), "flatten_system": True, "wrap_errors": True},
    "pass-through build": {"headers": None, "flatten_system": False, "wrap_errors": False},
}


def gateway_forward(request, build, platform):
    """What a gateway does to a request on its way to the provider."""
    caller = GATEWAY_KEYS.get(request["headers"].get("authorization"))
    if caller is None:
        return None, {"status": 401}
    # CONSUMED by the gateway: the caller's credential (replaced by the provider
    # credential) and our own x-release-bundle header (kept for the log).
    headers = {name: value for name, value in request["headers"].items()
               if name not in ("authorization", "x-release-bundle")
               and (build["headers"] is None or name in build["headers"])}
    headers["x-api-key"] = PROVIDER_KEY
    body = dict(request["body"])
    body["model"] = ROUTES[body["model"]][platform]          # model mapping: one table, in one place
    if build["flatten_system"] and isinstance(body.get("system"), list):
        body["system"] = " ".join(block["text"] for block in body["system"])
    log = {"caller": caller, "bundle": request["headers"].get("x-release-bundle"),
           "asked_for": request["body"]["model"], "sent_as": body["model"]}
    return {"headers": headers, "body": body}, log


def gateway_return(response, build):
    """What a gateway does to an upstream ERROR on its way back to the caller."""
    if not build["wrap_errors"] or response["status"] < 400:
        return response
    return {"status": 502, "headers": {"content-type": "application/json"},
            "body": {"error": {"type": "gateway_error", "message": "upstream failure, see gateway log"}}}


def main() -> None:
    show.title("Lesson 10.5: Prompt versions and progressive roll-out")
    provider = current_provider()

    show.step("1. A prompt version is an artefact; a release is a bundle")
    # The service-desk assistant of Spoke & Sprocket answers customers in chat.
    # Its system prompt is kept in a REGISTRY: one entry per version, with the
    # text, its SHA-256, an owner (who gets paged) and the evaluation result that
    # let it through. Lesson 2.7 built the file-plus-hash part, lessons 7.4 and 1.5
    # the evaluation gate. New here: the result names the BUNDLE it was measured on.
    registry, release = load("05_prompt_registry.json"), load("05_release_bundles.json")
    versions = {v["version"]: v for v in registry["versions"]}
    bundles = {b["id"]: b for b in release["bundles"]}
    show.table([[v["version"], v["owner"], short(v["sha256"]),
                 "matches" if sha256_text(v["text"]) == v["sha256"] else "EDITED IN PLACE",
                 f"{v['eval']['passed']}/{v['eval']['cases']} on {v['eval']['run_on']}",
                 short(v["eval"]["bundle_fingerprint"])] for v in registry["versions"]],
               ["version", "owner", "sha256", "text against hash", "eval result", "measured on bundle"])
    # WHY A BUNDLE. A reply is decided by the prompt AND the model AND
    # max_tokens AND effort AND the thinking setting AND the tool definitions
    # AND the output schema AND what the request opts into (the API version,
    # beta headers, a fallback model for declined requests).
    # Change any one and the evaluation result no longer describes what runs.
    # So the unit of release, and of rollback, is the bundle: all of them in
    # one record with one fingerprint. "Roll back the prompt" is not an
    # operation; "make bundle r41 live again" is.
    alias = dict(bundles["r42"], id="r42 + alias", model="sonnet")
    rows = []
    for bundle in list(bundles.values()) + [alias]:
        problems = lint_bundle(bundle, versions, release)
        rows.append([bundle["id"], bundle["prompt"]["version"], bundle["model"], bundle["request"]["max_tokens"],
                     bundle["output_schema"], short(fingerprint(bundle, release["pinned_keys"])),
                     "ok" if not problems else "REFUSED: " + problems[0]])
    print()
    show.table(rows, ["bundle", "prompt", "model", "max_tokens", "schema", "fingerprint", "release lint"])
    print()
    for bundle_id in ("r42", "r42x", "r43"):
        diff = changed(bundles[CONTROL], bundles[bundle_id], release["pinned_keys"])
        show.value(f"{CONTROL} -> {bundle_id}", ", ".join(f"{path} {short(old)} -> {short(new)}"
                                                          for path, old, new in diff if not path.endswith("sha256")))
    show.say("""
        r42 changes one thing, the prompt (v8 asks for itemised quotes), and its
        evaluation passed 40 of 40. r42x is r42 after a second change bumped the
        output schema: nobody measured that combination, so the lint refuses it.
        It refuses a short model name too. The rest of the lesson asks what happens
        when r42 and r42x (somebody skipped the lint) meet real traffic.
    """)

    show.step("2. One reply, one health row: where the signals come from")
    # A roll-out needs numbers from LIVE replies, and they must be cheap: no
    # judge model, no human. observe() reads everything from the reply itself.
    # Three desk messages go to the live bundle and to the candidate. The model
    # is really in the loop here; later steps use simulated rows of the same shape.
    # The call sends what the bundle pins: prompt, max_tokens, effort and, on the
    # claude back end, the model and the thinking setting. That setting is pinned
    # for a reason. On Claude Sonnet 5.5 a request with no `thinking` field thinks
    # first, and max_tokens covers thinking plus text: a small cap would have to
    # hold both. {"type": "between_tools"} turns the up-front thinking off, so the
    # cap is about the reply. The bundle's fallback pair needs no line here: the
    # lab's claude back end adds it by default (LAB_CLAUDE_REFUSAL_FALLBACK).
    smoke = load("05_smoke_messages.json")["messages"]
    live, rows = {}, []
    for bundle_id in (CONTROL, "r42"):
        bundle = bundles[bundle_id]
        version = bundle["prompt"]["version"]
        for message in smoke:
            reply = chat([{"role": "user", "content": message["text"]}], system=versions[version]["text"],
                         max_tokens=bundle["request"]["max_tokens"], effort=bundle["request"]["effort"],
                         output_schema=DESK_SCHEMA, offline=message["scripted"][version],
                         model=bundle["model"] if provider == "claude" else None,
                         extra={"claude": {"thinking": bundle["request"]["thinking"]}})
            row = observe(reply, bundle)
            live.setdefault(bundle_id, []).append(row)
            rows.append([bundle_id, f"{message['id']} {message['segment']}", row["status"],
                         "valid" if row["valid"] else "NOT VALID",
                         f"{row['input_tokens']} / {row['output_tokens']}", f"{reply.seconds:.1f} s"])
    show.table(rows, ["bundle", "message", "stop_reason", "format", "tokens in/out", "latency"])
    for bundle_id, bundle_rows in live.items():
        h = health(bundle_rows)
        show.value(f"{bundle_id} health", f"format valid {h['n'] - h['failed']}/{h['n']}, stop reasons "
                                          f"{dict(Counter(r['status'] for r in bundle_rows))}")
    # The text below follows the rows: it names a cause only when a row shows it.
    if health(live[CONTROL])["failed"] and provider == "claude":
        show.note("The live bundle failed here as well, on the pinned model. Read the stop_reason column: "
                  "\"max_tokens\" means the cap cut the reply, \"refusal\" that the request was declined, and "
                  "any other NOT VALID row missed the format. The rows are still what a health check records.")
    elif health(live[CONTROL])["failed"]:
        show.note("The live bundle failed here as well: this back end is not the pinned model, and a small "
                  "model can miss the format on any prompt. The rows are still what a health check records.")
    elif any(row["status"] == "max_tokens" and message["segment"] == "long_quote"
             for row, message in zip(live["r42"], smoke)):
        show.say(f"""
            The candidate failed where the live bundle did not. With max_tokens
            {bundles['r42']['request']['max_tokens']} an itemised list for four bikes
            does not fit: a reply that stops with "max_tokens" never closes its JSON.
            In this scenario the 40 evaluation cases had single-bike quotes only, so
            40 of 40 was true and not enough. Two fields of the reply gave it away:
            stop_reason and a parse.
        """)
    elif health(live["r42"])["failed"]:
        show.note("The candidate failed where the live bundle did not, and not by being cut off. Read its "
                  "row: the cause is in the stop_reason and format columns. Run with --offline to see the "
                  "cut-off reply that the later steps simulate.")
    else:
        show.note("All six replies were usable this time. Three messages cannot show a fault that needs "
                  "a long quote and some bad luck. Run with --offline to see the fault.")
    if provider == "offline":
        show.note("Offline, replies are scripted and token counts are estimates. The offline back "
                  "end imitates max_tokens: it really cut the long reply, as the API would.")

    show.step("3. The naive release: everyone at once, and a person notices")
    # From here to step 7 the traffic is SIMULATED. Each bundle has a profile
    # of invented outcome chances per kind of message (question, booking, long
    # quote): r42 cuts off a share of long quotes, r42x breaks the format of
    # most replies. One tick is five minutes of desk traffic.
    # The naive release switches all traffic at 09:00. Nothing watches it. The
    # back office notices when its queue of apologies has grown.
    policy = load("05_rollout_policy.json")
    sim, per_tick, tick = policy["simulator"], policy["requests_per_tick"], policy["tick_minutes"]
    for bundle in bundles.values():
        bundle["prompt_tokens"] = estimate_tokens(versions[bundle["prompt"]["version"]]["text"])
    reference = traffic(bundles[CONTROL], sim, 5 * per_tick, random.Random(SEED))   # yesterday, all on r41
    base_fail = health(reference)["failed"] / len(reference)
    noticed = policy["human_notice_ticks"]
    naive, rows = {}, []
    for bundle_id in ("r42x", "r42"):
        h = health(traffic(bundles[bundle_id], sim, noticed * per_tick, random.Random(SEED + 1)))
        naive[bundle_id] = {"exposed": h["n"], "failed": h["failed"]}
        rows.append([bundle_id, f"{h['n']:,}", f"{h['failed']:,}", pct(h["failed"] / h["n"]),
                     f"{h['failed'] - base_fail * h['n']:,.0f}", pct(h["truncated_share"]), pct(h["invalid_rate"])])
    show.table(rows, ["bundle", f"requests in {noticed * tick} min", "failed tasks", "failed share",
                      "more than r41 would", "max_tokens share", "format invalid"])
    show.note(f"Simulated. r41 itself fails {pct(base_fail)} of tasks (errors, refusals, the odd bad "
              "reply): the fair measure of a release is the failures it ADDS.")
    show.say(f"""
        Everyone was exposed for {noticed * tick} minutes. r42x is loud. r42 is the dangerous
        kind: a few extra failures in a hundred, all on the largest orders.
    """)

    show.step("4. Sticky assignment: a conversation stays on one bundle")
    # First question of a canary: WHO gets the new bundle? A random draw per
    # request is the obvious answer and a wrong one. A conversation has several
    # turns; with a draw per request they land on different prompts, the
    # customer sees the style change mid-chat, and a failure cannot be
    # attributed to either bundle. Decide per CONVERSATION instead, from a hash
    # of its ID (lesson 1.5 used the same idea for a model switch).
    salt, turns = rollout_salt(policy, "r42"), 5
    conversations = [f"conv-{number:05d}" for number in range(20_000)]
    rng = random.Random(SEED)
    mixed = sum(1 for _ in range(2000) if len({rng.random() < 0.10 for _ in range(turns)}) == 2)
    show.table([
        ["random per request", f"{mixed} of 2,000 ({pct(mixed / 2000)})",
         f"expected {pct(1 - 0.9 ** turns - 0.1 ** turns)} = 1 - 0.9^{turns} - 0.1^{turns}"],
        # Not a measurement: in_canary() has no draw in it, so there is nothing to count.
        ["hash of the conversation ID", "none, by construction", "the bucket depends only on the ID and the salt"],
    ], ["assignment at a 10% share", f"{turns}-turn conversations that met BOTH bundles", "why"])
    groups = {share: {c for c in conversations if in_canary(c, salt, share)} for share in (1, 10, 50)}
    print()
    show.value("canary size", ", ".join(f"{share}%: {len(group):,} of 20,000" for share, group in groups.items()))
    show.value("stages nest", f"{groups[1] <= groups[10] <= groups[50]} (whoever is in at 1% is still in at 10% and 50%)")
    # THE SALT. Without it the same customers would be first in line for every
    # risky release. A salt per roll-out reshuffles the buckets: rollout_salt()
    # builds it from the candidate's ID, here and in run_rollout() (step 6).
    other = {c for c in conversations if in_canary(c, rollout_salt(policy, "r43"), 1)}
    show.value("salt per roll-out", f"of the {len(groups[1])} canary conversations of r42 at 1%, "
                                    f"{len(groups[1] & other)} would be canaries again for r43")
    # Rollback follows from the same function: set the share to 0 and every
    # bucket is on the control bundle at its next message. Nothing is deployed
    # backwards, because the control never stopped serving. One cost to know: a
    # changed system prompt is a new cache prefix (lesson 1.7), so canaries start cold.

    show.step("5. Guards: what to watch, and how sure a stage can be")
    # Six metrics, all from health rows, all compared with the CONTROL arm of
    # the same minutes. A guard names its metric, its limit and what happens:
    # "rollback" for what hurts customers now, "hold" for what can wait for a
    # person. The stop-reason mix turns "it is worse" into "it is cut off".
    show.say("""
        Four words in the tables below. MARGIN: the smallest gap between the
        candidate's rate and the control's that matters to the business. NOISE:
        two standard errors of that gap, which is what luck alone can produce at
        this sample size. FAST TRIP: a level so bad that a handful of requests is
        proof enough, so the roll-out ends without waiting for the stage's sample.
        p95: the latency that 95 of 100 replies beat.
    """)
    show.table([[g["metric"],
                 f"gap > {100 * g['margin']:.1f} pts and > noise" if g["kind"] == "rate" else f"over x{g['limit']} of control",
                 pct(g["fast_trip"], 0) if "fast_trip" in g else "-", g["action"], g["why"]]
                for g in policy["guards"]], ["metric", "breached when", "fast trip at", "action", "what it catches"])
    # HOW SURE CAN A STAGE BE? A rate measured on n replies wobbles by about
    # sqrt(p(1-p)/n). The guard asks for a gap of two such standard errors, so
    # a small stage can only see a big gap. The table works that out for the
    # format guard, at the rate of a candidate that sits exactly on the margin.
    margin = next(g["margin"] for g in policy["guards"] if g["metric"] == "invalid_rate")
    truth = {bundle_id: true_invalid_rate(sim["profiles"][bundle_id], sim) for bundle_id in bundles}
    rows, p_edge = [], truth[CONTROL] + margin
    for stage in policy["stages"][:-1]:
        n, share = stage["min_sample"], stage["percent"] / 100
        noise = 2 * math.sqrt(p_edge * (1 - p_edge) / n + truth[CONTROL] * (1 - truth[CONTROL]) / (n * (1 - share) / share))
        wait = max(stage["min_ticks"], math.ceil(n / (per_tick * share))) * tick
        rows.append([f"{stage['percent']}%", f"{n:,}", f"{wait} min", f"{100 * noise:.1f} pts",
                     f"{100 * max(margin, noise):.1f} pts"])
    print()
    show.table(rows, ["stage", "sample", "time to collect it", "noise (2 standard errors)", "a gap must exceed"])
    show.say(f"""
        The simulator knows what real traffic never tells: r42x adds
        {100 * (truth['r42x'] - truth[CONTROL]):.0f} points of invalid replies and r42 adds
        {100 * (truth['r42'] - truth[CONTROL]):.1f}. The first is far above every line of the
        table, and the fast trip will not even wait for the sample. Compare the
        second with the last column: a stage whose line is near or above it
        catches it only in some roll-outs (step 7 counts them). A stage is
        defined by its SAMPLE, not by a clock: at 1% of this traffic the sample
        takes {rows[0][2].split()[0]} minutes, and "ten minutes per stage" would judge
        r42 on about {round(10 / tick * per_tick * 0.01)} replies.
    """)

    show.step("6. The roll-out that drives itself")
    # Three candidates go through the same stage table, each against r41.
    # Nobody is watching: every line below was decided by run_rollout().
    show.note(f"Simulated: {per_tick} requests per {tick}-minute tick, outcome chances invented.")
    staged = {}
    for number, bundle_id in enumerate(("r42x", "r42", "r43")):
        result = staged[bundle_id] = run_rollout(bundles[bundle_id], bundles[CONTROL], policy,
                                                 policy["stages"], SEED + number, reference)
        show.note(f"{bundle_id} ({bundles[bundle_id]['status']})")
        show.table(result["events"], ["minute", "share", "candidate requests", "event"])
        print()
    # The last decision on r42, metric by metric: the evidence a rollback leaves behind.
    quiet = staged["r42"]
    if quiet["findings"]:
        show.table([[f["metric"], metric_text(f["metric"], f["cand"]), metric_text(f["metric"], f["ctrl"]),
                     f["detail"], ("BREACH -> " + f["action"]) if f["breach"] else "ok"] for f in quiet["findings"]],
                   [f"r42, decision at {quiet['stage']}%", "candidate", "control", "comparison", "verdict"])

    # The same three candidates under three release methods. "All at once with
    # the guard" is the controller with a single 100% stage: it has no control
    # arm, so it is judged against yesterday's r41 window.
    at_once = {b: run_rollout(bundles[b], bundles[CONTROL], policy, policy["stages"][-1:], SEED + n, reference)
               for n, b in enumerate(("r42x", "r42", "r43"))}
    def cell(run):
        return f"{run['failed']:,} failed of {run['exposed']:,} ({run['failed'] - base_fail * run['exposed']:,.0f} extra)"
    print()
    show.table([
        ["all at once, a person notices", cell(naive["r42x"]), cell(naive["r42"]), "0 min, never judged"],
        ["all at once, automatic guard", cell(at_once["r42x"]), cell(at_once["r42"]),
         f"{at_once['r43']['minutes']} min, {at_once['r43']['outcome']}"],
        ["staged, automatic guard", cell(staged["r42x"]), cell(staged["r42"]),
         f"{staged['r43']['minutes']} min, {staged['r43']['outcome']}"],
    ], ["release method", "r42x: customers hit", "r42: customers hit", "r43: time and outcome"])
    healthy = staged["r43"]
    if healthy["outcome"] == "promoted":
        price = f"The price is in the last column: r43, the healthy bundle, was promoted only after {healthy['minutes']} minutes."
    else:
        price = (f"r43, the healthy bundle, did not reach 100%: it was {healthy['outcome']} at the {healthy['stage']}% "
                 f"stage after {healthy['minutes']} minutes. Its last event line names the guard: ask whether that limit is right.")
    show.say(f"""
        The guard alone removes the wait for a person. The stages remove most of
        the rest: the loud failure reached {staged['r42x']['exposed']:,} conversations and not
        {at_once['r42x']['exposed']:,}; the quiet one was {staged['r42']['outcome']} at the
        {staged['r42']['stage']}% stage after {staged['r42']['exposed']:,}. {price}
        After a promotion r41 stays deployable for a bake period and the guards
        keep running against the service's own limits (lesson 11.4).
    """)

    show.step("7. Choosing stages and guards: two error rates and one product")
    # A guard can be wrong in two ways: it can roll back a healthy bundle
    # (a false alarm: wasted work, and people learn to override it) or wave a
    # bad one through. One run cannot show how often. So the format guard is
    # replayed 400 times per row, with binomial draws for the counts, for two
    # versions of the rule. Healthy = a candidate exactly as good as r41.
    trials, rule_rows = 400, []
    for rule in ("gap > margin", "gap > margin and > noise"):
        for label, p_cand in (("healthy", truth[CONTROL]), ("r42", truth["r42"])):
            rng, stopped = random.Random(SEED), Counter()
            for _ in range(trials):
                where = "promoted"
                for stage in policy["stages"][:-1]:
                    n, share = stage["min_sample"], stage["percent"] / 100
                    n_ctrl = round(n * (1 - share) / share)
                    c, k = binomial(n, p_cand, rng) / n, binomial(n_ctrl, truth[CONTROL], rng) / n_ctrl
                    noise = 2 * math.sqrt(c * (1 - c) / n + k * (1 - k) / n_ctrl)
                    if c - k > margin and (rule == "gap > margin" or c - k > noise):
                        where = f"{stage['percent']}%"
                        break
                stopped[where] += 1
            rule_rows.append([rule, label] + [pct(stopped[key] / trials, 0) for key in ("1%", "10%", "50%", "promoted")])
    show.table(rule_rows, ["rule (400 simulated roll-outs per row)", "candidate", "stopped at 1%", "at 10%",
                           "at 50%", "promoted"])
    show.say(f"""
        Read the "healthy" rows first. With the margin alone, a bundle exactly as
        good as r41 is rolled back at the 1% stage in {rule_rows[0][2]} of roll-outs,
        because a few unlucky replies in a small sample already exceed the
        margin. With the noise term that becomes {rule_rows[2][2]}. The price: r42 is
        stopped at 1% in {rule_rows[3][2]} of roll-outs and not {rule_rows[1][2]}, and
        the later stages have to stop the rest. Stopping later means more
        customers exposed, which is the trade the next rule prices.
    """)
    # THE EXPOSURE RULE. Extra failures at a stage are about
    #     requests per minute x share x minutes until the decision x extra failure rate.
    # Share and minutes pull against each other (a smaller share needs longer
    # for the same sample), so their product is roughly the SAMPLE: the damage
    # a stage can do before it decides is about  sample x extra failure rate.
    gap = {b: truth[b] - truth[CONTROL] for b in ("r42", "r42x")}
    show.table([[f"{s['percent']}%", f"{s['min_sample']:,}", f"{s['min_sample'] * gap['r42']:.0f}",
                 f"{s['min_sample'] * gap['r42x']:,.0f}"] for s in policy["stages"][:-1]]
               + [["fast trip", policy["fast_min"], "-", f"{policy['fast_min'] * gap['r42x']:.0f}"]],
               ["decision point", "sample before it", "extra failures if r42", "if r42x"])
    print()
    show.table([
        ["busy service, change easily undone", "1% -> 10% -> 50% -> 100%, sized by sample as above"],
        ["little traffic (stage 1 would take days)", "fewer, larger stages; staff or a shadow copy first (lesson 1.5)"],
        ["effects that cannot be undone (emails, records)", "a canary limits how many, it takes none back: gate "
                                                            "offline first (7.4), a person on stage 1"],
        ["a rare, dangerous behaviour", "no percentage guard sees it: fail-on-any check on canary samples (7.3)"],
        ["the same change on a second platform", "its own canary there: health on one platform says nothing of another"],
    ], ["situation", "stage plan"])

    show.step("8. Configuration parity: is it the same bundle everywhere?")
    # A canary in production judges PRODUCTION's configuration. The desk runs
    # in four places; each entry of the file is that place's RESOLVED
    # configuration (what applies after every layer, lesson 2.7). The check
    # compares each one with production over the keys that decide behaviour.
    # Four kinds of difference exist, and only the last is a fault:
    #   by design     addresses, credentials, a tool server per environment
    #   spelling      the same model under a platform's own name
    #   platform gap  a feature the platform does not offer: needs a substitute
    #   DRIFT         everything else. Nobody decided it; it just happened.
    config = load("05_environments.json")
    envs = {e["name"]: e for e in config["environments"]}
    production = envs[config["reference"]]
    rows = [[name, path, short(ours, 26), short(theirs, 30), verdict]
            for name, env in envs.items() if env is not production
            for path, ours, theirs, verdict in parity(env, production, config)]
    show.table(rows, ["environment", "key", "production", "here", "verdict"])
    drift = [row for row in rows if row[4] == "DRIFT"]
    show.value("allowed to differ", ", ".join(config["may_differ"]))
    show.say(f"""
        {len(drift)} lines are DRIFT (a difference nobody decided), in {len({row[0] for row in drift})}
        environments. Whatever passed in staging was not this bundle: it had a
        newer tool and one more beta header. production-eu has its own
        max_tokens, so the roll-out above says nothing about it. dev runs an
        older model, and with it that model's own thinking setting. Run this
        check before stage 1 and refuse to start on any DRIFT line.
    """)

    show.step("9. The gateway: one door, and what it must not touch")
    # All four environments reach the model through one GATEWAY. It holds the
    # provider key, applies limits (lesson 10.3), maps model names to each
    # platform and writes one log line per request, tagged with the bundle: the
    # roll-out's facts come from there. It is also where a careful-looking rule
    # can quietly change what the bundle sends. Two builds of a toy gateway
    # forward the same request and the same upstream error, and an audit compares.
    sent = {
        "headers": {"authorization": "Bearer gw-FAKE-desk-team-0001", "content-type": "application/json",
                    "anthropic-version": bundles[CONTROL]["api"]["anthropic_version"],
                    "anthropic-beta": ",".join(bundles[CONTROL]["api"]["betas"]), "x-release-bundle": CONTROL},
        "body": {"model": bundles[CONTROL]["model"], "max_tokens": bundles[CONTROL]["request"]["max_tokens"],
                 # A cache marker on the system block (lesson 1.7). A prompt this short is under
                 # the minimum cacheable length; the marker shows what must survive the trip.
                 "system": [{"type": "text", "text": versions["v7"]["text"], "cache_control": {"type": "ephemeral"}}],
                 "messages": [{"role": "user", "content": smoke[1]["text"]}],
                 "thinking": bundles[CONTROL]["request"]["thinking"],
                 "output_config": {"effort": bundles[CONTROL]["request"]["effort"],
                                   "format": {"type": "json_schema", "schema": DESK_SCHEMA}},
                 "fallbacks": bundles[CONTROL]["fallbacks"]},
    }
    upstream_error = {"status": 429, "headers": {"retry-after": "7", "x-should-retry": "true", "request-id": "req_FAKE0001"},
                      "body": {"type": "error", "error": {"type": "rate_limit_error", "message": "(made up)"},
                               "request_id": "req_FAKE0001"}}
    checks = [
        ("anthropic-version header", lambda r: r["headers"].get("anthropic-version"), "the API version the bundle was tested on"),
        ("anthropic-beta header", lambda r: r["headers"].get("anthropic-beta"),
         "LOUD: its body field still arrives, the provider answers 400"),
        ("fallbacks body field", lambda r: r["body"].get("fallbacks"), "travels as a pair with that beta header"),
        ("output_config (effort, format)", lambda r: r["body"].get("output_config"), "effort and the JSON schema"),
        ("system as a list of blocks", lambda r: isinstance(r["body"].get("system"), list), "block form carries the markers"),
        ("cache_control marker", lambda r: "cache_control" in json.dumps(r["body"].get("system")),
         "SILENT: no error, the prompt is billed as uncached input"),
    ]
    arrived = {name: gateway_forward(sent, build, "claude_api") for name, build in BUILDS.items()}
    show.table([[label] + ["unchanged" if probe(arrived[name][0]) == probe(sent) else "CHANGED" for name in BUILDS] + [why]
                for label, probe, why in checks], ["request item"] + list(BUILDS) + ["if it does not arrive"])
    returned = {name: gateway_return(upstream_error, build) for name, build in BUILDS.items()}
    print()
    show.table([[label] + [str(probe(returned[name])) for name in BUILDS] + [why] for label, probe, why in [
        ("status", lambda r: r["status"], "BLIND: a rate limit now looks like a gateway fault"),
        ("error.type", lambda r: r["body"]["error"]["type"], "retry logic keys on the type (lesson 2.5)"),
        ("retry-after", lambda r: r["headers"].get("retry-after"), "how long to wait"),
        ("request-id", lambda r: r["headers"].get("request-id"), "what support asks for"),
    ]], ["upstream error item"] + list(BUILDS) + ["why the caller needs it"])
    print()
    show.data(arrived["pass-through build"][1], "The gateway's own log line for this request (what it consumed, what it mapped)")
    eu_request, _ = gateway_forward(sent, BUILDS["pass-through build"], "bedrock_runtime")
    show.value("same request, EU route", f"model sent as {eu_request['body']['model']}")
    show.say("""
        The gateway consumed the caller's key and the bundle tag, and rewrote the
        model name for the platform: all three are its job. Everything else went
        through unchanged in the right-hand build. The left-hand build made three
        kinds of trouble out of three tidy habits: a 400 on every request, a
        higher bill with no error at all, and a client that cannot tell "wait
        seven seconds" from "something broke". The EU route still carries
        `fallbacks`, a gap of that platform (step 8): mapping the model name is
        the easy half of bridging two platforms.
    """)

    show.step("10. In Claude's products: pins, retirements, agent versions, gateway settings")
    # PINS AND ALIASES. What the documentation says about the names in a bundle:
    show.table([
        ["Claude API model ID", bundles[CONTROL]["model"], "a pinned snapshot, dateless IDs included; an update ships as a NEW ID"],
        ["Claude API alias (older models)", "claude-haiku-4-5", "points to the most recent dated snapshot of that version"],
        ["Claude Code alias", "sonnet, opus, haiku, fable", "the recommended version for your provider: moves, differs by provider"],
        ["Claude Code pin", "ANTHROPIC_DEFAULT_SONNET_MODEL", "what `sonnet` resolves to (also _OPUS_, _HAIKU_, _FABLE_)"],
        ["gateway nickname", "prod-sonnet (made up)", "re-pointed in the routing table: an alias you run yourself"],
    ], ["kind of name", "example", "what it promises"])
    # Even a pinned ID is not a promise that nothing moves: the weights are
    # fixed, the serving infrastructure around them (routing, classifiers,
    # sampling logic) can change. One more reason for live guards.
    # RETIREMENTS. A model is Active, Legacy, Deprecated or Retired; requests to
    # a retired model fail (on the Claude API with a 404 not_found_error), and
    # publicly released models get at least 60 days' notice. The Models API
    # (GET /v1/models/{model_id}) returns `lifecycle` and `retires_at`; the
    # Console's Usage page exports usage by API key and model, which finds the
    # forgotten caller. A rollback target lasts only as long as its model:
    cycle = load("05_model_lifecycle_snapshot.json")
    today = date.fromisoformat(cycle["read_on"])
    listed = [(CONTROL, bundles[CONTROL]["model"]), ("r43", bundles["r43"]["model"]),
              ("(a forgotten bundle)", "claude-opus-4-5-20251101")]
    print()
    show.table([[name, model, cycle["models"][model]["state"],
                 f"{cycle['models'][model]['retirement']} {cycle['models'][model]['date']}",
                 (date.fromisoformat(cycle["models"][model]["date"]) - today).days] for name, model in listed],
               ["bundle", "model", "state", "retirement", f"days from {cycle['read_on']}"])
    show.note(f"A snapshot of {cycle['source']}, read on {cycle['read_on']}. It applies to "
              f"{cycle['applies_to']}. Read the page again before planning with it.")

    # A BUNDLE AS A PRODUCT OBJECT. In Claude Managed Agents an agent is a
    # versioned configuration: model, system prompt, tools, MCP servers and
    # skills in one resource whose `version` starts at 1 and goes up when an
    # update changes it. A session names the agent by ID (the latest version)
    # or pins one version, and the documentation gives staged roll-outs as a
    # reason for pinning. The sticky bucket of step 4 picks the version:
    conversation = "conv-00042"
    wanted = 8 if in_canary(conversation, rollout_salt(policy, "r42"), 10) else 7
    show.data({"POST": "/v1/sessions", "headers": {"anthropic-beta": "managed-agents-2026-04-01"},
               "body": {"agent": {"type": "agent", "id": "agent_FAKE_desk", "version": wanted},
                        "environment_id": "env_FAKE_production"}},
              f"At a 10% share {conversation} gets agent version {wanted} (shown, not sent; the IDs are made up)")

    # GATEWAY SETTINGS. Claude Code is pointed at a gateway with
    # ANTHROPIC_BASE_URL and a credential: ANTHROPIC_AUTH_TOKEN (sent as
    # Authorization: Bearer), ANTHROPIC_API_KEY (sent as x-api-key) or an
    # `apiKeyHelper` command (its output goes out in both headers). In managed
    # settings, `allowedProviders: ["customEndpoint"]` restricts it to that
    # endpoint. The Agent SDK has no gateway options of its own: it passes
    # environment variables to the Claude Code process it starts. The Python
    # client SDK takes `base_url=` or the same ANTHROPIC_BASE_URL.
    show.data({"env": {"ANTHROPIC_BASE_URL": "https://llm-gateway.spoke-sprocket.example",
                       "ANTHROPIC_DEFAULT_SONNET_MODEL": bundles[CONTROL]["model"]},
               "allowedProviders": ["customEndpoint"], "requiredMaximumVersion": "2.1.350"},
              "A managed settings file for the team's Claude Code (illustrative values)")
    # `requiredMaximumVersion` is there because the CLIENT is part of the
    # bundle too: a new Claude Code release can send new anthropic-beta values
    # and body fields. For a gateway in front of Claude Code the documentation
    # is specific: forward `anthropic-version` and `anthropic-beta` unchanged,
    # treat headers and body fields as open lists (no allowlist of what you saw
    # today), stream without buffering and keep the ping events, return
    # `retry-after` and `x-should-retry`, and return upstream error bodies
    # unmodified, because the client's recovery matches on their wording.
    print()
    show.table([
        ["per bundle and stage", "requests, error rate, stop-reason mix, refusal share, format-valid rate"],
        ["per bundle and stage", "p95 latency and cost per completed task, next to the control's"],
        ["per roll-out", "minutes per stage, the sample at each decision, the guard that fired"],
        ["per rollback", "minutes from breach to 0% share (rehearse it), customers exposed, extra failures"],
        ["per guard, over months", "false alarms and misses: every rollback and every incident is a data point"],
        ["per environment", "DRIFT lines against production, and the days left on each pinned model"],
        ["per gateway or client upgrade", "the pass-through audit of step 9, before the upgrade reaches users"],
    ], ["measure in your own system", "what"])

    show.takeaways([
        "Release a bundle, not a prompt: prompt hash, full model ID, request settings, tool and "
        "schema versions under one fingerprint, with the evaluation that was run on exactly that bundle.",
        "Assign the canary by a salted hash of the conversation ID. It is sticky, it nests across "
        "stages, and rollback is setting the share to 0.",
        "Health comes from fields of the reply: errors, stop_reason, a format check, latency, "
        "cost per completed task. Compare candidate with control over the same minutes.",
        "A stage is a sample, not a time. Small stages catch loud failures (add a fast trip); "
        "quiet ones need the later stages. Ask for a gap beyond both a margin and the noise.",
        "A canary judges one configuration: check parity before stage 1; an unexplained difference is drift.",
        "A gateway may consume credentials and map model names. Version and beta headers, body "
        "fields, cache markers and upstream errors go through unchanged.",
    ])

    # TRY THIS
    # --------
    # 1. In data/05_rollout_policy.json set the "limit" of cost_per_task to 1.0. Which
    #    roll-outs in step 6 now end in HELD, and why is "hold" right for a cost guard?
    # 2. Change SEED at the top to 12, then 13. Does r42 stop at the same stage?
    #    Compare with the odds in step 7: one roll-out is one draw from that table.
    # 3. In the same file set the 1% stage's "min_sample" to 30. What can that stage still
    #    see (step 5), and what does the margin-only rule now do to a healthy bundle (step 7)?
    # 4. In BUILDS, add "anthropic-beta" to the allowlist build's headers and
    #    reread the first table of step 9. Which two kinds of trouble are left?


if __name__ == "__main__":
    run_lesson(main)
