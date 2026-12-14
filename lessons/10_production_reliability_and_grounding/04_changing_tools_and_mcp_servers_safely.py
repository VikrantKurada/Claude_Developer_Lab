"""
Lesson 10.4: Changing a tool without breaking the agent - schema versions, replay and rollback

WHAT YOU WILL LEARN
-------------------
* How to sort every difference between two versions of a tool into compatible,
  breaking or "behaviour", and why inputs and outputs follow opposite rules.
* How to replay recorded agent traces against the old and the new version of
  a server and read the flip report, and what a replay cannot see.
* Four ways to ship the same change (in place, additive, new tool name, new
  server), what each one costs, and when the old shape may be removed.
* Why every environment gets its own server and its own credential, and how to
  find configuration drift between environments before it finds you.
* How to roll a tool version out in stages behind a health gate, and what a
  rollback has to prove before you may call it tested.

WHY IT MATTERS
--------------
A tool definition is read by three parties at once: the model (which picks a
tool from its name and description), the code that sends the call, and whoever
reads the result. A server team can break all three with one commit, and
nobody on the agent team has changed a line. The failure is rarely loud: a
renamed field becomes an error the model tries to talk its way around, a
reworded description quietly moves traffic to another tool, a renamed tool
slips out from under the rule that guarded it. This lesson ships one ordinary
change the careless way, counts the damage, then ships it three better ways.

HOW TO RUN
----------
    python run.py 10.4                    step 4 asks your local model 12 short routing questions
    python run.py 10.4 --offline          recorded picks, the same output every run
    python run.py 10.4 --provider claude  step 4 makes 12 small Claude calls and prints the estimate first

Everything outside step 4 is plain code (a stub server, a differ, a rule
evaluator, two seeded simulators): made-up numbers, the same on every back end.

WORDS USED
----------
tool definition    what a server publishes about a tool: a name and an input
                   schema, optionally a description, an output schema and hints.
compatible change  one that no existing caller or reader can notice.
breaking change    one that makes a call or a result that worked yesterday fail.
behaviour change   no schema rule is broken, but the model or the client may act
                   differently (a reworded description, a changed hint).
trace              a recorded run: the calls a client made and what it read back.
replay             sending the recorded calls of a trace to another server version.
flip               a trace that passes on one version and fails on the other.
additive change    adding the new shape next to the old one instead of replacing it.
deprecation window the time during which the old shape still works.
canary             the small share of traffic that gets the new version first.
drift              a difference between environments that nobody decided on.
audience           the one server an access token was issued for (lesson 4.6).
"""

import fnmatch
import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    LabError, SetupError, chat, claude_model, claude_request, current_provider, estimate_tokens,
    pricing, run_lesson, show, tool_call,
)

# SOURCES (product facts in this lesson come from these pages, read in December 2026)
# -------
# https://modelcontextprotocol.io/specification/versioning
# https://modelcontextprotocol.io/specification/2026-07-28/server/tools   (and, under the same
#   revision: server/discover, server/utilities/caching, basic/versioning, basic/authorization,
#   basic/authorization/security-considerations, changelog)
# https://modelcontextprotocol.io/specification/2025-11-25/server/tools
# https://platform.claude.com/docs/en/agents-and-tools/mcp-connector
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching  (section "What invalidates the cache")
# https://platform.claude.com/docs/en/about-claude/pricing  (the tool-use system prompt, step 4)
# https://code.claude.com/docs/en/mcp
# https://code.claude.com/docs/en/permissions
# https://code.claude.com/docs/en/hooks
# https://code.claude.com/docs/en/managed-mcp
# https://www.anthropic.com/engineering/writing-tools-for-agents
# Prices and model ids come from lab/pricing.py, never from this file.

DATA = Path(__file__).resolve().parent / "data"
SERVER = json.loads((DATA / "04_parts_server_versions.json").read_text(encoding="utf-8"))
ROUTING = json.loads((DATA / "04_routing_cases.json").read_text(encoding="utf-8"))
SETUP = json.loads((DATA / "04_environments.json").read_text(encoding="utf-8"))
PLAN = json.loads((DATA / "04_rollout_plan.json").read_text(encoding="utf-8"))
TRACES = [json.loads(line) for line in
          (DATA / "04_recorded_traces.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

PARTS = SERVER["parts"]            # the catalogue behind the stub server (made up)
# Three versions of the SAME server's tool list, each as {tool name: definition}:
# V1 is what production runs today (release 1.4.2), V2 the change request made in
# place (2.0.0), ADDITIVE the same intent without removing anything (2.1.0).
VERSIONS = {label: {tool["name"]: tool for tool in tools} for label, tools in SERVER["tools"].items()}
V1, V2, ADDITIVE = VERSIONS["v1"], VERSIONS["v2"], VERSIONS["additive"]
ENVS = SETUP["environments"]
BREAKING, BEHAVIOUR, COMPATIBLE = "BREAKING", "behaviour", "compatible"
# Which piece of server code is behind each tool name (a "_v2" suffix is ignored).
OPS = {"parts_lookup": "lookup", "parts_search": "search", "stock_check": "stock",
       "reserve_part": "hold", "hold_part": "hold", "supplier_eta": "eta"}
PYTHON_TYPE = {"string": str, "integer": int, "number": (int, float), "array": list, "boolean": bool}


def fingerprint(tools: dict) -> str:
    """A short hash of a tool list in canonical JSON. One reworded description
    gives a new fingerprint: that is the point."""
    canonical = json.dumps([tools[name] for name in sorted(tools)], sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def tokens_of(tools: dict) -> int:
    """About how many tokens the definitions add to every request that carries them."""
    return estimate_tokens(json.dumps(list(tools.values())))


# --- A stub server and the replay (steps 2, 5 and 9) --------------------------

def validate(value: dict, schema: dict) -> list[str]:
    """A very small JSON Schema check (required, type, enum, no extra keys)."""
    problems = [f"'{name}' is missing" for name in schema.get("required", []) if name not in value]
    for name, item in value.items():
        spec = schema.get("properties", {}).get(name)
        if spec is None:
            if schema.get("additionalProperties") is False:
                problems.append(f"'{name}' is not an argument of this tool")
        elif not isinstance(item, PYTHON_TYPE[spec["type"]]):
            problems.append(f"'{name}' must be of type {spec['type']}")
        elif "enum" in spec and item not in spec["enum"]:
            problems.append(f"'{name}' = {item!r} is not one of {spec['enum']}")
    return problems


def serve(tools: dict, name: str, arguments: dict, case_sensitive: bool = False) -> dict:
    """The stub parts server. ONE body serves every version: it checks the call
    against that version's inputSchema and answers with the fields of that
    version's outputSchema, so the versions differ only in the contract they
    publish. The failures are the two kinds MCP defines: an unknown tool is a
    PROTOCOL error (JSON-RPC, code -32602); a bad argument is a TOOL EXECUTION
    error, a normal result with isError true and a text the model can act on."""
    tool = tools.get(name)
    if tool is None:
        return {"error": {"code": -32602, "message": f"Unknown tool: {name}"}}
    problems = validate(arguments, tool["inputSchema"])
    # A tool that takes both spellings of the key wants exactly one of them. The
    # schema cannot say so at its root (step 5), so the handler checks it.
    if {"sku", "part_no"} <= tool["inputSchema"]["properties"].keys() and ("sku" in arguments) == ("part_no" in arguments):
        problems.append("give exactly one of 'sku' and 'part_no'")
    op = OPS[name.removesuffix("_v2")]
    key = arguments.get("sku") or arguments.get("part_no") or ""
    key = key if case_sensitive else key.upper()       # step 9 turns this into a defect
    if not problems and op != "search" and key not in PARTS:
        problems = [f"no part {key!r}: give a sku such as SP-1042"]
    if problems:
        return {"isError": True, "content": [{"type": "text", "text": "; ".join(problems)}]}
    if op == "search":
        words = arguments["query"].lower().split()
        hits = [f"{sku} {part['name']}" for sku, part in PARTS.items()
                if all(word in part["name"].lower() for word in words)
                and arguments.get("category", part["category"]) == part["category"]]
        full = {"count": len(hits), "matches": hits[:arguments.get("limit", 5)]}
    else:
        part, quantity = PARTS[key], arguments.get("quantity", 1)
        shelf = part["stock"][arguments.get("site", "harbour_road")]
        availability = "in_stock" if shelf else "on_order" if part["on_order"] else "out_of_stock"
        full = {"part_no": key, "sku": key, "name": part["name"], "price_gbp": part["price_gbp"],
                "supplier": part["supplier"], "in_stock": shelf, "updated_at": "2026-11-30",
                "on_order_qty": part["on_order"], "availability": availability, "status": availability,
                "eta_days": part["eta_days"], "quantity": quantity, "reservation_id": f"R-{key}-{quantity}"}
    fields = tool["outputSchema"]["properties"]
    if "status" in fields and full["status"] not in fields["status"]["enum"]:
        full["status"] = "out_of_stock"                # the old, two-valued answer
    structured = {field: full[field] for field in fields if field in full}
    # MCP: a result with structuredContent SHOULD also carry the same JSON as text.
    return {"isError": False, "structuredContent": structured,
            "content": [{"type": "text", "text": json.dumps(structured)}]}


def replay(trace: dict, tools: dict, case_sensitive: bool = False) -> tuple[str, str] | None:
    """Send one recorded trace to one tool list. None means it still works;
    otherwise (kind of failure, detail) for the FIRST call that fails.
    A trace records the arguments the client sent and `reads`, the result
    fields it went on to use. So a call can fail on the way in (the server
    refuses it) or on the way out: a field the client reads is gone, or holds
    a value the V1 output schema (the contract the client was built against)
    never allowed."""
    for call in trace["calls"]:
        result = serve(tools, call["tool"], call["arguments"], case_sensitive)
        if "error" in result:
            return "unknown tool", f"{call['tool']}: {result['error']['message']}"
        if result["isError"]:
            return "call rejected", f"{call['tool']}: {result['content'][0]['text']}"
        seen = {field: value for field, value in result["structuredContent"].items() if field in call["reads"]}
        known = {"properties": V1[call["tool"]]["outputSchema"]["properties"], "required": call["reads"]}
        problems = validate(seen, known)
        if problems:
            return "result unreadable", f"{call['tool']}: {problems[0]}"
    return None


def flips_on(tools: dict, case_sensitive: bool = False) -> list[dict]:
    """Replay every recorded trace; return the ones that no longer pass."""
    failed = []
    for trace in TRACES:
        outcome = replay(trace, tools, case_sensitive)
        if outcome:
            failed.append({"id": trace["id"], "client": trace["client"], "kind": outcome[0],
                           "detail": outcome[1], "tool": outcome[1].split(":")[0]})
    return failed


# --- The differ (step 3) -------------------------------------------------------

def diff_schema(side: str, old: dict, new: dict) -> list[tuple[str, str, str]]:
    """Differences between two object schemas as (change, verdict, why).
    `side` is "input" or "output", and it decides almost every verdict. An
    INPUT is something callers send: the server may ask for less and accept
    more. An OUTPUT is something readers depend on: the server may add fields,
    but may not take one away or return a value the old schema did not allow."""
    found, takes = [], side == "input"
    a, b = old.get("properties", {}), new.get("properties", {})
    required_a, required_b = set(old.get("required", [])), set(new.get("required", []))
    for name in sorted(a.keys() | b.keys()):
        if name not in b:
            found.append((f"{side} '{name}' removed", BREAKING,
                          "old callers still send it" if takes else "readers of the field find nothing"))
        elif name not in a:
            if takes and name in required_b:
                found.append((f"input '{name}' added, required", BREAKING, "old callers do not send it"))
            else:
                found.append((f"{side} '{name}' added" + (", optional" if takes else ""), COMPATIBLE,
                              "old callers leave it out" if takes else "old readers skip it"))
        else:
            if a[name].get("type") != b[name].get("type"):
                found.append((f"{side} '{name}' changed type", BREAKING, "old values no longer fit"))
            if "enum" in a[name] and "enum" in b[name]:
                lost, gained = set(a[name]["enum"]) - set(b[name]["enum"]), set(b[name]["enum"]) - set(a[name]["enum"])
                if lost:      # narrowing: bad for what callers send, harmless in what the server returns
                    found.append((f"{side} '{name}' no longer allows {sorted(lost)}", BREAKING if takes else COMPATIBLE,
                                  "recorded calls use it" if takes else "the server promises less"))
                if gained:    # widening: the opposite
                    found.append((f"{side} '{name}' may now be {sorted(gained)}", COMPATIBLE if takes else BREAKING,
                                  "the server accepts more" if takes else "readers have no branch for it"))
            if (name in required_a) != (name in required_b):
                now_required = name in required_b
                found.append((f"{side} '{name}' is now {'required' if now_required else 'optional'}",
                              BREAKING if now_required == takes else COMPATIBLE,
                              ("old callers may omit it" if now_required else "callers may still send it") if takes
                              else ("readers can rely on it" if now_required else "readers may find it absent")))
    return found


def diff_tools(old: dict, new: dict) -> list[dict]:
    """Every difference between two tool lists, one finding per row."""
    findings = []

    def add(tool, change, verdict, why):
        findings.append({"tool": tool, "change": change, "verdict": verdict, "why": why})

    for name in sorted(old.keys() | new.keys()):
        if name not in new:
            add(name, "tool removed", BREAKING, "callers get 'Unknown tool'")
        elif name not in old:
            add(name, "tool added", BEHAVIOUR, "one more candidate for the model")
        else:
            if old[name]["description"] != new[name]["description"]:
                add(name, "description reworded", BEHAVIOUR, "the model picks tools by it")
            if old[name].get("annotations") != new[name].get("annotations"):
                add(name, "hints (annotations) changed", BEHAVIOUR, "clients act on hints")
            for side in ("input", "output"):
                for change, verdict, why in diff_schema(side, old[name][side + "Schema"], new[name][side + "Schema"]):
                    add(name, change, verdict, why)
    return findings


# --- Routing check, strategies, deprecation window (steps 4, 5 and 6) -----------

def as_claude_tools(tools: dict) -> list[dict]:
    """MCP says inputSchema; a Messages API tool definition says input_schema."""
    return [{"name": tool["name"], "description": tool["description"], "input_schema": tool["inputSchema"]}
            for tool in tools.values()]


def routing_check(label: str) -> list[list]:
    """Ask each labelled request once with one version's tool list and note the
    FIRST tool the model reaches for (offline: the recorded pick)."""
    rows = []
    for case in ROUTING["cases"]:
        try:
            reply = chat([{"role": "user", "content": case["question"]}], system=ROUTING["system"],
                         tools=as_claude_tools(VERSIONS[label]), max_tokens=200, temperature=0, seed=7,
                         offline=tool_call(case["recorded"][label]))
            picked = reply.tool_uses[0]["name"] if reply.tool_uses else "(no tool call)"
        except SetupError:
            raise                           # the back end is not ready: stop with advice
        except LabError:
            picked = "(unusable reply)"     # e.g. a local model named a tool that is not in the list
        rows.append([case["id"], picked, case["expect"][label], "ok" if picked == case["expect"][label] else "WRONG"])
    return rows


def side_by_side(findings: list[dict]) -> dict:
    """Strategy 'new tool name': every V1 tool stays, and each tool with a
    breaking difference is offered next to it under a new name."""
    broken = {finding["tool"] for finding in findings if finding["verdict"] == BREAKING}
    tools = dict(V1)
    for name, tool in V2.items():
        if name not in V1:
            tools[name] = tool
        elif name in broken:
            tools[name + "_v2"] = dict(tool, name=name + "_v2")
    return tools


def twins(tools: dict) -> int:
    """Pairs of tools that do the same job: the model must choose between them."""
    jobs = [OPS[name.removesuffix("_v2")] for name in tools]
    return len(jobs) - len(set(jobs))


def choose_strategy(card: dict) -> tuple[str, str]:
    """How to ship one change. The order of the questions is the rule."""
    if not card["breaking"]:
        return "in place", "nothing recorded can break; replay anyway"
    if card["one_team_deploys_all_clients"]:
        return "in place, with its callers", "one release changes both sides"
    if card["many_tools_or_auth"]:
        return "new server (new URL)", "clients move one at a time"
    if card["meaning_changes"]:
        return "new tool name", "one name must never mean two things"
    return "additive", "serve both shapes, remove the old one later"


def old_shape_calls(rng: random.Random, days: int) -> dict[str, list[int]]:
    """SIMULATED: calls per day that still use the old input shape, per client."""
    log = {}
    for client in PLAN["clients"]:
        row = []
        for day in range(1, days + 1):
            if client["runs_on_days"] is not None:            # a job that only runs on certain days
                row.append(client["calls_per_day"] if day in client["runs_on_days"] else 0)
            elif day < client["migrates_on_day"]:
                row.append(round(client["calls_per_day"] * rng.uniform(0.85, 1.15)))
            elif day < client["migrates_on_day"] + client["tail_days"]:
                row.append(round(client["calls_per_day"] * 0.1))   # sessions that began before the switch
            else:
                row.append(0)
        log[client["name"]] = row
    return log


def first_day_after_quiet(total: list[int], quiet: int) -> int | None:
    """The first day that follows `quiet` days in a row without an old-shape call."""
    run = 0
    for day, calls in enumerate(total, 1):
        run = run + 1 if calls == 0 else 0
        if run == quiet:
            return day + 1
    return None


# --- Environments, drift, roll-out (steps 7 to 10) -------------------------------

def rule_matches(rule: str, tool_name: str) -> bool:
    """Does a Claude Code permission rule cover this MCP tool? The forms are
    mcp__<server> (all its tools), mcp__<server>__* and mcp__<server>__<tool>.
    A settings file SKIPS an mcp__ rule with parentheses: it matches nothing."""
    if "(" in rule:
        return False
    if rule.count("__") == 1:
        return tool_name.startswith(rule + "__")
    return fnmatch.fnmatchcase(tool_name, rule)


def decide(permissions: dict, tool_name: str, mode: str = "default") -> str:
    """Deny rules first, then ask, then allow; the first match decides. With no
    match the mode decides: a prompt in the default mode, a denial in dontAsk
    (which denies every call that would otherwise prompt). Other modes are
    left out to keep this evaluator small."""
    for kind in ("deny", "ask", "allow"):
        if any(rule_matches(rule, tool_name) for rule in permissions.get(kind, [])):
            return "deny" if kind == "ask" and mode == "dontAsk" else kind
    return "deny" if mode == "dontAsk" else "ask"


def exposed(toolset: dict, tool_names) -> list[str]:
    """Which tools an MCP connector request offers the model: a tool's entry in
    `configs` beats `default_config`, which beats the default (enabled)."""
    default = toolset.get("default_config", {}).get("enabled", True)
    return [name for name in tool_names if toolset.get("configs", {}).get(name, {}).get("enabled", default)]


def check_token(server_url: str, token: dict, need: str, now: int = 1_000) -> str:
    """What a protected MCP server does with the bearer token of EVERY request:
    401 = not a valid token for me, 403 = valid, but the scope is missing."""
    if token["aud"] != server_url:
        return "401 wrong audience"
    if token["exp"] <= now:
        return "401 expired"
    return "200" if need in token["scope"].split() else "403 insufficient_scope"


def parity(envs: list[dict]) -> tuple[list[list], int]:
    """Compare the manifests key by key. Each key is expected to 'differ'
    everywhere, to 'match' everywhere, or follows the open 'release'."""
    rows, drift = [], 0
    for key, expectation in SETUP["expect"].items():
        values = [fingerprint(VERSIONS[env[key]]) if key == "tool_list"
                  else ", ".join(env[key]) if isinstance(env[key], list)
                  else str(env[key]).replace("https://", "").replace(".spoke-sprocket.example/mcp", "") for env in envs]
        distinct = len(set(values))
        if expectation == "differ":
            verdict = "ok, differs on purpose" if distinct == len(values) else "DRIFT: two environments share it"
        elif expectation == "match":
            verdict = "ok, the same" if distinct == 1 else "DRIFT: must be the same"
        else:
            verdict = "the same" if distinct == 1 else "roll-out open: must match when it closes"
        drift += verdict.startswith("DRIFT")
        rows.append([key, *values, verdict])
    return rows, drift


def stale_rules(env: dict) -> list[str]:
    """Rules that name a tool this environment's server does not list."""
    prefix = f"mcp__{env['server_name']}__"
    return [rule for kind in ("allow", "ask", "deny") for rule in env["permissions"][kind]
            if rule.startswith(prefix) and "*" not in rule and rule[len(prefix):] not in VERSIONS[env["tool_list"]]]


def bucket(session: str) -> int:
    """A stable number from 0 to 99 for a session. A session is on the canary
    when its bucket is below the stage's percentage, so a larger percentage
    only ever ADDS sessions. (Not Python's hash(): it changes per process.)"""
    return int(hashlib.sha256(session.encode("utf-8")).hexdigest(), 16) % 100


def run_window(rng: random.Random, percent: int, sessions: list[tuple[str, dict]], totals: dict) -> None:
    """SIMULATED traffic for one observation window. Every call is really sent
    to the stub server: V1 on the control arm, release 2.1.0 on the canary,
    whose build has one defect no schema shows: it compares part numbers
    case-sensitively. A small share of calls fails on both arms as noise."""
    plan = PLAN["rollout"]
    for _ in range(plan["calls_per_window"]):
        session, client = rng.choice(sessions)
        tool, sku = rng.choice(client["tools"]), rng.choice(sorted(PARTS))
        if rng.random() < client["lowercase_share"]:
            sku = sku.lower()                      # typed by a customer, passed on as it came
        arguments = {"query": PARTS[sku.upper()]["name"].split()[0]} if tool == "parts_search" else {"part_no": sku}
        if tool in ("reserve_part", "supplier_eta"):
            arguments["quantity"] = 1
        if tool == "reserve_part":
            arguments["booking_id"] = "B-0001"
        canary = bucket(session) < percent
        result = serve(ADDITIVE if canary else V1, tool, arguments, case_sensitive=canary)
        failed = "error" in result or result["isError"] or rng.random() < plan["baseline_error_rate"]
        arm = totals["canary" if canary else "control"]
        arm["calls"] += 1
        arm["errors"] += failed
        if canary:
            totals["canary_sessions"].add(session)
            if tool == "reserve_part" and not failed:
                totals["canary_holds"].append(result["structuredContent"])   # the hold as this build wrote it


def gate(control: dict, canary: dict) -> tuple[str, str]:
    """The health gate of one stage. Three answers, not two: with too few
    canary calls the honest answer is WAIT. ROLL BACK needs the canary's error
    rate to exceed the control's by more than the agreed gap AND by more than
    twice the standard error of the difference, so noise alone rarely triggers
    it (each look still carries a small false-alarm chance, and repeated looks
    add up). Example: 9% of 200 against 2% of 3,800 gives a standard error of
    sqrt(0.09*0.91/200 + 0.02*0.98/3800) = 0.020; a 7-point gap is 3.4 of them."""
    plan = PLAN["rollout"]
    if canary["calls"] < plan["min_canary_calls"]:
        return "WAIT", f"{canary['calls']} canary calls, the gate needs {plan['min_canary_calls']}"
    p_control, p_canary = control["errors"] / control["calls"], canary["errors"] / canary["calls"]
    gap = p_canary - p_control
    noise = 2 * math.sqrt(p_control * (1 - p_control) / control["calls"] + p_canary * (1 - p_canary) / canary["calls"])
    if gap > plan["max_error_gap"] and gap > noise:
        return "ROLL BACK", f"gap {100 * gap:.1f} points: over the {100 * plan['max_error_gap']:.0f}-point limit and over noise ({100 * noise:.1f})"
    return "PROCEED", f"gap {100 * gap:.1f} points, limit {100 * plan['max_error_gap']:.0f}, noise {100 * noise:.1f}"


def main() -> None:
    show.title("Lesson 10.4: Changing a tool without breaking the agent")
    provider = current_provider()

    show.step("1. The change request: one server, two tool lists")
    # The parts server of the bicycle workshop Spoke & Sprocket is an MCP
    # server with five tools. Three clients call it: the service desk agent,
    # the booking agent and a nightly stock report. Release 2.0.0 is to bring:
    for line in SERVER["change_request"]:
        print("    - " + line)
    print()
    # A TOOL DEFINITION is all a client knows about a tool. In MCP it holds a
    # name and an inputSchema, and optionally a description (in practice
    # always give one: the model picks by it), an outputSchema (the shape of
    # `structuredContent` in a result) and annotations (hints such as
    # readOnlyHint). Three parties depend on it: the MODEL reads name,
    # description and input schema as prompt text, the CALLER fills in the
    # arguments, the READER of a result relies on its fields.
    show.table([[name, ", ".join(tool["inputSchema"]["required"]), ", ".join(tool["outputSchema"]["properties"]),
                 ", ".join(hint for hint, on in tool["annotations"].items() if on) or "-"]
                for name, tool in V1.items()], ["tool in release 1.4.2", "required input", "result fields", "hints"])
    show.value("fingerprint of 1.4.2", fingerprint(V1))
    show.value("fingerprint of 2.0.0", fingerprint(V2))
    show.note("Five small edits, one commit on the server. Nobody on the agent side changed anything.")

    show.step("2. Ship it in place: replay the recorded traces")
    # A REPLAY needs no model. Each trace is something a client did on release
    # 1.4.2: the calls it sent and the result fields it then used. We send the
    # same calls to a candidate and check both directions. That is cheap, exact
    # and repeatable, and blind to one thing: what the model would do
    # DIFFERENTLY on the new definitions (step 4). The control comes first: a
    # trace that fails on the version it was recorded on is a broken test.
    baseline, naive = flips_on(V1), flips_on(V2)
    show.value("1.4.2 (the control)", f"{len(TRACES) - len(baseline)} of {len(TRACES)} traces pass")
    show.value("2.0.0, shipped in place", f"{len(TRACES) - len(naive)} of {len(TRACES)} pass, {len(naive)} flips")
    kinds: dict[str, list] = {}
    for flip in naive:
        kinds.setdefault(flip["kind"], []).append(flip)
    for kind, items in kinds.items():
        print(f"\n    {kind}: {len(items)} flips, for example {items[0]['id']}")
        print(f"        {items[0]['detail']}")
    print()
    clients = sorted({trace["client"] for trace in TRACES})
    show.table([[client, sum(trace["client"] == client for trace in TRACES),
                 sum(flip["client"] == client for flip in naive)] for client in clients],
               ["client", "traces", "flips on 2.0.0"])
    show.say(f"""
        This is the FLIP REPORT: not an average, a list of runs that worked and now do
        not (lesson 7.4 reads one for a prompt change). {len(naive)} of {len(TRACES)} recorded runs
        break on the day the server is deployed. A rejected call is at least visible:
        the model gets a tool execution error it may correct and retry. An unknown
        tool is a protocol error, which the client may not even pass on and which the
        model is unlikely to fix. An unreadable result is the quiet one: the server
        answered, and the client's code met a field that is gone or a value it has no
        branch for.
    """)

    show.step("3. Classify every difference: compatible, breaking or behaviour")
    # The replay shows THAT traces break. A differ says WHY, and it also finds
    # what no recorded trace happens to cover. The rule it applies:
    #   inputs   the server may ask for less and accept more
    #   outputs  the server may add fields, never remove one, and never return
    #            a value the old schema did not allow
    # So one edit gets opposite verdicts on the two sides: dropping an enum
    # value breaks an input and is harmless in an output; adding one, the reverse.
    findings = diff_tools(V1, V2)
    show.table([[f["tool"], f["change"], f["verdict"], f["why"]] for f in findings],
               ["tool", "difference", "verdict", "why"])
    count = {verdict: sum(f["verdict"] == verdict for f in findings) for verdict in (BREAKING, BEHAVIOUR, COMPATIBLE)}
    show.value("findings", f"{count[BREAKING]} breaking, {count[BEHAVIOUR]} behaviour, {count[COMPATIBLE]} compatible")
    # Prediction against observation: is every flip at a tool with a breaking finding?
    print()
    show.table([[name, sum(f["tool"] == name and f["verdict"] == BREAKING for f in findings),
                 sum(any(call["tool"] == name for call in trace["calls"]) for trace in TRACES),
                 sum(flip["tool"] == name for flip in naive)] for name in V1],
               ["tool", "breaking findings", "traces that call it", "traces that fail at it"])
    show.say("""
        Read the two tables together. Every flip sits at a tool with a breaking
        finding, and supplier_eta, whose only change loosens an input, has none. But a
        breaking finding does not break every trace: only the searches that used the
        dropped category fail. The differ tells you what CAN break, the replay how
        much of your real traffic it touches. Five traces fail at parts_lookup before
        they reach reserve_part, so one failure hides another. And the findings marked
        "behaviour" break no schema rule at all.
    """)

    show.step("4. A description is behaviour: the routing check")
    # The model picks a tool from names and descriptions. They are prompt text,
    # so rewording one is a prompt change: it can move traffic between tools
    # without a single schema difference. Release 2.0.0 tells the model to use
    # parts_search "first for any question about a part". The check: six
    # labelled requests, asked once with each tool list (lesson 4.4 builds this
    # check for a whole tool set). A model answers; offline, picks are recorded.
    if provider == "offline":
        show.note("RECORDED picks from 04_routing_cases.json, written by hand to show how the result is "
                  "read. Illustrative, not a measurement of any model.")
    elif provider == "claude" and claude_model() in pricing.MODELS:
        sent = sum(estimate_tokens(json.dumps(as_claude_tools(VERSIONS[label])) + ROUTING["system"] + case["question"])
                   for label in ("v1", "v2") for case in ROUTING["cases"])
        cost = pricing.cost_usd(claude_model(), input_tokens=sent, output_tokens=2 * len(ROUTING["cases"]) * 100)
        show.note(f"Sending {2 * len(ROUTING['cases'])} short requests to {claude_model()}: about ${cost:.3f} "
                  f"at list prices ({pricing.PRICE_SNAPSHOT}), an estimate from the text you send. The API "
                  "also adds a tool-use system prompt to every request that carries tools (a few hundred "
                  "tokens; the pricing page lists it per model), so expect somewhat more.")
    picks = {label: routing_check(label) for label in ("v1", "v2")}
    show.table([[old[0], case["question"][:44], old[1], new[1], new[2]]
                for case, old, new in zip(ROUTING["cases"], picks["v1"], picks["v2"])],
               ["case", "request", "picked on 1.4.2", "picked on 2.0.0", "expected on 2.0.0"])
    right = {label: sum(row[3] == "ok" for row in rows) for label, rows in picks.items()}
    moved = [new[0] for old, new in zip(picks["v1"], picks["v2"]) if old[3] == "ok" and new[3] != "ok"]
    show.value("right tool, 1.4.2", f"{right['v1']} of {len(ROUTING['cases'])}")
    show.value("right tool, 2.0.0", f"{right['v2']} of {len(ROUTING['cases'])}")
    show.value("right before, wrong now", ", ".join(moved) or "none in this run")
    show.say("""
        A request that moves from stock_check to parts_search still gets an answer, so
        no error rate shows it. It gets a list of parts where it wanted a number on
        the shelf, and one more model call to recover. If your run shows no moved
        request, that is one result on six cases with one model: repeat the check on
        the model you ship, and whenever that model changes. Either way a reworded
        description goes through the same gate as a reworded prompt.
    """)

    show.step("5. Four ways to ship the same change")
    # Each strategy is replayed against the same 40 traces:
    #   in place       replace the tool list (step 2)
    #   additive       add the new shape next to the old: `sku` is accepted as
    #                  well as `part_no`, both come back, `site` has a default,
    #                  a three-valued `availability` sits beside the old
    #                  `status`. The rename of reserve_part is dropped and the
    #                  new wording of parts_search is held back (it failed step
    #                  4). One description does change, that of parts_lookup,
    #                  so 2.1.0 owes a routing check of its own (step 9).
    #                  "Exactly one of sku and part_no" is checked in the
    #                  handler (see serve()): per Claude Code's MCP page the
    #                  Claude API takes no anyOf / oneOf / allOf at the root of
    #                  an input schema, and the server must check it anyway.
    #   new tool name  keep every old tool, offer the reshaped ones beside it
    #   new server     run 2.0.0 at a second URL under a second server name
    both = side_by_side(findings)
    show.table([
        ["in place (2.0.0)", len(naive), len(V2), tokens_of(V2), twins(V2), "everything, on the server's release day"],
        ["additive (2.1.0)", len(flips_on(ADDITIVE)), len(ADDITIVE), tokens_of(ADDITIVE), twins(ADDITIVE),
         "nothing now; use sku before part_no goes"],
        ["new tool names", len(flips_on(both)), len(both), tokens_of(both), twins(both),
         "nothing now; later switch the names it calls"],
        ["new server, 2 URLs", len(flips_on(V1)), f"{len(V1)} (or {len(V1) + len(V2)})",
         f"{tokens_of(V1)} (or {tokens_of(V1) + tokens_of(V2)})", f"0 (or {len(V1) + len(V2) - len(set(OPS.values()))})",
         "a config entry, a credential, every rule"],
    ], ["strategy", "flips", "tools", "definition tokens", "twin pairs", "what a client has to change"])
    show.say("""
        Three strategies keep every recorded trace working. They differ in what they
        cost while both shapes exist. Additive costs a few tokens and a clean-up
        later. New tool names put twins in front of the model: two tools for one job,
        and a choice on every request (step 4 again). A second server costs nothing
        for a client that connects to one of them; the figures in brackets are for a
        client that connects to both while it moves. The token figures are estimates
        (four characters per token). Whichever you pick, a changed tool definition
        also invalidates the prompt cache of conversations that carry it (lesson 9.6).
    """)
    show.table([[card["change"], *choose_strategy(card)] for card in PLAN["strategy_cards"]],
               ["the change", "ship it", "because"])

    show.step("6. The deprecation window: when may the old shape go?")
    # An additive change leaves a debt: one day the old shape is removed, and
    # that is the breaking change you postponed. The server can count who
    # still uses the old INPUT shape (a call with part_no, or to an old tool
    # name) per client: the caller's token says who it is, and in the current
    # MCP revision clients should also name themselves on each request.
    window = PLAN["window"]
    usage = old_shape_calls(random.Random(PLAN["seed"]), window["days"])
    total = [sum(day) for day in zip(*usage.values())]
    show.table([[f"{week + 1} (days {7 * week + 1}-{7 * week + 7})",
                 *[sum(row[7 * week:7 * week + 7]) for row in usage.values()], sum(total[7 * week:7 * week + 7])]
                for week in range(window["days"] // 7)], ["week", *usage, "old-shape calls"])
    show.note("Simulated traffic. In your system this table comes from the server's request log.")
    rows = []
    for policy, day in [(f"the announced date, day {window['announced_removal_day']}", window["announced_removal_day"]),
                        ("after 14 days without an old call", first_day_after_quiet(total, 14)),
                        ("after 35 days without an old call", first_day_after_quiet(total, 35))]:
        if day is None:
            last = {name: max((d for d, calls in enumerate(row, 1) if calls), default=0) for name, row in usage.items()}
            latest = max(last, key=last.get)
            rows.append([policy, "not yet", 0, f"{latest} still called on day {last[latest]}"])
        else:
            hit = {name: sum(row[day - 1:]) for name, row in usage.items() if sum(row[day - 1:])}
            rows.append([policy, f"day {day}", sum(hit.values()), ", ".join(hit) or "nobody"])
    show.table(rows, ["removal rule", "old shape removed on", "calls broken afterwards", "who"])
    show.say("""
        A date in an announcement is a hope. A quiet period is evidence, but only if
        it is longer than the slowest caller's cycle: fourteen quiet days miss a job
        that runs once a month. So remove the old shape after a quiet period longer
        than the longest cycle you know of, and when a caller is still there, talk to
        its owner instead of waiting. One limit remains: the server sees who SENDS
        the old input, not who still READS an old output field. That is found on the
        client side, by replaying its traces against a build without the field.
    """)

    show.step("7. One server per environment: same tools, different credentials")
    # Tempting: one server, and an `environment` argument on the tools that
    # write. Now let an agent hold stock freely in staging and only after
    # approval in production. In Claude Code a permission rule names a SERVER
    # and a TOOL (mcp__<server>__<tool>). Allow rules for MCP tools take no
    # argument pattern, and a settings file skips an mcp__ rule written with
    # parentheses. (A deny rule on an argument can be passed with --disallowedTools.)
    one_server = [("allow mcp__parts__reserve_part", {"allow": ["mcp__parts__reserve_part"]}),
                  ("allow mcp__parts__reserve_part(environment:staging)",
                   {"allow": ["mcp__parts__reserve_part(environment:staging)"]})]
    rows = [[rule, f"reserve_part(environment={target})", decide(permissions, "mcp__parts__reserve_part"),
             decide(permissions, "mcp__parts__reserve_part", "dontAsk")]
            for rule, permissions in one_server for target in ("staging", "production")]
    for env in ENVS:
        name = f"mcp__{env['server_name']}__reserve_part"
        rows.append([f"{env['name']}: its own server and rules", name.removeprefix("mcp__"),
                     decide(env["permissions"], name), decide(env["permissions"], name, "dontAsk")])
    show.table(rows, ["rule in settings", "the call", "default mode", "dontAsk mode"])
    show.say("""
        With one server the rule cannot tell staging from production: both calls are
        allowed, or (with the rule that is skipped) both fall through to a prompt.
        With one server per environment the server name carries the environment: the
        rules are free in dev and staging and ask in production, and an unattended
        run in dontAsk mode is denied there. It fails closed.
    """)
    # A rule is checked on the CLIENT. The boundary that holds even when a
    # config points at the wrong URL is on the SERVER: one audience per token.
    tokens = {env["name"]: {"aud": env["token_audience"], "scope": "parts:read parts:write", "exp": 2_000}
              for env in ENVS}
    show.table([[f"token issued for {holder}", *[check_token(env["url"], token, "parts:write") for env in ENVS]]
                for holder, token in tokens.items()], ["presented to ->", *[env["name"] for env in ENVS]])
    # NO TOKEN PASSTHROUGH. When the parts server calls the supplier's API it
    # is a client of that API and uses a credential of its own. The MCP
    # authorization specification forbids forwarding the token it received:
    # that token names the parts server as its audience. (Lesson 4.6 builds
    # the sign-in flow; lesson 15.5 covers running without a stored key.)
    supplier = "https://api.northgate-cycles.example"
    show.value("caller's token, forwarded", check_token(supplier, tokens["production"], "orders:read") + " at the supplier's API")
    show.value("the server's own token", check_token(supplier, {"aud": supplier, "scope": "orders:read", "exp": 2_000}, "orders:read"))

    show.step("8. Drift between environments: a parity diff")
    # Three environments mean three configurations, and "tested in staging"
    # only means something while they agree where they should. Each key has an
    # expectation: must differ (address, audience, credential), must match
    # (protocol, time limit, beta header), or follows the open roll-out.
    rows, drift = parity(ENVS)
    show.table(rows, ["key", *[env["name"] for env in ENVS], "verdict"])
    stale = {env["name"]: stale_rules(env) for env in ENVS if stale_rules(env)}
    for name, rules in stale.items():
        show.value(f"stale rule, {name}", ", ".join(rules) + " (the server lists no such tool)")
    show.value("findings", f"{drift} drift, {sum(map(len, stale.values()))} stale rule, "
               f"{sum('roll-out' in row[-1] for row in rows)} keys that an open roll-out explains")
    show.say("""
        Each DRIFT row is a way for staging to pass and production to fail. In the
        data as shipped: staging reads the PRODUCTION credential (one paste away from
        writing to production, and the reason for the audience check of step 7);
        production speaks only the older protocol revision, waits four times longer
        for a tool, and sends the older connector header, so it cannot pin the tool
        list the others pin. The stale rule allows a tool that does not exist, and
        no error will ever mention it. Run this diff in CI.
    """)

    show.step("9. A staged roll-out, a health gate and a rollback that was tested")
    # Release 2.1.0 (the additive one) passed the replay in step 5. The differ
    # has not seen it yet, so run it: nothing breaking, and one behaviour
    # finding, a reworded description, which owes the routing check of step 4
    # before any traffic. All of that proves the cases you recorded, not the
    # ones you did not. The third net is live traffic in stages: a small share
    # of sessions first, a gate between stages, an agreed reaction. Assignment
    # is sticky per session: an agent that sees two tool lists in one
    # conversation is its own incident.
    checked = diff_tools(V1, ADDITIVE)
    tally = {verdict: sum(f["verdict"] == verdict for f in checked) for verdict in (BREAKING, BEHAVIOUR, COMPATIBLE)}
    owed = ", ".join(f"{f['tool']} {f['change']}" for f in checked if f["verdict"] == BEHAVIOUR) or "none"
    show.value("differ, 1.4.2 -> 2.1.0", f"{tally[BREAKING]} breaking, {tally[BEHAVIOUR]} behaviour, {tally[COMPATIBLE]} compatible")
    show.value("routing check owed for", owed)
    print()
    plan, rng = PLAN["rollout"], random.Random(PLAN["seed"])
    weights = [client["share"] for client in PLAN["clients"]]
    sessions = [(f"session-{number:04d}", rng.choices(PLAN["clients"], weights)[0]) for number in range(plan["sessions"])]
    totals = {"control": {"calls": 0, "errors": 0}, "canary": {"calls": 0, "errors": 0},
              "canary_sessions": set(), "canary_holds": []}
    rows, verdict = [], "PROCEED"
    for percent in plan["stages_percent"]:
        for window_number in range(1, plan["max_windows_per_stage"] + 1):
            run_window(rng, percent, sessions, totals)
            verdict, why = gate(totals["control"], totals["canary"])
            rows.append([f"{percent}%", window_number, totals["canary"]["calls"],
                         f"{100 * totals['canary']['errors'] / max(1, totals['canary']['calls']):.1f}%",
                         f"{100 * totals['control']['errors'] / max(1, totals['control']['calls']):.1f}%", verdict, why])
            if verdict != "WAIT":
                break
        if verdict != "PROCEED":
            break
    show.table(rows, ["stage", "window", "canary calls", "canary errors", "control errors", "gate", "reason"])
    show.note("Simulated traffic through the stub server; counts add up over the windows. Not a measurement.")
    trace_41 = {"calls": [{"tool": "parts_lookup", "arguments": {"part_no": "sp-1042"}, "reads": ["part_no", "in_stock"]}]}
    show.value("trace 41 on 1.4.2", replay(trace_41, V1) or "passes")
    show.value("trace 41 on the 2.1.0 build", (replay(trace_41, ADDITIVE, case_sensitive=True) or ["", "passes"])[1])
    show.say(f"""
        The gate ended at the {rows[-1][0]} stage with {verdict}. The defect is one no schema
        shows: the 2.1.0 build compares part numbers case-sensitively, and the booking
        agent sometimes passes on a part number as the customer typed it. None of the
        40 recorded traces had a lower-case part number. {len(totals['canary_sessions'])} of {plan['sessions']} sessions
        had met that build by then; released to everyone at once, all {plan['sessions']} would have.
        The failing call is now trace 41: the next candidate meets it in the replay,
        before any traffic (lesson 12.5).
    """)
    # THE ROLLBACK DRILL, run before the roll-out, not during the incident.
    # Sending traffic back is the easy third of a rollback. The other two:
    # STATE (can the old version read what the new one wrote?) and SESSIONS
    # (one that already holds the new tool list sends new-shape calls). The
    # state check runs on the holds the canary really wrote. They pass:
    # 2.1.0 left reserve_part alone. So the state row of the table is a WHAT
    # IF: the same holds as a build would store them that had moved the key
    # to `sku` (as 2.0.0 did in parts_lookup), and as one that wrote both keys.
    holds, on_canary = totals["canary_holds"], len(totals["canary_sessions"])
    needs = V1["reserve_part"]["outputSchema"]["required"]      # the fields 1.4.2 reads back from a hold
    unreadable = lambda records: sum(any(field not in record for field in needs) for record in records)  # noqa: E731
    sku_only = [{("sku" if field == "part_no" else field): value for field, value in hold.items()} for hold in holds]
    both_keys = [dict(hold, sku=hold["part_no"]) for hold in holds]
    refused = sum(serve(V1, "parts_lookup", {"sku": "SP-1042", "site": "mill_lane"})["isError"] for _ in range(on_canary))
    show.value("holds the canary wrote", f"{len(holds)}, of which {unreadable(holds)} unreadable by 1.4.2 (reserve_part did not change)")
    show.table([
        ["traffic back on 1.4.2", f"{len(flips_on(V1))} of {len(TRACES)} traces fail", "the same"],
        ["holds, IF the build stored `sku` only", f"{unreadable(sku_only)} of {len(holds)} unreadable by 1.4.2",
         f"{unreadable(both_keys)} of {len(holds)}: both keys were written"],
        ["sessions holding the new list", f"{refused} of {on_canary} next calls refused",
         "0: they finish on 2.1.0, then it stops"],
    ], ["rollback check", "switch and hope", "prepared rollback"])
    show.note("A rollback is tested when all three rows have been run. Until then it is a plan.")

    show.step("10. The same ideas in MCP and in Claude's products")
    # HOW A CLIENT LEARNS OF A CHANGE. A server that declares the tools
    # capability with listChanged sends notifications/tools/list_changed, and
    # the client asks tools/list again. In the current MCP revision
    # (2026-07-28) the notification travels on a subscriptions/listen stream
    # the client opened, and every tools/list result carries ttlMs: how long
    # the client may treat the list as fresh. So a new list reaches clients at
    # different moments: plan for both shapes being in use at once. Claude
    # Code refetches on that notification and keeps the old list if that fails.
    # THE PROTOCOL HAS VERSIONS TOO. In 2026-07-28 there is no handshake: each
    # request names its revision, a server answers an unsupported one with
    # UnsupportedProtocolVersionError (-32022) and the list it supports, and
    # server/discover returns supportedVersions. Older clients open with
    # `initialize` and fail against a server that speaks only the new revision.
    show.table([
        ["tool definition", "name, description, inputSchema, outputSchema, annotations", "MCP tools/list"],
        ["result contract", "structuredContent (fits outputSchema) + the same JSON as text", "MCP tools/call"],
        ["a list changed", "notifications/tools/list_changed; ttlMs on the list", "MCP"],
        ["server revisions", "server/discover -> supportedVersions", "MCP 2026-07-28"],
        ["tools a request offers", "mcp_toolset: default_config, configs.<tool>.enabled", "MCP connector"],
        ["freeze the tool list", "mcp_tool_listing block -> `tools` on the mcp_toolset", "beta mcp-client-2026-09-15"],
        ["who gets which server", "local, project (.mcp.json), user scope; ${VAR} in url, headers", "Claude Code"],
        ["what runs unasked", "mcp__<server>, mcp__<server>__*, mcp__<server>__<tool>", "Claude Code permissions"],
        ["a check in code first", "PreToolUse hook, matcher mcp__parts_prod__.*", "Claude Code hooks"],
        ["which servers may load", "allowedMcpServers with serverUrl (a name is only a label)", "managed settings"],
    ], ["what", "field, block or rule", "where"])
    # The MCP connector lets the Messages API call a remote server itself. Its
    # header mcp-client-2026-09-15 (accepted on the Claude API and on Claude
    # Models on Google Cloud (Anthropic managed); Claude Platform on AWS and
    # Microsoft Foundry take mcp-client-2025-11-20) adds PINNING: the response
    # starts with an mcp_tool_listing block, and once you copy its tools into
    # the toolset the API uses exactly those and stops asking the server: a
    # rollback point.
    prod = ENVS[-1]
    pinned = [{"name": name, "description": V1[name]["description"][:38] + " ...", "input_schema": "{...}"}
              for name in ("parts_lookup", "stock_check")]
    request = claude_request(
        [{"role": "user", "content": "Is SP-1042 on the shelf?"}], max_tokens=300,
        tools=[{"type": "mcp_toolset", "mcp_server_name": prod["server_name"], "default_config": {"enabled": False},
                "configs": {name: {"enabled": True} for name in ("parts_lookup", "stock_check")}, "tools": pinned}],
        extra={"claude": {"betas": ["mcp-client-2026-09-15"], "mcp_servers": [
            {"type": "url", "url": prod["url"], "name": prod["server_name"],
             "authorization_token": "<access token for the production audience>"}]}})
    show.data(request, "client.beta.messages.create(**this) - shown, not sent (definitions shortened)")
    # A RENAME ALSO MOVES YOUR GUARDS. Rules and connector configs are keyed
    # by tool name. Rename reserve_part to hold_part (as 2.0.0 did): per the
    # connector's page an unknown name in `configs` is a logged warning, no error.
    prefix = f"mcp__{prod['server_name']}__"
    one_by_one = {"default_config": {"enabled": False}, "configs": {name: {"enabled": True} for name in list(V1)[:3]}}
    switched_off = {"configs": {"reserve_part": {"enabled": False}}}
    guards = {
        "connector: tools enabled one by one": lambda tools, tool: "offered" if tool in exposed(one_by_one, tools) else "hidden",
        "connector: reserve_part switched off": lambda tools, tool: "offered" if tool in exposed(switched_off, tools) else "hidden",
        "rules: named allows, ask on the tool": lambda tools, tool: decide(prod["permissions"], prefix + tool),
        "rules: allow the server, ask on the tool":
            lambda tools, tool: decide({"allow": [prefix + "*"], "ask": [prefix + "reserve_part"]}, prefix + tool),
        "rules: allow the server, deny the tool":
            lambda tools, tool: decide({"allow": [prefix + "*"], "deny": [prefix + "reserve_part"]}, prefix + tool),
    }
    rows = [[label, guard(V1, "reserve_part"), guard(V2, "hold_part")] for label, guard in guards.items()]
    show.table([[*row, "FAILS OPEN" if row[2] in ("offered", "allow") else "still closed"] for row in rows],
               ["guard on the tool that writes", "reserve_part (1.4.2)", "hold_part (2.0.0)", "after the rename"])
    show.note("Name what you ALLOW. A guard that names what it blocks stops working on the day the "
              "name changes, and nothing reports it.")
    # Hints are behaviour as well. Per Claude Code's MCP page a tool marked
    # readOnlyHint runs in parallel with other read-only calls, and a pending
    # call to a tool marked readOnlyHint or idempotentHint can be sent once
    # more after a dropped connection: on a tool that writes, a breaking change.

    show.step("11. What to measure in your own system")
    show.table([
        ["tool-list fingerprint per environment", "the server's tools/list, hashed", "a change nobody announced"],
        ["flips on replay", f"{len(naive)} of {len(TRACES)} for 2.0.0 here", "gate: zero, or each one explained"],
        ["routing agreement", f"{right['v2']} of {len(ROUTING['cases'])} on 2.0.0 here", "rerun on every model change"],
        ["tool error rate by version", "isError and protocol errors, per arm", "the gate of step 9"],
        ["old-shape calls per client per day", "the server's request log", "the removal rule of step 6"],
        ["drift and stale rules", f"{drift} and {sum(map(len, stale.values()))} here", "zero outside an open roll-out"],
        ["rollback drill", "the three checks of step 9, dated", "run before each roll-out"],
    ], ["measure", "value or source", "what it is for"])
    show.note("If you operate only the client, the first three rows are still yours: fingerprint the "
              "list you were given, keep traces, and replay them when the fingerprint changes.")

    show.takeaways([
        "A tool definition is a contract with three readers: the model, the caller and whoever reads "
        "the result. A server may ask for less and accept more; it may add result fields, never "
        "remove one or return a value the old schema did not allow.",
        "Classify with a differ, then replay recorded traces against old and new and read the flips. "
        "The differ says what can break, the replay how much real traffic it touches.",
        "Descriptions and hints are behaviour. A reworded description needs a routing check on the "
        "model you ship, because no schema check and no replay can see it.",
        "Prefer additive changes, a new tool name when the meaning changes, a new server when much "
        "changes at once. Remove the old shape on evidence: a quiet period longer than the slowest cycle.",
        "Give each environment its own server, address and token audience, never forward a caller's "
        "token upstream, and diff the environments' configuration so that drift is a finding.",
        "Roll out in sticky stages behind a gate that can say wait, and test the rollback first: "
        "traffic, the data the new version wrote, and the sessions that already hold the new list.",
    ])

    # TRY THIS
    # --------
    # 1. In data/04_parts_server_versions.json, under "v2", remove "on_order" from
    #    stock_check's "status" enum. Which finding and how many flips disappear?
    # 2. Make the incident of step 9 a test. Append this line to
    #    data/04_recorded_traces.jsonl:
    #    {"id": "T41", "client": "booking-agent", "ask": "Is sp-1042 in?", "calls": [{"tool": "parts_lookup", "arguments": {"part_no": "sp-1042"}, "reads": ["part_no", "in_stock"]}]}
    #    Then, in the table of step 5, change flips_on(ADDITIVE) to
    #    flips_on(ADDITIVE, case_sensitive=True): the additive row shows 1 flip.
    #    (The sentences around the tables still describe the 40 traces as shipped.)
    # 3. In data/04_rollout_plan.json set "min_canary_calls" to 50: the gate
    #    decides sooner, but would you trust it? Then set the booking agent's
    #    "lowercase_share" to 0.05 and see how far the roll-out gets.
    # 4. In data/04_environments.json give staging its own credential name and
    #    production the newer "connector_beta". Which rows of step 8 clear?


if __name__ == "__main__":
    run_lesson(main)
