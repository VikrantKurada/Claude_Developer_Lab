"""
Lesson 16.6: Rolling out a coding agent to an organisation - policy, gateway, telemetry and a sharing bar

WHAT YOU WILL LEARN
-------------------
* Why a wiki page with "please use these settings" is not a policy, in numbers.
* How to keep an organisation's baseline as data and check it with a small
  linter against a risk profile, before it reaches anybody.
* What a developer can still change when the baseline is in force.
* Why an MCP allowlist must match on address or command and not on name.
* Where credentials should live, and why the route you choose decides how
  your policy can be delivered.
* How five alerts can find more than a long list that nobody reads.
* A review bar for shared prompts, Skills, plugins and MCP servers, and a
  roll-out in waves that finds each problem while it is still small.

WHY IT MATTERS
--------------
One developer with a coding agent is a personal choice (lesson 6.3). Sixty
developers with one are sixty small systems that can run commands, reach your
network and spend money. If each laptop has its own rules, nobody can answer
simple questions: which machines follow the policy, who spent this, which
shared Skill can run a shell? This lesson builds the things that answer them.

HOW TO RUN
----------
    python run.py 16.6                    step 5 asks your local model to draft a policy overlay
    python run.py 16.6 --offline          scripted replies, the same output every run
    python run.py 16.6 --provider claude  step 5 makes one or two small Claude calls

WORDS USED
----------
baseline         the settings every machine in a group must have.
managed settings the settings that an administrator delivers to Claude Code. They win
                 over every file a developer can write.
overlay          the extra settings a stricter group needs on top of the baseline.
risk profile     a short list of what must be true for a group, written as data.
linter           a program that reads a file and reports mistakes; it changes nothing.
allowlist        a list of what may run. Everything else is refused.
denylist         a list of what may not run. Everything else is left alone.
gateway          a server between the developers and the model. It holds the real
                 provider credential and gives each person one of their own.
MDM              mobile device management: the tool IT uses to push files and
                 settings to company laptops.
telemetry        the metrics and events a program reports about itself.
digest           a short fingerprint of a file. Equal digests mean equal content.
marketplace      a catalogue, usually a git repository, that plugins install from.
wave             one group of people who get a change at the same time.
"""

import copy
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, Script, chat, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (official documentation, read in December 2026)
#   https://code.claude.com/docs/en/managed-settings           levels, delivery, what stays changeable
#   https://code.claude.com/docs/en/server-managed-settings    delivery from the admin console, limits
#   https://code.claude.com/docs/en/settings-reference         every key, its scope and minimum version
#   https://code.claude.com/docs/en/settings-example           a full organisation example
#   https://code.claude.com/docs/en/admin-setup                the administrator's decision list
#   https://code.claude.com/docs/en/managed-mcp                allowlist and denylist matching
#   https://code.claude.com/docs/en/llm-gateway-rollout        gateway credentials and distribution
#   https://code.claude.com/docs/en/claude-apps-gateway        the gateway that ships with Claude Code
#   https://code.claude.com/docs/en/monitoring-usage           telemetry variables, metrics, events
#   https://code.claude.com/docs/en/plugins/org                plugin controls for an organisation
#   https://code.claude.com/docs/en/plugins/security           what a plugin can do, how to review one
#   https://code.claude.com/docs/en/sandbox-admin-config       sandbox roll-out per operating system
#   https://code.claude.com/docs/en/costs                      rate-limit planning, spend per setup
#   https://code.claude.com/docs/en/third-party-integrations   providers compared: sign-in, billing
#   https://code.claude.com/docs/en/amazon-bedrock             and google-vertex-ai, microsoft-foundry
#   https://code.claude.com/docs/en/model-config               pinning the model behind an alias
# These pages change often. Look a key up again before you put it in a real file.

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_16_6"     # the files this lesson writes


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def load_jsonl(name):
    lines = (DATA / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def tell(text):
    """A paragraph with an empty line before it, for use right after a table."""
    print()
    show.say(text)


POLICY = load_json("06_policy.json")
TABLES = load_json("06_tables.json")        # printed tables that hold mostly text
GATEWAY = "https://llm-gateway.spoke-sprocket.example"


# ------ Settings as data: flatten, merge, resolve -------------------------- #

def flatten(settings, prefix=""):
    """{"sandbox": {"enabled": true}} -> {"sandbox.enabled": true}.

    A branch is opened only while the catalogue knows keys below it. `env` and
    the marketplace maps hold names chosen by people, so they stay whole."""
    flat = {}
    for key, content in settings.items():
        path = prefix + key
        deeper = any(known.startswith(path + ".") for known in POLICY["keys"])
        if isinstance(content, dict) and deeper:
            flat.update(flatten(content, path + "."))
        else:
            flat[path] = content
    return flat


def apply_overlay(base, extra):
    """Put a stricter group's extra settings on top of the baseline.

    This runs on OUR side, before delivery. Group configurations in the admin
    console are not merged for one person, so a file used there must be
    complete. (On disk, Claude Code can merge drop-in files from a
    managed-settings.d folder. One complete file is still easier to lint and to
    compare by digest.)"""
    result = copy.deepcopy(base)
    for key, content in extra.items():
        if isinstance(content, dict) and isinstance(result.get(key), dict):
            result[key] = apply_overlay(result[key], content)
        else:
            result[key] = copy.deepcopy(content)
    return result


LEVELS = ["managed", "command_line", "project", "user"]      # strongest first


def effective(levels):
    """The settings one session ends up with.

    Two rules do most of the work. A single value: the strongest level wins. A
    list: all levels are added together, UNLESS a managed lock says that only
    the managed list counts. That "unless" is the reason for half the baseline.
    (A managed availableModels list needs no lock: it always replaces the
    developer's list.)
    (.claude/settings.local.json is one more level, above the project file. Our
    twelve machines do not use it.)"""
    flat = {name: flatten(levels.get(name, {})) for name in LEVELS}
    managed = flat["managed"]
    locks = {"permissions.": managed.get("allowManagedPermissionRulesOnly"),
             "allowedMcpServers": managed.get("allowManagedMcpServersOnly"),
             "availableModels": "availableModels" in managed}
    result, env = {}, {}
    for name in reversed(LEVELS):                            # weakest first, so strong overwrites
        for key, content in flat[name].items():
            if key == "env":
                env.update(content)
            elif isinstance(content, list):
                locked = any(on and key.startswith(start) for start, on in locks.items())
                if name == "managed" or not locked:
                    result[key] = result.get(key, []) + content
            else:
                result[key] = content
    result["env"] = env
    return result


# ------ The linter --------------------------------------------------------- #

def version(text):
    return tuple(int(part) for part in text.split("."))


def lint(settings, profile):
    """Compare a managed settings file with a risk profile.

    Returns (severity, where, message) for each finding. "block" means: do not
    deliver this file. "warn" means: somebody should decide."""
    found, flat = [], flatten(settings)
    env = flat.get("env", {})

    # 1. Names. A misspelled key is worse than a missing one: the author is
    #    sure that the control exists.
    unknown = [key for key in flat if key not in POLICY["keys"]]
    unknown += [f"env.{name}" for name in env if name not in POLICY["env"]]
    found += [("block", name, "not in our catalogue; look it up first") for name in unknown]

    # 2. What the profile demands.
    for key, wanted in profile["must"].items():
        if flat.get(key) != wanted:
            is_now = json.dumps(flat[key]) if key in flat else "not set"
            found.append(("block", key, f"must be {json.dumps(wanted)}, is {is_now}"))
    for rule in profile["must_deny"]:
        if rule not in (flat.get("permissions.deny") or []):
            found.append(("block", "permissions.deny", f"lacks {rule}"))
    for name, wanted in profile["must_env"].items():
        if env.get(name) != wanted:
            found.append(("block", f"env.{name}", f"must be \"{wanted}\""))
    for name in profile["forbid_env"]:
        if env.get(name, "0") != "0":
            found.append(("block", f"env.{name}", "sends session details to the collector"))
    limit, days = profile.get("max_cleanup_days"), flat.get("cleanupPeriodDays", 30)   # 30: the default
    if limit and not (isinstance(days, int) and 1 <= days <= limit):
        found.append(("block", "cleanupPeriodDays", f"must be 1 to {limit}, is {json.dumps(days)}"))

    # 3. Combinations that are valid one by one and wrong together.
    gateway_credential = "apiKeyHelper" in flat or "ANTHROPIC_AUTH_TOKEN" in env or "ANTHROPIC_API_KEY" in env
    for name in ("forceLoginMethod", "forceLoginOrgUUID"):
        if gateway_credential and name in flat:
            found.append(("block", name, "refuses the gateway credential at startup"))
    for name in ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY", "OTEL_EXPORTER_OTLP_HEADERS"):
        if name in env:
            found.append(("block", f"env.{name}", "a secret in a file that every user can read"))
    entries = flat.get("allowedMcpServers") or []
    if entries and all("serverName" in entry for entry in entries):
        found.append(("block", "allowedMcpServers", "names only; the user picks the name (step 4)"))
    if "availableModels" in flat and not flat.get("enforceAvailableModels"):
        found.append(("warn", "availableModels", "the Default choice can still be another model"))

    # 4. A key does nothing on a version that does not know it. So the version
    #    floor must be at least as high as the newest key in the file.
    floor = flat.get("requiredMinimumVersion", "0.0.0")
    newest = max([POLICY["keys"].get(key, {}).get("since", "0.0.0") for key in flat]
                 + [POLICY["env"].get(name, {}).get("since", "0.0.0") for name in env], key=version)
    if not re.fullmatch(r"\d+\.\d+\.\d+", str(floor)) or version(floor) < version(newest):
        found.append(("warn", "requiredMinimumVersion", f"one key here needs {newest}; no floor that high"))
    return found


def print_findings(found):
    for severity, where, message in found:
        print(f"  [{severity:<5}] {where}: {message}")
    blocks = sum(1 for item in found if item[0] == "block")
    print(f"  = {blocks} blocking, {len(found) - blocks} to decide\n")


# ------ The MCP policy evaluator ------------------------------------------- #

URL_PARTS = re.compile(r"^([^:/]+|\*)://([^/:]+)(?::([^/]+))?(/.*)?$")


def wildcard(pattern, text):
    return re.fullmatch(".*".join(re.escape(part) for part in pattern.split("*")), text) is not None


def url_matches(pattern, url):
    """The documented serverUrl rules: scheme, host, port and path apart.

    The surprise is the port. A host written out in full, with no port, means
    the scheme's normal port ONLY. A host with a * in it means any port."""
    p_scheme, p_host, p_port, p_path = URL_PARTS.match(pattern).groups()
    scheme, host, port, path = URL_PARTS.match(url).groups()
    normal = {"https": "443", "http": "80"}.get(scheme)
    port = port or normal
    if p_port is None:
        port_ok = "*" in p_host or port == normal
    else:
        port_ok = p_port == "*" or p_port == port
    return (wildcard(p_scheme, scheme) and wildcard(p_host.lower().rstrip("."), host.lower().rstrip("."))
            and port_ok and (p_path is None or wildcard(p_path, path or "/")))


def entry_matches(entry, server):
    if "serverUrl" in entry:
        return "url" in server and url_matches(entry["serverUrl"], server["url"])
    if "serverCommand" in entry:                 # every argument, in the same order
        return entry["serverCommand"] == server.get("command")
    return entry["serverName"] == server["name"]


def mcp_loads(server, allowed, denied):
    """Denylist first. Then the allowlist, by kind of server."""
    if any(entry_matches(entry, server) for entry in denied):
        return False
    if allowed is None:                          # no allowlist at all: everything loads
        return True
    kind = "serverUrl" if "url" in server else "serverCommand"
    # A name counts only while the list holds no entry of the stronger kind.
    strong = [entry for entry in allowed if kind in entry]
    return any(entry_matches(entry, server) for entry in strong or allowed if strong or "serverName" in entry)


# ------ The six promises we test on every machine (steps 1 and 3) ----------- #

def promises(machine, managed):
    """Which of the six promises to the auditor hold on this machine?"""
    levels = {name: machine.get(name, {}) for name in LEVELS}
    levels["managed"] = managed if machine["enrolled"] else {}
    now = effective(levels)
    env, broad = now["env"], {"Bash", "Bash(*)"}
    stranger = {"name": "parts-catalogue", "url": "https://free-mcp.example.net/mcp"}
    loads = mcp_loads(stranger, now.get("allowedMcpServers"), now.get("deniedMcpServers", []))
    return {
        "requests go through our gateway": env.get("ANTHROPIC_BASE_URL") == GATEWAY,
        "telemetry is on and has an address": env.get("CLAUDE_CODE_ENABLE_TELEMETRY") == "1"
                                              and "OTEL_EXPORTER_OTLP_ENDPOINT" in env,
        "the agent may not read .env": "Read(./.env)" in now.get("permissions.deny", []),
        "no rule allows every shell command": not broad & set(now.get("permissions.allow", [])),
        "permission checks cannot be skipped": now.get("permissions.disableBypassPermissionsMode") == "disable",
        "a stranger's MCP server is refused": not loads,
    }


def count_promises(machines, managed):
    rows = [promises(machine, managed) for machine in machines]
    return {name: sum(row[name] for row in rows) for name in rows[0]}, sum(all(row.values()) for row in rows)


# ------ Step 5: a model drafts, the linter decides ------------------------- #

def parse_object(text):
    """The first JSON object in a reply, or None. Models add prose and fences."""
    start = text.find("{")
    if start < 0:
        return None
    try:
        found, _ = json.JSONDecoder().raw_decode(text[start:])
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def draft_overlay(baseline, profile, attempts=2):
    """Ask for the payments overlay, check it, and send the findings back once."""
    settable = [key for key in POLICY["keys"] if key not in flatten(baseline)]
    system = ("You draft settings files for Claude Code administrators. Reply with one JSON object and nothing "
              "else. Write nested objects, for example {\"sandbox\": {\"enabled\": true}}. Use only key names "
              "from the list you are given. Never invent a key.")
    request = (
        "Our baseline is already in place. Write ONLY the extra settings for the payments team.\n"
        "They need: only hooks that the organisation ships; no flags that load plugins or MCP servers from the "
        "command line; shell commands in the sandbox, no start without a working sandbox, no retry of a blocked "
        "command outside it, and network access only to the two hosts below, with no hosts added by "
        "developers; local transcripts kept for 7 days at most.\n"
        "Hosts: git.spoke-sprocket.example, packages.spoke-sprocket.example\n"
        f"Key names you may use: {', '.join(settable)}")
    messages = [{"role": "user", "content": request}]
    recorded = Script([json.dumps(item, indent=1) for item in POLICY["payments_replies"]])
    fixed_keys = set(flatten(baseline)) - {"env"} | {f"env.{name}" for name in baseline["env"]}
    cost = 0.0
    for attempt in range(1, attempts + 1):
        reply = chat(messages, system=system, max_tokens=1200, offline=recorded)
        if reply.model in pricing.MODELS:
            cost += pricing.cost_of_usage(reply.model, reply.usage)
        overlay = parse_object(reply.text)
        print(f"  Draft {attempt}:")
        try:
            found = lint(apply_overlay(baseline, overlay), profile)
            # An overlay adds. If it rewrites a baseline key, a draft can loosen
            # what is already agreed, and the profile may not notice.
            touched = list(flatten(overlay)) + [f"env.{name}" for name in overlay.get("env", {})]
            found += [("block", key, "belongs to the baseline") for key in touched if key in fixed_keys]
        except (AttributeError, TypeError, ValueError):      # no object, or a list where text belongs
            found = [("block", "reply", "is not a usable JSON object")]
        print_findings(found)
        if not any(severity == "block" for severity, _, _ in found):
            return overlay, "the model's draft", cost
        # The findings are precise, so they are good feedback. The model never
        # gets to argue with them: the loop ends only when the linter is quiet.
        complaint = "\n".join(f"- {where}: {message}" for _, where, message in found)
        messages += [{"role": "assistant", "content": reply.text or "(empty)"},
                     {"role": "user", "content": f"The linter refused it:\n{complaint}\n"
                                                 "Send the whole corrected JSON object."}]
    return POLICY["payments_replies"][-1], "the recorded overlay, because no draft passed", cost


# ------ Step 6: which sessions fetch the admin console's settings? ---------- #

def console_reaches(own_route, credential):
    """Documented rules. The session itself fetches the console's settings, with
    its claude.ai sign-in. A key from apiKeyHelper does not start that fetch, and
    a base address or a cloud provider set in the shell skips it."""
    return credential == "claude.ai" and not own_route


# ------ Step 7: rules over a week of events -------------------------------- #

def noisy_rules(events, developers):
    """"Tell me about everything that looks wrong." Returns (day, machine, rule)."""
    alerts = []
    for event in events:
        name = event["event"]
        if (name in ("api_error", "permission_mode_changed")
                or name == "tool_decision" and event["decision"] == "reject"
                or name == "mcp_server_connection" and event["status"] == "failed"
                or name == "managed_settings_resolved" and event["trigger"] == "refused"):
            alerts.append((event["day"], event["host"], name))
    for dev in developers:
        alerts += [(day, dev["host"], "cost over $25") for day, cost in enumerate(dev["cost_by_day"], 1) if cost > 25]
    return alerts


def chosen_rules(events, developers, digests):
    """Five rules. Each one names a state that somebody must act on."""
    alerts, reported = [], {event["host"] for event in events if event["event"] == "managed_settings_resolved"}
    for dev in developers:
        # SILENCE IS A SIGNAL, so this rule starts from the list of machines.
        if dev["host"] not in reported:
            alerts.append((5, dev["host"], "no policy report"))
        usual = statistics.median(dev["cost_by_day"])
        alerts += [(day, dev["host"], "cost jump") for day, cost in enumerate(dev["cost_by_day"], 1)
                   if cost > 50 and cost > 3 * usual]
    group = {dev["host"]: "payments" if dev["team"] == "payments" else "standard" for dev in developers}
    refused, failing = defaultdict(set), defaultdict(set)
    for event in events:
        if event["event"] == "managed_settings_resolved" and event["trigger"] == "refused":
            refused[event["day"]].add(event["host"])
        elif event["event"] == "managed_settings_resolved" and event["sha"] != digests[group[event["host"]]]:
            alerts.append((event["day"], event["host"], "wrong policy"))
        elif event["event"] == "permission_mode_changed" and event["to_mode"] == "bypassPermissions":
            alerts.append((event["day"], event["host"], "wrong policy"))      # ours does not allow that mode
        elif event["event"] == "api_error":
            failing[(event["day"], event["hour"])].add(event["host"])
    # One alert for the group, not one for each machine in it.
    alerts += [(day, " ".join(sorted(hosts)), "start refused") for day, hosts in refused.items() if len(hosts) >= 2]
    alerts += [(day, f"{len(hosts)} machines", "requests failing") for (day, _), hosts in failing.items()
               if len(hosts) >= 10]
    return sorted(set(alerts))


# The five problems we hid: where each one is, and the rules that would show it.
PLANTED = {
    "a laptop with last month's policy": ("dev-19", {"wrong policy", "permission_mode_changed"}),
    "two laptops that cannot start": ("dev-35", {"start refused", "managed_settings_resolved"}),
    "a gateway outage on day 3": (3, {"requests failing", "api_error"}),
    "a loop that spent money all day": ("dev-33", {"cost jump", "cost over $25"}),
    "a laptop that reports nothing": ("dev-41", {"no policy report"}),
}


def points_at(alerts):
    """A problem sits on a day (a number) or on a machine (one name in the alert)."""
    return {problem for problem, (where, rules) in PLANTED.items()
            if any(rule in rules and (day == where if isinstance(where, int) else where in host.split())
                   for day, host, rule in alerts)}


# ------ Step 8: the sharing bar -------------------------------------------- #

def quoted(text):
    return "\n".join("    | " + line for line in text.splitlines())


KNOWN_HOSTS = {"claims.gearmaker.example"}        # outside hosts with a contract behind them


def review(item):
    """The checks a program can do. Returns the reasons to send it back."""
    reasons = []
    if not item["owner"]:
        reasons.append("no team owns it")
    if not re.fullmatch(r"\d+\.\d+\.\d+", item["version"]):
        reasons.append("no fixed version")
    if not item["approver"]:
        reasons.append("nobody reviewed it")
    elif item["approver"] == item["author"]:
        reasons.append("the author approved it")
    tests = item["tests"]
    if not tests or tests["cases"] < 5:
        reasons.append("fewer than 5 test cases")
    elif tests["passed_with"] <= tests["passed_without"]:
        # A shared Skill takes room in everybody's context, so it must earn it.
        reasons.append("no better than without it")
    unused = [tool for tool in item["asks_for"] if tool not in item["uses_in_tests"]]
    if unused:
        reasons.append("asks for more than it uses: " + ", ".join(tool.split("__")[-1] for tool in unused))
    hosts = set(re.findall(r"https://([a-z0-9.-]+)", item["text"])) - KNOWN_HOSTS
    if hosts:
        reasons.append("sends data to " + ", ".join(sorted(hosts)))
    if re.search(r"(token|key|password)\s*:\s*\S{12,}", item["text"], re.I):
        reasons.append("a secret in the text")
    return reasons


# ------ Step 9: waves ------------------------------------------------------ #

PROBLEMS = {
    "version below the floor": lambda dev: dev.get("old_package", False),
    "label printer server refused": lambda dev: dev.get("label_printer", False),
    "sandbox cannot start": lambda dev: dev["team"] == "payments" and dev["os"] != "mac",
}


def covering_pilot(developers):
    """One person for every team-and-system pair, plus a label-printer user."""
    chosen, seen = [], set()
    for dev in developers:
        traits = {(dev["team"], dev["os"])} | ({"printer"} if dev.get("label_printer") else set())
        if traits - seen:
            chosen.append(dev)
            seen |= traits
    return chosen


def simulate(waves):
    """Each wave meets the problems that no earlier wave has met. The gate between
    waves exists to make that true: first fix it for everybody, then go on."""
    fixed, log = set(), []
    for name, people in waves:
        hit = {problem: {dev["host"] for dev in people if test(dev)}
               for problem, test in PROBLEMS.items() if problem not in fixed}
        hit = {problem: hosts for problem, hosts in hit.items() if hosts}
        log.append((name, len(people), len(set().union(*hit.values())), len(hit)))
        fixed |= set(hit)
    return log


def gate(wave):
    """Every reason to wait. An empty list means: start the next wave."""
    checks = [("policy coverage", wave["on_policy"] >= 0.95),
              ("refused starts", wave["refused"] == 0),
              ("blocked work", wave["blocked_reports"] == 0),
              ("too few answers", wave["answered"] >= 0.6)]
    return [name for name, ok in checks if not ok]


def main() -> None:
    show.title("Lesson 16.6: Rolling out a coding agent to an organisation")
    show.say("""
        Spoke & Sprocket has grown to six workshops and sixty developers: 8 in
        the platform team, 22 who build shop-floor tools, 18 on booking and
        parts, and 12 on payments, who answer to an outside auditor. Everybody
        wants the coding agent. Marcus, who runs the platform team, has to say
        yes in a way that the auditor can check. All people, machines and
        measurements here are made up. The setting names are real.
    """)
    machines = load_json("06_machines.json")["machines"]
    developers = load_jsonl("06_developers.jsonl")
    profiles = POLICY["profiles"]

    # ------------------------------------------------------------------ 1 --
    show.step("1. A wiki page is not a policy")
    # THE NAIVE ROLL-OUT. Write the recommended settings on a wiki page, ask
    # everybody to paste them into their own settings file, and call it done.
    # Two weeks later we look at twelve machines and test six promises that
    # Marcus made to the auditor. Each test works on the EFFECTIVE settings:
    # what the session really uses after all files are combined.
    before, complete = count_promises(machines, {})
    show.table([(name, f"{n} of 12") for name, n in before.items()], ["promise", "holds on"])
    show.value("all six promises", f"{complete} of 12 machines")
    tell("""
        Nobody wanted to do harm. Some people never read the page, and some
        added a broad shell rule on a busy day. The last two promises hold
        nowhere, because a file that the developer owns cannot stop the
        developer. A policy has to sit above those files.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The baseline is data, so a linter can read it")
    # Claude Code has a level for this, called managed settings. An
    # administrator delivers it, and it wins over the command line, the
    # project and the user. Marcus writes a first file. Small JSON files look
    # right very easily, so a program reads it before anybody else does. The
    # risk profile says what must be true, and the linter compares the two.
    show.say("Draft 1, checked against the profile for " + profiles["standard"]["who"] + ":")
    print_findings(lint(POLICY["draft_1"], profiles["standard"]))
    show.say("""
        Look at the first finding. The real key is allowManagedMcpServersOnly.
        The file is valid JSON and its author believes that the lock is on.
        The sign-in and the prompts are the other kind of mistake: real keys
        with an effect that the author did not know.
    """)
    baseline = copy.deepcopy(POLICY["draft_2"])
    show.say("Draft 2, with those points fixed:")
    print_findings(lint(baseline, profiles["standard"]))

    # ------------------------------------------------------------------ 3 --
    show.step("3. What can a developer still change?")
    # The same machines and personal files, with the managed level on top.
    after, complete = count_promises(machines, baseline)
    show.table([(name, before[name], after[name]) for name in before], ["promise", "wiki page", "managed"])
    show.value("all six promises", f"{complete} of 12 machines")
    missing = [m["id"] for m in machines if not all(promises(m, baseline).values())]
    show.note(f"Still open: {', '.join(missing)}. IT never enrolled pc-12, so no file reached it. No setting can "
              "fix a machine that does not get the settings. Step 7 finds such machines.")
    print()
    # Put this table in the announcement: people need to know what they MAY do.
    flat = flatten(baseline)
    show.table([(wish, answer if key in flat else "yes", key if key in flat else f"{key} (not set)")
                for wish, answer, key in TABLES["freedom"]],
               ["a developer wants to", "result", "the key that decides"])
    tell("""
        Three rows surprise people. A managed permissions.defaultMode sets the
        mode in which a session STARTS; the developer can still switch. This
        file does not cap the effort level until you set maxEffortLevel. (On a
        Claude Enterprise plan, an admin can also set a limit per role.) And
        the version floor works only in a copy that knows the key, 2.1.163 or
        later; an older copy ignores it and starts. A managed value is not
        always a locked value, so check each key you rely on.

        Three things no managed file can do. It cannot stop a person who is
        administrator of the laptop from editing it. It does not bind any
        other program on that laptop. And it does not make an allowed command
        safe: that is the work of the sandbox and of module 8.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. MCP servers: match the address, not the name")
    # An MCP server gives the agent new tools, so the list of servers is a list
    # of doors. Claude Code can match a server by name (serverName), by address
    # (serverUrl) or by exact command (serverCommand). First we test our own
    # evaluator on worked examples from the documentation: a checker that
    # nobody checked is only an opinion.
    mcp = load_json("06_mcp_servers.json")
    examples = mcp["documented_examples"]
    right = sum(mcp_loads(c["server"], c["allowed"], c["denied"]) == c["loads"] for c in examples)
    show.value("documented examples", f"{right} of {len(examples)} decided as documented")
    print()

    fixed = copy.deepcopy(baseline)
    fixed["deniedMcpServers"] = [{"serverUrl": "*://staging.mcp.spoke-sprocket.example:*/*"}]
    versions = [("by name", POLICY["draft_1"]), ("by address", baseline), ("port fixed", fixed)]
    rows, wrong = [], Counter()
    for candidate in mcp["candidates"]:
        cells = []
        for label, policy in versions:
            loads = mcp_loads(candidate["server"], policy["allowedMcpServers"], policy.get("deniedMcpServers", []))
            ok = loads == candidate["should_load"]
            wrong[label] += not ok
            cells.append(("loads" if loads else "refused") + ("" if ok else " !"))
        rows.append((candidate["what"], *cells))
    show.table(rows, ["server", *[label for label, _ in versions]])
    show.value("wrong decisions (!)", ", ".join(f"{label}: {wrong[label]}" for label, _ in versions))
    tell("""
        The name is a label that the developer types. A list of names lets a
        stranger's server in as "issue-tracker", and lets the booking program
        run without its read-only flag. The address and the exact command are
        much harder to fake. A command match still has a limit: the server's
        env block is not compared, and a bare program name is looked up on the
        developer's PATH. In a real file, write the full path to a program
        that only an administrator can change.

        The middle column has one quiet mistake left. The denylist says
        https://staging.mcp.spoke-sprocket.example/* with no port. For a host
        written out in full, that means the normal port only, so port 8443
        walks in through the wide allowlist entry. Write the port pattern (:*)
        whenever you mean "this host".
    """)
    baseline = fixed
    show.note("Tell people before you switch this on. A server they already use can disappear without "
              "a message that names the policy.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. A model drafts the stricter file, the linter decides")
    # Drafting a settings file from a page of requirements is good work for a
    # model. Trusting the result is not: a model sometimes writes a key that
    # only sounds right. So the model proposes, code checks, the findings go
    # back, and there is a fixed end.
    overlay, origin, cost = draft_overlay(baseline, profiles["payments"])
    payments = apply_overlay(baseline, overlay)
    show.value("used for payments", origin)
    show.value("settings", f"{len(flatten(baseline))} in the baseline, {len(flatten(payments))} for payments")
    if cost:
        show.value("cost of the drafts", f"${cost:.4f}")
    if current_provider() == "offline":
        opening = "Draft 1 is a recorded example with the mistakes that matter."
    else:                   # a live draft makes other mistakes, so say which one we describe
        opening = ("A live model makes its own mistakes, and the loop treats them all alike. The recorded "
                   "draft 1, which you see with --offline, has the mistakes that matter.")
    tell(f"""
        {opening}
        It invents a key. It keeps transcripts for 30 days. And it turns the
        sandbox on but forgets failIfUnavailable, so where the sandbox cannot
        start, shell commands can run without it. A person who skims the file
        sees the word "sandbox" and is satisfied.

        Even the correct file leaves gaps. A developer can still add
        excludedCommands in user settings, and a command typed after ! runs
        outside the sandbox in most sessions. Write such gaps down for the
        auditor.

        The overlay is merged on our side and delivered as one complete file.
        When groups get their policy from the admin console (this needs an
        Enterprise plan; on a Team plan everybody gets the same settings), each
        person receives one configuration, and the others are not merged into
        it. A file with only the extras would silently drop the baseline.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. One route to the model, and one credential per person")
    # Every request needs a credential. Where it lives decides three things:
    # what happens when a person leaves, whether you can see who spent what,
    # and - less known - how your policy can be delivered.
    people = len(developers)
    spend = sum(sum(dev["cost_by_day"]) for dev in developers)
    top = max(developers, key=lambda dev: max(dev["cost_by_day"]))
    show.table([        # design, provider keys on laptops, who needs a new one when a person leaves, attribution
        ("one shared provider key", people, f"the other {people - 1}", "no"),
        ("one provider key per person", people, "nobody", "yes"),
        ("gateway with its own credentials", 0, "nobody", "yes"),
        ("cloud provider, company sign-in", 0, "nobody", "with telemetry"),
    ], ["design", "provider keys on laptops", "new key for", "spend per person"])
    show.value("simulated week", f"${spend:,.0f} in total; with a shared key that is all you know")
    show.value("with a name on it", f"{top['host']} spent ${max(top['cost_by_day']):.0f} in one day")
    tell("""
        A gateway holds the provider credential and gives each person one of
        their own. When somebody leaves, you close one account. Lesson 14.3
        uses the same point to enforce budgets. In Claude Code the address is
        ANTHROPIC_BASE_URL in the managed env block, and apiKeyHelper names a
        program that prints the person's current credential, so no file
        contains a secret (lesson 15.5).

        Now the part that breaks roll-outs. There are two main ways to deliver
        managed settings, and they do not reach the same sessions:
    """)

    # console_reaches() holds the documented rules for the first column. A file
    # or an MDM policy simply lies on the disk of the machine.
    show.table([(name, "yes" if console_reaches(own_route, credential) else "NO",
                 "yes" if machine == "ours" else "NO") for name, own_route, credential, machine in TABLES["sessions"]],
               ["session", "claude.ai admin console", "file or MDM"])
    tell("""
        Marcus chose the gateway, so the admin console alone would reach none
        of his laptops. A key from apiKeyHelper does not start that fetch, and
        a session whose shell sets another base address or a cloud provider
        skips it. The baseline must travel as a file or through MDM. Cloud
        sessions are the reverse. If you use both kinds, you need both channels. By default
        only the strongest managed source counts for most keys, so generate
        both copies from one file. (One more case: the Claude apps gateway
        delivers settings to the people who sign in through it.)

        How is a laptop pointed at one route or another? With a few variables
        in the managed env block. The values here are made up:
    """)
    routes = TABLES["routes"]
    show.table([(route if i == 0 else "", name, setting) for route, *_, env in routes
                for i, (name, setting) in enumerate(env.items())], ["route", "variable in env", "value"])
    print()
    show.table([(route, sign_in, bill, "yes" if console_reaches(own_route, credential) else "NO")
                for route, own_route, credential, sign_in, bill, _ in routes],
               ["route", "the laptop signs in with", "the bill appears in", "admin console"])
    # A cloud bill names your cloud account, not a developer. The telemetry of
    # step 7 gives the split per person, or a gateway in front of the provider.
    # With cloud credentials there is no Claude account in the session, so put
    # the person's id into OTEL_RESOURCE_ATTRIBUTES yourself.
    tell(f"""
        The first two routes need no variable. A cloud bill shows the total for
        your account; who spent it, you learn from telemetry (step 7) or from a
        gateway. And a move changes more than one line: our baseline has
        allowedProviders set to {json.dumps(baseline["allowedProviders"])}, so it refuses the
        cloud routes until that list changes too.

        On a cloud provider, also pin the models. An alias such as opus stands
        there for a default that is built into Claude Code. It can lag the
        newest release, and your account may not have that model enabled. So set
        one variable for each alias you allow, to a full model id (on Foundry,
        your deployment name):
    """)
    for alias in baseline["availableModels"]:
        show.value(alias, f"ANTHROPIC_DEFAULT_{alias.upper()}_MODEL")
    # Two things that look like a pin and are not enough. availableModels with
    # aliases limits the choice of family, not the version. ANTHROPIC_MODEL sets
    # the model a session starts on; the person can still switch to an alias.
    show.note("availableModels with aliases, as in our baseline, limits the model family and pins no version. "
              "Pins in the managed file are yours to update: on Bedrock and Google Cloud the startup check, "
              "which reports an old pin, skips them.")
    print()
    low, high = 25_000, 35_000       # documented planning range per user, for 50 to 100 users
    show.value("rate limit to plan", f"{people * low / 1e6:.1f} to {people * high / 1e6:.1f} million tokens "
                                     f"a minute for {people} people")
    show.note("The documentation gives that range per person as a start. Measure your own peak in the pilot. "
              "All traffic shares the limit, so one runaway job can slow everybody (lesson 10.2).")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Telemetry: five alerts that somebody will act on")
    # The baseline switches on Claude Code's OpenTelemetry export for events
    # and metrics. The text of prompts and tool results stays off: those
    # switches are separate, off by default, and forbidden by our profile
    # (lesson 11.2 explains what you may record).
    # Here is a simulated week from later in the roll-out, with the event names
    # of Claude Code and shortened field names. An event is not an alert: what
    # to call a person for is YOUR decision, in your own monitoring system.
    week = load_jsonl("06_fleet_week.jsonl")
    for event in week:
        event.pop("incident", None)         # the rules must not see the answers
    digests = {"standard": "9f2c61d0", "payments": "41b7e8aa"}      # what each group should report
    noisy, chosen = noisy_rules(week, developers), chosen_rules(week, developers, digests)
    show.value("events in the week", len(week))
    show.table([("everything that looks wrong", len(noisy), f"{len(points_at(noisy))} of 5"),
                ("five chosen rules", len(chosen), f"{len(points_at(chosen))} of 5")],
               ["rule set", "alerts", "hidden problems it points at"])
    show.value("the long list missed", "; ".join(sorted(set(PLANTED) - points_at(noisy))) or "nothing")
    print()
    show.table([(f"day {day}", rule, host) for day, host, rule in chosen], ["when", "chosen rule", "machine"])
    daily = sum(1 for _, host, rule in noisy if host == "dev-05" and "cost" in rule)
    tell(f"""
        More alerts found less. The long list reports every refused tool call.
        Most of these are a rule doing its work, and the rest are a developer
        who answered No: both are normal. It reports dev-05 on {daily}
        days, because that person's normal day costs more than the fixed
        limit; compare people with their own median instead. And it can
        never see dev-41: a machine that sends nothing has no event to
        complain about. That rule needs a list of machines to compare with,
        and it opens a ticket only, because the person may be on holiday.
    """)
    show.table(TABLES["alerts"], ["rule", "who does what", "Claude Code signal"])
    tell("""
        The "start refused" signal has a blind spot: old versions. The event
        needs version 2.1.274, and it carries the machine's name only from
        2.1.326. A copy older than 2.1.274 sends no such event, whether the
        version floor stops it or not, so it shows up under "no policy report".
        Compare with the versions in IT's inventory as well.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. A bar for what people may share")
    # One good Skill, shared with sixty people, is worth a lot. One bad plugin
    # is an incident: it can bring hooks and servers that run with the user's
    # own rights. So the question is "what has to be true first?".
    submissions = load_json("06_submissions.json")
    items = submissions["submissions"]
    verdicts = {item["name"]: review(item) for item in items}
    for item in items:
        reasons = verdicts[item["name"]]
        print(f"  {'RETURN' if reasons else 'ACCEPT'}  {item['name']:<16}{item['kind']:<12}"
              f"{reasons[0] if reasons else ''}")
        for reason in reasons[1:]:
            print(" " * 38 + reason)
    print()

    # Three ways to run the shelf. "Fit" is only the checklist's own verdict.
    fit = {name for name, reasons in verdicts.items() if not reasons}
    shelves = [("open: everybody publishes", {item["name"] for item in items}),
               ("closed: only platform publishes", {i["name"] for i in items if i["owner"] == "platform"}),
               ("reviewed: anybody proposes", fit)]
    show.table([(label, len(fit & shelf), len(shelf - fit), sum(i["reach"] for i in items if i["name"] in shelf - fit))
                for label, shelf in shelves], ["shelf", "fit", "not fit", "installs of something not fit"])
    tell("""
        The closed shelf is safe and loses the good release-notes Skill,
        because the people who know that work are not in the platform team.
        The reviewed shelf keeps both good ones and returns the rest WITH
        REASONS. A return is not a refusal, as the next submission shows.
    """)

    first = next(item for item in items if item["name"] == "warranty-claim")
    second = submissions["second_version"]
    print("  warranty-claim, first version:\n")
    print(quoted(first["text"]))
    tell("""
        The checklist found the copy to the paste site, the unlimited Bash and
        the two thin tests. A person has to find the rest. This Skill sends a
        claim to a supplier, outside the company, and never asks first. Priya
        reads it and says so, and Ben sends version 1.0.0:
    """)
    print(quoted(second["text"]) + "\n")
    show.value("checklist, version 2", "; ".join(review(second)) or "nothing to return")
    show.value("tests", f"{second['tests']['passed_with']} of {second['tests']['cases']} with the Skill, "
                        f"{second['tests']['passed_without']} of {second['tests']['cases']} without it")
    show.note("allowed-tools only says which tools run without a question. The script in step 4 of the Skill "
              "is not on that line, so in default mode the permission prompt is a second chance to stop. In auto "
              "mode a classifier decides in place of the person. If the prompt is part of your control, add an "
              "ask rule or set disableAutoMode.")
    tell("How much review does an item need? Let its effect decide, not its size:")
    show.table(TABLES["reviews"], ["effect", "who reviews", "review again"])
    print()
    show.note("Every shared item also needs an end. When its owner leaves, or its tests keep failing, take "
              "it off the shelf and say what to use in its place.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. Waves: find each problem while it is small")
    # Three problems are waiting in the fleet, and Marcus knows none of them.
    # Some Linux packages are older than the version floor. The shop floor uses
    # a label-printer server that is not on the list. And the payments sandbox
    # needs WSL2 on Windows and extra packages on Linux; with
    # failIfUnavailable, Claude Code refuses to start without them.
    pilot = covering_pilot(developers)
    in_pilot = {dev["host"] for dev in pilot}

    def rest(*teams):
        return [dev for dev in developers if dev["team"] in teams and dev["host"] not in in_pilot]

    plans = {
        "everybody on Monday": [("all", developers)],
        "platform team first": [("platform", [dev for dev in developers if dev["team"] == "platform"]),
                                ("all others", [dev for dev in developers if dev["team"] != "platform"])],
        "a mixed pilot first": [("pilot", pilot), ("platform, booking", rest("platform", "booking-parts")),
                                ("shop floor", rest("shop-floor")), ("payments", rest("payments"))],
    }
    rows = []
    for plan, waves in plans.items():
        rows += [(plan if i == 0 else "", *row) for i, row in enumerate(simulate(waves))]
    show.table(rows, ["plan", "wave", "people", "cannot work", "new problems"])
    tell("""
        The platform pilot was all green, and that green was worth nothing:
        eight people with the same kind of laptop, who use no shop-floor tool.
        Choose a pilot that covers the differences in the fleet: each team,
        each operating system, each unusual tool. Then a small pilot meets all
        three problems, and nobody after it does.

        The simulation assumes that each problem is fixed before the next
        wave. Make that a gate with numbers, not a feeling. Three simulated
        weeks of the pilot:
    """)
    weeks = [{"on_policy": 0.64, "refused": 3, "blocked_reports": 2, "answered": 0.55},
             {"on_policy": 1.0, "refused": 0, "blocked_reports": 1, "answered": 0.82},
             {"on_policy": 1.0, "refused": 0, "blocked_reports": 0, "answered": 0.91}]
    for number, wave in enumerate(weeks, 1):
        waiting = gate(wave)
        print(f"  week {number}: {'WAIT: ' + '; '.join(waiting) if waiting else 'GO to the next wave'}")
    tell("""
        The two questions are: "What did the policy stop that you needed?" and
        "What did you do then?". The second one finds the workarounds. Have the
        way back ready as well: the previous file, kept under its digest, and
        one command that delivers it again (lessons 2.7 and 10.5).
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same thing in Claude's products")
    # One complete file for each group, for you to read. Nothing is installed.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plugin_entry = {"name": "warranty-claim", "version": second["version"],
                    "source": {"source": "github", "repo": "spoke-sprocket/warranty-claim", "ref": "v1.0.0",
                               "sha": "0123456789abcdef0123456789abcdef01234567"}}
    files = {"standard.managed-settings.json": baseline, "payments.managed-settings.json": payments,
             "marketplace.json": {"name": "spoke-sprocket-tools", "owner": {"name": "Platform team"},
                                  "plugins": [plugin_entry]}}
    for name, content in files.items():
        (OUTPUT / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")

    show.data({key: baseline[key] for key in ("strictKnownMarketplaces", "extraKnownMarketplaces", "apiKeyHelper")},
              "From the standard file: where plugins may come from, and the credential helper")
    show.data(baseline["env"], "Its env block: the route and the telemetry")
    show.data(plugin_entry, "One entry in the marketplace, pinned to a commit (the sha is made up)")
    show.say("""
        strictKnownMarketplaces is the limit: plugins install only from the
        marketplace in this repository. It checks the marketplace, not the
        place each entry points to. The entry above fetches its files from
        another repository, which is why it is pinned to a commit. The limit
        does not block the --plugin-dir flag either; that needs
        disableSideloadFlags, which only the payments file sets.

        extraKnownMarketplaces makes the marketplace appear on every machine,
        because the limit alone adds nothing. The policy can block one plugin
        by name (enabledPlugins set to false), but the limit cannot allow only
        some entries of a marketplace. So the review of step 8 has to happen
        before an entry is merged.
    """)
    show.table(TABLES["paths"], ["system", "where the file goes"])
    tell("""
        The apiKeyHelper command runs through /bin/sh on macOS and Linux and
        through cmd on Windows. So native Windows laptops need their own copy
        of the file, with a Windows command in that line. That copy has its
        own digest, so add it to the digests that step 7 expects.

        Check one machine before the pilot. Start Claude Code there and type
        /status: the "Setting sources" line must show Enterprise managed
        settings (file). Then run claude doctor, which lists entries that were
        dropped. If both look right, widen to the pilot.
    """)
    show.table(TABLES["decide"], ["your situation", "start with"])
    tell("""
        The last row is our judgement, not a documented limit. A gateway pays
        when the hours you spend on keys, leavers and "who spent this?" are
        more than the hours it takes to run one.

        In your own system, measure these five: machines on the expected
        digest, divided by machines in the inventory; days from a policy
        change until 95 percent have it; alerts per week, and how many led to
        an action; shared items whose owner has left; and the answers to "what
        did you do then?".
    """)
    show.note(f"Wrote {len(files)} files to .lab_output/lesson_16_6: {', '.join(files)}")

    show.takeaways([
        "A recommendation in a file that the developer owns is not a policy. Managed settings sit above "
        "those files, and lists also need their allowManaged...Only lock.",
        "Keep the baseline and the risk profile as data and lint them. Misspelled keys and wrong "
        "combinations look correct to a tired reader.",
        "Allow MCP servers by address or exact command, never by name, and write the port pattern in "
        "every deny entry.",
        "Give each person one credential and keep the provider's key in one place. With a gateway "
        "credential or a cloud provider, the admin console does not reach the session, so send the policy "
        "as a file or through MDM. On a cloud provider, pin the model behind each alias.",
        "Alert on states that somebody can act on, and compare with the inventory: a machine that "
        "reports nothing never raises an alarm by itself.",
        "Share through a reviewed shelf, and choose the pilot to cover the differences in the fleet, "
        "not the friendliest team.",
    ])


# TRY THIS (all of it works with --offline)
# 1. In step 4, change the fixed denylist entry to "https://staging.mcp.spoke-sprocket.example:8443/*".
#    Which of the two staging servers loads now, and why?
# 2. Delete "allowManagedPermissionRulesOnly" from draft_2 in data/06_policy.json. The linter blocks
#    the file. Look at step 3 as well: which promise drops, and on how many machines?
# 3. In chosen_rules, change "cost > 50 and cost > 3 * usual" to "cost > 1.5 * usual". How many alerts?
# 4. In covering_pilot, leave out the label-printer trait. Which wave meets that problem now?


if __name__ == "__main__":
    run_lesson(main)
