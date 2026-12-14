"""
Lesson 8.7: Scope, separate, rotate, watch - the key lifecycle

WHAT YOU WILL LEARN
-------------------
* The two kinds of API key (Developer and Admin) and the three types of
  Developer key: who each one acts as and when it stops working.
* How a key's scope (one workspace, or the whole organisation) decides which
  workspace a request runs in, and the header an organisation-wide key must send.
* Why one workspace per environment (Development, Staging, Production) keeps a
  leaked laptop key from becoming a production incident.
* How to rotate a key with zero failed requests, and why "disable" comes long
  before "delete".
* How to read usage by key and by workspace to catch a leaked, stale or
  misplaced key before the invoice does.
* Which controls the platform ENFORCES (a spend limit, a rate limit, a key's
  scope) and which only REPORT (a usage report, an alert), and what a leak
  costs in dollars in each case.

WHY IT MATTERS
--------------
A key is a password for your bill and your data. Most key incidents are not
clever attacks: a development key pasted into a notebook that leaks, one key
shared by every environment, a rotation that deletes the old key before the new
one is live, or a forgotten key found months later on the invoice. Each of these
has a cheap, boring fix that this lesson walks through.

HOW TO RUN
----------
    python run.py 8.7                    local model (only step 6 uses it)
    python run.py 8.7 --offline          no model at all
    python run.py 8.7 --provider claude  step 4 also reads a real response header

Almost everything here runs against a SIMULATED organisation written in this
file, because keys, workspaces and usage reports belong to the platform account,
not to any model. A local model has none of them.

WORDS USED
----------
organisation     Your account on the Claude platform: members, billing, keys.
workspace        A compartment inside the organisation with its own keys,
                 limits, files and usage lines. Ids start with `wrkspc_`.
Developer key    The key that calls Claude (Messages, Files, ...).
Admin key        The key that manages the organisation (`sk-ant-admin...`).
                 It cannot call Claude.
service account  A named identity in the organisation that is not a person.
rotation         Replacing a key with a new one on purpose, on a schedule.
enforced         A control the platform itself applies when requests arrive, whether
                 or not anyone is watching (a spend limit, a role, an expiry).
advisory         A control that only tells a person something, after the fact
                 (a usage report, an email alert, this lesson's detector).
"""

# --- Standard opening of every lesson (see lesson 0.1) ----------------------
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import ipaddress  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import statistics  # noqa: E402
from collections import defaultdict  # noqa: E402
from datetime import datetime, timedelta, timezone  # noqa: E402

from lab import (Script, chat, claude_client, claude_request, current_provider,  # noqa: E402
                 run_lesson, show)
from lab import pricing  # noqa: E402

# SOURCES (documentation read for this lesson's product facts)
#   https://platform.claude.com/docs/en/manage-claude/workspaces
#   https://platform.claude.com/docs/en/api/rate-limits
#   https://platform.claude.com/docs/en/manage-claude/usage-cost-analytics-api
#   https://platform.claude.com/docs/en/manage-claude/usage-cost-api           (legacy report)
#   https://platform.claude.com/docs/en/manage-claude/user-profiles/attribute-requests
#   https://platform.claude.com/docs/en/manage-claude/api-keys
#   https://platform.claude.com/docs/en/manage-claude/admin-api
#   https://code.claude.com/docs/en/monitoring-usage

DATA = Path(__file__).resolve().parent / "data"

# The simulated organisation lives on a fixed date so every run prints the same
# thing. All ids, names and dates in the data files are invented.
SIM_NOW = datetime(2026, 12, 8, 9, 0, tzinfo=timezone.utc)
OFFICE_IP = "203.0.113.10"      # inside the simulated IP allowlist

# Thresholds that are THIS LAB'S choices, not platform rules. Pick your own.
ROTATION_POLICY_DAYS = 90       # a non-expiring key older than this is due for rotation
SPIKE_FACTOR = 10               # a day above 10x the key's normal volume is suspicious

OLD_KEY = "apikey_01LabCheckoutPrd"        # the production key we rotate in step 5
NEW_KEY = "apikey_01LabCheckoutPrd2"
PRODUCTION = "wrkspc_01LabProduction00000000"
STAGING = "wrkspc_01LabStaging000000000000"
DEVELOPMENT = "wrkspc_01LabDevelopment0000000"


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def when(text: str | None) -> datetime | None:
    """Parse the RFC 3339 timestamps the Admin API uses ("2026-12-01T09:00:00Z")."""
    return datetime.fromisoformat(text.replace("Z", "+00:00")) if text else None


# =========================================================================== #
# The simulated organisation ("console")
# =========================================================================== #
# A plain dict built from data/07_console_seed.json: one organisation, three
# workspaces, four identities and eight keys. It models the DOCUMENTED outcomes
# of each situation, not the real service's code. A real request carries the
# key's SECRET; here a key is named by its id so nothing secret-looking appears.

def new_console() -> dict:
    seed = load("07_console_seed.json")
    keys = {k["id"]: dict(k, kind="developer") for k in seed["api_keys"]}
    keys.update({k["id"]: dict(k, kind="admin") for k in seed["admin_keys"]})
    return {
        "org": seed["organization"],
        "workspaces": {w["id"]: w for w in seed["workspaces"]},
        "members": {m["id"]: m for m in seed["members"]},
        "keys": keys,
        "files": {w["id"]: [] for w in seed["workspaces"]},   # Files live INSIDE a workspace
        "served": 0,
    }


def principal_id(principal: dict | None) -> str | None:
    """The identity a key acts as. The Admin API key object (BetaAPIKey in the
    SDK) gives it as {"type": "user_actor", "user_id": ...} or
    {"type": "service_account_actor", "service_account_id": ...}, and as null
    for a legacy workspace key."""
    if principal is None:
        return None
    return principal.get("user_id") or principal.get("service_account_id")


def answer(status, error=None, message="", headers=None, body=None) -> dict:
    """One simulated reply: an HTTP status (or the word "rejected"), the error
    type the API would name, a message, the response headers and a body."""
    return {"status": status, "error": error, "message": message,
            "headers": headers or {}, "body": body}


def call(console: dict, key_id: str, path: str, workspace_header: str | None = None,
         ip: str = OFFICE_IP, file_name: str | None = None) -> dict:
    """Answer one API call the way the platform documentation describes.

    The checks run in a readable order; the real service's internal order is not
    documented, and only the outcomes below are."""
    key = console["keys"].get(key_id)

    # 1. Is the key usable at all? An EXPIRED key returns 401 authentication_error
    #    and can only be deleted, never re-enabled. The docs give that code for
    #    expired keys; this simulator uses the same answer for disabled
    #    ("inactive") and deleted ("archived") keys - check your own logs for the
    #    exact response you get.
    if key is None:
        return answer(401, "authentication_error", "unknown key")
    if key.get("expires_at") and when(key["expires_at"]) <= SIM_NOW:
        return answer(401, "authentication_error", "this key has expired")
    if key["status"] != "active":
        return answer(401, "authentication_error", f"this key is {key['status']}")

    # 2. IP allowlisting (beta) limits WHERE a key works: a leaked key used from
    #    an address outside the organisation's list gets 403 permission_error.
    #    It does not limit for how long a key works; that is expiry's job.
    if not any(ipaddress.ip_address(ip) in ipaddress.ip_network(net)
               for net in console["org"]["ip_allowlist"]):
        return answer(403, "permission_error", "Your IP address isn't in this organization's allowed range.")

    # 3. The right KIND of key for the API. A Developer key calls Claude; an
    #    Admin key (sk-ant-admin...) manages the organisation. Neither does the
    #    other's job. The docs say "does not work" without naming a status code,
    #    so the simulator just says "rejected".
    #    `path` is written "METHOD /url"; Admin API urls start /v1/organizations/.
    admin_api = path.split()[1].startswith("/v1/organizations/")
    if key["kind"] == "admin":
        if not admin_api:
            return answer("rejected", message="an Admin API key cannot call Claude")
        return answer(200, headers={"anthropic-organization-id": console["org"]["id"]})
    if admin_api:
        if key["scope"]["type"] == "workspace":
            return answer("rejected", message="workspace-scoped keys do not work on the Admin API")
        return answer("rejected", message="not modelled here (an organisation-scoped key acts with its owner's role)")

    # 4. WHO the key acts as. A personal key acts as its person and stops working
    #    when they leave; a service account key acts as the service account and
    #    stops when it is archived; a legacy workspace key has no principal and
    #    acts as no one. The docs say "stops working" without a status code.
    principal = key["principal"]
    owner = console["members"].get(principal_id(principal)) if principal else None
    if principal and (owner is None or owner["status"] != "active"):
        return answer("rejected", message="the identity behind this key is gone")

    # 5. WHICH workspace. Every request runs in exactly one workspace.
    if key["scope"]["type"] == "workspace":
        # A workspace-scoped key may leave the header out; if it sends one, it
        # must name the key's own workspace.
        workspace = key["scope"]["workspace_id"]
        if workspace_header and workspace_header != workspace:
            return answer(404, "not_found_error", "Workspace `<uuid>` not found.")
        if owner and workspace not in owner["workspace_roles"]:
            return answer("rejected", message="the key's owner lost access to its workspace")
    else:
        # An organisation-scoped key reaches several workspaces, so EVERY Claude
        # API request must say which one in the `anthropic-workspace-id` header.
        # (Admin API requests are the opposite: they refuse the header.)
        if workspace_header is None:
            return answer(400, "invalid_request_error",
                          "This API key is not scoped to a workspace, so this request must "
                          "include the anthropic-workspace-id header ...")
        if not workspace_header.startswith("wrkspc_"):
            return answer(400, "invalid_request_error", "anthropic-workspace-id header must be a valid workspace ID.")
        if workspace_header not in console["workspaces"] or workspace_header not in owner["workspace_roles"]:
            return answer(404, "not_found_error", "Workspace `<uuid>` not found.")
        workspace = workspace_header

    # 6. Does the owner's ROLE in that workspace allow the call? Workspace User
    #    and Workspace Billing cannot send Messages requests: 403 permission_error.
    if owner and owner["workspace_roles"].get(workspace) in ("workspace_user", "workspace_billing"):
        return answer(403, "permission_error",
                      "The account linked to this API key does not have permission for this endpoint.")

    # 7. Success. The work happens inside that one workspace and nowhere else.
    #    Every Claude API response names the workspace the credential resolved
    #    to in the `anthropic-workspace-id` header (next to request-id and
    #    anthropic-organization-id). Step 4 builds a safety check on it.
    console["served"] += 1
    body = None
    if path == "POST /v1/files":
        console["files"][workspace].append(file_name)
    elif path == "GET /v1/files":
        body = list(console["files"][workspace])
    headers = {"request-id": f"req_sim{console['served']:04d}",
               "anthropic-organization-id": console["org"]["id"],
               "anthropic-workspace-id": workspace}
    return answer(200, headers=headers, body=body)


def outcome(result: dict) -> str:
    """'200', '404 not_found_error' or 'rejected', for tables."""
    return " ".join(str(part) for part in (result["status"], result["error"]) if part)


def effective_rpm(console: dict, workspace_id: str) -> int:
    """A workspace limit can keep a workspace BELOW the organisation's limit but
    can never raise it. An unset workspace limit matches the organisation's. (The
    Rate Limits API will even store a higher value, and still enforce the lower.)"""
    org_limit = console["org"]["rate_limit_requests_per_minute"]
    workspace_limit = console["workspaces"][workspace_id]["rate_limit_requests_per_minute"]
    return org_limit if workspace_limit is None else min(org_limit, workspace_limit)


def startup_guard(expected_workspace: str | None, headers: dict) -> tuple[bool, str]:
    """Refuse to serve when the key resolves to a different workspace than this
    deployment expects. Fails CLOSED: no header means "cannot confirm"."""
    got = headers.get("anthropic-workspace-id")
    if got is None:
        return False, "no anthropic-workspace-id header: cannot confirm the workspace, refusing to start"
    if got != expected_workspace:
        return False, f"key resolved to {got} but this deployment expects {expected_workspace}: refusing to start"
    return True, f"key resolved to {got} as expected: serving"


# =========================================================================== #
# Step 5: the rotation drill
# =========================================================================== #
# Two consumers send traffic: the web app (4 requests per tick) and a report job
# (1 per tick). 12 ticks x 5 = 60 requests per run. A "deploy" pushes the new
# secret, and each consumer starts using it RELOAD_LAG ticks later (instances
# restart, caches expire). That delay is why the order of steps matters.
RELOAD_LAG = 2
TRAFFIC = {"web app": 4, "report job": 1}


def add_new_key(console: dict) -> None:
    """Simulate "create key": a new key with the old key's owner and workspace
    scope, but its OWN creation date and no expiry (expiry is chosen per key
    when it is created, so a replacement never inherits the old key's date)."""
    console["keys"][NEW_KEY] = dict(console["keys"][OLD_KEY], id=NEW_KEY,
                                    name="checkout-production-2026-12", status="active",
                                    created_at="2026-12-08T09:00:00Z", expires_at=None)


def run_drill(plan: dict) -> int:
    """Play one rotation plan, print one line per tick, return failed requests.
    `plan` maps a tick number to a list of actions; each action is a tuple of
    an action name and its arguments, e.g. ("disable", OLD_KEY)."""
    console = new_console()
    in_use = {name: OLD_KEY for name in TRAFFIC}     # the key each consumer actually sends
    switch_at = {}                                   # consumer -> tick it starts sending the new key
    failures = 0
    for tick in range(1, 13):
        events = []
        for action in plan.get(tick, []):
            name = action[0]
            if name == "create":         # a new key in the SAME workspace as the old one
                add_new_key(console)
                events.append("create new key")
            elif name == "deploy":       # put the new secret where these consumers read it
                for consumer in action[1]:
                    switch_at[consumer] = tick + RELOAD_LAG
                events.append("deploy to " + " + ".join(action[1]))
            elif name == "verify":       # one test call with the new key, checked by the step 4 guard
                result = call(console, NEW_KEY, "POST /v1/messages")
                ok, _ = startup_guard(PRODUCTION, result["headers"])
                events.append(f"verify ({outcome(result)}, workspace {'OK' if ok else 'WRONG'})")
            else:                        # "disable", "enable" or "delete" a key
                key_id = action[1]
                status = {"disable": "inactive", "enable": "active", "delete": "archived"}[name]
                console["keys"][key_id]["status"] = status
                events.append(f"{name} {'old' if key_id == OLD_KEY else 'new'} key")
        # Consumers whose reload delay has passed now send the new key.
        for consumer, switch_tick in switch_at.items():
            if tick >= switch_tick:
                in_use[consumer] = NEW_KEY
        cells = []
        for name, count in TRAFFIC.items():
            ok = sum(call(console, in_use[name], "POST /v1/messages")["status"] == 200 for _ in range(count))
            failures += count - ok
            cells.append(f"{name} {ok}/{count} ({'new' if in_use[name] == NEW_KEY else 'old'})")
        print(f"    tick {tick:2}  {cells[0]:<20} {cells[1]:<22} {', '.join(events)}")
    return failures


# =========================================================================== #
# Step 7: detectors over a usage report
# =========================================================================== #

def find_problems(report: dict, keys: list[dict]) -> list[list[str]]:
    """Four simple checks. Each returns a finding for a PERSON to act on."""
    first_day = when(report["request"]["starting_at"])
    days = [(first_day + timedelta(days=i)).date().isoformat() for i in range(28)]
    per_day = defaultdict(lambda: defaultdict(int))     # key id -> day -> requests
    workspaces_seen = defaultdict(set)                  # key id -> workspaces it was used in
    for row in report["data"]:
        key_id = row["group"]["api_key_id"]
        per_day[key_id][row["starting_at"][:10]] += row["usage"]["requests"]
        workspaces_seen[key_id].add(row["group"]["workspace_id"])

    findings = []
    for key in keys:
        name, expired = key["name"], key["status"] == "expired"
        series = [per_day[key["id"]][day] for day in days]   # missing day = 0 requests

        # (a) A leak usually looks like a sudden jump. Normal = the median day of
        #     the first three weeks; flag any day of the last week above
        #     SPIKE_FACTOR x that.
        #     The median (the middle value) ignores a few odd days, so quiet
        #     weekends do not drag "normal" down and one spike does not raise it.
        normal = max(statistics.median(series[:21]), 1)
        for day, count in zip(days[21:], series[21:]):
            if count > SPIKE_FACTOR * normal:
                weekday = datetime.fromisoformat(day).strftime("%a")
                findings.append(["URGENT", name, f"{count} requests on {weekday} {day}, about {count / normal:.0f}x normal",
                                 "disable now, investigate, rotate"])
        # (b) A key named for a personal machine should never carry Production
        #     traffic. Matching on names only works if your team names keys by
        #     where they live; that naming habit is itself a cheap control.
        if PRODUCTION in workspaces_seen[key["id"]] and any(w in name for w in ("laptop", "local", "test")):
            findings.append(["HIGH", name, "a personal-machine key is serving Production traffic",
                             "move the workload to a service account key"])
        # (c) A key nobody uses is pure risk: it can only leak.
        if not expired and not any(series):
            findings.append(["MEDIUM", name, "no requests in the 28-day report", "disable, watch, then delete"])
        if key["principal"] is None and not expired:
            findings.append(["MEDIUM", name, "legacy workspace key (acts as no one)",
                             "replace with a service account key"])
        # (d) Expiry and rotation housekeeping.
        age = (SIM_NOW - when(key["created_at"])).days
        if not expired and key["expires_at"] is None and age > ROTATION_POLICY_DAYS:
            findings.append(["ROUTINE", name, f"never expires and is {age} days old", "rotate (step 5)"])
        if expired:
            findings.append(["ROUTINE", name, "expired (cannot be re-enabled)", "delete it"])
    return findings


# =========================================================================== #
# Claude-only helpers
# =========================================================================== #

def live_workspace_header() -> None:
    """Send one tiny real request and run the start-up guard on its headers."""
    import anthropic
    request = claude_request([{"role": "user", "content": "Reply with the word: ready"}], max_tokens=16)
    try:
        # `with_raw_response` exposes the HTTP headers of the response.
        raw = claude_client().messages.with_raw_response.create(**request)
    except anthropic.APIError as error:
        show.note(f"The call failed ({type(error).__name__}), so there are no headers to check: {error}")
        return
    names = ("request-id", "anthropic-organization-id", "anthropic-workspace-id")
    headers = {name: raw.headers.get(name) for name in names}
    show.data(headers, "Response headers from the real call")
    got = headers["anthropic-workspace-id"]
    if got is None:
        show.note("No anthropic-workspace-id header came back. The local stand-in server does not "
                  "send it; the real Claude API does. The guard fails closed:")
    expected = os.environ.get("LAB_EXPECTED_WORKSPACE_ID")     # optional: your own wrkspc_ id
    if got is None or expected:
        show.value("guard", startup_guard(expected, headers)[1])
    else:
        show.value("guard", f"resolved to {got}; set LAB_EXPECTED_WORKSPACE_ID to compare it")


def admin_read_only(admin_key: str) -> None:
    """Three READ-ONLY Admin API calls. Prints ids, names, status and scope;
    never a secret (not even the partial hint)."""
    import anthropic
    # A SEPARATE client: the application's client never holds the admin key.
    client = anthropic.Anthropic(api_key=admin_key)
    org = client.beta.organization
    # Each list() returns one page; `.data` is that page's items. (Looping over
    # the page itself would keep fetching further pages; one page is enough here.)
    try:
        rows = [[w.id, w.name] for w in org.workspaces.list(limit=10).data]
        show.table(rows, ["workspace id", "name"])
        rows = [[k.id, k.name, k.status, k.scope.type, getattr(k.scope, "workspace_id", "-"), k.expires_at]
                for k in org.api_keys.list(limit=20).data]
        show.table(rows, ["key id", "name", "status", "scope", "workspace", "expires_at"])
        today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        usage = org.analytics.usage.list(starting_at=today - timedelta(days=7), ending_at=today,
                                         time_bucket_width="1d", group_by=["api_key_id", "workspace_id"],
                                         order_by="time", limit=15)     # newest day first
        rows = [[r.starting_at.date(), r.group.api_key_id, r.group.workspace_id, r.usage.requests]
                for r in usage.data]
        show.table(rows, ["day", "api_key_id", "workspace_id", "requests"])
    except anthropic.APIError as error:
        show.note(f"The Admin API call failed ({type(error).__name__}): {error}")


# =========================================================================== #
# The lesson
# =========================================================================== #

def main() -> None:
    show.title("Lesson 8.7: Scope, separate, rotate, watch - the key lifecycle")
    console = new_console()
    names = {w["id"]: w["name"] for w in console["workspaces"].values()}

    # ------------------------------------------------------------------ 1 --
    show.step("1. Two kinds of key, three types of Developer key")
    # Read this table as an inventory. For each Developer key, the "Linked
    # account" chosen at creation decides its TYPE:
    #   personal          acts as you, with your roles; stops when you leave
    #                     the organisation or are removed from it.
    #   service account   acts as a service account (an identity that is not a
    #                     person); stops when that account is archived. This is
    #                     the right type for a shared or unattended workload,
    #                     because it does not die when one person leaves.
    #   workspace (legacy) acts as no one; works until its workspace is
    #                     archived. It keeps working after the people who
    #                     set it up have left, and its usage is not tied to
    #                     any person. The docs advise replacing these.
    # SCOPE is separate: a personal or service account key is scoped to ONE
    # workspace or to the ORGANISATION (several workspaces). On API version
    # 2026-10-21 the Admin API reports it as `scope`: {"type": "workspace",
    # "workspace_id": "wrkspc_..."} or {"type": "organization"}.
    # EXPIRY is chosen at creation and cannot be changed later: 3 hours, 1 day,
    # 7 days, 30 days, a custom date, or Never (for keys kept in a secrets
    # manager and rotated by you). An organisation can set a maximum
    # expiration; then Never is not offered. Expiry limits how long a leaked
    # key is useful.
    # It is NOT rotation: an expired key can only be deleted, never re-enabled,
    # so the replacement must be deployed before the date or the app goes down.
    # The ADMIN key is a different kind of credential altogether: created in the
    # Claude Console by organisation admins, prefix sk-ant-admin..., for the
    # APIs that manage and report on the organisation.
    rows = []
    for key in console["keys"].values():
        if key["kind"] == "admin":
            rows.append([key["name"], "Admin key", "-", "organisation (manages it)", "-", key["status"]])
            continue
        principal = key["principal"]
        kind = {"user_actor": "personal", "service_account_actor": "service account"}.get(
            (principal or {}).get("type"), "workspace (legacy)")
        acts_as = console["members"][principal_id(principal)]["name"] if principal else "no one"
        scope = names.get(key["scope"].get("workspace_id"), "organisation")
        rows.append([key["name"], kind, acts_as, scope, (key["expires_at"] or "never")[:10], key["status"]])
    show.table(rows, ["key", "type", "acts as", "scope", "expires", "status"])
    show.say("""
        The Admin key at the bottom can list and manage keys, workspaces and
        members, and read usage, but it cannot send a single message to Claude.
        An application should never hold it.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. Scope probes: twelve calls against the simulated organisation")
    # Each probe is one call. "documented" is what the platform docs say should
    # happen; "simulated" is what call() above returned. They should agree.
    # "rejected" means the docs say the call does not work but name no status
    # code, so the lab does not invent one. Status codes, where shown, are the
    # documented ones: 400 for a missing or malformed workspace header, 404 for
    # a workspace outside the key's reach, 403 for a role (or IP address) that
    # is not allowed, 401 for an expired key.
    rows = []
    for number, probe in enumerate(load("07_scope_probes.json")["probes"], 1):
        result = call(console, probe["key"], probe["path"], probe["workspace_header"],
                      ip=probe.get("ip", OFFICE_IP))
        rows.append([number, probe["label"], outcome(result), probe["documented"]])
    show.table(rows, ["#", "call", "simulated", "documented"])
    show.say("""
        Probes 4 to 7 are the ones teams trip over: an organisation-wide key does
        not "just work". Every Claude API request must name a workspace (Admin
        API requests must not), and the key still obeys its owner's role there.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Workspaces are walls: files, limits and people leaving")
    # One workspace per environment (Development, Staging, Production) is a
    # common use case in the Workspaces docs. Each gets its own keys, limits and usage lines, and
    # resources do not cross: Files, Message Batches and Skills belong to one
    # workspace, and prompt caches are isolated by workspace on the Claude API.
    # Below, a customer export uploaded while debugging with the dev key is
    # invisible to the production key - and, just as important, a leaked dev
    # key cannot read anything uploaded in Production.
    up = call(console, "apikey_01LabDevNotebooks", "POST /v1/files", file_name="customer_export.csv")
    seen_dev = call(console, "apikey_01LabDevNotebooks", "GET /v1/files")["body"]
    seen_prd = call(console, OLD_KEY, "GET /v1/files")["body"]
    show.value("upload with dev key", f"{outcome(up)} in {names[up['headers']['anthropic-workspace-id']]}")
    show.value("files seen by dev key", seen_dev)
    show.value("files seen by prod key", seen_prd)

    # Limits nest: a workspace limit can sit below the organisation's, never above.
    rows = [[names[w], console["workspaces"][w]["rate_limit_requests_per_minute"] or "(not set)",
             console["org"]["rate_limit_requests_per_minute"], effective_rpm(console, w)]
            for w in (DEVELOPMENT, STAGING, PRODUCTION)]
    show.table(rows, ["workspace", "workspace limit (RPM)", "organisation limit", "enforced"])

    # People leave. Priya's personal keys stop working when she is removed from
    # the organisation; the checkout service account key carries on. (Archiving a WORKSPACE cannot be
    # undone and archives every Developer key created for it within seconds.)
    console["members"]["user_01LabPriya"]["status"] = "removed"
    show.value("Priya removed; her key", outcome(call(console, "apikey_01LabDevNotebooks", "POST /v1/messages")))
    show.value("service account key", outcome(call(console, OLD_KEY, "POST /v1/messages")))

    # ------------------------------------------------------------------ 4 --
    show.step("4. Start-up guard: is this key in the workspace we expect?")
    # A misplaced key is silent: a staging deployment holding the PRODUCTION
    # key gets 200s, spends production budget and pollutes production usage.
    # The fix is one line at start-up: make a call, read the
    # anthropic-workspace-id response header, compare it with the workspace
    # this deployment expects, and refuse to serve on a mismatch.
    for label, key_id in (("staging app, staging key", "apikey_01LabCheckoutStg"),
                          ("staging app, PRODUCTION key", OLD_KEY)):
        ok, verdict = startup_guard(STAGING, call(console, key_id, "POST /v1/messages")["headers"])
        show.value(label, verdict)

    if current_provider() == "claude":
        live_workspace_header()
    else:
        # The same check on the real API, shown as the exact SDK call. Nothing is sent.
        show.data({"call": "client.messages.with_raw_response.create(**request)",
                   "request": claude_request([{"role": "user", "content": "Reply with the word: ready"}],
                                             max_tokens=16),
                   "then": "raw.headers.get('anthropic-workspace-id')"},
                  "On the claude back end this lesson runs")
        show.data({"request-id": "req_018EeWyXxfu5pfWkrYcMdjWG",
                   "anthropic-organization-id": "0d0e7a3b-52f1-4c7e-9a51-3f6f2f7c1b9e",
                   "anthropic-workspace-id": "wrkspc_01JwQvzr7rXLA5AGx3HKfFUJ"},
                  "Recorded example of those response headers (illustrative, from the docs)")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Rotation drill: 60 requests while the production key is replaced")
    # Rotation = replacing a key on purpose. The docs give this order for
    # replacing a legacy workspace key, and the same order suits any rotation:
    # create the new key scoped to the old key's workspace, deploy it where
    # the integration reads it (ANTHROPIC_API_KEY or a secrets manager entry),
    # disable the old key, confirm requests still succeed, then delete it.
    # (A service account key, like the one here, is created by an
    # organisation admin.)
    # DISABLE can be undone (Re-enable). DELETE is permanent. So you disable,
    # watch for a while, and delete only when nothing broke.
    show.say("Run A - delete first, then create (the common mistake):")
    failed_a = run_drill({3: [("delete", OLD_KEY)], 4: [("create",)], 5: [("deploy", list(TRAFFIC))]})
    show.say("Run B - create, deploy, verify, disable, observe, delete:")
    failed_b = run_drill({2: [("create",)], 3: [("deploy", list(TRAFFIC))], 6: [("verify",)],
                          7: [("disable", OLD_KEY)], 10: [("delete", OLD_KEY)]})
    # Run C: the same good order, but the report job reads the key from its own
    # config file, and nobody updated it. "Observe" catches the failures, and
    # because the old key was only DISABLED, re-enabling it is a one-click
    # rollback while the report job is fixed. One catch from the docs: a key
    # cannot be re-enabled while the organisation setting "Allow creating new
    # API keys" is turned off, so know who can flip it before you rotate.
    show.say("Run C - good order, but one consumer was forgotten:")
    failed_c = run_drill({2: [("create",)], 3: [("deploy", ["web app"])], 6: [("verify",)],
                          7: [("disable", OLD_KEY)], 8: [("enable", OLD_KEY), ("deploy", ["report job"])],
                          11: [("disable", OLD_KEY)]})
    show.table([["A: delete first", failed_a], ["B: overlap", failed_b], ["C: overlap + rollback", failed_c]],
               ["run", "failed requests (of 60)"])
    show.say("""
        In run C, deleting at tick 7 would have left the report job broken until a
        brand-new key was created and deployed. Run C deletes the old key only
        after a quiet observation window, beyond the 12 ticks shown.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Real replies keep flowing through a correct rotation")
    # The key in this drill is a simulated label: a model knows nothing about
    # keys. What this shows is the user's view: at each phase of run B the
    # simulator accepts the key, and a real request is answered. On the claude
    # back end the lab's own credential is used for these calls.
    phases = [("before: old key", OLD_KEY), ("overlap: new key", NEW_KEY), ("after: new key only", NEW_KEY)]
    script = Script(["Yes - your bike is ready for collection.",
                     "It is ready; the workshop is open until 6 pm.",
                     "Your bike is ready. See you at the front desk."])
    show.say("The key in each phase is checked by the simulator; the model call itself "
             "goes over the lab's normal connection.")
    drill = new_console()
    add_new_key(drill)
    for phase, key_id in phases:
        if phase.startswith("after"):
            drill["keys"][OLD_KEY]["status"] = "inactive"
        gate = call(drill, key_id, "POST /v1/messages")
        if gate["status"] != 200:
            show.value(phase, f"blocked by the simulator: {outcome(gate)}")
            continue
        reply = chat([{"role": "user", "content": "Is my bike ready? Answer in one short sentence."}],
                     system="You are the front-desk assistant of a bicycle workshop. Bike WO-1042 is ready.",
                     max_tokens=60, offline=script)
        text = " ".join(reply.text.split())[:120]        # one line, whatever the model wrote
        show.value(phase, text or f"(no text this time; stop_reason={reply.stop_reason})")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Watch: usage by key and by workspace")
    # The Usage and Cost Analytics API (beta) reports history grouped by
    # dimensions such as api_key_id, workspace_id, model and service_tier, in
    # 1m / 1h / 1d buckets. One request spans at most 31 days (24 hours with
    # 1m buckets), and data typically lands within 4 hours (up to 24). Days
    # with no usage have no row. The file below is an INVENTED report in
    # that shape (data/07_usage_by_key.json), with four problems planted in it.
    report = load("07_usage_by_key.json")
    totals = defaultdict(int)
    for row in report["data"]:
        totals[(row["group"]["api_key_id"], row["group"]["workspace_id"])] += row["usage"]["requests"]
    key_names = {k["id"]: k["name"] for k in console["keys"].values()}
    rows = sorted([key_names.get(k, k), names.get(w, w), n] for (k, w), n in totals.items())
    show.table(rows, ["key", "workspace", "requests (28 days)"])

    findings = find_problems(report, load("07_console_seed.json")["api_keys"])
    order = ["URGENT", "HIGH", "MEDIUM", "ROUTINE"]
    show.table(sorted(findings, key=lambda f: order.index(f[0])), ["severity", "key", "finding", "action"])
    # Each action is for a PERSON to confirm. Do not let a script disable keys
    # on its own: a false alarm becomes an outage. And whoever can create,
    # re-enable or re-scope keys can act as your application, so the roles that
    # manage keys deserve the same care as the keys: the organisation
    # developer and admin roles, and in a workspace the Workspace Developer,
    # Workspace Limited Developer and Workspace Admin roles. The same review applies to people: list each
    # workspace's members (client.beta.organization.workspaces.members.list)
    # and remove anyone who no longer needs access.
    # Where the next lessons take this view further. Lesson 11.3 turns usage
    # into dollars per route and tenant, projects the month-end figure against
    # a budget and alerts on burn rate; lesson 14.3 enforces a budget per
    # tenant. Claude Code and the Agent SDK export their own OpenTelemetry
    # telemetry (lessons 11.1 and 11.3), a separate source from this report.
    # Step 9 below prices the leak found here and asks what would have stopped it.
    show.note("Dollars, month-end projection and burn-rate alerts: lesson 11.3. Budgets per "
              "tenant: lesson 14.3. Step 9 prices this leak.")
    show.note(f"Thresholds ({ROTATION_POLICY_DAYS}-day rotation, {SPIKE_FACTOR}x spike, 28-day idle) "
              "are this lab's choices. A person confirms every action.")

    # ------------------------------------------------------------------ 8 --
    show.step("8. On the real platform: the Admin API (needs an Admin key)")
    # Everything above has a real counterpart, called with an ADMIN key, which
    # is a different credential from the key the lab uses for messages. The
    # lesson reads it from its own variable, LAB_ADMIN_API_KEY, and only ever
    # makes read-only calls, after asking.
    admin_key = os.environ.get("LAB_ADMIN_API_KEY")
    if current_provider() == "claude" and admin_key:
        if show.confirm("Run three READ-ONLY Admin API calls with LAB_ADMIN_API_KEY?"):
            admin_read_only(admin_key)
    else:
        show.note("Read-only calls this step makes on the claude back end when LAB_ADMIN_API_KEY is set:")
    show.data([
        "client.beta.organization.workspaces.list()",
        "client.beta.organization.api_keys.list()   # id, name, status, scope, expires_at - never a secret",
        "client.beta.organization.analytics.usage.list(starting_at=..., ending_at=..., "
        "time_bucket_width='1d', group_by=['api_key_id', 'workspace_id'])",
    ], "Read-only (curl needs the header anthropic-beta: analytics-usage-cost-2026-08-24 for usage)")
    # Mutating calls are PRINTED, never run. Note what is missing: the Admin
    # API cannot CREATE a Developer key and never returns a secret (only a
    # partly hidden hint). Keys are created in the Claude Console.
    show.data([
        "client.beta.organization.workspaces.create(name='Production')",
        "client.beta.organization.api_keys.update('apikey_...', status='inactive')   # disable",
        "client.beta.organization.api_keys.update('apikey_...', status='active')     # re-enable",
    ], "Changes (shown, not run by this lesson)")
    # An organisation-scoped key names its workspace per request. With the SDK
    # that is a per-call `extra_headers` option or a client-wide default.
    show.data({"per call": "client.messages.create(..., extra_headers={'anthropic-workspace-id': 'wrkspc_...'})",
               "per client": "Anthropic(default_headers={'anthropic-workspace-id': 'wrkspc_...'})"},
              "Naming the workspace with an organisation-scoped key")
    # Better than any stored key, where an identity provider exists (GitHub
    # Actions, AWS, Google Cloud, Kubernetes): Workload Identity Federation.
    # The workload exchanges its provider's signed token for a short-lived
    # Claude token, acting as a service account in one workspace. No secret
    # to store, so nothing to rotate or leak. Creating the rule needs an
    # org:admin OAuth token (API keys are refused); an admin does it once.
    show.data({"name": "gha-deploy", "issuer_id": "<the GitHub Actions issuer>",
               "match": {"subject_prefix": "repo:my-org/my-repo:ref:refs/heads/main"},
               "target": {"type": "service_account", "service_account_id": "svac_..."},
               "workspace_id": "wrkspc_...", "oauth_scope": "workspace:developer",
               "token_lifetime_seconds": 600},
              "A federation rule for CI (client.beta.organization.federation.rules.create, shown only)")

    # ------------------------------------------------------------------ 9 --
    show.step("9. What stops a leak, and what only reports it")
    # Step 7 found the leak AFTER it happened: one key, two days in a row. What did
    # it cost, and which control would have limited it? First, price it. The
    # invented report has no model dimension and leaves out cache tokens, so this
    # step ASSUMES one model and no caching; prices come from lab/pricing.py. (A
    # real report can group by `model`, and the same API has a cost endpoint that
    # returns the dollars.) These figures are SIMULATED, not measurements.
    model = "claude-sonnet-5-5"
    leak_key, leak_days = "apikey_01LabDevNotebooks", ("2026-12-05", "2026-12-06")

    key_spend, key_requests = defaultdict(float), defaultdict(int)    # day -> the leaked key only
    workspace_spend = defaultdict(float)                              # day -> every key in Development
    for row in report["data"]:
        if row["group"]["workspace_id"] != DEVELOPMENT:
            continue
        day, usage = row["starting_at"][:10], row["usage"]
        dollars = pricing.cost_usd(model, input_tokens=usage["uncached_input_tokens"],
                                   output_tokens=usage["output_tokens"])
        workspace_spend[day] += dollars
        if row["group"]["api_key_id"] == leak_key:
            key_spend[day] += dollars
            key_requests[day] += usage["requests"]

    # "Normal" is the median day of the first three weeks, as in step 7. The
    # leaked dollars are what a leak day costs ABOVE that, spread evenly over its
    # 24 hours (an assumption: the report has daily rows only).
    normal_days = [day for day in key_spend if day < "2026-12-01"]
    normal_day = statistics.median(key_spend[day] for day in normal_days)
    normal_requests = statistics.median(key_requests[day] for day in normal_days)
    leaked = [(key_spend[day] - normal_day) / 24 for day in leak_days for _ in range(24)]
    show.table([["a normal day of this key", f"${normal_day:.2f}"],
                *[[f"leak day {day}", f"${key_spend[day]:.2f}"] for day in leak_days],
                ["leaked over both days (above normal)", f"${sum(leaked):.2f}"]],
               ["simulated spend", f"at {model} list prices"])

    # An ADVISORY control has three delays in front of it.
    #   1. The detector must trip. Step 7 flags a DAY above SPIKE_FACTOR x normal,
    #      so some hours pass before the day's count is that high.
    #   2. The report must catch up. The Usage and Cost Analytics API typically
    #      refreshes within 4 hours of the usage and can take up to 24. (The older
    #      Usage and Cost API, now labelled legacy, typically shows usage within
    #      about 30 minutes; its docs say delays can be longer.)
    #   3. A person must read the finding and disable the key. Two hours is this
    #      lab's guess, and it assumes the check runs as soon as data arrives.
    response_hours = 2
    per_hour = key_requests[leak_days[0]] / 24
    trip = next((h for h in range(1, 25) if per_hour * h > SPIKE_FACTOR * normal_requests), None)
    rows = [["nothing: it ran for two days (step 7)", len(leaked), f"${sum(leaked):.2f}"]]
    for label, lag in (("report, 4 h refresh (typical)", 4), ("report, 24 h refresh (slowest)", 24)):
        hours = len(leaked) if trip is None else min(len(leaked), trip + lag + response_hours)
        rows.append([label, hours, f"${sum(leaked[:hours]):.2f}"])
    show.value("hours until the step 7 rule trips", trip or "never (threshold too high)")

    # An ENFORCED control does not wait for anyone. A workspace can carry its own
    # monthly spend limit; it can keep the workspace below the organisation's
    # limit, never raise it. When usage reaches it, requests are refused with HTTP
    # 400 (error type invalid_request_error, message starting "You have reached
    # your specified workspace API usage limits"). The message says when access
    # resumes; raising or removing the limit restores it sooner.
    # The limit below is invented. It counts EVERY key in the workspace, so the
    # walk starts from all of Development's spend this month, then goes hour by
    # hour. (The docs read here do not say how quickly a limit reacts; the
    # simulation lets it react within the hour.)
    limit = 10.00
    spent = sum(dollars for day, dollars in workspace_spend.items() if "2026-12-01" <= day < leak_days[0])
    headroom = limit - spent
    hours = 0
    for day in (day for day in leak_days for _ in range(24)):
        spent += workspace_spend[day] / 24
        if spent > limit:
            break
        hours += 1
    reached = "" if hours < len(leaked) else " (never reached)"
    rows.append([f"workspace spend limit, ${limit:.0f} a month{reached}", hours, f"${sum(leaked[:hours]):.2f}"])
    show.table(rows, ["what ends the leak", "hours it ran", "leaked spend"])

    quiet = [dollars for day, dollars in workspace_spend.items() if day not in leak_days]
    show.say(f"""
        With fresh data and a person awake, the report can beat the limit; with
        slow data or a sleeping person, it can lose. The limit needs neither, and
        it sets a ceiling: the workspace had ${headroom:.2f} left this month when the leak
        began, so even a much faster leak costs about that at most,
        as long as the limit reacts promptly (assumed here, not documented).

        The ceiling is only useful if it sits a little above what the workspace
        really spends: without the leak, Development runs at about
        ${statistics.mean(quiet) * 30:.2f} per 30 days. Once reached, the limit stops honest traffic in
        that workspace too, so a limit on Production is a decision about which
        outage you prefer. Keep Development and Staging tight and give
        Production room.
    """)

    # The whole inventory of controls in this lesson, sorted by what they do. The
    # first row is the cheapest of all. With an IP allowlist, a stolen key used
    # from outside the listed addresses is refused at once (step 2); an expiry
    # date bounds how long any leak can last.
    show.table([
        ["key scope, role, IP allowlist, expiry", "enforced", "each request (steps 1-3)"],
        ["workspace and organisation rate limits", "enforced", "requests, tokens per minute: 429"],
        ["spend limits you set (workspace, organisation)", "enforced", "monthly dollars: 400"],
        ["your usage tier's monthly spend cap", "enforced", "monthly dollars: 429"],
        ["start-up workspace guard (step 4)", "enforced by YOUR code", "only if you write and run it"],
        ["email alert at a spend amount", "advisory", "only if Anthropic bills you directly"],
        ["usage by key (step 7) and its detector", "advisory", "hours late; a person acts"],
    ], ["control", "kind", "what it covers"])
    # Four cautions from the documentation. (1) A spend limit on the DEFAULT
    # workspace might not count or stop some usage there (Console playground,
    # Managed Agents sessions, Claude Code signed in with a Console account);
    # the organisation limit still applies to it. (2) Limits on the "Claude Code"
    # workspace, which is created when a member first signs in to Claude Code with
    # a Console account, are checked separately: going over that workspace's limit
    # can return a 429 with a retry-after header instead of a 400. (3) The tier
    # cap's 429 is not a rate limit: it has no retry-after header, its
    # error.details.error_code is enforced_spend_limit_reached, and retrying does
    # not help. (4) A rate limit caps speed, not the month's total: a leak that
    # stays under it, like this one at about 70 requests an hour, never trips it.
    #
    # Attribution is a separate question: WHO or WHAT spent it. Per-key usage
    # (step 7) answers it for incident response. For spend per customer, a
    # workspace each is one design: every customer gets limits and a usage line,
    # but an organisation holds 1,000 workspaces by default. The usage report can
    # also group by `user_profile_id`, an id you create per end customer and send
    # with each request, with no workspace each - and so no limits each. Both
    # stop at the customer: to split spend between the PEOPLE inside one customer
    # company, use your own log. Lessons 10.3 and 14.3 compare designs; lesson
    # 15.6 covers the audit trail when several people share one agent.
    show.note("Workspace-per-customer is one attribution design among several: lessons 10.3, 14.3. "
              "Audit trail for shared agents: lesson 15.6.")

    show.takeaways([
        "Pick the narrowest credential: a workspace-scoped Developer key or a federated token "
        "for workloads, an Admin key only for managing the organisation.",
        "One workspace per environment gives separate keys, limits, resources and usage lines.",
        "Rotate with an overlap: create, deploy, verify, disable, watch, then delete. "
        "Disable can be undone; delete and expiry cannot.",
        "Watch usage per key and per workspace, and check the anthropic-workspace-id response "
        "header at start-up so a misplaced key is caught at once, not on the bill.",
        "Reports and alerts are advisory and arrive late; a workspace spend limit is enforced. "
        "Use the limit to cap the damage and the report to find the cause.",
    ])

    # TRY THIS
    # --------
    # 1. In data/07_scope_probes.json, give probe 4 a "workspace_header" of the
    #    Staging id and predict the result before running (Sam's role there?).
    # 2. Set RELOAD_LAG = 0 and rerun step 5: run A still fails, why? Then set
    #    it to 5: run B now fails at tick 7, although its verify step passed.
    #    Verify proved the new key works, not that every consumer switched to it.
    #    What should "verify" check before anyone disables the old key?
    # 3. Change SPIKE_FACTOR to 1.5: two new URGENT findings appear. Are they
    #    leaks or just busy days? Then try 50: the real leak (about 44x) is
    #    missed. Tuning a detector is choosing between missed leaks and false alarms.
    # 4. In the seed, set checkout-production's "expires_at" to
    #    "2026-12-01T00:00:00Z" and rerun: what happens to every probe that used it?
    # 5. In step 9, change `limit` to 20 and then to 5. How much leaks each time?
    #    Then compare each value with Development's spend in 30 days without a
    #    leak: which one would refuse honest requests before the month is over?


if __name__ == "__main__":
    run_lesson(main)
