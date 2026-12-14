"""
Lesson 12.3: Incident command - triage, mitigate, roll back, communicate

WHAT YOU WILL LEARN
-------------------
* How to set a severity from what users suffer and how many of them, not
  from the HTTP error rate, and how to read the blast radius early.
* Why the first fifteen minutes go to stopping the harm and not to finding
  the cause, and what each role does in them.
* How to choose from a menu of mitigations (roll back the release bundle,
  pin the model id, switch off a tool, fall back to a smaller feature,
  rate-limit a tenant, kill switch, forward fix) by time to effect, harm
  stopped, good traffic lost and how the move is undone.
* How to roll back a whole bundle, what a rollback cannot undo, and how to
  prove with numbers that a mitigation worked.
* How a model drafts the status update while code checks it and a person
  approves it, what a hand-off note holds, and what to collect when the
  provider is the cause.

WHY IT MATTERS
--------------
A feature built on a model can hurt users while every dashboard is green: the
replies arrive, the status is 200, and the content is wrong. When that
happens the instinct of an engineering team is to open the diff and look for
the bug. Every minute of that search, more users are harmed. Incident command
means a different order: decide how bad it is, stop the harm with the cheapest
move that can be undone, prove that it stopped, tell people what you know, and
only then look for the cause. The order is hard to keep under pressure, so this
lesson plays one incident minute by minute and counts what each choice costs.

HOW TO RUN
----------
    python run.py 12.3                    a seeded simulation; step 7 asks your local model for a draft and you to approve it
    python run.py 12.3 --offline          everything scripted, the same output every run
    python run.py 12.3 --provider claude  step 7 makes one or two small Claude calls

WORDS USED
----------
incident        an event that is hurting users now and needs a coordinated response.
severity (SEV)  how bad it is, from SEV1 (worst) to SEV4. It sets who is paged
                and how often updates go out.
blast radius    who and what is affected: which tenants, releases and request kinds.
tenant          one group of users of a shared system: here web chat, the shop counters
                and a fleet partner that books for many bikes.
mitigation      a change that stops or shrinks the harm without fixing the cause.
release bundle  everything that shipped together: prompt, tool definitions,
                handler code, model id and data snapshot (lesson 2.7).
rollback        putting back the last bundle that is known to have worked.
kill switch     one control that turns a feature or an agent off completely.
phantom         a "phantom confirmation": the assistant confirms a booking that does not exist.
probe           a scripted request with a known right answer, sent on a schedule.
commander       the incident commander: the one person who decides and keeps the clock.
kiosk           the screen at a shop counter; it caches its settings for a few minutes.
"""

import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, Script, chat, current_provider, pricing, run_lesson, show  # noqa: E402

# SOURCES (official documentation the product facts in steps 9 and 10 come from)
#   https://platform.claude.com/docs/en/api/errors            status codes, error types, retries, request-id
#   https://platform.claude.com/docs/en/api/handle-errors, .../build-with-claude/streaming   errors after a 200
#   https://platform.claude.com/docs/en/api/overview          response headers
#   https://platform.claude.com/docs/en/api/rate-limits, .../manage-claude/rate-limits-api
#   https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
#   https://platform.claude.com/docs/en/api/messages/create   tool_choice
#   https://platform.claude.com/docs/en/agents-and-tools/mcp-connector
#   https://platform.claude.com/docs/en/build-with-claude/prompt-caching         what invalidates the cache
#   https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
#   https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/change-tools-or-instructions
#   https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback  what `fallbacks` covers
#   https://platform.claude.com/docs/en/managed-agents/agent-setup, .../sessions (agent versions)
#   https://platform.claude.com/docs/en/managed-agents/events-and-streaming, .../session-operations
#   https://platform.claude.com/docs/en/managed-agents/scheduled-deployments
#   https://code.claude.com/docs/en/errors                    status.claude.com, 529 guidance
#   https://code.claude.com/docs/en/model-config              fallback model chains
#   https://code.claude.com/docs/en/agent-sdk/python          disallowed_tools, interrupt()

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_12_3"     # files this lesson writes at run time


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def pct(value):
    return f"{100 * value:.1f}%"


def clock(minute):
    """Minute 0 is 14:00, the moment release r42 went out. clock(12) -> '14:12'."""
    total = 14 * 60 + minute
    return f"{total // 60:02d}:{total % 60:02d}"


# ---- The simulator: one afternoon at the service desk -----------------------
# Every number below is MADE UP. The simulator stands in for the assistant so
# that each response plan can be replayed on the same traffic and counted.
SEED = 7
FIRST_MINUTE, LAST_MINUTE = -30, 90               # minutes relative to the release
TRAFFIC = {"web_chat": 9, "shop_counter": 5, "fleet_partner": 6}       # conversations per minute
BOOKING_SHARE = {"web_chat": 0.35, "shop_counter": 0.30, "fleet_partner": 0.70}
SURGE = (5, 35)             # the fleet partner's monthly booking run: its traffic doubles
SLOT_TAKEN = 0.30           # chance that the slot a customer asks for is already taken
PARTS_SHARE = 0.25          # share of questions about parts; only r42 can answer them
HTTP_ERROR = 0.005          # background failed calls, the same before and after
PHANTOM = {"r41": 0.03, "r42": 0.80, "r43": 0.03}   # chance a TAKEN slot is "confirmed" anyway
CLAIM_WITHOUT_TOOL = 0.08   # r42 with the booking tool off: says "booked" in plain text
KIOSK_LAG = 6               # shop counters cache their configuration for 6 minutes
RELEASE = (0, {"bundle": "r42"})
DEFAULTS = {"bundle": "r41", "booking_tool": "on", "booking_route": "assistant", "assistant": "on", "fleet_shed": 0.0}
HARM = {"phantom"}
DEGRADED = {"sent_to_phone", "form_link", "static_page", "shed"}
# A PRODUCT DECISION, not a statistic: one phantom confirmation (a customer travels
# to the shop for nothing) counts as much as 20 conversations sent to a phone or form.
HARM_WEIGHT = 20
# The monitor that pages: a check every 6 minutes over the last 10 minutes that
# needs two bad runs in a row, so one noisy run wakes nobody (lessons 11.4, 12.5).
ALERT = {"every": 6, "window": 10, "threshold": 0.05, "runs_in_a_row": 2}
PROBE_TRIES, PROBE_FAILS_AT, PROBE_PASSES_NEEDED = 5, 2, 3
RECOVERED_BELOW, MIN_WATCH = 0.05, 30


def make_world(seed):
    """The afternoon's traffic, fixed BEFORE anyone reacts to it. Each conversation
    carries its own dice (`u`, `u2`). A response plan changes what the system
    does with a conversation, never which conversations arrive, so two plans
    are compared on exactly the same customers."""
    rng = random.Random(seed)
    world = []
    for minute in range(FIRST_MINUTE, LAST_MINUTE):
        for tenant, mean in TRAFFIC.items():
            surge = 2 if tenant == "fleet_partner" and SURGE[0] <= minute < SURGE[1] else 1
            for _ in range(surge * (mean + rng.randint(-2, 2))):
                booking = rng.random() < BOOKING_SHARE[tenant]
                world.append({
                    "id": f"c{len(world):04d}", "minute": minute, "tenant": tenant, "booking": booking,
                    "slot_taken": booking and rng.random() < SLOT_TAKEN,
                    "parts": (not booking) and rng.random() < PARTS_SHARE,
                    "fails": rng.random() < HTTP_ERROR, "u": rng.random(), "u2": rng.random()})
    return world


def controls_at(minute, tenant, actions):
    """The controls in force for one tenant at one minute. `actions` is a list of
    (minute it takes effect, {control: value}); later actions win. A bundle
    change reaches the shop counters KIOSK_LAG minutes late, which is why
    step 6 verifies per tenant and not only in total."""
    state = dict(DEFAULTS)
    for effective, sets in sorted(actions, key=lambda action: action[0]):
        for key, value in sets.items():
            lag = KIOSK_LAG if key == "bundle" and tenant == "shop_counter" else 0
            if minute >= effective + lag:
                state[key] = value
    return state


def respond(conv, state):
    """What happens to one conversation under the controls in force."""
    if state["assistant"] == "off":
        return "static_page"                      # kill switch: nobody is served
    if conv["tenant"] == "fleet_partner" and conv["u2"] < state["fleet_shed"]:
        return "shed"                             # tenant limit: "busy, try later"
    if conv["fails"]:
        return "http_error"
    bundle = state["bundle"]
    if not conv["booking"]:
        return "sent_to_phone" if conv["parts"] and bundle == "r41" else "answered"
    if state["booking_route"] == "form":
        return "form_link"                        # smaller feature: no booking in chat
    if state["booking_tool"] == "off":
        return "phantom" if bundle == "r42" and conv["u"] < CLAIM_WITHOUT_TOOL else "sent_to_phone"
    if conv["slot_taken"]:
        return "phantom" if conv["u"] < PHANTOM[bundle] else "offered_other_slot"
    return "booked"


def play(world, actions):
    """Every conversation of the afternoon with its outcome under a list of actions."""
    records = []
    for conv in world:
        state = controls_at(conv["minute"], conv["tenant"], actions)
        records.append(dict(conv, bundle=state["bundle"], outcome=respond(conv, state)))
    return records


def count(records, lo, hi, outcomes=None, **where):
    """Records in minutes [lo, hi), optionally by outcome and by field values."""
    return sum(1 for r in records if lo <= r["minute"] < hi
               and (outcomes is None or r["outcome"] in outcomes)
               and all(r[key] == value for key, value in where.items()))


def first_alert(records):
    """The minute the monitor pages, following the ALERT rule."""
    streak = 0
    for minute in range(0, LAST_MINUTE, ALERT["every"]):
        lo = minute - ALERT["window"]
        rate = count(records, lo, minute, HARM) / max(1, count(records, lo, minute, booking=True))
        streak = streak + 1 if rate >= ALERT["threshold"] else 0
        if streak >= ALERT["runs_in_a_row"]:
            return minute
    return None


def score(world, actions, decide):
    """Harm and lost good traffic in the 60 minutes after the decision."""
    records = play(world, actions)
    harm = count(records, decide, decide + 60, HARM)
    lost = count(records, decide, decide + 60, DEGRADED)
    return harm, lost, HARM_WEIGHT * harm + lost


# ---- Severity (step 2), bundles (step 5), verification (step 6) -------------

# Rows: what kind of harm. Columns: how much of the traffic (blast radius).
# The cells are a policy this team wrote down on a quiet day. During an
# incident nobody argues about them; they are looked up.
SEVERITY_GRID = {"wrong commitment or action": [3, 2, 1],
                 "cannot complete the task": [4, 3, 2],
                 "degraded, workaround exists": [4, 4, 3]}
RADIUS_EDGES = (0.02, 0.20)        # under 2% of conversations, 2% to 20%, 20% and more
POLICY = {     # SEV: (who is paged, minutes between internal updates, first public update within)
    1: ("commander, operations, communications, duty manager", 15, 15),
    2: ("commander, operations, communications", 30, 30),
    3: ("the feature owner, in working hours", 240, 240),
    4: ("nobody; a ticket", 1440, 1440)}
PARTS = ("prompt", "tools", "handler", "model", "catalogue_index")


def severity(kind, share):
    column = sum(1 for edge in RADIUS_EDGES if share >= edge)
    return SEVERITY_GRID[kind][column]


def check_set(parts, needs, released):
    """Is this set of parts consistent, and has exactly this set ever run?"""
    problems = []
    if parts["tools"] not in needs["prompt"][parts["prompt"]]["tools"]:
        problems.append(f"prompt {parts['prompt']} was written for tools "
                        f"{'/'.join(needs['prompt'][parts['prompt']]['tools'])}, not {parts['tools']}")
    if parts["handler"] not in needs["tools"][parts["tools"]]["handler"]:
        problems.append(f"tools {parts['tools']} need handler "
                        f"{'/'.join(needs['tools'][parts['tools']]['handler'])}, not {parts['handler']}")
    ran_as = [name for name, bundle in released.items() if all(bundle[k] == parts[k] for k in PARTS)]
    return problems, ran_as


def probe_fail_chance(p):
    """Chance that PROBE_TRIES tries show PROBE_FAILS_AT or more phantoms (binomial)."""
    fewer = sum(math.comb(PROBE_TRIES, k) * p ** k * (1 - p) ** (PROBE_TRIES - k)
                for k in range(PROBE_FAILS_AT))
    return 1 - fewer


def wilson_upper(bad, n, z=1.96):
    """Upper end of the 95% Wilson interval for a rate: "the true rate is
    probably below this". Unlike bad/n it is honest about small samples:
    0 bad out of 10 gives 27.8%, 1 bad out of 100 gives 5.4%."""
    if n == 0:
        return 1.0
    p = bad / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre + spread) / (1 + z * z / n)


def lucky_pass(rate, per_look, looks):
    """Chance that a release with this TRUE phantom rate is called recovered at
    one of `looks` checks, with `per_look` new bookings before each check."""
    open_states, passed = {0: 1.0}, 0.0            # phantoms so far -> probability, still watching
    for look in range(1, looks + 1):
        after = {}
        for bad, chance in open_states.items():
            for new in range(per_look + 1):
                step = math.comb(per_look, new) * rate ** new * (1 - rate) ** (per_look - new)
                after[bad + new] = after.get(bad + new, 0.0) + chance * step
        n, open_states = look * per_look, {}
        for bad, chance in after.items():
            if n >= MIN_WATCH and wilson_upper(bad, n) < RECOVERED_BELOW:
                passed += chance
            else:
                open_states[bad] = chance
    return passed


def run_response(world, decide, menu):
    """Play the chosen response: bookings to the web form, roll back, lift the
    form when probes pass on every tenant, then watch real traffic."""
    form_at = decide + menu["smaller_feature"]["minutes_to_effect"]
    back_at = decide + menu["rollback_bundle"]["minutes_to_effect"]
    actions = [RELEASE, (form_at, {"booking_route": "form"}), (back_at, {"bundle": "r41"})]
    rng = random.Random(SEED + 1)
    probes, streak, lift_at = [], 0, LAST_MINUTE
    for minute in range(form_at, LAST_MINUTE):
        row = {}
        for tenant in TRAFFIC:
            bundle = controls_at(minute, tenant, actions)["bundle"]
            row[tenant] = (bundle, sum(1 for _ in range(PROBE_TRIES) if rng.random() < PHANTOM[bundle]))
        passed = all(hits < PROBE_FAILS_AT for _, hits in row.values())
        probes.append((minute, row, passed))
        streak = streak + 1 if passed else 0
        if streak == PROBE_PASSES_NEEDED:
            lift_at = minute + 1 + menu["smaller_feature"]["minutes_to_effect"]
            break
    actions.append((lift_at, {"booking_route": "assistant"}))
    records = play(world, actions)
    watch, verified = [], None
    for minute in range(lift_at + 1, LAST_MINUTE + 1):
        n = count(records, lift_at, minute, booking=True)
        bad = count(records, lift_at, minute, HARM)
        watch.append((minute, n, bad, wilson_upper(bad, n)))
        if n >= MIN_WATCH and watch[-1][3] < RECOVERED_BELOW:
            verified = minute
            break
    return {"records": records, "form_at": form_at, "back_at": back_at, "probes": probes,
            "lift_at": lift_at, "watch": watch, "verified": verified}


# ---- Status updates (step 7) and "ours or theirs?" (step 9) -----------------

DRAFT_SYSTEM = (
    "You draft incident status updates for Spoke & Sprocket, a bicycle workshop. You get the "
    "facts of an incident as JSON. Write two updates. internal: for the team, 3 to 5 sentences "
    "with severity, status, times, numbers, what was done and what is still open. public: for "
    "customers, 3 to 5 plain sentences: what happened and when, what works again and what does "
    "not yet, what a customer should do, and when the next update comes. Rules: plain text, no "
    "markdown. Use only facts and numbers from the input. Do not say that work is finished when "
    "the facts do not say so. If the cause is not known, say so and do not guess. In the public text "
    "name no internal system, release, prompt, tool, model or person, and promise nothing about "
    'the future. Reply with JSON only: {"internal": "...", "public": "..."}')
DRAFT_SCHEMA = {"type": "object", "required": ["internal", "public"], "additionalProperties": False,
                "properties": {"internal": {"type": "string"}, "public": {"type": "string"}}}
NUMBER = re.compile(r"(?<![A-Za-z\d])\d+(?::\d\d)?")       # 48, 14:12; not the 42 in "r42"
INTERNAL_WORDS = re.compile(r"\b(r4\d|p1\d|v[78]|h3\.\d|bundle|prompt|tool|model|kiosk|rollback|rolled back)\b", re.I)
CAUSE_CLAIMS = re.compile(r"\b(caused by|because of|due to|root cause (?:is|was)|"
                          r"the cause (?:is|was)(?! not| still| unknown| unclear))\b", re.I)
PROMISES = re.compile(r"\b(fully resolved|will not happen again|never happen|guarantee)", re.I)
# Claims of finished work. A model likes to close the story ("all bookings have
# been corrected") while the list of customers to call is still untouched.
FINISHED = re.compile(r"\b(?:(?:is|are|was|were|has been|have been|we have|we['\u2019]ve) (?:(?!not|never)\w+ )?"
                      r"(?:contacted|called|notified|corrected|fixed|resolved|rebooked)"
                      r"|reached out|(?:fully|verified) (?:fixed|resolved))\b", re.I)
STILL_OPEN = re.compile(r"\b(no|none|0|until|once)\b", re.I)      # "until all customers are called" is fine


def parse_draft(text):
    """{"internal": ..., "public": ...} or None. Never crash on what a model wrote."""
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    internal, public = data.get("internal"), data.get("public")
    if isinstance(internal, str) and isinstance(public, str) and internal.strip() and public.strip():
        # A status page shows markdown as raw characters, and stars would hide words from the checks.
        return {name: " ".join(re.sub(r"[*`]", "", text).split())
                for name, text in (("internal", internal), ("public", public))}
    return None


def review_draft(draft, facts):
    """Everything a machine can check BEFORE a person spends time on the draft."""
    problems = []
    allowed = set(NUMBER.findall(json.dumps(facts)))
    for name in ("internal", "public"):
        invented = sorted({n for n in NUMBER.findall(draft[name]) if n not in allowed})
        if invented:
            problems.append(f"{name}: numbers that are not in the facts: {', '.join(invented)}")
        if facts["cause"] == "not yet known" and CAUSE_CLAIMS.search(draft[name]):
            problems.append(f"{name}: states a cause, and the cause is not yet known")
        claims = [match.group(0) for sentence in re.split(r"(?<=[.!?;])\s", draft[name])
                  if not STILL_OPEN.search(sentence) for match in FINISHED.finditer(sentence)]
        if claims and facts["customers_contacted"] == 0:
            problems.append(f"{name}: claims finished work (\"{claims[0]}\"), but the facts say "
                            "mitigated and 0 customers contacted")
    public = draft["public"]
    leaked = sorted({m.group(0).lower() for m in INTERNAL_WORDS.finditer(public)})
    if leaked:
        problems.append(f"public: internal words: {', '.join(leaked)}")
    if PROMISES.search(public):
        problems.append("public: makes a promise the team cannot keep yet")
    if facts["started"] not in public or facts["next_update"] not in public:
        problems.append("public: must give the start time and the time of the next update")
    if not re.search(r"\b(contact|call)", public, re.I):
        problems.append("public: must say what a customer should do")
    if facts["severity"] not in draft["internal"] or str(facts["customers_affected"]) not in draft["internal"]:
        problems.append("internal: must give the severity and the number of customers affected")
    return problems


def fill(texts, facts):
    """One pair of texts from data/03_status_drafts.json with the facts filled in.
    The file holds the two scripted drafts of the offline back end (a fluent,
    confident, wrong one and a careful one) and the fixed fallback template."""
    return {name: text.format(**facts) for name, text in texts.items()}


def whose_incident(window):
    """A first verdict from the error mix. The ORDER of the checks is the point:
    cheap, decisive evidence first. It is a starting point for a person."""
    failures = {name: n for name, n in window["by_status"].items() if name != "ok"}
    top = max(failures, key=failures.get)
    tenant = window["failures_top_tenant"]
    one_tenant = tenant["share_of_failures"] - tenant["share_of_traffic"] > 0.15
    if top == "no_request_id":
        return top, "the path in between"         # every API response carries a request-id: this reply is not its own
    if top == "429":
        # A code of "ramp_limit_exceeded" (traffic grew too fast) is our load as well.
        capped = any(s.get("error_code") == "enforced_spend_limit_reached" for s in window["samples"])
        return top, "our spend cap" if capped else "our load"
    if top in ("500", "529"):
        clean = window["own_change_minutes_ago"] is None and not one_tenant
        return top, "the provider" if clean else "unclear"
    recent_release = window["own_change_minutes_ago"] is not None and window["failures_on_newest_bundle"] > 0.9
    return top, "our release" if recent_release else "unclear"


def main() -> None:
    show.title("Lesson 12.3: Incident command")
    provider = current_provider()
    releases = load_json("03_release_bundles.json")
    menu = {option["id"]: option for option in load_json("03_mitigation_menu.json")["options"]}
    world = make_world(SEED)
    unmitigated = play(world, [RELEASE])           # what happens if nobody does anything
    log = []                                       # the incident timeline: (minute, who, what)

    # ------------------------------------------------------------------ 1 --
    show.step("1. Saturday afternoon: the page")
    # The scenario. The service desk assistant of Spoke & Sprocket answers
    # questions and books service slots for three tenants. At 14:00 release r42
    # went out, and its gate had passed (lesson 7.4). From then on, when a
    # customer asks for a slot that is already taken, the assistant often
    # replies "your booking is confirmed" although nothing was booked. Each
    # such reply is an HTTP 200 with a normal stop_reason: the error panel stays flat.
    alert = first_alert(unmitigated)
    alert = 12 if alert is None else alert         # only after an edit that silences the monitor
    rows = []
    for lo in range(-18, alert, 6):
        conv, bookings = count(unmitigated, lo, lo + 6), count(unmitigated, lo, lo + 6, booking=True)
        phantom = count(unmitigated, lo, lo + 6, HARM)
        rows.append([f"{clock(lo)}-{clock(lo + 6)}", conv,
                     pct(count(unmitigated, lo, lo + 6, {"http_error"}) / conv),
                     bookings, phantom, pct(phantom / bookings)])
    show.table(rows, headers=["window", "conversations", "HTTP errors", "bookings",
                              "phantom confirmations", "phantom / bookings"])
    show.note("Simulated traffic (seeded). No figure in this lesson is a measurement of a model.")
    show.say(f"""
        PAGE {clock(alert)}  service-desk-assistant  phantom_confirmations: the assistant said
        "confirmed" with no booking record in at least {pct(ALERT['threshold'])} of booking
        conversations, on {"one check" if ALERT['runs_in_a_row'] == 1 else f"{ALERT['runs_in_a_row']} checks in a row"}.
    """)
    show.table([[clock(c["minute"]), c["kind"], c["what"]] for c in releases["change_log"]],
               headers=["when", "kind", "recent changes on our side"])
    reports = [r for r in releases["customer_reports"] if r["minute"] <= alert]      # known at the page
    show.value("customer reports", f"{len(reports)} since {clock(reports[0]['minute'])}, e.g. "
               f"\"{reports[0]['text']}\"" if reports else "none yet")
    log.append((alert, "monitor", "page: phantom confirmations above the threshold"))

    # ------------------------------------------------------------------ 2 --
    show.step("2. Triage: severity from user impact and blast radius")
    # THE NAIVE RULE reads the panel every team already has: the HTTP error
    # rate. THE RULE THAT WORKS asks two questions about USERS: what kind of
    # harm is it, and how much of the traffic does it touch. A wrong commitment
    # ("your booking is confirmed") ranks above "cannot complete the task",
    # because the user does not know anything is wrong and acts on it.
    recent = (alert - 5, alert)
    conv_recent = count(unmitigated, *recent)
    harmed_recent = count(unmitigated, *recent, HARM)
    share = harmed_recent / conv_recent
    level = severity("wrong commitment or action", share)
    http_rate = count(unmitigated, *recent, {"http_error"}) / conv_recent
    show.table([
        ["naive: HTTP error rate", pct(http_rate), "under 1%: no incident" if http_rate < 0.01 else "noise"],
        ["harm kind", "wrong commitment or action", "top row of the grid"],
        ["share of conversations harmed", pct(share), "which column of the grid"],
        ["customers harmed so far", count(unmitigated, 0, alert, HARM), f"{harmed_recent / 5:.1f} more every minute"],
        ["if nobody acts for an hour", f"about {round(harmed_recent / 5 * 60)} more", "it does not heal"],
    ], headers=["question", "answer at " + clock(alert), "reading"])
    show.table([[kind] + [f"SEV{sev}" for sev in cells] for kind, cells in SEVERITY_GRID.items()],
               headers=["harm kind \\ share of traffic", "under 2%", "2% to 20%", "20% or more"])
    page, cadence, public_within = POLICY[level]
    show.value("severity", f"SEV{level}: page {page}; internal update every {cadence} min, "
               f"first public update within {public_within} min")
    # BLAST RADIUS: cut the same symptom three ways. The cut that separates
    # "all bad" from "all fine" names the suspect before anyone reads a diff.
    # Release r41 served everyone until 14:00 and the shop counters until
    # 14:06 (kiosk cache), so the traffic itself contains a control group.
    rows = []
    for tenant in TRAFFIC:
        n = count(unmitigated, 0, alert, booking=True, tenant=tenant)
        bad = count(unmitigated, 0, alert, HARM, tenant=tenant)
        rows.append(["tenant", f"{tenant}, bookings since 14:00", n, bad, pct(bad / n)])
    for bundle in ("r41", "r42"):
        n = count(unmitigated, FIRST_MINUTE, alert, booking=True, bundle=bundle)
        bad = count(unmitigated, FIRST_MINUTE, alert, HARM, bundle=bundle)
        rows.append(["release", f"{bundle}, bookings since {clock(FIRST_MINUTE)}", n, bad, pct(bad / n)])
    n = count(unmitigated, 0, alert, booking=False)
    bad = count(unmitigated, 0, alert, HARM, booking=False)
    rows.append(["request kind", "everything that is not a booking", n, bad, pct(bad / n)])
    show.table(rows, headers=["cut by", "value", "conversations", "phantom", "rate"])
    hit = [tenant for tenant in TRAFFIC if count(unmitigated, 0, alert, HARM, tenant=tenant)]
    tenants_hit = "every tenant" if len(hit) == len(TRAFFIC) else " and ".join(hit)
    same_story = f"{len(reports)} customer reports say the same, so this is no false alarm. " if reports else ""
    show.say(f"""
        Hit so far: {tenants_hit}. Only bookings are hit, and release r42 is hit while r41 stays at
        its normal background. Two more changes are on the list. The fleet partner's run began
        at 14:05, after the first phantoms, and tenants without a run are hit too. The catalogue
        refresh ended at 13:18, and nothing rose until r42 put the new index to use.
        {same_story}That is enough to act on. WHY r42 does this is unknown, and for the next half hour it
        does not need to be known.
    """)
    log += [(alert + 1, "Asha", "takes command, names operations and communications leads, opens the log"),
            (alert + 2, "Asha", f"declares SEV{level} from user impact"),
            (alert + 3, "Tomas", f"blast radius: {tenants_hit}, bookings only, release r42 only")]

    # ------------------------------------------------------------------ 3 --
    show.step("3. Roles, and the first fifteen minutes")
    # ROLES. An incident needs one person who decides. If three engineers each
    # try their own fix, changes overlap and nobody can say which one worked.
    # On a small team one person can hold two roles, with one exception: the
    # commander makes no changes, because a person who types is not watching the clock.
    show.table([
        ["incident commander", "Asha", "decides, keeps the clock and the log, hands off in writing"],
        ["operations lead", "Tomas", "makes the changes the commander decides; reports what he sees"],
        ["communications lead", "Mei", "writes the updates; approves every customer-facing word"],
    ], headers=["role", "today", "does"])
    # STOP THE BLEEDING FIRST. Two plans on the same afternoon. "Cause first":
    # the team debugs r42 and ships a fix (50 minutes if all goes well).
    # "Mitigate first": the rollback is decided 4 minutes after the page.
    decide = alert + 4
    fix_at = decide + menu["forward_fix"]["minutes_to_effect"]
    back_at = decide + menu["rollback_bundle"]["minutes_to_effect"]
    harm_a = count(play(world, [RELEASE, (fix_at, {"bundle": "r43"})]), alert, LAST_MINUTE, HARM)
    harm_b = count(play(world, [RELEASE, (back_at, {"bundle": "r41"})]), alert, LAST_MINUTE, HARM)
    show.table([
        ["find the cause first", clock(fix_at), harm_a],
        ["mitigate first (roll back)", clock(back_at), harm_b],
    ], headers=["plan", "harm starts to stop", f"customers harmed {clock(alert)}-{clock(LAST_MINUTE)}"])
    show.say(f"Cause first: {harm_a - harm_b} more customers with a false confirmation. And the 50 minutes are "
             "optimistic: four parts changed, and nobody knows yet which one is at fault.")
    show.table([
        ["+1", "commander", "take command out loud; name the roles; open one channel and the log"],
        ["+2", "commander", "set the severity from user impact; the grid sets who is paged"],
        ["+3", "operations", "blast radius: which tenants, which release, which request kind"],
        ["+4", "commander", "choose the mitigation from the menu (step 4); no debugging on production"],
        ["+5", "communications", "first internal update from a template: impact, severity, action, next update"],
        ["+5 to +12", "operations", "apply the changes one at a time; verify each (step 6)"],
        ["+8", "communications", "holding statement for customers: what they may see, what to do"],
        ["+15", "commander", "is the harm falling? If not, take the next, blunter option on the menu"],
    ], headers=["after the page", "who", "what"])

    # ------------------------------------------------------------------ 4 --
    show.step("4. The mitigation menu: time to effect, harm stopped, good traffic lost")
    # Each option is replayed on the same afternoon from the decision at
    # minute +4, and three things are counted over the next 60 minutes:
    #   phantom      customers who still get a false confirmation
    #   lost         good conversations made worse (phone, form, static page, shed)
    #   weighted     HARM_WEIGHT x phantom + lost: one number to rank by
    # The menu (data/03_mitigation_menu.json) was written BEFORE the incident,
    # and each "minutes to effect" comes from a drill. A mitigation that was
    # never rehearsed has an unknown time to effect.
    scored = {}
    for option in menu.values():
        actions = [RELEASE] + ([(decide + option["minutes_to_effect"], option["sets"])] if option["sets"] else [])
        scored[option["id"]] = score(world, actions, decide)
    form_at = decide + menu["smaller_feature"]["minutes_to_effect"]
    planned_lift = back_at + KIOSK_LAG + PROBE_PASSES_NEEDED + menu["smaller_feature"]["minutes_to_effect"]
    scored["two_moves"] = score(world, [RELEASE, (form_at, {"booking_route": "form"}), (back_at, {"bundle": "r41"}),
                                        (planned_lift, {"booking_route": "assistant"})], decide)
    labels = {key: option["label"] for key, option in menu.items()}
    labels["two_moves"] = "two moves: web form now, roll back, lift the form after probes"
    rows = [[labels[key], clock(form_at if key == "two_moves" else decide + menu[key]["minutes_to_effect"]),
             harm, lost, total] for key, (harm, lost, total) in scored.items()]
    show.table(rows, headers=["option", "effect from", "phantom, next 60 min", "lost", "weighted"])
    best = min(scored, key=lambda key: scored[key][2])
    show.value("lowest weighted cost", labels[best])
    # Read the rows, not only the winner:
    # * Pinning the model id changes nothing: the id is the same in r41 and r42.
    #   A mitigation has to match a hypothesis that the evidence allows.
    # * Switching the tool off takes effect in one minute, as fast as anything
    #   on the menu, yet phantoms continue: in this simulation the r42 prompt
    #   still asks for a confirmation, and the model sometimes writes one with
    #   no tool call. Verify, never assume.
    # * Two moves beat each single one: a blunt, fast control (the web form)
    #   buys the minutes the precise one (the rollback) needs, then is lifted.
    # * The kill switch stops the most harm and loses the most good traffic.
    #   Whether it wins depends on HARM_WEIGHT, and the break-even is a number:
    harm_k, lost_k, _ = scored["kill_switch"]
    harm_b, lost_b, _ = scored[best]
    if harm_b > harm_k:
        show.value("break-even", f"the kill switch beats that row only if one phantom confirmation is "
                   f"worse than {(lost_k - lost_b) / (harm_b - harm_k):.0f} lost conversations "
                   f"(this team says {HARM_WEIGHT})")
    show.table([[key, option["undo"], option["blind_spot"]] for key, option in menu.items()],
               headers=["option", "undone by", "risk: what it does not cover"])
    show.table([
        ["a release in the last hours, failures only on it", "roll back the whole bundle"],
        ["failures on every release; the configured model changed", "pin the last good model id"],
        ["one tool misbehaves, the rest is fine", "tool off, and route its requests elsewhere"],
        ["one tenant sends the load or the bad input", "limit that tenant"],
        ["severe harm, nothing narrower ready in minutes", "kill switch, then narrow it"],
        ["provider errors on all tenants, no change of ours", "degrade and wait; no rollback (step 9)"],
        ["mild harm, cause known, gate is fast", "forward fix through the normal gate"],
    ], headers=["what you know five minutes in", "first move"])
    log += [(decide, "Asha", "decision: bookings to the web form now, roll back r42, lift the form after probes"),
            (decide + 1, "Mei", "first internal update, from the template")]

    # ------------------------------------------------------------------ 5 --
    show.step("5. Roll back the whole bundle, and what a rollback cannot undo")
    # r42 changed four parts at once: prompt, tool definitions, handler and
    # catalogue index (the first two candidates below keep the new index).
    # Under pressure it is tempting to put back "just the prompt". Each part
    # declares what it needs from the others, so a candidate set can be checked
    # before it is deployed. The second question matters as much: has EXACTLY
    # this set ever served traffic? A set that never ran is a new release,
    # made in the middle of an incident, without its gate.
    bundles, needs = releases["bundles"], releases["needs"]
    for name, bundle in bundles.items():
        if bundle["model"] not in pricing.MODELS:
            show.note(f"{name} names a model id that lab/pricing.py does not list: {bundle['model']}")
    candidates = {"prompt only": dict(bundles["r42"], prompt="p17"),
                  "prompt and tools": dict(bundles["r42"], prompt="p17", tools="v7"),
                  "whole bundle r41": dict(bundles["r41"])}
    rows = []
    for name, parts in candidates.items():
        problems, ran_as = check_set(parts, needs, bundles)
        if problems:
            verdict = "BROKEN: " + problems[0]
        elif ran_as:
            verdict = f"ran as {ran_as[0]} for {bundles[ran_as[0]]['days_in_production']} days"
        else:
            verdict = "fits together, but never ran as a set: untested"
        rows.append([name, " / ".join(parts[k] for k in PARTS if k != "model"), verdict])
    show.table(rows, headers=["roll back", "prompt / tools / handler / index", "check"])
    drill = releases["rollback_drill"]
    show.value("the way back", f"rehearsed on {drill['date']}: {drill['minutes_to_effect']} min, "
               f"shop counters {drill['kiosk_extra_minutes']} min more (a kiosk caches its settings)")
    played = run_response(world, decide, menu)
    records, verified = played["records"], played["verified"] or LAST_MINUTE
    # WHAT THE ROLLBACK DOES NOT UNDO. A rollback changes the next reply, never
    # a past one. Every action the assistant took in the bad window needs its
    # own compensation: here a call to each customer. The list is built from
    # the records now, while the incident is open, and it gets an owner.
    queue = [r for r in records if r["outcome"] in HARM and 0 <= r["minute"] < verified]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT / "compensation_queue.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps({"conversation": r["id"], "time": clock(r["minute"]), "tenant": r["tenant"],
                                      "action": "call the customer, offer a real slot"}) + "\n" for r in queue)
    show.value("cannot be undone", f"{len(queue)} confirmations already sent -> "
               f"{(OUTPUT / 'compensation_queue.jsonl').relative_to(ROOT).as_posix()}")
    show.table([
        ["messages and confirmations already sent", "contact each customer (the queue above)"],
        ["actions already executed (bookings, refunds, emails)", "a compensating action per record"],
        ["conversations in flight on the bad bundle", "r41 for new ones; end these or append the change (step 10)"],
        ["evidence: r42 logs, prompts, tool results", "keep it; lock r42 against re-release"],
        ["the warm prompt cache of the bad bundle", "r41's cache entry may have expired: writing it again costs a little"],
    ], headers=["a rollback leaves behind", "what to do about it"])

    # ------------------------------------------------------------------ 6 --
    show.step("6. Did it work? Verify before you say so")
    # THE NAIVE CHECK: right after bookings went to the web form the phantom
    # count is zero. True, and it proves nothing about the rollback: no booking
    # reaches the assistant any more. A dark feature has no traffic to verify it.
    form_at, back_at, lift_at = played["form_at"], played["back_at"], played["lift_at"]
    dark = (form_at, form_at + 3)
    show.value("naive check", f"{clock(dark[0])}-{clock(dark[1])}: {count(records, *dark, HARM)} phantoms, and "
               f"{count(records, *dark, {'booked', 'offered_other_slot'})} bookings handled by the assistant")
    # PROBES do the verifying while the feature is dark. A probe books a slot
    # that is known to be taken, through the assistant path, once per minute
    # and tenant. The failure is a matter of chance (lesson 12.2), so a probe
    # makes several tries and fails at a count a healthy release rarely reaches.
    show.value("probe rule", f"{PROBE_TRIES} tries, FAIL at {PROBE_FAILS_AT} or more phantoms: fails "
               f"{pct(probe_fail_chance(PHANTOM['r42']))} of the time on r42 and "
               f"{pct(probe_fail_chance(PHANTOM['r41']))} on r41 (a false alarm)")
    rows = [[clock(minute)] + [f"{bundle} {hits}/{PROBE_TRIES}" for bundle, hits in row.values()]
            + ["pass" if passed else "FAIL"] for minute, row, passed in played["probes"] if minute >= back_at - 2]
    show.table(rows, headers=["probe at"] + list(TRAFFIC) + ["all tenants"])
    show.say(f"""
        At {clock(back_at)} two tenants are back on r41 and their probes pass. The shop counters
        still serve r42 from their cache until {clock(back_at + KIOSK_LAG)}. A total over all
        tenants would have looked "mostly fine" {KIOSK_LAG} minutes too early. After
        {PROBE_PASSES_NEEDED} passes in a row on every tenant the web form is lifted, effective
        {clock(lift_at)}.
    """)
    # REAL TRAFFIC has the last word. The question is not "is the rate low this
    # minute" but "is the true rate below a line we chose" (5% here: far below
    # the incident, above the background). The upper end of a 95% interval
    # answers it, and it needs enough bookings.
    rows = [[clock(minute), n, bad, pct(bad / n) if n else "n/a", pct(upper),
             "VERIFIED" if n >= MIN_WATCH and upper < RECOVERED_BELOW else "keep watching"]
            for minute, n, bad, upper in played["watch"]
            if (minute - lift_at) % 3 == 0 or minute == played["verified"]]
    show.table(rows, headers=["at", "bookings since lift", "phantom", "rate", "95% upper bound", "status"])
    # THE CATCH in that loop: the 95% belongs to ONE look at a sample size fixed
    # in advance. The loop looks every minute and stops at the first good one.
    smallest = next(n for n in range(MIN_WATCH, 10000) if wilson_upper(0, n) < RECOVERED_BELOW)
    show.say(f"""
        Many looks make a lucky pass more likely. A release whose true rate is exactly
        {pct(RECOVERED_BELOW)} passes one look at {smallest} bookings (the smallest number that can pass)
        {pct((1 - RECOVERED_BELOW) ** smallest)} of the time. Checked every minute for an hour, at 9 bookings
        a minute, it passes at some point {pct(lucky_pass(RECOVERED_BELOW, 9, 60))} of the time. So fix the number of bookings
        before you look, or keep watching after the first pass: the status here is
        "monitoring", not "resolved".
    """)
    if played["verified"] is None:
        show.note("Not verified by the end of the afternoon: the incident stays open.")
    else:
        show.value("mitigated and verified", f"{clock(verified)}, {verified - alert} minutes after the page. "
                   "'Resolved' waits for the cause and the customer calls.")
    log += [(form_at, "Tomas", "bookings routed to the web form"),
            (form_at + 2, "Mei", "holding statement for customers, from the template"),
            (back_at, "Tomas", "r41 serving web chat and fleet partner"),
            (back_at + KIOSK_LAG, "Tomas", "r41 serving the shop counters too"),
            (lift_at, "Tomas", "probes passed on every tenant; web form lifted"),
            (lift_at + 1, "Mei", "second internal update, from the template"),
            (verified, "Asha", "live traffic verified: status 'mitigated, monitoring'")]

    # ------------------------------------------------------------------ 7 --
    show.step("7. Status update: the model drafts, code checks, a person approves")
    # Writing a clear update while an incident runs is hard, and a model is good
    # at it. It is also good at fluent guesses. So the work is divided:
    #   facts     assembled by CODE from the incident records, never by the model
    #   draft     by the model, from those facts only
    #   check     by code: numbers, internal words, cause claims, promises, finished work
    #   approval  by a named person, for every customer-facing word
    # Do not wait until everything is known: say what is known, say plainly
    # what is not, and say when the next update comes.
    now = verified + 2
    facts = {
        "status": "mitigated, monitoring", "severity": f"SEV{level}",
        "started": clock(0), "detected": clock(alert), "harm_stopped": clock(form_at),
        "previous_release_everywhere": clock(back_at + KIOSK_LAG), "verified": clock(verified),
        "what_users_saw": "the assistant confirmed a service booking for a slot that was already taken",
        "customers_affected": len(queue), "customers_contacted": 0, "channels_affected": len(TRAFFIC),
        "working_now": "booking in the chat works again; questions about parts still go to the phone",
        "cause": "not yet known",
        "customer_action": "we contact every affected customer; they can also call their shop",
        "next_update": clock(now + cadence), "next_update_in_minutes": cadence,
    }
    texts = load_json("03_status_drafts.json")
    script = Script([json.dumps(fill(texts["bad"], facts)), json.dumps(fill(texts["good"], facts))])
    messages = [{"role": "user", "content": "Incident facts:\n" + json.dumps(facts, indent=1)}]
    draft, problems = None, []
    for attempt in (1, 2):
        reply = chat(messages, system=DRAFT_SYSTEM, output_schema=DRAFT_SCHEMA, max_tokens=700,
                     effort="low", offline=script)
        usable = reply.stop_reason not in ("max_tokens", "refusal")
        draft = parse_draft(reply.text) if usable else None
        problems = review_draft(draft, facts) if draft else [
            f"no usable JSON draft (stop_reason {reply.stop_reason})"]
        show.value(f"draft {attempt} ({provider})", "passes every check" if not problems
                   else f"{len(problems)} problem(s)")
        for problem in problems:
            show.note(problem)
        if not problems:
            break
        # The findings go back to the model as plain text. One retry is enough:
        # after a second failure a template is faster than a third attempt.
        messages += [{"role": "assistant", "content": reply.text or "(no draft)"},
                     {"role": "user", "content": "A checker rejected the draft:\n- " + "\n- ".join(problems)
                      + "\nWrite both updates again and fix every point."}]
    from_template = bool(problems)
    if from_template:
        draft = fill(texts["template"], facts)
        show.note("No draft passed; the fixed template is used. The update still goes out on time.")
    show.say(f"INTERNAL: {draft['internal']}")
    show.say(f"PUBLIC: {draft['public']}")
    # THE GATE. A clean check makes a draft worth a person's two minutes. It
    # does not make it sendable: patterns catch known mistakes, and a false
    # sentence in new words passes them all. For the scripted draft and for the
    # template the approval is a recorded decision, so every offline run prints
    # the same. A live model's draft is text nobody has read yet: you play Mei,
    # and with nobody at the keyboard it is NOT sent. In your system this is a
    # button that a named person presses, and the press is logged.
    show.note("The checks cannot tell whether a sentence is true. A person reads the text against "
              "the facts before it goes out.")
    approved = not review_draft(draft, facts)
    if approved and provider != "offline" and not from_template:
        approved = show.confirm("You are Mei. Is every sentence above true, and may it go out?")
    show.value("approval", f"Mei (communications lead) at {clock(now)} -> "
               + ("sent to the status page and the three shops" if approved else "NOT sent; the draft waits for a person"))
    log.append((now, "Mei", "status update approved and sent (internal and public)" if approved
                else "status update drafted, NOT approved yet"))

    # ------------------------------------------------------------------ 8 --
    show.step("8. Hand-off: the note the next commander can act on")
    # Incidents outlast shifts. A spoken hand-off ("rolled back, all good")
    # drops exactly the items that are still dangerous. The note is built from
    # the incident state, and a check refuses a note with holes in it.
    required = ("severity", "status", "roles", "in_force", "open", "next_update_due", "do_not")
    note = {
        "incident": "phantom booking confirmations", "severity": f"SEV{level}", "status": facts["status"],
        "roles": {"incident commander": f"Asha until {clock(now + 3)}, then Jonas",
                  "operations lead": "Tomas", "communications lead": "Mei"},
        "in_force": ["r41 on every channel", "release pipeline locked for r42", "probes: one per minute and tenant"],
        "open": [f"{len(queue)} customers to call (owner: the shop managers; list in compensation_queue.jsonl)",
                 "cause unknown: prompt p18, tools v8, handler h3.3 and the new index are all suspects",
                 "parts questions go to the phone again until a fixed release ships"],
        "next_update_due": facts["next_update"],
        "do_not": ["re-release r42", "delete r42 logs or prompts: they are the evidence"],
    }
    spoken = {"status": "rolled back, all good"}
    show.value("spoken hand-off lacks", ", ".join(key for key in required if not spoken.get(key)))
    show.value("written note lacks", ", ".join(key for key in required if not note.get(key)) or "nothing")
    show.data(note, "The hand-off note")
    log.append((now + 3, "Asha", "hands command to Jonas with the written note"))

    # ------------------------------------------------------------------ 9 --
    show.step("9. Ours or theirs? When the provider is the cause")
    # Not every incident starts with a release of yours. Four recorded windows
    # (illustrative), one question: whose incident is it? The checks, in order:
    # did the API write the reply at all (one without a request id came from
    # something in between, which may still have passed the request on, so a
    # blind retry can repeat work), is it a rate limit (ours to manage), is it a
    # server error spread evenly over tenants with no change of ours (the
    # provider), or is it a 200 with a bad outcome on our newest bundle.
    recorded = load_json("03_provider_windows.json")
    windows, first_moves = recorded["windows"], recorded["first_moves"]
    rows = []
    for window in windows:
        top, verdict = whose_incident(window)
        changed = window["own_change_minutes_ago"]
        rows.append([window["name"], f"{window['attempts'] - window['by_status']['ok']}/{window['attempts']}",
                     top, f"{window['traffic_vs_baseline']}x",
                     "none" if changed is None else f"{changed} min ago", verdict])
    show.table(rows, headers=["window", "failed", "top failure", "traffic", "own change", "first verdict"])
    for verdict in ("the provider", "our load", "the path in between"):
        show.value(verdict, first_moves[verdict])
    # WINDOW B is the provider's. Rolling back would change a working system
    # and fix nothing. What helps: the status page, fewer retries of your own
    # (they multiply the load, lesson 10.1), the smaller feature, a word to
    # users, and evidence collected while the window is open. The documentation
    # asks for the request id when you contact support; the other fields of
    # this packet are ordinary good practice for a vendor ticket.
    window_b = windows[1]
    show.data({
        "what": "elevated 529 overloaded_error and 500 api_error on the Messages API",
        "window_utc": "2026-12-08T10:31Z to 10:41Z",
        # API errors only: the 2 bad outcomes with HTTP 200 are our own business.
        "share_of_attempts_failed": pct((window_b["by_status"]["500"] + window_b["by_status"]["529"])
                                        / window_b["attempts"]),
        "request_ids": [sample["request_id"] for sample in window_b["samples"]],
        "model": bundles["r41"]["model"], "streaming": True,
        "organization_id": window_b["response_headers"]["anthropic-organization-id"],
        "workspace_id": window_b["response_headers"]["anthropic-workspace-id"],
        "our_changes_in_window": "none", "client": "official Python SDK, max_retries 2",
        "user_impact": "service desk assistant degraded to the smaller feature for 10 minutes",
    }, "RECORDED EXAMPLE (illustrative, not a measurement): the packet for support")

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same moves in Claude's own products")
    show.note("Shapes only. Nothing in this step is sent. Field names are from the pages listed "
              "under SOURCES at the top of the file.")
    # OURS OR THEIRS, in the API's own words. 429 rate_limit_error is yours, with
    # three usual causes. On the Messages API error.details.error_code tells
    # them apart: no code = a rate limit; "ramp_limit_exceeded" = traffic grew
    # too fast, even under your limits; "enforced_spend_limit_reached" = your
    # tier's monthly spend cap (no retry-after header, retries keep failing).
    # A spend limit you set YOURSELF is a 400 invalid_request_error. 500
    # api_error is a failure inside the API. 529 overloaded_error "can occur
    # when the API experiences high traffic across all users". Every response
    # has a request-id header (an error body repeats it as request_id), plus
    # anthropic-organization-id and anthropic-workspace-id. The official SDKs
    # retry twice by default and follow x-should-retry and retry-after: count
    # that layer before you add your own. Service health: status.claude.com.
    # With STREAMING an error can also arrive as an event AFTER the 200. The SDK
    # does not retry that one, and its HTTP status is 200 or missing: count
    # failures by error type (overloaded_error, api_error), not only by status.
    show.table([
        ["pin the model id", "`model`: a full id is one fixed snapshot, and the reply's `model` names"],
        ["", "who answered. The serving side around the model can still change."],
        ["roll back a bundle", "your pipeline (lesson 2.7). Managed Agents: agents are versioned; a"],
        ["", "session takes agent {type: agent, id, version}; a bare id means latest"],
        ["switch off a tool", "handler returns an error result the model can act on (lesson 4.2): no"],
        ["", "request changes, so it works in running conversations too. Or leave the"],
        ["", "tool out of `tools` in NEW ones; tool_choice {type: none} = no tools now."],
        ["", "MCP connector: mcp_toolset configs {<tool>: {enabled: false}}"],
        ["", "Agent SDK: disallowed_tools; a bare name removes the tool from context"],
        ["smaller feature", "your own router (lesson 10.1). Claude Code: --fallback-model or the"],
        ["", "fallbackModel setting, used when the primary is overloaded or unavailable"],
        ["limit a tenant", "one workspace per tenant: its own requests, input-token and output-"],
        ["", "token limits per minute (Console or Rate Limits API). Else your gateway"],
        ["kill switch, agent", "your own flag that stops NEW sessions (and pause scheduled deployments)."],
        ["", "Then each running one. Managed Agents: user.interrupt, archive when idle."],
        ["", "Agent SDK: ClaudeSDKClient.interrupt() per live client (streaming mode)."],
        ["", "Archiving the AGENT blocks new sessions too, but cannot be undone."],
    ], headers=["mitigation", "where it lives"])
    # Four details from the documentation that matter under pressure:
    # * On models with preserved thinking (claude-sonnet-5-5 is one), changing
    #   `system` or `tools` in a RUNNING conversation makes its earlier thinking
    #   invalid, and the next request can return a 400. So a swapped bundle or
    #   a dropped tool is for new conversations. In a running one leave both as
    #   they were, and append a system message: new instructions as text, or a
    #   `tool_removal` block (beta header) for a tool. This is not your problem
    #   where Managed Agents manages the history, or where the Agent SDK does
    #   and the system prompt you give it stays the same.
    # * Changing tool definitions invalidates the whole prompt cache, and a
    #   cache belongs to one model. A tool removed from `tools` or a switch to
    #   another model usually starts cold. So does a rollback once the old
    #   bundle's entries have expired (5 minutes after the last use by default,
    #   1 hour if you asked for that). Expect a short rise in cost and latency,
    #   and do not read it as a second incident. A changed tool_choice keeps the
    #   cached tools and system prompt.
    # * The Messages API `fallbacks` parameter (beta) retries a REFUSED request
    #   on another model. A rate limit, an overload or a server error comes
    #   back to you as it is, so fail-over for capacity is your own code.
    # * user.interrupt stops a model response at once but can take longer
    #   while tool calls run, and it ends no open workflow run. Rehearse it.
    show.data({
        "MCP connector, one tool of a server off": {
            "type": "mcp_toolset", "mcp_server_name": "workshop-calendar",
            "configs": {"book_service_slot": {"enabled": False}}},
        "Managed Agents, stop a running session": {
            "POST": "/v1/sessions/<session id>/events", "anthropic-beta": "managed-agents-2026-04-01",
            "body": {"events": [{"type": "user.interrupt"}]}},
        "Managed Agents, new sessions on the last good version": {
            "agent": {"type": "agent", "id": "<agent id>", "version": 7}, "environment_id": "<environment id>"},
    }, "Three of these as request shapes")

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure in your own system")
    # An incident produces its own numbers. Compute them from records, not from
    # memory: they show where the next hour of engineering is best spent.
    total_harm = count(records, 0, verified, HARM)
    before_page = count(records, 0, alert, HARM)
    page_to_stop = count(records, alert, form_at, HARM)
    show.table([
        ["time to detect (release -> page)", f"{alert} min", f"{before_page} customers harmed"],
        ["time to declare (page -> severity set)", "2 min", ""],
        ["time to stop the harm (page -> first effect)", f"{form_at - alert} min",
         f"{page_to_stop} customers harmed"],
        ["time to verify (page -> verified on live traffic)", f"{verified - alert} min",
         f"{total_harm - before_page - page_to_stop} more once bookings went to the form"],
        ["doing nothing for the same time", "", f"{count(unmitigated, 0, verified, HARM)} customers harmed"],
        ["compensation queue", f"{len(queue)} customers", f"{facts['customers_contacted']} called so far"],
    ], headers=["measure", "value", "harm in that stretch"])
    show.say(f"""
        {before_page} of the {total_harm} harmed customers were harmed BEFORE anyone was paged.
        The response took {form_at - alert} minutes to stop the harm; the detection took
        {alert}. The next improvement is a faster monitor and a gate case for a taken slot
        (lesson 12.5). The cause of r42's behaviour is the subject of lesson 12.4.
    """)
    # The log the commander kept is the first input of the postmortem.
    show.table([[clock(minute), who, what] for minute, who, what in sorted(log, key=lambda entry: entry[0])],
               headers=["time", "who", "the incident log"])

    show.takeaways([
        "Set the severity from what users suffer and how many of them. A wrong answer delivered "
        "with HTTP 200 never moves the error rate.",
        "In the first fifteen minutes one person commands, and the team stops the harm before "
        "it looks for the cause. Cut the symptom by tenant, release and request kind to pick the move.",
        "Choose a mitigation by time to effect, harm stopped, good traffic lost and how it is "
        "undone. A fast blunt control can buy the minutes a precise one needs.",
        "Roll back the whole bundle to a set that has run before, and list at once what the "
        "rollback cannot undo: sent messages and executed actions need their own compensation.",
        "A mitigation counts when it is verified: per tenant, with probes while the feature is "
        "dark, then on live traffic with an interval. Until then the status is 'mitigating'.",
        "Let a model draft updates from facts that code assembled; check numbers, cause claims "
        "and promises in code; a named person reads it and approves. With provider errors, collect request ids.",
    ])

    # TRY THIS
    # --------
    # 1. Set HARM_WEIGHT to 200, above the break-even that step 4 prints, and
    #    run with --offline. Which row has the lowest weighted cost now?
    # 2. In ALERT, set "runs_in_a_row" to 1. The page comes earlier: how many
    #    customers does step 11 now count as harmed before the page?
    # 3. Set KIOSK_LAG to 12. Watch the probe table in step 6 grow and the
    #    "verified" time move. Which tenant holds the incident open? Step 5
    #    still quotes the 6 minutes of the drill: a drill record grows old.
    # 4. In data/03_status_drafts.json, in the "good" public text, change "we do
    #    not yet know the cause" to "due to a release problem". Run --offline:
    #    both drafts now fail. Which text goes out, and who still approves it?


if __name__ == "__main__":
    run_lesson(main)
