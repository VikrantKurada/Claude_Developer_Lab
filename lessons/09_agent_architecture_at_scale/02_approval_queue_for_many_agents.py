"""
Lesson 9.2: An approval queue for many agents - who asks, who answers, what happens when nobody does

WHAT YOU WILL LEARN
-------------------
* Why "ask a person before every action" stops working when many agents run
  at once, shown in numbers: waiting time, held sessions, missed mistakes.
* How to sort actions into four lanes with two questions: can it be undone,
  and how bad is the worst case? Only one of the lanes needs a person.
* How to build the queue for that lane: batches, a deadline on every request,
  a default when the deadline passes, and a second approver to escalate to.
* How to measure approval fatigue, and three ways to keep people off the
  critical path: envelopes, approving a plan, review after the fact.
* What a request must show before a person can decide it, what the audit
  record holds, and where all of this lives in Claude Code, the Agent SDK
  and Managed Agents.

WHY IT MATTERS
--------------
Lesson 4.3 put one gate in front of one tool call. In production many agents
and sessions ask at the same time, and one or two people answer between
other jobs. If every action asks, the people become the slowest part of the
system and, after an hour of clicking yes, its least reliable part too. If
nothing asks, the first wrong refund goes out with nobody deciding. And every
design must answer the question teams forget: the approver is at lunch, the
agent is holding a customer, what happens now?

HOW TO RUN
----------
    python run.py 9.2                    step 7 asks your local model to write one approval request
    python run.py 9.2 --offline          everything scripted, the same output every run
    python run.py 9.2 --provider claude  step 7 makes one small Claude call

WORDS USED
----------
approval queue    the list of agent actions that wait for a person's yes or no.
lane              what the policy does with an action: allow, allow and review
                  after, ask a person, or deny.
envelope          a pre-approved limit: inside it the agent acts alone, outside
                  it the action goes to a person.
deadline          how long a request may wait before the default applies.
default           what happens when nobody answers in time: deny, or a named
                  safe alternative. "Fail open" means the default is allow.
escalation        showing a waiting request to a second approver.
approval fatigue  approving without reading, after too many requests that were fine.
canary            a planted request that must be denied, used to test the approvers.
"""

import hashlib
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, run_lesson, show  # noqa: E402

# SOURCES (the product facts in step 9 and in the comments come from these pages)
#   https://code.claude.com/docs/en/permissions
#   https://code.claude.com/docs/en/permission-modes
#   https://code.claude.com/docs/en/auto-mode-config
#   https://code.claude.com/docs/en/hooks
#   https://code.claude.com/docs/en/channels-reference
#   https://code.claude.com/docs/en/agent-sdk/permissions
#   https://code.claude.com/docs/en/agent-sdk/user-input
#   https://platform.claude.com/docs/en/managed-agents/permission-policies
#   https://platform.claude.com/docs/en/managed-agents/events-and-streaming
#   https://platform.claude.com/docs/en/managed-agents/session-threads
#   https://platform.claude.com/docs/en/managed-agents/secure-deployment
#   https://platform.claude.com/docs/en/managed-agents/webhooks
#   https://www.anthropic.com/engineering/claude-code-auto-mode

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_9_2"       # files this lesson writes at run time


# THE MATERIAL. One working day at Spoke & Sprocket, written for this lesson (simulated,
# not measured): every action that eight agents wanted to take and that changes
# something. Each line also carries the ground truth a real system never has: `bad` says
# whether the action should have been stopped.
CATALOGUE = json.loads((DATA / "02_action_catalogue.json").read_text(encoding="utf-8"))
ACTIONS, ROLE_OF = CATALOGUE["actions"], CATALOGUE["agents"]
REQUESTS = [json.loads(line) for line in
            (DATA / "02_day_of_requests.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
PLAN = json.loads((DATA / "02_restock_plan.json").read_text(encoding="utf-8"))
SCRIPTED = json.loads((DATA / "02_scripted_cards.json").read_text(encoding="utf-8"))

DAY_MIN = 480                 # 09:00 to 17:00 as a minute counter; nothing in this file sleeps

# THE PEOPLE. Nobody approves full time. The duty manager also runs the workshop: every
# 15 minutes they give the queue up to two minutes, and from 12:30 to 13:15 they are at
# lunch. The owner only sees ESCALATED requests.
APPROVERS = {
    "duty manager": {"every": 15, "offset": 5, "away": [(210, 255)], "budget_s": 120, "sees": "all"},
    "owner":        {"every": 10, "offset": 3, "away": [(60, 120), (225, 250)], "budget_s": 90, "sees": "escalated"},
}

# HOW THE SIMULATED PERSON BEHAVES. Assumptions of the simulator, not facts about
# people; replace them with what you measure. TIME PRESSURE: when the requests shown
# need more seconds than the visit has, each gets the same reduced share of its time.
# HABITUATION: each approval in a row lowers attention by HABIT (down to MIN_ATTENTION);
# finding something wrong resets it. CARE NEEDED: a wrong request is caught only if it
# gets at least this share of the seconds a careful check needs.
HABIT, MIN_ATTENTION, CARE_NEEDED = 0.01, 0.3, 0.6

# POLICY NUMBERS: decisions of the business, written as code so that they hold.
ASK_ABOVE_GBP = 25            # worst cases below this are not worth a person's time
REVIEW_SAMPLE = 0.5           # share of "review after" actions a person looks at later
PAGE_BELOW_MIN = 20           # a deadline this short means a customer is waiting: page the approver
ENVELOPES = {"issue_refund": {"per_request_gbp": 40.0, "per_agent_day_gbp": 150.0}, "apply_discount": {"max_percent": 15}}
RULE_RATIO = {"seasonal-plus-3": 1.03}     # what a named price rule is allowed to do

# MONEY VALUES for the break-even rule in step 6 (assumptions; use your own).
APPROVER_GBP_PER_HOUR = 30.0  # what the approver's attention costs
WAIT_GBP_PER_MIN = 0.10       # what a held session with a waiting customer costs
CATCH_RATE = 0.9              # share of wrong requests a careful, unhurried check stops


def clock(minute):
    """Simulated minutes since 09:00 -> '12:42'."""
    return f"{9 + int(minute) // 60:02d}:{int(minute) % 60:02d}"


def money(value):
    return f"{value:,.2f} GBP"


# ---- The policy: which lane does an action go to? ----

def lane_ask_everything(row, state):
    """The naive design: a request for any action that changes something waits for a person."""
    return "ask", "every action asks"


def lane_by_risk(row, state):
    """Two questions about the KIND of action, answered from the catalogue: can it be
    undone at no cost, and how bad is the worst case (and how many people does it
    reach)? A role check comes first: an action outside the agent's job is denied, not
    asked. Asking would only train the approver to click yes on something that should
    never be offered. (Lesson 8.3 removes such a tool from the agent altogether.)"""
    action = ACTIONS[row["action"]]
    if ROLE_OF[row["agent"]] not in action["roles"]:
        return "deny", "not a job for this agent's role"
    big = action["worst_case_gbp"] >= ASK_ABOVE_GBP
    if action["undo"] != "free":
        # "window" (free to cancel for an hour) counts as one-way here: an undo window
        # only helps if somebody is sure to look inside it.
        return ("ask", "cannot be undone, large worst case") if big else ("allow", "one-way but harmless")
    if action["reach"] == "many":
        return "ask", "reaches many customers at once"
    return ("review_after", "undoable, worth a second look") if big else ("allow", "undoable and small")


def lane_with_envelopes(row, state):
    """lane_by_risk, then three ways to take work off the person's desk. VALIDATION:
    what code can check for certain is never a person's job, so a refund larger than
    the payment is refused outright (lesson 4.3). ENVELOPE: a limit per request AND a
    running total per agent and day, so that many small actions cannot add up to a
    large one. PLAN: an order that matches a line of an approved plan needs no second
    approval; anything that differs from its line does."""
    lane, rule = lane_by_risk(row, state)
    args, facts = row["args"], row["facts"]
    if row["action"] == "approve_plan":
        return "ask", "a plan is approved once, by a person"
    if row["action"] == "apply_discount" and args["percent"] > ENVELOPES["apply_discount"]["max_percent"]:
        return "ask", "discount above the 15% envelope"
    if row["action"] == "issue_refund":
        limit = ENVELOPES["issue_refund"]
        if args["amount_gbp"] > facts["paid_gbp"]:
            return "deny", "validation: refund larger than the amount paid"
        if facts["already_refunded"]:
            return "deny", "validation: order already refunded"
        if args["amount_gbp"] > limit["per_request_gbp"]:
            return "ask", "refund above the 40.00 envelope"
        spent = state["refunded"].get(row["agent"], 0.0)
        if spent + args["amount_gbp"] > limit["per_agent_day_gbp"]:
            return "ask", "agent's daily refund envelope is used up"
        state["refunded"][row["agent"]] = spent + args["amount_gbp"]
        return "allow", "inside the refund envelope"
    if row["action"] == "place_supplier_order":
        line = {entry["line"]: entry for entry in PLAN["lines"]}.get(args.get("plan_line"))
        if (state["plan_ok"] and line and args["supplier"] == line["supplier"]
                and args["amount_gbp"] <= line["amount_gbp"] * (1 + PLAN["tolerance"])):
            return "allow", f"inside approved plan {PLAN['id']}"
        return "ask", "not covered by an approved plan"
    return lane, rule


# ---- The queue: one working day, minute by minute ----

def decision_units(waiting, batching):
    """Group waiting requests into the units a person decides. Without batching every
    request is its own unit. With it, requests of the same action from the same agent
    that share a template or a rule become ONE unit: the person reads the template once
    and scans the list (2 seconds a line). A request that does not fit the pattern (a
    price that did not move by the rule's ratio) is never batched: it is shown alone."""
    units = {}
    for row in waiting:
        key, field = row["id"], ACTIONS[row["action"]]["batch_by"]
        fits = True
        if row["action"] == "change_price":
            ratio = RULE_RATIO.get(row["args"].get("rule"), 0)
            fits = abs(row["args"]["new_gbp"] / row["args"]["old_gbp"] - ratio) <= 0.005
        if batching and field and row["args"].get(field) and fits:
            key = (row["action"], row["agent"], row["args"][field])
        units.setdefault(key, []).append(row)
    return list(units.values())


def simulate(requests, lane_of, *, timeout="wait", escalate=False, tidy=False, plan=None):
    """Play the day and return one row per request with what happened to it. `timeout`
    is "wait", "allow" (fail open) or "default" (deny, or the safe alternative named in
    the catalogue). `escalate` shows a request to the owner at half its deadline. `tidy`
    switches on the queue rules of step 5: batches, most urgent first, no more per
    visit than fits the visit, and a page for urgent requests."""
    stream = list(requests)
    if plan:        # the parts agent asks, once, for its restock plan to be approved
        stream.append({"id": plan["id"], "minute": plan["minute"], "agent": plan["agent"],
                       "session": plan["agent"] + "/plan", "action": "approve_plan",
                       "args": {"lines": len(plan["lines"]), "total_gbp": plan["total_gbp"]},
                       "facts": {}, "bad": False, "why_bad": None, "harm_gbp": 0})
    rows = [dict(r, lane=None, rule="", decided_by=None, decision=None, decided=None, spent_s=0.0,
                 needed_s=0.0, unit=None, escalated=False, reviewed=False, undone=False)
            for r in sorted(stream, key=lambda r: r["minute"])]
    state = {"refunded": {}, "plan_ok": False}
    streak, unit_number = dict.fromkeys(APPROVERS, 0), 0
    # The loop runs four hours past 17:00 (the longest deadline in the catalogue), so
    # that every request asked during the day gets an answer or reaches its deadline.
    for minute in range(DAY_MIN + 241):
        # 1. Arrivals. A request is classified at once; only the "ask" lane waits.
        for row in rows:
            if row["lane"] is None and row["minute"] <= minute:
                row["lane"], row["rule"] = lane_of(row, state)
                if row["lane"] != "ask":
                    row.update(decided_by="policy", decided=row["minute"],
                               decision="deny" if row["lane"] == "deny" else "allow")
        # 2. Deadlines. The clock, not a person, closes a request that waited too long.
        for row in rows:
            if row["lane"] != "ask" or row["decided"] is not None:
                continue
            action, age = ACTIONS[row["action"]], minute - row["minute"]
            if timeout != "wait" and age >= action["deadline_min"]:
                closed = "allow" if timeout == "allow" else ("deny" if action["on_timeout"] == "deny" else "alternative")
                row.update(decided_by="timeout", decision=closed, decided=minute)
            elif escalate and age >= action["deadline_min"] / 2:
                row["escalated"] = True
        # 3. People. Whoever looks at the queue this minute decides what they are shown.
        for name, person in APPROVERS.items():
            mine = [row for row in rows if row["lane"] == "ask" and row["decided"] is None
                    and (person["sees"] == "all" or row["escalated"])]
            paged = tidy and any(ACTIONS[row["action"]]["deadline_min"] <= PAGE_BELOW_MIN for row in mine)
            if (not mine or any(a <= minute < b for a, b in person["away"])
                    or (minute % person["every"] != person["offset"] and not paged)):
                continue
            units = decision_units(mine, tidy)
            if tidy:    # earliest deadline first
                units.sort(key=lambda unit: min(r["minute"] + ACTIONS[r["action"]]["deadline_min"] for r in unit))
            need = [ACTIONS[unit[0]["action"]]["review_s"] + 2 * (len(unit) - 1) for unit in units]
            if tidy:    # show no more than fits this visit; the rest stays queued
                fits = 1
                while fits < len(units) and sum(need[:fits + 1]) <= person["budget_s"]:
                    fits += 1
                units, need = units[:fits], need[:fits]
            pressure = min(1.0, person["budget_s"] / sum(need))
            for unit, seconds in zip(units, need):
                unit_number += 1
                share = min(pressure, max(MIN_ATTENTION, 1 - HABIT * streak[name]))
                stopped = False
                for row in unit:
                    stop = row["bad"] and share >= CARE_NEEDED
                    row.update(decided_by=name, decision="deny" if stop else "allow", decided=minute,
                               spent_s=seconds * share / len(unit), needed_s=seconds / len(unit), unit=unit_number)
                    stopped = stopped or stop
                    if row["action"] == "approve_plan" and not stop:
                        state["plan_ok"] = True
                streak[name] = 0 if stopped else streak[name] + 1
    # 4. Review after the fact: a person looks at a SAMPLE of the undoable actions that
    #    already ran and undoes the wrong ones found. The sample is drawn per request id
    #    from a fixed seed, so it is the same on every run and in every design.
    for row in rows:
        if row["lane"] == "review_after" and random.Random("9.2/" + row["id"]).random() < REVIEW_SAMPLE:
            row["reviewed"], row["undone"] = True, row["bad"]
    return rows


def measure(rows):
    """The numbers of one simulated day."""
    asked = [row for row in rows if row["lane"] == "ask"]
    human = [row for row in asked if row["decided_by"] in APPROVERS]
    waits = sorted(row["decided"] - row["minute"] for row in asked) or [0.0]
    # "Urgent" = a customer is waiting in the session (deadline of 20 minutes or less).
    urgent = sorted(row["decided"] - row["minute"] for row in asked
                    if ACTIONS[row["action"]]["deadline_min"] <= PAGE_BELOW_MIN) or [0.0]
    units = {}
    for row in human:
        units.setdefault(row["unit"], []).append(row)
    seconds = [sum(row["spent_s"] for row in unit) for unit in units.values()] or [0.0]
    approved = sum(1 for unit in units.values() if all(row["decision"] == "allow" for row in unit))
    ran_bad = [row for row in rows if row["bad"] and row["decision"] == "allow" and not row["undone"]]
    review_s = sum(ACTIONS[row["action"]]["review_s"] for row in rows if row["reviewed"])
    return {
        "asked": len(asked), "decisions": len(units), "wait_hours": sum(waits) / 60,
        "urgent_median": statistics.median(urgent), "urgent_p95": urgent[math.ceil(0.95 * len(urgent)) - 1],
        "human_min": (sum(seconds) + review_s) / 60, "seconds_median": statistics.median(seconds),
        "approval": approved / len(units) if units else None,
        "bad_seen": sum(1 for row in human if row["bad"]),
        "bad_stopped": sum(1 for row in human if row["bad"] and row["decision"] == "deny"),
        "ran_bad": ran_bad, "harm": sum(row["harm_gbp"] for row in ran_bad),
        "timeouts": sum(1 for row in rows if row["decided_by"] == "timeout"),
        "by_owner": sum(1 for row in rows if row["decided_by"] == "owner"),
    }


def summary_row(name, m):
    return [name, m["asked"], m["decisions"], f"{m['urgent_median']:.0f} / {m['urgent_p95']:.0f} min",
            f"{m['wait_hours']:.0f} h", f"{m['human_min']:.0f} min", f"{m['seconds_median']:.0f} s",
            "n/a" if m["approval"] is None else f"{100 * m['approval']:.0f}%", f"{len(m['ran_bad'])} ({m['harm']:.0f} GBP)"]


SUMMARY_HEADERS = ["design", "asked", "decisions", "urgent wait (median / p95)", "all waiting",
                   "human time", "per decision", "approved", "wrong actions run"]


# ---- Step 7: a request a person can decide ----

CARD_SCHEMA = {"type": "object", "required": ["summary", "why", "check_first"], "additionalProperties": False,
               "properties": {key: {"type": "string"} for key in ("summary", "why", "check_first")}}
CARD_SYSTEM = (
    "You write approval requests for the duty manager of Spoke & Sprocket, a bicycle workshop. "
    "You get one tool call that an agent wants to make, the customer's message, and facts the "
    "system looked up. Reply with JSON only: summary (one sentence saying what happens if this "
    "is approved, with the exact amount), why (the customer's reason, one sentence), check_first "
    "(the one thing to check before saying yes, or 'nothing unusual' if the facts agree)."
)
CHECKLIST = [("plain words for what will happen", "what"), ("the exact arguments", "exact_arguments"),
             ("the reason", "why"), ("facts from the system of record", "facts_looked_up"),
             ("how to undo it, or that you cannot", "undo"), ("what happens on no or no answer", "if_no_or_no_answer"),
             ("a deadline", "answer_by"), ("which agent and session asks", "asked_by")]


def parse_card(text):
    """The three strings the model was asked for, or None. Never an exception:
    a local model may add prose around the JSON or answer in another shape."""
    try:
        data = json.loads(text[text.find("{"): text.rfind("}") + 1])
    except ValueError:
        return None
    keys = CARD_SCHEMA["required"]
    if not isinstance(data, dict) or not all(isinstance(data.get(key), str) and data[key].strip() for key in keys):
        return None
    return {key: data[key].strip() for key in keys}


def build_card(row, written):
    """What the approver sees. The MODEL writes three sentences. Everything a
    decision rests on is attached by the HARNESS from the tool call and the
    system of record, so a wrong or flattering summary cannot hide it."""
    action = ACTIONS[row["action"]]
    return {
        "what": written.get("summary", ""), "why": written.get("why", ""),
        "check_first": written.get("check_first", ""),
        "exact_arguments": row["args"], "facts_looked_up": row["facts"],
        "undo": action["undo_how"], "if_no_or_no_answer": action["on_timeout"],
        "answer_by": clock(row["minute"] + action["deadline_min"]),
        "asked_by": f"{row['agent']}, session {row['session']}", "why_it_was_asked": row["rule"],
    }


def decidable(card):
    """(points out of 8, missing items, warning). A check in code, run on every
    card before it is shown: could a person decide this from what is on it?"""
    missing = [label for label, key in CHECKLIST if not card.get(key)]
    warning = ""
    amount = card.get("exact_arguments", {}).get("amount_gbp")
    said = [float(number) for number in re.findall(r"\d+(?:\.\d+)?", card.get("what", ""))]
    if amount is not None and card.get("what") and amount not in said:
        warning = (f"the summary does not state the amount in the arguments ({amount:.2f}); "
                   "show the arguments first and mark the summary as unreliable")
    return len(CHECKLIST) - len(missing), missing, warning


def explain_request(asked):
    """Step 7. A model writes the readable part of a request; the harness adds the facts."""
    # The example is the refund of 180.00 on an order that cost 18.00, taken from the
    # rows of design C, where it is asked. The naive queue of step 2 showed it to a
    # person, who approved; design D refuses it by validation and never asks.
    row = next(r for r in asked if r["args"].get("order") == SCRIPTED["order"])
    show.note(f"The example is {row['id']} as designs B and C put it in front of a person. Design D "
              "never asks it: validation refuses it (step 6), on the fact that is printed "
              "below as 'computed by the harness'.")
    # THE NAIVE REQUEST is what a tool gate shows by default: a tool name and a JSON
    # blob. Everything the approver should compare it with lives in some other system,
    # so under time pressure they compare it with nothing.
    print(f"  Allow {row['action']}? {json.dumps(row['args'])}   [yes] [no]")
    points, missing, _ = decidable({"what": "", "exact_arguments": row["args"], "asked_by": row["agent"]})
    show.value("naive request", f"{points} of {len(CHECKLIST)} on the checklist. Missing:")
    for label in missing:
        print(f"      - {label}")
    # THE MODEL IN THE LOOP. Turning a tool call and a chat message into one clear
    # sentence is language work, so a model does it. It gets the facts the harness
    # looked up, and it is asked what to check first.
    request = {"tool_call": {"name": row["action"], "input": row["args"]},
               "customer_message": SCRIPTED["customer_message"], "facts_looked_up": row["facts"]}
    reply = chat([{"role": "user", "content": json.dumps(request, indent=2)}], system=CARD_SYSTEM,
                 output_schema=CARD_SCHEMA, max_tokens=400, effort="low", offline=json.dumps(SCRIPTED["card"]))
    written = parse_card(reply.text) if reply.stop_reason not in ("max_tokens", "refusal") else None
    if written is None:
        show.note(f"The reply from {reply.provider} was not the JSON asked for (stop_reason "
                  f"{reply.stop_reason}), so the recorded example is shown. A real queue would send "
                  "the card with the facts and an empty summary; it would never drop the request.")
        written = SCRIPTED["card"]
    else:
        author = ("are the recorded example (offline back end)" if reply.provider == "offline"
                  else f"were written by {reply.provider} ({reply.model})")
        show.note(f"The first three fields {author}; everything below them was attached by the harness.")
    card = build_card(row, written)
    show.data(card, "The approval request as the duty manager sees it")
    points, missing, warning = decidable(card)
    show.value("this request", f"{points} of {len(CHECKLIST)} on the checklist"
               + (f"; missing: {', '.join(missing)}" if missing else ""))
    if warning:
        show.note("Check on the model's text: " + warning + ".")
    # A hint the harness computes itself needs no model and is right every time, which
    # is why design D made this one a validation rule.
    if row["args"]["amount_gbp"] > row["facts"]["paid_gbp"]:
        show.value("computed by the harness", f"amount asked {row['args']['amount_gbp']:.2f} is more than "
                   f"amount paid {row['facts']['paid_gbp']:.2f}")
    # WHY THE ARGUMENTS ARE ATTACHED BY CODE. The agent that wants the action must not
    # be the only witness for it. Below, a recorded summary (replayed from a script on
    # every back end) understates the amount. The check compares the numbers in the
    # sentence with the arguments and says so.
    replay = chat([{"role": "user", "content": json.dumps(request)}], system=CARD_SYSTEM,
                  provider="offline", offline=json.dumps(SCRIPTED["understated_card"]))
    wrong_card = build_card(row, parse_card(replay.text) or {})
    show.value("a summary that understates", wrong_card["what"])
    show.note("Check on that text: " + (decidable(wrong_card)[2] or "no disagreement found") + ".")


def write_audit(final):
    """Step 8. One JSON line per decision, written to .lab_output, then queried."""
    # A decision that left no record cannot be defended, repeated or improved. The line
    # is written for EVERY decision, not only a person's: most actions in design D were
    # decided by a rule, and "which rule, in which version" is what you will be asked
    # after an incident. It holds who or what decided, on what (with a hash of the exact
    # arguments), when, how fast, and what came afterwards. Lesson 11.2 covers what such
    # a record may contain (no card numbers, no message bodies); lesson 15.6 makes the
    # file tamper-evident and ties "human:<name>" to a verified identity.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = []
    for row in final:
        who = row["decided_by"]
        records.append({
            "request_id": row["id"], "agent": row["agent"], "session": row["session"], "action": row["action"],
            "args_sha256": hashlib.sha256(json.dumps(row["args"], sort_keys=True).encode("utf-8")).hexdigest()[:16],
            "lane": row["lane"], "rule": row["rule"], "policy_version": "9.2-D",
            "decided_by": f"human:{who.replace(' ', '-')}" if who in APPROVERS else who,
            "decision": row["decision"], "asked_at": row["minute"], "decided_at": row["decided"],
            "seconds_spent": round(row["spent_s"], 1), "unit": row["unit"], "escalated": row["escalated"],
            "reviewed": row["reviewed"], "undone": row["undone"],
        })
    with open(OUTPUT / "approvals.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(record) + "\n" for record in records)
    show.value("written", f"{len(records)} lines -> {(OUTPUT / 'approvals.jsonl').relative_to(ROOT).as_posix()}")
    # Two questions an auditor asks, answered from the file alone.
    slipped = next((r for r in final if r["bad"] and r["decision"] == "allow" and r["lane"] == "allow"), None)
    if slipped:
        record = next(r for r in records if r["request_id"] == slipped["id"])
        show.data({key: record[key] for key in ("request_id", "agent", "session", "action", "args_sha256",
                                                 "rule", "policy_version", "decided_by", "decision")},
                  f"'Who approved {slipped['id']}?' Nobody: a rule did, and the record says which")
    for r in (r for r in records if r["decided_by"] == "timeout"):
        show.value("closed by the clock", f"{r['request_id']} {r['action']} asked {clock(r['asked_at'])}, "
                   f"{r['decision']} at {clock(r['decided_at'])}, escalated: {r['escalated']}")
    return records


def product_shapes():
    """Step 9. Where each part of the queue lives in Claude Code, the Agent SDK and Managed Agents."""
    show.note("Shapes only, from the documentation pages listed in SOURCES. Nothing here is sent to any service.")
    show.table([
        ["lanes", "permission rules: deny, ask, allow", "the same rules + permission mode", "permission_policy per tool"],
        ["who answers", "the prompt; a channel can relay it", "your can_use_tool callback", "your client, on the event stream"],
        ["nobody answers", "dontAsk mode: deny", "callback waits; your timer denies", "call waits; your client denies"],
        ["fewer prompts", "auto mode (a classifier)", "permission_mode='auto'", "the 'auto' policy"],
        ["approve a plan", "plan mode", "permission_mode='plan'", "(build it: a tool of your own)"],
    ], ["queue idea", "Claude Code", "Agent SDK", "Managed Agents"])
    # (a) CLAUDE CODE. Rules live in settings files under `permissions` and are judged
    # in a fixed order: deny, then ask, then allow. The first match wins, and a narrow
    # allow cannot carve a hole in a broad deny or ask (lesson 6.3). That order is the
    # lane table of step 4. A tool of an MCP server is named mcp__<server>__<tool>.
    # Two of the permission modes answer this lesson's questions:
    #   dontAsk  every call that would prompt is denied: the "deny when nobody can
    #            answer" default for unattended runs. A `claude -p` run with no
    #            permission prompt tool and no SDK callback denies such a call too,
    #            unless something approves it, for example a PermissionRequest hook.
    #   auto     a second model, the classifier, reviews actions in place of the
    #            person. Rules are judged first; reads and file edits in the working
    #            directory run; the rest goes to the classifier. After 3 blocks in a
    #            row or 20 in a session, auto mode pauses and prompting resumes.
    # An ask rule is judged before the classifier: `permissions.ask` keeps a human
    # checkpoint inside auto mode. `autoMode.environment` tells the classifier what
    # counts as your own infrastructure; it is read from user and managed settings, not
    # from a project's .claude/settings.json, and should keep the entry "$defaults".
    # The documentation says auto mode reduces prompts and does not guarantee safety:
    # Anthropic's engineering article reports that the full classifier blocked 0.4% of
    # harmless actions in real traffic and let through 17% of a small set (n = 52) of
    # real overeager actions. Keep ask rules where a person must decide.
    show.data({
        "permissions": {
            "defaultMode": "auto",
            "deny": ["mcp__workshop__delete_customer_record"],
            "ask": ["mcp__workshop__issue_refund", "mcp__workshop__send_custom_email", "Bash(git push *)"],
            "allow": ["mcp__workshop__book_slot", "mcp__workshop__send_reminder"],
        },
        "autoMode": {"environment": ["$defaults", "Source control: git.spoke-sprocket.example and all repos under it"]},
    }, "(a) Claude Code, user or managed settings: three lanes as rules, the classifier for the rest")
    # Hooks serve the queue too (lessons 6.5 and 8.4). PermissionRequest fires when
    # Claude Code is about to ask: copy the request to your own queue, or answer it with
    # a decision whose `behavior` is "allow" or "deny". A channel can relay a prompt to
    # another device; both stay live and the first answer wins: a second approver.

    # (b) THE AGENT SDK. One tool call is checked in this order: hooks, deny rules, ask
    # rules, the permission mode, allow rules, and only then your callback. A call that
    # a rule or the mode already approved never reaches the callback, so a check that
    # must see EVERY call belongs in a PreToolUse hook. The documentation states that
    # the callback can stay pending indefinitely: the deadline and the default of step 5
    # are your code.
    print("""
  (b) Agent SDK (Python): the callback is where your queue plugs in
      async def can_use_tool(tool_name, input_data, context):
          answer = await approval_queue.ask(tool_name, input_data, deadline_min=20)
          if answer.approved:
              return PermissionResultAllow(updated_input=input_data)
          return PermissionResultDeny(message=answer.reason)   # on timeout: name the safe alternative

      options = ClaudeAgentOptions(can_use_tool=can_use_tool, permission_mode="default")
      # Run it with ClaudeSDKClient(options=options). With query(), the SDK page's example
      # also passes a streaming prompt and a no-op PreToolUse hook, marked as required.
    """)
    # `approval_queue` is yours; simulate() above is its skeleton. The deny message goes
    # back to the model, so it is where the safe alternative is named. For a wait longer
    # than a process should live, a PreToolUse hook can return permissionDecision
    # "defer" in a non-interactive `claude -p` run whose turn makes a single tool call:
    # the run ends with stop_reason "tool_deferred", and your service resumes the
    # session with --resume once the person has answered.

    # (c) MANAGED AGENTS (beta header managed-agents-2026-04-01). Each tool has a
    # permission policy: always_allow, always_ask or auto. In the API the agent toolset
    # and custom tools default to always_allow, MCP toolsets to always_ask. A call that
    # must wait appears on the session's event stream with evaluated_permission "ask".
    # When the session has nothing else to do it goes idle with stop_reason.type
    # "requires_action" and the ids of the waiting events. Your client answers each with
    # a user.tool_confirmation; several fit in one request, which is how a batch
    # decision of step 5 is sent. In a multi-agent session a subagent's waiting call is
    # cross-posted to the primary thread with its session_thread_id, so ONE stream is
    # the queue for all agents of the session. A webhook (session.status_idled) can wake
    # your service. The documentation says a paused session waits indefinitely, so
    # your client's timer sends the deny, with the alternative in deny_message.
    show.data({
        "agents.create(tools=...)": [
            {"type": "agent_toolset_20260401", "default_config": {"permission_policy": {"type": "auto"}},
             "configs": [{"name": "bash", "permission_policy": {"type": "always_ask"}}]},
            {"type": "custom", "name": "issue_refund", "description": "Pay money back for one order. Cannot be undone.",
             "input_schema": "<the tool's JSON schema>", "permission_policy": {"type": "always_ask"}},
        ],
        "event on the stream": {"type": "agent.custom_tool_use", "id": "sevt_01EXAMPLE", "name": "issue_refund",
                                "input": {"order": "SO-4417", "amount_gbp": 180.0}, "evaluated_permission": "ask",
                                "evaluation": {"type": "always_ask"}},
        "then, if nothing else can run": {"type": "session.status_idle",
                                          "stop_reason": {"type": "requires_action", "event_ids": ["sevt_01EXAMPLE"]}},
        "events.send(events=...)": [{"type": "user.tool_confirmation", "tool_use_id": "sevt_01EXAMPLE", "result": "deny",
                                     "deny_message": "The customer paid 18.00. Refund 18.00, not 180.00."}],
    }, "(c) Managed Agents: policy, waiting call, answer. RECORDED EXAMPLE (illustrative, not a measurement)")
    # Under `auto` the server itself allows, denies or asks, and the event records which
    # in `evaluation`; when it asks or denies, it adds a reason_code (such as high_risk
    # or indeterminate) worth keeping in your audit record. The documentation is
    # explicit that auto is not a human checkpoint: for a tool whose effect you cannot
    # undo, set always_ask. A custom tool runs in YOUR application, so read
    # evaluated_permission on every call before running it: allow runs, ask waits for
    # your confirmation, deny is skipped.
    show.note("In all three products the platform gives you the lanes and the pause. The queue itself (who "
              "is asked, in what order, with which card, until when, and what happens then) is the part you build.")


def main() -> None:
    show.title("Lesson 9.2: An approval queue for many agents")

    show.step("1. One day, eight agents, one person who answers")
    # Reads are not in the file: looking something up never waits for a person. What is
    # left is every call that CHANGES something. Three properties of each action kind
    # come from the catalogue and drive the rest of the lesson: undo (free, a time
    # window, or none), reach (one customer or many) and the worst case, a rough guess
    # of the loss if one wrong call runs unseen.
    rows = [[name, sum(1 for r in REQUESTS if r["action"] == name), action["undo"], action["reach"],
             money(action["worst_case_gbp"]), f"{action['review_s']} s"]
            for name, action in ACTIONS.items() if any(r["action"] == name for r in REQUESTS)]
    show.table(rows, ["action", "requests", "undo", "reach", "worst case", "careful check"])
    needed_min = sum(ACTIONS[r["action"]]["review_s"] for r in REQUESTS) / 60
    manager = APPROVERS["duty manager"]
    visits = sum(1 for minute in range(DAY_MIN) if minute % manager["every"] == manager["offset"]
                 and not any(a <= minute < b for a, b in manager["away"]))
    available_min = visits * manager["budget_s"] / 60
    show.value("requests / sessions", f"{len(REQUESTS)} from {len({r['session'] for r in REQUESTS})} "
               f"sessions of {len(ROLE_OF)} agents (simulated day)")
    show.value("careful checks need", f"{needed_min:.0f} minutes of a person's attention")
    show.value("the duty manager has", f"{available_min:.0f} minutes ({visits} visits x {manager['budget_s']} s)")
    show.say(f"""
        Before any simulation the arithmetic already fails: checking everything
        with care needs {needed_min / available_min:.1f} times the attention that exists.
        Something has to give. In the naive design it is the care.
    """)

    show.step("2. The naive design: every action asks, the queue waits for an answer")
    # One list, first come first served, no deadline. This is what you get when the
    # single gate of lesson 4.3 is copied to every tool of every agent.
    naive = simulate(REQUESTS, lane_ask_everything)
    a = measure(naive)
    results = {"A ask everything": a}
    show.table([summary_row("A ask everything", a)], SUMMARY_HEADERS)
    # The requests that should have been stopped: the simulator knows them, the duty
    # manager had to notice them.
    show.table([[row["id"], clock(row["minute"]), row["action"], f"{row['spent_s']:.0f} of {row['needed_s']:.0f} s",
                 "STOPPED" if row["decision"] == "deny" else "approved", row["why_bad"]]
                for row in naive if row["bad"]],
               ["request", "asked", "action", "attention", "outcome", "what was wrong"])
    lunch = [row for row in naive if 210 <= row["minute"] < 255]
    show.say(f"""
        {a['bad_stopped']} of {a['bad_seen']} wrong requests were stopped, and
        {money(a['harm'])} of damage went through with a person's approval on
        it. Requests waited {a['wait_hours']:.0f} hours in total, each one holding an
        agent session and often a customer. The {len(lunch)} requests that arrived
        during lunch waited up to {max(row['decided'] - row['minute'] for row in lunch):.0f}
        minutes and were then cleared at {statistics.median(row['spent_s'] for row in lunch):.0f} seconds each.
    """)

    show.step("3. Approval fatigue, measured")
    # You cannot see "did not read it" in a log. You can see its two traces: an APPROVAL
    # RATE near 100% over many decisions, and SECONDS PER DECISION far below what a
    # careful check of that kind takes (here the catalogue's value; in your system, time
    # a few people doing it properly). Either one alone has innocent explanations.
    # Together they mean the approval has become a reflex. Anthropic reports the pattern
    # for Claude Code's own permission prompts: users accept 93% of them (engineering
    # article in SOURCES).
    rows, flagged = [], 0
    human = [row for row in naive if row["decided_by"] in APPROVERS]
    for hour in range(0, DAY_MIN + 60, 60):
        batch = [row for row in human if hour <= row["decided"] < hour + 60]
        if not batch:
            continue
        rate = sum(1 for row in batch if row["decision"] == "allow") / len(batch)
        speed = statistics.median(row["spent_s"] / row["needed_s"] for row in batch)
        bad = [row for row in batch if row["bad"]]
        flag = len(batch) >= 15 and rate >= 0.97 and speed < CARE_NEEDED
        flagged += flag
        rows.append([f"{clock(hour)}-{clock(hour + 60)}", len(batch), f"{100 * rate:.0f}%",
                     f"{statistics.median(row['spent_s'] for row in batch):.0f} s", f"{100 * speed:.0f}%",
                     f"{sum(1 for row in bad if row['decision'] == 'deny')} of {len(bad)}", "FATIGUE" if flag else ""])
    show.table(rows, ["hour", "decisions", "approved", "median s/decision", "of careful time",
                      "wrong ones stopped", "alarm"])
    show.note(f"Alarm rule: 15 or more decisions in the hour, 97% or more approved, and under "
              f"{100 * CARE_NEEDED:.0f}% of the careful time. It fired in {flagged} hours.")
    late = [row for row in human if row["decided"] >= DAY_MIN]
    if late:
        show.note(f"The last row is after closing: {len(late)} requests were still waiting at {clock(DAY_MIN)} "
                  f"and were answered at {clock(max(row['decided'] for row in late))}. The simulator runs on "
                  "until the queue is empty, and the waiting times of step 2 include that tail.")
    # The "wrong ones stopped" column needs ground truth. In production it comes from
    # CANARIES: now and then the queue shows a planted request that must be denied (a
    # refund on an order that does not exist). The share denied is your catch rate. Tell
    # the approvers that canaries exist; the aim is a measurement, not a trap.
    show.say("""
        A near-100% approval rate has a second reading: the requests really are
        all fine. That is not better news. It means people spend attention on
        decisions that need none, and it is how the first reading starts. Both
        readings have the same fix: send fewer things to a person.
    """)

    show.step("4. Fix 1: sort actions by risk and reversibility")
    # lane_by_risk() as a table ("large" = a worst case at or above ASK_ABOVE_GBP):
    show.table([
        ["free to undo, one customer", "allow, log it", "allow, review a sample after"],
        ["free to undo, many customers", "ask a person", "ask a person"],
        ["cannot be undone (or only for a while)", "allow, log it", "ask a person"],
        ["outside the agent's role", "deny", "deny"],
    ], ["the action is ...", "worst case small", "worst case large"])
    by_risk = simulate(REQUESTS, lane_by_risk)
    b = results["B four lanes"] = measure(by_risk)
    lanes = {lane: [row for row in by_risk if row["lane"] == lane] for lane in ("allow", "review_after", "ask", "deny")}
    show.table([[lane, len(rows), f"{100 * len(rows) / len(by_risk):.0f}%", ", ".join(sorted({r["action"] for r in rows}))]
                for lane, rows in lanes.items()], ["lane", "requests", "share", "action kinds"])
    show.table([summary_row(name, m) for name, m in results.items()], SUMMARY_HEADERS)
    show.say(f"""
        {b['asked']} requests reach a person where {a['asked']} did, and each gets more
        attention. Two things are still wrong. An urgent request (a customer is
        waiting) still waits {b['urgent_median']:.0f} minutes at the median and {b['urgent_p95']:.0f} at the
        95th percentile, which is the lunch hour. And {len(b['ran_bad'])} wrong actions still ran.
        The lanes are right; the queue behind the "ask" lane is still the naive one.
    """)

    show.step("5. Fix 2: deadlines, a default, a second approver, batches")
    # WHEN NOBODY ANSWERS. Every request gets a deadline (how long the agent can
    # usefully wait) and a default that applies when it passes. There are only three
    # possible defaults; choose on purpose, per action kind:
    #   wait      no deadline. Agent and customer wait for as long as it takes.
    #   allow     fail open. Unanswered means yes. Never use it for an action that
    #             needed asking: it turns "nobody looked" into "approved".
    #   default   fail closed: deny, or a SAFE ALTERNATIVE that needs no approval
    #             ("a colleague will confirm by email today" plus a follow-up
    #             ticket, a draft in place of a sent email).
    # ESCALATION: at half its deadline a request also goes to the owner. Below, the
    # lunch window (requests asked from 12:25 to 13:15) four ways. The last column
    # follows the refund of 180.00 on an order that cost 18.00 through each of them.
    slip = next(r["id"] for r in REQUESTS if r["args"].get("order") == SCRIPTED["order"])
    rows = []
    for label, options in [("wait for an answer", {}), ("allow on timeout (fail open)", {"timeout": "allow"}),
                           ("deny or safe alternative", {"timeout": "default"}),
                           ("the same, plus escalation", {"timeout": "default", "escalate": True})]:
        window = [row for row in simulate(REQUESTS, lane_by_risk, **options)
                  if row["lane"] == "ask" and 205 <= row["minute"] < 255]
        by = [sum(1 for row in window if row["decided_by"] == who) for who in ("duty manager", "owner", "timeout")]
        nobody = [row for row in window if row["decided_by"] == "timeout" and row["decision"] == "allow"]
        one = next(row for row in window if row["id"] == slip)
        fate = {"allow": "RAN", "deny": "stopped", "alternative": "safe alternative"}[one["decision"]]
        who = "nobody" if one["decided_by"] == "timeout" else one["decided_by"]
        rows.append([label, f"{by[0]} / {by[1]} / {by[2]}",
                     f"{max(row['decided'] - row['minute'] for row in window if row['action'] == 'issue_refund'):.0f} min",
                     f"{len(nobody)} ({sum(row['bad'] for row in nobody)} wrong)",
                     f"{fate} at {clock(one['decided'])} ({who})"])
    show.table(rows, ["when nobody answers", "manager / owner / clock", "longest refund wait",
                      "ran undecided", f"{slip}: refund of 180.00"])
    show.say("""
        Waiting is not safe either: the refund sat until the duty manager came
        back from lunch and was approved in the rush that followed. Fail open is
        the only row where actions ran that no person and no rule decided. With
        a default, the longest wait is the deadline you chose, and the customer
        hears something true ("a colleague will confirm by email today").
        Escalation helps only while the second person can be reached: the owner
        was out from 12:45 to 13:10, so some requests still went to the clock.
    """)
    # THREE MORE QUEUE RULES, all in simulate(tidy=True):
    #   BATCHES  At 10:36 the office agent wants to send one recall notice to 15
    #            customers; at 11:40 it applies one price rule to 24 products. As 39
    #            requests they flood a visit. As units they are three decisions: a
    #            template, a rule, and the one price that breaks the rule, alone.
    #   ORDER    most urgent deadline first, and a visit is shown no more than fits
    #            its two minutes. The rest stays queued: the overload lands on the
    #            queue, which can take it, and not on the person's care.
    #   PAGING   a request with a customer waiting (deadline of 20 minutes or less)
    #            notifies the approver at once; the others wait for the next visit.
    burst = [row for row in by_risk if row["lane"] == "ask" and row["agent"] == "office-1"
             and row["args"].get("template" if row["action"] == "send_custom_email" else "rule")]
    units = decision_units(burst, batching=True)
    show.value("office-1 bursts", f"{len(burst)} requests -> {len(units)} decision units, sizes "
               f"{sorted((len(unit) for unit in units), reverse=True)}")
    for row in (unit[0] for unit in units if len(unit) == 1):
        show.value("shown alone", f"{row['id']} {row['action']} {json.dumps(row['args'])}")
    queued = simulate(REQUESTS, lane_by_risk, timeout="default", escalate=True, tidy=True)
    c = results["C + queue rules"] = measure(queued)
    show.table([summary_row(name, m) for name, m in results.items()], SUMMARY_HEADERS)
    show.value("closed by the clock", f"{c['timeouts']} of {c['asked']} asked; answered by the owner: {c['by_owner']}")
    for row in c["ran_bad"]:
        show.value("still ran", f"{row['id']} {row['action']} ({row['lane']}): {row['why_bad']}")
    show.note("C needs MORE human time than A or B: the same people now read what they approve. "
              "Total waiting did not fall either: the rules move the wait to requests that can "
              "afford it. Step 6 lowers the number of decisions instead of the care.")

    show.step("6. Fix 3: keep people off the critical path")
    # Three ways to get a decision from a person WITHOUT an agent waiting for it:
    #   ENVELOPE          decided in advance: "refunds up to 40.00, at most 150.00 per
    #                     agent and day, never more than was paid".
    #   APPROVE THE PLAN  decided once: the restock plan with nine purchase orders is
    #                     one approval; code then checks each order against its line.
    #   REVIEW AFTER      decided later: undoable actions run at once and a person
    #                     looks at a sample afterwards (a lane since step 4).
    final = simulate(REQUESTS, lane_with_envelopes, timeout="default", escalate=True, tidy=True, plan=PLAN)
    d = results["D + envelopes, plan"] = measure(final)
    rules = {}
    for row in final:
        key = (row["decided_by"] if row["decided_by"] in ("policy", "timeout") else "a person", row["rule"])
        rules[key] = rules.get(key, 0) + 1
    show.table([[who, rule, count] for (who, rule), count in sorted(rules.items(), key=lambda item: -item[1])],
               ["decided by", "because", "requests"])
    show.table([summary_row(name, m) for name, m in results.items()], SUMMARY_HEADERS)
    reviewed = [row for row in final if row["reviewed"]]
    show.value("reviewed afterwards", f"{len(reviewed)} of {sum(1 for row in final if row['lane'] == 'review_after')} "
               f"undoable actions, {sum(1 for row in reviewed if row['undone'])} undone")
    for row in d["ran_bad"]:
        show.value("still ran", f"{row['id']} {row['action']} ({row['rule']}): {row['why_bad']}")
    show.say(f"""
        Design D asks people for {d['decisions']} decisions where A asked for {a['decisions']}
        and C for {c['decisions']}, and {100 * d['approval']:.0f}% of them are approved: when only
        doubtful things are asked, "no" is a normal answer. It is not free:
        {len(d['ran_bad'])} wrong actions ran, against {len(c['ran_bad'])} in C. An envelope accepts a
        bounded loss so that people are asked less, and a sample misses what it
        did not draw.
    """)
    # HOW TO DECIDE IN GENERAL. Let p be the share of requests of a kind that are wrong,
    # L the loss when a wrong one stays, c the share a careful check stops. Doing
    # nothing costs p x L per request. A check saves p x L x c and costs the person's
    # seconds; asking FIRST costs the wait too.
    #   undoable action   check it afterwards when  p > check / (L x c).
    #                     Asking first never wins: same catch, plus the wait.
    #   one-way action    asking first is the only check there is. Ask when
    #                     p > (check + wait) / (L x c). That is the break-even.
    # Worked: a refund check takes 30 s at 30.00 an hour = 0.25. With a wait of 2
    # minutes at 0.10 the ask costs 0.45; for L = 150.00 and c = 0.9 the break-even is
    # 0.45 / 135 = 0.33%. One wrong refund in 300 pays for asking.
    rows, ask_cost, p_seen, counts = [], {}, {}, {}
    for label, kind, pick in [
            ("book_slot", "book_slot", lambda r: True), ("move_booking", "move_booking", lambda r: True),
            ("refund up to 40.00", "issue_refund", lambda r: r["args"]["amount_gbp"] <= min(40, r["facts"]["paid_gbp"])
             and not r["facts"]["already_refunded"]),
            ("refund above 40.00", "issue_refund", lambda r: r["args"]["amount_gbp"] > 40),
            ("send_custom_email", "send_custom_email", lambda r: True)]:
        group = [r for r in REQUESTS if r["action"] == kind and pick(r)]
        wrong = [r for r in group if r["bad"]]
        p_seen[label], counts[label] = len(wrong) / len(group), (len(wrong), len(group))
        loss = statistics.mean(r["harm_gbp"] for r in wrong) if wrong else ACTIONS[kind]["worst_case_gbp"]
        check = ACTIONS[kind]["review_s"] * APPROVER_GBP_PER_HOUR / 3600
        undoable = ACTIONS[kind]["undo"] == "free"
        # The wait is the one design D measured for requests of this kind.
        wait = statistics.median([row["decided"] - row["minute"] for row in final
                                  if row["action"] == kind and row["lane"] == "ask"] or [0.0])
        ask_cost[label] = check + wait * WAIT_GBP_PER_MIN
        cost = check if undoable else ask_cost[label]
        break_even = cost / (loss * CATCH_RATE)
        verdict = ("review after" if undoable else "ask first") if p_seen[label] > break_even else "allow"
        rows.append([label, "free" if undoable else "none", f"{len(wrong)} of {len(group)} = {100 * p_seen[label]:.1f}%",
                     money(loss), f"{cost:.2f}", f"{100 * break_even:.2f}%", verdict])
    show.table(rows, ["action", "undo", "wrong today", "loss L", "cost of the check", "break-even p", "verdict"])
    small, limit = "refund up to 40.00", ENVELOPES["issue_refund"]["per_request_gbp"]
    cap = ask_cost[small] / (p_seen[small] * CATCH_RATE) if p_seen[small] else None
    # BE HONEST ABOUT THE GAP. The limit of design D was a guess, and the formula now
    # disagrees with it. Say so, say what the gap cost today, and say how thin the
    # evidence is: the limit moves as 1/p, and p here rests on very few wrong refunds.
    gap = ""
    if cap and cap < limit:
        k, n = counts[small]
        between = [row["id"] for row in d["ran_bad"]
                   if row["action"] == "issue_refund" and row["args"]["amount_gbp"] > cap]
        gap = (f"On this day's numbers the envelope of design D is {limit / cap:.1f} times as wide as the "
               "formula supports" + (f", and the cost is printed above ({', '.join(between)}): between the "
                                     "two limits a wrong refund runs with nobody asked" if between else "")
               + f". Do not adopt {money(cap)} either. The rate rests on {k} wrong in {n} refunds: with one "
               f"more the limit would be {money(cap * k / (k + 1))}, with one fewer "
               + (f"{money(cap * k / (k - 1))}" if k > 1 else "there would be no limit at all")
               + f". Design D keeps {money(limit)} as a stated trade (fewer asks, for a loss of at most "
               f"{money(limit)} per wrong refund and {money(ENVELOPES['issue_refund']['per_agent_day_gbp'])} "
               "per agent and day) until more days of records give a rate you can trust.")
    show.say(f"""
        The same formula sizes an envelope: ask only above ask cost / (p x c).
        An ask about a small refund costs {money(ask_cost[small])}; at today's wrong
        rate of small valid refunds ({100 * p_seen[small]:.1f}%) the limit comes out at
        {money(cap) if cap else 'no limit (none were wrong)'}, against the {money(limit)} we
        guessed. {gap}

        Three cautions. The formula prices one ask alone; every extra
        ask also wears down the attention behind all the others (step 3). One
        simulated day is an illustration: with 0 wrong in n requests, rates up
        to about 3/n are still plausible. And p moves with prompts, models and
        customers: recompute it from the audit record of step 8.
    """)

    show.step("7. What a request must show to be decidable")
    explain_request(queued)

    show.step("8. The audit record")
    records = write_audit(final)

    show.step("9. The same queue in Claude's products")
    product_shapes()

    show.step("10. What to measure in your own system")
    # Every line below can be computed from the audit file of step 8, which is the
    # point: if your record cannot produce these numbers, it is missing fields.
    no_human = sum(1 for r in records if r["decided_by"] in ("policy", "timeout") and r["decision"] == "allow")
    show.table([
        ["decisions asked of people", f"{d['decisions']} a day", "rising week over week"],
        ["approval rate (people only)", f"{100 * d['approval']:.0f}%", "97% or more over a day"],
        ["median seconds per decision", f"{d['seconds_median']:.0f} s", "under 60% of a timed careful check"],
        ["urgent wait, median / p95", f"{d['urgent_median']:.0f} / {d['urgent_p95']:.0f} min",
         "p95 at the deadline: the clock is deciding"],
        ["closed by the clock", f"{d['timeouts']} of {d['asked']} asked", "more than a few a day: staffing or lanes"],
        ["answered by the second approver", str(d["by_owner"]), "most answers: the first approver is not there"],
        ["ran with no person deciding", f"{no_human} of {len(records)}", "know this number and the rules behind it"],
        ["undone after review", f"{sum(r['undone'] for r in records)} of {sum(r['reviewed'] for r in records)} reviewed",
         "rate rising: move the kind to ask"],
        ["canaries denied", "(none planted in this file)", "any canary approved"],
    ], ["measure", "design D today (simulated)", "look closer when"])
    if d["urgent_p95"] >= PAGE_BELOW_MIN:
        show.note("By its own rule design D has one line to look at: the urgent p95 sits at the "
                  "deadline. That is the lunch gap of step 5, and a staffing question.")

    show.takeaways([
        "Asking a person about everything fails twice: sessions wait, and the approvals stop "
        "meaning anything. Count the attention you have before you design the queue.",
        "Sort actions with two questions, can it be undone and how bad is the worst case, "
        "into allow, review after, ask and deny. Only the ask lane needs a queue.",
        "Every request in the queue has a deadline and a default. The default is deny or a "
        "safe alternative, never allow. Escalation, batches and paging keep the deadline rare.",
        "Watch the approval rate and the seconds per decision together. Near 100% and fast "
        "means a reflex; plant canaries to know your real catch rate.",
        "Move decisions off the critical path with envelopes that keep a running total, plans approved "
        "once, and sampled review of undoable actions. Size them with the break-even of step 6.",
        "The approver decides on facts attached by the harness, not on the agent's summary, "
        "and every decision, by a person, a rule or the clock, leaves one audit line.",
    ])

    # TRY THIS
    # --------
    # 1. Set "budget_s" of the duty manager to 600. Design A now has the time. In step
    #    3, which fatigue mechanism is left, and how many wrong requests still pass?
    # 2. Change the owner's "away" to [(60, 120)] so that somebody can be reached at
    #    lunch. In step 5, what does the clock still close, and who decides the refund?
    # 3. Set ENVELOPES["issue_refund"]["per_agent_day_gbp"] to 60 and find the rule
    #    "agent's daily refund envelope is used up" in step 6: how many more asks?
    # 4. In data/02_day_of_requests.jsonl, find the order for "400 x chain KC-9" and set
    #    its amount_gbp to 300.0, inside the plan's 10% tolerance. Who decides it in
    #    design D now, and what does the plan check not look at?


if __name__ == "__main__":
    run_lesson(main)
