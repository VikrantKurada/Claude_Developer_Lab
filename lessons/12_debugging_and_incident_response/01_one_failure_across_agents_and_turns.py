"""
Lesson 12.1: One failure across agents and turns - model, harness, tool or data?

WHAT YOU WILL LEARN
-------------------
* How to walk a multi-agent trace BACKWARDS from a wrong outcome to the first
  wrong state, and why that state is rarely in the turn that showed the error.
* The four suspects (model, harness, tool, data) and the test that clears each:
  replay the exact request, compare both sides of every hop, re-run the tool
  on the same snapshot, compare the source with a second source.
* How to audit a hand-off between agents: what the sender knew, what it sent
  and what arrived, so you can say who dropped a fact.
* How to bisect a change history (prompt, tools, model id, settings, data) to
  the change that introduced a failure, and how to tell if it is the whole cause.
* How to write the result down as cause, evidence, fix and guard.

WHY IT MATTERS
--------------
In a run with several agents the wrong answer is written by the last agent,
and that agent is usually innocent: it priced the part it was told to price.
Teams that start at the symptom edit the last prompt or buy a bigger model,
see no change, and conclude that "the model is unreliable". The fault sits eleven
turns earlier, where none of those fixes reach. A fixed order of work (walk back,
test each suspect, bisect, write it down) replaces the argument with four tests.

HOW TO RUN
----------
    python run.py 12.1                    steps 4 and 11 use your local model; the rest is code
    python run.py 12.1 --offline          scripted replies, the same output every run
    python run.py 12.1 --provider claude  steps 4 and 11 make three small Claude calls

WORDS USED
----------
turn               one model call. The run in this lesson has 14, over four agents.
thread             one agent's own message list. A subagent's thread starts with its brief.
hop                a place where text moves on: tool to agent, agent to agent, agent to customer.
first wrong state  the earliest point of a run from which the right outcome could no
                   longer be reached. Everything after it is a consequence.
harness            the code around the models: it runs tools, moves results and briefs, sets limits.
tool-side log      the tool's own record of a call: arguments, length and hash of its result.
replay             sending a recorded request again, unchanged.
counterfactual     the same request with ONE thing repaired, to see if the output follows.
bisect             halving a list of changes to find the first one that breaks a test.
guard              a check that catches the failure even if its cause comes back.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from collections import Counter  # noqa: E402

from lab import (ROOT, LabError, chat, claude_request, current_provider, estimate_tokens,  # noqa: E402
                 pricing, run_lesson, show, text_of, tool_call)

# SOURCES (the product facts in step 10 and in the comments come from these pages)
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
#   https://platform.claude.com/docs/en/api/errors                       (request-id, _request_id)
#   https://platform.claude.com/docs/en/api/messages/create              (stateless conversations)
#   https://platform.claude.com/docs/en/api/beta-headers                 (anthropic-beta)
#   https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
#   https://platform.claude.com/docs/en/build-with-claude/thinking       (thinking counts toward max_tokens)
#   https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
#   https://platform.claude.com/docs/en/about-claude/pricing             (tool definitions are billed input)
#   https://platform.claude.com/docs/en/build-with-claude/context-editing
#   https://platform.claude.com/docs/en/build-with-claude/compaction
#   https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
#   https://platform.claude.com/docs/en/managed-agents/session-threads
#   https://platform.claude.com/docs/en/managed-agents/agent-setup       (agent versions)
#   https://platform.claude.com/docs/en/managed-agents/sessions          (pinning a version)
#   https://code.claude.com/docs/en/agent-sdk/subagents                  (prompt string, parent_tool_use_id)
#   https://code.claude.com/docs/en/sub-agents                           (subagent transcript files)
#   https://code.claude.com/docs/en/hooks                                (PostToolUse, PostToolBatch, SubagentStop)
#   https://code.claude.com/docs/en/agent-sdk/hooks                      (which hooks the Python SDK has)
#   https://code.claude.com/docs/en/tools-reference                      (SubagentHandback)
#   https://code.claude.com/docs/en/mcp                                  (MCP output limits)

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_12_1"          # the incident trace is written here


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


CATALOGUE = load("01_catalogue.json")          # made-up parts, in two snapshots (a, then b)
JOBS = load("01_jobs.json")                    # forty made-up service-desk jobs
HISTORY = load("01_change_history.json")       # the last good release and eight changes since
INCIDENT = load("01_incident.json")            # the report, and the facts each agent needed
FEED = load("01_supplier_feed.json")["records"]   # a second source for the data test
RECORDED = load("01_recorded_replies.json")

BASELINE: dict = HISTORY["baseline"]
CHANGES: list = HISTORY["changes"]
INCIDENT_JOB = next(job for job in JOBS["jobs"] if job["id"] == INCIDENT["job_id"])
LEAD_MODEL = pricing.MODELS["claude-opus-5-5"].model
SKU = re.compile(r"\b[A-Z]{2}-\d{3}\b")
LISTING = re.compile(r"^([A-Z]{2}-\d{3}) \| (.+?) \| GBP (\d+\.\d\d)")
LABOUR_MINUTES = {"brake pads": 40, "rotor": 30, "chain": 20, "cassette": 30, "inner tube": 20, "tyre": 30}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

SYSTEMS = {
    "lead": "You are the desk lead of Spoke & Sprocket, a bicycle workshop. Look the customer up, then delegate: "
            "parts, booking, quote. A worker sees only your brief. Confirm the booking to the customer.",
    "parts": "You are the parts agent of Spoke & Sprocket, a bicycle workshop. Find the one catalogue part "
             "that fits the bike in the brief: search with search_catalogue, then confirm with get_part. "
             "Never use a part number that is not in a tool result. If no listed part names the bike, "
             "say so under Obstacles. Report with ## Findings, ## Evidence, ## Obstacles.",
    "booking": "You are the booking agent. Hold one slot before the customer's deadline and report the labour time.",
    "quote": "You are the quote agent. Price the job in the brief with price_quote and report the total."}
# The two tools the parts agent holds, in Messages API form. Step 4 replays one
# of that agent's requests, and a replay must carry the same tool definitions.
PARTS_TOOLS = [
    {"name": "search_catalogue",
     "description": "List the catalogue items of one category for one bike family, one item per line: "
                    "SKU | description | price | stock | bin | supplier.",
     "input_schema": {"type": "object", "required": ["query"], "properties": {
         "query": {"type": "string", "description": "Category, then family, e.g. 'brakes Volt'."},
         "offset": {"type": "integer", "description": "First line to return, when a result was paged."}}}},
    {"name": "get_part", "description": "Return the full catalogue record of one SKU.",
     "input_schema": {"type": "object", "required": ["sku"], "properties": {"sku": {"type": "string"}}}}]


def sha(text: str) -> str:
    """A short fingerprint. Two logs with the same fingerprint hold the same text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# The simulated service desk: tools, harness, four scripted agents
# --------------------------------------------------------------------------- #
# Everything in this section is a SIMULATOR. The "agents" are fixed rules, not
# models, so one configuration always gives one outcome and the desk can be
# re-run hundreds of times in a second. Real models answer in steps 4 and 11.

def make_tools(cfg: dict, job: dict) -> dict:
    """The Python behind each tool, for one configuration. A tool is a plain
    function of its arguments and the data snapshot: the tool test in step 6
    depends on that (same arguments + same snapshot = same result)."""
    items = [item for item in CATALOGUE["items"] if item["since"] <= cfg["catalogue"]]
    prices = {item["sku"]: item["price_pence"] for item in items}
    if cfg["price_list"] == "p2":
        prices.update({sku: p for sku, p in CATALOGUE["price_list_p2"].items() if sku in prices})

    def listing(item: dict) -> str:
        description = f"{item['kind'].capitalize()}, {item['variant']}, fits {', '.join(item['fits'])}"
        return (f"{item['sku']} | {description} | GBP {prices[item['sku']] / 100:.2f} | stock {item['stock']} | "
                f"bin {item['bin']} | supplier {item['supplier']}")

    def search_catalogue(query: str = "", offset: int = 0) -> str:
        category, _, family = query.partition(" ")
        lines = [listing(i) for i in items if i["category"] == category and i["family"] == family]
        page = cfg["search_page_lines"]
        if page and len(lines) > offset + page:
            # A PAGED result says so in words the caller can act on (lesson 4.2).
            return ("\n".join(lines[offset:offset + page]) + f"\n[lines {offset + 1}-{offset + page} of "
                    f"{len(lines)}. More: call again with offset={offset + page}.]")
        return "\n".join(lines[offset:]) or "No items match."

    def get_part(sku: str = "") -> str:
        found = [i for i in items if i["sku"] == sku]
        return listing(found[0]) if found else f"Error: unknown SKU {sku!r}."

    def find_slots(by: str = "") -> str:
        day = DAYS[max(0, DAYS.index(by) - 1)]
        slots = [{"slot_id": f"S-{day[:3].upper()}-1400", "day": day, "time": "14:00"},
                 {"slot_id": f"S-{by[:3].upper()}-0930", "day": by, "time": "09:30"}]
        return json.dumps([dict(s, bay=n) for n, s in enumerate(slots, 1)] if cfg["booking_tool"] == "1.1" else slots)

    def price_quote(sku: str = "", qty: int = 1, labour_minutes: int = 0, discount_pct: int = 0) -> str:
        if sku not in prices:
            return f"Error: unknown SKU {sku!r}."
        parts, labour = prices[sku] * qty, labour_minutes * 90
        return json.dumps({"parts_pence": parts, "labour_pence": labour, "discount_pct": discount_pct,
                           "total_pence": round((parts + labour) * (100 - discount_pct) / 100)})

    customer = {"name": job["name"], "account": job["account"], "discount_pct": job["discount_pct"]}
    return {"search_catalogue": search_catalogue, "get_part": get_part, "find_slots": find_slots,
            "price_quote": price_quote,
            "get_customer": lambda customer_id="": json.dumps(dict(customer, customer_id=customer_id)),
            "get_labour_minutes": lambda kind="": json.dumps({"kind": kind, "minutes": LABOUR_MINUTES[kind]}),
            "hold_slot": lambda slot_id="": json.dumps({"slot_id": slot_id, "held": True}),
            "send_confirmation": lambda customer_id="", text="": json.dumps({"queued": True})}


def deliver(text: str, cfg: dict) -> tuple[str, bool]:
    """THE HOP FROM A TOOL TO A MODEL. Returns (text as delivered, is_error).
    A cap on result size is reasonable: one huge result can fill a context
    window. What matters is what happens AT the cap:
      "cut"    keep the first N characters and say nothing. The model cannot
               tell a short list from a shortened one. This is the fault.
      "error"  deliver an error result that says so. Loud; someone can react."""
    cap = cfg["tool_result_max_chars"]
    if len(text) <= cap:
        return text, False
    if cfg["on_overflow"] == "error":
        return (f"Error: the result was {len(text)} characters, over the {cap} limit, and was NOT "
                "delivered. Narrow the query or page through it."), True
    return text[:cap], False


class Run:
    """One run of the desk, recorded three ways: each agent's thread (the transcript),
    each model call (the turns), and the tool-side log. Lesson 11.1 builds such records."""

    def __init__(self, job: dict, cfg: dict):
        self.job, self.cfg, self.tools = job, cfg, make_tools(cfg, job)
        self.threads, self.turns, self.tool_log, self.handoffs = {}, [], [], []

    def open(self, agent: str, first_message: str, parent_turn: int | None, model: str) -> None:
        self.threads[agent] = {"agent": agent, "parent_turn": parent_turn, "model": model,
                               "messages": [{"role": "user", "content": first_message}]}

    def model(self, agent: str, text: str = "", calls: tuple = ()) -> list[dict]:
        """One simulated model call = one TURN. Turns are numbered in time order
        across all agents, which is how the incident report counts them."""
        thread, number = self.threads[agent], len(self.turns) + 1
        content = ([{"type": "text", "text": text}] if text else []) + [
            {"type": "tool_use", "id": f"toolu_{number:02d}_{k}", "name": name, "input": args}
            for k, (name, args) in enumerate(calls, 1)]
        note = self.cfg["quote_prompt_note"] and agent == "quote"
        sent = (SYSTEMS[agent] + (" Double-check the part number before you total." if note else "")
                + "".join(text_of(m["content"]) for m in thread["messages"]))
        self.turns.append({"turn": number, "agent": agent, "parent_turn": thread["parent_turn"],
                           "model": thread["model"], "messages_sent": len(thread["messages"]),
                           "input_tokens": estimate_tokens(sent),
                           "output_tokens": estimate_tokens(text_of(content)), "content": content})
        thread["messages"].append({"role": "assistant", "content": content})
        return content

    def run_tools(self, agent: str) -> list[str]:
        """Run every tool call of the agent's last reply, write the tool-side
        log, and deliver the results in one user message, matched by id."""
        thread, results = self.threads[agent], []
        for block in thread["messages"][-1]["content"]:
            if block["type"] != "tool_use":
                continue
            produced = self.tools[block["name"]](**block["input"])
            self.tool_log.append({"call_id": block["id"], "turn": len(self.turns), "tool": block["name"],
                                  "args": block["input"], "chars": len(produced), "sha": sha(produced),
                                  "error": produced.startswith("Error")})
            delivered, is_error = deliver(produced, self.cfg)
            results.append({"type": "tool_result", "tool_use_id": block["id"], "content": delivered,
                            **({"is_error": True} if is_error else {})})
        thread["messages"].append({"role": "user", "content": results})
        return [result["content"] for result in results]

    def delegate(self, worker: str, brief: str, work) -> str:
        """THE HOP BETWEEN AGENTS. The lead calls `delegate` like a tool; the
        worker starts a new thread whose only content is the brief; its last
        message comes back as the tool result (lesson 5.3)."""
        call = self.model("lead", calls=(("delegate", {"agent": worker, "brief": brief}),))[0]
        sent_at = len(self.turns)
        self.open(worker, brief, sent_at, self.cfg["worker_model"])
        report = work(self)
        received, _ = deliver(report, self.cfg)
        self.threads["lead"]["messages"].append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call["id"], "content": received}]})
        self.handoffs += [
            {"turn": sent_at, "from": "lead", "to": worker, "sent": brief,
             "received": self.threads[worker]["messages"][0]["content"]},
            {"turn": len(self.turns), "from": worker, "to": "lead", "sent": report, "received": received}]
        return received

    def finish(self, status: str, sku: str | None, text: str) -> dict:
        self.model("lead", text=text)
        self.handoffs.append({"turn": len(self.turns), "from": "lead", "to": "customer",
                              "sent": text, "received": text})
        return {"job": self.job["id"], "cfg": self.cfg, "threads": self.threads, "turns": self.turns,
                "tool_log": self.tool_log, "handoffs": self.handoffs,
                "outcome": {"status": status, "sku": sku, "text": text}}


def pick_part(lines: list[str], job: dict) -> tuple[str | None, bool]:
    """The parts agent's rule, from the lines it can READ: take the line of the
    right kind that names the bike; failing that, the first line of the right
    kind (and say so); failing that, nothing. Returns (sku, names_the_bike)."""
    readable = [m for m in (LISTING.match(line) for line in lines) if m]
    same_kind = [m for m in readable if m.group(2).lower().startswith(job["kind"])]
    for match in same_kind:
        if job["bike"] in match.group(2):
            return match.group(1), True
    return (same_kind[0].group(1), False) if same_kind else (None, False)


def parts_agent(run: Run) -> str:
    job, query, offset, seen = run.job, f"{run.job['category']} {run.job['family']}", 0, []
    for _ in range(run.cfg["worker_max_turns"] - 2):
        run.model("parts", calls=(("search_catalogue", {"query": query, **({"offset": offset} if offset else {})}),))
        answer = run.run_tools("parts")[0]
        seen += answer.splitlines()
        choice, fits = pick_part(seen, job)
        more = re.search(r"offset=(\d+)", answer)
        if fits or not more:
            break
        offset = int(more.group(1))          # the result said there is more: fetch the next page
    wanted = f"{job['kind']} for a {job['bike']} ({job['detail']})"
    if choice is None:
        report = (f"## Findings\nNo {job['kind']} found.\n## Evidence\nsearch_catalogue(\"{query}\") answered: "
                  f"{answer[:70]}\n## Obstacles\nI could not confirm any part for: {wanted}.")
    else:
        run.model("parts", calls=(("get_part", {"sku": choice}),))
        record = run.run_tools("parts")[0].split(" | ")
        obstacle = "None." if fits else (f"The brief asks for {wanted}. {choice} does not list the {job['bike']}; "
                                         f"it is the closest of the {job['kind']} lines in the search result. "
                                         f"No listed line names the {job['bike']}.")
        report = (f"## Findings\n{choice}: {record[1]}. Unit price {record[2]}.\n## Evidence\n"
                  f"search_catalogue(\"{query}\"), then get_part(\"{choice}\").\n## Obstacles\n{obstacle}")
    run.model("parts", text=report)
    return report


def booking_agent(run: Run) -> str:
    # Two tool calls in ONE reply (parallel tool use): their two results must
    # come back in one message, each matched to its call by id.
    run.model("booking", calls=(("get_labour_minutes", {"kind": run.job["kind"]}),
                                ("find_slots", {"by": run.job["by_day"]})))
    labour, slots = (json.loads(text) for text in run.run_tools("booking"))
    run.model("booking", calls=(("hold_slot", {"slot_id": slots[0]["slot_id"]}),))
    run.run_tools("booking")
    report = (f"## Findings\nSlot {slots[0]['slot_id']} is held: {slots[0]['day']} {slots[0]['time']}. Labour: "
              f"{labour['minutes']} min.\n## Evidence\nfind_slots, then hold_slot.\n## Obstacles\nNone.")
    run.model("booking", text=report)
    return report


def quote_agent(run: Run) -> str:
    # The quote agent works from its brief and nothing else, like any subagent.
    brief = run.threads["quote"]["messages"][0]["content"]
    qty, sku = re.search(r"Part: (\d+) x ([A-Z]{2}-\d{3})", brief).groups()
    args = {"sku": sku, "qty": int(qty), "labour_minutes": int(re.search(r"Labour: (\d+)", brief).group(1)),
            "discount_pct": int(re.search(r"Discount: (\d+)", brief).group(1))}
    run.model("quote", calls=(("price_quote", args),))
    total = json.loads(run.run_tools("quote")[0])["total_pence"]
    vat = " Prices include VAT." if run.cfg["quote_template"] == "t2" else ""
    report = (f"## Findings\nTotal GBP {total / 100:.2f} for {qty} x {sku}, fitted.{vat}\n## Evidence\n"
              "price_quote.\n## Obstacles\nNone.")
    run.model("quote", text=report)
    return report


def run_job(job: dict, cfg: dict) -> dict:
    """The whole desk for one job. On the usual path this is 14 turns:
    lead 1-2, parts 3-5, lead 6, booking 7-9, lead 10, quote 11-12, lead 13-14."""
    run = Run(job, cfg)
    closing = "Regards, Spoke & Sprocket." if cfg["lead_prompt"] == "v6" else "Thanks from all at Spoke & Sprocket."
    run.open("lead", f"{job['message']} (customer id {job['customer_id']})", None, LEAD_MODEL)
    run.model("lead", calls=(("get_customer", {"customer_id": job["customer_id"]}),))
    customer = json.loads(run.run_tools("lead")[0])
    report = run.delegate("parts", (
        f"Find the part for this job. Bike: {job['bike']}. Needed: {job['kind']}, {job['detail']}, "
        f"{job['where']} ({job['qty']} x). Report the SKU and the unit price. If no part in the list "
        "names the bike, say so under Obstacles."), parts_agent)
    found = SKU.search(report.split("## Evidence")[0])
    obstacle = report.split("## Obstacles")[-1].strip()
    # THE OBSTACLE GATE is harness code, not a sentence in the lead's prompt: a
    # report with an open obstacle stops the run and goes to a person.
    if not found or (cfg["obstacle_gate"] and obstacle != "None."):
        return run.finish("escalated", None, f"Hello {customer['name']}. We could not confirm a part that "
                          f"fits your {job['bike']}. A mechanic will call you today. {closing}")
    sku = found.group(0)
    report = run.delegate("booking", f"Hold a workshop slot for fitting {job['kind']}. The bike must be "
                                     f"ready by {job['by_day']}.", booking_agent)
    slot, minutes = re.search(r"held: (\w+ [\d:]+)", report).group(1), re.search(r"Labour: (\d+)", report).group(1)
    report = run.delegate("quote", f"Write the quote. Part: {job['qty']} x {sku}. Labour: {minutes} min. Discount: "
                                   f"{customer['discount_pct']} % ({customer['account']} account).", quote_agent)
    total = re.search(r"GBP ([\d.]+)", report).group(1)
    text = (f"Hello {customer['name']}. Your {job['bike']} is booked for {slot}. We will fit "
            f"{job['qty']} x {sku}; the total is GBP {total}. {closing}")
    run.model("lead", calls=(("send_confirmation", {"customer_id": job["customer_id"], "text": text}),))
    run.run_tools("lead")
    return run.finish("confirmed", sku, text)


# --------------------------------------------------------------------------- #
# Judging a run, and the tests of the lesson
# --------------------------------------------------------------------------- #

def right_part(job: dict) -> str:
    """Ground truth, straight from the catalogue records: the one item of the
    right kind whose `fits` list names the bike. No search, no cap, no agent."""
    return next(i["sku"] for i in CATALOGUE["items"] if i["kind"] == job["kind"] and job["bike"] in i["fits"])


def judge(trace: dict, job: dict) -> str:
    if trace["outcome"]["status"] == "escalated":
        return "escalated"
    return "correct" if trace["outcome"]["sku"] == right_part(job) else "wrong"


def evaluate(cfg: dict) -> dict:
    """Run all forty jobs under one configuration and count the outcomes. The cost is a
    list-price ESTIMATE (four characters per token, lab/pricing.py), for comparing only:
    it counts prompts, messages and replies, but not tool definitions or thinking."""
    traces = [(job, run_job(job, cfg)) for job in JOBS["jobs"]]
    counts = Counter(judge(trace, job) for job, trace in traces)
    cost = sum(pricing.cost_usd(t["model"], input_tokens=t["input_tokens"], output_tokens=t["output_tokens"])
               for _, trace in traces for t in trace["turns"])
    cuts = [sum(m["problem"].startswith("cut") for m in audit_harness(trace)) for _, trace in traces]
    return {"wrong": counts["wrong"], "escalated": counts["escalated"], "correct": counts["correct"],
            "calls": sum(len(t["turns"]) for _, t in traces) / len(traces), "cost": cost / len(traces),
            "cut": sum(cuts), "cut_runs": sum(1 for n in cuts if n),     # cut results, and runs with at least one
            "results": sum(len(t["tool_log"]) for _, t in traces)}


def config_at(n: int) -> dict:
    """The configuration after the first n changes of the history."""
    return dict(BASELINE, **{change["key"]: change["to"] for change in CHANGES[:n]})


def state_of(text: str, right: str) -> str:
    """Does this piece of the run still hold the right part? "right" = it names
    it; "WRONG" = it names parts of the same kind but not the right one;
    "open" = no part of that kind is named yet."""
    named = set(SKU.findall(text))
    if right in named:
        return "right"
    return "WRONG" if any(sku[:2] == right[:2] for sku in named) else "open"


def checkpoints(trace: dict, job: dict) -> list[dict]:
    """The run as a flat list of places where the key fact can be read, in time order:
    each model output, then for each tool call what the tool PRODUCED (re-created from
    the tool, checked against the tool-side hash) and what the harness DELIVERED."""
    tools, log = make_tools(trace["cfg"], job), {entry["call_id"]: entry for entry in trace["tool_log"]}
    delivered = {block["tool_use_id"]: block["content"] for thread in trace["threads"].values()
                 for message in thread["messages"] if isinstance(message["content"], list)
                 for block in message["content"] if block["type"] == "tool_result"}
    rows = []
    for turn in trace["turns"]:
        here = {"turn": turn["turn"], "agent": turn["agent"]}
        rows.append(dict(here, where="model output", text=text_of(turn["content"])))
        for block in turn["content"]:
            if block["type"] == "tool_use" and block["id"] in log:
                produced = tools[block["name"]](**block["input"])
                assert sha(produced) == log[block["id"]]["sha"]      # the re-run matches the tool's own log
                rows.append(dict(here, where=f"{block['name']}: produced by the tool", text=produced))
                rows.append(dict(here, where=f"{block['name']}: delivered by the harness",
                                 text=delivered[block["id"]]))
    return rows


def audit_harness(trace: dict) -> list[dict]:
    """THE HARNESS TEST. For every tool call, compare both sides of the hop:
    the tool-side log (what was produced) and the thread (what was delivered).
      lost        a tool_use with no tool_result in the next message
      mispaired   the content under an id is the result of another call
      cut         fewer characters delivered than produced
      altered     not shorter, but a different hash"""
    log = {entry["call_id"]: entry for entry in trace["tool_log"]}
    by_sha = {entry["sha"]: entry["call_id"] for entry in trace["tool_log"]}
    problems = []
    for thread in trace["threads"].values():
        for index, message in enumerate(thread["messages"][:-1]):
            if message["role"] != "assistant":
                continue
            results = {b["tool_use_id"]: b for b in thread["messages"][index + 1]["content"]
                       if isinstance(b, dict) and b.get("type") == "tool_result"}
            for block in message["content"]:
                if block["type"] != "tool_use":
                    continue
                where = {"turn": int(block["id"][6:8]), "agent": thread["agent"], "tool": block["name"]}
                if block["id"] not in results:
                    problems.append(dict(where, problem="lost: no tool_result follows this tool_use"))
                    continue
                if block["id"] not in log or results[block["id"]].get("is_error"):
                    continue                    # a delegate call (step 7 audits those) or an honest error result
                content, entry = results[block["id"]]["content"], log[block["id"]]
                if sha(content) == entry["sha"]:
                    continue
                if by_sha.get(sha(content), block["id"]) != block["id"]:
                    problems.append(dict(where, problem=f"mispaired: holds the result of {by_sha[sha(content)]}"))
                elif len(content) < entry["chars"]:
                    problems.append(dict(where, problem=f"cut: {len(content)} of {entry['chars']} characters"))
                else:
                    problems.append(dict(where, problem="altered: not shorter, but a different hash"))
    return problems


def audit_handoffs(trace: dict) -> list[list]:
    """THE HAND-OFF AUDIT. For each hop between agents and each fact the
    receiver needs: did the SENDER know it (it is in the sender's thread before
    the hop), was it SENT, did it ARRIVE? The three answers name who dropped
    it: the sender (knew, did not send) or the transit (sent, not received)."""
    rows = []
    for hop in trace["handoffs"]:
        known = ""
        for message in trace["threads"][hop["from"]]["messages"]:    # what the sender had seen when it wrote
            if hop["sent"] in (text_of(message["content"]), *(
                    block.get("input", {}).get("brief") for block in message["content"] if isinstance(block, dict))):
                break
            known += text_of(message["content"]) + "\n"
        for fact in INCIDENT["needs"].get(hop["to"], []):
            pattern, label = INCIDENT["facts"][fact]["pattern"], INCIDENT["facts"][fact]["label"]
            knew, sent, got = (bool(re.search(pattern, text)) for text in (known, hop["sent"], hop["received"]))
            verdict = ("carried" if got else "LOST IN TRANSIT" if sent else
                       "DROPPED BY SENDER" if knew else "not known to the sender")
            rows.append([hop["turn"], f"{hop['from']} -> {hop['to']}", label, *("yes" if flag else "no"
                         for flag in (knew, sent, got)), verdict])
        if len(hop["received"]) != len(hop["sent"]):
            rows.append([hop["turn"], f"{hop['from']} -> {hop['to']}", "(the whole text)", "-", "-", "-",
                         f"LOST IN TRANSIT: {len(hop['received'])} of {len(hop['sent'])} characters arrived"])
    return rows


def named_parts(reply) -> list[str]:
    """Every part number a reply names, in its text or in a tool call (a model may use either)."""
    text = reply.text + " " + " ".join(json.dumps(call.get("input", {})) for call in reply.tool_uses)
    return sorted(set(SKU.findall(text)))


def split_finding(text: str) -> dict:
    """Cut a finding into its four sections. A missing section comes back empty."""
    parts = re.split(r"(?im)^[\s#*]*(cause|evidence|fix|guard)[\s*:]*$", text)
    found = {parts[i].lower(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    return {name: found.get(name, "") for name in ("cause", "evidence", "fix", "guard")}


def main() -> None:
    show.title("Lesson 12.1: One failure across agents and turns")
    job, right = INCIDENT_JOB, right_part(INCIDENT_JOB)
    shipped = config_at(len(CHANGES))            # the configuration that was live on the day
    cap, old_cap = shipped["tool_result_max_chars"], BASELINE["tool_result_max_chars"]

    # ------------------------------------------------------------------ 1 --
    show.step("1. The incident: a wrong outcome at turn 14")
    trace = run_job(job, shipped)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "incident_trace.json").write_text(json.dumps(trace, indent=1), encoding="utf-8")
    show.say(f"""
        Reported: {INCIDENT['reported']}

        The customer wrote: "{job['message']}"

        The desk answered: "{trace['outcome']['text']}"
    """)
    show.value("part that fits", f"{right} (read from the catalogue record itself)")
    # ONE RUN, FOUR THREADS. A turn is a model call; `parent` is the turn whose delegate
    # call started the thread (lesson 11.1 builds both numbers as span ids).
    def did(turn: dict) -> str:
        calls = [f"{b['name']}({b['input'].get('agent', '')})".replace("()", "")
                 for b in turn["content"] if b["type"] == "tool_use"]
        return ", ".join(calls) or ("answers the customer" if turn["agent"] == "lead" else "writes its report")

    show.table([[t["turn"], t["agent"], t["parent_turn"] or "-", t["model"], did(t)] for t in trace["turns"]],
               ["turn", "agent", "parent", "model (simulated)", "what it did"])
    show.note(f"The whole trace is in {OUTPUT / 'incident_trace.json'}. Simulated run, made-up data.")
    if judge(trace, job) != "wrong":           # only reached when the data files were edited (TRY THIS 4)
        counts = evaluate(shipped)
        raise LabError(f"With the data files as they are now this job ends '{judge(trace, job)}': there is no wrong "
                       f"outcome to trace. All 40 jobs: {counts['wrong']} wrong, {counts['escalated']} escalated, "
                       f"{counts['correct']} correct. Restore data/01_*.json to run the whole lesson.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. The naive response: fix the place where the error showed")
    # The wrong part number was WRITTEN by the quote agent and SENT by the lead,
    # so that is where a hurried team edits: (A) a warning sentence in the quote
    # agent's prompt, (B) a bigger model for the workers. Both are measured on
    # the same forty jobs. The simulated workers are fixed rules, so the outcome
    # of A and B is decided by construction. Step 4 tests whether that rule is
    # fair to a real model: one that follows its instructions cannot name a line
    # it was never shown.
    label_b = f"B: workers on {LEAD_MODEL}"
    attempts = {"as shipped": shipped,
                "A: 'double-check' in the quote prompt": dict(shipped, quote_prompt_note=True),
                label_b: dict(shipped, worker_model=LEAD_MODEL)}
    scores = {name: evaluate(cfg) for name, cfg in attempts.items()}
    show.table([[name, s["wrong"], s["escalated"], s["correct"], f"${s['cost']:.4f}"] for name, s in scores.items()],
               ["attempt (40 simulated jobs)", "wrong", "escalated", "correct", "est. cost per job"])
    base, bigger = scores["as shipped"], scores[label_b]
    show.say(f"""
        {base['wrong']} of 40 jobs end with the wrong part, before and after both changes. B costs
        {bigger['cost'] / base['cost']:.1f} times as much per job and buys nothing. Neither change was
        aimed at evidence: nobody had yet asked WHERE in the 14 turns the right part
        was lost. (Costs: list prices from lab/pricing.py on estimated tokens of the
        prompts, messages and replies. Tool definitions and thinking are left out, so a
        real bill is higher.)
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Walk back to the first wrong state")
    # We now know the right answer (the mechanic told us). So at every place in
    # the trace where a part is named, ask: does this text still hold the right
    # part? Start at the end and go back until the answer changes. That place is
    # the FIRST WRONG STATE; every wrong row after it is only a consequence.
    marks = [dict(row, state=state_of(row["text"], right)) for row in checkpoints(trace, job)]
    wrong = [m for m in marks if m["state"] == "WRONG"]
    first_wrong = wrong[0]
    before = marks[marks.index(first_wrong) - 1]
    words = {"right": "yes", "WRONG": "NO, another part", "open": "no part named yet"}
    show.table([[m["turn"], m["agent"], m["where"], words[m["state"]]] for m in reversed([before] + wrong)],
               ["turn", "agent", "place in the trace", f"still holds {right}?"])
    show.say(f"""
        {len(wrong)} places hold a wrong part. The earliest is turn {first_wrong['turn']}:
        "{first_wrong['where']}". One row earlier, the same result as the tool produced it
        still holds {right}. So the right part was lost ON A HOP, between a tool and an
        agent, {len(trace['turns']) - first_wrong['turn']} turns before anyone saw a wrong answer. That is a strong
        lead, not yet a verdict: the next steps test each suspect on its own.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Suspect 1, the model: replay the exact request")
    # THE MODEL TEST. A model is at fault at a turn when its INPUT was right and
    # its OUTPUT was wrong. So: take the request of the turn that chose the part,
    # exactly as recorded (system prompt, tools, every message), and send it
    # again. Then once more with ONE thing repaired: the cut tool result replaced
    # by the full one. If the choice follows the input, this model call did its
    # job and the fault is upstream. (How many replays make a rate: lesson 12.2.)
    # Three things make the replay a fair one:
    #   the model     the one that was recorded. Another model shows the method, but
    #                 its answer says nothing about the model under suspicion.
    #   the cut-off   the replay ends at the turn under test, so the repaired result is
    #                 the NEWEST message. A recorded Claude thread also holds thinking
    #                 blocks, and a change BEFORE one of them makes that block invalid:
    #                 depending on the model the request may fail with a 400.
    #   the ceiling   thinking is on by default on current Claude models and counts toward
    #                 max_tokens. A reply that stopped early is not a choice, so check
    #                 stop_reason before you read anything into it.
    choose_turn = next(t for t in trace["turns"] if t["agent"] == "parts" and t["turn"] > first_wrong["turn"])
    recorded_messages = trace["threads"]["parts"]["messages"][:choose_turn["messages_sent"]]
    repaired_messages = copy.deepcopy(recorded_messages)
    repaired_messages[-1]["content"][0]["content"] = before["text"]

    def scripted(request: dict) -> dict:
        # Offline, the "model" is the parts agent's own rule applied to whatever
        # the request shows it, so the scripted reply follows the input too.
        sku, _ = pick_part(text_of(request["messages"][-1]["content"]).splitlines(), job)
        return tool_call("get_part", sku=sku)

    named, stops, ceiling = {}, [], 2000
    recorded_model = choose_turn["model"] if current_provider() == "claude" else None     # None: the back end's own
    for label, messages in (("as recorded", recorded_messages), ("input repaired", repaired_messages)):
        reply = chat(messages, system=SYSTEMS["parts"], tools=PARTS_TOOLS, max_tokens=ceiling,
                     model=recorded_model, offline=scripted)
        named[label] = named_parts(reply)
        stops.append(reply.stop_reason)
        how = "calls " + " + ".join(sorted({c["name"] for c in reply.tool_uses})) if reply.tool_uses else "writes text"
        show.value(label, f"{len(text_of(messages[-1]['content']))} characters of result shown -> the reply {how} "
                          f"and names {', '.join(named[label]) or 'no part'}")
    unfinished = [stop for stop in stops if stop not in ("end_turn", "tool_use")]
    if unfinished:
        model_verdict = f"not settled: a reply did not finish (stop_reason {unfinished[0]}), so it shows no choice"
    elif right not in named["as recorded"] and right in named["input repaired"]:
        model_verdict = "cleared at this turn: the choice follows the input"
    elif right in named["as recorded"]:
        model_verdict = f"not settled: the reply named {right} without having been shown it (a guess)"
    else:
        model_verdict = f"NOT cleared on this model: it did not pick {right} even from the full list"
    show.value("verdict", model_verdict)
    show.note("A model words its reply differently each time. The test only reads which part numbers it names.")
    if not recorded_model:
        show.note(f"Recorded on {choose_turn['model']}, replayed here on {reply.model}: this run shows the method. "
                  "To clear the recorded model, replay on the recorded model.")

    # ------------------------------------------------------------------ 5 --
    show.step("5. Suspect 2, the harness: both sides of every hop")
    # THE HARNESS TEST needs two records written independently: the transcript
    # (what each model was shown) and the tool-side log (what each tool says it
    # returned). With the transcript alone, a shortened result looks like a short one.
    problems = audit_harness(trace)
    show.value("tool results checked", len(trace["tool_log"]))
    show.table([[p["turn"], p["agent"], p["tool"], p["problem"]] for p in problems],
               ["turn", "agent", "tool", "problem"])
    # A DETECTOR YOU HAVE NEVER SEEN FIRE PROVES NOTHING. So damage two copies
    # of the trace at turn 7 (two tool calls in one reply) and run the audit.
    lost, swapped = copy.deepcopy(trace), copy.deepcopy(trace)
    del lost["threads"]["booking"]["messages"][2]["content"][0]
    pair = swapped["threads"]["booking"]["messages"][2]["content"]
    pair[0]["content"], pair[1]["content"] = pair[1]["content"], pair[0]["content"]
    for label, damaged in (("one result removed", lost), ("two results swapped", swapped)):
        seen = [p["problem"].split(":")[0] for p in audit_harness(damaged) if p["turn"] == 7]
        show.value(f"damaged copy, {label}", f"the audit reports {', '.join(seen) or 'nothing'}")
    cut = next(p for p in problems if p["problem"].startswith("cut"))
    show.say(f"""
        Verdict: the harness is the first fault. At turn {cut['turn']} the model was shown
        {len(first_wrong['text'])} of the {len(before['text'])} characters the tool produced, with no marker and no
        error. Pairing is clean: no result was lost or attached to the wrong call.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Suspects 3 and 4, the tool and the data")
    # THE TOOL TEST: call the tool again with the recorded arguments against
    # the SAME data snapshot and compare with what its own log says it returned.
    # A different answer means the tool is unstable or served something stale;
    # an "Error" text that was passed on as data is a silent error.
    tools = make_tools(shipped, job)
    same = sum(sha(tools[entry["tool"]](**entry["args"])) == entry["sha"] for entry in trace["tool_log"])
    errors = sum(entry["error"] for entry in trace["tool_log"])
    show.value("tool calls re-run", f"{len(trace['tool_log'])}; same result as logged: {same}; error texts: {errors}")
    # THE DATA TEST: is the source itself right? Compare the catalogue with a
    # second source (here the suppliers' own feed) for the records on the path.
    records = {i["sku"]: dict(i, price=CATALOGUE["price_list_p2"].get(i["sku"], i["price_pence"]))
               for i in CATALOGUE["items"]}
    differs = {sku: [field for field, theirs in (("fits", feed["fits"]), ("price", feed["list_price_pence"]))
                     if records[sku][field] != theirs] for sku, feed in FEED.items()}
    on_path = [right, trace["outcome"]["sku"]]
    show.table([[sku, ", ".join(records[sku]["fits"]), "DIFFERS" if differs[sku] else "agrees"] for sku in on_path],
               ["record on the path", "fits (catalogue)", "supplier feed"])
    others = [f"{sku} ({', '.join(fields)})" for sku, fields in differs.items() if fields and sku not in on_path]
    show.value("off the path", f"{len(others)} of {len(FEED)} compared records disagree: {', '.join(others) or '-'}")
    show.note("A disagreement on a record this run never touched belongs on another list, not in this incident.")
    show.table([
        ["model", f"replay turn {choose_turn['turn']}, as recorded and repaired", model_verdict.split(":")[0]],
        ["harness", "transcript against tool-side log, every call", f"FIRST FAULT, turn {cut['turn']}: silent cut"],
        ["tool", "re-run on the same snapshot; read error texts",
         "open" if errors or same < len(trace["tool_log"]) else "cleared"],
        ["data", "catalogue against the supplier feed", "open" if any(differs[s] for s in on_path) else "cleared"],
    ], ["suspect", "test", "verdict"])

    # ------------------------------------------------------------------ 7 --
    show.step("7. The hand-off audit: what each brief dropped")
    # The cut explains why the parts agent could not SEE the right part, not why
    # a wrong part reached a customer: the parts agent's report said that its
    # part does not list the bike. Something dropped that warning. At every hop
    # between agents ask, per needed fact: did the sender know it, send it, did it arrive?
    handoffs = audit_handoffs(trace)
    show.table(handoffs, ["turn", "hop", "fact the receiver needs", "knew", "sent", "arrived", "verdict"])
    dropped = [row for row in handoffs if row[6].startswith("DROPPED")]
    drop_turn, carried = dropped[0][0] if dropped else "-", len(handoffs) - len(dropped)
    show.say(f"""
        {carried} of {len(handoffs)} needed facts were carried. The open obstacle
        was not: the lead had it in its own thread from the parts report and left it
        out of the brief at turn {drop_turn}, and out of the message to the customer. By
        the rule of step 4 this is a model-output fault (input right, output wrong),
        but a LATER one. It did not create the wrong state; it failed to stop it.
        Keep the two apart: the first wrong state gets the fix, the missed catch
        gets the guard.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. Bisect the change history")
    # "It worked two weeks ago" turns a diagnosis into a search. Release R40 was
    # good; eight changes later the incident job fails. Bisecting needs a test
    # that fails the same way every time (if yours does not: lesson 12.2). Try
    # the middle of the history, keep the half that holds the first bad change.
    show.table([[c["id"], c["day"], c["layer"], c["what"]] for c in CHANGES],
               ["change", "day", "layer", "what changed"])
    low, high, probes = 0, len(CHANGES), []
    while high - low > 1:
        middle = (low + high) // 2
        fails = judge(run_job(job, config_at(middle)), job) == "wrong"
        probes.append([len(probes) + 1, f"R40 + the first {middle} changes", "FAILS" if fails else "passes"])
        low, high = (low, middle) if fails else (middle, high)
    culprit = CHANGES[high - 1]
    show.table(probes, ["probe", "configuration", "incident job"])
    show.value("first bad change", f"{culprit['id']} ({culprit['layer']}): {culprit['what']}")
    show.value("probes used", f"{len(probes)} (about log2 of {len(CHANGES)}); one by one from c1 would take {high}")
    # TWO CHECKS BEFORE YOU CALL IT THE CAUSE.
    #   revert alone   everything as shipped, only this change undone. Must pass.
    #   apply alone    the good baseline plus only this change. If THIS passes too,
    #                  the change needs a partner: add the others one at a time.
    reverted = dict(shipped, **{culprit["key"]: config_at(high - 1)[culprit["key"]]})
    alone = dict(BASELINE, **{culprit["key"]: culprit["to"]})
    show.value("revert alone", f"{evaluate(reverted)['wrong']} of 40 wrong")
    show.value("apply alone", f"{evaluate(alone)['wrong']} of 40 wrong")
    partners = [[c["id"], c["layer"], evaluate(dict(alone, **{c["key"]: c["to"]}))["wrong"]]
                for c in CHANGES if c["id"] != culprit["id"]]
    show.table(partners, [f"R40 + {culprit['id']} + this change", "layer", "wrong of 40"])
    partner = max(partners, key=lambda row: row[2])
    # HOW LONG WOULD THE OLD CAP LAST? The catalogue grows with every refresh.
    buckets = sorted({f"{i['category']} {i['family']}" for i in CATALOGUE["items"]})
    longest = {s: max(len(make_tools(dict(BASELINE, catalogue=s), job)["search_catalogue"](b)) for b in buckets)
               for s in ("a", "b")}
    refreshes = math.ceil((old_cap - longest["b"]) / (longest["b"] - longest["a"]))
    show.say(f"""
        {culprit['id']} is harmless alone and so is {partner[0]}. With the old catalogue the longest search
        result is {longest['a']} characters, under the cap of {cap}; the new catalogue makes it
        {longest['b']}. So the bisect names the change where the failure APPEARS, not the only
        one to blame: {partner[0]} comes earlier, sits in the half that passes, and is still
        half of the cause. The partner table is what clears the rest, the move to a smaller model included.

        Undoing either of the two works today, and neither is a fix. The catalogue has to
        grow, and at the growth of the last refresh ({longest['b'] - longest['a']} characters) even the old cap of
        {old_cap} is crossed after about {refreshes} more refreshes. The cause is not the number. It is
        that the harness cuts without saying so.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. Fix and guard, measured - and how to decide next time")
    # FIX = remove the mechanism at the first wrong state. GUARD = a check that
    # catches the failure even if a cause like it returns. Measure each alone.
    paged = dict(shipped, search_page_lines=6, on_overflow="error")
    options = {"as shipped (silent cut)": shipped, f"revert {culprit['id']} only": reverted,
               "guard only: obstacle gate in the harness": dict(shipped, obstacle_gate=True),
               "loud overflow only (error, no paging)": dict(shipped, on_overflow="error"),
               "fix: tool pages + loud overflow": paged, "fix + guard": dict(paged, obstacle_gate=True)}
    results = {name: evaluate(cfg) for name, cfg in options.items()}
    show.table([[name, r["wrong"], r["escalated"], r["correct"], f"{r['calls']:.1f}", f"${r['cost']:.4f}"]
                for name, r in results.items()],
               ["configuration (40 simulated jobs)", "wrong", "escalated", "correct", "model calls", "est. cost"])
    show.say("""
        The gate alone turns every wrong answer into a call from a mechanic: safe,
        but the part was in the catalogue all along. The loud overflow alone stops
        every job, which is why it would have been noticed on the first day and not
        in the workshop. The fix keeps the cap (one runaway result still cannot fill
        a context window) at one more model call on the jobs that need a second page.
    """)
    show.table([
        ["a reply contradicts what its request held", "model", "replay as recorded, then with the input repaired"],
        ["what a tool produced is not what arrived", "harness", "length and hash on both sides of the hop"],
        ["a tool_use with no result, or with another's", "harness", "pair every id; compare with the tool-side log"],
        ["the tool's answer differs from its source", "tool", "re-run on the same snapshot; error texts; cache age"],
        ["the source itself says the wrong thing", "data", "a second source, or the record's change log"],
        ["a fact the sender knew is missing downstream", "hand-off", "knew / sent / arrived, per needed fact"],
        ["it worked before a known date", "a change", "bisect, then revert alone and apply alone"],
    ], ["what the trace shows", "suspect", "the test that settles it"])

    # ----------------------------------------------------------------- 10 --
    show.step("10. Where this evidence lives in Claude's products")
    show.note("Shapes only: nothing in this step is sent.")
    # THE REPLAY NEEDS THE WHOLE REQUEST. A Messages API conversation is
    # stateless: every request carries model, system, tools, messages and
    # settings. So the recorded body plus its `anthropic-version` and `anthropic-beta`
    # headers (beta names travel in a header, not in the body) is what you replay.
    # A model id is a pinned snapshot: its weights do not change while the id exists
    # (an alias of an older model can move). The serving infrastructure around it can
    # change, and that occasionally causes minor differences in behaviour, so note the
    # date of each replay. Keep the `request-id` response header too (`_request_id`
    # in the Python and TypeScript SDKs): support asks for it.
    replay = claude_request(recorded_messages, system=SYSTEMS["parts"], tools=PARTS_TOOLS,
                            max_tokens=ceiling, model=choose_turn["model"])
    show.data({key: value if key in ("model", "max_tokens") else f"<recorded: {len(value)} "
               f"{'characters' if isinstance(value, str) else 'items'}>" for key, value in replay.items()},
              f"turn {choose_turn['turn']} as a Claude API request, on the recorded model")
    # WHAT THE API CHECKS FOR YOU, AND WHAT IT CANNOT. Each tool_use block needs
    # one tool_result block with its id in the next user message, results before
    # any text, and the API rejects a request that leaves one out. So a LOST
    # result is loud on Claude. A CUT or MISPAIRED result is a well-formed
    # request: the API cannot know what your tool really returned. A failed tool
    # call goes back as a tool_result with `is_error: true`, never as empty data.
    show.data({
        "Messages API": {
            "replay": "the recorded request body with its anthropic-version and anthropic-beta headers, "
                      "a pinned model id, the request-id header",
            "a reply that was itself cut": "stop_reason max_tokens or model_context_window_exceeded",
            "results cleared on purpose": "context editing (beta) reports context_management.applied_edits "
                                          "with cleared_tool_uses and cleared_input_tokens"},
        "Agent SDK and Claude Code": {
            "hand-off": "down: only the Agent tool's prompt string (unless the subagent is a fork). "
                        "Up: only the subagent's final message, which the parent may summarise",
            "whose message": "messages from inside a subagent carry parent_tool_use_id",
            "a subagent's thread": "~/.claude/projects/{project}/{sessionId}/subagents/agent-{agentId}.jsonl",
            "a tool hop, produced": "PostToolUse hook input: tool_input, tool_response (the tool's own output "
                                    "object), tool_use_id",
            "a tool hop, delivered": "the tool_result in the transcript, or PostToolBatch hook input: "
                                     "tool_calls[].tool_response (not available as a Python SDK callback). Its "
                                     "shape differs from the produced side: compare content, not raw hashes",
            "the report as written": "SubagentStop hook input: agent_transcript_path, last_assistant_message. In "
                                     "auto mode a subagent may report through the SubagentHandback tool: then it is "
                                     "tool_input.message in a PostToolUse hook matched on SubagentHandback",
            "an MCP result over the limit": "a successful text result over 25,000 tokens (MAX_MCP_OUTPUT_TOKENS) or "
                                            "over 50,000 characters (that variable does not move this one) is saved "
                                            "to a file and replaced by a message that names the path, unless the "
                                            "tool declares anthropic/maxResultSizeChars. Long error text is "
                                            "shortened with a marker. Loud, not a silent cut."},
        "Managed Agents (beta)": {
            "threads": "client.beta.sessions.threads.list(session.id); parent_thread_id is null on the primary",
            "hand-off events": "agent.thread_message_sent and agent.thread_message_received, each with content",
            "bisecting configuration": "an agent's version rises with each change; a session can pin "
                                       "{'type': 'agent', 'id': '<agent id>', 'version': 1}"},
    }, "where to read each side of a hop")
    # Two cautions. A PostToolUse hook can REPLACE a tool's output (updatedToolOutput)
    # before Claude sees it, so hooks are part of the harness you audit, and a log written
    # by that hook alone holds only the produced side. And context editing clears old tool
    # results, and compaction replaces older turns with a summary, by design.

    # ----------------------------------------------------------------- 11 --
    show.step("11. Write the finding: cause, evidence, fix, guard")
    # Four parts, one question each. CAUSE: what was the first wrong state and what
    # made it? EVIDENCE: which test shows it, with numbers a reader can check? FIX:
    # what removes the mechanism? GUARD: what catches it next time, whatever the cause?
    # The model drafts it from this run's evidence; code checks the draft before a person does.
    evidence = {"first_wrong_turn": first_wrong["turn"], "produced_chars": len(before["text"]),
                "delivered_chars": len(first_wrong["text"]), "right_sku": right, "bad_change": culprit["id"],
                "old_cap": old_cap, "new_cap": cap, "partner_change": partner[0], "replay_turn": choose_turn["turn"],
                "replay_recorded": ", ".join(named["as recorded"]) or "no part",
                "replay_repaired": ", ".join(named["input repaired"]) or "no part", "probes": len(probes),
                "wrong_shipped": base["wrong"], "wrong_fixed": results["fix + guard"]["wrong"],
                "refreshes": refreshes, "drop_turn": drop_turn}
    recorded_finding = RECORDED["finding_template"].format(**evidence)
    reply = chat([{"role": "user", "content":
                   "Write the finding for this incident from the evidence below. Use exactly four headings, "
                   "each on its own line: ## Cause, ## Evidence, ## Fix, ## Guard. Two or three sentences "
                   "under each. Use only the numbers given. Blame no person.\n\n" + json.dumps(evidence, indent=1)}],
                 system="You write short, factual incident findings for a small software team.",
                 max_tokens=3000, offline=recorded_finding)
    sections = split_finding(re.sub(r"[*`,]", "", reply.text))      # tolerate bold, code marks and 1,093
    checks = {"the reply finished (end_turn)": reply.stop_reason == "end_turn",
              "all four sections present": all(sections.values()),
              "cause names the first wrong turn":
                  bool(re.search(rf"(?i)turn\W*{first_wrong['turn']}\b", sections["cause"])),
              "evidence gives both lengths": all(str(evidence[k]) in sections["evidence"]
                                                 for k in ("produced_chars", "delivered_chars")),
              "guard differs from the fix": sections["guard"] != sections["fix"]}
    passed = all(checks.values())
    if not passed:                                # show the draft that failed, so the table below can be checked
        show.note("The model drafted:")
        for line in (reply.text or "(no text)").splitlines():
            show.block({"type": "text", "text": line})
        show.note("Recorded finding, used instead:")
    for line in (reply.text if passed else recorded_finding).splitlines():
        show.block({"type": "text", "text": line})
    show.table([[name, "yes" if ok else "NO"] for name, ok in checks.items()], ["check on the draft", "passed"])
    show.note(("The draft above passed. " if passed else "The model's draft failed a check: the recorded finding is used. ")
              + "The checks are a floor: a draft with no turn and no number is an opinion. They do not prove "
              "a draft right, so a person still reads it against the evidence of steps 3 to 8.")
    # WHAT TO MEASURE IN YOUR OWN SYSTEM. The cut happened on far more runs than
    # went wrong: a counter on the hop sees the fault long before a customer does.
    to_customer = sum(1 for row in dropped if row[1].endswith("customer"))
    show.table([
        ["tool results delivered whole", f"{base['results'] - base['cut']} of {base['results']}", "alert under 100%"],
        ["runs with a cut result", f"{base['cut_runs']} of 40 ({base['wrong']} went wrong)", "it leads the complaints"],
        ["needed facts carried per hand-off", f"{carried} of {len(handoffs)}, incident run", "audit a weekly sample"],
        ["open obstacles that reach a customer", f"{to_customer}, incident run", "must be 0: gate it in code"],
        ["runs you can replay", "needs request bodies, tool log, versions", "try one before an incident"],
    ], ["measure", "here (simulated)", "use"])
    show.takeaways([
        "Walk back from the wrong outcome to the first wrong state before you change anything. "
        "The agent that wrote the wrong answer is usually passing on what it was given.",
        "Four suspects, four tests: replay the exact request (model), compare both sides of every "
        "hop (harness), re-run on the same snapshot (tool), compare with a second source (data).",
        "You can only judge a hop if both ends were recorded. Keep a tool-side log with length and "
        "hash next to the transcript, and never cut a tool result without saying so.",
        "At every hand-off ask three things per needed fact: did the sender know it, send it, and "
        "did it arrive? A report's open obstacle should be carried or stopped by code, not by hope.",
        "Bisect a change history with one deterministic failing case, then test the change both "
        "ways: reverted alone and applied alone. A change that is harmless alone has a partner.",
        "Write cause, evidence, fix and guard. The fix goes to the first wrong state; the guard "
        "goes where the failure could last have been caught."])


# TRY THIS
# --------
# 1. In step 5, damage a third copy of the trace: in the lead's thread, shorten the
#    get_customer result (one the harness did not cut) by a single character. Which of
#    the four problem kinds does the audit report? What damage gives "altered"?
# 2. In data/01_change_history.json swap the entries c3 and c5 (the cap is
#    lowered first, the catalogue grows later). Which change does the bisect
#    name now, and what do "revert alone" and "apply alone" say?
# 3. In step 9 add a configuration with search_page_lines=6 and on_overflow left at "cut". It
#    scores like the fix. What protects you on the day a page grows past the cap?
# 4. Set the "to" of c5 to 600. The lesson stops after step 1 with a count of
#    the outcomes. Why does a LOWER cap give fewer wrong answers?

if __name__ == "__main__":
    run_lesson(main)
