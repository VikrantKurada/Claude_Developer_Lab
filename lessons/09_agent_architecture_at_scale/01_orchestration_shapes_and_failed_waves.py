"""
Lesson 9.1: Orchestration shapes and failed waves - picking a hierarchy and surviving a bad worker

WHAT YOU WILL LEARN
-------------------
* How a WAVE of parallel workers behaves under a shared rate limit, and how
  to pick a concurrency limit from two numbers instead of by feel.
* That a worker can fail loudly (it crashes) or quietly (it hands back a
  confident report that is wrong), and how a check against the harness's own
  log catches the quiet kind.
* Three policies for a partly failed wave - retry the failed piece, accept
  N-1 and say so, fail the whole wave - and a rule for choosing one.
* Why two workers must never write the same file, and how giving every
  output one owner removes the problem.
* How to choose between five shapes (single agent, flat fan-out, two-level
  supervisor, pipeline, peer hand-off) from the structure of the task, and how
  to read a multi-agent trace for four typical faults.

WHY IT MATTERS
--------------
Lesson 5.3 showed one lead and three workers on a good day. In production the
wave is larger and the day is ordinary: the rate limit is shared with live
customers, one supplier portal is down, and one worker reads half a file and
reports on all of it. A lead that merges whatever came back produces a total
that looks finished and is wrong, and nobody is told. The designs in this
lesson cost a few lines of code each. They decide whether a failed piece
becomes a retry, a sentence in the report, or a silent error in a decision
about money.

HOW TO RUN
----------
    python run.py 9.1                    step 5 asks your local model; the rest is a simulator
    python run.py 9.1 --offline          everything scripted, the same output every run
    python run.py 9.1 --provider claude  step 5 makes one small Claude call

Workers, timings, token counts and the rate limit are SIMULATED from
data/01_wave.json (made-up numbers, a pretend clock). The price arithmetic
on data/01_price_lists.csv is real code.

WORDS USED
----------
wave            a group of workers started together for independent pieces.
concurrency     how many workers run at the same moment.
rate limit      the most tokens (or requests) per minute the API accepts from
                one organisation. Over it, a request is refused with HTTP 429.
headroom        what the rate limit refills per second, minus the traffic that
                is not the wave (here the service desk).
appetite        the input tokens per second that one worker uses while it runs.
partial failure some pieces of a wave succeeded and some did not.
N-1             short for "N minus the failures": use the pieces that passed
                the check and name every missing one, however many there are.
harness         the code around the model: it runs the tools and keeps its
                own log of what they did.
evidence check  comparing a report with what the harness itself recorded.
ownership       every output path has exactly one agent that may write it.
shape           who delegates to whom: the hierarchy of the agents.
thread          in Claude Managed Agents, one agent's own event stream and
                conversation inside a session.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import csv  # noqa: E402
import heapq  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402

from lab import ROOT, chat, pricing, run_lesson, show  # noqa: E402

# SOURCES (the product facts in this lesson were read from these pages)
# ---------------------------------------------------------------------
# https://code.claude.com/docs/en/sub-agents       frontmatter, depth and concurrency limits, API errors
# https://code.claude.com/docs/en/agents           the ways to run agents in parallel
# https://code.claude.com/docs/en/agent-teams      peers that message each other, file conflicts
# https://code.claude.com/docs/en/worktrees        isolation: worktree for subagents
# https://code.claude.com/docs/en/agent-sdk/subagents   AgentDefinition, parent_tool_use_id, caps
# https://platform.claude.com/docs/en/managed-agents/multiagent-orchestration   the multiagent block
# https://platform.claude.com/docs/en/managed-agents/session-threads            thread and session events
# https://platform.claude.com/docs/en/managed-agents/workflow-runs              run limits, rate-limit errors
# https://platform.claude.com/docs/en/managed-agents/events-and-streaming       idle stop reasons
# https://platform.claude.com/docs/en/managed-agents/reference                  event type tables
# https://platform.claude.com/docs/en/api/rate-limits                           429, retry-after, token bucket

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_9_1"      # files this lesson writes at run time
CONFIG = json.loads((DATA / "01_wave.json").read_text(encoding="utf-8"))

# THE MATERIAL: eight supplier price lists in one CSV (made-up prices). One
# worker gets one list. A row is: sku, old cost, new cost, units ordered a month.
PRICE_LISTS: dict[str, list[dict]] = {}
with (DATA / "01_price_lists.csv").open(encoding="utf-8", newline="") as handle:
    for row in csv.DictReader(handle):
        PRICE_LISTS.setdefault(row["supplier"], []).append(row)
SUPPLIERS = list(PRICE_LISTS)

# THE SIMULATED WORKER. It reads its list one page per model call and then
# writes a report, so a list of 42 rows is 3 reads + 1 report = 4 model calls.
# Every call re-sends the history, so the input grows by one page each time.
WORKER = CONFIG["worker"]
PAGE_ROWS = WORKER["page_rows"]
WORKER_MODEL = "claude-haiku-5-5"          # workers mostly read (lesson 5.3): smallest tier
LEAD_MODEL = "claude-opus-5-5"             # the lead in step 9's Managed Agents example
# Both ids must be rows of the lab's price table, so a renamed model fails here.
assert WORKER_MODEL in pricing.MODELS and LEAD_MODEL in pricing.MODELS

# THE SIMULATED RATE LIMIT: a token bucket (lessons 2.5 and 10.2). Tokens flow
# in at a steady rate up to a ceiling; a request takes its input tokens out, and
# is refused with 429 when the bucket holds too few. The real API limits
# requests, input tokens and output tokens per minute for each model class;
# one bucket of input tokens is enough to show the effect.
LIMITS = CONFIG["rate_limit"]
REFILL = LIMITS["input_tokens_per_minute"] / 60           # tokens per second
BUCKET = REFILL * LIMITS["burst_seconds"]                 # the most the bucket holds
# The wave does not own the limit. The service desk chats with customers on
# the same organisation limit the whole time (also simulated).
DESK = CONFIG["service_desk"]
FAULTS = CONFIG["faults"]                  # which workers misbehave, and how

LEAD_SYSTEM = ("You are the lead agent for the back office of Spoke & Sprocket, a bicycle workshop. "
               "You write short, plain reports for the owner from verified worker results. "
               "Never present a partial total as a complete one.")


def pounds(pence: int) -> str:
    return f"GBP {pence / 100:,.2f}"


def review(rows: list[dict]) -> tuple[int, int]:
    """The real work of one piece: (rows rising by more than 5%, extra pence per month)."""
    rises = sum(1 for row in rows if int(row["new_pence"]) * 100 > int(row["old_pence"]) * 105)
    extra = sum((int(row["new_pence"]) - int(row["old_pence"])) * int(row["monthly_units"]) for row in rows)
    return rises, extra


def call_sizes(rows_in_list: int) -> list[int]:
    """Input tokens of each model call a worker makes for a list of this length."""
    sizes, seen = [], 0
    while True:
        sizes.append(WORKER["base_tokens"] + seen * WORKER["tokens_per_row"])
        if seen >= rows_in_list:
            return sizes                   # the last call writes the report
        seen = min(rows_in_list, seen + PAGE_ROWS)


def call_seconds(input_tokens: int) -> float:
    return WORKER["seconds_per_call"] + input_tokens / 1000 * WORKER["seconds_per_1000_tokens"]


def tokens(*waves: dict) -> int:
    """Input plus output tokens of one or more simulated waves."""
    return sum(wave["input"] + wave["output"] for wave in waves)


def active_fault(name: str, attempt: int, faults: dict | None) -> dict:
    """The fault that hits this worker on this attempt, or {} for a clean run."""
    fault = (faults or {}).get(name, {})
    return fault if fault and attempt <= fault["fails_first_attempts"] else {}


# --------------------------------------------------------------------------- #
# The wave simulator
# --------------------------------------------------------------------------- #

def run_wave(names: list[str], *, limit: int, patient: bool, attempt: int = 1,
             faults: dict | None = None, seed: int = 7) -> dict:
    """Run one wave on a pretend clock and return what happened to each worker.

    limit    the CONCURRENCY LIMIT: at most this many workers run at once; the
             rest wait in a queue until a slot is free.
    patient  how a worker reacts to a 429. False: try again one second later.
             True: wait as long as the server said (retry-after) plus a random
             fraction of a second (jitter), so the workers do not all return at
             the same instant.
    Nothing sleeps. Events sit in a heap ordered by time, and the loop jumps
    from one event to the next (a discrete-event simulation)."""
    rng = random.Random(seed)              # a fixed seed: the same jitter on every run
    level, filled_at = BUCKET, 0.0         # the bucket starts full
    workers = {name: {"sizes": call_sizes(len(PRICE_LISTS[name])), "call": 0, "tries": 0, "r429": 0,
                      "requests": 0, "input": 0, "start": None, "end": None, "status": "queued"}
               for name in names}
    waiting, running, heap, order = list(names), 0, [], 0
    desk = {"asked": 0, "refused": 0}

    def push(when: float, kind: str, name: str) -> None:
        nonlocal order
        order += 1                         # ties in time are served in the order they were made
        heapq.heappush(heap, (when, order, kind, name))

    def take(now: float, amount: float) -> float:
        """Take tokens from the bucket. Returns 0 when granted, otherwise the
        seconds until the bucket would hold enough (the retry-after value)."""
        nonlocal level, filled_at
        level, filled_at = min(BUCKET, level + (now - filled_at) * REFILL), now
        if level >= amount:
            level -= amount
            return 0.0
        return (amount - level) / REFILL

    def start_waiting(now: float) -> None:
        nonlocal running
        while waiting and running < limit:
            name = waiting.pop(0)
            workers[name].update(start=now, status="running")
            running += 1
            push(now, "call", name)

    def finish(name: str, now: float, status: str) -> None:
        nonlocal running
        workers[name].update(end=now, status=status)
        running -= 1
        start_waiting(now)                 # a free slot goes to the next worker in the queue

    start_waiting(0.0)
    push(1.0, "desk", "")
    while heap:
        now, _, kind, name = heapq.heappop(heap)
        if kind == "desk":                 # a customer message at the service desk
            if running or waiting:
                desk["asked"] += 1
                desk["refused"] += take(now, DESK["tokens_per_request"]) > 0
                push(now + DESK["every_seconds"], "desk", "")
            continue
        worker = workers[name]
        size = worker["sizes"][worker["call"]]
        if kind == "call":                 # the worker sends its next model request
            worker["requests"] += 1
            retry_after = take(now, size)
            if retry_after == 0:
                push(now + call_seconds(size), "done", name)
                continue
            worker["r429"] += 1            # refused: the request did no work at all
            worker["tries"] += 1
            if worker["tries"] >= LIMITS["max_attempts"]:
                finish(name, now, "FAILED: rate limited, retries used up")
            else:
                push(now + (retry_after + rng.uniform(0, 1) if patient else 1.0), "call", name)
            continue
        worker["input"] += size            # kind == "done": the model call came back
        worker["call"] += 1
        worker["tries"] = 0
        fault = active_fault(name, attempt, faults)
        if fault.get("kind") == "crash" and worker["call"] == fault["at_call"]:
            finish(name, now, "FAILED: " + fault["error"])
        elif worker["call"] == len(worker["sizes"]):
            finish(name, now, "ok")
        else:
            push(now, "call", name)

    done_calls = sum(worker["call"] for worker in workers.values())
    return {"workers": workers, "seconds": max((worker["end"] for worker in workers.values()), default=0.0),
            "r429": sum(worker["r429"] for worker in workers.values()),
            "requests": sum(worker["requests"] for worker in workers.values()),
            "failed": [name for name, worker in workers.items() if worker["status"] != "ok"],
            "input": sum(worker["input"] for worker in workers.values()),
            "output": done_calls * WORKER["output_tokens_per_call"], "desk": desk}


def do_piece(name: str, attempt: int, faults: dict | None) -> dict:
    """What a worker that finished hands back, and what the HARNESS saw it do.

    `report` is the worker's own words. `rows_served` is not: the harness
    counted the rows its read tool really handed to this worker. The two can
    disagree, and step 4 is about the case where they do."""
    rows, fault = PRICE_LISTS[name], active_fault(name, attempt, faults)
    pages = [rows[start:start + PAGE_ROWS] for start in range(0, len(rows), PAGE_ROWS)]
    served = [row for number, page in enumerate(pages, 1) for row in page
              if not (fault.get("kind") == "lost_page" and number == fault["page"])]
    rises, extra = review(served)
    return {"supplier": name, "rises": rises, "extra_pence": extra, "rows_served": len(served),
            "report": f"All {len(rows)} rows checked. {rises} rise by more than 5%. Extra cost {pounds(extra)} a month."}


def verified(piece: dict) -> bool:
    """THE EVIDENCE CHECK. A report is accepted only when the harness's own
    log shows the work behind it: every row of the list was served."""
    return piece["rows_served"] == len(PRICE_LISTS[piece["supplier"]])


def collect(wave: dict, attempt: int, faults: dict | None) -> tuple[dict, dict]:
    """Split a finished wave into (accepted pieces, {supplier: why it is missing})."""
    accepted, missing = {}, {}
    for name, worker in wave["workers"].items():
        if worker["status"] != "ok":
            missing[name] = worker["status"].removeprefix("FAILED: ")
            continue
        piece = do_piece(name, attempt, faults)
        if verified(piece):
            accepted[name] = piece
        else:
            missing[name] = (f"report rejected: it claims all {len(PRICE_LISTS[name])} rows, "
                             f"the harness served {piece['rows_served']}")
    return accepted, missing


# --------------------------------------------------------------------------- #
# Decisions written as code
# --------------------------------------------------------------------------- #

def pick_policy(card: dict) -> tuple[str, str]:
    """What to do with a partly failed wave. The first question is what a
    PARTIAL result would do to the reader, not how cheap a retry is."""
    if card["partial_is_harmful"]:
        return "retry once, then FAIL THE WAVE", "7 of 8 done leaves the whole inconsistent"
    if card["pieces_overlap"]:
        return "ACCEPT N-1 and say so", "sources overlap: one gap rarely changes the answer"
    return "RETRY ONCE, then accept N-1 and say so", "pieces add up, and a gap can be named"


def pick_shape(card: dict, fan_out_cap: int) -> tuple[str, str]:
    """Choose a hierarchy from the structure of the task. Order matters: the
    cheap shapes are tried first and each later shape needs a reason."""
    if card["owner_changes"]:
        # The conversation itself moves to another specialist, who then talks
        # to the customer directly. Nobody merges anything.
        return "peer hand-off", "the customer continues with another specialist"
    if card["ordered"]:
        if card["handoff_complete"] and not card["lead_needs_working"]:
            return "pipeline", "fixed order; each stage passes on a complete record"
        return "single agent", "each step needs what the last one SAW (lesson 5.3)"
    if card["pieces"] <= 1 or not card["independent"] or card["lead_needs_working"]:
        return "single agent", "nothing to run side by side"
    if card["pieces"] <= fan_out_cap:
        return "flat fan-out", f"independent pieces; {card['pieces']} reports fit one lead"
    groups = -(-card["pieces"] // fan_out_cap)      # division rounded up
    return "two-level supervisor", f"over the cap of {fan_out_cap}: {groups} sub-leads, or a script"


def diagnose(events: list[dict], depth_cap: int = 1) -> list[tuple[str, str, str]]:
    """Read one multi-agent trace and return (fault, evidence, fix) for each
    fault found. Plain code over the trace: no model, so it can run on every run.

    depth_cap is the number of layers allowed below the lead. 1 is the flat
    fan-out of this lesson: workers do not delegate (the same number as the
    spawn-depth setting in step 9). A two-level supervisor needs 2."""
    found = []
    request = next(event for event in events if event["type"] == "request")
    briefs = [event for event in events if event["type"] == "brief"]
    reports = {event["from"]: event for event in events if event["type"] == "report"}
    answer = next((event["text"] for event in events if event["type"] == "answer"), "")
    # 1. LOST BRIEF DETAIL: a requirement of the user that a brief does not carry.
    for brief in briefs:
        lost = [term for term in request["must_carry"] if term.lower() not in brief["text"].lower()]
        if lost:
            found.append(("lost brief detail", f"brief to {brief['to']} lacks {lost}",
                          "build briefs from a template that always carries the user's constraints"))
    # 2. DUPLICATED WORK: the same piece handed out more than once.
    owners: dict[str, list[str]] = {}
    for brief in briefs:
        owners.setdefault(brief["piece"], []).append(brief["to"])
    for piece, agents in owners.items():
        if len(agents) > 1:
            wasted = sum(reports[agent]["tokens"] for agent in agents[1:] if agent in reports)
            found.append(("duplicated work", f"'{piece}' went to {agents}: {wasted} tokens repeated",
                          "keep a ledger of pieces; refuse a brief for a piece that is already out"))
    # 3. RUNAWAY DELEGATION: follow the chain of who briefed whom.
    parent = {brief["to"]: brief["from"] for brief in briefs}
    role = {brief["to"]: brief["role"] for brief in briefs}
    for agent in parent:
        chain = [agent]
        while chain[-1] in parent:
            chain.append(parent[chain[-1]])
        depth = len(chain) - 1                        # the lead is depth 0
        roles = [role[link] for link in chain if link in role]
        if depth > depth_cap and agent not in parent.values():      # report the deepest agent only
            loop = ", roles repeat (a loop)" if len(set(roles)) < len(roles) else ""
            spent = sum(report["tokens"] for report in reports.values())
            found.append(("runaway delegation", f"depth {depth} > cap {depth_cap}{loop}: {spent} tokens",
                          "cap the depth in the harness; give workers no delegate tool"))
    # 4. CONTRADICTORY WORKERS: two reports state the same thing differently.
    claims: dict[str, dict[str, str]] = {}
    for agent, report in reports.items():
        for key, value in report["claims"].items():
            claims.setdefault(key, {})[agent] = value
    for key, values in claims.items():
        if len(set(values.values())) > 1:
            told = "says so" if "disagree" in answer.lower() else "picked one silently"
            found.append(("contradictory workers", f"'{key}': {values}; the lead {told}",
                          "compare claims in code before the merge; surface or re-check a conflict"))
    return found


# The documentation lists session_thread_id on session.thread_created and shows
# it on a cross-posted session.thread_status_idle. This example ASSUMES the
# other status events carry it too. Check a real stream before relying on it.
def read_primary_stream(events: list[dict]) -> tuple[dict, bool]:
    """Fold a Managed Agents primary-thread stream into one row per child
    thread, and say whether the SESSION (not just a thread) is finished."""
    threads: dict[str, dict] = {}
    session_done = False
    for event in events:
        kind = event["type"]
        if kind == "session.thread_created":
            threads[event["session_thread_id"]] = {"agent": event["agent_name"], "last": "created", "report": False}
        # The primary thread reports its own status on this stream too. Only
        # threads seen in session.thread_created are workers: skip the rest.
        elif kind.startswith("session.thread_status_") and event.get("session_thread_id") in threads:
            threads[event["session_thread_id"]]["last"] = kind.removeprefix("session.thread_status_")
        elif kind == "agent.thread_message_received" and event.get("from_session_thread_id") in threads:
            threads[event["from_session_thread_id"]]["report"] = True
        elif kind in ("session.status_running", "session.status_idle"):
            session_done = kind == "session.status_idle" and event["stop_reason"]["type"] == "end_turn"
    return threads, session_done


def main() -> None:
    show.title("Lesson 9.1: Orchestration shapes and failed waves")
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)              # every run starts from an empty output folder
    OUTPUT.mkdir(parents=True)

    # ------------------------------------------------------------------ 1 --
    show.step("1. The job: eight price lists, one total")
    show.say(CONFIG["request"])
    # THE TRUTH, computed by plain code from the CSV. Every design below is
    # judged against it, so a wrong total cannot hide behind fluent wording.
    truth = {name: review(rows) for name, rows in PRICE_LISTS.items()}
    truth_total = sum(extra for _, extra in truth.values())
    all_rows = sum(len(rows) for rows in PRICE_LISTS.values())
    show.table([[name, len(PRICE_LISTS[name]), len(call_sizes(len(PRICE_LISTS[name]))),
                 sum(call_sizes(len(PRICE_LISTS[name]))), truth[name][0], pounds(truth[name][1])]
                for name in SUPPLIERS],
               ["price list", "rows", "model calls", "input tokens", "rises > 5%", "extra per month"])
    show.value("true total", f"{pounds(truth_total)} a month ({all_rows} rows)")
    # THE SIMPLEST SHAPE FIRST: one agent reads all eight lists in one window.
    # Its history never shrinks, so every later call pays for every earlier page.
    single_sizes = call_sizes(all_rows)
    in_a_row = run_wave(SUPPLIERS, limit=1, patient=True)
    print()
    show.table([["one agent, one window", len(single_sizes), sum(single_sizes),
                 f"{sum(call_seconds(size) for size in single_sizes):.0f}"],
                ["eight workers, one after another", in_a_row["requests"], in_a_row["input"],
                 f"{in_a_row['seconds']:.0f}"]],
               ["design (simulated)", "model calls", "input tokens", "seconds"])
    show.say(f"""
        The pieces are independent: no list needs another list. So the work splits
        cleanly, and here the split is also cheaper in tokens ({in_a_row['input']} against
        {sum(single_sizes)}), because no worker drags the other seven lists through its
        window. One after another it is not faster. The reason to run a wave is the
        clock. The rest of the lesson is about what a wave meets on the way.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The naive wave: start everyone, retry at once")
    # FLAT FAN-OUT with no limit: all eight workers start in the same second.
    # A worker that gets a 429 waits one second and tries again.
    naive = run_wave(SUPPLIERS, limit=len(SUPPLIERS), patient=False)
    show.value("simulated rate limit", f"{LIMITS['input_tokens_per_minute']:,} input tokens a minute "
               f"({REFILL:.0f} a second), shared with the service desk")
    show.table([[name, f"{worker['call']} of {len(worker['sizes'])}", worker["r429"], f"{worker['end']:.1f}",
                 worker["status"]] for name, worker in naive["workers"].items()],
               ["worker", "calls done", "429s", "ended at (s)", "status"])
    show.value("requests refused", f"{naive['r429']} of {naive['requests']} sent")
    show.value("workers lost", f"{len(naive['failed'])} of {len(SUPPLIERS)}: {', '.join(naive['failed']) or 'none'}")
    show.say(f"""
        Eight workers ask for tokens faster than the bucket refills. The refused
        workers come back one second later, together, and are refused again. After
        {LIMITS['max_attempts']} refusals in a row a worker gives up. Nothing was wrong with
        the lists or the workers: the wave failed because of how it was started.
        Which workers are lost depends on who asked at the wrong instant, not on
        which list matters most.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. A concurrency limit and a patient retry")
    # TWO CHANGES. (a) PATIENT RETRY: when a 429 carries a retry-after header,
    # wait that many seconds, plus jitter (lesson 2.5). (b) A CONCURRENCY LIMIT:
    # only `limit` workers run at once. Sweep the limit and watch for the point
    # where refusals start (the knee of the table).
    sweep = {limit: run_wave(SUPPLIERS, limit=limit, patient=True) for limit in (1, 2, 3, 4, 6, 8)}
    show.table([[limit, f"{len(SUPPLIERS) - len(wave['failed'])} of {len(SUPPLIERS)}", f"{wave['seconds']:.0f}",
                 wave["r429"], f"{wave['desk']['refused']} of {wave['desk']['asked']}"]
                for limit, wave in sweep.items()],
               ["limit", "workers finished", "seconds", "429s", "desk requests refused"])
    # THE BREAK-EVEN, from two numbers you can measure in your own system:
    #   headroom  = what the bucket refills per second, minus other traffic
    #   appetite  = input tokens one worker uses per second while it runs
    # More workers than headroom / appetite go faster only by running the bucket
    # dry (it starts full: the burst allowance). They turn requests into 429s,
    # take tokens from the customers on the same limit and, past a point, lose
    # workers.
    # (On the real API, input tokens read from the prompt cache do not count
    # toward the default input-token limit, so a cached shared prefix shrinks
    # every worker's appetite: lessons 1.7 and 10.2.)
    appetite = sum(sum(call_sizes(len(rows))) / sum(call_seconds(size) for size in call_sizes(len(rows)))
                   for rows in PRICE_LISTS.values()) / len(PRICE_LISTS)
    headroom = REFILL - DESK["tokens_per_request"] / DESK["every_seconds"]
    limit = max(1, int(headroom / appetite))
    print()
    show.value("headroom", f"{headroom:.0f} tokens a second ({REFILL:.0f} refill - "
               f"{REFILL - headroom:.0f} service desk)")
    show.value("one worker's appetite", f"{appetite:.0f} tokens a second (average of the eight)")
    show.value("sustainable workers", f"{headroom / appetite:.1f} -> concurrency limit {limit}")
    chosen = sweep.get(limit) or run_wave(SUPPLIERS, limit=limit, patient=True)
    two, three, four, eight = sweep[2], sweep[3], sweep[4], sweep[8]
    desk_refused = three["desk"]["refused"]
    show.say(f"""
        Patience alone is not enough: with all 8 at once the wave still has
        {eight['r429']} requests refused and loses {len(eight['failed'])} worker(s). (A wave that loses
        workers ends sooner, so read "seconds" together with "workers finished".)
        Read the table for the point where refusals start (the knee). At 2 workers
        the wave takes {two['seconds']:.0f} seconds with {two['r429']} refusals. At 3 it takes
        {three['seconds']:.0f} seconds with {three['r429']} refusals, and {desk_refused} customer request(s) are refused at the desk.
        At 4 it takes {four['seconds']:.0f} seconds with {four['r429']} refusals.
        The sustainable number is the largest limit that takes nothing from the
        customers. Above it you buy seconds with refused requests, and soon with
        lost workers. With a limit of {limit} the wave takes {chosen['seconds']:.0f} seconds, against
        {in_a_row['seconds']:.0f} one after another, with {chosen['r429']} refusals. The next steps use it.
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. A bad worker: one crash, one confident wrong report")
    show.data(FAULTS, "faults planted in this wave (data/01_wave.json)")
    wave1 = run_wave(SUPPLIERS, limit=limit, patient=True, faults=FAULTS)
    returned = {name: do_piece(name, 1, FAULTS) for name in SUPPLIERS if name not in wave1["failed"]}
    for name in SUPPLIERS:
        piece = returned.get(name)
        print(f"    {name:<18} " + (piece["report"] if piece else wave1["workers"][name]["status"]))
    print()
    show.table([[name, f"{piece['rows_served']} of {len(PRICE_LISTS[name])}", "accept" if verified(piece) else "REJECT"]
                for name, piece in returned.items()],
               ["report from", "rows served (harness log)", "evidence check"])
    # THE NAIVE LEAD merges every report that arrived and calls the sum the total.
    naive_total = sum(piece["extra_pence"] for piece in returned.values())
    show.value("naive merge", f"{pounds(naive_total)} from {len(returned)} reports, presented as the total")
    show.value("true total", f"{pounds(truth_total)}: the naive total is {pounds(truth_total - naive_total)} short")
    accepted1, missing1 = collect(wave1, 1, FAULTS)
    show.say(f"""
        Two different failures. The crash is LOUD: the worker ended with an error
        and the lead can see that a piece is missing. The other is QUIET: one read
        failed, the worker carried on, and its report says "All rows checked" in
        the same calm voice as the honest ones. No amount of reading the report
        reveals it. The evidence check does not read the report. It compares the
        rows the harness's own tool served with the rows in the list, and rejects
        {len(missing1) - len(wave1['failed'])} report(s). Design every report so that its key claim can be checked
        against something the harness recorded itself: rows read, files touched,
        tests run, the id of the record written.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Three policies for a partly failed wave")
    # The wave came back with gaps. There are three honest things to do, and
    # one dishonest one (the first row: the naive merge of step 4).
    # "ACCEPT N-1" means: use the pieces that passed the check and name each
    # missing piece. The name stands for "N minus the failures": here two of
    # the eight are missing, so the row holds six lists.
    wave2 = run_wave(list(missing1), limit=limit, patient=True, attempt=2, faults=FAULTS)
    accepted2, missing2 = collect(wave2, 2, FAULTS)
    final = dict(accepted1, **accepted2)

    def total_of(pieces: dict) -> int:
        return sum(piece["extra_pence"] for piece in pieces.values())

    show.table([
        ["merge what came back", len(returned), pounds(truth_total - naive_total),
         tokens(wave1), f"{wave1['seconds']:.0f}", "no"],
        ["fail the wave", 0, "no total", tokens(wave1), f"{wave1['seconds']:.0f}", "yes: no result"],
        ["accept N-1 and say so", len(accepted1), pounds(truth_total - total_of(accepted1)),
         tokens(wave1), f"{wave1['seconds']:.0f}", f"yes: {len(missing1)} gap(s) named"],
        ["retry failed once, then say so", len(final), pounds(truth_total - total_of(final)),
         tokens(wave1, wave2), f"{wave1['seconds'] + wave2['seconds']:.0f}", f"yes: {len(missing2)} gap(s) named"],
    ], ["policy", "lists in total", "short of truth", "tokens", "seconds", "reader told?"])
    retry_usd = pricing.cost_usd(WORKER_MODEL, input_tokens=wave2["input"], output_tokens=wave2["output"],
                                 long_prompt=False)      # a sum of short requests is not a long prompt
    show.value("the retry", f"{tokens(wave2)} tokens (${retry_usd:.4f} at {WORKER_MODEL} list price), "
               f"{wave2['seconds']:.0f} s, recovered {len(accepted2)} of {len(missing1)} pieces")
    for name, why in missing2.items():
        show.note(f"still missing after the retry: {name} ({why})")
    if total_of(accepted1) < naive_total:
        show.say("""
            Read the first and third rows together. The honest N-1 total is further
            from the truth than the naive merge, and it is the better report: the
            reader knows which lists to add. The naive total is closer and worthless,
            because nobody knows that it is wrong, or by how much.
        """)
    # RETRY ONLY THE FAILED PIECE, and only once. The other workers' results are
    # kept: a retry of the whole wave would pay for all eight again. One retry
    # cures what was transient (a 429, a timeout, a lost page). A piece that
    # fails twice the same way will probably fail a third time: stop and report.
    print()
    show.table([[card["job"], *pick_policy(card)] for card in CONFIG["policy_cards"]],
               ["job", "policy", "why"])

    # "AND SAY SO" must not depend on the lead remembering. A MODEL writes the
    # report for the owner; CODE checks that every missing list is named in it,
    # and adds the coverage line itself when one is not. The check looks for the
    # supplier's name in a plain form (see `plain` below). When it is unsure it
    # adds the line: saying a gap twice is the safe mistake.
    largest = max(final.values(), key=lambda piece: piece["extra_pence"],
                  default={"supplier": "No list", "extra_pence": 0})
    facts = "\n".join(f"- {name}: {piece['rises']} rows rise over 5%, extra {pounds(piece['extra_pence'])} a month"
                      for name, piece in final.items())
    prompt = (f"{CONFIG['request']}\n\nVerified worker results ({len(final)} of {len(SUPPLIERS)} lists):\n{facts}\n"
              f"Sum of the verified lists: {pounds(total_of(final))} a month.\n"
              f"Lists NOT covered: {', '.join(missing2) or 'none'}.\n\n"
              "Write the report for the workshop owner in at most four sentences. Give the total and "
              "say plainly which lists are not in it.")
    # Offline, the scripted lead leaves the missing name out on purpose, so
    # that you can watch the check work. A real model may well include it.
    scripted = (f"The price review found an extra cost of {pounds(total_of(final))} a month across the supplier "
                f"lists. {largest['supplier']} is the largest single increase at {pounds(largest['extra_pence'])}. "
                "I suggest we raise shelf prices on the affected lines before the new costs apply.")
    print()
    reply = chat([{"role": "user", "content": prompt}], system=LEAD_SYSTEM, max_tokens=300, offline=scripted)
    show.reply(reply, label="the lead's report")
    report = reply.text.strip() if reply.stop_reason == "end_turn" else ""
    if not report:                         # cut off, refused or empty: fall back to code
        report = f"Extra cost of the verified lists: {pounds(total_of(final))} a month."
        show.note(f"The model gave no usable report (stop_reason={reply.stop_reason}); the harness wrote one line.")

    def plain(text: str) -> str:
        """Lower case, "&" as "and", single spaces: "Lumen and Bell" is "Lumen & Bell"."""
        return " ".join(text.lower().replace("&", " and ").split())

    unnamed = [name for name in missing2 if plain(name) not in plain(report)]
    show.value("coverage check", f"{len(missing2)} list(s) missing, {len(unnamed)} of them not named in the report")
    if unnamed:
        report += (f"\nCOVERAGE (added by the harness): {len(final)} of {len(SUPPLIERS)} lists. Not included: "
                   + "; ".join(f"{name} ({missing2[name]})" for name in unnamed) + ". The total is a lower bound.")
    (OUTPUT / "wave_report.txt").write_text(report + "\n", encoding="utf-8")
    print("  The report that goes out (saved as .lab_output/lesson_9_1/wave_report.txt):")
    for line in report.splitlines():
        show.block({"type": "text", "text": line})

    # ------------------------------------------------------------------ 6 --
    show.step("6. Two workers, one file")
    # A tempting design: every worker appends its section to one shared file.
    # Appending is really three steps: read the file, add a section, write it
    # all back. When two workers overlap, the second write is built on a copy
    # that lacks the first worker's section, and the first section is gone.
    # No error is raised anywhere. Timings come from the wave of step 4.
    finished = [(name, wave1["workers"][name]["end"]) for name in accepted1]
    steps = sorted([(end - WORKER["write_seconds"], 1, name) for name, end in finished]
                   + [(end, 0, name) for name, end in finished])      # at the same instant, writes go first
    shared = OUTPUT / "naive" / "price_review.md"
    shared.parent.mkdir()
    shared.write_text("# Price review\n", encoding="utf-8")
    copies: dict[str, str] = {}
    for _, is_read, name in steps:
        if is_read:
            copies[name] = shared.read_text(encoding="utf-8")
        else:
            shared.write_text(copies[name] + f"## {name}\n{accepted1[name]['report']}\n", encoding="utf-8")
    kept = [line[3:] for line in shared.read_text(encoding="utf-8").splitlines() if line.startswith("## ")]
    lost = [name for name in accepted1 if name not in kept]
    show.value("sections written", f"{len(accepted1)} (every write succeeded)")
    show.value("sections in the file", f"{len(kept)}: {', '.join(kept)}")
    show.value("lost without an error", ", ".join(lost) or "none")
    if not lost:
        show.note("No two writes overlapped in this run. That is luck, not safety: the race needs "
                  "only two workers that finish within write_seconds of each other.")

    # THE FIX: OWNERSHIP. Every path has exactly one owner. A worker owns its own
    # section file and nothing else; only the lead may write the merged file,
    # and it writes it once, in a fixed order. The guard below is the rule; the
    # sentence "write only your own file" in a brief is only a request.
    owner = {f"sections/{number:02d}.md": name for number, name in enumerate(SUPPLIERS, 1)}
    owner["price_review.md"] = "lead"
    owned = OUTPUT / "owned"
    refused = []

    def guarded_write(agent: str, path: str, text: str) -> None:
        if owner.get(path) != agent:
            refused.append(f"{agent} -> {path} (owner: {owner.get(path, 'nobody')})")
            return
        (owned / path).parent.mkdir(parents=True, exist_ok=True)
        (owned / path).write_text(text, encoding="utf-8")

    for path, name in owner.items():
        if name in accepted1:
            guarded_write(name, path, f"## {name}\n{accepted1[name]['report']}\n")
    guarded_write(SUPPLIERS[0], "price_review.md", "## overwritten\n")      # a worker oversteps: refused
    sections = [(owned / path).read_text(encoding="utf-8") for path in sorted(owner)
                if path != "price_review.md" and (owned / path).exists()]
    guarded_write("lead", "price_review.md", "# Price review\n" + "".join(sections))
    merged = [line for line in (owned / "price_review.md").read_text(encoding="utf-8").splitlines()
              if line.startswith("## ")]
    show.value("one owner per path", f"{len(merged)} of {len(accepted1)} sections in the merged file")
    show.value("writes refused", "; ".join(refused))
    show.note("A lock or an append-only log also protects ONE file. Ownership needs no waiting, "
              "keeps each piece checkable on its own, and tells you who wrote every line.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Which shape for which task")
    # FIVE SHAPES. A shape is chosen from the task, never from a diagram you like:
    #   single agent          one loop, one window. The default.
    #   flat fan-out          one lead, N workers, one level. Independent pieces.
    #   two-level supervisor  a lead, sub-leads, workers. For more reports than
    #                         one lead can read; each level merges and checks.
    #   pipeline              fixed stages in a fixed order; CODE moves the record.
    #   peer hand-off         control of one conversation passes to another agent,
    #                         with a written summary so the customer is not asked twice.
    # THE BREAK-EVEN between flat and two-level is the lead's window: how many
    # reports fit in the room you allow for them.
    lead = CONFIG["lead"]
    fan_out_cap = lead["report_budget_tokens"] // lead["report_tokens"]
    show.value("flat fan-out holds", f"{fan_out_cap} workers ({lead['report_budget_tokens']} tokens for reports / "
               f"{lead['report_tokens']} per report)")
    show.table([[card["task"], *pick_shape(card, fan_out_cap)] for card in CONFIG["shape_cards"]],
               ["task", "shape", "why"])
    # What a level costs: every extra level is one more summary between the
    # facts and the answer (detail is lost at each one, lesson 5.3) and one more
    # place where a failure can be swallowed. So a sub-lead must pass on its own
    # coverage line ("28 of 30 pieces, missing: ..."). And whatever the shape,
    # the rule of step 6 holds: one writer per output.

    # ------------------------------------------------------------------ 8 --
    show.step("8. Reading a multi-agent trace: four faults")
    # Five recorded runs (data/01_traces.jsonl, illustrative). One is clean. A
    # trace of a multi-agent run needs, for every agent: who briefed it, with
    # what text, for which piece, and what it claimed. With those four fields
    # the faults below are found by code, not by reading transcripts.
    runs: dict[str, list[dict]] = {}
    for line in (DATA / "01_traces.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            event = json.loads(line)
            runs.setdefault(event["run"], []).append(event)
    fixes: dict[str, str] = {}
    rows = []
    for run_id, events in runs.items():
        findings = diagnose(events)
        for fault, evidence, fix in findings:
            rows.append([run_id, fault, evidence])
            fixes[fault] = fix
        if not findings:
            briefs = sum(1 for event in events if event["type"] == "brief")
            rows.append([run_id, "none found", f"{briefs} briefs and their reports checked"])
    show.table(rows, ["run", "fault", "evidence in the trace"])
    print()
    show.table([[fault, fix] for fault, fix in fixes.items()], ["fault", "the fix, in code"])
    show.say("""
        Run E is the dangerous one. Both workers were right: one counted the
        workshop's own shelf, the other asked the supplier. The reports used the
        same words for different things, and the lead promised a customer a date
        on the larger number. A report format that names the source of every
        figure turns this contradiction into two facts.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. The same ideas in Claude's products")
    show.note("Shapes only. Nothing in this step is sent or started.")
    # (a) CLAUDE CODE AND THE AGENT SDK. A worker is a subagent: a Markdown file
    # in .claude/agents/ (or an AgentDefinition in the SDK; lessons 5.4 and 6.6).
    #   maxTurns              a turn cap; at the cap the output comes back marked
    #                         as partial
    #   isolation: worktree   the subagent works in a temporary git worktree, its
    #                         own copy of the repository: step 6 for code edits
    # The caps are environment variables read by the runtime:
    #   CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS  default: at least 20 at once. At the
    #       limit the Agent tool fails with "Concurrent subagent limit reached".
    #   CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH  default: 3 layers below the main
    #       conversation. "1" turns nesting off.
    # Both variables need Claude Code v2.1.217 or later. The "partial" marking
    # of maxTurns needs v2.1.246 or later.
    # A WORKER THAT ENDS ON AN API ERROR does not reach the lead as a normal
    # report. A foreground subagent cut off by a rate limit, overload or server
    # error returns its partial text with a note that it did not finish, or
    # fails with "Agent terminated early due to an API error"; a background one
    # is marked failed and the lead gets a message naming the API error.
    # In the SDK's message stream, messages from inside a subagent carry
    # parent_tool_use_id, which is how a trace like step 8's is attributed.
    show.data({
        ".claude/agents/price-list-reader.md (front matter)": {
            "name": "price-list-reader",
            "description": "Reads ONE supplier price list and reports rises and extra monthly cost.",
            "tools": "Read, Grep, Write", "model": "haiku", "maxTurns": 8, "isolation": "worktree"},
        "settings.json": {"env": {"CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS": str(limit),
                                  "CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH": "1"}},
    }, "Claude Code: the worker and the caps of this lesson")
    # PEERS exist in Claude Code as agent teams (experimental, off by default,
    # CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS=1): teammates message each other
    # directly and share a task list. The documentation's advice is step 6: two
    # teammates editing one file overwrite each other, so each teammate owns a
    # different set of files.

    # (b) CLAUDE MANAGED AGENTS (beta header managed-agents-2026-04-01). The
    # roster is the `multiagent` block of the lead's agent definition: the lead
    # coordinates, and the agents it may call are listed by id. (A second block
    # type, "coordinator", delegates to listed agents only. The type below adds
    # agents the lead defines itself and workflow runs, both ON by default, so
    # this example switches them off.)
    #   one level     a listed agent must not have a multiagent block itself
    #   20 agents     at most 20 entries in one predefined_agents list
    #   25 threads    at most 25 child threads at a time, idle ones included
    #                 until you archive them (a workflow run's threads do not count)
    #   shared files  all agents share ONE sandbox and file system: nothing
    #                 isolates their writes, so briefs must carry output paths
    #   follow-up     a child thread keeps its history, so the lead can retry a
    #                 piece with a follow-up message to the same thread, unless
    #                 the thread has terminated (it then accepts no input)
    # For more pieces than that the documented route is a WORKFLOW RUN: the lead
    # writes a program and the server runs its agents in phases, so a script and
    # not a second level of agents holds the plan (documented as 64 threads
    # working at once in a run, a number the API does not guarantee).
    print()
    show.data({"name": "Price review lead", "model": LEAD_MODEL,
               "system": "Hand each price list to the price-list reader. Tell it the output path it owns. "
                         "If a reader fails, list that supplier as not covered.",
               "tools": [{"type": "agent_toolset_20260401"}],
               "multiagent": {"type": "multiagent_20261001",
                              "subagents": {"type": "enabled", "inline_agents": {"type": "disabled"},
                                            "predefined_agents": [{"type": "agent", "id": "<id of the reader agent>"}]},
                              "workflows": {"type": "disabled"}}},
              "Managed Agents: the body of POST /v1/agents for the lead (type multiagent_20261001, not sent)")
    # THREAD EVENTS AGAINST SESSION EVENTS. Each agent works in its own THREAD.
    # The session-level stream is the PRIMARY THREAD: a condensed view. For a
    # child it shows the lifecycle:
    #   session.thread_created, session.thread_status_running,
    #   session.thread_status_idle (with a stop_reason), session.thread_status_terminated
    # and the messages between lead and child:
    #   agent.thread_message_sent, agent.thread_message_received
    # (session.thread_status_rescheduled also exists: a thread hit a transient
    # error and the server is retrying it.) The child's own tool calls are on
    # its own stream: /v1/sessions/{session_id}/threads/{thread_id}/stream
    # The trap: session.thread_status_idle means ONE worker stopped. The session
    # is idle only when no thread is running (session.status_idle + stop_reason).
    # A child's request for tool approval is cross-posted to the primary thread
    # with its session_thread_id; lesson 9.2 builds the queue that answers those.
    threads, session_done = read_primary_stream(CONFIG["recorded_primary_stream"])
    print()
    print("  RECORDED EXAMPLE (illustrative, not a measurement): a primary-thread stream, folded per thread")
    show.table([[thread_id, row["agent"], row["last"], "yes" if row["report"] else "NO"]
                for thread_id, row in threads.items()],
               ["session_thread_id", "agent_name", "last thread status", "report received"])
    silent = [thread_id for thread_id, row in threads.items() if not row["report"]]
    show.value("session finished", f"{session_done} (session.status_idle with stop_reason end_turn)")
    show.value("pieces without a report", f"{len(silent)} of {len(threads)}: {', '.join(silent)}")
    show.say("""
        In this illustrative stream the session ended its turn and one piece has no
        report. The documentation does not say what the lead is told when a child
        thread terminates on an error, so do not rely on the lead to notice: count
        the reports against the threads that were created, and never read "session
        idle" as "wave complete". To learn why a thread stopped, list that thread's
        own events.
        For a workflow run the documentation describes a rate-limited or overloaded
        model request there as a session.error whose retry_status says whether the
        server is still retrying or has given up.
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. What to measure in your own system")
    # The numbers of this run, as the columns a wave log should have. Each has
    # a reading that should make you look, taken from the steps above.
    slowest = max(worker["end"] - worker["start"] for worker in wave1["workers"].values())
    trace_d = next((evidence for _, fault, evidence in rows if fault == "runaway delegation"), "not found")
    show.table([
        ["pieces verified / planned", f"{len(final)} of {len(SUPPLIERS)}", "below 100%: is the gap named in the output?"],
        ["reports rejected by the evidence check", f"{len(missing1) - len(wave1['failed'])} of {len(returned)}",
         "any: a quiet failure got as far as a report"],
        ["429s per 100 requests", f"{100 * wave1['r429'] / wave1['requests']:.0f} (naive wave: "
         f"{100 * naive['r429'] / naive['requests']:.0f})", "rising: the limit is above headroom / appetite"],
        ["wave seconds / slowest worker", f"{wave1['seconds']:.0f} / {slowest:.0f}",
         "far above 1: the queue, not the work, sets the time"],
        ["tokens per verified piece", tokens(wave1, wave2) // max(1, len(final)), "jumps: retries or duplicated pieces"],
        ["writes refused by the owner guard", len(refused), "any: a brief did not name the output path"],
        ["sections lost in a shared file", f"{len(lost)} (shared) / 0 (owned)", "invisible unless you count"],
        ["delegation depth (run D)", trace_d.split(":")[0], "above the cap: the cap lives only in a prompt"],
    ], ["measure", "this run (simulated)", "look when"])

    show.takeaways([
        "Choose the concurrency limit from two measured numbers: headroom on the rate limit "
        "divided by one worker's appetite. Past that point more workers buy seconds with "
        "429s, with refused customer requests and soon with lost workers.",
        "A worker fails loudly or quietly. Catch the quiet kind by checking each report "
        "against what the harness recorded itself, never against the report's own words.",
        "Decide the partial-failure policy before the wave runs: retry the failed piece once, "
        "then either name the gap in the output or fail the wave. Code, not the model, "
        "guarantees that the gap is named.",
        "Give every output path one owner and let only the lead write the merged result. "
        "Two writers on one file lose work without any error.",
        "Pick the shape from the task: single agent by default, flat fan-out for independent "
        "pieces, a second level only when the reports overflow one lead, a pipeline when code "
        "can fix the order, a hand-off when the conversation changes owner.",
        "In Claude's runtimes the caps are settings, a failed worker arrives as a tool result, "
        "a failure message or a terminated thread, and a thread going idle is not the session "
        "being done.",
    ])

    # TRY THIS
    # --------
    # 1. In data/01_wave.json set "fails_first_attempts" of "Lumen & Bell" to 1
    #    and run with --offline. The retry now recovers both pieces, the coverage
    #    check has nothing to add, and step 5's last row reaches the true total.
    # 2. Raise "tokens_per_request" of the service desk to 2400 (a busy afternoon).
    #    Step 3 computes a smaller concurrency limit. Check it against the sweep.
    # 3. Change "write_seconds" in data/01_wave.json to 0.5 and look at step 6.
    #    Does the shared file still lose a section? A shorter window makes the
    #    race rarer, it does not remove it. Ownership gives 0 lost at any value.
    # 4. In data/01_traces.jsonl change the lead's answer of run E to say that
    #    the two counts disagree. The evidence changes from "picked one silently"
    #    to "says so". Is the run now healthy, or only honest?


if __name__ == "__main__":
    run_lesson(main)
