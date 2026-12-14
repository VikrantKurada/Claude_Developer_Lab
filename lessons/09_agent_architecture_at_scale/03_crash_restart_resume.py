"""
Lesson 9.3: Crash, restart, resume - a durable agent run

WHAT YOU WILL LEARN
-------------------
* How to make an agent loop DURABLE: it saves its state after every model
  reply and every tool result, so a restarted process carries on where it was.
* How to restore a conversation correctly: every tool_use paired with its
  tool_result, a half-written last record dropped, a half-finished step found.
* Why the gap between "the tool ran" and "the result was saved" makes a
  replay repeat a side effect (a refund paid twice), and why the harness
  cannot close that gap from its own records.
* How an idempotency key, and a result ledger kept by the system that performs
  the effect, make replay safe.
* What a checkpoint must hold besides messages: step and restart counters,
  budget spent, pending approvals and the versions of prompt, tools and model.
* That resuming is not rewinding: the conversation comes back as it was, the
  files and the outside world do not.

WHY IT MATTERS
--------------
Processes die: a deploy replaces the container, the machine runs out of
memory, a spot instance is taken back. A two-minute chat can be started
again. An agent that has paid a refund and is about to send the email cannot
simply start again, and cannot carry on either unless it knows exactly how
far it got. A harness that keeps the conversation in a Python list loses the
work. One that saves it but replays blindly pays the customer twice. This
lesson builds the loop that does neither, crashes it everywhere, and counts.

HOW TO RUN
----------
    python run.py 9.3                    steps 3 and 9 use your local model; the crash runs are replayed
    python run.py 9.3 --offline          everything scripted, the same output every run
    python run.py 9.3 --provider claude  steps 3 and 9 make about ten small Claude calls

WORDS USED
----------
durable run      a run that survives the death of the process that executes it.
journal          an append-only file: one record per event, never edited.
checkpoint       the saved state a run can be restored from.
side effect      a change outside the agent process: money moved, an email sent.
replay           running a step again after a restart.
idempotent       doing it twice has the same effect as doing it once.
idempotency key  a unique name for ONE intended operation, sent with every attempt of it.
result ledger    the store of key -> first result, kept by whoever performs the effect.
write-ahead      record the intention BEFORE acting and the outcome after.
at-least-once    after a failure, try again: nothing is lost, something may happen twice.
at-most-once     after a failure, do not try again: nothing repeats, something may be lost.
poison step      a step that kills the process every time it is tried.
tool_use         the block in a model reply that asks for a tool call; it carries an id (lesson 2.2).
tool_result      the block you send back with the outcome of that call, under the same id.
life             one process working on the run, until the run ends or the process dies.
park             stop a run and leave it for a person to look at.
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, claude_model, estimate_tokens, run_lesson, show, text_of  # noqa: E402

# SOURCES (the product facts in step 10 and in the comments come from these pages)
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
#   https://platform.claude.com/docs/en/build-with-claude/token-counting
#   https://code.claude.com/docs/en/sessions
#   https://code.claude.com/docs/en/cli-reference
#   https://code.claude.com/docs/en/checkpointing
#   https://code.claude.com/docs/en/agent-sdk/sessions
#   https://code.claude.com/docs/en/agent-sdk/session-storage
#   https://code.claude.com/docs/en/agent-sdk/file-checkpointing
#   https://platform.claude.com/docs/en/managed-agents/events-and-streaming
#   https://platform.claude.com/docs/en/managed-agents/session-operations

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_9_3"      # the journals this lesson writes
CASE = json.loads((DATA / "03_refund_case.json").read_text(encoding="utf-8"))
RUN_ID, TASK, SYSTEM, TOOLS, SCRIPT = (CASE[key] for key in ("run_id", "task", "system", "tools", "script"))
DEPOSIT = CASE["booking"]["deposit_pence"]

MODEL = claude_model()   # the model id written into a checkpoint (step 7)
MAX_TOKENS = 400         # ceiling for one reply
MAX_STEPS = 8            # model calls one run may make (lesson 5.2)
MAX_ATTEMPTS = 3         # lives that may pick the run up at the same step and die before it is parked
APPROVAL_LIMIT = 5000    # pence; a refund above it waits for a person (lesson 9.2)
LOCAL = {"ollama": {"options": {"num_ctx": 8192}}}    # keep local requests whole (lesson 3.1)

# THE FIVE PLACES ONE STEP CAN DIE. One step of an agent loop is: ask the
# model, save its reply, run the tool, save the result. A crash can fall
# between any two of these. The letters are used in every table.
POINTS = {
    "A": "before the model is called",
    "B": "the reply arrived, it is not saved yet",
    "C": "the reply is saved, the tool has not started",
    "D": "the tool RAN, its result is not saved yet",
    "E": "the result is saved",
}


def fingerprint(thing) -> str:
    """A short, stable name for a version of a prompt or a tool list: the first
    12 hex digits of its SHA-256. Same content, same name, on any machine."""
    return hashlib.sha256(json.dumps(thing, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def versions(system: str, tools: list[dict]) -> dict:
    return {"prompt": fingerprint(system), "tools": fingerprint(tools), "model": MODEL}


VERSIONS = versions(SYSTEM, TOOLS)


def money(pence: int) -> str:
    return f"GBP {pence / 100:.2f}"


class Crash(Exception):
    """The process died. Everything in its memory is gone; only what was
    written to the journal, and what was done to the world, remains."""

    def __init__(self, step: int, point: str, counted: int):
        super().__init__(f"step {step}, point {point}")
        self.counted = counted       # what the dead process believed it had spent


# ---- The world outside the agent process ---------------------------------- #

class World:
    """Everything a crash does NOT undo: the booking system, the payment
    system, the stock room, the customer's inbox and the provider's invoice.
    keys=True   the payment system and the outbox accept an IDEMPOTENCY KEY and
                keep a RESULT LEDGER: key -> the result they first returned.
    guard=True  the tools check the CURRENT state before they act (a booking
                cannot be refunded beyond its deposit, a template is sent once)."""

    def __init__(self, *, keys: bool = False, guard: bool = False):
        self.booking = dict(CASE["booking"])
        self.stock = dict(CASE["stock_before"])
        self.reservation = "held"
        self.payments: list[dict] = []      # every refund that left the account
        self.outbox: list[dict] = []        # every email that reached the customer
        self.keys, self.guard = keys, guard
        self.ledger: dict[str, str] = {}    # idempotency key -> first result
        self.absorbed = 0                   # replays the ledger answered without acting
        self.invoice = 0                    # tokens the model provider billed, saved or lost

    def _once(self, key: str, effect) -> str:
        """Perform `effect` unless this key was seen before; then hand back the
        stored result instead. Effect and ledger entry are written TOGETHER, by
        the system that owns the effect: a record kept there has no gap."""
        if self.keys and key in self.ledger:
            self.absorbed += 1
            return self.ledger[key]
        result = effect()
        if self.keys:
            self.ledger[key] = result
        return result

    def _booking(self, booking_id: str) -> dict:
        if booking_id != self.booking["booking_id"]:
            raise LookupError(f"There is no booking {booking_id!r}.")
        return self.booking

    def lookup_booking(self, booking_id: str = "", key: str = "") -> str:
        return json.dumps(self._booking(booking_id))

    def issue_refund(self, booking_id: str = "", amount_pence: int = 0, key: str = "") -> str:
        booking, amount = self._booking(booking_id), int(amount_pence)

        def effect() -> str:
            paid = sum(payment["pence"] for payment in self.payments)
            if self.guard and paid + amount > booking["deposit_pence"]:
                raise ValueError(f"Refused: {money(paid)} of the {money(booking['deposit_pence'])} deposit "
                                 f"for {booking_id} has already been refunded.")
            self.payments.append({"id": f"RF-{len(self.payments) + 1:04d}", "pence": amount, "by": "agent"})
            return f"Refund {self.payments[-1]['id']} of {amount} pence issued for {booking_id}."
        return self._once(key, effect)

    def release_parts(self, booking_id: str = "", key: str = "") -> str:
        self._booking(booking_id)
        # NATURALLY IDEMPOTENT: the stock only moves when the state changes from
        # "held" to "released". A second call finds "released" and changes
        # nothing. Written as a bare "stock += 1" the same tool would not be.
        if self.reservation == "held":
            for part in self.booking["parts_reserved"]:
                self.stock[part["sku"]] += part["qty"]
        self.reservation = "released"
        return f"The reservation for {booking_id} is released."

    def send_email(self, booking_id: str = "", template: str = "", key: str = "") -> str:
        booking = self._booking(booking_id)

        def effect() -> str:
            if self.guard and any(mail["template"] == template for mail in self.outbox):
                raise ValueError(f"Refused: '{template}' was already sent for {booking_id}.")
            self.outbox.append({"to": booking["customer_email"], "template": template})
            return f"Email '{template}' sent to {booking['customer_email']}."
        return self._once(key, effect)

    def call(self, name: str, tool_input: dict, key: str) -> str:
        if name not in CASE["tool_effects"]:
            raise LookupError(f"Unknown tool {name!r}. Available: {', '.join(CASE['tool_effects'])}")
        return getattr(self, name)(**tool_input, key=key)

    def desk_refund(self) -> None:
        """A person at the service desk pays the deposit back at the counter
        and marks the booking. The agent process is dead and sees none of it."""
        self.payments.append({"id": "DESK-0001", "pence": DEPOSIT, "by": "desk"})
        self.booking["status"] = "refunded_at_counter"


def problems(world: World) -> list[str]:
    """What differs from the task's goal: deposit paid back once, one email, parts released. Empty = correct."""
    found = []
    paid = sum(payment["pence"] for payment in world.payments)
    if paid != DEPOSIT:
        found.append("no refund" if paid == 0 else "refund paid twice" if paid == 2 * DEPOSIT
                     else f"refunds total {money(paid)}")
    if len(world.outbox) != 1:
        found.append("no email" if not world.outbox else "email sent twice" if len(world.outbox) == 2
                     else f"email sent {len(world.outbox)} times")
    if world.reservation != "released":
        found.append("parts still held")
    elif world.stock != {sku: count + 1 for sku, count in CASE["stock_before"].items()}:
        found.append("stock count wrong")
    return found


# ---- The journal and the state rebuilt from it ---------------------------- #

class Journal:
    """An append-only file of JSON lines. Appending is the cheapest durable
    write there is, and a half-written record can only be the last line. In
    production each append is followed by flush and fsync, or is a database
    insert: without that, "written" only means "handed to the operating system"."""

    def __init__(self, name: str, fresh: bool = True):
        OUTPUT.mkdir(parents=True, exist_ok=True)
        self.path = OUTPUT / name
        if fresh:                       # a new run; fresh=False opens an existing journal
            self.rewrite([])

    def rewrite(self, records: list[dict]) -> None:
        self.path.write_text("".join(json.dumps(record, default=str) + "\n" for record in records), encoding="utf-8")

    def append(self, record: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str) + "\n")

    def load(self) -> tuple[list[dict], int]:
        """Every whole record, and how many TORN lines (records the process was
        still writing when it died) were dropped, from the file as well."""
        records, torn = [], 0
        lines = self.path.read_text(encoding="utf-8").splitlines() if self.path.exists() else []
        for line in lines:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                torn += 1
        if torn:
            self.rewrite(records)
        return records, torn


def apply(state: dict, record: dict, thin: bool = False) -> None:
    """Fold ONE journal record into the state of a run. The live loop and the
    restart both go through this function, on purpose: the state in memory is
    by construction the state a restart would rebuild, so they cannot drift.
    thin=True imitates a checkpoint that holds messages only (steps 7 and 8)."""
    kind, messages = record["type"], state["messages"]
    if kind == "start":
        messages.append({"role": "user", "content": record["task"]})
        state["versions"] = None if thin else record["versions"]
    elif kind == "life" and not thin:
        # One record per process that picks the run up, written before it does
        # any work and filed under the last SAVED step: lives that pick the run
        # up at the same place and die there can be counted afterwards.
        state["lives"][record["step"]] = state["lives"].get(record["step"], 0) + 1
    elif kind == "attempt" and not thin:
        # WRITE-AHEAD: saved BEFORE the model is called, this record RESERVES
        # budget for a call whose reply may never be saved.
        state["tokens"] += record["reserve"]
        state["open_reserve"] = record["reserve"]
    elif kind == "assistant":
        messages.append(record["message"])
        state["step"] = record["step"]
        if not thin:      # settle: swap the reservation for what the call really used
            state["tokens"] += record["tokens"] - state["open_reserve"]
            state["open_reserve"] = 0
        if record["stop_reason"] != "tool_use":     # a reply with no tool call ends the run
            state["ended"], state["final"] = f"done ({record['stop_reason']})", record["text"]
    elif kind == "tool_result":
        # ALL results of one assistant turn go into ONE user message, straight
        # after it: the Messages API wants each tool_result to follow its
        # tool_use immediately (lesson 2.2).
        if messages[-1]["role"] == "assistant":
            messages.append({"role": "user", "content": []})
        block = {"type": "tool_result", "tool_use_id": record["tool_use_id"], "content": record["content"]}
        if record["is_error"]:
            block["is_error"] = True
        messages[-1]["content"].append(block)
    elif kind == "note":
        # Text for the model goes AFTER the tool results of the same user
        # message, never before them and never between a call and its result.
        if messages[-1]["role"] == "assistant":
            messages.append({"role": "user", "content": []})
        elif isinstance(messages[-1]["content"], str):
            messages[-1]["content"] = [{"type": "text", "text": messages[-1]["content"]}]
        messages[-1]["content"].append({"type": "text", "text": record["text"]})
    elif kind == "approval_request" and not thin:
        state["waiting"].add(record["tool_use_id"])     # an answer record would remove it
    elif kind == "parked":
        state["ended"] = record["status"]


def restore(records: list[dict], thin: bool = False) -> dict:
    state = {"messages": [], "step": 0, "tokens": 0, "open_reserve": 0, "lives": {},
             "waiting": set(), "versions": None, "ended": None, "final": ""}
    for record in records:
        apply(state, record, thin)
    return state


def dangling(messages: list[dict]) -> list[dict]:
    """The tool_use blocks with no tool_result in the message after them: a
    HALF-FINISHED STEP. A history that contains one cannot be sent as it is."""
    waiting = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant" or isinstance(message["content"], str):
            continue
        after = messages[index + 1]["content"] if index + 1 < len(messages) else []
        answered = {block.get("tool_use_id") for block in after
                    if isinstance(block, dict) and block.get("type") == "tool_result"}
        waiting += [block for block in message["content"]
                    if block.get("type") == "tool_use" and block["id"] not in answered]
    return waiting


def by_turn(script: list):
    """The scripted stand-in for a model, with no memory of its own: it picks
    its reply from the number of assistant turns in the request. A restarted
    run therefore gets the right next reply, as a real, stateless model does."""
    def reply(request: dict):
        turn = sum(1 for message in request["messages"] if message["role"] == "assistant")
        return script[min(turn, len(script) - 1)]
    return reply


# ---- The durable loop ------------------------------------------------------ #

def durable_run(journal: Journal, world: World, *, crash_at: tuple | None = None, on_dangling: str = "rerun",
                thin: bool = False, live: bool = False, note: str | None = None, script: list = SCRIPT,
                versions_now: dict | None = None) -> dict:
    """Start a run, or carry on with the one the journal describes.

    crash_at      (step, point): raise Crash there, to imitate a dying process
    on_dangling   a half-finished step is "rerun", or "skip" (outcome unknown)
    thin          restore from messages only (the naive checkpoint)
    live          ask the configured model; False replays the script everywhere"""
    records, _ = journal.load()
    state = restore(records, thin)

    def write(record: dict) -> None:
        journal.append(record)          # durable first ...
        apply(state, record)            # ... then in memory

    def outcome(status: str) -> dict:
        return {"status": status, "steps": state["step"], "counted": state["tokens"], "final": state["final"]}

    def crash(point: str, step: int) -> None:
        if crash_at == (step, point):
            raise Crash(step, point, state["tokens"])

    def finish(call: dict, step: int) -> None:
        # THE IDEMPOTENCY KEY is made by the harness, never by the model, from
        # things that are the same on every attempt of THIS call: the run and
        # the id of the saved tool_use block. A replay sends the same key.
        key = f"{RUN_ID}:{call['id']}"
        try:
            content, is_error = world.call(call["name"], call.get("input") or {}, key), False
        except Exception as error:      # noqa: BLE001 - a tool failure is a result, not a crash
            content, is_error = f"{type(error).__name__}: {error}", True
        crash("D", step)                # the effect is out there; our record of it is not
        write({"type": "tool_result", "step": step, "tool_use_id": call["id"],
               "content": content, "is_error": is_error})

    if not records:
        write({"type": "start", "run_id": RUN_ID, "task": TASK, "versions": VERSIONS})
    if state["ended"]:
        return outcome(state["ended"])
    # 1. Is this still the program that wrote the checkpoint?
    if versions_now and state["versions"] and state["versions"] != versions_now:
        return outcome("stopped: new versions")
    # 2. Is a person still deciding about the half-finished step?
    if any(call["id"] in state["waiting"] for call in dangling(state["messages"])):
        return outcome("waiting for approval")
    # 3. Count this life BEFORE doing any work. Too many at one step: stop.
    write({"type": "life", "step": state["step"]})
    if state["lives"][state["step"]] > MAX_ATTEMPTS:
        write({"type": "parked", "status": f"parked: {MAX_ATTEMPTS} lives from step {state['step']} all died"})
        return outcome(state["ended"])
    # 4. Finish the half-finished step before anything else.
    for call in dangling(state["messages"]):
        if on_dangling == "rerun":
            finish(call, state["step"])
        else:
            write({"type": "tool_result", "step": state["step"], "tool_use_id": call["id"], "is_error": True,
                   "content": "Interrupted before a result was saved. It is not known whether this call ran."})
    if note:
        write({"type": "note", "text": note})

    # 5. The ordinary loop, with a save after every reply and every result.
    while state["step"] < MAX_STEPS:
        step = state["step"] + 1
        prompt = SYSTEM + json.dumps(TOOLS) + "".join(text_of(m["content"]) for m in state["messages"])
        write({"type": "attempt", "step": step, "reserve": estimate_tokens(prompt) + MAX_TOKENS})
        crash("A", step)
        reply = chat(state["messages"], system=SYSTEM, tools=TOOLS, max_tokens=MAX_TOKENS,
                     offline=by_turn(script), provider=None if live else "offline", extra=LOCAL)
        used = reply.usage.get("input_tokens", 0) + reply.usage.get("output_tokens", 0)
        world.invoice += used           # billed, whether or not we live to save the reply
        crash("B", step)
        write({"type": "assistant", "step": step, "message": reply.as_message(), "tokens": used,
               "stop_reason": reply.stop_reason, "text": reply.text.strip()})
        crash("C", step)
        if state["ended"]:
            return outcome(state["ended"])
        for call in reply.tool_uses:
            finish(call, step)
        crash("E", step)
    return outcome("capped: no final answer in the allowed steps")


def life(journal: Journal, world: World, **options) -> dict:
    """One life of the process: until the run ends or the injected crash."""
    try:
        return durable_run(journal, world, **options)
    except Crash as crash:
        return {"status": "crashed", "where": str(crash), "counted": crash.counted}


def crash_matrix(on_dangling: str, keys: bool) -> list[dict]:
    """Crash once at each point of each of the four tool steps, restart, and
    look at the world afterwards. 20 runs, all replayed from the script."""
    rows = []
    for step in range(1, 5):
        for point in POINTS:
            journal, world = Journal("matrix_scenario.jsonl"), World(keys=keys)
            life(journal, world, crash_at=(step, point))
            before = world.invoice              # what a restart from zero would pay again
            result = life(journal, world, on_dangling=on_dangling)
            rows.append({"step": step, "point": point, "problems": problems(world), "before": before,
                         "invoice": world.invoice, "absorbed": world.absorbed, "status": result["status"]})
    return rows


def print_matrix(rows: list[dict]) -> int:
    table, wrong_total = [], 0
    for point in POINTS:
        mine = [row for row in rows if row["point"] == point]
        wrong = [f"step {row['step']}: {', '.join(row['problems'])}" for row in mine if row["problems"]]
        wrong_total += len(wrong)
        table.append([point, f"{len(mine) - len(wrong)} of {len(mine)}", "; ".join(wrong) or "-"])
    show.table(table, ["crash at", "correct", "what is wrong in the world afterwards"])
    return wrong_total


def describe(record: dict) -> str:
    """One journal record as a short line for the table of step 3."""
    if record["type"] == "attempt":
        return f"about to call the model, {record['reserve']} tokens reserved"
    if record["type"] == "assistant":
        calls = [block["name"] for block in record["message"]["content"] if block.get("type") == "tool_use"]
        return (f"asks for {', '.join(calls)}" if calls else "final answer") + f" ({record['tokens']} tokens)"
    if record["type"] == "tool_result":
        return ("ERROR " if record["is_error"] else "") + str(record["content"])[:52]
    return {"start": "the task and the versions", "life": "a process picks the run up here"}.get(
        record["type"], str(record.get("status") or record.get("text", ""))[:60])


def fits(tool: dict, tool_input: dict) -> list[str]:
    """Does a SAVED tool call still fit the tool as it is defined NOW?"""
    schema = tool["input_schema"]
    return ([f"'{name}' is missing" for name in schema.get("required", []) if name not in tool_input]
            + [f"'{name}' is no longer a field" for name in tool_input if name not in schema["properties"]])


def replay_rule(card: dict) -> tuple[str, str]:
    """What may the harness do with a call that has no saved result? The
    questions are asked in this order, and the first yes decides."""
    if not card["changes_something"]:
        return "run it again", "a read changes nothing"
    if card["repeat_is_harmless"]:
        return "run it again", "it sets a state: twice is once"
    if card["target_takes_a_key"]:
        return "run it again, SAME key", "the target keeps a ledger"
    if card["can_ask_if_it_happened"]:
        return "ask first, act if absent", "the outcome can be read back"
    return "stop; hand it to a person", "nobody can tell if it ran"


def main() -> None:
    show.title("Lesson 9.3: Crash, restart, resume - a durable agent run")

    # ------------------------------------------------------------------ 1 --
    show.step("1. The job, the tools, and the five places a step can die")
    show.say(TASK)
    show.data(CASE["booking"], "the booking (made up)")
    show.table([[tool["name"], CASE["tool_effects"][tool["name"]]] for tool in TOOLS],
               ["tool", "what it changes outside the process"])
    print()
    show.table(list(POINTS.items()), ["point", "the process dies when ..."])
    # A REFERENCE RUN with no crash, replayed from the script, to compare with.
    journal, world = Journal("reference.jsonl"), World()
    clean = life(journal, world)
    clean_tokens = world.invoice
    print()
    show.value("reference run", f"{clean['status']}, {clean['steps']} model calls, {clean_tokens} tokens billed")
    show.value("the world afterwards", f"{len(world.payments)} refund ({money(DEPOSIT)}), "
               f"{len(world.outbox)} email, parts {world.reservation}")
    show.note("Token counts in the replayed runs are estimates made by the offline back end. "
              "They are for comparing runs with each other, not measurements of a model.")

    # ------------------------------------------------------------------ 2 --
    show.step("2. The naive harness: state in memory, restart from the top")
    # The loop of lesson 5.2 keeps `messages` in a Python list, which dies with
    # the process. We imitate that by wiping the journal at the crash.
    journal, world = Journal("naive.jsonl"), World()
    first = life(journal, world, crash_at=(3, "C"))
    lost_tokens, paid_first = world.invoice, len(world.payments)
    journal.rewrite([])                 # the memory of the dead process
    second = life(journal, world)
    show.table([["first life", first["status"] + " at " + first["where"], paid_first, lost_tokens],
                ["second life", second["status"], len(world.payments) - paid_first, world.invoice - lost_tokens]],
               ["process", "ended", "refunds paid", "tokens billed"])
    paid = sum(payment["pence"] for payment in world.payments)
    show.say(f"""
        A LIFE is one process working on the run, until the run ends or the process
        dies. The first life had paid the refund and was about to release the parts.
        The second life knew none of that and did all of it again: {money(paid)} has left
        the account for a {money(DEPOSIT)} deposit, and the {lost_tokens} tokens of the first
        life bought nothing. The booking system could not warn it: refunds live in the
        payment system, and the booking still says "{world.booking['status']}".
        Restarting from the top is only safe for a run whose side effects are all
        harmless to repeat.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. The durable loop: one record after every reply and every result")
    # Here a model is really in the loop (your local model, Claude, or the
    # script when offline). Every line of the table is one journal.append().
    journal, world = Journal("durable_run.jsonl"), World(keys=True, guard=True)
    result = life(journal, world, live=True)
    records, _ = journal.load()
    show.table([[number, record["type"], record.get("step", ""), describe(record)]
                for number, record in enumerate(records, 1)], ["#", "record", "step", "what it holds"])
    print()
    show.note(f"Run ended: {result['status']}. Final answer: " + (result["final"][:300] or "(none)"))
    show.value("the world afterwards", ", ".join(problems(world)) or "correct: one refund, one email, parts released")
    if problems(world):
        show.note("Your model stopped before the job was done, whatever its final answer says. Believe the "
                  "journal over the final answer: nothing crashed in this run, so an action with no "
                  "tool_result record was not done. (After a crash that is no longer certain: step 4.) "
                  "The script is used below.")
    show.value("journal on disk", f"{len(records)} records, {journal.path.stat().st_size} bytes in .lab_output/lesson_9_3/")
    show.say("""
        Records frame every action: "life" and "attempt" are written BEFORE the work
        (write-ahead), the reply and each tool result AFTER it. A restart reads the
        file top to bottom and is back in the same state, because the live loop
        builds its state through the very same function, apply().
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Restore: a torn record, and a half-finished step")
    show.note("Replayed from the script on every back end, like every crash run below: "
              "what matters is what the harness does, not how a model words its reply.")
    journal, world = Journal("restore_demo.jsonl"), World()
    died = life(journal, world, crash_at=(2, "D"))
    # The process died WHILE writing the refund's result: half a line is on disk.
    with journal.path.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "tool_result", "step": 2, "tool_use_id": "toolu_')
    records, torn = journal.load()
    state = restore(records)
    show.value("the process died at", died["where"] + ": " + POINTS[died["where"][-1]])
    show.value("records read back", f"{len(records)} whole, {torn} torn and dropped")
    show.messages(state["messages"])
    half = dangling(state["messages"])
    print()
    show.value("half-finished calls", ", ".join(f"{call['name']} ({call['id']})" for call in half))
    show.value("can this be sent?", "no" if half else "yes")
    show.value("did the refund run?", f"the journal cannot say; the payment system has {len(world.payments)} on record")
    show.say("""
        The restored history ends with an assistant turn that asks for a tool and has
        no result after it. The Messages API requires every tool_use (the block that
        asks for a tool call) to be followed at once by its tool_result (the block
        with the outcome, lesson 2.2) and rejects a history like this one, so the
        restart must first produce a result for that call. The trouble is the last
        line above: a crash at point C (tool not started) and one at point D (tool ran)
        leave the same journal. The harness must choose a policy without knowing which.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Crash at every point of every step: two policies, two ways to be wrong")
    # POLICY 1, "run it again" (at-least-once): a call with no saved result is
    # executed on restart. POLICY 2, "skip it" (at-most-once): it is NOT
    # executed; the model gets an error result saying the outcome is unknown.
    rerun = crash_matrix("rerun", keys=False)
    print("  Policy 1 - run the half-finished call again:")
    wrong_rerun = print_matrix(rerun)
    skip = crash_matrix("skip", keys=False)
    print("\n  Policy 2 - skip the half-finished call and report 'outcome unknown':")
    wrong_skip = print_matrix(skip)
    show.say(f"""
        Each policy is right at the point where the other is wrong. "Run it again"
        leaves the world wrong in {wrong_rerun} of {len(rerun)} runs, all at point D: the tool had
        run, so the customer is paid or emailed twice. The lookup and the release
        were repeated too and nothing went wrong: a read changes nothing and the
        release sets a state. "Skip it" leaves the world wrong in {wrong_skip} of {len(skip)} runs,
        all at point C: the tool had not run, so the refund, the release or the email
        never happens. (The scripted model moves on after the error. A real model may
        try again, which turns policy 2 into policy 1.) A, B and E are safe under both.
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. The fix: an idempotency key and a result ledger")
    # Same crashes, same "run it again" policy. The only change is in the WORLD:
    # payment system and outbox take a key and remember its result (World._once).
    journal, world = Journal("keyed_demo.jsonl"), World(keys=True)
    life(journal, world, crash_at=(2, "D"))
    show.data(world.ledger, "the payment system's ledger after the crash at step 2, point D")
    life(journal, world)
    saved = [record for record in journal.load()[0] if record["type"] == "tool_result" and record["step"] == 2]
    show.value("result saved on restart", saved[0]["content"])
    show.value("refunds on record", f"{len(world.payments)} (replays answered from the ledger: {world.absorbed})")
    print()
    keyed = crash_matrix("rerun", keys=True)
    wrong_keyed = print_matrix(keyed)
    absorbed = sum(row["absorbed"] for row in keyed)
    show.say(f"""
        {len(keyed) - wrong_keyed} of {len(keyed)} runs end with the world correct, and the ledger
        absorbed {absorbed} replays. The model never notices: the replay returns the
        same refund id the first attempt produced. Three rules make this work. The
        harness builds the key from the run id and the saved tool_use id, so every
        attempt of one call carries the same key. The key is on disk before the tool
        runs, because it comes from the saved reply. And the ledger lives with the
        system that performs the effect, which writes effect and entry together; kept
        by the harness it would be a second journal with the gap of step 5. A key does
        not cover a model that DECIDES again to pay: a new tool_use block has a new
        id, so a new key. Step 9 shows that case.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. What a checkpoint must hold besides messages")
    # Three restarts of the same dead run. It died at step 2, point C: the
    # refund was requested and had not run. A refund above APPROVAL_LIMIT waits
    # for the desk lead (lesson 9.2); we add that request record by hand.
    def waiting_run(name: str) -> tuple[Journal, World]:
        journal, world = Journal(name), World(keys=True)
        life(journal, world, crash_at=(2, "C"))
        call = dangling(restore(journal.load()[0])["messages"])[0]
        journal.append({"type": "approval_request", "step": 2, "tool_use_id": call["id"], "asked": "desk lead",
                        "reason": f"refund of {money(call['input']['amount_pence'])} is above {money(APPROVAL_LIMIT)}"})
        return journal, world

    journal, world = waiting_run("checkpoint_full.jsonl")
    state = restore(journal.load()[0])
    saved_call = dangling(state["messages"])[0]
    show.data({"run_id": RUN_ID, "step": state["step"], "messages": len(state["messages"]),
               "half_finished_calls": [{"tool": saved_call["name"], "input": saved_call["input"]}],
               "process_lives_per_step": state["lives"], "tokens_counted": state["tokens"],
               "pending_approvals": sorted(state["waiting"]), "versions": state["versions"]},
              "the state a restart rebuilds from the journal (messages not shown)")
    full = life(journal, world)
    thin_journal, thin_world = waiting_run("checkpoint_thin.jsonl")
    thin = life(thin_journal, thin_world, thin=True)
    # A DEPLOY is a common reason for the restart, and a deploy can change the
    # tools. Here issue_refund now takes pounds in a field with a new name.
    tools_now = [CASE["issue_refund_after_deploy"] if tool["name"] == "issue_refund" else tool for tool in TOOLS]
    deploy_journal, deploy_world = waiting_run("checkpoint_deploy.jsonl")
    deployed = life(deploy_journal, deploy_world, versions_now=versions(SYSTEM, tools_now))
    print()
    show.table([["messages only", thin["status"], len(thin_world.payments), "paid with nobody's approval"],
                ["full state", full["status"], len(world.payments), "the desk lead has not answered"],
                ["full + new deploy", deployed["status"], len(deploy_world.payments),
                 "tools " + state["versions"]["tools"][:6] + ".. are now " + fingerprint(tools_now)[:6] + ".."]],
               ["restart from", "run status", "refunds", "why"])
    show.value("saved call, new tool", "; ".join(fits(tools_now[1], saved_call["input"])))
    show.say("""
        A restart from messages alone sees a refund that was asked for and not done,
        and does it: that a person had been asked was never part of the conversation.
        The versions matter for the same reason. The saved call says amount_pence=8500;
        the tool that is live after the deploy wants pounds under another name, and a
        saved call fed to a handler with a new contract is how 8500 pence becomes 8500
        pounds. On a version change, finish the open step with the version that
        started it, or drop the open call and let the model plan again. Never mix.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. A poison step: the budget and the restart counter must survive too")
    # Step 3 kills the process every time, just after the model has answered
    # (point B). A supervisor restarts the process each time, as supervisors do.
    def crash_loop(thin_restore: bool) -> list:
        journal, world = Journal("poison_thin.jsonl" if thin_restore else "poison_full.jsonl"), World(keys=True)
        lives, result = 0, {"status": "crashed"}
        while result["status"] == "crashed" and lives < 8:
            result = life(journal, world, crash_at=(3, "B"), thin=thin_restore)
            lives += 1
        ended = "still crashing" if result["status"] == "crashed" else result["status"]
        return ["messages only" if thin_restore else "full state", lives, world.invoice, result["counted"], ended]

    loop_rows = [crash_loop(True), crash_loop(False)]
    show.table(loop_rows, ["restart from", "lives", "tokens billed", "own count", "how it ended"])
    show.say(f"""
        With messages only, every life starts its counters at zero. After
        {loop_rows[0][1]} lives (we stopped watching there) the provider has billed {loop_rows[0][2]}
        tokens and the run believes it has used {loop_rows[0][3]}: a spending cap checked
        against that number never fires, and nothing counts the restarts. With the
        full state the "life" records survive. {loop_rows[1][1] - 1} lives died at step 3: the first,
        which began at step 0 and is counted there, and {MAX_ATTEMPTS} that picked the run up
        after step 2. Life {loop_rows[1][1]} found those {MAX_ATTEMPTS} on record at the same place and
        parked the run (stopped it and left it for a person). Its count ({loop_rows[1][3]}) is
        above the bill ({loop_rows[1][2]}): each attempt reserves budget before the call, and a
        reservation whose reply was lost is never handed back. That is the safe
        direction for a budget counter, and it holds only while the reservation is an
        upper bound of what the call can cost. Here it is: the offline back end bills
        by the same rough estimate, and a reply cannot be longer than max_tokens.
        With a real model the estimate can be too low. Reserve a counted prompt size
        (on Claude, the token counting endpoint, itself an estimate) with a margin,
        plus max_tokens, and compare the counter with the usage the provider reports.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. Resuming is not rewinding: the world has moved on")
    # (a) THE WORLD MOVED WHILE THE PROCESS WAS DOWN. The run dies after it has
    # read the booking. During the outage the desk pays the deposit back at the
    # counter. The saved conversation still says "cancelled, deposit 8500".
    note = CASE["resume_note"].format(minutes=40)      # simulated: nothing here reads a clock
    rows = []

    def add_row(what: str, protection: str, world: World) -> None:
        rows.append([what, protection, len(world.payments), len(world.outbox),
                     "WRONG" if problems(world) else "correct"])

    journal, world = Journal("moved_blind.jsonl"), World(keys=True)
    life(journal, world, crash_at=(2, "A"))
    world.desk_refund()
    life(journal, world)
    add_row("world moved, blind resume", "keys", world)

    journal, world = Journal("moved_note.jsonl"), World(keys=True, guard=True)
    life(journal, world, crash_at=(2, "A"))
    world.desk_refund()
    # A model is in the loop here: it gets the saved conversation plus the note.
    resumed = life(journal, world, live=True, note=note, script=[SCRIPT[0]] + CASE["script_after_note"])
    records = journal.load()[0]
    after = records[[record["type"] for record in records].index("note"):]
    asked = [block["name"] for record in after if record["type"] == "assistant"
             for block in record["message"]["content"] if block.get("type") == "tool_use"]
    refused = sum(1 for record in after if record["type"] == "tool_result" and "Refused" in str(record["content"]))
    add_row("world moved, note on resume", "keys + state check", world)
    show.say("The note the harness adds on resume: " + note)
    show.value("first call after the note", asked[0] if asked else "(the model called no tool)")
    show.value("actions the tools refused", refused)
    show.note(f"Run ended: {resumed['status']}. Final answer: " + (resumed["final"][:300] or "(none)"))

    # (b) THE CONVERSATION WAS REWOUND, THE WORLD WAS NOT. A finished run is cut
    # back to just after the lookup (a history forked at that point behaves the
    # same). The model plans again; its new calls have new ids, so new keys.
    for guard in (False, True):
        journal, world = Journal("rewound.jsonl"), World(keys=True, guard=guard)
        life(journal, world)
        records = journal.load()[0]
        cut = next(index for index, record in enumerate(records) if record["type"] == "tool_result")
        journal.rewrite(records[:cut + 1])
        life(journal, world)
        add_row("conversation rewound", "keys + state check" if guard else "keys", world)
    print()
    show.table(rows, ["what happened", "protection", "refunds", "emails", "the world"])
    show.say("""
        A saved conversation records what was true when each tool result came back.
        A resume brings the record back, not the truth. So tell the model that it was
        interrupted and for how long, and ask it to read again before it acts. And do
        not rely on that: let every tool that changes something check the current
        state itself. The key protects one call against being replayed; the state
        check protects the business rule against a second decision.
    """)

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same ideas in Claude Code, the Agent SDK and Managed Agents")
    show.note("Shapes only. Nothing in this step is sent or started.")
    # (a) CLAUDE CODE saves every session continuously as JSON lines in
    # ~/.claude/projects/<project>/<session-id>.jsonl, where <project> is the
    # working directory with each non-alphanumeric character replaced by "-".
    # CLAUDE_CONFIG_DIR moves the folder; cleanupPeriodDays changes the 30-day
    # retention. The line format is internal: resume through the commands. A
    # resume restores the conversation, not launch flags such as --mcp-config,
    # --add-dir, --settings or --allowedTools (lesson 6.1). Two processes that
    # resume one session write into one transcript and messages can go missing:
    # keep one writer per run, or give each its own copy with --fork-session.
    show.data({
        "carry on with the latest session of this directory": "claude --continue",
        "carry on with one session": "claude --resume <session-id | name | absolute .jsonl path>",
        "the same, headless (lesson 6.4)": "claude -p --resume <session-id> '<next prompt>'",
        "branch into a NEW session id": "claude --resume <session-id> --fork-session  (or /branch)",
        "no transcript (print mode only)": "claude -p --no-session-persistence '<prompt>'",
        "restore edited files, the conversation or both": "/rewind",
    }, "Claude Code")
    show.note("Without -p, claude --continue skips sessions that were started with claude -p or the "
              "Agent SDK. For a headless run use claude -p --continue, which includes them, or --resume "
              "with the session id.")
    # (b) THE AGENT SDK writes the same transcript and offers the same choices
    # as fields of ClaudeAgentOptions; the session id is on every ResultMessage.
    # Two limits: a session persists the conversation, not the file system, and
    # session files are local to the machine that wrote them. To resume on
    # another host, pass a session_store adapter (required methods append and
    # load; the SDK writes locally first, then mirrors each batch; the store key
    # includes the working directory), or move the .jsonl file, or hand the
    # results you need to a fresh session.
    # The mirror is best-effort: an append that rejects is tried up to three
    # times in all (one that times out is not retried, since the first call
    # may still land), a retried batch can deliver entries twice (the adapter
    # is told to deduplicate by entry uuid: this lesson's ledger, one layer
    # down), and a batch that still fails is dropped with a mirror_error message.
    show.data({
        "carry on with the latest session in this directory": {"continue_conversation": True},
        "carry on with one session": {"resume": "<session_id>"},
        "branch: new session id, copy of the history": {"resume": "<session_id>", "fork_session": True},
        "resume on another host": {"resume": "<session_id>", "session_store": "<adapter with append() and load()>"},
        "snapshot files for a rewind": {"enable_file_checkpointing": True, "extra_args": {"replay-user-messages": None}},
    }, "ClaudeAgentOptions(...) fields, by purpose")
    # FILE CHECKPOINTING answers "the files moved on", and only that. It backs
    # up files before the Write, Edit and NotebookEdit tools change them. Each
    # prompt that starts a turn is a restore point, named by the uuid of its
    # user message (replay-user-messages puts those uuids in the stream).
    # rewind_files(<uuid>) restores the files and leaves the conversation as it
    # is. A file that only a Bash command changed is not tracked, and a
    # subagent's edits usually are not either. A refund or an email is not a
    # file on that disk: no rewind reaches it.
    #
    # (c) MANAGED AGENTS keep the journal on the server: a session's event
    # history stays until you delete the session, and a restarted client reads
    # it back (lesson 5.6 builds that client). The half-finished step shows
    # there too: a session waiting for your tool result goes idle with
    # stop_reason.type "requires_action", and stop_reason.event_ids lists the
    # calls still waiting. The documentation says to run each call only once
    # (with async tools several idle events can list the same call) and that a
    # second result for one call is accepted and has no effect. The sandbox is
    # checkpointed when the session goes idle, and that state is kept for 30
    # days after the sandbox was created.
    show.data({
        "beta header": "anthropic-beta: managed-agents-2026-04-01",
        "read the whole history": "client.beta.sessions.events.list(session_id)",
        "carry on, or answer a call": "client.beta.sessions.events.send(session_id, events=[...])",
        "event that carries on an idle session": {"type": "user.message", "content": [{"type": "text", "text": "..."}]},
        "event that answers a waiting custom tool call": {
            "type": "user.custom_tool_result", "custom_tool_use_id": "<id of the agent.custom_tool_use event>",
            "content": [{"type": "text", "text": "Refund RF-0001 of 8500 pence issued for BK-2041."}]},
    }, "Managed Agents (beta)")
    show.data({"type": "session.status_idle",
               "stop_reason": {"type": "requires_action", "event_ids": ["<id of the waiting call>"]}},
              "RECORDED EXAMPLE (illustrative, not a measurement): a half-finished step as an event")
    show.note("None of the three closes the gap of step 5 for you. They keep the conversation; "
              "the key and the state check belong in your tools, whoever runs the loop.")

    # ----------------------------------------------------------------- 11 --
    show.step("11. Deciding per tool, and what to measure")
    show.table([[card["tool"], *replay_rule(card)] for card in CASE["replay_cards"]],
               ["tool", "call with no saved result", "because"])
    # HOW OFTEN TO SAVE: one small write, against the calls lost at a crash.
    scratch = sum(row["before"] for row in keyed) / len(keyed)
    durable = sum(row["invoice"] - clean_tokens for row in keyed) / len(keyed)
    reference = Journal("reference.jsonl", fresh=False)
    saves = len(reference.load()[0])
    per_record = reference.path.stat().st_size / saves
    print()
    show.value("lost per crash, no journal", f"{scratch:.0f} tokens on average (all billed before the crash)")
    show.value("lost per crash, journal", f"{durable:.0f} tokens on average (only a reply not yet saved)")
    show.value("size of one save", f"about {per_record:.0f} bytes appended; the reference run made {saves}")
    show.say(f"""
        The numbers are small because the task is small. They are also in different
        units, tokens against bytes, so no break-even can be read off them. The rule
        is: saving every step pays when (the chance that a run crashes) x (the tokens
        a crash loses without the journal, less those it loses with it: {scratch - durable:.0f}
        here) is worth more than the {saves} appends of one run. Time one durable
        append in your own system and set it against one model call. For a
        run with side effects there is nothing to weigh: the key of step 6 comes from
        the saved reply, so a step that was not saved cannot be replayed safely.
        Save after every reply and every result. In your own system,
        measure: runs resumed, and how many of them finished; half-finished steps
        found at restore; replays answered from a ledger (each is a duplicate that
        did not happen); actions refused by a state check after a resume; lives per
        step and runs parked; tokens billed against tokens the run counted; seconds
        from crash to carrying on; restarts that found a changed prompt, tools or model.
    """)

    show.takeaways([
        "Save after every model reply and every tool result, and rebuild state on restart through "
        "the same code the live loop uses. Restarting from the top repeats every side effect.",
        "A restored history must pair every tool_use with a tool_result. A call with no result is a "
        "half-finished step, and your own journal cannot tell whether that tool ran.",
        "'Run it again' repeats effects, 'skip it' loses them. Replay becomes safe when the harness "
        "sends the same idempotency key on every attempt and the system that performs the effect "
        "keeps the result ledger.",
        "A checkpoint is more than messages: step and attempt counters, budget reserved before each "
        "call, pending approvals, and the versions of prompt, tools and model.",
        "Resuming is not rewinding. Tell the model it was interrupted, make it read again, and let "
        "every tool that changes something check the current state itself. Sessions, forks and file "
        "checkpoints keep conversations and edited files; money and messages are yours to protect.",
    ])


# TRY THIS (all of these work with --offline)
# 1. In step 4, change crash_at=(2, "D") to crash_at=(2, "C"). The journal and
#    the half-finished call look the same; only the payment system's count
#    changes. That is the whole problem of step 5 in one line.
# 2. In World.release_parts, delete the line `if self.reservation == "held":`
#    and un-indent the two lines under it. The tool is no longer idempotent:
#    find the new "stock count wrong" entries in the tables of steps 5 and 6,
#    and note that the key did not help, because this tool never used one.
# 3. Set MAX_ATTEMPTS = 2 and read step 8 again. Then move the poison from
#    (3, "B") to (3, "A") and explain why the lost lives are no longer billed
#    while the run's own count still grows with each of them.


if __name__ == "__main__":
    run_lesson(main)
