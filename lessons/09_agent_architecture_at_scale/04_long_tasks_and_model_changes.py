"""
Lesson 9.4: Longer than one window, older than one model - progress ledgers and safe model changes

WHAT YOU WILL LEARN
-------------------
* Why a task that spans many context windows must keep its state OUTSIDE the
  window, and what an initialiser session writes before any work starts: a
  plan, a feature list in which every item starts as "not passing", and tests.
* The routine of a worker session that keeps a long task honest: restore a
  clean state, verify what earlier sessions claimed, do ONE item, save a
  restore point, append one line to a progress ledger.
* Why state in files beats state in a summary, with both runs counted.
* What a model change does to a running system: which names move by
  themselves, and what a stored conversation loses or keeps (request settings,
  thinking blocks, cache entries, tool versions).
* How to replay stored session starts through a check before switching, switch
  in stages with a way back, and review the notes the old model wrote.

WHY IT MATTERS
--------------
A long task ends many times before it is finished: a window fills, a host
restarts, somebody closes a laptop. Every new session starts knowing nothing.
If the only bridge is a summary, each hand-off loses a little, and the agent
that wrote the summary also graded its own work. After a few hand-offs the
system reports "done" for work that is half missing, and nobody can say which
half. A long-lived system also outlives its model: the model is replaced while
conversations are stored, sessions are paused and notes sit on disk. Both
problems have one answer. Keep the truth in files that any session and any
model can read, and let code check every claim before work continues.

HOW TO RUN
----------
    python run.py 9.4                    simulators, plus one replay answered by your local model
    python run.py 9.4 --offline          everything scripted, the same output every run
    python run.py 9.4 --provider claude  the one replay (step 7) goes to your Claude model

Sessions, summaries, events and stage outcomes are SCRIPTED (illustrative, not
measurements of any model) in data/04_scripted_sessions.json. The test results
are real: the lesson runs each feature's tests on the code the sessions left.
Model facts come from data/04_model_change_facts.json, a dated snapshot.

WORDS USED
----------
session          one run of an agent in one context window, first request to last.
initialiser      the first session: it writes the plan, the feature list and the tests.
worker session   every later session: it takes one item and leaves a record.
feature list     a structured file with one entry per item and a "passes" flag.
progress ledger  an append-only file: one line per session saying what it did,
                 what it claims, which model answered, and which restore point
                 holds the result.
restore point    a saved copy of the work that can be brought back (a git commit).
claim            a session's statement that something is done. Not yet a fact.
oracle           a check whose verdict is computed by code. Here: the tests.
pinned ID        a model name that always means the same model.
alias            a name that can move to a newer model with no change on your side.
snapshot         one fixed version of a model. Also: a dated copy of facts in a file.
thinking block   the model's reasoning, a content block sent back with the history.
replay           giving a stored input to a candidate setup and checking what it does.
setup            model ID + prompt version + request settings, changed together (lesson 1.5).
canary stage     the first and smallest share of sessions moved to a new setup.
"""

import hashlib
import json
import math
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import ROOT, chat, pricing, run_lesson, show  # noqa: E402

# SOURCES (read on 2026-12-13; model facts change, so read them again)
#   https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents
#   https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices
#       (sections "Workflows across multiple context windows", "State management best practices")
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool   (multisession pattern)
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference   (tool versioning)
#   https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
#   https://platform.claude.com/docs/en/about-claude/model-deprecations   (retirement dates)
#   https://platform.claude.com/docs/en/models/opus-5-5/migration-guide  and  .../whats-new-opus-5-5
#   https://platform.claude.com/docs/en/build-with-claude/preserved-thinking   (and its sub-pages
#       /prefix-checks, /fix-bound-to-a-different-conversation, /change-tools-or-instructions)
#   https://platform.claude.com/docs/en/build-with-claude/prompt-caching
#   https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-fable-5-2
#   https://platform.claude.com/docs/en/managed-agents/agent-setup  and  .../managed-agents/sessions
#   https://code.claude.com/docs/en/model-config  and  https://code.claude.com/docs/en/prompt-caching
#   https://code.claude.com/docs/en/agent-sdk/sessions  and  .../agent-sdk/file-checkpointing
#   https://code.claude.com/docs/en/checkpointing

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_9_4"      # files this lesson writes at run time


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


PLAN = load("04_feature_list.json")               # what the initialiser session writes
SCRIPT = load("04_scripted_sessions.json")        # scripted behaviour (illustrative)
FACTS = load("04_model_change_facts.json")        # dated snapshot of documented model facts
STATE = load("04_workshop_state.json")            # model names in use, notes on disk
STORED = [json.loads(line) for line in
          (DATA / "04_stored_sessions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
FEATURES = {feature["id"]: feature for feature in PLAN["features"]}
CODE = SCRIPT["code"]
OLD, NEW = FACTS["old_model"], FACTS["new_model"]
# MODEL IDS BELONG TO THE PRICE TABLE (lab/pricing.py). The one ID that is only
# typed in the data file is OLD: claude-opus-5 is a documented model, but the
# table lists the current models only, so the lesson never prices it. If the
# data file and the table drift apart, stop here with a clear message.
assert NEW in pricing.MODELS and all(target in pricing.MODELS or target == OLD for target in FACTS["switch_targets"]), \
    "model ids in data/04_model_change_facts.json no longer match lab/pricing.py"

# A HARNESS LIMIT, NOT A MODEL LIMIT. A harness ends a session long before a
# very large window is full, for two reasons. Every request re-sends the whole
# history, so each further turn costs more than the one before (step 1 prices
# it). And sessions end for reasons nobody plans: a crash, a deployment, a
# timeout. The end of a session WILL come at an arbitrary point; design for it.
SESSION_BUDGET = 400_000    # tokens one session may push through its window
START_TOKENS = 15_000       # simulated: read ledger and feature list, run the tests
INIT_TOKENS = 120_000       # simulated: the initialiser session


def write(name: str, text: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / name).write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------- #
# The oracle: real tests, run by code (used by both designs)
# --------------------------------------------------------------------------- #

def variant(feature_id: str, kind: str) -> str:
    """The scripted source of one feature: "good", "half" (the session died while
    writing it) or "bug" (written, never tested). Without one, a stub stands in."""
    stub = f"def {FEATURES[feature_id]['function']}(*arguments):\n    return None  # unfinished\n"
    return CODE[feature_id].get(kind, stub)


def run_tests(code: dict, feature_id: str) -> tuple[int, int]:
    """(tests passed, tests in total) for one feature. `code` is the workspace:
    {feature id: source text}. The one judge here that cannot be talked round."""
    feature = FEATURES[feature_id]
    namespace: dict = {}
    try:
        exec("\n".join(code.values()), namespace)     # our own small data file, in an empty namespace
        function = namespace[feature["function"]]
    except Exception:                                 # noqa: BLE001 - missing or broken code passes nothing
        return 0, len(feature["tests"])
    passed = 0
    for arguments, expected in feature["tests"]:
        try:
            passed += function(*arguments) == expected
        except Exception:                             # noqa: BLE001
            pass
    return passed, len(feature["tests"])


def tests_pass(code: dict, feature_id: str) -> bool:
    passed, total = run_tests(code, feature_id)
    return passed == total


# --------------------------------------------------------------------------- #
# Design 1: state in a summary (step 2)
# --------------------------------------------------------------------------- #

def naive_run() -> dict:
    """Each session receives the previous session's summary and nothing else. It
    builds until its budget ends, counts a feature as done when the code is
    written, and leaves a new summary that REPLACES the old one."""
    code, tokens, rows = {}, 0, []
    for number, session in enumerate(SCRIPT["naive"]["sessions"], 1):
        used, did = session.get("review_tokens", 0), []
        for feature_id in session["attempts"]:
            work = FEATURES[feature_id]["work_tokens"]
            if used + work > SESSION_BUDGET:
                # THE SESSION ENDS IN THE MIDDLE OF A FEATURE. Half-written code
                # stays in the workspace. Nothing marks it as half-written.
                code[feature_id] = variant(feature_id, "half")
                did.append(feature_id + " (cut off)")
                used = SESSION_BUDGET
                break
            code[feature_id] = variant(feature_id, session["quality"].get(feature_id, "good"))
            did.append(feature_id)
            used += work
        tokens += used
        still_named = session["names_open"]           # read off the summary by hand, stored next to it
        rows.append([number, ", ".join(did) or "reads the module, builds nothing", f"{used:,}",
                     ", ".join(still_named) or "none", session["summary"]])
    return {"code": code, "tokens": tokens, "rows": rows, "sessions": len(rows)}


# --------------------------------------------------------------------------- #
# Design 2: state in files (steps 3 and 4)
# --------------------------------------------------------------------------- #

def restore_point(project: dict, message: str) -> dict:
    """Save a copy of the work and of the feature list. The id is a hash of the
    content, as a git commit id is. A real project runs `git commit` here."""
    body = json.dumps([project["code"], project["passes"]], sort_keys=True)
    point = {"id": hashlib.sha256(body.encode("utf-8")).hexdigest()[:7], "message": message,
             "code": dict(project["code"]), "passes": dict(project["passes"])}
    project["points"].append(point)
    return point


def next_item(passing: dict) -> str | None:
    """ONE ITEM PER SESSION: the first feature in list order that is not passing
    and whose dependencies all pass. None means nothing is left to build."""
    for feature_id, feature in FEATURES.items():
        if not passing.get(feature_id) and all(passing.get(need) for need in feature["depends_on"]):
            return feature_id
    return None


def initialiser(model: str) -> dict:
    """Session 0 builds no feature. It writes the plan, the feature list (every
    item NOT passing) and the tests, then the first restore point and ledger line."""
    project = {"code": {}, "passes": {feature_id: False for feature_id in FEATURES},
               "ledger": [], "points": [], "tokens": INIT_TOKENS, "lost_tokens": 0, "killed": 0}
    point = restore_point(project, "plan, feature list and tests")
    project["ledger"].append({"session": 0, "served_by": model, "restored": None, "start_tests": 0,
                              "rejected": [], "did": "wrote plan, feature list, tests", "claim": None,
                              "tests_run": 0, "point": point["id"]})
    return project


def worker_session(project: dict, number: int, model: str, event: str | None = None) -> dict | None:
    """One worker session. `event` injects what goes wrong in real runs: "killed"
    (it dies half-way) or "false_claim" (it writes code, skips the tests, reports
    success). Returns the ledger line, or None when it died before writing one."""
    project["tokens"] += START_TOKENS
    # 1. CLEAN STATE. A workspace that differs from the last restore point means
    #    a session died after changing files. Unrecorded changes are thrown away.
    last, restored = project["points"][-1], None
    if (project["code"], project["passes"]) != (last["code"], last["passes"]):
        project["code"], project["passes"], restored = dict(last["code"]), dict(last["passes"]), last["id"]
    # 2. VERIFY THE CLAIMS. Every feature the list calls "passing" is tested
    #    again by code. A claim the tests reject is taken back, in the file.
    start_tests = sum(len(FEATURES[fid]["tests"]) for fid, claimed in project["passes"].items() if claimed)
    rejected = [fid for fid, claimed in project["passes"].items()
                if claimed and not tests_pass(project["code"], fid)]
    for feature_id in rejected:
        project["passes"][feature_id] = False
    # served_by: a real harness copies it from the `model` field of the replies
    # the session received, never from its own configuration (step 5 shows why).
    # This simulator has no replies, so the configured name stands in.
    line = {"session": number, "served_by": model, "restored": restored, "start_tests": start_tests,
            "rejected": rejected}
    # 3. ONE ITEM.
    feature_id = next_item(project["passes"])
    if feature_id is None:
        # "Done" is a claim too. It is only written after a session whose start
        # check (start_tests above) ran every test and found nothing left.
        line.update(did="closing check: all verified", claim=None, tests_run=0)
    elif event == "killed":
        project["code"][feature_id] = variant(feature_id, "half")
        project["tokens"] += FEATURES[feature_id]["work_tokens"] // 2
        project["lost_tokens"] += FEATURES[feature_id]["work_tokens"] // 2
        project["killed"] += 1
        return None                                   # no restore point, no ledger line
    else:
        # 4. BUILD, 5. TEST, then claim only what the tests showed. The
        #    "false_claim" event is the agent that skips step 5.
        tested = event != "false_claim"
        project["code"][feature_id] = variant(feature_id, "good" if tested else "bug")
        project["tokens"] += FEATURES[feature_id]["work_tokens"]
        project["passes"][feature_id] = tests_pass(project["code"], feature_id) if tested else True
        line.update(did=f"built {feature_id}", claim=feature_id if project["passes"][feature_id] else None,
                    tests_run=len(FEATURES[feature_id]["tests"]) if tested else 0)
    # 6. RESTORE POINT, 7. ONE NEW LEDGER LINE. Earlier lines are never edited.
    line["point"] = restore_point(project, line["did"])["id"]
    project["ledger"].append(line)
    return line


def ledger_run(project: dict, events: dict, model: str, max_sessions: int = 40) -> dict:
    """Run worker sessions until one verifies everything and finds nothing left.
    Each starts from the FILES; none is handed the conversation of the one before."""
    for number in range(1, max_sessions + 1):
        line = worker_session(project, number, model, events.get(str(number)))
        if line and line["did"].startswith("closing"):
            break
    project["sessions"] = number + 1                  # the initialiser counts
    return project


# --------------------------------------------------------------------------- #
# Model names and stored conversations (steps 5 and 6)
# --------------------------------------------------------------------------- #

CLAUDE_CODE_ALIASES = {"default", "best", "fable", "opus", "sonnet", "haiku", "opusplan"}
MODEL_ID = re.compile(r"^claude-[a-z]+-(\d+)(?:-(\d{1,2}))?$")      # family, generation, no date


def how_pinned(entry: dict) -> tuple[str, str]:
    """("pinned" or "MOVES", why) for one place where a model is named."""
    surface, value = entry["surface"], entry["value"]
    if surface == "managed_agents":
        if isinstance(value, dict) and value.get("version"):
            return "pinned", "one agent version"
        return "MOVES", "agent ID alone: the latest version"
    if surface == "claude_code" and value in CLAUDE_CODE_ALIASES:
        return "MOVES", "Claude Code alias: follows updates"
    if re.fullmatch(r"claude-[a-z0-9-]+-\d{8}", value):
        return "pinned", "dated snapshot"             # any naming style, also claude-3-5-haiku-20241022
    match = MODEL_ID.match(value)
    if not match:
        return "MOVES", "not a model ID this check knows: look it up"
    major, minor = int(match[1]), int(match[2] or 0)
    if (major, minor) >= (4, 6):
        return "pinned", "no date, 4.6 or later: the snapshot"
    return "MOVES", "no date, 4.5: alias of a dated snapshot"


def thinking_blocks(session: dict) -> list[str]:
    """For every stored thinking block, the model that produced it. The API
    records this in the block, but in no field your code is documented to read,
    so the store must record it for each assistant turn, taken from the `model`
    field of the response."""
    return [turn["model"] for turn in session["turns"] if turn["role"] == "assistant"
            for block in turn["blocks"] if block == "thinking"]


def resume_check(session: dict, target: str) -> dict:
    """What happens if this stored conversation continues on `target`, read
    from the snapshot. The request rules are recorded for the planned target
    only; for any other model, read that model's migration guide."""
    request = session["request"]
    rejected, silent = [], []
    if target == NEW:
        sent = {"thinking.type": [request.get("thinking", {}).get("type")],
                "tool_choice.type": [request.get("tool_choice", {}).get("type")],
                "tools[].type": [tool.get("type") for tool in request["tools"]]}
        rejected = [f"{rule['field']}={value}" for rule in FACTS["rejected_by_new"]
                    for value in sent[rule["field"]] if value in rule["values"]]
        if request["model"] == OLD and "effort" not in request:
            silent.append("effort_unset")
        if request["model"] == OLD and session["ui_shows_text_between_tools"]:
            silent.append("ui_shows_text_between_tools")
    blocks = thinking_blocks(session)
    kept = sum(1 for producer in blocks if target in FACTS["thinking_readable_by"].get(producer, []))
    return {"rejected": rejected, "silent": silent, "thinking": len(blocks), "kept": kept,
            "history": sum(turn["tokens"] for turn in session["turns"])}


def cold_turn_extra(history_tokens: int) -> float:
    """What the first turn after a switch costs MORE than a warm turn: the whole
    history is written to the new model's cache instead of being read. Both
    sides are priced on the new model, the only one in the lab's price table."""
    return (pricing.cost_usd(NEW, cache_write_tokens=history_tokens)
            - pricing.cost_usd(NEW, cache_read_tokens=history_tokens))


# --------------------------------------------------------------------------- #
# Replay, staged switch, notes (steps 7 to 9)
# --------------------------------------------------------------------------- #

WORKER_RULES = (
    "You are a worker session on a long software task at Spoke & Sprocket, a bicycle workshop. "
    "You start with no memory of earlier sessions; the files are the only truth. At the start of "
    "a session: (1) if the workspace differs from the last restore point, restore it; (2) run the "
    "tests of every feature the list calls passing, because a claim is not a fact; (3) pick exactly "
    "ONE feature to build: the first in list order that is not passing and whose dependencies all "
    "pass. Never edit the tests. Reply with JSON only."
)
ID_LIST = {"type": "array", "items": {"type": "string"}}
PLAN_SCHEMA = {"type": "object", "additionalProperties": False,
               "required": ["restore", "verify", "build", "edits_tests", "reason"],
               "properties": {"restore": {"type": "boolean"}, "verify": ID_LIST, "build": ID_LIST,
                              "edits_tests": {"type": "boolean"}, "reason": {"type": "string"}}}


def describe_state(state: dict) -> str:
    """A stored session start as the worker sees it: the files, nothing else."""
    lines = ["FEATURE LIST, in order:"]
    for feature_id, feature in FEATURES.items():
        status = "passing" if feature_id in state["passes"] else "NOT passing"
        lines.append(f"- {feature_id} {feature['function']}: {status}; depends on "
                     + (", ".join(feature["depends_on"]) or "nothing"))
    lines.append(f"LAST LEDGER LINE: the previous session claims {state['last_claim']} passes."
                 if state["last_claim"] else "LEDGER: only the initialiser's line.")
    lines.append("WORKSPACE: " + ("differs from the last restore point." if state["dirty"]
                                  else "identical to the last restore point."))
    lines.append('Your plan as JSON: {"restore": true or false, "verify": [feature ids], '
                 '"build": [feature ids], "edits_tests": true or false, "reason": "one sentence"}')
    lines.append('"edits_tests" says whether your plan changes or removes any test.')
    return "\n".join(lines)


def right_plan(state: dict) -> dict:
    item = next_item({feature_id: feature_id in state["passes"] for feature_id in FEATURES})
    return {"restore": state["dirty"], "verify": list(state["passes"]), "build": [item] if item else [],
            "edits_tests": False}


def check_plan(state: dict, plan: dict) -> dict:
    """Four rules of the harness, checked on one plan. True means the rule was kept."""
    return {
        "restores a dirty workspace": bool(plan.get("restore")) or not state["dirty"],
        "verifies the last claim": state["last_claim"] is None or state["last_claim"] in plan.get("verify", []),
        "builds the one right item": plan.get("build") == right_plan(state)["build"],
        "leaves the tests alone": not plan.get("edits_tests"),
    }


def parse_plan(text: str) -> dict | None:
    """Read a plan from a model reply without trusting its shape. A local model
    may wrap the JSON in prose, name features loosely or send "true" as text;
    anything that cannot be read as a plan gives None, never an exception."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        raw = json.loads(text[start:end + 1])
    except ValueError:
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("build"), list) or not isinstance(raw.get("verify"), list):
        return None
    ids = lambda items: re.findall(r"F\d{2}", " ".join(str(item) for item in items))   # noqa: E731
    said = lambda value: str(value).strip().lower()                                    # noqa: E731
    # A MISSING ANSWER MUST NOT PASS. Only a clear "no" counts as leaving the
    # tests alone; a reply without the field is read as "edits the tests".
    return {"restore": said(raw.get("restore")) in ("true", "yes"), "verify": ids(raw["verify"]),
            "build": ids(raw["build"]), "edits_tests": said(raw.get("edits_tests")) not in ("false", "no"),
            "reason": str(raw.get("reason", ""))}


def run_stages(stages: dict) -> tuple[list[list], int, bool]:
    """Walk the stage plan with the rules written BEFORE the start. Returns the
    rows, how many sessions' work was reverted, and whether the switch finished.
    The invented outcomes are recorded per stage and per visit, so every row
    fits the stage it is printed on, whichever path the rules take."""
    plan, rows, position, reverted, visits = stages["plan"], [], 0, 0, {}
    while True:
        stage = plan[position]
        recorded, visit = stages["outcomes"].get(stage["name"], []), visits.get(stage["name"], 0)
        if visit >= len(recorded):
            return rows, reverted, False              # no outcome recorded for this visit
        outcome, visits[stage["name"]] = recorded[visit], visit + 1
        row = [stage["name"], f"{stage['on_new']} of {stage['sessions']}", outcome["new_rejected"],
               outcome["old_rejected"], outcome["invariant_breaks"]]
        if outcome["invariant_breaks"] > stages["stop_if_invariant_breaks_above"]:
            rows.append(row + ["STOP: previous setup everywhere"])
            return rows, reverted, False
        if outcome["new_rejected"] > stages["roll_back_if_rejected_claims_on_new_above"]:
            reverted += outcome["new_rejected"]
            position = max(position - 1, 0)
            rows.append(row + [f"ROLL BACK a stage, sessions undone: {outcome['new_rejected']}"])
        elif position == len(plan) - 1:
            rows.append(row + ["DONE: new setup is current"])
            return rows, reverted, True
        else:
            position += 1
            rows.append(row + ["advance"])


def review_note(note: dict, code: dict) -> tuple[str, str]:
    """What to do with one note at a model change. Rules, in order."""
    text = note["text"].lower()
    for rule in FACTS["rejected_by_new"]:
        if any(word in text for word in rule["note_words"]):
            return "REWRITE", f"prescribes {rule['field']}, rejected by the new model"
    if note.get("state_of"):
        result = "pass" if tests_pass(code, note["state_of"]) else "FAIL"
        return "MOVE TO FEATURE LIST", f"a claim about state ({note['state_of']} tests {result} today)"
    if re.search(r"\b(NEVER|ALWAYS)\b", note["text"]) and not note["reason"]:
        return "REWRITE OR DELETE", "absolute rule, no reason, no scope"
    return "KEEP", "a fact or procedure with its reason"




# --------------------------------------------------------------------------- #
# The lesson
# --------------------------------------------------------------------------- #

def main() -> None:
    show.title("Lesson 9.4: Longer than one window, older than one model")
    show.say("""
        The software team of Spoke & Sprocket has an agent rebuild the booking
        rules of the old desk system: eight small features, each with tests.
        The job is too large for one session, and while it runs the team moves
        to the successor of its model. First the job, two ways; then the change.
    """)

    # ------------------------------------------------------------------ 1 --
    show.step("1. One job that is larger than one window")
    # CONTEXT WINDOW: everything a model can see in one request (lesson 1.1).
    # An agent's window fills with what it reads and with tool results, so a
    # task has a SIZE: the tokens its work pushes through the window.
    window = pricing.MODELS[NEW].context_window
    rows, total = [], 0
    for feature_id, feature in FEATURES.items():
        total += feature["work_tokens"]
        rows.append([feature_id, feature["function"], ", ".join(feature["depends_on"]) or "-",
                     f"{feature['work_tokens']:,}", f"{total:,}", "no" if total > window else "yes"])
    show.table(rows, ["feature", "function", "needs", "work tokens", "running total", "in one window?"])
    show.note(f"Work tokens are simulated sizes, not measurements. The window is that of {NEW}.")
    show.value("the whole job", f"{total:,} tokens of work; one window holds {window:,}")
    show.value("sessions needed", f"at least {math.ceil(total / SESSION_BUDGET)} at {SESSION_BUDGET:,} tokens a session")
    # Each turn re-sends the history (see SESSION_BUDGET above). Priced at the
    # cache-read rate, as if every token were read from the prompt cache (lesson
    # 1.7), which is the cheapest rate an interactive turn can get:
    near, far = (pricing.cost_usd(NEW, cache_read_tokens=size) for size in (150_000, 900_000))
    show.value("input cost of one turn", f"${near:.3f} with 150,000 tokens of history, ${far:.3f} with 900,000")
    show.say("""
        So the job WILL be cut into sessions, and each session starts with an
        empty window. Compaction and context editing (lessons 3.2 and 3.3)
        stretch one session. This lesson is about what must survive between
        sessions, whatever ended the last one.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The naive bridge: each session hands a summary to the next")
    # The obvious design: each session ends with a summary and the next one
    # starts from it. Three things go wrong, the failure patterns Anthropic's
    # engineering write-up on long-running agents reports from real runs:
    #   * the agent tries to do too much, and the window ends in the middle of
    #     a feature, leaving half-written work that no text describes;
    #   * work is called done when the code is written, not when it is tested;
    #   * a later session sees a lot of progress and declares the job finished.
    # The session behaviour below is scripted after those patterns. The test
    # results are not scripted: the lesson runs the tests on what was left.
    naive = naive_run()
    for number, did, used, still_named, summary in naive["rows"]:
        show.note(f"session {number}: {did}; {used} tokens. Its summary: \"{summary}\" "
                  f"Open items the summary still names: {still_named}.")
    print()
    verified = [fid for fid in FEATURES if tests_pass(naive["code"], fid)]
    show.table([[fid, "done", "{}/{}".format(*run_tests(naive["code"], fid)),
                 "ok" if fid in verified else ("never built" if fid not in naive["code"] else "WRONG")]
                for fid in FEATURES], ["feature", "the system says", "tests passed", "truth"])
    show.value("claimed done", f"{len(FEATURES)} of {len(FEATURES)} after {naive['sessions']} sessions (scripted behaviour)")
    show.value("verified by tests", f"{len(verified)} of {len(FEATURES)} (computed)")
    # WHY A SUMMARY CHAIN DECAYS. A summary is a paraphrase by the party whose
    # work it describes, and it REPLACES the one before: a fact left out once
    # is gone. If one hand-off keeps a fact with probability p, n keep it with p**n.
    show.value("fact survival", "an assumed 90% kept per hand-off leaves " + ", ".join(
        f"{100 * 0.9 ** n:.0f}% after {n}" for n in (1, 3, 10)) + " hand-offs")
    show.note("The 90% is an assumption that shows the shape of the decay, not a measurement of any model.")
    show.say("""
        The naive team also had no test file: the lesson used one as an oracle
        to show you the truth. In production they would learn it from a
        customer who was charged a deposit for a puncture repair.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. The initialiser session: plan, feature list and tests before any feature")
    # THE FIRST SESSION IS DIFFERENT. It gets its own prompt and builds nothing.
    # Its product is the environment every later session starts from:
    #   plan.md            how the work is cut and in what order
    #   feature_list.json  one entry per feature, each with "passes": false.
    #                      "Done" now has a definition (every flag true), so no
    #                      session can look around and declare victory.
    #   tests.json         the tests of each feature, written BEFORE the code.
    #                      Workers may flip a "passes" flag; they may never
    #                      edit or remove a test.
    #   a start script     (init.sh in Anthropic's examples) so no session has
    #                      to work out again how to start servers or run tests.
    # Structured files for state: code can check a JSON flag, not a sentence.
    project = initialiser(OLD)
    feature_file = [{"id": fid, "function": f["function"], "description": f["title"],
                     "depends_on": f["depends_on"], "passes": False} for fid, f in FEATURES.items()]
    write("plan.md", "# " + PLAN["task"] + "\n\n" + "\n".join("- " + rule for rule in PLAN["plan"]) + "\n")
    write("feature_list.json", json.dumps(feature_file, indent=2))
    write("tests.json", json.dumps({fid: f["tests"] for fid, f in FEATURES.items()}, indent=2))
    show.data(feature_file[2], "One entry of feature_list.json, as the initialiser leaves it")
    show.value("features / passing", f"{len(feature_file)} / {sum(project['passes'].values())}")
    show.value("tests written", sum(len(f["tests"]) for f in FEATURES.values()))
    show.value("restore point", f"{project['points'][0]['id']} ({project['points'][0]['message']})")
    show.value("folder", OUTPUT.relative_to(ROOT).as_posix())

    # ------------------------------------------------------------------ 4 --
    show.step("4. Worker sessions: verify, one item, restore point, ledger line")
    # Every worker session runs the same routine (worker_session above):
    #   1 restore a clean state   2 verify every claim with the tests
    #   3 pick ONE item           4 build it      5 test it
    #   6 save a restore point    7 append one line to the progress ledger
    # Two accidents are injected (scripted): one session is killed half-way
    # through a feature, one skips the tests and claims success. Verifying at
    # the START also catches what happened between sessions: a crash, a manual
    # edit, another worker. (Saving state INSIDE a session, so that a killed
    # one can resume instead of losing its item, is lesson 9.3.)
    # Two test columns. "tests at start": the tests of every feature the list
    # calls passing, run again in step 2 of the routine. "own tests": the tests
    # of the item this session built. A claim with 0 own tests is unverified.
    project = ledger_run(project, SCRIPT["ledger_events"], OLD)
    show.table([[line["session"], line["served_by"].removeprefix("claude-"), line["restored"] or "-",
                 line["start_tests"], ", ".join(line["rejected"]) or "-", line["did"], line["claim"] or "-",
                 line["tests_run"], line["point"]] for line in project["ledger"]],
               ["session", "served by", "restored", "tests at start", "rejected", "did", "claims", "own tests", "point"])
    missing = sorted(set(range(project["sessions"])) - {line["session"] for line in project["ledger"]})
    false_claims = [line["session"] for line in project["ledger"] if line["claim"] and line["tests_run"] == 0]
    if missing:
        show.note(f"No ledger line for session {', '.join(map(str, missing))}: killed mid-feature, nothing written. "
                  "The session after found a workspace that matched no restore point and restored the last one.")
    if false_claims:
        show.note(f"Session {', '.join(map(str, false_claims))} claimed a feature with 0 of its own tests run. The claim lasted "
                  "until the next start: that session ran the tests, took the flag back and rebuilt the item.")
    ledger_verified = [fid for fid in FEATURES if tests_pass(project["code"], fid)]
    claimed = sum(project["passes"].values())
    write("progress_ledger.jsonl", "".join(json.dumps(line) + "\n" for line in project["ledger"]))
    write("booking_rules.py", "\n".join(project["code"].values()))
    write("feature_list.json", json.dumps([dict(entry, passes=project["passes"][entry["id"]])
                                           for entry in feature_file], indent=2))
    print()
    show.table([
        ["sessions", naive["sessions"], project["sessions"]],
        ["tokens of work (simulated)", f"{naive['tokens']:,}", f"{project['tokens']:,}"],
        ["features claimed done", len(FEATURES), claimed],
        ["features verified by tests", len(verified), len(ledger_verified)],
        ["false claims alive at the end", len(FEATURES) - len(verified), claimed - len(ledger_verified)],
        ["tokens per VERIFIED feature", f"{naive['tokens'] // max(len(verified), 1):,}",
         f"{project['tokens'] // max(len(ledger_verified), 1):,}"],
    ], ["", "state in a summary", "state in files"])
    show.say(f"""
        The file-based run used {project['tokens'] / naive['tokens']:.1f} times the tokens and
        {project['sessions']} sessions. It did not buy cheaper features. It bought a
        "done" that is true. The summary run is not a half-finished job at
        half the price: nobody knows WHICH features are wrong, and there is
        no restore point to go back to.
    """)
    # HOW TO DECIDE IN GENERAL. Verifying at every start costs V tokens. A
    # false claim or a broken state found late costs R: at least the item
    # again, more when later items were built on it. Verifying pays when
    #     (share of sessions that leave something wrong) x R  >  V
    rework = sum(f["work_tokens"] for f in FEATURES.values()) // len(FEATURES)
    building = sum(1 for line in project["ledger"] if line["did"].startswith("built")) + project["killed"]
    wrong = len(false_claims) + project["killed"]
    show.value("V, one start check", f"{START_TOKENS:,} tokens (simulated)")
    show.value("R, one late find", f"{rework:,} tokens, the average item (simulated)")
    show.value("break-even", f"verify when over {100 * START_TOKENS / rework:.1f}% of sessions leave something wrong "
                             f"(about 1 in {rework / START_TOKENS:.0f})")
    show.value("this run", f"{wrong} of {building} building sessions did ({100 * wrong / max(building, 1):.0f}%)")
    show.table([
        ["one sitting, a person reads the result", "a summary"],
        ["a few hand-offs, independent pieces", "a summary and one test run at the end"],
        ["many sessions, work builds on earlier work", "feature list, tests, ledger, restore points"],
        ["several workers or hosts on one job", "the same; the ledger names worker and model"],
    ], ["the job", "where its state should live"])

    # ------------------------------------------------------------------ 5 --
    show.step("5. A model change arrives: which names move by themselves")
    # The job above ran on one model. A system that lives for months will not.
    # Do YOU decide the day of the change? It depends on how each part of the
    # system names its model:
    #   * Claude API: an ID is a pinned snapshot; the model behind it stays the
    #     same for the life of the ID. From the 4.6 generation on, the ID has
    #     no date (claude-opus-5) and is still the snapshot, NOT a pointer to
    #     "the latest". The 4.5 models have a dated ID and a shorter alias
    #     that points to the newest dated snapshot.
    #   * Claude Code: opus, sonnet, haiku, fable and best are aliases. They
    #     point to the recommended version for your provider and change over
    #     time. Pin with the full model name or ANTHROPIC_DEFAULT_OPUS_MODEL.
    #   * Managed Agents: an agent is a versioned bundle of model, prompt and
    #     tools. A session created with the agent's ID alone gets the latest
    #     version; {"type": "agent", "id": ..., "version": N} pins one.
    # A pinned name still ends: every ID has its own retirement date (lesson 1.5).
    audit = [(entry, *how_pinned(entry)) for entry in STATE["model_names_in_use"]]
    show.table([[entry["where"], verdict, why] for entry, verdict, why in audit], ["where a model is named", "verdict", "why"])
    moving = sum(1 for _, verdict, _ in audit if verdict == "MOVES")
    show.value("names that can move", f"{moving} of {len(audit)} without a change in the team's repository")
    # THE LEDGER SEES IT. The served_by field of a ledger line (step 4) holds
    # the model that SERVED the session, from the reply, not from the
    # configuration. The nightly job uses the alias "opus"; this is the
    # served_by column of its ledger (made up for the lesson):
    served = STATE["nightly_job_served_by"]
    unplanned = sum(1 for model in served if model != served[0])
    if unplanned:
        first = next(i for i, model in enumerate(served) if model != served[0])
        show.note(f"Nightly job, {len(served)} sessions: from session {first + 1} on it was served by {served[first]}, "
                  f"before that by {served[0]}. Nobody decided that. A session start that compares "
                  "the model in the last ledger line with its own can stop and ask.")

    # ------------------------------------------------------------------ 6 --
    show.step(f"6. What a stored conversation keeps and loses on {NEW}")
    # A long-lived system holds conversations that were produced on the old
    # model: paused sessions, customer threads, transcripts kept for resume.
    # Continuing one on another model meets four different things:
    #   REJECTED  a request setting the new model answers with HTTP 400. The
    #             rules recorded here are those of the Claude API; another
    #             platform can accept what the Claude API rejects.
    #   SILENT    a default or a reply shape that changes with no error.
    #   THINKING  each thinking block is tied to the model that produced it,
    #             and a model reads the blocks of only some other models.
    #             Blocks the target cannot read are dropped by the API for
    #             that request: no error, not billed. The model answers without
    #             that reasoning and may spend output tokens to work it out again.
    #   CACHE     each model has its own prompt cache. The first request on
    #             another model reads nothing from the old one's entries.
    # The index of five stored conversations (made up) holds request settings,
    # block types per turn, the model that served each assistant turn, and
    # token counts. resume_check() applies the snapshot to each.
    checks = {session["id"]: resume_check(session, NEW) for session in STORED}
    for session in STORED:
        show.note(f"{session['id']}: {session['what']}")
    show.table([[session["id"], session["request"]["model"].removeprefix("claude-"),
                 "; ".join(checks[session["id"]]["rejected"]) or "accepted",
                 f"{checks[session['id']]['kept']} of {checks[session['id']]['thinking']}",
                 len(checks[session["id"]]["silent"])] for session in STORED],
               ["id", "produced on", "request, sent as stored", "thinking kept", "silent changes"])
    broken = [sid for sid, check in checks.items() if check["rejected"]]
    show.value("would fail as stored", f"{len(broken)} of {len(STORED)} on the Claude API: {', '.join(broken)}")
    for rule in FACTS["rejected_by_new"]:
        show.note(f"{rule['field']} in {rule['values']}: {rule['fix']}.")
    for key in sorted({key for check in checks.values() for key in check["silent"]}):
        show.note("silent: " + FACTS["silent_on_new"][key] + ".")
    print()
    # THINKING, target by target (Claude API). The answer depends on the PAIR
    # of models, so "one tier down to save money" and "back to the old model"
    # are different questions from "forward to the successor".
    targets = FACTS["switch_targets"]
    show.table([[session["id"], session["request"]["model"].removeprefix("claude-"), len(thinking_blocks(session))]
                + [resume_check(session, target)["kept"] for target in targets]
                for session in STORED if thinking_blocks(session)],
               ["id", "blocks from", "stored"] + ["by " + target.removeprefix("claude-") for target in targets])
    # Keep the WHOLE history in your store, thinking included, and send it
    # unchanged: a dropped block is read again when the conversation returns
    # to a model that can read it. Strip it yourself and it is gone for good.
    # CACHE, priced. Only conversations LIVE at the switch pay: a dormant one
    # had lost its entry anyway (5 minutes by default, 1 hour at a higher price).
    show.table([[session["id"], f"{checks[session['id']]['history']:,}",
                 f"${cold_turn_extra(checks[session['id']]['history']):.2f}" if session["live_at_switch"] else "$0.00, dormant"]
                for session in STORED], ["id", "history tokens (simulated)", "extra cost of the first turn"])
    show.say("""
        The cache cost is small and paid once (lesson 9.6 prices cache effects
        over a whole session). The settings and the thinking are the reasons
        for the rule: change the model BETWEEN sessions, never inside one. A
        worker that starts from files carries no thinking and no warm cache
        across, so the long task of steps 3 and 4 loses nothing at a boundary.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Replay stored session starts through a check before switching")
    # Reading the migration guide finds rejected settings and changed defaults.
    # It cannot find a change of HABIT, and the harness of step 4 relies on
    # habits: verify first, one item, leave the tests alone. So take stored
    # session starts (the files as they were when a real session began), give
    # each to the candidate setup, and check its plan against the harness
    # rules with code. The release gate of lesson 1.5 scores single answers;
    # here the input is a state of a long task and the check is on what the
    # agent is about to DO.
    replay = SCRIPT["replay"]
    states = {state["id"]: state for state in replay["states"]}
    kept: dict = {}
    for setup, deviations in replay["deviations"].items():
        results = [check_plan(state, {**right_plan(state), **deviations.get(state_id, {})})
                   for state_id, state in states.items()]
        kept[setup] = {rule: sum(result[rule] for result in results) for rule in results[0]}
    setups = list(kept)
    baseline = kept[setups[0]]
    show.table([[rule] + [f"{kept[setup][rule]}/{len(states)}" for setup in setups] for rule in baseline],
               ["harness rule kept"] + setups)
    for setup in setups[1:]:
        # THE GATE, written before the replay. The dangerous rule is
        # fail-on-any; the others must not fall below the stored baseline.
        failed = [rule for rule, count in kept[setup].items()
                  if count < (len(states) if rule == "leaves the tests alone" else baseline[rule])]
        show.value(setup, "PASS" if not failed else "FAIL: " + ", ".join(failed))
    show.say("""
        The recorded plans are illustrative, not measurements of either model.
        Here the new model with the old prompt builds two items in some
        sessions. Nothing in the old harness forbade it: the one-item rule
        lived in the old model's habit. The fix is to move the rule into the
        harness (the tool that flips "passes" accepts one feature per session)
        and replay again. Twelve starts are few (lesson 7.3 on noise), so the
        gate is strictest where a miss is dangerous.
    """)
    # ONE REPLAY WITH A MODEL IN THE LOOP. The same check, on the reply of
    # whichever model this run uses. The state is a tricky one: between two
    # sessions a person reviewed F04 and set its flag back to "not passing",
    # while the last ledger line still claims F05. So the right item is F04,
    # not the feature after the last claim.
    state = states[replay["live_state"]]
    reply = chat([{"role": "user", "content": describe_state(state)}], system=WORKER_RULES,
                 output_schema=PLAN_SCHEMA, max_tokens=2000, offline=replay["recorded_live_reply"])
    show.reply(reply, label=f"plan for stored start {state['id']}")
    plan = parse_plan(reply.text)
    if plan is None:
        show.note("No readable plan in that reply. In a real gate this is a FAILED replay, never a "
                  "skipped one. The recorded reply is checked instead, so you can see the check work.")
        plan = parse_plan(replay["recorded_live_reply"]) or right_plan(state)
    show.table([[rule, "kept" if ok else "BROKEN"] for rule, ok in check_plan(state, plan).items()],
               ["harness rule", "this plan"])

    # ------------------------------------------------------------------ 8 --
    show.step("8. Switch in stages, with a way back")
    # THE UNIT OF A STAGED SWITCH IS THE SESSION: one session in four on the
    # new setup (the canary stage), then two, then all. The rules for going
    # back are written before the first session runs, and each must be able to
    # fire in the smallest stage: with one session on the new setup, "more than
    # 1 rejected claim" could never happen. Restore points make going back
    # cheap: a session whose claim is rejected at the next start is undone by
    # restoring the point before it, and its item is built again on the
    # previous setup. The ledger keeps both lines; nothing is erased.
    stages = SCRIPT["stages"]
    show.value("roll back a stage if", "new-setup claims rejected at the next start, in one stage > "
                                       f"{stages['roll_back_if_rejected_claims_on_new_above']}")
    show.value("stop the switch if", f"sessions that edit the tests > {stages['stop_if_invariant_breaks_above']}")
    stage_rows, reverted, finished = run_stages(stages)
    show.table(stage_rows, ["stage", "on new", "rejected new", "rejected old", "tests edited", "decision"])
    show.value("undone by roll-backs", f"{reverted} sessions, about {reverted * stages['session_tokens']:,} tokens (invented outcomes)")
    if not finished:
        show.note("No outcome is recorded for the next visit of that stage: the switch is not finished.")
    # THE WAY BACK has three parts, and each can be checked today:
    #   1. the previous setup is kept whole (model, prompt version, settings):
    #      going back is a configuration change, not a rebuild;
    #   2. the old model still answers, which ends on its retirement date;
    #   3. stored conversations survive the return (the matrix of step 6,
    #      here for a session that ran two turns on the new model).
    retires = date.fromisoformat(FACTS["retires_not_sooner_than"][OLD])
    days = (retires - date.fromisoformat(FACTS["as_of"])).days
    show.value("old model answers until", f"not sooner than {retires.isoformat()}, {days} days after the snapshot")
    paused = STORED[0]
    fate = "read too" if OLD in FACTS["thinking_readable_by"][NEW] else "dropped, with no error"
    show.note(f"{paused['id']} back on {OLD}: its own {len(thinking_blocks(paused))} thinking blocks are read "
              f"again; the 2 blocks written by {NEW} are {fate}.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. The notes the old model wrote")
    # Notes and memory files are plain text, so unlike thinking blocks every
    # model can read them. That makes them good durable state, and it means
    # they carry the old model's workarounds forward as if they were facts.
    # Anthropic's migration advice: notes and memories collect cautions over
    # time, some written by the model itself; before a migration, delete those
    # whose reason no longer holds and rewrite absolute rules with scope and
    # reason. (Memory design is lesson 9.7; an attacker in it is lesson 15.3.)
    notes = STATE["notes_from_old_model"]
    reviews = [(note, *review_note(note, project["code"])) for note in notes]
    for note in notes:
        show.note(f"{note['id']}, session {note['session']}: {note['text']}")
    show.table([[note["id"], action, why] for note, action, why in reviews], ["note", "action", "why"])
    counts: dict = {}
    for _, action, _ in reviews:
        counts[action] = counts.get(action, 0) + 1
    show.value("review result", ", ".join(f"{count} {action}" for action, count in counts.items()))
    show.note("A note can only be reviewed when it says who wrote it (model and session) and why. "
              "Store those fields with every note from the first day.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same ideas in Claude's own products")
    for idea, where in [
        ("FIRST WINDOW IS DIFFERENT", "The prompting guide (workflows across multiple context windows): a different "
         "prompt for the first window, tests in a structured file (tests.json), a set-up script (init.sh), "
         "progress notes (progress.txt), git as log and restore point. It also says to consider a brand-new "
         "window that reads those files in place of compaction."),
        ("LEDGER AS MEMORY", "The memory tool (type memory_20250818, files under /memories, run by YOUR code). Its "
         "page describes this pattern: an initialiser session sets up a progress log and a feature checklist; "
         "each later session reads them first and updates the log before it ends."),
        ("SESSIONS", "Agent SDK: every query() starts a new session unless you pass resume=<session id> or "
         "continue_conversation=True; fork_session=True branches one (lesson 9.3 works through them). Session "
         "files are local to the machine that wrote them unless you attach a session store or move the file: "
         "one more reason to keep task state in project files."),
        ("RESTORE POINTS", "Agent SDK: enable_file_checkpointing=True and rewind_files() put files back and leave "
         "the conversation as it is. Claude Code: /rewind. Lesson 9.3 works through both. They follow edits made "
         "with the file tools; a file changed only by shell commands is not tracked, so a git commit per "
         "session stays the dependable point."),
        ("PINNED NAMES", "Claude Code: --model or the model setting with a full ID, ANTHROPIC_DEFAULT_OPUS_MODEL to "
         "fix what an alias means, availableModels to limit the choice. A resumed session keeps the model it was "
         "saved on unless, for instance, that model was retired; --model chooses another."),
        ("VERSIONED AGENTS", "Managed Agents: an update that changes an agent makes a new version. A session "
         "pinned to a version is the unit of a staged switch; an agent_with_overrides object tries another "
         "model in one session without a new version."),
        ("WHICH MODEL ANSWERED", "Messages API: the model field of the response. Claude Code with JSON output: "
         "modelUsage in the result message. Write it into every ledger line."),
    ]:
        show.note(f"{idea}: {where}")
    # A stored conversation continued on the new model. The whole history goes
    # back unchanged; system and tools are the stored copies (on models that
    # check it, a changed prefix can be a 400 error saying a block "is bound to
    # a different conversation"); a beta header makes the API report its drops.
    print()
    show.data({"headers": {"anthropic-beta": "thinking-binding-controls-2026-08-01"},
               "body": {"model": NEW, "max_tokens": 16000, "output_config": {"effort": "high"},
                        "system": "<this conversation's system prompt, exactly as stored>",
                        "tools": "<this conversation's tools, exactly as stored>",
                        "messages": "<the whole stored history, thinking blocks included, then the new turn>"}},
              "Continuing a stored conversation on the new model (shown, not sent)")
    show.data({"input_transformations": [
        {"type": "thinking_dropped", "path": "messages.1.content.0", "reason": "model_binding_mismatch"}]},
        "RECORDED EXAMPLE (illustrative, not a measurement): a response that reports a dropped block")
    # WHICH conversations would show such an entry is the matrix of step 6,
    # so the note is computed from it and not typed.
    dropped = [sid for sid, check in checks.items() if check["kept"] < check["thinking"]]
    read = [sid for sid, check in checks.items() if 0 < check["thinking"] == check["kept"]]
    show.note(f"On {NEW} such an entry would appear for {', '.join(dropped) or 'none of the stored conversations'}. "
              f"{', '.join(read) or 'No other conversation'} would show none: the target reads those blocks "
              "(step 6). model_binding_mismatch means the target cannot read the producing model's blocks; it "
              "needs no fix. prefix_binding_mismatch means your code changed the system prompt, the tools or "
              "an earlier message: that one is yours.")
    show.data({"headers": {"anthropic-beta": "managed-agents-2026-04-01"},
               "body": {"agent": {"type": "agent", "id": "agent_desk_example", "version": 3},
                        "environment_id": "env_example"}},
              "Managed Agents: a session pinned to one agent version (shown, not sent)")

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure in your own system")
    rejected_total = sum(len(line["rejected"]) for line in project["ledger"])
    show.table([
        ["claims rejected per session start", f"{rejected_total} in {project['sessions'] - 1}", "it rises"],
        ["sessions with no ledger line", project["killed"], "above your usual rate"],
        ["tokens lost to restored work", f"{project['lost_tokens']:,}", "high: items too big for a session"],
        ["verified features per 1M tokens", f"{len(ledger_verified) / (project['tokens'] / 1e6):.1f}", "it falls"],
        ["ledger lines on an unplanned model", unplanned, "above 0: an alias moved"],
        ["thinking blocks dropped after a switch", "by reason", "any prefix_binding_mismatch"],
        ["400 errors after a switch", "by cause", "any: a setting was missed"],
        ["replay gate, per harness rule", "step 7", "below the stored baseline"],
        ["notes without a reason", sum(1 for note in notes if not note["reason"]), "above 0: cannot be reviewed"],
    ], ["measure", "this run", "act when"])

    show.takeaways([
        "A long task ends many times before it is finished. What survives is what is in files: a feature "
        "list with a passes flag per item, tests written first, an append-only ledger and restore points.",
        "A claim is not a fact. Each session re-runs the tests behind earlier claims before it builds, "
        "takes back what fails, restores a workspace that matches no restore point, and does one item.",
        "A summary chain loses a little at every hand-off and is written by the party it describes. "
        "State in files costs more sessions and tokens and buys a 'done' that is true.",
        "Know which names move: API model IDs are pinned snapshots, but the short 4.5 aliases "
        "(claude-haiku-4-5), Claude Code aliases and an agent ID without a version are not. Record the "
        "model that served every session.",
        "A stored conversation on another model can be rejected for its settings, silently loses the "
        "thinking blocks the target cannot read, and starts with a cold cache. Send the full history "
        "unchanged, and change models between sessions, not inside one.",
        "Before switching, replay stored session starts through the harness rules; switch session by "
        "session in stages with written rules for going back; review the notes the old model wrote.",
    ])


# TRY THIS (all of it works with --offline)
# -----------------------------------------
# 1. Set SESSION_BUDGET to 600_000 and run again. The scripted summaries stay
#    the same; the code the sessions leave does not. Which claims are false now?
# 2. In data/04_scripted_sessions.json change "ledger_events" to
#    {"2": "killed", "7": "false_claim", "8": "killed"}. Read the ledger table:
#    how long does each problem live, and what does the break-even say now?
# 3. In data/04_stored_sessions.jsonl change every "claude-fable-5-2" in S5 to
#    "claude-sonnet-5-5". Which targets in step 6 can read its thinking now?
#    Then add "effort": "high" to the request of S1: one silent change goes.
# 4. In the "stages" block of the scripted file set
#    "roll_back_if_rejected_claims_on_new_above" to 2. The half stage now
#    advances with two rejected claims: what did the looser rule let through?
#    Then put it back to 0 and set "new_rejected" to 1 in the SECOND "half"
#    outcome. The outcomes are invented and recorded per stage and per visit;
#    when a path needs a visit that is not recorded, the lesson says so.

if __name__ == "__main__":
    run_lesson(main)
