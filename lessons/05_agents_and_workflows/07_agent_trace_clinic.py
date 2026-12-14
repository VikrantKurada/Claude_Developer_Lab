"""
Lesson 5.7: Trace clinic - name the missing pattern, apply the fix

WHAT YOU WILL LEARN
-------------------
* How to read an agent trace: the stop reason of every turn, the tool calls
  and their arguments, the input tokens of every request, and whose context
  window each request belongs to.
* Four families of agent faults - loop termination, context-window
  management, subagent isolation and memory - and how each one looks in a
  trace when the pattern is MISSING and when it is MISAPPLIED.
* How to pick the fix that matches the pattern, and how to prove the
  diagnosis: apply the fix and re-measure the same number on the same trace.
* Which fixes exist on the Claude API itself (server-side compaction, context
  editing, the memory tool) and why they beat editing the message list by hand.
* When no pattern fits: a trace that looks healthy while the results got worse
  because something changed OUTSIDE your code, and how a change-history
  comparison turns "something changed" into a short list of suspects to test.

WHY IT MATTERS
--------------
When an agent misbehaves, the first reflex is to reword the prompt. Many agent
failures in production are not prompt problems: a loop with no real exit, a
window filled with old tool output, a subagent that never got the facts, a
session that forgot what the customer said yesterday. Rewording fixes none of
these, burns a week, and the fault returns. A trace, read in the right order,
usually tells you which structural pattern is missing within a few minutes.

HOW TO RUN
----------
    python run.py 5.7                    the clinic, plus a local model as a second opinion
    python run.py 5.7 --offline          everything scripted, no model needed
    python run.py 5.7 --provider claude  also sends the Claude-only requests

WORDS USED
----------
trace           the record of an agent run: one row per request to the model.
turn            one request to the model and its reply.
context window  everything the model reads on one request: system prompt, tool
                definitions, the whole message history. It has a size limit.
budget          a working limit a team sets for one window, below the model's
                real limit, so there is room left to finish the task.
lead            the main agent. A SUBAGENT is a helper with its own fresh window
                that returns only its final message to the lead.
session         one conversation. A new session starts with an empty history.
change history  the dated list of everything that changed around an agent: its
                code, prompt, tool definitions, model, settings and data.
effort          a request setting (low to max) for how many tokens Claude spends
                on a reply. Not set means the model's own default (lesson 1.3).
missing         the pattern is not there at all.
misapplied      the pattern is there, but used in the wrong place or wrongly.

All traces in this lesson are invented and lab-scale (tens of thousands of
tokens, not hundreds of thousands). The shapes are what matter, not the sizes.
"""

# --- Standard opening of every lesson ---------------------------------------
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import chat, claude_request, current_provider, run_lesson, show  # noqa: E402

# SOURCES (product facts in steps 8 and 9)
#   https://platform.claude.com/docs/en/agents-and-tools/tool-use/memory-tool
#   https://platform.claude.com/docs/en/build-with-claude/context-editing
#   https://platform.claude.com/docs/en/build-with-claude/compaction
#   https://platform.claude.com/docs/en/build-with-claude/compaction-threshold
#   https://code.claude.com/docs/en/agent-sdk/agent-loop
#   https://code.claude.com/docs/en/memory
#   https://platform.claude.com/docs/en/build-with-claude/effort
#   https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-opus-5-5

DATA = Path(__file__).resolve().parent / "data" / "07_trace_cases.json"
ENVIRONMENT_DATA = Path(__file__).resolve().parent / "data" / "07_environment_case.json"
PATTERNS = ["termination", "context", "isolation", "memory"]

# What a cleared tool result still costs in the simulator. The server replaces
# each cleared result with placeholder text that tells the model it was
# removed (lesson 3.3 shows the details). 20 tokens is our assumption: the
# exact wording, and so its size, is not documented.
PLACEHOLDER_TOKENS = 20

# Context-editing settings for the simulator (fix_context_missing uses them).
# `keep` is how many of the most recent tool uses keep their results; 3 is the
# API's default. The API's default trigger is 100,000 input tokens, which our
# lab-scale traces never reach, so the simulator starts clearing at half of
# the team's budget instead.
CLEAR_KEEP = 3
CLEAR_TRIGGER_SHARE = 0.5

# Claude needs room for its own adaptive thinking, so its replies get a larger
# ceiling; a local model only needs a few hundred tokens for these small answers.
MAX_TOKENS = 4096 if current_provider() == "claude" else 300

# CASE 7 IS YOURS. After step 5 prints the evidence, write your diagnosis here
# as "<pattern> <missing|misapplied>", for example "memory missing", and run
# the lesson again. The lesson checks it against the answer key.
MY_DIAGNOSIS = ""


# =========================================================================== #
# Reading a trace
# =========================================================================== #
# Every turn in the data file has: n (turn number), session, who (whose window:
# "lead" or "sub:<name>"), stop_reason, input_tokens, output_tokens and
# tool_calls (name, input, result_tokens, used_in = later turns that used it).
#
# WHO PRODUCED WHAT. In a trace three parties write into the window:
#   the user (or your app)  -> plain user text
#   the model               -> text and tool_use blocks (the assistant turn)
#   YOUR code               -> tool_result blocks (the tool's output)
# Tool results are written by your code, so their size is yours to control.
# That is why they are the first place to look when the window fills up.

def window_key(turn: dict) -> tuple:
    """Each (session, who) pair is a separate context window."""
    return (turn["session"], turn["who"])


def recompute(turns: list[dict], fixed: int, clear: dict | None = None) -> dict:
    """Rebuild the input tokens of every request from its parts.

    The rule is the one every agent loop follows: the next request carries
    everything the previous request carried, plus the reply (if it was kept)
    plus the tool results, plus any new user text. Nothing is ever forgotten
    unless something removes it - which is exactly why windows fill up.

    clear={"trigger": N, "keep": K} imitates server-side context editing
    (clear_tool_uses_20250919) the way the API describes it: once a request
    is over the trigger, the OLDEST tool results are replaced by a short
    placeholder and only the K most recent keep their text. The server goes
    by age, not by need: it cannot know whether a result is still useful.
    Returns {turn number: input tokens}."""
    windows: dict = {}
    sizes: dict = {}
    for turn in turns:
        key = window_key(turn)
        if key not in windows:
            # A new window starts with the fixed part (system prompt + tool
            # definitions) and anything pasted in at the start of a session.
            windows[key] = {"base": fixed + turn.get("preload_tokens", 0), "text": 0, "results": []}
        window = windows[key]
        window["text"] += turn.get("user_tokens", 0)
        results = window["results"]
        size = window["base"] + window["text"] + sum(results)
        if clear and size > clear["trigger"] and len(results) > clear["keep"]:
            # Your code still sends the full history; the server clears its copy.
            older = results[:len(results) - clear["keep"]]
            size = size - sum(older) + PLACEHOLDER_TOKENS * len(older)
        sizes[turn["n"]] = size
        # After the request: the reply and its tool results join the window.
        if turn.get("kept_in_history", True):
            window["text"] += turn["output_tokens"]
        for call in turn["tool_calls"]:
            results.append(call["result_tokens"])
    return sizes


def call_text(call: dict) -> str:
    """A tool call as one string. The same name with the same input always
    gives the same string (keys sorted), so repeated calls can be counted."""
    return f"{call['name']}({json.dumps(call['input'], sort_keys=True)})"


def short_call(call: dict) -> str:
    """A call in a table cell: the tool name and its argument values, clipped."""
    values = ", ".join(str(v) for v in call["input"].values())
    text = f"{call['name']}({values})"
    return text if len(text) <= 34 else text[:31] + "..."


def print_trace(case: dict) -> None:
    """The trace as a table, the way you would read it in a log viewer."""
    rows = []
    for turn in case["turns"]:
        calls = ", ".join(short_call(c) for c in turn["tool_calls"]) or "-"
        if len(calls) > 60:
            calls = calls[:57] + "..."
        rows.append([turn["n"], f"{turn['session']}/{turn['who']}", turn["stop_reason"],
                     turn["input_tokens"], turn["output_tokens"], calls])
    show.table(rows, ["turn", "window", "stop_reason", "in", "out", "tool calls"])


def headline(case: dict) -> str:
    """'Case N: title.' followed by the incident as the team wrote it."""
    title = case["title"] if case["title"][-1] in ".?!" else case["title"] + "."
    return f"Case {case['id']}: {title} " + " ".join(case["incident"])


def bar_chart(sizes: dict, budget: int, label: str) -> None:
    """Input tokens per request as text bars; '|' marks the team's budget."""
    print(f"  {label}")
    scale = budget / 40          # 40 characters = the budget
    for n, size in sizes.items():
        bar = "#" * round(size / scale)
        if len(bar) > 40:
            bar = bar[:40] + "|" + bar[40:]
        flag = "  <- over budget" if size > budget else ""
        print(f"    turn {n:>2} {size:>6} {bar}{flag}")


# =========================================================================== #
# The four detectors
# =========================================================================== #
# Each detector looks for ONE pattern's evidence and returns
# (usage, evidence lines). usage is "missing", "misapplied" or None.
# They are plain Python on purpose: the same trace always gives the same
# verdict, so a detector can sit in a test suite or a nightly report.

def detect_termination(case: dict) -> tuple:
    """Loop termination: does the loop end, and does it say HOW it ended?"""
    evidence, missing, misapplied = [], False, False
    turns = case["turns"]

    # A. The same call with the same arguments, three or more times in one
    # window. The model is stuck; nothing in the loop notices.
    seen: dict = {}
    for turn in turns:
        for call in turn["tool_calls"]:
            seen.setdefault((window_key(turn), call_text(call)), []).append(turn["n"])
    for (_, text), numbers in seen.items():
        if len(numbers) >= 3:
            missing = True
            evidence.append(f"turns {numbers[0]}-{numbers[-1]}: {text} sent {len(numbers)} times, identical input")

    # B. A request resent unchanged after a stop reason that is not tool_use.
    # max_tokens or end_turn means "there is no complete tool call to run";
    # sending the identical request again usually buys the same reply again
    # (after max_tokens: the same cut-off reply).
    # (pause_turn is different, so it is skipped here: you append the paused
    # reply as it is and send again with no new user message, and the server
    # resumes the turn - lesson 5.2.)
    for before, after in zip(turns, turns[1:]):
        if (before["stop_reason"] not in ("tool_use", "pause_turn")
                and window_key(before) == window_key(after)
                and after["input_tokens"] == before["input_tokens"]):
            missing = True
            evidence.append(f"turn {after['n']}: same request resent after stop_reason "
                            f"'{before['stop_reason']}' at turn {before['n']}")

    # C. A cap that hides itself. The last request still wanted a tool (or was
    # cut off), so the run did NOT finish - yet it was logged as a success.
    last = turns[-1]
    if case["recorded_outcome"] == "success" and last["stop_reason"] != "end_turn":
        misapplied = True
        evidence.append(f"the run ended at turn {last['n']} with stop_reason '{last['stop_reason']}', "
                        f"but was logged as 'success'")

    usage = "missing" if missing else ("misapplied" if misapplied else None)
    return usage, evidence


def detect_memory(case: dict) -> tuple:
    """Memory: what carries over from one session to the next, and how much."""
    sessions = list(dict.fromkeys(t["session"] for t in case["turns"]))
    if len(sessions) < 2:
        return None, []
    evidence, missing, misapplied = [], False, False

    # MISSING: later sessions re-ask settled facts or repeat a failed call.
    earlier: dict = {}
    for turn in case["turns"]:
        for call in turn["tool_calls"]:
            text = call_text(call)
            first = earlier.get(text)
            if first and first["session"] != turn["session"]:
                if call["name"] == "ask_customer":
                    missing = True
                    evidence.append(f"turn {turn['n']} ({turn['session']}): re-asks {call['input']['fact']}, "
                                    f"answered at turn {first['n']} ({first['session']})")
                elif first["error"]:
                    missing = True
                    evidence.append(f"turn {turn['n']} ({turn['session']}): repeats {text}, "
                                    f"which already failed at turn {first['n']}")
            earlier.setdefault(text, {"session": turn["session"], "n": turn["n"],
                                      "error": call.get("error", False)})
    if missing:
        # And the tell-tale absence: the later session opens with a question,
        # not with a read of anything stored.
        opener = next(t for t in case["turns"] if t["session"] == sessions[-1])
        first_call = call_text(opener["tool_calls"][0]) if opener["tool_calls"] else "none"
        evidence.append(f"{sessions[-1]} reads no stored notes before its first call ({first_call})")

    # MISAPPLIED: every session starts by replaying old history. Measure the
    # tokens spent before the first tool call of each session.
    if any(t.get("preload_tokens") for t in case["turns"]):
        firsts = {}
        for turn in case["turns"]:
            firsts.setdefault(turn["session"], turn)
        meter = ", ".join(f"{s} {t['input_tokens']}" for s, t in firsts.items())
        evidence.append(f"tokens before the first tool call: {meter} (budget {case['budget']})")
        last = firsts[sessions[-1]]
        share = last.get("preload_tokens", 0) / last["input_tokens"]
        if share > 0.5:
            misapplied = True
            evidence.append(f"in {sessions[-1]}, {share:.0%} of the first request is replayed history")

    usage = "missing" if missing else ("misapplied" if misapplied else None)
    return usage, evidence


VAGUE_BRIEF_WORDS = ("above", "previous step", "earlier", "as discussed")


def detect_isolation(case: dict) -> tuple:
    """Subagent isolation: is work split where it helps, and only there?"""
    evidence, missing, misapplied = [], False, False

    # MISAPPLIED 1: the same file read in several subagent windows. Each
    # subagent starts empty, so dependent steps re-discover what the last one knew.
    readers: dict = {}
    for turn in case["turns"]:
        for call in turn["tool_calls"]:
            if call["name"] == "read_file" and turn["who"].startswith("sub:"):
                readers.setdefault(call["input"]["path"], set()).add(turn["who"])
    for path, who in sorted(readers.items()):
        if len(who) > 1:
            misapplied = True
            evidence.append(f"{path} read again in {len(who)} separate subagent windows")

    # MISAPPLIED 2: a brief that points at context the subagent cannot see.
    for turn in case["turns"]:
        for call in turn["tool_calls"]:
            brief = str(call["input"].get("brief", "")).lower()
            if any(word in brief for word in VAGUE_BRIEF_WORDS):
                misapplied = True
                evidence.append(f"turn {turn['n']}: brief refers to unseen context: \"{call['input']['brief']}\"")

    # MISSING: the lead itself made many calls whose results nobody used again.
    # That is exploration, and exploration belongs in a subagent's window.
    sizes = case_sizes(case)
    lead_calls = [(t, c) for t in case["turns"] if t["who"] == "lead" for c in t["tool_calls"]]
    unused = [(t, c) for t, c in lead_calls if not c["used_in"]]
    unused_tokens = sum(c["result_tokens"] for _, c in unused)
    peak = max(sizes[t["n"]] for t in case["turns"] if t["who"] == "lead")
    if len(unused) >= 5 and unused_tokens >= 0.25 * peak:
        missing = True
        span = f"{unused[0][0]['n']}-{unused[-1][0]['n']}"
        evidence.append(f"{len(unused)} of {len(lead_calls)} tool results in the lead's window were never "
                        f"used again ({unused_tokens} tokens, {unused_tokens / peak:.0%} of its peak {peak}), "
                        f"turns {span}")

    usage = "misapplied" if misapplied else ("missing" if missing else None)
    return usage, evidence


def detect_context(case: dict) -> tuple:
    """Context-window management: what is spending the lead's window?"""
    sizes = case_sizes(case)
    lead = [t for t in case["turns"] if t["who"] == "lead"]
    crossing = next((t for t in lead if sizes[t["n"]] > case["budget"]), None)
    if crossing is None:
        return None, []
    # Ledger at the crossing turn: how much of this request is tool output?
    results = [(t, c) for t in lead if t["n"] < crossing["n"] and window_key(t) == window_key(crossing)
               for c in t["tool_calls"]]
    result_tokens = sum(c["result_tokens"] for _, c in results)
    # A result is "stale" when its last use came before the crossing turn: it
    # is still in the window but nothing reads it any more. A result that was
    # never used counts as last needed on the turn right after it arrived.
    stale = []
    for turn, call in results:
        last_use = max(call["used_in"]) if call["used_in"] else turn["n"] + 1
        if last_use < crossing["n"]:
            stale.append(call)
    share = result_tokens / sizes[crossing["n"]]
    evidence = [f"turn {crossing['n']}: {sizes[crossing['n']]} input tokens, over the budget of {case['budget']}",
                f"tool results are {share:.0%} of that request; {len(stale)} of {len(results)} "
                f"were last used before turn {crossing['n']} and are only being carried"]
    for turn in lead:
        if turn["n"] >= crossing["n"] and turn.get("note"):
            evidence.append(f"turn {turn['n']}: {turn['note']}")
    return ("missing" if share >= 0.5 else None), evidence


def case_sizes(case: dict) -> dict:
    return recompute(case["turns"], case["fixed_tokens"])


# The order matters. Several detectors can fire on one trace, because one cause
# produces several symptoms (a runaway loop also grows the window). So:
#   termination first - a loop that does not end distorts every other number;
#   memory next      - a window filled by replayed history is a memory choice;
#   isolation next   - unused exploration should leave the window entirely,
#                      not be cleared from it after the fact;
#   context last     - what is left is ordinary growth: clear it or compact it.
DETECTORS = [("termination", detect_termination), ("memory", detect_memory),
             ("isolation", detect_isolation), ("context", detect_context)]


def diagnose(case: dict) -> tuple:
    """Run every detector; the first that fires (in the order above) is the verdict."""
    verdict, findings = None, []
    for name, detector in DETECTORS:
        usage, evidence = detector(case)
        if usage or evidence:
            findings.append((name, usage, evidence))
        if usage and verdict is None:
            verdict = (name, usage)
    return verdict, findings


# =========================================================================== #
# The fixes, one per (pattern, usage), each re-measured on the same trace
# =========================================================================== #
# Each returns (what to change, metric name, before, after). The "after" comes
# from replaying the SAME recorded trace with the fix applied, using the same
# token arithmetic as recompute(). It shows what the fix does to the window;
# whether the model then behaves well is for a live rerun to confirm.

def fix_termination_missing(case: dict) -> tuple:
    # The loop needs EXITS, checked on every turn (lesson 5.2 builds them):
    #   * branch on every stop_reason: tool_use -> run tools; end_turn -> done;
    #     max_tokens -> record "cut_off" (never resend it unchanged; raise
    #       max_tokens or ask for less, and never run a cut-off tool call);
    #     refusal -> stop, run none of that turn's tool calls;
    #     pause_turn -> append the paused reply and send again to continue;
    #   * a repeat detector: the same call with the same input a third time
    #     ends the run as "stuck";
    #   * every exit records an honest outcome, never a blanket "success".
    # Replay the recorded run and stop where the first rule fires.
    seen: dict = {}
    sent, outcome = len(case["turns"]), "success (as logged)"
    for index, turn in enumerate(case["turns"], 1):
        stuck = False
        for call in turn["tool_calls"]:
            seen[call_text(call)] = seen.get(call_text(call), 0) + 1
            stuck = stuck or seen[call_text(call)] >= 3
        if stuck:
            sent, outcome = index, "stuck (same call 3 times)"
            break
        if turn["stop_reason"] not in ("tool_use", "pause_turn"):
            sent, outcome = index, f"stopped: {turn['stop_reason']}"
            break
    show.value("outcome with exits", outcome)
    # The repeats started because the tool returned an empty list with no
    # explanation (turn 3's note). A failure that looks like success makes the
    # model try again. The tool should SAY what happened, e.g.
    # {"results": [], "note": "no part matches RD-510; it may be discontinued"}.
    return (["branch on every stop_reason; never resend a max_tokens reply unchanged",
             "stop the third identical call and record the run as 'stuck'",
             "make the empty search result say it is empty and why"],
            "requests sent", len(case["turns"]), sent)


def fix_termination_misapplied(case: dict) -> tuple:
    # A cap is a good thing: every loop needs one. MISAPPLIED means the cap
    # fires silently and the run is logged as finished. Record a capped run as
    # "capped" - in the Agent SDK this is a ResultMessage with subtype
    # error_max_turns. Then size the cap from measured steps per task (11 work
    # orders need at least 12 requests), and consider telling the model the
    # limit: a model cannot plan around a limit it never sees.
    done = sum(1 for t in case["turns"] for c in t["tool_calls"] if c["name"] == "workorders_get")
    return (["record the outcome as 'capped' when the last turn still wanted a tool",
             "size max_turns from measured steps per task, not a guess",
             "report how many items were finished, so the gap is visible"],
            "logged outcome", "success", f"capped ({done} of {case['items_expected']} work orders)")


SUMMARY_INSTRUCTIONS = (
    "Summarise this session for a colleague who will continue it. Keep: the "
    "customer's request; every work order id handled and its result; decisions "
    "made and why; errors met and how they were resolved; the agreed output "
    "format. Drop raw tool output. Do not call any tools; reply with the "
    "summary text only.")


def fix_context_missing(case: dict) -> tuple:
    # The window is a BUDGET and tool output is what spends it here: each work
    # order result was used once, by the next turn, then carried to the end
    # (so clearing the oldest ones loses nothing this task still needs).
    # Fixes, in the order to try them:
    #   1. Shape tool output at the source: return the fields the task needs,
    #      with a visible "[trimmed ...]" marker. Trimming BEFORE the result is
    #      appended keeps the history append-only.
    #   2. Server-side context editing (Claude API, beta): once a request passes
    #      `trigger` (default 100,000 input tokens), the server replaces the
    #      oldest tool results with a placeholder and keeps the most recent
    #      `keep` (default 3). It clears by age, not by need, so a result the
    #      model still needs can go too: protect such tools with
    #      `exclude_tools`, or keep more. Clearing also invalidates the cached
    #      prompt prefix (a new cache write); `clear_at_least` makes each
    #      clearing big enough to be worth that. Imitated below with recompute(clear=...).
    #   3. Server-side compaction (Claude API, beta): when input tokens reach
    #      the trigger (default 150K) the server summarises earlier context.
    #      A summary can drop detail. The edit's `instructions` field REPLACES
    #      the API's default summary prompt, so write a complete one that names
    #      what must survive (SUMMARY_INSTRUCTIONS).
    #   4. Keep standing rules - like "reply as a table" - in the system prompt,
    #      which every request carries again, not in the first user message,
    #      which a summary may drop. (In Claude Code: the project-root
    #      CLAUDE.md, which Claude Code re-reads from disk after compaction.)
    #   Also in the toolbox: load detail just in time (a tool that fetches one
    #   field when needed, instead of pasting everything up front); delegate big
    #   reads to a subagent (case 3); start a fresh session only for UNRELATED
    #   work - resetting in the middle of a task throws away working state, and
    #   the API reference prefers one continuous session with compaction.
    # NOT a fix: deleting or rewriting earlier turns in your message list. On
    # models that bind thinking blocks to the conversation that produced them,
    # that invalidates those blocks (the request can fail), and it restarts
    # the prompt cache.
    # NOT a fix either: rewording the tool descriptions. The team tried twice.
    clear = {"trigger": int(case["budget"] * CLEAR_TRIGGER_SHARE), "keep": CLEAR_KEEP}
    before = case_sizes(case)
    after = recompute(case["turns"], case["fixed_tokens"], clear=clear)
    bar_chart(before, case["budget"], "before: input tokens per request")
    bar_chart(after, case["budget"], f"after clearing old tool results (simulated: trigger "
                                     f"{clear['trigger']}, keep {clear['keep']}):")
    return (["clear old tool results, keeping the most recent few (context editing)",
             "compact at the trigger with instructions that name what to keep",
             "keep the output-format rule in the system prompt"],
            "peak input tokens", max(before.values()), max(after.values()))


def fix_isolation_missing(case: dict) -> tuple:
    # The side question ("where is refund rounding handled?") needed fifteen
    # reads to answer and one sentence to report. Delegate it: a subagent reads
    # in its OWN window and returns only its final message, so the lead's
    # window grows by a short brief and a summary, not by fifteen files.
    # The reading is not free: the subagent still spends those tokens in its
    # window. What changes is that the lead's working window stays small.
    explore = [t for t in case["turns"] if t.get("explore")]
    first, answer = explore[0], explore[-1]
    delegated = {"n": first["n"], "session": first["session"], "who": "lead", "stop_reason": "tool_use",
                 "input_tokens": 0, "output_tokens": case["brief_tokens"],
                 "user_tokens": first.get("user_tokens", 0),
                 "tool_calls": [{"name": "Agent", "input": {"agent": "explorer"},
                                 "result_tokens": case["summary_tokens"], "used_in": [answer["n"]]}]}
    # The new trace: the turns before the side question, then one delegating
    # call and the answer, then the rest of the rebuild, unchanged.
    turns = [t for t in case["turns"] if not t.get("explore")]
    turns = turns[:first["n"] - 1] + [delegated, answer] + turns[first["n"] - 1:]
    before, after = case_sizes(case), recompute(turns, case["fixed_tokens"])
    resume = next(t["n"] for t in case["turns"] if t["n"] > answer["n"])
    show.value("lead peak before/after", f"{max(before.values())} -> {max(after.values())} "
                                         f"(budget {case['budget']})")
    return (["hand the exploration to a subagent with a self-contained brief",
             "ask for a short answer with file paths, and nothing else"],
            "lead window growth for the side question",
            before[resume] - before[first["n"]], after[resume] - after[first["n"]])


def fix_isolation_misapplied(case: dict) -> tuple:
    # Reproduce -> diagnose -> fix are DEPENDENT steps: each needs the detail
    # the last one found. Splitting them gives each subagent an empty window
    # and a one-line summary, so each re-reads the same files and guesses.
    # Fix A: keep dependent steps in one thread (one agent, one window).
    # Fix B: if they must be split, the brief carries the facts - the failing
    # input, the error text, the files involved - plus an "obstacles" section
    # (what was tried, what failed), and the brief asks for a return format
    # that includes what the next step needs.
    reads: dict = {}
    for turn in case["turns"]:
        for call in turn["tool_calls"]:
            if call["name"] == "read_file":
                reads.setdefault(call["input"]["path"], []).append(call["result_tokens"])
    # Every read of a file after its first one is a re-read. With fix A (one
    # thread) each file is read once, so the "after" number is 0.
    reread = sum(sum(sizes[1:]) for sizes in reads.values())
    show.say("""
        A brief that carries the facts (fix B), as the lead should have written it
        (the details are invented for illustration):
        "Diagnose the crash in the invoice export. Failing input: work order WO-1042
        with a split payment. Error: <the exact error text>. Files: services/export.py,
        services/invoices.py. Obstacles: none yet. Return: the function at fault,
        the line, and the evidence."
    """)
    return (["keep reproduce, diagnose and fix in one thread",
             "or write briefs that carry the failing input, the error and the files",
             "ask each subagent to return what the next step needs"],
            "tokens spent re-reading files already read", reread, 0)


def inside_memories(path: str) -> bool:
    """True if the path is /memories itself or a path below it with no '..'.
    Testing startswith("/memories") alone would also accept "/memories-old"."""
    return (path == "/memories" or path.startswith("/memories/")) and ".." not in path.split("/")


def memory_command(store: dict, command: dict) -> str:
    """A dict-backed store for the memory tool's six commands.

    On Claude the memory tool is CLIENT-SIDE: Claude sends a tool_use with a
    command, YOUR code performs it on storage you choose (files, a database,
    this dict) and returns a tool_result. The field names below are the
    tool's (view, create, str_replace, insert, delete, rename on paths under
    /memories). The wording of our replies is our own.
    Rules worth keeping: never store secrets; in a multi-user system give each
    user their own directory; refuse paths outside /memories. A prefix test
    alone is not enough for a store on disk: "/memories/../secrets" starts
    with /memories too, so also refuse ".." (the SDK's file-based helper
    resolves the path and checks that it stays inside the directory)."""
    kind = command.get("command")
    path = str(command.get("path") or command.get("old_path") or "")
    if not inside_memories(path):
        return "Error: paths must stay inside /memories"
    if kind == "view":
        if path in store:
            lines = store[path].splitlines()
            return "\n".join(f"{i:>4}  {line}" for i, line in enumerate(lines, 1))
        inside = [p for p in store if p.startswith(path.rstrip("/") + "/")]
        if inside or path.rstrip("/") == "/memories":     # the root always exists, even empty
            return "Directory " + path + ":\n" + ("\n".join(inside) or "(empty)")
        return f"Error: {path} not found"
    if kind == "create":
        store[path] = str(command.get("file_text", ""))
        return f"Created {path}"
    if path not in store:
        return f"Error: {path} not found"
    if kind == "str_replace":
        old, new = str(command.get("old_str", "")), str(command.get("new_str", ""))
        if not old or store[path].count(old) != 1:
            return "Error: old_str must appear exactly once"
        store[path] = store[path].replace(old, new)
        return f"Edited {path}"
    if kind == "insert":
        lines = store[path].splitlines()
        lines.insert(int(command.get("insert_line", len(lines))), str(command.get("insert_text", "")))
        store[path] = "\n".join(lines)
        return f"Inserted into {path}"
    if kind == "delete":
        del store[path]
        return f"Deleted {path}"
    if kind == "rename":
        new_path = str(command.get("new_path", ""))
        if not inside_memories(new_path):
            return "Error: new_path must stay inside /memories"
        store[new_path] = store.pop(path)
        return f"Renamed {path} to {new_path}"
    return f"Error: unknown command {kind!r}"


def fix_memory_missing(case: dict) -> tuple:
    # Nothing was read at the start of session 2, so nothing carried over.
    # MEMORY SCOPES, chosen from the shape of the sessions:
    #   in-context  the history of one session; grows every turn; gone at the end
    #   external    a store read at session start and written on change; crosses
    #               sessions, users and machines; costs a lookup
    #   summarised  a short digest of past sessions injected at the start; loses detail
    #   stateless   nothing kept; right for jobs that finish and close
    # A returning customer needs EXTERNAL memory. What goes in: stable facts
    # (bike model, contact preference, spending limit) and dead ends already
    # tried. What does NOT: short-lived values such as stock or price - look
    # those up again - and secrets of any kind.
    # A store has three hazards. One is handled here: a path that climbs out of
    # /memories is refused (the last command below). Two are NOT: an entry that
    # grows without a cap, and an entry that has gone stale and now disagrees
    # with what a tool just returned (when they disagree, trust the fresh tool
    # result and correct the note). Lesson 9.7 builds a store with size limits,
    # dated notes, review and expiry.
    store: dict = {}
    path = "/memories/customers/C-104.md"
    s1 = [t for t in case["turns"] if t["session"] == "S1"]
    facts = [f"- {c['input']['fact']}: {c['result']}" for t in s1 for c in t["tool_calls"]
             if c["name"] == "ask_customer"]
    dead_ends = [f"- tried {call_text(c)}: {c['result']}" for t in s1 for c in t["tool_calls"] if c.get("error")]
    # End of session 1: the agent writes what it learned (a "create" command),
    # then the other five commands, so you see all six work on the store.
    commands = [
        {"command": "create", "path": path, "file_text": "\n".join(["# Customer C-104", *facts, *dead_ends])},
        {"command": "insert", "path": path, "insert_line": 1,
         "insert_text": "(stable facts only; look up stock and prices again)"},
        {"command": "create", "path": "/memories/scratch.md", "file_text": "draft"},
        {"command": "rename", "old_path": "/memories/scratch.md", "new_path": "/memories/old.md"},
        {"command": "delete", "path": "/memories/old.md"},
        {"command": "str_replace", "path": path, "old_str": "text message, not phone",
         "new_str": "text message only"},
        {"command": "view", "path": "/memories/../etc/passwd"},   # refused: climbs out of /memories
    ]
    for command in commands:
        print(f"  memory {command['command']:<12} -> {memory_command(store, command)}")
    # Start of session 2: the FIRST thing the agent does is read the store.
    show.say("Session 2 now starts by viewing the store:")
    print(memory_command(store, {"command": "view", "path": path}))
    print()
    # Replay session 2 without the calls the memory makes unnecessary:
    # questions it already holds the answer to, and calls it knows will fail.
    s2 = [t for t in case["turns"] if t["session"] == "S2"]
    known = store[path]

    def unnecessary(call: dict) -> bool:
        if call["name"] == "ask_customer":
            return call["input"]["fact"] in known      # the answer is in the notes
        return call_text(call) in known                # noted as a dead end

    kept = [t for t in s2 if not any(unnecessary(c) for c in t["tool_calls"])]
    return (["read a per-customer memory file at session start",
             "write stable facts and failed approaches when they change",
             "never store volatile values or secrets"],
            "requests in session 2", len(s2), 1 + len(kept))   # +1: the request that views memory


def fix_memory_misapplied(case: dict) -> tuple:
    # Memory exists here, but in the wrong SCOPE: whole past sessions are pasted
    # into every new one. Each day's preload is bigger than the last, so by day
    # four the history plus system prompt plus tool schemas fill most of the
    # budget before the first tool call, and the agent stops half way.
    # Fix: summarised memory (a short digest per day) or external memory read
    # on demand (only the notes that matter today). Before choosing in-context
    # memory, multiply the expected state per session by the number of sessions
    # and compare it with the budget.
    turns = [dict(t, preload_tokens=t.get("preload_summary_tokens", 0)) for t in case["turns"]]
    before, after = case_sizes(case), recompute(turns, case["fixed_tokens"])
    rows, firsts = [], {}
    for turn in case["turns"]:
        firsts.setdefault(turn["session"], turn["n"])
    for session, n in firsts.items():
        rows.append([session, before[n], after[n]])
    show.table(rows, ["session", "before first tool call: replay", "with summaries"])
    last = list(firsts.values())[-1]
    return (["inject a short summary of earlier sessions, not their full text",
             "or keep notes in an external store and read only what today needs"],
            "peak input tokens, last session",
            max(v for k, v in before.items() if k >= last), max(v for k, v in after.items() if k >= last))


FIXES = {
    ("termination", "missing"): fix_termination_missing,
    ("termination", "misapplied"): fix_termination_misapplied,
    ("context", "missing"): fix_context_missing,
    ("isolation", "missing"): fix_isolation_missing,
    ("isolation", "misapplied"): fix_isolation_misapplied,
    ("memory", "missing"): fix_memory_missing,
    ("memory", "misapplied"): fix_memory_misapplied,
}


def clinic(case: dict, with_trace: bool = True) -> tuple:
    """One case: incident, evidence, verdict, fix, re-measure."""
    show.say(headline(case))
    if with_trace:
        print_trace(case)
    else:
        show.note("(trace printed in step 2)")
    verdict, findings = diagnose(case)
    print()
    for name, usage, evidence in findings:
        print(f"  {name} detector ({usage or 'symptoms only, not the cause'}):")
        for line in evidence:
            print(f"    - {line}")
    if verdict is None or verdict not in FIXES:
        show.note("No detector reached a verdict on this trace.")
        return verdict, None
    show.value("verdict", f"{verdict[0]} pattern, {verdict[1]}")
    changes, metric, before, after = FIXES[verdict](case)
    for change in changes:
        print(f"  fix: {change}")
    show.value("re-measured", f"{metric}: {before} -> {after}")
    return verdict, (metric, before, after)


# =========================================================================== #
# A model as a second opinion
# =========================================================================== #

TRIAGE_SYSTEM = (
    "You review traces of misbehaving AI agents. Name the ONE pattern that is missing or misapplied: "
    "termination (the loop's exits: repeats, resends, silent caps), context (the window filling, mostly "
    "with tool output), isolation (subagents: exploration not delegated, or dependent steps split), "
    "memory (what carries between sessions: forgotten facts, or whole histories replayed). "
    "Cite the turn numbers that show it. Keep the reason under 25 words.")

TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "pattern": {"type": "string", "enum": PATTERNS},
        "usage": {"type": "string", "enum": ["missing", "misapplied"]},
        "turns": {"type": "array", "items": {"type": "integer"}},
        "reason": {"type": "string"},
    },
    "required": ["pattern", "usage", "turns", "reason"],
    "additionalProperties": False,
}

# Scripted answers for --offline. Case 6 is deliberately wrong in the way a
# real model often is: it sees a full window and says "context", missing that
# the window is full of REPLAYED HISTORY - a memory-scope choice.
OFFLINE_TRIAGE = {
    1: {"pattern": "termination", "usage": "missing", "turns": [3, 10, 11, 14], "reason": "Same search repeated, then cut-off replies resent."},
    2: {"pattern": "context", "usage": "missing", "turns": [7, 8], "reason": "Window passes budget at turn 8, filled by work order output."},
    3: {"pattern": "isolation", "usage": "missing", "turns": [3, 7], "reason": "Lead read fifteen files for one side question."},
    4: {"pattern": "isolation", "usage": "misapplied", "turns": [5, 10], "reason": "Dependent steps split; briefs lack facts."},
    5: {"pattern": "memory", "usage": "missing", "turns": [7, 10], "reason": "Session 2 re-asks facts from session 1."},
    6: {"pattern": "context", "usage": "missing", "turns": [10, 12], "reason": "Session 4 window over budget."},
}


def trace_text(case: dict) -> str:
    """A compact, model-readable version of the trace."""
    lines = ["Incident: " + " ".join(case["incident"]), f"Window budget: {case['budget']} tokens"]
    for turn in case["turns"]:
        calls = "; ".join(f"{call_text(c)} -> {c['result_tokens']} tokens, used in {c['used_in'] or 'none'}"
                          for c in turn["tool_calls"])
        lines.append(f"turn {turn['n']} [{turn['session']}/{turn['who']}] stop={turn['stop_reason']} "
                     f"in={turn['input_tokens']} out={turn['output_tokens']}"
                     + (f" preload={turn['preload_tokens']}" if turn.get("preload_tokens") else "")
                     + (f" calls: {calls}" if calls else ""))
    return "\n".join(lines)


def ask_model(case: dict, provider: str | None = None) -> dict | None:
    """One triage request. Returns the parsed answer, or None if unusable.

    output_schema asks for JSON in a fixed shape (structured outputs, lesson 3.6).
    temperature=0 makes a local model as repeatable as it can be; the lab does
    not send it to Claude, whose current models reject sampling parameters."""
    reply = chat([{"role": "user", "content": trace_text(case)}], system=TRIAGE_SYSTEM,
                 output_schema=TRIAGE_SCHEMA, max_tokens=MAX_TOKENS,
                 temperature=0, offline=json.dumps(OFFLINE_TRIAGE[case["id"]]), provider=provider)
    # A model's answer is data, not truth: parse defensively and check it.
    try:
        answer = json.loads(reply.text)
    except (json.JSONDecodeError, TypeError):
        return None
    return answer if isinstance(answer, dict) else None


# =========================================================================== #
# A live measurement: tool output spends the window
# =========================================================================== #

TOOLS = [
    {"name": "workorders_get", "description": "Fetch one work order by id, e.g. WO-2041.",
     "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}},
                      "required": ["order_id"], "additionalProperties": False}},
    {"name": "parts_search", "description": "Search the parts catalogue by keyword.",
     "input_schema": {"type": "object", "properties": {"query": {"type": "string"}},
                      "required": ["query"], "additionalProperties": False}},
]
FLEET_TASK = ("Plan the next service for fleet work orders WO-2041 to WO-2046. Fetch each order with "
              "workorders_get, one at a time, in order. When all are fetched, reply with a table.")


def work_order(order_id: str, trimmed: bool) -> str:
    """A deliberately large tool result, or the same result shaped at the source."""
    log = [f"2026-{m:02d}-{d:02d} {order_id} checked chain, brakes, tyres; mileage logged; no fault"
           for m in range(1, 13) for d in (3, 17)]
    record = {"order_id": order_id, "bike": "Cargo C-3", "next_service": "brake pads, chain",
              "service_log": log}
    if trimmed:
        # Shaped at the source: only the fields this task needs, and a VISIBLE
        # marker so the model knows something was left out and how to get it.
        record["service_log"] = f"[trimmed: {len(log)} log lines omitted; ask for them if needed]"
    return json.dumps(record)


def fleet_history(trimmed: bool) -> list[dict]:
    """The conversation after three work orders were fetched (append-only)."""
    history = [{"role": "user", "content": FLEET_TASK}]
    for number, order_id in enumerate(["WO-2041", "WO-2042", "WO-2043"], 1):
        call_id = f"toolu_lab_{number:02d}"
        history.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": call_id, "name": "workorders_get", "input": {"order_id": order_id}}]})
        history.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call_id, "content": work_order(order_id, trimmed)}]})
    return history


# =========================================================================== #
# The fixes that live on the Claude API
# =========================================================================== #
# Request shapes from the current API reference and the installed SDK. Lesson
# 3.3 covers their other options (trigger, keep, pause_after_compaction).
# `instructions` on the compaction edit REPLACES the API's default summary
# prompt; it is not added to it (lesson 3.3). So it must be a complete prompt:
# what the summary is for, what must survive, and that no tool may be called.
# Leave the field out to keep the default prompt.
COMPACTION = {"betas": ["compact-2026-01-12"],
              "context_management": {"edits": [{"type": "compact_20260112",
                                                "instructions": SUMMARY_INSTRUCTIONS}]}}
CONTEXT_EDITING = {"betas": ["context-management-2025-06-27"],
                   "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}}
MEMORY_TOOL = {"type": "memory_20250818", "name": "memory"}


def without_messages(request: dict) -> dict:
    """A request ready to print: the long message list becomes a count, and our
    own tool definitions (printed in full earlier lessons) become their names.
    Anthropic-defined tools such as the memory tool are kept exactly."""
    shown = {k: v for k, v in request.items() if k != "messages"}
    if "tools" in shown:
        shown["tools"] = [t if "type" in t else f"<tool definition: {t['name']}>" for t in shown["tools"]]
    shown["messages"] = f"[{len(request['messages'])} messages, not printed]"
    return shown


def main() -> None:
    show.title("Lesson 5.7: Trace clinic - name the missing pattern, apply the fix")
    cases = {c["id"]: c for c in json.loads(DATA.read_text(encoding="utf-8"))["cases"]}

    # ------------------------------------------------------------------ 1 --
    show.step("1. Four patterns, each missing or misapplied")
    # A pattern is a structural part of an agent, not a sentence in a prompt.
    # MISSING = not there at all. MISAPPLIED = there, but wrong or misplaced.
    # The second is harder to spot because "we already have that" ends the search.
    show.table([
        ["termination", "same call repeated; resent after max_tokens", "cap that logs 'success'"],
        ["context", "input tokens climb; quality drops after turn N", "hand-edited history; tiny compaction trigger"],
        ["isolation", "lead reads everything itself", "dependent steps split; vague briefs"],
        ["memory", "re-asks settled facts; repeats dead ends", "whole histories replayed; volatile values stored"],
    ], ["pattern", "missing looks like", "misapplied looks like"])
    show.say("""
        Symptoms are not causes. "It picked the wrong tool after turn eight" and "it
        forgot the format" sound like prompt problems; in a trace they often turn out to
        be a window problem. Read the trace before touching the prompt.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. How to read a trace")
    # Read in this order: stop_reason (did each turn end the way the loop
    # expected?), the tool calls and their arguments (repeats? the right tool?),
    # input tokens (is the window growing, and by what?), and the window column
    # (lead or subagent, which session).
    show.say("""
        Case 1 as a table. One row per request. "window" says whose context the
        request belongs to (session / lead or subagent). "in" is everything the model
        read on that request; "out" is its reply. The calls are tool_use blocks
        written by the model; their results are written by your code and appear in
        the NEXT row's "in".
    """)
    print_trace(cases[1])
    # The arithmetic behind every "after" number in this lesson must first
    # reproduce the recorded "before". Otherwise a simulated improvement means nothing.
    matches = all(case_sizes(c)[t["n"]] == t["input_tokens"] for c in cases.values() for t in c["turns"])
    show.value(f"arithmetic reproduces all {len(cases)} traces", "yes" if matches else "NO - check the data file")

    # ------------------------------------------------------------------ 3 --
    show.step("3. The clinic: six labelled cases")
    # For each case: the incident as the team wrote it, the trace, what each
    # detector saw, the verdict, the matching fix, and the same metric re-measured.
    results = {}
    for case_id in range(1, 7):
        print()
        results[case_id] = clinic(cases[case_id], with_trace=case_id != 1)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Summary: verdicts against the answer key")
    rows = []
    for case_id, (verdict, measured) in results.items():
        expected = cases[case_id]["expected"]
        key = (expected["pattern"], expected["usage"])
        metric = f"{measured[0]}: {measured[1]} -> {measured[2]}" if measured else "-"
        rows.append([case_id, " ".join(key), " ".join(verdict or ("none",)), "yes" if verdict == key else "NO", metric])
    show.table(rows, ["case", "answer key", "detectors", "agree", "re-measured"])
    show.say("""
        Not one of these fixes is a prompt change. Each one changes the structure: an
        exit, a window policy, where work runs, or what is kept between sessions.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Case 7 is yours")
    case = cases[7]
    show.say(headline(case))
    print_trace(case)
    verdict, findings = diagnose(case)
    for name, usage, evidence in findings:
        for line in evidence:
            print(f"  {name} detector: {line}")
    answer = " ".join(verdict) if verdict else "none"
    mine = " ".join(MY_DIAGNOSIS.lower().split())     # case and extra spaces do not matter
    if not mine:
        show.note("MY_DIAGNOSIS at the top of this file is empty. Read the evidence above, write your "
                  "diagnosis there (for example 'memory missing') and run again.")
        show.note(f"Answer key, for when you have tried: {answer}.")
    elif mine == answer:
        show.note(f"Correct: {answer}.")
    else:
        show.note(f"You wrote '{MY_DIAGNOSIS}'. The answer key says '{answer}'. Look at the last "
                  f"turn's stop_reason and the logged outcome.")
    if verdict in FIXES:
        changes, metric, before, after = FIXES[verdict](case)
        for change in changes:
            print(f"  fix: {change}")
        show.value("re-measured", f"{metric}: {before} -> {after}")

    # ------------------------------------------------------------------ 6 --
    show.step("6. A model as a second opinion")
    # Give a model the same traces and the four pattern names. It can triage a
    # pile of incidents quickly, but its answer is a claim to check, not a
    # verdict: compare it with the detectors before acting on it.
    #
    # COST GATE. On Claude, steps 6, 7 and 8 send up to 12 requests, each allowed
    # max_tokens=4096 (thinking counts as output): about 1.05 USD at list price
    # in the worst case. So the lesson asks once, here. On "no", or when nobody
    # is at the keyboard, steps 6 and 7 use the scripted replies and step 8 only
    # prints its requests.
    provider = None
    if current_provider() == "claude" and not show.confirm(
            "Steps 6 to 8 live: up to 12 requests to Claude (6 triage, 2 measurements, up to 4 "
            "server-side fixes), worst case about 1.05 USD at claude-opus-5-5 list prices - send it?"):
        provider = "offline"
        show.note("Not sent: the scripted replies stand in for Claude in steps 6 and 7.")
    if current_provider() == "offline":
        show.note("Offline: the model answers below are scripted (one is wrong on purpose).")
    rows = []
    for case_id in range(1, 7):
        detector = results[case_id][0] or ("none", "")
        answer = ask_model(cases[case_id], provider)
        if answer is None or answer.get("pattern") not in PATTERNS:
            rows.append([case_id, " ".join(detector), "(no usable answer)", "-", "-"])
            continue
        said = (answer.get("pattern"), answer.get("usage"))
        agree = "yes" if said == detector else ("pattern only" if said[0] == detector[0] else "NO")
        rows.append([case_id, " ".join(detector), f"{said[0]} {said[1]}", agree, str(answer.get("turns", ""))[:24]])
    show.table(rows, ["case", "detectors", "model", "agree", "turns cited"])
    differ = [str(row[0]) for row in rows if row[3] != "yes"]
    if not differ:
        show.say("""
            Full agreement this time. A different model, prompt or trace can change
            that; the detectors' answers depend only on the trace.
        """)
    else:
        show.say(f"""
            They differ on case(s) {", ".join(differ)}. Look at what the model latched
            onto: often the loudest symptom (a full window, a repeated call) rather than
            the cause. Use a model to sort a pile of incidents; check its verdict
            against the evidence before you act on it.
        """)
    if "6" in differ:
        # The classic confusion: a full window is the loudest symptom in case 6,
        # but the window is full of REPLAYED HISTORY, so the cause is memory scope.
        show.note("Case 6: the window is full, but full of replayed history - a memory-scope choice.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Measure it live: tool output spends the window")
    # The same conversation twice: three work orders already fetched, the model
    # asked for its next step. Run A carries the full tool results; run B the
    # same results shaped at the source. The input token counts come from the
    # back end itself (offline: an estimate of about four characters per token).
    measured = {}
    for label, trimmed in (("A: full tool results", False), ("B: shaped at the source", True)):
        reply = chat(fleet_history(trimmed), system="You are a workshop service planner.", tools=TOOLS,
                     max_tokens=MAX_TOKENS, temperature=0,
                     offline={"tool": "workorders_get", "input": {"order_id": "WO-2044"}},
                     provider=provider)
        measured[label] = reply.usage.get("input_tokens", 0)
        calls = [f"{u['name']}({json.dumps(u.get('input', {}))})" for u in reply.tool_uses]
        show.value(label, f"input_tokens={measured[label]}  next step: {', '.join(calls) or 'no tool call'}")
        if not calls:
            show.note("The model did not call a tool this time (expected: workorders_get for WO-2044). "
                      "Run again, or compare with --offline.")
    show.say("""
        The window is spent by what your code puts in it. Shaping the result before it
        is appended is the cheapest fix, and the history stays append-only. Check the
        model's next step in both runs too: a fix that shrinks the window but loses
        what the model needed is not a fix.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. The server-side fixes on the Claude API")
    # On Claude, context editing and compaction run ON THE SERVER: your code
    # keeps the history append-only (every response appended in full,
    # compaction blocks included) and the server decides what the model reads.
    # That is why they are not "history edits": nothing you sent before is
    # changed by your code. (Clearing still changes what the server reads, so
    # it invalidates the cached prompt prefix and the cache is written again.) Both are
    # beta features, so the request goes through
    # client.beta.messages.create(betas=[...], ...).
    # A local model has none of this: the simulator in step 3 only imitates
    # the effect on token counts.
    history = fleet_history(trimmed=False)
    editing = claude_request(history, tools=TOOLS, max_tokens=MAX_TOKENS, extra={"claude": CONTEXT_EDITING})
    show.data(without_messages(editing), "Context editing: clear old tool results (no summary)")
    compacting = claude_request([{"role": "user", "content": FLEET_TASK}], max_tokens=MAX_TOKENS,
                                extra={"claude": COMPACTION})
    show.data(without_messages(compacting), "Compaction: summarise earlier context at the trigger")
    # The memory tool needs no beta flag. Its commands are run by YOUR code
    # (memory_command above stands in for a real store).
    remembering = claude_request([{"role": "user", "content": "Remember: customer C-104 prefers text messages."}],
                                 tools=[MEMORY_TOOL], max_tokens=MAX_TOKENS)
    show.data(without_messages(remembering), "Memory tool: Claude asks, your code stores")
    show.say("""
        Editing and compaction work inside one session; memory works across sessions.
        Many long-running agents use all three. Two warnings from the API reference:
        a compaction trigger set far below the default compacts long before it is
        needed (each compaction is an extra model call and can drop detail), and a
        remaining-context countdown shown to the model can make it wrap up early.
    """)
    # In the Agent SDK the loop compacts by itself and emits a SystemMessage
    # with subtype "compact_boundary" when it does. Early instructions may not
    # survive the summary, so standing rules belong in the project-root
    # CLAUDE.md: Claude Code re-reads it from disk and re-injects it after
    # compaction, while a rule given only in conversation can be lost.

    if current_provider() == "claude" and provider is None:
        reply = chat(history, tools=TOOLS, max_tokens=MAX_TOKENS, extra={"claude": CONTEXT_EDITING},
                     offline="unused")
        show.value("context editing", f"stop_reason={reply.stop_reason} input_tokens={reply.usage.get('input_tokens')}")
        convo = [{"role": "user", "content": FLEET_TASK}]
        reply = chat(convo, max_tokens=MAX_TOKENS, extra={"claude": COMPACTION}, offline="unused")
        # Append the WHOLE content: a compaction block, when the server writes
        # one, must go back on the next request or the summary is lost.
        convo.append(reply.as_message())
        show.value("compaction", f"block types returned: {[b.get('type') for b in reply.content]}")
        store: dict = {}
        convo = [{"role": "user", "content": "Remember: customer C-104 prefers text messages."}]
        reply = chat(convo, tools=[MEMORY_TOOL], max_tokens=MAX_TOKENS, offline="unused")
        if reply.tool_uses:
            convo.append(reply.as_message())
            results = []
            for use in reply.tool_uses:
                outcome = memory_command(store, use.get("input") or {})
                show.value("memory command", f"{json.dumps(use.get('input'))[:70]} -> {outcome[:60]}")
                block = {"type": "tool_result", "tool_use_id": use["id"], "content": outcome}
                if outcome.startswith("Error"):
                    block["is_error"] = True
                results.append(block)
            convo.append({"role": "user", "content": results})
            reply = chat(convo, tools=[MEMORY_TOOL], max_tokens=MAX_TOKENS, offline="unused")
        else:
            show.note("Claude did not ask to use the memory tool this time; nothing was stored.")
        show.value("memory, final reply", (reply.text or "(no text)")[:80])
    elif current_provider() == "claude":
        show.note("Not sent (the cost question in step 6 was answered no). Nothing above was sent.")
    else:
        show.note("These requests are sent only with --provider claude. Nothing above was sent.")

    show.note("The small store in case 5 refuses a path that escapes /memories, but it has no size limit "
              "and cannot tell when a note has gone stale. Lesson 9.7 builds both.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. When no pattern fits: the cause is outside the code")
    # The four detectors read the trace. Some faults leave a healthy-looking
    # trace: the loop ends, windows are small, nothing repeats. What changed is
    # the BEHAVIOUR, and the cause lies in something your code does not hold:
    # a model setting, a default that differs between models, a shared config
    # file, a data source. Asking "which pattern is missing?" cannot find it.
    # The question to ask then is "what changed between the last good run and
    # the first bad one?" - a comparison of change histories, not of code.
    env = json.loads(ENVIRONMENT_DATA.read_text(encoding="utf-8"))
    show.say("""
        Case 8 (invented numbers). Wrong-part returns rose in week 13 (2% to 9%) and no one shipped
        a change to the agent. Run the four detectors on one trace from each week:
    """)
    rows = []
    for trace in env["traces"]:
        verdict, _ = diagnose(trace)
        calls = [c["name"] for t in trace["turns"] for c in t["tool_calls"]]
        rows.append([trace["title"], " ".join(verdict) if verdict else "none",
                     trace["turns"][-1]["stop_reason"], ", ".join(calls)])
    show.table(rows, ["trace", "verdict", "last stop", "tool calls"])
    print()
    show.say("No detector fires, so no pattern is named. The difference is one missing call: the compatibility check.")
    # One trace per week could be chance, so first check that the missing call
    # is a habit: the share of ALL tasks in which the agent made the check.
    show.say("One missing call could be chance. The weekly numbers (invented) say it is not:")
    rows = []
    for week in env["weeks"]:
        rows.append([week["label"], f"{week['fit_checks'] / week['tasks']:.0%}",
                     f"{week['wrong_part_returns'] / week['tasks']:.0%}", week["avg_output_tokens_per_turn"]])
    show.table(rows, ["week", "tasks with a fit check", "wrong-part returns", "output tokens/turn"])
    print()
    # Now put the two weeks side by side. Rows that differ are the suspects;
    # rows that are equal are cleared. Anything you did not list is neither,
    # so list settings and data too, not only what lives in your repository.
    show.say("What was different? The change history of the two weeks, row by row:")
    last_good, first_bad = env["weeks"]
    keys = ["agent_code", "system_prompt", "tool_schemas", "parts_data", "model", "effort"]
    show.table([[k, last_good[k], first_bad[k], "SAME" if last_good[k] == first_bad[k] else "CHANGED"]
                for k in keys], ["what", last_good["label"], first_bad["label"], ""])
    show.value("suspects", ", ".join(k for k in keys if last_good[k] != first_bad[k]) or "none")
    print()
    # What the documentation says about this kind of change:
    #   * a request that sets no effort runs at the model's default, which is
    #     high on Claude Opus 5 and medium on Claude Opus 5.5, so the same
    #     request runs one level lower after the model change;
    #   * lower effort means fewer and terser tool calls;
    #   * a level name does NOT mean the same amount of thinking on two models,
    #     and medium on Opus 5.5 matches or beats high on Opus 5 in Anthropic's
    #     own coding and knowledge-work tests. So "one level lower" does not
    #     have to mean "worse": only your own tasks can tell.
    # The shape in the tables (fewer checks, shorter turns) fits an effort
    # cause, but that is a lead, not proof. Two things moved together, so the
    # test must move them one at a time.
    show.say("""
        Two suspects, and they moved together: a shared config file, which nobody on the
        team reviewed, switched the model, and the agent never set an effort, so the new
        model's default applied. The documentation says lower effort means fewer and
        terser tool calls. That fits the missing checks, but it does not prove the cause.
    """)
    show.say("To separate the suspects, run the same tasks again and change one thing at a time:")
    show.table([
        ["new model, effort set to high", "the lower effort explains it", "the new model itself is still a suspect"],
        ["old model, effort set to medium", "effort alone does not explain it", "lower effort hurts this task on the old model too"],
    ], ["rerun", "if the fit-check rate recovers", "if it stays low"])
    print()
    show.say("""
        Whatever the answer, two repairs last. Set the model and the effort explicitly, in
        a file your team reviews. And if an order must never go out without a fit check,
        let your code demand the check before the order, so that no setting can drop it.
    """)
    show.table([
        ["a loop, a full window, unused results in it, a re-asked fact", "name the pattern (steps 1 to 5)"],
        ["a healthy trace, but quality or behaviour moved", "compare the change histories"],
        ["both at once", "fix the pattern, then still explain the change"],
    ], ["what you see", "start with"])
    show.note("Lesson 12.4 builds the timeline and the postmortem for causes outside your code; lesson 11.5 "
              "compares the first day on a new model with the old one; lesson 10.5 pins prompt, model, "
              "settings and tool versions as one release.")

    show.takeaways([
        "Four families cover most agent faults - termination, context, isolation, memory - "
        "and each can be missing or misapplied.",
        "Find the evidence in the trace first: repeated calls, the token curve and what fills it, "
        "results nobody used, facts asked twice.",
        "Match the fix to the pattern. A prompt change fixes none of these structural faults.",
        "Prefer append-only history with server-side context editing or compaction over editing "
        "the message list by hand; keep standing rules where every request carries them.",
        "Memory scope follows the shape of the sessions; the context strategy follows what is "
        "spending the window.",
        "A diagnosis is confirmed only when the fix moves the same number on the same trace. "
        "If no pattern fits, compare what changed outside the code.",
    ])

    # TRY THIS
    # --------
    # 1. Fill in MY_DIAGNOSIS for case 7 and run again.
    # 2. Change CLEAR_KEEP to 1, then to 6, and watch case 2's peak (with 6 it
    #    stays over the budget). Keeping fewer results saves more, but the server clears by age, not by need:
    #    if a later turn still needed an old result, it is gone and must be
    #    fetched again. A larger keep, exclude_tools or compaction (which keeps
    #    a summary) is then the better tool.
    # 3. Change PLACEHOLDER_TOKENS to 500 and see how much of case 2's saving
    #    survives when the placeholder is not small.
    # 4. In detect_isolation, loosen the MISSING test to "len(unused) >= 2 and
    #    unused_tokens >= 0.05 * peak". Cases 1 and 5 now also show isolation
    #    evidence (their unused results are a few hundred tokens), yet the
    #    verdicts do not change: termination and memory run first in DETECTORS.
    #    A detector that is too sensitive adds noise; the order keeps the cause on top.
    # 5. In data/07_environment_case.json give week 13 another "parts_data" value
    #    and run again. Step 9 now lists three suspects (the paragraphs below the
    #    table are fixed text and still speak of two). Write down the one extra
    #    rerun that would clear or confirm the parts data, changing nothing else.


if __name__ == "__main__":
    run_lesson(main)
