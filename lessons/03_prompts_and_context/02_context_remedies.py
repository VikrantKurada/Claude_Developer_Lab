"""
Lesson 3.2: Four remedies - prune tool output, compact, isolate in a subagent, or start fresh

WHAT YOU WILL LEARN
-------------------
* Four ways to deal with a conversation that has grown too large, each written
  as a few lines of plain Python around a message list:
      PRUNE     blank out old tool results, keep the shape of the conversation
      COMPACT   replace the history with a summary that a model writes
      ISOLATE   give a noisy side task to a subagent that returns a short answer
      RESTART   open a fresh session from a written handoff note
* What each remedy gives up, and how to test a summary with "canary facts".
* Why "just delete the old tool results" breaks the next request.
* How to choose a remedy from a diagnosis, and the Claude Code command for each.
* When to act: a sweep of prune and compact triggers that prices each setting,
  cache rewrites included, against a window limit and a cost cap.

WHY IT MATTERS
--------------
A long session is re-sent in full on every turn, so stale content is paid for
again and again and slowly crowds out the instructions that matter (lesson 3.1
shows how to see that). Each remedy buys the space back at a different price.
Choose the wrong one and the product forgets a refund it already approved,
repeats a mistake it already fixed, or keeps following a bad idea. The choice
is a product decision: what are you willing to lose?

HOW TO RUN
----------
    python run.py 3.2                    summaries written by your local model
    python run.py 3.2 --offline          scripted replies, same result every run
    python run.py 3.2 --provider claude  the same code, answered by Claude

Nothing in this lesson needs Claude: all four remedies are your own code.
Lesson 3.3 shows the versions the Claude API can run for you on the server.

WORDS USED
----------
context window  everything the model can see in one request: system prompt,
                tool definitions and every message. Measured in tokens.
tool result     the output of a tool, sent back to the model in a user message.
pairing rule    every tool call in the history needs its tool result, and the
                other way round. The Claude API rejects a request that breaks it.
canary fact     a fact you know must survive; you look for it after shortening.
subagent        a second conversation with its own, empty context window.
handoff note    a short written state that a new session starts from.
trigger         the request size at which a remedy starts to act.
cache rewrite   a request that must write its prompt to the cache again because
                an earlier message changed, instead of reading it back cheaply.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy      # noqa: E402
import json      # noqa: E402
import textwrap  # noqa: E402

from lab import (ROOT, Script, chat, claude_model, current_provider, estimate_tokens,  # noqa: E402
                 pricing, run_agent, run_lesson, show, text_of, tool_call)

DATA = Path(__file__).resolve().parent / "data"

# SOURCES for step 9 (cache prefix order, 5-minute lifetime, write and read
# rates, minimum length and lookback that the sketch ignores):
#   https://platform.claude.com/docs/en/build-with-claude/prompt-caching

# A LOCAL-MODEL DETAIL. Ollama chooses a default context length from the memory
# of the graphics card (4k tokens on cards under 24 GiB, per docs.ollama.com at
# the time of writing). When we sent this lab's local server a prompt longer
# than that, it cut the prompt WITHOUT raising an error (the reply reported
# about 1,000 input tokens for a 5,000-word prompt at num_ctx 1024). The Ollama
# documentation does not describe this, so test your own version.
# A summariser that silently lost the start of the transcript would drop facts
# for the wrong reason, so every call asks the local server for 8,192 tokens.
# Claude never sees this entry: its window belongs to the model, and a request
# that does not fit is refused, not trimmed (lesson 3.1, step 7).
LOCAL = {"ollama": {"options": {"num_ctx": 8192}}}

# What a cleared tool result is replaced with. The wording is ours. It tells the
# model two things: something was here, and how to get it back.
PLACEHOLDER = "[old tool result cleared to save context; call the tool again if you need it]"


def load(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def show_text(text: str) -> None:
    """Print long text in full, indented and wrapped, keeping its line breaks."""
    for line in text.splitlines() or [""]:
        print(textwrap.fill(line, 84, initial_indent="    ", subsequent_indent="    ") or "")


def blocks_of(message: dict) -> list[dict]:
    """A message's content as a list of blocks. Plain-string content is the
    short form of one text block, so we wrap it to treat both forms alike."""
    content = message["content"]
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def ledger(messages: list[dict], system: str = "", tools: list | None = None) -> dict:
    """Estimated tokens per kind of content (lesson 3.1 builds this in full).
    estimate_tokens() is the lab's rough 4-characters-per-token rule, so these
    numbers are for comparing before with after, not for billing."""
    count = {"system": estimate_tokens(system), "tools": estimate_tokens(json.dumps(tools or [])),
             "text": 0, "tool_use": 0, "tool_result": 0}
    for message in messages:
        for block in blocks_of(message):
            if block["type"] == "tool_use":
                count["tool_use"] += estimate_tokens(json.dumps(block["input"]))
            elif block["type"] == "tool_result":
                count["tool_result"] += estimate_tokens(text_of(block.get("content")))
            else:
                count["text"] += estimate_tokens(block.get("text", ""))
    count["total"] = sum(count.values())
    return count


def render(messages: list[dict]) -> str:
    """The conversation as plain text: what we hand to a summariser, and what
    the canary check searches."""
    lines = []
    for message in messages:
        for block in blocks_of(message):
            if block["type"] == "tool_use":
                lines.append(f"ASSISTANT called {block['name']}({json.dumps(block['input'])})")
            elif block["type"] == "tool_result":
                label = "TOOL ERROR" if block.get("is_error") else "TOOL RESULT"
                lines.append(f"{label}: {text_of(block.get('content'))}")
            elif block.get("text"):
                lines.append(f"{message['role'].upper()}: {block['text']}")
    return "\n".join(lines)


def check_canaries(text: str, canaries: list[dict]) -> list[bool]:
    """CANARY FACTS. Before shortening a history, write down the facts that must
    survive. Afterwards, search for them. A canary is "kept" when every group of
    its `needles` (alternative spellings) has at least one match in the text.
    This is a cheap smoke test: it proves the identifier is still there, not
    that the sentence around it is true. Lesson 7.1 covers stronger graders."""
    lowered = text.lower()
    return [all(any(needle.lower() in lowered for needle in group) for group in canary["needles"])
            for canary in canaries]


# --------------------------------------------------------------------------- #
# The pairing rule, and remedy 1: prune tool output
# --------------------------------------------------------------------------- #

def validate_history(messages: list[dict]) -> list[str]:
    """Check the PAIRING RULE of the Claude Messages API; return the problems.

    When an assistant message contains tool_use blocks, the very next message
    must be a user message with one tool_result for each of them, matched by id
    (`tool_use_id`). A result whose call is missing is just as invalid. Claude
    rejects a request that breaks the rule. This function imitates that check,
    so you can watch it fail with no API at all. (The documentation adds one
    more rule this sketch does not check: in that user message the tool_result
    blocks come FIRST, and any text goes after them.)"""
    problems = []
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            nxt = messages[index + 1] if index + 1 < len(messages) else {"role": "user", "content": ""}
            answered = {b.get("tool_use_id") for b in blocks_of(nxt) if b["type"] == "tool_result"}
            for block in blocks_of(message):
                if block["type"] == "tool_use" and block["id"] not in answered:
                    problems.append(f"message {index + 1}: tool_use {block['id']} ({block['name']}) "
                                    "has no tool_result in the next message")
        else:
            before = messages[index - 1] if index > 0 else {"role": "assistant", "content": ""}
            asked = {b.get("id") for b in blocks_of(before) if b["type"] == "tool_use"}
            for block in blocks_of(message):
                if block["type"] == "tool_result" and block["tool_use_id"] not in asked:
                    problems.append(f"message {index + 1}: tool_result for {block['tool_use_id']} "
                                    "has no tool_use in the message before it")
    return problems


def stale_results(messages: list[dict], keep_last: int, exclude_tools: tuple) -> dict:
    """Which tool results may be cleared: {tool_use_id: "tool(input)"}.
    The newest `keep_last` results stay, because the model is probably still
    working with them. Results of tools named in `exclude_tools` always stay:
    use that for output that guides the whole task (here, the policy text)."""
    calls = {b["id"]: b for m in messages for b in blocks_of(m) if b["type"] == "tool_use"}
    results = [b["tool_use_id"] for m in messages for b in blocks_of(m) if b["type"] == "tool_result"]
    # results[:-3] means "all but the last 3". keep_last=0 needs its own case,
    # because results[:-0] is an empty list, which would clear nothing.
    old = results[:-keep_last] if keep_last else results
    # A result whose call is missing is skipped (validate_history reports it).
    return {i: f"{calls[i]['name']}({json.dumps(calls[i]['input'])})"
            for i in old if i in calls and calls[i]["name"] not in exclude_tools}


def prune_tool_results(messages: list[dict], keep_last: int = 3, exclude_tools: tuple = ()) -> list[dict]:
    """REMEDY 1: PRUNE. Replace the CONTENT of stale tool results with a short
    placeholder. Nothing is summarised and no message is removed: every
    tool_use still has its tool_result, so the pairing rule holds, and the model
    can still see WHICH tools it called and with what input.

    We work on a deep copy. Keep the full transcript in your own storage (for
    audits and debugging) and send the pruned view.

    The Claude API can do this on the server ("context editing", strategy
    `clear_tool_uses_20250919`). It also replaces each cleared result with a
    placeholder, and its settings include `keep` (written as
    {"type": "tool_uses", "value": 3}; 3 is the default) and `exclude_tools`
    (a list of tool names). Lesson 3.3 shows that request."""
    stale = stale_results(messages, keep_last, exclude_tools)
    pruned = copy.deepcopy(messages)
    for message in pruned:
        for block in blocks_of(message):
            if block["type"] == "tool_result" and block["tool_use_id"] in stale:
                block["content"] = PLACEHOLDER
    return pruned


def prune_by_deleting(messages: list[dict], keep_last: int = 3, exclude_tools: tuple = ()) -> list[dict]:
    """THE WRONG WAY, kept here so you can watch it fail: remove the stale
    tool_result blocks (and any message left empty). It saves a few more tokens
    and leaves tool_use blocks with no answer, which the Claude API rejects."""
    stale = stale_results(messages, keep_last, exclude_tools)
    remaining = []
    for message in copy.deepcopy(messages):
        if isinstance(message["content"], list):
            message["content"] = [b for b in message["content"]
                                  if not (b["type"] == "tool_result" and b["tool_use_id"] in stale)]
        if message["content"]:
            remaining.append(message)
    return remaining


# --------------------------------------------------------------------------- #
# Remedy 2: compact
# --------------------------------------------------------------------------- #

# The summariser's instruction is a prompt like any other, and it decides what
# survives. Both instructions below allow the SAME length. The second one NAMES
# what must be kept and gives each kind of fact its own labelled line, so that a
# missing kind is obvious to the model while it writes and to you when you read.
# A summariser left to choose for itself keeps the story and drops the state:
# identifiers, decisions, the errors already met and what is still open.
BARE = "Summarise the conversation in at most 100 words."
SPECIFIC = (
    "Summarise the conversation in at most 100 words, so that a colleague can continue the case "
    "without the transcript. Write four labelled lines. IDS: every order id, repair ticket id and "
    "claim number, exactly as written. DECISIONS: every decision already made, with its amount. "
    "TOOL ERRORS: every tool call that failed, naming the tool and what fixed it. OPEN QUESTIONS: "
    "every customer question that is still unanswered. Leave out tool output that led nowhere."
)


def compact(messages: list[dict], instruction: str, offline: str,
            provider: str | None = None) -> tuple[list[dict], str]:
    """REMEDY 2: COMPACT. Ask a model to summarise the history, then continue
    from the summary INSTEAD of the history. Returns (new message list, summary).

    The transcript goes in as plain text inside <transcript> tags, with the
    instruction after it. Sent as text, with no tools offered, the old
    conversation reads as material to summarise, not as a case to carry on.

    The new history is ONE user message holding the summary. To carry on, add
    the next question to that same message. Nothing older is replayed. That
    shape matters on Claude: see the caveat in step 3 of main()."""
    prompt = f"<transcript>\n{render(messages)}\n</transcript>\n\n{instruction}"
    reply = chat([{"role": "user", "content": prompt}],
                 system="You write handoff summaries of customer service conversations.",
                 max_tokens=450, extra=LOCAL, offline=offline, provider=provider)
    if reply.stop_reason == "max_tokens":
        # The summary ran past our ceiling and lost its ending. A canary that sat
        # in the missing part will show as LOST for that reason, not because of
        # the instruction. Always check stop_reason before you trust a summary.
        show.note("A summary hit max_tokens and was cut off: whatever came last is missing.")
    summary = reply.text.strip()
    return [{"role": "user", "content": "Summary of the conversation so far:\n" + summary}], summary


# --------------------------------------------------------------------------- #
# Remedy 3: isolate a side task in a subagent
# --------------------------------------------------------------------------- #

def delegate(sub: dict, policy_tool: dict, provider: str | None = None):
    """REMEDY 3: ISOLATE. Run a side task as a separate conversation.

    A SUBAGENT is nothing more than a second agent loop with its own message
    list. It starts empty: it does not see the parent's history, so the BRIEF
    must carry everything it needs: a scoped task, the minimum context
    (including any earlier result it depends on), the tools to use, when to
    stop and what to return. Whatever it reads stays in ITS window. Only its
    final text goes back to the parent.

    Returns (the run, the list of searches it made)."""
    searches = []

    def search_policy(**tool_input):
        # A canned handbook: page 1 for the first search, page 2 for the second,
        # and the last page again for any search after that, whatever the query.
        # Each page is long, which is the point: this is the noise we keep away.
        searches.append(tool_input.get("query", ""))
        return sub["pages"][min(len(searches), len(sub["pages"])) - 1]

    # Offline, the "model" searches three times and then answers. run_agent() is
    # the lab's agent loop (lab/agent.py); trace=False keeps its steps off the
    # screen, just as the parent conversation never sees them.
    script = Script([tool_call("search_policy", query=q) for q in sub["offline_searches"]]
                    + [sub["offline_answer"]])
    run = run_agent(sub["brief"], tools=[policy_tool], handlers={"search_policy": search_policy},
                    system=sub["system"], max_turns=5, max_tokens=300, trace=False,
                    extra=LOCAL, offline=script, provider=provider)
    return run, searches


# --------------------------------------------------------------------------- #
# Choosing: the decision table as code
# --------------------------------------------------------------------------- #

def choose_remedy(flags: dict) -> tuple[str, str]:
    """Pick a remedy from a diagnosis. The ORDER of the questions is the lesson.
    First: is this context worth keeping at all (wrong path, unrelated task)?
    Second: can the growth be prevented (injected history, a noisy side task)?
    Only then shrink what is there, and try the remedy that loses least first:
    pruning loses detail you can fetch again, a summary loses for good."""
    if flags.get("wrong_path"):
        return "REWIND or RESTART", ("a summary would carry the wrong idea forward; go back to "
                                     "before it, or start fresh with a note of what was ruled out")
    if flags.get("unrelated_next_task"):
        return "RESTART", "nothing in the window helps the new task; save what must last, then clear"
    if flags.get("injected_history"):
        return "WRITTEN MEMORY", ("the bloat is rebuilt at every start; keep a short file of durable "
                                  "facts and look the rest up on demand")
    if flags.get("noisy_side_task"):
        return "ISOLATE", "only the answer matters, not the reading that led to it"
    if flags.get("stale_tool_output"):
        return "PRUNE", ("old tool output is the waste; the dialogue and decisions stay word for "
                         "word. Compact afterwards only if the window is still nearly full")
    if flags.get("near_limit"):
        return "COMPACT", "the work continues and all of it matters; summarise with a tested instruction"
    return "LEAVE IT", "no problem was diagnosed; every remedy loses something"


# --------------------------------------------------------------------------- #
# Choosing WHEN: a trigger sweep over the growing session
# --------------------------------------------------------------------------- #

SUMMARY_HEAD = "Summary of the conversation so far:"


def simulate_triggers(history: list[dict], system: str, tools: list, clear_at: int | None,
                      compact_at: int | None, instruction: str, summary: str, summary_kept: list[bool],
                      canaries: list[dict], model: str) -> dict:
    """Replay the recorded session one request at a time under one TRIGGER POLICY
    and add up what it costs. A trigger is the request size at which a remedy
    starts to act. Before each request: prune when the estimate passes
    `clear_at` (with the settings of step 2); then, at a customer turn (never inside a tool round), compact
    when it still passes `compact_at`. None means "never".

    This is a SIMULATION built on four assumptions, all of them ours:
    * The recorded messages arrive unchanged, whatever the view has lost. A real
      agent that lost a fact might ask again or make a wrong call; a replay
      cannot show that.
    * A summary written at any point keeps the same KINDS of facts the
      instruction kept in step 3 (`summary_kept`), and is as long as that summary.
    * Caching: every request asks for its whole prompt to be cached. A later
      request reads from the cache only up to the end of an EARLIER request
      that is still an unchanged prefix of it; the rest is written again. A
      prune or a compaction changes an earlier message, so the next request
      falls back to an older entry or to nothing: that is a CACHE REWRITE.
      Real caching also has a lifetime, a minimum prompt length and a limited
      lookback; this sketch ignores all three (lesson 1.7).
    * Output tokens of the agent's own replies are the same under every
      policy, so they are left out. The summariser's call is counted, input
      and output, at the size compact() would send."""
    view, sent, carried = [], [], set()
    totals = {"cost": 0.0, "summariser": 0.0, "peak": 0, "rewrites": 0, "compactions": 0}
    upto = 0

    def plain(messages: list[dict]) -> str:
        # The canary text, without earlier summaries: what a summary carried is
        # tracked in `carried`, by the assumption above.
        return render([{**m, "content": [b for b in blocks_of(m)
                                         if not b.get("text", "").startswith(SUMMARY_HEAD)]}
                       for m in messages])

    for index, message in enumerate(history):
        if message["role"] != "user":
            continue                     # a request is sent after every user message
        view, upto = view + copy.deepcopy(history[upto:index + 1]), index + 1
        if clear_at and ledger(view, system, tools)["total"] > clear_at:
            view = prune_tool_results(view, 3, ("search_policy",))
        size = ledger(view, system, tools)["total"]
        if compact_at and size > compact_at and isinstance(message["content"], str):
            hits = check_canaries(plain(view[:-1]), canaries)
            carried = {n for n in carried | {n for n, hit in enumerate(hits) if hit} if summary_kept[n]}
            # The summariser reads the transcript so far and its instruction once,
            # uncached and without tools, as in compact(), and writes the summary.
            read = estimate_tokens(render(view[:-1])) + estimate_tokens(instruction)
            call = pricing.cost_usd(model, input_tokens=read, output_tokens=estimate_tokens(summary))
            totals["summariser"] += call
            totals["cost"] += call
            view = [{"role": "user", "content": [{"type": "text", "text": SUMMARY_HEAD + "\n" + summary},
                                                 {"type": "text", "text": message["content"]}]}]
            totals["compactions"] += 1
            size = ledger(view, system, tools)["total"]
        hit = max((tokens for earlier, tokens in sent if view[:len(earlier)] == earlier), default=0)
        if sent and hit < sent[-1][1]:
            totals["rewrites"] += 1
        totals["cost"] += pricing.cost_usd(model, cache_write_tokens=size - hit, cache_read_tokens=hit)
        sent.append((copy.deepcopy(view), size))
        totals["peak"] = max(totals["peak"], size)
    final = check_canaries(plain(view), canaries)
    totals["kept"] = sum(1 for n, hit in enumerate(final) if hit or n in carried)
    totals["requests"] = len(sent)
    return totals


def main() -> None:
    show.title("Lesson 3.2: Four remedies for a full context window")
    session = load("02_session.json")
    system, tools, history = session["system"], session["tools"], session["messages"]
    canary_file = load("02_canaries.json")
    canaries = canary_file["canaries"]
    outcome = []          # one row per remedy, for the comparison table in step 6

    def kept(text: str) -> str:
        return f"{sum(check_canaries(text, canaries))} of {len(canaries)}"

    # ------------------------------------------------------------------ 1 --
    show.step("1. The patient: a session bloated by tool output")
    # A recorded service desk session: 5 customer messages, 8 tool calls. Every
    # tool returned a full record, and the agent needed one or two facts from
    # each. The same order was read three times.
    before = ledger(history, system, tools)
    show.table([[k, v, f"{100 * v // before['total']}%"] for k, v in before.items()],
               ["bucket", "est. tokens", "share"])
    show.say("""
        Tool results are most of the window. The canary facts below are what any
        shortened version of this session must still contain.
    """)
    for canary in canaries:
        show.note(canary["fact"])
    outcome.append(["none (full history)", before["total"], kept(render(history)), "nothing, and it keeps growing"])

    # ------------------------------------------------------------------ 2 --
    show.step("2. Remedy 1: prune old tool results (blank the content, keep the pair)")
    # A COST NOTE BEFORE YOU PRUNE EVERY TURN. Changing earlier messages changes
    # the start of the request, and a prompt cache only pays off while that
    # start stays identical (lesson 1.7). So prune rarely and in large steps,
    # when the saving is worth a cache miss, not a little on every turn.
    keep_last, exclude_tools = 3, ("search_policy",)
    stale = stale_results(history, keep_last, exclude_tools)
    pruned = prune_tool_results(history, keep_last, exclude_tools)
    after = ledger(pruned, system, tools)
    show.value("tool_result tokens", f"{before['tool_result']} -> {after['tool_result']}")
    show.value("total tokens", f"{before['total']} -> {after['total']}")
    show.value("pairing problems", validate_history(pruned) or "none: the request is still valid")
    print("  what was lost: the output of")
    for call in stale.values():
        print("    " + call)
    show.say("""
        The lost detail can be fetched again by calling the tool, and the placeholder
        says so. The calls themselves are still there: the model can see that it
        called get_repair_status first with the order id and then with RT-3391, and
        its own words in between say why. What the customer and the assistant SAID is
        untouched too, which is why every canary survives. Now the tempting shortcut:
        delete the blocks instead of blanking them.
    """)
    broken = prune_by_deleting(history, keep_last, exclude_tools)
    show.value("total after deleting", f"{ledger(broken, system, tools)['total']} (a little smaller, and invalid)")
    # The message numbers below count positions in the SHORTENED list: deleting
    # messages has moved everything after them up.
    for problem in validate_history(broken):
        show.note("INVALID - " + problem)
    # The words quoted below are the example the Claude tool-use documentation
    # gives ("Handle tool calls" page). Error messages can change, so real code
    # branches on the HTTP status and error type, never on the text. Ollama,
    # through this lab's translation, accepts the broken history without
    # complaint (we tried it), so the bug stays hidden until the request goes
    # to Claude.
    show.say("""
        Claude rejects a history like that. The tool-use documentation gives the
        error as something like "tool_use ids were found without tool_result blocks
        immediately after". Prune content, keep structure.
    """)

    # COST GATE. From here to step 5 the lesson makes up to 9 model calls (this
    # turn, two summaries, a subagent of up to 5 turns, one fresh turn). On Claude
    # that can pass ten cents, so it asks first. A "no" (or nobody at the
    # keyboard) uses the scripted offline replies for those calls instead.
    backend = current_provider()
    if backend == "claude":
        # Ceiling: about 17,000 input tokens in all (the subagent re-sends its
        # pages each turn) and every reply at its max_tokens (2,800 in all).
        worst = "check the price of your model"
        if claude_model() in pricing.MODELS:
            dollars = pricing.cost_usd(claude_model(), input_tokens=17_000, output_tokens=2_800)
            worst = f"at most about ${dollars:.2f}"
        if not show.confirm(f"Up to 9 requests to {claude_model()} in steps 2 to 5 (about 17,000 input "
                            f"tokens in all; {worst} at list price) - send them?"):
            backend = "offline"
            show.note("Not sent. Steps 2 to 5 use the scripted offline replies instead.")

    # The pruned history is an ordinary request. Send it and let the agent take
    # its next turn; the customer's last question is still waiting for an answer.
    reply = chat(pruned, system=system, tools=tools, max_tokens=200, extra=LOCAL,
                 offline=tool_call("search_policy", query="loaner bike extension"), provider=backend)
    show.reply(reply, label="next turn on the pruned history")
    if not reply.tool_uses:
        show.note("This reply did not call a tool, so it answers without checking the handbook. "
                  "Compare it with what the subagent finds in step 4.")
    if backend != "offline":
        # Our ledger said one number, the back end counted another. Every model
        # has its own tokenizer, and records full of ids, digits and punctuation
        # usually split into more tokens per character than prose, so the
        # 4-characters rule tends to run low here. Lesson 3.1 (step 6) measures it.
        show.note(f"The ledger estimated {after['total']} tokens for this request; the back end "
                  f"counted {reply.usage.get('input_tokens')}. Estimates compare, they do not bill.")
    outcome.append(["1 prune", after["total"], kept(render(pruned)), "detail of old tool output"])

    # ------------------------------------------------------------------ 3 --
    show.step("3. Remedy 2: compact, and test the summary with canary facts")
    # A CAVEAT FOR CLAUDE. A thinking block is the model's own reasoning, returned
    # as a content block that you send back with the rest of the history. Recent
    # Claude models (Fable and Mythos 5.1 and 5.2, Opus 5.5, Sonnet 5.5 and Haiku
    # 5.5 when this was written; check the current documentation) compare every
    # thinking block you send back with the conversation that produced it: system
    # prompt, tools and all earlier messages ("preserved thinking"). Rewrite an
    # earlier message (pruning as in step 2, or a summary followed by a few old
    # turns kept word for word) and the later thinking no longer matches. Where the
    # check is enforced (accounts and models: see the Preserved thinking page) the
    # request fails with a 400 error, or, if you opt in, that reasoning is dropped.
    # Two shapes are safe: let the API prune and compact on the server (lesson
    # 3.3), or compact as here, into one user message with nothing older behind it,
    # never in the middle of a tool round. Do not edit thinking blocks or strip some
    # of them to save space: the documentation treats stripping only as a
    # deliberate, consistent step for turns kept after a compaction, or as a
    # one-time recovery. The recorded session in this lesson has no thinking blocks.
    scripted = canary_file["offline_summaries"]
    bare_history, bare_summary = compact(history, BARE, offline=scripted["bare"], provider=backend)
    good_history, good_summary = compact(history, SPECIFIC, offline=scripted["specific"], provider=backend)
    bare_kept, good_kept = check_canaries(bare_summary, canaries), check_canaries(good_summary, canaries)
    word = {True: "kept", False: "LOST"}
    show.table([[c["fact"], word[a], word[b]] for c, a, b in zip(canaries, bare_kept, good_kept)]
               + [["TOTAL", kept(bare_summary), kept(good_summary)]],
               ["canary fact", "BARE", "SPECIFIC"])
    show.note({"offline": "These summaries are scripted in data/02_canaries.json: a designed example, "
                          "not a measurement.",
               "ollama": "These summaries were written just now by the local model. Run again: they change.",
               "claude": "These summaries were written just now by the claude back end."}[backend])
    for label, summary in (("BARE", bare_summary), ("SPECIFIC", good_summary)):
        print(f"\n  Summary written from the {label} instruction:")
        show_text(summary or "(the model returned no text)")
    print()
    show.say("""
        Compaction saves the most and loses the most. A lost canary means the next
        turn cannot quote the claim number, or repeats the tool error. Read the
        summaries as well as counting: a summary can also state something that never
        happened, and canaries only catch what is missing. One run on one model proves
        little: edit SPECIFIC, run a few times, and watch which canaries appear and
        disappear before you trust an instruction.
    """)
    outcome.append(["2 compact, bare", ledger(bare_history, system, tools)["total"],
                    kept(bare_summary), "all the summary left out"])
    outcome.append(["2 compact, specific", ledger(good_history, system, tools)["total"],
                    kept(good_summary), "all the summary left out"])

    # ------------------------------------------------------------------ 4 --
    show.step("4. Remedy 3: isolate a noisy side task in a subagent")
    # The open question needs handbook research: several searches, long pages,
    # one short conclusion. Done in the main conversation, every page would stay
    # in the window for the rest of the session. Done by a subagent, the pages
    # live and die in the subagent's window. Note what kind of remedy this is:
    # it PREVENTS growth. It does not shrink what is already in the window.
    #
    # WHEN TO DELEGATE: the work is self-contained, its raw output is bulky and
    # only the conclusion is needed. WHEN NOT TO: the step needs back-and-forth
    # with the user, it shares a lot of context with the steps around it, or
    # speed matters (a subagent starts from nothing and must first read its way in).
    sub = load("02_subagent.json")
    print("  The brief (all the subagent will ever know about the case):")
    show_text(sub["brief"])
    policy_tool = next(tool for tool in tools if tool["name"] == "search_policy")
    run, searches = delegate(sub, policy_tool, provider=backend)
    sub_cost = ledger(run.messages, sub["system"], [policy_tool])["total"]
    answer = run.final_text.strip()
    if run.stopped_because != "end_turn" or not answer:
        # A small model may run out of turns or stop without a conclusion. The
        # harness must cope: here we pass on a plain failure message.
        show.note(f"The subagent stopped with '{run.stopped_because}' and no usable answer this time. "
                  "Run again, or compare with --offline.")
        answer = "The policy research did not finish. Ask the front desk."
    if len(answer) > 800:
        # The brief ASKS for three sentences. A prompt is a request; this line is
        # the guarantee that a talkative subagent cannot flood the parent anyway.
        answer = answer[:800] + " [cut by the harness]"
    print()
    show.value("searches it made", len(searches))
    for query in searches:
        print("    " + str(query))
    if not searches:
        # A small model sometimes answers from its own general knowledge instead
        # of using the tool. Such an answer looks just as confident: say so.
        show.note("The subagent never searched the handbook this time, so its answer is a guess. "
                  "Run again, or compare with --offline.")
    show.value("subagent window", f"about {sub_cost} tokens, thrown away when it finished")
    print("  answer returned to the parent:")
    show_text(answer)
    # Here the harness adds the answer as one more text block in the LAST user
    # message (the customer's question), so user and assistant turns still
    # alternate. Do not tack on a second user message: the Messages API
    # reference says consecutive user turns are combined, but the API's error
    # list also names consecutive same-role messages as a 400, so the safe habit
    # is one user message per turn. When the MODEL decides to delegate, the
    # subagent is offered to it as a tool and this text comes back as that
    # tool's tool_result: lesson 5.3 builds that orchestrator.
    last = copy.deepcopy(history[-1])
    last["content"] = blocks_of(last) + [{"type": "text", "text":
                                          "[Result of the policy research subagent]\n" + answer}]
    parent = history[:-1] + [last]
    grown = ledger(parent, system, tools)["total"] - before["total"]
    show.value("parent window grew by", f"{grown} tokens instead of about {sub_cost}")
    show.say("""
        The price: the parent cannot see HOW the answer was reached, so it cannot check
        it against the pages or reuse a page later. Read the answer above with that in
        mind. Do not delegate a step whose raw output you need to read yourself, and do
        not chain dependent steps through subagents: every handoff is a small summary,
        and details are lost at each one.
    """)
    outcome.append(["3 isolate (side task)", f"+{grown} in parent", "untouched", "how the answer was reached"])

    # ------------------------------------------------------------------ 5 --
    show.step("5. Remedy 4: a fresh session that starts from a handoff note")
    # RESTART means an empty message list. Everything not written down is gone,
    # so write first, clear second. Structured state (ids, amounts, decisions)
    # goes in JSON, where a missing field is obvious; free text is fine for
    # progress notes; a coding agent also has git commits as checkpoints.
    # The note lives in a FILE: a file survives a crash, a restart and a change
    # of model, and a long conversation survives none of them. Facts that should
    # outlive even this case (shop rules, a customer's standing preferences)
    # belong in written memory, not in any transcript. Short-lived exact values
    # such as today's repair status are better looked up again when needed.
    handoff = {
        "goal": "Close the case for order LC-48213 and repair ticket RT-3391.",
        "ids": {"order": "LC-48213", "repair_ticket": "RT-3391", "carrier_claim": "NLF-CLM-77105"},
        "decisions": ["Refund of 180.00 EUR approved under the carrier claim; customer keeps the goods."],
        "status": "Repair promised for Thursday; the missing part arrives Wednesday.",
        "open_items": ["Customer asked to keep the loaner (due Tuesday) until the repair is finished."],
        "lessons": ["get_repair_status returned an error for the order id; use ticket id RT-3391."],
    }
    note_file = ROOT / ".lab_output" / "03_02_handoff.json"
    note_file.parent.mkdir(exist_ok=True)
    note_file.write_text(json.dumps(handoff, indent=2), encoding="utf-8")
    show.value("handoff note written", note_file.relative_to(ROOT).as_posix())

    # The new session: same system prompt, same tools, and ONE message. Current
    # Claude models are good at picking up state from files, and the advice in
    # the prompting documentation is to be prescriptive about how a fresh
    # session starts: say what to read first, and when a tool is still needed.
    note_text = note_file.read_text(encoding="utf-8")
    fresh = [{"role": "user", "content":
              "Start from this handoff note. It is the only record of the earlier session. Answer "
              "from the note when it holds the fact; call a tool only for facts it does not hold.\n"
              f"<handoff_note>\n{note_text}\n</handoff_note>\n\n"
              "Customer: Hello again. Which refund did you approve, and what is my claim number?"}]
    reply = chat(fresh, system=system, tools=tools, max_tokens=200, extra=LOCAL,
                 offline="I approved a refund of 180.00 EUR on order LC-48213. "
                         "Your carrier claim number is NLF-CLM-77105.", provider=backend)
    show.reply(reply, label="first turn of the fresh session")
    if "180" not in reply.text:
        show.note("This reply does not state the 180.00 refund. A model may call a tool first or "
                  "word things differently; the note it started from still holds the fact.")
    outcome.append(["4 restart from a note", ledger(fresh, system, tools)["total"], kept(note_text),
                    "all that is not in the note"])

    # ------------------------------------------------------------------ 6 --
    show.step("6. Side by side: every remedy trades tokens for a loss")
    show.table(outcome, ["remedy", "est. tokens", "canaries", "what it gives up"])
    show.say("""
        "est. tokens" is the estimated size of the next request, system prompt and
        tool definitions included. The canary column of the two compact rows comes
        from the summaries in step 3, so on a real model it changes from run to run.
    """)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Choosing a remedy from a diagnosis")
    for number, scenario in enumerate(load("02_scenarios.json")["scenarios"], 1):
        flags = [name for name, is_set in scenario["flags"].items() if is_set]
        remedy, reason = choose_remedy(scenario["flags"])
        print(f"  {number}. {scenario['name']}")
        show_text(scenario["situation"])
        show.note(f"{' + '.join(flags)} -> {remedy}: {reason}")

    # ------------------------------------------------------------------ 8 --
    show.step("8. The same moves in Claude Code")
    # Claude Code is an agent harness, so it has these moves built in as commands
    # you type in a session (lesson 6.1). They only run inside Claude Code;
    # nothing is run here. Square brackets mark an optional argument.
    show.table([
        ["see what fills the window", "/context [all]"],
        ["compact", "/compact [instructions]"],
        ["isolate a side task", "a subagent (files in .claude/agents/)"],
        ["fresh session", "/clear [name]   aliases: /reset, /new"],
        ["go back before a wrong turn", "/rewind   aliases: /checkpoint, /undo"],
        ["durable facts", "CLAUDE.md files, edited with /memory"],
    ], ["move", "in Claude Code"])
    show.say("""
        /compact takes focus instructions: the same idea as SPECIFIC above. Claude Code
        also compacts by itself when the window is nearly full. /clear starts an empty
        conversation; the old one can be reopened with /resume. /rewind goes back to an
        earlier point and can summarise from a message you pick. The CLAUDE.md file at
        the project root is loaded when a session starts and read from disk again after
        a compaction, which is what makes it the place for durable facts (lesson 6.2).
        The command list has no prune command; in your own agent, the API's context
        editing does that job (lesson 3.3).
    """)
    # A subagent definition is a Markdown file: settings between two --- lines,
    # then the subagent's system prompt (lesson 6.6). This one exists to keep log
    # noise out of the main conversation, exactly like delegate() above.
    # Look at `model: haiku`: the side task runs on a cheaper, faster model.
    # That is the right place to mix models. Changing the model of the MAIN
    # conversation part-way through would throw away its prompt cache.
    agent_file = ROOT / "sample_workspace" / ".claude" / "agents" / "log-investigator.md"
    if agent_file.exists():
        settings = agent_file.read_text(encoding="utf-8").split("---")[1].strip()
        print(f"  {agent_file.relative_to(ROOT).as_posix()} (settings only):")
        show_text(settings)
    else:
        show.note("sample_workspace/.claude/agents/log-investigator.md was not found; skipping the example.")

    # ------------------------------------------------------------------ 9 --
    show.step("9. When to act: sweep the triggers against a window limit and a cost cap")
    # Steps 1 to 7 chose WHICH remedy. A running agent also needs WHEN: the
    # request size at which it prunes or compacts. Replay the recorded session
    # (13 requests, one after each user message) under a grid of triggers and
    # count what each costs. Scale is the lab's: the 3,000-token window limit
    # stands in for a real model's window, and the cost cap is ours, set at 1.5
    # times the cost of doing nothing. Prices come from lab/pricing.py; every
    # number below is SIMULATED from estimated tokens, not measured on Claude.
    # The recorded session has no thinking blocks. If yours has them, the caveat
    # of step 3 applies to a prune in your own code: let the server do it.
    # Lesson 3.3 shows the server-side settings that play these roles (a trigger
    # and clear_at_least); lesson 9.6 (step 9) prices the remedies over a longer session.
    model, window_limit, cap_factor = "claude-opus-5-5", 3_000, 1.5
    kinds = {"SPECIFIC": (SPECIFIC, good_summary, good_kept), "BARE": (BARE, bare_summary, bare_kept)}
    grid = [(clear_at, compact_at, "SPECIFIC") for clear_at in (None, 1_200, 2_000, 2_800)
            for compact_at in (None, 1_800, 2_600)] + [(None, 1_800, "BARE"), (None, 2_600, "BARE")]
    results = [(clear_at, compact_at, kind,
                simulate_triggers(history, system, tools, clear_at, compact_at, *kinds[kind], canaries, model))
               for clear_at, compact_at, kind in grid]
    baseline = results[0][3]["cost"]           # the first row: never prune, never compact
    cost_cap = cap_factor * baseline

    def fits(r: dict) -> bool:
        return r["peak"] <= window_limit and r["cost"] <= cost_cap and r["kept"] == len(canaries)

    # "summary" names the instruction only where a compaction really happened.
    show.table([[clear_at or "never", compact_at or "never", kind if r["compactions"] else "-", r["peak"],
                 r["rewrites"], f"{r['kept']} of {len(canaries)}",
                 f"${r['cost']:.4f} ({100 * (r['cost'] - baseline) / baseline:+.0f}%)",
                 "yes" if fits(r) else "no"]
                for clear_at, compact_at, kind, r in results],
               ["prune at", "compact at", "summary", "peak", "rewrites", "canaries", "cost", "fits"])
    show.note(f"Simulated on {model} list prices, 5-minute cache; window limit {window_limit:,} "
              f"est. tokens; cost cap ${cost_cap:.4f} ({cap_factor:g} x doing nothing). The cost counts all "
              "input and the summariser's call, not the agent's own replies.")
    # THE CHOICE RULE, in order: stay inside the window, keep every canary, stay
    # under the cap; among what is left, take the cheapest, then the fewest rewrites.
    chosen = min((row for row in results if fits(row[3])), default=None,
                 key=lambda row: (row[3]["cost"], row[3]["rewrites"]))
    if chosen is None:
        show.note("No policy fits: raise the cap, or start fresh from a handoff note (step 5).")
    else:
        clear_at, compact_at, kind, r = chosen
        show.value("chosen policy", f"prune at {clear_at or 'never'}, compact at {compact_at or 'never'}"
                                    + (f" ({kind} summary)" if r["compactions"] else ""))
        show.value("what it gives up", f"{r['rewrites']} cache rewrite(s), "
                                       f"{100 * (r['cost'] - baseline) / baseline:+.0f}% cost, and "
                                       + ("all the summary left out" if r["compactions"] else "old tool output detail"))
    # WHY DOING NOTHING IS CHEAPEST HERE. With caching on, an untouched history
    # is read back at the cache-read rate. A prune makes the next request write
    # its prompt again at the cache-write rate, and only later requests collect
    # the saving. Break-even, with the numbers of step 2 (and the worst case: the
    # whole pruned request written again):
    #   extra once   = write(pruned request) - read(full request)
    #   saving/turn  = read(full request) - read(pruned request)
    extra = (pricing.cost_usd(model, cache_write_tokens=after["total"])
             - pricing.cost_usd(model, cache_read_tokens=before["total"]))
    saving = pricing.cost_usd(model, cache_read_tokens=before["total"] - after["total"])
    show.value("prune pays back after", f"about {extra / saving:.0f} more requests on the same prefix")
    early = results[1][3]                      # never prune, compact at 1,800, SPECIFIC
    show.value("early compaction", f"${early['cost']:.4f}, of which ${early['summariser']:.4f} is the "
                                   "summariser's call")
    show.say("""
        On a session this short, acting costs more than doing nothing. A prune does
        not earn its cache rewrite back in the few requests that are left. An early
        compaction roughly does, because the new history is so small, but it also pays
        for the summariser's call. The dearest rows prune again and again: each newly
        stale result rewrites the cache once more. Here the window limit, not the bill,
        is the reason to act, so the chosen trigger sits close to the limit and acts once.
    """)
    # Read the canary column with care. After the early BARE compaction the refund
    # and the claim number simply had not happened yet, and the recorded agent then
    # calls get_repair_status with RT-3391 again, so that canary matches once more
    # although the summary lost the lesson behind it.
    show.say("""
        Compare the two BARE rows. An early summary is forgiven, because the facts it
        would have lost arrive, or come up again, after it. A later one has more to lose.
        Offline, the later one drops the refund and the claim number, so the full count
        of the early row is luck, not a better instruction.
    """)
    # Measure in your own system: requests per session after each edit, cache read
    # and write tokens per request, and peak size.
    show.note("A spend cap for each customer, and what happens when it is reached, is lesson 14.3.")

    show.takeaways([
        "Stale tool output on the same task: prune. Near the limit but continuing: compact. "
        "Noisy side task: subagent. Unrelated task or a poisoned context: fresh session.",
        "Every remedy trades tokens for a loss. Say what you are willing to lose before you choose. "
        "Each edit also costs a cache rewrite, so act rarely and in large steps.",
        "Prune content, keep structure: every tool_use keeps its tool_result, or the request is rejected.",
        "The compaction instruction is a prompt. Test it with canary facts before you trust it.",
        "What must outlive the session belongs in a file, not in the transcript.",
        "On recent Claude models, prefer the server-side versions (lesson 3.3): rewriting history "
        "in your own code can cost the model its earlier reasoning.",
    ])

    # TRY THIS
    # --------
    # 1. In step 2 change `keep_last, exclude_tools = 3, ("search_policy",)` to
    #    `1, ()`. How many tokens are left, and which canaries now depend on the
    #    assistant's own words alone?
    # 2. Delete one sentence from SPECIFIC (for example the one that starts with
    #    "TOOL ERRORS:") and run on a real model a few times. Does that canary
    #    disappear?
    # 3. Remove the CONTEXT line from the brief in data/02_subagent.json and run
    #    on a real model (offline, the answer is scripted and will not change).
    #    The subagent no longer knows why the repair is late: watch its answer.
    # 4. Add a scenario to data/02_scenarios.json with two flags set, for example
    #    stale_tool_output and near_limit, and predict the remedy before you run it.
    # 5. In step 9 set `window_limit` to 2_500 and `cap_factor` to 3. Which policy
    #    wins now, what does it give up, and would you trust its canary count?


if __name__ == "__main__":
    run_lesson(main)
