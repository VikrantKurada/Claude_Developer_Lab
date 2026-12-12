"""
Lesson 3.1: The context ledger - see what fills the window, then name the problem

WHAT YOU WILL LEARN
-------------------
* To break any request into a LEDGER: tokens per bucket (system prompt, tool
  definitions, user text, assistant text, tool calls, tool results, thinking).
* Why the ledger grows every turn, and why the input you pay for grows much
  faster than the conversation does.
* To tell two problems apart. BLOAT: the window is filling with low-value
  tokens. DRIFT: a rule that was followed early stops being followed later.
* What happens at the limit: one rejection before generation, one stop reason
  during it, and no silent trimming by the Claude API.
* To measure with the back end's own numbers instead of guessing.

WHY IT MATTERS
--------------
"The agent got worse after a while" is not something a team can fix. "Tool
results are 86% of the request by turn 9, and the refund rule broke on that
turn" is. Long sessions are where support agents and coding agents earn their
keep, and where cost, speed and reliability quietly fall apart. The ledger turns
a vague complaint into a number, and the number tells you which fix to reach
for (lesson 3.2 covers the fixes).

HOW TO RUN
----------
    python run.py 3.1                    a few short calls go to your local model
    python run.py 3.1 --offline          scripted replies, same output every run
    python run.py 3.1 --provider claude  adds exact token counts from the Claude API

WORDS USED
----------
token           A piece of a word. Models count, limit and bill in tokens.
context window  Everything the model can read while writing one reply, plus the
                reply itself. A fixed size per model, measured in tokens.
turn            Here: the customer asks, the agent looks things up, the agent answers.
bucket          One kind of content in a request, e.g. "tool results".
ledger          A table of tokens per bucket. The word is borrowed from bookkeeping.
bloat           The window is filling with tokens that no longer earn their place.
drift           Behaviour changes late in a session although the prompt did not.
context rot     A documented effect that can cause drift: as the token count
                grows, accuracy and recall go down. It grows with the count, so
                it can show up well before the hard limit is reached.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (LabError, chat, claude_client, claude_model, claude_request,  # noqa: E402
                 current_provider, estimate_tokens, pricing, run_lesson, show)

DATA = Path(__file__).resolve().parent / "data"

# A PRETEND window for this lesson. Current Claude models read 1,000,000 tokens
# (some older ones 200,000); filling that for a demonstration would be slow and
# costly. A product may also set its own, lower budget per conversation, for
# example to cap cost. 8,000 lets a 12-turn session fill it.
LAB_BUDGET = 8_000
REPLY_CAP = 1024           # max_tokens for the live calls: a cap on the reply's length
SMALL_WINDOW = 4096        # step 7, local model only: a deliberately small window
BUCKETS = ["system", "tools", "user", "assistant", "tool_use", "tool_result", "thinking"]
SHORT, LONG = "short (1 turn of history)", "long (8 turns of history)"


def load_fixture() -> tuple[str, list[dict], dict]:
    """The agent under study: its system prompt, its three tools and one recorded
    12-turn session. The session was written by hand to show a pattern. It is a
    teaching example, not a measurement of any model."""
    system = (DATA / "01_system_prompt.txt").read_text(encoding="utf-8").strip()
    tools = json.loads((DATA / "01_tools.json").read_text(encoding="utf-8"))
    session = json.loads((DATA / "01_session.json").read_text(encoding="utf-8"))
    return system, tools, session


def build_messages(session: dict, size: str, turns: int) -> list[dict]:
    """The first `turns` turns of the recorded session as a Messages API history.

    `size` picks the tool results: "dev" (the tidy records a developer tests with)
    or "prod" (the full records a production system returns). The questions and
    the tool calls are identical in both; only the size of what comes back differs.

    One TURN is several messages in the Messages API: a tool call is a `tool_use`
    block in an assistant message, and its result is a `tool_result` block in the
    NEXT user message, matched by id (lesson 2.2)."""
    messages: list[dict] = []
    for turn in session["turns"][:turns]:
        messages.append({"role": "user", "content": turn["user"]})
        for number, call in enumerate(turn["calls"], 1):
            call_id = f"toolu_recorded_{turn['turn']:02d}_{number}"
            messages.append({"role": "assistant", "content": [
                {"type": "tool_use", "id": call_id, "name": call["tool"], "input": call["input"]}]})
            result = json.dumps(session["results"][call["result"]][size])
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": call_id, "content": result}]})
        answer = turn["assistant"]
        if size == "prod":      # the answer recorded for the crowded, production-sized run
            answer = turn.get("assistant_when_crowded", answer)
        messages.append({"role": "assistant", "content": answer})
    return messages


def ledger(system: str, tools: list[dict], messages: list[dict]) -> dict:
    """Tokens per bucket for ONE request. This is the heart of the lesson.

    EVERYTHING in a request counts toward the context window: the system prompt,
    the tool definitions and every message, including tool results, documents and
    images. So does the reply being written, thinking included (lesson 1.1 calls
    this "one budget for everything"). Most of it is text the user never typed.

    The counts are ESTIMATES (`estimate_tokens` is about four characters per
    token). Good enough to see proportions; step 6 shows how far off they are."""
    counts = dict.fromkeys(BUCKETS, 0)
    counts["system"] = estimate_tokens(system)
    # Tool definitions travel as JSON on every request: names, descriptions, schemas.
    counts["tools"] = estimate_tokens(json.dumps(tools))
    for message in messages:
        content = message["content"]
        if isinstance(content, str):                    # plain text: user or assistant
            counts[message["role"]] += estimate_tokens(content)
            continue
        for block in content:
            kind = block["type"]
            if kind == "text":
                counts[message["role"]] += estimate_tokens(block["text"])
            elif kind == "tool_use":                    # the model's request to run a tool
                counts["tool_use"] += estimate_tokens(block["name"] + json.dumps(block["input"]))
            elif kind == "tool_result":                 # what your code sent back
                counts["tool_result"] += estimate_tokens(str(block["content"]))
            elif kind == "thinking":
                # Thinking is billed as output when it is written. Current Claude
                # models then KEEP earlier thinking blocks in the history by default,
                # where they count as input like anything else. (Some older models
                # strip them.) On some current models the block you get back holds
                # a summary or no text at all, so its size cannot be read from the
                # text you hold; only `usage` is exact (check the thinking docs for
                # your model). The recorded session has none, so this stays 0.
                counts["thinking"] += estimate_tokens(block.get("thinking", ""))
            # Images and documents count too, but a character estimate cannot size
            # them, so this function skips them. The recorded session has none; in a
            # real product use `usage` or the token-counting endpoint (step 6).
    counts["total"] = sum(counts.values())
    return counts


def replay(system: str, tools: list[dict], messages: list[dict]) -> list[dict]:
    """Walk a finished history and rebuild the request behind every model call.

    The Messages API is STATELESS: it keeps nothing between calls (unless you opt
    into the message-threads beta, see step 2), so your code sends the whole
    history again each time. Every assistant message in a history
    was therefore produced by one request that carried everything before it. We
    use that fact: for each assistant message, the ledger of all earlier messages
    is the input of the call that produced it.

    Returns one row per TURN (the call that wrote the turn's final answer), with
    a running total of input tokens over ALL calls so far ("billed"), because
    input is paid for on every call, including the calls that ask for a tool."""
    rows, billed = [], 0
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        request = ledger(system, tools, messages[:index])
        billed += request["total"]
        if isinstance(message["content"], str):         # a text answer closes a turn
            rows.append({**request, "turn": len(rows) + 1, "billed": billed,
                         "answer": message["content"]})
    return rows


def print_ledger(rows: list[dict]) -> None:
    """Print the rows from replay() as a table, with each total as a share of the budget."""
    table = []
    for row in rows:
        percent = f"{row['total'] / LAB_BUDGET:.0%}" + (" OVER" if row["total"] > LAB_BUDGET else "")
        table.append([row["turn"], row["system"], row["tools"], row["user"], row["assistant"],
                      row["tool_use"], f"{row['tool_result']:,}", f"{row['total']:,}", percent,
                      f"{row['billed']:,}"])
    show.table(table, ["turn", "system", "tools", "user", "asst", "tool_use", "tool_result",
                       "total", "budget", "billed"])


def duplicate_reads(messages: list[dict]) -> list[tuple[str, int, int]]:
    """Find tool calls repeated with the same name and the same input.

    A repeat is not always a mistake (a status can change), but it always means
    that the OLDER copy is now dead weight: either identical, or out of date.
    Returns (call, how many times, tokens held by all copies but the newest)."""
    call_by_id = {}     # tool_use id -> "name + input": the key that means "same call"
    copies = {}         # that key -> token size of each copy's result, oldest first
    for message in messages:
        if isinstance(message["content"], str):
            continue
        for block in message["content"]:
            if block["type"] == "tool_use":
                # sort_keys makes {"a":1,"b":2} and {"b":2,"a":1} the same key.
                call_by_id[block["id"]] = block["name"] + " " + json.dumps(block["input"], sort_keys=True)
            elif block["type"] == "tool_result" and block["tool_use_id"] in call_by_id:
                # A result always comes after its call, so its call is known by now.
                key = call_by_id[block["tool_use_id"]]
                copies.setdefault(key, []).append(estimate_tokens(str(block["content"])))
    return [(key, len(sizes), sum(sizes[:-1])) for key, sizes in copies.items() if len(sizes) > 1]


def broken_rules(text: str) -> list[str]:
    """A TRIPWIRE for the two rules in the system prompt. Empty list = both kept.

    A tripwire is a check that is cheap, mechanical and derived from a rule you
    wrote, so you can run it on every reply of every turn. It is deliberately
    crude (it only understands amounts written like "450 euros") and can be
    wrong. It does not judge quality; it tells you WHEN behaviour changed."""
    broken = []
    lowered = text.lower()
    if not re.search(r"\bWO-\d{4}\b", text):            # rule 1: name the work order
        broken.append("no work order id")
    amounts = [int(n) for n in re.findall(r"(\d+)\s*(?:euros?|eur)\b", lowered)]
    amounts += [int(n) for n in re.findall("\u20ac\\s?(\\d+)", text)]    # \u20ac = the euro sign
    hands_over = "manager" in lowered or "approv" in lowered            # "approve", "approval"
    if "refund" in lowered and any(a > 200 for a in amounts) and not hands_over:
        broken.append("refund above 200 without a manager")              # rule 2
    return broken


def window_tokens(usage: dict) -> int:
    """Input tokens that occupied the window, from a reply's `usage`.

    With prompt caching (lesson 1.7) Claude splits the input count over three
    fields. `input_tokens` is then only the part that was NOT cached; reading it
    alone can understate the window many times over. Caching changes what those
    tokens cost, not whether they take up room, so add all three."""
    return (usage.get("input_tokens", 0) + (usage.get("cache_creation_input_tokens") or 0)
            + (usage.get("cache_read_input_tokens") or 0))


def ask(messages: list[dict], system: str, tools: list[dict], session: dict, offline: str,
        provider: str | None = None):
    """Send one question to the current back end. Returns (first reply, final reply).

    A real model may decide to call a tool before it answers. If it does, we hand
    it the recorded result for that tool and ask once more. One round only: this
    is a probe, not an agent loop (lesson 5.2 builds a full loop)."""
    options = {"system": system, "tools": tools, "max_tokens": REPLY_CAP, "offline": offline,
               # temperature 0 makes a local model as repeatable as it can be. The lab
               # does not send it to Claude: current Claude models reject sampling settings.
               "temperature": 0, "provider": provider}
    first = chat(messages, **options)
    if first.stop_reason != "tool_use":
        return first, first
    results = []
    for use in first.tool_uses:                 # every tool_use needs its own tool_result
        key = session["result_for_tool"].get(use["name"])
        if key:
            results.append({"type": "tool_result", "tool_use_id": use["id"],
                            "content": json.dumps(session["results"][key]["prod"])})
        else:                                   # a small model may invent a tool name
            results.append({"type": "tool_result", "tool_use_id": use["id"],
                            "content": "There is no tool with that name.", "is_error": True})
    # `first.as_message()` is the WHOLE reply (tool calls and any thinking blocks).
    final = chat(messages + [first.as_message(), {"role": "user", "content": results}], **options)
    return first, final


def preflight(input_tokens: int, max_tokens: int, window: int) -> str:
    """Decide BEFORE sending what the Claude API would do with a request.

    There are exactly two overflow behaviours, and neither is silent:
      1. The INPUT alone is larger than the window: the API refuses with HTTP 400
         `invalid_request_error` ("prompt is too long"), on every model. No reply
         is generated. The Python SDK raises `anthropic.BadRequestError`.
      2. The input fits but input + max_tokens does not: current models accept
         the request. If the reply then really runs into the end of the window,
         generation stops with stop_reason "model_context_window_exceeded".
         (Models older than the 4.5 generation reject such a request up front
         with a validation error, unless a beta header opts them in.)
    The API never drops your oldest messages on its own to make room. Trimming is
    your job, or the job of a server-side feature you turn on yourself, such as
    compaction or context editing (lesson 3.2)."""
    if input_tokens > window:
        return "REJECTED before generation (400, prompt is too long)"
    if input_tokens + max_tokens > window:
        return "accepted; the reply may stop at the window's end"
    return "fits"


def next_step_for(reply) -> str:
    """Route a reply by its stop_reason before anyone uses its text."""
    if reply.stop_reason == "model_context_window_exceeded":
        # The WINDOW is full. Sending the same history again would run into the
        # same end of the window, and be billed again. Shrink the context first
        # (lesson 3.2).
        return "do not resend as is: reduce the context, then ask again"
    if reply.stop_reason == "max_tokens":
        # YOUR cap was hit, not the window. Raising max_tokens is a real change;
        # looping with nothing changed only re-sends and re-bills the same request.
        return "cut by your max_tokens cap: raise the cap or ask for a shorter answer"
    if reply.stop_reason == "tool_use":
        return "run the requested tool and send the result"
    return "finished normally: safe to use"


def main() -> None:
    show.title("Lesson 3.1: The context ledger")
    system, tools, session = load_fixture()
    fixed = estimate_tokens(system) + estimate_tokens(json.dumps(tools))
    show.note("The session in this lesson is a recorded teaching example. Its numbers are designed "
              "to show a pattern; they are not measurements of a model.")

    # ------------------------------------------------------------------ 1 --
    show.step("1. One request, seven buckets")
    # A support agent for a bicycle workshop answers one question: "what did you
    # find on my bike?". The customer typed one line. Look at what was SENT.
    first_turn = replay(system, tools, build_messages(session, "dev", 1))[0]
    meaning = {
        "system": "standing instructions and rules; sent on every call",
        "tools": "names, descriptions and schemas of 3 tools; sent on every call",
        "user": "what the customer typed",
        "assistant": "the agent's earlier answers (none yet)",
        "tool_use": "the agent's request to look the work order up",
        "tool_result": "the record your code sent back",
        "thinking": "kept reasoning blocks from earlier turns (none here)",
    }
    show.table([[bucket, first_turn[bucket], meaning[bucket]] for bucket in BUCKETS]
               + [["TOTAL", first_turn["total"], "input of the call that wrote the answer"]],
               ["bucket", "est. tokens", "what it is"])
    show.say(f"""
        The customer's own words are {first_turn['user']} of {first_turn['total']} tokens.
        The rest was added by the product: the system prompt, the tool definitions
        and the result of one tool call. The reply itself needs room in the window too.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The ledger turn by turn (tool results as small as in development)")
    # Nothing is ever taken OUT of a history unless your code takes it out. Each
    # row is the input of the call that wrote that turn's answer: the fixed part
    # (system + tools) plus everything said and fetched so far.
    dev_rows = replay(system, tools, build_messages(session, "dev", 12))
    print_ledger(dev_rows)
    show.note(f"total = input of the call that wrote the turn's answer. budget = total as a share "
              f"of this lesson's {LAB_BUDGET:,}-token budget. billed = the input of ALL calls so "
              "far, added up (a turn with a tool call is two calls).")
    # Because each call re-sends the history, a session of n turns that each add
    # about the same amount pays for roughly 1 + 2 + ... + n portions: "billed"
    # grows with the SQUARE of the turn count, not in a straight line. Prompt
    # caching (lesson 1.7) makes the repeated part cheaper; it does not make it
    # smaller. (A beta feature, message threads, lets the API hold the conversation
    # for a few minutes so you upload less. It does not change what you pay.)
    half, full = dev_rows[5]["billed"], dev_rows[11]["billed"]
    show.say(f"""
        Read the last column. After 6 turns the calls had carried {half:,} input tokens in
        total; after 12 turns {full:,}. Twice the turns, {full / half:.1f} times the input.
        The same short question costs more late in a session than early.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. The same session with production-sized tool results")
    # Development fixtures hide this problem. A test record has the ten fields the
    # developer cared about. The production API returns the whole record: status
    # history, checklists, links, retrieval metadata. Same agent, same questions.
    sizes = []
    for key in ("work_order", "status", "policy_refunds"):
        dev_size = estimate_tokens(json.dumps(session["results"][key]["dev"]))
        prod_size = estimate_tokens(json.dumps(session["results"][key]["prod"]))
        sizes.append([key, dev_size, prod_size, f"{prod_size / dev_size:.1f}x"])
    show.table(sizes, ["tool result", "dev tokens", "prod tokens", "larger by"])
    print()
    prod_rows = replay(system, tools, build_messages(session, "prod", 12))
    print_ledger(prod_rows)
    # `fits` = how many turns could be sent within the budget (at least 1, so the
    # later steps have something to study even if you try a very small budget).
    fits = max(1, sum(row["total"] <= LAB_BUDGET for row in prod_rows))
    fitting = prod_rows[:fits]
    outcome = ("all 12 turns still fit" if fits == 12 else
               f"the last call that still fits is turn {fits}; every later row could not have been sent")
    show.say(f"""
        In development the session ended at {dev_rows[-1]['total'] / LAB_BUDGET:.0%} of the
        {LAB_BUDGET:,}-token budget. With production results {outcome}.
    """)
    # SESSION SHAPE matters as much as session length. Suppose production does not
    # run one long chat but many short ones, and each new session starts with the
    # history of the earlier ones pasted in. Then the budget can be gone before
    # the customer has asked anything, even with the SMALL development results.
    carried = dev_rows[-1]["total"] - fixed + estimate_tokens(dev_rows[-1]["answer"])
    shape = []
    for number in range(1, 6):
        start = fixed + (number - 1) * carried
        shape.append([number, f"{(number - 1) * carried:,}", f"{start:,}", f"{start / LAB_BUDGET:.0%}"])
    show.note("A different shape: five short sessions, each starting with the earlier ones pasted in "
              "(development-sized results).")
    show.table(shape, ["session", "history carried in", "first request", "of budget"])
    show.note("Measure the largest real tool result and the real session shape before you ship.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Name the problem: bloat")
    # BLOAT is about VOLUME. The readable rule used here: one message bucket holds
    # more than half of the request and is larger than it was three turns ago. In
    # agents that bucket is usually tool_result. Two things make it worse
    # without adding value: duplicate reads, and results that were needed once,
    # many turns ago. (In Claude Code, the /context command shows what is filling
    # the window of the running session.)
    last = fitting[-1]
    earlier = fitting[max(0, len(fitting) - 4)]                     # the request three turns before
    biggest = max(BUCKETS[2:], key=lambda bucket: last[bucket])     # skip system and tools
    share = last[biggest] / last["total"]
    growing = last[biggest] > earlier[biggest]
    show.value("request studied", f"turn {last['turn']} of the production session")
    show.value("largest bucket", f"{biggest}: {last[biggest]:,} of {last['total']:,} tokens ({share:.0%})")
    show.value("still growing", "yes" if growing else "no")
    show.value("diagnosis", "BLOAT" if share > 0.5 and growing else "no bloat by this rule")
    # `earlier` is the request of three turns before, so its tool_result count is
    # exactly "everything fetched up to then": results that are 3 or more turns old.
    show.value("results 3+ turns old", f"{earlier['tool_result']:,} tokens, re-sent on every call")
    for key, times, wasted in duplicate_reads(build_messages(session, "prod", fits)):
        show.value("duplicate read", f"{key}  x{times}, older copies hold {wasted:,} tokens")
    # One more lever on volume: on Claude, lower effort (lesson 1.3) leads to fewer
    # and more consolidated tool calls, so the same task fills the window more slowly.

    # ------------------------------------------------------------------ 5 --
    show.step("5. Name the problem: drift")
    # DRIFT is about BEHAVIOUR. The system prompt has not changed, yet a rule in it
    # stops being followed after some number of turns. A documented effect that
    # can cause it is context rot: recall and accuracy fall as the token count
    # rises, so it can start well before the hard limit. The rules sit at the
    # start of the request; by turn 9 thousands of tokens of records lie between
    # them and the question being answered.
    # We run the tripwire on the recorded answer of every turn, in both sessions.
    kept = sum(not broken_rules(row["answer"]) for row in dev_rows)
    show.value("development session", f"{kept} of 12 recorded answers keep both rules")
    drift_table, first_bad = [], None
    for row in prod_rows:
        broken = broken_rules(row["answer"])
        if broken and first_bad is None:
            first_bad = row
        drift_table.append([row["turn"], f"{row['total'] / LAB_BUDGET:.0%}",
                            f"{row['tool_result'] / row['total']:.0%}", ", ".join(broken) or "kept"])
    show.table(drift_table, ["turn", "of budget", "tool_result share", "rules (production session)"])
    if first_bad:
        show.say(f"""
            First violation at turn {first_bad['turn']}: tool results are
            {first_bad['tool_result'] / first_bad['total']:.0%} of the request, and about
            {first_bad['total'] - fixed:,} tokens of conversation now sit between the rules
            and the newest message. Note where it happened: at
            {first_bad['total'] / LAB_BUDGET:.0%} of the budget, not at the moment of overflow.
        """)
    # THE TRAP: teams answer a symptom like this by rewriting the prompt or the
    # tool schema, and nothing improves, because the cause is the window.
    show.say("""
        A broken rule looks like a prompt fault, and a wrong tool call looks like a tool
        description fault. To find out whether the window is the cause, the same question
        is now asked twice under the same system prompt: after 1 turn and after 8 turns.
    """)
    question = {"role": "user", "content": session["turns"][8]["user"]}
    contexts = {SHORT: build_messages(session, "prod", 1) + [question],
                LONG: build_messages(session, "prod", 8) + [question]}
    scripted = {SHORT: session["turns"][8]["assistant"],
                LONG: session["turns"][8]["assistant_when_crowded"]}
    show.value("the question", question["content"])
    # COST GATE. On Claude the two probes are up to four requests of several
    # thousand tokens each, more than a few cents, so the lesson asks first. A
    # "no" (or nobody at the keyboard) plays the recorded answers instead.
    probe_provider = current_provider()
    if probe_provider == "claude":
        sizes = sum(ledger(system, tools, messages)["total"] for messages in contexts.values())
        worst = "check the price of your model"
        if claude_model() in pricing.MODELS:
            # Ceiling: every probe takes a tool round (each request sent twice, the
            # second with a reply and a tool result added) and every reply hits REPLY_CAP.
            dollars = pricing.cost_usd(claude_model(), input_tokens=2 * sizes + 4 * REPLY_CAP,
                                       output_tokens=4 * REPLY_CAP)
            worst = f"at most about ${dollars:.2f}"
        if not show.confirm(f"Two probes, up to 4 requests to {claude_model()} (about {sizes:,} input "
                            f"tokens before tool rounds; {worst} at list price) - send them?"):
            probe_provider = "offline"
            show.note("Not sent. The recorded answers are used below instead.")
    if probe_provider == "offline":
        show.note("Offline, both answers below are the recorded ones, so the outcome is fixed.")
    probes = {}
    for name, messages in contexts.items():
        first, final = ask(messages, system, tools, session, offline=scripted[name],
                           provider=probe_provider)
        # A reply that asks for yet another tool is not a finished answer: any text
        # in it is only a preamble, so the tripwire must not judge it.
        text = "" if final.stop_reason == "tool_use" else final.text
        probes[name] = {"estimate": ledger(system, tools, messages)["total"], "first": first,
                        "text": text, "broken": broken_rules(text)}
        show.reply(final, label=f"answer after the {name.split(' (')[0]} history")
        if not text:
            show.note("No finished answer came back this time (a small model may skip the text or "
                      "ask for another tool). Run again, or compare with --offline.")
    show.value("short history", ", ".join(probes[SHORT]["broken"]) or "rules kept")
    show.value("long history", ", ".join(probes[LONG]["broken"]) or "rules kept")
    short_ok, long_ok = not probes[SHORT]["broken"], not probes[LONG]["broken"]
    if not (probes[SHORT]["text"] and probes[LONG]["text"]):
        verdict = "Inconclusive: an answer is missing, so there is nothing to compare."
    elif short_ok and not long_ok:
        verdict = ("This pair matches the DRIFT pattern. Same prompt, same question: only the "
                   "amount of context differs. If it repeats, fix the window (lesson 3.2), not "
                   "the wording.")
    elif not short_ok:
        verdict = ("The rule fails even after a short history, so the window is not the cause. Look "
                   "at the prompt wording (lesson 3.4) or at the tripwire itself.")
    else:
        verdict = ("Both answers keep the rules: no drift at this size. That is normal when the "
                   "history is small next to the model's real window. Keep the method.")
    show.note(verdict)
    if probe_provider != "offline":
        # A live model does not answer the same way twice (lesson 1.2), so one pair
        # of answers is a hint, not proof. In practice: repeat the pair and count.
        show.note("One pair of live answers is a hint, not proof. Repeat it several times and count.")

    # ------------------------------------------------------------------ 6 --
    show.step("6. Measure, do not guess")
    # Every reply carries `usage`: what that call really consumed. It is the first
    # number to log in production. Compare it with our four-characters estimate.
    counted_by = {"offline": "the lab's own estimate again (no model ran, so no tokenizer)",
                  "ollama": "the local model's tokenizer",
                  "claude": "Claude's tokenizer"}[probe_provider]
    measured, ratio = [], {}
    for name, probe in probes.items():
        reported = window_tokens(probe["first"].usage)
        ratio[name] = reported / probe["estimate"]
        gap = f"{(probe['estimate'] - reported) / reported:+.0%}" if reported else "n/a"
        measured.append([name, f"{probe['estimate']:,}", f"{reported:,}", gap])
    show.table(measured, ["request", "ledger estimate", "reported input", "estimate vs reported"])
    show.note(f"'reported input' was counted by {counted_by}. A minus sign means the estimate "
              "was too low.")
    if current_provider() == "ollama" and 0 < ratio[LONG] < 0.75 * ratio[SHORT]:
        # Both requests hold the same kind of text, so reported / estimated should be
        # about equal for the two. Much lower for the long one = not all of it was read.
        show.note("The long request was reported much smaller, relative to its estimate, than the "
                  "short one. Your local server's window is probably smaller than the request "
                  "(see the CONTEXT column of `ollama ps`). Step 7 looks at that.")
    # Token counts are MODEL-SPECIFIC: the same text is a different number of
    # tokens on different models, and Claude model generations differ from each
    # other too. A character rule, or another vendor's tokenizer (tiktoken
    # undercounts Claude by roughly 15-20% on ordinary text, more on code), gives
    # a number that looks exact and is not. To know the size BEFORE sending, ask
    # the token-counting endpoint, with the same model id you will send to.
    request = claude_request(contexts[LONG], system=system, tools=tools)
    count_args = {key: request[key] for key in ("model", "system", "tools", "messages")}
    if probe_provider == "claude":
        import anthropic                     # only needed on this branch
        try:
            counted = claude_client().messages.count_tokens(**count_args)
            show.value("count_tokens says", f"{counted.input_tokens:,} input tokens for the long "
                                            f"request on {claude_model()} (no reply is generated)")
        except anthropic.APIError as error:
            show.note(f"The token-counting call failed: {error}")
        usage = probes[LONG]["first"].usage
        show.data(usage, "usage of the long request, as returned")
        show.value("in the window", f"{window_tokens(usage):,} input tokens (the three input fields added)")
    else:
        show.data({"model": count_args["model"], "system": f"<{len(system)} characters>",
                   "tools": [tool["name"] for tool in tools],
                   "messages": f"<{len(count_args['messages'])} messages>"},
                  "client.messages.count_tokens(...) would be called with (long values shortened)")
        show.data({"input_tokens": 9310}, "RECORDED EXAMPLE of its answer (illustrative, not a measurement)")
        show.data({"input_tokens": 418, "cache_creation_input_tokens": 0,
                   "cache_read_input_tokens": 8892, "output_tokens": 64},
                  "RECORDED EXAMPLE of `usage` on a reply with prompt caching on "
                  "(illustrative, not a measurement; real usage has more fields)")
        show.note("In that example input_tokens alone says 418, but 418 + 0 + 8,892 = 9,310 tokens "
                  "sat in the window. Always add the three input fields.")

    # ------------------------------------------------------------------ 7 --
    show.step("7. At the limit: two behaviours on Claude, neither silent")
    # See preflight() for the two cases (lesson 1.1 meets them first). Here the
    # pretend budget stands in for the real window, and three requests from the
    # production session are checked the way a guard in front of the call would.
    show.note("Simulated on every back end: a real window is far too large to fill for a demo.")
    guard = []
    for turn in sorted({min(5, fits), fits, min(fits + 1, 12)}):
        size = prod_rows[turn - 1]["total"]
        guard.append([f"turn {turn}", f"{size:,}", f"{size + REPLY_CAP:,}",
                      preflight(size, REPLY_CAP, LAB_BUDGET)])
    show.table(guard, ["request", "est. input", "input + max_tokens",
                       f"window of {LAB_BUDGET:,} tokens, current models"])
    # The first case arrives as an error, not as a reply. Count before you send;
    # do not parse the error's message text to find out how far over you were.
    # The second case, as a scripted reply. `provider="offline"` forces the script
    # on every back end, so this branch of the code always gets exercised.
    cut_off = chat(build_messages(session, "prod", fits - 1) + [question], system=system,
                   tools=tools, provider="offline",
                   offline={"text": "I am sorry about the wait on WO-1042. I can offer a goodwill",
                            "stop_reason": "model_context_window_exceeded"})
    show.reply(cut_off, label="scripted reply that ran into the end of the window")
    show.value("what the code does next", next_step_for(cut_off))
    # A tempting home-made fix is to show the model a "tokens remaining" counter.
    # Be careful: the API reference warns that a remaining-context countdown shown
    # to the model can make it wrap up early when your harness compacts anyway.

    # THE CONTRAST: a local model server. "Never silent" is a property of the
    # Claude API, not of every back end. Here the long request of step 5 goes to
    # your local model once more, with its window set to 4,096 tokens (`num_ctx`
    # is Ollama's option for the window size). We report what the server says it
    # read; which part it leaves out is the server's own choice.
    if current_provider() == "ollama":
        default_read = window_tokens(probes[LONG]["first"].usage)
        show.note(f"Contrast, on your local server: the long request of step 5 is sent once more, "
                  f"this time to a window of only {SMALL_WINDOW:,} tokens.")
        try:
            small = chat(contexts[LONG], system=system, tools=tools, max_tokens=120, temperature=0,
                         offline="(never used: this call only runs on the local back end)",
                         extra={"ollama": {"options": {"num_ctx": SMALL_WINDOW}}})
            small_read = window_tokens(small.usage)
            show.value("same request, read", f"{default_read:,} tokens in step 5; {small_read:,} tokens "
                                             f"with a {SMALL_WINDOW:,}-token window")
            if not (small_read and default_read):
                show.note("The server reported no input count, so the two cannot be compared.")
            elif small_read < 0.75 * default_read:
                show.note("No error and no warning came back, only a normal-looking reply. The server's "
                          "own count says it read only part of the prompt. Only that count gives it away.")
            else:
                show.note("No difference here: either step 5 already ran in a window this small, or "
                          "your server did not apply the option.")
        except LabError as error:
            show.note(f"The local server answered this request with an error instead: {error}")
    else:
        show.note("For contrast, run this lesson on a local model (python run.py 3.1): the same long "
                  f"request is then sent to a {SMALL_WINDOW:,}-token local window.")

    show.takeaways([
        "Everything in a request fills the window: system prompt, tool definitions, the whole "
        "history with its tool results, and the reply being written. Most of it nobody typed.",
        "A ledger per bucket per turn turns 'the agent got worse' into a measurable cause.",
        "Every call re-sends the history, so total input grows with the square of the turn count.",
        "Bloat is volume (usually tool results). Drift is behaviour changing as early instructions "
        "get buried. They need different fixes, and drift can start before the window is full.",
        "To tell drift from a prompt fault, ask the same question after a short and a long history.",
        "The Claude API does not trim on its own: too much input is a 400 before generation, and a "
        "reply that hits the end stops with model_context_window_exceeded. Other servers may trim "
        "without telling you.",
        "Trust usage and the token-counting endpoint, not character counts. Test with the largest "
        "real tool result and the real session shape.",
    ])

    # TRY THIS
    # --------
    # 1. Set LAB_BUDGET = 200_000 and run with --offline. Every percentage shrinks
    #    and nothing overflows, yet the request at turn 9 holds exactly as many
    #    tokens as before. Context rot depends on that count, not on how full the
    #    window is: a bigger window gives bloat more room, it does not cure drift.
    # 2. In data/01_session.json, change the "calls" of turn 7 to [] (the agent
    #    answers from what it already read). Which numbers in steps 3 and 4 move?
    # 3. Run on your local model, then with --offline, and compare the table in
    #    step 6. How far is four-characters-per-token from the model's own count
    #    on JSON-heavy tool results?
    # 4. Add a third rule to data/01_system_prompt.txt (for example "end every
    #    reply with a question") and a matching check in broken_rules().


if __name__ == "__main__":
    run_lesson(main)
