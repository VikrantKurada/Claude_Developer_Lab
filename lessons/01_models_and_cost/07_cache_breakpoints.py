"""
Lesson 1.7: Prompt caching - where the breakpoints go

WHAT YOU WILL LEARN
-------------------
* What the Claude prompt cache matches on: the exact start of the request, in a
  fixed order (tools, then system prompt, then messages).
* Three placements of the cache marker and the traffic each one fits:
  one marker (a shared prefix), several markers (parts that change at different
  rates) and a marker that moves forward (a growing conversation).
* How to predict the three usage meters of every request, and how to turn them
  into a saving and a break-even point.
* Five ordinary coding habits that switch the cache off without any error.
* How to prove that caching works: from the usage meters, never from the code.
* How to choose the 5-minute or 1-hour lifetime from the gaps in your own
  traffic, and why a burst of parallel requests needs one request sent first.

WHY IT MATTERS
--------------
A support assistant sends the same long policy with every question. An agent
re-sends its whole conversation on every turn. That repeated text is most of
the input bill. Prompt caching reprices the repeated part to a small fraction
of the normal input price - but only if the repeated part is byte-for-byte
identical and the marker sits in the right place. A marker in the wrong place
does not fail. The requests keep working and the bill is simply higher, often
higher than with no caching at all. Nothing warns you. The team that can read
the meters finds this in a minute; the team that cannot pays for months.

HOW TO RUN
----------
    python run.py 1.7                    local model writes the answers
    python run.py 1.7 --offline          scripted answers, same numbers every run
    python run.py 1.7 --provider claude  step 6 measures a real cache (a few cents)

Of this lab's three back ends, only the Claude API has this billed cache and
its usage meters. On the other two back ends a small cache
SIMULATOR in this file produces the meters, so you can practise placement for
free. Lesson 1.6 shows how to find caching as a cost lever in usage data, and
lesson 2.4 caches images and documents; this lesson is about placement.

WORDS USED
----------
prefix        The start of a request, from its first byte up to some point.
breakpoint    A `cache_control` marker on one block of the request. It means
              "remember everything from the start up to and including this block".
cache write   Storing a prefix. Billed ABOVE the normal input price.
cache read    A later request starting with a stored prefix. Billed far BELOW it.
lifetime      How long an entry lives without being read (5 minutes or 1 hour).
              Also called TTL, "time to live".
meters        The token counts in `usage` of every reply. Three of them describe
              the input: input_tokens, cache_creation_input_tokens and
              cache_read_input_tokens.
pre-warm      A request with max_tokens 0 that only writes the cache, sent before
              the real traffic arrives.
single, layered, rolling
              This lesson's names for the three placements. The documentation
              describes the same three as a shared system prompt, sections that
              change at different frequencies, and multi-turn conversations.
"""

import copy
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (LabError, chat, claude_model, claude_request, current_provider,  # noqa: E402
                 estimate_tokens, pricing, run_lesson, show)

# --- The lesson's data --------------------------------------------------------
# A real prompt is assembled from parts that change at different speeds. These
# files are the parts: house rules that change a few times a year, tool
# definitions that change with a release, and traffic that changes every request.
DATA = Path(__file__).resolve().parent / "data"
POLICY = (DATA / "07_policy_prefix.txt").read_text(encoding="utf-8").strip()
TOOLS = json.loads((DATA / "07_tools.json").read_text(encoding="utf-8"))
SCENARIOS = json.loads((DATA / "07_scenarios.json").read_text(encoding="utf-8"))
# Limits and minimums of the cache, copied from the documentation with the date
# they were read. They are data, not code, because they change with model releases.
RULES = json.loads((DATA / "07_cache_rules.json").read_text(encoding="utf-8"))
# Made-up gaps between requests on four routes, for step 7 (simulated traffic).
GAPS = json.loads((DATA / "07_traffic_gaps.json").read_text(encoding="utf-8"))

# SOURCES (product facts in this file, read 2026-12-14):
#   https://platform.claude.com/docs/en/build-with-claude/prompt-caching
#     (markers, lifetimes, lookback, invalidation, when to use the 1-hour cache,
#      concurrent requests, pre-warming with max_tokens 0 and its limits)
#   https://platform.claude.com/docs/en/api/rate-limits
#     (cache reads and the input-token limit)
#   https://platform.claude.com/docs/en/build-with-claude/structured-outputs
#     (a changed output_config.format invalidates the prompt cache)

# The model whose prices and minimum the simulator uses. Change it (TRY THIS 3)
# to see how a different read price moves the numbers.
SIM_MODEL = "claude-opus-5-5"

# The two markers that exist. "ephemeral" is the only type. Without "ttl" an
# entry lives 5 minutes; with "ttl": "1h" it lives one hour and costs more to write.
FIVE_MIN = {"type": "ephemeral"}
ONE_HOUR = {"type": "ephemeral", "ttl": "1h"}


# --- Building requests ---------------------------------------------------------

def text_block(text, marker=None):
    """One text content block, with a cache marker when `marker` is given.

    A marker can sit on a system text block, on a tool definition, or on a block
    inside a message (text, image, document, tool_use, tool_result). That is why
    the system prompt is written as a LIST of blocks in this lesson: a plain
    string has nowhere to put a marker."""
    block = {"type": "text", "text": text}
    if marker:
        block["cache_control"] = dict(marker)
    return block


def build(messages, system=None, tools=None, auto=None):
    """The exact keyword arguments for `client.messages.create(...)`. Nothing is sent.

    `auto` sets the TOP-LEVEL `cache_control` field. That is "automatic caching":
    the API itself puts a breakpoint on the last block of the request that can
    carry one (step 4 explains it)."""
    extra = {"claude": {"cache_control": dict(auto)}} if auto else None
    return claude_request(messages, system=system, tools=tools, model=SIM_MODEL, extra=extra)


def ask(question, system_text=POLICY, marker=None, tools=None, auto=None):
    """One independent question from a customer, asked over the house rules."""
    return build([{"role": "user", "content": question}],
                 system=[text_block(system_text, marker)], tools=tools, auto=auto)


# --- The cache simulator ---------------------------------------------------------
# The real cache lives on Anthropic's servers. This is a small model of its
# documented rules, so that every back end can show the meters. It is a
# SIMPLIFICATION: token counts are estimates (about 4 characters per token) and
# only the rules named in the comments are modelled.

def render(request):
    """The request as the cache sees it: ONE ordered list of blocks.

    The order is fixed and is not the order you write the arguments in:
    all tools first, then the system blocks, then the messages. The cache key at
    any block is a hash of everything from the start up to and including that
    block. (A hash is a short fingerprint of a text: the same text always gives
    the same fingerprint, and any change, even one character, gives a different
    one.) So one changed character early in the list changes the key of every
    block after it. The model is part of the key too: caches are per model."""
    blocks = []
    for index, tool in enumerate(request.get("tools") or []):
        body = {key: value for key, value in tool.items() if key != "cache_control"}
        blocks.append({"where": f"tools[{index}]", "text": json.dumps(body),
                       "marker": tool.get("cache_control")})
    system = request.get("system") or []
    if isinstance(system, str):
        system = [{"type": "text", "text": system}]
    for index, block in enumerate(system):
        blocks.append({"where": f"system[{index}]", "text": block["text"],
                       "marker": block.get("cache_control")})
    for m, message in enumerate(request["messages"]):
        content = message["content"]
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        for b, block in enumerate(content):
            # The marker is NOT part of the cached text. Moving a marker never
            # changes the prefix; only the content does.
            body = {key: value for key, value in block.items() if key != "cache_control"}
            blocks.append({"where": f"messages[{m}].content[{b}]",
                           "text": message["role"] + ":" + json.dumps(body),
                           "marker": block.get("cache_control")})

    # Automatic caching: the top-level field becomes a marker on the last block.
    # If that block already carries the same marker, the field changes nothing.
    auto = request.get("cache_control")
    if auto and blocks:
        last = blocks[-1]
        if last["marker"] and last["marker"].get("ttl", "5m") != auto.get("ttl", "5m"):
            raise LabError("The last block has its own marker with a different lifetime "
                           "than the top-level cache_control. The API answers 400.")
        last["marker"] = last["marker"] or auto

    running_hash = hashlib.sha256(request["model"].encode("utf-8"))
    running_total = 0
    for block in blocks:
        running_hash.update(block["text"].encode("utf-8"))
        block["key"] = running_hash.hexdigest()       # identifies the prefix ending here
        block["tokens"] = estimate_tokens(block["text"])
        running_total += block["tokens"]
        block["upto"] = running_total                 # size of the prefix ending here
    return blocks


def simulate(request, cache, now, minimum=None):
    """The input meters the cache would report for `request`.

    cache    a plain dict {prefix key: entry}; it plays the server-side store
    now      simulated clock, in seconds
    minimum  shortest prefix that can be cached (default: the model's own)"""
    if minimum is None:
        minimum = RULES["minimum_prefix_tokens"][request["model"]]
    blocks = render(request)
    marked = [i for i, block in enumerate(blocks) if block["marker"]]
    seconds = [RULES["lifetime_seconds"][blocks[i]["marker"].get("ttl", "5m")] for i in marked]

    # Two documented limits. The simulator stops the lesson with a plain message
    # when a request breaks one, so that you notice. (LabError is the lab's own
    # "stop and explain" error; run_lesson prints it without a stack trace.)
    if len(marked) > RULES["max_breakpoints"]:
        raise LabError(f"This request has {len(marked)} breakpoints. A request may carry at "
                       f"most {RULES['max_breakpoints']}, and automatic caching uses one of them.")
    if seconds != sorted(seconds, reverse=True):
        raise LabError("A 1-hour marker comes after a 5-minute marker. "
                       "Longer lifetimes must come first in the request.")

    # READ. Start at the LAST breakpoint and walk backwards looking for a stored,
    # unexpired prefix. The walk covers at most 20 positions per breakpoint,
    # counting the breakpoint itself; then it resumes from the breakpoint before.
    # (On the real API a run of tool_use blocks, or of tool_result blocks, counts
    # as one position.) Only prefixes that an EARLIER request stored can be found:
    # the walk never discovers "stable-looking" text that nobody marked.
    # Consequence: if one turn adds more than 20 blocks (a long chain of tool
    # calls), the entry of the previous turn is out of reach and the request
    # silently misses. The fix is an extra marker part-way through a long turn.
    hit = -1
    for i in reversed(marked):
        for j in range(i, max(i - RULES["lookback_positions"], -1), -1):
            entry = cache.get(blocks[j]["key"])
            if entry and now < entry["expires"]:
                hit = j
                break
        if hit >= 0:
            break
    read_tokens = blocks[hit]["upto"] if hit >= 0 else 0

    # REFRESH. Using an entry restarts its lifetime, at no extra charge. The clock
    # runs from the START of a request, so a slow answer eats into the next
    # window. Everything before the hit was used too, so the simulator also
    # restarts the entries at this request's earlier markers.
    if hit >= 0:
        for j in [hit] + [i for i in marked if i < hit]:
            entry = cache.get(blocks[j]["key"])
            if entry and now < entry["expires"]:
                entry["expires"] = now + entry["seconds"]

    # WRITE. Every breakpoint beyond the hit stores its prefix - unless that
    # prefix is shorter than the model's minimum, in which case NOTHING happens:
    # no entry, no charge, no error. Only the tokens past the hit are billed as a
    # write, each stretch at the rate of the breakpoint that closes it.
    written = {"5m": 0, "1h": 0}
    covered = read_tokens
    for i, lifetime in zip(marked, seconds):
        if i <= hit or blocks[i]["upto"] < minimum:
            continue
        cache[blocks[i]["key"]] = {"expires": now + lifetime, "seconds": lifetime}
        written[blocks[i]["marker"].get("ttl", "5m")] += blocks[i]["upto"] - covered
        covered = blocks[i]["upto"]

    # The three meters always add up to the whole prompt. `input_tokens` alone is
    # only the uncached rest: the part after the last breakpoint that took effect.
    return {
        "input_tokens": blocks[-1]["upto"] - covered,
        "cache_creation_input_tokens": written["5m"] + written["1h"],
        "cache_read_input_tokens": read_tokens,
        # The real API reports the same split of the writes by lifetime.
        "cache_creation": {"ephemeral_5m_input_tokens": written["5m"],
                           "ephemeral_1h_input_tokens": written["1h"]},
    }


def run(requests, gap_seconds=30, minimum=None):
    """Send requests one after another through a fresh, empty simulated cache."""
    cache = {}
    return [simulate(request, cache, now=index * gap_seconds, minimum=minimum)
            for index, request in enumerate(requests)]


def input_cost(usages):
    """Dollars for the INPUT side of a list of usage dicts, at list price.

    Four rates: normal input (1x), 5-minute write (1.25x), 1-hour write (2x) and
    cache read (a fraction that depends on the model). Output tokens cost the
    same with or without caching, so this lesson leaves them out of comparisons."""
    price = pricing.MODELS[SIM_MODEL]
    dollars = 0.0
    for usage in usages:
        dollars += usage["input_tokens"] * price.input
        dollars += usage["cache_creation"]["ephemeral_5m_input_tokens"] * price.input * pricing.CACHE_WRITE_5M
        dollars += usage["cache_creation"]["ephemeral_1h_input_tokens"] * price.input * pricing.CACHE_WRITE_1H
        dollars += usage["cache_read_input_tokens"] * price.cache_read
    return dollars / 1_000_000


def prompt_tokens(usage):
    """The whole prompt of one request: the three input meters added together."""
    return usage["input_tokens"] + usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"]


def uncached_cost(usages):
    """Dollars for the same prompts with no caching: every token at the normal input price."""
    return sum(prompt_tokens(usage) for usage in usages) * pricing.MODELS[SIM_MODEL].input / 1_000_000


def compare(label, usages):
    """One line: what these requests cost against the same requests uncached."""
    cached = input_cost(usages)
    change = 100 * (cached / uncached_cost(usages) - 1)
    show.value(label, f"${cached:.5f} input cost, {change:+.0f}% against no caching")


def first_difference(first, second):
    """Where two requests stop being identical, as the cache sees them.

    This is the tool for finding a silent invalidator: render two consecutive
    requests and look for the first block that differs. If a marker sits on that
    block or after it, that breakpoint can never be read."""
    a, b = render(first), render(second)
    for position in range(min(len(a), len(b))):
        left, right = a[position]["text"], b[position]["text"]
        if left != right:
            start = 0
            while start < min(len(left), len(right)) and left[start] == right[start]:
                start += 1
            start = max(0, start - 16)
            return {"position": position, "where": a[position]["where"],
                    "first": left[start:start + 44], "second": right[start:start + 44],
                    "breaks_cache": any(block["marker"] for block in b[position:])}
    return None


# --- Printing helpers (no caching ideas in here) ---------------------------------

def layout(request):
    """Print the rendered request: one row per block, with markers."""
    rows = []
    for position, block in enumerate(render(request)):
        marker = block["marker"]
        note = "<-- breakpoint, " + marker.get("ttl", "5m") if marker else ""
        rows.append([position, block["where"], block["tokens"], block["upto"], note])
    show.table(rows, ["position", "block", "tokens", "running total", "cache_control"])


def shorten(value, limit=52):
    """A copy of a request for printing: long strings clipped, tools summarised."""
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + f"... [{len(value):,} characters]"
    if isinstance(value, list):
        return [shorten(item, limit) for item in value]
    if isinstance(value, dict):
        out = {key: shorten(item, limit) for key, item in value.items() if key != "tools"}
        if "tools" in value:
            marked = [tool for tool in value["tools"] if "cache_control" in tool]
            out["tools"] = [f"... {len(value['tools']) - len(marked)} tool definitions without a marker ..."]
            out["tools"] += [{"name": tool["name"], "description": "...", "input_schema": "...",
                              "cache_control": tool["cache_control"]} for tool in marked]
        return out
    return value


def meter_table(labels, usages):
    """Print one row of input meters per request."""
    rows = [[label, prompt_tokens(u), u["input_tokens"], u["cache_creation_input_tokens"],
             u["cache_read_input_tokens"]] for label, u in zip(labels, usages)]
    show.table(rows, ["request", "whole prompt", "input_tokens", "cache_creation", "cache_read"])


# --- The lesson --------------------------------------------------------------------

def main() -> None:
    show.title("Lesson 1.7: Prompt caching - where the breakpoints go")
    provider = current_provider()
    price = pricing.MODELS[SIM_MODEL]
    read_x = price.cache_read / price.input        # cache read price as a fraction of input
    if provider == "claude":
        show.note("Back end: claude. Steps 1-5 and 7 use the cache simulator in this file (free); "
                  "step 6 sends two real requests and prints the meters the API reports.")
    else:
        show.note(f"Back end: {provider}. It has no billed prompt cache and reports no cache "
                  "meters, so the simulator in this file supplies them in every step. Meters "
                  "and costs below are SIMULATED from the documented rules, not measured.")
    show.note(f"Simulated model: {SIM_MODEL}. Input ${price.input:.2f} per million tokens; cache "
              f"read {read_x:g}x of that; cache write 1.25x (5 minutes) or 2x (1 hour). "
              f"Prices: lab/pricing.py, snapshot of {pricing.PRICE_SNAPSHOT}.")

    questions = [item["question"] for item in SCENARIOS["questions"]]

    # ------------------------------------------------------------------ 1 --
    show.step("1. What the cache sees: one prefix, in a fixed order")
    # Caching is an EXACT PREFIX MATCH. The API lines the request up as tools,
    # then system, then messages, and can reuse earlier work only for a stretch
    # that starts at position 0 and is identical, byte for byte, to a stretch a
    # recent request stored. There is no "cache this paragraph in the middle".
    # Hence the one design rule of this lesson: put what never changes first,
    # what changes sometimes next, what changes on every request last.
    layout(ask(questions[0], tools=TOOLS))
    show.say("""
        Read the table top to bottom: that is the order the cache hashes the request
        in. Tools come before the system prompt even though you pass them as separate
        arguments. Token counts are estimates (about 4 characters per token).
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. One shared prefix: no cache, then a single breakpoint")
    # Ten customers each ask one question. Every request = the same house rules
    # + a different question. SINGLE BREAKPOINT: one marker on the LAST block of
    # the shared part. A breakpoint caches everything up to and including its
    # block, so this one marker covers the whole policy (and would cover the
    # tools too if this request had any, because tools render before system).
    # The question comes after the marker: it differs every time, so it must
    # stay outside the cached prefix. The marker goes at the end of the SHARED
    # part, never at the end of the whole prompt (step 5 shows that mistake).
    uncached = run([ask(q) for q in questions])
    single = [ask(q, marker=FIVE_MIN) for q in questions]
    show.data(shorten(single[0]), "Request 1 as sent to Claude (long text clipped)")
    cached = run(single)                           # requests 30 seconds apart
    meter_table(range(1, len(questions) + 1), cached)
    show.say("""
        Request 1 pays to WRITE the policy (cache_creation). Requests 2-10 READ it.
        input_tokens shrinks to the question alone: it is the uncached rest, not
        the size of the prompt.
    """)
    compare("A. no caching", uncached)
    compare("B. single breakpoint", cached)

    # BREAK-EVEN. Count the prefix in units of its normal input price. Sent n
    # times uncached it costs n. Cached, it costs one write plus (n - 1) reads.
    # The write premium is small and each read saves almost a whole unit, so the
    # 5-minute cache is ahead from the second request (one read) and the 1-hour
    # cache from the third (two reads). Below that, caching only adds cost.
    rows = []
    for n in (1, 2, 3, 10):
        rows.append([n, f"{n:.2f}", f"{pricing.CACHE_WRITE_5M + (n - 1) * read_x:.2f}",
                     f"{pricing.CACHE_WRITE_1H + (n - 1) * read_x:.2f}"])
    print()
    show.table(rows, ["times the prefix is sent", "no cache", "5-minute cache", "1-hour cache"])
    show.note("Cost of the prefix in units of its normal input price. A prefix that is "
              "sent once and never again should not be marked at all.")

    # ------------------------------------------------------------------ 3 --
    show.step("3. Layered breakpoints: one marker per rate of change")
    # Now the prompt has parts that change at DIFFERENT speeds:
    #   tools           change with a software release
    #   house rules     change when the workshop edits its policy
    #   customer record changes per customer (reused for that customer's questions)
    #   the question    changes every request
    # One marker cannot serve this. LAYERED: a marker at each boundary, most
    # stable part first. Up to four markers fit in a request. Mixed lifetimes are
    # allowed with one constraint: longer lifetimes come first, so the 1-hour
    # markers go on the stable layers and the 5-minute marker on the record.
    def layered(customer, question_number, policy=POLICY):
        # A deep copy, so the marker lands on this request's own tool list and
        # not on the shared TOOLS that other steps use without markers.
        tools = copy.deepcopy(TOOLS)
        tools[-1]["cache_control"] = dict(ONE_HOUR)          # layer 1: all tools
        content = [text_block(customer["document"], FIVE_MIN),   # layer 3: this customer
                   text_block(customer["questions"][question_number])]
        return build([{"role": "user", "content": content}],
                     system=[text_block(policy, ONE_HOUR)], tools=tools)   # layer 2: tools + rules

    customer_a, customer_b = SCENARIOS["customers"]
    show.data(shorten(layered(customer_a, 0)), "A layered request as sent to Claude (clipped)")
    layout(layered(customer_a, 0))
    # The traffic: two customers taking turns, one minute apart. Before request 5
    # the workshop edits one sentence of the policy.
    # STALENESS, stated carefully: the cache never serves old text. It is keyed on
    # what you send, so an edited policy simply misses and is written again. The
    # risk is in your own code: to keep the reads coming you rebuild the prefix
    # rarely, and the data inside it is then as old as your last rebuild.
    edited = POLICY.replace("storage fee of 2 euros", "storage fee of 3 euros")
    traffic = [("customer A, question 1", layered(customer_a, 0)),
               ("customer B, question 1", layered(customer_b, 0)),
               ("customer A, question 2", layered(customer_a, 1)),
               ("customer B, question 2", layered(customer_b, 1)),
               ("A, question 3, policy edited", layered(customer_a, 2, edited)),
               ("B, question 3, policy edited", layered(customer_b, 2, edited))]
    usages = run([request for _, request in traffic], gap_seconds=60)
    print()
    show.table([[label, u["input_tokens"], u["cache_creation"]["ephemeral_1h_input_tokens"],
                 u["cache_creation"]["ephemeral_5m_input_tokens"], u["cache_read_input_tokens"]]
                for (label, _), u in zip(traffic, usages)],
               ["request", "input_tokens", "written 1h", "written 5m", "cache_read"])
    show.say("""
        Row 2: a new customer still reads tools + rules and writes only their own
        record. Row 5: the policy edit invalidates the rules and everything after
        them, but the tools marker sits before the edit, so the tools are still read.
        That is what the extra marker buys: an edit costs one layer, not the lot.
    """)
    compare("layered, 6 requests", usages)

    # ------------------------------------------------------------------ 4 --
    show.step("4. Rolling breakpoint: a conversation that grows")
    # The API is stateless, so turn 8 of a chat re-sends turns 1 to 7. Caching
    # does not stop the re-sending; it reprices what was already sent. ROLLING:
    # put a marker on the last block of the NEWEST turn. That request stores the
    # conversation so far. On the next turn the marker moves to the new last
    # block; the lookback walk finds the entry left by the previous turn, so
    # everything old is a read and only the new exchange is written.
    # The stored history carries no markers: one is added to the copy being sent.
    conversation = SCENARIOS["conversation"]

    def turn_request(turn, style):
        messages = []
        for exchange in conversation[:turn]:
            messages.append({"role": "user", "content": [text_block(exchange["user"])]})
            messages.append({"role": "assistant", "content": [text_block(exchange["assistant"])]})
        messages.pop()                 # the newest question has no answer yet
        system = [text_block(POLICY, FIVE_MIN if style != "none" else None)]
        if style == "by hand":         # explicit marker on the newest block
            messages[-1]["content"][-1]["cache_control"] = dict(FIVE_MIN)
        # AUTOMATIC CACHING does the same placement for you: one top-level field,
        # and the API marks the last block and moves the marker as the chat grows.
        # It takes one of the four slots and defaults to the 5-minute lifetime.
        # It places exactly ONE marker, on the last block that can carry one
        # (the simulator assumes the last block always can): right for a growing
        # conversation, wrong for one-shot requests (step 5, bug 2).
        return build(messages, system=system, auto=FIVE_MIN if style == "automatic" else None)

    turns = range(1, len(conversation) + 1)
    by_hand = run([turn_request(t, "by hand") for t in turns])
    automatic = run([turn_request(t, "automatic") for t in turns])
    show.data(shorten(turn_request(2, "automatic")), "Turn 2 with automatic caching (clipped)")
    meter_table([f"turn {t}" for t in turns], by_hand)
    show.say("""
        This is the HEALTHY-LOOP SIGNATURE: cache_read grows every turn and covers the
        whole earlier conversation; cache_creation stays small (the last answer plus
        the new question); input_tokens is only what follows the last marker (here
        nothing). If cache_creation were near the whole prompt on every turn, something
        before the marker would be changing.
    """)
    show.value("automatic gives the same meters as by hand", automatic == by_hand)
    compare("no caching", run([turn_request(t, "none") for t in turns]))
    compare("marker on system only", run([turn_request(t, "system only") for t in turns]))
    compare("system + rolling marker", by_hand)
    # The combination used above - an explicit marker on the static system prompt
    # PLUS a rolling (or automatic) marker on the tail - is the robust shape for
    # agent loops: the expensive shared part keeps its own read point whatever
    # happens later in the messages.

    # ------------------------------------------------------------------ 5 --
    show.step("5. Five ways to switch the cache off without an error")
    # Each case is four requests. None of them fails. Compare the meters with
    # the healthy first row. To "fix" a bug, edit its line and run again.
    four = questions[:4]

    def clock(seconds):
        # A pretend wall clock for bug 1: seconds since 09:00 as "09:MM:SS".
        return f"09:{seconds // 60:02d}:{seconds % 60:02d}"

    short_policy = "\n\n".join(POLICY.split("\n\n")[:2])       # about 190 tokens
    cases = [
        ("healthy: marker on a frozen policy",
         [ask(q, marker=FIVE_MIN) for q in four], 30, None),
        # BUG 1. Anything that changes per request (time, request id, user name)
        # in FRONT of a marker makes every prefix unique. Milder forms of the
        # same bug: a user or session id in the system prompt (one cache per
        # user, nothing shared) and optional sections ("if premium: add ...",
        # one cache per combination). Move such text behind the last marker.
        ("1 current time in the system prompt",
         [ask(q, system_text=f"Current time: {clock(30 * i)}\n\n{POLICY}", marker=FIVE_MIN)
          for i, q in enumerate(four)], 30, None),
        # BUG 2. The marker lands AFTER the part that differs. Here automatic
        # caching does it: on one-shot requests the last block is the question.
        ("2 marker after the varying question",
         [ask(q, auto=FIVE_MIN) for q in four], 30, None),
        # BUG 3. A prefix below the model's minimum is silently not cached. The
        # minimum is set per model and does not simply shrink or grow from one
        # generation to the next: 512 tokens on the newest models, 4,096 on some
        # older ones (see data/07_cache_rules.json). Switching models can turn
        # caching on or off with no change to your code.
        ("3a short prefix, minimum 512",
         [ask(q, system_text=short_policy, marker=FIVE_MIN) for q in four], 30, None),
        ("3b full policy, model with minimum 4,096",
         [ask(q, marker=FIVE_MIN) for q in four], 30, 4096),
        # BUG 4. Tools built from an unordered collection come out in a different
        # order. Tools sit at position 0, so nothing behind them can be read.
        # The same happens with json.dumps() of a dict whose keys are not always
        # inserted in the same order (Python keeps insertion order; pass
        # sort_keys=True to be safe), and with a tool list that is built
        # differently for each user.
        ("4 tool list in a changing order",
         [ask(q, marker=FIVE_MIN, tools=TOOLS[i:] + TOOLS[:i]) for i, q in enumerate(four)], 30, None),
        # BUG 5. Requests further apart than the lifetime. A read restarts the
        # clock, so gaps under 5 minutes keep a 5-minute entry alive for ever.
        # Gaps of 5 to 60 minutes are the one case where the 1-hour write pays.
        ("5a six minutes apart, 5-minute lifetime",
         [ask(q, marker=FIVE_MIN) for q in four], 360, None),
        ("5b six minutes apart, 1-hour lifetime",
         [ask(q, marker=ONE_HOUR) for q in four], 360, None),
    ]
    rows = []
    for label, requests, gap, minimum in cases:
        usages = run(requests, gap_seconds=gap, minimum=minimum)
        rows.append([label, sum(u["cache_creation_input_tokens"] for u in usages),
                     sum(u["cache_read_input_tokens"] for u in usages),
                     f"{100 * (input_cost(usages) / uncached_cost(usages) - 1):+.0f}%"])
    show.table(rows, ["case (4 requests each)", "tokens written", "tokens read", "input cost vs no cache"])
    show.say("""
        Written but never read (1, 2, 4, 5a) is the expensive failure: you pay the
        write premium on every request. Neither written nor read (3a, 3b) costs
        nothing extra, and saves nothing.
    """)
    # FINDING THE CAUSE. The meters say THAT the prefix broke, not WHERE. Log the
    # full request body of two consecutive requests and compare them, ignoring
    # the markers themselves (a marker that moved is not a change of content).
    # Shown here for the healthy case and for bugs 1, 2 and 4. A diff cannot
    # find bugs 3 and 5: there the prefixes ARE identical, and the cause is the
    # length of the prefix or the time between requests.
    # The numbers below are positions in the `cases` list: 0 = healthy,
    # 1 = bug 1, 2 = bug 2, 5 = bug 4.
    for number in (0, 1, 2, 5):
        label, requests = cases[number][0], cases[number][1]
        diff = first_difference(requests[0], requests[1])
        if diff is None:
            show.note(f"{label} -> the two requests are identical")
            continue
        verdict = ("a marker covers this block: cache miss" if diff["breaks_cache"]
                   else "after the last marker: harmless")
        show.note(f"{label} -> first difference at position {diff['position']} "
                  f"({diff['where']}), {verdict}")
        print(f"      request 1: {diff['first']!r}")
        print(f"      request 2: {diff['second']!r}")
    show.note("In production, a deploy that brings in a bug like 1 shows up as a sudden drop in "
              "the share of prompt tokens read from the cache: lesson 11.3 finds the hour and "
              "the cause. Lesson 9.6 prices edits made in the middle of a conversation.")
    # MORE INVALIDATORS, by how much they destroy (the simulator models the first
    # three through the hash; the others are not modelled):
    #   * tools changed, added, removed or reordered; a different model
    #       -> everything is lost
    #   * system prompt text changed -> tools survive (if marked), the rest is lost
    #   * a message changed          -> only the messages cache, from that message on
    #   * tool_choice changed        -> only the messages cache; tools and system stay
    #   * thinking or effort setting changed -> always the messages, and on some
    #       models the tools and system cache too. Pin both per kind of request.
    #   * output_config.format changed -> the documentation says this invalidates
    #       any prompt cache of that conversation. The API describes the format in
    #       a system prompt of its own, so expect the same when you add or drop
    #       the format. Keep one schema per kind of request (lesson 3.6).
    #   * many identical requests fired at once: an entry can be read only after
    #       the first response has started, so they all pay full price. Send one,
    #       wait for its first token, then send the rest.
    # Newer models have cache-friendly ways to make some of these changes in the
    # middle of a conversation (for example an instruction sent as a system
    # message inside `messages` instead of an edit to `system`). Which models
    # accept them changes with releases: check the prompt caching documentation.
    # Lesson 9.6 prices each of these mid-conversation changes over a long
    # session; lesson 14.2 counts what a model switch costs in lost cache;
    # lesson 11.3 finds a break like bug 1 in a day of production meters.
    # On the Claude API caches are also separate per workspace: the same prompt
    # sent from two workspaces is written twice and each reads only its own
    # entry. (Some cloud platforms isolate by organization instead; see the
    # prompt caching documentation for yours.)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Proof: the cache probe")
    # Reading the code does not prove caching works. The meters do. THE PROBE:
    # send one representative request twice, byte-identical, and check that the
    # second one reports cache_read_input_tokens > 0. Keep it as a test and run
    # it after every change to prompt-building code: the usual failure is not a
    # bad first version but a later edit that quietly adds a moving part.
    question = SCENARIOS["questions"][0]
    messages = [{"role": "user", "content": question["question"]}]
    system = [text_block(POLICY, FIVE_MIN)]

    go = True
    if provider == "claude":
        model = claude_model()
        minimum = RULES["minimum_prefix_tokens"].get(model)
        show.value("prefix (estimate)", f"{estimate_tokens(POLICY):,} tokens; minimum for {model}: "
                                        f"{minimum if minimum else 'not in this lesson table'}")
        # Worst case: the cache fails and BOTH requests pay to write the prefix,
        # plus two answers of at most 200 tokens (max_tokens caps the output,
        # thinking included). The token count is this lab's rough estimate.
        estimate = None
        if model in pricing.MODELS:
            estimate = pricing.cost_usd(model, cache_write_tokens=2 * estimate_tokens(POLICY),
                                        output_tokens=2 * 200)
            show.value("worst-case cost", f"about ${estimate:.3f} at list price")
        if minimum and estimate_tokens(POLICY) < minimum:
            show.note("This prefix is below that minimum: expect NOT CACHED below.")
        if estimate is None or estimate > 0.05:
            go = show.confirm("The cost of this probe is unknown or above 5 cents. Send it?")
            if not go:
                show.note("Probe not sent.")
    else:
        show.note("No real cache on this back end: the model writes the answer, the "
                  "simulator supplies the meters. Run with --provider claude to measure.")

    if go:
        simulated_cache = {}
        rows, usages = [], []
        for attempt in (1, 2):
            # Both calls are IDENTICAL on purpose. On Claude the system block
            # carries the marker; a local model ignores it and just answers.
            # The answer itself does not matter to the probe, so a reply cut
            # short by max_tokens is fine here.
            reply = chat(messages, system=system, max_tokens=200, offline=question["answer"])
            if attempt == 1:
                show.reply(reply, label="answer")
            if provider == "claude":
                usage, source = reply.usage, "API"
            else:
                usage = simulate(build(messages, system=system), simulated_cache, now=30 * attempt)
                usage["output_tokens"] = reply.usage.get("output_tokens", 0)
                source = "simulated"
            usages.append(usage)
            rows.append([attempt, usage.get("input_tokens", 0), usage.get("cache_creation_input_tokens") or 0,
                         usage.get("cache_read_input_tokens") or 0, usage.get("output_tokens", 0),
                         f"{reply.seconds:.1f}", source])
        show.table(rows, ["request", "input_tokens", "cache_creation", "cache_read",
                          "output_tokens", "seconds", "meters from"])
        if provider != "claude":
            show.note("The reply line above shows this back end's own count for the whole "
                      "prompt. The table splits the same prompt the way Claude's meters would "
                      "(sizes estimated at about 4 characters per token).")

        first_read = usages[0].get("cache_read_input_tokens") or 0
        second_read = usages[1].get("cache_read_input_tokens") or 0
        written = sum(u.get("cache_creation_input_tokens") or 0 for u in usages)
        if second_read > 0:
            show.note(f"PASS: the second request read {second_read:,} tokens from the cache.")
            if first_read > 0:
                show.note("The first request read too: the entry was still alive from an "
                          "earlier run inside its lifetime.")
        elif written == 0:
            show.note("NOT CACHED: nothing written, nothing read, no error. The usual cause "
                      "is a prefix below the model's minimum.")
        else:
            show.note("FAIL: written but not read back. Something in the prefix differs "
                      "between two requests that should be identical. Diff them (step 5).")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Choosing the lifetime from the gaps in your traffic")
    # Bug 5 showed that the lifetime must fit the time BETWEEN requests. Do not
    # guess it: take the gaps from your request log and replay them. The rule in
    # the documentation: a prefix sent more often than every 5 minutes stays on
    # the 5-minute cache, because every read restarts the clock at no charge.
    # The 1-hour write (2x) pays when the prefix keeps coming back after 5 to 60
    # minutes: at least two reads per write, as step 2 showed. Beyond an hour you
    # cannot count on either entry. Real routes mix these gaps, so replay the log
    # with each choice and compare the bills.
    # (The two lifetimes behave the same for latency. Tokens read from the cache
    # do not count toward the API's default input-token rate limit, so keeping
    # an entry alive also leaves room under that limit - lesson 10.2.)
    def replay(marker, gaps):
        # One request per arrival, each at its real time on the simulated clock.
        cache, now, usages = {}, 0, []
        for number, gap in enumerate([0] + gaps):
            now += gap
            request = ask(questions[number % len(questions)], marker=marker)
            usages.append(simulate(request, cache, now))
        return usages

    def writes(usages):
        return sum(usage["cache_creation_input_tokens"] > 0 for usage in usages)

    rows = []
    for route in GAPS["routes"]:
        gaps = route["gaps_seconds"]
        with_5m, with_1h = replay(FIVE_MIN, gaps), replay(ONE_HOUR, gaps)
        bills = {"no marker": input_cost(replay(None, gaps)),
                 "5 minutes": input_cost(with_5m), "1 hour": input_cost(with_1h)}
        short = sum(gap < 300 for gap in gaps)
        middle = sum(300 <= gap < 3600 for gap in gaps)
        rows.append([route["name"], f"{short} / {middle} / {len(gaps) - short - middle}",
                     f"{writes(with_5m)} / {writes(with_1h)}"]
                    + [f"${bill:.5f}" for bill in bills.values()] + [min(bills, key=bills.get)])
    show.table(rows, ["route (simulated)", "gaps <5m/5-60m/>60m", "writes 5m/1h",
                      "no marker", "5-minute", "1-hour", "cheapest"])
    show.say("""
        Short gaps: the 5-minute entry never expires, and its write is cheaper. Gaps of
        5 to 60 minutes: only the 1-hour entry is still there. A mixed route is decided
        by how often each lifetime has to write again and what that write costs, not by
        the average gap: for the website, fewer 1-hour writes beat more 5-minute ones.
        Gaps over an hour: every marker is a write that nobody reads, so leave it off.
    """)

    # WARM-UP BEFORE A BURST. The documentation adds one more timing rule: an
    # entry becomes readable only after the first response has started. Requests
    # sent at the same moment cannot read each other's entry. The simulator
    # models this by giving every request of the burst the cache as it was before
    # the burst (here: empty), so each one pays the write. The fix is to send one
    # request first and wait for its response to start, or to send a PRE-WARM: an
    # ordinary request with max_tokens 0. It writes the cache at its markers and
    # returns no content (stop_reason "max_tokens"), and no output is billed.
    # Two conditions, or the real traffic never reads the entry:
    #   * the marker sits on the last SHARED block, not on the placeholder
    #     message - so an explicit marker, never automatic caching;
    #   * the thinking and effort settings are the same as in the real requests,
    #     because they are part of the prompt the cache sees (step 5).
    # A max_tokens 0 request is refused with stream: true, thinking type
    # "enabled" (a fixed thinking budget), structured outputs, a tool_choice that
    # forces a tool ("any" or "tool"), and inside a message batch.
    burst = [ask(q, marker=FIVE_MIN) for q in questions[:GAPS["burst"]["size"]]]
    cold = [simulate(request, {}, now=0) for request in burst]
    prewarm = build([{"role": "user", "content": "warmup"}], system=[text_block(POLICY, FIVE_MIN)])
    show.data(shorten(dict(prewarm, max_tokens=0)), "The pre-warm request (not sent)")
    warm_cache = {}
    warm = [simulate(prewarm, warm_cache, now=0)]
    warm += [simulate(request, warm_cache, now=5) for request in burst]
    show.table([[label, len(usages), sum(u["cache_creation_input_tokens"] for u in usages),
                 sum(u["cache_read_input_tokens"] for u in usages), f"${input_cost(usages):.5f}"]
                for label, usages in ((f"burst of {len(burst)}, all at once", cold),
                                      ("pre-warm, then the burst", warm))],
               ["case (simulated)", "requests", "tokens written", "tokens read", "input cost"])
    show.say("""
        All at once, every request writes the same house rules. After the pre-warm they
        are written once and the whole burst reads them. The pre-warm must carry the
        same model, system text, thinking and effort settings as the real requests.
    """)
    show.note("Lesson 14.4 adds the time side: time to first token with a cold and a warm "
              "prefix. The documentation says only that pre-warming can lower it.")

    show.takeaways([
        "The cache matches an exact prefix in the order tools, system, messages. Order the "
        "prompt by how often each part changes, then put markers on the boundaries.",
        "Single marker for one shared prefix; layered markers (at most four, longer lifetime "
        "first) for parts that change at different rates; a rolling or automatic marker for "
        "a growing conversation.",
        "The marker goes at the end of the SHARED part. A marker after per-request content "
        "writes on every request and is never read: dearer than no caching.",
        "A write costs 1.25x (5 minutes) or 2x (1 hour) and a read a small fraction, so one "
        "or two reads repay it - if the prefix is identical and returns within its lifetime.",
        "Time stamps, ids, JSON keys in a changing order, a changing tool list and a prefix below the model's "
        "minimum all fail silently. Only the usage meters show it: probe after every change.",
        "Pick the lifetime from the gaps in your log: 5 minutes when the prefix returns within "
        "5 minutes, 1 hour when it keeps returning after 5 to 60, no marker beyond. Before a burst, "
        "send one request first.",
    ])

    # TRY THIS
    # --------
    # 1. In step 2, move the marker to the question: replace ask(q, marker=FIVE_MIN)
    #    with ask(q, auto=FIVE_MIN). Predict the table before you run it.
    # 2. In step 4, change run(...) for `by_hand` to use gap_seconds=400 (a user who
    #    answers after almost seven minutes). Then give both markers ONE_HOUR
    #    (the two FIVE_MIN in turn_request) and compare.
    # 3. Set SIM_MODEL = "claude-haiku-5-5" or "claude-fable-5-2" at the top. The
    #    read fraction changes; see how the saving in steps 2 to 4 moves.
    # 4. In step 3, add a fourth marker of your own, then a fifth, and read what
    #    the simulator says. Then change the tools marker to FIVE_MIN while the
    #    policy keeps ONE_HOUR, and read the message about the order of lifetimes.


if __name__ == "__main__":
    run_lesson(main)
