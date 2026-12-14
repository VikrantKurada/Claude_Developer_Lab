"""
Lesson 9.6: Changing the rules mid-conversation - cache-safe edits and large tool catalogues

WHAT YOU WILL LEARN
-------------------
* Which changes to a running conversation keep the cached prefix and which
  rewrite it: a system prompt edit, a tool list change, a model switch, an
  effort or thinking change, an edited earlier message, an appended message.
* How to price each way of making a change over the rest of a long session,
  for one conversation and for a desk with forty of them open.
* The cache-safe ways to change instructions, tools and effort in the middle
  of a conversation, and the placement rules they come with.
* What 200 tool definitions cost per request, how tool search and deferred
  loading keep them out of the window, and what that does to the cache.
* One decision table for a long-lived agent: clear old tool results, compact,
  write to memory, or start a fresh session.

WHY IT MATTERS
--------------
A support desk does not stop when the rules change. A recall is announced at
14:00 and forty customers are in the middle of a chat. The obvious fix is to
edit the system prompt, add two tools and redeploy. Every request still
works. But the start of every running conversation is now different from
what the cache holds, so each one is processed again from the changed point,
at the cache-write price, and on the newest models the earlier reasoning of
those conversations can be rejected. Nothing warns you. The same change,
written as a message at the END of each conversation, costs a few hundred tokens.

HOW TO RUN
----------
    python run.py 9.6                    steps 6 and 8 use your local model; the rest is a simulator
    python run.py 9.6 --offline          everything scripted, the same output every run
    python run.py 9.6 --provider claude  steps 6 and 8 make three small Claude calls

Only the Claude API has the billed prompt cache. A prefix SIMULATOR in this
file produces the meters on every back end; its sizes and dollar figures come
from made-up conversation sizes and are not measurements. Lesson 1.7 covers
where cache breakpoints go, lesson 3.3 the mechanics of clearing and
compaction, lesson 4.4 a first tool search.

WORDS USED
----------
prefix          the start of a request: tools, then system prompt, then messages.
cached prefix   the part of the prefix an earlier request stored and this one can read.
rewrite         paying the cache-write price again for content that was already cached.
append-only     never change what was sent; put every update in a new message at the end.
system message  here: a message with role "system" INSIDE `messages`, not the top-level field.
tool_addition   a block in such a message that offers a tool (tool_removal withdraws one).
deferred tool   a tool sent with defer_loading: true: declared, but kept out of the prompt.
tool search     a tool whose job is to find deferred tools and load the few that are needed.
prefix check    the API's test that thinking blocks you send back still follow the same content.
handoff note    a short summary a fresh session starts from in place of the old conversation.
"""

import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    chat, claude_model, current_provider, estimate_tokens, pricing, run_lesson, show, tool_call,
)

# SOURCES (product facts in this lesson come from these pages, read in December 2026)
# -------
# https://platform.claude.com/docs/en/build-with-claude/prompt-caching
# https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages
# https://platform.claude.com/docs/en/build-with-claude/effort-per-message
# https://platform.claude.com/docs/en/build-with-claude/cache-diagnostics
# https://platform.claude.com/docs/en/build-with-claude/thinking  (section "Thinking and prompt caching")
# https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
# https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/change-tools-or-instructions
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-use-with-prompt-caching
# https://platform.claude.com/docs/en/agents-and-tools/tool-use/manage-tool-context
# https://platform.claude.com/docs/en/agents-and-tools/mcp-connector
# https://platform.claude.com/docs/en/build-with-claude/context-editing
# https://platform.claude.com/docs/en/build-with-claude/compaction  (and compaction-threshold, compaction-on-demand)
# https://code.claude.com/docs/en/prompt-caching
# https://code.claude.com/docs/en/mcp  (section "Scale with MCP tool search")
# Prices and model ids come from lab/pricing.py, never from this file.

DATA = Path(__file__).resolve().parent / "data"
SESSION = json.loads((DATA / "06_desk_session.json").read_text(encoding="utf-8"))
CATALOGUE = json.loads((DATA / "06_tool_catalogue.json").read_text(encoding="utf-8"))
DESK_RULES = (DATA / "06_desk_rules.txt").read_text(encoding="utf-8").strip()
RECALL_NOTICE = (DATA / "06_recall_notice.txt").read_text(encoding="utf-8").strip()

SIM_MODEL = "claude-opus-5-5"        # the model the desk runs on in the simulator
CHEAPER_MODEL = "claude-sonnet-5-5"  # the tier someone proposes switching to (step 5)
TURNS = SESSION["turns"]             # made-up sizes of one 20-turn desk conversation
LIVE = SESSION["live_conversations"]
CHANGE_TURN = 11                     # the turn at which the recall lands in steps 1 to 4

# The naive change edits the rules in the middle: the recall section goes in
# front of the refund section it overrides.
RULES_V2 = DESK_RULES.replace("## Refunds", "## Recall RC-2291\n" + RECALL_NOTICE + "\n\n## Refunds")


def definition(entry: dict, about: str) -> dict:
    """A compact catalogue entry as a full tool definition, the shape the API takes."""
    return {
        "name": entry["name"],
        "description": f"{entry['does']} Belongs to the workshop's tools for {about}.",
        "input_schema": {
            "type": "object",
            "properties": {arg: {"type": "string", "description": text} for arg, text in entry["args"].items()},
            "required": list(entry["args"])[:1],
        },
    }


ALL_TOOLS = [definition(entry, service["about"]) for service in CATALOGUE["services"] for entry in service["tools"]]
BY_NAME = {tool["name"]: tool for tool in ALL_TOOLS}
CORE = [BY_NAME[name] for name in SESSION["core_tools"]]            # what the desk agent starts with
RECALL_TOOLS = [BY_NAME[name] for name in SESSION["recall_tools"]]  # what the recall needs


def tokens_of(thing) -> int:
    """A rough size in tokens (about four characters each; see lab.estimate_tokens)."""
    return estimate_tokens(thing if isinstance(thing, str) else json.dumps(thing, sort_keys=True))


def money(dollars: float) -> str:
    return f"${dollars:,.4f}" if abs(dollars) < 10 else f"${dollars:,.2f}"


# ---- The prefix simulator ----------------------------------------------------
# The real cache lives on Anthropic's servers. This is a small model of its
# documented rules. A request is rendered in a FIXED order: tools, then the
# system prompt, then the messages. The key of the cache at any block is a
# hash of the model and of everything up to and including that block. (A hash
# is a short fingerprint: one changed character gives a different one.) So a
# change early in the request changes the key of every block behind it.
#
# What the simulator assumes, so that you know what it does NOT show:
#   * three breakpoints per request: the end of the tools, the end of the
#     system prompt, and the last block (the top-level `cache_control` field,
#     "automatic caching", puts that one there and moves it forward each turn).
#     The first two are explicit `cache_control` marks, as step 4 shows. The
#     cache WRITES only at breakpoints: without them no chat could read
#     another chat's tools and system prompt, and nothing would survive a
#     change further back;
#   * every request arrives while the entries are alive and every prefix is
#     over the model's minimum length (lesson 1.7 covers both);
#   * one request per customer turn (tool round trips would add requests that
#     read the same prefix); token counts are estimates, turn sizes made up.

def render(request: dict) -> list[dict]:
    """The request as the cache sees it: ordered blocks, each with the key of its prefix."""
    # Tools sent with defer_loading are NOT part of the prefix: the API keeps
    # them out of the prompt until something refers to them (step 8).
    loaded = [tool for tool in request["tools"] if not tool.get("defer_loading")]
    blocks = [
        {"layer": "tools", "text": json.dumps(loaded, sort_keys=True), "mark": True},
        {"layer": "system", "text": request["system"], "mark": True},
        # Request settings that, by the documented table, cost what comes
        # BEHIND the system prompt (tool_choice; on some models effort and
        # thinking). No tokens of their own: they only change the later keys.
        {"layer": "settings", "text": request.get("settings", ""), "tokens": 0, "mark": False},
    ]
    blocks += [{"layer": "messages", "text": m["id"], "tokens": m["tokens"], "mark": False}
               for m in request["messages"]]
    blocks[-1]["mark"] = True
    # The model is part of every key (caches are per model). "front" stands
    # for a setting whose change costs the tools and system prompt as well.
    running = hashlib.sha256((request["model"] + "|" + request.get("front", "")).encode("utf-8"))
    total = 0
    for block in blocks:
        running.update(block["text"].encode("utf-8"))
        block["key"] = running.hexdigest()
        block.setdefault("tokens", estimate_tokens(block["text"]))
        total += block["tokens"]
        block["upto"] = total
    return blocks


def simulate(request: dict, cache: set) -> dict:
    """The input meters of one request, and what it stores. `cache` plays the server-side store."""
    blocks = render(request)
    # READ: the longest prefix that an earlier request stored at one of ITS
    # breakpoints. Stable text that nobody marked is never found.
    hit = max((i for i, block in enumerate(blocks) if block["key"] in cache), default=-1)
    read = blocks[hit]["upto"] if hit >= 0 else 0
    # WRITE: every breakpoint behind the hit stores its prefix; the tokens
    # between the hit and the last breakpoint are billed at the write price.
    for block in blocks[hit + 1:]:
        if block["mark"]:
            cache.add(block["key"])
    messages_read = sum(1 for block in blocks[:hit + 1] if block["layer"] == "messages")
    kept = ("nothing" if hit < 0 else "tools only" if blocks[hit]["layer"] == "tools"
            else "tools + system" if not messages_read else f"tools + system + {messages_read} messages")
    return {"input_tokens": 0,                     # nothing sits behind the last breakpoint
            "cache_creation_input_tokens": blocks[-1]["upto"] - read,
            "cache_read_input_tokens": read, "kept": kept}


def request_at(turn: int, conv: str, base: dict, change: dict | None = None) -> dict:
    """The request for customer turn `turn` of conversation `conv`.

    `change` describes ONE way of changing it from turn change["start"] on:
        replace   a function of the turn that returns top-level fields to
                  overwrite (system, tools, model, settings, front)
        append    messages added once, after the user message of the start
                  turn, and left there for the rest of the conversation
        alter     an earlier turn whose user message is sent differently
        restart   True: a fresh conversation that starts from a handoff note"""
    request = dict(base)
    active = change is not None and turn >= change["start"]
    if active and "replace" in change:
        request.update(change["replace"](turn))
    first = change["start"] if active and change.get("restart") else 1
    messages = [{"id": f"{conv}/handoff note", "tokens": SESSION["long_session"]["handoff_note_tokens"]}] if first > 1 else []
    for t in range(first, turn + 1):
        altered = " (sent differently)" if active and change.get("alter") == t else ""
        messages.append({"id": f"{conv}/user {t}{altered}", "tokens": TURNS[t - 1]["user"]})
        if active and t == change["start"]:
            messages += [dict(m, id=f"{conv}/{m['id']}") for m in change.get("append", [])]
        if t < turn:
            # Everything the turn added after the user's words: the reply,
            # its tool calls and their results.
            messages.append({"id": f"{conv}/assistant {t}", "tokens": TURNS[t - 1]["history_added"]})
    request["messages"] = messages
    return request


def priced(request: dict, usage: dict, output_tokens: int, turn: int, what: str = "turn") -> dict:
    """One row of a run: the meters, the prompt size and the list-price cost."""
    cost = pricing.cost_usd(request["model"], input_tokens=usage["input_tokens"], output_tokens=output_tokens,
                            cache_write_tokens=usage["cache_creation_input_tokens"],
                            cache_read_tokens=usage["cache_read_input_tokens"])
    prompt = usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"] + usage["input_tokens"]
    return {"turn": turn, "what": what, "read": usage["cache_read_input_tokens"],
            "written": usage["cache_creation_input_tokens"], "prompt": prompt, "output": output_tokens,
            "cost": cost, "kept": usage["kept"], "model": request["model"]}


def fingerprints(request: dict) -> dict:
    """What a production service should LOG per request to explain a cache miss later (step 11)."""
    def short(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return {"model": request["model"], "tools": short(json.dumps(request["tools"], sort_keys=True)),
            "system": short(request["system"]),
            "settings": short(request.get("settings", "") + request.get("front", "")),
            "messages": [short(m["id"]) for m in request["messages"]]}


def run_conversation(conv: str, base: dict, change: dict | None = None, cache: set | None = None,
                     log: list | None = None) -> list[dict]:
    """All turns of one conversation through the simulated cache; one priced row per request."""
    cache = set() if cache is None else cache
    rows = []
    for turn in range(1, len(TURNS) + 1):
        if change and change.get("restart") and turn == change["start"]:
            # The fresh session needs its handoff note first: one extra request
            # that reads the old conversation from the cache and writes the note.
            ask = request_at(turn, conv, base)
            ask["messages"].append({"id": f"{conv}/write a handoff note", "tokens": 60})
            rows.append(priced(ask, simulate(ask, cache), SESSION["long_session"]["handoff_note_tokens"], turn, "handoff"))
        request = request_at(turn, conv, base, change)
        rows.append(priced(request, simulate(request, cache), TURNS[turn - 1]["output"], turn))
        if log is not None:
            log.append(dict(fingerprints(request), conv=conv, turn=turn, read=rows[-1]["read"],
                            written=rows[-1]["written"], prompt=rows[-1]["prompt"]))
    return rows


def run_fleet(base: dict, make_change=None) -> dict:
    """The desk's live conversations, one after another, sharing ONE cache.

    Sharing matters: two conversations with the same tools and system prompt
    have the same prefix up to the end of the system prompt, so the second one
    reads what the first one wrote (on the real API: inside one workspace, and
    once the first response has started). The change lands at a different turn
    in every conversation: customers are not in step."""
    cache, total = set(), {"cost": 0.0, "written": 0, "read": 0, "change_turn_cost": 0.0, "requests": 0}
    for c in range(LIVE):
        start = 3 + (c * 7) % 16                        # turns 3 to 18, spread evenly
        change = make_change(start) if make_change else None
        for row in run_conversation(f"c{c:02d}", base, change, cache):
            total["cost"] += row["cost"]
            total["written"] += row["written"]
            total["read"] += row["read"]
            total["requests"] += 1
            if row["turn"] == start:
                total["change_turn_cost"] += row["cost"]
    return total


def first_difference(old: dict, new: dict) -> str:
    """Where two requests stop being identical, in prefix order. The tool for finding a silent rewrite."""
    for a, b in zip(render(old), render(new)):
        if a["text"] != b["text"]:
            at = next((i for i, (x, y) in enumerate(zip(a["text"], b["text"])) if x != y),
                      min(len(a["text"]), len(b["text"])))
            return (f"{a['layer']} block, character {at}: "
                    f"{a['text'][max(0, at - 24):at + 30]!r} became {b['text'][max(0, at - 24):at + 30]!r}")
    return "none: the old request is a prefix of the new one"


# ---- Step 4: where a mid-conversation system message may sit -----------------

def placement_problem(messages: list[dict]) -> str | None:
    """None when every role-"system" message sits where the documentation allows, else the reason.

    The documented rules, for a system message that carries content (text,
    tool_addition or tool_removal blocks): it cannot be the first message; it
    must directly follow a user turn (one that carries tool results counts) or
    an assistant turn that ends in a server tool result (a paused turn: text
    blocks only there, tool_addition and tool_removal are a 400 error until
    the turn is resumed); and it must end the list or be followed by an
    assistant turn. Neighbouring system messages are judged as one group.
    Anything else is a 400 error. A message with empty content that only sets
    output_config.effort may follow any turn, but it goes after everything
    already sent: slipping one into older history is an edit of that history
    (a rewrite), which a single list cannot show and this function does not test."""
    for i, message in enumerate(messages):
        if message["role"] != "system" or not message.get("content"):
            continue
        first, last = i, i
        while first > 0 and messages[first - 1]["role"] == "system":
            first -= 1
        while last + 1 < len(messages) and messages[last + 1]["role"] == "system":
            last += 1
        if first == 0:
            return "cannot come first: instructions for the whole conversation go in the top-level system field"
        before = messages[first - 1]
        blocks = before["content"] if isinstance(before["content"], list) else []
        server_result = bool(blocks) and blocks[-1].get("type", "").endswith("_tool_result")
        if before["role"] != "user" and not server_result:
            return "must directly follow a user turn: wait until the next user message is in place"
        group = [block for m in messages[first:last + 1] if isinstance(m.get("content"), list) for block in m["content"]]
        if before["role"] == "assistant" and any(b.get("type") in ("tool_addition", "tool_removal") for b in group):
            return "tool changes cannot directly follow a paused turn: resume the turn first"
        if last + 1 < len(messages) and messages[last + 1]["role"] != "assistant":
            return "must end the list or be followed by an assistant turn"
        if message.get("clear_at") == "next_user_message":
            own = message["content"] if isinstance(message["content"], list) else []
            if "output_config" in message or any(block.get("type") != "text" for block in own):
                return "a turn-scoped message carries text only: send tool changes in a separate system message"
    return None


# ---- Step 8: a small keyword search over the catalogue -----------------------

def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def search_tools(query: str, tools: list[dict], limit: int = 5, k1: float = 1.5, b: float = 0.75) -> list[str]:
    """Rank tools for a query with BM25 and return the best `limit` names.

    BM25 in one sentence: a query word counts for more when few tools contain
    it (idf), and a tool scores higher the more often it has the word, with
    diminishing returns (k1) and a correction for long texts (b). Claude's
    tool search looks at the same four things: tool names, descriptions,
    argument names and argument descriptions. Its ranking is its own."""
    texts = [words(tool["name"] + " " + tool["description"] + " " + " ".join(
        f"{arg} {spec.get('description', '')}" for arg, spec in tool["input_schema"]["properties"].items()))
        for tool in tools]
    average = sum(len(text) for text in texts) / len(texts)
    scored = []
    for tool, text in zip(tools, texts):
        score = 0.0
        for term in set(words(query)):
            holders = sum(1 for other in texts if term in other)
            count = text.count(term)
            if count:
                idf = math.log((len(texts) - holders + 0.5) / (holders + 0.5) + 1)
                score += idf * count * (k1 + 1) / (count + k1 * (1 - b + b * len(text) / average))
        scored.append((score, tool["name"]))
    return [name for score, name in sorted(scored, key=lambda pair: (-pair[0], pair[1]))[:limit] if score > 0]


# ---- Step 9: one long session under four remedies ----------------------------

def long_session(remedy: str, base: dict) -> dict:
    """Price one long back-office conversation under one way of keeping it small.

    The simulator uses its own simple trigger (the prompt is over the
    threshold). It models the cache effect of each kind of change, not the
    API's trigger logic; lesson 3.3 has that."""
    spec = SESSION["long_session"]
    cache, view, over = set(), [], False
    result = {"cost": 0.0, "peak": 0, "events": 0, "written": 0}
    for turn in range(1, spec["turns"] + 1):
        view.append({"id": f"user {turn}", "tokens": spec["user_tokens"]})
        size = sum(m["tokens"] for m in view)
        over = over or size > spec["threshold_tokens"]
        results = [m for m in view if m.get("result") and not m["id"].endswith("(cleared)")]
        if ((remedy == "trim" and over) or (remedy == "clear" and size > spec["threshold_tokens"])) \
                and len(results) > spec["keep_recent_results"]:
            # Old tool results become a short placeholder; the newest few stay.
            for m in results[:-spec["keep_recent_results"]]:
                m["tokens"] += spec["cleared_placeholder_tokens"] - m["result"]
                m["id"] += " (cleared)"
            result["events"] += 1
        elif remedy in ("compact", "fresh") and size > spec["threshold_tokens"]:
            # One extra pass writes the summary (or the note): it reads the
            # conversation from the cache and pays for the summary as output.
            words_out = spec["summary_tokens"] if remedy == "compact" else spec["handoff_note_tokens"]
            ask = dict(base, messages=view + [{"id": f"summarise at {turn}", "tokens": 60}])
            asked = priced(ask, simulate(ask, cache), words_out, turn)
            result["cost"] += asked["cost"]
            result["written"] += asked["written"]
            result["peak"] = max(result["peak"], asked["prompt"])   # the window must hold this request too
            view = [{"id": f"{remedy} summary at {turn}", "tokens": words_out}, view[-1]]
            result["events"] += 1
        row = priced(dict(base, messages=view), simulate(dict(base, messages=view), cache), spec["output_tokens"], turn)
        result["cost"] += row["cost"]
        result["peak"] = max(result["peak"], row["prompt"])
        result["written"] += row["written"]
        tool_result = spec["tool_result_tokens"][turn % len(spec["tool_result_tokens"])]
        view.append({"id": f"work {turn}", "result": tool_result,
                     "tokens": spec["reasoning_tokens"][turn % len(spec["reasoning_tokens"])] + tool_result})
    return result


def choose_remedy(case: dict) -> tuple[str, str]:
    """The decision table of step 9 as code: (remedy, what it does to the cached prefix)."""
    if case.get("small"):
        return "nothing", "none: the prefix is cached and the window is far from full"
    if case["must_outlive_session"]:
        return "memory, plus one of the others", "none: a memory write is an ordinary tool call at the end"
    if case["task_changed"]:
        return ("fresh session + handoff note",
                "new conversation; unchanged tools and system are read if marked with a breakpoint")
    if case["bulk_is_tool_results"] and not case["old_details_still_needed"]:
        return "clear old tool results", "rewrites from the first cleared result on, once per clear"
    return "compaction", "rewrites the conversation as a summary; tools and system survive if marked with a breakpoint"


# ---- Step 11: cache diagnostics of your own, from logged fingerprints --------

def diagnose(previous: dict, current: dict) -> str | None:
    """Why `current` cannot read what `previous` cached. None when nothing in front diverged.

    The names are the `cache_miss_reason.type` values of Claude's cache
    diagnostics, in the order the prefix is built, so the EARLIEST divergence
    wins. Fix that one first: later ones can hide behind it."""
    if previous["model"] != current["model"]:
        return "model_changed"
    if previous["tools"] != current["tools"]:
        return "tools_changed"
    if previous["system"] != current["system"]:
        return "system_changed"
    if previous["settings"] != current["settings"]:
        return "unavailable (another request parameter changed)"
    if previous["messages"] != current["messages"][:len(previous["messages"])]:
        return "messages_changed"
    return None


# The lab's Claude models that the documentation lists as accepting a
# role-"system" message inside `messages`. Not every Claude model does.
SYSTEM_MESSAGE_MODELS = ("claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")

FIND_TOOLS = {
    "name": "find_tools",
    "description": ("Search the workshop's full tool catalogue (about 200 tools) by keywords and load the best "
                    "matches. Call this first when none of your loaded tools fits the request."),
    "input_schema": {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string", "description": "Two to five keywords, for instance 'loan bike availability'."}}},
}


# ---- Steps 6 and 8: the two places where a model really answers --------------

def live_check(provider: str) -> None:
    """The same customer question, once without and once with the appended recall notice."""
    history = [
        {"role": "user", "content": "Hi, you fitted new brake levers on my bike two weeks ago. Is Friday's booking still on?"},
        {"role": "assistant", "content": "Yes, booking BK-5530 for Friday at 10:00 is still on. Anything else?"},
        {"role": "user", "content": "The right lever, a Tektor R2, feels spongy. I think it is defective and "
                                    "I want my money back for it."},
    ]
    with_notice = history + [{"role": "system", "content": RECALL_NOTICE}]
    if provider == "claude" and claude_model() not in SYSTEM_MESSAGE_MODELS:
        # Where the role is not accepted, the same text can ride in the user
        # turn. It then has a user's weight, not the operator's.
        with_notice = history[:-1] + [{"role": "user", "content": history[-1]["content"]
                                       + "\n\n[Notice from the workshop] " + RECALL_NOTICE}]
        show.note(f"{claude_model()} is not on the list for system messages; the notice goes into the user turn.")
    scripted = {
        "without the notice": "I am sorry about the lever. A part we fitted that turns out to be defective can be "
                              "refunded, so I will run a refund preview first. Could you give me the invoice number?",
        "with the notice appended": "I am sorry about the lever. Tektor R2 levers are covered by the maker's recall "
                                    "RC-2291, so we replace yours free of charge instead of refunding it. Please do "
                                    "not ride the bike until it is swapped. Which day suits you for the swap?",
    }
    table = []
    for label, messages in (("without the notice", history), ("with the notice appended", with_notice)):
        reply = chat(messages, system=DESK_RULES, max_tokens=300, effort="low", offline=scripted[label])
        show.reply(reply, label=label)
        text = reply.text.lower()      # may be empty: a model can answer with no text at all
        recall = "rc-2291" in text or "recall" in text
        # A crude test: the reply speaks of a refund, and not of the recall or a replacement.
        refund = "refund" in text and not recall and "replace" not in text
        table.append([label, "yes" if recall else "no", "yes" if refund else "no"])
    show.table(table, ["request", "mentions the recall", "moves towards a refund"])
    show.value("earlier messages identical", with_notice[:len(history) - 1] == history[:-1])
    show.note("Two replies and a keyword check are an illustration, not a result, and a local model may "
              "treat a late system message differently from Claude. Build a test set with user turns "
              "that contradict the notice and measure the rate before you rely on it.")


def live_search() -> list[str]:
    """The model asks for a tool it was not given; a search over the 200 definitions answers."""
    recorded = "recall brake lever replacement"
    reply = chat(
        [{"role": "user", "content": "A customer says the Tektor R2 brake lever on their bike is under a safety "
                                     "recall. Check that, and book the free replacement."}],
        system=("You are the service desk assistant of Spoke & Sprocket, a bicycle workshop. Only a few of your "
                "tools are loaded. When none of them fits, call find_tools with keywords before you answer."),
        tools=[FIND_TOOLS] + CORE[:3], max_tokens=300, effort="low", offline=tool_call("find_tools", query=recorded))
    # Parse defensively: a model may answer in words or send another input shape.
    query = next((use["input"]["query"] for use in reply.tool_uses
                  if use.get("name") == "find_tools" and isinstance(use.get("input"), dict)
                  and isinstance(use["input"].get("query"), str) and use["input"]["query"].strip()), None)
    names = search_tools(query, ALL_TOOLS) if query else []
    if not set(SESSION["recall_tools"]) & set(names):
        show.note(f"The model's query ({query!r}) found no recall tool, or it did not call find_tools. "
                  "The lesson goes on with a recorded query.")
        query, names = recorded, search_tools(recorded, ALL_TOOLS)
    show.value("query", repr(query))
    show.value(f"top {len(names)} of {len(ALL_TOOLS)}", ", ".join(names))
    show.value("enters the window", f"{tokens_of([BY_NAME[name] for name in names]):,} tokens of definitions "
                                    f"instead of {tokens_of(ALL_TOOLS):,}")
    # A search tool of your own answers Claude with tool_reference blocks; the
    # API expands each one into the full definition from the `tools` array.
    show.data({"type": "tool_result", "tool_use_id": "<id of the find_tools call>",
               "content": [{"type": "tool_reference", "tool_name": name} for name in names[:2]]},
              "What your own search tool returns to Claude (first two shown)")
    return names


def main() -> None:
    show.title("Lesson 9.6: Changing the rules mid-conversation")
    provider = current_provider()
    price = pricing.MODELS[SIM_MODEL]
    # The desk agent at 09:00: fourteen tools, the desk rules, fixed settings.
    base = {"model": SIM_MODEL, "tools": CORE, "system": DESK_RULES, "settings": "tool_choice=auto effort=medium"}

    show.step("1. The desk before the change: one cached 20-turn conversation")
    # Each turn re-sends the whole conversation. With caching, a turn READS
    # everything the previous turn sent and WRITES only what was added since.
    rows = run_conversation("c00", base)
    show.table([[r["turn"], r["prompt"], r["read"], r["written"], money(r["cost"])]
                for r in rows if r["turn"] in (1, 2, 10, 11, 20)],
               ["turn", "prompt tokens", "read from cache", "written to cache", "cost of the turn"])
    cached = sum(r["cost"] for r in rows)
    uncached = sum(pricing.cost_usd(SIM_MODEL, input_tokens=r["prompt"], output_tokens=r["output"]) for r in rows)
    show.value("prefix", f"{tokens_of(CORE):,} tokens of tools ({len(CORE)} definitions) + "
                         f"{tokens_of(DESK_RULES):,} tokens of system prompt")
    show.value("20 turns", f"{money(cached)} cached, {money(uncached)} without caching "
                           f"({100 * (1 - cached / uncached):.0f}% saved), simulated on {SIM_MODEL}")
    show.note("Simulated: turn sizes are made up, token counts are estimates, prices are the list "
              f"prices in lab/pricing.py ({pricing.PRICE_SNAPSHOT}).")

    show.step("2. 14:00, a recall: the obvious change, and what it does")
    # The maker recalls a brake lever. The team inserts a recall section into
    # the system prompt, adds two recall tools to the tools array, redeploys.
    # Every running conversation sends the new values on its next turn.
    naive = {"start": CHANGE_TURN, "replace": lambda turn: {"system": RULES_V2, "tools": CORE + RECALL_TOOLS}}
    edited = run_conversation("c00", base, naive)
    show.table([[r["turn"], r["prompt"], r["read"], r["written"], money(r["cost"]), r["kept"]]
                for r in edited[CHANGE_TURN - 2:CHANGE_TURN + 1]],
               ["turn", "prompt", "read", "written", "cost", "still read from the cache"])
    normal, hit = rows[CHANGE_TURN - 1], edited[CHANGE_TURN - 1]
    show.value(f"turn {CHANGE_TURN}", f"{hit['cost'] / normal['cost']:.1f}x the cost of the same turn without the edit")
    # WHERE did the prefix break? Compare two consecutive requests in prefix
    # order. Only the EARLIEST difference matters: here the tools block, with
    # the system edit hidden behind it. Fix one and the other still bites.
    show.note("first difference: " + first_difference(request_at(CHANGE_TURN - 1, "c00", base),
                                                       request_at(CHANGE_TURN, "c00", base, naive)))
    reference = run_fleet(base)
    naive_fleet = run_fleet(base, lambda start: dict(naive, start=start))
    show.value(f"all {LIVE} live chats", f"{naive_fleet['written'] - reference['written']:,} more tokens written; the "
               f"change turns cost {money(naive_fleet['change_turn_cost'])} against {money(reference['change_turn_cost'])}")
    show.say("""
        One turn later the new prefix is cached and the meters look healthy again, which
        is why nobody notices. The new tools and system prompt are written once and shared
        by all chats. What every chat pays for again is its OWN history, because that
        history now sits behind a different start.
    """)

    show.step("3. Every kind of change, one table: what is still read")
    # The documented hierarchy is tools -> system -> messages: a change at one
    # level loses that level and everything behind it. The model is in front
    # of all three (caches are per model). Request settings count too: a
    # tool_choice change costs the messages only; a top-level thinking or
    # effort change can cost the messages on any model and, on some models,
    # the tools and system prompt as well. The documentation's advice: treat
    # either as losing everything. Not in the table, same rule: switching web
    # search, citations or fast mode costs the system level and the messages
    # (tools survive); adding or removing images costs the messages.
    # (The tool_choice row goes from auto to none: Opus 5.5 answers a forced
    # tool_choice, "any" or "tool", with a 400 error. See lesson 2.2.)
    notice = {"id": "system: recall notice", "tokens": tokens_of(RECALL_NOTICE)}
    # AN ASSUMPTION: the two definitions are charged in full where the
    # tool_addition blocks sit, as new input. The documentation says that for
    # a definition sent by value; for an addition by reference it gives no figure.
    additions = {"id": "system: tool_addition x2", "tokens": tokens_of(RECALL_TOOLS)}
    reworded = [dict(CORE[0], description=CORE[0]["description"] + " ")] + CORE[1:]
    earlier = max(1, CHANGE_TURN - 7)     # a turn well before the change (turn 4 when the change is at 11)
    changes = [
        ("append a system message", {"append": [notice]}),
        ("append tool_addition blocks", {"append": [additions]}),
        ("edit the system prompt", {"replace": lambda turn: {"system": RULES_V2}}),
        ("add two tools to `tools`", {"replace": lambda turn: {"tools": CORE + RECALL_TOOLS}}),
        ("one space in one tool description", {"replace": lambda turn: {"tools": reworded}}),
        ("same tools, another order", {"replace": lambda turn: {"tools": CORE[::-1]}}),
        ("switch to another model", {"replace": lambda turn: {"model": CHEAPER_MODEL}}),
        ("change tool_choice", {"replace": lambda turn: {"settings": "tool_choice=none effort=medium"}}),
        ("top-level effort, mildest case", {"replace": lambda turn: {"settings": "tool_choice=auto effort=low"}}),
        ("top-level effort/thinking, worst case", {"replace": lambda turn: {"front": "effort=low"}}),
        (f"re-send turn {earlier} differently", {"alter": earlier}),
    ]
    log, table = [], []
    for label, change in changes:
        run = run_conversation(label, base, dict(change, start=CHANGE_TURN), log=log)
        row = run[CHANGE_TURN - 1]
        table.append([label, row["kept"], row["read"], row["written"], f"{row['cost'] / normal['cost']:.1f}x"])
    show.table(table, [f"change made at turn {CHANGE_TURN}", "still read from the cache", "read", "written", "turn cost"])
    show.say("""
        Only the two appended rows read the whole previous prompt. One added space in one
        description costs as much as reordering every tool: the cache compares bytes, not meaning.
        (The model switch looks cheaper only because the other model's prices are lower.)
    """)
    show.note(f"Assumption of this simulation: the tool_addition row charges the two definitions in full "
              f"({additions['tokens']} tokens) at the appended message. The documentation does not give the "
              "charge for an addition by reference: read it from the meters.")
    # A SECOND REASON TO APPEND, beyond money. The newest models bind each
    # thinking block to what came before it (system, tools, earlier messages).
    # Send such a block back after editing what it followed and the "prefix
    # check" fails: a 400 error on some models; on others possibly no error,
    # and the stale reasoning reaches the model and is billed. That check
    # ignores model, effort and tool_choice; the cache does not.
    show.note("On models with preserved thinking, an edit to system, tools or an earlier message can "
              "also make the request fail. Append-only code avoids the bill and the error.")

    show.step("4. The cache-safe shapes: append, and mind where")
    # ONE RULE: leave everything you sent as it was and put the update at the
    # end, where it then stays. On the Claude API the update is a message with
    # role "system" inside `messages`. It carries the operator's authority, so
    # it outranks user text, and a later system message outranks earlier ones.
    # Tools follow the same idea: declare what you know in `tools` up front
    # (with defer_loading: true if it should not be offered yet) and offer or
    # withdraw it later with tool_addition / tool_removal blocks.
    # The body below also carries the three breakpoints the simulator assumes:
    # `cache_control` on the last loaded tool and on the system block (their
    # entries are what other chats, and a chat after a change further back,
    # can read), and the top-level field for the moving end of the messages.
    # A deferred tool cannot carry cache_control, so the mark sits on a loaded one.
    recall_message = {"role": "system", "content": [
        {"type": "text", "text": RECALL_NOTICE[:74] + " ..."},
        {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "recalls_lookup_part"}},
        {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "recalls_book_swap"}},
    ]}
    show.data({"anthropic-beta": "inline-tools-2026-09-15", "body": {
        "model": SIM_MODEL, "max_tokens": 1024, "cache_control": {"type": "ephemeral"},
        "system": [{"type": "text", "text": "<the desk rules, byte for byte as at 09:00>",
                    "cache_control": {"type": "ephemeral"}}],
        "tools": [f"<the {len(CORE)} core definitions, unchanged, with cache_control on the last of them>",
                  "<recalls_lookup_part and recalls_book_swap, declared at 09:00 with defer_loading: true>"],
        "messages": [f"<turns 1 to {CHANGE_TURN - 1}, unchanged>",
                     {"role": "user", "content": f"<turn {CHANGE_TURN}>"}, recall_message],
    }}, "The recall as an appended message (shown, not sent)")
    appended = request_at(CHANGE_TURN, "c00", base, {"start": CHANGE_TURN, "append": [notice, additions]})
    show.value(f"difference to turn {CHANGE_TURN - 1}", first_difference(request_at(CHANGE_TURN - 1, "c00", base), appended))
    # The position is not free. placement_problem() encodes the documented
    # rules; each candidate below is the tail of a conversation.
    user, reply = {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}
    call = {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "workorders_get", "input": {}}]}
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "..."}]}
    text_note = {"role": "system", "content": "Recall RC-2291 is in progress ..."}
    effort_only = {"role": "system", "content": [], "output_config": {"effort": "low"}}
    reminder = {"role": "system", "clear_at": "next_user_message", "content": recall_message["content"]}
    candidates = [
        ("after the newest user message", [user, reply, user, text_note]),
        ("after the tool results, before the next reply", [user, call, result, recall_message]),
        ("between a tool call and its result", [user, call, text_note, result]),
        ("right after the model's reply", [user, reply, text_note, user]),
        ("as the very first message", [text_note, user]),
        ("effort only, empty content, after a reply", [user, reply, effort_only, user]),
        ("one-turn reminder that carries tool blocks", [user, call, result, reminder]),
    ]
    show.table([[label, "accepted" if placement_problem(tail) is None else "400: " + placement_problem(tail)]
                for label, tail in candidates], ["where the system message sits", "verdict by the documented rules"])
    # Three more shapes (step 10 lists their beta headers; the first one uses
    # the inline-tools-2026-09-15 header that the request above already sends):
    #   * a tool nobody knew at 09:00: tool_addition with a full definition,
    #     {"type": "tool_definition", "definition": {...}}, not a reference;
    #   * a different effort from here on: the empty-content message above;
    #   * a reminder for ONE turn: clear_at "next_user_message". Keep sending
    #     it byte for byte; the API stops showing it to the model once a later
    #     user message exists. Never delete or reword it yourself.
    # Two cautions from the documentation. Do not put tool output or other
    # outside text into a system message: it would get operator authority
    # (lesson 8.2). And on Sonnet 5.5 and Haiku 5.5, pass words the USER typed
    # while tools ran as a text block after the last tool_result instead.

    show.step("5. Price each choice over the rest of the shift")
    # Five ways to get the recall into 40 running chats. The change lands at a
    # different turn in each chat (turn 3 to 18); every chat runs to turn 20.
    plans = [
        ("append message + tool_addition", lambda start: {"start": start, "append": [notice, additions]}),
        ("edit system and tools in place", lambda start: dict(naive, start=start)),
        ("fresh session from a handoff note", lambda start: dict(naive, start=start, restart=True)),
        ("append, and switch to the cheaper model", lambda start: {
            "start": start, "append": [notice, additions], "replace": lambda turn: {"model": CHEAPER_MODEL}}),
        ("edit, with a live counter in the system prompt", lambda start: {"start": start, "replace": lambda turn: {
            "system": RULES_V2 + f"\n\nRecall swaps booked so far today: {3 * turn}", "tools": CORE + RECALL_TOOLS}}),
    ]
    table = [["no change (reference)", f"{reference['written']:,}", money(reference["cost"]), "-"]]
    for label, make_change in plans:
        total = run_fleet(base, make_change)
        table.append([label, f"{total['written']:,}", money(total["cost"]), f"{total['cost'] - reference['cost']:+.2f}"])
    show.table(table, [f"plan for the {LIVE} live chats", "tokens written", "shift cost", "vs reference ($)"])
    show.say("""
        Appending costs about what the notice and the two definitions weigh (the assumption
        noted in step 3). The in-place
        edit pays for every chat's history once more. A value that changes on every turn
        in front of the conversation (the counter) rewrites every chat on every turn: put
        such values in the newest user message. The fresh session is cheap in tokens, but
        the customer's earlier words survive only as far as the note holds them.
    """)
    # THE MODEL SWITCH IS A BREAK-EVEN, not a rule. The switch writes the whole
    # conversation again on the new model, then every later turn is cheaper.
    # One chat, switched with N turns left, against staying:
    table, breakeven = [], None
    for left in (1, 2, 3, 4, 5, 6, 8, 12):
        start = len(TURNS) + 1 - left
        stay = sum(r["cost"] for r in run_conversation("x", base, plans[0][1](start)) if r["turn"] >= start)
        move = sum(r["cost"] for r in run_conversation("x", base, plans[3][1](start)) if r["turn"] >= start)
        breakeven = breakeven or (left if move < stay else None)
        table.append([left, money(stay), money(move), "switch" if move < stay else "stay"])
    show.table(table, ["turns left", f"stay on {SIM_MODEL}", f"switch to {CHEAPER_MODEL}", "cheaper"])
    show.note(f"Simulated break-even: {breakeven} turns left. Dollars only: whether the cheaper model answers "
              "well enough is an eval question (lesson 1.4), and lesson 9.4 covers moving a running "
              "task to another model.")

    show.step("6. Live: does an appended instruction hold?")
    live_check(provider)

    show.step("7. Two hundred tools: what the catalogue costs")
    # Over the year the desk agent was connected to every back-office service:
    # 20 services, 10 tools each, all definitions loaded on every request.
    sizes = [tokens_of([BY_NAME[entry["name"]] for entry in service["tools"]]) for service in CATALOGUE["services"]]
    all_tokens = tokens_of(ALL_TOOLS)
    show.value("definitions", f"{len(ALL_TOOLS)} tools, {all_tokens:,} tokens (smallest service {min(sizes):,}, "
               f"largest {max(sizes):,}); the {len(CORE)} core tools are {tokens_of(CORE):,}")
    show.table([
        ["sent uncached", money(all_tokens * price.input / 1e6)],
        ["read from the cache", money(all_tokens * price.cache_read / 1e6)],
        ["written again after a change to any definition", money(all_tokens * price.input * pricing.CACHE_WRITE_5M / 1e6)],
    ], ["the 200 definitions, per request", "list price"])
    big = dict(base, tools=ALL_TOOLS)
    big_fleet = run_fleet(big)
    # The exposure grows with the catalogue: twenty teams own those services,
    # and ANY of them rewording one description rewrites every live chat.
    one_reword = [dict(ALL_TOOLS[0], description=ALL_TOOLS[0]["description"] + " ")] + ALL_TOOLS[1:]
    churn = run_fleet(big, lambda start: {"start": start, "replace": lambda turn: {"tools": one_reword}})
    show.table([
        [f"{len(CORE)} core tools, nothing changes", money(reference["cost"]), "-"],
        ["200 tools loaded, nothing changes", money(big_fleet["cost"]), f"{big_fleet['cost'] - reference['cost']:+.2f}"],
        ["200 tools loaded, one description reworded mid-shift", money(churn["cost"]),
         f"{churn['cost'] - reference['cost']:+.2f}"],
    ], [f"the {LIVE} chats for the shift", "cost", "vs core tools ($)"])
    show.say("""
        Cached, the catalogue is cheap to carry and dear to disturb. Money is also the
        smaller problem. The documentation gives two others: definitions use context
        before any work is done, and Claude picks the right tool less reliably once more
        than 30 to 50 tools are loaded at once. Its rule of thumb: from about ten tools,
        or 10,000 tokens of definitions, use tool search.
    """)

    show.step("8. Tool search and deferred loading: the catalogue stays out of the prefix")
    discovered = live_search()
    # ON CLAUDE the search is a server tool that you declare by type. Every
    # definition is still SENT on every request; defer_loading only keeps it
    # out of the prompt. A discovery arrives as a tool_reference block inside
    # the conversation, which only grows at its end: the tools array and the
    # prefix do not change. At least one tool must stay non-deferred, and a
    # deferred tool cannot carry cache_control (both are 400 errors).
    search_tool = {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}
    rest = [tool for tool in ALL_TOOLS if tool["name"] not in SESSION["core_tools"]]
    deferred = [search_tool] + CORE + [dict(tool, defer_loading=True) for tool in rest]
    in_prefix = tokens_of([search_tool] + CORE)
    show.value("tools array", f"{len(deferred)} entries sent, {len(rest)} with defer_loading: true; "
               f"{in_prefix:,} of {tokens_of(deferred):,} tokens are in the prefix")
    # An assumption of this simulation: a search costs one extra pass over the
    # cached prefix plus a short query; what it loads is written once, then read.
    found = {"id": "tool search: tool_reference x5", "tokens": tokens_of([BY_NAME[name] for name in discovered])}
    search_pass = pricing.cost_usd(SIM_MODEL, cache_read_tokens=normal["prompt"], output_tokens=60)
    lean = dict(base, tools=deferred)
    with_search = run_fleet(lean, lambda start: {"start": start, "append": [found]})
    # Reworded mid-shift: every deferred description the chat has NOT discovered.
    reworded_rest = [search_tool] + CORE + [
        dict(tool, defer_loading=True, description=tool["description"] + ("" if tool["name"] in discovered else " "))
        for tool in rest]
    churn_lean = run_fleet(lean, lambda start: {"start": start, "append": [found],
                                                "replace": lambda turn: {"tools": reworded_rest}})
    show.table([
        ["200 tools loaded", money(big_fleet["cost"]), money(churn["cost"])],
        [f"{len(CORE)} loaded + search, one discovery per chat", money(with_search["cost"] + LIVE * search_pass),
         money(churn_lean["cost"] + LIVE * search_pass)],
    ], [f"the {LIVE} chats for the shift", "nothing changes", "undiscovered descriptions reworded mid-shift"])
    saving = (all_tokens - in_prefix) * price.cache_read / 1e6
    show.value("break-even", f"not loading the rest saves {money(saving)} per turn; one search costs about "
               f"{money(search_pass)}: it pays for itself in {math.ceil(search_pass / saving)} turn(s)")
    show.note("The right-hand column rewords one loaded description (first row) or every deferred description "
              "a chat has not discovered yet (second row); the documentation says deferred tools are kept out "
              "of the prompt prefix. What rewording an ALREADY discovered tool does to the cache is not "
              "documented: measure it with the meters before you rely on it.")

    show.step("9. A long-lived agent: clear, compact, remember, or start again")
    # A different workload: the back-office agent reconciles deliveries all
    # afternoon in ONE conversation with large tool results. Five ways to run it.
    spec = SESSION["long_session"]
    remedies = [
        ("none", "leave it alone", "nothing"),
        ("trim", "your own code trims one old result every turn", "old tool results"),
        ("clear", "clear old tool results in large steps", "old tool results"),
        ("compact", "compact into a summary at the threshold", "whatever the summary dropped"),
        ("fresh", "fresh session from a handoff note", "everything not in the note"),
    ]
    table = []
    for key, label, loses in remedies:
        outcome = long_session(key, base)
        table.append([label, money(outcome["cost"]), f"{outcome['peak']:,}", f"{outcome['written']:,}",
                      outcome["events"], loses])
    show.table(table, [f"{spec['turns']} turns, threshold {spec['threshold_tokens']:,} tokens", "cost",
                       "largest prompt", "tokens written", "view changes", "the model no longer sees"])
    show.say("""
        Trimming a little on every turn is the dearest row, dearer than doing nothing:
        each trim changes a message far in front of the newest cache entry, so everything
        behind it is written again, every turn. Change the view rarely and in large steps.
        (Context editing's clear_at_least option exists for this reason.) Compaction and
        the fresh session differ here only in the size of what they keep, a summary or a
        shorter note. Dollars do not price what each one loses, which is why the next
        table decides by what must be kept.
    """)
    show.note("The threshold is fixed here. Lesson 3.2 (step 9) sweeps it against a window limit and a cost "
              "cap; lesson 14.3 covers what happens when a spend limit is reached.")
    # The decision as a table. Memory is the only remedy that outlives the
    # conversation, so it combines with the others (lesson 9.7: what to store).
    show.table([[case["case"], *choose_remedy(case)] for case in SESSION["long_session_cases"]],
               ["situation", "remedy", "effect on the cached prefix"])

    show.step("10. The same moves in Claude's own products")
    show.table([
        ["new instruction", 'message {"role": "system"} in `messages`', "none (not on every model)"],
        ["offer / withdraw a tool", "tool_addition / tool_removal block", "inline-tools-2026-09-15"],
        ["  same, by reference only", "the header some cloud platforms take", "mid-conversation-tool-changes-2026-07-01"],
        ["effort from here on", "empty system message + output_config.effort", "mid-conversation-output-config-2026-07-01"],
        ["one-turn reminder", 'clear_at: "next_user_message"', "mid-conversation-system-clear-at-2026-08-21"],
        ["large catalogue", "tool_search_tool_bm25_20251119 (or _regex_), defer_loading", "none"],
        ["why did it miss?", "diagnostics.previous_message_id", "none"],
        ["clear tool results", "context_management: clear_tool_uses_20250919", "context-management-2025-06-27"],
        ["compact at a threshold", "context_management: compact_20260112", "compact-2026-01-12"],
        ["compact on demand", "top-level `compaction` parameter", "compact-2026-09-04"],
    ], ["what you want", "Messages API field or block", "anthropic-beta header"])
    # MANAGED AGENTS: the agent's own system field cannot change during a
    # session; send a `system.message` event instead. MCP CONNECTOR: set
    # defer_loading once in the mcp_toolset's default_config (or per tool in
    # configs), and put cache_control on the toolset entry itself.
    # CLAUDE CODE manages the cache for you and follows the same rules. Its
    # documentation lists what rewrites the prefix mid-session: /model (each
    # model has its own cache), an effort change on most models, toggling fast
    # mode, an MCP server connecting when tools load upfront, and /compact
    # (the conversation layer). And what does not: plan mode, skills and
    # output styles (delivered as messages), a permission mode change, editing
    # CLAUDE.md (not re-read until /clear or /compact), /rewind, and an MCP
    # server connecting while tool search defers its tools, the default.
    # ENABLE_TOOL_SEARCH controls that deferral; /usage shows a
    # "Prompt cache (main)" line with the session's hit ratio.
    show.data({"request": {"diagnostics": {"previous_message_id": "msg_01PREVIOUS_EXAMPLE"}},
               "response": {"usage": {"input_tokens": 42, "cache_read_input_tokens": 0,
                                      "cache_creation_input_tokens": 41850},
                            "diagnostics": {"cache_miss_reason": {"type": "system_changed",
                                                                  "cache_missed_input_tokens": 41850}}}},
              "Cache diagnostics - RECORDED EXAMPLE (illustrative, not a measurement)")
    show.note("Pass the id of your previous response; the reply names the EARLIEST divergence: "
              "model_changed, system_changed, tools_changed or messages_changed. Send the "
              "diagnostics object on every turn, with null on the first.")

    show.step("11. What to measure in your own system")
    # The meters say THAT a prefix broke. To know WHY on any platform, log a
    # fingerprint of each part of every request (fingerprints(): hashes only,
    # no prompt text). Below: the log of step 3, read by a detector that has
    # not been told what was done to each conversation.
    events = []
    for previous, current in zip(log, log[1:]):
        if previous["conv"] == current["conv"] and current["read"] < previous["prompt"]:
            events.append([current["conv"], current["turn"], f"{current['read']:,} of {previous['prompt']:,}",
                           diagnose(previous, current) or "expired, or under the minimum length"])
    show.table(events, ["conversation (named after its change)", "turn", "read / expected", "cause found from the log"])
    read_share = sum(r["read"] for r in log) / sum(r["prompt"] for r in log)
    show.table([
        ["cache-read share", f"{100 * read_share:.1f}% of prompt tokens here", "falls when prefixes break"],
        ["rewrite events", f"{100 * len(events) / len(log):.1f} per 100 requests here", "each needs a cause"],
        ["tool definitions in the prefix", f"{in_prefix:,} tokens in step 8", "also: searches per task"],
        ["obedience after an appended instruction", "step 6 as a test set", "rerun on a model change"],
        ["long sessions", "largest prompt, tokens written per view change", "and facts lost by a summary"],
    ], ["measure", "value or source", "note"])
    show.note("A healthy turn reads the whole previous prompt. Anything less is an event to explain.")

    show.takeaways([
        "The cache matches the start of the request, in the order tools, system, messages, per "
        "model. A change costs its own level and everything behind it, in every live conversation.",
        "Leave what you sent as it was and append: a role-\"system\" message for instructions, "
        "tool_addition and tool_removal for tools, a per-message setting for effort.",
        "Price a mid-session change first: tokens behind the change x the write price x live "
        "conversations. A model switch is a break-even in turns left, not a free saving.",
        "A large catalogue belongs behind tool search with defer_loading: the prefix stays small "
        "and a discovery arrives inside the conversation, so the cached prefix does not move.",
        "In long sessions change the model's view rarely and in large steps: clear old tool results, "
        "compact, or start again from a note; use memory for what must outlive the session.",
        "Log fingerprints of model, tools, system and settings with every request, and treat every "
        "turn that reads less than the previous prompt as an event with a cause.",
    ])

    # TRY THIS
    # --------
    # 1. In data/06_desk_session.json set "live_conversations" to 200 and run
    #    with --offline. Which rows of step 5 grow with the number of chats?
    # 2. Set CHANGE_TURN to 3, then to 18. How does the in-place edit of steps
    #    2 and 3 move, and why does the appended row hardly move?
    # 3. In the data file set "threshold_tokens" to 120000 and
    #    "keep_recent_results" to 10. How many view changes does each remedy of
    #    step 9 make now, and why does clearing cost less than leaving the
    #    session alone although it writes more tokens?
    # 4. Add a candidate to step 4: a system message, then a second system
    #    message, then a user message. Predict the verdict before you run it.


if __name__ == "__main__":
    run_lesson(main)
