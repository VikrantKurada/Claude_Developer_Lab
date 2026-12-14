"""
Lesson 12.2: The failure that comes and goes - reproducing and sizing non-deterministic faults

WHAT YOU WILL LEARN
-------------------
* How many runs it takes to SEE a fault that shows up about once in forty
  runs, and how many clean runs it takes to CLAIM that it is fixed.
* What a run record must hold before the run can be replayed: the exact
  request, the versions, every tool result and the ids of the response.
* How to replay a run with its recorded tool results, so that model variation
  and environment variation can be told apart.
* How to treat refusals as a failure class of their own: read the stop reason
  and its details, size the rate before and after a prompt change, and find
  the trigger by removing one part at a time.
* Why an answer built on retrieved text can differ between runs, and when to
  stop chasing a rare fault and put a guard in front of it instead.

WHY IT MATTERS
--------------
"Cannot reproduce" is the most expensive sentence in a bug tracker. A fault
that appears once in forty conversations will pass five replays almost nine
times out of ten, so the ticket is closed and the customers keep meeting it.
The opposite mistake costs as much: twenty clean runs after a change are
called a fix, although twenty clean runs were the likely result with no change
at all. For the product this is the difference between a wrong price that is
quoted sixty times a month and one that is stopped this week. The arithmetic
is short. It tells you how much evidence a claim needs, and when a check in
code is the cheaper answer.

HOW TO RUN
----------
    python run.py 12.2                    step 5 replays a recorded run on your local model
    python run.py 12.2 --offline          everything scripted, the same output every run
    python run.py 12.2 --provider claude  step 5 makes 12 small Claude calls (max_tokens 600)

The workshop itself (its price tool, its field log, its refusal rates) is a
seeded simulator. It knows the truth, which lets the lesson check whether each
method finds it. None of its numbers is a measurement of Claude.

WORDS USED
----------
non-deterministic      the same input can give a different output on the next run.
run                    one conversation, from the customer's question to the final answer.
run record             everything saved about one run, so it can be studied and run again.
replay                 running a recorded request again.
tape                   the recorded tool results of one run, served again during a replay.
divergence             the point where a replay asks for something the tape does not hold.
model variation        the output changed although every input was identical.
environment variation  an input changed: a tool result, a retrieved text, a version.
refusal                a reply with stop_reason "refusal": a safety classifier declined it.
ablation               removing one part at a time to see which part causes an effect.
fingerprint            a short hash of a request or result; equal fingerprints, equal content.
arm                    one variant in an experiment, run many times and counted.
upper bound            the highest rate that still fits what was observed (here at 95%).
bisect                 halving a list of suspects again and again, and keeping the half that
                       still shows the fault.
guard                  a check in code that stops a bad output before the customer sees it.
"""

import copy
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (ROOT, Script, chat, claude_request, current_provider,  # noqa: E402
                 pricing, run_lesson, show, tool_call)

# SOURCES (product facts in this lesson were read on these pages)
#   https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons
#   https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
#   https://platform.claude.com/docs/en/api/errors                     (request ids)
#   https://platform.claude.com/docs/en/api/versioning                 (sampling parameters)
#   https://platform.claude.com/docs/en/about-claude/models/model-ids-and-versions
#   https://platform.claude.com/docs/en/about-claude/glossary          (temperature)
#   https://platform.claude.com/docs/en/models/opus-5-5/migration-guide
#   https://platform.claude.com/docs/en/models/sonnet-5-5/migration-guide   (thinking by default)
#   https://platform.claude.com/docs/en/build-with-claude/thinking     (preserving thinking blocks)
#   https://platform.claude.com/docs/en/api/messages/create            (body parameters)
#   https://code.claude.com/docs/en/monitoring-usage                   (raw bodies, api_refusal)
#   https://code.claude.com/docs/en/agent-sdk/sessions                 (resume, fork)
#   https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents   (trials)
# The run counts, the "rule of three", exact binomial bounds and Fisher's exact
# test are general statistics; each is checked against a worked number below.

DATA = Path(__file__).resolve().parent / "data"
OUTPUT = ROOT / ".lab_output" / "lesson_12_2"     # files this lesson writes at run time


def load_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


RECORDS = load_json("02_run_records.json")        # one thin and two full run records
PROMPTS = load_json("02_prompt_versions.json")    # system prompt v7 and what v8 added
POLICY = load_json("02_policy_chunks.json")       # a small policy library (step 8)

# --------------------------------------------------------------------------- #
# The simulated service desk. Everything in this block is MADE UP.
# One run = a customer asks for a price, the assistant calls the price tool,
# then quotes labour + parts. Two things can go wrong, and the simulator keeps
# them apart so the lesson can check that a replay separates them too:
#   ENVIRONMENT  the price tool sometimes reads a catalogue replica that still
#                holds last season's price list (a stale read);
#   MODEL        given a correct tool result, the model very rarely quotes the
#                labour price alone and forgets the parts.
# --------------------------------------------------------------------------- #
SEED = 110                             # one seeded generator: the same numbers on every run
STALE_READ = 0.022                     # hidden truth: chance of a stale tool result
MODEL_SLIP = 0.003                     # hidden truth: chance of a slip on a good result
WORKING_RATE = 1 / 40                  # what the team believes after reading the field log
MONTHLY_RUNS = 2400                    # price conversations in a month
PRICE_NOW = json.loads(RECORDS["full_clean"]["tool_exchanges"][0]["result"])
PRICE_OLD = json.loads(RECORDS["full_failed"]["tool_exchanges"][0]["result"])
TRUE_TOTAL = PRICE_NOW["labour"] + PRICE_NOW["parts"]

MODEL = "claude-sonnet-5-5"            # the desk's model; its price comes from lab/pricing.py
RUN_USAGE = {"input_tokens": 1380, "output_tokens": 150}    # tokens of one run (made up)
RUN_COST = pricing.cost_of_usage(MODEL, RUN_USAGE)

# Money for the decision in step 9. Invented for the arithmetic; use your own.
HARM_PER_WRONG_QUOTE = 10.0            # dollars: the price difference plus staff time
CHASE_DAYS, DAY_RATE = 2, 480.0        # an engineer hunting the cause
HORIZON_MONTHS = 6                     # how long the fix is expected to matter


def price_tool(rng, fixed=False):
    """The simulated price lookup. `fixed` = it reads the primary catalogue only."""
    return PRICE_OLD if (not fixed and rng.random() < STALE_READ) else PRICE_NOW


def run_once(rng, tape=None, fixed=False):
    """One simulated run; returns the quoted total. With `tape`, the tool is not
    called at all: the recorded result is used, as in a replay."""
    row = tape if tape is not None else price_tool(rng, fixed)
    return row["labour"] if rng.random() < MODEL_SLIP else row["labour"] + row["parts"]


def failures(runs, rng, **how):
    return sum(1 for _ in range(runs) if run_once(rng, **how) != TRUE_TOTAL)


# --------------------------------------------------------------------------- #
# Arithmetic for rare events (steps 1, 2, 3, 6, 7)
# --------------------------------------------------------------------------- #

def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%"


def p_at_least_one(rate, runs):
    """Chance that `runs` independent runs show the fault at least once."""
    return 1 - (1 - rate) ** runs


def runs_to_see(rate, confidence=0.95):
    """Smallest n with 1 - (1 - rate)^n >= confidence. Worked number: at 1 in 40
    and 95%, ln(0.05) / ln(0.975) = 118.3, so 119 runs. The same n is the number
    of CLEAN runs needed before you may say "the rate is below `rate`"."""
    return math.ceil(math.log(1 - confidence) / math.log(1 - rate))


def binom_cdf(k, n, p):
    """Chance of k or fewer failures in n runs when each fails with chance p."""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if k >= n else 0.0
    log_terms = (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                 + i * math.log(p) + (n - i) * math.log(1 - p) for i in range(k + 1))
    return min(1.0, sum(math.exp(term) for term in log_terms))


def upper_bound(k, n, confidence=0.95):
    """The highest failure rate that still fits "k failures in n runs" (one-sided,
    exact). Found by halving: raise the rate until k or fewer failures would be
    seen in under 5% of such sets. With k = 0 this is 1 - 0.05^(1/n), close to
    3/n: the "rule of three". Worked number: 0 in 119 gives 2.49%, just under 1/40."""
    low, high = 0.0, 1.0
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (mid, high) if binom_cdf(k, n, mid) > 1 - confidence else (low, mid)
    return high


def luck(k_many, n_many, k_few, n_few):
    """Fisher's exact test, one side. If both sets really had the same rate, how
    often would the "few" set get this small a share of all the failures (or
    smaller) by luck alone? A small value means the difference is hard to
    explain by luck."""
    total = k_many + k_few
    ways = sum(math.comb(n_few, i) * math.comb(n_many, total - i) for i in range(k_few + 1))
    return ways / math.comb(n_many + n_few, total)


# --------------------------------------------------------------------------- #
# Run records and replay (steps 4 and 5)
# --------------------------------------------------------------------------- #

# What a record must hold, and which kind of work each field makes possible.
# This is the short form, one entry per RUN; step 4 says what to keep per call.
RECORD_FIELDS = [
    ("request.model", "the model id that was asked for", "resend"),
    ("request.system", "the system prompt, byte for byte", "resend"),
    ("request.tools", "tool names, descriptions and schemas", "resend"),
    ("request.messages", "every message and content block, in order", "resend"),
    ("request.max_tokens", "the output ceiling", "resend"),
    ("request.output_config", "effort and output format", "resend"),
    ("request.anthropic_version", "the API version header", "resend"),
    ("request.betas", "beta headers, even when there are none", "resend"),
    ("tool_exchanges", "each tool result exactly as the model saw it", "tape"),
    ("response.request_id", "the id the provider can look up", "support"),
    ("response.id", "the id of the message", "support"),
    ("response.model", "the model that answered", "compare"),
    ("response.stop_reason", "why the reply ended", "compare"),
    ("response.usage", "token counts as reported", "compare"),
    ("versions.prompt", "which prompt release was live", "compare"),
    ("versions.harness", "which release of our own code", "compare"),
    ("versions.tools", "which release of the tool code", "compare"),
]
PURPOSES = {"resend": "send the exact request again",
            "tape": "replay with the recorded tool results",
            "support": "ask the provider about this one request",
            "compare": "see what differed between two runs"}
MISSING = object()


def dig(record, path):
    """record["a"]["b"] for the path "a.b"; MISSING when any part is absent. An
    empty list or a null still counts as recorded: "no beta headers" is a fact."""
    for key in path.split("."):
        if not isinstance(record, dict) or key not in record:
            return MISSING
        record = record[key]
    return record


def has(record, path):
    return dig(record, path) is not MISSING


def fingerprint(obj):
    """A short, stable id for any JSON value: hash its canonical text (sorted
    keys, no spaces). Two requests with the same fingerprint hold the same JSON
    values. Key order and spacing are ignored on purpose; hash the raw body as
    sent when bytes matter, as they do for prompt caching."""
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


QUOTE_LINE = re.compile(r"QUOTE:\s*\**\s*(?:EUR)?\s*([0-9]+(?:[.,][0-9]{1,2})?)", re.IGNORECASE)
MAX_REPLAY_TURNS = 3
REPS = 3                               # replays per tape through chat() in step 5
ARM = 1200                             # simulated runs per arm in step 5


def parse_quote(text):
    """The number on the QUOTE line, or None. A model may ignore the format, so
    a missing line is "no answer", never a crash and never a zero."""
    match = QUOTE_LINE.search(text or "")
    return float(match.group(1).replace(",", ".")) if match else None


def scripted_quote(request):
    """The offline stand-in for the model's second turn: read the tool result
    that is IN THE REQUEST and add it up. So the scripted reply follows the tape,
    as a model does that trusts its tool."""
    for message in reversed(request["messages"]):
        blocks = message["content"] if isinstance(message["content"], list) else []
        for block in blocks:
            if block.get("type") == "tool_result":
                row = json.loads(block["content"])
                total = row["labour"] + row["parts"]
                return (f"A {row['job']} costs {total:.2f} EUR for one brake "
                        f"({row['labour']:.2f} labour plus {row['parts']:.2f} parts).\nQUOTE: {total:.2f}")
    return "I could not look up the price."


def replay(record, provider):
    """Run a recorded request again through chat(). Every tool call the model
    makes is answered FROM THE TAPE, never by the live tool. A call the tape does
    not hold is a divergence: the replay has left the recorded path, and
    whatever it does next says nothing about the recorded run."""
    request = record["request"]
    tape = {(x["name"], fingerprint(x["input"])): x["result"] for x in record["tool_exchanges"]}
    first = record["tool_exchanges"][0]
    script = Script([tool_call(first["name"], **first["input"]), scripted_quote])
    history = copy.deepcopy(request["messages"])
    served, tokens = 0, {"input_tokens": 0, "output_tokens": 0}
    for _ in range(MAX_REPLAY_TURNS):
        reply = chat(history, system=request["system"], tools=request["tools"],
                     max_tokens=request["max_tokens"], effort=request["output_config"]["effort"],
                     # A true replay asks for the recorded model id. A local model
                     # cannot: there this is a model swap (lesson 7.5), not a replay.
                     # The lab's claude back end also adds its refusal fallback when
                     # it sends (lab/providers/claude.py): record a request as SENT,
                     # not as built.
                     model=request["model"] if provider == "claude" else None, offline=script)
        for key in tokens:
            tokens[key] += reply.usage.get(key, 0) or 0
        history.append(reply.as_message())
        if reply.stop_reason != "tool_use":
            quote = parse_quote(reply.text)
            if reply.stop_reason != "end_turn":
                status = reply.stop_reason            # refusal, max_tokens, ...
            elif served == 0:
                status = "skipped the tool"           # the recorded run made a call
            else:
                status = "answered" if quote is not None else "no QUOTE line"
            return {"status": status, "quote": quote, "model": reply.model, "usage": tokens}
        results = []
        for call in reply.tool_uses:
            key = (call["name"], fingerprint(call.get("input") or {}))
            if key not in tape:
                return {"status": "diverged", "quote": None, "model": reply.model, "usage": tokens}
            results.append({"type": "tool_result", "tool_use_id": call["id"], "content": tape[key]})
            served += 1
        history.append({"role": "user", "content": results})
    return {"status": "no answer", "quote": None, "model": reply.model, "usage": tokens}


# --------------------------------------------------------------------------- #
# Refusals (steps 6 and 7) and retrieval (step 8)
# --------------------------------------------------------------------------- #

# Refusal categories that are billed even when the refusal arrives before any
# output, as the documentation listed them when this lesson was written. The
# page says the list may change, so read it again before you rely on it.
BILLED_BEFORE_OUTPUT = {"bio", "frontier_llm", "reasoning_extraction"}
IN_TEXT_DECLINE = re.compile(r"^\s*(i'm sorry|i am sorry|sorry|i can't|i cannot)", re.IGNORECASE)

SEGMENTS = [segment["id"] for segment in PROMPTS["added_in_v8"]]
TRIGGERS = {"show_reasoning"}          # hidden truth: the segment that draws refusals
BASE_REFUSAL, TRIGGER_REFUSAL = 0.0025, 0.03     # hidden truth; invented rates
ARM_RUNS = 300                         # runs per prompt variant in the ablation
HOT = 4                                # an arm with this many refusals counts as "hot"


def reply_class(row):
    """Refusal is read from stop_reason, never from the words of the reply."""
    if row.get("stop_reason") == "refusal":
        return "refusal"
    return "declined in text" if IN_TEXT_DECLINE.match(row.get("text_head") or "") else "answered"


def simulated_refusals(segments, runs, rng):
    """Refusals in `runs` runs of a prompt made of v7 plus `segments`."""
    rate = BASE_REFUSAL + (TRIGGER_REFUSAL if TRIGGERS & set(segments) else 0.0)
    return sum(1 for _ in range(runs) if rng.random() < rate)


STOP_WORDS = {"is", "my", "if", "it", "in", "the", "a", "of", "for", "and", "to", "are", "by", "any"}


def terms(text):
    return {word for word in re.findall(r"[a-z0-9-]+", text.lower()) if word not in STOP_WORDS}


def retrieve(question, k, rng=None):
    """Chunk ids of the top k by shared words. With `rng` the candidates arrive
    in a different order on every call (as when index shards answer in
    parallel) and equal scores keep that order. Without it, equal scores are
    ordered by chunk id, so the same question always gets the same chunks."""
    wanted = terms(question)
    pool = sorted(POLICY["chunks"], key=lambda chunk: chunk["id"])
    if rng is not None:
        rng.shuffle(pool)
    pool.sort(key=lambda chunk: -len(wanted & terms(chunk["text"])))     # stable sort
    return tuple(chunk["id"] for chunk in pool[:k])


def main() -> None:
    show.title("Lesson 12.2: The failure that comes and goes")
    provider = current_provider()
    rng = random.Random(SEED)
    base = round(1 / WORKING_RATE)     # 40: "about one run in forty"
    seen = {}                          # numbers kept for the summary table in step 11

    # ------------------------------------------------------------------ 1 --
    show.step("1. The report, and five clean replays")
    # The till audit of Spoke & Sprocket compares every quoted price with the
    # invoice. It finds wrong quotes for a hydraulic brake bleed. An engineer
    # replays the reported question five times, sees five correct answers and
    # closes the ticket as "cannot reproduce".
    field_bad = failures(MONTHLY_RUNS, rng)
    five = failures(5, rng)
    one_in = MONTHLY_RUNS / max(1, field_bad)
    seen["field"] = f"{field_bad}/{MONTHLY_RUNS:,} = 1 in {one_in:.0f}"
    show.value("till audit, one month", f"{field_bad} wrong quotes in {MONTHLY_RUNS:,} runs, "
               f"about 1 in {one_in:.0f} (simulated)")
    show.value("the engineer's 5 runs", f"{five} wrong -> " + ("'cannot reproduce'" if five == 0 else "seen once"))
    # Was that bad luck? If each run fails with chance p, n runs are all clean
    # with chance (1 - p)^n. So the chance to see the fault at least once is
    # 1 - (1 - p)^n. At p = 1/40 and n = 5 that is 1 - 0.975^5 = 11.9%.
    crowd = sum(1 for _ in range(1000) if failures(5, rng) > 0)
    show.value("5 runs show the fault", f"{pct(p_at_least_one(WORKING_RATE, 5))} of the time by the formula; "
               f"{crowd} of 1,000 simulated engineers saw it")
    show.table([[n, pct(p_at_least_one(WORKING_RATE, n)), pct(1 - p_at_least_one(WORKING_RATE, n))]
                for n in (1, 5, 10, 20, base, 2 * base)],
               headers=["runs", "fault seen at least once", "all runs clean"])
    show.say(f"""
        Five clean runs were the expected result, not evidence. Even {base} runs,
        which sounds like enough for a fault seen once in {base}, come back all
        clean {pct(1 - p_at_least_one(WORKING_RATE, base), 0)} of the time. Closing the ticket
        was the naive design; the next two steps replace it with a number.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. How many runs are needed to see it")
    # Turn the formula around: n = ln(1 - confidence) / ln(1 - p), rounded up.
    # A quick form for 95% is n = 3 / p (ln 0.05 is about -3).
    #
    # WHY NOT SWITCH THE RANDOMNESS OFF? You cannot. On API version 2026-10-21 a
    # request that sends temperature, top_p or top_k gets a 400 error on every
    # model, and the documentation says that even temperature 0 never
    # guaranteed identical outputs. Variation is measured with repeated runs
    # (Anthropic's eval guidance calls them trials). Lesson 1.2 has the basics
    # of sampling; lesson 13.2 builds trials into an eval suite.
    rows = []
    for odds in (10, 40, 100, 1000):
        rate = 1 / odds
        runs = runs_to_see(rate)
        rows.append([f"1 in {odds}", runs_to_see(rate, 0.50), runs, runs_to_see(rate, 0.99),
                     3 * odds, f"${runs * RUN_COST:.2f}"])
    show.table(rows, headers=["fault rate", "runs for 50%", "for 95%", "for 99%", "3 / rate",
                              "token cost of the 95% set"])
    n95 = runs_to_see(WORKING_RATE)
    seen["n95"] = n95
    check = sum(1 for _ in range(2000) if any(rng.random() < WORKING_RATE for _ in range(n95)))
    show.value("check by simulation", f"{check} of 2,000 sets of {n95} runs contained the fault "
               f"({pct(check / 2000)})")
    show.say(f"""
        {n95} runs cost about ${n95 * RUN_COST:.2f} in tokens on {MODEL} (the size
        of a run is made up, the price is from lab/pricing.py). The model is the
        cheap part of a reproduction. The scarce parts are the engineer's time
        and a test bench in which the fault CAN happen, which is where steps 4
        and 5 go.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. How many clean runs are needed to claim a fix")
    # The same arithmetic, read the other way. After n clean runs the highest
    # rate that still fits is 1 - 0.05^(1/n), about 3/n. "We changed something
    # and 20 runs were clean" therefore proves very little.
    show.table([[n, pct(1 - p_at_least_one(WORKING_RATE, n)), pct(upper_bound(0, n), 2)]
                for n in sorted({5, 20, base, n95, 300})],
               headers=["clean runs in a row", "chance of that with NO fix", "rate could still be up to"])
    show.table([[claim, f"1 in {base * factor}", runs_to_see(WORKING_RATE / factor)] for claim, factor in
                [("no worse than before", 1), ("at least halved", 2), ("ten times rarer", 10)]],
               headers=["the claim", "rate to rule out", "clean runs needed (95%)"])
    # Now a before/after comparison, as a team would run it: 240 runs before
    # the fix and 240 after (the fix: the price tool reads the primary
    # catalogue only). The third set is a TRAP: nothing was fixed, but the runs
    # were replayed from the tape of a clean run, so the stale read can never
    # happen in them.
    before = failures(240, rng)
    after = failures(240, rng, fixed=True)
    trap = failures(240, rng, tape=PRICE_NOW)
    show.table([[label, f"{bad}/240", pct(bad / 240), pct(upper_bound(bad, 240), 2)] for label, bad in
                [("before the fix, live tool", before), ("after the fix, live tool", after),
                 ("NO fix, replayed from a clean tape", trap)]],
               headers=["run set (simulated)", "wrong / runs", "rate", "95% upper bound"])
    chance = luck(before, 240, after, 240)
    show.value("could luck explain it?", f"{before} -> {after} wrong: with no real change, luck gives "
               f"a split this uneven {pct(chance)} of the time")
    # Runs are cheap (step 2), so buy more evidence: 960 further runs a side,
    # decided ONCE. "Not settled, add runs, test again" repeated until the
    # number is small would fool you: the test assumes one look at the data.
    before_all = before + failures(960, rng)
    after_all = after + failures(960, rng, fixed=True)
    bound = upper_bound(after_all, 1200)
    show.value("with 1,200 runs a side", f"{before_all} -> {after_all} wrong: luck gives that "
               f"{pct(luck(before_all, 1200, after_all, 1200), 3)} of the time")
    show.value("what may be claimed", (f"below the old 1 in {base}" if bound < WORKING_RATE else "nothing yet")
               + ("; not yet 'halved'" if bound >= WORKING_RATE / 2 else " and at least halved")
               + f" (upper bound {pct(bound, 2)} = 1 in {1 / bound:.0f})")
    show.note("That was a second look at the same experiment, and every extra look is another chance "
              "of a false alarm. Plan the number of looks; with two, ask for 2.5% at each, not 5%.")
    small_sets = ("The fix in this simulator is real, and 240 runs a side still left luck as a "
                  "fair explanation." if chance >= 0.05 else
                  "Here 240 runs a side already make luck an unlikely explanation.")
    show.say(f"""
        Read the third row twice. A bench that cannot produce the fault gives
        clean runs for free, and they look like a fix. Clean runs count only if
        the run could have failed. {small_sets} A before/after claim needs both
        checks: could luck explain the split, and what does the upper bound
        still allow?
    """)

    # ------------------------------------------------------------------ 4 --
    show.step("4. What makes a run replayable")
    # The first log the team kept held the customer's words and the final
    # answer. That is enough to SEE the wrong price and useless for finding its
    # cause. The audit below checks a record against the fields each kind of
    # follow-up work needs (illustrative records, data/02_run_records.json).
    thin, failed, clean = RECORDS["thin"], RECORDS["full_failed"], RECORDS["full_clean"]
    show.value("the first log held", ", ".join(thin))
    show.note("Illustrative records, written for this lesson: ids, token counts and times are made up.")
    show.table([[path, what, purpose, "yes" if has(thin, path) else "-", "yes" if has(failed, path) else "-"]
                for path, what, purpose in RECORD_FIELDS],
               headers=["field", "what it is", "needed to", "first log", "full record"])
    rows = []
    for purpose, meaning in PURPOSES.items():
        needed = [path for path, _, p in RECORD_FIELDS if p == purpose]
        got_thin = sum(1 for path in needed if has(thin, path))
        got_full = sum(1 for path in needed if has(failed, path))
        rows.append([meaning, f"{got_thin}/{len(needed)}", f"{got_full}/{len(needed)}",
                     "yes" if got_full == len(needed) else "no"])
    show.table(rows, headers=["work to do", "first log has", "full record has", "possible now"])
    show.note("The 'full' record is a short form. This run made two API calls, and the record keeps the "
              "opening request, the ids of the last reply and the token total. In production keep one "
              "entry PER CALL: the whole request body as sent (also thinking, tool_choice and "
              "fallbacks, if set), the request id, the message id, the usage, and every content block "
              "of the reply, thinking blocks included.")
    complete = sum(1 for record in (thin, failed, clean)
                   if all(has(record, path) for path, _, _ in RECORD_FIELDS))
    seen["records"] = f"{complete} of 3 records here"
    # With two full records, compare fingerprints from the top down. The first
    # place where they differ is where the two runs parted.
    same_request = fingerprint(failed["request"]) == fingerprint(clean["request"])
    tape_bad = json.loads(failed["tool_exchanges"][0]["result"])
    tape_good = json.loads(clean["tool_exchanges"][0]["result"])
    differs = {key: f"{tape_bad[key]} / {tape_good[key]}" for key in tape_bad
               if tape_bad[key] != tape_good.get(key)}
    show.table([["request (model, system, tools, messages)", fingerprint(failed["request"]),
                 fingerprint(clean["request"]), "same" if same_request else "DIFFERENT"],
                ["tool result of lookup_price", fingerprint(tape_bad), fingerprint(tape_good),
                 "same" if not differs else "DIFFERENT"],
                ["quoted total", failed["outcome"]["quoted_total"], clean["outcome"]["quoted_total"], ""]],
               headers=["layer", f"{failed['run_id']} (wrong)", f"{clean['run_id']} (right)", ""])
    show.value("first difference", f"tool result, failed / clean: {differs}")
    show.say("""
        Both runs opened with the same request, so prompt and harness did not
        build different ones. The runs part at the tool result: one
        price list is half a year older. That is a strong hint, and a hint
        from one pair of runs is still not a rate. Step 5 tests it.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Replay with recorded tool results: model or environment?")
    # The experiment has three arms. Only one thing varies in each:
    #   live       live tool, live model       -> both sources of variation
    #   bad tape   tool results of the failed run, model runs again
    #   good tape  tool results of a clean run, model runs again
    # If the fault follows the tape, the environment produced it. What is left
    # on the good tape is the model's own variation. Model runs are cheap
    # (step 2), so the arms can be large enough to give usable bounds.
    arms = {"live tool, live model": {}, "tape of the failed run": {"tape": PRICE_OLD},
            "tape of a clean run": {"tape": PRICE_NOW}}
    counts = {name: failures(ARM, rng, **how) for name, how in arms.items()}
    show.table([[name, f"{bad:,}/{ARM:,}", pct(bad / ARM), pct(upper_bound(bad, ARM), 2)]
                for name, bad in counts.items()],
               headers=[f"arm (simulated model, {ARM:,} runs)", "wrong / runs", "rate", "95% upper bound"])
    # The same two tapes, now with a real model in the loop: chat() runs the
    # recorded request and the tool calls are answered from the record.
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, log, reproduced = [], [], {}
    for label, record in (("failed run", failed), ("clean run", clean)):
        recorded = record["outcome"]["quoted_total"]
        reproduced[label] = 0
        for rep in range(1, REPS + 1):
            result = replay(record, provider)
            match = result["quote"] == recorded
            reproduced[label] += match
            rows.append([f"{label} ({record['run_id']})", rep, result["status"],
                         "-" if result["quote"] is None else f"{result['quote']:.2f}",
                         f"{recorded:.2f}", "yes" if match else "no"])
            log.append({"tape": record["run_id"], "rep": rep, "status": result["status"],
                        "quote": result["quote"], "request": fingerprint(record["request"]),
                        "tool_results": fingerprint(record["tool_exchanges"]),
                        "model": result["model"], "usage": result["usage"]})
    show.table(rows, headers=["tape", "rep", "status", "quote", "recorded quote", "same?"])
    with open(OUTPUT / "replays.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in log)
    show.value("replay records", (OUTPUT / "replays.jsonl").relative_to(ROOT).as_posix())
    seen["tape"] = f"{reproduced['failed run']}/{REPS} on the failed tape"
    if provider == "claude" and log[0]["model"] in pricing.MODELS:
        spent = sum(pricing.cost_of_usage(row["model"], row["usage"]) for row in log)
        show.value("cost of these replays", f"${spent:.4f} from usage on {log[0]['model']}")
    if reproduced["failed run"] == REPS:
        show.say(f"""
            The wrong price came back {REPS} times out of {REPS} on the failed run's
            tape. If the model were the part that varies, at about 1 in {base}, three
            wrong answers in a row would have a chance of 1 in
            {base ** REPS:,}. The model did the same thing each time it
            was shown the same tool result. The fault is in what the tool returned.
        """)
    else:
        show.note(f"The failed tape reproduced the recorded quote {reproduced['failed run']} of {REPS} "
                  "times here. Read the status column: a divergence or a missing QUOTE line is "
                  "not a clean run, and a different model is a different experiment, not a replay.")
    if provider == "offline":
        show.note("Offline both model turns are scripted; the second reads the tool result in the "
                  "request. Run it on a model to see real replays.")
    elif provider != "claude":
        show.note("A local model is not the recorded model, so this was a different experiment, "
                  "not a true replay. It can still show whether the answer follows the tape. The "
                  "claude back end asks for the recorded model id.")
    # The conclusion must come from the counts. Failed tape against clean tape
    # says whether an input CARRIES the fault; live arm against clean tape says
    # how much of the live rate it explains.
    live, bad, good = (counts[name] for name in arms)
    if luck(bad, ARM, good, ARM) >= 0.05:
        verdict = ("The failed tape is no worse than the clean one, so these arms do NOT show that a "
                   "tool result causes the fault. What is left is the model's own variation, or an "
                   "input that the record does not hold (step 4).")
    elif luck(live, ARM, good, ARM) >= 0.05:
        verdict = ("The failed tape carries the fault, so fix the tool. But the live arm is not "
                   "clearly worse than the clean tape: these arms are too small to say how much of "
                   "the live rate the tool explains.")
    else:
        verdict = (f"So roughly {pct(1 - good / live, 0)} of the fault is environment; with counts this "
                   "small the share is rough, the direction is not. Fix the tool first, and do not "
                   "rewrite the prompt.")
    show.say(f"""
        Sizes, from the simulated arms: the live rate is {pct(live / ARM)}; on a
        clean tape {pct(good / ARM, 2)} remains (at most {pct(upper_bound(good, ARM), 2)}).
        {verdict}
    """)

    # ------------------------------------------------------------------ 6 --
    show.step("6. Refusals are a failure class: read them, then size them")
    # Two weeks later prompt release desk-v8 ships and some customers get no
    # answer at all. A refusal is not an error: the call succeeds with HTTP 200
    # and stop_reason "refusal". When it comes before any output, `content` is
    # empty; when it comes mid-stream, discard the partial output. stop_details
    # carries a `category` and an `explanation`. Both can be null, which is a
    # normal value. The explanation text is not stable: show it to a person,
    # group by category, never match on the words. The log is illustrative
    # (data/02_refusal_log.jsonl, 400 replies per release).
    show.note("The log below is illustrative, written for this lesson. It is not a measurement of any model.")
    lines = (DATA / "02_refusal_log.jsonl").read_text(encoding="utf-8").splitlines()
    replies = [json.loads(line) for line in lines if line.strip()]
    stats = {}
    for version in ("desk-v7", "desk-v8"):
        rows_v = [r for r in replies if r["prompt"] == version]
        refused = [r for r in rows_v if reply_class(r) == "refusal"]
        categories = {}
        for r in refused:
            name = (r.get("stop_details") or {}).get("category") or "null"
            categories[name] = categories.get(name, 0) + 1
        billed = [r for r in refused if (r.get("stop_details") or {}).get("category") in BILLED_BEFORE_OUTPUT]
        stats[version] = {
            "n": len(rows_v), "refused": refused, "categories": categories,
            "in_text": sum(1 for r in rows_v if reply_class(r) == "declined in text"),
            "billed_tokens": sum(r["usage"]["input_tokens"] for r in billed), "billed": len(billed)}
    show.table([[version, s["n"], len(s["refused"]), pct(len(s["refused"]) / s["n"], 2),
                 pct(upper_bound(len(s["refused"]), s["n"]), 2),
                 ", ".join(f"{name} {count}" for name, count in s["categories"].items()), s["in_text"]]
                for version, s in stats.items()],
               headers=["release", "replies", "refusals", "rate", "95% upper bound",
                        "by stop_details.category", "declined in text"])
    old, new = stats["desk-v7"], stats["desk-v8"]
    seen["refusals"] = f"{pct(len(old['refused']) / old['n'], 2)} -> {pct(len(new['refused']) / new['n'], 2)}"
    by_luck = luck(len(new["refused"]), new["n"], len(old["refused"]), old["n"])
    show.value("could luck explain it?", f"{len(old['refused'])} -> {len(new['refused'])} refusals: luck gives "
               f"that {pct(by_luck, 3)} of the time. " + ("A real change." if by_luck < 0.05 else "Not settled."))
    wordings = {r["stop_details"]["explanation"] for r in new["refused"]
                if r["stop_details"]["category"] == "reasoning_extraction"}
    show.value("explanation texts", f"{len(wordings)} wordings for one category: do not parse them")
    by_route = {}
    for r in new["refused"]:
        by_route[r["route"]] = by_route.get(r["route"], 0) + 1
    show.value("v8 refusals by route", ", ".join(f"{route} {count}" for route, count in sorted(by_route.items())))
    show.note("Spread over every route: suspect what all requests share (the system prompt, the "
              "tools) before any one customer's words.")
    # What it costs. A refusal before any output is billed like a normal request
    # when its category is bio, frontier_llm or reasoning_extraction; in other
    # categories, or with a null category, it is not billed.
    monthly = MONTHLY_RUNS * len(new["refused"]) / new["n"]
    show.value("billed refusals in v8", f"{new['billed']} of {len(new['refused'])}, {new['billed_tokens']:,} input "
               f"tokens = ${pricing.cost_usd(MODEL, input_tokens=new['billed_tokens']):.4f}, paid for no answer")
    show.value("at monthly volume", f"about {monthly:.0f} customers a month with no answer (simulated)")
    show.note("'Declined in text' rows end with end_turn: the model said no in words. They did not "
              "change with the release and need their own detector (lesson 7.7).")

    # ------------------------------------------------------------------ 7 --
    show.step("7. Find the trigger by ablation")
    # desk-v8 added five segments to the system prompt. Which one draws the
    # refusals? Run prompt variants on the same recorded questions and count.
    # First decide how many runs an arm needs and when an arm counts as "hot",
    # using the two rates measured in step 6.
    rate_old, rate_new = len(old["refused"]) / old["n"], len(new["refused"]) / new["n"]
    show.value("arm size and rule", f"{ARM_RUNS} runs per arm; an arm is 'hot' with {HOT} or more refusals")
    show.value("a harmless arm looks hot", f"{pct(1 - binom_cdf(HOT - 1, ARM_RUNS, rate_old), 2)} of the time "
               f"(at the old rate of {pct(rate_old, 2)})")
    show.value("a trigger arm looks cold", f"{pct(binom_cdf(HOT - 1, ARM_RUNS, rate_new), 2)} of the time "
               f"(at the new rate of {pct(rate_new, 2)})")
    # LEAVE ONE OUT: v8 without one segment. The arm that goes cold names it.
    rows = []
    for label, kept in [("v7 (none of the five)", []), ("v8 (all five)", SEGMENTS)] + [
            (f"v8 without {name}", [s for s in SEGMENTS if s != name]) for name in SEGMENTS]:
        count = simulated_refusals(kept, ARM_RUNS, rng)
        rows.append([label, f"{count}/{ARM_RUNS}", "hot" if count >= HOT else "cold"])
    show.table(rows, headers=["arm (simulated)", "refusals", ""])
    # BISECT: v7 plus half of the candidates; keep the half that is hot. With
    # one trigger this needs about log2(segments) arms instead of one per segment.
    candidates, arms_used = list(SEGMENTS), 0
    while len(candidates) > 1:
        half = candidates[:len(candidates) // 2]
        count = simulated_refusals(half, ARM_RUNS, rng)
        arms_used += 1
        show.note(f"v7 + {half}: {count}/{ARM_RUNS} -> " + ("hot, keep this half" if count >= HOT
                                                              else "cold, the trigger is in the other half"))
        candidates = half if count >= HOT else candidates[len(half):]
    text = next(s["text"] for s in PROMPTS["added_in_v8"] if s["id"] == candidates[0])
    show.value("trigger found", candidates[0])
    show.note(f'Its text: "{text}"')
    loo = (len(SEGMENTS) + 2) * ARM_RUNS
    show.value("runs used", f"leave-one-out {loo:,} (${loo * RUN_COST:.2f}), bisect "
               f"{arms_used * ARM_RUNS:,} (${arms_used * ARM_RUNS * RUN_COST:.2f})")
    # Limits. Bisect assumes ONE trigger. Leave-one-out is blind to two
    # triggers that each suffice (remove one, the other still fires); adding
    # one segment at a time to v7 finds those. The simulator's rates are
    # invented. What the documentation does say: the category
    # reasoning_extraction usually comes from a prompt that asks the model to
    # write its reasoning into the output (a <reasoning> section, a "reasoning"
    # JSON field), in a system prompt, a skill or a tool description; it has
    # no recommended fallback model, so change the prompt, do not retry.
    show.say(f"""
        The fix is to delete that sentence and ask for a short explanation or
        the evidence instead. To claim the refusal rate is back under 1 in 200
        takes {runs_to_see(1 / 200)} runs with no such refusal (step 3's rule). The
        rates in this step are invented: how often your own prompt is refused
        is something to measure, not to assume.
    """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. A retrieval-backed answer that differs between runs")
    # The warranty assistant answers from a policy library. The same question
    # gets two different answers on two days. Before blaming the model, count
    # how many DIFFERENT sets of chunks the same question retrieved. Here three
    # chunks tie for the second place, and the tie is broken by arrival order.
    question, needed = POLICY["question"], POLICY["needed_chunk"]
    rows = []
    for label, k, shuffled in [("ties in arrival order, top 2", 2, True),
                               ("ties ordered by chunk id, top 2", 2, False),
                               ("ties ordered by chunk id, top 4", 4, False)]:
        sets = [retrieve(question, k, rng if shuffled else None) for _ in range(200)]
        hit = sum(1 for ids in sets if needed in ids)
        rows.append([label, len(set(sets)), pct(hit / 200, 0),
                     "differs between runs" if 0 < hit < 200 else
                     ("always complete" if hit else "always misses the capacity rule")])
        seen.setdefault("sets", f"{len(set(sets))} sets for one question")
    show.table(rows, headers=["retriever (200 simulated runs, one question)", "distinct chunk sets",
                              f"{needed} retrieved", "so the answer"])
    show.say("""
        The second row looks worse and is better: a fault that happens every
        time is found with one replay. Make the order deterministic first, then
        fix the ranking or the cut-off (lesson 10.6). Record the chunk ids and
        the index version in every run record: retrieved text is a tool result,
        and belongs on the tape like any other.
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. When to stop chasing and add a guard")
    # A guard does not need the cause. Here code can check the one property
    # that matters: the quoted total must equal labour + parts of the CURRENT
    # price list, read by the guard itself from the primary catalogue. On a
    # mismatch the run is repeated once with that row; if it is still wrong, a
    # person takes over. (When code can compute a number, let code own the
    # number and the model own the wording.)
    sent_wrong, second_run, to_staff = 0, 0, 0
    for _ in range(MONTHLY_RUNS):
        if run_once(rng) == TRUE_TOTAL:
            continue
        sent_wrong += 1                              # without the guard this reaches the customer
        second_run += 1
        if run_once(rng, tape=PRICE_NOW) != TRUE_TOTAL:
            to_staff += 1
    seen["guard"] = f"{sent_wrong} caught in {MONTHLY_RUNS:,} runs"
    show.table([["no guard", sent_wrong, 0, 0, "$0.00"],
                ["guard on the quoted total", 0, second_run, to_staff, f"${second_run * RUN_COST:.2f}"]],
               headers=["one simulated month", "wrong quotes sent", "second runs", "handed to staff",
                        "extra model cost"])
    # Chase or stop? Compare what the fault costs with what the hunt costs.
    # The table is for a fault with NO guard in front of it; the note below
    # works the sum out again with the guard in place. The money figures are
    # invented (see the constants at the top).
    rows = []
    for one_in in sorted({10, base, 200, 1000}):
        harm = MONTHLY_RUNS / one_in * HARM_PER_WRONG_QUOTE
        chase = CHASE_DAYS * DAY_RATE + runs_to_see(1 / one_in) * RUN_COST
        months = round(chase / harm, 1)
        rows.append([f"1 in {one_in}", f"{MONTHLY_RUNS / one_in:.0f}", f"${harm:,.0f}", f"${chase:,.0f}",
                     f"{months:.1f}", "chase now" if months <= 1 else
                     ("worth a chase" if months <= HORIZON_MONTHS else "stop chasing, monitor")])
    show.table(rows, headers=["fault rate", "wrong / month", "harm / month", "cost of the chase",
                              "months to pay back", "decision if no guard is possible"])
    break_even = CHASE_DAYS * DAY_RATE / (MONTHLY_RUNS * HARM_PER_WRONG_QUOTE * HORIZON_MONTHS)
    show.value("break-even, no guard", f"1 in {1 / break_even:.0f}: a rarer fault does not pay back "
               f"the chase within {HORIZON_MONTHS} months")
    # With the guard live, a chase can only save what the guard still costs: the
    # second runs, and the hand-offs (valued here like a wrong quote).
    left = second_run * RUN_COST + to_staff * HARM_PER_WRONG_QUOTE
    show.value("with the guard live", f"the fault still costs ${left:.2f} a month, so the same chase takes "
               f"{CHASE_DAYS * DAY_RATE / left:.0f} months to pay back" if left else "the fault costs nothing")
    show.note("So guard first where you can, then work the sum out again with what is left. A chase "
              "still makes sense when the guard misses cases or cannot be built.")
    show.note("The money figures are invented for the arithmetic. Put in your own volume, harm and day rate.")
    # Second row: 119 clean replays only say that the rate ON THIS TAPE is under
    # about 1 in 40. A model slip of 0.3% (MODEL_SLIP) with a complete record
    # would stay hidden in 119 replays 0.997^119 = 70% of the time.
    show.table([
        ["the fault follows the failed tape", "an input is the cause", "stop running the model; fix the input"],
        [f"no fault in {n95} replays of that tape", "a missing input, or a rare slip",
         "widen the record first, then add runs"],
        ["code can tell bad output from good", "a guard is possible", "add it today; each catch is a record"],
        ["the harm is not money (safety)", "one is too many", "guard, and fail on any (lesson 7.3)"],
        ["rate below break-even, harm small", "the chase costs more", "note the accepted rate; alert on a rise"],
    ], headers=["what you see", "what it means", "what to do"])
    show.note("An accepted rate is a promise to watch it: lesson 11.4 turns it into an alert.")

    # ----------------------------------------------------------------- 10 --
    show.step("10. The same ideas in Claude's API and tools")
    show.table([
        ["the id of one API call", "request-id response header (Python: message._request_id);"],
        ["", "request_id in the body of an error"],
        ["the model that answered", "`model` in the response. With the `fallbacks` field (a beta)"],
        ["", "another model may answer: usage.iterations then holds a"],
        ["", "fallback_message entry"],
        ["why the reply ended", "stop_reason; on a refusal stop_details.category and"],
        ["", ".explanation; stop_details is null for other stop reasons"],
        ["the rules the call was held to", "anthropic-version and anthropic-beta request headers"],
        ["the same model as last week?", "every model id is a pinned snapshot with fixed weights; the"],
        ["", "serving side (router, safety classifiers, sampling logic)"],
        ["", "can change"],
        ["switch randomness off?", "no: temperature, top_p and top_k get a 400 on API version"],
        ["", "2026-10-21, and identical inputs may still differ"],
        ["Claude Code: full bodies", "OTEL_LOG_RAW_API_BODIES=file:<dir> writes request and response"],
        ["", "bodies and an index.jsonl with request_id and message_id"],
        ["Claude Code: refusals", "the claude_code.api_refusal event (model, request_id,"],
        ["", "has_category)"],
        ["Agent SDK: go on from a run", "session_id on the result message; resume=<id> adds to that"],
        ["", "session, with fork_session=True to a copy of it"],
    ], headers=["what the method needs", "where it is"])
    # Four details. The Claude Code export needs telemetry switched on first
    # (lesson 11.1), and its documentation gives v2.1.274 as the first version
    # that writes the index file. Neither resume nor fork repeats the recorded
    # turns: both start after them, with a new prompt. So they are not a replay
    # in the sense of step 5. A fork copies the conversation history, not
    # the files the agent changed, so the "environment" of a forked run is the
    # present one.
    # The SECOND call of the recorded run, rebuilt: the recorded system prompt
    # and tools, then the recorded exchange. (Step 5 sends the first call and
    # lets the model make its own tool call.) Note what is absent.
    exchange = failed["tool_exchanges"][0]
    messages = failed["request"]["messages"] + [
        {"role": "assistant", "content": [{"type": "tool_use", "id": exchange["tool_use_id"],
                                           "name": exchange["name"], "input": exchange["input"]}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": exchange["tool_use_id"],
                                      "content": exchange["result"]}]}]
    request = claude_request(messages, system=failed["request"]["system"], tools=failed["request"]["tools"],
                             max_tokens=failed["request"]["max_tokens"], effort="low",
                             model=failed["request"]["model"])
    show.value("second call, fields", ", ".join(sorted(request)) + " (no temperature, no seed)")
    show.data(request["messages"][1:], "the recorded exchange inside it")
    show.note("This is close to what was sent, not proof of it: the record kept no thinking blocks. "
              "Claude Sonnet 5.5 thinks by default, and inside a tool-use turn its thinking blocks must "
              "go back unchanged with the tool_use block. Record them, or this call cannot be rebuilt.")
    # A refusal as the Messages API returns it, rebuilt from one log row.
    row = next(r for r in new["refused"] if r["stop_details"]["category"] == "reasoning_extraction")
    show.note("RECORDED EXAMPLE (illustrative, not a measurement)")
    show.data({"id": "msg_EXAMPLE_NOT_REAL", "type": "message", "role": "assistant", "model": MODEL,
               "content": [], "stop_reason": row["stop_reason"], "stop_details": row["stop_details"],
               "usage": row["usage"]})
    show.say("""
        Raw request and response bodies hold whole conversations, so decide who
        may read them before you switch them on (lesson 11.2). The Claude Code
        documentation says that thinking content is always redacted in these
        bodies, inline or in files. A request rebuilt from the export is
        therefore not identical when earlier turns held thinking. When behaviour moves on a model id you
        did not change, the documentation names a serving-side update as the
        most likely cause: send support the request ids.
    """)

    # ----------------------------------------------------------------- 11 --
    show.step("11. What to measure in your own system")
    show.table([
        ["fault rate, with its denominator", seen["field"], "it sets every other number here"],
        ["runs needed to see it (95%)", seen["n95"], "before anyone writes 'cannot reproduce'"],
        ["reproduction on the failed tape", seen["tape"], "high: an input is the cause"],
        ["share of runs with a full record", seen["records"], "below 100%: widen logging first"],
        ["distinct chunk sets per identical question", seen["sets"], "more than 1: fix the order first"],
        ["refusal rate per release and category", seen["refusals"], "a jump after a release: ablate the diff"],
        ["guard catches per month", seen["guard"], "each catch is a recorded reproduction"],
    ], headers=["measure", "in this run", "what it tells you"])

    show.takeaways([
        f"A fault at 1 in {base} needs about {n95} runs to be seen with 95% confidence (3 / rate), "
        "and the same number of clean runs before you may say the rate has not got worse.",
        "Clean runs count only on a bench where the fault can happen. A replay from a clean "
        "tape, or a stub that never fails, produces a fix that is not there.",
        "Record every call: the exact request, the versions, every reply block and tool result, "
        "and the request id. Then "
        "replay with the failed run's tape: if the fault follows the tape, it is an input.",
        "A refusal is a stop_reason, not an error. Count it per release and per category, "
        "and find the trigger by ablating what the release changed.",
        "Make retrieval order deterministic before judging the model: one question should "
        "retrieve one set of chunks.",
        "When code can check the property, add the guard first. Chase the cause only if "
        "the harm left behind the guard is larger than the cost of the hunt.",
    ])

    # TRY THIS
    # --------
    # 1. Set STALE_READ to 0.004 and WORKING_RATE to 1 / 150. Read steps 1 to 3
    #    again: how many runs now? Find the new row 1 in 150 in step 9: what is
    #    the decision there, and what would one more day of chasing change?
    # 2. In data/02_run_records.json give the failed record's tool result the
    #    labour price 38.0. Which rows of the fingerprint table in step 4 and of
    #    the replay table in step 5 change, and what does step 5 conclude now?
    # 3. Add "battery_warranty" to TRIGGERS. Leave-one-out no longer shows a
    #    cold arm: why? Does the bisect still name a trigger, and is it the
    #    only one?
    # 4. In step 8, give chunk p-07 the id p-00 in data/02_policy_chunks.json
    #    (and in "needed_chunk"). The second retriever now always succeeds. Was
    #    it fixed, or is it lucky?


if __name__ == "__main__":
    run_lesson(main)
