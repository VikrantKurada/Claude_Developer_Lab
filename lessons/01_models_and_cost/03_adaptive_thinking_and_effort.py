"""
Lesson 1.3: Adaptive thinking and effort - how hard the model works

WHAT YOU WILL LEARN
-------------------
* The two separate levers on every Claude request: WHICH model runs, and HOW
  HARD it works (thinking and effort).
* The exact request shape, and how to predict what a model does when a setting
  is left out or is not accepted.
* Why thinking is output: it costs tokens, takes time and shares max_tokens.
* How to read the symptoms of too little or too much effort, and when the
  problem is the model instead.
* Where the same lever is set in Claude Code, and which setting wins.
* How to pick the lowest effort that meets a quality bar and a p95 time limit
  together, and why max_tokens is the wrong tool for making replies faster.

WHY IT MATTERS
--------------
Effort is the simplest quality dial you have: one word in the request, no new
prompt, no new model. Set too low, the product stops early and hands back
unfinished work. Set too high, every request is slower and dearer, and the model
does extras nobody asked for. The defaults differ between models, so a team that
changes model and leaves effort out can change its cost and quality without
changing a line of code.

HOW TO RUN
----------
    python run.py 1.3                    local model (two small calls in step 5)
    python run.py 1.3 --offline          scripted, no model needed
    python run.py 1.3 --provider claude  step 5 makes two small real calls

WORDS USED
----------
thinking           Reasoning the model writes for itself before it answers. It
                   arrives as a "thinking" content block in front of the text.
adaptive thinking  The model decides, per request, whether to think and how much.
effort             A setting from low to max that tells the model how much work
                   to put into the whole reply.
effort sweep       Running the same tasks at each effort level and comparing.
p95                The time that 95 out of 100 replies stay within. It describes
                   the slow replies, which an average hides.
evaluation         A fixed set of tasks with a way to score the answers (module 7).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (ROOT, SetupError, chat, claude_request, current_provider,  # noqa: E402
                 estimate_tokens, pricing, run_lesson, show)

# SOURCES (product facts in step 7, read 2026-12-14):
# https://platform.claude.com/docs/en/build-with-claude/effort      effort, speed and number of tool calls
# https://platform.claude.com/docs/en/build-with-claude/thinking    thinking is output and counts toward max_tokens
# https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/reduce-latency
#                                                                   streaming; max_tokens as a hard cut-off

DATA = Path(__file__).resolve().parent / "data"
EFFORT_ORDER = ["low", "medium", "high", "xhigh", "max"]   # lowest to highest


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Step 2 helper: what will the API do with this request on this model?
# --------------------------------------------------------------------------- #
def predict(model: str, request: dict, table: dict) -> tuple[str, str]:
    """Return (outcome, rule) for a request, read from the per-model table in
    data/03_model_capabilities.json. Plain Python: nothing is sent anywhere."""
    rules = table["models"][model]

    # Pitfall: effort beside thinking, at the top level. It lives INSIDE
    # output_config (the same object that carries the structured-output format).
    if "effort" in request:
        return ("NOT THE DOCUMENTED SHAPE",
                'Write output_config={"effort": ...}. The Python SDK has no effort argument on '
                "messages.create(), so this fails with a TypeError before anything is sent.")

    thinking = request.get("thinking")                 # None = the field was not sent
    effort = request.get("output_config", {}).get("effort")
    if effort and not rules["effort_levels"]:
        return "ERROR", f"{model} has no effort parameter. Leave output_config.effort out for this model."
    if effort and effort not in rules["effort_levels"]:
        return "ERROR", f"{model} does not accept effort {effort!r}; it accepts {rules['effort_levels']}."
    # An omitted effort is not "no effort": the model's own default runs.
    running = effort or rules["default_effort"]

    kind = thinking["type"] if thinking else None
    if kind == "enabled":                              # the old fixed budget
        if rules["budget_tokens"] == "rejected":
            return "400 ERROR", 'budget_tokens is removed on this model. Send {"type": "adaptive"} and steer with effort.'
        thinking_on = True
    elif kind == "disabled":
        allowed = rules.get("thinking_disabled", "not in this table")
        if allowed == "rejected":
            return "400 ERROR", '{"type": "disabled"} is rejected on this model. Instead: ' + rules["off_switch"] + "."
        if allowed == "high_or_below" and running in ("xhigh", "max"):
            return "400 ERROR", f"Disabled thinking is accepted only at effort high or below; this request runs at {running}."
        if allowed == "not in this table":
            return "CHECK THE DOCS", "This table has no rule for disabled thinking on this model."
        thinking_on = False
    elif kind == "adaptive":
        if rules["budget_tokens"] == "required":
            return "CHECK THE DOCS", "This model's documented thinking form is enabled + budget_tokens."
        thinking_on = True
    elif kind == "between_tools":
        # Claude Sonnet 5.5's way to answer without thinking first. It takes
        # no other field (adding display, for example, is a 400).
        allowed = rules.get("between_tools")
        if allowed is None:
            return "CHECK THE DOCS", "This table has no rule for between_tools on this model."
        if len(thinking) > 1:
            return "400 ERROR", '{"type": "between_tools"} takes no other field.'
        if allowed == "high_or_below" and running in ("xhigh", "max"):
            return "400 ERROR", f"between_tools is accepted only at effort high or below; this request runs at {running}."
        thinking_on = False
    elif kind is not None:
        return "CHECK THE DOCS", f"This table has no rule for thinking type {kind!r}."
    else:
        # No thinking field at all: the model's own behaviour applies. The
        # newest models think adaptively; some older ones do not think at all.
        thinking_on = rules["thinking_when_omitted"] == "adaptive"

    parts = []
    if running:
        parts.append(f"effort {running}" + ("" if effort else " (the model default: none was sent)"))
    if not thinking_on:
        parts.append("no thinking before the answer" if kind == "between_tools" else "no thinking")
    else:
        mode = "thinking with a fixed budget" if kind == "enabled" else "adaptive thinking"
        display = (thinking or {}).get("display") or rules.get("display_default")
        shown = {"summarized": "display summarized: a readable summary",
                 "omitted": "display omitted: EMPTY thinking text"}.get(display, "see the docs for what is shown")
        parts.append(f"{mode}, {shown}")
    return "ACCEPTED", "; ".join(parts) + "."


# --------------------------------------------------------------------------- #
# Step 4 helper: thinking and the answer share one max_tokens
# --------------------------------------------------------------------------- #
def simulate_capped_reply(thinking_tokens: int, answer: str, max_tokens: int) -> list:
    """A scripted reply (offline form) showing what one cap does to a reply that
    thinks first. In this simulation the thinking is written first, so it is
    paid out of max_tokens first; the visible answer gets whatever is left."""
    left = max(0, max_tokens - thinking_tokens)
    fits = estimate_tokens(answer) <= left
    visible = answer if fits else answer[: left * 4]      # about 4 characters per token
    # The real usage never reports more output than max_tokens allowed.
    used = min(max_tokens, min(thinking_tokens, max_tokens) + estimate_tokens(visible))
    ending = {"stop_reason": "end_turn" if fits else "max_tokens",
              "usage": {"output_tokens": used,
                        "output_tokens_details": {"thinking_tokens": min(thinking_tokens, max_tokens)}}}
    if visible:          # this simulator adds no text block when thinking used the whole cap
        ending["text"] = visible
    return [
        # With display "omitted" (the default on the newest models, such as
        # Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5) the thinking block is still
        # there, but its text is an empty string. A real block also carries an
        # opaque `signature`, shortened here.
        {"type": "thinking", "thinking": "", "signature": "(opaque value, shortened)"},
        ending,
    ]


# --------------------------------------------------------------------------- #
# Step 6 helper: which effort setting wins in Claude Code
# --------------------------------------------------------------------------- #
def resolve_effort(*, env_var=None, frontmatter=None, session_pick=None, launch_flag=None,
                   settings_level=None, model_default="high", cap=None) -> tuple[str, str]:
    """Return (level, reason), following the order on the Claude Code model
    configuration page. The first source that is set wins. `model_default` is
    Claude Code's default for the model in use: "high" for claude-sonnet-5, the
    model the sample workspace selects."""
    if env_var:
        level, why = env_var, "the environment variable outranks every other source"
    elif frontmatter:
        # Not a rank of the session's own level: a skill or subagent with an
        # `effort` line runs at that level WHILE IT RUNS (a skill: until the end
        # of its turn), whatever the session is set to. The environment
        # variable beats it, and so can the way a subagent is invoked.
        level, why = frontmatter, "effort in the running subagent's frontmatter"
    elif session_pick:
        level, why = session_pick, "picked in the session (/effort or the /model picker)"
    elif launch_flag:
        level, why = launch_flag, "the --effort flag at launch"
    elif settings_level:
        level, why = settings_level, "effortLevel in a settings file"
    else:
        level, why = model_default, "nothing is set: the model's default"
    # A cap is applied last, to whatever won above: a higher level runs AT the cap.
    if cap and EFFORT_ORDER.index(level) > EFFORT_ORDER.index(cap):
        level, why = cap, why + f"; lowered to the cap ({cap})"
    return level, why


def read_frontmatter_effort(path: Path):
    """The `effort:` line in a subagent file's frontmatter, or None.
    Frontmatter is the block of `key: value` lines between two --- markers at
    the top of a markdown file; Claude Code reads a skill's or subagent's
    settings from it. A plain line scan is enough for this one key."""
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip() == "---":
            break
        if line.startswith("effort:"):
            return line.split(":", 1)[1].strip()
    return None


def main() -> None:
    show.title("Lesson 1.3: Adaptive thinking and effort")
    table = load_json(DATA / "03_model_capabilities.json")
    sweep = load_json(DATA / "03_effort_sweep.json")
    quote_task = sweep["tasks"][0]           # a small price calculation with a rule that is easy to miss

    # ------------------------------------------------------------------ 1 --
    show.step("1. Two levers, one request")
    # LEVER 1, `model`: what the system can know and do, and the price per token.
    # LEVER 2, thinking + effort: how hard that model works on THIS request.
    # They combine. A larger model at low effort and a smaller model at high
    # effort are both real options, and only a test on your tasks ranks them
    # (lesson 1.4 picks the model; this lesson is about the second lever).
    show.say("""
        Lever 1 is the model: what the system can know and do, and the price per
        token. Lever 2 is thinking and effort: how hard that model works on this
        one request. The request below sets both.
    """)
    # claude_request() builds the exact arguments that would go to the SDK's
    # client.messages.create(), from the same options chat() takes. Nothing is sent.
    request = claude_request(
        [{"role": "user", "content": quote_task["prompt"]}],
        model="claude-haiku-5-5",
        # max_tokens caps ALL output of this reply: thinking plus visible text.
        # Size it for both (step 4 shows what happens when you do not).
        max_tokens=4096,
        # thinking=True is the lab's shorthand. It becomes
        #   thinking={"type": "adaptive", "display": "summarized"}
        # "adaptive": the model decides whether to think and how much. It
        #   replaces the old fixed budget, {"type": "enabled", "budget_tokens": N}.
        #   Current models reject that form with a 400 error; it is deprecated
        #   on the 4.6 generation and still the only form on Claude Haiku 4.5.
        # "display": what you get to SEE. The default on the newest models
        #   (Claude Opus 5.5, Sonnet 5.5, Haiku 5.5, Fable and others; it was
        #   "summarized" on the 4.6 generation) is "omitted": the thinking block
        #   arrives with empty text. "summarized" returns a readable summary.
        #   The raw reasoning is never returned.
        #   Display changes visibility only: the thinking happens, and is
        #   billed, the same either way.
        thinking=True,
        # effort becomes output_config={"effort": "low"}: INSIDE output_config,
        # not at the top level. It governs every output token: thinking, tool
        # calls and their arguments, and text. Lower effort also means fewer,
        # terser tool calls. It is a behavioural signal, not a token budget:
        # at low effort the model still thinks on a hard enough problem.
        effort="low",
    )
    show.data(request, "The request (built only, nothing is sent)")
    show.say("""
        The levels are low, medium, high, xhigh and max. If you leave effort out,
        the model's own default runs, and defaults differ: medium on Claude Opus 5.5
        and Claude Haiku 5.5, high on the other models that support effort.
    """)
    # Cost note for lesson 1.7: changing top-level effort or thinking between the
    # requests of one conversation can invalidate the prompt cache. Choose a
    # level per route (per kind of request) and keep it constant inside a
    # conversation. Some models accept a cache-preserving per-message effort
    # change as a beta feature: check the effort page before relying on it.

    # ------------------------------------------------------------------ 2 --
    show.step("2. Prediction game: what will the API do?")
    # The rules differ per model, and a request that worked on one model can be
    # rejected on the next. Cover the "outcome" line with your hand, guess, then
    # read it. The answers come from the table in data/03_model_capabilities.json.
    cases = [
        ("claude-opus-5-5", {"thinking": {"type": "disabled"}}),
        ("claude-opus-5-5", {}),                                    # nothing set at all
        ("claude-sonnet-5-5", {}),                                  # the same omission, another model
        ("claude-sonnet-5-5", {"thinking": {"type": "enabled", "budget_tokens": 8000}}),
        ("claude-haiku-5-5", {"thinking": {"type": "disabled"}, "output_config": {"effort": "xhigh"}}),
        ("claude-haiku-4-5", {"output_config": {"effort": "low"}}),  # a previous-generation model
        ("claude-opus-5-5", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}),
        ("claude-opus-5-5", {"thinking": {"type": "adaptive"}, "effort": "high"}),
    ]
    for number, (model, fields) in enumerate(cases, 1):
        outcome, rule = predict(model, fields, table)
        print(f"\n  Case {number}: {model}")
        print(f"    sends:   {json.dumps(fields) if fields else '(no thinking field, no effort)'}")
        print(f"    outcome: {outcome}")
        show.note(rule)
    print()
    show.say("""
        Cases 2 and 3 are the quiet trap: the same code, with effort left out, runs
        at medium on one model and at high on the other. Set effort explicitly.
    """)

    # ------------------------------------------------------------------ 3 --
    show.step("3. An effort sweep: where does more effort pay?")
    # An effort sweep runs the SAME requests at each level and compares result,
    # tokens, cost and time. Everything except output_config.effort stays
    # identical, or you are measuring something else.
    # The numbers below are RECORDED EXAMPLES from data/03_effort_sweep.json,
    # written by hand to show the two shapes a sweep can have. They are the same
    # on every back end. Real numbers come only from your own tasks.
    show.note("Recorded examples: illustrative, not a measurement of any model.")
    for task in sweep["tasks"]:
        rows, results = [], []
        for run in task["runs"]:
            usage = run["usage"]
            # A crude check: is the expected value in the text? A real
            # evaluation scores more carefully (lesson 7.1).
            correct = task["expected"] in run["text"]
            results.append(correct)
            # output_tokens is everything the model wrote, thinking INCLUDED.
            # Where the response carries it, output_tokens_details.thinking_tokens
            # says how much of that was thinking. Thinking is billed at the
            # output price even when its text is not returned to you.
            thinking_tokens = usage.get("output_tokens_details", {}).get("thinking_tokens", 0)
            # cost_of_usage turns token counts into dollars with the price table in
            # lab/pricing.py. One call costs a fraction of a cent, so the table
            # shows the cost of 1000 calls, which is easier to compare.
            cost = pricing.cost_of_usage(sweep["model"], usage) * 1000
            rows.append([run["effort"], "yes" if correct else "NO", thinking_tokens,
                         usage["output_tokens"], f"${cost:.2f}", run["seconds"]])
        print(f"\n  Task: {task['name']} ({task['kind']})")
        show.table(rows, ["effort", "correct", "thinking tok", "output tok", "per 1000 calls", "seconds"])
        # STEEP: a higher level bought a correct answer, so it earns its cost.
        # FLAT: every level gives the same result, so the lowest one is enough.
        shape = "FLAT: every level gives the same result; use the lowest" \
            if len(set(results)) == 1 else "STEEP: a higher level bought the right answer"
        show.value("curve", shape)
    print()
    # Higher effort tends to pay on coding and long, multi-step agentic work.
    # Classification, chat and other simple, high-volume routes often do well at
    # low. Even hard work is not guaranteed to gain: only a sweep on your own
    # tasks says which kind of curve you have. Notice also that
    # "high" bought nothing over "medium" on the quote: past the point where the
    # answer is right, more effort is only more cost.
    show.say("How to read what you see in a product, and what to change:")
    symptoms = [
        ("It stops early, leaves work unfinished or skips a check",
         "effort too low: raise ONE level and re-run the evaluation"),
        ("It is slow, overthinks or adds extras nobody asked for",
         "effort too high: lower ONE level and re-run the evaluation"),
        ("More effort did not fix it",
         "capability: change the model, then reset effort to ITS default"),
        ("The replies are too long",
         "not an effort problem: ask for the length you want in the prompt"),
    ]
    for what_you_see, reading in symptoms:
        print(f"  {what_you_see}")
        print(f"      -> {reading}")
    print()
    # Why "reset to its default" after a model change: the level NAMES are the
    # same on every model, but the amount of work behind a name is not. A level
    # tuned on one model is a guess on the next. Start from the new model's
    # default and sweep again, one level at a time, against the same evaluation.
    # Effort does not change what the model knows: if it lacks the capability
    # (or the information), no level will supply it.

    # ------------------------------------------------------------------ 4 --
    show.step("4. The truncation trap: thinking shares max_tokens")
    # Thinking counts toward max_tokens even when its text is not returned:
    # max_tokens is a hard limit on thinking plus text. With adaptive thinking
    # the amount varies per request, so a cap sized for the visible answer alone
    # will sometimes be spent on thinking, and the answer is cut off.
    # This step uses a small SIMULATOR (simulate_capped_reply above), played
    # back by the offline back end on every back end, so the effect is exact.
    show.note("Simulated: a reply that thinks for 520 tokens before answering.")
    answer = ("Labour is $81 after the member discount, parts are $80 and the e-bike fee of $15 "
              "applies because the parts are not under $50, so the total is $176.")
    for cap in (540, 2000):
        reply = chat(
            [{"role": "user", "content": quote_task["prompt"]}],
            max_tokens=cap,
            provider="offline",                       # force the scripted back end for this call
            offline=simulate_capped_reply(520, answer, cap),
        )
        show.reply(reply, label=f"max_tokens={cap}")
        # ALWAYS check stop_reason. "max_tokens" means the reply is incomplete,
        # and here the user sees half a sentence and none of the thinking that
        # used up the cap. The fix is a larger max_tokens or a lower effort.
        if reply.stop_reason == "max_tokens":
            thinking_spent = reply.usage["output_tokens_details"]["thinking_tokens"]
            show.note(f"Cut off: {thinking_spent} of the {cap} tokens went on thinking you cannot see.")
    print()

    # ------------------------------------------------------------------ 5 --
    show.step("5. Feel the lever")
    if current_provider() == "claude":
        # The real thing: the request from step 1, sent at two effort levels.
        # Claude Haiku 5.5 keeps this to a fraction of a cent.
        try:
            import anthropic      # only to name the error class below
        except ImportError:
            raise SetupError("The claude back end needs the SDK:  pip install anthropic") from None
        rows = []
        for level in ("low", "high"):
            try:
                reply = chat([{"role": "user", "content": quote_task["prompt"]}],
                             model="claude-haiku-5-5", max_tokens=4096, thinking=True, effort=level,
                             offline="The total is $176.")
            except anthropic.APIStatusError as error:
                # A 400 here is the kind of per-model rejection step 2 predicts.
                show.note(f"effort={level}: the API returned {error.status_code}: {error.message}")
                continue
            show.reply(reply, label=f"effort={level}")
            details = reply.usage.get("output_tokens_details") or {}
            rows.append([level, ", ".join(block["type"] for block in reply.content), reply.stop_reason,
                         details.get("thinking_tokens", "not reported"),
                         reply.usage.get("output_tokens"), f"{reply.seconds:.1f}"])
        show.table(rows, ["effort", "blocks", "stop_reason", "thinking tok", "output tok", "seconds"])
        show.say("Two calls are an anecdote, not a sweep. Decide a level on an evaluation.")
    else:
        # Effort (output_config.effort) and adaptive thinking are Claude API
        # settings; the local back end sends neither. What you CAN feel locally is the
        # price of reasoning itself. Ask for the answer only, then ask for the
        # working, and compare tokens and time. This is an ANALOGY for the
        # lever, not the lever: here the prompt asks for more words; on Claude,
        # effort changes how much work the model chooses to do by itself.
        show.note("Effort and adaptive thinking are Claude API settings, not sent here. Below: an analogy.")
        styles = [
            ("answer only", "Reply with the final total only, like this: $123.", 60, "$176"),
            ("step by step", "Work through the rules one at a time, then give the final total on the last line.", 500,
             "Labour: 2 hours x $45 = $90. The member discount is 10% off labour only: $90 - $9 = $81.\n"
             "Parts: $48 + $32 = $80. Parts get no discount.\n"
             "E-bike fee: the parts total is $80, which is not under $50, so the $15 fee applies.\n"
             "Total: $81 + $80 + $15 = $176"),
        ]
        rows = []
        for name, instruction, cap, scripted in styles:
            reply = chat([{"role": "user", "content": quote_task["prompt"] + "\n\n" + instruction}],
                         max_tokens=cap, offline=scripted)
            show.reply(reply, label=name)
            # The same check as step 4: a reply that hit the cap is incomplete.
            if reply.stop_reason == "max_tokens":
                show.note(f"{name}: cut off at max_tokens={cap}, so the total may be missing.")
            # A small model may get this wrong either way, or ignore "only".
            # The lesson just reports what it did.
            correct = "yes" if quote_task["expected"] in reply.text else "no"
            rows.append([name, correct, reply.usage.get("output_tokens", 0), f"{reply.seconds:.1f}"])
        show.table(rows, ["style", "has 176", "output tokens", "seconds"])
        show.say("""
            Writing out the reasoning costs more output tokens, and usually more time.
            Whether it also buys a better answer depends on the task and the model,
            which is why you measure with a sweep instead of guessing.
        """)
        show.data({
            "content": [
                {"type": "thinking", "signature": "(opaque value, shortened)",
                 "thinking": "Discount is on labour only. Parts are 80, not under 50, so the fee applies."},
                {"type": "text", "text": "The total is $176."},
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 118, "output_tokens": 251,
                      "output_tokens_details": {"thinking_tokens": 228}},
        }, "RECORDED EXAMPLE of a Claude response to the step 1 request (illustrative, not a measurement)")
        # Read it block by block: a thinking block (a summary, because the
        # request asked for display "summarized"), then the text. The thinking
        # block must be sent back unchanged in a tool loop (lesson 2.2).

    # ------------------------------------------------------------------ 6 --
    show.step("6. The same lever in Claude Code: which setting wins?")
    # Claude Code sends effort for you, and there are several places to set it:
    #   CLAUDE_CODE_EFFORT_LEVEL   an environment variable
    #   /effort, the /model picker a pick inside the session
    #   --effort                   a flag when you launch
    #   effortLevel                a key in a settings file (low to xhigh; "max"
    #                              is not accepted there), or a level saved per
    #                              model under modelSettings
    #   effort:                    frontmatter of a skill or subagent file
    # resolve_effort() above applies the documented order. The inputs are read
    # from the sample workspace; nothing here starts Claude Code.
    claude_dir = ROOT / "sample_workspace" / ".claude"
    project_file, local_file = claude_dir / "settings.json", claude_dir / "settings.local.json"
    project_level = load_json(project_file).get("effortLevel") if project_file.exists() else None
    local_level = load_json(local_file).get("effortLevel") if local_file.exists() else None
    # The local file outranks the project file (lesson 6.3 covers all the scopes).
    settings_level = local_level or project_level
    agent_level = read_frontmatter_effort(claude_dir / "agents" / "log-investigator.md")
    show.value("settings.json", f"effortLevel = {project_level}")
    show.value("settings.local.json", f"effortLevel = {local_level}  (outranks the project file)")
    show.value("log-investigator.md", f"effort: {agent_level}  (subagent frontmatter)")
    scenarios = [
        ("Open the workspace, set nothing else", {}),
        ("Launch with --effort high", {"launch_flag": "high"}),
        ("...then type /effort xhigh", {"launch_flag": "high", "session_pick": "xhigh"}),
        ("...with CLAUDE_CODE_EFFORT_LEVEL=medium", {"launch_flag": "high", "session_pick": "xhigh", "env_var": "medium"}),
        ("The subagent runs in an xhigh session", {"session_pick": "xhigh", "frontmatter": agent_level}),
        ("Managed maxEffortLevel=medium, --effort xhigh", {"launch_flag": "xhigh", "cap": "medium"}),
        ("No effortLevel in any settings file, nothing else set", {"settings_level": None}),
    ]
    print()
    for name, sources in scenarios:
        level, why = resolve_effort(**{"settings_level": settings_level, **sources})
        print(f"  {name}")
        print(f"      -> runs at {level}: {why}")
    # Details worth knowing before you debug a "why is it slow" report:
    # * Claude Code's own default per model is not always the API default: for
    #   example Claude Code runs Claude Sonnet 5.5 and Claude Fable 5.2 at
    #   medium, where the API default is high. Check the model configuration
    #   page for the model you run.
    # * A maxEffortLevel cap limits every source above, including the
    #   environment variable and frontmatter. Any settings file may set one
    #   (the lowest cap wins); to bind a whole organisation it is deployed in
    #   managed settings (lesson 6.3).
    # * "max" lasts for the current session only, unless it comes from the
    #   environment variable.
    # * Setting the environment variable to "auto" or "unset" makes Claude Code
    #   send no effort at all, so the API default of step 1 applies.
    # * A top-level effortLevel in the USER settings file is ignored for the
    #   newest models; project, local and managed files are honoured.

    # ------------------------------------------------------------------ 7 --
    show.step("7. Choose effort against two limits: quality and p95 seconds")
    # Step 3 asked "does a higher level pay?". A product also has a time limit:
    # "95 out of 100 replies must arrive within N seconds" (the p95). So the
    # choice is the LOWEST level that meets BOTH limits at once. The data are
    # RECORDED EXAMPLES in data/03_effort_latency.json: ten runs of each task at
    # each level, as [seconds, output_tokens, correct]. Made up, not measured.
    latency = load_json(DATA / "03_effort_latency.json")
    show.note("Recorded examples: ten runs per row, illustrative, not a measurement of any model. "
              "Ten runs are enough to show the method, far too few to settle a real choice: "
              "the p95 of ten runs is simply the slowest one.")

    def p95(values: list) -> float:
        """Nearest-rank p95: the value 95 percent of runs do not exceed. With only
        ten runs this is the slowest one; with real traffic use hundreds of runs."""
        ordered = sorted(values)
        return ordered[max(0, -(-95 * len(ordered) // 100) - 1)]

    cells = {}      # (task, level) -> (pass rate, p95 seconds)
    rows = []
    for task, levels in latency["tasks"].items():
        for level, runs in levels.items():
            passed = sum(run[2] for run in runs) / len(runs)
            cells[(task, level)] = (passed, p95([run[0] for run in runs]))
            rows.append([task, level, f"{passed:.0%}", f"{cells[(task, level)][1]:.1f}",
                         round(sum(run[1] for run in runs) / len(runs))])
    show.table(rows, ["task", "effort", "passes", "p95 seconds", "avg output tok"])
    # Why seconds grow: the model writes its output one token after another, and
    # thinking tokens are output tokens, so every thinking token adds writing time.
    # (In this made-up data: a bit under half a second before writing starts, then
    # about 140 tokens per second on average.) That is why the seconds column
    # follows the token column, not the level name.

    def choose(task: str, bar: float, limit: float) -> str:
        """Lowest recorded level with pass rate >= bar AND p95 <= limit, else a reason."""
        for level in EFFORT_ORDER:
            if (task, level) in cells and cells[(task, level)][0] >= bar and cells[(task, level)][1] <= limit:
                return level
        return "none: no recorded level meets both"

    for limit in (6.0, 3.0):
        print(f"\n  Limits: at least 90% pass and p95 within {limit:.0f} seconds")
        for task in latency["tasks"]:
            show.value(task, choose(task, 0.9, limit))
    # On the quote, low is fast enough but wrong, and medium is right but too slow.
    # STREAMING (showing the text while it is written, lesson 2.3) does not rescue a
    # limit on the total time: the last word arrives no sooner. It helps when the
    # limit that matters to the user is the wait for the FIRST words.
    show.note("On a flat curve (ticket category) the lowest level is both the fastest and good enough. "
              "When no level meets both limits, effort alone is not the fix: ask for less work per "
              "reply or test a faster model. Streaming shows the first words sooner but does not "
              "shorten the total (lesson 14.4).")

    # max_tokens is a BACKSTOP. It stops a runaway reply, but it does so by cutting
    # a reply that was still thinking or writing (step 4), so it trades time for
    # broken answers. The documentation calls it a blunt technique, best kept for
    # short replies whose answer comes right at the beginning; a model that thinks
    # first does not write its answer at the beginning.
    # Estimate: a cut run ends at the cap, taking time in proportion to its
    # tokens (an approximation; it ignores the short wait before writing starts).
    quote_high = latency["tasks"]["repair quote"]["high"]
    print()
    show.say("""
        Could a small max_tokens do the job instead? Below are the ten repair quote runs
        at high effort again, with the time ESTIMATED for three different caps.
    """)
    rows = []
    for cap in (600, 1000, 4096):
        seconds = [run[0] * min(1.0, cap / run[1]) for run in quote_high]
        cut = sum(1 for run in quote_high if run[1] > cap)
        whole = sum(1 for run in quote_high if run[1] <= cap and run[2])
        rows.append([cap, f"{p95(seconds):.1f}", f"{cut} of 10", f"{whole} of 10"])
    show.table(rows, ["max_tokens", "est. p95 seconds", "cut off", "complete and right"])
    show.say("""
        A small cap lowers the p95 only by cutting answers. Set max_tokens large enough
        for thinking plus text (step 4) and control time with the effort level.
    """)
    # Where this lesson stops: lesson 14.4 builds the whole latency budget (queueing,
    # first token, tool round trips). Lower effort also tends to mean fewer tool
    # calls, and so less tool output in the context window (lesson 3.1 counts
    # that); lesson 14.2 compares effort with switching model. Lesson 11.1 records
    # thinking tokens and effort on a trace (the record of one run); lesson 11.2
    # decides which content may be stored at all.
    show.note("Related: lesson 3.1 (tool output fills the window), 11.1 (thinking tokens on a trace), "
              "11.2 (what content you may store), 14.2 (effort or a different model), "
              "14.4 (the full latency budget).")

    show.takeaways([
        "Model sets what the system can know and do; effort sets how hard it works on "
        "each request. They are separate levers and they combine.",
        'The shape is thinking={"type": "adaptive"} plus output_config={"effort": ...}. '
        "Check the per-model rules before you send: defaults and accepted settings differ.",
        "Thinking is output: it is billed, it takes time and it shares max_tokens, even "
        "when its text is not shown. Check stop_reason.",
        "Start at the model's default, move one level at a time, and let an evaluation "
        "decide. After a model change, go back to the new default.",
        "If more effort does not fix it, the problem is capability: change the model.",
        "Choose the lowest effort that meets the quality bar AND the p95 time limit; "
        "max_tokens is a backstop: it saves time only by cutting replies short.",
    ])

    # TRY THIS
    # --------
    # 1. In step 2, change the model of case 1 to "claude-haiku-5-5" or
    #    "claude-opus-4-8" and predict the outcome before you run it.
    # 2. In step 4, change the caps to (400, 700). Which one still cuts the
    #    answer, and what does the user see when thinking alone exceeds the cap?
    # 3. In step 6, add a scenario with env_var="max" and cap="high".
    # 4. Edit data/03_effort_sweep.json so the quote is already right at low.
    #    The curve label turns FLAT: now the cheapest level is the right one.


if __name__ == "__main__":
    run_lesson(main)
