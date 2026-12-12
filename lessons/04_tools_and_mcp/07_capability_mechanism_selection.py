"""
Lesson 4.7: Built-in tool, custom tool, Skill or MCP server - choosing the mechanism

WHAT YOU WILL LEARN
-------------------
* The four ways to give an agent a new capability and what each one really is:
  a built-in tool, a custom tool, an Agent Skill and an MCP server.
* Three questions that decide between them: WHERE must the capability run, WHO
  keeps it working, and HOW does Claude find it and call it.
* What each one costs in context (the window is one budget, lesson 1.1), and
  why Skills scale with relevance while tools scale with count.
* Why the place the agent runs (the "surface") can settle the answer before
  your preference does, how the mechanisms combine, and the one thing none of
  them can do: guarantee that a rule holds.

WHY IT MATTERS
--------------
This choice is made early, on a whiteboard, and it is expensive to undo. One
team hand-writes and maintains twelve tool schemas for a ticket tracker whose
vendor already ships a maintained server. Another wraps one private function
in a server that now has to be deployed, authenticated and monitored. A third
writes its refund procedure into a tool description, where it is paid for on
every request and is still only advice. All three demos work. All three are
the wrong mechanism, and you can see it before any code exists by asking the
three questions above.

HOW TO RUN
----------
    python run.py 4.7                    steps 5 and 7 are answered by your local model
    python run.py 4.7 --offline          scripted replies, same output every run
    python run.py 4.7 --provider claude  steps 5 and 7 on Claude; step 3 offers one live request

WORDS USED
----------
capability    something the agent can do or know beyond producing text from
              its training: look up a part, run code, follow the house template
mechanism     the packaging that delivers a capability to the model
built-in tool a tool Anthropic defines; you switch it on by naming its type
custom tool   a function in YOUR application, described to the model with a
              name, a description and an input schema that you write
Skill         a folder with a SKILL.md file: written instructions plus optional
              reference files and scripts, loaded only when a task needs them
MCP server    a separate program that offers tools (and data and prompts) to
              any application that speaks the Model Context Protocol
surface       where the agent runs: your own loop on the Messages API, Claude
              Code, the Agent SDK or Managed Agents
harness       the code around the model that runs tools and applies limits
hook          code the harness runs at a fixed point, whatever the model says
"""

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import (  # noqa: E402
    ROOT, Script, chat, claude_request, current_provider, estimate_tokens,
    run_agent, run_lesson, show,
)
from lab.mcp_mini import ProtocolError, StdioClient, TransportError, tools_to_claude  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"            # this lesson's files start with 07_
WORKSPACE = ROOT / "sample_workspace"                      # the pretend team repository (read-only)
SKILLS_DIR = WORKSPACE / ".claude" / "skills"              # where Claude Code looks for project Skills
MINI_SERVER = ROOT / "mcp_servers" / "workshop_mini_server.py"   # the MCP server from lesson 4.5
OUTPUT = ROOT / ".lab_output" / "07_capability_mechanism"  # anything this lesson writes goes here


def labelled(label: str, text: str) -> None:
    """Print `label: text`, wrapped, with continuation lines lined up under the text."""
    print(textwrap.fill(text, show.WIDTH, initial_indent=f"  {label + ':':<13}", subsequent_indent=" " * 15,
                        break_long_words=False, break_on_hyphens=False))


# --------------------------------------------------------------------------- #
# Step 1: the four mechanisms, described by the same seven properties
# --------------------------------------------------------------------------- #
# After the display name, the first three properties (runs, kept_by, found_by)
# answer the three questions. Read each entry as one row of a comparison table;
# the comment above it says which lesson shows the mechanism at work.
MECHANISMS = {
    # BUILT-IN TOOL. Anthropic wrote the tool. There are two kinds (lesson 4.3):
    #   server-executed  web search, web fetch, code execution, tool search.
    #                    Anthropic runs them during the API call; the reply
    #                    already contains the result.
    #   client-executed  bash, text editor, memory. Anthropic fixed the name
    #                    and the input schema (you cannot edit them), but YOUR
    #                    harness carries out each call. Computer use is usually
    #                    in this group too: you run the desktop it controls
    #                    (the API reference also mentions an Anthropic-hosted
    #                    option).
    # Either way there is nothing to design, and nothing you can redesign.
    "built_in_tool": {
        "name": "built-in tool",
        "runs": "Anthropic, or your loop",
        "kept_by": "Anthropic",
        "found_by": "a type string",
        "called": "Server tools run inside the API call and the reply already holds the result. "
                  "Client tools come back as a tool_use block that your harness carries out.",
        "context": "You write no definition, though a declared tool still counts toward input "
                   "tokens. What it RETURNS (search results, command output) fills the window too.",
        "good_for": "Information newer than the model's training data (web search). Running code "
                    "in a sandbox you do not want to host (code execution).",
        "limits": "Only what exists. You cannot change its behaviour, and some platforms do not "
                  "offer every tool (step 8).",
    },
    # CUSTOM TOOL. Lessons 4.1 to 4.4: you write the name, the description and
    # the input schema, and a function in your own process does the work. You
    # control every word the model reads about it, which is why the calls you
    # tune hardest belong here. The price: it exists in ONE application. A
    # second application needs a second integration.
    "custom_tool": {
        "name": "custom tool",
        "runs": "your application",
        "kept_by": "your team",
        "found_by": "a schema you send",
        "called": "Claude returns a tool_use block, your code runs the function and sends a "
                  "tool_result back (lesson 2.2).",
        "context": "The whole definition travels with every request and sits in the window on "
                   "every turn, used or not (unless deferred, lesson 4.4).",
        "good_for": "Logic that belongs to one application. Calls where the description must be "
                    "tuned word by word, or that need an approval gate (lesson 4.3).",
        "limits": "Lives in one code base. Three applications that need it means three "
                  "integrations to keep in step.",
    },
    # SKILL. Lesson 6.6 shows how to write one. A Skill is know-how in a folder:
    # SKILL.md starts with a name and a description, then gives instructions;
    # reference files and scripts may sit beside it. It is NOT a function. Claude
    # is not "calling" anything: it reads the file when the description matches
    # the request, then uses whatever tools it already has to follow the steps.
    "skill": {
        "name": "Skill",
        "runs": "the agent's file system",
        "kept_by": "the procedure's owner",
        "found_by": "description match",
        "called": "Not called. Claude reads SKILL.md when the request matches the description, "
                  "then follows it with the tools it already has. Bundled scripts are run, not read.",
        "context": "Name and description always (about 100 tokens per Skill, says the "
                   "documentation). The body only once triggered. Other files only if a step reads them.",
        "good_for": "Procedures, house style, templates, checklists, a validation script. "
                    "Knowledge that the person who owns the process can edit as text.",
        "limits": "No managed connection and no memory between runs. A bundled script can reach "
                  "the network only where the runtime allows it (Claude Code yes, the API sandbox "
                  "no). Needs files and code execution. It is guidance: the model can skip a step.",
    },
    # MCP SERVER. Lessons 4.5 (local, stdio) and 4.6 (remote, HTTP). The
    # capability lives in a separate program that any MCP client can connect to.
    # The client ASKS the server what it offers (tools/list), so the application
    # holds no schema of its own. Define once, use from many applications. (A
    # server can also offer resources and prompts; this lesson is about tools.)
    "mcp_server": {
        "name": "MCP server",
        "runs": "its own process/service",
        "kept_by": "system owner or vendor",
        "found_by": "listed on connect",
        "called": "The application's MCP client sends tools/call to the server and passes the "
                  "result to Claude. Claude Code names each tool mcp__<server>__<tool>.",
        "context": "Every connected server adds its tool definitions unless they are deferred. "
                   "Claude Code defers them by default (tool search): only tool names and server "
                   "instructions load at the start.",
        "good_for": "A system that several applications or agents use. An integration its owner "
                    "or vendor already maintains as a server.",
        "limits": "One more program to run, authenticate, version and trust. The API-side "
                  "connector reaches only remote HTTP servers and only their tools.",
    },
}


# --------------------------------------------------------------------------- #
# Step 2: one capability ("price a repair") as three different artefacts
# --------------------------------------------------------------------------- #
# Artefact A, a CUSTOM TOOL. Everything about it is in this file: the definition
# the model reads and the function that runs. The rates below are copied from
# the workshop's pricing rules. That is the trade-off in one line: as a custom
# tool, the pricing rules are CODE that an engineer on this team must change and
# release; as a Skill (artefact B) they are a text file the workshop manager can edit.
LABOUR_CENTS_PER_HOUR = 6000
TAX_PERCENT = 20

ESTIMATE_TOOL = {
    "name": "estimate_repair",
    # A description says what the tool does AND when to call it (lesson 4.1).
    "description": "Work out the price of a bicycle repair from the labour minutes and the total "
                   "price of the parts. Returns net, tax and total in cents. Call it whenever a "
                   "customer asks what a repair will cost. Do not do this arithmetic yourself.",
    "input_schema": {
        "type": "object",
        "properties": {
            "labour_minutes": {"type": "integer", "description": "Minutes of workshop labour, e.g. 45."},
            "parts_cents": {"type": "integer", "description": "Total price of all parts in cents, e.g. 1850."},
        },
        "required": ["labour_minutes", "parts_cents"],
        "additionalProperties": False,
    },
}


def estimate_repair(labour_minutes: int, parts_cents: int) -> dict:
    """The handler behind ESTIMATE_TOOL: plain code in this process, exact every time."""
    net = (labour_minutes * LABOUR_CENTS_PER_HOUR + 30) // 60 + parts_cents    # labour rounded half up
    tax = (net * TAX_PERCENT + 50) // 100                                     # tax rounded half up
    return {"net_cents": net, "tax_cents": tax, "total_cents": net + tax}


def read_skill(folder: Path) -> dict:
    """Artefact B, a SKILL: read one Skill folder into {name, meta, body, folder}.

    SKILL.md starts with FRONTMATTER: a block of `key: value` lines between two
    `---` lines. The API's Skill format requires `name` and `description`;
    Claude Code is more lenient (`name` defaults to the folder name, and the
    description is only recommended). Everything after the second `---` is the
    BODY: the instructions. (A real loader uses a YAML parser; the workspace
    files only need simple `key: value` lines.)"""
    text = (folder / "SKILL.md").read_text(encoding="utf-8")
    _, frontmatter, body = text.split("---", 2)
    meta = {}
    for line in frontmatter.splitlines():
        if ":" in line and not line.startswith((" ", "-")):     # skip list items under a key
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip().strip('"')
    return {"name": meta.get("name", folder.name), "meta": meta, "body": body.strip(), "folder": folder}


def discover_mcp_tools() -> tuple[dict, list[dict]]:
    """Artefact C, an MCP SERVER: start it, ask what it offers, shut it down.

    Nothing in this lesson file describes the workshop server's tools. The
    client learns them at connect time by asking `tools/list`. `StdioClient`
    starts the server as a child process and the `with` block stops it again."""
    try:
        with StdioClient(MINI_SERVER) as client:
            return client.server, client.request("tools/list")["tools"]
    except (TransportError, ProtocolError) as error:
        # A server that does not start is an ordinary operating problem of this
        # mechanism (a custom tool cannot "fail to connect"). Carry on without it.
        show.note(f"The MCP server could not be reached ({error}). Continuing without its tools.")
        return {}, []


# --------------------------------------------------------------------------- #
# Step 3: what you send to Claude for each mechanism (the Claude-only part)
# --------------------------------------------------------------------------- #
# Four requests that differ only in the fields shown. `extra={"claude": ...}`
# is how a lesson adds Claude-only request fields; `betas` lists beta features
# the request opts into. Type strings carry a date: they name a tool VERSION.
REQUEST_SHAPES = [
    # Built-in: a type and a name. No description, no schema: Anthropic owns both.
    ("built-in tool", "What is today's euro to yen exchange rate?",
     {"tools": [{"type": "web_search_20260209", "name": "web_search"}]}),
    # Custom: the full definition, written by you, sent on every request.
    ("custom tool", "What will 45 minutes of labour plus 18.50 of parts cost?",
     {"tools": [ESTIMATE_TOOL]}),
    # Skill: on the Messages API a Skill runs inside the code execution container,
    # so the request names the Skill in `container` AND switches code execution on.
    # "anthropic" Skills are the pre-built ones (pptx, xlsx, docx, pdf). Your own
    # are uploaded through the /v1/skills endpoints and listed here by their id.
    ("Skill", "Turn these quarterly figures into a spreadsheet with a totals row.",
     {"tools": [{"type": "code_execution_20260521", "name": "code_execution"}],
      "extra": {"claude": {"betas": ["code-execution-2025-08-25"],
                           "container": {"skills": [{"type": "anthropic", "skill_id": "xlsx",
                                                     "version": "latest"}]}}}}),
    # MCP server through the API-side connector: Anthropic connects to the server
    # for you. `mcp_servers` says where it is; the `mcp_toolset` entry in `tools`
    # says which of its tools are on. Here everything is off by default and one
    # tool is switched on: an ALLOWLIST, the way to take a broad server and
    # expose only what this application needs. (The address is a made-up example.)
    ("MCP server", "Is there an open ticket about the checkout page?",
     {"tools": [{"type": "mcp_toolset", "mcp_server_name": "tracker",
                 "default_config": {"enabled": False},
                 "configs": {"search_tickets": {"enabled": True}}}],
      "extra": {"claude": {"betas": ["mcp-client-2025-11-20"],
                           "mcp_servers": [{"type": "url", "url": "https://tracker.example.com/mcp",
                                            "name": "tracker"}]}}}),
]

# Who carries out the call, and what your loop sees. From the API documentation.
WHO_EXECUTES = [
    ["built-in (server)", "Anthropic", "server_tool_use + its result, in the reply"],
    ["custom tool", "your code", "tool_use; you answer with tool_result"],
    ["Skill (API)", "Anthropic's container", "code execution blocks; files as file ids"],
    ["MCP connector", "the remote server", "mcp_tool_use + mcp_tool_result, in the reply"],
]


def send_builtin_request(question: str, tools: list[dict]) -> None:
    """Send one built-in-tool request to Claude and show who did the work.
    Only called on the claude back end, after the learner has agreed."""
    import anthropic      # safe here: the claude back end cannot run without this package

    try:
        reply = chat([{"role": "user", "content": question}], tools=tools, max_tokens=1024,
                     offline="(never used: this call is only made on the claude back end)")
    except anthropic.APIError as error:
        # For example: the tool is not offered on this platform or for this account.
        show.note(f"Claude did not accept the request: {type(error).__name__}: {error}")
        return
    types = [block["type"] for block in reply.content]
    show.value("block types in reply", types)
    show.value("stop_reason", reply.stop_reason)
    show.value("input / output tokens",
               f"{reply.usage.get('input_tokens')} / {reply.usage.get('output_tokens')}")
    if "server_tool_use" in types:
        show.note("The search ran on Anthropic's side: the server_tool_use block and its result are "
                  "already in this reply, and your code executed nothing.")
    else:
        show.note("No server_tool_use block: Claude answered without searching this time.")
    # A stop_reason of "pause_turn" means the server-side work paused part-way:
    # send the conversation back unchanged and it continues (lesson 2.1).
    if reply.stop_reason == "pause_turn":
        show.note("pause_turn: a real application would now re-send the conversation to continue.")


# --------------------------------------------------------------------------- #
# Step 5: progressive disclosure, made visible with a miniature harness
# --------------------------------------------------------------------------- #
# TRY THIS 3 puts a vague sentence here to watch description matching fail,
# for example {"repair-estimate": "Helps with work."}.
DESCRIPTION_OVERRIDE: dict[str, str] = {}


def check_skill(meta: dict) -> list[str]:
    """Check a Skill's two required fields against the documented limits:
    name at most 64 characters of lowercase letters, digits and hyphens, without
    the reserved words; description not empty and at most 1,024 characters;
    no XML tags in either field."""
    problems = []
    name, description = meta.get("name", ""), meta.get("description", "")
    if not re.fullmatch(r"[a-z0-9-]{1,64}", name):
        problems.append("name must be 1-64 lowercase letters, digits or hyphens")
    if "anthropic" in name or "claude" in name:
        problems.append("name contains a reserved word")
    if not description:
        problems.append("description is empty")
    elif len(description) > 1024:
        problems.append("description is longer than 1,024 characters")
    # The name pattern above already rules out "<" and ">", so only the
    # description needs the tag test.
    if re.search(r"<[^>]+>", description):        # a rough test for an XML tag
        problems.append("description contains an XML tag")
    # The documentation asks for WHAT the Skill does and WHEN to use it. "When"
    # cannot be checked exactly; looking for the words is a rough heuristic.
    if "use when" not in description.lower():
        problems.append("does not say when to use it")
    return problems


def is_listed(skill: dict) -> bool:
    """Is this Skill's description shown to the model at all?
    In Claude Code, `disable-model-invocation: true` keeps a Skill out of the
    model's listing: only a person can start it, by typing its command."""
    return skill["meta"].get("disable-model-invocation") != "true"


def listing_line(skill: dict) -> str:
    """Level 1: the one line per Skill that is ALWAYS in context."""
    description = DESCRIPTION_OVERRIDE.get(skill["name"], skill["meta"].get("description", ""))
    return f"- {skill['name']}: {description}"


def harness_system_prompt(skills: list[dict]) -> str:
    """The system prompt of the miniature harness: rules plus the Skill listing.
    Note what is NOT here: no Skill body, no reference file, no script."""
    listing = "\n".join(listing_line(skill) for skill in skills)
    return (
        "You are the service-desk assistant of a bicycle workshop.\n"
        "You have skills: packaged instructions that you can load when a request needs them. "
        "Only their names and descriptions are listed below.\n"
        "If a request matches a skill, call the load_skill tool with that skill's name BEFORE "
        "you answer, then base your answer on the instructions it returns.\n"
        "If no skill matches, answer directly in one or two sentences and do not call the tool.\n"
        "This demo has no other tools. After loading a skill, describe in at most three "
        "sentences the steps you would take. Do not invent prices or results.\n\n"
        "Available skills:\n" + listing
    )


def load_skill_tool(skills: list[dict]) -> dict:
    """Level 2 on demand: one tool that returns a SKILL.md body.

    This tool is the lab's STAND-IN for what real products do. On the Messages
    API Claude reads SKILL.md with a shell command inside the code execution
    container; Claude Code has its own Skill tool. The principle is the same:
    the body enters the conversation only when the model asks for it."""
    return {
        "name": "load_skill",
        "description": "Load the full instructions of one skill from the list in the system prompt. "
                       "Call it when the user's request matches that skill's description, before "
                       "answering. Do not call it for anything else.",
        "input_schema": {
            "type": "object",
            "properties": {"name": {"type": "string", "enum": [skill["name"] for skill in skills],
                                    "description": "The skill's name, exactly as listed."}},
            "required": ["name"],
            "additionalProperties": False,
        },
    }


def ask_with_skills(question: str, skills: list[dict], offline: Script) -> tuple[list[str], str]:
    """Run one question through the harness. Returns (skills loaded, final answer)."""
    bodies = {skill["name"]: skill["body"] for skill in skills}

    def load_skill(name: str) -> str:
        if name not in bodies:
            # run_agent turns an exception into an error result the model can read.
            raise ValueError(f"No skill named {name!r}. Available: {', '.join(bodies)}")
        # The workspace Skill was written for Claude Code, which replaces
        # $ARGUMENTS with whatever the user typed after the Skill's command.
        # This mini harness has no command line, so it fills in a pointer instead.
        return bodies[name].replace("$ARGUMENTS", "the one named in the request")

    # run_agent is the lab's tool loop (lesson 2.2): send, run any tool the
    # model asks for, send the result back, stop when the model answers in text.
    # With trace on (the default) it prints every turn and its input_tokens.
    result = run_agent(
        question,
        tools=[load_skill_tool(skills)],
        handlers={"load_skill": load_skill},
        system=harness_system_prompt(skills),
        max_turns=3,            # load, answer, and one spare turn; never an endless loop
        max_tokens=300,
        offline=offline,
    )
    # Which Skills were really loaded? Only calls that named an existing Skill count
    # (a model can invent a name; the handler above answered that with an error).
    loaded = []
    for call in result.tool_calls:
        name = call["input"].get("name") if isinstance(call["input"], dict) else None
        if call["name"] == "load_skill" and isinstance(name, str) and name in bodies:
            loaded.append(name)
    return loaded, result.final_text


def run_bundled_script(skill: dict) -> None:
    """Level 3: a bundled script is RUN, and only its output enters the context."""
    script = skill["folder"] / "scripts" / "validate_estimate.py"
    reference = (skill["folder"] / "references" / "pricing-rules.md").read_text(encoding="utf-8")
    if "```json" not in reference or not script.exists():
        show.note("The sample Skill's script or example estimate was not found; skipping this part.")
        return
    # The reference file contains one example estimate. Save it and validate it.
    example = reference.split("```json", 1)[1].split("```", 1)[0].strip()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    estimate_file = OUTPUT / "estimate.json"
    estimate_file.write_text(example + "\n", encoding="utf-8")
    done = subprocess.run([sys.executable, str(script), str(estimate_file)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    output = (done.stdout or done.stderr).strip()
    show.value("script exit code", done.returncode)
    show.value("script output", output)
    source_tokens = estimate_tokens(script.read_text(encoding="utf-8"))
    show.value("tokens of its source", f"about {source_tokens} (never enter the context)")
    show.value("tokens of its output", f"about {estimate_tokens(output)} (all the model would see)")


# --------------------------------------------------------------------------- #
# Step 6: a recommender you can read - rules over explicit facts
# --------------------------------------------------------------------------- #
ENFORCEMENT = ("the agent software, not the model", "the team that owns the policy",
               "it is not found: it runs on every matching event")


def recommend(scenario: dict) -> dict:
    """Choose a mechanism from a scenario's facts. Returns the label, the rules
    that fired, the three answers per chosen mechanism, and notes.

    The rules are deliberately few and in plain sight. They are a checklist to
    argue with, not an oracle: change one and see which scenarios move."""
    facts, surface = set(scenario["facts"]), scenario["surface"]
    fired, picks, notes = [], [], []

    # R1 comes first and ends the discussion. "Must always happen" is not a
    # capability the model may choose to use. It is ENFORCEMENT, and belongs in
    # code that runs whatever the model decides (lessons 5.5 and 6.5). A Skill
    # or a tool description can only ask.
    if "must_always_happen" in facts:
        fired.append("R1 must hold on every run -> enforcement, not something the model chooses to use")
        return {"label": "hook_or_rule", "fired": fired,
                "answers": [("hook or permission rule",) + ENFORCEMENT],
                "notes": ["None of the four mechanisms fits. A Skill would be advice the model can skip."]}

    # R2, R3: Anthropic already runs it. Writing your own search or sandbox tool
    # means building, securing and maintaining what you could have declared.
    if "needs_fresh_web_info" in facts:
        fired.append("R2 needs public information newer than training data -> built-in web search")
        picks.append("built_in_tool")
    if "needs_code_sandbox" in facts:
        fired.append("R3 needs code run in a sandbox nobody here wants to host -> built-in code execution")
        picks.append("built_in_tool")

    # R4: know-how is text. It belongs where its owner can edit it and where it
    # costs context only when relevant: a Skill.
    if "is_procedure_or_house_style" in facts:
        fired.append("R4 the need is know-how (procedure, template, checks) -> Skill")
        picks.append("skill")

    # R5 to R7: a system outside the model. The SURFACE is asked first, because
    # it can remove options. Claude Code's tools reference says: to add custom
    # tools, connect an MCP server. In the Agent SDK you may write the schema
    # yourself (@tool), but it is still served by an in-process MCP server.
    # Either way the new tool reaches the model as an MCP tool.
    if "needs_external_system" in facts:
        if surface in ("claude_code", "agent_sdk"):
            fired.append("R5 surface rule: in Claude Code and the Agent SDK a new tool arrives as an MCP server")
            picks.append("mcp_server")
        elif "shared_across_apps" in facts or "vendor_server_exists" in facts:
            fired.append("R6 several applications need the system, or its owner ships a server -> MCP server")
            picks.append("mcp_server")
        else:
            fired.append("R7 one application's own call -> custom tool")
            picks.append("custom_tool")

    if not picks:
        fired.append("R8 no rule fired -> perhaps no mechanism is needed; a clearer prompt may be enough")
    picks = list(dict.fromkeys(picks))               # drop repeats, keep the order

    # Notes: details a reviewer would add to the recommendation.
    if "changes_something" in facts:
        notes.append("The call changes something: put an approval gate in front of it (lesson 4.3).")
    if "skill" in picks and surface == "messages_api":
        notes.append("On the API a Skill runs in the code execution container: no network access, "
                     "and custom Skills are uploaded through /v1/skills.")
    if "mcp_server" in picks and "server_private_or_local" in facts:
        if surface == "messages_api":
            notes.append("The API-side connector cannot reach a private server. Run your own MCP client "
                         "inside the network and pass its tools to Claude (lesson 4.5).")
        else:
            notes.append("A local stdio server registered for this one user. In your own Messages API "
                         "application the same need would be a custom tool (rule R7).")
    if picks == ["skill", "mcp_server"]:
        notes.append("A combination: the Skill holds the template and the checks and says which MCP "
                     "tools to use; the figures arrive through the server.")

    # The three answers, one line per chosen mechanism.
    answers = []
    for pick in picks:
        mechanism = MECHANISMS[pick]
        where, who = mechanism["runs"], mechanism["kept_by"]
        if pick == "built_in_tool":
            where = "Anthropic's servers"            # web search and code execution are server tools
        if pick == "mcp_server":
            who = ("the vendor" if "vendor_server_exists" in facts
                   else "the one person using it" if "single_app_one_off" in facts
                   else "the team that owns the system")
        answers.append((mechanism["name"], where, who, mechanism["found_by"]))

    # One label for the whole recommendation, in the same words as step 7's choices.
    if picks == ["skill", "mcp_server"]:
        label = "skill_plus_mcp"
    elif picks:
        label = " + ".join(picks)
    else:
        label = "none"
    return {"label": label, "fired": fired, "answers": answers, "notes": notes}


# --------------------------------------------------------------------------- #
# Step 7: ask a model the same eight questions
# --------------------------------------------------------------------------- #
CHOICES = ["built_in_tool", "custom_tool", "skill", "mcp_server", "skill_plus_mcp", "hook_or_rule"]

# One line per option, in plain words, so that a small local model can follow it.
REVIEWER_SYSTEM = "\n".join([
    "You review designs for AI agents. For each need, choose the ONE option that fits best:",
    "- built_in_tool: a tool the model provider already offers and runs, such as web search or "
    "code execution.",
    "- custom_tool: a function inside one application, described to the model with a schema the "
    "team writes.",
    "- skill: a folder of written instructions, templates and scripts that the model loads when a "
    "task matches. It holds know-how, not a managed connection to a system.",
    "- mcp_server: a separate server that offers a system's tools to any agent application. Often "
    "maintained by the system's owner.",
    "- skill_plus_mcp: both: instructions in a skill, data or actions through an MCP server.",
    "- hook_or_rule: not a model capability: code or a permission rule that the agent software "
    "applies on every run.",
    "Answer for every id, with one short sentence of reason each.",
])

# Structured output (lesson 3.6): the reply must be JSON of exactly this shape.
# An `enum` keeps the model to the six labels, so the answers can be compared.
PICK_SCHEMA = {
    "type": "object",
    "properties": {
        "choices": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "mechanism": {"type": "string", "enum": CHOICES},
                    "reason": {"type": "string"},
                },
                "required": ["id", "mechanism", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["choices"],
    "additionalProperties": False,
}

# The offline "model". Two answers differ from the rules ON PURPOSE (S7 and S8):
# they are the two mistakes this lesson most wants you to recognise.
SCRIPTED_REASONS = {
    "S1": ("built_in_tool", "Today's rate is public and newer than training data, so web search fits."),
    "S2": ("custom_tool", "Only this backend calls the payment service, so a function in it is enough."),
    "S3": ("mcp_server", "Three applications need the tracker and the vendor maintains a server."),
    "S4": ("skill", "A template and a validation script are a procedure to follow."),
    "S5": ("skill_plus_mcp", "The template is know-how and the warehouse is a shared system."),
    "S6": ("built_in_tool", "Code execution runs the analysis in a hosted sandbox."),
    "S7": ("custom_tool", "It is a one-off for one person, so a small function is simplest."),
    "S8": ("skill", "A skill can tell the agent never to write under /prod."),
}
SCRIPTED_PICKS = json.dumps({"choices": [
    {"id": key, "mechanism": mechanism, "reason": reason}
    for key, (mechanism, reason) in SCRIPTED_REASONS.items()
]})


def parse_picks(text: str) -> dict[str, dict]:
    """Turn the model's JSON into {scenario id: {"mechanism", "reason"}}.
    Anything that does not fit is left out; it is never trusted and never crashes."""
    try:
        choices = json.loads(text).get("choices", [])
    except (ValueError, AttributeError):         # not JSON, or JSON that is not an object
        return {}
    if not isinstance(choices, list):            # e.g. {"choices": "S1: skill"}
        return {}
    picks = {}
    for choice in choices:
        if isinstance(choice, dict) and choice.get("mechanism") in CHOICES:
            # " s1" and "S1" mean the same need: tidy the id before matching it.
            scenario_id = str(choice.get("id", "")).strip().upper()
            picks[scenario_id] = {"mechanism": choice["mechanism"],
                                  "reason": str(choice.get("reason", ""))}
    return picks


# --------------------------------------------------------------------------- #
# Step 8: what each surface supports (checked against the documentation)
# --------------------------------------------------------------------------- #
SURFACES = [
    {"surface": "Messages API (your own loop)",
     "built-in": "Declare by type. Anthropic runs web search, web fetch, code execution and tool search; "
                 "your loop carries out bash, text editor and memory.",
     "custom": "name + description + input_schema in `tools`; your code is the handler.",
     "Skill": "`container.skills` plus the code execution tool. Runs in a sandbox with no network "
              "access and no package installs. Your own Skills are uploaded through /v1/skills.",
     "MCP": "The connector (beta) reaches remote HTTP servers and only their tools. For a local "
            "stdio server, prompts or resources you run your own MCP client (lesson 4.5)."},
    {"surface": "Claude Code",
     "built-in": "Already there: its own tools (Read, Edit, Bash, WebSearch and others).",
     "custom": "No setting for a hand-written tool schema. Its tools reference says: to add "
               "custom tools, connect an MCP server.",
     "Skill": "A folder under .claude/skills/ (project) or ~/.claude/skills/ (personal). Has the "
              "network access of any program on that machine.",
     "MCP": "stdio or HTTP servers from .mcp.json or `claude mcp add`. Tools are named "
            "mcp__<server>__<tool>. Definitions are deferred by default (tool search)."},
    # Agent SDK: checked against the installed claude-agent-sdk package. Its
    # `skills` option also switches on the settings and the Skill tool that
    # Skills need, and it is a filter on what the model is shown, not a
    # sandbox. A subagent (AgentDefinition) has its own `skills` list.
    {"surface": "Agent SDK",
     "built-in": "The same built-in tools as Claude Code.",
     "custom": "A function decorated with @tool, served by an in-process MCP server "
               "(create_sdk_mcp_server). So even 'custom' is MCP here.",
     "Skill": "The `skills` option of ClaudeAgentOptions: \"all\" or a list of Skill names.",
     "MCP": "The `mcp_servers` option; the same mcp__<server>__<tool> names."},
    {"surface": "Managed Agents",
     "built-in": "The agent toolset (agent_toolset_20260401): bash, file tools, web search, web fetch.",
     "custom": "Custom tools: the session pauses and YOUR application answers the call.",
     "Skill": "The agent's `skills` array, or .claude/skills/ in a repository mounted on the session.",
     "MCP": "`mcp_servers` on the agent plus an mcp_toolset. Credentials come from a vault, not "
            "from the agent definition (lessons 4.6 and 5.6)."},
]


# --------------------------------------------------------------------------- #
# Step 9: the thing none of the four can do
# --------------------------------------------------------------------------- #
def run_secret_guard() -> tuple[int, str]:
    """Run one of the sample workspace's hooks by hand, the way Claude Code would:
    one JSON event on standard input, the verdict in the exit code (2 = block)."""
    hook = WORKSPACE / ".claude" / "hooks" / "protect_secrets.py"
    event = {"tool_name": "Read", "tool_input": {"file_path": ".env"}}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, WORKSHOP_HOOK_STATE_DIR=str(OUTPUT / "hook_state"), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, str(hook)], input=json.dumps(event).encode("utf-8"),
                          capture_output=True, env=env, timeout=30)
    return done.returncode, done.stderr.decode("utf-8", errors="replace").strip()


def main() -> None:
    show.title("Lesson 4.7: Built-in tool, custom tool, Skill or MCP server - choosing the mechanism")
    scenarios = json.loads((DATA / "07_mechanism_scenarios.json").read_text(encoding="utf-8"))["scenarios"]

    # ------------------------------------------------------------------ 1 --
    show.step("1. Four mechanisms, three questions")
    show.say("""
        A capability reaches the model in one of four packages. Three questions tell
        them apart: where does it run, who keeps it working, and how does Claude find
        it. The answers are the first three columns.
    """)
    show.table(
        [[m["name"], m["runs"], m["kept_by"], m["found_by"]] for m in MECHANISMS.values()],
        ["mechanism", "where it runs", "who keeps it working", "how Claude finds it"],
    )
    for mechanism in MECHANISMS.values():
        print()
        print(f"  {mechanism['name'].upper()}")
        labelled("called", mechanism["called"])
        labelled("context", mechanism["context"])
        labelled("good for", mechanism["good_for"])
        labelled("limits", mechanism["limits"])

    # ------------------------------------------------------------------ 2 --
    show.step("2. One capability, three artefacts: 'price a repair'")
    # A. The custom tool: a definition and a function, both in this file.
    print("  A. CUSTOM TOOL  (the definition and the function are in this lesson file)")
    labelled("definition", json.dumps(ESTIMATE_TOOL))
    labelled("handler", f"estimate_repair(45, 1850) returns {estimate_repair(45, 1850)}")

    # B. The Skill: a folder. Nothing in it is code that the model calls.
    skills = [read_skill(folder) for folder in sorted(SKILLS_DIR.iterdir()) if (folder / "SKILL.md").exists()]
    estimate_skill = next(skill for skill in skills if skill["name"] == "repair-estimate")
    print()
    print("  B. SKILL  (a folder in the sample workspace: .claude/skills/repair-estimate/)")
    files = [path for path in estimate_skill["folder"].rglob("*")
             if path.is_file() and "__pycache__" not in path.parts]
    rows = []
    for path in sorted(files, key=lambda path: (path.name != "SKILL.md", path.as_posix())):   # SKILL.md first
        relative = path.relative_to(estimate_skill["folder"]).as_posix()
        role = ("description always; body when used" if relative == "SKILL.md"
                else "run by a step; only its output is seen" if relative.startswith("scripts/")
                else "read only by the step that needs it")
        rows.append([relative, estimate_tokens(path.read_text(encoding="utf-8")), role])
    show.table(rows, ["file", "tokens (est.)", "when it costs context"])
    # A COMBINATION in plain sight: this Skill's first step tells Claude which
    # MCP tool to use. Instructions in the Skill, connectivity in the server.
    mcp_step = next((line.strip() for line in estimate_skill["body"].splitlines() if "MCP" in line), "")
    labelled("its step 1", f'"{mcp_step} ..."  <- a Skill pointing at an MCP tool')

    # C. The MCP server: discovered, not written down here.
    server_info, mcp_tools = discover_mcp_tools()
    print()
    print("  C. MCP SERVER  (started as a separate process; this file holds no schema for it)")
    if mcp_tools:
        info = server_info.get("serverInfo", {})
        show.value("server said it is",
                   f"{info.get('name')} {info.get('version')}, protocol {server_info.get('protocolVersion')}")
        for tool in mcp_tools:
            # Claude Code and the Agent SDK prefix the server's name, so two
            # servers may both offer a tool called "search" without a clash.
            first_sentence = " ".join(tool["description"].split()).split(". ")[0]
            labelled("discovered", f"mcp__workshop__{tool['name']}: {first_sentence}.")
        # The Skill above says `workorders_get`; this server says `get_work_order`.
        # The sample workspace is written for the team's full server, the lab
        # starts the small teaching one from lesson 4.5. A real cost of pointing
        # a Skill at MCP tools: rename a tool and the Skill's text is out of date.
        show.note("The names differ from the Skill's `workorders_get`: this is the small teaching "
                  "server. A Skill that names MCP tools must be kept in step with the server.")
    # The same tools in the shape the Messages API wants (lesson 4.5 does this bridge by hand).
    bridged = tools_to_claude(mcp_tools, prefix="mcp__workshop__")

    print()
    show.table([
        ["A custom tool", "this process", "this team (code release)", "schema in every request"],
        ["B Skill", "the agent's files", "workshop manager (text)", "description, then a read"],
        ["C MCP server", "another process", "whoever runs the server", "tools/list at connect"],
    ], ["artefact", "where", "who maintains", "how found"])

    # ------------------------------------------------------------------ 3 --
    show.step("3. What you send to Claude for each mechanism")
    show.say("""
        Built with claude_request(): the exact arguments, nothing is sent. The model,
        max_tokens and messages fields are the same in all four and are left out.
    """)
    for label, question, options in REQUEST_SHAPES:
        request = claude_request([{"role": "user", "content": question}], max_tokens=1024, **options)
        print(f"  {label.upper()}")
        for key, value in request.items():
            if key not in ("model", "max_tokens", "messages"):
                labelled(key, json.dumps(value))
        print()
    show.say("Who carries out the call (from the API documentation, not from a call made here):")
    show.table(WHO_EXECUTES, ["mechanism", "runs the work", "what your loop sees"])
    print()
    if current_provider() == "claude":
        # Live, but only on request: web search has its own charge on top of the
        # tokens of the results it brings back.
        if show.confirm("Send the built-in web search request to Claude now? (a real, billed call: "
                        "one web search plus the tokens of its results)"):
            _, question, options = REQUEST_SHAPES[0]         # the built-in tool request
            send_builtin_request(question, options["tools"])
    else:
        show.note("Built-in server tools, real Agent Skills and the MCP connector exist only on "
                  "Claude. On this back end you see the request shapes; nothing was sent.")

    # ------------------------------------------------------------------ 4 --
    show.step("4. Context cost: the same capabilities, packaged three ways")
    # Sizes are MEASURED from the artefacts of step 2 with the lab's rough
    # estimator (about 4 characters per token), then multiplied. They are
    # estimates for comparing shapes of cost, not billing figures.
    definitions = [ESTIMATE_TOOL] + bridged
    per_tool = round(sum(estimate_tokens(json.dumps(d)) for d in definitions) / len(definitions))
    listed = [skill for skill in skills if is_listed(skill)]
    per_listing = round(sum(estimate_tokens(listing_line(s)) for s in listed) / len(listed))
    body_tokens = estimate_tokens(estimate_skill["body"])

    n_capabilities = 30
    kept_loaded = 3       # tool search: the documentation suggests keeping the 3-5 most used tools loaded
    found_by_search = 3   # assumed for this sum; one search returns at most 5 tools by default
    n_skills = 20         # setup C: 20 of the 30 are really procedures, so they become Skills
    n_tools = n_capabilities - n_skills
    setups = [
        # A. Every definition is in the window on every turn, used or not.
        [f"A. {n_capabilities} tools, all loaded", n_capabilities * per_tool, n_capabilities * per_tool],
        # B. Deferred tools (`defer_loading: true`) are still SENT with every
        # request, but stay out of the window until a search finds them.
        [f"B. {n_capabilities} tools, {n_capabilities - kept_loaded} deferred (tool search)",
         kept_loaded * per_tool, (kept_loaded + found_by_search) * per_tool],
        # C. A Skill costs one listing line until its description matches a task;
        # then its body is added once.
        [f"C. {n_tools} tools + {n_skills} Skills",
         n_tools * per_tool + n_skills * per_listing, n_tools * per_tool + n_skills * per_listing + body_tokens],
    ]
    show.value("one tool definition", f"about {per_tool} tokens (average of {len(definitions)} real definitions)")
    show.value("one Skill listing line", f"about {per_listing} tokens (the documentation says about 100)")
    show.value("one Skill body", f"about {body_tokens} tokens (repair-estimate; documented: under 5k)")
    print()
    show.table(setups, ["setup", "tokens at start", "after one task"])
    print()
    show.say("""
        Estimates, not measurements of a bill. The pattern is what matters: tools cost
        by COUNT, because every loaded definition is present on every turn. Skills cost
        by RELEVANCE: a line each, and a body only for the task that needs it. Setup B
        leaves out the search tool's own definition; the documentation suggests tool
        search from about 10 tools or 10k tokens of definitions (lesson 4.4).
    """)
    show.say("""
        Connecting every MCP server you can find is setup A again: each server's
        definitions are loaded unless they are deferred or switched off with an
        allowlist. Connect what the agent uses.
    """)

    # ------------------------------------------------------------------ 5 --
    show.step("5. Progressive disclosure: a Skill loads in three levels")
    # First the static check: do the workspace Skills meet the documented limits?
    rows = []
    for skill in skills:
        problems = check_skill(skill["meta"])
        rows.append([skill["name"], len(skill["meta"].get("description", "")),
                     "yes" if is_listed(skill) else "no (person only)",
                     "ok" if not problems else problems[0]])
    show.table(rows, ["skill", "description chars", "listed to the model", "check"])
    print()
    show.say("""
        deploy-staging does not say when to use it, and that is fine: it is marked
        disable-model-invocation, so its description is never shown to the model and
        nothing has to match it. A person types the command.
    """)

    system = harness_system_prompt(listed)
    show.value("level 1, always present",
               f"listing of {len(listed)} Skills in a system prompt of about {estimate_tokens(system)} tokens")
    show.value("level 2, on demand", f"repair-estimate body, about {body_tokens} tokens")
    print()

    # Question A has nothing to do with any Skill: nothing should be loaded.
    print("  Question A (unrelated to every Skill)")
    loaded_a, _ = ask_with_skills(
        "What does a derailleur do? One sentence.", listed,
        Script(["A derailleur moves the chain from one sprocket to another so you can change gear."]),
    )
    if loaded_a:
        show.note(f"Unexpected: the model loaded {loaded_a} for an unrelated question. The body's "
                  "tokens were spent for nothing. A sharper description or system prompt is the fix.")
    else:
        show.note("No Skill was loaded: the question cost only the listing.")

    # Question B matches one description: the body should be loaded, then used.
    print()
    print("  Question B (matches the repair-estimate description)")
    loaded_b, answer_b = ask_with_skills(
        "A customer asks what the repair on work order WO-1042 will cost. "
        "Tell me in two or three sentences how you will go about it.", listed,
        Script([
            # Turn 1 of the script: a tool call. (The lab's tool_call() helper builds
            # this same dict; it is written out because the tool's argument is
            # itself called "name".)
            {"tool": "load_skill", "input": {"name": "repair-estimate"}},
            "I will fetch work order WO-1042 and price each part, then read references/pricing-rules.md "
            "for the labour rate, tax rate and rounding rule instead of guessing them. I will write the "
            "estimate as JSON, run scripts/validate_estimate.py on it, and present a short table with the "
            "total and any part that is out of stock.",
        ]),
    )
    if "repair-estimate" in loaded_b:
        # "validate" and "pricing rules" appear in the BODY, not in the description.
        knows_body = bool(re.search(r"validat|pricing", answer_b, re.IGNORECASE))
        show.note("The Skill body was loaded as a tool result. Compare input_tokens of turn 1 and "
                  "turn 2 above: the difference is mostly the body arriving (plus the small "
                  "tool_use block of turn 1).")
        show.note("The answer mentions the validator or the pricing rules, which only the body names: "
                  + ("yes." if knows_body else "no, not this time."))
    else:
        show.note(f"The model did not load repair-estimate this time (loaded: {loaded_b or 'nothing'}). "
                  "Models, small ones especially, sometimes answer from the description alone or "
                  "pick another Skill. Run again, or compare with --offline.")

    print()
    print("  Level 3: a bundled script is run, not read")
    run_bundled_script(estimate_skill)

    # ------------------------------------------------------------------ 6 --
    show.step("6. A recommender you can read: eight needs, the rules that fire")
    results = {}
    for scenario in scenarios:
        result = results[scenario["id"]] = recommend(scenario)
        verdict = ("matches the reviewer" if result["label"] == scenario["expected"]
                   else f"REVIEWER CHOSE {scenario['expected']}")
        print()
        print(f"  {scenario['id']}  {scenario['title']}   [runs on: {scenario['surface']}]")
        labelled("  facts", ", ".join(scenario["facts"]))
        for rule in result["fired"]:
            labelled("  fired", rule)
        labelled("  choose", f"{result['label']}   ({verdict})")
        for name, where, who, how in result["answers"]:
            labelled("  answers", f"{name}. Where: {where}. Who: {who}. How found: {how}.")
        for note in result["notes"]:
            labelled("  note", note)

    # ------------------------------------------------------------------ 7 --
    show.step("7. Ask a model the same eight questions")
    # One request for all eight keeps the lesson quick. The rules above are not
    # "the truth" and the model is not "wrong" when it differs: the point of
    # this step is the list of disagreements, each of which you should be able
    # to settle with the three questions.
    needs = "\n".join(f"{s['id']} (runs on: {s['surface']}): {s['need']}" for s in scenarios)
    reply = chat(
        [{"role": "user", "content": "Choose a mechanism for each need.\n\n" + needs}],
        system=REVIEWER_SYSTEM,
        output_schema=PICK_SCHEMA,
        max_tokens=900,
        offline=SCRIPTED_PICKS,
    )
    show.value("answered by",
               f"{reply.provider} ({reply.model}), stop_reason={reply.stop_reason}, {reply.seconds:.1f}s")
    if current_provider() == "offline":
        show.note("Offline, the 'model' is a script. Its answers for S7 and S8 are wrong on purpose.")
    picks = parse_picks(reply.text)
    rows, differences = [], []
    for scenario in scenarios:
        rule_label = results[scenario["id"]]["label"]
        pick = picks.get(scenario["id"])
        if pick is None:
            rows.append([scenario["id"], scenario["title"][:36], rule_label, "(no answer)", "-"])
            continue
        same = "yes" if pick["mechanism"] == rule_label else "NO"
        rows.append([scenario["id"], scenario["title"][:36], rule_label, pick["mechanism"], same])
        if same == "NO":
            differences.append((scenario, rule_label, pick))
    show.table(rows, ["id", "need", "rules", "model", "same"])
    answered = [row for row in rows if row[4] != "-"]
    if len(answered) < len(rows):
        show.note(f"{len(rows) - len(answered)} of {len(rows)} needs got no usable answer (broken or "
                  "cut-off JSON, or ids that do not match). The parser left them out instead of guessing.")
    if answered:
        agreed = sum(1 for row in answered if row[4] == "yes")
        show.value("agreement", f"{agreed} of {len(answered)} answers match the rules "
                                "(one run; not a measurement of quality)")
    for scenario, rule_label, pick in differences:
        print()
        print(f"  {scenario['id']}  {scenario['title']}")
        labelled("  rules", f"{rule_label}: " + "; ".join(results[scenario["id"]]["fired"]))
        labelled("  model", f"{pick['mechanism']}: {pick['reason'][:240]}")
    if differences:
        print()
        show.say("""
            Judge each disagreement yourself with the three questions. Two patterns to
            watch for: a Skill chosen for something that must ALWAYS happen (a Skill is
            advice), and a custom tool chosen on a surface that takes new tools only as
            MCP servers.
        """)

    # ------------------------------------------------------------------ 8 --
    show.step("8. The surface can decide before your preference does")
    for surface in SURFACES:
        print(f"  {surface['surface'].upper()}")
        for key in ("built-in", "custom", "Skill", "MCP"):
            labelled(key, surface[key])
        print()
    show.say("""
        Platform and data rules can decide as well. The API reference lists Agent
        Skills, code execution and the MCP connector as not available on Amazon
        Bedrock or on Google-managed Vertex AI, while tool search and the client tools
        are. Agent Skills and the MCP connector are not eligible for zero data
        retention; tool search is (with some model exceptions). Check the current
        tables before a design depends on one of them.
    """)
    show.say("""
        Two more things travel with the choice. Portability: your own Skills do not
        sync between claude.ai, the API and Claude Code, and one written on a laptop
        (network, local files) may not work in the API sandbox. Trust: a Skill's
        scripts and a server's tools act with the agent's access, so use Skills only
        from sources you trust and read their scripts like any software you install;
        for a server, confirm how it authenticates and which tools it exposes, and
        pin its version (lesson 4.6).
    """)

    # ------------------------------------------------------------------ 9 --
    show.step("9. What none of the four can do: make a rule certain")
    # Scenario S8 got "hook_or_rule". Here is what that looks like in the sample
    # workspace: a hook script, registered for every Read, Edit, Write and shell
    # call. We hand it the event Claude Code would send when the model tries to
    # read the secrets file. No model is involved in the decision.
    exit_code, reason = run_secret_guard()
    show.value("event", 'Read {"file_path": ".env"}')
    show.value("hook exit code", f"{exit_code}  (2 means: block the call)")
    show.value("reason given to Claude", reason)
    # The workspace's permission rules for MCP tools, read from its settings file.
    rules = json.loads((WORKSPACE / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]
    labelled("allow rules", ", ".join(rule for rule in rules["allow"] if rule.startswith("mcp__")))
    labelled("ask rules", ", ".join(rule for rule in rules["ask"] if rule.startswith("mcp__")))
    print()
    show.say("""
        A Skill adds knowledge when its description matches. A tool description sits
        in the context and guides the model's choice. Both are text it weighs. The
        hook above and the permission rules run in the agent software on every
        matching call, so that is where "never" and "always" belong (lessons 5.5 and
        6.5). The same rules also narrow an MCP server: three read-only workshop
        tools run without a prompt, while the refund tool and everything on the
        suppliers server ask a person first.
    """)

    show.takeaways([
        "Ask three questions: where must it run, who keeps it working, and how will Claude "
        "find it and call it.",
        "Built-in when Anthropic already runs it. Custom when it is yours and belongs to one "
        "application. MCP server when the system is shared or its owner ships a server. Skill "
        "when it is know-how.",
        "Tools cost context by count; Skills cost by relevance. A procedure written into a tool "
        "description is paid for on every request.",
        "The surface can decide first: Claude Code and the Agent SDK take new tools as MCP "
        "servers, the API connector reaches only remote HTTP servers, and a Skill on the API "
        "has no network.",
        "Mechanisms combine: instructions in a Skill, connectivity in an MCP server, an "
        "allowlist to narrow it, and enforcement in hooks and permission rules.",
    ])

    # TRY THIS
    # --------
    # 1. In data/07_mechanism_scenarios.json change S7's "surface" to
    #    "messages_api" and run with --offline. Rule R5 stops firing, R7 fires,
    #    and the same need becomes a custom tool: the surface decided. (Step 6
    #    will also say REVIEWER CHOSE mcp_server; that answer was for Claude Code.)
    # 2. Add a ninth scenario of your own (copy an entry, change id, need,
    #    facts and expected). If the recommender disagrees with you, decide
    #    whether a fact is missing or a rule is.
    # 3. Set DESCRIPTION_OVERRIDE = {"repair-estimate": "Helps with work."} and
    #    run step 5 on a model. A vague description gives the model nothing to
    #    match, so question B is usually answered without the Skill.
    # 4. In step 4 set n_capabilities = 100 and n_skills = 90. Which setups
    #    grow with the number of capabilities, and which barely move?


if __name__ == "__main__":
    run_lesson(main)
