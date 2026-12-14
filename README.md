# Claude Developer Lab

A hands-on lab for learning to build with Claude and to run what you built: 105
Python lessons you run, read and change. Each lesson is one file. Every concept in the
code has a comment next to it that says what it is, why it exists and what goes wrong
without it.

It is written for three kinds of reader:

- **AI product managers** - read the docstring at the top of a lesson, run it, read the
  printed trace. You will see what the model was sent, what came back and why the code
  around it is shaped the way it is.
- **Claude Code developers** - the lessons on agents, tools, MCP, hooks, skills and
  settings come with a sample workspace full of real configuration you can open.
- **Forward-deployed engineers** - every pattern (tool loop, retries, caching layout,
  defensive parsing, evaluation gate, guardrail hook) is small enough to lift into a
  customer project.

## Start in three steps

1. Install [Python 3.10+](https://www.python.org/downloads/) and [Ollama](https://ollama.com),
   then download one local model that can call tools:

   ```
   ollama pull ministral-3:8b
   ```

2. Open this folder in VS Code (File > Open Folder).
3. In the VS Code terminal:

   ```
   python run.py
   ```

That opens a menu. Pick a lesson by its number. Nothing else needs to be installed:
the lab itself uses only the Python standard library.

No Ollama yet? Every lesson also runs with no model at all:

```
python run.py 0.1 --offline
```

## Prefer one place? Every lesson in one notebook

`all_lessons.ipynb` holds all 105 lessons, one code cell per lesson with every comment,
under a heading per module and per lesson. Read and run the whole lab from one file:

1. Notebooks need the `ipykernel` package. Create a virtual environment for the lab
   once, in the VS Code terminal (skip this if the folder already has a `.venv`):

   ```
   python -m venv .venv
   .venv\Scripts\activate          (macOS / Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```

2. Open `all_lessons.ipynb` in VS Code and pick the `.venv` kernel (top right). VS Code
   offers to install the Jupyter extension the first time.
3. Run the setup cell first. It also lets you choose the back end for the notebook.
4. Jump between lessons with the **Outline** view; fold long cells with the arrow on
   their left.

The notebook is generated from the files in `lessons/`, which stay the source:
`python run.py notebook` rebuilds it (and replaces any edits made in its cells). In a
notebook, a lesson's questions appear in VS Code's input box, and the notebook's intro
explains how the terminal options in the lessons' comments (`--offline`, `--model`)
translate to the setup cell.

## Who answers: three back ends

The lesson code is the same in all three cases. Only the configuration changes.

| Back end | What answers | Needs | Use it for |
|---|---|---|---|
| `ollama` (default) | A model on your own machine | Ollama running, one model pulled | Everyday learning. Free, private, real model behaviour. |
| `offline` | Replies scripted inside each lesson | Nothing | Reading the code path step by step. Always the same output. |
| `claude` | The Claude API | `pip install anthropic` and credentials | Seeing Claude-only features for real (see below). |

Choose per run:

```
python run.py 2.1                      # local Ollama model
python run.py 2.1 --offline            # scripted replies
python run.py 2.1 --provider claude    # Claude API
python run.py 2.1 --model qwen3:8b     # a specific model
```

or once, in a `.env` file (copy `.env.example` to `.env`).

Some features exist only on the Claude API (prompt caching, adaptive thinking,
citations, message batches, token counting and others). On the other two back ends a
lesson shows the exact request it would send and a recorded example of the reply,
labelled as illustrative. On the `claude` back end it makes the real call.

## The commands

```
python run.py            menu
python run.py list       every lesson with its number
python run.py 3.2        one lesson
python run.py 3          every lesson of module 3
python run.py all --offline
python run.py check      what is installed and ready on this machine
python run.py notebook   rebuild all_lessons.ipynb from the lesson files
python run.py 3.2 --step pause before each stage of the lesson
```

## In VS Code

- **Run a lesson:** open the lesson file and press `F5`. The Run and Debug list has one
  entry per back end ("Run current lesson (local Ollama model)", "... (offline ...)",
  "... (Claude API)"). Breakpoints work: stop on any line and inspect the messages.
- **Tasks:** Terminal > Run Task... offers "Lab: lesson menu", "Lab: check this machine",
  "Lab: run every lesson offline", "Lab: run the tests", "Lab: rebuild the notebook",
  "Lab: install optional packages".
- **Tests:** the Testing panel finds the tests in `tests/`.
- Recommended extensions (VS Code will offer them): Python, Python Debugger, Claude Code.

## What the lab covers

**Part 1, modules 0 to 8: build it.** The foundations, one idea at a time.

| Module | Folder | What you learn |
|---|---|---|
| 0 | `lessons/00_start_here` | One request, one reply, and how lessons are laid out |
| 1 | `lessons/01_models_and_cost` | Tokens and context windows, sampling, thinking and effort, choosing a model tier, planning for model releases, reading usage to find and fix cost, prompt caching |
| 2 | `lessons/02_messages_api_and_integration` | Messages and content blocks, stop reasons, the tool loop, streaming, batches, images and files, errors and retries, where instructions live across surfaces, configuration and release pipelines |
| 3 | `lessons/03_prompts_and_context` | What fills the context window, compaction and other remedies, revising a prompt against tests, instruction placement, structured output and defensive parsing, grounded answers with citations |
| 4 | `lessons/04_tools_and_mcp` | Designing tools, shaping results and errors, where tools run, assembling a tool set, building MCP servers (local and remote), choosing between tool, Skill and MCP server |
| 5 | `lessons/05_agents_and_workflows` | Workflow or agent, the agent loop, orchestrators and subagents, the Agent SDK, hooks, choosing a runtime, diagnosing agent traces |
| 6 | `lessons/06_claude_code` | Surfaces, sessions and commands, CLAUDE.md and rules, settings and permission modes, headless runs, hooks, skills, commands, subagents, plugins |
| 7 | `lessons/07_evals_and_debugging` | Golden sets and graders, calibrating a model judge, metrics you can defend, regression gates, tracing, diagnosing failure modes |
| 8 | `lessons/08_security_and_safety` | Prompt injection and jailbreaks, handling untrusted content, least privilege, hooks as guardrails, layered defences, API key handling |

**Part 2, modules 9 to 16: run it in production.** The same subjects at scale: many
agents, many customers, real budgets, real incidents. Most of these lessons contain a
small simulator or a recorded log, so you can watch a design fail and then fix it.

| Module | Folder | What you learn |
|---|---|---|
| 9 | `lessons/09_agent_architecture_at_scale` | Choosing an orchestration shape, approval queues, surviving a crash, tasks longer than one context window, moving between workflow and agent with production data, cache-safe changes, memory an agent can trust |
| 10 | `lessons/10_production_reliability_and_grounding` | Circuit breakers and failover, rate limits, queues and tenant quotas, changing tools and MCP servers safely, rolling out prompt versions, building a retriever, finding where a wrong answer started |
| 11 | `lessons/11_observability_and_monitoring` | Traces, logs and metrics, what you may record, cost and cache telemetry, SLOs and burn-rate alerts, drift detection, analysing thousands of traces |
| 12 | `lessons/12_debugging_and_incident_response` | Failures across agents and turns, faults that come and go, incident command, postmortems, turning an incident into tests and monitors |
| 13 | `lessons/13_evaluation_engineering` | Keeping an eval suite honest, agent evals, retrieval metrics and groundedness, engineering a judge, measuring live quality, A/B tests |
| 14 | `lessons/14_cost_and_latency_at_scale` | Forecasting cost, model routing and cascades, budgets per tenant, latency budgets, parallel and programmatic tool calling |
| 15 | `lessons/15_runtime_guardrails_and_security` | Filtering outputs and protecting personal data, tuning a guardrail, poisoned memory and tools, red-teaming, workload identity, agent identity and audit trails |
| 16 | `lessons/16_agent_fleet_operations` | Parallel coding agents on worktrees, fleet telemetry, AI code review in shadow mode, unattended runs, first response to a failing pipeline, rolling out to an organisation |

Run `python run.py list` for the full lesson list. The modules are ordered for learning;
each lesson also stands on its own. Lessons in part 2 name the part 1 lesson they build on.

The traffic, latencies, failure rates and logs in part 2 are simulated or made up, and the
lessons say so where they print them. They teach the method, not how Claude performs.

## How a lesson is laid out

```
"""Lesson 2.1: Title
WHAT YOU WILL LEARN / WHY IT MATTERS / HOW TO RUN
"""
...imports...

def main():
    show.step("1. ...")     # a stage; the comment above each block explains the concept
    reply = chat(messages, system=..., offline="scripted reply")
    show.reply(reply)       # prints content, stop_reason, token usage, seconds
    ...
    show.takeaways([...])   # what to remember
    # TRY THIS: small experiments to run next
```

`chat()` is the one function that asks a model. It takes and returns the shapes of the
Claude Messages API (content blocks, `tool_use`, `tool_result`, `stop_reason`, `usage`)
on every back end, so what you learn here is what you write against Claude.

## Using the Claude API (optional)

```
python -m venv .venv
.venv\Scripts\activate            (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Credentials, either of:

- `ant auth login` - browser sign-in with a Claude Console account (needs the `ant`
  command-line tool), or
- an API key from the Claude Console in your `.env` file: `ANTHROPIC_API_KEY=...`

Never put a key in source code. `.env` is ignored by git. Module 8 explains why.

Things to know before you run on Claude:

- **It costs money.** Lessons keep requests small, and anything larger asks first.
- The model is `claude-opus-5-5` unless you set `LAB_CLAUDE_MODEL`.
- **Refusal fallback is on by default.** If a safety classifier declines a request, the
  lab asks the API to retry it on another model inside the same call. Turn it off with
  `LAB_CLAUDE_REFUSAL_FALLBACK=off`.
- A few lessons use two more optional packages, installed by the same
  `requirements.txt`: `mcp` (Model Context Protocol SDK) and `claude-agent-sdk`.

## What is in the folder

```
run.py                 the menu and lesson runner
all_lessons.ipynb      every lesson in one notebook (generated from lessons/)
lessons/               the lessons, one folder per module, data in data/
lab/                   the small shared toolkit every lesson imports
  llm.py                 chat(): one call shape for all three back ends
  providers/             offline, ollama and claude back ends
  agent.py               a readable agent loop with hooks
  show.py                printing helpers
  pricing.py             a price table and cost arithmetic
  mcp_mini.py            a miniature MCP server and client for teaching
sample_workspace/      a pretend team repository with real Claude Code configuration
mcp_servers/           example MCP servers (miniature and official SDK versions)
tests/                 run every lesson offline; tests for the toolkit
.vscode/               run configurations, tasks, settings
.env.example           every setting, explained
```

`sample_workspace/` is teaching material. Its settings, hooks and skills are not active
for this lab. To see them live, open that folder itself in Claude Code (its README says how).

## Settings

All settings are optional and live in `.env` (see `.env.example`):

| Setting | Default | Meaning |
|---|---|---|
| `LAB_PROVIDER` | `ollama` | `ollama`, `claude` or `offline` |
| `LAB_OLLAMA_MODEL` | `auto` | `auto` picks the smallest installed model that can call tools |
| `LAB_OLLAMA_URL` | `http://localhost:11434` | where Ollama listens |
| `LAB_CLAUDE_MODEL` | `claude-opus-5-5` | Claude model id |
| `LAB_CLAUDE_EFFORT` | (model default) | `low`, `medium`, `high`, `xhigh`, `max` |
| `LAB_CLAUDE_REFUSAL_FALLBACK` | `on` | retry a declined request on another model |
| `LAB_SHOW_REQUESTS` | `off` | print every request before it is sent |

## If something does not work

- **"Could not reach Ollama"** - start the Ollama app (or run `ollama serve`), or add `--offline`.
- **The local model gives an odd answer or skips a tool call** - small models do that.
  Run the lesson again, compare with `--offline`, or try a larger model with `--model`.
  Lessons are written to explain what happened instead of crashing.
- **"The claude back end needs the official SDK"** - `pip install anthropic`.
- **Strange characters in the terminal** - use the VS Code terminal or Windows Terminal.
- `python run.py check` reports what is ready.

Prices, model names and limits in the lessons were correct when the lab was written
(late 2026) and change over time. The comments say where to check the current values.
