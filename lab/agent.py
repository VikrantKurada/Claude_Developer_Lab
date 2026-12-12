"""
A small, readable agent loop ("harness") with hooks.

WHAT AN AGENT IS, IN ONE PARAGRAPH
----------------------------------
A single model call answers once. An AGENT is a loop around model calls: the
model looks at the task, decides to call a tool, your code runs the tool and
reports the result, the model looks again, and so on until the model decides it
is finished. The model chooses the next step; your code (the "harness") executes
it and enforces the limits.

    task --> [ model ] --tool_use--> [ your code runs the tool ] --tool_result--+
                ^                                                              |
                +--------------------------------------------------------------+
                                until stop_reason is "end_turn"

lessons/05 builds this loop from nothing, one piece at a time. This file is the
finished version, kept in one place so later lessons (context management,
guardrails, evaluation) can reuse it instead of repeating it.

WHY HOOKS
---------
A HOOK is your own code that the harness runs at a fixed point in the loop,
every time, whether the model likes it or not. That is the difference between a
rule written in a prompt ("never delete files") and a rule enforced in code:

    prompt instruction  ->  the model will USUALLY follow it
    hook                ->  the harness ALWAYS applies it

Anything that must happen (or must never happen) belongs in a hook.

    pre_tool hooks    run BEFORE a tool. Return None to allow the call, or a
                      string explaining why it is blocked. A blocked call never
                      runs; the reason is sent to the model as an error result.
    post_tool hooks   run AFTER a tool. Receive the result and return the result
                      to pass on (unchanged, trimmed, redacted, ...).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from . import show
from .llm import Reply, chat

# Type aliases, only to make the signatures below easier to read.
ToolHandler = Callable[..., Any]                             # handler(**tool_input) -> result
PreToolHook = Callable[[str, dict], "str | None"]            # (name, input) -> block reason or None
PostToolHook = Callable[[str, dict, str], str]               # (name, input, result) -> result


@dataclass
class AgentResult:
    """Everything a run produced, for inspection by a lesson or an evaluation."""

    final_text: str                    # the model's last text answer
    stopped_because: str               # "end_turn", "max_turns", "max_tokens", "refusal", ...
    turns: int                         # how many model calls were made
    messages: list[dict]               # the full conversation, including tool traffic
    tool_calls: list[dict] = field(default_factory=list)   # [{name, input, result, blocked}]
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})


def run_agent(
    task: str,
    *,
    tools: list[dict],
    handlers: dict[str, ToolHandler],
    system: str | None = None,
    max_turns: int = 8,
    pre_tool: list[PreToolHook] | None = None,
    post_tool: list[PostToolHook] | None = None,
    offline: Any = None,
    trace: bool = True,
    messages: list[dict] | None = None,
    **chat_options: Any,
) -> AgentResult:
    """Run the agent loop until the model finishes or a limit is reached.

    task        what the user wants, in plain language
    tools       tool definitions the model may call (name, description, input_schema)
    handlers    {tool name: Python function} - the code that actually does the work
    system      the system prompt
    max_turns   a HARD limit on model calls. Every agent needs one: without it a
                confused model can loop forever, spending money the whole time.
    pre_tool / post_tool   hooks, see the module docstring
    offline     a `Script` of replies for the offline back end
    trace       print each step as it happens
    messages    an existing conversation to continue (default: start a new one)
    chat_options  passed to chat(): max_tokens, temperature, model, ...
    """
    history = list(messages or [])
    history.append({"role": "user", "content": task})
    result = AgentResult(final_text="", stopped_because="max_turns", turns=0, messages=history)

    for turn in range(1, max_turns + 1):
        reply: Reply = chat(history, system=system, tools=tools, offline=offline, **chat_options)
        result.turns = turn
        for key in ("input_tokens", "output_tokens"):
            result.usage[key] += reply.usage.get(key, 0)
        if trace:
            show.reply(reply, label=f"turn {turn}")

        # Always record the assistant turn in full (text AND tool_use blocks).
        history.append(reply.as_message())

        # ---- decide what to do next from the stop reason ---------------------
        if reply.stop_reason == "pause_turn":
            # A Claude-hosted tool paused mid-turn. Sending the conversation back
            # unchanged lets the server continue where it stopped.
            continue
        if reply.stop_reason != "tool_use":
            # end_turn (finished), max_tokens (cut off) or refusal (declined):
            # in every case there is no tool to run, so the loop ends.
            result.final_text = reply.text
            result.stopped_because = reply.stop_reason
            return result

        # ---- the model asked for one or more tools ---------------------------
        # A single reply may contain SEVERAL tool_use blocks (parallel tool use).
        # Every one of them needs a tool_result, and all results go back together
        # in ONE user message.
        results: list[dict] = []
        for call in reply.tool_uses:
            name, tool_input = call["name"], call.get("input", {})
            record = {"name": name, "input": tool_input, "result": None, "blocked": False}

            # 1. pre-tool hooks: any hook may veto the call.
            reason = None
            for hook in pre_tool or []:
                reason = hook(name, tool_input)
                if reason:
                    break
            if reason:
                record["blocked"] = True
                output, is_error = f"Blocked by policy: {reason}", True
            elif name not in handlers:
                # The model named a tool that does not exist. Tell it so; a clear
                # error lets it recover on the next turn.
                output, is_error = f"Unknown tool {name!r}. Available: {', '.join(handlers)}", True
            else:
                # 2. run the tool. A failure is reported to the model, not raised:
                # the model can often fix its own mistake when it sees the error.
                try:
                    raw = handlers[name](**tool_input)
                    output = raw if isinstance(raw, str) else json.dumps(raw, default=str)
                    is_error = False
                except Exception as error:      # noqa: BLE001 - any tool failure becomes a result
                    output, is_error = f"{type(error).__name__}: {error}", True

            # 3. post-tool hooks: may trim or redact what the model gets to see.
            if not is_error:
                for hook in post_tool or []:
                    output = hook(name, tool_input, output)

            record["result"] = output
            result.tool_calls.append(record)
            tool_result = {"type": "tool_result", "tool_use_id": call["id"], "content": output}
            if is_error:
                tool_result["is_error"] = True
            results.append(tool_result)
            if trace:
                show.block(tool_result)

        history.append({"role": "user", "content": results})

    # The for-loop ran out: the model never said it was done.
    if trace:
        show.note(f"Stopped after {max_turns} turns without a final answer (max_turns reached).")
    return result
