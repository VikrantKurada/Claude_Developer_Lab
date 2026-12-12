"""
The offline back end: no model at all, just scripted replies.

WHY HAVE A BACK END THAT IS NOT A MODEL?
----------------------------------------
1. Determinism. A real model can word things differently on every run. A lesson
   about, say, how an agent loop handles a tool error is much easier to follow
   when the "model" does exactly the same thing each time.
2. Testing. `tests/` runs every lesson against this back end, so the whole lab
   can be checked in seconds with no model and no network. Production teams use
   the same trick: test the code AROUND the model with fixed replies, and test
   the model's behaviour separately with evaluations (lessons/07).
3. Convenience. The lessons run on a machine with nothing installed.

WHAT IT STILL IMITATES
----------------------
The reply has the real shape (content blocks, stop_reason, usage), and two API
behaviours are imitated because lessons rely on them:

    * `max_tokens`: a scripted text longer than the limit is cut off and the
      stop_reason becomes "max_tokens", just as a real reply would be;
    * `stop_sequences`: text is cut at the first stop sequence and the
      stop_reason becomes "stop_sequence".

Token counts are ESTIMATES (about four characters per token).
"""

from __future__ import annotations

import itertools
from typing import Any

from ..config import Settings
from ..llm import LabError, Reply, Script, estimate_tokens, text_of

# Real tool-call ids look like "toolu_01A09q90qw90lq917835lq9". Offline we just
# count upwards so traces are stable from run to run.
_ids = itertools.count(1)


def _to_blocks(item: Any) -> tuple[list[dict], dict]:
    """Turn one scripted item into content blocks, plus any overrides it carries.

    Accepted forms:
        "some text"                          -> a text block
        {"tool": "name", "input": {...}}     -> a tool_use block (see llm.tool_call)
        {"text": "...", "stop_reason": ...}  -> text with an explicit stop reason
        {"thinking": "..."}                  -> a thinking block
        {"type": ...}                        -> an already-built content block
        [item, item, ...]                    -> several blocks in one reply
    """
    overrides: dict = {}
    if isinstance(item, str):
        return [{"type": "text", "text": item}], overrides
    if isinstance(item, list):
        blocks: list[dict] = []
        for part in item:
            sub_blocks, sub_overrides = _to_blocks(part)
            blocks += sub_blocks
            overrides.update(sub_overrides)
        return blocks, overrides
    if isinstance(item, dict):
        if "type" in item:                       # a ready-made block
            return [dict(item)], overrides
        blocks = []
        if "thinking" in item:
            blocks.append({"type": "thinking", "thinking": item["thinking"]})
        if "text" in item:
            blocks.append({"type": "text", "text": item["text"]})
        if "tool" in item:
            blocks.append({
                "type": "tool_use",
                "id": f"toolu_offline_{next(_ids):03d}",
                "name": item["tool"],
                "input": dict(item.get("input", {})),
            })
        for key in ("stop_reason", "usage", "stop_details"):
            if key in item:
                overrides[key] = item[key]
        if not blocks and not overrides:
            raise LabError(f"Scripted reply {item!r} has no text, tool or thinking.")
        return blocks, overrides
    raise LabError(f"Cannot use {type(item).__name__} as a scripted reply.")


def send(request: dict, settings: Settings) -> Reply:
    """Build a Reply from the lesson's scripted answer."""
    scripted = request["offline"]
    if scripted is None:
        raise LabError(
            "This call has no scripted reply, so it cannot run on the offline back end.\n"
            "Run the lesson with a model instead:  python run.py <lesson> --provider ollama"
        )
    if isinstance(scripted, Script):
        scripted = scripted.next(request)
    elif callable(scripted):
        scripted = scripted(request)

    blocks, overrides = _to_blocks(scripted)
    stop_reason = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"

    # Imitate stop sequences: cut the text at the first one that appears.
    for block in blocks:
        if block["type"] != "text":
            continue
        for stop in request["stop_sequences"]:
            if stop and stop in block["text"]:
                block["text"] = block["text"].split(stop, 1)[0]
                stop_reason = "stop_sequence"

    # Imitate the max_tokens ceiling: keep roughly max_tokens worth of text.
    budget_chars = request["max_tokens"] * 4
    for block in blocks:
        if block["type"] == "text" and len(block["text"]) > budget_chars:
            block["text"] = block["text"][:budget_chars]
            stop_reason = "max_tokens"

    # Imitate streaming: hand the text to the callback a few characters at a time,
    # the way a real model delivers it piece by piece.
    if request["on_text"] is not None:
        for block in blocks:
            if block["type"] == "text":
                text = block["text"]
                for start in range(0, len(text), 12):
                    request["on_text"](text[start:start + 12])

    # Estimate usage from the size of what went in and what came out.
    system = request["system"]
    prompt_text = system if isinstance(system, str) else text_of(system)
    for message in request["messages"]:
        prompt_text += "\n" + text_of(message.get("content"))
    for tool in request["tools"]:
        prompt_text += "\n" + str(tool)
    reply_text = "".join(
        b.get("text", "") + b.get("thinking", "") + str(b.get("input", "")) for b in blocks
    )
    usage = {
        "input_tokens": estimate_tokens(prompt_text),
        "output_tokens": estimate_tokens(reply_text),
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    usage.update(overrides.get("usage", {}))

    return Reply(
        content=blocks,
        stop_reason=overrides.get("stop_reason", stop_reason),
        usage=usage,
        model="offline-script",
        provider="offline",
        stop_details=overrides.get("stop_details"),
        raw=scripted,
    )
