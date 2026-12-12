"""
The Ollama back end: answer a Claude-shaped request with a model on this machine.

WHAT OLLAMA IS
--------------
Ollama is a small server that runs open models locally and exposes them over
HTTP (by default at http://localhost:11434). This module talks to its
`POST /api/chat` endpoint using only the Python standard library.

WHAT THIS MODULE DOES: TRANSLATE
--------------------------------
The lab speaks the Claude Messages API shape. Ollama speaks a different one
(closer to the "chat completions" style). The job here is translation in both
directions. The differences are worth knowing, because the same differences
show up whenever you move a product between model providers:

    Concept            Claude Messages API                 Ollama /api/chat
    -----------------  ----------------------------------  -------------------------------
    system prompt      top-level `system` field            a message with role "system"
    a tool definition  {name, description, input_schema}   {type:"function", function:{name,
                                                             description, parameters}}
    model calls tool   a `tool_use` CONTENT BLOCK inside   a `tool_calls` list on the
                       the assistant message               assistant message
    tool result        a `tool_result` block inside a      a separate message with
                       USER message, matched by id         role "tool"
    image input        an `image` content block            an `images` list on the message
    structured output  output_config.format (JSON schema)  top-level `format` (JSON schema)
    length limit       max_tokens                          options.num_predict
    why it stopped     stop_reason                         done_reason (+ tool_calls present)
    token counts       usage.input_tokens / output_tokens  prompt_eval_count / eval_count

Some Claude features have no local equivalent (server-hosted tools, prompt
caching controls, citations, PDF blocks). Asking for one raises
ProviderFeatureError with an explanation, rather than silently ignoring it.
"""

from __future__ import annotations

import itertools
import json
import urllib.error
import urllib.request
from typing import Any

from ..config import Settings
from ..llm import LabError, ProviderFeatureError, Reply, SetupError, text_of

# Local tool-call ids. Ollama supplies its own ("call_ab12cd34"); we keep those
# when present and invent one otherwise, because the Claude shape requires an id.
_ids = itertools.count(1)

# Remember what we learned about installed models so we ask the server only once.
_capabilities_cache: dict[str, list[str]] = {}
_auto_model_cache: dict[bool, str] = {}
_announced: set[str] = set()

# A model smaller than this is usually too weak to follow tool instructions.
_MIN_USEFUL_BYTES = 3 * 1024**3   # about 3 GB on disk


# --------------------------------------------------------------------------- #
# Talking HTTP to the Ollama server
# --------------------------------------------------------------------------- #

def _http(settings: Settings, path: str, body: dict | None = None, timeout: float = 600):
    """Open a request to the Ollama server and return the response object.

    Errors are turned into SetupError with a concrete fix, because the commonest
    failure by far is simply "Ollama is not running"."""
    url = settings.ollama_host + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail).get("error", detail)
        except ValueError:
            pass
        if error.code == 404:
            raise SetupError(
                f"Ollama does not have the model you asked for ({detail}).\n"
                "  See what is installed:   ollama list\n"
                "  Install one, e.g.:       ollama pull qwen3:8b\n"
                "  Or set LAB_OLLAMA_MODEL=auto in .env to let the lab pick an installed model."
            ) from None
        raise LabError(f"Ollama returned HTTP {error.code}: {detail}") from None
    except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
        raise SetupError(
            f"Could not reach Ollama at {settings.ollama_host} ({error}).\n"
            "  Start it:   open the Ollama app, or run  ollama serve\n"
            "  No Ollama?  Run this lesson without a model:  python run.py <lesson> --offline\n"
            "  Different address?  Set LAB_OLLAMA_URL in .env"
        ) from None


def _json(settings: Settings, path: str, body: dict | None = None) -> dict:
    with _http(settings, path, body, timeout=60) as response:
        return json.load(response)


# --------------------------------------------------------------------------- #
# Choosing a model
# --------------------------------------------------------------------------- #

def capabilities(settings: Settings, model: str) -> list[str]:
    """What a model can do, as Ollama reports it: a list drawn from
    "completion", "tools", "vision", "thinking", "embedding"."""
    if model not in _capabilities_cache:
        info = _json(settings, "/api/show", {"model": model})
        _capabilities_cache[model] = list(info.get("capabilities") or ["completion"])
    return _capabilities_cache[model]


def installed_models(settings: Settings) -> list[dict]:
    """Every installed model as {"name", "size", "capabilities"}, smallest first."""
    models = []
    for entry in _json(settings, "/api/tags").get("models", []):
        name = entry.get("name") or entry.get("model")
        models.append({
            "name": name,
            "size": entry.get("size", 0),
            "capabilities": capabilities(settings, name),
        })
    return sorted(models, key=lambda m: m["size"])


def pick_model(settings: Settings, need_tools: bool) -> str:
    """Decide which local model answers.

    If LAB_OLLAMA_MODEL names a model, use it. If it is "auto" (the default), choose
    the SMALLEST installed chat model that is big enough to be useful and supports
    tool calling (most lessons from module 4 onwards need it). Smallest, because a lesson
    should answer in seconds; you can always name a bigger model in `.env`.

    This is a tiny example of a real product decision covered in lessons/01:
    pick the cheapest model that is good enough for the task, and make the
    choice a setting rather than a constant buried in code."""
    if settings.ollama_model and settings.ollama_model != "auto":
        return settings.ollama_model
    if need_tools in _auto_model_cache:
        return _auto_model_cache[need_tools]

    chat_models = [m for m in installed_models(settings) if "completion" in m["capabilities"]]
    if not chat_models:
        raise SetupError(
            "Ollama is running but has no chat model installed.\n"
            "  Install one (about 5 GB):  ollama pull qwen3:8b\n"
            "  Or run without a model:    python run.py <lesson> --offline"
        )
    # Prefer a tool-capable model for EVERY request, with or without tools, so one
    # model stays loaded for the whole lesson (switching models means waiting for
    # the new one to load into memory).
    candidates = [m for m in chat_models if "tools" in m["capabilities"]] or chat_models
    useful = [m for m in candidates if m["size"] >= _MIN_USEFUL_BYTES] or candidates
    choice = useful[0]["name"]
    _auto_model_cache[True] = _auto_model_cache[False] = choice
    return choice


# --------------------------------------------------------------------------- #
# Translating the request: Claude shape -> Ollama shape
# --------------------------------------------------------------------------- #

def _system_text(system: Any) -> str:
    """Claude accepts the system prompt as a string or as a list of text blocks
    (the list form exists so blocks can carry cache markers). Ollama wants text."""
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    return "\n\n".join(block.get("text", "") for block in system if block.get("type") == "text")


def _document_text(block: dict) -> str:
    """A Claude `document` block holds a file for the model to read. A local model
    can read plain-text documents if we paste them in; PDFs need Claude."""
    source = block.get("source", {})
    title = block.get("title") or "document"
    if source.get("type") == "text":
        body = source.get("data", "")
    elif source.get("type") == "content":
        body = text_of(source.get("content"))
    else:
        raise ProviderFeatureError(
            "This request contains a PDF or uploaded-file document block. Local models "
            "cannot read those; run the lesson with --provider claude."
        )
    return f'<document title="{title}">\n{body}\n</document>'


def to_ollama_messages(system: Any, messages: list[dict]) -> list[dict]:
    """Convert a Claude-shaped conversation to Ollama's message list.

    The interesting part is tools. In the Claude shape, a tool RESULT travels in a
    user message as a `tool_result` block that points back at the call by id. In
    the Ollama shape it is its own message with role "tool" that names the tool.
    So we remember each tool_use id -> tool name while walking the history."""
    out: list[dict] = []
    if _system_text(system):
        out.append({"role": "system", "content": _system_text(system)})

    tool_name_by_id: dict[str, str] = {}

    for message in messages:
        role, content = message["role"], message.get("content")

        if isinstance(content, str):                 # the simple case: plain text
            out.append({"role": role, "content": content})
            continue

        texts: list[str] = []
        images: list[str] = []
        tool_calls: list[dict] = []
        tool_messages: list[dict] = []

        for block in content or []:
            kind = block.get("type")
            if kind == "text":
                texts.append(block.get("text", ""))
            elif kind == "image":
                source = block.get("source", {})
                if source.get("type") != "base64":
                    raise ProviderFeatureError(
                        "Local models need images as base64 data; image URLs and uploaded "
                        "file ids only work with --provider claude."
                    )
                images.append(source["data"])
            elif kind == "document":
                texts.append(_document_text(block))
            elif kind == "tool_use":                 # the assistant asked for a tool
                tool_name_by_id[block["id"]] = block["name"]
                tool_calls.append({
                    "id": block["id"],
                    "function": {"name": block["name"], "arguments": block.get("input", {})},
                })
            elif kind == "tool_result":              # our answer to that request
                result = text_of(block.get("content")) if not isinstance(block.get("content"), str) \
                    else block["content"]
                if block.get("is_error"):
                    result = "ERROR: " + result
                tool_messages.append({
                    "role": "tool",
                    "tool_name": tool_name_by_id.get(block.get("tool_use_id"), "tool"),
                    "content": result,
                })
            elif kind in ("thinking", "redacted_thinking"):
                # Reasoning blocks belong to the model that wrote them. A different
                # model cannot use them, so they are left out of the translation.
                continue
            else:
                raise ProviderFeatureError(
                    f"A local model cannot handle a {kind!r} content block. "
                    "Run the lesson with --provider claude."
                )

        # Tool results first (each as its own message), then any remaining text.
        out.extend(tool_messages)
        if texts or images or tool_calls or not tool_messages:
            entry: dict = {"role": role, "content": "\n".join(t for t in texts if t)}
            if images:
                entry["images"] = images
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
    return out


def to_ollama_tools(tools: list[dict]) -> list[dict]:
    """Convert Claude tool definitions to Ollama's function format.

    A Claude tool is {"name", "description", "input_schema"}; the schema is plain
    JSON Schema, so only the wrapper changes. Claude-only keys on a definition
    (`strict`, `cache_control`, ...) have no local meaning and are dropped.
    Tools that Anthropic hosts (web search, code execution, ...) are identified by
    a `type` such as "web_search_20260209" and cannot run locally."""
    out = []
    for tool in tools:
        if "input_schema" not in tool:
            raise ProviderFeatureError(
                f"Tool {tool.get('name', tool.get('type'))!r} has no input_schema: it is one of "
                "Anthropic's built-in tool types (a server tool that runs on Anthropic's side, "
                "such as web search, or a client tool whose schema Claude already knows, such "
                "as bash or the text editor). Only Claude understands those definitions, so "
                "it only works with --provider claude. To use it locally, describe the tool "
                "yourself with a name, a description and an input_schema."
            )
        out.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool["input_schema"],
            },
        })
    return out


# --------------------------------------------------------------------------- #
# Translating the reply: Ollama shape -> Claude shape
# --------------------------------------------------------------------------- #

def to_claude_content(message: dict) -> list[dict]:
    """Convert Ollama's assistant message into Claude-style content blocks, in the
    order Claude uses: thinking, then text, then tool calls."""
    blocks: list[dict] = []
    if message.get("thinking"):
        blocks.append({"type": "thinking", "thinking": message["thinking"]})
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):          # some models return the JSON as text
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {"_unparsed": arguments}
        blocks.append({
            "type": "tool_use",
            "id": call.get("id") or f"toolu_local_{next(_ids):03d}",
            "name": function.get("name", ""),
            "input": arguments,
        })
    return blocks


def to_claude_stop_reason(final: dict, blocks: list[dict]) -> str:
    """Map Ollama's `done_reason` onto Claude's `stop_reason` values."""
    if any(block["type"] == "tool_use" for block in blocks):
        return "tool_use"
    if final.get("done_reason") == "length":    # ran into num_predict
        return "max_tokens"
    return "end_turn"


# --------------------------------------------------------------------------- #
# send()
# --------------------------------------------------------------------------- #

def send(request: dict, settings: Settings) -> Reply:
    """Translate the request, call Ollama, translate the reply."""
    tools = request["tools"]
    model = request["model"] or pick_model(settings, need_tools=bool(tools))
    if model not in _announced:
        print(f"[lab] local model: {model}  (change with LAB_OLLAMA_MODEL in .env)")
        _announced.add(model)

    options: dict = {"num_predict": request["max_tokens"]}
    if request["temperature"] is not None:
        options["temperature"] = request["temperature"]
    if request["seed"] is not None:
        options["seed"] = request["seed"]
    if request["stop_sequences"]:
        options["stop"] = request["stop_sequences"]

    body: dict = {
        "model": model,
        "messages": to_ollama_messages(request["system"], request["messages"]),
        "options": options,
        "stream": request["on_text"] is not None,
    }
    if tools:
        body["tools"] = to_ollama_tools(tools)
    if request["output_schema"]:
        # Ollama constrains the reply to this JSON Schema while it generates.
        body["format"] = request["output_schema"]
    if "thinking" in capabilities(settings, model):
        # Reasoning models think before answering, which is slower. The lab turns
        # that off unless a lesson asks for it with thinking=True.
        body["think"] = bool(request["thinking"])

    # Lesson-supplied Ollama-specific fields, merged last so they can override.
    extra = dict(request["extra"].get("ollama", {}))
    options.update(extra.pop("options", {}))
    body.update(extra)

    with _http(settings, "/api/chat", body) as response:
        if body["stream"]:
            final, message = _read_stream(response, request["on_text"])
        else:
            final = json.load(response)
            message = final.get("message", {})

    blocks = to_claude_content(message)
    return Reply(
        content=blocks,
        stop_reason=to_claude_stop_reason(final, blocks),
        usage={
            "input_tokens": final.get("prompt_eval_count", 0),
            "output_tokens": final.get("eval_count", 0),
            # Ollama has no cache you control. (It does reuse work for a repeated
            # prompt prefix on its own; that is a speed-up, not a billing feature.)
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
        model=final.get("model", model),
        provider="ollama",
        raw=final,
    )


def _read_stream(response, on_text) -> tuple[dict, dict]:
    """Read Ollama's streaming reply.

    With "stream": true the server sends one JSON object per LINE (a format called
    NDJSON). Each carries a small piece of the message; the last has "done": true
    and the token counts. We pass text pieces to `on_text` as they arrive and also
    stitch the whole message back together so the caller gets a complete Reply.

    (Claude streams differently, as server-sent events with typed events such as
    `content_block_delta`. lessons/02 walks through both.)"""
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[dict] = []
    final: dict = {}
    for raw_line in response:
        line = raw_line.strip()
        if not line:
            continue
        chunk = json.loads(line)
        if chunk.get("error"):
            raise LabError(f"Ollama reported an error mid-stream: {chunk['error']}")
        piece = chunk.get("message", {})
        if piece.get("content"):
            text_parts.append(piece["content"])
            on_text(piece["content"])
        if piece.get("thinking"):
            thinking_parts.append(piece["thinking"])
        if piece.get("tool_calls"):
            tool_calls.extend(piece["tool_calls"])
        if chunk.get("done"):
            final = chunk
    message = {"content": "".join(text_parts), "thinking": "".join(thinking_parts), "tool_calls": tool_calls}
    return final, message
