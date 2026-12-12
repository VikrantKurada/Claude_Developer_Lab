"""
One function, `chat()`, that every lesson uses to talk to a model.

THE IDEA
--------
Lessons are written in the vocabulary of the Claude Messages API, because that
is the vocabulary you will use in production:

    * a request is a list of MESSAGES, each with a role ("user" / "assistant")
      and content;
    * content is either a plain string or a list of CONTENT BLOCKS
      ({"type": "text"}, {"type": "image"}, {"type": "tool_use"},
       {"type": "tool_result"}, {"type": "thinking"}, ...);
    * tools are described with a name, a description and an `input_schema`;
    * a reply comes back as content blocks plus a `stop_reason` and `usage`.

`chat()` accepts a request in that shape and hands it to whichever back end is
configured (see lab/config.py):

    offline  ->  lab/providers/offline.py   plays back a scripted reply
    ollama   ->  lab/providers/ollama.py    translates to a local model and back
    claude   ->  lab/providers/claude.py    sends it to Claude with the official SDK

So you learn one request shape, run it free on your own machine, and can point
the same lesson at Claude by changing one setting.

WHAT THIS FILE IS NOT
---------------------
It is not a framework and it hides very little. Open the provider files: each
is short and commented, and reading them is itself a lesson in how two model
APIs differ (see lessons/02_messages_api).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .config import Settings, get_settings


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #

class LabError(Exception):
    """Base class for problems raised by the lab itself (not by your lesson code)."""


class SetupError(LabError):
    """Something on this machine is not ready: Ollama is not running, a package is
    missing, no credentials were found. The message always says how to fix it."""


class ProviderFeatureError(LabError):
    """The lesson asked for something the selected back end cannot do, for example
    a Claude-hosted server tool while running on a local model."""


# --------------------------------------------------------------------------- #
# The reply object
# --------------------------------------------------------------------------- #

@dataclass
class Reply:
    """What `chat()` returns: a model reply in Claude Messages API shape.

    Attributes mirror the fields of a real Messages API response:

    content       list of content blocks (dicts). A reply can hold several blocks,
                  e.g. a thinking block, then text, then two tool_use blocks.
    stop_reason   WHY generation stopped. Always check it before using the content:
                    "end_turn"       the model finished what it wanted to say
                    "max_tokens"     it was cut off by the max_tokens limit
                    "stop_sequence"  it produced one of your stop sequences
                    "tool_use"       it wants you to run a tool and report back
                    "pause_turn"     a server-side tool turn paused; send it back to continue
                    "refusal"        a safety classifier declined the request
    usage         token counts: input_tokens, output_tokens and, on Claude,
                  cache_creation_input_tokens / cache_read_input_tokens.
    model         the model that actually answered.
    provider      "offline", "ollama" or "claude".
    stop_details  extra detail when stop_reason is "refusal" (else None).
    seconds       wall-clock time the call took.
    raw           the back end's own response object, untouched, for the curious.
    """

    content: list[dict]
    stop_reason: str
    usage: dict
    model: str
    provider: str
    stop_details: dict | None = None
    seconds: float = 0.0
    raw: Any = field(default=None, repr=False)

    @property
    def text(self) -> str:
        """All text blocks joined together. Convenient, but remember a reply may
        contain no text at all (for example when it is only a tool call)."""
        return "".join(b.get("text", "") for b in self.content if b.get("type") == "text")

    @property
    def tool_uses(self) -> list[dict]:
        """The tool_use blocks: each has an `id`, a `name` and an `input` dict."""
        return [b for b in self.content if b.get("type") == "tool_use"]

    @property
    def thinking(self) -> str:
        """The model's reasoning summary, when it produced one and it is visible."""
        return "".join(b.get("thinking", "") for b in self.content if b.get("type") == "thinking")

    def as_message(self) -> dict:
        """This reply as an assistant message, ready to append to your history.

        IMPORTANT: append the WHOLE content list, not just the text. Tool calls,
        thinking blocks and other special blocks must be sent back unchanged or
        the next request is rejected (or silently loses state)."""
        return {"role": "assistant", "content": self.content}


# --------------------------------------------------------------------------- #
# Scripted replies for the offline back end
# --------------------------------------------------------------------------- #

def tool_call(name: str, **tool_input: Any) -> dict:
    """Describe a scripted tool call for the offline back end.

        offline=tool_call("get_weather", city="Paris")

    reads better in a lesson than the raw dict it produces."""
    return {"tool": name, "input": tool_input}


class Script:
    """A sequence of scripted replies, handed out one per `chat()` call.

    An agent loop calls the model several times. Offline, each call needs the
    NEXT canned reply, so the lesson builds one Script and passes the same object
    on every call:

        script = Script([
            tool_call("search_orders", customer="C-104"),   # turn 1: model asks for a tool
            "Your order ships on Friday.",                   # turn 2: model answers
        ])
        reply = chat(messages, tools=TOOLS, offline=script)

    When the script runs out it repeats its last entry, so a loop that calls the
    model once more than expected ends cleanly instead of crashing.
    """

    def __init__(self, replies: Iterable[Any]):
        self.replies = list(replies)
        if not self.replies:
            raise ValueError("A Script needs at least one reply.")
        self.position = 0

    def next(self, request: dict) -> Any:
        item = self.replies[min(self.position, len(self.replies) - 1)]
        self.position += 1
        # An entry may be a function of the request, e.g. to quote a tool result back.
        return item(request) if callable(item) else item


# --------------------------------------------------------------------------- #
# chat()
# --------------------------------------------------------------------------- #

def chat(
    messages: list[dict],
    *,
    system: str | list[dict] | None = None,
    tools: list[dict] | None = None,
    max_tokens: int = 1024,
    temperature: float | None = None,
    seed: int | None = None,
    stop_sequences: list[str] | None = None,
    output_schema: dict | None = None,
    thinking: bool | None = None,
    effort: str | None = None,
    on_text: Callable[[str], None] | None = None,
    offline: Any = None,
    provider: str | None = None,
    model: str | None = None,
    extra: dict | None = None,
) -> Reply:
    """Send one request to the configured model and return its reply.

    Parameters (the ones that exist on the Claude Messages API keep its names)
    ---------------------------------------------------------------------------
    messages        The conversation so far. The API is STATELESS: the model
                    remembers nothing between calls, so you send the full history
                    every time.
    system          The system prompt: standing instructions and context. A string,
                    or a list of text blocks when you need cache breakpoints.
    tools           Tool definitions: [{"name", "description", "input_schema"}, ...].
    max_tokens      A hard ceiling on the length of THIS reply. The model does not
                    know the number; if it is reached the reply is simply cut off
                    and stop_reason is "max_tokens".
    temperature     Randomness of sampling, 0 = most repeatable. Honoured by local
                    models. NOT sent to Claude: current Claude models reject the
                    sampling parameters, so behaviour is steered with the prompt,
                    structured outputs and effort instead (lessons/01 explains).
    seed            Fixes the random sequence on a local model, for repeatable runs.
    stop_sequences  Strings that end generation the moment the model produces one.
    output_schema   A JSON Schema the reply must satisfy ("structured outputs").
    thinking        True asks for visible reasoning where the model supports it.
    effort          How hard Claude should work: low / medium / high / xhigh / max.
                    Ignored by other back ends.
    on_text         A callback that receives text as it is generated (streaming).
    offline         The scripted reply used ONLY by the offline back end: a string,
                    a `tool_call(...)`, a list of those, a `Script`, or a function
                    taking the request and returning one of them.
    provider/model  Override the configured back end or model for this one call.
    extra           Back-end specific request fields, passed through untouched:
                    {"claude": {...}, "ollama": {...}}. Used by lessons that
                    demonstrate one platform's own features.
    """
    settings: Settings = get_settings()
    chosen = (provider or settings.provider).lower()

    # Everything the back ends need, gathered into one plain dict. Keeping the
    # request a plain dict (not an object) means a lesson can print it and you
    # see exactly what would be sent.
    request = {
        "messages": messages,
        "system": system,
        "tools": tools or [],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stop_sequences": stop_sequences or [],
        "output_schema": output_schema,
        "thinking": thinking,
        "effort": effort,
        "on_text": on_text,
        "offline": offline,
        "model": model,
        "extra": extra or {},
    }

    if settings.show_requests:
        printable = {k: v for k, v in request.items() if k not in ("on_text", "offline")}
        print("--- request ---")
        print(json.dumps(printable, indent=2, default=str))

    # Import the back end only when it is needed. `claude` pulls in the
    # `anthropic` package; someone running on Ollama should not need it installed.
    started = time.perf_counter()
    if chosen == "offline":
        from .providers import offline as backend
    elif chosen == "ollama":
        from .providers import ollama as backend
    elif chosen == "claude":
        from .providers import claude as backend
    else:
        raise ValueError(f"Unknown provider {chosen!r}. Use ollama, claude or offline.")

    reply: Reply = backend.send(request, settings)
    reply.seconds = time.perf_counter() - started
    return reply


def claude_request(messages: list[dict], **options: Any) -> dict:
    """The exact keyword arguments this request WOULD send to the Claude API,
    without sending anything.

    Lessons use it to show a correct Claude request while you run on a local
    model. It takes the same arguments as `chat()` and works even when the
    `anthropic` package is not installed, because building a request is just
    building a dictionary."""
    from .providers.claude import describe_request

    request = {
        "messages": messages,
        "system": options.get("system"),
        "tools": options.get("tools") or [],
        "max_tokens": options.get("max_tokens", 1024),
        "temperature": options.get("temperature"),
        "seed": options.get("seed"),
        "stop_sequences": options.get("stop_sequences") or [],
        "output_schema": options.get("output_schema"),
        "thinking": options.get("thinking"),
        "effort": options.get("effort"),
        "on_text": None,
        "offline": None,
        "model": options.get("model"),
        "extra": options.get("extra") or {},
    }
    return describe_request(request, get_settings())


def claude_client():
    """The official SDK client, for the few lessons that call a Claude API feature
    `chat()` does not wrap (token counting, batches, files). Only meaningful when
    the claude back end is selected; see lab/providers/claude.py."""
    from .providers.claude import client

    return client()


def claude_model() -> str:
    """The configured Claude model id (LAB_CLAUDE_MODEL, default claude-opus-5-5)."""
    return get_settings().claude_model


def current_provider() -> str:
    """The back end that `chat()` will use right now. Lessons use this to explain
    what you are looking at, e.g. "this part needs the claude back end"."""
    return get_settings().provider


# --------------------------------------------------------------------------- #
# Small helpers shared by the back ends and by lessons
# --------------------------------------------------------------------------- #

def estimate_tokens(text: str) -> int:
    """A ROUGH token estimate: about four characters of English per token.

    Real tokenizers split text into sub-word pieces and differ from model to
    model, so for real numbers ask the model's own counter. On Claude that is
    the `messages.count_tokens` endpoint, whose count is itself documented as an
    estimate that can differ slightly from what the request is billed; the
    `usage` block of the actual reply is the billed figure. A local model reports
    its counts in its reply.
    This estimate exists so the offline back end can report plausible usage and
    so lessons can reason about size without a network call."""
    return max(1, round(len(text) / 4)) if text else 0


def text_of(content: str | list[dict] | None) -> str:
    """Flatten message content to plain text: a string is returned as is, a list
    of blocks gives the text of its text blocks and the content of tool results."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        kind = block.get("type")
        if kind == "text":
            parts.append(block.get("text", ""))
        elif kind == "tool_result":
            parts.append(text_of(block.get("content")))
        elif kind == "tool_use":
            parts.append(json.dumps(block.get("input", {})))
    return "\n".join(p for p in parts if p)
