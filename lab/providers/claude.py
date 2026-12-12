"""
The Claude back end: send the request to the Claude API with the official SDK.

This back end is OPTIONAL. Use it with:

    pip install anthropic
    python run.py <lesson> --provider claude

CREDENTIALS
-----------
`anthropic.Anthropic()` is created with no arguments on purpose. The SDK then
finds credentials by itself, in this order:

    1. the ANTHROPIC_API_KEY environment variable (a line in `.env` works too)
    2. the ANTHROPIC_AUTH_TOKEN environment variable
    3. a sign-in profile created with the `ant auth login` command

Never paste a key into source code. Code is copied, committed and shared; a key
in code leaks sooner or later. lessons/08 covers key handling in depth.

BECAUSE THE LAB ALREADY SPEAKS CLAUDE'S REQUEST SHAPE, THERE IS ALMOST NOTHING
TO TRANSLATE. Compare this file with providers/ollama.py: there, most of the code
converts shapes; here, the request is passed through and only four things are
decided:

    * streaming or not            (the `on_text` callback)
    * structured output           (`output_schema` -> output_config.format)
    * thinking and effort         (adaptive thinking; output_config.effort)
    * the refusal fallback        (ask the API to retry a declined request)
"""

from __future__ import annotations

from typing import Any

from ..config import Settings
from ..llm import LabError, Reply, SetupError

# Models that accept the server-side refusal fallback (see _send_once below).
_FALLBACK_MODELS = (
    "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
)
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

_client = None          # one client for the whole run: it keeps HTTP connections open
_announced: set[str] = set()


def _get_client():
    """Create the SDK client once and reuse it."""
    global _client
    try:
        import anthropic
    except ImportError:
        raise SetupError(
            "The claude back end needs the official SDK, which is not installed.\n"
            "  Install it:        pip install anthropic\n"
            "  Or stay local:     python run.py <lesson> --provider ollama"
        ) from None
    if _client is None:
        # No arguments: the SDK resolves credentials itself (see the module docstring).
        # It also retries transient failures (rate limits, overload, timeouts) twice
        # by default, so lessons do not wrap calls in their own retry loop.
        _client = anthropic.Anthropic()
    return _client, anthropic


def client():
    """The shared SDK client, for lessons that call a Claude API feature directly.

    `chat()` covers the Messages API. A few lessons need other endpoints (token
    counting, message batches, file uploads); they write, for example:

        from lab import claude_client
        client = claude_client()
        client.messages.count_tokens(model=..., messages=[...])

    Raises SetupError with install instructions if the SDK is missing."""
    return _get_client()[0]


def build_kwargs(request: dict, settings: Settings) -> tuple[dict, list[str]]:
    """Turn a lab request into keyword arguments for `messages.create()`.

    Returned separately from the call itself so that lessons (and tests) can look
    at exactly what would be sent without sending anything.
    Returns (kwargs, betas): `betas` lists the beta features the request opts into."""
    model = request["model"] or settings.claude_model
    kwargs: dict[str, Any] = {
        "model": model,
        "max_tokens": request["max_tokens"],
        "messages": request["messages"],
    }
    if request["system"]:
        kwargs["system"] = request["system"]
    if request["tools"]:
        kwargs["tools"] = request["tools"]
    if request["stop_sequences"]:
        kwargs["stop_sequences"] = request["stop_sequences"]

    # `output_config` carries two independent settings.
    output_config: dict[str, Any] = {}
    if request["output_schema"]:
        # Structured outputs: the reply's text is guaranteed to be JSON that
        # matches this schema. (The schema must set additionalProperties: false.)
        output_config["format"] = {"type": "json_schema", "schema": request["output_schema"]}
    effort = request["effort"] or settings.claude_effort
    if effort:
        # Effort trades thoroughness for tokens and time: low | medium | high | xhigh | max.
        output_config["effort"] = effort
    if output_config:
        kwargs["output_config"] = output_config

    if request["thinking"]:
        # "adaptive" lets Claude decide when and how much to reason. Current models
        # think by default; what we add here is `display: "summarized"`, which
        # returns a readable summary of the reasoning instead of an empty block.
        kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}

    # NOT forwarded: temperature and seed. Current Claude models reject the
    # sampling parameters (temperature, top_p, top_k) with a 400 error, and there
    # is no seed. Repeatability on Claude comes from clear instructions, examples
    # and structured outputs, not from a sampling knob.

    # Lesson-supplied Claude-specific fields (cache_control, betas, ...) go last.
    extra = dict(request["extra"].get("claude", {}))
    betas = list(extra.pop("betas", []))
    kwargs.update(extra)
    return kwargs, betas


def send(request: dict, settings: Settings) -> Reply:
    client, anthropic = _get_client()
    kwargs, betas = build_kwargs(request, settings)
    if kwargs["model"] not in _announced:
        # Say where the model came from, so the hint is never misleading: a lesson
        # that pins a model in code is not affected by LAB_CLAUDE_MODEL.
        origin = ("chosen by this lesson" if request["model"]
                  else "change with LAB_CLAUDE_MODEL in .env")
        print(f"[lab] Claude model: {kwargs['model']}  ({origin})")
        _announced.add(kwargs["model"])

    use_fallback = settings.claude_refusal_fallback and kwargs["model"] in _FALLBACK_MODELS
    try:
        try:
            message = _send_once(client, kwargs, betas, request["on_text"], use_fallback)
        except anthropic.BadRequestError as error:
            # If this account or platform does not accept the fallback option, say so
            # and carry on without it rather than failing every lesson.
            if use_fallback and "fallback" in str(error).lower():
                print("[lab] The refusal fallback was not accepted here; continuing without it.")
                message = _send_once(client, kwargs, betas, request["on_text"], False)
            else:
                raise
    except anthropic.AuthenticationError:
        raise SetupError(
            "Claude rejected the credentials.\n"
            "  Sign in:            ant auth login\n"
            "  Or use an API key:  put ANTHROPIC_API_KEY=... in the .env file\n"
            "  Or stay local:      python run.py <lesson> --provider ollama"
        ) from None
    except anthropic.APIConnectionError as error:
        raise SetupError(f"Could not reach the Claude API: {error}") from None
    except TypeError as error:
        # The SDK raises TypeError when it cannot find any credentials at all.
        if "auth" in str(error).lower() or "api_key" in str(error).lower():
            raise SetupError(
                "No Claude credentials were found.\n"
                "  Sign in:            ant auth login\n"
                "  Or use an API key:  put ANTHROPIC_API_KEY=... in the .env file\n"
                "  Or stay local:      python run.py <lesson> --provider ollama"
            ) from None
        raise

    data = message.to_dict()      # the SDK returns typed objects; lessons use plain dicts
    return Reply(
        content=data.get("content", []),
        stop_reason=data.get("stop_reason") or "end_turn",
        usage=data.get("usage", {}),
        model=data.get("model", kwargs["model"]),
        provider="claude",
        stop_details=data.get("stop_details"),
        raw=message,
    )


def _send_once(client, kwargs: dict, betas: list[str], on_text, use_fallback: bool):
    """Make one API call, streaming or not, and return the final message object."""
    kwargs = dict(kwargs)
    betas = list(betas)

    if use_fallback:
        # A safety classifier can decline a request: the call succeeds (HTTP 200)
        # but stop_reason is "refusal". With `fallbacks`, the API itself re-runs a
        # declined request on another model inside the same call. "default" lets
        # the API choose the fallback model. Turn this off with
        # LAB_CLAUDE_REFUSAL_FALLBACK=off in .env.
        # A lesson may already have asked for this itself (through extra), so add
        # the beta only once and keep any `fallbacks` value the lesson chose.
        if _FALLBACK_BETA not in betas:
            betas.append(_FALLBACK_BETA)
        kwargs.setdefault("fallbacks", "default")

    # Beta features live under `client.beta.messages` and are named in `betas`.
    api = client.beta.messages if betas else client.messages
    if betas:
        kwargs["betas"] = betas

    if on_text is None:
        return api.create(**kwargs)

    # Streaming: text arrives piece by piece. `text_stream` yields just the text;
    # `get_final_message()` then gives the complete message, exactly as a
    # non-streaming call would have returned it.
    with api.stream(**kwargs) as stream:
        for piece in stream.text_stream:
            on_text(piece)
        return stream.get_final_message()


def describe_request(request: dict, settings: Settings) -> dict:
    """The keyword arguments a lesson's request would send to Claude.
    Used by lessons that want to SHOW a Claude request while running locally.

    One thing is added only at send time and is therefore not shown here: the
    refusal fallback. For the models in _FALLBACK_MODELS, and unless
    LAB_CLAUDE_REFUSAL_FALLBACK=off, `send()` also adds fallbacks="default" and
    the server-side-fallback beta (see `_send_once`). It is left out so that the
    printed request shows only what the lesson itself asked for."""
    kwargs, betas = build_kwargs(request, settings)
    if betas:
        kwargs["betas"] = betas
    return kwargs


__all__ = ["send", "build_kwargs", "describe_request", "LabError"]
