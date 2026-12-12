"""
What a request costs: a small price table and the arithmetic that goes with it.

READ THIS FIRST: PRICES CHANGE
------------------------------
The numbers below are a snapshot of Anthropic's first-party API list prices,
recorded in November 2026. They are here so the cost lessons can do real
arithmetic. Before you quote a number to anyone, check the current pricing page:
https://platform.claude.com/docs/en/about-claude/pricing

HOW CLAUDE API PRICING WORKS
----------------------------
You pay per TOKEN (a token is a piece of a word; see lessons/01), and the price
depends on what kind of token it is:

    input tokens         everything you send: system prompt, tools, history, question
    output tokens        everything the model writes, INCLUDING its thinking.
                         Output costs about 5x input, so long answers and deep
                         reasoning dominate many bills.
    cache write tokens   input you asked the API to remember (prompt caching).
                         Costs MORE than normal input: 1.25x for a 5-minute cache
                         entry, 2x for a 1-hour entry.
    cache read tokens    input served from that cache on a later request.
                         Costs FAR LESS than normal input (5% to 10% on most models).

Two discounts stack on top:

    batch processing     send requests through the Message Batches API and accept
                         an answer within 24 hours instead of right now: 50% off
                         both input and output.

Prices are quoted in US dollars per MILLION tokens ("per MTok").
"""

from __future__ import annotations

from dataclasses import dataclass

PRICE_SNAPSHOT = "November 2026"

# Multipliers applied to a model's base INPUT price.
CACHE_WRITE_5M = 1.25     # writing a cache entry that lives 5 minutes
CACHE_WRITE_1H = 2.00     # writing a cache entry that lives 1 hour
BATCH_DISCOUNT = 0.50     # Message Batches API: half price


@dataclass(frozen=True)
class ModelPrice:
    """List prices for one model, in dollars per million tokens."""

    model: str            # the model id you put in a request
    tier: str             # a plain-language description of where it sits
    input: float          # normal input tokens
    output: float         # output tokens (thinking included)
    cache_read: float     # input tokens served from the prompt cache
    context_window: int   # most tokens the model can consider in one request
    max_output: int       # most tokens it can write in one reply
    # Some models have a SECOND rate card for long prompts. When one request's
    # prompt (input + cache writes + cache reads) is longer than
    # `long_prompt_over` tokens, every token in that request is billed at the
    # long-prompt prices instead. 0 means the model has one rate card only.
    long_prompt_over: int = 0
    long_input: float = 0.0
    long_output: float = 0.0
    long_cache_read: float = 0.0


# The current models. One per tier: larger models reason better and cost more;
# smaller models are faster and cheaper. Choosing between them is lessons/01.
MODELS: dict[str, ModelPrice] = {
    p.model: p
    for p in (
        ModelPrice("claude-fable-5-2", "most capable; hardest reasoning and longest agent runs",
                   input=8.00, output=40.00, cache_read=0.20, context_window=1_000_000, max_output=128_000),
        ModelPrice("claude-opus-5-5", "the general-purpose default for agents and knowledge work",
                   input=4.00, output=20.00, cache_read=0.20, context_window=1_000_000, max_output=128_000),
        ModelPrice("claude-sonnet-5-5", "fast and capable; everyday coding and high-volume work",
                   input=2.00, output=10.00, cache_read=0.10, context_window=1_000_000, max_output=128_000),
        # Haiku 5.5 has two rate cards, chosen by prompt length: $0.10 / $0.50 for
        # a prompt of 100K tokens or fewer, $0.50 / $2.50 above that. Cache reads
        # are one tenth of the input rate on both cards ($0.01, then $0.05), and
        # cache writes use the usual 1.25x / 2x multipliers of the input rate.
        ModelPrice("claude-haiku-5-5", "smallest and fastest; simple, high-volume, latency-sensitive tasks",
                   input=0.10, output=0.50, cache_read=0.01, context_window=1_000_000, max_output=128_000,
                   long_prompt_over=100_000, long_input=0.50, long_output=2.50, long_cache_read=0.05),
    )
}


def cost_usd(
    model: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_write_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_ttl: str = "5m",
    cache_write_1h_tokens: int = 0,
    batch: bool = False,
    long_prompt: bool | None = None,
) -> float:
    """The list-price cost of ONE request, in dollars.

    The four token counts correspond to the fields of `usage` in a Messages API
    response:

        input_tokens          usage.input_tokens  (the part NOT involved in caching)
        cache_write_tokens    usage.cache_creation_input_tokens
        cache_read_tokens     usage.cache_read_input_tokens
        output_tokens         usage.output_tokens

    The total prompt size is the SUM of the first three: `input_tokens` on its own
    is only the uncached remainder, which surprises people reading usage for the
    first time.

    Cache writes: `cache_write_tokens` are priced at the `cache_ttl` multiplier.
    A request that writes BOTH kinds of entry can put its 1-hour writes in
    `cache_write_1h_tokens` instead (always priced at the 1-hour multiplier).

    Long prompts: for a model with two rate cards (see ModelPrice), the card is
    chosen from this request's prompt size. `long_prompt=None` decides that
    automatically, which is right for one request. If you add up the usage of
    MANY requests before costing it, pass long_prompt=False (or True) yourself:
    a sum of short prompts is not a long prompt.
    """
    price = MODELS[model]
    prompt_tokens = input_tokens + cache_write_tokens + cache_write_1h_tokens + cache_read_tokens
    if long_prompt is None:
        long_prompt = bool(price.long_prompt_over) and prompt_tokens > price.long_prompt_over
    if long_prompt and price.long_prompt_over:
        rate_in, rate_out, rate_read = price.long_input, price.long_output, price.long_cache_read
    else:
        rate_in, rate_out, rate_read = price.input, price.output, price.cache_read
    write_multiplier = CACHE_WRITE_1H if cache_ttl == "1h" else CACHE_WRITE_5M
    dollars = (
        input_tokens * rate_in
        + cache_write_tokens * rate_in * write_multiplier
        + cache_write_1h_tokens * rate_in * CACHE_WRITE_1H
        + cache_read_tokens * rate_read
        + output_tokens * rate_out
    ) / 1_000_000
    return dollars * (BATCH_DISCOUNT if batch else 1.0)


def cost_of_usage(model: str, usage: dict, *, cache_ttl: str = "5m", batch: bool = False,
                  long_prompt: bool | None = None) -> float:
    """The cost of a real reply, straight from its `usage` dict.

    When the response breaks its cache writes down by lifetime
    (usage["cache_creation"] = {"ephemeral_5m_input_tokens": ...,
    "ephemeral_1h_input_tokens": ...}), each part is priced at its own
    multiplier and `cache_ttl` is ignored. Otherwise all cache writes are priced
    at `cache_ttl`."""
    split = usage.get("cache_creation") or {}
    if isinstance(split, dict) and ("ephemeral_5m_input_tokens" in split
                                    or "ephemeral_1h_input_tokens" in split):
        writes_5m = split.get("ephemeral_5m_input_tokens", 0) or 0
        writes_1h = split.get("ephemeral_1h_input_tokens", 0) or 0
        cache_ttl = "5m"
    else:
        writes_5m = usage.get("cache_creation_input_tokens", 0) or 0
        writes_1h = 0
    return cost_usd(
        model,
        input_tokens=usage.get("input_tokens", 0) or 0,
        output_tokens=usage.get("output_tokens", 0) or 0,
        cache_write_tokens=writes_5m,
        cache_write_1h_tokens=writes_1h,
        cache_read_tokens=usage.get("cache_read_input_tokens", 0) or 0,
        cache_ttl=cache_ttl,
        batch=batch,
        long_prompt=long_prompt,
    )
