"""
Generator for 06_usage_log.jsonl, the synthetic usage log read by lesson 1.6.

Run it to rebuild the log after changing the numbers below:

    python lessons/01_models_and_cost/data/06_make_usage_log.py

The log is ONE DAY of traffic from a pretend bicycle-workshop product, one JSON
object per line, one line per request. Every number is invented: the point is the
SHAPE of each route, which is built so that each one has a different cost driver.

    support_chat     the same large system prompt and tool list on every call,
                     short questions, nothing cached
    nightly_tagging  a scheduled job nobody waits for, sent at the standard rate
    report_writer    long answers with a lot of thinking, a max_tokens cap that
                     cuts some of them off, each cut-off attempt retried
    triage_agent     a tool loop: every turn re-sends a history that keeps growing

Each line holds what an application should log for every request: a timestamp, a
route name, the model, a task id, the `usage` object exactly as the API returned
it, and the stop reason.

The same seed always produces the same file. Change SEED for different traffic.
"""

import json
import random
from datetime import datetime, timedelta
from pathlib import Path

SEED = 6
DAY = datetime(2026, 11, 18)
OUT_FILE = Path(__file__).resolve().parent / "06_usage_log.jsonl"

# ---- numbers worth changing ------------------------------------------------
SUPPORT_PREFIX_TOKENS = 6000      # system prompt + tool list sent on every chat call
SUPPORT_MEAN_GAP_SECONDS = 240    # average pause between two chat requests
TAGGING_REQUESTS = 120            # size of the nightly job
REPORT_TASKS = 35                 # reports written during the day
REPORT_MAX_TOKENS = 4096          # the cap the report route sends as max_tokens
AGENT_TASKS = 6                   # triage tasks; each one is a tool loop
AGENT_TURNS = 8                   # model calls per triage task


def record(when, route, model, task_id, input_tokens, output_tokens, thinking_tokens, stop_reason):
    """One log line. `usage` mirrors the usage object of a Messages API response."""
    return {
        "ts": when.isoformat(timespec="seconds"),
        "route": route,
        "model": model,
        "task_id": task_id,
        "usage": {
            "input_tokens": input_tokens,
            "cache_creation_input_tokens": 0,      # nothing in this product uses caching yet
            "cache_read_input_tokens": 0,
            "output_tokens": output_tokens,         # thinking is INSIDE this number
            "output_tokens_details": {"thinking_tokens": thinking_tokens},
            "service_tier": "standard",             # "batch" would mean it went through a batch
        },
        "stop_reason": stop_reason,
    }


def support_chat(rng):
    rows, when, number = [], DAY.replace(hour=9), 0
    while when < DAY.replace(hour=17):
        number += 1
        output = rng.randint(120, 260)
        rows.append(record(when, "support_chat", "claude-opus-5-5", f"chat-{number:04d}",
                           SUPPORT_PREFIX_TOKENS + rng.randint(60, 260), output,
                           rng.randint(20, 60), "end_turn"))
        # Exponential gaps: many short pauses and a few long ones, like real arrivals.
        when += timedelta(seconds=max(5, round(rng.expovariate(1 / SUPPORT_MEAN_GAP_SECONDS))))
    return rows


def nightly_tagging(rng):
    rows, when = [], DAY.replace(hour=2)
    for number in range(1, TAGGING_REQUESTS + 1):
        rows.append(record(when, "nightly_tagging", "claude-sonnet-5-5", f"tag-{number:04d}",
                           rng.randint(1800, 3000), rng.randint(100, 180),
                           rng.randint(30, 70), "end_turn"))
        when += timedelta(seconds=rng.randint(20, 30))
    return rows


def report_writer(rng):
    rows, when = [], DAY.replace(hour=10)
    for number in range(1, REPORT_TASKS + 1):
        prompt = rng.randint(2500, 3500)
        while True:                      # one attempt per pass; repeat until one fits the cap
            thinking, visible = rng.randint(1800, 3000), rng.randint(920, 1520)
            if thinking + visible <= REPORT_MAX_TOKENS:
                rows.append(record(when, "report_writer", "claude-opus-5-5", f"report-{number:03d}",
                                   prompt, thinking + visible, thinking, "end_turn"))
                break
            # The cap was reached: the reply is cut off, billed in full, and retried.
            rows.append(record(when, "report_writer", "claude-opus-5-5", f"report-{number:03d}",
                               prompt, REPORT_MAX_TOKENS, thinking, "max_tokens"))
            when += timedelta(seconds=rng.randint(60, 90))
        when += timedelta(seconds=rng.randint(480, 720))
    return rows


def triage_agent(rng):
    rows = []
    for number in range(1, AGENT_TASKS + 1):
        when = DAY.replace(hour=10 + number, minute=5)
        prompt = rng.randint(2200, 2800)             # system prompt, tools, the task
        for turn in range(1, AGENT_TURNS + 1):
            output = rng.randint(250, 450)
            last = turn == AGENT_TURNS
            rows.append(record(when, "triage_agent", "claude-opus-5-5", f"triage-{number:02d}",
                               prompt, output, rng.randint(80, 200),
                               "end_turn" if last else "tool_use"))
            # The next request re-sends everything, plus this reply, plus a tool result.
            prompt += output + rng.randint(1400, 2200)
            when += timedelta(seconds=rng.randint(12, 20))
    return rows


def main():
    rng = random.Random(SEED)
    rows = support_chat(rng) + nightly_tagging(rng) + report_writer(rng) + triage_agent(rng)
    rows.sort(key=lambda row: row["ts"])
    with OUT_FILE.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} records to {OUT_FILE.name}")


if __name__ == "__main__":
    main()
