"""
Tests for the shared toolkit in lab/: the offline back end, the Ollama
translation functions, the Claude request builder, the agent loop and pricing.

None of these tests needs a model or a network connection. The translation
functions are pure (data in, data out), which is exactly what makes an adapter
easy to test: you can check the shapes without calling anything.

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["LAB_PROVIDER"] = "offline"

from lab import Script, chat, claude_request, run_agent, tool_call  # noqa: E402
from lab.pricing import cost_of_usage, cost_usd  # noqa: E402
from lab.providers import ollama  # noqa: E402

WEATHER_TOOL = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    },
}


class OfflineBackEnd(unittest.TestCase):
    def test_text_reply(self) -> None:
        reply = chat([{"role": "user", "content": "hi"}], offline="hello")
        self.assertEqual(reply.text, "hello")
        self.assertEqual(reply.stop_reason, "end_turn")
        self.assertEqual(reply.provider, "offline")

    def test_tool_call_reply(self) -> None:
        reply = chat([{"role": "user", "content": "weather?"}], tools=[WEATHER_TOOL],
                     offline=tool_call("get_weather", city="Paris"))
        self.assertEqual(reply.stop_reason, "tool_use")
        self.assertEqual(reply.tool_uses[0]["input"], {"city": "Paris"})

    def test_max_tokens_cuts_the_reply(self) -> None:
        reply = chat([{"role": "user", "content": "go"}], max_tokens=5, offline="word " * 100)
        self.assertEqual(reply.stop_reason, "max_tokens")
        self.assertLessEqual(len(reply.text), 20)

    def test_stop_sequence_cuts_the_reply(self) -> None:
        reply = chat([{"role": "user", "content": "go"}], stop_sequences=["END"],
                     offline="first part END second part")
        self.assertEqual(reply.stop_reason, "stop_sequence")
        self.assertEqual(reply.text, "first part ")

    def test_script_hands_out_replies_in_order(self) -> None:
        script = Script(["one", "two"])
        texts = [chat([{"role": "user", "content": "x"}], offline=script).text for _ in range(3)]
        self.assertEqual(texts, ["one", "two", "two"])      # the last entry repeats

    def test_streaming_callback_receives_the_text(self) -> None:
        pieces: list[str] = []
        chat([{"role": "user", "content": "x"}], offline="streamed text", on_text=pieces.append)
        self.assertEqual("".join(pieces), "streamed text")


class OllamaTranslation(unittest.TestCase):
    def test_system_prompt_becomes_a_system_message(self) -> None:
        out = ollama.to_ollama_messages("be brief", [{"role": "user", "content": "hi"}])
        self.assertEqual(out[0], {"role": "system", "content": "be brief"})

    def test_tool_round_trip(self) -> None:
        history = [
            {"role": "user", "content": "weather in Paris?"},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C"}]},
        ]
        out = ollama.to_ollama_messages(None, history)
        self.assertEqual(out[1]["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(out[2], {"role": "tool", "tool_name": "get_weather", "content": "18C"})

    def test_tool_definition_is_rewrapped(self) -> None:
        out = ollama.to_ollama_tools([WEATHER_TOOL])
        self.assertEqual(out[0]["type"], "function")
        self.assertEqual(out[0]["function"]["parameters"], WEATHER_TOOL["input_schema"])

    def test_reply_translation(self) -> None:
        message = {"content": "", "tool_calls": [
            {"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}}]}
        blocks = ollama.to_claude_content(message)
        self.assertEqual(blocks[0]["type"], "tool_use")
        self.assertEqual(ollama.to_claude_stop_reason({"done_reason": "stop"}, blocks), "tool_use")
        self.assertEqual(ollama.to_claude_stop_reason({"done_reason": "length"}, []), "max_tokens")


class ClaudeRequestBuilder(unittest.TestCase):
    def test_structured_output_and_effort_go_in_output_config(self) -> None:
        schema = {"type": "object", "properties": {}, "additionalProperties": False}
        kwargs = claude_request([{"role": "user", "content": "x"}], output_schema=schema, effort="low")
        self.assertEqual(kwargs["output_config"]["format"]["type"], "json_schema")
        self.assertEqual(kwargs["output_config"]["effort"], "low")

    def test_sampling_parameters_are_not_sent(self) -> None:
        kwargs = claude_request([{"role": "user", "content": "x"}], temperature=0.2, seed=7)
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("seed", kwargs)

    def test_thinking_is_adaptive(self) -> None:
        kwargs = claude_request([{"role": "user", "content": "x"}], thinking=True)
        self.assertEqual(kwargs["thinking"]["type"], "adaptive")


class AgentLoop(unittest.TestCase):
    def test_tool_is_called_and_loop_ends(self) -> None:
        result = run_agent(
            "weather in Paris?", tools=[WEATHER_TOOL],
            handlers={"get_weather": lambda city: f"{city}: 18C"},
            offline=Script([tool_call("get_weather", city="Paris"), "It is 18C in Paris."]),
            trace=False,
        )
        self.assertEqual(result.stopped_because, "end_turn")
        self.assertEqual(result.turns, 2)
        self.assertEqual(result.tool_calls[0]["result"], "Paris: 18C")

    def test_pre_tool_hook_blocks_a_call(self) -> None:
        ran: list[str] = []
        result = run_agent(
            "weather?", tools=[WEATHER_TOOL],
            handlers={"get_weather": lambda city: ran.append(city) or "ok"},
            pre_tool=[lambda name, tool_input: "not allowed today"],
            offline=Script([tool_call("get_weather", city="Paris"), "I could not check."]),
            trace=False,
        )
        self.assertEqual(ran, [])                             # the tool never ran
        self.assertTrue(result.tool_calls[0]["blocked"])

    def test_max_turns_stops_a_runaway_loop(self) -> None:
        result = run_agent(
            "loop", tools=[WEATHER_TOOL], handlers={"get_weather": lambda city: "ok"},
            offline=Script([tool_call("get_weather", city="Paris")]),   # asks for a tool forever
            max_turns=3, trace=False,
        )
        self.assertEqual(result.stopped_because, "max_turns")
        self.assertEqual(result.turns, 3)


class Pricing(unittest.TestCase):
    def test_cache_read_is_cheaper_than_input(self) -> None:
        full = cost_usd("claude-opus-5-5", input_tokens=1_000_000)
        cached = cost_usd("claude-opus-5-5", cache_read_tokens=1_000_000)
        self.assertLess(cached, full)

    def test_batch_is_half_price(self) -> None:
        normal = cost_usd("claude-sonnet-5-5", input_tokens=1000, output_tokens=1000)
        self.assertAlmostEqual(cost_usd("claude-sonnet-5-5", input_tokens=1000, output_tokens=1000,
                                        batch=True), normal / 2)

    def test_haiku_long_prompt_uses_the_second_rate_card(self) -> None:
        # 100K tokens or fewer: $0.10 per MTok input. Over 100K: $0.50.
        short = cost_usd("claude-haiku-5-5", input_tokens=100_000)
        long = cost_usd("claude-haiku-5-5", input_tokens=200_000)
        self.assertAlmostEqual(short, 0.01)
        self.assertAlmostEqual(long, 0.10)
        # A summed total can be forced onto the short card.
        self.assertAlmostEqual(cost_usd("claude-haiku-5-5", input_tokens=200_000, long_prompt=False), 0.02)

    def test_usage_with_split_cache_writes(self) -> None:
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 2_000_000,
                 "cache_creation": {"ephemeral_5m_input_tokens": 1_000_000,
                                    "ephemeral_1h_input_tokens": 1_000_000}}
        # Opus 5.5 input is $4: 1M at 1.25x plus 1M at 2x.
        self.assertAlmostEqual(cost_of_usage("claude-opus-5-5", usage), 4 * 1.25 + 4 * 2.0)


class ClaudeSendTime(unittest.TestCase):
    def test_fallback_beta_is_not_added_twice(self) -> None:
        from lab.providers import claude as claude_provider

        class FakeMessages:
            def create(self, **kwargs):
                self.kwargs = kwargs
                return kwargs

        class FakeClient:
            def __init__(self) -> None:
                self.messages = FakeMessages()
                self.beta = type("Beta", (), {"messages": FakeMessages()})()

        fake = FakeClient()
        sent = claude_provider._send_once(
            fake, {"model": "claude-opus-5-5", "max_tokens": 10, "messages": [], "fallbacks": "default"},
            ["server-side-fallback-2026-07-01"], None, use_fallback=True)
        self.assertEqual(sent["betas"], ["server-side-fallback-2026-07-01"])
        self.assertEqual(sent["fallbacks"], "default")


if __name__ == "__main__":
    unittest.main()
