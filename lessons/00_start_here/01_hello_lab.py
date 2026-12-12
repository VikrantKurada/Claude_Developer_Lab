"""
Lesson 0.1: Hello, lab - one request, one reply, three back ends

WHAT YOU WILL LEARN
-------------------
* How every lesson in this lab is laid out and how to run one.
* What a model request and a model reply actually contain.
* That the same lesson code can be answered by a scripted reply (offline), a
  model on your own machine (Ollama, the default) or Claude.

WHY IT MATTERS
--------------
Everything you will build - a chatbot, an extraction pipeline, an agent that
uses tools - is made of this one exchange repeated: you send messages, the
model sends content back, and you look at WHY it stopped before using it.
If you can read a single request and reply with confidence, the rest of the
lab is combinations of this.

HOW TO RUN
----------
    python run.py 0.1                    answered by your local Ollama model
    python run.py 0.1 --offline          answered by the script in this file
    python run.py 0.1 --provider claude  answered by Claude (optional setup)

or open this file in VS Code and press F5 ("Run current lesson").

HOW TO READ A LESSON FILE
-------------------------
Top to bottom. The docstring you are reading says what and why. The code below
is the lesson: every step has a comment explaining the concept it shows, and
the program prints a trace you can compare with those comments.
"""

# --- Standard opening of every lesson ---------------------------------------
# A lesson is a plain script inside lessons/<module>/. The two lines below add
# the project root to Python's import path so that `import lab` works no matter
# how the file is started (run.py, the VS Code Run button, or a terminal).
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab import chat, current_provider, run_lesson, show  # noqa: E402


def main() -> None:
    show.title("Lesson 0.1: Hello, lab")

    # ------------------------------------------------------------------ 1 --
    show.step("1. Which back end is answering?")
    # `current_provider()` reads the setting described in lab/config.py.
    # Nothing in this lesson changes when the back end changes: that is the
    # point of keeping "who answers" in configuration instead of in code.
    show.value("back end", current_provider())
    show.say("""
        offline = a scripted reply written in this file; ollama = a model on this
        machine; claude = the Claude API. Switch with --offline or --provider.
    """)

    # ------------------------------------------------------------------ 2 --
    show.step("2. The request")
    # A request has two parts you will write again and again:
    #
    #   SYSTEM PROMPT  Standing instructions: the role the model plays, the
    #                  rules it follows, the format you want. Written by the
    #                  team that builds the product. The end user does not see it.
    #
    #   MESSAGES       The conversation, oldest first. Each message has a
    #                  `role` - "user" (the person, or your application speaking
    #                  for them) or "assistant" (the model) - and `content`.
    #
    # The model has no memory between requests. If you want it to "remember"
    # an earlier exchange, you send that exchange again inside `messages`.
    system = "You are a concise assistant for a software team. Answer in one or two sentences."
    messages = [
        {"role": "user", "content": "In plain words, what is an API?"},
    ]
    show.value("system", system)
    show.messages(messages)

    # ------------------------------------------------------------------ 3 --
    show.step("3. Send it and read the reply")
    reply = chat(
        messages,
        system=system,
        # max_tokens is a hard cap on the length of the reply, measured in
        # tokens (pieces of words; roughly 4 characters of English each).
        # It protects you from runaway output. It is NOT a target: the model
        # does not try to fill it and is not told what it is.
        max_tokens=200,
        # `offline` is this lab's own addition, not part of any model API. It is
        # the reply to use when no model is available, so the lesson always runs.
        offline="An API is an agreed way for one program to ask another program "
                "to do something and get an answer back, without knowing how the "
                "other program works inside.",
    )
    show.reply(reply)

    # ------------------------------------------------------------------ 4 --
    show.step("4. What came back, field by field")
    # `content` is a LIST of blocks, not a string. This reply has one text
    # block. Other lessons produce replies with several blocks: reasoning,
    # text, and requests to call tools.
    show.value("content blocks", [block["type"] for block in reply.content])

    # `stop_reason` says why generation ended. Check it BEFORE you use the text:
    #   "end_turn"    the model finished normally            -> safe to use
    #   "max_tokens"  it hit the cap and was cut off mid-way -> incomplete!
    # (More stop reasons appear in lessons/02.)
    show.value("stop_reason", reply.stop_reason)
    if reply.stop_reason == "max_tokens":
        show.note("The reply was cut off. Raise max_tokens and run again.")

    # `usage` is what you are billed for on a hosted model, and what fills the
    # context window on any model: tokens in, tokens out.
    show.value("input_tokens", reply.usage.get("input_tokens"))
    show.value("output_tokens", reply.usage.get("output_tokens"))
    show.value("seconds", f"{reply.seconds:.1f}")

    # ------------------------------------------------------------------ 5 --
    show.step("5. A second turn: the model only knows what you send")
    # To continue the conversation we append the model's reply as an
    # "assistant" message, then the new question as a "user" message, and send
    # the WHOLE list again. `reply.as_message()` builds the assistant message
    # with all of its content blocks intact.
    messages.append(reply.as_message())
    messages.append({"role": "user", "content": "Give one everyday example of what you just described."})
    second = chat(
        messages,
        system=system,
        max_tokens=200,
        offline="A weather app on your phone asks a weather service's API for "
                "today's forecast and shows you the answer.",
    )
    show.messages(messages)
    show.reply(second, label="second reply")
    show.say("""
        "What you just described" only makes sense because the first exchange was
        sent again. Remove the two append lines above and run the lesson: the
        model will have nothing to refer to.
    """)

    show.takeaways([
        "A request is a system prompt plus a list of messages; a reply is a list of "
        "content blocks plus a stop_reason and token usage.",
        "The model is stateless. Conversation memory is your code re-sending the history.",
        "Always look at stop_reason before trusting the content.",
        "Which model answers is configuration. The lesson code did not change between "
        "offline, a local model and Claude.",
    ])

    # TRY THIS
    # --------
    # 1. Set max_tokens=10 in step 3 and watch stop_reason become "max_tokens".
    # 2. Change the system prompt to "Answer as a pirate." and see how strongly
    #    the system prompt shapes the reply.
    # 3. Run with --offline, then without it, and compare the usage numbers:
    #    offline counts are estimates, a real model reports exact counts.


if __name__ == "__main__":
    run_lesson(main)
