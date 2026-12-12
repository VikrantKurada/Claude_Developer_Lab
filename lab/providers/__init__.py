"""
The three back ends that can answer a `lab.llm.chat()` request.

Each module exposes one function with the same signature:

    send(request: dict, settings: Settings) -> Reply

    offline.py   plays back a scripted reply            (no model, no network)
    ollama.py    translates to a local Ollama model     (the default)
    claude.py    calls the Claude API through the SDK   (optional)

Reading the three side by side shows what an "adapter" is: the lesson code stays
the same, and one small module per platform absorbs the differences.
"""
