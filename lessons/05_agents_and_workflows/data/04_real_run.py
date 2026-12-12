"""
The agent definition from lesson 5.4, as a program you can run yourself.

THIS STARTS A REAL AGENT SESSION AND COSTS MONEY (capped below at 0.50 USD,
plus the headroom explained in the lesson). The lesson only starts it when you
are on the claude back end and answer "y" to its question. To run it by hand:

    pip install claude-agent-sdk          (Python 3.10 or newer)
    set ANTHROPIC_API_KEY in the environment of this terminal
    python lessons/05_agents_and_workflows/data/04_real_run.py

The SDK reads the key from the environment of the process. It does not load a
.env file for you.

Read lesson 5.4 first: every field used here is explained there.
"""

import asyncio
import json
import sys
from pathlib import Path

try:
    from claude_agent_sdk import (
        AgentDefinition,
        AssistantMessage,
        ClaudeAgentOptions,
        ResultMessage,
        SystemMessage,
        TextBlock,
        ToolUseBlock,
        create_sdk_mcp_server,
        query,
        tool,
    )
except ImportError:
    print("This program needs the Agent SDK:  pip install claude-agent-sdk")
    sys.exit(2)

LAB_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = LAB_ROOT / "sample_workspace"


# --- The custom tool ---------------------------------------------------------
# @tool takes a name, a description (Claude reads it to decide when to call the
# tool) and an input schema. The function must be async, receives the arguments
# as one dict, and returns a dict with a "content" list.
@tool(
    "get_order",
    "Look up one work order by its id. Use when the user names an order id such as WO-1042.",
    {"order_id": str},
)
async def get_order(args: dict) -> dict:
    orders = json.loads((WORKSPACE / "data" / "workorders.json").read_text(encoding="utf-8"))
    for order in orders:
        if order["id"] == args.get("order_id"):
            parts = ", ".join(f"{part['sku']} x{part['quantity']}" for part in order["parts"])
            text = f"{order['id']}: {order['bike']}. Status: {order['status']}. Parts: {parts}."
            return {"content": [{"type": "text", "text": text}]}
    # "is_error": True tells Claude the call failed, with a message it can act on.
    text = f"No order with id {args.get('order_id')!r}. Ids look like WO-1042."
    return {"content": [{"type": "text", "text": text}], "is_error": True}


def build_options() -> ClaudeAgentOptions:
    """The whole agent definition in one place. Compare it with step 2 of the lesson."""
    return ClaudeAgentOptions(
        system_prompt={
            "type": "preset",
            "preset": "claude_code",
            "append": "You are the service desk assistant of a bicycle workshop. Answer from "
                      "the work orders and the supplier contract. Say so when they do not "
                      "hold the answer.",
        },
        cwd=str(WORKSPACE),
        setting_sources=["project"],
        tools=["Read", "Glob", "Grep", "Agent"],
        allowed_tools=["Read", "Glob", "Grep", "mcp__orders__get_order"],
        disallowed_tools=["Read(/secrets/**)"],
        permission_mode="dontAsk",
        max_turns=12,
        max_budget_usd=0.50,
        mcp_servers={
            "orders": create_sdk_mcp_server(name="orders", version="1.0.0", tools=[get_order]),
        },
        agents={
            "contract-reader": AgentDefinition(
                description="Reads contracts and long agreements and answers one question "
                            "with quoted evidence. Use when a question is about what a "
                            "supplier or customer agreement says.",
                prompt="You read contracts for a bicycle repair workshop. Read only the "
                       "documents named in the request. Quote the clauses that answer the "
                       "question, with their numbers. If the documents do not answer it, say so.",
                tools=["Read", "Grep", "Glob"],
                model="haiku",
                maxTurns=6,
            ),
        },
        # The sample workspace's own hooks keep a small state folder. Point it at
        # the lab's scratch folder so the workspace itself is never written to.
        # (In Python, `env` is merged on top of the inherited environment.)
        env={"WORKSHOP_HOOK_STATE_DIR": str(LAB_ROOT / ".lab_output" / "04_agent_sdk_hook_state")},
    )


async def main() -> None:
    prompt = ("Order WO-1042 is waiting for parts. Look up the order, then use the "
              "contract-reader agent to find out how fast the supplier must deliver "
              "in-stock parts, and wait for its answer.")
    session_id = None
    try:
        async for message in query(prompt=prompt, options=build_options()):
            if isinstance(message, SystemMessage) and message.subtype == "init":
                print("session started; tools in context:", message.data.get("tools"))
            elif isinstance(message, AssistantMessage):
                inside = "  (inside subagent) " if message.parent_tool_use_id else "  "
                for block in message.content:
                    if isinstance(block, TextBlock):
                        print(inside + "Claude: " + block.text)
                    elif isinstance(block, ToolUseBlock) and block.name in ("Agent", "Task"):
                        print(inside + "subagent invoked: " + str(block.input.get("subagent_type")))
                    elif isinstance(block, ToolUseBlock):
                        print(inside + "tool call: " + block.name)
            elif isinstance(message, ResultMessage):
                session_id = message.session_id       # present on every result
                if message.subtype == "success":      # `result` exists only on success
                    print("\nDone:", message.result)
                else:
                    print("\nStopped:", message.subtype, "- resume session", session_id)
                if message.total_cost_usd is not None:
                    print(f"Cost: ${message.total_cost_usd:.4f}   turns: {message.num_turns}")
    except Exception as error:
        # A one-shot query() raises AFTER it has yielded an error result, so the
        # branch above has already run. Connection failures arrive here with no
        # result message at all.
        print("Session ended with an error:", error)
    print("session id:", session_id)


if __name__ == "__main__":
    asyncio.run(main())
