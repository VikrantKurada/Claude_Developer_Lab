"""
The bicycle workshop itself: data and plain functions. No MCP in this file.

WHY THIS IS A SEPARATE FILE
---------------------------
Two servers in this folder expose the same workshop:

    workshop_mini_server.py   written with the teaching miniature (lab/mcp_mini.py)
    workshop_server.py        written with the official MCP SDK

Both import the functions below. That is the usual shape of a real MCP server
too: the business logic already exists (a database, an internal API, a module
like this one), and the server is a THIN layer that describes it to AI
applications. Keeping the two apart means the logic can be tested without any
protocol, and the protocol layer stays short enough to read in one sitting.

These functions know nothing about MCP. They report problems the ordinary Python
way, by raising LookupError (no such record) or ValueError (unusable input).
Each server translates those into the protocol's way of reporting errors.

THE DATA
--------
data/parts.json        the parts catalogue (invented)
data/work_orders.json  four repair jobs (invented; customers are reference
                       numbers, there are no real people in this data)
data/price_list.txt    labour prices

Work orders are loaded into memory once. A note added with add_note() lives in
memory only and disappears when the server process ends; the JSON files are
never written. That keeps every run of every lesson identical.
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"

# The states a work order moves through, in order.
STATUSES = ("intake", "in_progress", "waiting_for_parts", "ready_for_pickup", "closed")


def _load(name: str) -> list[dict]:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


PARTS: list[dict] = _load("parts.json")
ORDERS: dict[str, dict] = {}


def reset() -> None:
    """(Re)load the work orders from disk, discarding notes added in memory."""
    ORDERS.clear()
    ORDERS.update({order["id"]: order for order in _load("work_orders.json")})


reset()


def categories() -> list[str]:
    """The part categories that exist, e.g. ["brakes", "drivetrain", ...]."""
    return sorted({part["category"] for part in PARTS})


def search_parts(query: str, in_stock_only: bool = False) -> list[dict]:
    """Parts whose name, category or SKU contains every word of `query`.

    Matching is deliberately simple (lower-case substring match per word): a
    search for "rear derailleur" finds parts containing both words.
    Raises ValueError for an empty query."""
    words = query.lower().split()
    if not words:
        raise ValueError("The search query is empty.")
    matches = []
    for part in PARTS:
        haystack = f"{part['sku']} {part['name']} {part['category']}".lower()
        if all(word in haystack for word in words) and (part["stock"] > 0 or not in_stock_only):
            matches.append(part)
    return matches


def get_order(order_id: str) -> dict:
    """One work order by id (case-insensitive). Raises LookupError if unknown."""
    order = ORDERS.get(order_id.strip().upper())
    if order is None:
        raise LookupError(f"No work order with id {order_id!r}. Known ids: {', '.join(ORDERS)}.")
    return order


def add_note(order_id: str, note: str) -> dict:
    """Append a note to a work order (in memory) and return the updated order.
    Raises LookupError for an unknown id and ValueError for an empty note."""
    order = get_order(order_id)
    note = note.strip()
    if not note:
        raise ValueError("The note is empty; nothing was added.")
    if len(note) > 500:
        raise ValueError(f"The note has {len(note)} characters; the limit is 500. Shorten it and try again.")
    order["notes"].append(note)
    return order


def price_list() -> str:
    """The labour price list, as plain text."""
    return (DATA / "price_list.txt").read_text(encoding="utf-8")


def intake_summary_text(order_id: str, audience: str = "customer") -> str:
    """The text of the 'intake summary' prompt: an instruction to a model with
    the work order pasted in. Raises LookupError for an unknown order and
    ValueError for an unknown audience."""
    if audience not in ("customer", "mechanic"):
        raise ValueError(f"audience must be 'customer' or 'mechanic', not {audience!r}.")
    order = get_order(order_id)
    style = (
        "Write for the customer: plain words, no part numbers, friendly and brief."
        if audience == "customer"
        else "Write for the mechanic taking over the job: terse, include part numbers and open questions."
    )
    return (
        f"Summarise work order {order['id']} in at most five sentences. {style}\n"
        "Say what was reported, what was found, what happens next and when the bike is due. "
        "Use only the facts below; if something is missing, say that it is not yet known.\n\n"
        f"<work_order>\n{json.dumps(order, indent=2)}\n</work_order>"
    )
