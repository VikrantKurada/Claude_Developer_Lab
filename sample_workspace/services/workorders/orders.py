"""Read work orders and parts from the JSON files in data/.

The real system would use a database. Two small JSON files keep this
workspace readable and let the tests run with the standard library alone.
"""
import json
import os

DATA_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data"
)


def _load(name):
    with open(os.path.join(DATA_DIR, name), encoding="utf-8") as source:
        return json.load(source)


def get_work_order(order_id):
    """Return the work order with this id (for example "WO-1042")."""
    for order in _load("workorders.json"):
        if order["id"] == order_id:
            return order
    raise KeyError("no work order %s" % order_id)


def search_parts(text):
    """Return parts whose name or SKU contains the text (case-insensitive)."""
    needle = text.lower()
    return [
        part for part in _load("parts.json")
        if needle in part["name"].lower() or needle in part["sku"].lower()
    ]


def order_lines(order_id):
    """Return (unit_price_cents, quantity) pairs for a work order's parts."""
    prices = {part["sku"]: part["price_cents"] for part in _load("parts.json")}
    order = get_work_order(order_id)
    return [(prices[item["sku"]], item["quantity"]) for item in order["parts"]]
