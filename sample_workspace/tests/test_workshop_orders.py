"""Tests for services/workorders/orders.py. Run: python scripts/run_tests.py"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.billing import invoice  # noqa: E402
from services.workorders import orders  # noqa: E402


class OrdersTest(unittest.TestCase):
    def test_get_work_order(self):
        self.assertEqual(orders.get_work_order("WO-1042")["status"], "awaiting_parts")

    def test_unknown_work_order(self):
        with self.assertRaises(KeyError):
            orders.get_work_order("WO-9999")

    def test_search_parts_ignores_case(self):
        found = [part["sku"] for part in orders.search_parts("BRAKE")]
        self.assertEqual(found, ["BRK-PAD-01", "CBL-BRK-04"])

    def test_order_can_be_invoiced(self):
        lines = orders.order_lines("WO-1042")
        net, tax, gross = invoice.invoice_total(lines, labour_minutes=45)
        self.assertEqual((net, tax, gross), (7250, 1450, 8700))


if __name__ == "__main__":
    unittest.main()
