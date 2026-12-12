"""Tests for services/billing/invoice.py. Run: python scripts/run_tests.py"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.billing import invoice  # noqa: E402  (needs the path line above)


class InvoiceTotalTest(unittest.TestCase):
    def test_parts_and_labour(self):
        # 18.50 pads + 2 x 6.50 tubes + 45 minutes of labour (45.00)
        net, tax, gross = invoice.invoice_total([(1850, 1), (650, 2)], labour_minutes=45)
        self.assertEqual((net, tax, gross), (7650, 1530, 9180))

    def test_tax_rounds_half_up(self):
        # net 3 cents, 20 percent = 0.6 cents, rounds to 1
        self.assertEqual(invoice.invoice_total([(3, 1)]), (3, 1, 4))

    def test_totals_are_whole_cents(self):
        for value in invoice.invoice_total([(999, 3)], labour_minutes=7):
            self.assertIsInstance(value, int)

    def test_negative_quantity_is_rejected(self):
        with self.assertRaises(ValueError):
            invoice.invoice_total([(100, -1)])


class RefundTest(unittest.TestCase):
    def test_small_refund_needs_no_approver(self):
        self.assertEqual(invoice.check_refund(10000)["approved_by"], None)

    def test_large_refund_without_approver_is_refused(self):
        with self.assertRaises(invoice.RefundNeedsApproval):
            invoice.check_refund(10001)

    def test_large_refund_with_approver_is_accepted(self):
        record = invoice.check_refund(25000, approved_by="shift-lead")
        self.assertEqual(record["amount_cents"], 25000)


if __name__ == "__main__":
    unittest.main()
