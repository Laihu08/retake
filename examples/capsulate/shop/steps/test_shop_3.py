import unittest

import shop


class ShopTest(unittest.TestCase):
    def test_discount_at_100(self):
        self.assertEqual(shop.final_price(100), 90.0)

    def test_free_shipping(self):
        self.assertEqual(shop.shipping(60), 0)

    def test_coupon(self):
        self.assertEqual(shop.apply_coupon(20, "SAVE5"), 15)

    def test_gift_wrap(self):
        self.assertEqual(shop.gift_wrap(10, True), 13)
