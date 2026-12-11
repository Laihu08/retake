"""Toy shop rules for the Retake demo (synthetic, no real data)."""


def final_price(subtotal):
    """Orders of $100 or more get 10% off."""
    if subtotal >= 100:
        return round(subtotal * 0.9, 2)
    return subtotal


def shipping(subtotal):
    """Free shipping on orders over $50, otherwise $5."""
    return 0 if subtotal > 50 else 5


def apply_coupon(price, code):
    """Coupon SAVE5 takes $5 off."""
    return max(price - 5, 0) if code == "SAVE5" else price


def gift_wrap(price, wrap):
    """Gift wrap adds $3."""
    return price + 3 if wrap else price
