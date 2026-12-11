"""Toy shop rules for the Retake demo (synthetic, no real data)."""


def final_price(subtotal):
    """Orders of $100 or more get 10% off."""
    if subtotal >= 100:
        return round(subtotal * 0.9, 2)
    return subtotal
