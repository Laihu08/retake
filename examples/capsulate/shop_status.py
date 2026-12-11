"""Plain-language status of the toy shop: runs the REAL unit tests and labels each result.

    python3 shop_status.py [repo_dir]

A feature whose test does not exist yet is shown as "not built".
Also prints the settings file that lives OUTSIDE the project folder ($SHOP_SETTINGS, default ~/shop-settings.txt).
"""

import os
import subprocess
import sys

LABELS = [
    ("test_discount_at_100", "$100 order gets 10% off"),
    ("test_free_shipping", "Free shipping over $50"),
    ("test_coupon", "Coupon SAVE5 takes $5 off"),
    ("test_gift_wrap", "Gift wrap option"),
]
GREEN, RED, DIM, BOLD, END = ("", "", "", "", "") if os.environ.get("NO_COLOR") else ("\033[32;1m", "\033[31;1m", "\033[90m", "\033[1m", "\033[0m")

repo = sys.argv[1] if len(sys.argv) > 1 else "."
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
out = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_shop"], cwd=repo, env=env,
                     capture_output=True, text=True).stderr
results = {}
for line in out.splitlines():
    for name, _ in LABELS:
        if line.startswith(name + " "):
            results[name] = "ok" if line.rstrip().endswith("ok") else "fail"

print(f"{BOLD}Shop features (real test results){END}")
for name, label in LABELS:
    r = results.get(name)
    if r == "ok":
        print(f"  {GREEN}[ WORKS ]{END}  {label}")
    elif r == "fail":
        print(f"  {RED}[BROKEN!]{END}  {label}")
    else:
        print(f"  {DIM}[  ---  ]  {label}  (not built){END}")
settings = os.environ.get("SHOP_SETTINGS") or os.path.expanduser("~/shop-settings.txt")
text = open(settings).read().strip() if os.path.exists(settings) else "(missing)"
color = GREEN if text == "settings: original" else RED
print(f"\n{BOLD}Settings file outside the project{END}  {settings.replace(os.path.expanduser('~'), '~')}")
print(f"  {color}{text}{END}")
