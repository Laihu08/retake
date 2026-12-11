# Retake + Capsulate: undo the code, or roll back the machine?

A coding agent works through a long task. Three steps go well, then one step breaks something and the agent still says "Done!". This example shows two ways to undo that, what each one keeps and loses, and how to use them together.

- **[Capsulate](https://capsulate.dev)** gives an agent its own cloud computer. A **checkpoint** is a photo of that computer's whole disk: every file, package and setting, including files outside the project. It does not capture memory or running processes. **Rollback** boots a fresh computer from that photo.
- **Retake** records a snapshot of the project after every agent tool call. It can **fork** any step into a new folder and leave the original as it is.

| | Capsulate rollback | Retake fork | Both |
|---|---|---|---|
| Code broken by the bad step | fixed (rolled back) | fixed | fixed |
| Good work done after the checkpoint | **lost** | kept | kept |
| Files outside the project (settings, packages) | restored | **not touched** | restored |
| Something that already left the computer (a `git push`, an API call, a sent email) | not undone | not undone | not undone |

## Watch the explainer

https://github.com/user-attachments/assets/d5938224-a015-4bc4-bc3c-87accb258389

A 100-second animated explainer of this example: what Capsulate is, what goes wrong in a long agent task, what a rollback and a Retake fork each keep, and why you can use both. Turn the sound on. The ending screens are real screenshots from the Capsulate run below.

**Rule of thumb:** if the machine is messed up, roll it back. If the code broke halfway through, retake it. For a long unattended run, take a checkpoint first so you can do both.

## The story

`shop/` is a tiny toy shop (synthetic code, no real data). Its one rule is that orders of $100 or more get 10% off, and a unit test checks it. A settings file lives **outside** the project, at `~/shop-settings.txt`.

The "agent" is **simulated**: `demo.sh` is a script that plays the agent's tool calls and writes a Claude-Code-style session file, so the run is repeatable. It:

1. adds free shipping, then a coupon, then gift wrap, running the tests after each one (green),
2. "simplifies" the discount check from `>=` to `>`, which breaks the $100 case,
3. changes the settings file outside the project,
4. runs the tests (red) and says "Done!".

## Run it on your own machine (no Capsulate needed)

Requires Python 3.11+, git and `pip install agent-retake` (0.2.0 or newer).

```sh
cd examples/capsulate
./demo.sh selftest          # the whole story with assertions; prints "selftest OK ..."
```

Or run it phase by phase and read the output:

```sh
./demo.sh setup             # baseline: discount works, settings original
./demo.sh agent             # the simulated agent: 3 features added, discount BROKEN, settings changed
./demo.sh recover           # retake import / explain / log / diff / fork the last good step
```

By default it works in `$TMPDIR/retake-capsulate-demo` and writes `~/shop-settings.txt`. Set `WORK=...` and `SHOP_SETTINGS=...` to put both somewhere else.

`recover` picks the step to fork from the `retake log` timeline: the last code edit (the `Edit` call, step 23) minus two gives step 21, the last green test result. `retake diff <session> 21 23` shows the single broken line. The tests in the recovered folder prove the choice: all four pass.

> **Fixed after Retake 0.2.0:** in 0.2.0, `retake explain --heuristic` blamed step 25 (the shell command that wrote the settings file outside the project) instead of the code edit at step 23, and suggested forking step 24, which already contains the broken code ([#8](https://github.com/Laihu08/retake/issues/8)). The next release ignores writes outside the project, so the hint blames step 23 and suggests step 22. The script still checks the hint against the timeline, so it gives the same result with either version.

## Run it on a Capsulate computer

You need a Capsulate account (invite-only at the moment) and the `cap` CLI (`npm install -g @capsulate/cli`). Sign in yourself with `cap login --web`. Don't put API keys in files or prompts, and keep `--json` output from `launch`/`rollback` out of shared logs.

```sh
cap pricing; cap billing balance                        # check the rate first
cap launch -t ubuntu-22.04-desktop -s 1c2g --wait       # note the computer id: VM=sess-...

# The image has Python 3.10 and Retake needs 3.11+, so install it with uv.
# `cap exec` currently stops waiting after about 2 minutes, even with `--timeout` (a known bug),
# so run the install in the background and poll for it.
cap exec $VM -- bash -lc 'nohup bash -c "python3 -m pip install --user -q uv && ~/.local/bin/uv tool install --python 3.12 agent-retake" > /tmp/install.log 2>&1 &'

cap exec $VM -- bash -lc 'mkdir -p ~/ex/shop/steps'
for f in demo.sh shop_status.py shop/shop.py shop/test_shop.py shop/.gitignore shop/steps/*.py; do
  cap cp "$f" "$VM:/home/capsulate/ex/$f"; done
X='export PATH=$HOME/.local/bin:$PATH WORK=$HOME/run; cd ~/ex && chmod +x demo.sh &&'

cap exec $VM -- bash -lc "$X ./demo.sh setup"
cap checkpoint $VM -n shop-before-agent                 # note the id: CP=snap-...
cap exec $VM -- bash -lc "$X ./demo.sh agent; ./demo.sh recover"

# Copy what you want to keep OUT before the rollback. Everything on the disk after the checkpoint is wiped.
cap cp $VM:/home/capsulate/run/recovered/shop.py ./shop.py.recovered
cap cp $VM:/home/capsulate/run/recovered/test_shop.py ./test_shop.py.recovered

cap rollback $VM $CP --wait                             # prints a NEW id: VM2=sess-... (the old one is destroyed)
cap exec $VM2 -- bash -lc "$X ./demo.sh verify"         # discount works, 3 features gone, settings original

# Use both: put Retake's recovered code onto the clean machine
cap exec $VM2 -- bash -lc 'mkdir -p ~/run/recovered'
cap cp ./shop.py.recovered $VM2:/home/capsulate/run/recovered/shop.py
cap cp ./test_shop.py.recovered $VM2:/home/capsulate/run/recovered/test_shop.py
cap exec $VM2 -- bash -lc "$X ./demo.sh reapply"        # 4 features work, settings original, Ran 4 tests OK
```

**Cleanup, in this order:** destroy the restored computer first, then delete the checkpoint. A checkpoint can't be deleted while a computer restored from it still has its disk. If `cap snapshot delete` fails, wait about 30 seconds and try again.

```sh
cap capsule destroy $VM2
cap snapshot delete $VM $CP
cap ls                                                  # (none)
```

Other tips: the desktop runs on display `:1`, so use `DISPLAY=:1` to open a window you want to capture with `cap shot`. `cap checkpoint` may show a size of `0 B`; Capsulate confirmed this is a display bug, and in our run the rollback still restored everything. `cap billing balance` moves in whole credits, so a short run may not change it; each running capsule's cost is on the Capsules page in the app.

## What we saw on a real Capsulate computer

Run on 2026-12-10 with Retake 0.2.0, `cap` 0.8.0, `ubuntu-22.04-desktop`, size `1c2g`. Capsulate provided free test credits for this run; the agent was simulated.

| State | $100 discount | Free shipping | Coupon | Gift wrap | Settings file |
|---|---|---|---|---|---|
| Before the agent (checkpoint taken) | works | not built | not built | not built | original |
| After the agent said "Done!" | **broken** | works | works | works | **changed** |
| Retake fork of step 21 (new folder) | works | works | works | works | **changed** |
| Capsulate rollback (took 14.2 s) | works | **gone** | **gone** | **gone** | original |
| Both: rollback, then Retake's code copied in | works | works | works | works | original |

The last row ended with `Ran 4 tests ... OK`. After the rollback the computer was a fresh boot: a window that was open before was gone, and only files from before the checkpoint were on the disk. The agent logs and recovered code survived only because they were copied out first.
