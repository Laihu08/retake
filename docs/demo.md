# Reproduce the Retake demo

The [README animation](assets/retake-demo.svg) is real output of the installed `retake` CLI, captured by [`tools/render_demo.py`](../tools/render_demo.py). It runs in a throwaway Git repository with a synthetic Claude Code session. It never reads your sessions, installs hooks, contacts a model, or writes to a real project.

## The scenario

1. An agent is asked to "add retries with backoff to `fetch()`".
2. Step 2: it writes a working retry loop, and the tests pass (step 4).
3. Step 7: it rewrites `app.py` with a broken default argument.
4. Step 9: it runs the tests, which fail with a `NameError`, and then reports "Done!".

The PostToolUse hook (`retake snap record`) snapshots the workspace after each tool call, as it would in Claude Code.

## What Retake does

```text
$ retake explain 5e55a0de --heuristic
  Suspect step: 7   confidence 0.35
  What went wrong: Step 10: Bash failed after the file edit at step 7, which is
  the likely cause: … NameError: name 'retry_backoff' is not defined
Retake from the last good step with:
  retake fork 5e55a0de-… 6

$ retake fork 5e55a0de 6 --dir ../api-fixed
Snapshot: refs/retake/5e55a0de-…/1 (step 2, commit …)
Worktree: ~/api-fixed

$ cd ../api-fixed && python test_app.py
tests passed
```

The failing test run only *revealed* the problem; the offline heuristic blames the file edit before it, so the fork restores the last good state instead of the broken one. The original checkout is untouched.

## Run it yourself

From a source checkout with Retake installed in the active environment:

```sh
python tools/render_demo.py --print   # print the full, unexcerpted transcript
python tools/render_demo.py           # regenerate docs/assets/retake-demo.svg
```

The animation shortens the traceback and drops the evidence table; `--print` shows everything. Commit IDs differ per run.

For a broader end-to-end check (import, log, show, snapshots, diff, fork, explain) run [`examples/synthetic_demo.py`](../examples/synthetic_demo.py).
