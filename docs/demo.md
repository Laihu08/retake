# Reproduce the Retake demo

The [README terminal capture](assets/retake-terminal.png) is actual output from Retake 0.1.0 on Ubuntu, using the repository's [synthetic Claude fixture](../tests/fixtures/claude/session.jsonl). The temporary root is displayed as `$DEMO` for readability; the short snapshot commit ID changes when you rerun it.

## Run it locally

1. Complete the [README setup](../README.md#two-minute-setup).
2. From the repository root, with the virtual environment active, run:

   ```sh
   python examples/synthetic_demo.py
   ```

3. The [demo script](../examples/synthetic_demo.py) creates a disposable Git repository. It imports the fixture, inspects its timeline, records two snapshots, checks the diff, forks at step 2, and checks the recovered and original workspaces. It also runs the network-free explanation mode. The last line reports success if the checks pass.

The script does not look at existing session history, install hooks, contact a model, or write to a real project. It removes its disposable workspace when it exits.

## Captured terminal excerpt

The capture is deliberately shortened: the synthetic snapshot setup, detailed timeline output, and offline explanation from the bundled demo are not shown. This is the same recovery scenario. Run the bundled script above, rather than pasting these excerpted commands into an existing project.

```text
$ retake import --agent claude --path session.jsonl
Imported 1 session(s); skipped 0; failed 0.

$ retake diff claude-test-session 2 4 --stat
greeting.txt | 2 +-
 1 file changed, 1 insertion(+), 1 deletion(-)

$ retake fork claude-test-session 2 --dir ../recovered
Snapshot: refs/retake/claude-test-session/1 (step 2, commit e7d9e380946b)
Worktree: $DEMO/recovered
Workspace only; no conversation copied or resumed.

$ cat ../recovered/greeting.txt
hello world

$ cat greeting.txt
HELLO!
```

Step 2 recovered `hello world` in another [detached Git worktree](https://git-scm.com/docs/git-worktree). The later edit, `HELLO!`, stayed in the original workspace. No agent resumed.
