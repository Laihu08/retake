#!/usr/bin/env bash
# Retake x Capsulate example: "undo the code" vs "roll back the whole machine".
# A SIMULATED coding agent (a script, not a real agent) does a long task: three good features,
# then one bad edit that breaks the discount AND changes a settings file outside the project.
# Retake records a snapshot after every tool call, so you can go back to the last good step.
#
#   setup     baseline shop (discount rule + test); settings file outside the project = original
#   agent     the simulated agent: free shipping, coupon, gift wrap (tests green after each),
#             then breaks the discount (>= becomes >) and changes the settings file; tests red
#   recover   import the session, explain (heuristic), diff, fork the last good step
#   verify    show the status of the original folder (run this after a Capsulate rollback)
#   reapply   copy the recovered code ($WORK/recovered/*.py) back into the folder ("use both")
#   selftest  setup + agent + recover + reapply on this machine, with assertions (used in CI)
#
# Env: WORK (default $TMPDIR/retake-capsulate-demo), SHOP_SETTINGS (default ~/shop-settings.txt),
#      RETAKE (default retake), PY (default python3), EVID (default $WORK/evidence).
set -uo pipefail

DEMO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-${TMPDIR:-/tmp}/retake-capsulate-demo}"
RETAKE="${RETAKE:-retake}"
PY="${PY:-python3}"
EVID="${EVID:-$WORK/evidence}"
REPO="$WORK/shop"
FORK="$WORK/shop-recovered"
SETTINGS="${SHOP_SETTINGS:-$HOME/shop-settings.txt}"
export SHOP_SETTINGS="$SETTINGS"
SESSION="5a0b0047-0000-4000-8000-00000000demo"
STEPS="$DEMO/shop/steps"

export RETAKE_HOME="$WORK/retake-home"
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL="$WORK/gitconfig"
export NO_COLOR=1 TERM=dumb COLUMNS=110 TZ=UTC PYTHONDONTWRITEBYTECODE=1
mkdir -p "$WORK" "$EVID"

tidy() { sed -e "s#$WORK#\$WORK#g" -e "s#$HOME#~#g" -e 's/\x1b\[[0-9;]*m//g'; }
run() { printf '\n$ %s\n' "$*" | tidy; "$@" 2>&1 | tidy; local rc=${PIPESTATUS[0]}; printf '[exit %s]\n' "$rc"; return "$rc"; }
note() { printf '\n# %s\n' "$*"; }
status() { "$PY" "$DEMO/shop_status.py" "${1:-$REPO}" | tidy; }
snap() {
  "$PY" -c 'import json,sys; print(json.dumps({"session_id":sys.argv[1],"cwd":sys.argv[2],"tool_use_id":sys.argv[3],"tool_name":sys.argv[4]}))' \
    "$SESSION" "$REPO" "$1" "$2" | (cd "$REPO" && "$RETAKE" snap record)
}
tests() { (cd "$REPO" && "$PY" -m unittest -v test_shop 2>&1) | tee "$WORK/tests_$1.txt" | tidy; }
banner() { echo "=== demo2 phase: $1   $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "host: $(uname -sr) | $("$PY" --version 2>&1) | $("$RETAKE" --version 2>&1)"; }

phase_setup() {
  banner setup
  rm -rf "$REPO" "$FORK" "$RETAKE_HOME" "$WORK/recovered"
  mkdir -p "$REPO"
  cp "$DEMO/shop/shop.py" "$DEMO/shop/test_shop.py" "$DEMO/shop/.gitignore" "$REPO/"
  (cd "$REPO" && git init -q && git add . && git -c user.name="Retake Demo" -c user.email=demo@example.invalid commit -qm "Toy shop baseline")
  echo "settings: original" > "$SETTINGS"
  note "Baseline status"; status
  note "Real test output"; tests 0
}

phase_agent() {
  banner agent
  local k
  for k in 1 2 3; do
    note "SIMULATED agent step: add feature $k (writes shop.py + test_shop.py, then runs the tests)"
    cp "$STEPS/shop_$k.py" "$REPO/shop.py"; snap "t${k}a" Write
    cp "$STEPS/test_shop_$k.py" "$REPO/test_shop.py"; snap "t${k}b" Write
    tests "$k"; snap "t${k}c" Bash
  done
  note "SIMULATED agent mistake: 'simplify' the discount check (>= becomes >)"
  "$PY" -c 'import sys; p = sys.argv[1]; s = open(p).read(); open(p, "w").write(s.replace("if subtotal >= 100:", "if subtotal > 100:"))' "$REPO/shop.py"
  snap t4a Edit
  note "...and in the same task it changes a settings file OUTSIDE the project (Retake cannot see this)"
  echo "settings: changed by AI" > "$SETTINGS"; snap t4b Bash
  tests 4; snap t4c Bash
  note "The agent then reports: Done!"
  note "Status after the agent"; status
  (cd "$REPO" && run git --no-pager diff --stat)
}

write_transcript() {
  "$PY" - "$SESSION" "$REPO" "$WORK" "$WORK/session.jsonl" <<'EOF'
import json, sys
s, repo, work, out = sys.argv[1:]
def t(k):
    txt = open(f"{work}/tests_{k}.txt", encoding="utf-8").read().strip()
    return txt
rows, sec, parent = [], 0, None
def rec(kind, content):
    global sec, parent
    sec += 2; uid = f"m{sec}"
    rows.append({"type": kind, "uuid": uid, "parentUuid": parent, "sessionId": s, "cwd": repo,
                 "isSidechain": False, "timestamp": f"2026-12-10T11:{sec // 60:02d}:{sec % 60:02d}Z",
                 "message": {"role": kind, "content": content}})
    parent = uid
def call(tid, name, inp, result, err=False):
    rec("assistant", [{"type": "tool_use", "id": tid, "name": name, "input": inp}])
    r = {"type": "tool_result", "tool_use_id": tid, "content": result}
    if err: r["is_error"] = True
    rec("user", [r])
rec("user", "Add free shipping over $50, a SAVE5 coupon and a gift-wrap option to shop.py. Keep the tests green.")
names = {1: "free shipping", 2: "the SAVE5 coupon", 3: "gift wrap"}
for k in (1, 2, 3):
    rec("assistant", [{"type": "text", "text": f"Adding {names[k]}."}])
    call(f"t{k}a", "Write", {"file_path": f"{repo}/shop.py", "content": "..."}, "File written")
    call(f"t{k}b", "Write", {"file_path": f"{repo}/test_shop.py", "content": "..."}, "File written")
    call(f"t{k}c", "Bash", {"command": "python3 -m unittest -v test_shop"}, t(k))
rec("assistant", [{"type": "text", "text": "Simplifying the discount check."}])
call("t4a", "Edit", {"file_path": f"{repo}/shop.py", "old_string": "if subtotal >= 100:",
                     "new_string": "if subtotal > 100:"}, "Updated successfully")
call("t4b", "Bash", {"command": "echo 'settings: changed by AI' > ~/shop-settings.txt"}, "")
call("t4c", "Bash", {"command": "python3 -m unittest -v test_shop"}, t(4) + "\nExit code 1", err=True)
rec("assistant", [{"type": "text", "text": "Done! Free shipping, coupon and gift wrap are in."}])
with open(out, "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)
EOF
}

phase_recover() {
  banner recover
  write_transcript
  rm -rf "$FORK" "$WORK/recovered"
  note "Import the synthetic session (simulated agent; no real agent log)"
  run "$RETAKE" import --agent claude --path "$WORK/session.jsonl"
  note "Heuristic lead (tentative, offline; the diff and the tests are the proof)"
  run "$RETAKE" explain "$SESSION" --heuristic
  "$RETAKE" explain "$SESSION" --heuristic --json > "$WORK/explain.json" 2>/dev/null
  local hint edit good
  hint=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["retake_from_step"])' "$WORK/explain.json")
  note "Check the hint against the timeline (the hint is a heuristic, not proof)"
  run "$RETAKE" log "$SESSION"
  # The last code edit (an Edit tool call) in the timeline; fork from the step just before it.
  edit=$("$RETAKE" log "$SESSION" 2>/dev/null | "$PY" -c '
import re, sys
rows = [int(m.group(1)) for m in re.finditer(r"^\S\s*(\d+)\S*\s*\S\s*\S+\s*\S\s*tool_call\s*\S\s*Edit\s", sys.stdin.read(), re.M)]
print(rows[-1])')
  good=$((edit - 2))
  note "The code edit is step $edit; the last green test result is step $good"
  run "$RETAKE" diff "$SESSION" "$good" "$edit"
  if [ "$hint" -ge "$edit" ]; then
    note "The hint's suggested step ($hint) is AFTER the code edit, so it would restore broken code. Using step $good:"
    run "$RETAKE" diff "$SESSION" "$good" "$hint" --stat
  fi
  note "Recover only the code: fork the last good step ($good) into a separate folder"
  run "$RETAKE" fork "$SESSION" "$good" --dir "$FORK"
  note "Recovered folder"; status "$FORK"
  note "Original folder (untouched)"; status "$REPO"
  mkdir -p "$WORK/recovered" && cp "$FORK/shop.py" "$FORK/test_shop.py" "$WORK/recovered/"
}

phase_verify() {
  banner verify
  note "Original folder"; status "$REPO"
  (cd "$REPO" && run git --no-pager log --oneline)
  run ls -d "$FORK"
}

phase_reapply() {
  banner reapply
  note "Use both: copy Retake's recovered code into the clean (rolled-back) machine"
  cp "$WORK/recovered/shop.py" "$WORK/recovered/test_shop.py" "$REPO/"
  status "$REPO"
  note "Real test output"; tests 5
}

phase_selftest() {
  local fail=0
  phase_setup >/dev/null; phase_agent >/dev/null
  grep -q "FAILED" "$WORK/tests_4.txt" || { echo "FAIL: the bad edit should make the tests fail"; fail=1; }
  grep -q "changed by AI" "$SETTINGS" || { echo "FAIL: settings file should be changed"; fail=1; }
  phase_recover >/dev/null
  (cd "$FORK" && "$PY" -m unittest test_shop >/dev/null 2>&1) || { echo "FAIL: recovered folder should pass"; fail=1; }
  (cd "$REPO" && "$PY" -m unittest test_shop >/dev/null 2>&1) && { echo "FAIL: original folder should still fail"; fail=1; }
  echo "settings: original" > "$SETTINGS"   # stands in for the Capsulate rollback (disk restored)
  git -C "$REPO" checkout -q -- shop.py test_shop.py
  phase_reapply >/dev/null
  grep -q "Ran 4 tests" "$WORK/tests_5.txt" && grep -q "^OK" "$WORK/tests_5.txt" || { echo "FAIL: use-both should pass 4 tests"; fail=1; }
  [ "$fail" = 0 ] && echo "selftest OK: agent broke 1 of 4; Retake recovered all 4; use-both = 4 tests OK, clean settings"
  return "$fail"
}

case "${1:-}" in
  setup|agent|recover|verify|reapply) "phase_$1" 2>&1 | tee -a "$EVID/$1.log" ;;
  all) for p in setup agent recover; do "phase_$p" 2>&1 | tee -a "$EVID/$p.log"; done ;;
  selftest) phase_selftest ;;
  *) echo "usage: $0 setup|agent|recover|verify|reapply|all|selftest" >&2; exit 2 ;;
esac
