#!/usr/bin/env bash
# Run every check of the paper and write each output to results/<name>.out.txt.
#   bash run_all.sh            Python scripts (and Sage, if `sage` is on the PATH)
#   bash run_all.sh --lean     also compile the Lean modules (needs `lake build` done first)
# A script passes when it exits 0 and prints ALL CHECKS PASSED. A summary is printed at the end.
set -u
cd "$(dirname "$0")/code"
PY="${PYTHON:-python3}"
pass=0; fail=0; failed=()
run() {  # name, command...
  local name=$1; shift
  local out="../results/$name.out.txt" tmp; tmp=$(mktemp)
  local t0=$SECONDS ok=0
  # stdout goes to a temp file (some scripts also write their own copy of it to results/)
  "$@" > "$tmp" 2>&1 && grep -qiE "ALL CHECKS PASSED|ALL OK|ALL PASS/FAIL CHECKS .*PASSED" "$tmp" && ok=1
  mv "$tmp" "$out"
  if [ $ok = 1 ]; then
    pass=$((pass+1)); printf "PASS %-40s %4ss\n" "$name" $((SECONDS-t0))
  else
    fail=$((fail+1)); failed+=("$name"); printf "FAIL %-40s %4ss\n" "$name" $((SECONDS-t0))
  fi
}
# brownian_from_gas is a documented negative result: it fails its four pre-specified checks
# (G1-G4) and is not cited for any result (Supplemental Material, scope of the Langevin layer). It is run and reported, not counted.
EXPECTED_FAIL="brownian_from_gas"
for f in *.py; do run "${f%.py}" "$PY" "$f"; done
if command -v sage >/dev/null; then
  for f in sage/*.sage; do run "$(basename "$f").sage" sage "$f"; done
else
  echo "sage not found: Sage scripts skipped (their last outputs are in results/)"
fi
if [ "${1:-}" = "--lean" ]; then
  for f in lean/*.lean; do
    name="$(basename "$f")"; out="../results/$name.out.txt"
    if (cd .. && lake env lean "code/$f") > "$out" 2>&1 && ! grep -q "sorryAx\|error" "$out"; then
      pass=$((pass+1)); echo "PASS $name"
    else fail=$((fail+1)); failed+=("$name"); echo "FAIL $name"; fi
  done
fi
unexpected=(); for n in "${failed[@]:-}"; do [ -n "$n" ] && [ "$n" != "$EXPECTED_FAIL" ] && unexpected+=("$n"); done
echo "passed: $pass  failed: $fail ${failed[*]:-}  (expected failure: $EXPECTED_FAIL)"
[ "${#unexpected[@]}" -eq 0 ]
