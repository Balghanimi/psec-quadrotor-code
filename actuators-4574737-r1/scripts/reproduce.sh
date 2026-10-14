#!/usr/bin/env bash
# Reproduce the manuscript's numerical results from the recorded simulation runs and compare
# every regenerated file with the copy shipped in this release.
#
# usage: scripts/reproduce.sh [--replay] [OUT_DIR]
#   OUT_DIR   where the regenerated files are written (default: ./reproduction_output)
#   --replay  also re-simulate a random sample of 25 recorded holdout runs (takes several minutes)
# Set PYTHON to choose the interpreter (default: python3). No new optimisation is run.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
REPLAY=0
if [ "${1:-}" = "--replay" ]; then REPLAY=1; shift; fi
OUT=$(mkdir -p "${1:-reproduction_output}" && cd "${1:-reproduction_output}" && pwd)
PY="${PYTHON:-python3} -B"
F=$ROOT/data/frozen
PROTO=$ROOT/protocols/holdout_6Bb-v1.0/holdout_protocol_6Bb_v1.0.json
OPT=$ROOT/protocols/tuning_opt-v1.0/opt_protocol_v1.0.json
T=$ROOT/scripts/holdout_tools
A=$ROOT/scripts/analysis
fail=0
check() {  # check <label> <regenerated> <shipped>
  if diff -rq "$2" "$3" > /dev/null; then echo "  [identical] $1"; else echo "  [DIFFERS]   $1"; fail=1; fi
}

echo "1. Release integrity"
$PY "$ROOT/scripts/verify_release.py" "$ROOT" | tail -1 || fail=1

echo "2. Holdout analysis regenerated from the raw run archives (data/frozen/v6bb_step6bb/out)"
mkdir -p "$OUT/holdout"
$PY "$T/analyze_6bb.py" "$PROTO" "$F/v6bb_step6bb/out" "$OUT/holdout/analysis_6bb.json" > /dev/null
check "analysis_6bb.json" "$OUT/holdout/analysis_6bb.json" "$F/v6bb_step6bb/final/analysis_6bb.json"
$PY "$T/bounds_6bb.py" "$PROTO" "$OPT" "$OUT/holdout/bounds_6bb.json" "$OUT/holdout/tables_H16.md" > /dev/null
check "bounds_6bb.json (switching-gain and disturbance-bound calculations)" "$OUT/holdout/bounds_6bb.json" "$F/v6bb_step6bb/final/bounds_6bb.json"
check "tables_H16.md" "$OUT/holdout/tables_H16.md" "$F/v6bb_step6bb/final/tables_H16.md"
$PY "$T/linear_frontier_6bb.py" "$OUT/holdout/analysis_6bb.json" "$F/v6ba_step6ba/out/ms/Linear/ms_summary.json" \
    "$OUT/holdout/linfront_6bb.json" "$OUT/holdout/tables_H17.md" > /dev/null
check "linfront_6bb.json" "$OUT/holdout/linfront_6bb.json" "$F/v6bb_step6bb/final/linfront_6bb.json"
check "tables_H17.md" "$OUT/holdout/tables_H17.md" "$F/v6bb_step6bb/final/tables_H17.md"
$PY "$T/tables_6bb.py" "$PROTO" "$OUT/holdout/analysis_6bb.json" "$F/v6bb_step6bb/final/integrity_6bb.json" \
    "$OUT/holdout/tables_H1_H15.md" > /dev/null
check "tables_H1_H15.md" "$OUT/holdout/tables_H1_H15.md" "$F/v6bb_step6bb/final/tables_H1_H15.md"

echo "3. Data exports, manuscript tables, numerical claims and analytic checks"
$PY "$A/export_data.py" "$F/v6bb_step6bb" "$F/v6ba_step6ba" "$OUT/exports" > /dev/null
check "data/exports (16 CSV files)" "$OUT/exports" "$ROOT/data/exports"
$PY "$A/make_publication_tables.py" "$F/v6bb_step6bb" "$OUT/publication_tables" > /dev/null
check "data/publication_tables (Tables 1-3)" "$OUT/publication_tables" "$ROOT/data/publication_tables"
$PY "$A/verify_claims.py" "$F/v6bb_step6bb" "$F/v6ba_step6ba" "$OUT/claims" | tail -1
for f in claims_registry.csv claims_verification.txt; do
  check "data/claims/$f" "$OUT/claims/$f" "$ROOT/data/claims/$f"
done
$PY "$A/theory_checks.py" "$OUT/theory" > /dev/null
check "data/theory (reaching-condition tables)" "$OUT/theory" "$ROOT/data/theory"

echo "4. Figures (byte comparison requires matplotlib 3.11.2)"
FR=$OUT/figure_root; rm -rf "$FR"; mkdir -p "$FR/07_tables_and_data" "$FR/08_figures/candidates"
ln -s "$ROOT/data/exports" "$FR/07_tables_and_data/data_exports"
ln -s "$ROOT/figures/data" "$FR/08_figures/data"
$PY "$ROOT/figures/code/make_figures_handoff.py" "$FR" > /dev/null
for f in fig_frontier_holdout.png fig_upset_holdout.png fig_mechanism_exact.png; do
  check "figure PNG $f" "$FR/08_figures/candidates/$f" "$ROOT/figures/reference_png/$f"
done
mkdir -p "$OUT/figure3"
$PY "$ROOT/figures/code/make_fig3_mechanism_exact.py" "$FR" "$OUT/figure3" > /dev/null && echo "  [written]   Figure 3 with the c_eff axis in s^-1: $OUT/figure3"
$PY "$ROOT/figures/code/plot_6bb_report_figures.py" "$OUT/holdout/analysis_6bb.json" "$OUT/report_figures" > /dev/null
for f in fig_6bb_peak_vs_e0.png fig_6bb_holdout_tradeoff.png; do
  check "figure PNG $f" "$OUT/report_figures/$f" "$ROOT/figures/reference_png/$f"
done

if [ $REPLAY -eq 1 ]; then
  echo "5. Replay: re-simulate a random sample of recorded holdout runs (rng seed 6) and compare field by field"
  S0=$OUT/replay_root; rm -rf "$S0"; mkdir -p "$S0/step6bb/psec-code"
  ln -s "$ROOT/src/sim" "$S0/step6bb/psec-code/sim"
  $PY "$T/replay_6bb.py" "$PROTO" "$S0" "$F/v6bb_step6bb/out" "$OUT/replay_integrity.json" > "$OUT/replay_stdout.txt" || fail=1
  $PY -c "import json,sys; r=json.load(open(sys.argv[1]))['replay']; print(f'  replay: {r[\"identical\"]}/{r[\"n\"]} runs identical'); sys.exit(0 if r['all_identical'] else 1)" "$OUT/replay_integrity.json" || fail=1
fi

echo
if [ $fail -eq 0 ]; then echo "REPRODUCTION: ALL COMPARISONS IDENTICAL"; else echo "REPRODUCTION: DIFFERENCES FOUND (see above)"; fi
exit $fail
