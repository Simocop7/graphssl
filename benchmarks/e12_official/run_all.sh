#!/usr/bin/env bash
# E12c: the official DGI, CCA-SSG and GraphMAE code on Cora, CiteSeer and PubMed, seeds 0-9, CPU.
# Run from a clean, committed tree (each record stores the GraphSSL commit and a dirty flag).
# A failing run is reported and the queue goes on; the last line says how many failed.
set -uo pipefail
cd "$(dirname "$0")"
PY=../paper/e12/env/bin/python
LOG=${E12_LOG_DIR:-../paper/logs/e12}
mkdir -p "$LOG"
export TQDM_DISABLE=1
failed=0
run() {
  local name=$1; shift
  echo "$(date '+%F %T') start $name"
  if "$PY" "$@" >"$LOG/$name.log" 2>&1; then
    echo "$(date '+%F %T') done $name: $(grep -c ' -> ' "$LOG/$name.log") seeds"
  else
    echo "$(date '+%F %T') FAILED $name (see $LOG/$name.log)"; failed=$((failed + 1))
  fi
}
for d in cora citeseer pubmed; do run "dgi_$d" run_dgi.py --dataset "$d"; done
for d in cora citeseer pubmed; do run "ccassg_$d" run_ccassg.py --dataset "$d"; done
for d in citeseer cora pubmed; do run "graphmae_$d" run_graphmae.py --dataset "$d"; done
echo "$(date '+%F %T') E12 OFFICIAL DONE, $failed failed"
