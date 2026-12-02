#!/usr/bin/env bash
# Soft UniDepth prior (z + lam*phi) on the original GaussianLSS checkpoints: sedan Normal,
# suv/bus oracles and CTS for each (lam, sigma). lam=0 must reproduce GaussianLSS (0.4887).
source /home/user/robogeo_unidepth/eval_lib.sh
prior () { echo "model._target_=udglss.model.GaussianLSSDepthPrior +model.lam=$1 +model.sigma=$2"; }
ud_normal dpc_l0_s2 normal 0.08 sedan sedan $(prior 0 2)
for s in 2 5; do
  for l in 0.3 1 3 10; do
    P=dpc_l${l}_s${s}
    ud_normal $P normal 0.08 sedan sedan $(prior $l $s)
    for t in suv bus; do
      ud_normal $P oracle_$t 0.08 $t $t $(prior $l $s)
      ud_cts $P 0.08 $t $(prior $l $s)
    done
    python3 $ROOT/aggregate_prior.py > $ROOT/work/table_prior.txt 2>&1
  done
done
echo "[$(date +%H:%M)] sweep done"
