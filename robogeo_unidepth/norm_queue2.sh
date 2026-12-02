#!/usr/bin/env bash
# Depth-normalized prior (Normal, then CTS), then the soft-prior sweep gaps and VP; one GPU job at a time.
source /home/user/robogeo_unidepth/eval_lib.sh
norm () { echo "model._target_=udglss.model.GaussianLSSNormPrior +model.lam=1 +model.sigma=$1"; }
R=$ROOT/work/eval_results
for s in 6 3 12; do
  [ -f $R/norm_s$s/vr_normal/eval_vr.json ] || ud_normal norm_s$s normal 0.08 sedan sedan $(norm $s)
done
for s in 6 3 12; do
  for t in suv bus; do
    [ -f $R/norm_s$s/vr_oracle_$t/eval_vr.json ] || ud_normal norm_s$s oracle_$t 0.08 $t $t $(norm $s)
    [ -f $R/norm_s$s/cts_$t/eval_cts.json ] || ud_cts norm_s$s 0.08 $t $(norm $s)
  done
done
echo "[$(date +%H:%M)] norm done"
bash $ROOT/run_prior_sweep2.sh
bash $ROOT/run_vp.sh
