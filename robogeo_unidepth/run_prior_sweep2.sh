#!/usr/bin/env bash
# Soft-prior sweep, weaker priors first (lam=0.3/sigma=2 already drops sedan Normal to 0.37,
# and lam>=3 approaches the hard replacement measured earlier). Finished evals are skipped.
source /home/user/robogeo_unidepth/eval_lib.sh
while pgrep -f 'experiment.project=dpc_' > /dev/null; do sleep 30; done
prior () { echo "model._target_=udglss.model.GaussianLSSDepthPrior +model.lam=$1 +model.sigma=$2"; }
R=$ROOT/work/eval_results
for l in 0.03 0.1 0.3 1; do
  for s in 2 5; do
    P=dpc_l${l}_s${s}
    [ -f $R/$P/vr_normal/eval_vr.json ] || ud_normal $P normal 0.08 sedan sedan $(prior $l $s)
    for t in suv bus; do
      [ -f $R/$P/vr_oracle_$t/eval_vr.json ] || ud_normal $P oracle_$t 0.08 $t $t $(prior $l $s)
      [ -f $R/$P/cts_$t/eval_cts.json ] || ud_cts $P 0.08 $t $(prior $l $s)
    done
    python3 $ROOT/aggregate_prior.py > $ROOT/work/table_prior.txt 2>&1
  done
done
echo "[$(date +%H:%M)] sweep done"
