#!/usr/bin/env bash
# One GPU job at a time: depth-normalized prior first, then nuScenes, the soft-prior sweep and VP.
source /home/user/robogeo_unidepth/eval_lib.sh
until grep -q '\[cache\] done' $ROOT/build_cache_sedan_sub.log; do sleep 30; done
[ -f $ROOT/depth_map_sedan.npz ] || $PY $ROOT/fit_depth_map.py +experiment=gaussianlss data=carla \
  data.dataset_dir=$D data.val_dataset_dir=$D data.labels_dir=$L/sedan data.val_labels_dir=$L/sedan_eval \
  +ckpt=$CK/sedan.ckpt experiment.logger=csv experiment.project=fit experiment.uuid=sedan \
  hydra.run.dir=$ROOT/work/outputs/fit > logs_txt/fit_depth_map.log 2>&1
norm () { echo "model._target_=udglss.model.GaussianLSSNormPrior +model.lam=1 +model.sigma=$1"; }
R=$ROOT/work/eval_results
for s in 6 3 12; do
  P=norm_s$s
  [ -f $R/$P/vr_normal/eval_vr.json ] || ud_normal $P normal 0.08 sedan sedan $(norm $s)
done
for s in 6 3 12; do
  P=norm_s$s
  for t in suv bus; do
    [ -f $R/$P/vr_oracle_$t/eval_vr.json ] || ud_normal $P oracle_$t 0.08 $t $t $(norm $s)
    [ -f $R/$P/cts_$t/eval_cts.json ] || ud_cts $P 0.08 $t $(norm $s)
  done
done
echo "[$(date +%H:%M)] norm done"
bash /home/user/anchorlift_work/nusc_eval.sh
bash $ROOT/run_prior_sweep2.sh
bash $ROOT/run_vp.sh
