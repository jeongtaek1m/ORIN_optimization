#!/usr/bin/env bash
# Resume the fine-tuning study: control fine-tune (lam = 0), then sedan Normal + CTS for both
# fine-tuned models. Segfaults seen on 11-19 are retried; faulthandler logs the Python stack.
source /home/user/robogeo_unidepth/eval_lib.sh
export PYTHONFAULTHANDLER=1 UD_GPU_FRACTION=0.8
EPOCHS=3; LR=1e-4
prior () { echo "model._target_=udglss.model.GaussianLSSDepthPrior +model.lam=$1 +model.sigma=$2"; }
retry () { local i; for i in 1 2 3; do "$@" && return 0; echo "[$(date +%H:%M)] attempt $i failed: $*" | cut -c1-160; sleep 30; done; return 1; }
train () { # uuid [extra hydra args...]
  local uuid=$1; shift
  grep -q '`Trainer.fit` stopped' logs_txt/ft_$uuid.log 2>/dev/null && return 0
  rm -rf $ROOT/work/logs/ft-glss-carla/$uuid
  $PY $ROOT/run.py train +experiment=gaussianlss data=carla \
    data.dataset_dir=$D data.val_dataset_dir=$D data.labels_dir=$L/sedan data.val_labels_dir=$L/sedan_eval \
    +init_ckpt=$CK/sedan.ckpt experiment.project=ft-glss-carla experiment.uuid=$uuid experiment.logger=csv \
    experiment.val_viz_interval=100000 experiment.train_viz_interval=0 \
    trainer.max_epochs=$EPOCHS optimizer.lr=$LR \
    loader.train_batch_size=8 loader.val_batch_size=8 loader.num_workers=8 \
    ++trainer.devices=1 ++trainer.sync_batchnorm=False ++trainer.accumulate_grad_batches=4 +model.backbone.checkpoint=True \
    hydra.run.dir=$ROOT/work/outputs/ft_$uuid "$@" > logs_txt/ft_$uuid.log 2>&1
}
retry train control $(prior 0 5) || { echo "control training failed"; exit 1; }

for run in "prior_l1_s5 1" "control 0"; do
  set -- $run
  uuid=$1; lam=$2; P=ft_$uuid; R=$ROOT/work/eval_results/$P
  CKPT=$ROOT/work/logs/ft-glss-carla/$uuid/checkpoints/last.ckpt
  [ -f $CKPT ] || { echo "missing $CKPT"; continue; }
  [ -f $R/vr_normal/eval_vr.json ] || retry ud_normal $P normal 0.08 $CKPT sedan $(prior $lam 5)
  for t in suv bus; do
    [ -f $R/cts_$t/eval_cts.json ] || retry ud_eval $P $t 0.08 $CKPT $t +eval.protocol=cts +eval.target_platform=$t \
      '+eval.conditions=[EXT,IMG,CAL]' +eval.sedan_labels_dir=$L/sedan_eval +eval.viz_enable=false $(prior $lam 5)
  done
done
echo "[$(date +%H:%M)] fine-tuning study done"
