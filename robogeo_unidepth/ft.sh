#!/usr/bin/env bash
# Fine-tune the RoboGeo GaussianLSS sedan checkpoint with the UniDepth prior on the depth logits
# and, as the control, with the same recipe and no prior (lam = 0). Then evaluate sedan Normal
# and CTS sedan -> suv/bus with each model's own setting, and resume the paused evaluations.
source /home/user/robogeo_unidepth/eval_lib.sh
until grep -q '\[cache\] done' $ROOT/build_cache_sedan.log; do sleep 60; done
export UD_GPU_FRACTION=0.6  # another job holds ~9 GB of the GPU
EPOCHS=${EPOCHS:-3}
LR=${LR:-1e-4}
prior () { echo "model._target_=udglss.model.GaussianLSSDepthPrior +model.lam=$1 +model.sigma=$2"; }

ft () { # uuid [extra hydra args...]
  local uuid=$1; shift
  grep -q '`Trainer.fit` stopped' logs_txt/ft_$uuid.log 2>/dev/null && return 0
  $PY $ROOT/run.py train +experiment=gaussianlss data=carla \
    data.dataset_dir=$D data.val_dataset_dir=$D data.labels_dir=$L/sedan data.val_labels_dir=$L/sedan_eval \
    +init_ckpt=$CK/sedan.ckpt experiment.project=ft-glss-carla experiment.uuid=$uuid experiment.logger=csv \
    experiment.val_viz_interval=100000 experiment.train_viz_interval=0 \
    trainer.max_epochs=$EPOCHS optimizer.lr=$LR \
    loader.train_batch_size=8 loader.val_batch_size=8 loader.num_workers=8 \
    ++trainer.devices=1 ++trainer.sync_batchnorm=False ++trainer.accumulate_grad_batches=4 +model.backbone.checkpoint=True \
    hydra.run.dir=$ROOT/work/outputs/ft_$uuid "$@" > logs_txt/ft_$uuid.log 2>&1
}
best () { ls -t $ROOT/work/logs/ft-glss-carla/$1/checkpoints/*.ckpt | head -1; }

# smoke test: a few steps of each variant must run end to end
ft smoke $(prior 1 5) trainer.max_epochs=1 trainer.limit_train_batches=20 trainer.limit_val_batches=5 \
  || { echo "smoke test failed"; exit 1; }
rm -rf $ROOT/work/logs/ft-glss-carla/smoke

ft prior_l1_s5 $(prior 1 5)
ft control $(prior 0 5)

for run in "prior_l1_s5 1" "control 0"; do
  set -- $run
  uuid=$1; lam=$2; P=ft_$uuid; CKPT=$(best $uuid); R=$ROOT/work/eval_results/$P
  [ -f $R/vr_normal/eval_vr.json ] || ud_normal $P normal 0.08 $CKPT sedan $(prior $lam 5)
  for t in suv bus; do
    [ -f $R/cts_$t/eval_cts.json ] || ud_eval $P $t 0.08 $CKPT $t +eval.protocol=cts +eval.target_platform=$t \
      '+eval.conditions=[EXT,IMG,CAL]' +eval.sedan_labels_dir=$L/sedan_eval +eval.viz_enable=false $(prior $lam 5)
  done
done
echo "[$(date +%H:%M)] fine-tuning done"
unset UD_GPU_FRACTION
bash $ROOT/norm_queue3.sh
