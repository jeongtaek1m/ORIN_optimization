#!/usr/bin/env bash
# After lss_ft.sh: LSS fine-tuned with the UniDepthV2 ViT-S prior (the size that fits Orin), followed
# by CTS sedan -> suv/bus.
# One GPU job at a time; same recipe as lss_ft.sh (3 epochs, Adam 1e-4, batch 16 x 2).
source /home/user/robogeo_unidepth/eval_lib.sh
export PYTHONFAULTHANDLER=1 UD_GPU_FRACTION=0.8
CKL=/data1/RoboGeo/checkpoints/lss
until grep -q 'lss study done' $ROOT/lss_ft.out 2>/dev/null; do sleep 60; done
until grep -q '\[cache\] done' $ROOT/build_cache_lss_vits.log; do sleep 60; done
prior () { echo "model._target_=udglss.lss.LSSDepthPrior +model.lam=$1 +model.sigma=$2"; }
retry () { local i; for i in 1 2 3; do "$@" && return 0; echo "[$(date +%H:%M)] attempt $i failed: $*" | cut -c1-160; sleep 30; done; return 1; }

lss_eval () { # project uuid ckpt val_platform [extra hydra args...]
  local proj=$1 uuid=$2 ckpt=$3 val=$4; shift 4
  local data
  if [ "$val" = sedan ]; then
    data="data.labels_dir=$L/sedan data.val_labels_dir=$L/sedan_eval"
  else
    data="data.version=v1.0-carla_${val}_eval data.labels_dir=$L/${val}_eval
          data.val_version=v1.0-carla_${val}_eval data.val_labels_dir=$L/${val}_eval"
  fi
  $PY $ROOT/run.py eval +experiment=lss data=carla data.dataset_dir=$D data.val_dataset_dir=$D $data \
    +ckpt=$ckpt experiment.project=$proj experiment.uuid=$uuid experiment.logger=csv \
    loader.val_batch_size=16 loader.num_workers=6 ++trainer.devices=1 ++trainer.sync_batchnorm=False \
    hydra.run.dir=$ROOT/work/outputs/${proj}_${uuid} "$@" > logs_txt/${proj}_${uuid}.log 2>&1
}
lss_cts () { # project ckpt [extra...]
  local proj=$1 ckpt=$2 t; shift 2
  for t in suv bus; do
    [ -f $ROOT/work/eval_results/$proj/cts_$t/eval_cts.json ] || retry lss_eval $proj $t $ckpt $t \
      +eval.protocol=cts +eval.target_platform=$t '+eval.conditions=[EXT,IMG,CAL]' \
      +eval.sedan_labels_dir=$L/sedan_eval +eval.viz_enable=false "$@"
  done
}
train () { # uuid [extra hydra args...]
  local uuid=$1; shift
  grep -q '`Trainer.fit` stopped' logs_txt/lssft_$uuid.log 2>/dev/null && return 0
  rm -rf $ROOT/work/logs/ft-lss-carla/$uuid
  $PY $ROOT/run.py train +experiment=lss data=carla \
    data.dataset_dir=$D data.val_dataset_dir=$D data.labels_dir=$L/sedan data.val_labels_dir=$L/sedan_eval \
    +init_ckpt=$CKL/sedan.ckpt experiment.project=ft-lss-carla experiment.uuid=$uuid experiment.logger=csv \
    experiment.val_viz_interval=100000 experiment.train_viz_interval=0 \
    trainer.max_epochs=3 optimizer.lr=1e-4 \
    loader.train_batch_size=16 loader.val_batch_size=16 loader.num_workers=8 \
    ++trainer.devices=1 ++trainer.sync_batchnorm=False ++trainer.accumulate_grad_batches=2 \
    hydra.run.dir=$ROOT/work/outputs/lssft_$uuid "$@" > logs_txt/lssft_$uuid.log 2>&1
}
run () { # uuid cache_dir lam [extra hydra args...]
  local uuid=$1 cache=$2 lam=$3; shift 3
  export UD_CACHE_DIR=$cache
  retry train $uuid $(prior $lam 5) "$@" || { echo "[$(date +%H:%M)] training $uuid failed"; return 1; }
  lss_cts lssft_$uuid $ROOT/work/logs/ft-lss-carla/$uuid/checkpoints/last.ckpt $(prior $lam 5)
  echo "[$(date +%H:%M)] $uuid done"
}

VITL=$ROOT/depth_cache_lss
VITS=$ROOT/depth_cache_lss_vits
run prior_vits_l1_s5 $VITS 1
echo "[$(date +%H:%M)] lss extra study done"
