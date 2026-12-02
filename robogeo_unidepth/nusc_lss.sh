#!/usr/bin/env bash
# nuScenes Normal-preservation check for LSS + UniDepth prior. Start: the official LSS nuScenes vehicle
# model (converted to 224x480). Fine-tune 3 epochs with the prior (ViT-S, then ViT-L if its cache is
# ready) and without it (control), same recipe as the RoboGeo runs; evaluate Normal IoU on nuScenes val.
source /home/user/robogeo_unidepth/eval_lib.sh
export PYTHONFAULTHANDLER=1 UD_GPU_FRACTION=0.8
NL=/home/user/anchorlift_work/nuscenes_labels
INIT=$ROOT/lss_nuscenes_official_224x480.ckpt
until grep -q 'lss extra study done' $ROOT/lss_more.out 2>/dev/null; do sleep 60; done
until grep -q '\[cache\] done' $ROOT/build_cache_lss_nusc_vits.log 2>/dev/null; do sleep 60; done
prior () { echo "model._target_=udglss.lss.LSSDepthPrior +model.lam=$1 +model.sigma=$2"; }
retry () { local i; for i in 1 2 3; do "$@" && return 0; echo "[$(date +%H:%M)] attempt $i failed: $*" | cut -c1-160; sleep 30; done; return 1; }
DATA="data=nuscenes data.dataset_dir=/data1/nuscenes data.labels_dir=$NL"

normal () { # project ckpt [extra hydra args...]
  local proj=$1 ckpt=$2; shift 2
  [ -f $ROOT/work/eval_results/$proj/vr_normal/eval_vr.json ] && return 0
  $PY $ROOT/run.py eval +experiment=lss $DATA +ckpt=$ckpt experiment.project=$proj experiment.uuid=normal \
    experiment.logger=csv loader.val_batch_size=16 loader.num_workers=6 ++trainer.devices=1 \
    ++trainer.sync_batchnorm=False +eval.protocol=vr '+eval.axes=[]' +eval.viz_enable=false \
    +eval.viewpoint_metadata_path=$META hydra.run.dir=$ROOT/work/outputs/${proj}_normal "$@" \
    > logs_txt/${proj}_normal.log 2>&1
}
train () { # uuid [extra hydra args...]
  local uuid=$1; shift
  grep -q '`Trainer.fit` stopped' logs_txt/nuscft_$uuid.log 2>/dev/null && return 0
  rm -rf $ROOT/work/logs/ft-lss-nusc/$uuid
  $PY $ROOT/run.py train +experiment=lss $DATA +init_ckpt=$INIT \
    experiment.project=ft-lss-nusc experiment.uuid=$uuid experiment.logger=csv \
    experiment.val_viz_interval=100000 experiment.train_viz_interval=0 \
    trainer.max_epochs=3 optimizer.lr=1e-4 \
    loader.train_batch_size=16 loader.val_batch_size=16 loader.num_workers=8 \
    ++trainer.devices=1 ++trainer.sync_batchnorm=False ++trainer.accumulate_grad_batches=2 \
    hydra.run.dir=$ROOT/work/outputs/nuscft_$uuid "$@" > logs_txt/nuscft_$uuid.log 2>&1
}
run () { # uuid cache lam
  local uuid=$1; export UD_CACHE_DIR=$2; local lam=$3
  retry train $uuid $(prior $lam 5) || { echo "[$(date +%H:%M)] training $uuid failed"; return 1; }
  retry normal nusc_lss_$uuid $ROOT/work/logs/ft-lss-nusc/$uuid/checkpoints/last.ckpt $(prior $lam 5)
  echo "[$(date +%H:%M)] $uuid done"
}

VITS=$ROOT/depth_cache_lss_nusc_vits
VITL=$ROOT/depth_cache_lss_nusc_vitl
export UD_CACHE_DIR=$VITS
retry normal nusc_lss_official $INIT $(prior 0 5)        # official LSS at 224x480, no fine-tuning
run control $VITS 0
run prior_vits_l1_s5 $VITS 1
until grep -q '\[cache\] done' $ROOT/build_cache_lss_nusc_vitl.log 2>/dev/null; do sleep 60; done
run prior_l1_s5 $VITL 1
echo "[$(date +%H:%M)] nuscenes lss study done"
