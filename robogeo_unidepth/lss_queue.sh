#!/usr/bin/env bash
# LSS fine-tuning study, one GPU job at a time. Batch 8 x accumulate 4 (effective 32): LSS at batch 16
# (96 images of 224x480 + the frustum) needs about 28 GB and failed with OOM.
#  RoboGeo (CTS sedan -> suv/bus): prior ViT-L, control, prior ViT-S; 3 epochs each.
#  nuScenes (Normal on val): official LSS baseline, control, prior ViT-S; 2 epochs each.
source /home/user/robogeo_unidepth/eval_lib.sh
export PYTHONFAULTHANDLER=1 UD_GPU_FRACTION=0.75
CKL=/data1/RoboGeo/checkpoints/lss
NL=/home/user/anchorlift_work/nuscenes_labels
NINIT=$ROOT/lss_nuscenes_official_224x480.ckpt
prior () { echo "model._target_=udglss.lss.LSSDepthPrior +model.lam=$1 +model.sigma=$2"; }
retry () { local i; for i in 1 2 3; do "$@" && return 0; echo "[$(date +%H:%M)] attempt $i failed: $*" | cut -c1-160; sleep 30; done; return 1; }
COMMON="experiment.logger=csv loader.val_batch_size=8 loader.num_workers=8 ++trainer.devices=1 ++trainer.sync_batchnorm=False"

carla_eval () { # project uuid ckpt val_platform [extra...]
  local proj=$1 uuid=$2 ckpt=$3 val=$4; shift 4
  local data="data.version=v1.0-carla_${val}_eval data.labels_dir=$L/${val}_eval data.val_version=v1.0-carla_${val}_eval data.val_labels_dir=$L/${val}_eval"
  $PY $ROOT/run.py eval +experiment=lss data=carla data.dataset_dir=$D data.val_dataset_dir=$D $data \
    +ckpt=$ckpt experiment.project=$proj experiment.uuid=$uuid $COMMON \
    hydra.run.dir=$ROOT/work/outputs/${proj}_${uuid} "$@" > logs_txt/${proj}_${uuid}.log 2>&1
}
carla_cts () { # project ckpt [extra...]
  local proj=$1 ckpt=$2 t; shift 2
  for t in suv bus; do
    [ -f $ROOT/work/eval_results/$proj/cts_$t/eval_cts.json ] || retry carla_eval $proj $t $ckpt $t \
      +eval.protocol=cts +eval.target_platform=$t '+eval.conditions=[EXT,IMG,CAL]' \
      +eval.sedan_labels_dir=$L/sedan_eval +eval.viz_enable=false "$@"
  done
}
train () { # project uuid init epochs data-args... -- extra
  local proj=$1 uuid=$2 init=$3 epochs=$4; shift 4
  grep -q '`Trainer.fit` stopped' logs_txt/${proj}_$uuid.log 2>/dev/null && return 0
  rm -rf $ROOT/work/logs/$proj/$uuid
  $PY $ROOT/run.py train +experiment=lss "$@" +init_ckpt=$init \
    experiment.project=$proj experiment.uuid=$uuid experiment.val_viz_interval=100000 experiment.train_viz_interval=0 \
    trainer.max_epochs=$epochs optimizer.lr=1e-4 loader.train_batch_size=8 ++trainer.accumulate_grad_batches=4 $COMMON \
    hydra.run.dir=$ROOT/work/outputs/${proj}_$uuid > logs_txt/${proj}_$uuid.log 2>&1
}
CDATA="data=carla data.dataset_dir=$D data.val_dataset_dir=$D data.labels_dir=$L/sedan data.val_labels_dir=$L/sedan_eval"
carla_run () { # uuid cache lam
  local uuid=$1 lam=$3; export UD_CACHE_DIR=$2
  retry train ft-lss-carla $uuid $CKL/sedan.ckpt 3 $CDATA $(prior $lam 5) || { echo "[$(date +%H:%M)] carla $uuid training failed"; return 1; }
  carla_cts lssft_$uuid $ROOT/work/logs/ft-lss-carla/$uuid/checkpoints/last.ckpt $(prior $lam 5)
  echo "[$(date +%H:%M)] carla $uuid done"
}
NDATA="data=nuscenes data.dataset_dir=/data1/nuscenes data.labels_dir=$NL"
nusc_normal () { # project ckpt [extra...]
  local proj=$1 ckpt=$2; shift 2
  [ -f $ROOT/work/eval_results/$proj/vr_normal/eval_vr.json ] && return 0
  $PY $ROOT/run.py eval +experiment=lss $NDATA +ckpt=$ckpt experiment.project=$proj experiment.uuid=normal $COMMON \
    +eval.protocol=vr '+eval.axes=[]' +eval.viz_enable=false +eval.viewpoint_metadata_path=$META \
    hydra.run.dir=$ROOT/work/outputs/${proj}_normal "$@" > logs_txt/${proj}_normal.log 2>&1
}
nusc_run () { # uuid cache lam
  local uuid=$1 lam=$3; export UD_CACHE_DIR=$2
  retry train ft-lss-nusc $uuid $NINIT 2 $NDATA $(prior $lam 5) || { echo "[$(date +%H:%M)] nusc $uuid training failed"; return 1; }
  retry nusc_normal nusc_lss_$uuid $ROOT/work/logs/ft-lss-nusc/$uuid/checkpoints/last.ckpt $(prior $lam 5)
  echo "[$(date +%H:%M)] nusc $uuid done"
}

carla_run prior_l1_s5 $ROOT/depth_cache_lss 1
carla_run control $ROOT/depth_cache_lss 0
carla_run prior_vits_l1_s5 $ROOT/depth_cache_lss_vits 1
echo "[$(date +%H:%M)] carla lss study done"

until grep -q '\[cache\] done' $ROOT/build_cache_lss_nusc_vits.log 2>/dev/null; do sleep 60; done
export UD_CACHE_DIR=$ROOT/depth_cache_lss_nusc_vits
retry nusc_normal nusc_lss_official $NINIT $(prior 0 5)
nusc_run control $ROOT/depth_cache_lss_nusc_vits 0
nusc_run prior_vits_l1_s5 $ROOT/depth_cache_lss_nusc_vits 1
echo "[$(date +%H:%M)] nuscenes lss study done" | tee -a $ROOT/nusc_lss.out
