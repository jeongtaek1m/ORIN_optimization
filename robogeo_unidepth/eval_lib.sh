#!/usr/bin/env bash
# UniDepth-GaussianLSS evaluation with the original GaussianLSS checkpoints (no training).
ROOT=/home/user/robogeo_unidepth
SRC=/data1/RoboGeo/models/bevunify_src
D=/data1/RoboGeo/carla_geobev
L=/data1/RoboGeo/carla_geobev_labels/gaussianlss
CK=/data1/RoboGeo/checkpoints/glss
META=/home/user/robogeo_repro/seg/viewpoint_metadata_local.json
PY=/home/user/miniconda3/envs/GaussianLSS/bin/python
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$ROOT:$SRC:/home/user/robogeo_repro/seg/pydeps
cd $ROOT/work || exit 1
mkdir -p logs_txt

ud_eval () { # project uuid alpha ckpt_platform|ckpt_path val_platform [extra hydra args...]
  local proj=$1 uuid=$2 alpha=$3 ck=$4 val=$5; shift 5
  local data ckpt=$CK/$ck.ckpt
  [[ $ck == /* ]] && ckpt=$ck
  if [ "$val" = sedan ]; then
    data="data.labels_dir=$L/sedan data.val_labels_dir=$L/sedan_eval"
  else
    data="data.version=v1.0-carla_${val}_eval data.labels_dir=$L/${val}_eval
          data.val_version=v1.0-carla_${val}_eval data.val_labels_dir=$L/${val}_eval"
  fi
  $PY $ROOT/run.py eval +experiment=gaussianlss data=carla \
    data.dataset_dir=$D data.val_dataset_dir=$D $data \
    model._target_=udglss.model.GaussianLSSUniDepth +model.alpha=$alpha \
    +ckpt=$ckpt experiment.project=$proj experiment.uuid=$uuid experiment.logger=csv \
    loader.val_batch_size=16 loader.num_workers=6 ++trainer.devices=1 ++trainer.sync_batchnorm=False \
    hydra.run.dir=$ROOT/work/outputs/${proj}_${uuid} "$@" \
    > logs_txt/${proj}_${uuid}.log 2>&1
}

ud_normal () { # project uuid alpha ckpt_platform val_platform [extra hydra args...]
  ud_eval "$@" +eval.protocol=vr '+eval.axes=[]' +eval.viz_enable=false \
    +eval.viewpoint_metadata_path=$META
}

ud_cts () { # project alpha target [extra hydra args...]
  local proj=$1 alpha=$2 t=$3; shift 3
  ud_eval $proj $t $alpha sedan $t +eval.protocol=cts +eval.target_platform=$t \
    '+eval.conditions=[EXT,IMG,CAL]' +eval.sedan_labels_dir=$L/sedan_eval +eval.viz_enable=false "$@"
}

ud_vp () { # project alpha
  ud_eval $1 sedan $2 sedan sedan +eval.protocol=vr +eval.viz_enable=false \
    +eval.viewpoint_metadata_path=$META
}
