#!/usr/bin/env bash
# The fine-tuning study on lift-splat-shoot: LSS sedan checkpoint fine-tuned with the UniDepth
# prior (lam = 1, sigma = 5 m) and without it (control), 3 epochs each; then CTS sedan -> suv/bus.
# The original LSS is evaluated through the same pipeline (lam = 0) for the baseline and the
# suv/bus oracles, all at the same eval batch size (LSS voxel pooling depends on batch content).
source /home/user/robogeo_unidepth/eval_lib.sh
export UD_CACHE_DIR=$ROOT/depth_cache_lss PYTHONFAULTHANDLER=1 UD_GPU_FRACTION=0.8
CKL=/data1/RoboGeo/checkpoints/lss
until grep -q '\[cache\] done' $ROOT/build_cache_lss.log; do sleep 60; done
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
lss_normal () { # project uuid ckpt val_platform [extra...]
  lss_eval "$@" +eval.protocol=vr '+eval.axes=[]' +eval.viz_enable=false +eval.viewpoint_metadata_path=$META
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

# original LSS through the same pipeline: suv/bus oracles and CTS
R=$ROOT/work/eval_results/lss_base
for t in suv bus; do
  [ -f $R/vr_oracle_$t/eval_vr.json ] || retry lss_normal lss_base oracle_$t $CKL/$t.ckpt $t $(prior 0 5)
done
lss_cts lss_base $CKL/sedan.ckpt $(prior 0 5)

retry train prior_l1_s5 $(prior 1 5) || echo "prior training failed"
retry train control $(prior 0 5) || echo "control training failed"
for run in "prior_l1_s5 1" "control 0"; do
  set -- $run
  CKPT=$ROOT/work/logs/ft-lss-carla/$1/checkpoints/last.ckpt
  [ -f $CKPT ] && lss_cts lssft_$1 $CKPT $(prior $2 5)
done
echo "[$(date +%H:%M)] lss study done"
