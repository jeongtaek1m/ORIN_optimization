#!/usr/bin/env bash
# Runs INSIDE robogeo-repro:1. BEVDepth CTS (sedan ckpt -> suv/bus, conditions IMG and CAL) with
# UniDepth cell depth injected at inference (ud_bevdepth.py), plus sedan->sedan (SELF). Oracles are
# the stored repro values.
#   run_ud_cts.sh <name> <UD_MODE> [UD_SIGMA=.. UD_LAM=.. UD_ALPHA=..]
# No `set -u`: conda's cuda-nvcc activate hook references unset variables.
export NVCC_PREPEND_FLAGS=""
source /home/user/robogeo_repro/mc3/etc/profile.d/conda.sh && conda activate bevdepth-b200
B=/home/hanyan_arch/viewpoint/BEVFormer/BEVDepth
BENCH=/home/hanyan_arch/viewpoint/BEVFormer/bev_det_benchmark
export PYTHONPATH=/home/user/robogeo_repro/det/overlays/mmcv171_root:/home/user/robogeo_repro/det/overlays/mmdet3d017_root:$B:$BENCH
export TORCH_HOME=/home/user/.cache/torch   # resnet50 init weights (overwritten by the ckpt; avoids a download)
D=/home/user/robogeo_unidepth/det
OUT=$D/out/cts
mkdir -p $OUT $D/pkls
name=$1; export UD_MODE=$2; shift 2
for kv in "$@"; do export "$kv"; done
export UD_CACHE=${UD_CACHE:-/home/user/robogeo_unidepth/depth_cache_bevdepth_vits}
CKPT=${CKPT:-$B/outputs/cts_ckpt_sedan.ckpt}
cd $BENCH
for t in sedan suv bus; do
  # target vehicles: CAL = target images with the target's own calibration (the reported CTS setting);
  # CONDS="IMG CAL" also runs IMG (target images with the sedan calibration). SELF: sedan ckpt on its own val set.
  conds="${CONDS:-CAL}"; [ $t = sedan ] && conds=SELF
  for c in $conds; do
    pkl=$D/pkls/${t}_${c}_infos_val.pkl
    [ $c = SELF ] && pkl=$B/data/carla_infos_val_$t.pkl
    [ -f $pkl ] || python -c "import build_condition_pkls_bevdepth as P; P.make_cts_pkl('$c', target='$t', out_path='$pkl', target_pkl=P.BEVDEPTH_DATA + '/carla_infos_val_$t.pkl')"
    log=$OUT/${name}_${t}_${c}.log
    for attempt in 1 2 3; do   # intermittent segfaults at the first test batch: retry
      grep -q 'CARLA-EVAL' $log 2>/dev/null && break
      UD_RUN=_${name}_${t}_${c} BS=${BS:-16} bash $BENCH/run_bevdepth.sh $D/carla_${t}_ud.py $CKPT 1 $pkl > $log 2>&1
    done
    echo "$name $t $c $(grep -o 'CARLA-EVAL.*' $log | tail -1)"
  done
done
