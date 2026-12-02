#!/usr/bin/env bash
# Runs INSIDE robogeo-repro:1 (RUNNER=run_dump_depth.sh det/docker_run.sh). dump_own_depth.py for the sedan
# checkpoint on the sedan, suv and bus val sets, and for the suv and bus checkpoints on their own val set (oracle).
#   run_dump_depth.sh [EVERY=.. PAIRS=.. OUT=..]
# No `set -u`: conda's cuda-nvcc activate hook references unset variables.
for kv in "$@"; do export "$kv"; done
export NVCC_PREPEND_FLAGS=""
source /home/user/robogeo_repro/mc3/etc/profile.d/conda.sh && conda activate bevdepth-b200
B=/home/hanyan_arch/viewpoint/BEVFormer/BEVDepth
export PYTHONPATH=/home/user/robogeo_repro/det/overlays/mmcv171_root:/home/user/robogeo_repro/det/overlays/mmdet3d017_root:$B
export TORCH_HOME=/home/user/.cache/torch
D=/home/user/robogeo_unidepth/det
OUT=${OUT:-$D/out/depth_error}
mkdir -p $OUT
cd $B
for pair in ${PAIRS:-sedan:sedan sedan:suv sedan:bus suv:suv bus:bus}; do
  ck=${pair%%:*}; v=${pair##*:}
  f=$OUT/own_${ck}ckpt_${v}
  [ -f $f.npz ] || python $D/dump_own_depth.py $v $B/outputs/cts_ckpt_$ck.ckpt $f.npz > $f.log 2>&1
  echo "[dump] $ck ckpt on $v: $(tail -1 $f.log)"
done
echo "[dump] done"
