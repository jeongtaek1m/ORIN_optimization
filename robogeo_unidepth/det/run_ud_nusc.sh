#!/usr/bin/env bash
# Runs INSIDE robogeo-repro:1: official BEVDepth 2key on nuScenes val with UniDepth injected (ud_bevdepth.py).
#   run_ud_nusc.sh <name> <UD_MODE> [UD_SIGMA=.. UD_LAM=.. UD_ALPHA=..]
export NVCC_PREPEND_FLAGS=""
source /home/user/robogeo_repro/mc3/etc/profile.d/conda.sh && conda activate bevdepth-b200
B=/home/hanyan_arch/viewpoint/BEVFormer/BEVDepth
ENV=/home/user/robogeo_repro/mc3/envs/bevdepth-b200
export CUDA_HOME=$ENV PATH=$ENV/bin:$PATH
export PYTHONPATH=/home/user/robogeo_repro/det/overlays/mmcv171_root:/home/user/robogeo_repro/det/overlays/mmdet3d017_root:$B
export TORCH_HOME=/home/user/.cache/torch
D=/home/user/robogeo_unidepth/det
mkdir -p $D/out/nusc
name=$1; export UD_MODE=$2; shift 2
for kv in "$@"; do export "$kv"; done
export UD_CACHE=${UD_CACHE:-/home/user/robogeo_unidepth/depth_cache_bevdepth_nusc_vits}
log=$D/out/nusc/$name.log
cd $B
for attempt in 1 2 3; do   # intermittent segfaults at the first test batch: retry
  grep -q '^NDS' $log 2>/dev/null && break
  python $D/nusc_2key_ud.py --ckpt_path $D/ckpt/bev_depth_lss_r50_256x704_128x128_24e_2key.pth \
    -e --gpus 1 -b ${BS:-8} > $log 2>&1
done
echo "$name $(grep -E '^(mAP|NDS):' $log | tr '\n' ' ')"
