#!/usr/bin/env bash
# Runs INSIDE robogeo-repro:1: fine-tune BEVDepth (carla_sedan_ft.py). Args: KEY=VALUE env settings, then
# optional extra trainer args after "--" (e.g. -- --limit_train_batches 20 for a smoke test).
export NVCC_PREPEND_FLAGS=""
source /home/user/robogeo_repro/mc3/etc/profile.d/conda.sh && conda activate bevdepth-b200
B=/home/hanyan_arch/viewpoint/BEVFormer/BEVDepth
ENV=/home/user/robogeo_repro/mc3/envs/bevdepth-b200
export CUDA_HOME=$ENV PATH=$ENV/bin:$PATH
export PYTHONPATH=/home/user/robogeo_repro/det/overlays/mmcv171_root:/home/user/robogeo_repro/det/overlays/mmdet3d017_root:$B
export TORCH_HOME=/home/user/.cache/torch USE_WANDB=0 USE_CBGS=0
export FT_INIT=$B/outputs/cts_ckpt_sedan.ckpt UD_CACHE=/home/user/robogeo_unidepth/depth_cache_bevdepth_min_vits
while [ $# -gt 0 ] && [ "$1" != "--" ]; do export "$1"; shift; done
[ "$1" = "--" ] && shift
mkdir -p /home/user/robogeo_unidepth/det/ft && cd /home/user/robogeo_unidepth/det/ft
python /home/user/robogeo_unidepth/det/carla_sedan_ft.py --gpus 1 -b ${BS:-4} "$@"
