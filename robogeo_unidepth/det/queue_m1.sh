#!/usr/bin/env bash
# Methods from the literature, training-free, on the base sedan model:
#   remap     ground-plane (camera height / pitch) remap of the network's own depth (scale recovery from camera height)
#   mlpsrc    camera-aware MLP fed the source rig's extrinsics
#   gt        upper bound: ground-truth cell depth injected (replace), to see how much depth alone can recover
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
export BS=8
./docker_run.sh remap none UD_REMAP=1
./docker_run.sh remap_mlpsrc none UD_REMAP=1 UD_MLP_SRC=1
until grep -q '\[gt\] done' out/build_gt_cache.log; do sleep 30; done
./docker_run.sh gt_s05 replace UD_SIGMA=0.5 UD_CACHE=$R/depth_cache_bevdepth_gt
./docker_run.sh gt_s05_mlpsrc replace UD_SIGMA=0.5 UD_CACHE=$R/depth_cache_bevdepth_gt UD_MLP_SRC=1
./docker_run.sh mlpsrc none UD_MLP_SRC=1
echo "[$(date +%H:%M)] m1 done"
