#!/usr/bin/env bash
# Full-val depth error study: BEVDepth own-depth dumps (docker), then UniDepth cell and pixel errors, then the
# table. One GPU job at a time, each with a memory cap, because the GPU is shared.
cd /home/user/robogeo_unidepth
O=det/out/depth_error
mkdir -p $O
echo "[$(date +%H:%M)] dumps"
RUNNER=run_dump_depth.sh bash det/docker_run.sh
echo "[$(date +%H:%M)] unidepth"
PYTHONDONTWRITEBYTECODE=1 /home/user/hugsim/HUGSIM/.pixi/envs/default/bin/python -W ignore \
  det/unidepth_depth_error.py $O > $O/unidepth.log 2>&1
tail -1 $O/unidepth.log
echo "[$(date +%H:%M)] table"
python3 det/depth_error_table.py $O
echo "[$(date +%H:%M)] depth error study done"
