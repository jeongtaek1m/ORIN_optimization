#!/usr/bin/env bash
# Gate statistics pass: UD_TAU=0 never switches (predictions = original BEVDepth), but logs each camera's
# agreement between BEVDepth's depth and the UniDepth patch-min cells, per eval set.
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
export BS=8
C=UD_CACHE=$R/depth_cache_bevdepth_min_vits
./docker_run.sh gatestat gate UD_TAU=0 UD_SIGMA=0.5 UD_LOG=/home/user/robogeo_unidepth/det/out/gate/agree_{set}.txt $C
echo "[$(date +%H:%M)] gate stats done"
