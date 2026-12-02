#!/usr/bin/env bash
# Gated evaluation (thresholds from the sedan agreement distribution: p05 = 0.2116, p01 = 0.0149).
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
export BS=8
C=UD_CACHE=$R/depth_cache_bevdepth_min_vits
./docker_run.sh gate_p05 gate UD_TAU=0.2116 UD_SIGMA=0.5 $C
./docker_run.sh gate_p01 gate UD_TAU=0.0149 UD_SIGMA=0.5 $C
echo "[$(date +%H:%M)] gate evals done"
