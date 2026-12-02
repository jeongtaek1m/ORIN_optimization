#!/usr/bin/env bash
# Confidence-aware gate: switch a camera if agreement < 0.5 AND UniDepth mean log-confidence < -0.258
# (thresholds set on sedan only: 5% of sedan cameras switch).
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
export BS=8
./docker_run.sh gateconf_a05 gate_conf UD_TAU=0.5 UD_TAU_C=-0.258 UD_SIGMA=0.5 UD_CACHE=$R/depth_cache_bevdepth_min_vits UD_CONF=$R/depth_cache_bevdepth_conf_vits
echo "[$(date +%H:%M)] gate_conf done"
