#!/usr/bin/env bash
# Training-free UniDepth injection into BEVDepth: control + 4 variants, one container at a time.
cd /home/user/robogeo_unidepth/det
while [ -n "$(docker ps -q --filter ancestor=robogeo-repro:1)" ]; do sleep 30; done   # previous container still running
until grep -q '\[cache\] done' ../build_cache_bevdepth_vits.log; do sleep 30; done
export BS=8
./docker_run.sh control none
./docker_run.sh replace_s1 replace UD_SIGMA=1.0
./docker_run.sh mix_a05_s1 mix UD_ALPHA=0.5 UD_SIGMA=1.0
./docker_run.sh prior_l1_s1 prior UD_LAM=1 UD_SIGMA=1.0
./docker_run.sh replace_s2 replace UD_SIGMA=2.0
echo "[$(date +%H:%M)] queue1 done"
