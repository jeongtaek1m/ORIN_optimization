#!/usr/bin/env bash
# nuScenes: UniDepth ViT-S cache on the BEVDepth grid (val), then official BEVDepth 2key with the
# same training-free variants as queue1 (after queue1 frees the GPU).
cd /home/user/robogeo_unidepth
until grep -q '\[cache\] done' build_cache_bevdepth_vits.log; do sleep 30; done
/home/user/hugsim/HUGSIM/.pixi/envs/default/bin/python -W ignore build_cache.py --grid bevdepth --model vits14 \
  --out $PWD/depth_cache_bevdepth_nusc_vits --tags nusc_val > build_cache_bevdepth_nusc_vits.log 2>&1
cd det
until grep -q 'queue1 done' out/queue1.out; do sleep 30; done
export BS=8 RUNNER=run_ud_nusc.sh
./docker_run.sh control none
./docker_run.sh replace_s1 replace UD_SIGMA=1.0
./docker_run.sh mix_a05_s1 mix UD_ALPHA=0.5 UD_SIGMA=1.0
./docker_run.sh prior_l1_s1 prior UD_LAM=1 UD_SIGMA=1.0
echo "[$(date +%H:%M)] queue2 done"
