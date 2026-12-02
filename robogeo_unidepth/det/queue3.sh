#!/usr/bin/env bash
# Same training-free injection with the patch-min UniDepth cells (BEVDepth's label rule), after queue2.
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
until grep -q '\[cache\] done' $R/build_cache_bevdepth_nusc_min_vits.log 2>/dev/null; do sleep 30; done
until grep -q 'queue2 done' out/queue2.out 2>/dev/null; do sleep 30; done
export BS=8
C=UD_CACHE=$R/depth_cache_bevdepth_min_vits
./docker_run.sh rmin_s05 replace UD_SIGMA=0.5 $C
./docker_run.sh rmin_s1 replace UD_SIGMA=1.0 $C
./docker_run.sh mmin_a05_s05 mix UD_ALPHA=0.5 UD_SIGMA=0.5 $C
./docker_run.sh mmin_a03_s05 mix UD_ALPHA=0.3 UD_SIGMA=0.5 $C
export RUNNER=run_ud_nusc.sh
C=UD_CACHE=$R/depth_cache_bevdepth_nusc_min_vits
./docker_run.sh control none
./docker_run.sh rmin_s05 replace UD_SIGMA=0.5 $C
./docker_run.sh mmin_a05_s05 mix UD_ALPHA=0.5 UD_SIGMA=0.5 $C
echo "[$(date +%H:%M)] queue3 done"
