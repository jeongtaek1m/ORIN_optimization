#!/usr/bin/env bash
source /home/user/robogeo_unidepth/eval_lib.sh
res () { tr '\r' '\n' < logs_txt/$1_normal.log | grep -oE 'vis>=2=[0-9.]+ all=[0-9.]+' | tail -1 | sed "s/^/$1 /" >> diag_results.txt; }
: > diag_results.txt
own=model._target_=udglss.model.GaussianLSSOwnDepth
ud_normal own_depth normal 0.08 sedan sedan $own; res own_depth
(cd $ROOT && /home/user/hugsim/HUGSIM/.pixi/envs/default/bin/python -W ignore build_gt_cache.py sedan_eval) > logs_txt/gt_cache.log 2>&1
UD_CACHE_DIR=$ROOT/depth_cache_gt ud_normal gt_a0.08 normal 0.08 sedan sedan; res gt_a0.08
for a in 0.04 0.14 0.20; do ud_normal ud_a$a normal $a sedan sedan; res ud_a$a; done
for a in 0.04 0.14; do UD_CACHE_DIR=$ROOT/depth_cache_gt ud_normal gt_a$a normal $a sedan sedan; res gt_a$a; done
