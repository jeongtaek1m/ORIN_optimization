#!/usr/bin/env bash
# Fine-tuning study (2 epochs each, lr 0.1x, batch 4): replacement-aware (p=0.5) first, then the control (p=0),
# then CTS evaluation of both with their own depth (none) and with UniDepth replacement.
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
until grep -q '\[cache\] done' $R/build_cache_bevdepth_min_vits_train.log 2>/dev/null; do sleep 60; done
export BS=4
for spec in "ft_rep05 0.5" "ft_ctrl 0.0"; do
  set -- $spec
  ls ft/outputs/$1/lightning_logs/*/checkpoints/epoch=1-*.ckpt > /dev/null 2>&1 || \
    RUNNER=run_ft.sh ./docker_run.sh FT_NAME=$1 FT_P_REPLACE=$2 FT_EPOCHS=2 > out/ft/$1.log 2>&1
  echo "[$(date +%H:%M)] trained $1: $(ls ft/outputs/$1/lightning_logs/*/checkpoints/ 2>/dev/null | tr '\n' ' ')"
done
C=UD_CACHE=$R/depth_cache_bevdepth_min_vits
for n in ft_rep05 ft_ctrl; do
  ck=$(ls ft/outputs/$n/lightning_logs/*/checkpoints/epoch=1-*.ckpt 2>/dev/null | tail -1)
  [ -z "$ck" ] && { echo "no checkpoint for $n"; continue; }
  ./docker_run.sh ${n}_none none CKPT=$PWD/$ck
  ./docker_run.sh ${n}_rep replace UD_SIGMA=0.5 CKPT=$PWD/$ck $C
done
echo "[$(date +%H:%M)] ft study done"
