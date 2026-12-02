#!/usr/bin/env bash
# (A) Fine-tune with UniDepth replacement always on (p=1) for both key frames, then CTS eval (none / replace).
# (B) In parallel: per-camera gate statistics (agreement + signed median log(mode/D)) for the base model and
#     ft_rep05, no switching (UD_TAU=0), to design a better gate offline.
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
C=UD_CACHE=$R/depth_cache_bevdepth_min_vits
(
  n=ft_rep10k
  ls ft/outputs/$n/lightning_logs/*/checkpoints/epoch=1-*.ckpt > /dev/null 2>&1 || \
    BS=4 RUNNER=run_ft.sh ./docker_run.sh FT_NAME=$n FT_P_REPLACE=1.0 FT_ALL_KEYS=1 FT_EPOCHS=2 > out/ft/$n.log 2>&1
  echo "[$(date +%H:%M)] trained $n: $(ls ft/outputs/$n/lightning_logs/*/checkpoints/ 2>/dev/null | tr '\n' ' ')"
  ck=$(ls ft/outputs/$n/lightning_logs/*/checkpoints/epoch=1-*.ckpt 2>/dev/null | tail -1)
  if [ -n "$ck" ]; then
    BS=16 ./docker_run.sh ${n}_rep replace UD_SIGMA=0.5 CKPT=$PWD/$ck $C
    BS=16 ./docker_run.sh ${n}_none none CKPT=$PWD/$ck
  fi
  echo "[$(date +%H:%M)] lane A done"
) &
(
  for spec in "base $R/../robogeo_unidepth/det/NONE" "rep05 $PWD/$(ls ft/outputs/ft_rep05/lightning_logs/*/checkpoints/epoch=1-*.ckpt)"; do
    set -- $spec
    ck=""; [ "$1" = rep05 ] && ck="CKPT=$2"
    rm -f out/gate/medlog_$1_*.txt out/gate/agree2_$1_*.txt
    BS=8 ./docker_run.sh gatestat2_$1 gate UD_TAU=0 UD_SIGMA=0.5 $C $ck \
      UD_LOG=$PWD/out/gate/agree2_$1_{set}.txt UD_STATS=$PWD/out/gate/medlog_$1_{set}.txt
  done
  echo "[$(date +%H:%M)] lane B done"
) &
wait
echo "[$(date +%H:%M)] ft2 study done"
