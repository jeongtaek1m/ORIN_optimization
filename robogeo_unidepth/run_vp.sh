#!/usr/bin/env bash
# Full VP grid for UniDepth-GaussianLSS. ER cells only need the sedan cache, so this starts
# while the VP image cache is still being built; a missing-cache failure is retried
# (the eval resumes from its partial JSON).
source /home/user/robogeo_unidepth/eval_lib.sh
P=unidepth-glss-carla; A=0.08
for i in $(seq 1 30); do
  ud_vp $P $A && break
  echo "[$(date +%H:%M)] vp eval attempt $i failed: $(grep -m1 -oE "KeyError: '[^']*'|[A-Za-z]*Error: .{0,80}" logs_txt/${P}_sedan.log)"
  sleep 600
done
python3 $ROOT/aggregate.py > $ROOT/work/table_final.txt 2>&1
echo "[$(date +%H:%M)] done"
