#!/usr/bin/env bash
source /home/user/robogeo_unidepth/eval_lib.sh
P=unidepth-glss-carla; A=0.08
for t in suv bus; do
  ud_normal $P oracle_$t $A $t $t
  ud_cts $P $A $t
done
python3 $ROOT/aggregate.py > $ROOT/work/table_cts.txt 2>&1
while pgrep -f 'build_cache.py --tags suv_eval bus_eval vp' > /dev/null; do sleep 60; done
[ "$(ls $ROOT/depth_cache/*__vp.npy | wc -l)" -eq 180 ] || { echo 'vp cache incomplete'; exit 1; }
ud_vp $P $A
python3 $ROOT/aggregate.py > $ROOT/work/table_final.txt 2>&1
