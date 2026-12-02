#!/usr/bin/env bash
# After the stats pass: thresholds from the SEDAN (training vehicle) agreement distribution only
# (5th and 1st percentile of sedan cameras), then gated evaluation with replace(sigma=0.5) for switched cameras.
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
until grep -q 'gate stats done' out/queue_gate1.out 2>/dev/null; do sleep 30; done
read P05 P01 <<< $(python3 -c "
import numpy as np
a = np.loadtxt('out/gate/agree_carla_infos_val_sedan.txt').ravel()
print(f'{np.percentile(a, 5):.4f} {np.percentile(a, 1):.4f}')")
echo "sedan agreement p05=$P05 p01=$P01"
export BS=8
C=UD_CACHE=$R/depth_cache_bevdepth_min_vits
./docker_run.sh gate_p05 gate UD_TAU=$P05 UD_SIGMA=0.5 $C
./docker_run.sh gate_p01 gate UD_TAU=$P01 UD_SIGMA=0.5 $C
echo "[$(date +%H:%M)] gate evals done"
