#!/usr/bin/env bash
# Scene-level scale-bias gate (gate_bias): thresholds = sedan's [2.5%, 97.5%] of the causal running median of
# log(mode / UniDepth) per camera (from the gate-statistics pass of the same model; see sim_gate2.py).
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
C=UD_CACHE=$R/depth_cache_bevdepth_min_vits
export BS=8
rm -f out/gate/switch_bias_*.txt
./docker_run.sh gatebias_base gate_bias UD_SIGMA=0.5 $C \
  UD_BIAS_LO=-0.2557,-0.1850,-0.2386,-0.2667,-0.2304,-0.4055 UD_BIAS_HI=0.2269,0.1949,0.5166,0.2708,0.1725,0.5538 \
  UD_LOG=$PWD/out/gate/switch_bias_base_{set}.txt
./docker_run.sh gatebias_rep05 gate_bias UD_SIGMA=0.5 $C CKPT=$PWD/$(ls ft/outputs/ft_rep05/lightning_logs/*/checkpoints/epoch=1-*.ckpt) \
  UD_BIAS_LO=-0.2553,-0.1864,-0.2600,-0.2640,-0.2551,-0.4417 UD_BIAS_HI=0.2244,0.1958,0.5117,0.2773,0.1683,0.5548 \
  UD_LOG=$PWD/out/gate/switch_bias_rep05_{set}.txt
echo "[$(date +%H:%M)] gate_bias done"
