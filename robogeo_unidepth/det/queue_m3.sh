#!/usr/bin/env bash
# Combinations of the training-free pieces (reported setting only):
#   remap = ground-plane remap of the own depth, mlpsrc = source-rig extrinsics for the camera-aware MLP,
#   gp = UniDepth cells with ground-plane scale alignment. Two lanes; each run has its own evaluator output dir.
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
GP=UD_CACHE=$R/depth_cache_bevdepth_min_vits_gp
K10=CKPT=$PWD/$(ls ft/outputs/ft_rep10k/lightning_logs/*/checkpoints/epoch=1-*.ckpt | tail -1)
K05=CKPT=$PWD/$(ls ft/outputs/ft_rep05/lightning_logs/*/checkpoints/epoch=1-*.ckpt | tail -1)
(
  ./docker_run.sh rgp_mlpsrc replace UD_SIGMA=0.5 $GP UD_MLP_SRC=1
  ./docker_run.sh remap_mlpsrc_mixgp_a05 mix UD_ALPHA=0.5 UD_SIGMA=0.5 $GP UD_REMAP=1 UD_MLP_SRC=1
  ./docker_run.sh remap_mlpsrc_priorgp_s1 prior UD_LAM=1 UD_SIGMA=1 $GP UD_REMAP=1 UD_MLP_SRC=1
  ./docker_run.sh remap_mlpsrc_priorgp_s2 prior UD_LAM=1 UD_SIGMA=2 $GP UD_REMAP=1 UD_MLP_SRC=1
  echo "[$(date +%H:%M)] lane 1 done"
) &
(
  ./docker_run.sh ft_rep10k_rgp_mlpsrc replace UD_SIGMA=0.5 $GP UD_MLP_SRC=1 $K10
  ./docker_run.sh ft_rep05_remap_mlpsrc none UD_REMAP=1 UD_MLP_SRC=1 $K05
  ./docker_run.sh ft_rep05_remap_mlpsrc_mixgp_a05 mix UD_ALPHA=0.5 UD_SIGMA=0.5 $GP UD_REMAP=1 UD_MLP_SRC=1 $K05
  echo "[$(date +%H:%M)] lane 2 done"
) &
wait
echo "[$(date +%H:%M)] m3 done"
