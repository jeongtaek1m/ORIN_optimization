#!/usr/bin/env bash
# UniDepth with ground-plane scale alignment (align_cache_ground.py), replacement at inference:
# base sedan model, then the replacement-trained model (ft_rep10k, trained on unaligned UniDepth depth).
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
C=UD_CACHE=$R/depth_cache_bevdepth_min_vits_gp
export BS=8
./docker_run.sh rgp_s05 replace UD_SIGMA=0.5 $C
./docker_run.sh ft_rep10k_rgp replace UD_SIGMA=0.5 $C CKPT=$PWD/$(ls ft/outputs/ft_rep10k/lightning_logs/*/checkpoints/epoch=1-*.ckpt | tail -1)
echo "[$(date +%H:%M)] m2 done"
