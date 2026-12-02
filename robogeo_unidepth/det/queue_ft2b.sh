#!/usr/bin/env bash
# Resume lane A of queue_ft2.sh after a hung eval: CTS eval of ft_rep10k (replace, then none). Finished splits are skipped.
cd /home/user/robogeo_unidepth/det
R=/home/user/robogeo_unidepth
ck=$PWD/$(ls ft/outputs/ft_rep10k/lightning_logs/*/checkpoints/epoch=1-*.ckpt | tail -1)
BS=16 ./docker_run.sh ft_rep10k_rep replace UD_SIGMA=0.5 CKPT=$ck UD_CACHE=$R/depth_cache_bevdepth_min_vits
BS=16 ./docker_run.sh ft_rep10k_none none CKPT=$ck
echo "[$(date +%H:%M)] ft2b done"
