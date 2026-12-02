#!/usr/bin/env bash
# Host-side launcher: run_ud_cts.sh <args> inside robogeo-repro:1 (GPU, data and work dirs mounted).
exec docker run --rm --init --gpus all -u 1000:1000 --shm-size=16g \
  -v /data1:/data1 -v /home/user/robogeo_repro:/home/user/robogeo_repro \
  -v /home/user/robogeo_unidepth:/home/user/robogeo_unidepth -v /home/user/.cache/torch:/home/user/.cache/torch:ro \
  robogeo-repro:1 bash /home/user/robogeo_unidepth/det/${RUNNER:-run_ud_cts.sh} "$@"
