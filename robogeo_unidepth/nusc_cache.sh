#!/usr/bin/env bash
# nuScenes UniDepth cell caches on the LSS grid: ViT-S first (deployment size), then ViT-L.
cd /home/user/robogeo_unidepth
PY311=/home/user/hugsim/HUGSIM/.pixi/envs/default/bin/python
while pgrep -f '^/home/user/miniconda3/envs/GaussianLSS/bin/python scripts/generate_data.py' > /dev/null; do sleep 30; done
n=$(comm -12 <(ls /home/user/anchorlift_work/nuscenes_labels | grep json | sed 's/.json//' | sort) \
              <(sort /home/user/AnchorLift/GaussianLSS/data/splits/nuscenes/train.txt) | wc -l)
echo "train label scenes: $n"
export PYTHONDONTWRITEBYTECODE=1
$PY311 -W ignore build_cache.py --grid lss --model vits14 --out $PWD/depth_cache_lss_nusc_vits --tags nusc_val nusc_train > build_cache_lss_nusc_vits.log 2>&1
$PY311 -W ignore build_cache.py --grid lss --model vitl14 --out $PWD/depth_cache_lss_nusc_vitl --tags nusc_val nusc_train > build_cache_lss_nusc_vitl.log 2>&1
echo "[$(date +%H:%M)] nuscenes caches done"
