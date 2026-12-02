"""Ground-truth cell depth (BEVDepth's own label: min GT depth per 16x16 patch of the 256x704 eval input) for the
CARLA val sets, in the cell-cache layout of build_cache.py (<RGB dir>__gt.npy + .txt), so ud_bevdepth.py can
inject perfect depth (UD_MODE=replace UD_CACHE=<out>) as an upper bound for any depth source.
  python3 build_gt_cache.py /home/user/robogeo_unidepth/depth_cache_bevdepth_gt
"""
import pickle
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

GEOBEV = Path('/data1/RoboGeo/carla_geobev')
INFOS = '/data1/BEVFormer/BEVFormer/BEVDepth/data/carla_infos_val_{}.pkl'
ROWS = (np.arange(396) * 900 / 396).astype(int)[140:]     # nearest resize to 396x704, crop rows 140..396
COLS = (np.arange(704) * 1600 / 704).astype(int)


def cells(rgb_rel):
    a = np.asarray(Image.open(GEOBEV / rgb_rel.replace('RGB', 'DPT').replace('.jpg', '.png')), dtype=np.float64)
    d = ((a[..., 0] + a[..., 1] * 256 + a[..., 2] * 65536) / (256 ** 3 - 1) * 1000)[ROWS][:, COLS]
    d = np.where(d > 0, d, 1e5).reshape(16, 16, 44, 16).min(axis=(1, 3))
    return np.minimum(d, 1000).astype(np.float16)


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    files = defaultdict(set)
    for veh in ('sedan', 'suv', 'bus'):
        infos = pickle.load(open(INFOS.format(veh), 'rb'))
        for info in (infos['infos'] if isinstance(infos, dict) else infos):
            for c in info['cam_infos'].values():
                files[Path(c['filename']).parent.name].add(c['filename'])
    with Pool(24) as pool:
        for d, rels in sorted(files.items()):
            rels = sorted(rels)
            np.save(out / f'{d}__gt.npy', np.stack(pool.map(cells, rels, chunksize=64)))
            (out / f'{d}__gt.txt').write_text('\n'.join(Path(r).name for r in rels) + '\n')
            print('[gt]', d, len(rels), flush=True)
    print('[gt] done', flush=True)


if __name__ == '__main__':
    main()
