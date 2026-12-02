"""Would UniDepth confidence make the per-camera gate separate source from target vehicles?

Joins the recorded per-camera agreement (gate stats pass, val order) with the mean UniDepth log-confidence of
the same camera image, then, with thresholds fixed on SEDAN only (sedan switch rate = 5%), reports how many
suv / bus cameras would switch. Agreement alone at 5% sedan switching: suv 39%, bus 9%.
"""
import pickle
from pathlib import Path

import numpy as np

R = Path('/home/user/robogeo_unidepth')
CAMS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
SETS = {'sedan': ('agree_carla_infos_val_sedan.txt', 'sedan'), 'suv_CAL': ('agree_suv_CAL_infos_val.txt', 'suv'),
        'suv_IMG': ('agree_suv_IMG_infos_val.txt', 'suv'), 'bus_CAL': ('agree_bus_CAL_infos_val.txt', 'bus'),
        'bus_IMG': ('agree_bus_IMG_infos_val.txt', 'bus')}


def load_cache(root):
    entries = {}
    for npy in Path(root).glob('*__*.npy'):
        arr = np.load(npy, mmap_mode='r')
        for row, name in enumerate(npy.with_suffix('.txt').read_text().split()):
            entries[(npy.name.split('__')[0], name)] = (arr, row)
    return entries


def get(entries, f):
    p = Path(f)
    arr, row = entries[(p.parent.name, p.name)]
    return np.asarray(arr[row], dtype=np.float32)


conf, depth = load_cache(R / 'depth_cache_bevdepth_conf_vits'), load_cache(R / 'depth_cache_bevdepth_min_vits')
stats = {}
for k, (log, veh) in SETS.items():
    agree = np.loadtxt(R / 'det/out/gate' / log).ravel()[-22752:]
    infos = pickle.load(open(f'/data1/BEVFormer/BEVFormer/BEVDepth/data/carla_infos_val_{veh}.pkl', 'rb'))
    infos = infos['infos'] if isinstance(infos, dict) else infos
    c = []
    for info in infos:
        for cam in CAMS:
            f = info['cam_infos'][cam]['filename']
            d, lc = get(depth, f), get(conf, f)
            v = (d >= 2) & (d <= 57.5)
            c.append(lc[v].mean() if v.any() else np.nan)
    stats[k] = (agree, np.array(c))

a_s, c_s = stats['sedan']
print('mean log-confidence per set:', {k: round(float(np.nanmean(v[1])), 3) for k, v in stats.items()})
print('corr(agreement, log-confidence) on sedan: %.3f' % np.corrcoef(a_s[~np.isnan(c_s)], c_s[~np.isnan(c_s)])[0, 1])
for direction in ('low', 'high'):          # which side of log-confidence counts as "UniDepth is sure"
    for ta in (0.3, 0.5, 0.7):
        low_a = a_s < ta
        cs = c_s[low_a]
        if low_a.mean() < 0.05:
            continue
        # choose tc so that the sedan switch rate is 5%
        q = 0.05 / low_a.mean()
        tc = np.nanquantile(cs, q if direction == 'low' else 1 - q)
        rate = lambda a, c: np.mean((a < ta) & ((c < tc) if direction == 'low' else (c > tc)))
        print(f'sure = {direction:4s} logconf, agreement < {ta}: tc = {tc:.3f} | ' +
              ' '.join(f'{k} {100 * rate(*v):5.1f}%' for k, v in stats.items()))
