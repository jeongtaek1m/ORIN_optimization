"""Fit the map f from UniDepth metric depth to the checkpoint's own depth, per camera.

Uses the sedan training frames cached under the 'sedan_sub' tag (every 10th frame) and no
labels. For every rendered cell (opacity above the render threshold) it pairs the UniDepth
cell depth D with the checkpoint's mean depth mu; f_cam(D) is the opacity-weighted median of
mu in 0.5 m bins of D, made monotone and interpolated over empty bins.
"""
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from bevunify.common import load_backbone, setup_config, setup_experiment
from bevunify.eval import CONFIG_NAME, CONFIG_PATH

ROOT = Path('/home/user/robogeo_unidepth')
GEOBEV = Path('/data1/RoboGeo/carla_geobev')
LABELS = Path('/data1/RoboGeo/carla_geobev_labels/gaussianlss/sedan')
GRID = np.arange(1.0, 61.01, 0.5)


class Cache:
    def __init__(self, root, tag):
        self.root, self.tag, self.dirs = Path(root), tag, {}

    def get(self, rel):
        p = Path(rel)
        if p.parent.name not in self.dirs:
            npy = self.root / f'{p.parent.name}__{self.tag}.npy'
            names = npy.with_suffix('.txt').read_text().split()
            self.dirs[p.parent.name] = (np.load(npy, mmap_mode='r'), {n: i for i, n in enumerate(names)})
        arr, idx = self.dirs[p.parent.name]
        return np.array(arr[idx[p.name]], dtype=np.float32)


def weighted_median(x, w):
    order = np.argsort(x)
    cum = np.cumsum(w[order])
    return float(x[order][np.searchsorted(cum, 0.5 * cum[-1])])


def fit(d, mu, w):
    edges = np.append(GRID - 0.25, GRID[-1] + 0.25)
    idx = np.digitize(d, edges) - 1
    f = np.full(len(GRID), np.nan)
    for i in range(len(GRID)):
        m = idx == i
        if m.sum() >= 50:
            f[i] = weighted_median(mu[m], w[m])
    ok = ~np.isnan(f)
    f = np.interp(GRID, GRID[ok], f[ok])          # flat beyond the observed range
    return np.maximum.accumulate(f)                # monotone in D


@hydra.main(version_base='1.3', config_path=CONFIG_PATH, config_name=CONFIG_NAME)
@torch.no_grad()
def main(cfg):
    setup_config(cfg)
    module, _, _ = setup_experiment(cfg)
    model = load_backbone(cfg.ckpt, backbone=module.backbone).eval().cuda()
    ud = Cache(ROOT / 'depth_cache', 'sedan_sub')
    samples = [s for f in sorted(LABELS.glob('scene_*.json')) for s in json.loads(f.read_text())][::10]

    rows = {k: [] for k in ('d', 'mu', 'w', 'cam')}
    for s in samples:
        imgs = [to_tensor(Image.open(GEOBEV / r).resize((480, 270), Image.BILINEAR).crop((0, 46, 480, 270)))
                for r in s['images']]
        features = model.backbone(model.norm(torch.stack(imgs).cuda()))
        _, depth, opacity = model.neck(features)
        mu = (depth.softmax(1) * model.bins[None, :, None, None]).sum(1).cpu().numpy()
        op = opacity[:, 0].cpu().numpy()
        for c, rel in enumerate(s['images']):
            keep = op[c] > model.gs_render.threshold
            rows['d'].append(np.clip(ud.get(rel), 1, 61)[keep])
            rows['mu'].append(mu[c][keep])
            rows['w'].append(op[c][keep])
            rows['cam'].append(np.full(keep.sum(), s['cam_ids'][c] if 'cam_ids' in s else c))
    d, mu, w, cam = (np.concatenate(rows[k]) for k in ('d', 'mu', 'w', 'cam'))

    table = np.stack([fit(d[cam == c], mu[cam == c], w[cam == c]) for c in range(6)])
    glob = fit(d, mu, w)
    out = Path(cfg.get('out', str(ROOT / 'depth_map_sedan.npz')))
    np.savez(out, grid=GRID, per_camera=table, global_map=glob)
    probe = [5, 10, 20, 30, 40, 50]
    print('FIT', json.dumps(dict(frames=len(samples), cells=int(len(d)),
                                 global_map={p: round(float(np.interp(p, GRID, glob)), 2) for p in probe},
                                 per_camera={c: [round(float(np.interp(p, GRID, table[c])), 1) for p in probe]
                                             for c in range(6)})), flush=True)
    print('saved', out)


if __name__ == '__main__':
    main()
