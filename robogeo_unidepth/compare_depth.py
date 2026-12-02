"""Same feature cells, three depths: the checkpoint's own mean, cached UniDepth, CARLA GT."""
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
LABELS = Path('/data1/RoboGeo/carla_geobev_labels/gaussianlss/sedan_eval')
EVERY = 40
BINS = [1, 10, 20, 30, 40, 61]


class Cache:
    def __init__(self, root):
        self.root, self.dirs = Path(root), {}

    def get(self, rel):
        p = Path(rel)
        if p.parent.name not in self.dirs:
            npy = self.root / f'{p.parent.name}__sedan_eval.npy'
            names = npy.with_suffix('.txt').read_text().split()
            self.dirs[p.parent.name] = (np.load(npy, mmap_mode='r'), {n: i for i, n in enumerate(names)})
        arr, idx = self.dirs[p.parent.name]
        return np.array(arr[idx[p.name]], dtype=np.float32)


def summarize(p, g):
    r = p / g
    return dict(n=int(len(p)), absrel=float(np.mean(np.abs(p - g) / g)), med_ratio=float(np.median(r)),
                delta1=float(np.mean(np.maximum(r, 1 / r) < 1.25)), med_p=float(np.median(p)),
                med_g=float(np.median(g)))


@hydra.main(version_base='1.3', config_path=CONFIG_PATH, config_name=CONFIG_NAME)
@torch.no_grad()
def main(cfg):
    torch.cuda.set_per_process_memory_fraction(0.2)
    setup_config(cfg)
    module, _, _ = setup_experiment(cfg)
    model = load_backbone(cfg.ckpt, backbone=module.backbone).eval().cuda()
    ud, gt = Cache(ROOT / 'depth_cache'), Cache(ROOT / 'depth_cache_gt')
    samples = [s for f in sorted(LABELS.glob('scene_*.json')) for s in json.loads(f.read_text())][::EVERY]

    rows = {k: [] for k in ('own', 'ud', 'gt', 'opacity', 'cam')}
    for s in samples:
        imgs = [to_tensor(Image.open(GEOBEV / r).resize((480, 270), Image.BILINEAR).crop((0, 46, 480, 270)))
                for r in s['images']]
        features = model.backbone(model.norm(torch.stack(imgs).cuda()))
        _, depth, opacity = model.neck(features)
        own = (depth.softmax(1) * model.bins[None, :, None, None]).sum(1).cpu().numpy()
        for c, rel in enumerate(s['images']):
            rows['own'].append(own[c].ravel())
            rows['ud'].append(ud.get(rel).ravel())
            rows['gt'].append(gt.get(rel).ravel())
            rows['opacity'].append(opacity[c, 0].cpu().numpy().ravel())
            rows['cam'].append(np.full(own[c].size, c))
    d = {k: np.concatenate(v) for k, v in rows.items()}

    valid = (d['gt'] >= 2) & (d['gt'] <= 58)
    opaque = d['opacity'] > model.gs_render.threshold
    strong = d['opacity'] > 0.5
    res = {'frames': len(samples), 'frac_opaque': float(opaque.mean()), 'frac_opacity>0.5': float(strong.mean())}
    for name, m in (('all_cells', valid), ('opaque', valid & opaque), ('opacity>0.5', valid & strong)):
        res[name] = dict(own_vs_gt=summarize(d['own'][m], d['gt'][m]), ud_vs_gt=summarize(d['ud'][m], d['gt'][m]),
                         own_vs_ud=summarize(d['own'][m], d['ud'][m]))
    m = valid & opaque
    res['opaque_by_gt_depth'] = {}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = m & (d['gt'] >= lo) & (d['gt'] < hi)
        if b.any():
            res['opaque_by_gt_depth'][f'{lo}-{hi}'] = dict(
                frac=float(b.sum() / m.sum()), own_med=float(np.median(d['own'][b])),
                ud_med=float(np.median(d['ud'][b])), gt_med=float(np.median(d['gt'][b])))
    res['ud_vs_gt_absrel_by_cam'] = [float(np.mean(np.abs(d['ud'][m & (d['cam'] == c)] - d['gt'][m & (d['cam'] == c)])
                                                   / d['gt'][m & (d['cam'] == c)])) for c in range(6)]
    print('COMPARE ' + json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
