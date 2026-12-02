"""Is LSS's own depth metric? Same 14x30 frustum cells, three depths: the checkpoint's own
expected depth, cached UniDepth (ViT-L, LSS grid) and CARLA GT (median in the same window).

Runs on the val set of the given config through the normal data pipeline (every EVERY-th sample).
  python compare_depth_lss.py +experiment=lss data=carla ... +ckpt=<lss ckpt> \
      model._target_=udglss.lss.LSSDepthPrior +model.lam=0 +model.sigma=5
"""
import json
import os
from pathlib import Path

import hydra
import numpy as np
import torch
from PIL import Image

import bevunify.carla_data as carla_data
from bevunify.common import load_backbone, setup_config, setup_experiment
from bevunify.eval import CONFIG_NAME, CONFIG_PATH
from udglss.depth_cache import install, resolved_path

EVERY = int(os.environ.get('EVERY', 40))
BINS = [4, 10, 20, 30, 45]
IMG_H, IMG_W, TOP_CROP, SCALE, FEAT_H, FEAT_W, WINDOW = 224, 480, 46, 0.3, 14, 30, 53


def cell_index():
    """Same cells as build_cache.py --grid lss: rays at linspace(0,479,30) x linspace(0,223,14)."""
    xs = np.round(np.linspace(0, IMG_W - 1, FEAT_W) / SCALE).astype(int).clip(0, 1599)
    ys = np.round((np.linspace(0, IMG_H - 1, FEAT_H) + TOP_CROP) / SCALE).astype(int).clip(0, 899)
    y, x = np.meshgrid(ys, xs, indexing='ij')
    r = np.arange(-(WINDOW // 2), WINDOW // 2 + 1)
    dy, dx = np.meshgrid(r, r, indexing='ij')
    wy = (y.ravel()[:, None] + dy.ravel()[None]).clip(0, 899)
    wx = (x.ravel()[:, None] + dx.ravel()[None]).clip(0, 1599)
    return wy * 1600 + wx


INDEX = cell_index()


VEHICLE_TAGS = [14, 15, 16, 17, 18, 19]  # CARLA 0.9.15 semantic tags: car, truck, bus, train, motorcycle, bicycle


def gt_cells(image_path):
    """(2, 14, 30): GT median depth in each cell's window, and the vehicle-pixel fraction of that window."""
    a = np.asarray(Image.open(str(image_path).replace('RGB', 'DPT').replace('.jpg', '.png')), dtype=np.float64)
    depth = (a[..., 0] + a[..., 1] * 256 + a[..., 2] * 65536) / (256 ** 3 - 1) * 1000
    tag = np.asarray(Image.open(str(image_path).replace('RGB', 'IST').replace('.jpg', '.png')))[..., 0]
    veh = np.isin(tag.ravel()[INDEX], VEHICLE_TAGS).mean(1)
    cells = np.stack([np.median(depth.ravel()[INDEX], axis=1), veh]).reshape(2, FEAT_H, FEAT_W)
    return torch.from_numpy(cells.astype(np.float32))


def add_gt():
    get_cameras = carla_data.LoadDataTransform.get_cameras  # already wrapped by install() for depth_mu

    def wrapped(self, sample, h, w, top_crop):
        result = get_cameras(self, sample, h, w, top_crop)
        result['depth_gt'] = torch.stack([gt_cells(resolved_path(self, p, cam))
                                          for p, cam in zip(sample.images, sample.cam_channels)])
        return result

    carla_data.LoadDataTransform.get_cameras = wrapped


def summarize(p, g):
    r = p / g
    return dict(n=int(len(p)), absrel=round(float(np.mean(np.abs(p - g) / g)), 4),
                med_ratio=round(float(np.median(r)), 3), delta1=round(float(np.mean(np.maximum(r, 1 / r) < 1.25)), 3))


@hydra.main(version_base='1.3', config_path=CONFIG_PATH, config_name=CONFIG_NAME)
@torch.no_grad()
def main(cfg):
    torch.cuda.set_per_process_memory_fraction(0.5)
    setup_config(cfg)
    module, data_module, _ = setup_experiment(cfg)
    model = load_backbone(cfg.ckpt, backbone=module.backbone).eval().cuda()
    assert model.lam == 0, 'measure the network alone (lam=0)'
    cam = model.net.camencode
    depth_dist, store = cam.get_depth_dist, {}

    def capture(x, eps=1e-20):
        store['p'] = depth_dist(x, eps)
        return store['p']

    cam.get_depth_dist = capture
    bins = model.bins.cuda()

    data_module.setup('validate')
    loader = data_module.val_dataloader()
    ds, collate = loader.dataset, loader.collate_fn
    idx = list(range(0, len(ds), EVERY))
    rows = {k: [] for k in ('own', 'mode', 'pmax', 'std', 'ud', 'gt', 'veh')}
    for s in range(0, len(idx), 8):
        batch = collate([ds[i] for i in idx[s:s + 8]])
        model({k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()})
        p = store['p']                                            # (B*6, 41, 14, 30)
        assert p.shape[1:] == (len(bins), FEAT_H, FEAT_W), p.shape
        mean = (p * bins[None, :, None, None]).sum(1)
        rows['own'].append(mean.cpu())
        rows['mode'].append(bins[p.argmax(1)].cpu())
        rows['pmax'].append(p.max(1).values.cpu())
        rows['std'].append(((p * (bins[None, :, None, None] - mean[:, None]) ** 2).sum(1)).sqrt().cpu())
        rows['ud'].append(batch['depth_mu'].flatten(0, 1))
        rows['gt'].append(batch['depth_gt'][:, :, 0].flatten(0, 1))
        rows['veh'].append(batch['depth_gt'][:, :, 1].flatten(0, 1))
    d = {k: torch.cat(v).numpy().ravel() for k, v in rows.items()}

    inside = (d['gt'] >= 4) & (d['gt'] <= 44)                     # inside LSS's dbound
    res = dict(val=cfg.data.get('val_version') or cfg.data.version, ckpt=str(cfg.ckpt), frames=len(idx))
    for name, m in (('all_cells', inside), ('vehicle_cells', inside & (d['veh'] >= 0.5))):
        r = dict(frac=round(float(m.mean()), 3),
                 own_vs_gt=summarize(d['own'][m], d['gt'][m]), mode_vs_gt=summarize(d['mode'][m], d['gt'][m]),
                 ud_vs_gt=summarize(d['ud'][m], d['gt'][m]),
                 own_pmax_median=round(float(np.median(d['pmax'][m])), 3),
                 own_std_median_m=round(float(np.median(d['std'][m])), 2), by_gt_depth={})
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            b = m & (d['gt'] >= lo) & (d['gt'] < hi)
            if b.sum() < 20:
                continue
            r['by_gt_depth'][f'{lo}-{hi}m'] = dict(
                frac=round(float(b.sum() / m.sum()), 3), gt_med=round(float(np.median(d['gt'][b])), 1),
                own_med=round(float(np.median(d['own'][b])), 1), ud_med=round(float(np.median(d['ud'][b])), 1),
                own_absrel=round(float(np.mean(np.abs(d['own'][b] - d['gt'][b]) / d['gt'][b])), 3),
                ud_absrel=round(float(np.mean(np.abs(d['ud'][b] - d['gt'][b]) / d['gt'][b])), 3))
        res[name] = r
    print('COMPARE ' + json.dumps(res), flush=True)


if __name__ == '__main__':
    install()
    add_gt()
    main()
