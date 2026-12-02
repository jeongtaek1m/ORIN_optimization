"""BEVDepth's own depth vs CARLA GT (and vehicle cells) on its 16x44 frustum cells.

Runs inside the robogeo-repro:1 container (env bevdepth-b200), from the BEVDepth root:
  python compare_depth_bevdepth.py <val vehicle: sedan|suv|bus> <ckpt> <every> [out.json]
The val set is the vehicle's own val pkl (target image + target extrinsic = CTS "CAL").
"""
import copy
import json
import sys

import numpy as np
import torch
from PIL import Image

from bevdepth.exps.nuscenes.base_exp import backbone_conf
from bevdepth.exps.nuscenes.carla.carla_base import CarlaBEVDepthBase

VEH, CKPT, EVERY = sys.argv[1], sys.argv[2], int(sys.argv[3])
OUT = sys.argv[4] if len(sys.argv) > 4 else None
D_MIN, D_MAX, D_STEP = 2.0, 58.0, 0.5
FH, FW, FINAL_H, FINAL_W = 16, 44, 256, 704
RESIZE, CROP_TOP = 0.44, 140                     # eval ida: 1600x900 -> 704x396, crop rows 140..396
WINDOW = 37                                      # one stride (16 px / 0.44) in the original image
VEHICLE_TAGS = [14, 15, 16, 17, 18, 19]          # CARLA 0.9.15: car, truck, bus, train, motorcycle, bicycle
BINS = [2, 10, 20, 30, 45, 58]


def cell_index():
    """Rays of create_frustum: x = linspace(0, 703, 44), y = linspace(0, 255, 16) in the final image."""
    xs = np.round(np.linspace(0, FINAL_W - 1, FW) / RESIZE).astype(int).clip(0, 1599)
    ys = np.round((np.linspace(0, FINAL_H - 1, FH) + CROP_TOP) / RESIZE).astype(int).clip(0, 899)
    y, x = np.meshgrid(ys, xs, indexing='ij')
    r = np.arange(-(WINDOW // 2), WINDOW // 2 + 1)
    dy, dx = np.meshgrid(r, r, indexing='ij')
    wy = (y.ravel()[:, None] + dy.ravel()[None]).clip(0, 899)
    wx = (x.ravel()[:, None] + dx.ravel()[None]).clip(0, 1599)
    return wy * 1600 + wx


INDEX = cell_index()


def gt_cells(rgb_path):
    a = np.asarray(Image.open(rgb_path.replace('RGB', 'DPT').replace('.jpg', '.png')), dtype=np.float64)
    depth = (a[..., 0] + a[..., 1] * 256 + a[..., 2] * 65536) / (256 ** 3 - 1) * 1000
    tag = np.asarray(Image.open(rgb_path.replace('RGB', 'IST').replace('.jpg', '.png')))[..., 0]
    return (np.median(depth.ravel()[INDEX], axis=1).reshape(FH, FW),
            np.isin(tag.ravel()[INDEX], VEHICLE_TAGS).mean(1).reshape(FH, FW))


def summarize(p, g):
    r = p / g
    return dict(n=int(len(p)), absrel=round(float(np.mean(np.abs(p - g) / g)), 4),
                med_ratio=round(float(np.median(r)), 3), delta1=round(float(np.mean(np.maximum(r, 1 / r) < 1.25)), 3))


class Exp(CarlaBEVDepthBase):
    VEHICLE = VEH


@torch.no_grad()
def main():
    conf = copy.deepcopy(backbone_conf)
    conf['img_backbone_conf']['init_cfg'] = None   # weights come from the checkpoint (no download)
    exp = Exp(batch_size_per_device=4, backbone_conf=conf)
    sd = torch.load(CKPT, map_location='cpu')['state_dict']
    missing, unexpected = exp.load_state_dict(sd, strict=False)
    print('missing', len(missing), missing[:5], 'unexpected', len(unexpected), unexpected[:5], flush=True)
    model = exp.model.cuda().eval()
    loader = exp.val_dataloader()
    ds, collate = loader.dataset, loader.collate_fn
    cams = exp.ida_aug_conf['cams']
    idx = list(range(0, len(ds), EVERY))
    bins = torch.arange(D_MIN, D_MAX, D_STEP).cuda()
    rows = {k: [] for k in ('own', 'mode', 'pmax', 'std', 'gt', 'veh')}
    for s in range(0, len(idx), 4):
        chunk = idx[s:s + 4]
        sweep_imgs, mats = collate([ds[i] for i in chunk])[:2]
        mats = {k: v.cuda() for k, v in mats.items()}
        _, p = model.backbone(sweep_imgs.cuda(), mats, is_return_depth=True)    # (B*6, 112, 16, 44)
        assert p.shape[1:] == (len(bins), FH, FW), p.shape
        mean = (p * bins[None, :, None, None]).sum(1)
        rows['own'].append(mean.cpu().numpy())
        rows['mode'].append(bins[p.argmax(1)].cpu().numpy())
        rows['pmax'].append(p.max(1).values.cpu().numpy())
        rows['std'].append((p * (bins[None, :, None, None] - mean[:, None]) ** 2).sum(1).sqrt().cpu().numpy())
        for i in chunk:
            for cam in cams:
                g, v = gt_cells(f"{ds.data_root}/{ds.infos[i]['cam_infos'][cam]['filename']}")
                rows['gt'].append(g[None])
                rows['veh'].append(v[None])
    d = {k: np.concatenate(v).ravel() for k, v in rows.items()}

    inside = (d['gt'] >= D_MIN) & (d['gt'] < D_MAX)
    res = dict(val=VEH, ckpt=CKPT, frames=len(idx))
    for name, m in (('all_cells', inside), ('vehicle_cells', inside & (d['veh'] >= 0.5) & (d['gt'] >= 4))):
        r = dict(frac=round(float(m.mean()), 3), own_vs_gt=summarize(d['own'][m], d['gt'][m]),
                 mode_vs_gt=summarize(d['mode'][m], d['gt'][m]),
                 own_pmax_median=round(float(np.median(d['pmax'][m])), 3),
                 own_std_median_m=round(float(np.median(d['std'][m])), 2), by_gt_depth={})
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            b = m & (d['gt'] >= lo) & (d['gt'] < hi)
            if b.sum() < 20:
                continue
            r['by_gt_depth'][f'{lo}-{hi}m'] = dict(
                frac=round(float(b.sum() / m.sum()), 3), gt_med=round(float(np.median(d['gt'][b])), 1),
                own_med=round(float(np.median(d['own'][b])), 1),
                own_absrel=round(float(np.mean(np.abs(d['own'][b] - d['gt'][b]) / d['gt'][b])), 3))
        res[name] = r
    print('COMPARE ' + json.dumps(res), flush=True)
    if OUT:
        open(OUT, 'w').write(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
