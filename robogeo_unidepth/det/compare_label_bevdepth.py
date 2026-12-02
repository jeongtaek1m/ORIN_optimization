"""BEVDepth's own depth vs UniDepth (patch-min cache) against BEVDepth's own depth label.

Label = min GT depth in each 16x16 patch of the eval input (get_downsampled_gt_depth), from the CARLA DPT
image nearest-resized to 704x396 and cropped to rows 140..396. Runs in robogeo-repro:1 (bevdepth-b200):
  python compare_label_bevdepth.py <sedan|suv|bus> <ckpt> <every> <unidepth cache dir> [out.json]
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from bevdepth.exps.nuscenes.base_exp import backbone_conf
from bevdepth.exps.nuscenes.carla.carla_base import CarlaBEVDepthBase

sys.path.insert(0, '/home/user/robogeo_unidepth/det')
from ud_bevdepth import CellCache  # noqa: E402

VEH, CKPT, EVERY, UD = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
OUT = sys.argv[5] if len(sys.argv) > 5 else None
VEHICLE_TAGS = [14, 15, 16, 17, 18, 19]


def patches(a, mode='nearest'):
    t = F.interpolate(torch.as_tensor(a, dtype=torch.float32)[None, None], size=(396, 704), mode=mode)[0, 0, 140:396]
    return t.reshape(16, 16, 44, 16).permute(0, 2, 1, 3).reshape(16, 44, 256)


def label_and_veh(rgb_path):
    a = np.asarray(Image.open(rgb_path.replace('RGB', 'DPT').replace('.jpg', '.png')), dtype=np.float64)
    gt = patches((a[..., 0] + a[..., 1] * 256 + a[..., 2] * 65536) / (256 ** 3 - 1) * 1000)
    tag = np.asarray(Image.open(rgb_path.replace('RGB', 'IST').replace('.jpg', '.png')))[..., 0]
    veh = patches(np.isin(tag, VEHICLE_TAGS).astype(np.float32)).mean(-1)
    return torch.where(gt > 0, gt, torch.full_like(gt, 1e5)).min(-1).values.numpy(), veh.numpy()


def stats(p, g):
    r = p / g
    return dict(absrel=round(float(np.mean(np.abs(p - g) / g)), 3), delta1=round(float(np.mean(np.maximum(r, 1 / r) < 1.25)), 3),
                within_1m=round(float(np.mean(np.abs(p - g) < 1.0)), 3), med_ratio=round(float(np.median(r)), 3))


class Exp(CarlaBEVDepthBase):
    VEHICLE = VEH


@torch.no_grad()
def main():
    conf = copy.deepcopy(backbone_conf)
    conf['img_backbone_conf']['init_cfg'] = None
    exp = Exp(batch_size_per_device=4, backbone_conf=conf)
    exp.load_state_dict(torch.load(CKPT, map_location='cpu')['state_dict'], strict=False)
    model = exp.model.cuda().eval()
    ds = exp.val_dataloader().dataset
    collate = exp.val_dataloader().collate_fn
    cams, ud = exp.ida_aug_conf['cams'], CellCache(UD)
    bins = torch.arange(2.0, 58.0, 0.5).cuda()
    idx = list(range(0, len(ds), EVERY))
    rows = {k: [] for k in ('mean', 'mode', 'ud', 'gt', 'veh')}
    for s in range(0, len(idx), 4):
        chunk = idx[s:s + 4]
        imgs, mats = collate([ds[i] for i in chunk])[:2]
        _, p = model.backbone(imgs.cuda(), {k: v.cuda() for k, v in mats.items()}, is_return_depth=True)
        rows['mean'].append((p * bins[None, :, None, None]).sum(1).cpu().numpy())
        rows['mode'].append(bins[p.argmax(1)].cpu().numpy())
        for i in chunk:
            for c in cams:
                f = ds.infos[i]['cam_infos'][c]['filename']
                g, v = label_and_veh(f"{ds.data_root}/{f}")
                rows['gt'].append(g[None]); rows['veh'].append(v[None]); rows['ud'].append(ud.get(f)[None])
    d = {k: np.concatenate(v).ravel() for k, v in rows.items()}
    valid = (d['gt'] >= 2) & (d['gt'] < 58)
    res = dict(val=VEH, frames=len(idx))
    for name, m in (('all_cells', valid), ('vehicle_cells', valid & (d['veh'] >= 0.3) & (d['gt'] >= 3))):
        res[name] = dict(n=int(m.sum()), bevdepth_mode=stats(d['mode'][m], d['gt'][m]),
                         bevdepth_mean=stats(d['mean'][m], d['gt'][m]), unidepth=stats(d['ud'][m], d['gt'][m]))
    print('COMPARE ' + json.dumps(res), flush=True)
    if OUT:
        Path(OUT).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
