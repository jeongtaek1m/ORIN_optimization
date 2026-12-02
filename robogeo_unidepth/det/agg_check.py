"""Which per-cell aggregation of dense UniDepth best matches BEVDepth's depth label?

BEVDepth's label for a 16x16 input patch is the MIN depth in that patch (get_downsampled_gt_depth).
Dense UniDepth (ViT-S) and CARLA GT are both nearest-resized to the eval input (704x396, rows 140..396)
and compared per patch: GT label = patch min; candidates = UniDepth patch min / quantiles / median and
the centred-window median the current cache uses. Run in the UniDepth (HUGSIM py3.11) env.
"""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, '/home/user/robogeo_unidepth')
import build_cache as bc  # noqa: E402

EVERY = 300
VEHICLE_TAGS = [14, 15, 16, 17, 18, 19]
QS = {'min': 0.0, 'q05': 0.05, 'q10': 0.10, 'q25': 0.25, 'median': 0.5}


def to_input(a, mode='nearest'):
    """(900,1600) -> (16,44,256) patches of the 256x704 eval crop."""
    t = torch.as_tensor(a, dtype=torch.float32)[None, None]
    t = F.interpolate(t, size=(396, 704), mode=mode)[0, 0, 140:396]
    return t.reshape(16, 16, 44, 16).permute(0, 2, 1, 3).reshape(16, 44, 256)


def read_gt(p):
    a = np.asarray(Image.open(str(p).replace('RGB', 'DPT').replace('.jpg', '.png')), dtype=np.float64)
    return (a[..., 0] + a[..., 1] * 256 + a[..., 2] * 65536) / (256 ** 3 - 1) * 1000


def main():
    bc.set_grid('bevdepth')
    centred = bc.cell_index('cuda')
    model = bc.load_model(0, 'vits14')
    rows = {k: [] for k in list(QS) + ['centred', 'gt', 'veh', 'plat']}
    for plat in ('sedan', 'suv', 'bus'):
        items = [it for d in bc.manifest(f'{plat}_eval').values() for it in d.values()][::EVERY]
        for path, K in items:
            rgb = torch.from_numpy(bc.read_rgb(path)).permute(2, 0, 1)[None].cuda()
            with torch.inference_mode():
                dense = model.infer(rgb, torch.tensor(K, dtype=torch.float32)[None].cuda())['depth'].float()[0, 0]
            rows['centred'].append(dense.flatten()[centred].median(-1).values.reshape(16, 44).cpu())
            ud = to_input(dense.cpu())
            for k, q in QS.items():
                rows[k].append(ud.quantile(q, dim=-1) if q > 0 else ud.min(-1).values)
            gt = to_input(read_gt(path))
            rows['gt'].append(torch.where(gt > 0, gt, torch.full_like(gt, 1e5)).min(-1).values)
            tag = np.asarray(Image.open(str(path).replace('RGB', 'IST').replace('.jpg', '.png')))[..., 0]
            rows['veh'].append(to_input(np.isin(tag, VEHICLE_TAGS).astype(np.float32)).mean(-1))
            rows['plat'].append(torch.full((16, 44), ('sedan', 'suv', 'bus').index(plat)))
        print(plat, len(items), 'images', flush=True)
    d = {k: torch.stack(v).flatten().numpy() for k, v in rows.items()}
    valid = (d['gt'] >= 2) & (d['gt'] < 58)
    for name, m in (('all', valid), ('vehicle>=0.3', valid & (d['veh'] >= 0.3))):
        for pi, plat in enumerate(('sedan', 'suv', 'bus')):
            mm = m & (d['plat'] == pi)
            g = d['gt'][mm]
            line = []
            for k in ['centred'] + list(QS):
                p = d[k][mm]
                r = p / g
                line.append(f"{k} {np.mean(np.abs(p - g) / g):.3f}/{np.mean(np.maximum(r, 1 / r) < 1.25):.2f}")
            print(f'{name:12s} {plat:5s} n={mm.sum():6d} | ' + ' | '.join(line), flush=True)


if __name__ == '__main__':
    main()
