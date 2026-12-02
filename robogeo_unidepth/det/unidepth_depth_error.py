"""UniDepth (ViT-S) depth against the CARLA depth camera (DPT) on the full sedan, suv and bus val sets.

Two levels per vehicle:
  cell : UniDepth and DPT reduced by BEVDepth's label rule (image nearest-resized to 704x396, rows 140..396 kept,
         min of each 16x16 patch), saved per image so BEVDepth's own depth can be scored on the same cells.
  pixel: every original pixel in the rows the detector sees, accumulated as sums (unidepth_pixel.json).
Run in the UniDepth (HUGSIM py3.11) env:  python det/unidepth_depth_error.py <out dir>
EVERY=<n> keeps every n-th image of each camera (smoke test).
"""
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, '/home/user/robogeo_unidepth')
import build_cache as bc  # noqa: E402

OUT = Path(sys.argv[1])
EVERY = int(os.environ.get('EVERY', 1))
OBJECT_TAGS = list(range(12, 20))   # CARLA 0.9.15: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle
D_MIN, D_MAX = 2.0, 58.0            # the range BEVDepth's 112 depth bins cover
EDGES = [2, 10, 20, 30, 45, 58]


def pil_index():
    """Flat index into the 900x1600 image of every pixel of the 256x704 eval input, taken from PIL itself so the
    sampling equals depth_image_transform (NEAREST resize to 704x396, crop rows 140..396)."""
    yy, xx = np.meshgrid(np.arange(900, dtype=np.float32), np.arange(1600, dtype=np.float32), indexing='ij')
    def t(a):
        return np.asarray(Image.fromarray(a, mode='F').resize((704, 396), Image.NEAREST).crop((0, 140, 704, 396)))
    return torch.from_numpy(t(yy).astype(np.int64) * 1600 + t(xx).astype(np.int64))


def read(path):
    rgb = np.asarray(Image.open(path).convert('RGB'))
    a = np.asarray(Image.open(str(path).replace('RGB', 'DPT').replace('.jpg', '.png')), dtype=np.float64)
    depth = ((a[..., 0] + a[..., 1] * 256.0 + a[..., 2] * 65536.0) / (256.0 ** 3 - 1.0) * 1000.0).astype(np.float32)
    tag = np.asarray(Image.open(str(path).replace('RGB', 'IST').replace('.jpg', '.png')))[..., 0]
    return rgb, depth, np.isin(tag, OBJECT_TAGS)


def patches(x, index):
    """(B,900,1600) -> (B,16,44,256): the 16x16 input patches of the eval crop."""
    b = x.shape[0]
    return x.flatten(1)[:, index.flatten()].view(b, 16, 16, 44, 16).permute(0, 1, 3, 2, 4).reshape(b, 16, 44, 256)


def add(acc, key, p, g, m):
    """Accumulate the sums of abs-rel error, squared error and delta<1.25 over the pixels in mask m."""
    p, g = p[m].double(), g[m].double()
    r = p / g
    acc[key] += torch.stack([torch.tensor(float(len(g)), device=g.device), ((p - g).abs() / g).sum(),
                             ((p - g) ** 2).sum(), (torch.maximum(r, 1 / r) < 1.25).sum().double()])


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = bc.load_model(0, 'vits14')
    torch.cuda.set_per_process_memory_fraction(0.25)   # the GPU is shared with another training job
    hook = model.pixel_encoder.register_forward_pre_hook(
        lambda m, a: print('[ud] network input', tuple(a[0].shape), flush=True) or hook.remove())
    index = pil_index().cuda()
    row0 = int(index[0, 0]) // 1600                     # first original row the eval crop samples
    pixel = {}
    with ThreadPoolExecutor(16) as pool:
        for veh in ('sedan', 'suv', 'bus'):
            acc = defaultdict(lambda: torch.zeros(4, dtype=torch.float64, device='cuda'))
            rows = {k: [] for k in ('ud', 'label', 'obj')}
            names = []
            for d, items in sorted(bc.manifest(f'{veh}_eval').items()):
                by_K = defaultdict(list)                # UniDepth takes one camera per batch
                for n in sorted(items)[::EVERY]:
                    by_K[json.dumps(items[n][1])].append(n)
                for K_json, ns in by_K.items():
                    K = torch.tensor(json.loads(K_json), dtype=torch.float32)[None].cuda()
                    for s in range(0, len(ns), 4):
                        chunk = ns[s:s + 4]
                        rgb, gt, obj = zip(*pool.map(read, [items[n][0] for n in chunk]))
                        gt = torch.from_numpy(np.stack(gt)).cuda()
                        obj = torch.from_numpy(np.stack(obj)).cuda()
                        rgb = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).cuda()
                        pred = model.infer(rgb, K.clone())['depth'].float()[:, 0]   # infer rescales K in place
                        g = patches(gt, index)
                        rows['ud'].append(patches(pred, index).amin(-1).cpu().numpy())
                        rows['label'].append(torch.where(g == 0.0, torch.full_like(g, 1e5), g).amin(-1).cpu().numpy())
                        rows['obj'].append(patches(obj.float(), index).mean(-1).half().cpu().numpy())
                        names += [f'{d}/{n}' for n in chunk]
                        p, g, o = pred[:, row0:], gt[:, row0:], obj[:, row0:]
                        valid = (g >= D_MIN) & (g < D_MAX)
                        add(acc, 'all', p, g, valid)
                        add(acc, 'object', p, g, valid & o)
                        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
                            add(acc, f'{lo}-{hi}m', p, g, (g >= lo) & (g < hi))
                print(f'[ud] {veh} {d}: {len(names)} images', flush=True)
            np.savez(OUT / f'unidepth_{veh}.npz', files=np.array(names),
                     **{k: np.concatenate(v) for k, v in rows.items()})
            pixel[veh] = {k: dict(n=int(v[0]), absrel=float(v[1] / v[0]), rmse=float((v[2] / v[0]).sqrt()),
                                  delta1=float(v[3] / v[0])) for k, v in acc.items()}
            print('[ud] pixel', veh, json.dumps(pixel[veh]['all']), flush=True)
    (OUT / 'unidepth_pixel.json').write_text(json.dumps(dict(first_row=row0, **pixel), indent=1))
    print('[ud] done', flush=True)


if __name__ == '__main__':
    main()
