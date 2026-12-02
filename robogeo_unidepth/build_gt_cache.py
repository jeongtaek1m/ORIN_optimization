"""CARLA GT depth on the same 28x60 cells and file layout as the UniDepth cache (control)."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from build_cache import FEAT_H, FEAT_W, cell_index, manifest

OUT = Path('/home/user/robogeo_unidepth/depth_cache_gt')


def read_gt(p):
    a = np.asarray(Image.open(str(p).replace('RGB', 'DPT').replace('.jpg', '.png')), dtype=np.float64)
    return ((a[..., 0] + a[..., 1] * 256 + a[..., 2] * 65536) / (256 ** 3 - 1) * 1000).astype(np.float32)


def main(tag):
    OUT.mkdir(exist_ok=True)
    torch.cuda.set_per_process_memory_fraction(0.1)
    index = cell_index('cuda')
    with ThreadPoolExecutor(12) as pool:
        for d, items in sorted(manifest(tag).items()):
            names = sorted(items)
            out = np.zeros((len(names), FEAT_H, FEAT_W), dtype=np.float16)
            for s in range(0, len(names), 8):
                chunk = names[s:s + 8]
                gt = torch.from_numpy(np.stack(list(pool.map(read_gt, [items[n][0] for n in chunk])))).cuda()
                cells = gt.flatten(1)[:, index].median(-1).values.reshape(-1, FEAT_H, FEAT_W)
                out[s:s + len(chunk)] = cells.clamp(max=1000).cpu().numpy().astype(np.float16)
            np.save(OUT / f'{d}__{tag}.npy', out)
            (OUT / f'{d}__{tag}.txt').write_text('\n'.join(names) + '\n')
            print('[gt]', d, flush=True)


main(sys.argv[1])
