"""UniDepth ViT-S log-confidence per BEVDepth cell (mean over each 16x16 input patch), same file layout as
build_cache.py (<dir>__<tag>.npy + .txt), for the confidence-aware gate. Run in the UniDepth env:
  python build_conf_cache.py --out DIR --tags sedan_eval suv_eval bus_eval
UniDepthV2 returns confidence = exp(logconfidence); the value stored here is logconfidence.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/user/robogeo_unidepth')
import build_cache as bc  # noqa: E402


@torch.inference_mode()
def conf_cells(model, rgb, K):
    logc = model.infer(rgb, K.clone())['confidence'].float().clamp_min(1e-6).log()   # (B,1,900,1600)
    d = F.interpolate(logc, size=(396, 704), mode='nearest')[:, 0, 140:396, :704]
    return d.reshape(-1, 16, 16, 44, 16).mean(dim=(2, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tags', nargs='+', required=True)
    args = ap.parse_args()
    bc.set_grid('bevdepth')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = bc.load_model(0, 'vits14')
    with ThreadPoolExecutor(12) as pool:
        for tag in args.tags:
            for d, items in sorted(bc.manifest(tag).items()):
                npy = out / f'{d}__{tag}.npy'
                if npy.exists():
                    continue
                names = sorted(items)
                arr = np.zeros((len(names), 16, 44), dtype=np.float16)
                rows_by_K = {}
                for row, n in enumerate(names):
                    rows_by_K.setdefault(str(items[n][1]), []).append(row)
                for K_s, rows in rows_by_K.items():
                    K = torch.tensor(items[names[rows[0]]][1], dtype=torch.float32)[None].cuda()
                    for st in range(0, len(rows), 4):
                        chunk = rows[st:st + 4]
                        rgb = np.stack(list(pool.map(bc.read_rgb, [items[names[r]][0] for r in chunk])))
                        arr[chunk] = conf_cells(model, torch.from_numpy(rgb).permute(0, 3, 1, 2).cuda(), K).cpu().numpy()
                np.save(npy, arr)
                npy.with_suffix('.txt').write_text('\n'.join(names) + '\n')
                print('[conf]', tag, d, flush=True)
    print('[conf] done', flush=True)


if __name__ == '__main__':
    main()
