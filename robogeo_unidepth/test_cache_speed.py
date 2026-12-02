"""Compare UniDepth resolution levels on the step-1 frames: speed and cell accuracy."""
import pickle, sys, time

import numpy as np
import torch

sys.path.insert(0, '/home/user/robogeo_unidepth')
from build_cache import cell_index, infer_cells, load_model, read_rgb
from step1_depth_eval import CAMS, GEOBEV, stats, D_MIN, D_MAX

infos = pickle.load(open(f'{GEOBEV}/sedan_infos_val.pkl', 'rb'))['infos']
idx = np.linspace(0, len(infos) - 1, 50).astype(int)
items = [(infos[i]['cams'][c]['data_path'].replace('data/nuscenes', GEOBEV),
          np.array(infos[i]['cams'][c]['cam_intrinsic'], dtype=np.float32))
         for i in idx for c in CAMS]
ref = np.load('/home/user/robogeo_unidepth/out/step1/cells.npz')
gt = ref['gt']
rgbs = np.stack([read_rgb(p) for p, _ in items])
Ks = np.stack([k for _, k in items])
assert (Ks == Ks[0]).all(), 'K differs between cameras'
K = torch.from_numpy(Ks[:1]).cuda()
index = cell_index('cuda')

for level in (0, 4, 9):
    model = load_model(level)
    torch.cuda.reset_peak_memory_stats()
    out = []
    t0 = time.time()
    for s in range(0, len(items), 4):
        rgb = torch.from_numpy(rgbs[s:s + 4]).permute(0, 3, 1, 2).cuda()
        out.append(infer_cells(model, rgb, K, index).cpu().numpy())
    dt = time.time() - t0
    p = np.concatenate(out).reshape(-1)
    m = (gt >= D_MIN) & (gt <= D_MAX) & (p > 0)
    s = stats(p[m], gt[m])
    print(f"level={level} {len(items) / dt:.1f} img/s  peak={torch.cuda.max_memory_allocated() / 2**30:.1f}GB  "
          f"absrel={s['absrel']:.4f} mae={s['mae_m']:.2f} d1={s['delta1']:.3f} "
          f"med_ratio={s['med_ratio']:.3f} a68={s['alpha68']:.3f} "
          f"diff_vs_full_numpy={np.median(np.abs(p[m] - ref['median'][m])):.3f}m", flush=True)
    del model
    torch.cuda.empty_cache()
