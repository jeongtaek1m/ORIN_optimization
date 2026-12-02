"""Step 1: UniDepth depth vs CARLA GT on GaussianLSS's 28x60 feature grid (sedan val).

Each cell is sampled at the pixel its GaussianLSS ray goes through
(u = j/(W-1)*480, v = i/(H-1)*224 in the 224x480 input, which is the 1600x900
image scaled by 0.3 with the top 46 px cropped). Reports the error by distance
and alpha, the relative spread for sigma = alpha * mu.
"""
import argparse, json, os, pickle

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image
from unidepth.models import UniDepthV2

GEOBEV = '/data1/RoboGeo/carla_geobev'
CAMS = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
        'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
FEAT_H, FEAT_W = 28, 60
IMG_H, IMG_W, TOP_CROP, SCALE = 224, 480, 46, 0.3
WINDOW = 27  # one 8 px feature stride in the 224x480 input = 26.7 px in the original
D_MIN, D_MAX = 2.0, 58.0
DIST_BINS = [2, 10, 20, 30, 40, 58]


def cell_pixels():
    us = np.linspace(0, IMG_W, FEAT_W) / SCALE
    vs = (np.linspace(0, IMG_H, FEAT_H) + TOP_CROP) / SCALE
    xs = np.clip(np.round(us).astype(int), 0, 1599)
    ys = np.clip(np.round(vs).astype(int), 0, 899)
    return np.meshgrid(ys, xs, indexing='ij')


def windows(img, ys, xs):
    r = WINDOW // 2
    padded = np.pad(img, r, mode='edge')
    return sliding_window_view(padded, (WINDOW, WINDOW))[ys.ravel(), xs.ravel()]


def decode_depth(path):
    a = np.asarray(Image.open(path), dtype=np.uint64)
    return ((a[..., 0] + a[..., 1] * 256 + a[..., 2] * 256 ** 2)
            / (256 ** 3 - 1) * 1000.0).astype(np.float32)


def stats(p, g):
    ratio = p / g
    bias = float(np.median(ratio))
    return dict(
        n=int(len(p)),
        absrel=float(np.mean(np.abs(p - g) / g)),
        mae_m=float(np.mean(np.abs(p - g))),
        delta1=float(np.mean(np.maximum(ratio, 1 / ratio) < 1.25)),
        med_ratio=bias,
        alpha68=float(np.percentile(np.abs(p - g) / p, 68.27)),
        alpha68_debiased=float(np.percentile(np.abs(p / bias - g) / (p / bias), 68.27)),
    )


def spearman(a, b):
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-frames', type=int, default=50)
    ap.add_argument('--out', default='/home/user/robogeo_unidepth/out/step1')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model = UniDepthV2.from_pretrained('lpiccinelli/unidepth-v2-vitl14')
    model.resolution_level = 9
    model = model.cuda().eval()

    infos = pickle.load(open(f'{GEOBEV}/sedan_infos_val.pkl', 'rb'))['infos']
    idx = np.linspace(0, len(infos) - 1, args.n_frames).astype(int)
    ys, xs = cell_pixels()

    rows = {k: [] for k in ('median', 'mean', 'gt', 'logconf')}
    for k, i in enumerate(idx):
        for cam in CAMS:
            ci = infos[i]['cams'][cam]
            rgb_path = ci['data_path'].replace('data/nuscenes', GEOBEV)
            rgb = np.asarray(Image.open(rgb_path).convert('RGB'))
            gt = decode_depth(rgb_path.replace('RGB', 'DPT').replace('.jpg', '.png'))
            K = torch.from_numpy(np.array(ci['cam_intrinsic'], dtype=np.float32)).cuda()
            with torch.inference_mode():
                out = model.infer(torch.from_numpy(rgb).permute(2, 0, 1).cuda(), K)
            depth = out['depth'].squeeze().float().cpu().numpy()
            logconf = out['confidence'].squeeze().float().log().cpu().numpy()
            assert depth.shape == gt.shape, (depth.shape, gt.shape)

            win = windows(depth, ys, xs)
            rows['median'].append(np.median(win, axis=(1, 2)))
            rows['mean'].append(win.mean(axis=(1, 2)))
            rows['gt'].append(np.median(windows(gt, ys, xs), axis=(1, 2)))
            rows['logconf'].append(np.median(windows(logconf, ys, xs), axis=(1, 2)))
        print(f'[step1] {k + 1}/{len(idx)} frames', flush=True)

    d = {k: np.concatenate(v).astype(np.float32) for k, v in rows.items()}
    np.savez_compressed(f'{args.out}/cells.npz', **d)

    m = (d['gt'] >= D_MIN) & (d['gt'] <= D_MAX) & (d['median'] > 0) & (d['mean'] > 0)
    p, g, lc = d['median'][m], d['gt'][m], d['logconf'][m]
    err = np.abs(p - g)
    res = dict(n_frames=len(idx), valid_cell_frac=float(m.mean()),
               median_pool=stats(p, g), mean_pool=stats(d['mean'][m], g), by_distance={})
    for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
        b = (g >= lo) & (g < hi)
        if b.sum():
            res['by_distance'][f'{lo}-{hi}'] = stats(p[b], g[b])

    edges = np.percentile(lc, [0, 20, 40, 60, 80, 100])
    res['logconf'] = dict(
        spearman_vs_abs_error=spearman(lc, err),
        quintiles=[dict(median_logconf=float(np.median(lc[s])),
                        median_abs_error_m=float(np.median(err[s])))
                   for s in (((lc >= a) & (lc <= b)) for a, b in zip(edges[:-1], edges[1:]))],
    )
    json.dump(res, open(f'{args.out}/results.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
