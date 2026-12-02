"""UniDepth cell-depth cache for GaussianLSS (run in the HUGSIM py3.11 env).

Each image becomes one float16 28x60 map: the median UniDepth depth in a 27x27
window around the pixel each GaussianLSS ray goes through. Maps are stored per
image directory as <dir>__<tag>.npy (N,28,60) with the filenames in <dir>__<tag>.txt.

  python build_cache.py --tags sedan_eval suv_eval bus_eval sedan vp suv bus
"""
import argparse, json, os, re, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from unidepth.models import UniDepthV2

GEOBEV = Path('/data1/RoboGeo/carla_geobev')
LABELS = Path('/data1/RoboGeo/carla_geobev_labels/gaussianlss')
VR_ROOT = Path('/data1/RoboGeo/carla_VR')
VP_META = '/home/user/robogeo_repro/seg/viewpoint_metadata_local.json'
IMG_H, IMG_W, TOP_CROP, SCALE = 224, 480, 46, 0.3
# Feature grid whose rays the cells follow. glss: GaussianLSS stride 8, rays at j/(W-1)*480;
# lss: lift-splat-shoot stride 16, rays at j/(W-1)*479 (create_frustum). Window = one stride.
# bevdepth: BEVDepth eval input (1600x900 resized by 0.44 to 704x396, rows 140..396 kept), stride 16.
GRIDS = {'glss': dict(h=28, w=60, u_max=IMG_W, v_max=IMG_H, window=27),
         'lss': dict(h=14, w=30, u_max=IMG_W - 1, v_max=IMG_H - 1, window=53),
         'bevdepth': dict(h=16, w=44, u_max=703, v_max=255, window=37, scale=0.44, top_crop=140)}
FEAT_H, FEAT_W, U_MAX, V_MAX, WINDOW = 28, 60, IMG_W, IMG_H, 27


def set_grid(name):
    global FEAT_H, FEAT_W, U_MAX, V_MAX, WINDOW, SCALE, TOP_CROP
    g = GRIDS[name]
    FEAT_H, FEAT_W, U_MAX, V_MAX, WINDOW = g['h'], g['w'], g['u_max'], g['v_max'], g['window']
    SCALE, TOP_CROP = g.get('scale', SCALE), g.get('top_crop', TOP_CROP)


def load_model(level, name='vitl14'):
    torch.cuda.set_per_process_memory_fraction(0.55)  # leave room for the other GPU job
    model = UniDepthV2.from_pretrained(f'lpiccinelli/unidepth-v2-{name}')
    model.resolution_level = level
    return model.cuda().eval()


def cell_index(device):
    """(cells, WINDOW^2) indices into a flattened 900x1600 image; edges are clamped."""
    xs = torch.round(torch.linspace(0, U_MAX, FEAT_W, dtype=torch.float64) / SCALE)
    ys = torch.round((torch.linspace(0, V_MAX, FEAT_H, dtype=torch.float64) + TOP_CROP) / SCALE)
    y, x = torch.meshgrid(ys.long().clamp(0, 899), xs.long().clamp(0, 1599), indexing='ij')
    r = torch.arange(-(WINDOW // 2), WINDOW // 2 + 1)
    dy, dx = torch.meshgrid(r, r, indexing='ij')
    wy = (y.ravel()[:, None] + dy.ravel()[None]).clamp(0, 899)
    wx = (x.ravel()[:, None] + dx.ravel()[None]).clamp(0, 1599)
    return (wy * 1600 + wx).to(device)


REDUCE = 'median'


def patch_min(depth):
    """BEVDepth's label rule: min depth in each stride x stride patch of the eval input
    (image nearest-resized by SCALE, rows TOP_CROP.. kept)."""
    s = (V_MAX + 1) // FEAT_H
    d = torch.nn.functional.interpolate(depth, size=(int(900 * SCALE), int(1600 * SCALE)), mode='nearest')
    d = d[:, 0, TOP_CROP:TOP_CROP + FEAT_H * s, :FEAT_W * s]
    return d.reshape(-1, FEAT_H, s, FEAT_W, s).amin(dim=(2, 4))


@torch.inference_mode()
def infer_cells(model, rgb, K, index):
    """rgb (B,3,900,1600) uint8, K (1,3,3) shared by the batch -> (B,FEAT_H,FEAT_W) cell depth:
    median in the window around each ray pixel, or (REDUCE == 'patchmin') the min of each input patch."""
    depth = model.infer(rgb, K.clone())['depth'].float()  # infer rescales K in place
    if REDUCE == 'patchmin':
        return patch_min(depth)
    cells = depth.flatten(1)[:, index].median(dim=-1).values
    return cells.reshape(-1, FEAT_H, FEAT_W)


def read_rgb(path):
    return np.asarray(Image.open(path).convert('RGB'))


NUSC_ROOT = Path('/data1/nuscenes')
NUSC_LABELS = Path('/home/user/anchorlift_work/nuscenes_labels')
NUSC_SPLITS = Path('/home/user/AnchorLift/GaussianLSS/data/splits/nuscenes')


def manifest(tag):
    """{(dir name): {filename: (path, K)}} for one tag."""
    out = defaultdict(dict)
    if tag.startswith('nusc_'):  # nuScenes (GaussianLSS labels); intrinsics differ between vehicles
        for scene in (NUSC_SPLITS / f"{tag[5:]}.txt").read_text().split():
            for s in json.loads((NUSC_LABELS / f'{scene}.json').read_text()):
                for rel, K in zip(s['images'], s['intrinsics']):
                    p = NUSC_ROOT / rel
                    out[p.parent.name][p.name] = (p, K)
        return out
    split = {'vp': 'sedan_eval', 'sedan_sub': 'sedan'}.get(tag, tag)
    samples = [s for f in sorted((LABELS / split).glob('scene_*.json'))
               for s in json.loads(f.read_text())]
    if tag == 'sedan_sub':  # every 10th sedan training frame, for fitting the depth normalization
        samples = samples[::10]
    if tag != 'vp':
        for s in samples:
            for rel, K in zip(s['images'], s['intrinsics']):
                p = GEOBEV / rel
                out[p.parent.name][p.name] = (p, K)
        return out
    variants = [v for v in json.load(open(VP_META))['variants'] if v != 'yaw0pitch0roll0']
    for s in samples:
        for rel, K, cam in zip(s['images'], s['intrinsics'], s['cam_channels']):
            m = re.search(r'scene-(\d+)-frame-(\d+)', rel)
            scene, frame = int(m.group(1)), int(m.group(2)) * 2
            for v in variants:
                name = f'SimBEV-scene-{scene:04d}-frame-{frame:04d}-RGB-{cam}_{v}.jpg'
                out[f'RGB-{cam}_{v}'][name] = (VR_ROOT / 'sweeps' / f'RGB-{cam}_{v}' / name, K)
    return out


def build_dir(model, index, pool, items, npy, batch):
    names = sorted(items)
    tmp = npy.with_suffix('.tmp.npy')
    arr = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16,
                                    shape=(len(names), FEAT_H, FEAT_W))
    # UniDepth takes one camera per batch, so only images with the same K share a batch
    rows_by_K = defaultdict(list)
    for row, n in enumerate(names):
        rows_by_K[json.dumps(items[n][1])].append(row)
    for K_json, rows in rows_by_K.items():
        K = torch.tensor(json.loads(K_json), dtype=torch.float32)[None].cuda()
        for start in range(0, len(rows), batch):
            chunk = rows[start:start + batch]
            rgb = np.stack(list(pool.map(read_rgb, [items[names[r]][0] for r in chunk])))
            cells = infer_cells(model, torch.from_numpy(rgb).permute(0, 3, 1, 2).cuda(), K, index)
            arr[chunk] = cells.clamp(max=1000).cpu().numpy().astype(np.float16)
    arr.flush()
    del arr
    npy.with_suffix('.txt').write_text('\n'.join(names) + '\n')
    tmp.replace(npy)  # the .npy appearing last marks the directory as complete


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', nargs='+', required=True)
    ap.add_argument('--out', default='/home/user/robogeo_unidepth/depth_cache')
    ap.add_argument('--level', type=int, default=0)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--grid', choices=list(GRIDS), default='glss')
    ap.add_argument('--model', choices=['vits14', 'vitb14', 'vitl14'], default='vitl14')
    ap.add_argument('--reduce', choices=['median', 'patchmin'], default='median')
    args = ap.parse_args()
    set_grid(args.grid)
    global REDUCE
    REDUCE = args.reduce
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = load_model(args.level, args.model)
    index = cell_index('cuda')
    with ThreadPoolExecutor(12) as pool:
        for tag in args.tags:
            dirs = manifest(tag)
            total = sum(map(len, dirs.values()))
            print(f'[cache] {tag}: {len(dirs)} dirs, {total} images', flush=True)
            done, t0 = 0, time.time()
            for d, items in sorted(dirs.items()):
                npy = out / f'{d}__{tag}.npy'
                if not npy.exists():
                    build_dir(model, index, pool, items, npy, args.batch)
                done += len(items)
                print(f'[cache] {tag} {d}: {done}/{total} '
                      f'({(time.time() - t0) / 3600:.2f} h)', flush=True)
    print('[cache] done', flush=True)


if __name__ == '__main__':
    main()
