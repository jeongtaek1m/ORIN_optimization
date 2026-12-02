"""Ground-plane scale alignment of a UniDepth cell cache (metric scale recovery from the known camera height).

UniDepth's zero-shot depth carries a per-image scale error (CARLA: about -12% on suv / bus, 5-95% range 0.64-1.10).
With the camera's height h and downward pitch t (calibration; ground at ego z = 0, no roll), the ground seen at
normalised image row y lies at depth plane(y) = h / (y cos t + sin t). In a cell that shows only ground, the
patch-min depth equals plane at the cell's bottom row, so UniDepth / plane = the scale error there; cells with
objects give smaller ratios. The scale of an image is taken as the 80th percentile of that ratio over cells whose
plane depth is 2-40 m, and the image's cells are divided by it.
  python3 align_cache_ground.py <in cache dir> <out cache dir>
Checked against GT cell depth (every 8th val frame): cells within 1 m  sedan 62.8 -> 71.3 %, suv 39.8 -> 63.3 %,
bus 60.2 -> 91.1 % (oracle per-image scale: 74.2 / 66.8 / 92.8 %).
"""
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

INFOS = '/data1/BEVFormer/BEVFormer/BEVDepth/data/carla_infos_val_{}.pkl'
F, CY = 953.4029, 450.0
Y_BOTTOM = ((140 + 16 * (np.arange(16) + 1) - 0.5) / 0.44 - CY) / F     # normalised row of each cell's bottom edge
QUANTILE, PLANE_RANGE = 0.8, (2.0, 40.0)


def plane_by_dir():
    """{RGB dir name: ground depth at the bottom edge of each of the 16 cell rows} from the val calibrations."""
    out = {}
    for veh in ('sedan', 'suv', 'bus'):
        infos = pickle.load(open(INFOS.format(veh), 'rb'))
        info = (infos['infos'] if isinstance(infos, dict) else infos)[0]
        for ci in info['cam_infos'].values():
            cs = ci['calibrated_sensor']
            q = cs['rotation']
            rot = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            den = -(Y_BOTTOM * rot[2, 1] + rot[2, 2])
            out[Path(ci['filename']).parent.name] = np.where(den > 1e-3, cs['translation'][2] / np.maximum(den, 1e-3), np.inf)
    return out


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    planes = plane_by_dir()
    for npy in sorted(src.glob('*__*.npy')):
        if npy.name.endswith('.tmp.npy'):
            continue
        plane = planes[npy.name.split('__')[0]]
        rows = (plane >= PLANE_RANGE[0]) & (plane <= PLANE_RANGE[1])
        u = np.load(npy).astype(np.float32)
        ratio = (u[:, rows] / plane[rows][None, :, None]).reshape(len(u), -1)
        scale = np.quantile(ratio, QUANTILE, axis=1)
        np.save(dst / npy.name, (u / scale[:, None, None]).astype(np.float16))
        (dst / npy.with_suffix('.txt').name).write_text(npy.with_suffix('.txt').read_text())
        print(f'[align] {npy.name}: rows used {int(rows.sum())}, scale median {np.median(scale):.3f}', flush=True)
    print('[align] done', flush=True)


if __name__ == '__main__':
    main()
