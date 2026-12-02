"""Vehicle-segmentation table: UniDepth-GaussianLSS vs the canonical GaussianLSS results.

P = IoU at visibility >= 2. VRS = mean of P/P_NORMAL over the 30 (axis, angle) cells,
mVRS = mean of VRS over the 7 modes (6 single cameras and all cameras),
CTS = P_condition / P_oracle of the target platform.
"""
import json
from pathlib import Path

import numpy as np

CAMS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
        'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
PAPER = {'ER': 'EXT', 'VR': 'IMG', 'CR': 'CAL'}
BASE = Path('/data1/RoboGeo/models/bevunify_eval_results/bevunify-glss-carla')
BASE_ORACLE = Path('/home/user/robogeo_release_work/work_C/eval/gaussianlss_full/results')
OURS = Path('/home/user/robogeo_unidepth/work/eval_results/unidepth-glss-carla')


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def mvrs(results):
    normal = next(r['iou_vis_gt2'] for r in results if r['condition'] == 'Normal')
    out = {'P_NORMAL': normal}
    for cond, name in PAPER.items():
        per_mode = []
        for mode in CAMS + ['ALL']:
            vals = [r['iou_vis_gt2'] / normal for r in results
                    if r['condition'] == cond and r['target_camera'] == mode]
            if len(vals) != 30:
                return out
            per_mode.append(np.mean(vals))
        out[name] = 100 * float(np.mean(per_mode))
    return out


def cts(run, oracle):
    if run is None or oracle is None:
        return {}
    return {'oracle': oracle, **{c: 100 * run['conditions'][c]['iou_vis_gt2'] / oracle
                                 for c in ('EXT', 'IMG', 'CAL')}}


def row(name, d, keys):
    cells = [f'{d[k]:.4f}' if k in ('P_NORMAL', 'oracle') else f'{d[k]:.1f}' if k in d else '-'
             if k not in d else '' for k in keys]
    print(f'{name:22s}' + ''.join(f'{c:>10s}' for c in cells))


def main():
    base_vp = mvrs(load(BASE / 'vr_sedan_0605_141754/eval_vr.json')['results'])
    ours_vr = load(OURS / 'vr_sedan/eval_vr.json')
    ours_vp = mvrs(ours_vr['results']) if ours_vr else {}

    keys = ['P_NORMAL', 'EXT', 'IMG', 'CAL']
    print('VP (mVRS %)'.ljust(22) + ''.join(f'{k:>10s}' for k in keys))
    row('GaussianLSS', base_vp, keys)
    row('UniDepth-GaussianLSS', ours_vp, keys) if ours_vp else print('UniDepth-GaussianLSS  pending')

    keys = ['oracle', 'EXT', 'IMG', 'CAL']
    for t in ('suv', 'bus'):
        print(f'\nCTS sedan->{t} (%)'.ljust(23) + ''.join(f'{k:>10s}' for k in keys))
        oracle = load(BASE_ORACLE / f'cts__{t}__ORACLE.json')['value']
        row('GaussianLSS', cts(load(BASE / f'cts_sedan_to_{t}_deltafix_0610_181610/eval_cts.json'), oracle), keys)
        o = load(OURS / f'vr_oracle_{t}/eval_vr.json')
        ours_oracle = o['results'][0]['iou_vis_gt2'] if o else None
        d = cts(load(OURS / f'cts_{t}/eval_cts.json'), ours_oracle)
        row('UniDepth-GaussianLSS', d, keys) if d else print('UniDepth-GaussianLSS  pending')


if __name__ == '__main__':
    main()
