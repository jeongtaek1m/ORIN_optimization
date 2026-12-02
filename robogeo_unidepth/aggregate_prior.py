"""Sweep table for the soft UniDepth prior: absolute IoU and CTS against both oracles."""
import json
import re
from pathlib import Path

ROOT = Path('/home/user/robogeo_unidepth/work/eval_results')
BASE_CTS = Path('/data1/RoboGeo/models/bevunify_eval_results/bevunify-glss-carla')
BASE_ORACLE = Path('/home/user/robogeo_release_work/work_C/eval/gaussianlss_full/results')


def normal(p):
    p = Path(p) / 'eval_vr.json'
    return json.loads(p.read_text())['results'][0]['iou_vis_gt2'] if p.exists() else None


def cts(p):
    p = Path(p) / 'eval_cts.json'
    return {k: v['iou_vis_gt2'] for k, v in json.loads(p.read_text())['conditions'].items()} if p.exists() else None


def fmt(x, pct=False):
    return '-' if x is None else f'{100 * x:.1f}' if pct else f'{x:.4f}'


rows = [('GaussianLSS (base)', 0.4887,
         {t: (json.loads((BASE_ORACLE / f'cts__{t}__ORACLE.json').read_text())['value'],
              {k: v['iou_vis_gt2'] for k, v in json.loads(
                  (BASE_CTS / f'cts_sedan_to_{t}_deltafix_0610_181610/eval_cts.json').read_text())['conditions'].items()})
          for t in ('suv', 'bus')})]
for d in sorted(ROOT.glob('dpc_l*_s*'), key=lambda d: tuple(map(float, re.findall(r'[\d.]+', d.name)))):
    rows.append((d.name, normal(d / 'vr_normal'),
                 {t: (normal(d / f'vr_oracle_{t}'), cts(d / f'cts_{t}')) for t in ('suv', 'bus')}))

base_oracle = {t: rows[0][2][t][0] for t in ('suv', 'bus')}
print('IoU = vehicle IoU (vis>=2). CTS% = IoU / own oracle; [vs base] = IoU / base GaussianLSS oracle.')
print(f"{'setting':20s}{'Normal':>8s}" + ''.join(
    f"{t + ' ' + h:>16s}" for t in ('suv', 'bus') for h in ('oracle', 'IMG', 'CAL')))
for name, n, per in rows:
    line = f'{name:20s}{fmt(n):>8s}'
    for t in ('suv', 'bus'):
        o, c = per[t]
        line += f'{fmt(o):>16s}'
        for k in ('IMG', 'CAL'):
            v = c.get(k) if c else None
            cell = '-' if v is None else f'{v:.3f} {fmt(v / o, True) if o else "-"}% [{fmt(v / base_oracle[t], True)}]'
            line += f'{cell:>16s}'
    print(line)
