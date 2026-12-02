"""CTS summary table from out/cts/<run>_<vehicle>_<cond>.log, in the setting of the paper's shaded CTS column
(target-vehicle images with the target vehicle's own calibration). Metric: cds (the evaluator's NDS-style
score, default) or map. sedan column: absolute score (% of the base model); suv / bus: % of the oracle model.
  python3 summarize_cts.py [cds|map] run[=label] ...
"""
import re
import sys
from pathlib import Path

ORACLE = {'cds': {'suv': 0.5474, 'bus': 0.4182}, 'map': {'suv': 0.515, 'bus': 0.2565}}
SEDAN = {'cds': 0.5351, 'map': 0.4965}
KEY = {'cds': 'NDS', 'map': 'mAP'}


def score(run, split, metric):
    f = Path(__file__).parent / f'out/cts/{run}_{split}.log'
    r = re.findall(KEY[metric] + r'=([0-9.]+)', f.read_text()) if f.exists() else []
    return float(r[-1]) if r else None


def main():
    args = sys.argv[1:]
    metric = args.pop(0) if args and args[0] in ORACLE else 'cds'
    print(f'| 방법 | sedan {metric.upper()} (기존 대비 %) | suv CTS (%) | bus CTS (%) |')
    print('|---|---|---|---|')
    for a in args:
        run, _, label = a.partition('=')
        s = score(run, 'sedan_SELF', metric)
        cells = [f'{s:.3f} ({100 * s / SEDAN[metric]:.1f})' if s is not None else '-']
        for v in ('suv', 'bus'):
            x = score(run, f'{v}_CAL', metric)
            cells.append('-' if x is None else f'{100 * x / ORACLE[metric][v]:.1f}')
        print(f'| {label or run} | ' + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
