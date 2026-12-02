"""Depth error tables for the full-val depth study (after dump_own_depth.py and unidepth_depth_error.py).

  python3 depth_error_table.py <dir with own_<ckpt>ckpt_<veh>.npz, unidepth_<veh>.npz, unidepth_pixel.json>
Every model is scored on the same cells: those whose BEVDepth depth label (min DPT depth of a 16x16 input patch)
lies in [2, 58) m. BEVDepth's depth is its most likely bin (mode) or the expectation, both at the bin centre.
Object cells: at least half of the patch is pedestrian or vehicle pixels. Writes depth_error.json, prints markdown.
"""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
VEHS = ('sedan', 'suv', 'bus')
EDGES = [2, 10, 20, 30, 45, 58]


def metrics(p, g):
    if len(g) == 0:
        return dict(n=0)
    r = p / g
    return dict(n=int(len(g)), absrel=float(np.mean(np.abs(p - g) / g)), rmse=float(np.sqrt(np.mean((p - g) ** 2))),
                delta1=float(np.mean(np.maximum(r, 1 / r) < 1.25)), med_ratio=float(np.median(r)))


def own(ckpt, veh, names):
    """BEVDepth dump reordered to `names` ('<dir>/<file>'); returns mode and mean depth at the bin centre, label."""
    z = np.load(D / f'own_{ckpt}ckpt_{veh}.npz')
    pos = {'/'.join(f.split('/')[-2:]): i for i, f in enumerate(z['files'])}
    assert len(pos) == len(names) and set(pos) == set(names), (ckpt, veh, len(pos), len(names))
    o = np.array([pos[n] for n in names])
    return 2.25 + 0.5 * z['mode'][o].astype(np.float64), z['mean'][o].astype(np.float64) + 0.25, z['label'][o]


def main():
    res = {}
    for veh in VEHS:
        u = np.load(D / f'unidepth_{veh}.npz')
        names, g = list(u['files']), u['label'].astype(np.float64)
        preds = {'UniDepth ViT-S': u['ud'].astype(np.float64)}
        mode, mean, label = own('sedan', veh, names)
        assert np.array_equal(label, u['label']), f'{veh}: the two pipelines disagree on the label'
        preds['BEVDepth (sedan-trained), mode'], preds['BEVDepth (sedan-trained), mean'] = mode, mean
        if veh != 'sedan':
            preds[f'BEVDepth (oracle), mode'] = own(veh, veh, names)[0]
        valid = (g >= 2.0) & (g < 58.0)
        masks = {'all': valid, 'object': valid & (u['obj'] >= 0.5)}
        for lo, hi in zip(EDGES[:-1], EDGES[1:]):
            masks[f'{lo}-{hi}m'] = (g >= lo) & (g < hi)
        res[veh] = dict(images=len(names), cells=int(g.size),
                        **{mk: {name: metrics(p[m], g[m]) for name, p in preds.items()} for mk, m in masks.items()})
    res['unidepth_pixel'] = json.loads((D / 'unidepth_pixel.json').read_text())
    (D / 'depth_error.json').write_text(json.dumps(res, indent=1))

    for mk in ('all', 'object'):
        print(f'\n### {mk} cells: AbsRel / RMSE (m) / delta<1.25 / median(pred/GT)')
        print('| model | ' + ' | '.join(f"{v} (n={res[v][mk]['UniDepth ViT-S']['n']:,})" for v in VEHS) + ' |')
        print('|---|' + '---|' * len(VEHS))
        for name in ('BEVDepth (sedan-trained), mode', 'BEVDepth (sedan-trained), mean', 'BEVDepth (oracle), mode',
                     'UniDepth ViT-S'):
            cells = []
            for v in VEHS:
                m = res[v][mk].get(name)
                cells.append(f"{m['absrel']:.3f} / {m['rmse']:.2f} / {m['delta1']:.3f} / {m['med_ratio']:.2f}"
                             if m else '-')
            print(f'| {name} | ' + ' | '.join(cells) + ' |')
    print('\n### AbsRel by label depth (all cells)')
    print('| model | vehicle | ' + ' | '.join(f'{lo}-{hi} m' for lo, hi in zip(EDGES[:-1], EDGES[1:])) + ' |')
    print('|---|---|' + '---|' * (len(EDGES) - 1))
    for name in ('BEVDepth (sedan-trained), mode', 'UniDepth ViT-S'):
        for v in VEHS:
            print(f'| {name} | {v} | ' + ' | '.join(
                f"{res[v][f'{lo}-{hi}m'][name].get('absrel', float('nan')):.3f}"
                for lo, hi in zip(EDGES[:-1], EDGES[1:])) + ' |')
    print('\n### UniDepth, every pixel of the rows the detector sees: AbsRel / RMSE (m) / delta<1.25')
    for v in VEHS:
        m = res['unidepth_pixel'][v]['all']
        print(f"{v}: {m['absrel']:.3f} / {m['rmse']:.2f} / {m['delta1']:.3f}  (n={m['n']:,})")


if __name__ == '__main__':
    main()
