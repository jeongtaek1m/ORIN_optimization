"""Offline comparison of per-camera gate signals (which cameras would switch to UniDepth depth).

Inputs are the gate-statistics passes (queue_ft2.sh lane B, no switching) for a model tag (base | rep05):
  out/gate/agree2_<tag>_<set>.txt   share of cells where the network's mode depth and UniDepth are within 25%
  out/gate/medlog_<tag>_<set>.txt   median over cells of log(mode / UniDepth), the signed scale bias
Every threshold is set on sedan only, so that 5% of sedan cameras switch. Reported: share of suv / bus
cameras that switch (ideal: 100%). Signals:
  agree        agreement < t                          (the current gate)
  bias         medlog outside sedan's [2.5%, 97.5%] range for that camera position
  *_scene      same, on the causal running mean over earlier frames of the same scene and camera
  *_scene_med  same, on the causal running median (robust to single-frame outliers)
  python3 sim_gate2.py base
"""
import pickle
import sys
from pathlib import Path

import numpy as np

D = Path('/home/user/robogeo_unidepth/det')
BEV = '/data1/BEVFormer/BEVFormer/BEVDepth/data'
SETS = {'sedan': ('carla_infos_val_sedan', f'{BEV}/carla_infos_val_sedan.pkl')}
for t in ('suv', 'bus'):
    for c in ('IMG', 'CAL'):
        SETS[f'{t}_{c}'] = (f'{t}_{c}_infos_val', f'{D}/pkls/{t}_{c}_infos_val.pkl')
NCAM = 6


def load(tag, key):
    stem, pkl = SETS[key]
    infos = pickle.load(open(pkl, 'rb'))
    infos = infos['infos'] if isinstance(infos, dict) else infos
    n = len(infos) * NCAM

    def read(kind):   # retries append whole passes: keep the last n values
        v = np.array(' '.join((D / f'out/gate/{kind}_{tag}_{stem}.txt').read_text().split()).split(), dtype=float)
        assert len(v) >= n, (kind, key, len(v), n)
        return v[-n:].reshape(-1, NCAM)

    return read('agree2'), read('medlog'), [i['scene_token'] for i in infos]


def running_mean(x, scenes):
    """Causal mean over the frames seen so far in the same scene (per camera); NaNs ignored."""
    out, acc = np.empty_like(x), {}
    for i, s in enumerate(scenes):
        tot, cnt = acc.get(s, (np.zeros(NCAM), np.zeros(NCAM)))
        ok = ~np.isnan(x[i])
        tot, cnt = tot + np.where(ok, x[i], 0), cnt + ok
        acc[s] = (tot, cnt)
        out[i] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return out


def running_median(x, scenes):
    """Causal median over the frames seen so far in the same scene (per camera); NaNs ignored."""
    out, hist = np.empty_like(x), {}
    for i, s in enumerate(scenes):
        h = hist.setdefault(s, [])
        h.append(x[i])
        with np.errstate(all='ignore'):
            out[i] = np.nanmedian(np.array(h), axis=0)
    return out


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else 'base'
    data = {k: load(tag, k) for k in SETS}
    sig = {}
    for k, (agree, med, scenes) in data.items():
        sig[k] = {'agree': agree, 'bias': med,
                  'agree_scene': running_mean(agree, scenes), 'bias_scene': running_mean(med, scenes),
                  'agree_scene_med': running_median(agree, scenes), 'bias_scene_med': running_median(med, scenes)}
    print(f'model: {tag}   (share of cameras that switch, %; thresholds give sedan 5%)')
    print('per-camera median of log(mode/UniDepth):')
    for k in SETS:
        print(f'  {k:8s} ' + ' '.join(f'{np.nanmedian(data[k][1][:, c]):+.2f}' for c in range(NCAM)))
    print(f'{"signal":14s} ' + ' '.join(f'{k:>8s}' for k in SETS))
    for name in ('agree', 'agree_scene', 'agree_scene_med', 'bias', 'bias_scene', 'bias_scene_med'):
        ref = sig['sedan'][name]
        if name.startswith('agree'):
            t = np.nanquantile(ref, 0.05)
            switch = {k: s[name] < t for k, s in sig.items()}
        else:   # two-sided, per camera position
            lo, hi = np.nanquantile(ref, 0.025, axis=0), np.nanquantile(ref, 0.975, axis=0)
            switch = {k: (s[name] < lo) | (s[name] > hi) for k, s in sig.items()}
        print(f'{name:14s} ' + ' '.join(f'{100 * v.mean():8.1f}' for v in switch.values()))


if __name__ == '__main__':
    main()
