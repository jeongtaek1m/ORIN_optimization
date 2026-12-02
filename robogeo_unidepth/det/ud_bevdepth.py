"""UniDepth cell depth injected into BEVDepth's depth distribution at inference (no training).

Selected by environment variables, so the unchanged CTS runner (run_bevdepth.sh) can drive it:
  UD_MODE   none | replace | prior | mix | gate (none = original BEVDepth, for the control)
  UD_CACHE  cache dir from build_cache.py --grid bevdepth (<dir>__<tag>.npy + .txt, 16x44 cells)
  UD_SIGMA  Gaussian width in metres (default 1.0)
  UD_LAM    prior strength for 'prior' (default 1.0)
  UD_ALPHA  UniDepth weight for 'mix' (default 0.5)
With D the cell's UniDepth depth and c_d the bin centres (2..57.5 m, 0.5 m), phi_d = -(c_d - D)^2 / (2 sigma^2):
  replace: p = softmax(phi)                       (UniDepth only)
  prior:   p = softmax(z + lam * phi)             (= p_own x Gaussian)
  mix:     p = (1 - alpha) softmax(z) + alpha softmax(phi)
  gate_conf: gate, but a camera switches only if also its mean UniDepth log-confidence (UD_CONF cache) < UD_TAU_C
           (UniDepth's confidence head regresses its own error, so lower = more certain).
  gate:    per camera, agreement = share of cells where the network's mode depth and D are within 25%;
           cameras with agreement < UD_TAU switch to softmax(phi) (replace), the rest keep z unchanged.
           UD_LOG (optional) appends every camera's agreement to a text file; UD_STATS (optional) appends
           every camera's median log(mode / D) over valid cells (signed scale bias of the network's depth).
  gate_bias: per camera, b = median over cells of log(mode / D) on the key frame; its running median over the
           frames seen so far in the same scene is compared with [UD_BIAS_LO, UD_BIAS_HI] (comma-separated, one
           value per camera, set on sedan); outside -> replace, for the key frame and the previous key frame.
           UD_LOG (optional) appends the 0/1 switch decisions.
Independent of UD_MODE (both use the source rig = the cameras of UD_SRC_PKL, the sedan val infos by default):
  UD_REMAP=1    ground-plane remap of the network's own depth, applied before UD_MODE. A monocular depth net ties
                depth to the ground-contact image row; for a camera at height h and downward pitch t the ground at
                normalised row y lies at depth h / (y cos t + sin t). A predicted depth d is read as the source-rig
                row y_c = (h_s / d - sin t_s) / cos t_s and moved to the target camera's ground depth at that row,
                d' = h_t / (y_c cos t_t + sin t_t) (target = the sample's own calibration; d' = d h_t / h_s without
                pitch). Probability mass is pushed forward along the bins.
  UD_MLP_SRC=1  the depth net's camera-aware MLP gets the source rig's sensor2ego (in-distribution input); the
                lifting geometry still uses the sample's true calibration.
"""
import os
from pathlib import Path

import mmcv
import numpy as np
import torch

MODE = os.environ.get('UD_MODE', 'none')
SIGMA = float(os.environ.get('UD_SIGMA', 1.0))
LAM = float(os.environ.get('UD_LAM', 1.0))
ALPHA = float(os.environ.get('UD_ALPHA', 0.5))
TAU = float(os.environ.get('UD_TAU', 0.5))
TAU_C = float(os.environ.get('UD_TAU_C', 0.0))
LOG = os.environ.get('UD_LOG')       # '{set}' is replaced by the val pkl name
STATS = os.environ.get('UD_STATS')   # '{set}' is replaced by the val pkl name
LOG_PATH = STATS_PATH = None
BIAS_LO = [float(v) for v in os.environ.get('UD_BIAS_LO', '').split(',') if v]
BIAS_HI = [float(v) for v in os.environ.get('UD_BIAS_HI', '').split(',') if v]
REMAP = os.environ.get('UD_REMAP', '0') == '1'
MLP_SRC = os.environ.get('UD_MLP_SRC', '0') == '1'
SRC_PKL = os.environ.get('UD_SRC_PKL', '/home/hanyan_arch/viewpoint/BEVFormer/BEVDepth/data/carla_infos_val_sedan.pkl')


class CellCache:
    def __init__(self, root):
        self.entries = {}
        for npy in sorted(Path(root).glob('*__*.npy')):
            if npy.name.endswith('.tmp.npy'):
                continue
            arr = np.load(npy, mmap_mode='r')
            d = npy.name.split('__')[0]
            for row, name in enumerate(npy.with_suffix('.txt').read_text().split()):
                self.entries[(d, name)] = (arr, row)

    def get(self, filename):
        p = Path(filename)
        arr, row = self.entries[(p.parent.name, p.name)]
        return np.asarray(arr[row], dtype=np.float32)


def tilt(z, depth, bins, conf=None):
    """z (BN, 112, H, W) logits; depth (BN, H, W) metres -> new logits whose softmax is the target p."""
    d = depth.clamp(float(bins[0]), float(bins[-1]))[:, None]
    phi = -(bins[None, :, None, None] - d) ** 2 / (2 * SIGMA ** 2)
    if MODE == 'replace':
        return phi
    if MODE == 'prior':
        return z + LAM * phi
    if MODE == 'mix':
        p = (1 - ALPHA) * z.softmax(1) + ALPHA * phi.softmax(1)
        return p.clamp_min(1e-12).log()
    if MODE in ('gate', 'gate_conf'):
        mode = bins[z.argmax(1)]
        valid = (depth >= float(bins[0])) & (depth <= float(bins[-1]))
        r = torch.maximum(mode / d[:, 0], d[:, 0] / mode)
        agree = ((r < 1.25) & valid).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)
        if LOG_PATH:
            with open(LOG_PATH, 'a') as f:
                f.write(' '.join(f'{a:.4f}' for a in agree.tolist()) + '\n')
        if STATS_PATH:
            lr = torch.log(mode / d[:, 0])
            med = [float(lr[k][valid[k]].median()) if valid[k].any() else float('nan') for k in range(len(lr))]
            with open(STATS_PATH, 'a') as f:
                f.write(' '.join(f'{m:.4f}' for m in med) + '\n')
        switch = agree < TAU
        if MODE == 'gate_conf':
            mean_conf = (conf * valid).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)
            switch = switch & (mean_conf < TAU_C)
        return torch.where(switch[:, None, None, None], phi, z)
    raise ValueError(MODE)


def source_rig(cams):
    """sensor2ego (N, 4, 4) of the source rig's cameras, in the order of cams."""
    from pyquaternion import Quaternion
    infos = mmcv.load(SRC_PKL)
    info = (infos['infos'] if isinstance(infos, dict) else infos)[0]
    mats = []
    for c in cams:
        cs = info['cam_infos'][c]['calibrated_sensor']
        m = np.eye(4, dtype=np.float32)
        m[:3, :3], m[:3, 3] = Quaternion(cs['rotation']).rotation_matrix, cs['translation']
        mats.append(m)
    return torch.from_numpy(np.stack(mats))


def ground_remap(z, tgt, src, bins):
    """UD_REMAP: z (BN, D, H, W) logits; tgt, src (BN, 4, 4) sensor2ego (ground at z = 0, no roll) -> logits."""
    def geom(m):   # camera height, cos / sin of the downward pitch
        return m[:, 2, 3, None], -m[:, 2, 1, None], -m[:, 2, 2, None]
    (h_s, cos_s, sin_s), (h_t, cos_t, sin_t) = geom(src), geom(tgt)
    y = (h_s / bins[None] - sin_s) / cos_s                       # (BN, D) ground-contact row of each bin
    den = y * cos_t + sin_t
    d = torch.where(den > 1e-6, h_t / den.clamp_min(1e-6), bins[-1]).clamp(float(bins[0]), float(bins[-1]))
    pos = (d - bins[0]) / (bins[1] - bins[0])
    lo = pos.floor().long().clamp(0, len(bins) - 2)
    frac = (pos - lo).clamp(0, 1)
    w = z.new_zeros(z.shape[0], len(bins), len(bins))            # (BN, source bin, target bin)
    w.scatter_add_(2, lo[..., None], (1 - frac)[..., None])
    w.scatter_add_(2, lo[..., None] + 1, frac[..., None])
    return torch.einsum('kij,kihw->kjhw', w, z.softmax(1)).clamp_min(1e-12).log()


def bias_switch(z, depth, bins, scenes, hist):
    """gate_bias decision per camera row (BN,); hist maps (scene, camera) -> key-frame biases seen so far."""
    mode = bins[z.argmax(1)]
    valid = (depth >= float(bins[0])) & (depth <= float(bins[-1]))
    lr = torch.log(mode / depth.clamp(float(bins[0]), float(bins[-1])))
    ncam, switch = len(BIAS_LO), []
    for k in range(len(lr)):
        h = hist.setdefault((scenes[k // ncam], k % ncam), [])
        if valid[k].any():
            h.append(float(lr[k][valid[k]].median()))
        b = float(np.median(h)) if h else None
        switch.append(b is not None and not BIAS_LO[k % ncam] <= b <= BIAS_HI[k % ncam])
    if LOG_PATH:
        with open(LOG_PATH, 'a') as f:
            f.write(' '.join(str(int(v)) for v in switch) + '\n')
    return torch.tensor(switch, device=z.device)


def patch_exp(cls):
    """Wrap eval_step (cell depth of each key frame, looked up by sample token) and the depth net output."""
    if MODE == 'none' and not (REMAP or MLP_SRC):
        return cls
    print(f'[ud] mode={MODE} sigma={SIGMA} lam={LAM} alpha={ALPHA} remap={REMAP} mlp_src={MLP_SRC} '
          f'cache={os.environ.get("UD_CACHE")}', flush=True)
    eval_step = cls.eval_step

    def ud_eval_step(self, batch, batch_idx, prefix):
        global LOG_PATH, STATS_PATH
        if not hasattr(self, '_ud'):
            LOG_PATH = LOG.replace('{set}', Path(self.val_info_paths).stem) if LOG else None
            STATS_PATH = STATS.replace('{set}', Path(self.val_info_paths).stem) if STATS else None
            self._ud = CellCache(os.environ['UD_CACHE']) if MODE != 'none' else None
            self._ud_conf = CellCache(os.environ['UD_CONF']) if MODE == 'gate_conf' else None
            infos = mmcv.load(self.val_info_paths)
            self._ud_infos = infos['infos'] if isinstance(infos, dict) else infos
            self._ud_index = {info['sample_token']: i for i, info in enumerate(self._ud_infos)}
            backbone = self.model.backbone
            backbone._ud_queue = []
            backbone._ud_hist = {}
            bins = torch.arange(*self.backbone_conf['d_bound'])
            forward_depth_net = backbone._forward_depth_net
            src = source_rig(self.ida_aug_conf['cams']) if REMAP or MLP_SRC else None

            def wrapped(feat, mats_dict):
                n, key_s2e = len(bins), mats_dict['sensor2ego_mats'][:, 0]          # (B, N, 4, 4)
                src_s2e = None if src is None else src.to(key_s2e)[None].expand_as(key_s2e)
                if MLP_SRC:
                    s2e = mats_dict['sensor2ego_mats'].clone()
                    s2e[:, 0] = src_s2e
                    out = forward_depth_net(feat, dict(mats_dict, sensor2ego_mats=s2e))
                else:
                    out = forward_depth_net(feat, mats_dict)
                if REMAP:
                    z = ground_remap(out[:, :n].float(), key_s2e.flatten(0, 1).float(), src_s2e.flatten(0, 1).float(),
                                     bins.to(out.device))
                    out = torch.cat([z.to(out.dtype), out[:, n:]], 1)
                if not backbone._ud_queue:
                    return out
                depth, conf = backbone._ud_queue.pop(0)    # one entry per key frame, in forward order
                if MODE == 'gate_bias':
                    z, d, b = out[:, :n].float(), depth.to(out.device), bins.to(out.device)
                    if backbone._ud_switch is None:          # the key frame decides, the previous key frame follows
                        backbone._ud_switch = bias_switch(z, d, b, backbone._ud_scenes, backbone._ud_hist)
                    phi = -(b[None, :, None, None] - d.clamp(float(b[0]), float(b[-1]))[:, None]) ** 2 / (2 * SIGMA ** 2)
                    z = torch.where(backbone._ud_switch[:, None, None, None], phi, z)
                else:
                    z = tilt(out[:, :n].float(), depth.to(out.device), bins.to(out.device),
                             None if conf is None else conf.to(out.device))
                return torch.cat([z.to(out.dtype), out[:, n:]], 1)

            backbone._forward_depth_net = wrapped
        if MODE == 'none':
            return eval_step(self, batch, batch_idx, prefix)
        cams, infos = self.ida_aug_conf['cams'], self._ud_infos

        def frame(idx, key_idx):  # same rule as NuscDetDataset.__getitem__ for previous key frames
            j = idx + key_idx
            return idx if j < 0 or infos[j]['scene_token'] != infos[idx]['scene_token'] else j

        idxs = [self._ud_index[m['token']] for m in batch[3]]
        def stack(cache, k):
            return torch.from_numpy(np.stack([cache.get(infos[frame(i, k)]['cam_infos'][c]['filename'])
                                              for i in idxs for c in cams]))

        self.model.backbone._ud_switch = None
        self.model.backbone._ud_scenes = [infos[i]['scene_token'] for i in idxs]
        self.model.backbone._ud_queue = [
            (stack(self._ud, k), None if self._ud_conf is None else stack(self._ud_conf, k))
            for k in [0] + list(self.key_idxes)]
        return eval_step(self, batch, batch_idx, prefix)

    cls.eval_step = ud_eval_step
    return cls
