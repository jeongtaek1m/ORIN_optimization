"""Fine-tune the CARLA sedan BEVDepth (weights only) for a few epochs, optionally replacement-aware.

Replacement-aware: during training each camera, with probability FT_P_REPLACE, lifts its features with the
UniDepth Gaussian softmax(phi) (phi_d = -(c_d - D)^2 / (2 FT_SIGMA^2), D = UniDepth patch-min cell depth)
instead of its own depth distribution, so the detection head also learns UniDepth-lifted features.
FT_P_REPLACE=0 is the control (same schedule, no UniDepth). Environment:
  FT_INIT       checkpoint whose weights initialise the model (the sedan model)
  FT_P_REPLACE  per-camera replacement probability during training (default 0)
  FT_SIGMA      Gaussian width in metres (default 0.5)
  FT_LR_SCALE   multiplier on the base learning rate (default 0.1)
  FT_EPOCHS     epochs (default 3)
  FT_ALL_KEYS   1: also replace the previous key frame's depth (as the eval hook does); 0: current key frame only
  UD_CACHE      UniDepth patch-min cell cache covering the training images
Run from any directory (data paths are absolute); outputs go to ./outputs/<exp name>.
"""
import os
import sys

import mmcv
import numpy as np
import torch

sys.path.insert(0, '/home/user/robogeo_unidepth/det')
from bevdepth.exps.base_cli import run_cli  # noqa: E402
from bevdepth.exps.nuscenes.carla.carla_base import CarlaBEVDepthBase  # noqa: E402
from ud_bevdepth import CellCache  # noqa: E402

BEVDEPTH = '/home/hanyan_arch/viewpoint/BEVFormer/BEVDepth'
P_REPLACE = float(os.environ.get('FT_P_REPLACE', 0.0))
SIGMA = float(os.environ.get('FT_SIGMA', 0.5))
LR_SCALE = float(os.environ.get('FT_LR_SCALE', 0.1))
EPOCHS = int(os.environ.get('FT_EPOCHS', 3))
INIT = os.environ.get('FT_INIT')
ALL_KEYS = os.environ.get('FT_ALL_KEYS', '0') == '1'


class BEVDepthLightningModel(CarlaBEVDepthBase):
    VEHICLE = 'sedan'

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.data_root = f'{BEVDEPTH}/data/carla'
        self.train_info_paths = f'{BEVDEPTH}/data/carla_infos_train_sedan.pkl'
        self.val_info_paths = self.predict_info_paths = f'{BEVDEPTH}/data/carla_infos_val_sedan.pkl'
        self.basic_lr_per_img *= LR_SCALE
        if INIT:
            missing, unexpected = self.load_state_dict(torch.load(INIT, map_location='cpu')['state_dict'], strict=False)
            print(f'[ft] init from {INIT}: missing {len(missing)}, unexpected {len(unexpected)}', flush=True)
        print(f'[ft] p_replace={P_REPLACE} sigma={SIGMA} lr_scale={LR_SCALE} epochs={EPOCHS} all_keys={ALL_KEYS}',
              flush=True)
        self._ud = None

    def _setup_ud(self):
        self._ud = CellCache(os.environ['UD_CACHE'])
        infos = mmcv.load(self.train_info_paths)
        self._ud_infos = infos['infos'] if isinstance(infos, dict) else infos
        self._ud_index = {info['sample_token']: i for i, info in enumerate(self._ud_infos)}
        backbone = self.model.backbone
        backbone._ud_queue = []
        bins = torch.arange(*self.backbone_conf['d_bound'])
        forward_depth_net = backbone._forward_depth_net

        def wrapped(feat, mats_dict):
            out = forward_depth_net(feat, mats_dict)
            if not backbone._ud_queue:                   # one entry per key frame, in forward order
                return out
            depth = backbone._ud_queue.pop(0)
            if not backbone.training:
                return out
            n = len(bins)
            b = bins.to(out.device)
            d = depth.to(out.device).clamp(float(b[0]), float(b[-1]))[:, None]
            phi = -(b[None, :, None, None] - d) ** 2 / (2 * SIGMA ** 2)
            swap = (torch.rand(out.shape[0], device=out.device) < P_REPLACE)[:, None, None, None]
            z = torch.where(swap, phi.to(out.dtype), out[:, :n])
            return torch.cat([z, out[:, n:]], 1)

        backbone._forward_depth_net = wrapped

    def training_step(self, batch):
        if P_REPLACE > 0:
            if self._ud is None:
                self._setup_ud()
            infos, cams = self._ud_infos, self.ida_aug_conf['cams']

            def frame(idx, key_idx):  # same rule as NuscDetDataset.__getitem__ for previous key frames
                j = idx + key_idx
                return idx if j < 0 or infos[j]['scene_token'] != infos[idx]['scene_token'] else j

            idxs = [self._ud_index[m['token']] for m in batch[3]]
            keys = [0] + (list(self.key_idxes) if ALL_KEYS else [])
            self.model.backbone._ud_queue = [
                torch.from_numpy(np.stack([self._ud.get(infos[frame(i, k)]['cam_infos'][c]['filename'])
                                           for i in idxs for c in cams])) for k in keys]
            out = super().training_step(batch)
            assert not self.model.backbone._ud_queue, 'UniDepth depth left unused: key frame count mismatch'
            return out
        return super().training_step(batch)


if __name__ == '__main__':
    name = os.environ.get('FT_NAME', f'carla_sedan_ft_p{P_REPLACE}')
    run_cli(BEVDepthLightningModel, name, use_ema=False,
            extra_trainer_config_args={'precision': 32, 'epochs': EPOCHS})
