"""lift-splat-shoot with the UniDepth prior on its depth logits.

CamEncode turns the first D channels of depthnet into a depth distribution with a softmax
over the dbound bins (4..44 m, 1 m). The prior is added right before that softmax, as in
GaussianLSSDepthPrior: z_d + lam * phi_d, phi_d = -(c_d - D)^2 / (2 sigma^2), with D the
cached UniDepth depth on LSS's 14x30 frustum grid (build_cache.py --grid lss).
lam = 0 is the original LSS; no parameters are added.
"""
import torch
from omegaconf import OmegaConf

from bevunify.wrappers.lss import LSSWrapper


class LSSDepthPrior(LSSWrapper):
    def __init__(self, *args, lam=1.0, sigma=5.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam, self.sigma = float(lam), float(sigma)
        grid_conf = kwargs.get('grid_conf', args[2] if len(args) > 2 else None)
        dbound = OmegaConf.to_container(grid_conf, resolve=True)['dbound']
        self.register_buffer('bins', torch.arange(*dbound, dtype=torch.float), persistent=False)
        self._phi = None

        cam = self.net.camencode
        depth_dist = cam.get_depth_dist

        def get_depth_dist(x, eps=1e-20):
            if self._phi is not None:
                x = x + self.lam * self._phi
            return depth_dist(x, eps)

        cam.get_depth_dist = get_depth_dist

    def forward(self, batch):
        self._phi = None
        if self.lam > 0:
            d = batch['depth_mu'].flatten(0, 1).clamp(self.bins[0], self.bins[-1])[:, None]
            self._phi = -(self.bins[None, :, None, None] - d) ** 2 / (2 * self.sigma ** 2)
        return super().forward(batch)
