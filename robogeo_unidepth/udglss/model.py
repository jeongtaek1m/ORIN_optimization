"""GaussianLSS with the learned depth distribution replaced by cached UniDepth depth.

Every feature cell becomes one Gaussian on its camera ray:
    mean = C + mu * r,   cov = (alpha * mu)^2 * r r^T
where X(d) = C + d * r is the same ray GaussianLSS uses for its depth bins.
"""
import torch
from einops import rearrange

from GaussianLSS.model.GaussianLSS import GaussianLSS


class GaussianLSSUniDepth(GaussianLSS):
    def __init__(self, *args, alpha=0.14, **kwargs):
        super().__init__(*args, **kwargs)
        # not in the state dict, so the original GaussianLSS checkpoints load unchanged
        self.register_buffer('alpha', torch.tensor(float(alpha)), persistent=False)

    def lift(self, lidar2img, mu, sigma):
        """lidar2img (B,N,4,4), mu and sigma (B*N,H,W) -> means, cov (B*N,H,W,3) / (B*N,H,W,3,3)."""
        H, W = mu.shape[-2:]
        device = mu.device
        v = torch.linspace(0, 1, H, device=device) * self.img_h
        u = torch.linspace(0, 1, W, device=device) * self.img_w
        v, u = torch.meshgrid(v, u, indexing='ij')
        pixels = torch.stack((u, v, torch.ones_like(u)), -1)            # H W 3

        img2lidar = lidar2img.inverse().flatten(0, 1)                   # (B*N) 4 4
        rays = (img2lidar[:, None, None, :3, :3] @ pixels[..., None]).squeeze(-1)
        origin = img2lidar[:, None, None, :3, 3]

        means3D = origin + mu[..., None] * rays
        scaled = sigma[..., None] * rays
        cov3D = scaled[..., None] @ scaled[..., None, :]
        return means3D, cov3D

    def depth_stats(self, batch, depth_logits):
        mu = batch['depth_mu'].flatten(0, 1).clamp(self.depth_start, self.depth_max)
        return mu, self.alpha * mu

    def forward(self, batch):
        b, n, _, _, _ = batch['image'].shape
        image = batch['image'].flatten(0, 1).contiguous()

        features = self.backbone(self.norm(image))
        features, depth_logits, opacities = self.neck(features)

        mu, sigma = self.depth_stats(batch, depth_logits)
        means3D, cov3D = self.lift(batch['lidar2img'], mu, sigma)
        cov3D = cov3D.flatten(-2, -1)
        cov3D = torch.cat((cov3D[..., 0:3], cov3D[..., 4:6], cov3D[..., 8:9]), dim=-1)

        features = rearrange(features, '(b n) d h w -> b (n h w) d', b=b, n=n)
        means3D = rearrange(means3D, '(b n) h w d -> b (n h w) d', b=b, n=n)
        cov3D = rearrange(cov3D, '(b n) h w d -> b (n h w) d', b=b, n=n)
        opacities = rearrange(opacities, '(b n) d h w -> b (n h w) d', b=b, n=n)

        x, num_gaussians = self.gs_render(features, means3D, cov3D, opacities)
        output = self.head(self.decoder(x))
        output['num_gaussians'] = num_gaussians
        return output


class GaussianLSSOwnDepth(GaussianLSSUniDepth):
    """Control: the checkpoint's own depth bins through lift(); must match GaussianLSS."""

    def depth_stats(self, batch, depth_logits):
        prob = depth_logits.softmax(1)
        bins = self.bins[None, :, None, None]
        mu = (prob * bins).sum(1)
        var = (prob * (bins - mu[:, None]) ** 2).sum(1)
        return mu, var.sqrt() * self.error_tolerance / 3


class GaussianLSSDepthPrior(GaussianLSSOwnDepth):
    """Soft metric-depth prior on the depth logits: z_d + lam * phi_d, phi_d = -(c_d - D)^2 / (2 sigma^2).

    D is the cached UniDepth depth (clamped to the bin range). lam = 0 is the original
    GaussianLSS; large lam or small sigma approaches the hard replacement.
    """

    def __init__(self, *args, lam=1.0, sigma=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam, self.sigma = float(lam), float(sigma)

    def depth_stats(self, batch, depth_logits):
        d = batch['depth_mu'].flatten(0, 1).clamp(self.depth_start, self.depth_max)[:, None]
        phi = -(self.bins[None, :, None, None] - d) ** 2 / (2 * self.sigma ** 2)
        return super().depth_stats(batch, depth_logits + self.lam * phi)


class GaussianLSSNormPrior(GaussianLSSDepthPrior):
    """GaussianLSSDepthPrior with the UniDepth depth mapped to the network's depth first.

    f_cam (fit_depth_map.py) maps metric depth to the checkpoint's own mean depth for that
    camera; the prior is centred on f_cam(D) instead of D.
    """

    def __init__(self, *args, depth_map='/home/user/robogeo_unidepth/depth_map_sedan.npz',
                 per_camera=True, **kwargs):
        super().__init__(*args, **kwargs)
        import numpy as np
        m = np.load(depth_map)
        table = m['per_camera'] if per_camera else m['global_map'][None].repeat(6, 0)
        self.register_buffer('map_grid', torch.tensor(m['grid'], dtype=torch.float32), persistent=False)
        self.register_buffer('map_table', torch.tensor(table, dtype=torch.float32), persistent=False)

    def depth_stats(self, batch, depth_logits):
        d = batch['depth_mu'].flatten(0, 1).clamp(self.depth_start, self.depth_max)   # (B*N) h w
        cam = batch['cam_idx'].flatten()                                               # (B*N)
        g0, step = self.map_grid[0], self.map_grid[1] - self.map_grid[0]
        x = ((d - g0) / step).clamp(0, len(self.map_grid) - 1)
        i0 = x.floor().long().clamp(max=len(self.map_grid) - 2)
        t = x - i0
        table = self.map_table[cam][:, None, None, :].expand(*d.shape, -1)
        f = (1 - t) * table.gather(-1, i0[..., None])[..., 0] + t * table.gather(-1, (i0 + 1)[..., None])[..., 0]
        phi = -(self.bins[None, :, None, None] - f[:, None]) ** 2 / (2 * self.sigma ** 2)
        return GaussianLSSOwnDepth.depth_stats(self, batch, depth_logits + self.lam * phi)
