"""lift() must match GaussianLSS's own bin-based lifting for the same depth statistics."""
import bevunify  # puts the third_party GaussianLSS on sys.path
import torch

from GaussianLSS.model.GaussianLSS import GaussianLSS
from udglss.model import GaussianLSSUniDepth

H, W, D = 28, 60, 64
torch.manual_seed(0)

base = GaussianLSS.__new__(GaussianLSS)
torch.nn.Module.__init__(base)
base.depth_start, base.depth_max, base.depth_num = 1, 61, D
base.img_h, base.img_w, base.error_tolerance = 224, 480, 0.5
base.register_buffer('bins', GaussianLSS.init_bin_centers(base), persistent=False)

ours = GaussianLSSUniDepth.__new__(GaussianLSSUniDepth)
torch.nn.Module.__init__(ours)
ours.depth_start, ours.depth_max, ours.img_h, ours.img_w = 1, 61, 224, 480

# random rig: K for the 224x480 crop, random rotation and translation
K = torch.eye(4)
K[0, 0] = K[1, 1] = 953.4 * 0.3
K[0, 2], K[1, 2] = 240.0, 135.0 - 46
Q, _ = torch.linalg.qr(torch.randn(3, 3))
E = torch.eye(4)
E[:3, :3] = Q
E[:3, 3] = torch.randn(3)
lidar2img = (K @ E)[None, None]

logits = torch.randn(1, D, H, W) * 3
prob = logits.softmax(1)
bins = base.bins[None, :, None, None]
mu = (prob * bins).sum(1)
var = (prob * (bins - mu[:, None]) ** 2).sum(1)

mean_ref, cov_ref = base.pred_depth(lidar2img, logits)

# GaussianLSS scales cov by error_tolerance^2/9, so sigma = sqrt(var) * 0.5 / 3.
mean, cov = ours.lift(lidar2img, mu, var.sqrt() * 0.5 / 3)

print('max |mean diff| (m):', (mean - mean_ref).abs().max().item())
print('max |cov diff|     :', (cov - cov_ref).abs().max().item(), ' max |cov|:', cov_ref.abs().max().item())
assert (mean - mean_ref).abs().max() < 1e-2
assert (cov - cov_ref).abs().max() < 1e-2 * cov_ref.abs().max()
print('OK')
