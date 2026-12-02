"""Measure the relative Gaussian width the original GaussianLSS checkpoint renders with.

alpha = sigma_eff / mu, where mu and Var are the mean and variance of its depth bins and
sigma_eff = sqrt(Var) * error_tolerance / 3 (the scale applied to its covariance).
Only images are used, no labels. Statistics cover the cells that pass the opacity filter.
"""
import json

import hydra
import numpy as np
import torch

from bevunify.common import load_backbone, setup_config, setup_experiment
from bevunify.eval import CONFIG_NAME, CONFIG_PATH

N_BATCHES = 40
DIST_BINS = [1, 10, 20, 30, 40, 61]


@hydra.main(version_base='1.3', config_path=CONFIG_PATH, config_name=CONFIG_NAME)
@torch.no_grad()
def main(cfg):
    torch.cuda.set_per_process_memory_fraction(0.25)
    setup_config(cfg)
    module, data, _ = setup_experiment(cfg)
    model = load_backbone(cfg.ckpt, backbone=module.backbone).eval().cuda()
    data.setup('validate')

    mus, alphas, weights = [], [], []
    loader = data.val_dataloader()
    step = max(1, len(loader) // N_BATCHES)
    for i, batch in enumerate(loader):
        if i % step:
            continue
        image = batch['image'].cuda().flatten(0, 1)
        features = model.backbone(model.norm(image))
        _, depth, opacity = model.neck(features)
        prob = depth.softmax(1)
        bins = model.bins[None, :, None, None]
        mu = (prob * bins).sum(1)
        var = (prob * (bins - mu[:, None]) ** 2).sum(1)
        sigma = var.sqrt() * model.error_tolerance / 3
        keep = opacity[:, 0] > model.gs_render.threshold
        mus.append(mu[keep].cpu())
        alphas.append((sigma / mu)[keep].cpu())
        weights.append(opacity[:, 0][keep].cpu())

    mu, alpha, w = (torch.cat(x).numpy() for x in (mus, alphas, weights))
    order = np.argsort(alpha)
    cum = np.cumsum(w[order]) / w.sum()
    res = dict(n_cells=int(len(alpha)), alpha_median=float(np.median(alpha)),
               alpha_opacity_weighted_median=float(alpha[order][np.searchsorted(cum, 0.5)]),
               alpha_p10_p90=[float(x) for x in np.percentile(alpha, [10, 90])], by_depth={})
    for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
        m = (mu >= lo) & (mu < hi)
        if m.any():
            res['by_depth'][f'{lo}-{hi}'] = dict(frac=float(m.mean()), alpha_median=float(np.median(alpha[m])))
    print('ALPHA ' + json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
