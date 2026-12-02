"""Dump BEVDepth's own depth and its training depth label on every 16x44 cell of a full CARLA val set.

Runs inside robogeo-repro:1 (env bevdepth-b200), from the BEVDepth root:
  python dump_own_depth.py <val vehicle: sedan|suv|bus> <ckpt> <out.npz>
The val pkl is the vehicle's own: target images with the target vehicle's calibration.
Label = the training rule: DPT depth -> depth_image_transform (eval resize and crop) -> min of each 16x16 patch
(get_downsampled_gt_depth). EVERY=<n> keeps every n-th frame (smoke test).
"""
import copy
import os
import sys

import numpy as np
import torch

from bevdepth.datasets.carla_det_dataset import decode_carla_depth, depth_image_transform
from bevdepth.datasets.nusc_det_dataset import collate_fn
from bevdepth.exps.nuscenes.base_exp import backbone_conf
from bevdepth.exps.nuscenes.carla.carla_base import CarlaBEVDepthBase

VEH, CKPT, OUT = sys.argv[1:4]
EVERY = int(os.environ.get('EVERY', 1))


class Exp(CarlaBEVDepthBase):
    VEHICLE = VEH


class WithLabel(torch.utils.data.Dataset):
    """ds[i] plus the dense depth label of its six cameras, loaded the way training loads it."""

    def __init__(self, ds, idx):
        self.ds, self.idx, self.cams = ds, idx, ds.ida_aug_conf['cams']

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        _, resize_dims, crop, flip, rotate = self.ds.sample_ida_augmentation()
        files = [self.ds.infos[i]['cam_infos'][c]['filename'] for c in self.cams]
        dense = torch.stack([depth_image_transform(
            decode_carla_depth(os.path.join(self.ds.data_root, f.replace('RGB', 'DPT').replace('.jpg', '.png'))),
            resize_dims, crop, flip, rotate) for f in files])
        return self.ds[i], dense, files


def collate(batch):
    items, dense, files = zip(*batch)
    return collate_fn(list(items))[:2], torch.cat(dense), [f for fs in files for f in fs]


def cell_label(dense):
    """(N,256,704) dense depth -> (N,16,44) metres: patch min with 0 -> 1e5, as get_downsampled_gt_depth."""
    n = dense.shape[0]
    d = dense.view(n, 16, 16, 44, 16).permute(0, 1, 3, 2, 4).reshape(n, 16, 44, 256)
    return torch.where(d == 0.0, torch.full_like(d, 1e5), d).min(-1).values


@torch.no_grad()
def main():
    torch.cuda.set_per_process_memory_fraction(0.2)   # the GPU is shared with another training job
    conf = copy.deepcopy(backbone_conf)
    conf['img_backbone_conf']['init_cfg'] = None      # weights come from the checkpoint (no download)
    exp = Exp(batch_size_per_device=2, backbone_conf=conf)
    missing, unexpected = exp.load_state_dict(torch.load(CKPT, map_location='cpu')['state_dict'], strict=False)
    print('missing', len(missing), 'unexpected', len(unexpected), flush=True)
    model = exp.model.cuda().eval()
    ds = exp.val_dataloader().dataset
    loader = torch.utils.data.DataLoader(WithLabel(ds, list(range(0, len(ds), EVERY))), batch_size=2,
                                         shuffle=False, num_workers=8, collate_fn=collate)
    bins = torch.arange(2.0, 58.0, 0.5).cuda()        # lower edge of each depth bin
    rows = {k: [] for k in ('mode', 'mean', 'label')}
    names = []
    for n, ((imgs, mats), dense, files) in enumerate(loader):
        _, p = model.backbone(imgs.cuda(), {k: v.cuda() for k, v in mats.items()}, is_return_depth=True)
        assert p.shape == (len(files), len(bins), 16, 44), p.shape
        rows['mode'].append(p.argmax(1).to(torch.uint8).cpu().numpy())                 # bin index
        rows['mean'].append((p * bins[None, :, None, None]).sum(1).cpu().numpy())      # expectation over lower edges
        rows['label'].append(cell_label(dense).numpy())
        names += files
        if n % 200 == 0:
            print(f'[dump] {VEH} {len(names) // 6}/{len(loader.dataset)} frames', flush=True)
    np.savez(OUT, files=np.array(names), **{k: np.concatenate(v) for k, v in rows.items()})
    print(f'[dump] saved {len(names)} images to {OUT}', flush=True)


if __name__ == '__main__':
    main()
