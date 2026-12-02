#!/usr/bin/env python
"""Export the CARLA sedan BEVDepth to static ONNX graphs for the Orin timing runs (workstation, CPU).

Runs in the robogeo-repro:1 container (env bevdepth-b200, torch legacy ONNX exporter, opset 13):
  bd_img.onnx      6x3x256x704 -> 6x192x16x44   image backbone (ResNet-50) + image neck + depth network
                   (112 depth-bin logits + 80 context channels per camera)
  bd_img_b3.onnx   the same for 3 cameras (3 + 3 cameras over two DLA cores)
  bd_head.onnx     1xCx128x128 BEV feature -> detection head outputs (BEV backbone + neck + CenterPoint head)
Not exported: voxel pooling (a custom CUDA op, between the two graphs).
Timing-only changes: the depth network's deformable conv (mmcv DCN, no TensorRT/DLA layer) is replaced by a
plain 3x3 conv with the same weights and groups; the camera-aware MLP sees one fixed rig (the first val
sample), so its SE gates fold to constants.
  python export_bevdepth.py <out dir>
"""
import copy
import sys
from pathlib import Path

import torch
from torch import nn

from bevdepth.exps.nuscenes.base_exp import backbone_conf
from bevdepth.exps.nuscenes.carla.carla_base import CarlaBEVDepthBase

CKPT = '/home/hanyan_arch/viewpoint/BEVFormer/BEVDepth/outputs/cts_ckpt_sedan.ckpt'


class ImgDepth(nn.Module):
    def __init__(self, bb, mats, ncam):
        super().__init__()
        self.backbone, self.neck, self.depth_net = bb.img_backbone, bb.img_neck, bb.depth_net
        for k in ('intrin_mats', 'ida_mats', 'sensor2ego_mats'):
            self.register_buffer(k, mats[k][:1, :, :ncam].clone())
        self.register_buffer('bda_mat', mats['bda_mat'][:1].clone())

    def forward(self, img):
        feat = self.neck(self.backbone(img))[0]
        return self.depth_net(feat, dict(intrin_mats=self.intrin_mats, ida_mats=self.ida_mats,
                                         sensor2ego_mats=self.sensor2ego_mats, bda_mat=self.bda_mat))


class Head(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, x):
        return tuple(v for task in self.head(x) for d in task for v in d.values())


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    conf = copy.deepcopy(backbone_conf)
    conf['img_backbone_conf']['init_cfg'] = None
    exp = CarlaBEVDepthBase(batch_size_per_device=1, backbone_conf=conf)
    missing, unexpected = exp.load_state_dict(torch.load(CKPT, map_location='cpu')['state_dict'], strict=False)
    print('missing', len(missing), 'unexpected', len(unexpected), flush=True)
    model = exp.model.eval()
    loader = exp.val_dataloader()
    imgs, mats = loader.collate_fn([loader.dataset[0]])[:2]          # imgs (1, sweeps, 6, 3, 256, 704)
    dcn = model.backbone.depth_net.depth_conv[4]
    conv = nn.Conv2d(dcn.in_channels, dcn.out_channels, 3, padding=1, groups=dcn.groups, bias=False)
    conv.weight.data.copy_(dcn.weight.data)
    model.backbone.depth_net.depth_conv[4] = conv
    kw = dict(opset_version=13, do_constant_folding=True, dynamo=False)
    with torch.no_grad():
        for name, ncam in (('bd_img', 6), ('bd_img_b3', 3)):
            if (out / f'{name}.onnx').exists():
                continue
            m, x = ImgDepth(model.backbone, mats, ncam).eval(), imgs[0, 0, :ncam].contiguous()
            y = m(x)
            torch.onnx.export(m, x, str(out / f'{name}.onnx'), input_names=['img'], output_names=['depth_context'], **kw)
            print(name, tuple(x.shape), '->', tuple(y.shape), flush=True)
        h = Head(model.head).eval()
        c = next(p for p in model.head.parameters() if p.dim() == 4 and p.shape[-1] == 7).shape[1]   # stem conv
        x = torch.randn(1, c, 128, 128)
        ys = h(x)
        torch.onnx.export(h, x, str(out / 'bd_head.onnx'), input_names=['bev'],
                          output_names=[f'out{i}' for i in range(len(ys))], **kw)
        print('bd_head', tuple(x.shape), '->', len(ys), 'outputs', flush=True)


if __name__ == '__main__':
    main()
