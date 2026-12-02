#!/usr/bin/env python
"""Export UniDepthV2 (camera-conditioned) to a static-batch-6, opset-17 ONNX for TensorRT, and validate it.

Workstation-side provenance script for onnx/unidepthv2_*_b6.onnx. It is NOT run on the Orin.
Environment used: hugsim pixi env (python 3.11, torch 2.4.1, unidepth) plus a --system-site-packages venv
with onnx 1.17.0, onnxruntime 1.20.1, onnxsim 0.4.36. CPU only.

Differences from the official exporter (unidepth/models/unidepthv2/export.py, UniDepthV2ONNXcam, opset 14):
 1. opset 17, so LayerNorm becomes a native LayerNormalization node (TensorRT runs it in FP32). The opset-14
    decomposition (ReduceMean/Pow/Sqrt) overflows in FP16 for ViT-B/L.
 2. DepthHead.embed_rays resizes the ray map with flat_interpolate(antialias=True). torch.onnx writes that
    jit-scripted call as a plain bilinear Resize without a warning (1.5-1.9 m max depth error). Here it is
    exported as two constant MatMuls that reproduce the antialiased resize.
 3. F.scaled_dot_product_attention is exported as softmax((q * s) @ k^T) @ v. torch.onnx writes SDPA as
    (q * sqrt(s)) @ (k^T * sqrt(s)), a pattern TensorRT <= 10.7 mis-fuses into wrong outputs
    (NVIDIA/TensorRT#4333; JetPack 6.1/6.2 ship TensorRT 10.3).
 4. Exported with a dynamic batch axis, then simplified with onnxsim at a fixed batch of 6. A static-batch
    export types part of the decoder as DOUBLE (and fails the checker at opset 17).
Inputs/outputs keep the official names: rgbs, rays -> pts_3d, confidence, intrinsics.

Validation: onnx.checker (full_check) and onnxruntime (CPU EP) vs the unpatched PyTorch module (what infer()
runs) on one real image replicated to batch 6. Also writes the raw inputs and the FP32 reference depth used
on the Orin by scripts/check_unidepth_output.py.

usage: python export_unidepth_b6.py --backbone vits [--pixels 110000] --work DIR --kit DIR
"""
import argparse
import contextlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2.functional as TF
from PIL import Image

torch.set_num_threads(8)

import onnx
import onnxruntime as ort
from onnx import TensorProto
from onnxsim import simplify

import unidepth.models.unidepthv2.decoder as ud_decoder
from unidepth.models import UniDepthV2
from unidepth.models.unidepthv2.export import UniDepthV2ONNXcam
from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor
from unidepth.utils.camera import BatchCamera, Pinhole
from unidepth.utils.constants import IMAGENET_DATASET_MEAN, IMAGENET_DATASET_STD

IMG = Path("/data1/RoboGeo/carla_geobev/sweeps/RGB-CAM_FRONT/"
           "SimBEV-scene-0000-frame-0010-RGB-subcompact__CAM_FRONT.jpg")
K_LIST = [[953.4029, 0.0, 800.0], [0.0, 953.4029, 450.0], [0.0, 0.0, 1.0]]
REPO = {b: f"lpiccinelli/unidepth-v2-{b}14" for b in ("vits", "vitb", "vitl")}
BATCH = 6
IN_NAMES = ["rgbs", "rays"]
OUT_NAMES = ["pts_3d", "confidence", "intrinsics"]


def fresh_K():
    return torch.tensor(K_LIST, dtype=torch.float32)[None]  # infer() edits K in place


def load_ref(backbone, pixels):
    m = UniDepthV2.from_pretrained(REPO[backbone]).eval()
    m.resolution_level = 0
    if pixels:  # level 0 of [P, P] targets exactly P pixels (as in the prior-quality study)
        m.shape_constraints["pixels_min"] = pixels
        m.shape_constraints["pixels_max"] = pixels
    return m


def build_onnx_module(backbone, ref):
    from huggingface_hub import hf_hub_download
    cfg = json.load(open(hf_hub_download(REPO[backbone], "config.json")))
    cfg["training"]["export"] = True  # what export.py sets: plain attention instead of xFormers
    m = UniDepthV2ONNXcam(cfg).eval()
    m.load_state_dict(ref.state_dict(), strict=True)
    return m


def preprocess(model, rgb_u8, K):
    """UniDepthV2.infer() preprocessing (pinhole K path): normalized+resized rgb, GT unit rays, meta."""
    ratio_bounds = model.shape_constraints["ratio_bounds"]
    pb = [model.shape_constraints["pixels_min"], model.shape_constraints["pixels_max"]]
    interval = (pb[1] - pb[0]) / 10
    pb = (model.resolution_level * interval + pb[0], (model.resolution_level + 1) * interval + pb[0])
    B, _, H, W = rgb_u8.shape
    camera = BatchCamera.from_camera(Pinhole(K=K))
    paddings, (pH, pW) = get_paddings((H, W), ratio_bounds)
    pl, pr, pt, pbm = paddings
    resize_factor, (nH, nW) = get_resize_factor((pH, pW), pb)
    rgb = TF.normalize(rgb_u8.float() / 255.0, mean=IMAGENET_DATASET_MEAN, std=IMAGENET_DATASET_STD)
    rgb = F.pad(rgb, (pl, pr, pt, pbm), value=0.0)
    rgb = F.interpolate(rgb, size=(nH, nW), mode="bilinear", align_corners=False)
    camera = camera.crop(left=-pl, top=-pt, right=-pr, bottom=-pbm)
    camera = camera.resize(resize_factor)
    rays = camera.get_rays(shapes=(B, nH, nW))
    meta = dict(paddings=paddings, padded=(pH, pW), resize_factor=resize_factor, net_hw=(nH, nW))
    return rgb.contiguous(), rays.contiguous(), meta


def postprocess_depth(depth_lr, meta):
    """infer()'s postprocess on the depth channel: bilinear to the padded size, then unpad."""
    pH, pW = meta["padded"]
    t = F.interpolate(depth_lr, size=(pH, pW), mode="bilinear", align_corners=False)
    pl, pr, pt, pb = meta["paddings"]
    return t[..., pt:pH - pb, pl:pW - pr]


def lss_cell_fn():
    """14x30 LSS cell medians, using the windows of /home/user/robogeo_unidepth/build_cache.py --grid lss."""
    sys.path.insert(0, "/home/user/robogeo_unidepth")
    import build_cache
    build_cache.set_grid("lss")
    idx = build_cache.cell_index("cpu")
    hw = (build_cache.FEAT_H, build_cache.FEAT_W)
    return lambda depth_full: depth_full.flatten(1)[:, idx].median(dim=-1).values.reshape(-1, *hw)


def aa_matrix(n_in, n_out):
    """(n_out, n_in) weights of the 1-D antialiased bilinear resize (the 2-D resize is separable)."""
    eye = torch.eye(n_in).reshape(n_in, 1, 1, n_in)  # basis along the last axis
    return F.interpolate(eye, size=(1, n_out), mode="bilinear", align_corners=False,
                         antialias=True).reshape(n_in, n_out).t().contiguous()


@contextlib.contextmanager
def export_patches(net_hw, counts):
    """Patch 2 (antialiased resize -> constant MatMuls) and patch 3 (explicit attention) while active."""
    nH, nW = net_hw
    fh, fw = nH // 14, nW // 14
    A = {(nH, fh): aa_matrix(nH, fh), (nW, fw): aa_matrix(nW, fw)}  # built outside the trace -> constants
    orig_interp, orig_sdpa = ud_decoder.flat_interpolate, F.scaled_dot_product_attention

    def flat_interpolate_mm(flat, old, new, antialias=True, mode="bilinear"):
        assert antialias and mode == "bilinear"
        old, new = tuple(int(v) for v in old), tuple(int(v) for v in new)  # traced shapes are 0-d tensors
        if old == new:
            return flat
        counts["aa_resize"] += 1
        x = flat.view(flat.shape[0], old[0], old[1], -1).permute(0, 3, 1, 2)  # b c H W
        y = A[(old[0], new[0])] @ x @ A[(old[1], new[1])].t()                  # b c h w
        return y.reshape(flat.shape[0], -1, new[0] * new[1]).permute(0, 2, 1).contiguous()

    def sdpa_explicit(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
        assert dropout_p == 0.0 and not is_causal
        counts["attention"] += 1
        s = float(int(q.shape[-1])) ** -0.5 if scale is None else scale
        attn = (q * s) @ k.transpose(-2, -1)
        if attn_mask is not None:
            attn = attn.masked_fill(~attn_mask, float("-inf")) if attn_mask.dtype == torch.bool else attn + attn_mask
        return attn.softmax(dim=-1) @ v

    ud_decoder.flat_interpolate, F.scaled_dot_product_attention = flat_interpolate_mm, sdpa_explicit
    try:
        yield
    finally:
        ud_decoder.flat_interpolate, F.scaled_dot_product_attention = orig_interp, orig_sdpa


def dims(v):
    return [d.dim_value if d.HasField("dim_value") else d.dim_param for d in v.type.tensor_type.shape.dim]


def graph_report(path):
    onnx.checker.check_model(str(path), full_check=True)
    m = onnx.load(str(path))
    g = m.graph
    inferred = onnx.shape_inference.infer_shapes(m)
    dtypes = Counter(TensorProto.DataType.Name(v.type.tensor_type.elem_type) for v in inferred.graph.value_info)
    prod = {o: n for n in g.node for o in n.output}
    consts = {i.name for i in g.initializer} | {n.output[0] for n in g.node if n.op_type == "Constant"}

    def const_scaled(t):
        n = prod.get(t)
        return n is not None and n.op_type in ("Mul", "Div") and any(x in consts for x in n.input)

    attn = Counter()
    for n in g.node:
        if n.op_type != "Softmax":
            continue
        mm = prod.get(n.input[0])
        while mm is not None and mm.op_type in ("Add", "Where"):  # optional mask
            mm = prod.get(mm.input[0])
        if mm is None or mm.op_type != "MatMul":
            attn["softmax_not_after_matmul"] += 1
            continue
        a, b = (const_scaled(x) for x in mm.input)
        attn["sdpa_pattern_q_and_k_scaled" if a and b else "explicit_q_scaled_only" if a else "other"] += 1
    modes = Counter()
    for n in g.node:
        if n.op_type in ("Resize", "Pad"):
            at = {x.name: onnx.helper.get_attribute_value(x) for x in n.attribute}
            modes[f"{n.op_type}:{at.get('mode', b'').decode()}:"
                  f"{at.get('coordinate_transformation_mode', b'').decode()}"] += 1
    return dict(checker="ok (full_check=True)", opset=[(o.domain, o.version) for o in m.opset_import],
                size_MB=round(path.stat().st_size / 2**20, 1), n_nodes=len(g.node),
                inputs={v.name: dims(v) for v in g.input}, outputs={v.name: dims(v) for v in g.output},
                value_dtypes=dict(dtypes),
                double_initializers=sum(i.data_type == TensorProto.DOUBLE for i in g.initializer),
                op_inventory=dict(Counter(n.op_type for n in g.node).most_common()),
                attention_softmax_patterns=dict(attn), resize_pad_modes=dict(modes))


def diff_stats(a, b):
    d = (a - b).abs()
    return dict(max_abs_m=float(d.max()), mean_abs_m=float(d.mean()),
                max_rel=float((d / b.abs().clamp(min=1e-3)).max()), ref_median_m=float(b.median()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["vits", "vitb", "vitl"])
    ap.add_argument("--pixels", type=int, default=0, help="0 = resolution_level 0 (378x658 for 1600x900)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--work", required=True, type=Path, help="scratch dir for the raw export")
    ap.add_argument("--kit", required=True, type=Path, help="kit root (onnx/, inputs/, ref/)")
    args = ap.parse_args()
    t_start = time.time()
    args.work.mkdir(parents=True, exist_ok=True)

    ref = load_ref(args.backbone, args.pixels)
    mod = build_onnx_module(args.backbone, ref)
    rgb_u8 = torch.from_numpy(np.asarray(Image.open(IMG).convert("RGB"))).permute(2, 0, 1)[None]
    rgb, rays, meta = preprocess(ref, rgb_u8, fresh_K())
    nH, nW = meta["net_hw"]
    tag = f"unidepthv2_{args.backbone}14_{nH}x{nW}_b{BATCH}"
    res = dict(tag=tag, backbone=args.backbone, repo=REPO[args.backbone], pixels_budget=args.pixels or "level0",
               net_input_hw=[nH, nW], resize_factor=meta["resize_factor"], image=str(IMG), K=K_LIST,
               opset=args.opset, batch=BATCH, torch=torch.__version__, onnx=onnx.__version__,
               onnxruntime=ort.__version__)
    print(tag, flush=True)

    # patch self-checks (before export)
    counts = Counter()
    flat = rays.reshape(1, 3, -1).permute(0, 2, 1)
    with export_patches((nH, nW), counts):
        mm = ud_decoder.flat_interpolate(flat, (nH, nW), (nH // 14, nW // 14))
        q, k, v = torch.randn(3, 2, 4, 50, 32).unbind(0)
        explicit = F.scaled_dot_product_attention(q, k, v)
    res["patch_check_aa_matmul_vs_antialias_resize_max_abs"] = float(
        (mm - ud_decoder.flat_interpolate(flat, (nH, nW), (nH // 14, nW // 14))).abs().max())
    res["patch_check_explicit_vs_sdpa_max_abs"] = float((explicit - F.scaled_dot_product_attention(q, k, v)).abs().max())
    assert res["patch_check_aa_matmul_vs_antialias_resize_max_abs"] < 1e-4, res
    assert res["patch_check_explicit_vs_sdpa_max_abs"] < 1e-4, res

    # export (dynamic batch) with both patches, then fix the batch to 6 with onnxsim
    raw = args.work / f"{tag}_dynbatch_raw.onnx"
    final = args.work / f"{tag}.onnx"
    counts = Counter()
    t0 = time.time()
    with export_patches((nH, nW), counts), torch.no_grad():
        torch.onnx.export(mod, (rgb, rays), str(raw), input_names=IN_NAMES, output_names=OUT_NAMES,
                          opset_version=args.opset, dynamic_axes={n: {0: "batch"} for n in IN_NAMES + OUT_NAMES})
    res["export_s"] = round(time.time() - t0, 1)
    res["patched_calls_during_export"] = dict(counts)
    t0 = time.time()
    sim, sim_ok = simplify(onnx.load(str(raw)), overwrite_input_shapes={n: [BATCH, 3, nH, nW] for n in IN_NAMES})
    onnx.save(sim, str(final))
    del sim
    res["onnxsim_s"], res["onnxsim_check"] = round(time.time() - t0, 1), bool(sim_ok)
    res["graph"] = graph_report(final)
    print(json.dumps(res["graph"]["attention_softmax_patterns"]), res["graph"]["inputs"], res["graph"]["outputs"],
          flush=True)

    # PyTorch references (unpatched = the real model) and ORT, one image replicated to batch 6
    rgb6, rays6 = rgb.repeat(BATCH, 1, 1, 1).contiguous(), rays.repeat(BATCH, 1, 1, 1).contiguous()
    with torch.no_grad():
        pts_pt, conf_pt, _ = mod(rgb6, rays6)
        counts = Counter()
        with export_patches((nH, nW), counts):
            pts_patched = mod(rgb, rays)[0]
        depth_infer = ref.infer(rgb_u8, fresh_K())["depth"].float()
    depth_pt = pts_pt[:, 2:3]
    res["torch_patched_vs_unpatched_b1"] = diff_stats(pts_patched[:, 2:3], depth_pt[:1])
    to_cells = lss_cell_fn()
    res["torch_module_vs_infer_fullres_img0"] = diff_stats(postprocess_depth(depth_pt[:1], meta), depth_infer)

    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 8, 1
    sess = ort.InferenceSession(str(final), so, providers=["CPUExecutionProvider"])
    t0 = time.time()
    pts_o, conf_o, intr_o = sess.run(None, {"rgbs": rgb6.numpy(), "rays": rays6.numpy()})
    res["ort_cpu_b6_s"] = round(time.time() - t0, 1)
    res["ort_output_shapes"] = dict(pts_3d=list(pts_o.shape), confidence=list(conf_o.shape),
                                    intrinsics=list(intr_o.shape))
    depth_o = torch.from_numpy(pts_o[:, 2:3])
    res["ort_vs_torch_b6_depth"] = diff_stats(depth_o, depth_pt)
    res["ort_vs_torch_b6_depth"]["per_image_max_abs_m"] = [float(x) for x in (depth_o - depth_pt).abs().amax((1, 2, 3))]
    res["ort_vs_torch_b6_confidence_max_abs"] = float((torch.from_numpy(conf_o) - conf_pt).abs().max())
    res["ort_vs_torch_b6_lss_cells_14x30"] = diff_stats(to_cells(postprocess_depth(depth_o, meta)),
                                                        to_cells(postprocess_depth(depth_pt, meta)))

    # kit files: ONNX, raw float32 inputs (batch 6) and the FP32 reference depth of image 0 (net resolution)
    for sub in ("onnx", "inputs", "ref"):
        (args.kit / sub).mkdir(parents=True, exist_ok=True)
    shutil.copy2(final, args.kit / "onnx" / final.name)
    for name, t in (("rgbs", rgb6), ("rays", rays6)):
        p = args.kit / "inputs" / f"{nH}x{nW}_{name}_b{BATCH}.f32"
        if not p.exists():
            t.numpy().astype("<f4").tofile(p)
    depth_pt[0, 0].numpy().astype("<f4").tofile(args.kit / "ref" / f"{tag}_depth_img0.f32")
    res["kit_files"] = [f"onnx/{final.name}", f"inputs/{nH}x{nW}_rgbs_b{BATCH}.f32",
                        f"inputs/{nH}x{nW}_rays_b{BATCH}.f32", f"ref/{tag}_depth_img0.f32"]
    res["total_s"] = round(time.time() - t_start, 1)
    (args.work / f"{tag}_report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "graph"}, indent=1))


if __name__ == "__main__":
    main()
