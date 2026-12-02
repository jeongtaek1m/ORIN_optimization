#!/usr/bin/env python3
"""Timing-only, DLA-friendly variants of the LSS ONNX graphs (workstation, CPU; needs onnx, onnxruntime, numpy).

Writes into the kit:
  onnx/camenc_avgpoolchain_hp_op13_sim.onnx     camenc_avgpoolchain with its bilinear Resize switched from
                                                align_corners to half_pixel (the only bilinear mode the DLA accepts)
  onnx/camenc_avgpoolchain_hp_b3_op13_sim.onnx  the same with batch 3 (3+3 cameras over DLA0 and DLA1)
  onnx/bevenc_hp_op13_sim.onnx                  bevenc with both bilinear Resizes switched to half_pixel
  tools/export_reports/dla_variants_report.json checker results and onnxruntime comparisons

half_pixel is NOT numerically equivalent to align_corners. The weights were trained with align_corners, so these
graphs are only for timing and DLA placement until the model is fine-tuned with half_pixel upsampling.

usage: CUDA_VISIBLE_DEVICES="" python tools/make_dla_variants.py [--kit /home/user/orin_kit]
"""
import argparse
import copy
import hashlib
import json
import os

import numpy as np
import onnx
import onnxruntime as ort


def to_half_pixel(model):
    m = copy.deepcopy(model)
    changed = []
    for nd in m.graph.node:
        if nd.op_type != "Resize":
            continue
        attrs = {a.name: a for a in nd.attribute}
        mode = attrs["mode"].s if "mode" in attrs else b"nearest"
        ctm = attrs["coordinate_transformation_mode"].s if "coordinate_transformation_mode" in attrs else b"half_pixel"
        if mode == b"linear" and ctm == b"align_corners":
            attrs["coordinate_transformation_mode"].s = b"half_pixel"
            changed.append(nd.name)
    return m, changed


def with_batch(model, b):
    m = copy.deepcopy(model)
    for v in list(m.graph.input) + list(m.graph.output):
        v.type.tensor_type.shape.dim[0].dim_value = b
    del m.graph.value_info[:]
    return onnx.shape_inference.infer_shapes(m, strict_mode=True)


def shapes(vs):
    return {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in vs}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--kit", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    a = ap.parse_args()
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 8, 1

    def run(m, feeds):
        return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"]).run(None, feeds)[0]

    def save(m, name):
        onnx.checker.check_model(m, full_check=True)
        path = os.path.join(a.kit, "onnx", name)
        onnx.save(m, path)
        with open(path, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        return dict(file="onnx/" + name, bytes=os.path.getsize(path), md5=md5, checker="ok (full_check=True)",
                    inputs=shapes(m.graph.input), outputs=shapes(m.graph.output))

    rng = np.random.default_rng(7)
    rep = dict(note="half_pixel != align_corners numerically: timing/placement only until fine-tuned",
               onnx=onnx.__version__, onnxruntime=ort.__version__, input="standard normal, seed 7")

    src = onnx.load(os.path.join(a.kit, "onnx", "camenc_avgpoolchain_op13_sim.onnx"))
    hp, changed = to_half_pixel(src)
    x6 = rng.standard_normal((6, 3, 224, 480)).astype(np.float32)
    y_src, y_hp = run(src, {"images": x6}), run(hp, {"images": x6})
    r = save(hp, "camenc_avgpoolchain_hp_op13_sim.onnx")
    r.update(source="onnx/camenc_avgpoolchain_op13_sim.onnx", resize_changed=changed,
             out_abs_max_source=float(np.abs(y_src).max()),
             max_abs_diff_vs_source=float(np.abs(y_hp - y_src).max()),
             mean_abs_diff_vs_source=float(np.abs(y_hp - y_src).mean()))
    rep["camenc_avgpoolchain_hp"] = r

    hp3 = with_batch(hp, 3)
    y3 = run(hp3, {"images": x6[:3]})
    r = save(hp3, "camenc_avgpoolchain_hp_b3_op13_sim.onnx")
    r.update(source="camenc_avgpoolchain_hp, batch dim set to 3",
             max_abs_diff_vs_first3_of_b6=float(np.abs(y3 - y_hp[:3]).max()))
    rep["camenc_avgpoolchain_hp_b3"] = r

    src = onnx.load(os.path.join(a.kit, "onnx", "bevenc_op13_sim.onnx"))
    hp, changed = to_half_pixel(src)
    xb = rng.standard_normal((1, 64, 200, 200)).astype(np.float32)
    y_src, y_hp = run(src, {"bev_feat": xb}), run(hp, {"bev_feat": xb})
    r = save(hp, "bevenc_hp_op13_sim.onnx")
    r.update(source="onnx/bevenc_op13_sim.onnx", resize_changed=changed,
             out_abs_max_source=float(np.abs(y_src).max()),
             max_abs_diff_vs_source=float(np.abs(y_hp - y_src).max()),
             mean_abs_diff_vs_source=float(np.abs(y_hp - y_src).mean()))
    rep["bevenc_hp"] = r

    out = os.path.join(a.kit, "tools", "export_reports", "dla_variants_report.json")
    with open(out, "w") as f:
        json.dump(rep, f, indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
