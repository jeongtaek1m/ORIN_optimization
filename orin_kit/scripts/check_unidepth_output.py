#!/usr/bin/env python3
"""E1 output check: compare a TensorRT UniDepthV2 output with the FP32 PyTorch reference depth.

Inputs
  --trt-json  the file written by `trtexec --exportOutput=<file>`:
              [ { "name" : "pts_3d", "dimensions" : "6x3x378x658", "values" : [ ... ] }, ... ]
  --ref       ref/<model>_depth_img0.f32: raw little-endian float32, H*W values = z (pts_3d channel 2) of
              image 0 from the unpatched PyTorch model on CPU (tools/export_unidepth_b6.py).
The kit's batch-6 inputs are one real image repeated 6 times, so every batch entry is compared with the same
reference. Stdlib only, so it runs on a stock JetPack python3.

Verdict (heuristic thresholds) on the pixels whose reference depth lies in [--min-depth, --max-depth] (default
1-60 m; the LSS depth bins span 4-44 m). Sky and far background (14-15 % of the kit's reference pixels are beyond
60 m) only appear in the *_all statistics:
  OK     median relative depth error < 1 % and < 1 % of pixels off by more than 5 %, no NaN/Inf anywhere
  WRONG  median relative error > 5 %, or any NaN/Inf: the engine is mis-compiled and its E1 timing is invalid
  CHECK  anything in between: an accuracy flag only; the timing is still valid
For scale: TensorRT 10.3 FP16 UniDepthV2 engines on AGX Orin matched FP32 within a 0.05-0.49 % median relative
depth difference (arXiv 2610.27199, Sec. 6.5). A mis-compiled attention gives errors of tens of percent.
--save-depth writes image 0's depth from the engine (H*W little-endian float32) for offline comparison.
Exit code: 0 OK, 3 CHECK, 4 WRONG, 2 bad input.

usage: check_unidepth_output.py --trt-json logs/check/X.output.json --ref ref/X_depth_img0.f32 [--out X.json]
                                [--save-depth logs/check/X.depth_img0.f32]
"""
import argparse
import array
import json
import math
import re
import sys


def load_trt_json(path):
    with open(path) as f:
        text = f.read()
    try:
        return json.loads(text)
    except ValueError:
        # C++ streams print non-finite floats as nan / -nan / inf, which is not JSON
        text = re.sub(r"(?<![\w\"])-?nan(?![\w\"])", "NaN", text)
        text = re.sub(r"(?<![\w\"])(-?)inf(?![\w\"])", r"\1Infinity", text)
        return json.loads(text)


def quantile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    return sorted_vals[min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))]


def stats(pairs):
    absd = [abs(x - r) for x, r in pairs]
    rel = sorted(abs(x - r) / max(abs(r), 1e-3) for x, r in pairs)
    n = max(len(rel), 1)
    return dict(n_px=len(rel), max_abs_m=max(absd) if absd else float("nan"), mean_abs_m=sum(absd) / n,
                median_rel=quantile(rel, 0.5), p99_rel=quantile(rel, 0.99),
                frac_rel_gt_1pct=sum(1 for r in rel if r > 0.01) / n,
                frac_rel_gt_5pct=sum(1 for r in rel if r > 0.05) / n)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--trt-json", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out")
    ap.add_argument("--save-depth", help="write image 0's engine depth here (H*W float32)")
    ap.add_argument("--output-name", default="pts_3d")
    ap.add_argument("--channel", type=int, default=2, help="depth channel of pts_3d (z)")
    ap.add_argument("--min-depth", type=float, default=1.0, help="verdict range, reference depth in m")
    ap.add_argument("--max-depth", type=float, default=60.0, help="verdict range, reference depth in m")
    a = ap.parse_args(argv)

    outputs = load_trt_json(a.trt_json)
    out = next((o for o in outputs if o.get("name") == a.output_name), None)
    if out is None:
        print("output %r not found; names: %s" % (a.output_name, [o.get("name") for o in outputs]), file=sys.stderr)
        return 2
    dims = [int(x) for x in str(out["dimensions"]).lower().split("x")]
    vals = out["values"]
    if len(dims) != 4 or len(vals) != dims[0] * dims[1] * dims[2] * dims[3]:
        print("unexpected dimensions %s for %d values" % (out["dimensions"], len(vals)), file=sys.stderr)
        return 2
    B, C, H, W = dims
    ref = array.array("f")
    with open(a.ref, "rb") as f:
        ref.frombytes(f.read())
    if sys.byteorder != "little":
        ref.byteswap()
    if len(ref) != H * W:
        print("reference has %d values, expected H*W = %d" % (len(ref), H * W), file=sys.stderr)
        return 2
    in_range = [a.min_depth <= r <= a.max_depth for r in ref]
    if not any(in_range):
        print("no reference pixel within %g-%g m" % (a.min_depth, a.max_depth), file=sys.stderr)
        return 2

    per_image = []
    for b in range(B):
        base = (b * C + a.channel) * H * W
        d = vals[base:base + H * W]
        if b == 0 and a.save_depth:
            img = array.array("f", (float(x) for x in d))
            if sys.byteorder != "little":
                img.byteswap()
            with open(a.save_depth, "wb") as f:
                f.write(img.tobytes())
        finite = [math.isfinite(x) for x in d]
        s = stats([(x, r) for x, r, ok, m in zip(d, ref, finite, in_range) if ok and m])
        s_all = stats([(x, r) for x, r, ok in zip(d, ref, finite) if ok])
        s.update(("%s_all" % k, v) for k, v in s_all.items())
        per_image.append(dict(image=b, nonfinite=len(d) - sum(finite), **s))

    worst = lambda k: max(s[k] for s in per_image)  # noqa: E731
    worst_med, worst_gt5 = worst("median_rel"), worst("frac_rel_gt_5pct")
    nonfinite = sum(s["nonfinite"] for s in per_image)
    if nonfinite or not worst_med <= 0.05:
        verdict = "WRONG"
    elif worst_med < 0.01 and worst_gt5 < 0.01:
        verdict = "OK"
    else:
        verdict = "CHECK"
    res = dict(verdict=verdict, output=a.output_name, dims=dims, ref=a.ref, nonfinite=nonfinite,
               depth_range_m=[a.min_depth, a.max_depth], n_px_in_range=per_image[0]["n_px"], n_px=H * W,
               worst_median_rel=worst_med, worst_p99_rel=worst("p99_rel"), worst_frac_rel_gt_5pct=worst_gt5,
               max_abs_m=worst("max_abs_m"), worst_median_rel_all=worst("median_rel_all"),
               worst_p99_rel_all=worst("p99_rel_all"), worst_frac_rel_gt_5pct_all=worst("frac_rel_gt_5pct_all"),
               max_abs_m_all=worst("max_abs_m_all"), saved_depth=a.save_depth, per_image=per_image)
    print("%s  (%g-%g m, %d px) median rel %.3g%%  p99 rel %.3g%%  >5%%: %.3g%% of px  max abs %.3g m  "
          "non-finite %d | all px: median rel %.3g%%  >5%%: %.3g%%"
          % (verdict, a.min_depth, a.max_depth, res["n_px_in_range"], 100 * worst_med, 100 * res["worst_p99_rel"],
             100 * worst_gt5, res["max_abs_m"], nonfinite, 100 * res["worst_median_rel_all"],
             100 * res["worst_frac_rel_gt_5pct_all"]))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return {"OK": 0, "CHECK": 3, "WRONG": 4}[verdict]


if __name__ == "__main__":
    sys.exit(main())
