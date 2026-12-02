#!/usr/bin/env python3
"""Self-tests for scripts/parse_results.py and scripts/check_unidepth_output.py on SYNTHETIC fixtures.

fixtures/logs/ holds hand-written, trtexec/tegrastats-style log snippets with made-up numbers. They exist only
to test the parsers; they are NOT measurements. Run:  python3 fixtures/run_tests.py
"""
import array
import csv
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(KIT, "scripts"))
import parse_results  # noqa: E402


def close(a, b, tol=1e-6):
    return a is not None and abs(a - b) <= tol * max(1.0, abs(b))


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_parse_results():
    with tempfile.TemporaryDirectory() as out:
        data, frames = parse_results.main(["--logs", os.path.join(HERE, "logs"), "--out", out])
        b = data["builds"]
        r = b["camenc_apc__dla0_int8"]
        check(r["status"] == "PASSED" and r["trt"] == "10.3.0", r)
        check(r["dla_subgraphs"] == 2 and r["gpu_layers"] == 1 and r["gpu_layer_types"] == "RESIZE:1", r)
        check(r["fallback_msgs"] == 1 and r["engine_layers"] == 5 and r["reformat_layers"] == 2, r)
        check(close(r["build_s"], 100.0), r)
        r = b["camenc__dla0_int8"]
        check(r["dla_subgraphs"] == 3 and r["gpu_layers"] == 3 and r["gpu_layer_types"] == "REDUCE:2 RESIZE:1", r)
        check(r["subgraph_limit_msgs"] == 1 and r["fallback_msgs"] == 2, r)
        r = b["camenc_apc_hp__dla0_int8"]  # known-issue-4349663 message + reworded subgraph-limit message
        check(r["dla_subgraphs"] == 1 and r["gpu_layers"] == 1 and r["gpu_layer_types"] == "CONVOLUTION:1", r)
        check(r["dla_compile_fail_msgs"] == 1 and r["subgraph_limit_msgs"] == 1 and r["fallback_msgs"] == 0, r)
        check(b["ud_l378__gpu_fp16"]["status"] == "FAILED", "failed build not detected")
        check(b["ud_s378__gpu_fp16"]["dla_subgraphs"] is None, "GPU engine must have no DLA placement count")

        r = data["bench"]["ud_s378__gpu_fp16"]
        g, lat = r["gpu"], r["latency"]
        check(close(g["median"], 100.0) and close(g["mean"], 100.5) and close(g["p99"], 103.0), g)
        check(close(lat["median"], 100.2) and close(r["throughput_qps"], 10.0), r)
        check(close(r["cov_pct"], 1.5) and r["queries"] == 200, r)
        t = r["tegra"]
        check(t["samples"] == 2 and t["window_filtered"], "tegrastats window filter: %s" % t)
        check(close(t["gr3d_util_pct"], 99.0) and close(t["emc_util_pct"], 50.0) and t["emc_mhz"] == 3199, t)
        check(close(t["emc_gbps_approx"], 0.5 * 3199e6 * 64 / 1e9), t)
        check(close(t["mw_VDD_GPU_SOC"], 20000.0) and close(t["tj_max_c"], 56.25) and t["nvdla0_active_pct"] == 0.0, t)
        check(data["bench"]["camenc__dla0_fp16"]["status"] == "INCOMPLETE", "incomplete log not detected")
        t = data["bench"]["camenc_apc_hp__gpu_int8"]["tegra"]  # clocks disagree -> unfiltered fallback; '@[MHz]' EMC
        check(t["samples"] == 2 and t["window_filtered"] == "fallback_unfiltered", t)
        check(t["emc_mhz"] == 3199 and close(t["emc_util_pct"], 30.0), t)

        pair = data["conc"]["pair__ud_s378__gpu_fp16+camenc_apc__dla0_int8"]
        t = pair["runs"]["camenc_apc__dla0_int8"]["tegra"]
        check(t["samples"] == 3 and close(t["nvdla0_active_pct"], 200.0 / 3) and t["nvdla0_mhz"] == 1600, t)

        f = {x["kind"]: x for x in frames}
        p = f["pair"]
        check(close(p["serial_gpu_only_ms"], 105.0) and close(p["serial_no_overlap_ms"], 130.0), p)
        check(close(p["parallel_ms"], 115.0) and close(p["speedup_vs_serial_gpu"], 105.0 / 115.0), p)
        check(close(p["frame_serial_gpu_only_ms"], 115.5) and close(p["frame_parallel_ms"], 125.5), p)
        check(close(p["unidepth_slowdown"], 1.15) and close(p["camenc_dla_slowdown"], 1.2) and p["overlap"] == "ok", p)
        tr = f["trio"]
        check(close(tr["parallel_ms"], 125.0) and close(tr["pipelined_period_ms"], 125.0), tr)
        # the serial baseline uses BevEncode GPU FP16 in every row (10 ms here), as for pairs
        check(close(tr["frame_parallel_ms"], 170.5) and close(tr["frame_serial_gpu_only_ms"], 115.5), tr)
        check(tr["overlap"] == "bg_ended_early ok", tr)
        sp = f["split"]  # UniDepth 112 || max(19, 21); alone: UD 100, b3 16/17, CamEncode GPU (batch 6) 5
        check(sp["camenc_gpu"] == "camenc_apc_hp__gpu_int8" and close(sp["camenc_dla_alone_ms"], 17.0), sp)
        check(close(sp["camenc_dla_concurrent_ms"], 21.0) and close(sp["parallel_ms"], 112.0), sp)
        check(close(sp["serial_gpu_only_ms"], 105.0) and close(sp["serial_no_overlap_ms"], 117.0), sp)
        check(close(sp["frame_parallel_ms"], 122.5) and sp["pipelined_period_ms"] is None, sp)
        check("load" not in f, "load groups must not produce frame rows")
        check(parse_results.gpu_twin("camenc_apc_hp_b3__dla1_int8") == "camenc_apc_hp__gpu_int8", "gpu_twin b3")
        check(parse_results.gpu_twin("camenc_apc_hp_io16__dla0_fp16") == "camenc_apc_hp__gpu_fp16", "gpu_twin io16")
        check(parse_results.gpu_twin("camenc__dla0_int8") == "camenc__gpu_int8", "gpu_twin")
        lim = parse_results.SUBGRAPH_LIMIT
        check(lim.search("[W] [TRT] DLA supports only 16 subgraphs per DLA core. Switching to GPU for layer x"), "lim")
        check(not lim.search("[V] [TRT] found 3 subgraphs"), "subgraph-limit regex too loose")

        env = data["env"]
        check(env.get("module_guess") == "64GB" and env.get("nvidia-jetpack") == "6.2+fixture", env)
        check(data["checks"]["ud_s378__gpu_fp16"]["verdict"] == "OK", data["checks"])

        md = open(os.path.join(out, "results.md")).read()
        for needle in ("Frame latency", "camenc__dla0_fp16: INCOMPLETE", "ud_l378__gpu_fp16: FAILED", "REDUCE:2 RESIZE:1",
                       "DLA compile-fail msgs", "load__bevenc__gpu_fp16+camenc_apc_hp__dla0_int8"):
            check(needle in md, "results.md lacks %r" % needle)
        with open(os.path.join(out, "results.csv")) as fh:
            rows = list(csv.DictReader(fh))
        check(len(rows) == 5 + 12 + 10, "results.csv rows: %d" % len(rows))  # builds + benches + concurrent runs
        with open(os.path.join(out, "frame_latency.csv")) as fh:
            check(len(list(csv.DictReader(fh))) == 3, "frame_latency.csv rows")  # pair, trio, split (not load)
    print("parse_results.py: OK")


def write_case(d, name, ref, z_vals, raw_tokens=None):
    """trtexec --exportOutput style JSON for a 6x3x2x3 pts_3d (+ a confidence output)."""
    B, C, H, W = 6, 3, 2, 3
    vals = []
    for _ in range(B):
        vals += [0.0] * (H * W) + [0.0] * (H * W) + list(z_vals)
    tokens = [repr(v) for v in vals]
    if raw_tokens:  # e.g. {index: "nan"} to mimic C++ stream output of non-finite values
        for i, tok in raw_tokens.items():
            tokens[i] = tok
    text = ('[\n  { "name" : "pts_3d"\n  , "dimensions" : "%dx%dx%dx%d"\n  , "values" : [ %s ]\n  }\n'
            ', { "name" : "confidence"\n  , "dimensions" : "6x1x2x3"\n  , "values" : [ %s ]\n  }\n]\n'
            % (B, C, H, W, ", ".join(tokens), ", ".join(["1"] * 36)))
    path = os.path.join(d, name + ".json")
    with open(path, "w") as f:
        f.write(text)
    return path


def test_check_unidepth_output():
    script = os.path.join(KIT, "scripts", "check_unidepth_output.py")
    ref = [5.0, 10.0, 20.0, 30.0, 40.0, 600.0]
    with tempfile.TemporaryDirectory() as d:
        ref_path = os.path.join(d, "ref.f32")
        with open(ref_path, "wb") as f:
            a = array.array("f", ref)
            if sys.byteorder != "little":
                a.byteswap()
            f.write(a.tobytes())
        far = [r * 1.002 for r in ref[:-1]] + [ref[-1] * 1.5]  # only the 600 m (sky) pixel is off, by 50 %
        cases = [("ok", [r * 1.002 for r in ref], None, 0, "OK"),
                 ("check", [r * 1.03 for r in ref], None, 3, "CHECK"),
                 ("wrong", [r * 1.2 for r in ref], None, 4, "WRONG"),
                 ("far", far, None, 0, "OK"),  # verdict uses 1-60 m pixels only
                 ("nan", [r * 1.002 for r in ref], {2 * 6 + 1: "-nan"}, 4, "WRONG")]
        res = {}
        for name, z, raw, want_rc, want in cases:
            js = write_case(d, name, ref, z, raw)
            out = os.path.join(d, name + ".result.json")
            depth = os.path.join(d, name + ".depth_img0.f32")
            rc = subprocess.call([sys.executable, script, "--trt-json", js, "--ref", ref_path, "--out", out,
                                  "--save-depth", depth], stdout=subprocess.DEVNULL)
            res[name] = json.load(open(out))
            check(rc == want_rc and res[name]["verdict"] == want, "%s: rc=%d verdict=%s" % (name, rc, res[name]["verdict"]))
        check(res["nan"]["nonfinite"] == 1, "nan case: %s" % res["nan"]["nonfinite"])  # one "-nan" token in image 0
        check(res["far"]["n_px_in_range"] == 5 and close(res["far"]["worst_frac_rel_gt_5pct_all"], 1 / 6.0), res["far"])
        saved = array.array("f")
        with open(os.path.join(d, "far.depth_img0.f32"), "rb") as f:
            saved.frombytes(f.read())
        if sys.byteorder != "little":
            saved.byteswap()
        check(len(saved) == 6 and all(close(x, y, 1e-6) for x, y in zip(saved, far)), "saved depth: %s" % list(saved))
    print("check_unidepth_output.py: OK")


if __name__ == "__main__":
    test_parse_results()
    test_check_unidepth_output()
    print("all fixture tests passed (synthetic data only)")
