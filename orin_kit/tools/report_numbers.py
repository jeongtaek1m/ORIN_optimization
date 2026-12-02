#!/usr/bin/env python3
"""Derived numbers behind the feasibility estimates (stdlib only). Every output is an ESTIMATE, not a measurement.

Inputs and their status:
  MEASURED (cited)  UniDepthV2 S/B/L on Jetson AGX Orin 64GB, MAXN, JetPack 6.2, TensorRT 10.3, FP16, batch 1,
                    median trtexec GPU compute (github.com/nodarhub/orin-depth-benchmark results/speed/new_methods.json,
                    arXiv 2610.27199)
  MEASURED (local)  fvcore MAC counts of the exported graphs (workstation, CPU)
  CITED             co-run slowdown from TensorRT issue #2745 (one report: Orin, TRT 8.4, INT8; cause unconfirmed),
                    effective per-DLA INT8 throughput derived from NVIDIA Deep-Learning-Accelerator-SW numbers
  ASSUMPTION        LSS stage times on the Orin GPU (no measurement exists for this model)
usage: python3 tools/report_numbers.py
"""
import math

tok = lambda h, w: (h // 14) * (w // 14)  # noqa: E731  (patch 14)
T0, T1 = tok(644, 938), tok(1302, 1890)
MEAS = {"S": (42.5029, 279.131), "B": (85.0127, 579.627), "L": (182.0555, 1250.11)}  # ms at 644x938, 1302x1890
GMAC_IMG = {"S": 86.96, "B": 233.35, "L": 627.47}  # fvcore, full model, 378x658, per image
LSS_GMAC = {"camenc": 15.99, "bevenc": 31.26}      # fvcore, per 6-camera frame
CAMENC_GOP = 31.98                                 # 2 x 15.99 GMAC
DLA_EFF_TOPS = (8.35, 3.3)                         # per DLA, INT8: ResNet-50-like, SSD-MobileNetV1-like
CORUN = {"gpu_1dla": 51.05 / 45, "gpu_2dla": 59 / 45, "dla_gpu": 20.78 / 17.68, "dla_gpu_dla": 21.8 / 17.68}
# ASSUMPTIONS (ms, FP16 on the Orin GPU, 6 cameras): ranges, not measurements
CE_GPU, BE_GPU, LIFT = (3.0, 8.0), (5.0, 10.0), 1.0


def ud_frame(v, h, w):
    """(exp-1.34 low, two-term fit mid, linear high) ms per 6-camera frame, batch 1 x 6, no batching gain."""
    a, b = MEAS[v]
    T = tok(h, w)
    c = (b - a * T1 / T0) / (T1 * (T1 - T0))
    b1 = (a - c * T0 ** 2) / T0
    return tuple(6 * x for x in (a * (T / T0) ** 1.34, b1 * T + c * T * T, a * T / T0))


def main():
    print("tokens: 644x938 %d, 1302x1890 %d, 378x658 %d, 252x448 %d, 308x658 %d; pixel ratio 644x938/378x658 = %.2f"
          % (T0, T1, tok(378, 658), tok(252, 448), tok(308, 658), 644 * 938 / (378 * 658)))
    for v, (a, b) in MEAS.items():
        print("%s: measured %.1f / %.1f ms, latency ~ tokens^%.3f" % (v, a, b, math.log(b / a) / math.log(T1 / T0)))
    print("Orin ratio L/S %.2f (644x938), %.2f (1302x1890); B/S %.2f | MAC L/S %.2f, B/S %.2f | CPU forward L/S %.2f"
          % (MEAS["L"][0] / MEAS["S"][0], MEAS["L"][1] / MEAS["S"][1], MEAS["B"][0] / MEAS["S"][0],
             GMAC_IMG["L"] / GMAC_IMG["S"], GMAC_IMG["B"] / GMAC_IMG["S"], 2.38 / 0.39))
    lss = sum(LSS_GMAC.values())
    print("LSS %.2f GMAC/frame (CamEncode %.0f%%, BevEncode %.0f%%)" % (lss, 100 * LSS_GMAC["camenc"] / lss,
                                                                       100 * LSS_GMAC["bevenc"] / lss))
    for v, g in GMAC_IMG.items():
        print("UniDepth %s: %.0f GMAC/frame at 378x658 = %.1fx LSS" % (v, 6 * g, 6 * g / lss))
    print()
    ce_dla = tuple(CAMENC_GOP / t for t in DLA_EFF_TOPS)
    print("CamEncode on one DLA, INT8, fully resident (estimate): %.1f-%.1f ms" % ce_dla)
    print("ASSUMED GPU FP16: CamEncode %g-%g, BevEncode %g-%g, prior+softmax+lift+splat %g ms" % (CE_GPU + BE_GPU + (LIFT,)))
    print("co-run slowdown (#2745): GPU +%.1f%% (1 DLA busy), +%.1f%% (2 DLAs busy); DLA +%.1f%% (GPU busy), "
          "+%.1f%% (GPU + other DLA)" % tuple(100 * (x - 1) for x in CORUN.values()))
    print()
    print("per 6-camera frame, ms | UniDepth low/fit/high | serial GPU-only | parallel (A..B) | best saving | "
          "UD x1.31 (trio worst)")
    for name, v, hw in (("S 378x658", "S", (378, 658)), ("B 378x658", "B", (378, 658)),
                        ("L 378x658", "L", (378, 658)), ("S 252x448", "S", (252, 448))):
        lo, mid, hi = ud_frame(v, *hw)
        ser = (lo + CE_GPU[0] + BE_GPU[0] + LIFT, hi + CE_GPU[1] + BE_GPU[1] + LIFT)
        # parallel, CamEncode hidden on DLA0. Low end, model A: UniDepth +13% only while the DLA runs.
        # High end, model B: the whole UniDepth run +13% (the single measured point with one DLA busy).
        par = (lo + (CORUN["gpu_1dla"] - 1) * ce_dla[0] + BE_GPU[0] + LIFT, hi * CORUN["gpu_1dla"] + BE_GPU[1] + LIFT)
        print("%-9s | %3.0f / %3.0f / %3.0f | %3.0f-%3.0f | %3.0f-%3.0f | %g-%g ms = %.0f-%.0f%% | %3.0f-%3.0f"
              % (name, lo, mid, hi, ser[0], ser[1], par[0], par[1], CE_GPU[0], CE_GPU[1],
                 100 * CE_GPU[0] / ser[1], 100 * CE_GPU[1] / ser[0], lo * CORUN["gpu_2dla"], hi * CORUN["gpu_2dla"]))
    print()
    print("32GB vs 64GB: GPU TOPS %.2fx, cores x clock %.2fx (8 TPC @1301 vs 7 TPC @930.75 MHz), DLA %.2fx; "
          "bandwidth equal (204.8 GB/s)" % (170 / 108, 8 * 1301 / (7 * 930.75), 105 / 92))
    n = 6 * 41 * 14 * 30
    print("frustum %d points, %.2f M elements (x64 ch), %.1f MB fp16" % (n, n * 64 / 1e6, n * 64 * 2 / 1e6))
    print("SE maps vs DLA pooling window 8:", [(hw, max(hw) > 8) for hw in ((112, 240), (56, 120), (28, 60), (14, 30), (7, 15))])


if __name__ == "__main__":
    main()
