#!/usr/bin/env python3
"""Summarize the kit's logs into results/results.md, results/results.csv and results/frame_latency.csv.

Reads (whatever exists): logs/build/*.log (+ .layers.json), logs/bench/*.log, logs/concurrency/<group>/fg__*.log
(+ .overlap), logs/tegrastats/bench__*.txt, logs/concurrency/<group>/tegrastats__fg__*.txt,
logs/check/*.result.json, logs/env/env_*.txt, logs/env/power_check.txt, logs/failures.txt.

Per-engine latency = median "GPU Compute Time" of the trtexec timing run, in ms per inference of the engine's
static batch (6 cameras for UniDepth/CamEncode/lift, 1 BEV for BevEncode). For a DLA engine this is the DLA task
plus any GPU fallback/reformat layers, timed on its CUDA stream.
Frame latency (E4, model, see README):
  serial GPU-only     = UniDepth alone + CamEncode on the GPU alone (same precision, batch 6)
  serial, no overlap  = UniDepth alone + CamEncode on the DLA alone
  parallel            = max(UniDepth while the DLA(s) run CamEncode, CamEncode on the DLA(s) while the GPU runs UniDepth)
  frame totals add lift_prior (GPU FP16) + BevEncode; serial totals always use BevEncode GPU FP16.
  pair : UniDepth GPU + CamEncode DLA0; frame BevEncode = GPU FP16.
  trio : + BevEncode on DLA1, one frame behind: period = max of the three concurrent latencies,
         latency = max(UniDepth, CamEncode) + lift_prior + BevEncode on DLA1 (all concurrent values).
  split: UniDepth GPU + batch-3 CamEncode on DLA0 and on DLA1 (3+3 cameras); CamEncode = max of the two;
         "DLA alone" = max of the two measured alone (their mutual slowdown without UniDepth is not measured).
  load groups (no UniDepth) appear only in the E4 table. Voxel pooling is not in the kit.

Stdlib only; Python 3.6+.
usage: python3 scripts/parse_results.py [--logs logs] [--out results] [--emc-bytes-per-clk 64]
"""
import argparse
import csv
import datetime as dt
import glob
import json
import os
import re
import sys
from collections import Counter, OrderedDict

# ----------------------------------------------------------------------------------------------- helpers
EXPERIMENTS = (("ud_", "E1"), ("camenc", "E2"), ("bevenc", "E3"), ("lift", "E5"))
LIFT_REF = "lift_prior__gpu_fp16"
BEV_GPU_REF = "bevenc__gpu_fp16"


def experiment_of(model):
    for prefix, exp in EXPERIMENTS:
        if model.startswith(prefix):
            return exp
    return "?"


def split_engine(name):
    """'camenc_apc__dla0_int8' -> ('camenc_apc', 'dla0', 'int8')"""
    model, _, cfg = name.partition("__")
    dev, _, prec = cfg.rpartition("_")
    return model, dev, prec


def gpu_twin(name):
    """GPU engine of the same graph and precision; batch-3 (_b3) and DLA-I/O (_io16) variants map to the batch-6 graph."""
    model, _, prec = split_engine(name)
    return "%s__gpu_%s" % (re.sub(r"(?:_b3|_io16)+$", "", model), prec)


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def mode(xs):
    return Counter(xs).most_common(1)[0][0] if xs else None


def fmt(x, nd=2):
    if x is None:
        return "n/a"
    if isinstance(x, float):
        return ("%." + str(nd) + "f") % x
    return str(x)


def read_text(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return None


def ts_of(line, rx):
    m = rx.match(line)
    if not m:
        return None
    mo, da, yr, hh, mi, ss = (int(g) for g in m.groups())
    try:
        return dt.datetime(yr, mo, da, hh, mi, ss)
    except ValueError:
        return None


# ----------------------------------------------------------------------------------------------- trtexec
TRT_TS = re.compile(r"^\[(\d\d)/(\d\d)/(\d{4})-(\d\d):(\d\d):(\d\d)\]")
STAT = re.compile(r"(min|max|mean|median|percentile\(\s*([\d.]+)\s*%\s*\))\s*=\s*([-+\d.eE]+)\s*ms")
SUMMARY = (("latency", re.compile(r"(?:^|\]\s)Latency:\s*(.*)$")),
           ("gpu", re.compile(r"(?:^|\]\s)GPU Compute Time:\s*(.*)$")))
FALLBACK = re.compile(r"(?i)(fall(?:ing)? back to GPU|device type to GPU|switching to GPU|"
                      r"unsupported on DLA|not supported on DLA|cannot run on DLA)")
# 'DLA supports only 16 subgraphs per DLA core' (docs: at most 16 DLA loadables per core); tolerant of rewording
SUBGRAPH_LIMIT = re.compile(r"(?i)(?:only|at most|limit\w*(?: of| to)?)\s+\d+\s+(?:DLA\s+)?(?:subgraphs|loadables)")
# Jetson Linux known issue 4349663 (JetPack 6.0-6.2): '{ForeignNode[...]} cannot be compiled by DLA, falling back to GPU'
DLA_COMPILE_FAIL = re.compile(r"(?i)cannot be compiled by DLA")


def trt_version(code):
    v = int(code)
    if v >= 100000:  # 10.x encodes major*10000 + minor*100 + patch
        return "%d.%d.%d" % (v // 10000, (v // 100) % 100, v % 100)
    return "%d.%d.%d" % (v // 1000, (v // 100) % 10, v % 100)


def parse_stats(text):
    d = {}
    for m in STAT.finditer(text):
        k = m.group(1)
        if k.startswith("percentile"):
            p = m.group(2)
            k = "p" + (p[:-2] if p.endswith(".0") else p)
        d[k] = float(m.group(3))
    return d


def parse_trtexec(path):
    text = read_text(path)
    if text is None:
        return None
    r = OrderedDict(status="INCOMPLETE")
    covs = []
    for line in text.splitlines():
        if "&&&& PASSED" in line:
            r["status"] = "PASSED"
        elif "&&&& FAILED" in line:
            r["status"] = "FAILED"
        m = re.search(r"\[TensorRT v(\d+)\]", line)
        if m:
            r["trt"] = trt_version(m.group(1))
        m = re.search(r"Throughput:\s*([-+\d.eE]+)\s*qps", line)
        if m and "throughput_qps" not in r:
            r["throughput_qps"] = float(m.group(1))
        for key, rx in SUMMARY:
            m = rx.search(line)
            if m and key not in r:
                r[key] = parse_stats(m.group(1))
        m = re.search(r"coefficient of variance\s*=\s*([\d.]+)\s*%", line)
        if m:
            covs.append(float(m.group(1)))
        if "Starting inference" in line and "t_start" not in r:
            r["t_start"] = ts_of(line, TRT_TS)
        m = re.search(r"Timing trace has (\d+) queries over ([\d.]+) s", line)
        if m and "queries" not in r:
            r["queries"], r["trace_s"], r["t_end"] = int(m.group(1)), float(m.group(2)), ts_of(line, TRT_TS)
        m = re.search(r"Engine built in ([\d.]+) sec", line)
        if m:
            r["build_s"] = float(m.group(1))
    if covs:
        r["cov_pct"] = max(covs)
    return r


def parse_placement(path):
    """DLA subgraphs / GPU layers from TensorRT's 'Layers Running on DLA/GPU' summary in the build log."""
    text = read_text(path) or ""
    dla, gpu, types, fallback, limit, compile_fail = 0, 0, Counter(), 0, 0, 0
    header = False
    for line in text.splitlines():
        if "Layers Running on DLA" in line or "Layers Running on GPU" in line:
            header = True
        if "[DlaLayer]" in line:
            dla += 1
        elif "[GpuLayer]" in line:
            gpu += 1
            types[line.split("[GpuLayer]", 1)[1].strip().split(":", 1)[0].strip()] += 1
        if SUBGRAPH_LIMIT.search(line):
            limit += 1
        elif DLA_COMPILE_FAIL.search(line):
            compile_fail += 1
        elif FALLBACK.search(line):
            fallback += 1
    return OrderedDict(placement_found=header, dla_subgraphs=dla if header else None,
                       gpu_layers=gpu if header else None,
                       gpu_layer_types=" ".join("%s:%d" % kv for kv in sorted(types.items())),
                       fallback_msgs=fallback, subgraph_limit_msgs=limit, dla_compile_fail_msgs=compile_fail)


def parse_layerinfo(path):
    """Engine layer count and reformat layers from --exportLayerInfo JSON (format varies across versions)."""
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    layers = d.get("Layers", []) if isinstance(d, dict) else d
    if not isinstance(layers, list):
        return {}

    def text(layer):
        if isinstance(layer, str):
            return layer
        return "%s %s" % (layer.get("Name", ""), layer.get("LayerType", ""))
    return OrderedDict(engine_layers=len(layers),
                       reformat_layers=sum(1 for x in layers if "reformat" in text(x).lower()))


# ----------------------------------------------------------------------------------------------- tegrastats
TG_TS = re.compile(r"^(\d\d)-(\d\d)-(\d{4}) (\d\d):(\d\d):(\d\d)\b")
EMC = re.compile(r"\bEMC_FREQ\s+(?:(\d+)%)?(?:@\[?(\d+))?")
GR3D = re.compile(r"\bGR3D_FREQ\s+(?:(\d+)%)?(?:@\[?(\d+))?")
DLA = re.compile(r"\b(NVDLA[01])(?:_FREQ)?\s+(\S+)")
RAIL = re.compile(r"\b([A-Z][A-Z0-9_]*)\s+(\d+)mW/(\d+)mW")
RAM = re.compile(r"\bRAM\s+(\d+)/(\d+)MB")
TJ = re.compile(r"(?i)\btj@(-?[\d.]+)C")


def parse_tegrastats(path, window=None, bytes_per_clk=64):
    text = read_text(path)
    if text is None:
        return None
    n, skipped, have_ts = 0, 0, False
    emc_u, emc_f, emc_bw, gr_u, gr_f, ram_used, tj = [], [], [], [], [], [], []
    dla = {"NVDLA0": [], "NVDLA1": []}
    rails = OrderedDict()
    ram_total = None
    for line in text.splitlines():
        if "RAM" not in line:
            continue
        t = ts_of(line, TG_TS)
        have_ts = have_ts or t is not None
        if window and t is not None and not window[0] <= t <= window[1]:
            skipped += 1
            continue
        n += 1
        m = EMC.search(line)
        if m:
            u = int(m.group(1)) if m.group(1) else None
            f = int(m.group(2)) if m.group(2) else None
            if u is not None:
                emc_u.append(u)
            if f is not None:
                emc_f.append(f)
            if u is not None and f is not None:
                emc_bw.append(u / 100.0 * f * 1e6 * bytes_per_clk / 1e9)
        m = GR3D.search(line)
        if m:
            if m.group(1):
                gr_u.append(int(m.group(1)))
            if m.group(2):
                gr_f.append(int(m.group(2)))
        for m in DLA.finditer(line):
            nums = re.findall(r"\d+", m.group(2))
            dla[m.group(1)].append(0 if m.group(2).lower().startswith("off") or not nums else int(nums[-1]))
        for m in RAIL.finditer(line):
            rails.setdefault(m.group(1), []).append(int(m.group(2)))
        m = RAM.search(line)
        if m:
            ram_used.append(int(m.group(1)))
            ram_total = int(m.group(2))
        m = TJ.search(line)
        if m:
            tj.append(float(m.group(1)))
    if window and n == 0 and skipped:
        # every sample fell outside the trtexec timing window (e.g. the two clocks disagree): use them all, flagged
        s = parse_tegrastats(path, None, bytes_per_clk)
        s["window_filtered"] = "fallback_unfiltered"
        return s
    s = OrderedDict(samples=n, window_filtered=bool(window) and have_ts and skipped > 0)
    s["gr3d_util_pct"], s["gr3d_mhz"] = mean(gr_u), mode(gr_f)
    s["emc_util_pct"], s["emc_util_max_pct"] = mean(emc_u), (max(emc_u) if emc_u else None)
    s["emc_mhz"], s["emc_gbps_approx"] = mode(emc_f), mean(emc_bw)
    for k, v in dla.items():
        active = [x for x in v if x > 0]
        s[k.lower() + "_active_pct"] = 100.0 * len(active) / len(v) if v else None
        s[k.lower() + "_mhz"] = mode(active)
    for rail, v in rails.items():
        s["mw_" + rail] = mean(v)
    s["ram_used_max_mb"], s["ram_total_mb"] = (max(ram_used) if ram_used else None), ram_total
    s["tj_max_c"] = max(tj) if tj else None
    return s


# ----------------------------------------------------------------------------------------------- env
def parse_env(logs):
    files = sorted(glob.glob(os.path.join(logs, "env", "env_*.txt")))
    env = OrderedDict()
    if files:
        sections, cur = {}, None
        for line in (read_text(files[-1]) or "").splitlines():
            if line.startswith("== "):
                cur = line[3:].strip()
                sections[cur] = []
            elif cur is not None:
                sections[cur].append(line)
        first = lambda k: next((x.strip() for x in sections.get(k, []) if x.strip()), None)  # noqa: E731
        env["env_file"] = os.path.basename(files[-1])
        env["model"] = first("device-tree model")
        env["l4t"] = first("/etc/nv_tegra_release")
        for line in sections.get("packages", []):
            parts = line.split()
            if len(parts) >= 2 and parts[0] in ("nvidia-jetpack", "tensorrt", "nvidia-l4t-core"):
                env[parts[0]] = parts[1]
        env["nvpmodel"] = " ".join(x.strip() for x in sections.get("nvpmodel -q", []) if x.strip())[:80]
        for line in sections.get("memory", []):
            if line.startswith("Mem:"):
                total = int(line.split()[1])
                env["ram_total_mb"] = total
                env["module_guess"] = ("64GB" if 48000 < total < 70000 else "32GB" if 24000 < total <= 48000
                                       else "other")
    pc = read_text(os.path.join(logs, "env", "power_check.txt"))
    if pc and pc.strip():
        env["power_check_last"] = pc.strip().splitlines()[-1]
    return env


# ----------------------------------------------------------------------------------------------- main
def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def gm(r, key="median", which="gpu"):
    return ((r or {}).get(which) or {}).get(key)


def collect(logs, bytes_per_clk):
    data = OrderedDict(builds=OrderedDict(), bench=OrderedDict(), conc=OrderedDict(), checks=OrderedDict())
    for p in sorted(glob.glob(os.path.join(logs, "build", "*.log"))):
        e = os.path.basename(p)[:-4]
        r = parse_trtexec(p)
        r.update(parse_placement(p))
        li = parse_layerinfo(p[:-4] + ".layers.json") or parse_layerinfo(os.path.join(logs, "bench", e + ".layers.json"))
        r.update(li)
        data["builds"][e] = r
    for p in sorted(glob.glob(os.path.join(logs, "bench", "*.log"))):
        e = os.path.basename(p)[:-4]
        r = parse_trtexec(p)
        win = (r.get("t_start"), r.get("t_end")) if r.get("t_start") and r.get("t_end") else None
        r["tegra"] = parse_tegrastats(os.path.join(logs, "tegrastats", "bench__%s.txt" % e), win, bytes_per_clk)
        data["bench"][e] = r
    for gdir in sorted(glob.glob(os.path.join(logs, "concurrency", "*"))):
        if not os.path.isdir(gdir):
            continue
        group = os.path.basename(gdir)
        kind, _, members = group.partition("__")
        g = OrderedDict(kind=kind, members=members.split("+"), runs=OrderedDict())
        for p in sorted(glob.glob(os.path.join(gdir, "fg__*.log"))):
            fg = os.path.basename(p)[4:-4]
            r = parse_trtexec(p)
            win = (r.get("t_start"), r.get("t_end")) if r.get("t_start") and r.get("t_end") else None
            r["tegra"] = parse_tegrastats(os.path.join(gdir, "tegrastats__fg__%s.txt" % fg), win, bytes_per_clk)
            r["overlap"] = (read_text(p[:-4] + ".overlap") or "n/a").strip()
            g["runs"][fg] = r
        data["conc"][group] = g
    for p in sorted(glob.glob(os.path.join(logs, "check", "*.result.json"))):
        try:
            with open(p) as f:
                data["checks"][os.path.basename(p)[:-len(".result.json")]] = json.load(f)
        except (OSError, ValueError):
            pass
    data["env"] = parse_env(logs)
    failures = OrderedDict()  # reruns repeat the same failure with a new timestamp: keep the latest of each
    for line in (read_text(os.path.join(logs, "failures.txt")) or "").splitlines():
        if line.strip():
            failures[re.sub(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\s+", "", line)] = line
    data["failures"] = list(failures.values())
    return data


def frame_latency(data):
    bench, rows = data["bench"], []
    lift, be_gpu = gm(bench.get(LIFT_REF)), gm(bench.get(BEV_GPU_REF))

    def add(*xs):
        return None if any(x is None for x in xs) else sum(xs)

    def ratio(a, b):
        return None if a is None or b is None or b == 0 else a / b

    def mx(*xs):
        return None if any(x is None for x in xs) else max(xs)
    for group, g in data["conc"].items():
        runs, mem, kind = g["runs"], g["members"], g["kind"]
        if kind == "pair" and len(mem) == 2:
            ud, ces, be = mem[0], mem[1:], None
        elif kind == "trio" and len(mem) == 3:
            ud, ces, be = mem[0], mem[1:2], mem[2]
        elif kind == "split" and len(mem) == 3:
            ud, ces, be = mem[0], mem[1:], None
        else:  # e.g. "load" groups (no UniDepth): E4 table only
            continue
        ud_a, ud_c = gm(bench.get(ud)), gm(runs.get(ud))
        ce_a = mx(*[gm(bench.get(c)) for c in ces])
        ce_c = mx(*[gm(runs.get(c)) for c in ces])
        ce_gpu_name = gpu_twin(ces[0])
        ce_gpu = gm(bench.get(ce_gpu_name))
        be_c = gm(runs.get(be)) if be else None
        be_frame = be_c if be else be_gpu
        par = mx(ud_c, ce_c)
        ser_gpu = add(ud_a, ce_gpu)
        rows.append(OrderedDict(
            group=group, kind=kind, unidepth=ud, camenc=" ".join(ces), camenc_gpu=ce_gpu_name,
            bevenc=be or BEV_GPU_REF, bevenc_serial=BEV_GPU_REF,
            unidepth_alone_ms=ud_a, camenc_gpu_alone_ms=ce_gpu, camenc_dla_alone_ms=ce_a,
            unidepth_concurrent_ms=ud_c, camenc_dla_concurrent_ms=ce_c,
            unidepth_slowdown=ratio(ud_c, ud_a), camenc_dla_slowdown=ratio(ce_c, ce_a),
            serial_gpu_only_ms=ser_gpu, serial_no_overlap_ms=add(ud_a, ce_a), parallel_ms=par,
            speedup_vs_serial_gpu=ratio(ser_gpu, par), lift_prior_ms=lift, bevenc_ms=be_frame,
            frame_serial_gpu_only_ms=add(ser_gpu, lift, be_gpu), frame_parallel_ms=add(par, lift, be_frame),
            pipelined_period_ms=mx(ud_c, ce_c, be_c) if be else None,
            overlap=" ".join(sorted(set(runs[k].get("overlap", "n/a") for k in runs))) or "n/a"))
    return rows


def run_rows(data):
    """One flat row per build / bench / concurrency run (for results.csv)."""
    rows = []
    for e, r in data["builds"].items():
        model, dev, prec = split_engine(e)
        row = OrderedDict(kind="build", exp=experiment_of(model), engine=e, model=model, device=dev, precision=prec,
                          group="", status=r.get("status"), trt=r.get("trt"), build_s=r.get("build_s"))
        for k in ("dla_subgraphs", "gpu_layers", "gpu_layer_types", "fallback_msgs", "subgraph_limit_msgs",
                  "dla_compile_fail_msgs", "engine_layers", "reformat_layers"):
            row[k] = r.get(k)
        rows.append(row)
    runs = [("bench", "", e, r) for e, r in data["bench"].items()]
    runs += [("concurrent", grp, fg, r) for grp, g in data["conc"].items() for fg, r in g["runs"].items()]
    for kind, grp, e, r in runs:
        model, dev, prec = split_engine(e)
        row = OrderedDict(kind=kind, exp="E4" if kind == "concurrent" else experiment_of(model), engine=e,
                          model=model, device=dev, precision=prec, group=grp, status=r.get("status"),
                          trt=r.get("trt"))
        for which, lab in (("gpu", "gpu_compute"), ("latency", "latency")):
            for k in ("median", "mean", "p99", "min", "max"):
                row["%s_%s_ms" % (lab, k)] = gm(r, k, which)
        row["throughput_qps"], row["cov_pct"], row["queries"] = r.get("throughput_qps"), r.get("cov_pct"), r.get("queries")
        row["overlap"] = r.get("overlap", "")
        for k, v in (r.get("tegra") or {}).items():
            row["ts_" + k] = v
        rows.append(row)
    return rows


def write_csv(path, rows):
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def tegra_cells(t):
    t = t or {}
    return [t.get("samples"), t.get("gr3d_util_pct"), t.get("gr3d_mhz"), t.get("emc_util_pct"), t.get("emc_mhz"),
            t.get("emc_gbps_approx"), t.get("nvdla0_active_pct"), t.get("nvdla1_active_pct"),
            t.get("mw_VDD_GPU_SOC"), t.get("mw_VDD_CPU_CV"), t.get("mw_VIN_SYS_5V0"), t.get("tj_max_c")]


TEGRA_HDR = ["ts n", "GR3D %", "GR3D MHz", "EMC %", "EMC MHz", "EMC GB/s~", "DLA0 act %", "DLA1 act %",
             "VDD_GPU_SOC mW", "VDD_CPU_CV mW", "VIN_SYS_5V0 mW", "Tj max C"]


def write_md(path, data, frames):
    env, out = data["env"], []
    out.append("# Orin kit results\n")
    out.append("Generated by scripts/parse_results.py from logs/. Latencies are ms per inference of the engine's "
               "static batch (6 cameras; BevEncode 1 BEV). INT8 engines are uncalibrated: timing only.\n")
    out.append("## Environment\n")
    out.append(md_table(["key", "value"], [[k, v] for k, v in env.items()]) if env else "(no logs/env)")
    trts = sorted(set(r.get("trt") for d in (data["builds"], data["bench"]) for r in d.values() if r.get("trt")))
    out.append("\nTensorRT (from trtexec logs): %s\n" % (", ".join(trts) or "n/a"))

    out.append("## Engine builds and DLA placement (E2/E3 DLA rows answer: does it stay on the DLA?)\n")
    rows = []
    for e, r in data["builds"].items():
        rows.append([e, r.get("status"), r.get("build_s"), r.get("dla_subgraphs"), r.get("gpu_layers"),
                     r.get("gpu_layer_types") or "", r.get("subgraph_limit_msgs"), r.get("dla_compile_fail_msgs"),
                     r.get("fallback_msgs"), r.get("engine_layers"), r.get("reformat_layers")])
    out.append(md_table(["engine", "status", "build s", "DLA subgraphs", "GPU layers", "GPU layer types",
                         "subgraph-limit msgs", "DLA compile-fail msgs", "fallback msgs", "engine layers",
                         "reformat layers"], rows))
    out.append("\n*_hp engines use half_pixel instead of align_corners upsampling: timing/placement only (not the "
               "trained numerics). DLA compile-fail msgs > 0 = Jetson Linux known issue 4349663 (see README).\n")

    out.append("\n## Single-engine timing (E1, E2, E3, E5) with tegrastats (E6)\n")
    rows = []
    for e, r in data["bench"].items():
        model, dev, prec = split_engine(e)
        rows.append([experiment_of(model), e, r.get("status"), gm(r), gm(r, "mean"), gm(r, "p99"),
                     gm(r, "median", "latency"), r.get("throughput_qps"), r.get("cov_pct")] + tegra_cells(r.get("tegra")))
    out.append(md_table(["exp", "engine", "status", "GPU compute median ms", "mean ms", "p99 ms",
                         "latency median ms", "qps", "CoV %"] + TEGRA_HDR, rows))

    out.append("\n## E1 output check (TensorRT vs PyTorch FP32, same image x6; verdict on 1-60 m reference pixels)\n")
    nan = float("nan")
    rows = [[e, c.get("verdict"), 100 * c.get("worst_median_rel", nan), 100 * c.get("worst_p99_rel", nan),
             100 * c.get("worst_frac_rel_gt_5pct", nan), c.get("max_abs_m"), c.get("nonfinite"),
             100 * c.get("worst_median_rel_all", nan), 100 * c.get("worst_frac_rel_gt_5pct_all", nan)]
            for e, c in data["checks"].items()]
    out.append(md_table(["engine", "verdict", "median rel %", "p99 rel %", ">5% px %", "max abs m", "non-finite",
                         "all px: median rel %", "all px: >5% px %"], rows) if rows else "(no check results)")
    out.append("\nWRONG (or non-finite) = mis-compiled engine: do not use its E1 timing. CHECK = accuracy flag only.\n")

    out.append("\n## E4 concurrency runs (foreground engine measured while the others run in the background)\n")
    rows = []
    for grp, g in data["conc"].items():
        for fg, r in g["runs"].items():
            alone = gm(data["bench"].get(fg))
            conc = gm(r)
            rows.append([grp, fg, r.get("status"), r.get("overlap"), alone, conc,
                         None if alone in (None, 0) or conc is None else conc / alone] + tegra_cells(r.get("tegra")))
    out.append(md_table(["group", "foreground", "status", "overlap", "alone median ms", "concurrent median ms",
                         "slowdown x"] + TEGRA_HDR, rows) if rows else "(no concurrency runs)")

    out.append("\n## Frame latency: serial vs parallel (model; see README)\n")
    rows = [[f["group"], f["camenc_gpu"], f["unidepth_alone_ms"], f["camenc_gpu_alone_ms"], f["camenc_dla_alone_ms"],
             f["unidepth_concurrent_ms"], f["camenc_dla_concurrent_ms"], f["serial_gpu_only_ms"],
             f["serial_no_overlap_ms"], f["parallel_ms"], f["speedup_vs_serial_gpu"], f["bevenc"],
             f["frame_serial_gpu_only_ms"], f["frame_parallel_ms"], f["pipelined_period_ms"], f["overlap"]]
            for f in frames]
    out.append(md_table(["group", "CE GPU engine (serial)", "UD alone", "CE GPU alone", "CE DLA alone", "UD conc",
                         "CE DLA conc", "serial GPU-only", "serial no-overlap", "parallel", "speedup",
                         "BevEncode (frame parallel)", "frame serial GPU-only", "frame parallel", "trio period",
                         "overlap"], rows) if rows else "(no concurrency runs)")
    out.append("\nAll values in ms (speedup = serial GPU-only / parallel). Frame totals add %s; the serial total adds "
               "%s, the parallel total the BevEncode engine named in its row (trio: on DLA1, concurrent, one frame "
               "behind). split: CamEncode = max of the two batch-3 DLA engines. E4 runs each engine in its own trtexec "
               "process: the GPU parts of a DLA engine time-slice with UniDepth, so 'CE DLA conc' is pessimistic. "
               "Voxel pooling is not included.\n" % (LIFT_REF, BEV_GPU_REF))

    out.append("## Failures and incomplete logs\n")
    bad = ["%s %s: %s" % (k, e, r.get("status")) for k, d in (("build", data["builds"]), ("bench", data["bench"]))
           for e, r in d.items() if r.get("status") != "PASSED"]
    bad += ["concurrent %s/%s: %s" % (grp, fg, r.get("status")) for grp, g in data["conc"].items()
            for fg, r in g["runs"].items() if r.get("status") != "PASSED"]
    out.append("\n".join("- " + x for x in bad + data["failures"]) or "none")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--emc-bytes-per-clk", type=float, default=64.0,
                    help="DRAM bytes per EMC clock for the approximate bandwidth column (AGX Orin 256-bit LPDDR5: 64)")
    a = ap.parse_args(argv)
    data = collect(a.logs, a.emc_bytes_per_clk)
    frames = frame_latency(data)
    os.makedirs(a.out, exist_ok=True)
    write_csv(os.path.join(a.out, "results.csv"), run_rows(data))
    write_csv(os.path.join(a.out, "frame_latency.csv"), frames)
    write_md(os.path.join(a.out, "results.md"), data, frames)
    print("wrote %s/results.md, results.csv, frame_latency.csv (%d builds, %d benches, %d concurrency groups)"
          % (a.out, len(data["builds"]), len(data["bench"]), len(data["conc"])))
    return data, frames


if __name__ == "__main__":
    main()
    sys.exit(0)
