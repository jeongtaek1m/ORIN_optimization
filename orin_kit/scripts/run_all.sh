#!/usr/bin/env bash
# Orin benchmark kit: UniDepthV2 on the GPU vs LSS CamEncode on a DLA (see README.md).
#
#   bash scripts/run_all.sh          # everything; asks when MAXN/clocks, tegrastats fields or leftovers look wrong
#   bash scripts/run_all.sh --yes    # no prompts (records what was not verified)
#
# Re-running resumes: every step is skipped when its log already exists. Delete a log to redo that step.
# Individual failures are recorded in logs/failures.txt and the script continues.
# sudo: never asks for a password. If `sudo -n true` works (run `sudo -v` first), tegrastats runs through
# `sudo -n` so that its EMC/DLA fields are present. Settings can be overridden with environment variables (below).
set -u -o pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$KIT" || exit 1

ASSUME_YES=0
for a in "$@"; do
  case "$a" in
    -y|--yes) ASSUME_YES=1 ;;
    -h|--help) sed -n '2,10p' "$KIT/scripts/run_all.sh"; exit 0 ;;
    *) echo "unknown option: $a (use --yes or --help)" >&2; exit 2 ;;
  esac
done

# ---------------- settings (environment overrides) ----------------
# For the list variables below, an explicitly empty value (E3="") disables that group; unset means default.
OUT=${OUT:-.}                          # folder for engines/ logs/ results/ and the tarball (relative = inside the kit)
mkdir -p "$OUT" && cd "$OUT" || exit 1
STEPS=${STEPS:-"env build check bench conc parse pack"}
BENCH_DURATION=${BENCH_DURATION:-20}   # s, timing run of each single-engine benchmark (E1/E2/E3/E5)
CONC_DURATION=${CONC_DURATION:-30}     # s, measured (foreground) run of each concurrency test (E4)
CONC_SETTLE_S=${CONC_SETTLE_S:-3}      # s, wait after the background engines start inferring
CONC_BG_EXTRA_S=${CONC_BG_EXTRA_S:-900}  # s, background engines run this much longer than the foreground run
CONC_BG_STOP=${CONC_BG_STOP:-kill}     # kill: stop the background engines after the foreground run;
                                       # wait: let them finish (use with a small CONC_BG_EXTRA_S; a killed DLA
                                       # process left its loadables allocated in the 2026-11-23 run)
ITERATIONS=${ITERATIONS:-20}           # minimum iterations of each timing run
WARMUP_MS=${WARMUP_MS:-2000}
WORKSPACE_MIB=${WORKSPACE_MIB:-8192}   # --memPoolSize=workspace:<MiB>
DLA_SRAM_MIB=${DLA_SRAM_MIB-0.5}       # DLA builds add dlaSRAM:<MiB> (NVIDIA workaround for Jetson Linux known
                                       # issue 4349663, JetPack 6.0-6.2); empty = leave TensorRT's default
TS_INTERVAL_MS=${TS_INTERVAL_MS:-100}  # tegrastats sampling period
TEGRASTATS_SUDO=${TEGRASTATS_SUDO:-auto}  # auto: tegrastats through `sudo -n` when that works; 0: never
EXTRA_BUILD_FLAGS=${EXTRA_BUILD_FLAGS:-}
EXTRA_RUN_FLAGS=${EXTRA_RUN_FLAGS:-}
TRTEXEC=${TRTEXEC:-$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)}
TEGRASTATS=${TEGRASTATS-$(command -v tegrastats || true)}
NVPMODEL=${NVPMODEL:-$(command -v nvpmodel || echo /usr/sbin/nvpmodel)}

# ---------------- models and engines ----------------
# engine name = <model>__<device>_<precision>; device gpu|dla0|dla1; precision fp16|int8 (int8 = --int8 --fp16)
# *_hp = bilinear Resize switched from align_corners to half_pixel (DLA-legal, NOT numerically equivalent:
# timing/placement only until fine-tuned); *_b3 = batch 3 (3+3 cameras on DLA0+DLA1); *_io16 = DLA-native I/O.
declare -A ONNX=(
  [ud_s378]=$KIT/onnx/unidepthv2_vits14_378x658_b6.onnx
  [ud_l378]=$KIT/onnx/unidepthv2_vitl14_378x658_b6.onnx
  [ud_s252]=$KIT/onnx/unidepthv2_vits14_252x448_b6.onnx
  [camenc]=$KIT/onnx/camenc_op13_sim.onnx
  [camenc_apc]=$KIT/onnx/camenc_avgpoolchain_op13_sim.onnx
  [camenc_apc_hp]=$KIT/onnx/camenc_avgpoolchain_hp_op13_sim.onnx
  [camenc_apc_hp_io16]=$KIT/onnx/camenc_avgpoolchain_hp_op13_sim.onnx
  [camenc_apc_hp_b3]=$KIT/onnx/camenc_avgpoolchain_hp_b3_op13_sim.onnx
  [bevenc]=$KIT/onnx/bevenc_op13_sim.onnx
  [bevenc_hp]=$KIT/onnx/bevenc_hp_op13_sim.onnx
  [lift]=$KIT/onnx/lift_op13_sim.onnx
  [lift_prior]=$KIT/onnx/lift_prior_op13_sim.onnx
  # BEVDepth (tools/export_bevdepth.py): image backbone + neck + depth network for 6 / 3 cameras, and the
  # BEV backbone + detection head. Not in the default lists; select them with E2/E3/E4_* (see README).
  [bd_img]=$KIT/onnx/bd_img_op13_sim.onnx
  [bd_img_b3]=$KIT/onnx/bd_img_b3_op13_sim.onnx
  [bd_head]=$KIT/onnx/bd_head_op13_sim.onnx
)
# extra build flags per model: FP16 chw16 I/O so that the DLA engine needs no GPU reformat kernels (untested on Orin)
declare -A MODEL_BUILD_FLAGS=([camenc_apc_hp_io16]="--inputIOFormats=fp16:chw16 --outputIOFormats=fp16:chw16")
declare -A UD_HW=([ud_s378]=378x658 [ud_l378]=378x658 [ud_s252]=252x448)
declare -A UD_REF=(
  [ud_s378]=$KIT/ref/unidepthv2_vits14_378x658_b6_depth_img0.f32
  [ud_l378]=$KIT/ref/unidepthv2_vitl14_378x658_b6_depth_img0.f32
  [ud_s252]=$KIT/ref/unidepthv2_vits14_252x448_b6_depth_img0.f32
)
E1=${E1-"ud_s252__gpu_fp16 ud_s378__gpu_fp16 ud_l378__gpu_fp16"}
E2=${E2-"camenc__gpu_fp16 camenc__gpu_int8 camenc__dla0_fp16 camenc__dla0_int8
camenc_apc__gpu_fp16 camenc_apc__gpu_int8 camenc_apc__dla0_fp16 camenc_apc__dla0_int8
camenc_apc_hp__gpu_fp16 camenc_apc_hp__gpu_int8 camenc_apc_hp__dla0_fp16 camenc_apc_hp__dla0_int8
camenc_apc_hp_io16__dla0_fp16 camenc_apc_hp_io16__dla0_int8 camenc_apc_hp_b3__dla0_int8 camenc_apc_hp_b3__dla1_int8"}
E3=${E3-"bevenc__gpu_fp16 bevenc__gpu_int8 bevenc__dla1_fp16 bevenc__dla1_int8 bevenc_hp__dla1_int8"}
E5=${E5-"lift_prior__gpu_fp16 lift__gpu_fp16"}
# E4 groups (each member is measured once in the foreground while the others run in the background):
#   pair  = every E4_UD engine x every E4_CE engine (UniDepth GPU + CamEncode DLA0)
#   trio  = UniDepth GPU + CamEncode DLA0 + BevEncode DLA1
#   split = UniDepth GPU + batch-3 CamEncode on DLA0 + batch-3 CamEncode on DLA1 (3+3 cameras)
#   load  = a GPU engine + a DLA engine without UniDepth (also works on JetPack 5.1, where UniDepth fails to build)
E4_UD=${E4_UD-"ud_s378__gpu_fp16 ud_l378__gpu_fp16 ud_s252__gpu_fp16"}
E4_CE=${E4_CE-"camenc_apc_hp__dla0_int8 camenc_apc_hp_io16__dla0_int8 camenc_apc__dla0_int8 camenc_apc__dla0_fp16"}
E4_TRIOS=${E4_TRIOS-"ud_s378__gpu_fp16+camenc_apc_hp__dla0_int8+bevenc_hp__dla1_int8
ud_s378__gpu_fp16+camenc_apc__dla0_int8+bevenc__dla1_int8
ud_s378__gpu_fp16+camenc_apc__dla0_fp16+bevenc__dla1_fp16"}
E4_SPLITS=${E4_SPLITS-"ud_s378__gpu_fp16+camenc_apc_hp_b3__dla0_int8+camenc_apc_hp_b3__dla1_int8"}
E4_LOAD=${E4_LOAD-"bevenc__gpu_fp16+camenc_apc_hp__dla0_int8"}

mkdir -p engines results logs/env logs/build logs/bench logs/check logs/concurrency logs/tegrastats
FAIL_LOG=logs/failures.txt

# ---------------- helpers ----------------
say() { echo "[$(date '+%H:%M:%S')] $*"; }
note_fail() { echo "$(date '+%F %T')  $1  rc=$2  $3" >> "$FAIL_LOG"; say "FAILED: $1 (rc=$2) -> $3" >&2; }
ask_continue() {  # <prompt>: returns on c, exits on q (or when there is no terminal)
  local ans
  while true; do
    if ! read -r -p "$1" ans; then echo "no terminal input; re-run with --yes to skip this prompt" >&2; exit 1; fi
    case "$ans" in c|C) return 0 ;; q|Q) exit 1 ;; esac
  done
}

model_of() { echo "${1%%__*}"; }
dev_of() { local c=${1#*__}; echo "${c%_*}"; }
prec_of() { echo "${1##*_}"; }
prec_flags() { case "$(prec_of "$1")" in fp16) echo "--fp16" ;; int8) echo "--int8 --fp16" ;; esac; }
build_dev_flags() { case "$(dev_of "$1")" in dla0) echo "--useDLACore=0 --allowGPUFallback" ;; dla1) echo "--useDLACore=1 --allowGPUFallback" ;; esac; }
run_dev_flags() { case "$(dev_of "$1")" in dla0) echo "--useDLACore=0" ;; dla1) echo "--useDLACore=1" ;; esac; }

HELP_TXT=logs/env/trtexec_help.txt
has_flag() { grep -q -- "$1" "$HELP_TXT" 2>/dev/null; }
supported() {  # print the given flags that this trtexec knows, one per line
  local f
  for f in "$@"; do
    if has_flag "${f%%=*}"; then printf '%s\n' "$f"; else say "note: this trtexec has no ${f%%=*}; not used" >&2; fi
  done
}

# run_logged <log> <cmd...>: skip when <log> exists; otherwise write <log>.partial and rename it when done,
# so an interrupted step is redone on the next run.
run_logged() {
  local log=$1; shift
  if [ -e "$log" ]; then say "skip (log exists): $log"; return 0; fi
  say "run -> $log"
  { echo "# cmd: $*"; echo "# start: $(date '+%F %T')"; } > "$log.partial"
  "$@" >> "$log.partial" 2>&1
  local rc=$?
  echo "# end: $(date '+%F %T') rc=$rc" >> "$log.partial"
  mv -f "$log.partial" "$log"
  return "$rc"
}

TS_SUDO=()   # (sudo -n) when tegrastats runs through sudo; set in main
TS_PID=""
ts_prefix() {  # print the command prefix for tegrastats, one word per line
  if [ "${#TS_SUDO[@]}" -gt 0 ]; then
    if sudo -n true 2>/dev/null; then printf '%s\n' "${TS_SUDO[@]}"
    else echo "$(date '+%F %T') sudo -n no longer works; tegrastats runs without root from here on" >> logs/env/tegrastats_check.txt; fi
  fi
  command -v stdbuf >/dev/null 2>&1 && printf '%s\n' stdbuf -oL
  return 0
}
ts_start() {  # tegrastats into $1 until ts_stop
  [ -n "$TEGRASTATS" ] || return 0
  local pre
  mapfile -t pre < <(ts_prefix)
  "${pre[@]}" "$TEGRASTATS" --interval "$TS_INTERVAL_MS" < /dev/null > "$1" 2>&1 &
  TS_PID=$!
}
ts_stop() {
  [ -n "$TS_PID" ] || return 0
  stop_pid "$TS_PID"
  TS_PID=""
}
stop_pid() {  # stop one of our own background processes. SIGTERM, because background jobs of a
  # non-interactive shell ignore SIGINT (sudo relays SIGTERM to tegrastats).
  kill -TERM "$1" 2>/dev/null
  local i
  for i in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$1" 2>/dev/null || break; sleep 0.5; done
  kill -0 "$1" 2>/dev/null && kill -KILL "$1" 2>/dev/null
  wait "$1" 2>/dev/null
}
cleanup() { ts_stop; local p; for p in $(jobs -p); do stop_pid "$p"; done; }
trap cleanup EXIT
trap 'exit 130' INT TERM
sudo_keepalive() { while kill -0 "$$" 2>/dev/null; do sudo -n -v 2>/dev/null; sleep 60; done; }

gpu_devfreq() {
  local d
  for d in /sys/class/devfreq/*; do
    case "$(basename "$d")" in *gpu*|*ga10b*|*gv11b*) echo "$d"; return 0 ;; esac
  done
  return 1
}

# ---------------- checks ----------------
TS_SAMPLE=""
check_tegrastats() {  # are the fields behind the EMC and DLA columns present? (they may need root; unverified)
  [ -n "$TEGRASTATS" ] || return 0
  local miss=() via=no
  [ "${#TS_SUDO[@]}" -gt 0 ] && via=sudo
  [ "$(id -u)" = 0 ] && via=root
  grep -qE 'EMC_FREQ [0-9]+%@' <<< "$TS_SAMPLE" || miss+=("EMC_FREQ <util>%@<MHz>")
  grep -qE 'GR3D_FREQ [0-9]+%@' <<< "$TS_SAMPLE" || miss+=("GR3D_FREQ <util>%@<MHz>")
  grep -q 'NVDLA0' <<< "$TS_SAMPLE" || miss+=("NVDLA0/NVDLA1")
  echo "$(date '+%F %T') run_as=$via missing=${miss[*]:-none}" >> logs/env/tegrastats_check.txt
  [ "${#miss[@]}" -eq 0 ] && { say "tegrastats fields OK (run as: $via)"; return 0; }
  say "WARNING: the tegrastats sample lacks: ${miss[*]}"
  cat <<'EOF'
The EMC (memory bandwidth) and DLA-activity columns would read n/a. tegrastats may need root for these fields.
To fix: quit, run `sudo -v` (this script then starts tegrastats with `sudo -n`), and start the script again;
or run the whole script as root: sudo bash scripts/run_all.sh
EOF
  if [ "$ASSUME_YES" = 1 ]; then say "--yes: continuing without these fields"; return 0; fi
  ask_continue "[c] continue anyway   [q] quit : "
}

check_leftovers() {  # a trtexec left over from a killed run would load the GPU/DLA during every measurement
  command -v pgrep >/dev/null 2>&1 || return 0
  local t g
  g=$(pgrep -a -x tegrastats 2>/dev/null)
  [ -n "$g" ] && say "note: tegrastats is already running (harmless, maybe left over): $(tr '\n' ' ' <<< "$g")"
  t=$(pgrep -a -x trtexec 2>/dev/null)
  [ -n "$t" ] || return 0
  echo "$(date '+%F %T') trtexec already running: $(tr '\n' ' ' <<< "$t")" >> logs/env/leftover_check.txt
  say "WARNING: trtexec is already running (left over from a killed run?):"
  echo "$t"
  echo "It would load the GPU/DLA during every measurement. Stop it first (kill <pid>)."
  if [ "$ASSUME_YES" = 1 ]; then say "--yes: quitting; the measurements would be contaminated"; exit 1; fi
  ask_continue "[c] continue anyway   [q] quit : "
}

check_settings() {  # warn when settings changed since the last run in this folder (existing logs are not redone)
  local f=logs/env/settings.txt cur prev
  cur="BENCH_DURATION=$BENCH_DURATION CONC_DURATION=$CONC_DURATION CONC_SETTLE_S=$CONC_SETTLE_S ITERATIONS=$ITERATIONS"
  cur+=" WARMUP_MS=$WARMUP_MS WORKSPACE_MIB=$WORKSPACE_MIB DLA_SRAM_MIB=$DLA_SRAM_MIB TS_INTERVAL_MS=$TS_INTERVAL_MS"
  cur+=" EXTRA_BUILD_FLAGS=$EXTRA_BUILD_FLAGS EXTRA_RUN_FLAGS=$EXTRA_RUN_FLAGS"
  prev=$(tail -n 1 "$f" 2>/dev/null | cut -d' ' -f3-)
  if [ -n "$prev" ] && [ "$prev" != "$cur" ] \
     && { compgen -G "logs/build/*.log" > /dev/null || compgen -G "logs/bench/*.log" > /dev/null; }; then
    say "WARNING: settings differ from the previous run in this folder:"
    echo "  before: $prev"; echo "  now:    $cur"
    echo "Steps whose logs already exist are NOT redone, so old and new numbers would be mixed."
    echo "Use a fresh folder instead, e.g.:  OUT=run2 bash scripts/run_all.sh"
    if [ "$ASSUME_YES" = 1 ]; then say "--yes: continuing (recorded in $f)"
    else ask_continue "[c] continue anyway   [q] quit : "; fi
  fi
  echo "$(date '+%F %T') $cur" >> "$f"
}

# ---------------- steps ----------------
capture_env() {
  local f gd c pre ts_user
  f="logs/env/env_$(date +%Y%m%d_%H%M%S).txt"
  ts_user=$(id -un)
  [ "${#TS_SUDO[@]}" -gt 0 ] && ts_user="root via sudo -n"
  TS_SAMPLE=""
  if [ -n "$TEGRASTATS" ]; then
    mapfile -t pre < <(ts_prefix)
    TS_SAMPLE=$(timeout 3 "${pre[@]}" "$TEGRASTATS" --interval 1000 < /dev/null 2>&1 | head -n 3)
  fi
  {
    echo "== date"; date
    echo "== uname"; uname -a
    echo "== boot time"; uptime -s 2>/dev/null
    echo "== device-tree model"; [ -r /proc/device-tree/model ] && tr -d '\0' < /proc/device-tree/model; echo
    echo "== /etc/nv_tegra_release"; cat /etc/nv_tegra_release 2>/dev/null
    echo "== packages"
    dpkg-query -W -f='${Package} ${Version}\n' 2>/dev/null \
      | grep -E '^(nvidia-jetpack|nvidia-l4t-core|nvidia-l4t-dla-compiler|tensorrt|libnvinfer[0-9]*|libnvinfer-bin|libnvonnxparsers[0-9]*|cuda-toolkit[-0-9]*|cuda-runtime[-0-9]*|libcudnn[0-9]*) '
    echo "== python3 tensorrt"; python3 -c 'import tensorrt as t; print(t.__version__)' 2>&1
    echo "== trtexec"; echo "$TRTEXEC"
    echo "== nvpmodel -q"; "$NVPMODEL" -q 2>&1
    echo "== nvpmodel -q --verbose (best effort)"; "$NVPMODEL" -q --verbose 2>&1 | head -n 60
    echo "== memory"; free -m
    echo "== gpu devfreq"
    if gd=$(gpu_devfreq); then
      echo "$gd"
      for c in cur_freq min_freq max_freq governor available_frequencies; do printf '%s: ' "$c"; cat "$gd/$c" 2>/dev/null || echo n/a; done
    else echo "not found"; fi
    echo "== cpu freq (cpu online cur_kHz max_kHz)"
    for c in /sys/devices/system/cpu/cpu[0-9]*; do
      echo "$(basename "$c") $(cat "$c/online" 2>/dev/null || echo 1) $(cat "$c/cpufreq/scaling_cur_freq" 2>/dev/null) $(cat "$c/cpufreq/scaling_max_freq" 2>/dev/null)"
    done
    echo "== jetson_clocks --show"
    if [ "$(id -u)" = 0 ]; then jetson_clocks --show 2>&1
    else echo "(needs root; optional: sudo jetson_clocks --show > logs/env/jetson_clocks_show.txt)"; fi
    echo "== tegrastats sample (run as: $ts_user)"
    if [ -n "$TEGRASTATS" ]; then echo "$TS_SAMPLE"; else echo "tegrastats not found"; fi
    echo "== disk"; df -h .
    echo "== settings"
    echo "BENCH_DURATION=$BENCH_DURATION CONC_DURATION=$CONC_DURATION ITERATIONS=$ITERATIONS WARMUP_MS=$WARMUP_MS WORKSPACE_MIB=$WORKSPACE_MIB DLA_SRAM_MIB=$DLA_SRAM_MIB TS_INTERVAL_MS=$TS_INTERVAL_MS"
    echo "EXTRA_BUILD_FLAGS=$EXTRA_BUILD_FLAGS EXTRA_RUN_FLAGS=$EXTRA_RUN_FLAGS"
  } > "$f" 2>&1
  say "environment -> $f"
}

check_power() {
  local mode gd cur min max ok why ans mem_kb module="" expect=""
  # MAXN GPU max clock from the Jetson Linux r36.4.3 power-mode tables: 64GB 1301 MHz (8 TPC), 32GB 930.75 MHz (7 TPC)
  mem_kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null)
  if [ -n "$mem_kb" ]; then
    if [ "$mem_kb" -gt 48000000 ] && [ "$mem_kb" -lt 70000000 ]; then module=64GB; expect=1301
    elif [ "$mem_kb" -gt 24000000 ] && [ "$mem_kb" -le 48000000 ]; then module=32GB; expect=930.75; fi
  fi
  while true; do
    mode=$("$NVPMODEL" -q 2>/dev/null | grep -i 'power mode' | sed 's/.*: *//')
    cur=""; min=""; max=""
    if gd=$(gpu_devfreq); then
      cur=$(cat "$gd/cur_freq" 2>/dev/null); min=$(cat "$gd/min_freq" 2>/dev/null); max=$(cat "$gd/max_freq" 2>/dev/null)
    fi
    ok=1; why=""
    case "$mode" in MAXN*) ;; *) ok=0; why+=" not-MAXN" ;; esac
    { [ -n "$max" ] && [ "$min" = "$max" ]; } || { ok=0; why+=" gpu-clock-not-locked"; }
    if [ -n "$expect" ] && [ -n "$max" ] && ! awk -v m="$max" -v e="$expect" 'BEGIN { exit !(m / 1e6 >= 0.99 * e) }'; then
      ok=0; why+=" gpu-max-below-MAXN(${expect}MHz,$module)"
    fi
    echo "$(date '+%F %T') mode=${mode:-unknown} gpu_cur=${cur:-?} gpu_min=${min:-?} gpu_max=${max:-?} module=${module:-?} expect_gpu_max_mhz=${expect:-?} ok=$ok${why}" >> logs/env/power_check.txt
    say "power mode: ${mode:-unknown}; GPU clock cur/min/max (Hz): ${cur:-?}/${min:-?}/${max:-?}; module: ${module:-unknown}"
    if [ "$ok" = 1 ]; then say "OK: MAXN with the GPU clock locked at the MAXN maximum"; return 0; fi
    say "not OK:${why}"
    cat <<'EOF'
The numbers are only comparable at MAXN with locked clocks. Please run, in another terminal:
    sudo nvpmodel -m 0      # AGX Orin: mode 0 = MAXN (check with: nvpmodel -q)
    sudo reboot             # needed when the TPC mask changes (e.g. from the default 30W mode); TensorRT 8.x and
                            # 10.0-10.2 also list a DLA-clock issue that needs a reboot after any nvpmodel change
    sudo jetson_clocks      # after the reboot (jetson_clocks does not persist across reboots)
A GPU max clock below 1301 MHz (64GB) / 930.75 MHz (32GB) after `nvpmodel -m 0` usually means a pending reboot.
(This script does not run sudo itself for this.)
EOF
    if [ "$ASSUME_YES" = 1 ]; then
      say "--yes: continuing; recorded as NOT verified in logs/env/power_check.txt"; return 0
    fi
    if ! read -r -p "[r] re-check   [c] continue anyway   [q] quit : " ans; then
      echo "no terminal input; re-run with --yes to skip this prompt" >&2; exit 1
    fi
    case "$ans" in
      c|C) echo "$(date '+%F %T') user chose to continue without MAXN/locked clocks" >> logs/env/power_check.txt; return 0 ;;
      q|Q) exit 1 ;;
    esac
  done
}

build_engine() {
  local e=$1 m onnx log pool
  m=$(model_of "$e"); onnx=${ONNX[$m]:-}; log="logs/build/$e.log"
  [ -e "$log" ] && { say "skip (log exists): $log"; return 0; }
  if [ -z "$onnx" ] || [ ! -f "$onnx" ]; then note_fail "build $e" 127 "missing ONNX '${onnx:-?}'"; return 1; fi
  local args=(--onnx="$onnx" --saveEngine="engines/$e.engine" "${BUILD_OPT[@]}")
  if has_flag --memPoolSize; then
    pool="workspace:$WORKSPACE_MIB"
    [ "$(dev_of "$e")" != gpu ] && [ -n "$DLA_SRAM_MIB" ] && pool+=",dlaSRAM:$DLA_SRAM_MIB"
    args+=(--memPoolSize="$pool")
  fi
  # shellcheck disable=SC2207
  args+=($(prec_flags "$e") $(build_dev_flags "$e"))
  has_flag --exportLayerInfo && args+=(--exportLayerInfo="logs/build/$e.layers.json")
  [ "$(dev_of "$e")" != gpu ] && args+=(--verbose)  # verbose only for DLA builds (layer placement details)
  args+=("${SKIP_INF[@]}")
  # shellcheck disable=SC2206
  args+=(${MODEL_BUILD_FLAGS[$m]:-} $EXTRA_BUILD_FLAGS)
  run_logged "$log" "$TRTEXEC" "${args[@]}" || note_fail "build $e" "$?" "$log"
}

bench_engine() {
  local e=$1 log="logs/bench/$1.log"
  [ -e "$log" ] && { say "skip (log exists): $log"; return 0; }
  [ -f "engines/$e.engine" ] || { note_fail "bench $e" 127 "no engine (see logs/build/$e.log)"; return 1; }
  local args=(--loadEngine="engines/$e.engine" --iterations="$ITERATIONS" --duration="$BENCH_DURATION"
              --warmUp="$WARMUP_MS" "${RUN_OPT[@]}" "${PROF_OPT[@]}")
  # shellcheck disable=SC2207
  args+=($(run_dev_flags "$e"))
  has_flag --exportProfile && args+=(--exportProfile="logs/bench/$e.profile.json")
  has_flag --exportLayerInfo && args+=(--exportLayerInfo="logs/bench/$e.layers.json")
  # shellcheck disable=SC2206
  args+=($EXTRA_RUN_FLAGS)
  ts_start "logs/tegrastats/bench__$e.txt"
  run_logged "$log" "$TRTEXEC" "${args[@]}"
  local rc=$?
  ts_stop
  [ "$rc" -eq 0 ] || note_fail "bench $e" "$rc" "$log"
}

check_ud() {  # E1 output sanity check: TensorRT FP16 engine vs the FP32 PyTorch reference (one real image x6)
  local e=$1 m hw ref log js res
  m=$(model_of "$e"); hw=${UD_HW[$m]:-}; ref=${UD_REF[$m]:-}
  log="logs/check/$e.log"; js="logs/check/$e.output.json"; res="logs/check/$e.result.json"
  [ -n "$hw" ] || { say "no reference for $e; check skipped"; return 0; }
  [ -e "$res" ] && { say "skip (result exists): $res"; return 0; }
  [ -f "engines/$e.engine" ] || { note_fail "check $e" 127 "no engine"; return 1; }
  if [ ! -s "$js" ]; then
    rm -f "$log"
    run_logged "$log" "$TRTEXEC" --loadEngine="engines/$e.engine" \
      --loadInputs="rgbs:$KIT/inputs/${hw}_rgbs_b6.f32,rays:$KIT/inputs/${hw}_rays_b6.f32" \
      --exportOutput="$js" --iterations=1 --duration=0 --warmUp=0 \
      || { note_fail "check $e" "$?" "$log"; return 1; }
  fi
  if python3 "$KIT/scripts/check_unidepth_output.py" --trt-json "$js" --ref "$ref" --out "$res" \
       --save-depth "logs/check/$e.depth_img0.f32"; then
    rm -f "$js"
  else
    note_fail "check $e" "$?" "$res (kept $js)"
  fi
}

wait_for_line() {  # <extended regex> <file> <timeout_s> <pid>
  local i=0
  while [ "$i" -lt "$3" ]; do
    grep -qE "$1" "$2" 2>/dev/null && return 0
    kill -0 "$4" 2>/dev/null || return 1
    sleep 1; i=$((i + 1))
  done
  return 1
}

conc_run() {  # <group dir> <foreground engine> <background engine>...
  local dir=$1 fg=$2; shift 2
  local log="$dir/fg__$fg.log" e i rc ok=1 alive=1
  [ -e "$log" ] && { say "skip (log exists): $log"; return 0; }
  for e in "$fg" "$@"; do
    [ -f "engines/$e.engine" ] || { note_fail "E4 $(basename "$dir") fg=$fg" 127 "missing engine $e"; return 1; }
  done
  mkdir -p "$dir"
  local bgs=("$@") pids=()
  for e in "${bgs[@]}"; do  # background load: runs far longer than needed and is stopped after the foreground run
    # shellcheck disable=SC2046,SC2086
    "$TRTEXEC" --loadEngine="engines/$e.engine" $(run_dev_flags "$e") --iterations=1 \
      --duration=$((CONC_DURATION + CONC_BG_EXTRA_S)) --warmUp=0 "${RUN_OPT[@]}" $EXTRA_RUN_FLAGS \
      > "$dir/bg__${e}__while__$fg.log" 2>&1 &
    pids+=($!)
  done
  for i in "${!bgs[@]}"; do
    wait_for_line "Starting inference|Warmup completed" "$dir/bg__${bgs[$i]}__while__$fg.log" 300 "${pids[$i]}" || ok=0
  done
  if [ "$ok" = 1 ]; then
    sleep "$CONC_SETTLE_S"
    ts_start "$dir/tegrastats__fg__$fg.txt"
    # shellcheck disable=SC2046,SC2086
    run_logged "$log" "$TRTEXEC" --loadEngine="engines/$fg.engine" $(run_dev_flags "$fg") \
      --iterations="$ITERATIONS" --duration="$CONC_DURATION" --warmUp="$WARMUP_MS" "${RUN_OPT[@]}" $EXTRA_RUN_FLAGS
    rc=$?
    ts_stop
    for i in "${!pids[@]}"; do kill -0 "${pids[$i]}" 2>/dev/null || alive=0; done
    if [ "$alive" = 1 ]; then echo ok > "$dir/fg__$fg.overlap"; else echo bg_ended_early > "$dir/fg__$fg.overlap"; fi
    [ "$rc" -eq 0 ] || note_fail "E4 $(basename "$dir") fg=$fg" "$rc" "$log"
  else
    note_fail "E4 $(basename "$dir") fg=$fg" 1 "a background engine did not start (see $dir/bg__*__while__$fg.log)"
  fi
  for i in "${!pids[@]}"; do
    if [ "$CONC_BG_STOP" = wait ]; then wait "${pids[$i]}" 2>/dev/null; else stop_pid "${pids[$i]}"; fi
  done
}

run_group() {  # <kind> <e1+e2[+e3]>: each member is measured in the foreground while the others run
  local kind=$1 grp=$2 i j
  local -a mem bg
  IFS=+ read -r -a mem <<< "$grp"
  for i in "${!mem[@]}"; do
    bg=()
    for j in "${!mem[@]}"; do [ "$j" = "$i" ] || bg+=("${mem[$j]}"); done
    conc_run "logs/concurrency/${kind}__$grp" "${mem[$i]}" "${bg[@]}"
  done
}

run_e4() {
  local ud ce grp
  for ud in $E4_UD; do
    for ce in $E4_CE; do run_group pair "$ud+$ce"; done
  done
  for grp in $E4_TRIOS; do run_group trio "$grp"; done
  for grp in $E4_SPLITS; do run_group split "$grp"; done
  for grp in $E4_LOAD; do run_group load "$grp"; done
}

pack_results() {
  local tgz
  tgz="results_$(date +%Y%m%d_%H%M).tar.gz"
  if tar --exclude='*.output.json' --exclude='*.partial' -czf "$tgz" logs results; then
    say "send back: $PWD/$tgz"
  else
    note_fail "pack" "$?" "$tgz"
  fi
}

# ---------------- main ----------------
if [ ! -x "$TRTEXEC" ]; then
  echo "trtexec not found (looked for '$TRTEXEC'). Set TRTEXEC=/path/to/trtexec." >&2
  echo "If JetPack's /usr/src/tensorrt/bin/trtexec is missing: cd /usr/src/tensorrt/samples/trtexec && sudo make" >&2
  exit 1
fi
"$TRTEXEC" --help > "$HELP_TXT" 2>&1
mapfile -t BUILD_OPT < <(supported --profilingVerbosity=detailed --dumpLayerInfo)
has_flag --memPoolSize || say "note: this trtexec has no --memPoolSize; workspace and DLA SRAM pools left at defaults"
mapfile -t RUN_OPT < <(supported --useSpinWait --noDataTransfers)
mapfile -t PROF_OPT < <(supported --separateProfileRun --dumpProfile --profilingVerbosity=detailed)
if has_flag --skipInference; then SKIP_INF=(--skipInference)
elif has_flag --buildOnly; then SKIP_INF=(--buildOnly)
else SKIP_INF=(--iterations=1 --duration=0 --warmUp=0); fi
if [ -z "$TEGRASTATS" ]; then
  say "tegrastats not found: E6 logging disabled"
elif [ "$(id -u)" != 0 ] && [ "$TEGRASTATS_SUDO" != 0 ] && command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
  TS_SUDO=(sudo -n)
  sudo_keepalive > /dev/null 2>&1 &  # no inherited stdout: a pipe (| tee) must not wait for its last sleep
  say "tegrastats will run through 'sudo -n' (cached sudo credentials, refreshed every 60 s)"
fi

say "kit: $KIT   output: $PWD   trtexec: $TRTEXEC   steps: $STEPS"
case " $STEPS " in *" build "*|*" check "*|*" bench "*|*" conc "*) check_leftovers; check_settings ;; esac
for step in $STEPS; do
  case "$step" in
    env)   capture_env; check_tegrastats; check_power ;;
    build) say "== build engines (LSS first, UniDepth ViT-L last)"
           for e in $E2 $E3 $E5 $E1; do build_engine "$e"; done ;;
    check) say "== E1 output check (TensorRT vs PyTorch FP32 reference)"
           for e in $E1; do check_ud "$e"; done ;;
    bench) say "== E1/E2/E3/E5 single-engine benchmarks (+E6 tegrastats)"
           for e in $E1 $E2 $E3 $E5; do bench_engine "$e"; done ;;
    conc)  say "== E4 concurrency (+E6 tegrastats)"; run_e4 ;;
    parse) say "== parse"
           python3 "$KIT/scripts/parse_results.py" --logs logs --out results || note_fail "parse" "$?" "results/" ;;
    pack)  pack_results ;;
    *)     say "unknown step '$step' (known: env build check bench conc parse pack)" ;;
  esac
done
if [ -s "$FAIL_LOG" ]; then say "failures so far (logs/failures.txt):"; cat "$FAIL_LOG"; fi
say "done"
