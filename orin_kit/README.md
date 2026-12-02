# Orin GPU/DLA 분할 벤치마크 키트 (UniDepthV2 + LSS)

Jetson AGX Orin에서 "UniDepth는 GPU, LSS CamEncode는 DLA에서 동시에" 구성이 실제로 이득인지 재는 키트입니다.
Orin에 복사해서 명령 하나로 돌리고, 마지막에 생기는 `results_<날짜>.tar.gz` 하나만 보내 주시면 됩니다.

```bash
sudo nvpmodel -m 0 && sudo reboot   # MAXN (AGX Orin은 mode 0 = MAXN). 모드가 바뀌면 재부팅 (4절)
# 재부팅 뒤
sudo jetson_clocks                  # 클럭 고정 (재부팅하면 풀림)
tmux new -s kit                     # ssh가 끊겨도 계속 돌도록 (없으면 screen)
sudo -v && cd ~/orin_kit && bash scripts/run_all.sh 2>&1 | tee run.log   # tmux 안에서. 전부 실행 (예상 2~3.5시간, 추정치)
```

> 이 키트는 이 워크스테이션(Orin 없음, TensorRT 없음)에서 만들었습니다. **키트 안의 어떤 측정도 아직 실행된 적이 없습니다.**
> 아래 "검증한 것 / 못 한 것"에 무엇을 확인했는지 구분해 두었습니다.

---

## 1. 각 실험이 답하는 질문

| 실험 | 무엇을 재나 | 답하려는 질문 |
|---|---|---|
| **E1** | UniDepthV2 GPU TensorRT FP16, batch 6: ViT-S 378x658, ViT-L 378x658, ViT-S 252x448 | depth model이 6카메라 한 프레임에 GPU 시간을 얼마나 쓰나? ViT-S/저해상도로 얼마나 줄어드나? |
| **E1 check** | 위 엔진에 실제 이미지(×6)를 넣어 PyTorch FP32 결과와 비교 | TensorRT 엔진 출력이 맞나? TensorRT 10.3에서 보고된 attention 오컴파일(제3자 보고, NVIDIA 확인 없음)과 TRT 10.3의 다른 미해결 ViT 문제(issue #4723)를 피했는지 봅니다. `WRONG`이면 그 엔진의 E1 시간은 의미 없음 |
| **E2** | LSS CamEncode (6x3x224x480 → 6x105x14x30): GPU FP16/INT8, DLA0 FP16/INT8 (`--allowGPUFallback`). 원본(`camenc`), AvgPool-chain SE(`camenc_apc`), 거기에 Resize를 half_pixel로 바꾼 `camenc_apc_hp`(시간 측정용), 그 DLA 전용 I/O 판(`_io16`), batch 3 판(`_b3`, DLA0/DLA1) | 어느 변형이 DLA에 통째로 올라가나? (DLA subgraph 수, GPU로 떨어진 layer 수/종류) DLA에서 몇 ms이고 GPU보다 얼마나 느린가? `camenc`와 `camenc_apc`는 align_corners Resize가 남아 있어 통째로는 못 올라갈 것으로 봅니다 (알려진 결과의 재확인). 최선의 경우는 `camenc_apc_hp` |
| **E3** | BevEncode (1x64x200x200): GPU FP16/INT8, DLA1 FP16/INT8 (fallback 허용), Resize를 half_pixel로 바꾼 `bevenc_hp` DLA1 INT8 (시간 측정용) | BevEncode를 두 번째 DLA로 뺄 수 있나? 얼마나 걸리나? (원본은 align_corners Resize 2개가 GPU로 떨어질 것으로 예상) |
| **E4** | 동시 실행: UniDepth(GPU)+CamEncode(DLA0) 쌍(pair), BevEncode(DLA1)까지 3개(trio), 3+3 카메라를 DLA0/DLA1에 나눈 split, UniDepth 없는 GPU+DLA 쌍(load) | 같이 돌리면 각자 얼마나 느려지나? (원인 후보는 공유 LPDDR5, DLA 엔진 안의 GPU fallback/reformat kernel, 스케줄링이고, 이 실험만으로 원인을 가르지는 못합니다) 직렬 대비 병렬 프레임 지연은? |
| **E5** | lift_prior (UniDepth prior가 들어간 softmax+outer product) GPU FP16, 비교용으로 prior 없는 lift | prior를 넣는 비용이 얼마나 되나 (작은 기준값) |
| **E6** | 모든 측정 동안 tegrastats (100 ms 간격) | GPU 사용률/클럭, EMC(메모리) 사용률·주파수, DLA 동작 여부, 전력, 온도 |

## 2. 구성

```
orin_kit/
  README.md
  scripts/run_all.sh               # 전체 실행 (빌드 → E1 check → E1/E2/E3/E5 → E4 → 정리 → 압축)
  scripts/parse_results.py         # logs/ → results/results.md, results.csv, frame_latency.csv (표준 라이브러리만)
  scripts/check_unidepth_output.py # E1 check 비교 스크립트 (표준 라이브러리만)
  onnx/                            # ONNX 11개 (아래 6절)
  inputs/                          # E1 check용 실제 입력 (raw float32, batch 6 = 같은 이미지 6장)
  ref/                             # E1 check용 PyTorch FP32 기준 depth (이미지 1장, 네트워크 해상도)
  tools/export_unidepth_b6.py      # UniDepth ONNX를 만든 스크립트 (워크스테이션용, Orin에서 실행 안 함)
  tools/make_dla_variants.py       # *_hp, *_b3 ONNX를 만든 스크립트 (워크스테이션용)
  tools/report_numbers.py          # 타당성 판단에 쓴 추정 숫자 계산 (표준 라이브러리만, 추정치)
  tools/export_reports/            # ONNX export/검증 결과 JSON
  fixtures/                        # parse/check 스크립트 자체 테스트용 합성 로그 + 가짜 trtexec (측정값 아님)
```
실행하면 출력 폴더(기본은 키트 폴더, `OUT`으로 변경)에 `engines/`, `logs/`, `results/`, `results_<날짜>.tar.gz`가 생깁니다.

## 3. 준비

- **Jetson AGX Orin** (64GB 기준, 32GB도 동작; 8절 참고). **JetPack 6.1/6.2 (TensorRT 10.3) 권장.**
- JetPack 6.0 (TensorRT 8.6.2)도 될 것으로 예상합니다.
- **JetPack 6.0/6.1/6.2 공통 known issue 4349663:** DLA subgraph 전체가 `{ForeignNode[...]} cannot be compiled by DLA, falling back to GPU`로 GPU에 떨어질 수 있습니다.
  키트는 NVIDIA 우회책인 `--memPoolSize=…,dlaSRAM:0.5`를 DLA 빌드에 기본으로 넣습니다 (`DLA_SRAM_MIB=0.5`; 빈 값이면 넣지 않음).
  results.md의 `DLA compile-fail msgs`가 0보다 크면 그래도 발생한 것이고, 그 엔진의 GPU layer 수는 이 문제 때문일 수 있습니다.
- JetPack 5.1 (TensorRT 8.5.2): LSS 실험(E2/E3/E5)과 E4의 `load` 그룹은 동작하도록 골랐지만, UniDepth 엔진은 빌드가 실패할 것으로 예상합니다.
  opset-17 LayerNormalization을 TensorRT 8.6 parser부터 지원하기 때문입니다 (onnx-tensorrt 8.5-GA operator 표에 N). reflect Pad는 8.5.2 parser도 지원합니다.
  실패해도 스크립트는 기록만 하고 계속 진행합니다. 이때 UniDepth가 들어간 E4 그룹(pair, trio, split)은 데이터가 없습니다.
- JetPack 7.2 이후는 대상이 아닙니다. 7.2/7.2.1은 DLA를 쓸 수 없고 (7.2.1은 TensorRT 10.16.2), TensorRT 11은 trtexec의 `--fp16`/`--int8`(그리고 `--best`, `--calib` 등)을 없애 이 flag를 주면 오류로 끝납니다.
  DLA는 TensorRT 11.4.1 + JetPack 7.2.2 이후에 AGX Orin에서만 돌아오는데, strongly typed 네트워크(explicit Q/DQ)만 받습니다 (7.2.2 출시 여부는 확인 못 함).
- 디스크 여유 약 5 GB. ONNX가 1.85 GB이고, 엔진과 로그 용량은 추정치입니다.
- `python3`(표준 라이브러리만 사용), `trtexec`, `tegrastats`, 그리고 권장으로 `tmux`나 `screen`.
  trtexec 기본 위치는 `/usr/src/tensorrt/bin/trtexec`입니다 (포럼 수준 근거). 없으면 `cd /usr/src/tensorrt/samples/trtexec && sudo make`로 만듭니다.

## 4. 실행

```bash
# 워크스테이션 → Orin 복사 (예)
rsync -av /home/user/orin_kit/ <orin>:~/orin_kit/
# Orin에서
sudo nvpmodel -m 0        # MAXN (64GB: 0=MAXN, 1=15W, 2=30W 기본, 3=50W / 32GB: 3=40W)
sudo reboot               # 아래 "재부팅" 참고
# 재부팅 뒤
sudo jetson_clocks        # 클럭 고정 (재부팅하면 풀림)
tmux new -s kit           # ssh가 끊겨도 계속 돌도록 (없으면 screen)
sudo -v                   # tmux 안에서: sudo 인증을 캐시해 두면 tegrastats를 sudo -n으로 띄웁니다
cd ~/orin_kit && bash scripts/run_all.sh 2>&1 | tee run.log
```

- **재부팅:** 기본 30W 모드(TPC 4개)에서 MAXN(TPC 8개)으로 바꾸면 TPC mask가 바뀌므로 재부팅해야 합니다.
  TensorRT 8.x와 10.0~10.2 release notes에는 nvpmodel을 바꾼 뒤 DLA 클럭 문제로 재부팅이 필요하다는 known issue도 있습니다. DLA를 재기 전에는 항상 재부팅하세요.
  NVIDIA는 MAXN이 TDP에 걸려 throttle할 수 있고, `-maxn` 설정으로 flash하지 않았다면 오래 무거운 부하를 주지 말라고 경고합니다. results.md의 GR3D MHz와 `Tj max`로 throttle을 의심해 볼 수 있습니다.
- **시작할 때 확인하는 것.** 안 되어 있으면 멈추고 묻습니다. `--yes`를 주면 묻지 않고 기록만 하고 진행합니다.
  - MAXN 모드, GPU 클럭 고정(min = max), GPU 최대 클럭이 MAXN 값의 99% 이상인지 (64GB 1301 MHz, 32GB 930.75 MHz; 모듈은 RAM 크기로 판단). `nvpmodel -m 0` 뒤에도 낮으면 재부팅이 남았을 가능성이 큽니다. 결과는 `logs/env/power_check.txt`에 남습니다.
  - tegrastats가 `EMC_FREQ <사용률>%@<MHz>`, `GR3D_FREQ …@<MHz>`, `NVDLA0/1` 항목을 찍는지. root가 아니면 빠질 수 있습니다 (확인 못 함). 빠지면 EMC와 DLA 열이 n/a가 됩니다. 결과는 `logs/env/tegrastats_check.txt`.
  - 다른 trtexec가 이미 돌고 있는지 (이전 실행이 `kill -9`나 OOM으로 죽은 경우 등). 측정이 오염되므로 멈춥니다 (`--yes`면 종료). 남은 tegrastats는 알려 주기만 합니다.
  - 같은 출력 폴더의 이전 실행과 설정(측정 길이, `DLA_SRAM_MIB`, `EXTRA_*` 등)이 다른지. 로그가 있는 단계는 다시 하지 않으므로 숫자가 섞입니다. 설정을 바꿔 다시 재려면 `OUT=run2`처럼 새 폴더를 쓰세요.
- **sudo:** 스크립트는 비밀번호를 묻지 않고, MAXN 설정이나 jetson_clocks도 직접 하지 않습니다.
  `sudo -n true`가 되면 (방금 `sudo -v`를 했거나 NOPASSWD) tegrastats만 `sudo -n`으로 띄우고, 60초마다 `sudo -n -v`로 인증을 연장합니다.
  `sudo -v`는 보통 그 터미널(tmux 창)에서만 유효하니 tmux 안에서 하세요. 끄려면 `TEGRASTATS_SUDO=0`.
  다른 방법은 전체를 `sudo bash scripts/run_all.sh`로 돌리는 것입니다. 이 경우 생성 파일의 소유자는 root가 됩니다.
- **이어서 하기:** 같은 명령을 다시 실행하면 로그가 이미 있는 단계는 건너뜁니다. 중간에 끊긴 단계는 `.partial`로 남으므로 다음 실행 때 다시 합니다.
  - 측정 하나를 다시 하려면 그 로그를 지웁니다 (예: `rm logs/bench/camenc_apc__dla0_int8.log`).
  - E1 check를 다시 하려면 `rm logs/check/<엔진>.result.json`.
  - 엔진 하나를 다시 빌드하면 그 엔진을 쓴 측정도 같이 지우세요: `rm engines/<e>.engine logs/build/<e>.* logs/bench/<e>.* logs/check/<e>.* logs/concurrency/*/fg__<e>.*`
- **실패 처리:** 개별 실패는 `logs/failures.txt`에 기록하고 계속 진행합니다. 빌드에 실패한 엔진을 쓰는 측정도 기록만 하고 건너뜁니다.
- **환경 변수로 바꿀 수 있는 설정** (괄호는 기본값):
  - 출력 폴더: `OUT` (키트 폴더. 상대 경로는 키트 폴더 기준)
  - 실행 단계: `STEPS` (`env build check bench conc parse pack`)
  - 측정 길이: `BENCH_DURATION` (20 s), `CONC_DURATION` (30 s), `ITERATIONS` (20), `WARMUP_MS` (2000)
  - 빌드: `WORKSPACE_MIB` (8192), `DLA_SRAM_MIB` (0.5, DLA 빌드에만 적용)
  - tegrastats: `TS_INTERVAL_MS` (100), `TEGRASTATS_SUDO` (`auto`; `0`이면 sudo를 쓰지 않음)
  - 엔진 목록 `E1`, `E2`, `E3`, `E5`와 E4 조합 `E4_UD`, `E4_CE`, `E4_TRIOS`, `E4_SPLITS`, `E4_LOAD`. **빈 값(예: `E3=""`)을 주면 그 그룹을 끕니다** (설정하지 않으면 기본값).
  - 추가 trtexec 옵션: `EXTRA_BUILD_FLAGS`, `EXTRA_RUN_FLAGS` (모든 빌드/실행에 붙음)
  - 실행 파일 위치: `TRTEXEC`, `TEGRASTATS` (빈 값이면 tegrastats를 쓰지 않음), `NVPMODEL`
  - 예: `STEPS="bench parse pack" bash scripts/run_all.sh`. 빨리 끝내려면 `E4_UD="ud_s378__gpu_fp16"` (E4가 약 1/3로 줄어듦).
- tegrastats에 어떤 항목이 찍히는지는 `logs/env/env_*.txt`의 tegrastats sample에서도 볼 수 있습니다.

### 단계와 예상 시간 (모두 추정치, 측정 아님)

| 단계 | 내용 | 예상 |
|---|---|---|
| env | 환경 기록 (L4T/JetPack, TensorRT, nvpmodel, 클럭, 메모리, tegrastats 항목), MAXN 확인 | 1분 미만 |
| build | 엔진 26개 (LSS 23개 먼저, UniDepth ViT-L 마지막) | 50~120분 (ViT-L이 가장 김) |
| check | E1 check: UniDepth 엔진 3개 × trtexec 1회 + 비교 | 2~5분 |
| bench | 단일 엔진 26개 × (20 s 측정 + 20 s per-layer profile) | 20~25분 |
| conc | E4: pair 12개 × 2회 + trio 3개 × 3회 + split 1개 × 3회 + load 1개 × 2회 = 38회 × 30 s | 30~40분 |
| parse, pack | 표 정리, 압축 | 1분 미만 |

## 5. 무엇을 어떻게 재나

엔진 이름은 `<모델>__<장치>_<정밀도>` 형식입니다 (예: `camenc_apc__dla0_int8`).
- 모델 키: `ud_s378`, `ud_l378`, `ud_s252` (UniDepth), `camenc` (원본 CamEncode), `camenc_apc` (AvgPool-chain SE 변형), `bevenc`, `lift`, `lift_prior`. 변형 접미사:
  - `_hp`: bilinear Resize를 align_corners에서 half_pixel(DLA가 받는 유일한 bilinear 모드)로 바꾼 그래프. **학습된 연산과 수치가 다르므로 시간/배치 측정 전용**이고, 실제로 쓰려면 half_pixel로 fine-tune해야 합니다.
  - `_io16`: `_hp` 그래프를 `--inputIOFormats=fp16:chw16 --outputIOFormats=fp16:chw16`로 빌드한 것. DLA 엔진 입출력에 GPU reformat kernel이 붙지 않게 하려는 것이고, Orin에서 확인하지 못했습니다 (빌드가 실패하면 기록만 하고 넘어감).
  - `_b3`: batch 3 (6카메라를 3+3으로 DLA0/DLA1에 나눌 때)
- 장치: `gpu`, `dla0`, `dla1`
- 정밀도: `fp16`, `int8`. **`int8`은 `--int8 --fp16`**입니다. calibration 없는 implicit quantization이라, TensorRT는 scale이 있고 더 빠른 layer만 INT8로 고르고 나머지는 FP16이나 FP32로 둡니다. GPU 엔진에는 FP32 layer가 남을 수 있습니다. DLA에는 FP32가 없고, INT8 Sigmoid/TanH는 FP16으로 올려 실행합니다.

| 단계 | trtexec 옵션 (요지) |
|---|---|
| 빌드 | `--onnx --saveEngine [--fp16 \| --int8 --fp16] [--useDLACore=N --allowGPUFallback] --memPoolSize=workspace:8192[,dlaSRAM:0.5] --profilingVerbosity=detailed --dumpLayerInfo --exportLayerInfo=… --skipInference` (DLA 빌드만 `dlaSRAM:0.5`와 layer 배치 기록용 `--verbose`; `_io16`은 I/O 형식 flag 추가) |
| 단일 측정 | `--loadEngine [--useDLACore=N] --iterations=20 --duration=20 --warmUp=2000 --useSpinWait --noDataTransfers --separateProfileRun --dumpProfile --exportProfile=…` |
| E4 | 배경: 같은 옵션에 `--duration`을 길게 주고, 전경 측정이 끝나면 SIGTERM으로 종료. 전경: 단일 측정과 같은 옵션 (profile 없이 30 s) |
| E1 check | `--loadInputs=rgbs:…,rays:… --exportOutput=… --iterations=1` 후 `check_unidepth_output.py`로 비교 |

- 사용하는 flag는 TensorRT 8.5/8.6/10.x 공통 flag만 골랐습니다 (8.5/8.6/10.3 trtexec 소스로 확인). 예외는 `--skipInference`(8.5에는 없음)와 `--buildOnly`(10.3에는 없음)뿐입니다.
  시작할 때 `trtexec --help`(`logs/env/trtexec_help.txt`)에 없는 선택 flag는 자동으로 뺍니다. `--skipInference`가 없으면 `--buildOnly`, 그것도 없으면 `--iterations=1 --duration=0`을 씁니다.
- **E4 방식:** 측정할 엔진(전경)을 고르고, 나머지 엔진은 배경에서 쉬지 않고 계속 돌립니다.
  배경 엔진이 추론을 시작한 것을 로그로 확인한 뒤 전경을 30 s 잽니다. 그룹마다 엔진을 바꿔 가며 전경으로 한 번씩 잽니다.
  전경이 끝날 때까지 배경이 살아 있었는지를 `fg__*.overlap`에 기록합니다 (`ok` / `bg_ended_early`).
  - `pair`: `E4_UD`의 UniDepth 엔진 × `E4_CE`의 CamEncode DLA0 엔진 (기본 3 × 4)
  - `trio`: UniDepth + CamEncode(DLA0) + BevEncode(DLA1). half_pixel 변형끼리의 최선 조합 1개와 원래 조합 2개
  - `split`: UniDepth + batch 3 CamEncode를 DLA0과 DLA1에 하나씩 (3+3 카메라)
  - `load`: UniDepth 없이 BevEncode(GPU) + CamEncode(DLA0). JetPack 5.1처럼 UniDepth 빌드가 안 되는 경우에도 GPU/DLA 경합을 볼 수 있습니다.
  - 원본 `camenc`의 DLA 엔진은 GPU 조각이 많아 E2에서 단독으로만 잽니다. E4에 넣으려면 `E4_CE`에 추가하세요.
- **E6:** 측정마다 tegrastats를 켜고 끕니다. parse 단계에서 trtexec 로그 시각을 이용해 측정 구간의 sample만 씁니다.

## 6. ONNX 파일과 이 워크스테이션에서의 검증

### UniDepthV2 (`tools/export_unidepth_b6.py`로 새로 export)

| 파일 | 크기 / node | 입력 → 출력 |
|---|---|---|
| `unidepthv2_vits14_378x658_b6.onnx` | 131 MB / 783 | `rgbs` [6,3,378,658], `rays` [6,3,378,658] → `pts_3d` [6,3,378,658], `confidence` [6,1,378,658], `intrinsics` [6,3,3] |
| `unidepthv2_vitl14_378x658_b6.onnx` | 1350 MB / 1155 (2 GB protobuf 한도 아래, external data 없음) | 위와 같음 |
| `unidepthv2_vits14_252x448_b6.onnx` | 130 MB / 783 | 위와 같은 이름, 252x448 |

- **입력:** `rgbs`는 ImageNet 정규화된 RGB이고, 리사이즈와 정규화는 그래프 밖에 있습니다.
  `rays`는 단위 ray map K⁻¹[u+0.5, v+0.5, 1]로, infer()가 스케일한 K로 계산합니다. 카메라마다 한 번만 계산하면 됩니다.
  378x658은 1600x900 이미지에 대해 infer()가 resolution_level 0에서 고르는 크기이고, 252x448은 110k pixel 예산일 때 크기입니다.
- **출력:** depth는 `pts_3d`의 channel 2(z)입니다. `intrinsics`는 모델이 예측한 K로, GT ray를 넣으면 쓰지 않습니다. 공식 exporter와 같게 남겨 두었고, 작은 camera head 비용이 포함됩니다.
- **공식 exporter (opset 14) 대비 바꾼 점:**
  1. **opset 17:** LayerNorm이 native LayerNormalization이 됩니다 (S 50개, L 74개). TensorRT는 이를 FP32로 계산합니다 (ONNX parser가 stash_type 기본값 FP32로 compute precision을 정함). opset 14처럼 쪼개진 LayerNorm은 B/L에서 FP16 overflow가 납니다.
  2. **antialias 수정:** ray map을 antialias로 줄이는 resize를 상수 MatMul 2개로 바꿨습니다. 공식 exporter는 경고 없이 일반 bilinear로 내보내서 최대 1.5~1.9 m 오차가 생깁니다.
  3. **명시적 attention:** attention을 softmax((q·s)kᵀ)v 형태로 내보냈습니다. torch의 SDPA export 패턴(q와 k에 각각 √s를 곱함)을 TensorRT 10.3(JetPack 6.1/6.2)이 잘못 fuse해 틀린 출력이 나온다는 보고가 있습니다.
     이 보고는 Orin 벤치마크 repo 등 제3자 출처뿐이고, NVIDIA가 확인한 영향 버전 범위와 수정 버전은 확인하지 못했습니다. TensorRT 8.6(JetPack 6.0)에 대한 정보는 없습니다. 어느 경우든 E1 check가 엔진 출력을 확인합니다.
     그래프 구조로도 확인했습니다. Softmax 앞 MatMul에서 q만 상수배된 경우가 S 18/18, L 30/30이고, 같은 검사기로 이전 SDPA export를 보면 18/18이 SDPA 패턴으로 잡힙니다.
  4. **batch 고정:** dynamic batch로 export한 뒤 onnxsim으로 batch 6에 고정했습니다. 처음부터 static batch로 export하면 decoder 일부가 DOUBLE 형식이 됩니다.
     결과 그래프는 모두 FLOAT이고 (DOUBLE 0개) shape도 모두 static입니다.
- 그 밖에 남아 있는 op: Resize linear (half_pixel 3개, align_corners 3개), Pad reflect 4개, ScatterND 4개(`intrinsics` 출력용).

**검증** (CPU, onnxruntime 1.20.1 vs PyTorch 2.4.1). 비교 기준은 패치하지 않은 원래 모듈입니다. 입력은 CARLA SimBEV scene-0000 frame-0010 CAM_FRONT 1600x900 한 장을 batch 6으로 복제했습니다.

| 파일 | onnx.checker (full) | ORT vs PyTorch depth 최대 절대오차 | 최대 상대오차 | LSS 14x30 cell 최대 오차 | 패치한 PyTorch vs 원래 PyTorch |
|---|---|---|---|---|---|
| vits14 378x658 | ok | 0.0203 m | 1.0e-4 | 0.0014 m | 0.0015 m |
| vitl14 378x658 | ok | 0.0203 m | 1.4e-4 | 0.0018 m | 0.0009 m |
| vits14 252x448 | ok | 0.0042 m | 1.7e-5 | 0.0009 m | 0.0031 m |

- 기준 depth의 median은 22~24 m입니다. 최대 절대오차는 먼 픽셀에서 나오며, 상대오차로는 1e-4 수준입니다.
- 6장이 같은 이미지라서 batch 사이에 값이 섞이는 문제는 이 검사로 잡을 수 없습니다.
- 378x658 입력 파일은 ViT-S와 ViT-L이 같은 것을 씁니다. 두 모델의 전처리 결과가 완전히 같음(차이 0.0)을 확인했습니다.
- 자세한 수치는 `tools/export_reports/*_report.json`에 있습니다 (op 목록, 그래프 검사, 각 비교 수치).

### LSS (이전 단계 export를 그대로 복사; onnxsim 적용, opset 13, BN fold, RoboGeo sedan.ckpt 가중치)

| 파일 | 입력 → 출력 | 비고 |
|---|---|---|
| `camenc_op13_sim.onnx` | `images` [6,3,224,480] → `depthnet_out` [6,105,14,30] | 41 depth logit + 64 feature. ImageNet 정규화는 그래프 밖. SE GlobalAveragePool 16개, bilinear align_corners Resize 1개 |
| `camenc_avgpoolchain_op13_sim.onnx` | 위와 같음 | SE GlobalAveragePool → AveragePool chain (window ≤ 8, 37개). 수학적으로 같은 연산 |
| `camenc_avgpoolchain_hp_op13_sim.onnx` | 위와 같음 | avgpoolchain에서 Resize만 align_corners → half_pixel. **시간/배치 측정용** (random 입력에서 원본과 최대 1.96, 평균 0.15 차이; 출력 최대 10.0) |
| `camenc_avgpoolchain_hp_b3_op13_sim.onnx` | `images` [3,3,224,480] → `depthnet_out` [3,105,14,30] | 위 그래프의 batch 3 판. batch 6 출력의 앞 3장과 정확히 같음 (차이 0.0) |
| `bevenc_op13_sim.onnx` | `bev_feat` [1,64,200,200] → `bev_logits` [1,1,200,200] | align_corners Resize 2개 |
| `bevenc_hp_op13_sim.onnx` | 위와 같음 | Resize 2개를 half_pixel로. **시간/배치 측정용** (최대 14.3, 평균 1.53 차이; 출력 최대 31.4) |
| `lift_op13_sim.onnx` | `depthnet_out` [6,105,14,30] → `lifted` [6,64,41,14,30] | softmax + outer product |
| `lift_prior_op13_sim.onnx` | `depthnet_out`, `unidepth_cell_depth` [6,1,14,30] → `lifted` | z_d + λφ_d, φ_d = −(c_d − clip(D, 4, 44))² / (2·5²), λ=1 (그래프 안에서 D를 4~44 m로 clip) |

여기서 다시 확인한 것: 원래 5개 모두 onnx.checker(full)를 통과하고, onnxruntime에서 기대한 shape로 실행됩니다. camenc와 avgpoolchain 변형의 출력 차이는 random 입력에서 최대 9.5e-6이었습니다 (출력 크기 최대 11).
결과는 `tools/export_reports/lss_onnx_recheck.json`에 있습니다. 이전 단계의 export 보고서(onnxruntime vs PyTorch: camenc 9.7e-6, lift 3e-7 등)는 `tools/export_reports/lss_export_report_op13_earlier_step.json`입니다.
`_hp`/`_b3` 변형 3개는 `tools/make_dla_variants.py`로 만들었습니다 (checker full 통과, onnxruntime 실행). 비교 수치는 `tools/export_reports/dla_variants_report.json`에 있습니다.
bilinear 배율은 CamEncode 2배, BevEncode 4배와 2배라서 DLA bilinear의 정수 배율 한도(1~4) 안입니다.

## 7. 결과 보내기와 읽는 법

**보낼 것:** `results_<날짜>.tar.gz` 하나입니다 (`logs/`와 `results/` 포함, 엔진 제외).
- 가능하면 출력 폴더에서 `sudo jetson_clocks --show > logs/env/jetson_clocks_show.txt`를 실행한 뒤 `STEPS=pack bash scripts/run_all.sh`로 다시 묶어 주세요 (`OUT`을 썼다면 같은 `OUT`으로).
- 급하면 `results/results.md`만 먼저 보내도 1차 판단은 됩니다.

**`results/results.md`의 표:**
- **엔진 빌드와 DLA 배치:** E2/E3의 DLA 줄이 "DLA에 온전히 올라가나"의 답입니다.
  - `DLA subgraphs`는 1이, `GPU layers`는 0이 이상적입니다.
  - `GPU layer types`의 REDUCE는 SE GlobalAveragePool일 가능성이 큽니다 (parser가 GlobalAveragePool을 Reduce layer로 가져오고, NVIDIA DLA tutorial 로그에도 `[GpuLayer] REDUCE: GlobalAveragePool`이 나옴).
    RESIZE는 align_corners bilinear입니다 (DLA bilinear는 half_pixel만 받음). BevEncode의 align_corners Resize 2개도 같은 이유로 GPU로 갈 것으로 봅니다.
  - `subgraph-limit msgs`가 0보다 크면 DLA 한도(문서: 코어당 DLA loadable 16개, 로그: `DLA supports only 16 subgraphs per DLA core`)를 넘어서 나머지가 GPU로 갔다는 뜻입니다.
  - `DLA compile-fail msgs`가 0보다 크면 known issue 4349663(3절)이 일어난 것입니다.
  - `*_hp` 엔진은 시간/배치 측정 전용입니다 (학습된 수치와 다름).
- **단일 엔진 시간:** 지연은 trtexec `GPU Compute Time`의 median이고, 엔진의 고정 batch 1회(6카메라, `_b3`는 3카메라, BevEncode는 BEV 1장)당 ms입니다.
  - DLA 엔진은 DLA 작업에 fallback/reformat layer를 더한 시간입니다.
  - `--noDataTransfers` 때문에 H2D/D2H 복사는 빠져 있습니다.
  - 전처리(리사이즈·정규화), UniDepth 출력의 cell median, voxel pooling은 포함되지 않습니다.
- **E1 check:** 판정은 기준 depth가 1~60 m인 픽셀로 합니다 (LSS bin은 4~44 m). 하늘과 먼 배경(기준 픽셀의 14~15 %가 60 m 넘음)은 `all px` 열에만 들어갑니다.
  - `OK`: median 상대오차 < 1 %이고 5 % 넘게 틀린 픽셀이 1 % 미만, NaN/Inf 없음.
  - `WRONG`: median 상대오차 > 5 % 또는 NaN/Inf가 있음. 엔진이 잘못 컴파일된 것이므로 **그 엔진의 E1 시간을 쓰지 마세요.**
  - `CHECK`: 그 사이. 정확도 경고일 뿐이고 시간은 유효합니다.
  - 이 기준은 휴리스틱입니다. 참고로 TensorRT 10.3 FP16 UniDepthV2 엔진은 FP32와 median 상대 차이 0.05~0.49 %였습니다 (arXiv 2610.27199 §6.5).
  - 엔진이 낸 image 0의 depth를 `logs/check/<엔진>.depth_img0.f32`(H×W float32)로 남기므로, 틀린 곳(하늘, 가까운 곳 등)을 나중에 볼 수 있습니다.
- **E4 동시 실행:** slowdown = 동시 실행 지연 / 단독 지연.
- **프레임 지연 (모델 계산):**
  - 직렬 GPU-only = UniDepth 단독 + CamEncode GPU 단독 (같은 정밀도, batch 6; `_hp`/`_io16`/`_b3`는 `camenc_apc_hp` GPU 엔진). 표의 `CE GPU engine (serial)` 열에 어느 엔진인지 나옵니다.
  - 직렬, 겹침 없음 = UniDepth 단독 + CamEncode DLA 단독
  - 병렬 = max(UniDepth 동시 실행 지연, CamEncode DLA 동시 실행 지연)
  - speedup = 직렬 GPU-only / 병렬
  - 프레임 합계에는 lift_prior(GPU FP16)를 더합니다. 직렬 합계에는 항상 BevEncode GPU FP16을, 병렬 합계에는 그 행의 BevEncode 엔진을 더합니다.
  - trio는 BevEncode가 DLA1에서 한 프레임 늦게 도는 pipeline입니다. 주기는 세 동시 지연의 max이고, 지연은 max(UD, CE) + lift_prior + BevEncode(DLA1)입니다.
  - split의 CamEncode는 DLA0과 DLA1의 batch 3 엔진 중 느린 쪽입니다. "DLA 단독"은 각자 단독으로 잰 값의 max입니다 (UniDepth 없이 둘만 같이 돌 때의 영향은 재지 않음).
  - load 그룹은 E4 표에만 나옵니다.
  - **E4는 엔진마다 trtexec 프로세스를 따로 띄웁니다.** Jetson에는 MPS가 없어 두 프로세스가 GPU를 시분할로 씁니다. 그래서 DLA 엔진의 GPU 조각(입출력 reformat, fallback layer)이 UniDepth의 time slice를 기다리게 되어, `CE DLA conc`와 병렬 값은 비관적(상한)입니다.
    GPU kernel이 없는 DLA 엔진(`_io16`이 성공하고 GPU layer 0개인 경우)이 진짜 겹침에 가장 가까운 측정입니다.
  - voxel pooling은 키트에 없어서 빠져 있습니다 (custom plugin 필요).
- **tegrastats 열:**
  - `GR3D %`: GPU 사용률
  - `EMC %`, `EMC MHz`, `EMC GB/s~`: 메모리 대역폭 근사치 = EMC% × EMC MHz × 64 B (AGX Orin 256-bit LPDDR5; 3200 MHz × 64 B = 204.8 GB/s).
    tegrastats의 EMC %는 현재 주파수 대비 사용률입니다. EMC 최대는 devkit flash 설정에서 3199 MHz, `-maxn` 설정에서 3200 MHz입니다. 근사치입니다.
  - `DLA0/1 act %`: DLA 클럭이 0이 아니었던 sample의 비율로, DLA가 실제로 일했는지 보여 줍니다.
  - `VDD_GPU_SOC`, `VDD_CPU_CV`, `VIN_SYS_5V0` 평균 전력 (mW), `Tj max`. 이 레일 이름은 AGX Orin 것이고, Orin NX/Nano는 `VDD_IN`, `VDD_CPU_GPU_CV`, `VDD_SOC`라 `results.csv`의 `ts_mw_<레일>` 열에만 나옵니다.
  - `ts n`은 측정 구간 안의 sample 수입니다. tegrastats와 trtexec 시계가 어긋나 구간 안 sample이 0개면 전체 sample을 쓰고 `results.csv`에 `window_filtered=fallback_unfiltered`로 표시합니다.
- `results.csv`(실행별 전체 수치)와 `frame_latency.csv`도 함께 생성됩니다.

## 8. 주의사항

1. **INT8은 calibration 없이 빌드합니다. 속도만 의미가 있고 정확도는 알 수 없습니다.**
   - calibration이 없으면 trtexec가 모든 tensor에 임시 dynamic range를 넣습니다. trtexec README도 "does not provide calibration capability"라고 씁니다.
   - 실제로 DLA INT8을 쓰려면 PTQ calibration(IInt8EntropyCalibrator2)이나 QAT 후 qdq-translator 변환이 필요합니다.
     TRT 8.6 문서에는 "DLA does not support Explicit Quantization"이라고 나옵니다. qdq-translator는 DLA SW 3.13 이상(JetPack 6.0 이상)이 필요해 JetPack 5.1에서는 못 씁니다. TRT 11.4.1은 반대로 explicit Q/DQ만 받습니다.
   - EfficientNet의 SE/Swish 구조는 INT8 PTQ에 민감하다고 알려져 있습니다.
2. **MAXN + jetson_clocks 상태에서 잰 숫자만 서로 비교할 수 있습니다.** `logs/env/power_check.txt`와 tegrastats의 GR3D/EMC MHz로 확인하세요. nvpmodel을 바꾼 뒤에는 재부팅이 필요합니다 (4절).
3. **64GB vs 32GB.** 아래 사양은 NVIDIA 자료(사양 페이지, 기술 브리프, Jetson Linux 전원 모드 표)입니다.
   - 64GB: GPU 170/85 sparse/dense INT8 TOPS (MAXN 8 TPC, 1301 MHz), DLA 2개 합계 105/52.5, DLA 최대 1.6 GHz
   - 32GB: GPU 108/54 (7 TPC, 930.75 MHz), DLA 92/46, DLA 최대 1.4 GHz (1408 MHz)
   - 메모리 대역폭은 둘 다 204.8 GB/s이고, CPU/GPU/DLA가 같은 DRAM을 씁니다.
   - 그래서 32GB에서 GPU 쪽(UniDepth)은 연산 위주 layer에서 최대 약 1.6배 느리고(170/108 = 1.57, 8×1301 / 7×930.75 = 1.60), 대역폭 위주 부분은 거의 같을 것으로 봅니다(~1.0배). DLA 쪽은 약 1.14배입니다. 모두 peak 비율로 본 추정입니다.
   - JetPack 7.2의 32GB MAXN_SUPER 모드(GPU 1301 MHz)는 이 키트 대상이 아닙니다.
   - 키트는 32GB에서도 그대로 동작하며, `results.md`의 `module_guess`(RAM 크기 기준)로 구분합니다.
   - Orin NX 8GB는 DLA가 1개라 DLA1 실험이 실패합니다. Orin NX 16GB도 10W/15W(기본) 모드에서는 DLA가 1개만 켜집니다. Orin Nano에는 DLA가 없습니다.
4. **E4는 엔진들이 쉬지 않고 도는 최악의 경합 조건입니다.**
   - 10~20 Hz로 도는 실제 pipeline에서는 덜 겹칠 수 있습니다. "병렬 = max(…)"는 두 작업이 매 프레임 동시에 시작한다고 가정한 계산입니다.
   - 공개된 Orin 사례는 하나뿐입니다 (TensorRT issue #2745, TRT 8.4, INT8). GPU 모델이 45 ms에서 DLA 1개 동시일 때 51 ms(+13%), DLA 2개 동시일 때 59 ms(+31%)가 됐고, DLA 모델은 17.7 ms에서 20.8 ms(+17.5%), 21.8 ms(+23%)가 됐습니다.
     원인은 확인되지 않았습니다 (NVIDIA 답변은 스케줄링 비효율이나 GPU-DLA 메모리 압박을 가능성으로 언급).
   - NVIDIA FAQ의 완화책: reformat이 없는 DLA I/O 형식, cuDLA, `CUDA_DEVICE_MAX_CONNECTIONS=32`.
5. **trtexec 프로세스 2개는 CUDA context 2개입니다.** 여러 context는 GPU를 시분할로 나눠 씁니다 (TensorRT issue #2745의 TensorRT 기여자 설명).
   그래서 DLA 엔진의 GPU 조각이 UniDepth의 time slice를 기다리고, E4의 동시 실행 CamEncode 시간은 비관적입니다. 한 프로세스에서 stream을 나눠 쓰는 실제 앱은 이보다 나을 수 있습니다. 동시 trtexec 2개로 재는 방법 자체는 NVIDIA FAQ가 권하는 방법입니다.
6. **DLA 엔진의 입출력은 trtexec 기본 형식(`fp32:chw`)입니다.** DLA I/O는 FP16/INT8만 되므로(형식 kDLA_LINEAR, kDLA_HWC4, kCHW16, kCHW32), 입출력에 GPU reformat layer가 붙습니다.
   `_io16` 엔진이 `fp16:chw16` 입출력으로 이를 없애 보려는 것입니다 (kCHW16은 GPU와 DLA 공통 형식). 다른 형식을 시험하려면 `EXTRA_BUILD_FLAGS`는 모든 빌드에 붙으니 `OUT=…`으로 새 폴더에서 돌리세요.
7. **CamEncode batch 6을 DLA 하나에서 돌리는 것이 기본입니다.** DLA 지연은 batch에 거의 비례한다는 보고가 있습니다.
   cuDLA-samples YOLOv5가 batch 1/2/4/8에서 3.82/7.68/15.17/30.92 ms였는데, 이는 **DRIVE Orin-X**(DLA 1331 MHz, GPU 1275 MHz, DLA INT8, TRT 8.6 / DLA 3.14, 672x672)에서 잰 값이고 Jetson AGX Orin(DLA 1.6 GHz)이 아닙니다.
   3+3 카메라로 DLA0/DLA1에 나누면 절반 가까이 될 수 있지만 측정되지 않았고, 공유 DRAM 경합이 효과를 줄일 수 있습니다. E4의 `split` 그룹이 이것을 잽니다.
8. **비교용 공개 수치:** arXiv 2610.27199의 Orin UniDepthV2 수치(S/B/L 42.50/85.01/182.06 ms)는 저자 repo의 결과 파일로 확인했습니다.
   조건은 AGX Orin 64GB devkit, JetPack 6.2, TensorRT 10.3, MAXN, FP16, trtexec GPU compute median, batch 1(export 스크립트로 확인), opset 17, 644x938입니다.
   644x938은 키트 입력 378x658보다 픽셀이 2.43배 많고 batch도 달라 E1과 직접 비교할 수 없습니다.
9. **빌드마다 결과가 조금 다를 수 있습니다.** GPU 엔진은 빌드할 때마다 tactic 선택이 달라질 수 있습니다. 숫자가 이상하면 해당 엔진과 그 엔진을 쓴 로그를 지우고 다시 빌드해 보세요 (4절의 `rm` 목록).
10. **엔진 하나 안에서도 병렬 실행이 있을 수 있습니다.** TensorRT 8.6부터(JetPack 6.x) 병렬 branch를 auxiliary stream에서 돌릴 수 있고, 기본 stream 수는 TensorRT heuristic이 정합니다 (trtexec `--maxAuxStreams`, 0이면 single stream). 키트는 기본값을 그대로 씁니다.

## 9. 검증한 것 / 못 한 것

**이 워크스테이션에서 한 것:**
- UniDepth ONNX 3개 export와 검증 (6절 수치). LSS ONNX 5개의 checker 통과와 onnxruntime 실행 재확인.
- `_hp`/`_b3` 변형 3개: checker(full) 통과, onnxruntime 실행, 원본 대비 차이 기록, batch 3이 batch 6의 앞 3장과 같음 (6절).
- `bash -n`과 shellcheck 0.11 (`scripts/run_all.sh`, 경고 0개), 모든 Python 파일 `py_compile`.
- `python3 fixtures/run_tests.py`: 합성 로그로 두 스크립트를 검사했습니다. Python 3.8과 3.13 모두 통과했습니다.
  - `parse_results.py`: DLA/GPU layer 집계, known issue 4349663 메시지와 바뀐 문구의 subgraph 한도 메시지, 지연 통계, tegrastats 측정 구간 필터와 시계가 어긋날 때의 대체 동작, `@[MHz]` 형식, pair/trio/split 프레임 지연 계산, load 그룹 제외, 실패/미완료 표시
  - `check_unidepth_output.py`: OK/CHECK/WRONG, 1~60 m 판정 범위, `-nan` 처리, depth 저장
- `fixtures/fake_bin/`의 가짜 trtexec/tegrastats로 `run_all.sh`를 처음부터 끝까지 실행했습니다 (엔진 26개, E4 38회).
  - 단계 건너뛰기/이어하기, 설정 변경 경고, 실패 기록, 배경 프로세스 종료, `OUT` 폴더, 빈 목록으로 그룹 끄기를 확인했습니다.
  - tegrastats 항목 누락 경고(가짜 tegrastats의 `FAKE_TS_NOROOT=1`), 남은 trtexec 감지, 가짜 `sudo`로 `sudo -n` 경로와 정리도 확인했습니다.
  - 가짜 trtexec가 내는 숫자는 의미 없는 값입니다.

**못 한 것:**
- **Orin이나 TensorRT에서는 아무것도 실행하지 않았습니다.**
- trtexec flag가 8.5/8.6/10.x에 있는지는 trtexec 소스(`sampleOptions.cpp`)로 확인했지만, 실제 동작은 확인하지 못했습니다. 그래서 `trtexec --help`에 없는 선택 flag는 빼도록 했습니다.
- parse가 기대하는 로그 형식도 TensorRT 8.x/10.x 출력에 대한 기억과 문서에 근거합니다. 해당 형식은 layer 배치 요약 `[DlaLayer]`/`[GpuLayer]`, `Starting inference`, `=== Performance summary ===` 줄, tegrastats 항목 이름입니다.
  해당 줄을 못 찾으면 추측하지 않고 `n/a`로 표시합니다.
- root가 아닐 때 tegrastats에서 어떤 항목이 빠지는지, devfreq가 보고하는 MAXN GPU 최대 클럭의 정확한 값은 확인하지 못했습니다 (키트는 1301 / 930.75 MHz의 99% 이상이면 통과로 봅니다).
- `_hp` 변형이 실제로 DLA에 통째로 올라가는지(비대칭 padding, SE broadcast 곱, depthwise conv에 달림), `_io16` 빌드가 되는지는 확인하지 못했습니다.
- DLA SRAM pool 기본값은 문서마다 다릅니다 (TRT guide 0.5 MiB, Jetson release notes 1 MiB). 키트는 NVIDIA 우회책대로 0.5 MiB를 명시합니다.
- `--exportLayerInfo` JSON의 reformat layer 집계는 이름에 "reformat"이 들어간 layer를 세는 best-effort입니다.
- INT8 정확도와 half_pixel 변형의 정확도는 평가하지 않았습니다.

## 10. ONNX 다시 만들기 (워크스테이션)

```bash
# hugsim pixi env (torch 2.4.1 + unidepth)에 onnx 1.17 / onnxruntime 1.20 / onnxsim 0.4.36을 얹은 venv
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" <venv>/bin/python tools/export_unidepth_b6.py \
    --backbone vits --work <scratch> --kit /home/user/orin_kit            # 378x658
#   --backbone vitl ...                                                   # ViT-L 378x658
#   --backbone vits --pixels 110000 ...                                   # 252x448
# *_hp / *_b3 변형 (onnx + onnxruntime + numpy만 필요)
CUDA_VISIBLE_DEVICES="" <venv>/bin/python tools/make_dla_variants.py --kit /home/user/orin_kit
```
