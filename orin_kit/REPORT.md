# Orin GPU/DLA 분할 타당성 보고서 (UniDepthV2 prior + LSS)

2026-11-22 작성. 대상은 Jetson AGX Orin 64GB이고, 32GB와 다른 점은 따로 적었습니다.

> **이 보고서의 Orin 숫자는 모두 인용, 추정, 가정 중 하나입니다.** 이 워크스테이션에는 Orin도 TensorRT도 없어서 키트의 측정은 아직 한 번도 실행되지 않았습니다.
> 숫자마다 출처를 붙였습니다.
> - **[인용]** 외부 측정값 (출처는 10절)
> - **[로컬]** 이 워크스테이션의 CPU 측정이나 계산
> - **[추정]** 인용값에서 계산한 값
> - **[가정]** 근거 측정이 없는 범위
>
> 추정값은 `python3 tools/report_numbers.py`로 다시 계산할 수 있습니다.

---

## 0. 결론

1. **제안 구성은 원리상 가능하지만, 지금 그래프로는 CamEncode가 DLA에 통째로 올라가지 않습니다.** 제안 구성은 UniDepth를 GPU에서, LSS CamEncode를 DLA0에서 동시에 돌리는 것입니다.
   - 걸리는 곳은 SE의 GlobalAveragePool 16개와 align_corners bilinear Resize 1개입니다.
   - GlobalAveragePool은 같은 연산인 AvgPool chain으로 바꿀 수 있습니다.
   - Resize는 half_pixel이나 nearest로 바꾸고 다시 학습(fine-tune)해야 합니다. 키트에는 시간 측정용으로만 바꾼 `*_hp` 변형을 넣었습니다.
2. **DLA에 올라가더라도 아끼는 시간이 작습니다.** GPU 시간 대부분은 UniDepth가 씁니다. 병렬화로 아낄 수 있는 최대치는 CamEncode가 GPU에서 쓰던 시간(3~8 ms, [가정])입니다.
   - 6카메라 프레임에서 ViT-S 378x658이면 2~9%, ViT-L이면 1~2%입니다 [추정].
   - 동시 실행 경합이 이 이득을 상쇄하거나 넘을 수 있습니다. 보고된 사례는 한 건이고 GPU 쪽이 +13~31% 느려졌습니다 [인용].
3. **효과가 큰 손잡이는 depth model 쪽입니다.** 6카메라, 378x658 입력에서 UniDepth는 프레임당 다음과 같이 추정됩니다 [추정]. LSS 전체는 GPU에서 9~19 ms로 가정했습니다.
   - ViT-S 78~105 ms
   - ViT-B 155~210 ms
   - ViT-L 333~450 ms

   Orin 측정에서 ViT-L은 ViT-S보다 4.3배 느립니다 [인용].
4. **권장 순서**
   1. 키트로 Orin에서 실제 시간을 잽니다.
   2. GPU만 쓰는 TensorRT FP16 직렬 구성(UniDepth → LSS)을 기준선으로 삼습니다.
   3. 시간이 부족하면 depth model 쪽부터 줄입니다: ViT-S, 입력 252x448, 몇 프레임마다 실행, 증류.
   4. DLA 분할은 다음 두 조건을 모두 만족할 때만 진행합니다.
      - E2에서 `camenc_apc_hp` INT8이 DLA subgraph 1개, GPU layer 0개로 빌드된다.
      - E4에서 병렬 프레임이 직렬 프레임보다 의미 있게 짧다.

## 1. 제안 구성과 질문

- **입력:** 6카메라 × 224x480, EfficientNet-b0 CamEncode, depth bin 41개(4~44 m), feature 64채널, 14x30 grid, BEV 200x200, BevEncode(ResNet-18 trunk + upsampling).
- **depth prior:** softmax 전에 depth logit을 기울입니다: z_d + λ·φ_d, φ_d = −(c_d − D)²/(2σ²).
  - D는 각 LSS ray 픽셀 주변 window의 UniDepthV2 metric depth median입니다.
  - 키트 그래프는 λ=1, σ=5이고 D를 4~44 m로 clip합니다.
- **제안:** UniDepth는 GPU, CamEncode는 DLA, 둘은 병렬로 돕니다. lift, voxel pooling, BevEncode는 GPU에서 돌리거나, BevEncode만 두 번째 DLA로 뺍니다.
- **질문**
  - CamEncode가 DLA에 올라가나?
  - 병렬로 돌리면 프레임이 실제로 짧아지나?
  - 더 효과가 큰 손잡이는 무엇인가?

## 2. 핵심 숫자

### 2.1 하드웨어 [인용: NVIDIA 자료, 검증 단계에서 확인]

| | AGX Orin 64GB | AGX Orin 32GB |
|---|---|---|
| GPU INT8 TOPS (sparse/dense) | 170 / 85 | 108 / 54 |
| GPU, MAXN | 8 TPC, 1301 MHz | 7 TPC, 930.75 MHz |
| DLA 2개 합계 INT8 TOPS (sparse/dense) | 105 / 52.5 | 92 / 46 |
| DLA 최대 클럭 | 1.6 GHz | 1.4 GHz (1408 MHz) |
| 메모리 | 204.8 GB/s LPDDR5 (256-bit, 3200 MHz). CPU, GPU, DLA가 공유 | 같음 |
| nvpmodel 모드 | 0=MAXN, 1=15W, 2=30W(기본), 3=50W | 0=MAXN, 1=15W, 2=30W(기본), 3=40W |

- **DLA 비중:** MAXN에서 DLA 2개는 모듈 INT8 peak의 38%입니다. 15W에서는 74%입니다.
- **DLA 하나와 GPU 비교:** 같은 네트워크에서 DLA 하나가 GPU보다 1.5~2.7배 느렸습니다. 출처는 HaX-CoNN(TRT 8.4)이고 precision은 밝히지 않았습니다. 예를 들어 ResNet-18은 0.74 vs 0.41 ms, ResNet-50은 1.67 vs 0.91 ms입니다.
- **정밀도:** Orin DLA는 INT8용입니다. 같은 클럭의 Xavier와 비교하면 INT8 conv는 약 4배 빠르고 FP16 conv는 약 40% 느립니다. DLA FP16 TOPS는 공개되지 않았습니다.
- **32GB [추정]**
  - GPU 쪽은 연산이 많은 layer에서 최대 약 1.6배 느립니다(170/108 = 1.57, 8×1301 / 7×930.75 = 1.60).
  - 메모리 대역폭에 묶인 부분은 대역폭이 같아서 거의 같습니다(~1.0배).
  - DLA 쪽은 약 1.14배입니다. 모두 peak 비율로 본 값입니다.
  - JetPack 7.2의 32GB MAXN_SUPER 모드(GPU 1301 MHz)는 이 보고서 대상이 아닙니다.
- **다른 모듈:** Orin NX 16GB는 DLA가 2개지만 10W와 15W(기본) 모드에서는 1개만 켜집니다. Orin NX 8GB는 DLA가 1개이고, Orin Nano에는 DLA가 없습니다.

### 2.2 연산량 [로컬: fvcore MAC]

| | 6카메라 한 프레임 | 비고 |
|---|---|---|
| LSS CamEncode | 15.99 GMAC | Up block 10.97 (69%), EfficientNet-b0 trunk 4.87, depthnet 0.14 |
| LSS BevEncode | 31.26 GMAC | up1+up2 decoder가 80% |
| LSS 합계 | 47.25 GMAC (94.5 GFLOP) | CamEncode 34%, BevEncode 66% |
| UniDepthV2-S, 378x658 | 522 GMAC (이미지당 87.0) | LSS의 11.0배. decoder가 이미지당 44.8 GMAC로 51% |
| UniDepthV2-B, 378x658 | 1400 GMAC (233.4) | LSS의 29.6배 |
| UniDepthV2-L, 378x658 | 3765 GMAC (627.5) | LSS의 79.7배 |

- 378x658은 1600x900 원본을 넣었을 때 UniDepth `infer()`가 resolution_level 0에서 고르는 크기입니다. 키트와 prior 정확도 연구 모두 이 크기를 씁니다.
- 224x480 crop을 넣으면 308x658이 됩니다.

### 2.3 UniDepth의 Orin 시간

**[인용] 측정값.** AGX Orin 64GB devkit, JetPack 6.2, TensorRT 10.3, MAXN, FP16, batch 1, trtexec GPU compute median입니다.
출처는 arXiv 2610.27199와 저자 repo의 `results/speed/new_methods.json`이고, 검증 단계에서 repo 값과 대조했습니다.

| 입력 (token 수) | ViT-S | ViT-B | ViT-L |
|---|---|---|---|
| 644x938 (3082) | 42.5 ms | 85.0 ms | 182.1 ms |
| 1302x1890 (12555) | 279.1 ms | 579.6 ms | 1250.1 ms |

- 같은 논문 §6.5: explicit attention으로 export한 FP16 엔진은 FP32와 median 상대 차이 0.05~0.49% 안에서 일치했습니다.
- 측정 중 GPU+SOC 전력은 43~49 W였습니다.
- 644x938은 키트 입력 378x658보다 픽셀이 2.43배 많습니다. 그래서 이 값에 6을 곱한 0.25 / 0.5 / 1.1 s는 이 파이프라인의 프레임 시간이 아닙니다.

**[추정] 이 파이프라인의 입력 크기에서, 6카메라 프레임당 시간**

| 입력 (token 수) | ViT-S | ViT-B | ViT-L |
|---|---|---|---|
| 378x658 (1269) | 78~105 ms (맞춤 93) | 155~210 ms (183) | 333~450 ms (391) |
| 252x448 (576) | 27~48 ms (40) | – | – |

- **계산 방법:** 644x938 측정값을 token 비율로 줄였습니다.
  - 범위의 짧은 쪽은 지수 1.34입니다. 두 측정점 사이의 실제 기울기이고 ViT-S 1.340, B 1.367, L 1.372입니다.
  - 긴 쪽은 선형(지수 1.0)입니다.
  - 괄호 안 값은 두 측정점을 지나는 bT + cT² 맞춤값입니다.
- **batch:** batch 1 × 6으로 계산했습니다. 키트의 batch 6 엔진은 이미지당 조금 더 빠를 수 있습니다.
- **모델 간 비율 (Orin 측정):** ViT-L/ViT-S는 4.3배(644x938)와 4.5배(1302x1890), ViT-B/ViT-S는 2.0배입니다.
  - MAC 비율은 7.2배와 2.7배, CPU forward 비율은 6.1배라서, Orin 예산에는 4.3배를 쓰는 것이 맞습니다.

### 2.4 LSS의 Orin 시간 [가정]

이 모델을 Orin에서 잰 값은 없습니다. 아래 범위를 가정했습니다.

| 단계 (GPU FP16, 6카메라) | 가정 |
|---|---|
| CamEncode | 3~8 ms |
| BevEncode | 5~10 ms |
| prior + softmax + lift + splat | ~1 ms |
| 합계 | 9~19 ms |

- **근처의 실제 측정 [인용]**
  - BEVDet-R50(6×256×704, AGX Orin, JetPack 5.1.1, TRT 8.5.2): image stage 17.0 ms(FP16) / 10.3 ms(INT8), BEV stage(128×128) 5.7 / 4.0 ms, BEV pool 약 0.6 ms
  - Fast-BEV: 200×200 3D encoder 12.2 ms(INT8, TRT 8.4)
- **DLA의 CamEncode [추정]:** INT8로 DLA 하나에 통째로 올라가면 3.8~9.7 ms입니다.
  - 31.98 GOP를 DLA 하나의 실효 처리량으로 나눈 값입니다. 처리량은 NVIDIA DLA-SW의 ResNet-50과 SSD-MobileNetV1 수치에서 역산한 8.35~3.3 TOPS입니다.
  - FP16이거나 GPU fallback이 끼면 더 느립니다.
  - 병렬 구성에서는 이 시간이 UniDepth보다 짧아서 프레임 시간에 직접 들어가지 않습니다.

### 2.5 GPU와 DLA를 같이 돌릴 때의 경합 [인용, 사례 한 건]

- **TensorRT issue #2745:** Orin, TRT 8.4, INT8이고 모델 이름과 batch는 밝히지 않았습니다.

  | 모델 | 단독 | DLA 1개 / GPU 동시 | GPU와 DLA 2개 모두 동시 |
  |---|---|---|---|
  | GPU 모델 | 45 ms | 51.05 ms (+13%, DLA 1개 동시) | 59 ms (+31%) |
  | DLA 모델 | 17.68 ms | 20.78 ms (+17.5%, GPU 동시) | 21.8 ms (+23%) |

- **원인은 확인되지 않았습니다.** NVIDIA는 답변에서 스케줄링 비효율이나 GPU와 DLA 사이의 메모리 압박(주로 큰 batch)을 가능성으로 들었습니다. issue는 해결 없이 닫혔습니다. 공유 LPDDR5 대역폭 때문이라고 단정할 근거는 없습니다.
- **HaX-CoNN(TRT 8.4):** 네트워크 두 개를 GPU와 DLA에 하나씩 나눈 단순 분할이 둘 다 GPU에서 돌린 경우보다 느렸습니다(4.58 vs 3.95 ms, +16%).
  - 다른 실험에서는 −2%와 +3%였습니다.
  - 네트워크 하나가 경합으로 느려진 정도를 잰 값이 아닙니다.
- **NVIDIA FAQ의 완화책:** GPU reformat이 필요 없는 DLA I/O 형식, cuDLA, `CUDA_DEVICE_MAX_CONNECTIONS=32`

## 3. 직렬 vs 병렬 프레임 [추정]

6카메라 한 프레임의 ms입니다. UniDepth 범위 말고는 모두 2.4절의 가정에서 나온 값입니다.

| UniDepth | UniDepth | 직렬 GPU-only | 병렬 (CamEncode는 DLA0) | 최대 절약 |
|---|---|---|---|---|
| ViT-S 378x658 | 78~105 | 87~124 | 84~130 | 3~8 ms = 2~9% |
| ViT-B 378x658 | 155~210 | 164~229 | 162~249 | 1~5% |
| ViT-L 378x658 | 333~450 | 342~469 | 339~521 | 1~2% |
| ViT-S 252x448 | 27~48 | 36~67 | 33~65 | 5~22% |

- **직렬** = UniDepth + CamEncode(GPU) + BevEncode(GPU) + prior/lift/splat
- **병렬** = UniDepth(경합으로 느려짐) + BevEncode + prior/lift/splat
  - 짧은 쪽(모델 A)은 UniDepth가 DLA가 도는 동안만 +13% 느려진다고 본 값입니다.
  - 긴 쪽(모델 B)은 UniDepth 전체가 +13% 느려진다고 본 값입니다. +13%는 DLA 1개가 동시에 돌 때의 단일 측정값입니다.
- **절약의 상한:** 아낄 수 있는 것은 CamEncode의 GPU 시간뿐입니다. 경합으로 늘어나는 시간이 그보다 크면 병렬이 오히려 느립니다.
- **3개 동시(BevEncode를 DLA1로):**
  - GPU와 DLA 2개가 모두 돌 때의 측정 최악값(+31%)을 쓰면 ViT-S 378x658 UniDepth만 102~138 ms입니다.
  - 비관적인 쪽은 GPU-only 직렬 프레임 전체(87~124 ms)보다 깁니다. pipeline이라 지연도 한 프레임 늘어납니다.
- **실측으로 바꾸기:** 키트의 E4(pair, trio, split 그룹)가 이 표를 실측으로 바꿉니다.
  - E4는 엔진마다 trtexec 프로세스를 따로 띄웁니다. DLA 엔진의 GPU 조각은 UniDepth와 GPU를 시분할로 나눠 쓰므로, 동시 실행 CamEncode 시간은 비관적인 값입니다.
  - GPU kernel이 없는 `camenc_apc_hp_io16` 변형이 이 효과를 덜어 줍니다.

## 4. CamEncode를 DLA에 올릴 수 있나

### 4.1 지금 그래프의 걸림돌 [인용: TensorRT 문서·헤더·parser 소스, 검증 단계에서 확인]

1. **SE GlobalAveragePool 16개**
   - **문제:** TensorRT ONNX parser는 이를 Reduce layer로 가져옵니다. DLA Reduce는 MAX만 지원합니다(TRT 10.x/11.x; 8.6 문서에는 DLA Reduce가 아예 없음).
     DLA pooling window는 8 이하인데 가장 작은 SE map도 7x15입니다. 그래서 GPU로 떨어집니다. NVIDIA DLA tutorial 로그에도 `[GpuLayer] REDUCE: GlobalAveragePool`이 나옵니다.
   - **해결:** window 8 이하 AveragePool chain으로 바꿉니다. 37개로 수학적으로 같은 연산이고, 최대 차이는 1.2e-5입니다 [로컬].
     DLA pooling 제한은 window [1,8], padding [0,7], stride [1,16]이고, INT8에서는 입력과 출력 scale이 같아야 합니다.
   - **키트:** `camenc_apc`
2. **bilinear Resize align_corners** (CamEncode Up block 1개, BevEncode 2개)
   - **문제:** DLA의 bilinear는 half_pixel만 받습니다(IResizeLayer, TRT 8.6/10.3). 배율은 정수 1~4입니다(nearest는 1~32).
   - **해결:** half_pixel이나 nearest로 바꾸고 fine-tune합니다.
   - **키트:** `*_hp`는 시간 측정 전용입니다 [로컬].
     - CamEncode 출력 차이: 최대 1.96, 평균 0.15 (출력 최대값 10.0)
     - BevEncode 출력 차이: 최대 14.3, 평균 1.53 (출력 최대값 31.4)
3. **단독 Pad**
   - **문제:** DLA에서 지원하지 않습니다(TensorRT에서는 "See RFE").
     onnxsim이 Pad를 conv padding으로 접어 넣어서 비대칭 padding conv 5개가 남았는데, DLA가 비대칭 padding을 받는지는 문서에 없습니다.
   - **키트:** E2에서 확인
4. **DLA loadable 한도**
   - **문제:** 코어당 16개입니다. 한도를 넘으면 나머지가 GPU로 갑니다. 로그는 `DLA supports only 16 subgraphs per DLA core`입니다.
   - **키트:** E2의 subgraph 수
5. **SE broadcast 곱** (N,C,1,1)×(N,C,H,W)
   - **문제:** TRT 10.x/11.x 문서에는 DLA 지원(NC11)으로 나오고, 8.6 문서에는 없습니다.
     TRT 10.0~10.10 release notes에 N111 broadcast의 DLA 정확도 known issue가 있습니다.
   - **키트:** E2
6. **depthwise conv 16개**
   - **문제:** DLA에서 비효율적이라, MAC에 비해 느릴 수 있습니다.
   - **키트:** E2 시간
7. **INT8 calibration**
   - 6절 참고. 키트의 INT8은 calibration이 없어서 시간만 의미가 있습니다.

UniDepth는 DLA에 올릴 수 없습니다. activation끼리의 MatMul, token 축 Softmax, LayerNorm, Erf가 TensorRT를 통해 DLA에서 돌지 않습니다. UniDepth는 GPU에 남습니다.

### 4.2 대안 (모두 미측정)

- **SE 없는 trunk:** EfficientNet-Lite0나 ResNet-18/34로 바꿉니다. 재학습이 필요합니다.
  wf1 조사에 따르면 NVIDIA는 이 네트워크들을 DLA에 통째로 올라가는 예로 듭니다.
- **trunk만 DLA:** Up과 depthnet은 GPU에서 돌립니다. 그러면 GPU에 11 GMAC이 남아서 이득이 더 줄어듭니다.
- **3+3 분할:** 6카메라를 3+3으로 나눠 DLA0과 DLA1에서 돌립니다. 키트의 split 그룹이 이것을 잽니다.
  절반이 될지는 측정하지 않았고, 공유 DRAM 경합이 효과를 줄일 수 있습니다.
- **증류:** prior를 LSS depth head에 증류해서 추론 때 UniDepth를 빼는 방향입니다(아이디어, 미검증).

## 5. depth model 쪽 선택지

### 5.1 비용과 prior 정확도

정확도는 LSS 14x30 cell depth를 CARLA GT와 비교한 값입니다 [로컬, CPU].

| 모델 / 입력 | Orin 6카메라 [추정] | 48 sedan scene AbsRel (δ1) | 12 sedan / 6 bus frame AbsRel |
|---|---|---|---|
| ViT-L 378x658 | 333~450 ms | 0.146 (0.816) | 0.1845 / 0.2295 |
| ViT-B 378x658 | 155~210 ms | – | 0.185 / 0.305 (bus median 비율 0.77) |
| ViT-S 378x658 | 78~105 ms | 0.159 (0.773) | 0.186 / 0.231 |
| ViT-S 252x448 | 27~48 ms | 0.198 (0.723) | 0.220 / 0.227 |
| ViT-S 196x336 | – | – | 0.369 / 0.324 (무너짐) |
| Depth Anything V2-S metric, 518 | – | – | 0.584 / 0.395 (부적합) |

- **낮 장면만 (sedan):** ViT-L 0.126, ViT-S 0.136, ViT-B 0.143
- **30~45 m (48 scene):** ViT-L 0.219, ViT-S 0.256
- **밤 장면:** 모든 크기에서 오차가 약 2배입니다.
- **252x448로 줄일 때의 비용:** 48 sedan scene +0.039, 12 sedan frame +0.034, bus(6 scene) −0.004
- **데이터 출처:** 48 scene의 ViT-L cell은 GPU cache(fp16 autocast)에서 가져왔고, CPU 결과와 0.2% 안에서 맞췄습니다.
- **cell 정확도는 BEV IoU의 대용치일 뿐입니다.** RoboGeo의 IoU 향상은 ViT-L cell로 fine-tune한 뒤에 나왔습니다. prior를 ViT-S나 저해상도로 바꾸면 cell cache를 다시 만들고 다시 fine-tune해서 IoU를 확인해야 합니다.

### 5.2 손잡이 정리

- **모델 크기:** ViT-L에서 ViT-S로 바꾸면 Orin에서 약 4.3배 빨라집니다 [인용 비율].
  정확도는 48 scene에서 AbsRel +0.013이고, 먼 거리에서 더 나빠집니다. ViT-B는 bus에서 깊이를 23% 짧게 봐서 쓸모가 적습니다.
- **입력 해상도:** ViT-S를 378x658에서 252x448로 줄이면 78~105 ms가 27~48 ms가 됩니다 [추정]. sedan AbsRel은 +0.04입니다.
- **실행 주기:** 매 프레임 대신 N 프레임마다 돌릴 수 있습니다. prior가 soft라 가능성이 있지만 정확도 영향은 검증하지 않았습니다.
- **정밀도:** FP16을 씁니다. wf1 조사에서 ViT INT8은 이득이 작거나 오히려 느렸습니다. Orin Nano ViT-S에서 +3%였고, 다른 보고에서는 2~6배 느렸습니다(이번 검증에서 다시 확인하지 않음).
- **증류:** UniDepth를 작은 CNN이나 LSS depth head로 증류하면 DLA에서 돌리거나 UniDepth를 아예 뺄 수 있습니다(미검증).
- **라이선스:** wf1 조사에 따르면 UniDepth는 CC BY-NC 4.0(비상업)입니다. 이번 검증에서 다시 확인하지 않았습니다. 제품에 쓸 계획이면 먼저 확인해야 합니다.

## 6. 소프트웨어와 버전 주의 [인용, 검증 단계에서 확인]

| JetPack | TensorRT | DLA SW | 이 키트에서 |
|---|---|---|---|
| 5.1.x | 8.5.2 | 3.12.1 | UniDepth 빌드 실패 예상. LSS 실험과 E4 `load` 그룹은 동작 |
| 6.0 | 8.6.2 | 3.14.1 | 동작 예상. known issue 4349663 있음 |
| 6.1 / 6.2 | 10.3.0 (CUDA 12.6.10) | release notes 표기 "3.1" | **권장.** known issue 4349663 있음 |
| 7.2 / 7.2.1 | 7.2.1은 10.16.2 | DLA 사용 불가 | 대상 아님 |
| 7.2.2 이후 | 11.4.1 | AGX Orin만 DLA 지원. strongly typed, explicit Q/DQ만 가능 | 대상 아님 (7.2.2 출시 여부는 확인 못 함) |

- **JetPack 5.1에서 UniDepth가 실패하는 이유:** opset-17 LayerNormalization은 TRT 8.6 parser부터 지원합니다(8.5-GA operator 표에 N).
  reflect Pad는 TRT 8.5.2 parser에서도 이미 지원합니다(SliceMode::kREFLECT).
- **known issue 4349663 (JetPack 6.0/6.1/6.2):** DLA subgraph가 통째로 컴파일에 실패하고 GPU로 넘어갈 수 있습니다. 로그는 `{ForeignNode[...]} cannot be compiled by DLA, falling back to GPU`입니다.
  - NVIDIA의 우회책은 `--memPoolSize=dlaSRAM:0.5`이고, 키트는 DLA 빌드에 기본으로 넣습니다(`DLA_SRAM_MIB`).
  - 기본 DLA SRAM pool 크기는 문서마다 다릅니다(TRT guide는 0.5 MiB, Jetson release notes는 1 MiB).
  - parse 결과의 `DLA compile-fail msgs` 열이 이 메시지 수를 셉니다.
- **nvpmodel을 바꾼 뒤에는 재부팅합니다.**
  - 기본 30W(4 TPC)에서 MAXN(8 TPC)으로 가면 TPC mask가 바뀌어 재부팅이 필요합니다.
  - TRT 8.x와 10.0~10.2 release notes에는 nvpmodel 변경 뒤 재부팅이 필요한 DLA 클럭 문제도 있습니다.
  - NVIDIA는 MAXN이 TDP에서 throttle할 수 있다고 경고합니다. `-maxn` 설정으로 flash하지 않았다면 오래 무거운 부하를 주지 말라고 합니다.
- **trtexec의 `--int8 --fp16`:** "가능한 layer는 INT8, 나머지는 FP16"이 아닙니다.
  - implicit quantization에서 TensorRT는 scale이 있고 더 빠를 때만 INT8을 고르고, 나머지는 FP32나 FP16으로 둡니다. GPU 엔진에는 FP32 layer가 남을 수 있습니다.
  - DLA에는 FP32가 없고, INT8 Sigmoid/TanH는 FP16으로 올려 실행합니다.
- **calibration 없는 INT8:** trtexec는 모든 tensor에 임시 dynamic range를 넣습니다(trtexec README: "does not provide calibration capability"). 그래서 키트의 INT8 엔진은 시간만 의미가 있습니다.
  - 실제 DLA INT8에는 PTQ calibration(IInt8EntropyCalibrator2)이나 QAT 후 qdq-translator 변환이 필요합니다.
  - qdq-translator는 DLA SW 3.13 이상(JetPack 6.0 이상)이 필요합니다.
  - TRT 8.6에는 "DLA does not support Explicit Quantization"이라고 나옵니다. TRT 11.4.1은 반대로 explicit Q/DQ만 받습니다.
- **엔진 하나 안의 병렬 실행:** TensorRT 8.6부터(JetPack 6.x) 병렬 branch를 auxiliary stream에서 돌릴 수 있습니다.
  - 기본 stream 수는 TensorRT heuristic이 정합니다. `setMaxAuxStreams`나 trtexec `--maxAuxStreams`로 바꾸고, 0이면 single stream입니다.
  - "엔진 하나 안에서는 layer를 순서대로 실행한다"는 설명은 TRT 8.5(JetPack 5.1)에서만 맞습니다.
  - 엔진 사이의 동시 실행은 stream을 나눠야 합니다. 같은 stream에 넣으면 직렬이고, TensorRT 8.5부터 DLA 작업도 cuDLA로 CUDA stream 순서를 따릅니다.
  - DLA 사용은 직접 지정해야 하고(`--useDLACore`), GPU fallback은 성능이 아니라 지원 여부로 정해집니다.
- **SDPA export 문제 (미확인)**
  - **보고 내용:** torch SDPA export 패턴(q와 k에 각각 √s를 곱함)을 TensorRT 10.3이 잘못 fuse한다는 보고가 있습니다. 출처는 제3자뿐입니다(Orin 벤치마크 repo, 블로그).
  - **확인 못 한 것:** NVIDIA가 확인한 영향 범위("≤10.7")와 수정 버전("10.8")은 확인하지 못했습니다.
  - **키트의 대응:** attention을 softmax((q·s)kᵀ)v로 export했고, E1 check로 엔진 출력을 확인합니다.
  - **별도 문제:** E1 check는 TRT 10.3의 다른 미해결 ViT 문제도 잡습니다. issue #4723은 DINOv3 FP16 문제이고, 한 댓글은 원인을 qkv Reshape→Split→Squeeze의 layout 오류로 봤습니다.
- **LayerNorm:** opset 17의 native LayerNormalization은 TensorRT가 FP32로 계산합니다. parser가 stash_type(기본 FP32)으로 compute precision을 정합니다.
  opset 14처럼 쪼갠 LayerNorm은 ViT-B와 L에서 FP16 overflow가 납니다. |x−mean|이 B는 324, L은 609까지 올라가 한도 255.9를 넘습니다 [로컬].
- **UniDepth 공식 exporter:** antialias resize를 경고 없이 일반 bilinear로 씁니다. 그래서 최대 1.47 m(S)와 1.90 m(L)의 오차가 납니다 [로컬]. 키트 ONNX는 이를 상수 MatMul로 고쳤습니다.

## 7. 키트 (`/home/user/orin_kit`)

- **무엇을 재나:** UniDepth GPU FP16 시간과 출력 정확성(E1, E1 check), CamEncode의 GPU/DLA 배치와 시간(E2), BevEncode(E3), 동시 실행(E4), prior 비용(E5), tegrastats(E6)입니다.
- **엔진:** ONNX 11개, 엔진 26개입니다.
  - 새로 넣은 엔진은 `camenc_apc_hp`(GPU FP16/INT8, DLA0 FP16/INT8), `camenc_apc_hp_io16`(DLA0 FP16/INT8), `camenc_apc_hp_b3`(DLA0과 DLA1, INT8), `bevenc_hp`(DLA1 INT8)입니다.
- **E4 그룹 (38회):**
  - pair: UniDepth 3종 × CamEncode DLA 엔진 4종
  - trio: 3개
  - split(3+3 카메라): 1개
  - load(UniDepth 없음, JetPack 5.1에서도 동작): 1개
- **실행** (자세한 것은 `README.md`)
  ```bash
  sudo nvpmodel -m 0 && sudo reboot          # MAXN (모드가 바뀌면 재부팅)
  sudo jetson_clocks                         # 재부팅 뒤 (클럭 고정)
  tmux new -s kit                            # 그 안에서 다음 줄을 실행
  sudo -v && cd ~/orin_kit && bash scripts/run_all.sh 2>&1 | tee run.log
  ```
- **예상 시간:** 2~3.5시간입니다(추정).
- **결과:** 끝나면 `results_<날짜>.tar.gz` 하나를 보내 주시면 됩니다.
- **먼저 볼 것**
  1. E1 check가 `OK`이거나 `CHECK`인지(`WRONG`이면 그 엔진의 시간은 무효)
  2. E1의 UniDepth ms
  3. E2의 `camenc_apc_hp__dla0_int8` 행: DLA subgraph 1개, GPU layer 0개인지
  4. Frame latency 표의 speedup과 UD slowdown

## 8. 검증한 것 / 못 한 것

**이 워크스테이션에서 한 것 (CPU)**
- **ONNX 검증:** 11개 모두 onnx.checker를 통과했습니다(full).
  - UniDepth: onnxruntime 대 PyTorch 최대 0.0203 m(상대 1.0e-4~1.4e-4)
  - LSS: camenc와 avgpoolchain 변형 차이 1e-5 수준
  - `*_hp` 변형: 원본 대비 차이를 기록했습니다(4.1절).
  - batch 3 변형: batch 6 출력의 앞 3장과 정확히 같습니다(차이 0.0).
- **스크립트 테스트**
  - `bash -n`과 shellcheck 0.11(경고 0개), Python `py_compile`
  - 합성 fixture 테스트(Python 3.8, 3.13)
  - 가짜 trtexec/tegrastats로 `run_all.sh` 전체 실행
- **숫자 대조:** 검증 단계에서 이 보고서의 숫자를 원 자료와 계산으로 대조했습니다.

**확인하지 못한 것**
- **Orin과 TensorRT에서는 아무것도 실행하지 않았습니다.**
  - LSS의 GPU/DLA 시간, 378x658·batch 6 UniDepth 시간, 경합 크기는 모두 가정이나 추정입니다.
  - `*_hp` 변형이 실제로 DLA에 통째로 올라가는지는 확인하지 못했습니다. 비대칭 padding, NC11 broadcast, depthwise conv에 달려 있습니다.
  - FP16 chw16 I/O를 쓴 INT8 DLA 빌드(`*_io16`)가 되는지도 확인하지 못했습니다.
- **문서·출처로 확인 못 한 것**
  - SDPA 오컴파일의 TensorRT 버전 범위와 수정 버전
  - TRT 10.3에서 16-subgraph 경고의 정확한 문구
  - 보관된 TRT 10.3 DLA layer 목록 (10.3 동작은 10.x 문서, 10.3 release notes, 10.3 헤더로 추정)
  - JetPack 7.2.2 출시 여부
  - root가 아닐 때 tegrastats에서 빠지는 항목
  - DLA SRAM pool 기본값
  - devfreq가 보고하는 MAXN GPU 최대 클럭의 정확한 값 (키트는 1301 / 930.75 MHz의 99% 이상이면 통과)
- **3+3 분할이 DLA 시간을 절반으로 줄이는지**는 측정하지 않았습니다.
- **정확도:** INT8(calibration 없음)과 half_pixel 변형의 정확도는 평가하지 않았습니다.
- **UniDepth 논문의 A6000 표:** "0.29 / 0.82 / 2.17 TFLOPs"는 MAC으로 센 값으로 보이지만 확인하지 못했습니다. 로컬 GFLOP(= 2 × GMAC)와 섞지 마세요.

## 9. 이전 설명에서 바로잡은 것

1. **"ViT-S가 ViT-L보다 약 6배 싸다"**
   - 6.1배는 CPU forward 비율이고 MAC 비율은 7.2배입니다.
   - Orin TensorRT FP16 측정으로는 4.3배(644x938)와 4.5배(1302x1890)입니다.
2. **"6카메라 ViT-S encoder는 약 190 GMAC"**
   - encoder만 센 값입니다. ViT-S MAC의 51%가 decoder입니다.
   - 전체 모델(378x658)은 프레임당 522 / 1400 / 3765 GMAC입니다.
3. **"UniDepth는 6카메라에 0.25 / 0.5 / 1.1 s"**
   - 644x938(0.6 MP) 기준 값입니다.
   - 실제 입력 378x658에서는 78~105 / 155~210 / 333~450 ms로 추정합니다.
4. **"308x658에서 ViT-S 60~85 ms/프레임"**
   - 308x658은 224x480 crop을 넣을 때의 크기입니다. 키트와 prior 연구는 1600x900 원본을 넣어 378x658입니다(token 23% 더 많음).
   - 그 계산의 ViT-L 값도 253~367 ms가 맞습니다(240~370이 아님).
5. **"경합 +13%가 최악"**
   - +13%는 DLA 1개가 동시에 돌 때의 단일 측정값입니다.
   - 최악 측정값은 GPU와 DLA 2개가 모두 돌 때 GPU 모델 +31%, DLA 모델 +23%입니다.
6. **"공유 메모리 대역폭 때문에 GPU +13~31%, DLA +17~23% 느려진다"**
   - 숫자는 맞지만, 대역폭이 원인이라는 근거가 없습니다(2.5절). 사례도 한 건뿐입니다.
7. **"HaX-CoNN: 단순 GPU+DLA 4.58 ms vs GPU만 3.95 ms"**
   - 네트워크 두 개를 가속기 하나씩에 나눈 비교입니다. 대역폭 경합만의 수치가 아닙니다.
8. **"32GB GPU는 CUDA core 비율로 1.14배"**
   - 32GB GPU는 클럭도 낮습니다(930.75 vs 1301 MHz). core × clock은 1.60배로 TOPS 비율과 같습니다.
   - 현실적인 범위는 ~1.0배(대역폭 위주)에서 ~1.6배(연산 위주)입니다.
9. **"cuDLA-samples YOLOv5: batch 1/2/4/8에서 3.82/7.68/15.17/30.92 ms"**
   - 이 수치는 DRIVE Orin-X에서 잰 값입니다. DLA 1331 MHz, GPU 1275 MHz, INT8, TRT 8.6 / DLA 3.14, 672x672입니다.
   - Jetson AGX Orin(DLA 1.6 GHz)의 값이 아닙니다.
10. **"reflect Pad는 TensorRT 8.6부터 지원"**
    - 틀렸습니다. TRT 8.5.2 parser가 이미 지원합니다.
    - JetPack 5.1에서 UniDepth 빌드가 실패할 것이라는 예상은 LayerNormalization 때문입니다.
11. **"TensorRT ≤10.7에서 SDPA 패턴 오컴파일, NVIDIA 관계자가 10.8에서 해결됐다고 함"**
    - 확인하지 못했습니다. wf1은 TensorRT issue #4333을 근거로 들었는데, 검증 단계는 이 issue를 확인하지 않았습니다.
    - 검증 단계가 확인한 #4723은 다른 문제입니다. 미해결 DINOv3 ViT FP16 버그이고, NVIDIA 답변도 10.8 언급도 없습니다.
    - 그래서 영향 범위는 "TRT 10.3에서 보고됨(제3자)"으로만 둡니다.
12. **"`--int8 --fp16` = 가능한 layer는 INT8, 나머지 FP16"**
    - 정확하지 않습니다(6절). FP32 layer가 남을 수 있습니다.
13. **"엔진 하나 안에서도 기본은 layer를 순서대로 실행"**
    - TRT 8.6 이후에는 맞지 않습니다(6절, auxiliary stream).
14. **"arXiv 2610.27199 Orin 수치는 확인하지 않은 인용"**
    - 저자 repo의 결과 파일과 export 스크립트로 확인했습니다. batch 1은 export 스크립트에서 확인했습니다.
15. **"EfficientNet-b0 backbone은 224×480에서 약 1 GMAC"**
    - trunk만 보면 맞습니다(카메라당 0.81 GMAC).
    - DLA로 옮기는 CamEncode 전체는 Up block을 포함해 카메라당 2.67 GMAC(프레임당 16 GMAC)이고, 69%가 Up block입니다.

## 10. 출처

- **UniDepth Orin 측정**
  - arXiv 2610.27199: https://arxiv.org/abs/2610.27199
  - 저자 repo: https://github.com/nodarhub/orin-depth-benchmark (`results/speed/new_methods.json`, `methods/unidepth/export_onnx.py`)
- **Jetson 전원 모드, 클럭, TPC, DLA 코어 수**
  - Jetson Linux r36.4.3 power 문서: https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/SD/PlatformPowerAndPerformance/JetsonOrinNanoSeriesJetsonOrinNxSeriesAndJetsonAgxOrinSeries.html
- **tegrastats**
  - https://docs.nvidia.com/jetson/archives/r36.4.3/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html
- **Orin 사양과 기술 브리프**
  - https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/
  - https://www.nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf
- **JetPack release notes**
  - 5.1: https://docs.nvidia.com/jetson/jetpack/5.1/release-notes/index.html
  - 6.0: https://docs.nvidia.com/jetson/archives/jetpack-archived/jetpack-60/release-notes/index.html
  - 6.1: https://docs.nvidia.com/jetson/jetpack/6.1/release-notes/index.html
  - 6.2: https://docs.nvidia.com/jetson/archives/jetpack-archived/jetpack-62/release-notes/index.html
- **TensorRT 문서**
  - DLA 사용: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-with-dla.html
  - DLA layer 제한: https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dla-layer-restrictions.html
  - quantized type: https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-quantized-types.html
  - TRT 8.6.1 문서와 release notes: https://archive.docs.nvidia.com/tensorrt/tensorrt-861/
  - 10.x → 11.x trtexec 이전 안내: https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-trtexec.html
- **TensorRT 소스**
  - 헤더(`NvInfer.h`)와 trtexec(`samples/common/sampleOptions.cpp`, `sampleEngines.cpp`), release 8.5/8.6/10.3: https://github.com/NVIDIA/TensorRT
  - ONNX parser(`operators.md`, op importer), release 8.5-GA/8.6-GA/10.3-GA: https://github.com/onnx/onnx-tensorrt
- **NVIDIA DLA 자료**
  - DLA-SW(FAQ, operator 표, qdq-translator): https://github.com/NVIDIA/Deep-Learning-Accelerator-SW
  - cuDLA-samples: https://github.com/NVIDIA-AI-IOT/cuDLA-samples
  - DLA tutorial: https://github.com/NVIDIA-AI-IOT/jetson_dla_tutorial
- **경합 사례와 TensorRT issue**
  - 경합: https://github.com/NVIDIA/TensorRT/issues/2745
  - DINOv3 ViT FP16 문제: https://github.com/NVIDIA/TensorRT/issues/4723
  - HaX-CoNN: https://arxiv.org/abs/2308.05869
- **BEV 파이프라인 Orin 측정**
  - BEVDet TensorRT: https://github.com/LCH1238/bevdet-tensorrt-cpp
  - Fast-BEV: https://arxiv.org/abs/2301.12511
- **로컬 결과 (이 워크스테이션)**
  - wf1 결과 JSON (`local.lss_graph`, `local.unidepth_export`, `local.prior_quality`)
  - `tools/export_reports/*.json`
  - `tools/report_numbers.py`
