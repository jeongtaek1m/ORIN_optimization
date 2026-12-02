# GPU/DLA 분할과 BEV 배포 관련 연구 정리 (UniDepthV2 prior + LSS, Jetson AGX Orin)

근거 자료는 `related_gpudla.json`과 `related_opt.json`(둘 다 2026-11-22 검증 패스)이고, 보조로 `orin_kit/REPORT.md`를 썼습니다. 신뢰도 medium 이상인 문헌만 넣었고, 두 파일에 겹치는 문헌은 하나로 합쳤습니다. 수치는 원 저자 값이 기본입니다. 검증 패스나 우리가 원 값에서 계산한 값은 [계산]으로 표시했고, 우리 보고서(REPORT)의 값은 [추정]·[가정]·[로컬]이나 절 번호로 따로 표시했습니다. 참고문헌 번호는 1~7절에서 각 문헌의 항목이 처음 나오는 순서를 따릅니다. E1~E6은 키트의 실험 번호입니다(0절).

---

## 0. 한눈에 보기

- **이미 확립된 것 (반드시 인용)**
  - **GPU와 DLA 동시 실행은 NVIDIA의 제품 관행입니다.** DRIVE AV는 8카메라 인식에서 "almost all the DNNs"를 DLA에서 돌립니다 [16]. 2019년 DRIVE AGX 예제는 같은 프레임을 GPU의 검출기와 DLA의 차선 분할 모델, 두 갈래로 처리했습니다 [17]. MTMI는 GPU encoder와 DLA0/DLA1 decoder를 프레임 단위 pipeline으로 돌립니다 [18]. MLPerf는 같은 모델의 복제본을 GPU·DLA0·DLA1에서 동시에 돌려 처리량을 합산하고 [19], Isaac ROS Bi3D는 depth CNN을 GPU와 독립된 DLA 경로로 돌립니다 [20].
  - **학계에서도 2019년부터 연구됐습니다** [1–14,32–34]. 주행 스택의 선례는 Sung et al.입니다. Xavier의 Autoware 기반 L4 스택에서 YOLOv3를 최대 10개까지 DLA 2개로 옮겼고, fallback을 없앤 뒤에야 이득을 봤습니다 [10]. 경합을 고려한 매핑은 HaX-CoNN(PCCS 모델 사용) [1,31], KAIST [32], A2 [33]입니다.
  - **"transformer는 GPU, CNN은 DLA" 배치도 새롭지 않습니다.** Twill은 이 배치를 "trivial solution"이라 부르고, 요청 순서를 설계 시점에 알 때만 적합하다고 봅니다 [8]. 우리 파이프라인은 순서가 고정이라 여기에 해당합니다. MTMI도 같은 배치입니다 [18]. 같은 입력을 GPU와 DLA 두 갈래로 병렬 처리하는 구조도 HaX-CoNN Scenario 2 [1], 2019 DRIVE AGX 예제 [17], Map-and-Conquer [6]에 이미 있습니다.
  - **BEV pooling은 precomputed geometry로 사실상 해결됐습니다** [45,46]. AGX Orin에서 0.57 ms [48], DRIVE Orin에서 카메라당 0.30 ms입니다 [50]. fused lift 커널은 기여로 주장하지 않습니다.
  - **LSS에 depth foundation model(FM) prior를 넣는 것도 이미 발표됐습니다.** 다만 A100에서만 돌렸습니다 [59].
- **새로울 수 있는 것 (to our knowledge, 측정한 뒤에만).** 제한된 검색 기준이므로 "to our knowledge"로 쓰고, 측정이 끝난 항목만 주장합니다.
  - (a) image backbone이나 BEV encoder를 Orin DLA에 GPU fallback 없이 올린 LSS/BEV 파이프라인. SE/GAP 수술이 필요합니다. SE가 있는 EfficientNet을 DLA에 통째로 올린 보고도 찾지 못했습니다.
  - (b) 같은 프레임에서 ViT depth FM(GPU)과 6카메라 CNN(DLA)을 병렬로 돌리고 lift에서 합치는 구성. 병렬 구조 자체는 알려져 있으므로 [1,6,17], 새로운 것은 이 워크로드와 그 측정값입니다.
  - (c) GPU의 ViT와 DLA의 CNN 사이의 경합 측정. 이 방향의 경합을 정량화한 연구는 찾지 못했습니다. HaX-CoNN·KAIST·A2는 CNN끼리였고(PCCS는 합성 부하로 보정) [1,31–33], H-FraDS는 반대 배치(DLA의 Swin + GPU의 YOLOv8)에 fallback이 지배적이며 경합은 정성적으로만 다뤘고 [11], Twill은 같은 배치를 썼지만 경합을 재지 않았습니다 [8].
  - (d) FM prior를 쓰는 BEV 모델의 on-device 정확도·지연·에너지
  - (e) prior를 낮은 해상도나 주기로 돌릴 때의 staleness와 IoU
- **피해야 할 주장**
  - 다음 항목에 대한 모든 "first": GPU/DLA 분할, contention-aware 매핑, transformer-GPU/CNN-DLA 배치, transformer를 포함한 multi-DNN 매핑 [7,8], 한 모델 안의 GPU/DLA 병렬 [6,18], DLA에서 돌린 depth, BEV에서의 DLA 사용, LSS와 FM prior의 결합, precomputed geometry를 쓰는 fused lift/splat 커널 [45,46,52], depth 모델의 저해상도·저주기 실행 자체 [39–41,43]. DRIVE AV와 XPeng은 BEV에 DLA를 쓰면서 밝히지 않았을 수 있습니다 [16,27].
  - "간섭 없음". JetPack 5.0 시기 포럼의 단일 사례(INT8 conv2d 테스트 모델)에서 AGX Orin의 DLA 2개가 돌자 GPU 처리량이 43% 떨어졌고, native I/O(dla_linear)로는 24% 떨어졌습니다 [계산] [26].
  - NVIDIA 블로그 표의 GPU+DLA 열을 동시 실행 측정으로 인용하는 것 [16]
  - jetson_benchmarks나 MLPerf의 합산 처리량을 분할 pipeline의 성능으로 인용하는 것 [19,25]
  - 약한 GPU-only baseline과 비교한 속도 향상
  - 큰 지연 단축
  - Thor로의 이식성 [72]
- **설득력을 얻으려면 잴 것.** 실험 번호는 키트의 것입니다(REPORT 7절): E1 UniDepth 시간과 출력 확인, E2 CamEncode의 GPU/DLA 배치와 시간, E3 BevEncode, E4 동시 실행, E5 prior 비용, E6 tegrastats.
  - **진행 조건:** E2에서 CamEncode INT8이 DLA subgraph 1개, GPU layer 0개로 빌드되고 "cannot be compiled by DLA" 메시지가 없어야 합니다(subgraph가 여럿이면 코어당 loadable 16개 한도도 봅니다). E4에서는 병렬 프레임이 직렬 프레임보다 의미 있게 짧아야 합니다(REPORT 0·4.1·6절, [72]). fallback이 이득을 뒤집은 선례가 있습니다 [10,11].
  - **HaX-CoNN 방식의 3행 표:** GPU-only / naive split / tuned split. HaX-CoNN의 VGG-19+ResNet152에서 naive split 4.58 ms는 GPU-only 3.95 ms보다 16% 느렸고, tuned는 3.21 ms였습니다. 나머지 두 Orin 실험의 naive split은 +3%와 −2%였습니다 [계산] [1].
  - **GPU-only 행은 강한 baseline이어야 합니다.** 두 모델을 모두 GPU에서 돌리되 stream, CUDA graph, MPS로 겹칩니다 [60].
  - **tuned split의 정의:** 카메라를 3+3으로 DLA0/DLA1에 나누고, native DLA I/O와 cuDLA를 쓰고, DLA SRAM pool 크기와 stream 우선순위를 조정하고, 선택적으로 BevEncode를 DLA1에 둡니다 [19,23,24,35,77].
  - 엔진별 단독 vs 동시 지연, EMC 사용률, camera-to-BEV end-to-end 지연, prior의 나이(age) (E4)
  - **ablation:** 균일 depth LUT lift(Fast-BEV 방식)와 비교해 prior가 지연만큼의 값을 하는지 보입니다 [51]. 추론 때 ViT가 없는 증류 prior baseline도 저해상도·저주기 ViT-S 옆에 둡니다 [61–63].
  - MAXN/50/30/15 W에서 프레임당 에너지. Jun & Lee와 같은 30/50 W 모드의 결과를 포함합니다 [56]. 에너지는 모듈 단위(tegrastats, E6)로 재고, DLA 전력만 따로 떼어 재기 어렵다는 한계를 적습니다 [78].
  - FP32/FP16/INT8, prior 주기, 해상도별 vehicle IoU
  - 클럭을 고정하고 JetPack 하나로 모든 수치를 잽니다.
- **툴체인 위험.** 안전한 경로는 JetPack 6.1/6.2와 TensorRT 10.3입니다(6.0은 TRT 8.6.2). JetPack 6.0~6.2에는 DLA subgraph가 통째로 GPU로 넘어갈 수 있는 known issue 4349663이 있고, 우회책은 `--memPoolSize=dlaSRAM:0.5`입니다(REPORT 6절; JPS 문서도 JetPack 6.1에서 같은 현상을 적었습니다 [22]). JetPack 7.2/7.2.1에서는 DLA를 쓸 수 없습니다. 문서상 7.2.2 이후에는 TensorRT 11.4.1만 DLA를 지원하지만, 7.2.2 출시는 확인하지 못했습니다. 11.4.1은 strongly typed와 explicit Q/DQ만 받고, 30% 넘는 회귀 사례가 보고됐습니다. TensorRT 11.5는 JetPack을 지원하지 않습니다 [26,72]. 결과는 Orin 세대 한정으로 써야 합니다.
- **"찾지 못함"의 한계.** 모든 검증 패스에서 WebSearch 예산이 일찍 소진됐습니다(gpudla 패스는 0~4회 만에 또는 중간에, opt 패스는 대부분 중간이나 끝 무렵에). 나머지는 1차 자료를 직접 읽어 확인했습니다. 핵심 부재 결과 두 개(DLA에 올린 BEV backbone/encoder, ViT-GPU + CNN-DLA 파이프라인)는 이전 검색에서 물려받았고, 이번 패스는 목록에 있던 출처만 다시 읽었습니다. HotBEV, MLPerf Automotive v0.5, 중국어 Orin-X 양산 BEV 자료, DRIVE AV의 DLA 사용을 다룬 GTC 발표는 다시 찾지 않았습니다. 따라서 "찾지 못함"은 반례가 없었다는 뜻일 뿐입니다. ACM/IEEE 전문에만 있는 일부 수치는 두 패스의 확인 상태가 달라서 항목마다 표시했습니다.

---

## 1. GPU/DLA 이종 실행과 스케줄링 (학계)

GPU와 DLA에 일을 나누는 방법은 크게 네 가지입니다.
- layer 단위 분할 [2–4,7]
- 모델 통째 배치 [5,8,9,13,32]
- 폭 방향 분할 [6]
- 경합을 고려한 매핑 [1,32,33]

대부분 CNN을 다뤘고 Xavier에서 실험했습니다. Orin 사례는 [1,8,9,11–14,34]입니다.

공통 교훈은 네 가지입니다.
- DLA는 느리지만 에너지를 적게 씁니다.
- GPU fallback이 생기면 이득이 사라집니다.
- DLA를 추가해서 얻는 이득이 작을 수 있습니다.
- naive split은 GPU-only보다 느릴 수 있습니다.

- **[1] HaX-CoNN (PPoPP 2024)**
  - 내용: 동시에 도는 CNN 2~3개의 layer group을 GPU와 DLA에 매핑합니다. 입력은 layer별 profile, 전환 비용, PCCS 경합 모델이고, Z3로 풉니다. D-HaX-CoNN은 실행 중에 다시 풀고 오버헤드는 2% 이하입니다.
  - 플랫폼: AGX Orin(JetPack 5.x, TRT 8.4), AGX Xavier(JetPack 4.5.1, TRT 7.1.3), Snapdragon 865
  - 수치: SOTA 대비 경합 최대 45%↓, 지연 32%↓, 처리량 29%↑. Orin(VGG-19+ResNet152)에서 GPU-only 3.95 ms, naive 4.58 ms, HaX-CoNN 3.21 ms였습니다.
  - 재구현한 baseline인 Herald(HPCA 2021)와 H2H(DAC 2022)는 각각 5.76 ms와 4.90 ms였습니다.
  - Orin의 45개 쌍 중 35개가 개선됐고, 나머지 10개는 GPU-only가 가장 빨랐습니다.
  - Scenario 2(두 DNN을 같은 입력에 병렬로 돌린 뒤 동기화)가 우리 구조와 같습니다.
  - 한계: CNN만 다뤘습니다. DLA는 profiling이 불가능해서 트래픽을 EMC 비율로 추정했습니다.
  - 해석 주의: 4.58 vs 3.95 ms는 두 네트워크를 가속기 하나씩에 나눈 비교입니다. 순수한 대역폭 경합 수치가 아닙니다(REPORT 9절).
  - → 우리: 3행 표의 원형입니다. ViT와 DLA CNN 사이의 경합 데이터가 새 기여입니다.
- **[2] AxoNN (DAC 2022), 선행 워크숍 논문(RSDHA 2021) 포함**
  - 내용: Xavier에서 한 네트워크의 layer를 GPU와 DLA에 직렬로 나눕니다. 에너지 목표를 지키면서 지연을 최소화하도록 Z3로 풉니다.
  - 결과: GPU-only가 가장 빠르고 DLA-only가 에너지를 가장 적게 씁니다. conv는 GPU에서 DLA보다 에너지를 1.1~1.8배 더 씁니다(opt 패스가 전문에서 확인. gpudla 패스는 ACM 접근 실패로 재확인하지 못함).
  - TensorRT는 일부 layer(예: Eltwise) 뒤에서 DLA→GPU 전환을 막아서 layer를 GPU로 되돌립니다.
  - 예측 정확도 수치는 출처마다 엇갈립니다.
  - → 우리: 절단점을 최소화하고 에너지도 보고해야 하는 근거입니다.
- **[3] JEDI (ACM TECS 2022), 선행 ESL 2022 포함**
  - 내용: AGX Xavier에서 검출기 하나를 GPU와 DLA stage로 나눠 연속 프레임에 pipeline합니다. stage별 stream을 쓰고, 두 DLA에 네트워크 일부를 복제하고, INT8을 씁니다.
  - 수치: GPU-only 대비 처리량 +101~680%, 에너지 최대 55%↓
  - 단서: 이득의 대부분은 GPU 쪽 stream과 thread에서 나왔습니다. JEDI 자체의 GPU-only 최적화 위에 DLA를 더하면 FPS가 −4%~+58% 변했습니다(YOLOv3 85→128, YOLOv4-tiny 620→598).
  - → 우리: baseline도 stream으로 최적화해야 공정합니다.
- **[4] CP-CNN (IEEE Access 2023)**
  - 내용: 검출기를 DLA와 GPU의 stage 시간이 같아지는 지점에서 자르고, 연속 프레임을 동시에 처리합니다. 리뷰 논문에 따르면 Xavier입니다.
  - 수치: YOLOv3/SSD/YOLOv5 속도 +77.8/+75.6/+55.2%, 전력 효율 +84/+75.9/+62.3%
  - → 우리: CP-CNN은 한 CNN을 반으로 나눕니다. 우리는 엔진마다 다른 네트워크를 돌린다는 점이 다릅니다.
- **[5] Pujol et al. (ECRTS 2019)**
  - 내용: Apollo DNN의 variant를 연산 장치(CPU, GPU SM 분할, NVDLA 1~2개)마다 만들고, LP/ILP 정적 스케줄로 배치합니다. 저자는 이를 "the very first work that considers NVDLAs in the real-time domain"이라고 부릅니다.
  - 수치: 모든 장치를 쓰면 DLA 2개 포화 부하의 2.8배까지 task set이 100% schedulable했습니다. DLA만으로는 1.6배까지였습니다.
  - → 우리: 서로 다른 모델을 서로 다른 엔진에 정적으로 배치한 실시간 선례입니다.
- **[6] Map-and-Conquer (DAC 2023)**
  - 내용: AGX Xavier에서 Visformer를 폭 방향(attention head)으로 쪼개 GPU와 DLA에서 동시에 돌립니다. dynamic multi-exit 네트워크입니다.
  - 수치: GPU-only 대비 에너지 효율 최대 ~2.1배, DLA-only 대비 지연 ~1.7배 단축(CIFAR-100)
  - 단독 실행: Visformer는 GPU 15.01 ms/197 mJ, DLA 53.71 ms/69 mJ. VGG19는 GPU 25.23 ms/630 mJ, DLA 114.41 ms/165 mJ.
  - 단서: CIFAR-100 크기의 작은 입력이고 Xavier에서만 실험했습니다. 경합 모델은 없고 PCCS는 인용만 했습니다. H-FraDS는 이 방법이 모든 layer가 대상 하드웨어와 호환된다고 가정해 DLA 비호환 layer를 다루지 않는다고 지적합니다 [11].
  - → 우리: "DLA는 느리지만 아낀다"는 근거입니다. Visformer 일부를 DLA에서 돌렸으므로 ViT를 GPU에 두는 근거로는 약합니다. 그 근거는 DLA layer 규칙 [72], H-FraDS [11], Shin [78]에서 가져옵니다.
- **[7] MapFormer (ICCAD 2024)**
  - 내용: AGX Xavier에서 동시에 도는 DNN 1~10개를 layer 단위 sub-DNN으로 나눠 CPU, GPU, DLA에 매핑하고 DVFS를 함께 정합니다. 매핑은 실측 co-run으로 학습한 transformer 기반 처리량·전력 추정기로 고릅니다.
  - 워크로드: torchvision 모델 80개(17계열)에서 뽑은 무작위 조합이고, ViT, Swin, MaxViT를 포함합니다.
  - 수치: MOSAIC, ODMDEF, GA, OmniBoost 대비 전력 예산 아래 평균 처리량이 90.8% 높았습니다(서론은 와트당 추론 수로 표현). Twill은 Orin NX에서 MapFormer를 재구현해 비교했고, 평균 실행 시간이 MapFormer보다 19% 짧았다고 보고합니다 [8].
  - 한계: 명시적 경합 모델이 없고, 추정기가 co-run 측정에서 경합을 암묵적으로 배웁니다.
  - → 우리: transformer를 포함한 multi-DNN GPU/DLA 매핑의 선례입니다. transformer 배치나 경합 측정의 새로움을 주장할 때 반례로 나올 수 있습니다.
- **[8] Twill (ICCAD 2025)**
  - 내용: Orin NX 8GB에서 모델을 통째로 GPU나 DLA에 배치하고, 실행 중 이동(migration), 동결(freezing), DVFS를 씁니다.
  - DLA는 "lower performing"이라서, EfficientNet-B4는 BERT가 GPU를 점유하는 동안만 DLA에 있다가 GPU로 돌아갑니다. Mix-2에서는 ViT-base를 먼저 DLA에 배치하기도 합니다. EfficientNet-B4를 DLA에 둘 때 fallback이 있었는지는 밝히지 않았습니다.
  - 수치: Mix 1~5에서 실행 시간 최대 38/54/22/37/31%↓. 비교 대상은 논문에 "other relevant strategies"로만 쓰였고, mix별 baseline은 명시되지 않았습니다. 초록의 "54% on average"는 본문이 뒷받침하지 않습니다.
  - 경합은 모델링하지도 재지도 않았습니다.
  - → 우리: 우리 배치는 Twill이 말하는 "trivial" 배치입니다. 새로움은 워크로드와 측정에 있습니다.
- **[9] XAuto (arXiv 2025, preprint)**
  - 내용: AGX Orin에서 stage마다 GPU 구현과 DLA 구현을 두고 ILP로 배치합니다. 최종 배치에서 front-camera YOLOv3와 신호등 YOLOX가 DLA로 갔습니다. 논문은 "the GPU implementation consistently delivers superior performance across all XNodes"라고 씁니다.
  - 수치: P99 end-to-end 지연 42.0→26.1 ms(ROS2 all-GPU 대비 1.61배)
  - → 우리: stage마다 GPU가 더 빨라도 DLA로 분산하면 전체 지연이 줄 수 있다는 Orin 사례입니다.
- **[10] Sung et al. (RTAS 2022, brief industry paper)**
  - 내용: Xavier에서 Autoware 기반 L4 스택의 YOLOv3 최대 10개를 DLA 2개로 옮겼습니다.
  - 실패: LeakyReLU가 fallback돼서 conv block 57개가 GPU로 갔습니다. TRT 7.1.3은 subgraph를 8개까지만 허용합니다. 결과는 DLA를 안 쓴 것보다 나빴습니다.
  - 해결: ReLU로 바꾸고 재학습해서 detector를 DLA에 통째로 올렸습니다. 이 fallback 없는 모델에 JIT 우선순위 조정과 DLA migration을 함께 써서 모든 모듈이 목표 지연을 맞췄고, 2D 인식은 fallback 버전보다 2~2.2배 빨라졌습니다.
  - 논문은 DLA 클럭이 낮아 추론 한 번은 GPU보다 느리다고 씁니다. 이득은 GPU를 비우는 데서 나옵니다.
  - → 우리: fallback 0이 전제 조건입니다. 이득을 지연 단축보다 GPU 여유로 봐야 한다는 근거이기도 합니다.
- **[11] H-FraDS (arXiv 2026, preprint)**
  - 내용: AGX Orin에서 클럭을 고정하고 실험했습니다. Swin을 DLA에 맞게 고쳤습니다(GELU의 erf→tanh, LayerNorm→bounded tanh). F1은 94.91→92.26으로 떨어졌습니다.
  - 수치: 프레임을 DLA:GPU = 1:2(세 프레임 중 하나는 DLA, 둘은 GPU)로 나누면 125.93 FPS로, DLA 단독 adapted Swin(53.26 FPS)의 2.36배입니다. 쓰인 DLA 수는 검증 패스마다 엇갈립니다(1개/2개).
  - 별도 co-run에서는 GPU에서 YOLOv8을 함께 돌리자 DLA의 Swin이 53.26→19.67 FPS로 떨어졌습니다. GPU 작업 없이 DLA 2개에서 Swin만 돌려도 fallback 때문에 GPU 사용률이 88%였습니다.
  - 경합은 EMC 언급으로만 정성적으로 다뤘습니다.
  - 단서: 수치가 서로 완전히 맞지는 않습니다.
  - → 우리: ViT를 DLA에 올리지 않는 근거입니다.
- **[12] MRI 파이프라인 (arXiv 2025, preprint)**
  - 내용: AGX Orin에서 Pix2Pix GAN(CT→MRI)을 DLA 1~2개에, YOLOv8을 GPU에 올렸습니다. 모델을 통째로 둔 naive 배치와 HaX-CoNN식 layer 단위 스케줄을 비교했습니다. DLA가 돌리지 못하는 transposed conv padding을 cropping layer로 고쳐 GPU fallback을 없앴습니다.
  - 수치: 원래 Pix2Pix는 GPU 127.31 FPS, DLA 86.73 FPS였고, cropping layer를 넣은 뒤 GPU 174.10 FPS, DLA 174.00 FPS가 됐습니다(SSIM 75.38→74.61). 초록의 수치는 v1("nearly 150 FPS")과 v2(약 170 FPS)가 다릅니다.
  - 경합은 인용만 하고 재지 않았습니다.
  - → 우리: Orin에서 GPU+DLA 동시 실행과 fallback 제거 수술을 함께 보인 사례입니다.
- **[13] 얼굴 검출·인식 파이프라인 (arXiv 2025, preprint, medium)**
  - 내용: AGX Orin에서 NVDEC → PVA 전처리 → FaceDetect → FaceNet → NVENC 파이프라인의 모델 배치 네 가지를 비교했습니다.
  - 수치: FaceDetect를 DLA0에, FaceNet을 GPU에 두면 프레임당 4.9 ms로 all-GPU의 5.2 ms보다 빨랐습니다. GPU 전력은 약 300 mW 줄었지만 CPU 전력이 약 500 mW 늘었습니다.
  - FaceNet을 DLA에 두면 GlobalAveragePool을 포함한 63개 layer가 GPU로 떨어져 처리량이 약 3배 낮아졌습니다.
  - → 우리: GAP fallback이 Orin DLA의 처리량을 깎는다는 직접 증거입니다.
- **[14] Raju (arXiv 2026, 단독 저자 preprint)**
  - 내용: Orin NX, JetPack 6.2.1, TRT 10.3에서 YOLO11m을 GPU에, INT8 ResNet-34 분류기를 DLA0/DLA1에 fallback 없이 올렸습니다. 분류기는 한 프레임 늦게(N−1) 처리합니다.
  - 수치(1080p): 검출기만 13.3 FPS, DLA 병렬 12.5 FPS, GPU 순차 10.5 FPS
  - 레시피: Linear→1x1 conv, AdaptiveAvgPool→AvgPool(k=7), QAT scale을 calibration cache로 옮김
  - GPU의 SM·cache·메모리 대역폭이 "completely unaffected"라는 주장은 측정하지 않은 것입니다.
  - → 우리: TRT 10.3용 체크리스트로 쓸 수 있습니다. 무간섭 주장은 따라 하지 않습니다.
- **[15] Majeed et al. 리뷰 (IEEE TII 2026)**
  - 내용: Jetson GPU/DLA 스케줄러를 정리한 survey입니다. 메모리 경합을 다루는 스케줄러는 HaX-CoNN뿐이고, 실시간 입력 스트림으로 평가한 것은 없습니다. DLA 제약 때문에 transformer는 스케줄링이 불가능할 수 있다고 봅니다.
  - → 우리: related work 정리에 쓸 survey입니다.

---

## 2. NVIDIA와 산업 관행

산업 관행은 거의 항상 모델 하나, 또는 큰 subgraph 하나를 엔진 하나에 통째로 올립니다. 동시에 돌리거나 프레임 단위로 pipeline하고, DLA 쪽은 늘 CNN입니다.

공개된 자료에서 BEV backbone이나 BEV encoder를 DLA에 올린 파이프라인은 찾지 못했습니다(반례가 없었다는 뜻입니다). DL4AGX의 BEV 샘플(BEVFormer-INT8, StreamPETR, PETR, Far3D, UniAD, VAD 등) [18], CUDA-BEVFusion [49], bevdet-tensorrt-cpp [48]를 직접 다시 확인했습니다. 제품에서 ViT를 DLA에 올린 예도 찾지 못했습니다(DS 7.1의 PeopleNet-ViT는 DLA에서 NA [22]). 경합에 대한 NVIDIA 안내는 정성적입니다. Holoscan의 DLA 파라미터와 DriveWorks의 `--useDLA`/`--cudla` 플래그는 확인하지 못해서 뺐습니다.

- **[16] NVIDIA DLA 블로그 (2023)**
  - DRIVE AV: 8카메라 인식에서 "almost all the DNNs are running on DLAs and non-DNN tasks on the GPU"이고, 지연이 2.5배 줄었습니다(baseline 미공개). 블로그는 DLA 없이는 KPI를 못 맞췄을 것이라고 씁니다.
  - Bi3D: ~46 fps, ~30 ms
  - DLA 비중: DLA는 Orin peak INT8 TOPS의 38%(MAXN), 46%(50 W), 69%(30 W), 74%(15 W)를 차지합니다. sparse TOPS 기준의 사양 수치입니다. perf/W는 GPU의 3~5배라고 씁니다(NVIDIA 수치).
  - 표의 GPU+DLA 열은 모든 행에서 GPU와 DLA 값의 단순 합입니다(예: 169+94=263).
  - → 우리: 산업 선례로는 인용하되 합산 열은 인용하지 않습니다.
- **[17] DRIVE AGX 블로그 (2019)**
  - 내용: Xavier에서 INT8 SSD-ResNet18을 iGPU에, INT8 DeepLabV2 차선 분할을 DLA core 1에 통째로 올렸습니다. 같은 프레임을 비동기 DALI 두 갈래로 처리하고, 후처리 전에 barrier를 둡니다.
  - 동시 실행 수치는 없습니다.
  - → 우리: 같은 프레임을 GPU와 DLA 두 갈래로 처리하는 NVIDIA 공식 예(2019)입니다.
- **[18] DL4AGX: MTMI와 bevformer-int8-eq**
  - MTMI(2024, DRIVE Orin): MiT-B0 encoder를 GPU에서 FP16으로 돌리고, DEST식 depth decoder와 SegFormer-B0 head를 DLA0와 DLA1에서 INT8로 돌립니다(cuDLA hybrid).
  - GPU가 프레임 t를 encode하는 동안 DLA가 t−1을 decode합니다. 한 프레임 안에서는 DLA0와 DLA1만 병렬입니다.
  - native I/O(int8:chw32 → int8:dla_linear)를 쓰고, 성능표는 없습니다. 로그 한 줄에 pipelined 프레임당 ~30 ms(1024x1024)가 나오고, ONNX 가중치는 random입니다.
  - bevformer-int8-eq: ModelOpt explicit Q/DQ, `--stronglyTyped`. A40에서 9.27→5.76 ms, NDS 0.355→0.352이고, MHA는 FP16으로 둡니다.
  - bevformer-int8-eq를 포함한 같은 저장소의 다른 BEV/3D 샘플(StreamPETR, PETR, Far3D, UniAD, VAD 등) README에는 DLA가 나오지 않습니다. AV-Solutions에서 DLA를 언급하는 README는 MTMI뿐입니다.
  - → 우리: 가장 가까운 공식 템플릿입니다. 다만 2D이고 결과가 없습니다.
- **[19] MLPerf Inference (v0.7~v3.1)**
  - 내용: 같은 모델의 복제본을 GPU, DLA0, DLA1에서 동시에 돌립니다(DLA는 GPU fallback 허용).
  - 수치: Orin ResNet-50은 config 추정값이 GPU 4500, 합산 6100이고, 실측은 6423.63 samples/s(v3.1)입니다.
  - 블로그는 SRAM chaining이 "reduces interference with GPU inference"라고 씁니다. DLA batch는 fallback 커널 충돌과 공유 DRAM 대역폭 고갈을 줄이도록 튜닝했습니다. v3.1 이후에는 Orin CV 제출이 없습니다.
  - → 우리: DLA batch와 SRAM pool을 knob으로 씁니다.
- **[20] Isaac ROS Bi3D**
  - 내용: stereo depth segmentation CNN(INT8)을 DLA에서 "separate and independent from the GPU"로 돌립니다.
  - 수치: AGX Orin 41.4 fps, Orin NX 28.1 fps(576p)
  - NGC의 모델별 "GPU" FPS는 RTX 3060에서 잰 것이라 같은 SoC 비교가 아닙니다. 확실한 값은 DLA 쪽(featnet 235, segnet 223 FPS)뿐입니다.
  - → 우리: depth 계열 CNN이 DLA의 독립 경로로 도는 공식 예입니다.
- **[21] TIER IV / Autoware**
  - Autoware의 `dla_core_id` 기본값은 -1(GPU)입니다. trt-lightnet은 depth head를 포함한 multitask CNN을 DLA용 INT8 엔진으로 빌드할 수 있지만(DLA에서는 INT8만, fallback 허용), DLA 수치는 공개하지 않았습니다. trt-lightnet의 depth→BEV는 학습이 아니라 기하적 역투영입니다.
  - 2023 슬라이드의 측정은 모두 AGX Xavier입니다. YOLOX-S+-Opt 960x960 INT8이 GPU 10.05 ms, DLA 31.17 ms였습니다.
  - DLA용 수정: SPP 제거(pooling 커널 >8 미지원), Slice→Conv, Swish→ReLU. entropy PTQ는 mAP50 −11.03(−23%)이었습니다.
  - Orin에서 측면·후방 카메라를 DLA에 올리는 계획은 측정되지 않았습니다.
  - → 우리: DLA 우선 설계와 PTQ 함정에 대한 산업 근거입니다.
- **[22] DeepStream / Jetson Platform Services**
  - 같은 프로세스에서 GPU와 DLA를 함께 쓰려면 `CUDA_DEVICE_MAX_CONNECTIONS=32`가 필요합니다.
  - DS 7.1: PeopleNet-ResNet34는 AGX Orin GPU 976 FPS, DLA 330 FPS입니다. PeopleNet-ViT, YOLOv8, YOLOv9는 DLA에서 'NA'입니다.
  - JPS known issue: JetPack 6.1에서 PeopleNet v2.6과 TrafficCamNet의 DLA subgraph가 통째로 GPU로 fallback했고, 우회책은 `--memPoolSize=dlaSRAM:0.5`입니다. 우리 보고서는 같은 현상을 JetPack 6.0~6.2의 known issue 4349663으로 적었으므로(REPORT 6절), 권장 JetPack 6.2도 해당됩니다.
  - → 우리: 실행 설정의 근거입니다. 제품 ViT를 DLA에서 찾지 못한 근거(DS 7.1 표의 NA)이기도 합니다.
- **[23] cuDLA YOLOv5 블로그와 cuDLA-samples (2023)**
  - 내용: YOLOv5s 전체를 QAT로 DLA 하나에 INT8로 올렸습니다(410 FPS, 35.9 mAP).
  - DLA 3.14가 INT8 SiLU fusion을 추가해서 13→2.4 ms가 됐습니다.
  - 마지막 head conv 몇 개를 FP16으로 두면 mAP가 37.1~37.3이 됩니다(FP32 37.4). 출처마다 layer 수와 값이 조금 다릅니다.
  - cuDLA-samples는 DRIVE Orin-X에서 쟀습니다(Jetson AGX Orin이 아님). batch 1에서 DLA 3.82 ms, GPU 1.82 ms이고, batch 4에서는 15.17 vs 4.99 ms로 DLA가 선형으로 늘어납니다.
  - → 우리: SiLU CNN을 DLA INT8로 올리는 템플릿입니다. 카메라 3+3 분할을 시도할 근거이지만, 절반으로 줄어드는지는 측정하지 않았고 공유 DRAM 경합으로 이득이 줄 수 있습니다(REPORT 4.2절).
- **[24] DLA-SW 저장소**
  - FAQ가 꼽는 GPU+DLA 지연 증가 원인은 공유 DRAM, non-native 포맷의 GPU reformat 커널, 작은 batch의 스케줄링 간섭입니다. 완화책은 cuDLA와 `CUDA_DEVICE_MAX_CONNECTIONS=32`입니다.
  - Orin DLA마다 1 MiB SRAM이 있습니다. GPU와 DLA 결과는 비트 단위로 같지 않습니다. perf/W는 2.6~5.6배입니다.
  - → 우리: 간섭 원인의 1차 출처입니다.
- **[25] jetson_benchmarks**
  - 내용: 같은 모델의 복제본을 GPU, DLA0, DLA1의 trtexec로 동시에 띄우고(DLA는 GPU fallback 허용), 겹치는 시간 구간의 장치별 FPS를 더합니다. Orin에서 VGG-19, U-Net, pose estimation은 GPU만 씁니다.
  - → 우리: 동시 실행이지만 같은 모델 복제본의 총 처리량입니다. 합산 FPS를 분할 pipeline의 성능이나 지연으로 인용하지 않습니다.
- **[26] NVIDIA 포럼 실측 (비공식)**
  - AGX Orin(JetPack 5.0 시기, INT8 conv2d 테스트 모델): GPU 405 qps가 DLA 2개 동시 실행 시 229 qps(−43% [계산])가 됐습니다. 이 감소의 일부는 GPU 쪽 FP32→INT8 reformat layer 때문이고, dla_linear I/O를 쓰면 308 qps(−24% [계산])입니다.
  - DRIVE AGX Orin(DRIVE OS 6.0.4, fallback 없는 INT8 모델 3개): GPU와 DLA 2개가 모두 돌 때 GPU 45→59 ms, DLA 17→21.8 ms였습니다. 우리 보고서는 같은 수치를 TensorRT issue #2745(Orin, TRT 8.4)로 인용했으므로(REPORT 2.5절), 출처와 플랫폼을 대조한 뒤 인용합니다.
  - Orin NX: GPU+2DLA 225 FPS가 GPU 단독 238 FPS보다 낮았습니다(fallback 때문).
  - 원인으로 NVIDIA 직원은 대역폭과 스케줄링을 함께 들었고, 어느 쪽이 큰지는 가려지지 않았습니다.
  - JetPack 7.2에서는 DLA 엔진을 만들 수 없었고, "DLA will be supported in JetPack 7.2.2"라는 답변이 있습니다. Thor에는 DLA가 없습니다.
  - → 우리: 경합 크기에 대한 몇 안 되는 공개 실측입니다. 단일 사례로만 인용합니다.
- **[27] XPeng XNet (CVPR 2023 워크숍 기조연설, 중국어 전사본, medium)**
  - 내용: Orin-X의 BEV+Transformer 모델이 Orin 연산의 122%를 쓰다가 9%로 줄었습니다. attention 재설계로 3배, pruning으로 2.6배, GPU/DLA 균형으로 1.7배를 얻었습니다.
  - 어떤 부분이 DLA에서 도는지는 밝히지 않았습니다.
  - → 우리: "BEV에서 DLA 최초" 주장을 막는 근거입니다.
- **[28] TI BEV 데모 (2025)**
  - 내용: FastBEV(ResNet-18, 6카메라, 256x704)를 C7x NPU에 통째로 올렸습니다. TDA4VH 51.9 ms, TDA4VPE 61.8 ms, TDA4VL 93.1 ms입니다.
  - BEV 경로에 GPU가 없고 네트워크를 나누지도 않습니다.
  - → 우리: 비NVIDIA SoC에서 BEV CNN을 가속기에 올린 사례입니다.
- **[29] Qualcomm Snapdragon Ride 백서**
  - 내용: NPU가 인식용 CNN/transformer를 맡고, 여러 NPU가 동시에 돌고, GPU는 시각화·grid fusion 등을 맡는 아키텍처 설명입니다. BEV를 NPU에서 돌린다는 것은 암시만 있고, BEV 수치는 없습니다.
  - → 우리: 이기종 분할이 업계의 공통 방향이라는 배경 인용입니다.
- **[30] Jigsaw (RTSS 2024, medium)**
  - 내용(2025 survey arXiv 2505.11970의 서술이며 1차 문헌은 읽지 못함): dual-SoC에서 BEV 모델 하나의 구성요소를 나눠 배치합니다(component parallelism). PV 모델에는 timeslot-filling 스케줄을 씁니다.
  - SoC 종류, DLA 사용 여부, 1.52~1.63배 속도 향상은 확인하지 못했습니다.
  - → 우리: 가장 가까운 BEV 분할 시스템 연구일 수 있습니다. 세부를 확인하지 못했으니 조심해서 인용합니다.

---

## 3. 동시 multi-DNN 실행, 메모리 경합, 실시간 스케줄링

Orin의 CPU, GPU, DLA는 LPDDR5(204.8 GB/s, REPORT 2.1절)를 공유합니다. 경합 증거는 여러 갈래가 있습니다.
- 모델: [1,31]
- 측정: [26,32–34]
- co-run 측정은 있지만 경합은 정성적으로만 다룸: [11]

발표된 경합 모델은 Xavier에서 합성 부하로 보정한 PCCS와, JetPack 4.5/5.x의 Xavier·Orin에서 CNN으로 보정한 HaX-CoNN입니다 [1,31]. DLA 메모리 트래픽은 Nsight Compute로 잴 수 없습니다. JetPack 6, TensorRT 10, transformer 조합으로 특성화한 연구는 찾지 못했습니다.

GPU 공유 방식에 따라 동작이 다릅니다.
- 같은 프로세스의 stream은 겹쳐서 돕니다.
- 다른 프로세스는 시분할로 번갈아 돕니다 [35,37].
- MPS와 Green Contexts는 SM을 나눌 뿐입니다. 논문은 Green Contexts에 메모리 격리가 없다고 썼고, DLA와 공유하는 DRAM도 격리하지 못한다는 것은 우리 추론입니다 [36].

- **[31] PCCS (MICRO 2021)**
  - 내용: 요청 메모리 처리량과 외부 트래픽으로 장치별 slowdown을 예측하는 3구간 모델입니다. traffic generator로 보정하고, 평가 부하는 GPU/CPU 쪽 Rodinia와 DLA 쪽 ResNet-50·VGG19입니다.
  - 플랫폼: Xavier, Snapdragon 855
  - 수치: 예측 오차가 DLA 20.6→5.6%, GPU 30.3→8.7%, CPU 13.4→3.7%로 줄었습니다(opt 패스가 전문에서 확인. gpudla 패스는 ACM 접근 실패로 재확인하지 못함).
  - → 우리: 같은 방법으로 ViT 트래픽이 DLA CNN을 얼마나 늦추는지 잴 수 있습니다. Orin에서 다시 보정해야 합니다.
- **[32] KAIST (ICCD 2024)**
  - 내용: Xavier의 GPU/DLA0/DLA1에 모델을 통째로 배치하고, MLP 간섭 예측기(정확도 95.9%)로 스케줄링합니다.
  - 수치: goodput +40%, 99%-SLO 처리량 +36.1%
  - 경합 원인 두 가지: (1) 공유 메모리 컨트롤러. VGG-11은 DLA에서 대역폭에 매우 민감합니다. (2) DLA 작업이 GPU 자원을 씁니다. GPU의 ResNet-50이 3~15% 느려졌고, DLA 작업의 GPU 사용률 3.8~24.2%와 같이 움직였습니다.
  - → 우리: DLA 엔진의 GPU 사용률(fallback, reformat)을 0에 가깝게 해야 하는 정량 근거입니다.
- **[33] A2 (TACO 2024)**
  - 내용: Xavier NX에서 GPU-DLA 간 경합을 측정했습니다. YOLOv3 단독 실행은 GPU 23.2 ms, DLA 47.1 ms이고, 함께 돌면 둘 다 느려집니다. 시나리오별 배치와 주파수를 실행 중에 바꿉니다.
  - 수치: 전력 −32.8%, deadline 위반율 12.8→3.6%
  - → 우리: 경합을 오프라인 표로 특성화한 선례입니다.
- **[34] Tayal & Simmhan (arXiv 2025, poster)**
  - 내용: AGX Orin 32GB에서 ResNet50을 CUDA core, Tensor core, DLA에 동시에 돌렸습니다. DLA 인스턴스는 FP16(ONNX→TRT FP16)이었습니다.
  - 수치: 작은 batch에서는 DLA를 더하면 +40~50 img/s입니다. batch 64에서는 DLA를 더하니 29.5 img/s 줄었습니다. 원인으로 GAP fallback 등 CUDA core 경합을 들었습니다.
  - → 우리: DLA를 추가해서 손해를 본 Orin 사례입니다. 다만 Orin DLA에 맞는 INT8이 아니라 FP16이었고 GAP가 GPU로 fallback한, 약한 DLA 구성입니다.
- **[35] Amert et al. (RTSS 2017)**
  - 내용: TX2에서 같은 주소 공간의 stream은 계층형 FIFO로 스케줄링되고, 별도 프로세스는 시분할로 돈다는 것을 밝혔습니다. 우선순위는 프로세스 사이에서 효과가 없습니다.
  - → 우리: UniDepth와 BEV 커널은 한 프로세스의 우선순위 stream으로 돌리거나 MPS를 씁니다.
- **[36] Martín-Osuna et al. (IEEE Access 2026)**
  - 내용: MPS, MIG, Green Contexts를 비교했습니다. ViT-B/16을 포함했고, Jetson Orin은 JetPack 6.2입니다.
  - arXiv v3에서 Orin Nano는 전력 한도에서 격리가 깨졌습니다. AGX Orin은 GPU 1.02 GHz 고정과 4-SM Green Context로 거의 완벽하게 격리됐습니다.
  - Jetson의 MPS는 CUDA 12.5(JetPack 6.1) 이상에서 됩니다. Orin 세부는 저널판에서 다시 확인해야 합니다.
  - → 우리: 클럭 고정이 필요하다는 근거입니다. SM 분할은 DLA와의 DRAM 경합을 막지 못합니다(우리 추론).
- **[37] GCAPS (ECRTS 2024)**
  - 내용: Tegra 드라이버는 TSG를 기본 1024 µs 단위로 round-robin합니다. GCAPS는 드라이버 수준의 우선순위 선점과 응답시간 분석을 넣었습니다.
  - 수치: Xavier NX와 Orin Nano에서 schedulability 최대 +40%
  - → 우리: 저주기 depth 갱신이 매 프레임 경로를 막지 않게 하는 참고 자료입니다.
- **[38] R-TOD (RTSS 2020)**
  - 내용: AGX Xavier에서 camera-to-detection 지연을 분석했습니다. 최적화 전 YOLOv3의 지연 1070 ms는 cycle time 163 ms의 6배가 넘었고, R-TOD로 261 ms(−76%)까지 줄었습니다.
  - → 우리: FPS만이 아니라 camera-to-BEV 지연을 보고해야 합니다.
- **함께 볼 것**
  - [60] VPE: Orin GPU에서 DINOv2 head들을 MPS로 동시에 돌린 강한 GPU-only baseline
  - [9] XAuto: GPU 선점 275 µs, DLA 선점 132 µs
  - [26] 포럼의 단일 사례 실측(−24~−43% [계산])

---

## 4. 다중 주기 실행과 시간적 재사용 (depth 모델을 낮은 주기로)

비싼 부분을 keyframe에서만 돌리고 결과를 전파하는 것은 비전 분야의 오래된 방법입니다 [39,40]. ApproxDet은 실행 주기와 입력 크기를 경합을 보며 고르는 runtime knob으로 다룹니다 [41]. 평가는 streaming accuracy로 합니다 [42]. BEV에 특화된 선례는 RT-BEV입니다 [43].

Clockwork와 DFF는 경합 없는 desktop GPU에서 평가했습니다. ApproxDet과 RT-BEV는 저주기 실행을 다루지만, depth FM prior를 camera-BEV 안에서 낮은 주기로 돌릴 때의 IoU나 움직이는 물체에서의 staleness를 잰 연구는 찾지 못했습니다. 이 결과는 원래 검색에서 나왔고 이번에 다시 검색하지는 않았습니다.

Frame pipelining은 지연을 한 프레임 늘립니다(MTMI t/t−1 [18], Raju N−1 [14]).

- **[39] Clockwork Convnets (ECCV 2016 W)**
  - 내용: layer마다 갱신 주기를 다르게 하고(고정 또는 적응 clock), 깊은 feature를 재사용합니다.
  - → 우리: depth를 BEV 경로보다 느리게 돌리는 것은 두 네트워크에 걸친 clockwork입니다.
- **[40] Deep Feature Flow (CVPR 2017)**
  - 내용: keyframe에서만 무거운 부분을 돌리고 flow로 feature를 전파합니다.
  - 수치: Cityscapes 3.7배(71.1→69.2 mIoU), ImageNet VID 5.0배(73.9→73.1 mAP), 최대 10배(→69.5 mAP)
  - → 우리: prior를 ego-motion으로 warp하는 것은 flow보다 쌉니다. 움직이는 차량에서는 staleness를 재야 합니다.
- **[41] ApproxDet (SenSys 2020)**
  - 내용: TX2에서 검출기 실행 주기(1~100 프레임)와 입력 크기(224~576)를 SLA와 온라인 경합 센서로 고릅니다.
  - 수치: YOLOv3 대비 지연 52%↓, 정확도 +11.1%
  - → 우리: depth의 해상도와 주기를 경합을 보며 고르는 근거입니다.
- **[42] Towards Streaming Perception (ECCV 2020)**
  - 내용: HTC의 AP가 offline에서는 38.0이지만 streaming 평가에서는 6.2입니다.
  - → 우리: offline IoU와 함께 latency-aware 정확도를 보고합니다.
- **[43] RT-BEV (RTSS 2024)**
  - 내용: UniAD 기반 ROS BEV에 ROI 기반 카메라 동기화, 이전 프레임 feature 재사용(Feature Split & Merge), keyframe 주기 조정을 넣었습니다.
  - 수치: 평균 end-to-end 580.6→377.6 ms, 최악 지연 19.3배↓. RTX 3080 desktop에서 쟀습니다.
  - → 우리: BEV 특화 재사용 선례입니다. 동기화를 포함한 end-to-end 지연과 prior의 나이를 보고합니다.

---

## 5. 효율적인 BEV 배포

BEV pooling은 precomputed geometry로 사실상 해결됐습니다 [45–47,50–52]. Orin 단계별 시간을 보면 image encoder가 지배합니다 [48,50]. 하지만 Fast-BEV는 BEV encoder가 더 무거웠으므로(12.2 vs 9.9 ms) BEV encoder도 DLA 후보입니다 [51]. 다시 확인한 공개 Orin BEV 배포는 모두 GPU만 쓰고 DLA는 언급하지 않습니다 [48–53].

- INT8 증거: image stage 1.65배 [48], fusion 모델 18→25 FPS [49]. naive PTQ는 NDS가 −8.1 떨어졌습니다 [54].
- splat 위치: splat(scatter/gather/cumsum/MatMul)은 DLA layer 목록에 없어서 GPU에 남습니다. "plugin-free"가 "DLA 가능"을 뜻하지는 않습니다 [72].

- **[44] LSS (ECCV 2020)**
  - 내용: depth 분포 lift와 frustum pooling(cumsum trick)을 제안했습니다. EfficientNet-B0, 128x352 입력이고 Titan V에서 35 Hz입니다.
  - → 우리: 기반 모델입니다.
- **[45] BEVFusion (ICRA 2023)**
  - 내용: BEV pooling이 실행 시간의 80% 넘게 차지했습니다(RTX 3090에서 >500 ms). 좌표·rank를 미리 계산하고 interval reduction 커널을 써서 12 ms(>40배)로 줄였습니다.
  - → 우리: fused lift의 1차 인용입니다. 커널을 기여로 주장하지 않습니다.
- **[46] BEVPoolv2 (arXiv 2022, tech report)**
  - 내용: voxel/frustum index를 미리 계산하고 frustum을 만들지 않습니다.
  - 수치: 640x1600에서 0.82 ms(15.1배), 메모리 2.0~5.7%. BEVDet-R50이 RTX 3090 TRT FP16에서 138.9 FPS입니다.
  - → 우리: 우리 커널의 baseline으로 인용합니다.
- **[47] BEVDepth (AAAI 2023)**
  - 내용: LiDAR로 depth를 감독하고, camera-aware depth net을 쓰고, Efficient Voxel Pooling(LSS 대비 80배)을 넣었습니다.
  - → 우리: 외부 depth 신호가 LSS를 돕는다는 선례입니다. 우리 prior는 라벨 없는 대응물입니다.
- **[48] bevdet-tensorrt-cpp (GitHub)**
  - 플랫폼: AGX Orin, TRT 8.5.2, JetPack 5.1.1
  - 수치(FP16 29.19 ms): image 17.03, BEV pool 0.57, BEV stage 5.75 ms
  - 수치(INT8 20.96 ms): image 10.34, BEV 4.00 ms
  - Autoware autoware_tensorrt_bevdet으로 들어갔습니다. DLA는 쓰지 않습니다.
  - → 우리: LSS 계열의 가장 가까운 Orin 단계별 값입니다.
- **[49] CUDA-BEVFusion (NVIDIA)**
  - 수치: Orin에서 ResNet50 FP16 18 FPS(67.89 mAP), 부분 INT8 PTQ 25 FPS(67.66 mAP)
  - 이 정확도는 camera+LiDAR fusion 모델 값이라 camera-only의 근거로는 약합니다. DLA는 쓰지 않습니다.
  - → 우리: 공식 Orin BEV 배포도 GPU만 쓴다는 근거입니다.
- **[50] NVAutoNet (WACV 2024)**
  - 내용: DRIVE Orin GPU에서 8카메라를 18.72 ms(53 FPS)에 처리합니다. LUT lift가 카메라당 0.30 ms입니다. 카메라 encoder 합은 12.4 ms [계산]이고, 이는 표의 행을 우리가 더한 값입니다.
  - DLA는 쓰지 않습니다. Jetson AGX Orin이 아니라 DRIVE Orin입니다.
  - → 우리: 산업 BEV도 GPU만 쓴다는 근거입니다.
- **[51] Fast-BEV (TPAMI 2024)**
  - 내용: depth를 균일하다고 가정하고 LUT로 투영합니다. depth net이 없습니다.
  - 수치: M0가 Orin TRT 8.4 INT8 "without DLA"에서 22.3 ms(2D 9.9, view transform <0.2, 3D 12.2 ms)입니다. TDA4VM에서는 DSP와 CPU로 순차 실행해 71.7 ms입니다.
  - → 우리: 같은 SoC의 비교 대상입니다. 균일 depth LUT를 ablation으로 넣어 prior의 비용을 정당화합니다.
- **[52] Fast-BEV++ (IROS 2026)**
  - 내용: Index-Gather-Reshape 구조이고, depth 확률을 element-wise 곱으로 합칩니다. plugin 없이 TensorRT만 씁니다.
  - 수치: 같은 FP16에서 Fast-BEV보다 Xavier 3.5배, Orin X 3.9배, T4 3.0배 빠릅니다. INT8에서는 Orin X와 T4에서 >100 FPS이고, T4에서 134 FPS입니다. Journey 6E 수치는 없고, "Jetson AGX Orin X"라는 플랫폼 이름은 모호합니다.
  - DLA는 언급하지 않습니다.
  - → 우리: prior로 기울인 depth 분포를 index lift에 곱으로 넣는 방식의 근거입니다.
- **[53] TIER IV METEOR (GTC 2026)**
  - 내용: AGX Orin에서 8카메라 BEV 모델을 TensorRT INT8로 돌립니다. 공개된 2:4 sparse 가중치로 67.4 ms(14.8 FPS), dense 기본 엔진으로 75.4 ms입니다.
  - 자료에 DLA 언급이 없습니다.
  - → 우리: 최근의 Orin BEV 배포도 GPU만 쓴다는 근거입니다.
- **[54] PTQAT (ICCVW 2025)**
  - 수치: BEVDepth4D TRT INT8에서 FP16 52.2 NDS@18 FPS, NVIDIA PTQ 44.1@35, PTQAT W8A8 50.3@31입니다. GPU 종류는 밝히지 않았습니다.
  - → 우리: depth branch에는 선택적 QAT나 혼합 정밀도가 필요합니다.
- **[55] QD-BEV (ICCV 2023)**
  - 내용: BEVFormer를 그대로 QAT하면 불안정합니다. view-guided distillation을 썼고, W4A6 Tiny가 37.2 NDS입니다. backbone과 encoder가 가장 민감합니다.
  - → 우리: 모듈별로 정밀도를 고르는 근거입니다.
- **[56] Jun & Lee (Sensors 2025)**
  - 내용: AGX Orin에서 FP16으로 쟀습니다.
  - 수치(LSS-EffNet-B0, 224x480): 182.8 ms(30 W), 136.4 ms(50 W), 44.7 mIoU
  - 수치(448x800): 448.1/324.1 ms, 47.1 mIoU
  - car IoU는 32.9 vs 36.1로 FP32 표의 값입니다.
  - runtime과 측정 절차는 밝히지 않았습니다. gpudla 검증 패스는 MDPI에 접근하지 못했고, 이 수치는 opt 패스가 PMC 전문에서 확인했습니다.
  - → 우리: 거의 같은 모델·하드웨어의 공개 수치입니다. 같은 30/50 W 모드로 보고하되 맥락 비교로만 씁니다. 속도 향상은 우리의 강한 GPU-only TRT FP16 baseline(stream/graph/MPS로 겹침)에 대해서만 보고합니다. 참고로 TensorRT로 돌린 LSS 계열 BEVDet은 AGX Orin에서 21~29 ms입니다(모델·해상도는 다름) [48].
- **함께 볼 것:** [18] bevformer-int8-eq, [27] XPeng, [28] TI, [30] Jigsaw

---

## 6. Depth foundation model과 엣지 ViT 추론 효율

UniDepthV2의 Orin 실측은 찾은 것 중 Jiang 2026 하나뿐입니다 [58]. 단독 저자 preprint이고 저자는 NODAR 직원입니다. repo의 결과 파일과 export 스크립트로 수치를 확인했습니다.

- **수치:** 644x938에서 ViT-S가 42.5 ms입니다. 6카메라를 native 해상도로 순차 실행하면 ≈255 ms [계산]입니다. 우리 입력 378x658에서 6카메라 ViT-S는 78~105 ms로 추정합니다(REPORT [추정]).
- **정밀도:** ViT는 FP16이 맞습니다. Orin(SM87)에는 FP8이 없고, INT8 MHA fusion은 token 512개 이하에서만 됩니다 [68]. 이 한도는 보관된 10.x 가이드 기준이므로 TRT 10.3에서는 trtexec `--dumpLayerInfo`로 확인합니다. dinov2-base INT8이 A100/V100/A10에서 FP16보다 약간 느렸다는 커뮤니티 보고도 있습니다(PyTorch-Quantization, Orin 아님) [69].
- **줄이는 방법:** 해상도(0.2~0.6 MP) [57], 토큰 축소 [66,67], 증류 [61–63]가 있습니다.
- **BEV 안의 FM:** 모델 측 선례는 Hayes et al. [59]입니다.

- **[57] UniDepthV2 (TPAMI 2026)**
  - 수치: A6000, 0.5 MP에서 S/B/L이 23.0/35.1/65.4 ms, 파라미터 34.2/114.4/353.8M입니다.
  - 0.2~0.6 MP로 학습했고, 논문은 "can effectively trade off resolution for speed"라고 씁니다. 공식 ONNX export가 있습니다.
  - README의 "under submission"은 오래된 표기이니 TPAMI판을 인용합니다.
  - → 우리: 0.2~0.6 MP가 문서화된 안전 범위입니다. ViT-S를 고르는 근거입니다.
- **[58] Jiang 2026 (arXiv preprint)**
  - 조건: AGX Orin 64GB, JetPack 6.2, TRT 10.3, MAXN, FP16, batch 1
  - 수치: 644x938(0.6 MP)에서 UniDepthV2 S/B/L이 42.5/85.0/182.1 ms(1.72/3.69/8.28 J)입니다. FP16과 FP32의 차이는 0.05~0.49%(한 장면의 median 상대 차이)입니다.
  - Metric3Dv2-S는 54.5 ms(616x1064 입력이라 644x938과 바로 비교할 수 없음)이고 FP16 drift가 1.3~3.3%입니다. DA-V2-S(full resolution)의 17.5% drift는 SDPA export 형태 문제로 보이고, attention을 softmax(q·s·kᵀ)v로 export하면 해결됐습니다.
  - 한계: 실내 정적 장면 10개입니다. 0.6 MP 미만, batch 6, 주행 영상, DLA 동시 실행은 없습니다.
  - → 우리: 찾은 것 중 유일한 Orin 예산입니다. ViT-B/L은 예산 밖입니다.
- **[59] Hayes, Sistu, Eising (EI 2025 / OJVT 2025)**
  - 내용: frozen DINOv2와 Metric3Dv2를 LSS에 넣었습니다.
  - 수치: IoU 33.0→41.9(DINOv2-Giant + Metric3Dv2-Giant), 절반 데이터로 40.4(+7.4). DINOv2-Small + Metric3Dv2-Giant 조합은 40.1입니다(depth 쪽은 Giant 그대로).
  - 논문은 DINOv2-Giant의 1.1B 파라미터만 밝혔고 Metric3Dv2 크기는 쓰지 않아서, 추가 파라미터 총량은 이보다 많습니다.
  - 학습 비용은 1k iteration당 900 s vs 120 s입니다. A100만 썼고 추론 시간은 없습니다.
  - → 우리: 모델 측 선례입니다. 우리 기여는 on-device 쪽입니다.
- **[60] VPE (arXiv preprint, NASA JPL)**
  - 내용: AGX Orin GPU에서 DINOv2 ViT-S를 공유하고 head를 CUDA MPS로 돌립니다. DLA는 쓰지 않습니다.
  - 수치: TRT에서 ≥50 Hz, 순차 대비 최대 3배. 1080p에서 DAv2 depth head 20 ms입니다.
  - → 우리: 강한 GPU-only 동시 실행 baseline의 형태입니다.
- **[61] Depth Anything V2 (NeurIPS 2024)**
  - 내용: 합성 데이터로 학습한 teacher의 pseudo-label로 25M~1.3B student를 학습합니다. label 수준 증류가 "easier and safer"라고 봅니다.
  - → 우리: prior를 줄이는 레시피입니다.
- **[62] DepthART (ACM MM 2026)**
  - 내용: DA-V2-L의 relative depth를 TinyViM+DPT(6.0~32.6M)로 증류하고, 카메라 intrinsics를 prompt로 넣습니다.
  - 수치: Orin NX에서 S가 102 FPS(224x224, FP32/TF32)입니다.
  - Mamba식 block은 DLA에 맞지 않을 가능성이 큽니다.
  - → 우리: 증류 baseline 후보입니다. 다만 relative depth 모델이라 metric prior로 쓰려면 scale 복원이나 metric 증류가 필요합니다.
- **[63] NanoSAM (NVIDIA-AI-IOT)**
  - 내용: TinyViT encoder를 ResNet18로 증류했습니다.
  - 수치: AGX Orin TRT FP16에서 35→4.2 ms, mIoU 0.728→0.706
  - teacher를 FP16 엔진으로 만들면 결과가 틀려서 FP32로 뒀습니다.
  - → 우리: CNN student라면 DLA에도 올릴 수 있습니다. ViT FP16 엔진 출력은 검증해야 합니다.
- **[64] QuartDepth (CVPR 2025)**
  - 내용: Metric3D와 Depth Anything을 W4A8/W4A4로 PTQ했습니다. depth decoder에 극단적인 outlier가 계속 나타납니다.
  - 수치: DA ViT-L의 NYUv2 AbsRel 0.056→0.058(W4A8). 속도는 28 nm ASIC을 시뮬레이션한 값입니다.
  - → 우리: depth decoder는 FP16으로 둡니다.
- **[65] RepQ-ViT (ICCV 2023)**
  - 내용: post-LN activation의 채널 간 편차와 power-law softmax 분포를 재매개변수화해서 4-bit PTQ를 실용화했습니다. DINOv2에는 적용하지 않았습니다.
  - → 우리: ViT INT8이 어려운 이유를 설명하는 배경 인용입니다.
- **[66] Liang et al. (NeurIPS 2022)**
  - 내용: 학습 없이 token을 clustering하고 다시 복원합니다.
  - 수치: DPT-Hybrid의 KITTI FPS 11.38→14.75(RMSE 2.573→2.597), NYUv2 17.58→24.03
  - → 우리: 찾은 것 중 depth에서 평가된 유일한 training-free 토큰 축소이고, dense grid를 복원하므로 UniDepthV2 decoder에 맞습니다. 다만 DPT-Hybrid에서만 평가됐고 DINOv2/UniDepthV2에서는 검증되지 않았습니다.
- **[67] ToMe (ICLR 2023)**
  - 내용: 학습 없이 token을 병합합니다. ViT-L/H 처리량이 2배이고 정확도는 0.2~0.3% 떨어집니다. dense 출력에는 unmerge가 필요합니다.
  - → 우리: 고정 비율이면 TRT의 static shape를 유지할 수 있습니다.
- **[68] TensorRT "Working with Transformers"**
  - 내용: MHA fusion 패턴입니다. FP16은 head 16~256이고, INT8은 head 16/32/64와 token ≤512가 필요합니다. FP8은 SM89 이상입니다. trtexec `--dumpLayerInfo`에서 'mha'를 확인합니다.
  - → 우리: 0.2 MP는 ≈1,000 token [계산]이라 INT8 MHA를 쓸 수 없습니다. ViT는 FP16입니다.
- **[70] TAO NvDepthAnythingV2**
  - 내용: DINOv2는 export 때 patch 수를 상수로 접어 넣으므로 해상도를 고정해야 하고, batch 축만 dynamic입니다. INT8 경로는 없습니다.
  - → 우리: depth 해상도마다 엔진 하나를 만들고 6카메라는 batch 축에 넣습니다.
- **[71] ModelOpt**
  - 내용: PTQ/QAT/증류를 하고 Q/DQ ONNX를 만듭니다.
  - DLA용 `--target_dla`: TRT ≤10.7에서는 Q/DQ Translator를 거치고, 11.4 이상에서는 직접 씁니다. 그 사이 버전은 지원하지 않습니다.
  - → 우리: ViT와 CNN 모두의 표준 툴체인입니다.

---

## 7. DLA 특화 최적화

TensorRT의 DLA 제약 [72]은 다음과 같습니다.
- shape는 static이어야 합니다.
- activation은 ReLU, Sigmoid, TanH, clipped ReLU, leaky ReLU만 됩니다. INT8 Sigmoid/TanH는 FP16으로 올려 실행합니다.
- pooling window는 1~8이고, Reduce는 4D의 MAX만 됩니다. Softmax는 Orin에서만 됩니다.
- TensorRT DLA layer 목록에는 LayerNorm, GELU, MatMul이 없습니다. DLA-SW op 표에서도 MatMul은 두 번째 입력이 상수일 때만 되므로, activation끼리의 MatMul은 돌지 않습니다 [24].
- bilinear 배율은 정수 1~4입니다. Shuffle과 Slice는 4D만 받습니다.
- Padding layer가 없습니다. loadable은 코어당 16개까지입니다.

LSS에서 걸리는 곳은 다음과 같습니다.
- **SE 16개의 GlobalAveragePool**
  - 문제: Reduce AVG가 없고, 가장 작은 SE map도 4x11(128x352)·7x15(224x480)이라 모든 SE map이 적어도 한 축에서 pooling window 8을 넘습니다. Orin DLA에서 GAP가 GPU로 떨어진 사례가 있습니다 [13,34].
  - 해결: AvgPool 연쇄로 바꿉니다. 37개로 수학적으로 같고 최대 차이는 1.2e-5입니다(REPORT [로컬]). 상수 depthwise conv 연쇄 [24]나 EfficientNet-Lite 교체 [75]도 됩니다.
- **ZeroPad2d:** conv에 접어 넣습니다. 비대칭 padding을 받는지는 문서에 없습니다.
- **align_corners bilinear:** DLA 문서에는 언급이 없습니다. REPORT는 IResizeLayer 기준으로 half_pixel만 받는다고 봤습니다. 실측으로 확인해야 합니다.
- **정밀도:** INT8이어야 합니다. Orin DLA의 FP16 conv는 Xavier보다 최대 2배 느릴 수 있습니다.

transformer는 DLA에서 조각납니다 [11,78]. DEST처럼 attention을 conv·pooling 연산만으로 다시 짠 설계가 있지만, DEST 자체에는 DLA 결과가 없고(V100 측정) DLA에서 돈 것은 MTMI가 쓴 DEST식 decoder뿐입니다 [18,79]. Orin DLA를 목표로 한 NAS는 찾지 못했습니다(Xavier만 [6,76]).

- **[72] TensorRT DLA 문서 (11.5 latest, 10.x archive, strongly typed DLA, release notes, 마이그레이션 가이드)**
  - 내용: 위 제약과 버전 상태입니다.
  - 10.x 중 DLA를 지원한 마지막 버전은 10.7입니다. JetPack 6.2의 TRT는 10.3입니다. 10.16.1 release notes에는 "Orin DLA is not supported"라고 나옵니다.
  - 11.0~11.3에는 DLA가 없고, 11.4.0은 Windows on ARM만 지원합니다.
  - 11.4.1은 JetPack 7.2.2 이상에서 Orin DLA를 GA로 지원합니다(7.2.2 출시는 미확인). strongly typed이고 calibrator가 없습니다. INT8/FP16이 섞인 DLA 네트워크는 10.3보다 30% 넘게 느려진 사례가 있습니다.
  - 11.5는 JetPack을 지원하지 않습니다. Thor에는 DLA가 없고, 11.x는 DriveOS DLA를 지원하지 않습니다.
  - → 우리: 무엇을 DLA에 올릴지와 어느 스택에서 잴지를 정하는 1차 문서입니다.
- **[24] DLA-SW (함께 볼 것)**
  - op 표: GlobalAveragePool과 ReduceMean은 DLA SW에서는 native지만 TensorRT에서는 RFE입니다. ReduceMean은 AvgPool이나 Conv로 재구성합니다. MatMul은 두 번째 입력이 상수일 때만 됩니다.
  - Orin DLA에서 ResNet-50 INT8은 75.54%입니다(GPU INT8 76.00%).
  - FAQ는 EfficientNet-Lite/EdgeTPU, MobileNet, ResNet, YOLO를 DLA에 통째로 올라가는 backbone으로 듭니다. QDQ Translator는 EfficientNet용 onnxoptimizer를 0.3.2로 고정합니다.
  - → 우리: SE/GAP 수술의 1차 근거입니다.
- **[73] jetson_dla_tutorial (2022)**
  - 내용: GroupNorm을 BatchNorm으로 바꾸니 305.9→649.7 qps가 됐습니다. GAP는 GPU REDUCE로 떨어졌고, 2x2 AveragePool로 바꾸니 DLA ForeignNode 하나가 됐습니다. profile은 static이어야 합니다.
  - → 우리: fallback을 없애는 절차와 Nsight profiling 방법입니다.
- **[74] Wu et al. 2020 (arXiv, NVIDIA)**
  - 내용: EfficientNet-b0은 PTQ에 가장 취약한 모델 중 하나입니다.
  - 수치: max calibration 22.3%, entropy 72.06%, FP32 76.85%. 민감 layer 10개를 제외하면 76.35%, QAT는 76.95%입니다. Swish는 균일 양자화를 어렵게 합니다.
  - → 우리: CamEncode의 DLA INT8은 QAT나 부분 양자화로 해야 합니다.
- **[75] EfficientNet-Lite (TF Blog 2020)**
  - 내용: SE를 빼고 Swish를 ReLU6로 바꿨습니다. Swish는 PTQ에서 75→46%였고, ReLU6는 74.4%(FP32 75.1%)입니다.
  - → 우리: SE 수술의 대안입니다. LSS를 다시 학습해야 합니다.
- **[23] cuDLA YOLOv5 (함께 볼 것)**
  - 내용: 모든 tensor에 Q/DQ를 넣어야 합니다. scale이 없는 layer는 FP16이 됩니다.
  - DLA 3.14는 INT8 SiLU fusion을 추가했지만 TRT 문서는 INT8 Sigmoid를 FP16으로 올린다고 씁니다. 실측으로 확인해야 합니다.
  - → 우리: static batch-3 loadable 두 개(카메라 3+3)를 만듭니다.
- **[76] MaGNAS (TECS 2023)**
  - 내용: AGX Xavier에서 ViG 아키텍처와 GPU/DLA 매핑을 함께 탐색합니다.
  - 수치: GPU-only 대비 지연 1.57배, 에너지 효율 3.38배, 정확도 −0.11%
  - → 우리: 공동 설계의 비교 대상입니다. Orin DLA를 목표로 한 NAS는 찾지 못했습니다.
- **[77] cuDLA app note**
  - 내용: hybrid 모드는 CUDA stream을 씁니다. standalone 모드는 NvSciBuf와 NvSciSync를 쓰고 CUDA를 쓰지 않습니다. TRT 8.5부터 기본이 cuDLA라서 실제 선택지는 hybrid와 standalone 둘입니다. 두 모드의 이득 차이를 정량화한 공개 자료는 찾지 못했습니다.
  - → 우리: DLA0/DLA1과 GPU ViT, fused lift 사이에 명시적 fence를 두는 경로입니다.
- **[78] Shin 2026 (arXiv preprint)**
  - 내용: Orin DLA는 "INT8-only datapath (FP16 is 13.87x slower)"이고, CNN에서 51.29 inf/s/W로 iGPU의 약 1.55배입니다. 일부 perf/W는 DLA 전력을 분리하지 못해 host 쪽 전력 경계로 쟀습니다.
  - ResNet-50은 fallback 2개로 깨끗하게 올라갔습니다. DETR은 GPU fallback layer가 404개였고 398.64 ms가 걸렸습니다(GPU 13.28 ms).
  - → 우리: transformer는 DLA에서 조각난다는 정량 근거입니다. NVIDIA 밖에서 잰 Orin DLA perf/W이기도 합니다.
- **[79] DEST (CVPR 2022 T4V workshop)**
  - 내용: softmax를 max pooling으로, GELU를 ReLU로 바꾸고 LayerNorm을 뺐습니다. 연산은 conv와 pooling 계열만 씁니다. 지연은 V100(TRT 8.2)에서 쟀고, 논문에 DLA 주장은 없습니다. MTMI가 DEST의 progressive decoder를 DLA에서 INT8로 돌립니다 [18].
  - → 우리: DLA 지원 연산만 쓰는 attention 설계의 예입니다(DLA에서는 미검증). 우리는 FM을 그대로 GPU에 둡니다.
- **모델 수정 선례:** LeakyReLU→ReLU [10], SPP 제거와 Slice→Conv [21], AdaptiveAvgPool→AvgPool(k=7)과 Linear→1x1 conv [14], transposed conv padding→cropping layer [12]

---

## 8. 우리 연구의 위치

**이번 실험이 채울 공백**

1. **DLA에 올린 BEV를 공개 자료에서 찾지 못했습니다.**
   - 다시 확인한 대상: DL4AGX BEV 샘플 [18], CUDA-BEVFusion [49], bevdet-tensorrt-cpp [48], Fast-BEV(논문에 "without DLA") [51], Fast-BEV++ [52], NVAutoNet [50], METEOR [53]. 모두 DLA를 쓰지 않습니다. HotBEV는 다시 확인하지 않았습니다.
   - 예외: DRIVE AV(BEV 여부 비공개) [16], XPeng(비공개) [27], TI FastBEV 데모(비NVIDIA, 네트워크 전체를 C7x NPU에서) [28], Fast-BEV의 TDA4VM 실행(비NVIDIA, DSP/CPU 순차) [51], trt-lightnet(DLA용 depth CNN + 기하적 BEV grid, 학습 BEV 아님, DLA 수치 없음) [21], Jigsaw(미확인) [30]
   - SE가 있는 EfficientNet을 DLA에 통째로 올린 보고도 찾지 못했습니다. Twill은 EfficientNet-B4를 DLA에 배치했지만 fallback 여부를 밝히지 않았습니다 [8]. TensorRT DLA의 Reduce는 MAX만 지원하므로 SE squeeze는 GPU로 떨어졌을 가능성이 큽니다(우리 추론).
   - → CamEncode를 fallback 없는 INT8 DLA로 이식합니다(SE/GAP, Pad, E2). BevEncode도 선택 사항입니다(E3).
2. **ViT FM(GPU)과 DLA CNN을 같은 프레임에서 병렬로 돌린 공개 사례를 찾지 못했습니다.**
   - 같은 입력을 GPU와 DLA 두 갈래로 병렬 처리하는 구조 자체는 이미 있습니다: HaX-CoNN Scenario 2 [1], 2019 DRIVE AGX 예제 [17], Map-and-Conquer [6] (모두 CNN이나 분류 워크로드). 새로운 것은 ViT depth FM + 6카메라 CNN + lift 결합이라는 워크로드와 그 측정값뿐입니다.
   - 다른 점: MTMI는 프레임 안에서 순차입니다 [18]. Twill은 독립된 요청입니다 [8]. H-FraDS는 반대 배치입니다 [11].
   - → 같은 프레임 두 갈래를 lift에서 합칩니다(E4).
3. **GPU의 ViT와 DLA의 CNN 사이의 경합을 정량화한 연구를 찾지 못했습니다.**
   - HaX-CoNN·KAIST·A2는 CNN끼리였습니다(PCCS는 합성 부하로 보정) [1,31–33]. H-FraDS는 반대 배치(DLA의 Swin + GPU의 YOLOv8)이고 fallback이 지배적이며 경합은 정성적으로만 다뤘습니다 [11]. Twill은 같은 배치를 썼지만 경합을 재지 않았습니다 [8].
   - 기존 경합 모델은 Xavier에서 합성 부하로 보정한 PCCS [31]와, JetPack 4.5/5.x의 Xavier·Orin에서 CNN으로 보정한 HaX-CoNN [1]입니다. JetPack 6/TRT 10 특성화는 찾지 못했습니다.
   - → E4: 엔진별 단독 vs 동시, EMC 사용률
4. **FM prior BEV의 임베디드 수치를 찾지 못했습니다.**
   - Hayes는 A100만 썼습니다 [59].
   - → on-device 정확도, 지연, 에너지
5. **저주기 prior의 staleness를 잰 연구를 찾지 못했습니다.** 원래 검색 결과입니다.
   - → prior 나이와 물체 속도별 IoU
6. **LSS의 depth softmax, outer product, prior fusion의 INT8 민감도를 본 연구를 찾지 못했습니다.**
   - → 모듈별 IoU 변화
7. **UniDepthV2의 0.6 MP 미만·batch 6 Orin 측정을 찾지 못했습니다** [58].
   - → E1에서 378x658 입력, batch 6 엔진으로 잽니다.

**남는 공백 (이번 범위 밖)**

- DINOv2 계열 metric depth의 TRT INT8 결과를 찾지 못했습니다. QuartDepth는 시뮬레이션 ASIC의 W4A8/W4A4만 다뤘고 [64], 찾은 TensorRT 쪽 증거는 issue #489 하나입니다 [69]. 이번에는 ViT를 FP16으로 둡니다.
- depth FM 토큰 축소의 TRT 지연을 잰 연구를 찾지 못했습니다. 가장 가까운 것은 DPT-Hybrid에서 평가한 Liang et al.입니다 [66].
- Orin DLA를 목표로 한 NAS를 찾지 못했습니다(Xavier만 [6,76]).

**방어 가능한 주장 문구:** "To our knowledge, the first publicly documented camera-BEV (LSS) deployment on Jetson AGX Orin in which a foundation-model depth ViT on the GPU runs concurrently with a fallback-free INT8 CNN image branch on the DLAs (same-frame or at a reduced prior rate), reported with measured latency, energy, IoU and GPU-ViT/DLA-CNN contention."

- 이 문구는 E2와 E4 측정이 끝난 뒤에만 씁니다. 병렬 구조는 HaX-CoNN Scenario 2 [1], 2019 DRIVE AGX 예제 [17], Map-and-Conquer [6]의 것으로, transformer-GPU/DLA-head 분할은 MTMI [18]의 것으로 명시합니다.
- prior를 낮은 주기로 돌리거나 프레임을 pipeline하면 두 갈래가 같은 프레임을 보지 않습니다. 그때는 MTMI·Raju의 프레임 pipeline [14,18]이나 RT-BEV의 keyframe 재사용 [43]에 가까우므로, 배포 구성에 맞춰 "same-frame"과 "reduced prior rate" 중 하나로 씁니다.

**피해야 할 과장**

- **"first" 금지 항목:** GPU/DLA 동시 실행·분할 [1–3,5,10,16,17,19], contention-aware 매핑 [1,32,33], transformer-GPU/CNN-DLA 배치 [8,18], transformer를 포함한 multi-DNN 매핑 [7,8], 한 모델 안의 GPU/DLA 병렬 [6,18], DLA 위 depth [18,20], BEV에서의 DLA 사용 [16,27], LSS와 FM prior [59], precomputed geometry를 쓰는 fused lift/splat 커널 [45,46,52], depth 모델의 저해상도·저주기 실행 자체 [39–41,43]
- **"간섭 없음":** [24,26,32]이 반대 근거입니다. Raju의 "unaffected"는 측정한 값이 아닙니다 [14].
- **합산 수치 인용:** NVIDIA 블로그의 합산 열 [16]은 실제 동시 실행이 아니라 단순 합일 가능성이 큽니다. jetson_benchmarks [25]와 MLPerf [19]는 실제로 동시에 돌리지만 같은 모델 복제본의 총 처리량(DLA는 GPU fallback 허용)이라, 우리 분할 구성의 성능이나 지연 근거가 아닙니다.
- **약한 GPU-only baseline:** 두 모델을 모두 GPU에서 stream, graph, MPS로 겹친 baseline과 비교해야 합니다 [3,60]. Jun & Lee의 136~183 ms [56]는 맥락 비교로만 씁니다.
- **큰 지연 단축:** GPU 시간 대부분은 UniDepth가 씁니다. CamEncode를 옮겨 아끼는 시간은 3~8 ms [가정]이고, ViT-S 378x658 프레임 기준 2~9% [추정]입니다. depth 쪽을 ViT-S 252x448로 줄이면 최대 절약이 5~22%로 커집니다 [추정, REPORT 3절]. 경합이 이를 상쇄할 수 있습니다.
- **GPU 여유와 에너지 이득도 측정 전에는 가설입니다.** 더 안전한 주장은 GPU 여유 확보와 에너지 절감입니다. DLA는 추론 한 번이 느려도 GPU를 비운다는 선례가 있습니다 [10,16]. 다만 30/15 W에서 DLA 비중 69~74%는 sparse INT8 peak TOPS 비중(사양)이고, 3~5배 perf/W는 NVIDIA 수치입니다 [16]. 독립 측정 [78]은 CNN에서 약 1.55배였고 DLA 전력은 분리되지 않았습니다.
- **이식성:** Thor, DriveOS용 TRT 11.x, JetPack 7.2/7.2.1에는 그대로 옮겨지지 않습니다 [26,72].
- **인용할 때 붙일 단서**
  - DRIVE AV와 XPeng은 세부를 밝히지 않았습니다.
  - Jigsaw의 내용은 survey의 서술이고, 속도 향상은 확인하지 못했습니다.
  - H-FraDS는 수치가 서로 완전히 맞지 않고, 1:2 분배에 쓰인 DLA 수도 검증 패스마다 엇갈립니다.
  - Jiang은 단독 저자 preprint입니다.
  - Bi3D의 GPU 수치는 RTX 3060 값입니다.
  - cuDLA-samples는 DRIVE Orin-X 값입니다.
  - 포럼의 경합 수치는 단일 사례이고, DRIVE 수치는 우리 보고서와 출처 표기가 다릅니다.
  - PCCS·AxoNN의 전문 수치는 opt 패스만 확인했습니다.
  - 얼굴 인식 파이프라인 [13]은 신뢰도 medium입니다.
- **"UniDepth-LSS (ECCV 2026)":** 논문이나 목록을 찾지 못했습니다. 우리 방법의 이름이라면 prior art가 아닙니다.

분량 때문에 뺀 확인된 문헌: JDIMO(TACO 2025), EfficientViT(ICCV 2023), PTQ4ViT(ECCV 2022), FQ-ViT(IJCAI 2022), DynamicViT, EViT, FlashAttention, MatrixVT(ICCV 2023), GKT, Metric3D v2(TPAMI 2024), Miangoleh et al.(CVPR 2021), BWLOCK++(ECRTS 2018), Yang et al.(RTAS 2019), EfficientNet-EdgeTPU, Jetson AGX Orin Technical Brief.

---

## 9. References

[1] I. Dagli and M. E. Belviranli, "Shared Memory-contention-aware Concurrent DNN Execution for Diversely Heterogeneous System-on-Chips," ACM PPoPP, pp. 243-256, 2024. doi:10.1145/3627535.3638502 (arXiv:2308.05869)
[2] I. Dagli, A. Cieslewicz, J. McClurg, and M. E. Belviranli, "AxoNN: Energy-Aware Execution of Neural Network Inference on Multi-Accelerator Heterogeneous SoCs," DAC, pp. 1069-1074, 2022. doi:10.1145/3489517.3530572. Companion: I. Dagli and M. E. Belviranli, "Multi-accelerator Neural Network Inference in Diversely Heterogeneous Embedded Systems," IEEE/ACM RSDHA Workshop, pp. 1-7, 2021. doi:10.1109/RSDHA54838.2021.00006
[3] E. Jeong, J. Kim, and S. Ha, "TensorRT-Based Framework and Optimization Methodology for Deep Learning Inference on Jetson Boards," ACM TECS 21(5):1-26, 2022. doi:10.1145/3508391. Precursor: E. Jeong et al., "Deep Learning Inference Parallelization on Heterogeneous Processors With TensorRT," IEEE Embedded Systems Letters 14(1):15-18, 2022. doi:10.1109/LES.2021.3087707
[4] D. Chun, J. Choi, H.-J. Lee, and H. Kim, "CP-CNN: Computational Parallelization of CNN-Based Object Detectors in Heterogeneous Embedded Systems for Autonomous Driving," IEEE Access 11:52812-52823, 2023. doi:10.1109/ACCESS.2023.3280552
[5] R. Pujol et al., "Generating and Exploiting Deep Learning Variants to Increase Heterogeneous Resource Utilization in the NVIDIA Xavier," ECRTS, LIPIcs 133, 23:1-23:23, 2019. doi:10.4230/LIPIcs.ECRTS.2019.23
[6] H. Bouzidi, M. Odema, H. Ouarnoughi, S. Niar, and M. A. Al Faruque, "Map-and-Conquer: Energy-Efficient Mapping of Dynamic Neural Nets onto Heterogeneous MPSoCs," DAC, pp. 1-6, 2023. doi:10.1109/DAC56929.2023.10247722 (arXiv:2302.12926)
[7] A. Karatzas and I. Anagnostopoulos, "MapFormer: Attention-Based Multi-DNN Manager for Throughput & Power Co-Optimization on Embedded Devices," ICCAD, pp. 1-9, 2024. doi:10.1145/3676536.3676724
[8] Z. Taufique, A. Vyas, A. Miele, P. Liljeberg, and A. Kanduri, "Twill: Scheduling Compound AI Systems on Heterogeneous Mobile Edge Platforms," ICCAD (accepted), 2025. arXiv:2507.00491
[9] M. Han, W. Shen, R. Chen, B. Zang, and H. Chen, "Holistic Heterogeneous Scheduling for Autonomous Applications using Fine-grained, Multi-XPU Abstraction," arXiv:2508.09503, 2025. [preprint]
[10] H.-H. Sung et al., "Brief Industry Paper: Enabling Level-4 Autonomous Driving on a Single $1k Off-the-Shelf Card," IEEE RTAS, 2022. arXiv:2110.06373
[11] A. Abdul Majeed, M. Meribout, N. Joseph, A. K. Haile, and M. A. Al Faruque, "Edge Physical AI Deployment of Vision Transformers on Heterogeneous Edge GPU Targeting Autonomous Vehicles," arXiv:2607.10942, 2026. [preprint]
[12] A. Abdul Majeed, M. Meribout, and S. M. Sali, "Edge GPU Aware Multiple AI Model Pipeline for Accelerated MRI Reconstruction and Analysis," arXiv:2510.01730, 2025 (v2 Sep 2026). [preprint]
[13] A. Baobaid and M. Meribout, "Leveraging Simultaneous Usage of Edge GPU Hardware Engines for Video Face Detection and Recognition," arXiv:2505.04502, 2025. [preprint, medium confidence]
[14] V. Raju, "Achieving Near-Zero-Overhead Multi-Model Hierarchical Classification in Real-Time Detection Pipelines," arXiv:2608.11770, 2026. [preprint, single author]
[15] A. Abdul Majeed, M. Meribout, and S. M. Sali, "Scheduling Techniques of AI Models on Modern Heterogeneous Edge GPU – A Critical Review," IEEE Trans. Industrial Informatics 22(4):2641-2652, 2026. doi:10.1109/TII.2025.3642530 (arXiv:2506.01377)
[16] R. Cherukuri and O. Knieps, "Maximizing Deep Learning Performance on NVIDIA Jetson Orin with DLA," NVIDIA Technical Blog, 2023. https://developer.nvidia.com/blog/maximizing-deep-learning-performance-on-nvidia-jetson-orin-with-dla/ [vendor]
[17] A. Dixit, N. Dasan, Y.-T. Cheng, L. An, and J. Park, "Object Detection and Lane Segmentation Using Multiple Accelerators with DRIVE AGX," NVIDIA Technical Blog, 2019. https://developer.nvidia.com/blog/drive-agx-accelerators-object-detection/ [vendor]
[18] NVIDIA, "DL4AGX AV-Solutions: mtmi and bevformer-int8-eq," GitHub, 2024 (mtmi added May 2024; bevformer-int8-eq added Oct 2024, README updated Mar 2026). https://github.com/NVIDIA/DL4AGX (AV-Solutions/mtmi, AV-Solutions/bevformer-int8-eq; the other AV-Solutions BEV/3D samples were re-checked in the same repository) ; webinar: https://www.nvidia.com/en-us/on-demand/session/other2024-inferenceauto/ [repository, vendor]
[19] D. Salvator, A. Nanjappa, J. Suh, I. Tramble, and M. Sridhara, "Getting the Best Performance on MLPerf Inference 2.0," NVIDIA Technical Blog, 2022. https://developer.nvidia.com/blog/getting-the-best-performance-on-mlperf-inference-2-0 ; A. Eassa et al., MLPerf Inference 2.1 blog, 2022: https://developer.nvidia.com/blog/full-stack-innovation-fuels-highest-mlperf-inference-2-1-results-for-nvidia/ ; MLCommons, inference_results_v3.1: https://github.com/mlcommons/inference_results_v3.1 [vendor, repository]
[20] NVIDIA Isaac ROS, "Isaac ROS Depth Segmentation (Bi3D)" and Bi3D Proximity Segmentation model card, 2021-2025. https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_depth_segmentation ; https://catalog.ngc.nvidia.com/orgs/nvidia/teams/isaac/models/bi3d_proximity_segmentation [repository, vendor documentation]
[21] D. Umeda (TIER IV), "Edge AIのためのDNN推論処理の最適化," slides, 2023. https://www.docswell.com/s/TIER_IV/KGX2L8-2023-07-24-120048 ; TIER IV, trt-lightnet: https://github.com/tier4/trt-lightnet ; Autoware, autoware_tensorrt_yolox: https://autowarefoundation.github.io/autoware_universe/main/perception/autoware_tensorrt_yolox/ [slides, repository, documentation]
[22] NVIDIA, DeepStream SDK Developer Guide (Quickstart; DS 7.1 Performance) and Jetson Platform Services docs, 2019-2026. https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_Quickstart.html ; https://archive.docs.nvidia.com/metropolis/deepstream/7.1/text/DS_Performance.html ; https://docs.nvidia.com/jetson/jps/deepstream/deepstream.html [vendor documentation]
[23] L. Zhao et al., "Deploying YOLOv5 on NVIDIA Jetson Orin with cuDLA: Quantization-Aware Training to Inference," NVIDIA Technical Blog, 2023. https://developer.nvidia.com/blog/deploying-yolov5-on-nvidia-jetson-orin-with-cudla-quantization-aware-training-to-inference/ ; https://github.com/NVIDIA-AI-IOT/cuDLA-samples [vendor, repository]
[24] NVIDIA, "Deep-Learning-Accelerator-SW (DLA-SW): reference models, ONNX operator support, op_reconstruction, QDQ Translator, FAQ," GitHub, 2022-2024. https://github.com/NVIDIA/Deep-Learning-Accelerator-SW [repository, vendor]
[25] NVIDIA-AI-IOT, "jetson_benchmarks: Benchmarks Targeted for Jetson (Using GPU+2DLA)," GitHub, 2020-2023 (last commit Dec 2023). https://github.com/NVIDIA-AI-IOT/jetson_benchmarks [repository, vendor]
[26] NVIDIA Developer Forums, practitioner threads with NVIDIA staff replies, 2022-2026: forums.developer.nvidia.com/t/run-pure-conv2d-node-on-dla-makes-gpu-get-slower/219770 ; forums.developer.nvidia.com/t/when-gpu-and-dla-are-used-at-the-same-time-the-time-consumption-increases-with-each-other/245332 ; https://forums.developer.nvidia.com/t/how-to-use-dla-correctly/322765 ; https://forums.developer.nvidia.com/t/getting-less-throughput-while-enabling-dlas-on-jetson-agx-orin/240064 ; https://forums.developer.nvidia.com/t/373788 ; https://forums.developer.nvidia.com/t/jetson-thor-nvdla/327947 [forum, non-peer-reviewed]
[27] P. L. Liu (XPeng), "The Practice of Mass Production Autonomous Driving," keynote, CVPR 2023 Workshop on End-to-end Autonomous Driving, 2023. https://cvpr.thecvf.com/virtual/2023/workshop/18449 ; Chinese transcription: https://chejiahao.autohome.com.cn/info/12783758 [talk; numbers from the transcription, medium confidence]
[28] Texas Instruments, BEV perception use case (FastBEV on TDA4VH/TDA4VPE/TDA4VL) and edgeai-tensorlab tech report, 2025. https://www.ti.com/en-us/technologies/edge-ai/use-cases/birds-eye-view ; https://github.com/TexasInstruments/edgeai-tensorlab/tree/main/docs/tech_reports/20250210-birds-eye-view-3d-detection-models [vendor]
[29] A. Sadek, A. Rao, and T. Toma, "Steering Towards Heterogeneous Compute for ADAS," Qualcomm whitepaper, n.d. (2024 or later). https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Efficient-Heterogeneous-Compute-Architecture-for-ADAS-ECUs.pdf [vendor]
[30] L. Sun et al., "Jigsaw: Taming BEV-centric Perception on Dual-SoC for Autonomous Driving," IEEE RTSS, pp. 280-293, 2024. doi:10.1109/RTSS62706.2024.00032 [primary text not read; contents as described in survey arXiv:2505.11970; medium confidence]
[31] Y. Xu, M. E. Belviranli, X. Shen, and J. Vetter, "PCCS: Processor-Centric Contention-aware Slowdown Model for Heterogeneous System-on-Chips," IEEE/ACM MICRO-54, pp. 1282-1295, 2021. doi:10.1145/3466752.3480101
[32] Y. Kim et al., "Interference-Aware DNN Serving on Heterogeneous Processors in Edge Systems," IEEE ICCD, pp. 199-206, 2024. doi:10.1109/ICCD63220.2024.00038
[33] L. Sun et al., "A2: Towards Accelerator Level Parallelism for Autonomous Micromobility Systems," ACM TACO 21(4), Art. 86, 2024. doi:10.1145/3688611
[34] M. Tayal and Y. Simmhan, "Evaluating Multi-Instance DNN Inferencing on Multiple Accelerators of an Edge Device," arXiv:2503.09546, 2025. [preprint, poster]
[35] T. Amert, N. Otterness, M. Yang, J. H. Anderson, and F. D. Smith, "GPU Scheduling on the NVIDIA TX2: Hidden Details Revealed," IEEE RTSS, pp. 104-115, 2017. doi:10.1109/RTSS.2017.00017
[36] J. J. Martín-Osuna, C. Hernández, and J. Flich, "GPU Partitioning Mechanisms for Safety-Related Applications," IEEE Access 14:156028-156042, 2026. doi:10.1109/ACCESS.2026.3741633 (preprint title "Performance Isolation for Inference Processes in Edge GPU Systems," arXiv:2601.07600)
[37] Y. Wang, C. Liu, D. Wong, and H. Kim, "GCAPS: GPU Context-Aware Preemptive Priority-Based Scheduling for Real-Time Tasks," ECRTS, LIPIcs 298, 14:1-14:25, 2024. doi:10.4230/LIPIcs.ECRTS.2024.14
[38] W. Jang, H. Jeong, K. Kang, N. Dutt, and J.-C. Kim, "R-TOD: Real-Time Object Detector with Minimized End-to-End Delay for Autonomous Driving," IEEE RTSS, pp. 191-204, 2020. doi:10.1109/RTSS49844.2020.00027
[39] E. Shelhamer, K. Rakelly, J. Hoffman, and T. Darrell, "Clockwork Convnets for Video Semantic Segmentation," ECCV 2016 Workshops, LNCS, pp. 852-868, 2016. doi:10.1007/978-3-319-49409-8_69
[40] X. Zhu, Y. Xiong, J. Dai, L. Yuan, and Y. Wei, "Deep Feature Flow for Video Recognition," CVPR, pp. 4141-4150 (IEEE Xplore; pp. 2349-2358 in the CVF open-access proceedings), 2017. doi:10.1109/CVPR.2017.441
[41] R. Xu et al., "ApproxDet: Content and Contention-Aware Approximate Object Detection for Mobiles," ACM SenSys, pp. 449-462, 2020. doi:10.1145/3384419.3431159
[42] M. Li, Y.-X. Wang, and D. Ramanan, "Towards Streaming Perception," ECCV, LNCS, pp. 473-488, 2020. doi:10.1007/978-3-030-58536-5_28
[43] L. Liu, J. Lee, and K. G. Shin, "RT-BEV: Enhancing Real-Time BEV Perception for Autonomous Vehicles," IEEE RTSS, pp. 267-279, 2024. doi:10.1109/RTSS62706.2024.00031
[44] J. Philion and S. Fidler, "Lift, Splat, Shoot: Encoding Images from Arbitrary Camera Rigs by Implicitly Unprojecting to 3D," ECCV, 2020. arXiv:2008.05711
[45] Z. Liu et al., "BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation," ICRA, 2023. arXiv:2205.13542
[46] J. Huang and G. Huang, "BEVPoolv2: A Cutting-edge Implementation of BEVDet Toward Deployment," arXiv:2211.17111, 2022. [technical report, not peer reviewed]
[47] Y. Li et al., "BEVDepth: Acquisition of Reliable Depth for Multi-View 3D Object Detection," AAAI 37(2):1477-1485, 2023. doi:10.1609/aaai.v37i2.25233
[48] LCH1238, "bevdet-tensorrt-cpp: BEVDet implemented by TensorRT, C++; achieving real-time performance on Orin," GitHub, 2023. https://github.com/LCH1238/bevdet-tensorrt-cpp [repository]
[49] NVIDIA-AI-IOT, "CUDA-BEVFusion (Lidar_AI_Solution)," GitHub, 2023. https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution/tree/master/CUDA-BEVFusion [repository, vendor]
[50] T. Pham et al., "NVAutoNet: Fast and Accurate 360° 3D Visual Perception for Self Driving," WACV, pp. 7376-7385, 2024. arXiv:2303.12976
[51] Y. Li et al., "Fast-BEV: A Fast and Strong Bird's-Eye View Perception Baseline," IEEE TPAMI 46(12):8665-8679, 2024. doi:10.1109/TPAMI.2024.3414835
[52] Y. Chen et al., "Fast-BEV++: Fast by Algorithm, Deployable by Design," IROS, 2026. arXiv:2512.08237
[53] TIER IV, "METEOR," GitHub repository, 2026 (GTC 2026 session S81897). https://github.com/tier4/METEOR [repository, talk]
[54] X. Wang, Z. Lin, Z. Xia, and Y. Wang, "PTQAT: A Hybrid Parameter-Efficient Quantization Algorithm for 3D Perception Tasks," ICCV 2025 Workshops, pp. 4012-4022, 2025. arXiv:2508.10557
[55] Y. Zhang et al., "QD-BEV: Quantization-aware View-guided Distillation for Multi-view 3D Object Detection," ICCV, pp. 3825-3835, 2023. doi:10.1109/ICCV51070.2023.00354
[56] W. Jun and S. Lee, "A Comparative Study and Optimization of Camera-Based BEV Segmentation for Real-Time Autonomous Driving," Sensors 25(7):2300, 2025. doi:10.3390/s25072300
[57] L. Piccinelli et al., "UniDepthV2: Universal Monocular Metric Depth Estimation Made Simpler," IEEE TPAMI 48(3):2354-2367, 2026. doi:10.1109/TPAMI.2025.3628473 (arXiv:2502.20110)
[58] L. Jiang, "Which Depth Estimator for Jetson AGX Orin? A 2026 Benchmark of Monocular and Stereo Methods," arXiv:2610.27199, 2026; https://github.com/nodarhub/orin-depth-benchmark [preprint, single author; verified against repo]
[59] S. Hayes, G. Sistu, and C. Eising, "Revisiting Birds Eye View Perception Models with Frozen Foundation Models: DINOv2 and Metric3Dv2," Electronic Imaging (Autonomous Vehicles and Machines), 2025. arXiv:2501.08118 ; extension: "Leveraging Frozen Foundation Models and Multimodal Fusion for BEV Segmentation and Occupancy Prediction," IEEE OJVT 6:1241-1261, 2025. doi:10.1109/OJVT.2025.3563677
[60] J. Łucki, J. Becktor, G. Georgakis, R. Royce, and S. Khattak, "Visual Perception Engine: Fast and Flexible Multi-Head Inference for Robotic Vision Tasks," arXiv:2508.11584, 2025; https://github.com/nasa-jpl/visual-perception-engine [preprint]
[61] L. Yang et al., "Depth Anything V2," NeurIPS, 2024. arXiv:2406.09414
[62] F. Xue et al., "DepthART: Scaling Foundation Monocular Depth to Tiny Models," ACM Multimedia (accepted), 2026. arXiv:2607.17099
[63] NVIDIA-AI-IOT, "NanoSAM," GitHub, 2023. https://github.com/NVIDIA-AI-IOT/nanosam [repository, vendor]
[64] X. Shen et al., "QuartDepth: Post-Training Quantization for Real-Time Depth Estimation on the Edge," CVPR, pp. 11448-11460, 2025. arXiv:2503.16709
[65] Z. Li, J. Xiao, L. Yang, and Q. Gu, "RepQ-ViT: Scale Reparameterization for Post-Training Quantization of Vision Transformers," ICCV, pp. 17227-17236, 2023. arXiv:2212.08254
[66] W. Liang et al., "Expediting Large-Scale Vision Transformer for Dense Prediction without Fine-tuning," NeurIPS, 2022. arXiv:2210.01035
[67] D. Bolya et al., "Token Merging: Your ViT But Faster," ICLR, 2023. arXiv:2210.09461
[68] NVIDIA, "TensorRT Developer Guide: Working with Transformers," archived 10.x documentation (accessed 2026-11). https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-with-transformers.html [vendor documentation]
[69] DINOv2 GitHub repository, issue #489: community report that dinov2-base quantized to INT8 with PyTorch-Quantization ran slightly slower than FP16 on A100, V100 and A10 (no maintainer reply), Dec 2024. [issue thread, non-peer-reviewed]
[70] NVIDIA, "Monocular Depth with TAO Deploy (NvDepthAnythingV2)," TAO Toolkit 7.3.0 documentation (accessed 2026-11). https://docs.nvidia.com/tao/tao-toolkit/7.3.0/text/tao_deploy/mono_depth.html [vendor documentation]
[71] NVIDIA, "Model Optimizer (ModelOpt)," GitHub and documentation, 2024-2026. https://github.com/NVIDIA/Model-Optimizer [repository, vendor documentation]
[72] NVIDIA, TensorRT documentation: "Working with DLA," "DLA Supported Layers and Restrictions," "Strongly Typed Networks for DLA," 10.x-to-11.x Jetson migration guide, and TensorRT 10.16.1 / 11.0-11.4.1 release notes, 2024-2026. https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-dla.html ; https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dla-layer-restrictions.html ; https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dla-strongly-typed-networks.html ; https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/inference-library/work-with-dla.html ; https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-jetson.html [vendor documentation]
[73] J. Welsh, "jetson_dla_tutorial: Getting Started with the Deep Learning Accelerator on NVIDIA Jetson Orin," GitHub, 2022. https://github.com/NVIDIA-AI-IOT/jetson_dla_tutorial [repository, vendor]
[74] H. Wu, P. Judd, X. Zhang, M. Isaev, and P. Micikevicius, "Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation," arXiv:2004.09602, 2020. [preprint]
[75] R. Liu, "Higher accuracy on vision models with EfficientNet-Lite," TensorFlow Blog, 2020. https://blog.tensorflow.org/2020/03/higher-accuracy-on-vision-models-with-efficientnet-lite.html [vendor blog]
[76] M. Odema, H. Bouzidi, H. Ouarnoughi, S. Niar, and M. A. Al Faruque, "MaGNAS: A Mapping-Aware Graph Neural Architecture Search Framework for Heterogeneous MPSoC Deployment," ACM TECS 22(5s):1-26, 2023. doi:10.1145/3609386 (arXiv:2307.08065)
[77] NVIDIA, "CUDA for Tegra Application Note: cuDLA," CUDA for Tegra v13.5 documentation, 2026. https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html#cudla-intro [vendor documentation]
[78] Y. Shin, "Is INT8 Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators," arXiv:2609.16085, 2026. [preprint]
[79] J. Yang, L. An, A. Dixit, J. Koo, and S. I. Park, "DEST: Depth Estimation with Simplified Transformer," CVPR 2022 Workshop on Transformers for Vision (T4V), 2022. arXiv:2204.13791