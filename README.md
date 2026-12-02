# ORIN_optimization

Depth Foundation Model(UniDepth)의 depth를 camera 3D object detection(BEVDepth)에 넣어 차량 간 성능을 높이고, Jetson AGX Orin에 배포하는 프로젝트의 작업 코드입니다.

## 구성

- `robogeo_unidepth/`: 정확도 실험 코드 (실험 서버에서 실행)
  - `build_cache.py`: UniDepth depth를 cell 단위 cache로 저장
  - `det/ud_bevdepth.py`: BEVDepth 추론에 depth fusion을 넣는 부분
  - `det/run_ud_cts.sh`, `det/summarize_cts.py`: 차량 간 평가와 결과 표
  - `det/carla_sedan_ft.py`, `det/run_ft.sh`: fine-tuning
  - `det/dump_own_depth.py`, `det/unidepth_depth_error.py`, `det/depth_error_table.py`: depth error 측정
  - `results/depth_error.md`: depth error 측정 결과
  - 최상위의 나머지 스크립트: LSS, GaussianLSS segmentation으로 한 초기 실험
- `orin_kit/`: Orin 측정 kit. 사용법은 `orin_kit/README.md`에 있습니다.

## 들어 있지 않은 것

- 데이터, depth cache, checkpoint, ONNX, 측정 raw log는 용량 때문에 넣지 않았습니다.
- ONNX는 `orin_kit/tools/`의 export 스크립트로 다시 만듭니다.
- 스크립트 안의 경로(`/home/user/robogeo_unidepth`, `/data1/...`)는 실험 서버 기준입니다.
