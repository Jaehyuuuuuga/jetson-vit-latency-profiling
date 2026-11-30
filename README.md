# Jetson ViT Latency Profiling

Jetson AGX Orin에서 ViT 검출기가 느린 원인을 레이어 단위로 찾고, 그 결과를 바탕으로 추론 시간을 줄이는 과정을 기록한다.

## 목표

- Orin에서 ViT 검출기의 추론 시간을 **10 ms 이하**로 줄인다. (현재 26.68 ms)
- 정확도(mAP) 손실은 **1% 이내**로 유지한다.

10 ms는 같은 조건에서 CNN 검출기(D-FINE-S)가 Orin에서 내는 9.44 ms를 기준으로 잡았다. 여기서 추론 시간은 전처리와 후처리를 뺀 GPU 연산 시간이다.

## 현재 상태 (2026-11-30)

| 단계 | 상태 |
| --- | --- |
| 기기 간 레이어별 프로파일링 (ECDet-S, D-FINE-S) | 완료 |
| 병목 원인 가설 | 세움, 검증 전 |
| 증류 모델(`ecdet_s_pcld.onnx`) 기준선 측정 | 완료 |
| 정확도(mAP) 기준선 | 예정 |
| 해상도별 측정으로 원인 검증 | 예정 |
| 그래프 수정 | 예정 |
| 런타임(C++) | 예정 |

## 측정 환경

| | Orin | Thor |
| --- | --- | --- |
| 기기 | Jetson AGX Orin Developer Kit | Jetson AGX Thor Developer Kit |
| L4T | R35.4.1 (JetPack 5.1.2) | R39.2.0 |
| TensorRT | 8.5.2.2 | 10.16.2.10 |
| CUDA | 11.4 | 13.2 |
| 전력 모드 | MAXN | MAXN |

기기별 상세 환경은 각 결과 폴더의 `env.txt`에 있다. Orin은 `jetson_clocks`로 CPU와 GPU 클럭을 최대로 고정한 상태에서 측정했다 (`notes/env_orin.md`). 사용한 ONNX 파일의 해시는 `notes/onnx_sha256.txt`에 있다.

## 측정 방법

`scripts/run_profile.sh`가 아래 네 단계를 순서대로 실행한다.

1. 환경 기록 (`env.txt`)
2. ONNX → FP16 엔진 빌드 (`build.log`)
3. 지연 시간 측정: warm-up 5초, 300회 반복, `--noDataTransfers` (`timing.log`)
4. 레이어별 프로파일: 3번과 따로 실행 (`profile.json`, `layers.json`)

조건은 FP16, 배치 1, 입력 640×640이다. 지연 시간은 GPU Compute Time의 중앙값을 쓴다. 레이어별 프로파일은 측정 오버헤드가 있어서 합계가 3번의 지연 시간과 일치하지 않는다. 구간별 비중을 보는 용도로만 쓴다.

## 결과 1: 기기 간 비교 (2026-11-20, ECDet-S와 D-FINE-S)

### 지연 시간

| 모델 | Orin | Thor | Orin / Thor |
| --- | --- | --- | --- |
| ECDet-S (ViT) | 26.14 ms | 2.60 ms | 약 10배 |
| D-FINE-S (CNN) | 9.44 ms | 1.96 ms | 약 4.8배 |

### 엔진 레이어 수

| 모델 | Orin | Thor |
| --- | --- | --- |
| ECDet-S (ViT) | 1,048 | 395 |
| D-FINE-S (CNN) | 260 | 296 |

### ViT 백본 블록 하나 (Orin)

레이어 55개, 1.69 ms. 그중 어텐션 세 연산이 1.01 ms로 블록의 약 60%다.

| 레이어 | 시간 |
| --- | --- |
| `attn/MatMul` | 0.235 ms |
| `attn/Softmax` | 0.330 ms |
| `attn/MatMul_1` | 0.446 ms |

Thor는 같은 부분을 `_gemm_mha_v2` 레이어 하나로 0.046 ms에 실행한다. Orin의 세 연산은 모두 FP16으로 실행되므로 정밀도 차이는 아니다.

모델 전체로 보면 Orin에서 어텐션 세 연산의 합이 약 12.1 ms로 전체의 약 47%다.

## 결과 2: 증류 모델 기준선 (2026-11-30, Orin)

이후 최적화의 대상은 증류 모델(`ecdet_s_pcld.onnx`)이다. 같은 조건(FP16, 배치 1, 640×640)에서 측정해 ECDet-S와 비교했다.

| | ECDet-S | 증류 모델 |
| --- | --- | --- |
| 추론 시간 | 26.14 ms | 26.68 ms |
| 엔진 레이어 수 | 1,048 | 1,045 |
| 어텐션 세 연산 합 | 12.22 ms | 12.49 ms |
| 어텐션 비중 | 약 47% | 약 47% |

- 어텐션 합은 두 모델을 같은 기준으로 집계한 값이다. 집계 범위가 조금 넓어서 결과 1의 12.1 ms와 약간 다르다.
- 레이어 3개 차이는 모두 인코더 `self_attn` 주변의 `Reformatting CopyNode`다. TensorRT가 빌드할 때 넣는 형식 변환 레이어이고, 증류 모델에만 있는 레이어는 없다. 두 모델의 연산 구성은 같다.
- 추론 시간 0.54 ms 차이의 원인은 확인하지 않았다. 두 측정은 날짜가 다르고, 빌드와 실행 간 편차도 있다.

따라서 결과 1의 병목 분석을 증류 모델에 그대로 적용한다.

## 원인 (가설)

- 640×640 입력에서 어텐션 행렬 크기는 3 × 1,601 × 1,601이고, FP16으로 약 15.4 MB다.
- TensorRT 8.5는 어텐션을 한 커널로 묶지 못해, 이 행렬을 블록마다 세 번 메모리에 쓰고 읽는 것으로 보인다.
- TensorRT 10.16은 같은 부분을 융합 커널 하나로 실행한다.

아직 검증하지 않았다. 또한 Orin과 Thor는 하드웨어와 TensorRT 버전이 모두 달라서, 지금 결과만으로는 두 요인을 분리할 수 없다.

## 계획

- [x] 증류 모델로 기준선 재측정, ECDet-S 결과와 비교
- [ ] Orin FP16 엔진의 mAP 측정 (정확도 기준선)
- [ ] 그래프 수정 전후 출력 일치 확인 스크립트
- [ ] 입력 해상도별 측정: 어텐션 구간이 다른 구간보다 가파르게 늘어나는지 확인
- [ ] 위치 인코딩 연산 재작성, 수정 전후 비교
- [ ] 어텐션 구간: 그래프 재작성 또는 커널 플러그인 검토
- [ ] Orin에서 TensorRT 버전만 올려 재측정 (하드웨어와 소프트웨어 요인 분리)
- [ ] C++ 추론 파이프라인, 전처리·후처리 포함 전체 시간 측정

## 누적 결과

단계가 끝날 때마다 한 줄씩 추가한다.

| 단계 | Orin 추론 시간 | mAP | 비고 |
| --- | --- | --- | --- |
| 참고: ECDet-S, FP16 | 26.14 ms | 미측정 | 2026-11-20 |
| 기준선 (증류 모델, FP16) | 26.68 ms | 미측정 | 2026-11-30 |
| 목표 | 10 ms 이하 | 손실 1% 이내 | |

## 재현 방법

Jetson에서 레포 폴더 안에서 실행한다. 결과는 `results/<호스트이름>/<태그>/`에 저장되고, 측정 후 `results/orin/` 또는 `results/thor/` 아래로 옮겨 정리한다.

```bash
chmod +x scripts/run_profile.sh
./scripts/run_profile.sh models/<모델>.onnx <태그>
```

연산 종류별 집계와 기기 간 비교 그래프:

```bash
python scripts/parse_profile.py \
  Orin=results/orin/vit/profile.json \
  Thor=results/thor/vit/profile.json -o figures/vit
```

ONNX와 엔진 파일은 용량 때문에 레포에 올리지 않는다 (`models/`, `*.engine`).

## 폴더 구조

```
scripts/     측정과 집계 스크립트
results/     기기별, 모델별 원본 로그와 프로파일
notes/       날짜별 작업 메모, 측정 환경, ONNX 해시
models/      ONNX 파일 (레포에 올리지 않음)
```

## 작업 기록

### 2026-11-30
- 프로젝트 범위를 원인 분석에서 최적화까지로 넓히고 목표를 정함: Orin 추론 10 ms 이하, mAP 손실 1% 이내
- 대상 모델을 증류 모델(`ecdet_s_pcld.onnx`)로 정하고 Orin에서 기준선 측정: 26.68 ms
- ECDet-S와 레이어 구성 비교: 연산 구성이 같음을 확인, 기존 병목 분석을 그대로 적용하기로 함 (`notes/2026-11-30.md`)
- Orin 측정 환경과 ONNX 해시 기록 추가 (`notes/env_orin.md`, `notes/onnx_sha256.txt`)
- `run_profile.sh`에 실행 권한이 없어 실행되지 않던 문제 수정
- README 작성

### 2026-11-20
- ECDet-S(ViT), D-FINE-S(CNN)를 Orin과 Thor에서 측정
- 레이어별 프로파일 비교로 어텐션 구간의 차이 확인, 원인 가설 정리 (`notes/2026-11-20.md`)

### 2026-11-19
- 레포 구조와 프로파일링 스크립트 작성