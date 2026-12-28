# YOLOv8n 객체 탐지와 OpenCV 시각화

COCO8로 YOLOv8n을 미세 조정하고, 가중치를 얼마나 자주 갱신하느냐에 따라 검증 성능이 어떻게 달라지는지 비교했다. 이어서 같은 버스 사진에 사전 학습 모델과 미세 조정 모델을 적용했다.

| 사전 학습 모델 | 미세 조정 모델 (실험 2, 3회차) |
|:---:|:---:|
| [<img src="./detection_result.jpg" width="320" alt="사전 학습 모델이 탐지한 사람 3명과 버스 1대">](./detection_result.jpg) | [<img src="./detection_finetuned.jpg" width="320" alt="미세 조정 후 탐지한 사람 3명과 버스 1대">](./detection_finetuned.jpg) |

두 모델 모두 신뢰도 기준 0.5에서 **사람 3명과 버스 1대**를 탐지했다. 버스의 신뢰도는 0.87에서 0.90으로 올랐다. 왼쪽과 가운데 사람은 각각 0.87에서 0.86, 0.83에서 0.82로 낮아졌고 오른쪽 사람은 0.85로 같았다. 이 수치는 사진 한 장에서 각 객체에 매긴 점수다.

## 학습 조건

- **데이터**는 [Ultralytics COCO8](https://docs.ultralytics.com/datasets/detect/coco8/)의 학습 이미지 4장과 검증 이미지 4장을 사용했다. [학습 이미지와 정답 라벨](./results/coco8_nbs4/train_batch0.jpg)을 한 배치로 확인할 수 있다.
- 두 실험 모두 같은 사전 학습 가중치 `yolov8n.pt`에서 시작했다. 입력 크기는 640, 배치 크기는 4, 전체 학습 횟수는 10회로 고정했다.
- **실험 1**에서는 기울기 누적 기준인 `nbs`의 기본값 64를 사용했다. 한 회차에 배치가 하나였고 10회 동안 검증 지표가 변하지 않았다. **실험 2**에서는 `nbs=4`로 설정해 배치마다 가중치를 갱신할 수 있게 했다. [Ultralytics 학습 설정](https://docs.ultralytics.com/modes/train/)

## 검증 결과

| 실험 및 회차 | 정밀도 | 재현율 | mAP50 | mAP50–95 |
|:---|---:|---:|---:|---:|
| 실험 1, 1~10회차 동일 | 62.1% | 89.1% | 90.3% | 62.2% |
| 실험 2, 3회차 (최고 mAP50–95) | 64.1% | 66.7% | 87.5% | **63.5%** |
| 실험 2, 10회차 (마지막) | 55.5% | 63.3% | 73.2% | 52.2% |

정밀도는 탐지 결과 중 정답의 비율을, 재현율은 실제 객체 중 탐지한 비율을 나타낸다. mAP50은 예측 상자와 정답 상자의 겹침 비율(IoU) 기준을 0.50으로 두고 계산한다. mAP50–95는 IoU 기준을 0.50부터 0.95까지 0.05씩 높여 산출한 평균이다. [평가 지표 설명](https://docs.ultralytics.com/guides/yolo-performance-metrics/)

실험 2의 3회차에서 mAP50–95가 가장 높았지만 재현율은 실험 1보다 낮았다. 어떤 지표를 우선하는지에 따라 모델 선택이 달라질 수 있다.

실험 2의 첫 회차와 마지막 회차를 비교하면 학습 분류 손실은 1.841에서 0.850으로 감소했고 검증 분류 손실은 1.323에서 1.807로 증가했다. 과적합이 의심되지만 검증 사진이 4장뿐이므로 다른 환경에서도 같은 경향이 나타나는지 확인해야 한다. 다음 실험에서는 다양한 장면을 추가하고 별도 테스트 세트로 평가할 계획이다.

| 기록 | 회차별 수치 | 학습 곡선 |
|:---|:---|:---|
| 실험 1 (`nbs=64`) | [CSV](./results/coco8/results.csv) | [그래프](./results/coco8/results.svg) |
| 실험 2 (`nbs=4`) | [CSV](./results/coco8_nbs4/results.csv) | [그래프](./results/coco8_nbs4/results.svg) |

## 실행 방법

macOS의 Apple M1, Python 3.12.2, PyTorch MPS 환경에서 실행했다. [패키지 버전](./requirements.txt)을 맞추고 아래 명령을 `03-object-detection` 폴더에서 실행한다. 첫 실행 시 모델과 데이터셋을 내려받기 위해 인터넷 연결이 필요하다.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 1. 사전 학습 모델로 탐지

```bash
python detect.py
```

[detect.py](./detect.py)는 Ultralytics의 예제 사진 `bus.jpg`에 모델을 적용한다. `results[0].plot()`으로 경계 상자와 신뢰도를 표시한 뒤 OpenCV로 결과를 저장하고 화면에 띄운다. 이미지 창에서 아무 키나 누르면 닫힌다.

### 2. 두 조건으로 학습

실험 1의 기본 설정을 재현하려면 아래 명령을 실행한다.

```bash
yolo detect train model=yolov8n.pt data=coco8.yaml epochs=10 imgsz=640 batch=4 nbs=64 device=mps workers=0 project="$PWD/runs" name=coco8
```

실험 2는 [train.py](./train.py)로 실행한다. 실험 1을 건너뛰어도 된다.

```bash
python train.py
```

### 3. 미세 조정 모델로 같은 사진 탐지

```bash
python detect_finetuned.py
```

[detect_finetuned.py](./detect_finetuned.py)는 `runs/coco8_nbs4/weights/best.pt`를 불러온다. 재학습으로 폴더 이름에 숫자가 붙으면 해당 스크립트의 모델 경로를 새 폴더에 맞춘다. 두 탐지 스크립트는 실행할 때 같은 이름의 결과 사진을 덮어쓴다.

학습 중 생성되는 `runs/`와 가중치 파일은 Git에서 제외했다. 보고서에 활용한 수치와 그래프는 [results](./results/)에 별도로 보관했다.
