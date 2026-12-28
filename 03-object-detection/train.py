from pathlib import Path
from ultralytics import YOLO

# 사전 학습된 모델 불러오기
model = YOLO("yolov8n.pt")

# 모델 학습
results = model.train(
    data="coco8.yaml",
    epochs=10,
    imgsz=640,
    batch=4,
    nbs=4,
    device="mps",
    workers=0,
    project=str(Path.cwd() / "runs"),
    name="coco8_nbs4"
)