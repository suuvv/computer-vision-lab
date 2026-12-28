import cv2
from ultralytics import YOLO
from ultralytics.utils import ASSETS

# 사전 학습된 YOLO 모델 불러오기
model = YOLO("runs/coco8_nbs4/weights/best.pt")

# 테스트 이미지 경로
image_path = str(ASSETS / "bus.jpg")

# 객체 탐지 실행
results = model.predict(
    source=image_path,
    conf=0.5,
    device="mps"
)

# 탐지 결과 시각화
result_image = results[0].plot()

# 결과 이미지 저장
cv2.imwrite("detection_finetuned.jpg", result_image)

# 결과 이미지 출력
cv2.imshow("Object Detection", result_image)
cv2.waitKey(0)
cv2.destroyAllWindows()