import cv2
import numpy as np

# 이미지 로드
image = cv2.imread('week01/images/sample.jpg')

# 이미지 로드 여부 확인
if image is None:
    raise FileNotFoundError("이미지를 불러올 수 없습니다.")

# 픽셀 값 및 이미지 정보 분석
height, width, channels = image.shape

print("이미지 크기:", width, "x", height)
print("채널 수:", channels)
print("데이터 타입:", image.dtype)
print("전체 픽셀 수:", height * width)
print("좌측 상단 BGR:", image[0, 0])
print("중앙 BGR:", image[height // 2, width // 2])

# BGR에서 HSV 색상 공간으로 변환
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 빨간색 범위 지정
lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])

# 마스크 생성
mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask = mask1 + mask2

# 원본 이미지에서 빨간색 부분만 추출
result = cv2.bitwise_and(image, image, mask=mask)

# 결과 이미지 출력
cv2.imshow('Original', image)
cv2.imshow('Mask', mask)
cv2.imshow('Red Filtered', result)
cv2.waitKey(0)
cv2.destroyAllWindows()