import cv2

# 이미지 불러오기
image = cv2.imread("sample.png")

# Grayscale 변환
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 가상의 Depth Map 생성
depth_map = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

# 결과 출력
cv2.imshow("Original", image)
cv2.imshow("Grayscale", gray)
cv2.imshow("Depth Map", depth_map)

# 결과 저장
cv2.imwrite("grayscale.png", gray)
cv2.imwrite("depth_map.png", depth_map)

cv2.waitKey(0)
cv2.destroyAllWindows()