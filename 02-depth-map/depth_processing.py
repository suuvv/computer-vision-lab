from pathlib import Path

import cv2


def generate_depth_map(image):
    """BGR 또는 흑백 이미지의 밝기를 JET 색상으로 표현한다."""
    if image is None:
        raise ValueError("입력된 이미지가 없습니다.")

    if image.ndim == 2:
        gray = image
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def process_image(image_path, output_dir):
    """원본을 읽고 흑백 이미지와 가상 Depth Map을 지정한 폴더에 저장한다."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    depth_map = generate_depth_map(gray)

    for name, result in [("grayscale.png", gray), ("depth_map.png", depth_map)]:
        path = Path(output_dir) / name
        if not cv2.imwrite(str(path), result):
            raise OSError(f"이미지를 저장할 수 없습니다: {path}")
    return image, gray, depth_map


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    image, gray, depth_map = process_image(base_dir / "sample.png", base_dir)

    cv2.imshow("Original", image)
    cv2.imshow("Grayscale", gray)
    cv2.imshow("Depth Map", depth_map)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
