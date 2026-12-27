from pathlib import Path

import cv2
import numpy as np

from depth_processing import process_image
from point_cloud import create_point_cloud


def test_sample_image_to_point_cloud(tmp_path):
    # 실제 원본을 사용하되 결과 파일은 pytest의 임시 폴더에 저장한다.
    sample_path = Path(__file__).with_name("sample.png")
    image, _, _ = process_image(sample_path, tmp_path)

    # 두 스크립트를 순서대로 실행할 때처럼 저장된 흑백 이미지를 다시 읽는다.
    gray = cv2.imread(str(tmp_path / "grayscale.png"), cv2.IMREAD_GRAYSCALE)
    depth_map = cv2.imread(str(tmp_path / "depth_map.png"), cv2.IMREAD_COLOR)
    assert gray is not None
    assert depth_map is not None
    points = create_point_cloud(gray)

    # 두 결과 모두 원본에서 계산한 밝기를 기준으로 검증한다.
    expected_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    expected_map = cv2.applyColorMap(expected_gray, cv2.COLORMAP_JET)
    np.testing.assert_array_equal(depth_map, expected_map)

    h, w = expected_gray.shape
    assert points.shape == (h, w, 3)
    assert np.all(points[:, :, 0] == np.arange(w))
    assert np.all(points[:, :, 1] == np.arange(h)[:, None])
    np.testing.assert_array_equal(points[:, :, 2], expected_gray)
