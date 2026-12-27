import cv2
import numpy as np
import pytest

from depth_processing import generate_depth_map


def test_generate_depth_map():
    # 첫 행은 검정, 회색, 흰색이고 둘째 행은 파랑, 초록, 빨강이다 (BGR 순서).
    image = np.array([
        [[0, 0, 0], [128, 128, 128], [255, 255, 255]],
        [[255, 0, 0], [0, 255, 0], [0, 0, 255]],
    ], dtype=np.uint8)
    gray = np.array([[0, 128, 255], [29, 150, 76]], dtype=np.uint8)
    expected = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    depth_map = generate_depth_map(image)

    assert isinstance(depth_map, np.ndarray)
    assert depth_map.shape == image.shape
    assert depth_map.dtype == np.uint8
    np.testing.assert_array_equal(depth_map, expected)
    np.testing.assert_array_equal(generate_depth_map(gray), expected)


def test_generate_depth_map_rejects_none():
    # 입력 이미지가 없을 때 지정한 예외와 안내 문구가 나오는지 확인한다.
    with pytest.raises(ValueError, match="입력된 이미지가 없습니다"):
        generate_depth_map(None)
