import numpy as np

from point_cloud import create_point_cloud


def test_point_cloud_shape():
    # 높이 2, 너비 3인 흑백 이미지
    gray = np.array([[0, 10, 20],
                     [30, 40, 255]], dtype=np.uint8)

    points_3d = create_point_cloud(gray)

    # 원본의 행과 열이 유지되고 각 픽셀에 X, Y, Z 좌표가 생긴다.
    assert points_3d.shape == (2, 3, 3)


def test_point_cloud_xy_coordinates():
    gray = np.array([[0, 10, 20],
                     [30, 40, 255]], dtype=np.uint8)
    points_3d = create_point_cloud(gray)

    # X는 오른쪽으로 갈수록, Y는 아래로 갈수록 1씩 증가한다.
    expected_x = [[0, 1, 2],
                  [0, 1, 2]]
    expected_y = [[0, 0, 0],
                  [1, 1, 1]]

    np.testing.assert_array_equal(points_3d[:, :, 0], expected_x)
    np.testing.assert_array_equal(points_3d[:, :, 1], expected_y)


def test_point_cloud_z_coordinates():
    gray = np.array([[0, 10, 20],
                     [30, 40, 255]], dtype=np.uint8)

    points_3d = create_point_cloud(gray)

    # 모든 픽셀의 Z 좌표가 같은 위치의 원본 밝기와 일치하는지 확인한다.
    actual_z = points_3d[:, :, 2]
    np.testing.assert_array_equal(actual_z, gray)
