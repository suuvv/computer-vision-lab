from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent


def create_point_cloud(gray):
    # 이미지의 열은 X, 행은 Y, 밝기는 가상 깊이 Z에 대응한다.
    h, w = gray.shape
    X, Y = np.meshgrid(np.arange(w), np.arange(h))
    Z = gray.astype(np.float32)
    return np.dstack((X, Y, Z))


def plot_point_cloud(points_3d, step=4):
    # 원본은 유지하고, 그래프에 표시할 점만 일정 간격으로 추출한다.
    sampled = points_3d[::step, ::step]
    x = sampled[:, :, 0].ravel()
    y = sampled[:, :, 1].ravel()
    z = sampled[:, :, 2].ravel()

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")

    # 점의 높이와 색에 같은 밝기값을 사용한다.
    cloud = ax.scatter(
        x, y, z, c=z, cmap="jet", vmin=0, vmax=255,
        s=2, linewidths=0, depthshade=False,
    )

    # 이미지처럼 위에서 아래로 Y가 증가하도록 표시한다.
    h, w = points_3d.shape[:2]
    ax.set(xlim=(0, w - 1), ylim=(h - 1, 0), zlim=(0, 255))
    ax.set_xlabel("X (px)", labelpad=10)
    ax.set_ylabel("Y (px)", labelpad=14)
    ax.set_zlabel("Z (intensity)")
    ax.locator_params(axis="x", nbins=5)
    # 높이 차이를 보기 쉽게 Z축을 시각적으로 강조한다.
    ax.set_box_aspect((w, h, 500), zoom=1.1)
    ax.view_init(elev=38, azim=-56)
    fig.colorbar(cloud, ax=ax, shrink=0.6, pad=0.15, ticks=[0, 64, 128, 192, 255])
    fig.savefig(BASE_DIR / "point_cloud.png", dpi=300, bbox_inches="tight")
    print(f"표시한 점 개수: {z.size:,}")


if __name__ == "__main__":
    image_path = BASE_DIR / "grayscale.png"
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"이미지를 읽을 수 없습니다: {image_path}")

    points_3d = create_point_cloud(gray)
    print(points_3d.shape)
    print(points_3d[0, 0])  # 첫 번째 픽셀의 3D 좌표
    print(points_3d[0, :5])  # 첫 번째 행의 5개 좌표

    plot_point_cloud(points_3d)
    plt.show()  # 마우스로 회전할 수 있는 3D 그래프 창을 연다.
