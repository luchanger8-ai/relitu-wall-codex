"""墙体厚度估计。

对前景掩膜做距离变换：每个前景像素的值 = 它到最近背景的距离。墙体中心线上的
距离值 ×2 ≈ 墙厚。沿线段采样若干点，取中位数作为该墙体厚度（像素）。
"""
import cv2
import numpy as np


SAMPLE_COUNT = 15          # 沿线段采样的点数
DEFAULT_THICKNESS = 6      # 采样失败时的兜底厚度


def build_distance_map(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform(mask, cv2.DIST_L2, 5)


def estimate_thickness(seg, dist_map: np.ndarray) -> int:
    h, w = dist_map.shape
    xs = np.linspace(seg.x1, seg.x2, SAMPLE_COUNT)
    ys = np.linspace(seg.y1, seg.y2, SAMPLE_COUNT)
    vals = []
    for x, y in zip(xs, ys):
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < h and 0 <= xi < w:
            d = dist_map[yi, xi]
            if d > 0:
                vals.append(d)
    if not vals:
        return DEFAULT_THICKNESS
    # 距离值是"半厚"，×2 得全厚
    return max(1, int(round(float(np.median(vals)) * 2)))
