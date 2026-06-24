"""内/外墙分类。"""
import cv2
import numpy as np


BORDER_FRAC = 0.02
BORDER_MIN = 12
SAMPLE_N = 9
HULL_MARGIN_FRAC = 0.035


def build_building_hull(segments, width=None, height=None):
    """由墙体线段端点构成凸包，近似建筑外缘。"""
    mx = int(HULL_MARGIN_FRAC * width) if width else None
    my = int(HULL_MARGIN_FRAC * height) if height else None
    pts = []
    for s in segments:
        for x, y in ((s.x1, s.y1), (s.x2, s.y2)):
            if mx is not None and (x < mx or x > width - mx or y < my or y > height - my):
                continue
            pts.append((x, y))
    if len(pts) < 3:
        return None
    return cv2.convexHull(np.array(pts, dtype=np.int32).reshape(-1, 1, 2))


def border_tol(width: int, height: int) -> int:
    return max(BORDER_MIN, int(BORDER_FRAC * max(width, height)))


def classify(seg, hull, border: int, strict: bool = False) -> str:
    if hull is None:
        return "inner_wall"
    xs = np.linspace(seg.x1, seg.x2, SAMPLE_N)
    ys = np.linspace(seg.y1, seg.y2, SAMPLE_N)
    near = sum(1 for x, y in zip(xs, ys)
               if abs(cv2.pointPolygonTest(hull, (float(x), float(y)), True)) <= border)
    need = SAMPLE_N * 0.5 if strict else 1
    return "outer_wall" if near >= need else "inner_wall"


EXT_SCAN_MARGIN_FRAC = 0.025
EXT_SCAN_EMPTY_FRAC = 0.004


def classify_by_exterior(seg, mask, hull=None, border=0) -> str:
    if _exterior_scan_outer(seg, mask):
        return "outer_wall"
    if hull is not None and seg.orient in ("h", "v"):
        xs = np.linspace(seg.x1, seg.x2, SAMPLE_N)
        ys = np.linspace(seg.y1, seg.y2, SAMPLE_N)
        near = sum(1 for x, y in zip(xs, ys)
                   if abs(cv2.pointPolygonTest(hull, (float(x), float(y)), True)) <= border)
        if near >= SAMPLE_N * 0.5:
            return "outer_wall"
    return "inner_wall"


def classify_line_by_exterior_first(seg, mask, hull=None, border=0) -> str:
    """Line drawings: prefer empty-side exterior evidence, then fall back to hull proximity."""
    if _exterior_scan_outer(seg, mask):
        return "outer_wall"
    return classify(seg, hull, border, strict=False)


def _exterior_scan_outer(seg, mask) -> bool:
    H, W = mask.shape
    margin = int(EXT_SCAN_MARGIN_FRAC * max(W, H))
    if seg.orient == "v":
        x = (seg.x1 + seg.x2) // 2
        lo, hi = sorted((seg.y1, seg.y2))
        lo, hi = max(0, lo + 5), min(H, hi - 5)
        if hi <= lo:
            return False
        left, right = mask[lo:hi, 0:max(1, x - margin)], mask[lo:hi, min(W - 1, x + margin):W]
        a, b = _content_frac(left), _content_frac(right)
    elif seg.orient == "h":
        y = (seg.y1 + seg.y2) // 2
        lo, hi = sorted((seg.x1, seg.x2))
        lo, hi = max(0, lo + 5), min(W, hi - 5)
        if hi <= lo:
            return False
        top, bot = mask[0:max(1, y - margin), lo:hi], mask[min(H - 1, y + margin):H, lo:hi]
        a, b = _content_frac(top), _content_frac(bot)
    else:
        return False
    return min(a, b) < EXT_SCAN_EMPTY_FRAC


def _content_frac(region):
    if region.size == 0:
        return 1.0
    return np.count_nonzero(region) / region.size
